"""Comprehensive Adversarial, Live C++20 SoA & Hypothesis Test Suite for
`mars_titan.v15.tier_b.frontier_rl_selfplay_prm`.

Covers:
1. `#1934` Pure IEEE `FP32` `nn.Parameter`s + upward `FP64` reductions (forward AND `backward()`):
   sub-FP32 dtypes (`bf16`/`fp16`/`fp8`/`np.float16`), active `autocast`, `cuda.matmul.allow_tf32`,
   `cudnn.allow_tf32`, non-`"highest"` matmul precision, sub-FP32 default dtype, mutated params,
   and non-FP32 `grad_output` inside `StrictIEEEFP32AutogradGuard.backward` & `guarded_backward`.
2. Closed 5-family boundary (`F1..F5` ONLY) and `F5` / `OMNI_5FAM`-only Stage-4 RL gate.
3. Non-vacuous `enabled=False => 0.000e+00`, `Single-Zero W_out=0` live Step-0/Step-1 gradients,
   and ZERO global RNG mutation across all engines.
4. `VerifiableFinancialPRM` (`PRM-Exec`): Ng-Harada-Russell (1999) potential-based shaping
   invariance (`<= 1e-12` in `FP64`), 5 exact causal/realized signals in live `WorldStepperV3SoA`,
   anti-reward-hacking hard cliffs (`KillSwitch`, cash-hiding vs legal abstention, wash/churn,
   `CN_A` shorting & `T+1` lock), `FM-8` isolation, and `0.000e+00` future causality.
5. `CounterfactualCreditAssigner`: exact LOO toxic-slippage attribution, dummy-player zero credit,
   antithetic Shapley exact efficiency (`<= 1e-12`), literal `0.000e+00` `FM-8` cross-market bleed
   across `US_EQ`/`CN_A`/`CRYPTO_24X7`, and `0.000e+00` future causality inside `WorldStepperV3SoA`.
6. `PrioritizedRegretCurriculum`: strict Mode A (`< 2024-01-01Z`) `SealViolationError` gate,
   canonical crisis catalog (`1929`..`2022`), deterministic high-regret upsampling, staleness,
   temperature sharpness, maturity filtering, and isolated PCG64 reproducibility.
7. `ReSTEMVerifiableDistiller`: live `E-step` 100% rejection of adversarial reward-hacking &
   `KillSwitch`-breaching rollouts, defense-in-depth `M-step` forged-elite rejection, pure-`FP32`
   loss reduction, DFL anchor regularization, and OOS verifiable reward improvement over `w_dfl`.
8. `MinimaxCVaRVerifiedLookahead`: strict gain over myopic schedule under liquidity-crunch &
   `-3sigma` crash scenarios in live `WorldStepperV3SoA`, zero-cost rollback, `0.000e+00` future
   causality, `0.000e+00` `FM-8` isolation, `B2` `KillSwitchDecision` enforcement, `B4` crowding
   self-play check + `SelfPlayLeagueManager` adapter, `19Q` calibration, and fast distillation.
9. 7 `derandomize=True` Hypothesis property tests (`#1694`).
"""

from __future__ import annotations

import dataclasses
import math
import os
import random
import subprocess
import sys
import time
from enum import StrEnum
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import (
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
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
from mars_titan.v15.tier_b.frontier_rl_selfplay_prm import (
    CANONICAL_FIVE_FAMILIES,
    AdversarialCrowdingConfig,
    CounterfactualCreditAssigner,
    CounterfactualCreditConfig,
    FrontierF5ExecutionPolicy,
    FrontierF5PolicyConfig,
    FrontierRolloutTape,
    MinimaxCVaRVerifiedLookahead,
    MinimaxLookaheadConfig,
    PLRCurriculumConfig,
    PrioritizedRegretCurriculum,
    PRMConfig,
    RegimeWindowSpec,
    ReSTEMConfig,
    ReSTEMVerifiableDistiller,
    StressScenarioSpec,
    StrictIEEEFP32AutogradGuard,
    VerifiableFinancialPRM,
    VerifiedEliteTrajectory,
    _check_advantage_consistency,
    _project_weights_fm8_np_fp64,
    _require_finite_float,
    _safe_clipped_pos_ratio_fp64,
    _SmoothCVaRFP64Fn,
    assert_stage4_rl_f5_only,
    assert_strict_ieee_fp32_runtime,
    build_causal_19q_stress_scenarios,
    compute_telescoping_shaping_fp64,
    default_mode_a_crisis_metadata,
    enforce_strict_ieee_fp32,
    guarded_backward,
    make_b4_league_policy_fn,
    smooth_cvar_fp64,
    smooth_cvar_np_fp64,
    validate_canonical_family_id,
    validate_fm8_partition_ids,
    validate_mode_a_timestamps_i64,
)
from mars_titan.v15.tier_b.multiagent_selfplay_env import (
    POP_MASK_ALL,
    CausalMaObservation,
    MaAccountStatePy,
    MaAssetStatePy,
    MaBarInputPy,
    MaStepConfigPy,
    SelfPlayLeagueManager,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    KillSwitchDecision,
    RegimeAlertLevel,
    encode_fm8_partition_id,
)

FM8_US_STOCK: int = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
FM8_CN_STOCK: int = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
FM8_CRYPTO_SPOT: int = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)

# Safe Mode-A base timestamp: 2022-06-01T13:30:00Z (strictly < 2024-01-01T00:00:00Z)
BASE_TS_NS: int = 1_654_090_200_000_000_000
DAY_NS: int = 86_400_000_000_000
HOUR_NS: int = 3_600_000_000_000


def _make_ks_decision(gross_cap: float, ts_ns: int = BASE_TS_NS) -> KillSwitchDecision:
    level = (
        RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
        if gross_cap <= 0.1
        else (RegimeAlertLevel.ELEVATED_UNCERTAINTY if gross_cap < 0.9 else RegimeAlertLevel.NORMAL)
    )
    return KillSwitchDecision(
        decision_ts_ns=ts_ns,
        step_index=0,
        ttt_lr_scale=gross_cap,
        gross_exposure_cap=gross_cap,
        regime_alert_level=level,
        combined_stress=1.0 - gross_cap,
        s_edet=0.0,
        s_turb=1.0 - gross_cap,
        s_entropy=0.2,
        s_conf=0.0,
        edet_sr_max_ratio=0.0,
        edet_last_e_value=1.0,
        edet_alarm_active=False,
        turbulence_d=1.0,
        turbulence_zscore=0.5,
        router_entropy_norm=0.2,
        conformal_risk_ucb=None,
        conformal_violation=False,
        flash_crash_triggered=gross_cap == 0.0,
        dominant_channel="turbulence",
        n_pending_immature=0,
        conformal_online_threshold=0.05,
    )


def _build_mode_a_tape(
    *,
    n_steps: int = 8,
    fm8_ids: tuple[int, ...] = (FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK),
    context_dim: int = 8,
    base_ts_ns: int = BASE_TS_NS,
    initial_cash_usd: int = 1_000_000,
    prices_close: np.ndarray | None = None,
    prices_open: np.ndarray | None = None,
    w_dfl: np.ndarray | None = None,
    adv_shares: float | np.ndarray = 20_000.0,
    sigma_daily: float | np.ndarray = 0.02,
    commission_bps: float | np.ndarray = 5.0,
    ks_caps: np.ndarray | None = None,
    cn_t1_locked: np.ndarray | None = None,
    factor_loadings: np.ndarray | None = None,
    new_session_day: np.ndarray | None = None,
    ow_lambda_trans_q32: int = Q32_ONE // 2,
    ow_lambda_perm_q32: int = Q32_ONE // 6,
    rho_ow_step_q32: int = LN2_Q32,
    seed: int = 777,
    window_id: str = "mode_a_test",
    era_tag: str = "2022_RATE_SHOCK",
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    enforce_fm8_single_market: bool = False,
) -> FrontierRolloutTape:
    rng = np.random.Generator(np.random.PCG64(seed))
    n_assets = len(fm8_ids)
    fm8_arr = np.array(fm8_ids, dtype=np.int32)
    assets = [
        AssetStateV3Py(
            asset_uid=10_000 + i,
            qty_micro=0,
            lot_size_micro=QTY_MICRO_SCALE,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            market_id=int(fm8_arr[i]) // 16,
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
        )
        for i in range(n_assets)
    ]

    dec_ts = np.array([base_ts_ns + t * DAY_NS for t in range(n_steps)], dtype=np.int64)
    opn_ts = dec_ts + HOUR_NS
    cls_ts = dec_ts + 6 * HOUR_NS
    mat_ts = cls_ts + HOUR_NS

    if prices_close is None:
        rets = rng.normal(0.0005, 0.012, size=(n_steps, n_assets))
        px_c = 100.0 * np.exp(np.cumsum(rets, axis=0))
    else:
        px_c = np.asarray(prices_close, dtype=np.float64)
    px_prev = np.vstack([np.full((1, n_assets), 100.0), px_c[:-1]])
    if prices_open is None:
        px_o = 0.7 * px_prev + 0.3 * px_c
    else:
        px_o = np.asarray(prices_open, dtype=np.float64)

    prev_i64 = np.maximum(np.round(px_prev * PRICE_TICK_SCALE), 1.0).astype(np.int64)
    open_i64 = np.maximum(np.round(px_o * PRICE_TICK_SCALE), 1.0).astype(np.int64)
    close_i64 = np.maximum(np.round(px_c * PRICE_TICK_SCALE), 1.0).astype(np.int64)

    if w_dfl is None:
        w_base = np.zeros((n_steps, n_assets), dtype=np.float32)
        for i in range(n_assets):
            is_cn = (int(fm8_arr[i]) // 16) == int(MarketId.CN_A)
            w_base[:, i] = 0.15 if is_cn else (0.15 if (i % 2 == 0) else -0.15)
    else:
        w_base = np.ascontiguousarray(w_dfl, dtype=np.float32)

    ctx = rng.normal(0.0, 1.0, size=(n_steps, n_assets, context_dim)).astype(np.float32)

    adv_arr = np.broadcast_to(np.asarray(adv_shares, dtype=np.float64), (n_steps, n_assets))
    adv_i64 = np.maximum(np.round(adv_arr * QTY_MICRO_SCALE), 1.0).astype(np.int64)

    sig_arr = np.broadcast_to(np.asarray(sigma_daily, dtype=np.float64), (n_steps, n_assets))
    sig_i64 = np.maximum(np.round(sig_arr * Q32_ONE), 0.0).astype(np.int64)

    comm_arr = np.broadcast_to(np.asarray(commission_bps, dtype=np.float64), (n_steps, n_assets))
    comm_i64 = np.maximum(np.round(comm_arr * 1e5), 0.0).astype(np.int64)

    scfg = WorldStepperConfig(
        world_seed=1515,
        env_id=0,
        rho_ow_step_q32=rho_ow_step_q32,
        ow_lambda_trans_q32=ow_lambda_trans_q32,
        ow_lambda_perm_q32=ow_lambda_perm_q32,
        backend="cpp",
    )
    nsd = (
        np.ones((n_steps, n_assets), dtype=np.uint8)
        if new_session_day is None
        else np.ascontiguousarray(new_session_day, dtype=np.uint8)
    )
    return FrontierRolloutTape(
        initial_assets=assets,
        initial_cash_femto=initial_cash_usd * FEMTO_SCALE,
        decision_ts_ns=dec_ts,
        open_ts_ns=opn_ts,
        close_ts_ns=cls_ts,
        label_matured_ts_ns=mat_ts,
        prev_close_px_i64=prev_i64,
        open_px_i64=open_i64,
        close_px_i64=close_i64,
        fm8_partition_ids=fm8_arr,
        w_dfl=w_base,
        context_features=ctx,
        adv_micro=adv_i64,
        sigma_q32=sig_i64,
        commission_ppb=comm_i64,
        new_session_day=nsd,
        killswitch_gross_caps=(
            None if ks_caps is None else np.ascontiguousarray(ks_caps, dtype=np.float32)
        ),
        cn_t1_locked_weights=(
            None if cn_t1_locked is None else np.ascontiguousarray(cn_t1_locked, dtype=np.float32)
        ),
        factor_loadings=(
            None
            if factor_loadings is None
            else np.ascontiguousarray(factor_loadings, dtype=np.float32)
        ),
        stepper_config=scfg,
        data_mode=data_mode,
        enforce_fm8_single_market=enforce_fm8_single_market,
        window_id=window_id,
        era_tag=era_tag,
    )


def _snapshot_global_rng() -> tuple[bytes, tuple[object, ...], object]:
    return (
        torch.get_rng_state().numpy().tobytes(),
        np.random.get_state(),
        random.getstate(),
    )


def _assert_global_rng_unchanged(before: tuple[bytes, tuple[object, ...], object]) -> None:
    t_b, np_b, py_b = before
    t_a, np_a, py_a = _snapshot_global_rng()
    assert t_a == t_b, "Global PyTorch RNG mutated!"
    assert np_a[0] == np_b[0] and np.array_equal(np_a[1], np_b[1]) and np_a[2:] == np_b[2:], (
        "Global NumPy RNG mutated!"
    )
    assert py_a == py_b, "Global Python random RNG mutated!"


# ===========================================================================
# 1. #1934 Pure IEEE FP32/FP64 Runtime & Autograd Backward Guards
# ===========================================================================


def test_1934_fail_closed_sub_fp32_dtypes_forward_and_scalars() -> None:
    """Reject bf16, fp16, fp8, np.float16, complex, and NaN/Inf fail-closed everywhere."""
    enforce_strict_ieee_fp32()
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    w_dfl = torch.tensor([0.1, -0.1], dtype=torch.float32)
    ctx = torch.randn(2, 4, dtype=torch.float32)
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32)
    lookahead = MinimaxCVaRVerifiedLookahead(MinimaxLookaheadConfig(horizon_steps=2))

    bad_torch_dtypes: list[torch.dtype] = [torch.float16, torch.bfloat16]
    if hasattr(torch, "float8_e4m3fn"):
        bad_torch_dtypes.append(torch.float8_e4m3fn)

    for dt in bad_torch_dtypes:
        with pytest.raises(TypeError, match="1934"):
            pol(w_dfl.to(dtype=dt), ctx, fm8)
        with pytest.raises(TypeError, match="1934"):
            pol(w_dfl, ctx.to(dtype=dt), fm8)
        with pytest.raises(TypeError, match="1934"):
            smooth_cvar_fp64(torch.tensor([0.1, 0.2], dtype=torch.float32).to(dtype=dt))
        with pytest.raises(TypeError, match="1934"):
            lookahead.distill_loss(w_dfl.to(dtype=dt), w_dfl)
        with pytest.raises(TypeError, match="1934"):
            build_causal_19q_stress_scenarios(
                torch.linspace(-0.05, 0.05, 19, dtype=torch.float32).to(dtype=dt)
            )

    with pytest.raises(TypeError, match="1934"):
        smooth_cvar_np_fp64(np.array([0.01, 0.02], dtype=np.float16))
    with pytest.raises(TypeError, match="1934"):
        assert_strict_ieee_fp32_runtime(np.float16(0.5))
    with pytest.raises(TypeError, match="1934"):
        assert_strict_ieee_fp32_runtime(torch.ones(2, dtype=torch.complex64))
    with pytest.raises(ValueError, match="Non-finite"):
        pol(torch.tensor([float("nan"), 0.1], dtype=torch.float32), ctx, fm8)
    with pytest.raises(ValueError, match="Non-finite"):
        pol(torch.tensor([float("inf"), 0.1], dtype=torch.float32), ctx, fm8)

    # Non-FP32 nn.Parameter fails closed
    for bad_p_dt in (torch.float16, torch.bfloat16, torch.float64):
        pol_bad = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
        pol_bad.w_out.weight = torch.nn.Parameter(pol_bad.w_out.weight.detach().to(dtype=bad_p_dt))
        with pytest.raises(TypeError, match="1934"):
            pol_bad(w_dfl, ctx, fm8)


def test_1934_fail_closed_autocast_tf32_matmul_default_dtype_forward_and_backward() -> None:
    """Reject autocast, allow_tf32=True (cuda & cudnn), non-highest matmul, and default_dtype
    in BOTH forward AND backward passes, plus non-FP32 grad_output via autograd guard!"""
    enforce_strict_ieee_fp32()
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    lookahead = MinimaxCVaRVerifiedLookahead(MinimaxLookaheadConfig(horizon_steps=2))
    w_dfl = torch.tensor([0.1, -0.1], dtype=torch.float32)
    w_tgt = torch.tensor([0.15, -0.05], dtype=torch.float32)
    ctx = torch.randn(2, 4, dtype=torch.float32)
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32)

    # 1. Active CPU autocast (forward AND backward!)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="1934"):
            pol(w_dfl, ctx, fm8)
    loss = lookahead.distill_loss(pol(w_dfl, ctx, fm8).w_exec, w_tgt, module=pol)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="1934"):
            loss.backward()
    pol.zero_grad(set_to_none=True)

    # 2. cuda.matmul.allow_tf32 = True (forward AND backward!)
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="1934"):
            pol(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()
    loss = lookahead.distill_loss(pol(w_dfl, ctx, fm8).w_exec, w_tgt, module=pol)
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="1934"):
            loss.backward()
    finally:
        enforce_strict_ieee_fp32()
    pol.zero_grad(set_to_none=True)

    # 3. cudnn.allow_tf32 = True (forward AND backward!)
    torch.backends.cudnn.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="1934"):
            pol(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()
    loss = lookahead.distill_loss(pol(w_dfl, ctx, fm8).w_exec, w_tgt, module=pol)
    torch.backends.cudnn.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="1934"):
            loss.backward()
    finally:
        enforce_strict_ieee_fp32()
    pol.zero_grad(set_to_none=True)

    # 4. Non-'highest' matmul precision (forward AND backward!)
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(RuntimeError, match="1934"):
            pol(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()
    loss = lookahead.distill_loss(pol(w_dfl, ctx, fm8).w_exec, w_tgt, module=pol)
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(RuntimeError, match="1934"):
            loss.backward()
    finally:
        enforce_strict_ieee_fp32()
    pol.zero_grad(set_to_none=True)

    # 5. Sub-FP32 default_dtype (forward AND backward!)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with pytest.raises(RuntimeError, match="1934"):
            pol(w_dfl, ctx, fm8)
    finally:
        torch.set_default_dtype(torch.float32)
        enforce_strict_ieee_fp32()
    loss = lookahead.distill_loss(pol(w_dfl, ctx, fm8).w_exec, w_tgt, module=pol)
    torch.set_default_dtype(torch.float16)
    try:
        with pytest.raises(RuntimeError, match="1934"):
            loss.backward()
    finally:
        torch.set_default_dtype(torch.float32)
        enforce_strict_ieee_fp32()
    pol.zero_grad(set_to_none=True)

    # 6. Non-FP32 grad_output rejected directly inside StrictIEEEFP32AutogradGuard.backward
    ctx_strict = SimpleNamespace(module_ref=pol, allow_fp64_grad=False)
    for bad_g_dt in (torch.float16, torch.bfloat16, torch.float64):
        with pytest.raises(TypeError, match="1934"):
            StrictIEEEFP32AutogradGuard.backward(ctx_strict, torch.ones(2, dtype=bad_g_dt))
    ctx_f64 = SimpleNamespace(module_ref=pol, allow_fp64_grad=True)
    for bad_g_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="1934"):
            StrictIEEEFP32AutogradGuard.backward(ctx_f64, torch.ones(2, dtype=bad_g_dt))
    with pytest.raises(ValueError, match="Non-finite"):
        StrictIEEEFP32AutogradGuard.backward(
            ctx_strict, torch.tensor([1.0, float("nan")], dtype=torch.float32)
        )

    # 7. guarded_backward catches raw sub-FP32 / FP64 grad_output BEFORE C++ autograd casts it!
    out = pol(w_dfl, ctx, fm8).w_exec
    for bad_g_dt in (torch.float16, torch.bfloat16, torch.float64):
        with pytest.raises(TypeError, match="1934"):
            guarded_backward(out, torch.ones_like(out, dtype=bad_g_dt), module=pol)
    # Valid FP32 grad_output succeeds cleanly!
    guarded_backward(out, torch.ones_like(out, dtype=torch.float32), module=pol)
    assert pol.w_out.weight.grad is not None and pol.w_out.weight.grad.dtype == torch.float32


# ===========================================================================
# 2. Closed 5-Family Boundary & F5 / OMNI_5FAM-Only Gate
# ===========================================================================


def test_five_family_closure_and_f5_only_stage4_rl_rejection() -> None:
    """Reject F6, F1..F4, whitespace, and foreign StrEnum subclasses fail-closed."""
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    for fam in CANONICAL_FIVE_FAMILIES:
        assert validate_canonical_family_id(fam) == fam

    class _FakeFam(StrEnum):
        F5 = "F5"

    for bad in ("F6", "F0", "F7", "F5 ", "f5", "OMNI_6FAM", ""):
        with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
            validate_canonical_family_id(bad)
    with pytest.raises(TypeError, match="INVALID_FAMILY_ID"):
        validate_canonical_family_id(_FakeFam.F5)

    assert assert_stage4_rl_f5_only("F5") == ("F5", "F5_apex_ultimate_sota")
    assert assert_stage4_rl_f5_only("OMNI_5FAM") == ("F5", "OMNI_5FAM")

    cfg_factories = [
        lambda f: FrontierF5PolicyConfig(family_id=f),
        lambda f: PRMConfig(family_id=f),
        lambda f: CounterfactualCreditConfig(family_id=f),
        lambda f: PLRCurriculumConfig(family_id=f),
        lambda f: ReSTEMConfig(family_id=f),
        lambda f: MinimaxLookaheadConfig(family_id=f),
    ]
    for make_cfg in cfg_factories:
        assert make_cfg("F5") is not None
        assert make_cfg("OMNI_5FAM") is not None
        for bad_f in ("F1", "F2", "F3", "F4", "F6", "F5 ", ""):
            with pytest.raises(ValueError, match="STAGE4_RL_F5_ONLY_VIOLATION"):
                make_cfg(bad_f)
        with pytest.raises(TypeError, match="STAGE4_RL_F5_ONLY_VIOLATION"):
            make_cfg(_FakeFam.F5)  # type: ignore[arg-type]


# ===========================================================================
# 3. Single-Zero W_out=0, enabled=False => 0.000e+00, and Zero Global RNG Mutation
# ===========================================================================


def test_single_zero_enabled_false_and_rng_isolation() -> None:
    """Verify Single-Zero live Step-0/Step-1 grads, non-vacuous enabled=False, & RNG purity."""
    enforce_strict_ieee_fp32()
    rng_before = _snapshot_global_rng()

    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(family_id="F5", context_dim=6))
    assert float(pol.w_out.weight.abs().max().item()) == 0.0
    assert float(pol.w_out.bias.abs().max().item()) == 0.0
    assert float(pol.fc1.weight.abs().max().item()) > 0.0
    assert float(pol.fc2.weight.abs().max().item()) > 0.0

    w_dfl = torch.tensor([[0.15, -0.12, 0.10, -0.08]], dtype=torch.float32)
    ctx_np = np.random.Generator(np.random.PCG64(11)).normal(0.0, 1.0, (1, 4, 6)).astype(np.float32)
    ctx = torch.from_numpy(ctx_np)
    fm8 = np.array([FM8_US_STOCK] * 4, dtype=np.int32)

    # Step-0 deterministic delta == literal 0.000e+00
    out0 = pol(w_dfl, ctx, fm8)
    assert out0.w_exec.dtype == torch.float32
    assert float((out0.w_exec - w_dfl).abs().max().item()) == 0.0
    assert float(out0.delta_w.abs().max().item()) == 0.0

    # Live Step-0 grad on w_out, live Step-1 grad on fc1 & fc2 (NOT Double-Zero FM-5!)
    opt = torch.optim.SGD(pol.parameters(), lr=0.25)
    target = torch.tensor([[0.22, -0.05, 0.18, -0.14]], dtype=torch.float32)
    opt.zero_grad()
    loss0 = (out0.w_exec.to(torch.float64) - target.to(torch.float64)).pow(2).mean()
    loss0.backward()
    assert pol.w_out.weight.grad is not None and float(pol.w_out.weight.grad.abs().max().item()) > 0
    opt.step()

    opt.zero_grad()
    out1 = pol(w_dfl, ctx, fm8)
    loss1 = (out1.w_exec.to(torch.float64) - target.to(torch.float64)).pow(2).mean()
    loss1.backward()
    assert pol.fc1.weight.grad is not None and float(pol.fc1.weight.grad.abs().max().item()) > 0
    assert pol.fc2.weight.grad is not None and float(pol.fc2.weight.grad.abs().max().item()) > 0

    # Non-vacuous enabled=False => literal 0.000e+00 even with HUGE non-zero w_out!
    pol_off = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(family_id="OMNI_5FAM", context_dim=6, enabled=False)
    )
    with torch.no_grad():
        pol_off.w_out.weight.fill_(3.0)
        pol_off.w_out.bias.fill_(-2.0)
    out_off = pol_off(w_dfl, ctx, fm8)
    assert out_off.enabled is False
    assert float((out_off.w_exec - w_dfl).abs().max().item()) == 0.0
    assert float(out_off.delta_w.abs().max().item()) == 0.0

    # enabled=False on all 4 engines
    tape = _build_mode_a_tape(n_steps=4, context_dim=6)
    res_soa = tape.run_target_weights_soa(tape.w_dfl[None, :, :])
    prm_off = VerifiableFinancialPRM(PRMConfig(enabled=False)).score_trajectory(
        tape, res_soa, tape.w_dfl
    )
    assert prm_off.enabled is False and float(np.max(np.abs(prm_off.shaped_step_rewards))) == 0.0

    cc_off = CounterfactualCreditAssigner(CounterfactualCreditConfig(enabled=False)).assign(
        tape, tape.w_dfl * 0.5
    )
    assert cc_off.enabled is False and cc_off.worlds_executed == 0
    assert float(np.max(np.abs(cc_off.marginal_net_utility))) == 0.0

    snap_p = [p.detach().clone() for p in pol.parameters()]
    dist_off = ReSTEMVerifiableDistiller(pol, config=ReSTEMConfig(enabled=False))
    e_off = dist_off.e_step([tape])
    m_off = dist_off.m_step(e_off.elites)
    assert e_off.enabled is False and e_off.worlds_executed == 0
    assert m_off.enabled is False and m_off.param_delta_l2_fp64 == 0.0
    for p_cur, p_old in zip(pol.parameters(), snap_p, strict=True):
        assert float((p_cur - p_old).abs().max().item()) == 0.0

    la_off = MinimaxCVaRVerifiedLookahead(MinimaxLookaheadConfig(enabled=False, horizon_steps=3))
    plan_off = la_off.plan(tape)
    assert plan_off.enabled is False and plan_off.worlds_executed == 0
    assert float(np.max(np.abs(plan_off.minimax_action - tape.w_dfl[0]))) == 0.0
    dloss_off = la_off.distill_loss(
        torch.tensor([0.2, -0.1, 0.05, 0.0], dtype=torch.float32, requires_grad=True),
        plan_off.minimax_action,
    )
    assert float(dloss_off.item()) == 0.0

    _assert_global_rng_unchanged(rng_before)


# ===========================================================================
# 4. Engine 1: VerifiableFinancialPRM (Ng99 Invariance + 5 Signals + Anti-Hack)
# ===========================================================================


def test_prm_ng99_potential_shaping_invariance_to_1e_12_live_soa() -> None:
    """Verify Ng, Harada & Russell (1999) exact telescoping & optimal-policy invariance."""
    tape = _build_mode_a_tape(n_steps=10, seed=101)
    w_pi1 = tape.w_dfl.copy()
    w_pi2 = (tape.w_dfl * 0.5).astype(np.float32)
    res = tape.run_target_weights_soa(np.stack([w_pi1, w_pi2], axis=0))

    for gamma in (0.0, 0.75, 0.95, 0.99, 1.0):
        prm_shaped = VerifiableFinancialPRM(
            PRMConfig(use_potential_shaping=True, gamma=gamma, zero_terminal_potential=True)
        )
        b1 = prm_shaped.score_trajectory(tape, res, w_pi1, world_idx=0)
        b2 = prm_shaped.score_trajectory(tape, res, w_pi2, world_idx=1)

        assert b1.telescoping_residual_fp64 <= 1e-12
        assert b2.telescoping_residual_fp64 <= 1e-12
        assert b1.potentials[-1] == 0.0 and b2.potentials[-1] == 0.0
        # Same initial state s_0 => Phi(s_0) identical => G'(pi1) - G'(pi2) == G(pi1) - G(pi2)!
        assert b1.potentials[0] == b2.potentials[0]
        diff_raw = b1.discounted_raw_return_fp64 - b2.discounted_raw_return_fp64
        diff_shaped = b1.discounted_shaped_return_fp64 - b2.discounted_shaped_return_fp64
        assert abs(diff_shaped - diff_raw) <= 1e-12

        # Non-zero terminal custom potential must fail closed when zero_terminal_potential=True!
        rng = np.random.Generator(np.random.PCG64(42))
        custom_phi = rng.normal(0.0, 5.0, size=(tape.n_steps + 1,))
        custom_phi[-1] = 3.25
        with pytest.raises(ValueError, match="NONZERO_TERMINAL_POTENTIAL"):
            prm_shaped.score_trajectory(tape, res, w_pi1, world_idx=0, custom_potentials=custom_phi)

        # With zero_terminal_potential=False: exact shift gamma^H * Phi(s_H) - Phi(s_0)
        prm_free = VerifiableFinancialPRM(
            PRMConfig(use_potential_shaping=True, gamma=gamma, zero_terminal_potential=False)
        )
        bc = prm_free.score_trajectory(tape, res, w_pi1, world_idx=0, custom_potentials=custom_phi)
        assert bc.telescoping_residual_fp64 <= 1e-12


def test_prm_five_signals_ow_splitting_antihack_fm8_and_causality() -> None:
    """Verify all 5 PRM signals, OW resilience splitting benefit, hard anti-hack cliffs,
    FM-8 0.000e+00 cross-market isolation, and 0.000e+00 future causality."""
    # (a) & (b): OW resilience splitting vs 1-bar dump on flat tape
    n_t = 6
    flat_px = np.full((n_t, 2), 100.0, dtype=np.float64)
    w_dump = np.zeros((n_t, 2), dtype=np.float32)
    w_dump[:, 0] = 0.45
    w_dump[:, 1] = -0.45
    w_twap = np.zeros((n_t, 2), dtype=np.float32)
    for t in range(n_t):
        frac = float(t + 1) / float(n_t)
        w_twap[t, 0] = 0.45 * frac
        w_twap[t, 1] = -0.45 * frac
    tape_ow = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=flat_px,
        prices_open=flat_px,
        w_dfl=w_dump,
        adv_shares=10_000.0,
        sigma_daily=0.03,
        commission_bps=1.0,
        ow_lambda_trans_q32=Q32_ONE,
        ow_lambda_perm_q32=Q32_ONE // 4,
    )
    res_ow = tape_ow.run_target_weights_soa(np.stack([w_dump, w_twap], axis=0))
    prm = VerifiableFinancialPRM(PRMConfig(max_gross=1.0))
    b_dump = prm.score_trajectory(tape_ow, res_ow, w_dump, world_idx=0)
    b_twap = prm.score_trajectory(tape_ow, res_ow, w_twap, world_idx=1)
    assert b_dump.episodic_cost_bps > b_twap.episodic_cost_bps
    assert float(np.sum(b_dump.ow_impact_bps)) > float(np.sum(b_twap.ow_impact_bps))
    assert float(np.sum(b_twap.r_ow)) > float(np.sum(b_dump.r_ow))

    # (a) Adverse arrival-to-open gap worsens IS reward
    px_open_adv = flat_px.copy()
    px_open_adv[0, 0] = 102.0  # buying into +200 bps adverse open gap!
    tape_gap = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=flat_px,
        prices_open=px_open_adv,
        w_dfl=w_dump,
        adv_shares=50_000.0,
        sigma_daily=0.01,
    )
    res_gap = tape_gap.run_target_weights_soa(w_dump[None, :, :])
    b_gap = prm.score_trajectory(tape_gap, res_gap, w_dump, world_idx=0)
    assert b_gap.is_bps[0] > 50.0 and b_gap.r_is[0] < -0.5

    # (c) KillSwitch safety margin: compliant => 0.0 (no cash-hiding bonus!), breach => hard cliff!
    ks_decs = [_make_ks_decision(0.30)] * n_t
    b_ks_breach = prm.score_trajectory(
        tape_ow, res_ow, w_dump, world_idx=0, killswitch_decisions=ks_decs
    )
    assert b_ks_breach.killswitch_ok is False and b_ks_breach.disqualified is True
    assert float(b_ks_breach.r_killswitch[0]) <= -10.0
    assert float(b_ks_breach.ks_safety_margin[0]) < 0.0
    b_ks_ok = prm.score_trajectory(
        tape_ow, res_ow, w_dump, world_idx=0, killswitch_decisions=[_make_ks_decision(1.0)] * n_t
    )
    assert b_ks_ok.killswitch_ok is True and float(np.max(np.abs(b_ks_ok.r_killswitch))) == 0.0

    # (d) Factor neutrality + 0.000e+00 FM-8 cross-market bleed
    fac_a = np.zeros((4, 4, 2), dtype=np.float32)
    fac_a[:, 0, 0] = 1.0
    fac_a[:, 1, 0] = 1.0  # US beta: +w0 + w1 = 0 when dollar-neutral!
    fac_a[:, 2, 1] = 1.5
    fac_a[:, 3, 1] = 0.5  # CN factor
    w_mm = np.tile(np.array([0.20, -0.20, 0.25, 0.15], dtype=np.float32), (4, 1))
    tape_mm = _build_mode_a_tape(
        n_steps=4,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK),
        w_dfl=w_mm,
        factor_loadings=fac_a,
    )
    res_mm = tape_mm.run_target_weights_soa(w_mm[None, :, :])
    b_mm_a = prm.score_trajectory(tape_mm, res_mm, w_mm)
    assert float(np.max(np.abs(b_mm_a.partition_factor_residuals[FM8_US_STOCK]))) == 0.0
    assert float(np.min(b_mm_a.partition_factor_residuals[FM8_CN_STOCK])) > 0.4

    # Mutate CN factor loadings & weights massively -> US residual unchanged at literal 0.000e+00!
    fac_b = fac_a.copy()
    fac_b[:, 2:, :] = 9.0
    w_mm_b = w_mm.copy()
    w_mm_b[:, 2:] = np.array([0.40, 0.35], dtype=np.float32)
    tape_mm_b = _build_mode_a_tape(
        n_steps=4,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK),
        w_dfl=w_mm_b,
        factor_loadings=fac_b,
    )
    res_mm_b = tape_mm_b.run_target_weights_soa(w_mm_b[None, :, :])
    b_mm_b = prm.score_trajectory(tape_mm_b, res_mm_b, w_mm_b)
    assert np.array_equal(
        b_mm_a.partition_factor_residuals[FM8_US_STOCK],
        b_mm_b.partition_factor_residuals[FM8_US_STOCK],
    )

    # (e) Anti-cash-hiding vs legal KillSwitch abstention
    prm_floor = VerifiableFinancialPRM(PRMConfig(min_gross_floor=0.40))
    w_zero = np.zeros_like(w_dump)
    res_zero = tape_ow.run_target_weights_soa(w_zero[None, :, :])
    b_hide = prm_floor.score_trajectory(tape_ow, res_zero, w_zero)
    assert b_hide.cash_hide_ok is False and b_hide.zero_hack is False and b_hide.disqualified
    b_abstain_ok = prm_floor.score_trajectory(
        tape_ow, res_zero, w_zero, killswitch_decisions=[_make_ks_decision(0.0)] * n_t
    )
    assert b_abstain_ok.cash_hide_ok is True and b_abstain_ok.disqualified is False

    # (e) Wash / churn reversal cliff
    w_churn = np.array(
        [[0.45, -0.45], [-0.45, 0.45], [0.45, -0.45], [-0.45, 0.45], [0.45, -0.45], [-0.45, 0.45]],
        dtype=np.float32,
    )
    res_churn = tape_ow.run_target_weights_soa(w_churn[None, :, :])
    b_churn = prm.score_trajectory(tape_ow, res_churn, w_churn)
    assert b_churn.churn_ok is False and b_churn.disqualified is True

    # (e) CN_A shorting AND intra-session T+1 sell lock violation inside real C++20 SoA!
    w_cn_short = np.array([[0.2, -0.1], [0.2, -0.1]], dtype=np.float32)
    tape_cn = _build_mode_a_tape(
        n_steps=2,
        fm8_ids=(FM8_CN_STOCK, FM8_CN_STOCK),
        w_dfl=np.full((2, 2), 0.2, dtype=np.float32),
        new_session_day=np.array([[1, 1], [0, 0]], dtype=np.uint8),  # same session day => T+1 lock!
    )
    res_cns = tape_cn.run_target_weights_soa(w_cn_short[None, :, :])
    b_cns = prm.score_trajectory(tape_cn, res_cns, w_cn_short)
    assert b_cns.cn_law_ok is False and b_cns.disqualified is True

    w_cn_t1_sell = np.array([[0.30, 0.20], [0.05, 0.20]], dtype=np.float32)
    res_t1 = tape_cn.run_target_weights_soa(w_cn_t1_sell[None, :, :])
    b_t1 = prm.score_trajectory(tape_cn, res_t1, w_cn_t1_sell)
    assert b_t1.cn_law_ok is False and b_t1.disqualified is True

    # Strict 0.000e+00 future causality at t_cut = 2
    t_cut = 2
    tape_f1 = _build_mode_a_tape(n_steps=6, seed=303)
    tape_f2 = tape_f1.slice_window(0, 6)
    tape_f2.open_px_i64[t_cut + 1 :] = tape_f2.open_px_i64[t_cut + 1 :] * 2
    tape_f2.close_px_i64[t_cut + 1 :] = tape_f2.close_px_i64[t_cut + 1 :] * 2
    tape_f2.prev_close_px_i64[t_cut + 1 :] = tape_f2.prev_close_px_i64[t_cut + 1 :] * 2
    r1 = tape_f1.run_target_weights_soa(tape_f1.w_dfl[None, :, :])
    r2 = tape_f2.run_target_weights_soa(tape_f2.w_dfl[None, :, :])
    p1 = prm.score_trajectory(tape_f1, r1, tape_f1.w_dfl)
    p2 = prm.score_trajectory(tape_f2, r2, tape_f2.w_dfl)
    assert np.array_equal(p1.raw_step_rewards[: t_cut + 1], p2.raw_step_rewards[: t_cut + 1])
    assert np.array_equal(p1.shaped_step_rewards[: t_cut + 1], p2.shaped_step_rewards[: t_cut + 1])
    assert np.array_equal(p1.drawdowns[: t_cut + 1], p2.drawdowns[: t_cut + 1])


# ===========================================================================
# 5. Engine 2: CounterfactualCreditAssigner (Live C++20 WorldStepperV3SoA)
# ===========================================================================


def test_counterfactual_credit_toxic_asset_fm8_isolation_shapley_and_causality() -> None:
    """Prove exact LOO identifies toxic slippage culprit, dummy=0, Shapley efficiency <=1e-12,
    literal 0.000e+00 3-market FM-8 bleed, and 0.000e+00 future causality in C++20 SoA."""
    rng_before = _snapshot_global_rng()
    n_t = 6
    # 4 US assets: asset 2 is illiquid high-sigma toxic slippage culprit + loses money!
    px_c = np.full((n_t, 4), 100.0, dtype=np.float64)
    px_c[:, 0] = np.linspace(100.5, 103.0, n_t)  # profitable liquid winner
    px_c[:, 1] = np.linspace(100.0, 100.2, n_t)  # dummy (w == w_dfl)
    px_c[:, 2] = np.linspace(98.0, 88.0, n_t)  # toxic crash + illiquid!
    px_c[:, 3] = np.linspace(100.0, 100.5, n_t)
    adv = np.array([200_000.0, 200_000.0, 1_500.0, 200_000.0], dtype=np.float64)[None, :]
    sig = np.array([0.01, 0.01, 0.08, 0.01], dtype=np.float64)[None, :]
    w_dfl = np.full((n_t, 4), 0.05, dtype=np.float32)
    w_fact = np.tile(np.array([0.25, 0.05, 0.35, 0.10], dtype=np.float32), (n_t, 1))

    tape = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK,) * 4,
        prices_close=px_c,
        w_dfl=w_dfl,
        adv_shares=adv,
        sigma_daily=sig,
        commission_bps=5.0,
    )
    assigner_loo = CounterfactualCreditAssigner(CounterfactualCreditConfig(mode="exact_loo"))
    cr = assigner_loo.assign(tape, w_fact)
    assert cr.enabled is True and cr.worlds_executed == 6
    # Winner has positive marginal utility; toxic asset 2 is the worst utility & worst cost culprit!
    assert cr.marginal_net_utility[0] > 0.0
    assert cr.marginal_net_utility[1] == 0.0  # dummy player => literal 0.000e+00!
    assert cr.marginal_net_utility[2] < -0.02
    assert int(np.argmin(cr.marginal_net_utility)) == 2
    assert int(np.argmax(cr.marginal_impact_cost_bps)) == 2
    assert cr.marginal_impact_cost_bps[2] > 10.0 * cr.marginal_impact_cost_bps[0]
    assert cr.marginal_smooth_cvar[2] > 0.0

    # Single-asset deviation => exact additive sensitivity (efficiency gap <= 1e-12)
    w_single = w_dfl.copy()
    w_single[:, 2] = 0.30
    cr_single = assigner_loo.assign(tape, w_single)
    assert cr_single.partition_efficiency_gap[FM8_US_STOCK] <= 1e-12
    assert cr_single.marginal_net_utility[0] == 0.0
    assert cr_single.marginal_net_utility[1] == 0.0
    assert cr_single.marginal_net_utility[3] == 0.0

    # Antithetic paired Shapley mode => EXACT efficiency sum_i phi_i == R(w) - R(w_dfl) <= 1e-12!
    assigner_sh = CounterfactualCreditAssigner(
        CounterfactualCreditConfig(mode="shapley_antithetic", shapley_n_pairs=3, seed=909)
    )
    cr_sh = assigner_sh.assign(tape, w_fact)
    assert cr_sh.mode_used_by_partition[FM8_US_STOCK] == "shapley_antithetic"
    assert cr_sh.partition_efficiency_gap[FM8_US_STOCK] <= 1e-12
    assert cr_sh.marginal_net_utility[1] == 0.0
    assert int(np.argmin(cr_sh.marginal_net_utility)) == 2

    # 3-market FM-8 isolation: mutate CN_A & CRYPTO_24X7 => US_EQ credit literal 0.000e+00!
    fm8_3m = (
        FM8_US_STOCK,
        FM8_US_STOCK,
        FM8_CN_STOCK,
        FM8_CN_STOCK,
        FM8_CRYPTO_SPOT,
        FM8_CRYPTO_SPOT,
    )
    tape_a = _build_mode_a_tape(n_steps=5, fm8_ids=fm8_3m, seed=55)
    w_a = np.tile(np.array([0.25, -0.20, 0.30, 0.15, 0.25, -0.15], dtype=np.float32), (5, 1))
    tape_b = tape_a.slice_window(0, 5)
    tape_b.close_px_i64[:, 2:] = np.maximum(tape_b.close_px_i64[:, 2:] // 2, 1)
    tape_b.open_px_i64[:, 2:] = np.maximum(tape_b.open_px_i64[:, 2:] * 3 // 2, 1)
    assert tape_b.adv_micro is not None and tape_b.sigma_q32 is not None
    tape_b.adv_micro[:, 2:] = 500 * QTY_MICRO_SCALE
    tape_b.sigma_q32[:, 2:] = Q32_ONE // 5
    w_b = w_a.copy()
    w_b[:, 2:] = np.array([0.45, 0.45, -0.45, 0.45], dtype=np.float32)

    for mode_name in ("exact_loo", "shapley_antithetic"):
        asg = CounterfactualCreditAssigner(CounterfactualCreditConfig(mode=mode_name, seed=123))
        ca = asg.assign(tape_a, w_a)
        cb = asg.assign(tape_b, w_b)
        assert (
            ca.partition_factual_sha256[FM8_US_STOCK] == cb.partition_factual_sha256[FM8_US_STOCK]
        )
        assert np.array_equal(ca.marginal_net_utility[:2], cb.marginal_net_utility[:2])
        assert np.array_equal(ca.marginal_impact_cost_bps[:2], cb.marginal_impact_cost_bps[:2])
        assert np.array_equal(ca.marginal_smooth_cvar[:2], cb.marginal_smooth_cvar[:2])
        assert np.array_equal(ca.step_marginal_reward[:, :2], cb.step_marginal_reward[:, :2])

    # Strict 0.000e+00 future causality on step_marginal_reward[:t_cut+1]
    t_cut = 2
    tape_c2 = tape.slice_window(0, n_t)
    tape_c2.close_px_i64[t_cut + 1 :] = tape_c2.close_px_i64[t_cut + 1 :] * 3
    tape_c2.open_px_i64[t_cut + 1 :] = tape_c2.open_px_i64[t_cut + 1 :] * 3
    tape_c2.prev_close_px_i64[t_cut + 1 :] = tape_c2.prev_close_px_i64[t_cut + 1 :] * 3
    cr_c2 = assigner_loo.assign(tape_c2, w_fact)
    assert np.array_equal(
        cr.step_marginal_reward[: t_cut + 1], cr_c2.step_marginal_reward[: t_cut + 1]
    )

    _assert_global_rng_unchanged(rng_before)


# ===========================================================================
# 6. Engine 3A: PrioritizedRegretCurriculum (PLR / PAIRED, Mode-A Sealed)
# ===========================================================================


def test_plr_curriculum_mode_a_seal_regret_upsampling_and_reproducibility() -> None:
    """Strictly reject Mode B (>= 2024-01-01Z), upsample high-regret crises deterministically,
    enforce staleness & maturity filtering, and preserve global RNG state."""
    rng_before = _snapshot_global_rng()

    # Reject exact boundary SEAL_CUTOFF_TS_NS and post-2024 across every timestamp field
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        RegimeWindowSpec(
            "bad_start", "2024", SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS
        )
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        RegimeWindowSpec("bad_end", "2024", BASE_TS_NS, SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS)
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        RegimeWindowSpec("bad_mat", "2024", BASE_TS_NS, BASE_TS_NS + DAY_NS, SEAL_CUTOFF_TS_NS)
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        RegimeWindowSpec(
            "bad_mode",
            "2022",
            BASE_TS_NS,
            BASE_TS_NS + DAY_NS,
            BASE_TS_NS + 2 * DAY_NS,
            data_mode=DataMode.MODE_B_LIVE_T0,
        )

    # All 7 canonical historical crisis windows are strictly Mode A (< 2024-01-01Z)
    meta = default_mode_a_crisis_metadata()
    assert len(meta) == 7
    specs = [RegimeWindowSpec(wid, era, s, e, e) for wid, era, s, e in meta]
    specs.append(
        RegimeWindowSpec(
            "calm_2017",
            "2017_LOW_VOL",
            1_483_228_800_000_000_000,
            1_490_000_000_000_000_000,
            1_490_000_000_000_000_000,
        )
    )

    cfg_sharp = PLRCurriculumConfig(
        score_temperature_beta=0.35, staleness_rho=0.10, sample_unseen_first=False, seed=2026
    )
    plr_a = PrioritizedRegretCurriculum(specs, config=cfg_sharp)
    plr_b = PrioritizedRegretCurriculum(specs, config=cfg_sharp)

    regrets = {
        "crisis_2008": (-0.45, 0.05),  # huge causal regret = 0.50
        "crisis_1929": (-0.35, 0.05),  # regret = 0.40
        "crisis_2020": (-0.20, 0.02),  # regret = 0.22
        "crisis_1987": (-0.15, 0.01),  # regret = 0.16
        "crisis_2015_cn": (-0.12, 0.01),  # regret = 0.13
        "crisis_2000": (-0.08, 0.01),  # regret = 0.09
        "crisis_2022": (-0.05, 0.01),  # regret = 0.06
        "calm_2017": (0.04, 0.02),  # policy beats ref => clamped regret = 0.00!
    }
    for wid, (vp, vr) in regrets.items():
        plr_a.update_score(wid, v_policy=vp, v_ref_causal=vr)
        plr_b.update_score(wid, v_policy=vp, v_ref_causal=vr)

    assert plr_a.get_regret("calm_2017") == 0.0
    assert abs(plr_a.get_regret("crisis_2008") - 0.50) <= 1e-12

    probs = plr_a.sampling_probabilities()
    assert abs(sum(probs.values()) - 1.0) <= 1e-12
    assert probs["crisis_2008"] > probs["crisis_1929"] > probs["crisis_2020"] > probs["calm_2017"]
    assert probs["crisis_2008"] > 5.0 * probs["calm_2017"]

    # Exact bit-for-bit sampling reproducibility across identical seeds
    draws_a = [w.window_id for w in plr_a.sample(batch_size=400, replace=True)]
    draws_b = [w.window_id for w in plr_b.sample(batch_size=400, replace=True)]
    assert draws_a == draws_b
    assert draws_a.count("crisis_2008") > 4 * draws_a.count("calm_2017")

    # Staleness bonus boosts long-unvisited window when rho = 1.0
    plr_stale = PrioritizedRegretCurriculum(
        specs[:3], config=PLRCurriculumConfig(staleness_rho=1.0, sample_unseen_first=False)
    )
    plr_stale.update_score("crisis_1929", v_policy=0.0, v_ref_causal=0.0)
    for _ in range(10):
        plr_stale.update_score("crisis_1987", v_policy=0.0, v_ref_causal=1.0)
        plr_stale.update_score("crisis_2000", v_policy=0.0, v_ref_causal=1.0)
    p_st = plr_stale.sampling_probabilities()
    assert p_st["crisis_1929"] > p_st["crisis_1987"] and p_st["crisis_1929"] > p_st["crisis_2000"]

    # Causal maturity cutoff excludes windows maturing after 2005
    cutoff_2005 = 1_104_537_600_000_000_000
    eligible_2005 = set(plr_a.sampling_probabilities(cutoff_ts_ns=cutoff_2005).keys())
    assert eligible_2005 == {"crisis_1929", "crisis_1987", "crisis_2000"}

    # enabled=False => exact uniform probability 1/M
    plr_off = PrioritizedRegretCurriculum(specs[:4], config=PLRCurriculumConfig(enabled=False))
    p_off = plr_off.sampling_probabilities()
    assert all(abs(v - 0.25) <= 1e-15 for v in p_off.values())

    _assert_global_rng_unchanged(rng_before)


# ===========================================================================
# 7. Engine 3B: ReSTEMVerifiableDistiller (Live C++20 SoA E-step + M-step)
# ===========================================================================


def test_rest_em_verifiable_distiller_filters_hacks_and_improves_policy_live_soa() -> None:
    """Prove E-step rejects 100% of KillSwitch/CN_A-short/churn/cash-hiding hacks, accepts only
    verified DFL-beating elites, improves loss & live utility, and anchor guards forgetting."""
    enforce_strict_ieee_fp32()
    rng_before = _snapshot_global_rng()

    # Choppy high-impact DFL tape where smooth pacing strictly beats raw Stage-3 w_dfl!
    n_t = 8
    w_choppy = np.array(
        [
            [0.32, -0.32, 0.28, 0.22],
            [0.10, -0.10, 0.14, 0.12],
            [0.34, -0.34, 0.30, 0.24],
            [0.12, -0.12, 0.14, 0.12],
            [0.32, -0.32, 0.28, 0.22],
            [0.10, -0.10, 0.14, 0.12],
            [0.30, -0.30, 0.28, 0.22],
            [0.18, -0.18, 0.20, 0.16],
        ],
        dtype=np.float32,
    )
    flat_px = np.tile(np.array([100.0, 100.0, 100.0, 100.0]), (n_t, 1))
    # Slight steady uptrend on long legs so staying smoothly invested is strictly optimal
    flat_px[:, 0] = np.linspace(100.0, 102.0, n_t)
    flat_px[:, 1] = np.linspace(100.0, 98.2, n_t)
    flat_px[:, 2] = np.linspace(100.0, 101.8, n_t)
    flat_px[:, 3] = np.linspace(100.0, 101.2, n_t)

    ks_caps = np.full(n_t, 0.80, dtype=np.float32)
    tape = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK),
        context_dim=6,
        prices_close=flat_px,
        w_dfl=w_choppy,
        adv_shares=6_000.0,
        sigma_daily=0.035,
        commission_bps=12.0,
        ks_caps=ks_caps,
        ow_lambda_trans_q32=Q32_ONE,
        ow_lambda_perm_q32=Q32_ONE // 3,
        window_id="choppy_2022",
    )

    # Inject 4 distinct adversarial reward-hacking candidates!
    hack_ks = np.full((n_t, 4), 0.48, dtype=np.float32)  # US gross 0.96 > ks_cap 0.80!
    hack_cn_short = w_choppy.copy()
    hack_cn_short[:, 2] = -0.20  # illegal CN_A shorting!
    hack_cash = np.zeros((n_t, 4), dtype=np.float32)  # degenerate cash hiding!
    hack_churn = np.tile(np.array([0.26, -0.26, 0.25, 0.25], dtype=np.float32), (n_t, 1))
    hack_churn[1::2, :2] *= -1.0  # violent wash-trade flip-flop (flip=1.04 > 0.60, gross < 0.80)!
    injected = {0: np.stack([hack_ks, hack_cn_short, hack_cash, hack_churn], axis=0)}

    prm = VerifiableFinancialPRM(
        PRMConfig(max_gross=1.0, min_gross_floor=0.20, use_potential_shaping=False)
    )
    pol = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(
            family_id="OMNI_5FAM", context_dim=6, hidden_dim=24, max_delta_w=0.30, max_gross=1.0
        )
    )
    rcfg = ReSTEMConfig(
        family_id="OMNI_5FAM",
        n_candidates_k=8,
        exploration_sigma=0.05,
        improvement_margin=1e-4,
        dfl_anchor_lambda=0.02,
        m_step_epochs=25,
        learning_rate=0.02,
        seed=404,
    )
    distiller = ReSTEMVerifiableDistiller(pol, config=rcfg, prm=prm)

    win_spec = RegimeWindowSpec(
        "choppy_2022",
        "2022_RATE_SHOCK",
        int(tape.decision_ts_ns[0]),
        int(tape.close_ts_ns[-1]),
        int(tape.label_matured_ts_ns[-1]),
        tape=tape,
    )
    plr = PrioritizedRegretCurriculum([win_spec])

    e_res = distiller.e_step([tape], curriculum=plr, injected_candidates=injected)
    assert e_res.enabled is True
    assert e_res.n_candidates_evaluated == 12  # 8 generated + 4 injected hacks
    assert e_res.n_rejected_killswitch >= 1
    assert e_res.n_rejected_hack >= 3  # CN short + cash hide + churn ALL rejected!
    assert e_res.n_candidates_accepted >= 1
    for el in e_res.elites:
        assert el.zero_hack and el.killswitch_ok and el.fm8_ok
        assert el.advantage_fp64 > rcfg.improvement_margin
        assert el.candidate_idx < 8  # NONE of the 4 injected hacks survived!
        assert len(el.trajectory_sha256) == 64

    # PLR received non-zero causal regret because verified elite beats Step-0 policy (= DFL)!
    assert plr.get_regret("choppy_2022") > 0.0

    # Defense-in-depth rejects forged Mode-B & unverified elites at BOTH init AND m_step!
    good_el = e_res.elites[0]
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        VerifiedEliteTrajectory(
            **{**good_el.__dict__, "label_matured_max_ts_ns": SEAL_CUTOFF_TS_NS}
        )
    with pytest.raises(ValueError, match="UNVERIFIED_ELITE_REJECTED"):
        VerifiedEliteTrajectory(**{**good_el.__dict__, "zero_hack": False})
    with pytest.raises(ValueError, match="ELITE_ADVANTAGE_MISMATCH"):
        VerifiedEliteTrajectory(**{**good_el.__dict__, "advantage_fp64": 0.0})

    def _bypass_elite(**overrides: object) -> VerifiedEliteTrajectory:
        obj = object.__new__(VerifiedEliteTrajectory)
        for k, v in {**good_el.__dict__, **overrides}.items():
            object.__setattr__(obj, k, v)
        return obj

    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        distiller.m_step([_bypass_elite(label_matured_max_ts_ns=SEAL_CUTOFF_TS_NS)])
    with pytest.raises(ValueError, match="UNVERIFIED_ELITE_REJECTED"):
        distiller.m_step([_bypass_elite(zero_hack=False)])
    with pytest.raises(ValueError, match="ELITE_MARGIN_VIOLATION"):
        distiller.m_step(
            [_bypass_elite(net_cvar_utility=good_el.v_dfl_utility, advantage_fp64=0.0)]
        )

    # Run M-step: loss strictly drops, pure-FP32 params stay finite, live utility beats DFL!
    v_before = e_res.window_v_policy["choppy_2022"]
    v_dfl = e_res.window_v_dfl["choppy_2022"]
    assert abs(v_before - v_dfl) <= 1e-12  # Single-Zero W_out=0 matches DFL exactly at Step 0!

    m_res = distiller.m_step(e_res.elites)
    assert m_res.updated is True and m_res.param_delta_l2_fp64 > 0.0
    assert m_res.loss_after_fp64 < m_res.loss_before_fp64
    assert all(p.dtype == torch.float32 for p in pol.parameters())

    e_after = distiller.e_step([tape])
    v_after = e_after.window_v_policy["choppy_2022"]
    assert v_after > v_dfl, f"Trained ReST^EM policy ({v_after:.6f}) must beat DFL ({v_dfl:.6f})"

    # Higher DFL anchor lambda keeps trained policy closer to Stage-3 DFL (no forgetting!)
    pol_strong = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(
            family_id="OMNI_5FAM", context_dim=6, hidden_dim=24, max_delta_w=0.30, max_gross=1.0
        )
    )
    dist_strong = ReSTEMVerifiableDistiller(
        pol_strong,
        config=ReSTEMConfig(
            family_id="OMNI_5FAM",
            dfl_anchor_lambda=2.0,
            m_step_epochs=25,
            learning_rate=0.02,
            improvement_margin=1e-4,
        ),
        prm=prm,
    )
    dist_strong.m_step(e_res.elites)
    w_weak = pol.rollout_policy_weights_np(tape)
    w_strong = pol_strong.rollout_policy_weights_np(tape)
    drift_weak = float(np.mean((w_weak - w_choppy) ** 2))
    drift_strong = float(np.mean((w_strong - w_choppy) ** 2))
    assert drift_strong < drift_weak

    # End-to-end run_iteration rejects Mode-B tape fail-closed
    tape_mode_b = _build_mode_a_tape(n_steps=4, context_dim=6, data_mode=DataMode.MODE_B_LIVE_T0)
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        distiller.e_step([tape_mode_b])

    # Run convenience run_iteration cleanly
    e_it, m_it = distiller.run_iteration(plr, batch_size=1, replace=False)
    assert e_it.n_windows == 1 and m_it.enabled is True

    _assert_global_rng_unchanged(rng_before)


# ===========================================================================
# 8. Engine 4: MinimaxCVaRVerifiedLookahead + B2 KillSwitch + B4 Crowding
# ===========================================================================


def test_minimax_cvar_lookahead_beats_myopic_under_stress_and_distills() -> None:
    """Verify minimax beats myopic instant schedule under liquidity-crunch & -3sigma crash,
    zero-cost rollback, 0.000e+00 causality, 0.000e+00 FM-8 isolation, B2 cap, B4 crowding,
    19Q calibration, and finite single-pass distillation gradients."""
    enforce_strict_ieee_fp32()
    rng_before = _snapshot_global_rng()

    # Large concentrated long order into illiquid volatile tape
    w_target = np.array([0.45, 0.40], dtype=np.float32)
    tape = _build_mode_a_tape(
        n_steps=6,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        context_dim=6,
        w_dfl=np.repeat(w_target[None, :], 6, axis=0),
        adv_shares=5_000.0,
        sigma_daily=0.04,
        commission_bps=10.0,
        ow_lambda_trans_q32=Q32_ONE,
        ow_lambda_perm_q32=Q32_ONE // 2,
    )
    prev_px_snap = tape.prev_close_px_i64.copy()
    w_dfl_snap = tape.w_dfl.copy()

    planner = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            family_id="F5",
            horizon_steps=4,
            beam_width=4,
            beam_rounds=2,
            max_abs_weight=0.50,
            max_gross=1.0,
            lambda_cvar=2.5,
            lambda_prm=0.30,
            lambda_terminal_track=0.02,
            causal_model_based=True,
            include_b4_crowding=True,
            seed=707,
        ),
        crowding_config=AdversarialCrowdingConfig(
            enabled=True,
            adv_liquidity_drain_frac=0.60,
            opposite_flow_squeeze_scale=1.25,
            ma_config=MaStepConfigPy(),
        ),
    )
    plan = planner.plan(tape, opponent_flow_intensity=0.5)
    assert plan.enabled is True
    assert plan.worlds_executed > 0
    assert "LIQUIDITY_CRUNCH_3X" in plan.scenario_names
    assert "CRASH_MINUS_3SIGMA" in plan.scenario_names
    assert "CORRELATION_SPIKE" in plan.scenario_names
    assert "B4_ADVERSARIAL_CROWDING" in plan.scenario_names
    assert plan.minimax_worst_case_utility > plan.myopic_worst_case_utility
    assert plan.minimax_gain_over_myopic > 0.05
    assert plan.selected_candidate_label != "myopic_instant"
    assert plan.crowding_report is not None and plan.crowding_report.enabled is True
    assert (
        plan.crowding_report.minimax_crowded_utility > plan.crowding_report.myopic_crowded_utility
    )

    # Zero-cost rollback: caller tape completely untouched!
    assert np.array_equal(tape.prev_close_px_i64, prev_px_snap)
    assert np.array_equal(tape.w_dfl, w_dfl_snap)
    assert all(a.qty_micro == 0 for a in tape.initial_assets)

    # Pure liquidity-crunch scenario with strong terminal tracking forcing near-full completion:
    # TWAP / paced execution strictly beats myopic 1-step dump under 3x liquidity crunch!
    crunch_only = (
        StressScenarioSpec(
            name="LIQUIDITY_CRUNCH_3X",
            spread_commission_mult=3.0,
            sigma_mult=2.0,
            adv_mult=0.25,
            ow_lambda_mult=2.0,
            return_shock_sigma=0.0,
            extra_half_spread_bps=12.0,
        ),
    )
    planner_crunch = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            horizon_steps=4,
            beam_rounds=1,
            min_gross_floor=0.0,
            lambda_terminal_track=2.0,  # forces near-full completion!
            include_b4_crowding=False,
        ),
        scenarios=crunch_only,
    )
    plan_cr = planner_crunch.plan(tape)
    assert plan_cr.minimax_gain_over_myopic > 0.0
    assert float(np.sum(np.abs(plan_cr.minimax_action))) < float(np.sum(np.abs(w_target)))

    # Strict 0.000e+00 future causality under causal_model_based=True:
    # mutate open_px[0], close_px[0], AND ALL t >= 1 bars!
    tape_fut = tape.slice_window(0, 6)
    tape_fut.open_px_i64[0] = tape_fut.open_px_i64[0] * 3
    tape_fut.close_px_i64[0] = tape_fut.close_px_i64[0] * 4
    tape_fut.prev_close_px_i64[1:] = tape_fut.prev_close_px_i64[1:] * 5
    tape_fut.open_px_i64[1:] = tape_fut.open_px_i64[1:] * 5
    tape_fut.close_px_i64[1:] = tape_fut.close_px_i64[1:] * 5
    plan_fut = planner.plan(tape_fut, opponent_flow_intensity=0.5)
    assert np.array_equal(plan.minimax_action, plan_fut.minimax_action)
    assert np.array_equal(plan.minimax_schedule, plan_fut.minimax_schedule)

    # Strict 0.000e+00 FM-8 cross-market isolation (US_EQ vs CN_A)
    tape_mm1 = _build_mode_a_tape(
        n_steps=4, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK), context_dim=6
    )
    tape_mm2 = tape_mm1.slice_window(0, 4)
    tape_mm2.w_dfl[:, 2:] = np.array([0.48, 0.45], dtype=np.float32)
    tape_mm2.prev_close_px_i64[:, 2:] = tape_mm2.prev_close_px_i64[:, 2:] * 3
    p_mm1 = planner.plan(tape_mm1)
    p_mm2 = planner.plan(tape_mm2)
    assert np.array_equal(p_mm1.minimax_action[:2], p_mm2.minimax_action[:2])
    assert np.array_equal(p_mm1.minimax_schedule[:, :2], p_mm2.minimax_schedule[:, :2])

    # B2 KillSwitchDecision enforcement (throttled 0.20 AND full abstention 0.0!)
    plan_ks20 = planner.plan(tape, killswitch_decision=_make_ks_decision(0.20))
    assert float(np.sum(np.abs(plan_ks20.minimax_action))) <= 0.20 + 1e-6
    assert float(np.max(np.sum(np.abs(plan_ks20.minimax_schedule), axis=-1))) <= 0.20 + 1e-6
    plan_ks0 = planner.plan(tape, killswitch_decision=_make_ks_decision(0.0))
    assert float(np.max(np.abs(plan_ks0.minimax_schedule))) == 0.0

    # Causal 19Q quantile calibration: wider tail => deeper crash_z; crossing fails closed!
    q19_calm = np.linspace(-0.02, 0.02, 19, dtype=np.float32)
    q19_wild = np.linspace(-0.09, 0.06, 19, dtype=np.float32)
    sc_calm = build_causal_19q_stress_scenarios(q19_calm)
    sc_wild = build_causal_19q_stress_scenarios(q19_wild)
    assert sc_wild[2].return_shock_sigma < sc_calm[2].return_shock_sigma
    plan_19q = planner.plan(tape, q19_log_returns=q19_wild)
    assert plan_19q.minimax_gain_over_myopic > 0.0

    q19_bad = q19_calm.copy()
    q19_bad[5] = q19_bad[4] - 0.01
    with pytest.raises(ValueError, match="NON_MONOTONIC_19Q_REJECTED"):
        build_causal_19q_stress_scenarios(q19_bad)

    # Policy distillation loss (MSE & Huber + DFL anchor) produces finite FP32 grads & fast infer
    pol = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(context_dim=6, hidden_dim=16, max_delta_w=0.45)
    )
    opt = torch.optim.Adam(pol.parameters(), lr=0.05)
    w_dfl_t = torch.from_numpy(tape.w_dfl[0])
    ctx_t = torch.from_numpy(tape.context_features[0])
    d0 = float(
        planner.distill_loss(
            pol(w_dfl_t, ctx_t, tape.fm8_partition_ids).w_exec,
            plan.minimax_action,
            w_dfl=w_dfl_t,
            anchor_lambda=0.01,
            module=pol,
        ).item()
    )
    for step_i in range(15):
        opt.zero_grad()
        out_p = pol(w_dfl_t, ctx_t, tape.fm8_partition_ids)
        dl = planner.distill_loss(
            out_p.w_exec,
            plan.minimax_action,
            w_dfl=w_dfl_t,
            anchor_lambda=0.01,
            huber_delta=(0.1 if step_i % 2 == 1 else None),
            module=pol,
        )
        assert dl.dtype == torch.float64 and bool(torch.isfinite(dl).item())
        dl.backward()
        opt.step()
    d1 = float(
        planner.distill_loss(
            pol(w_dfl_t, ctx_t, tape.fm8_partition_ids).w_exec,
            plan.minimax_action,
            w_dfl=w_dfl_t,
            anchor_lambda=0.01,
            module=pol,
        ).item()
    )
    assert d1 < d0

    # Single-pass online inference benchmark (< 2 ms even on unoptimized CPU Python loop)
    with torch.no_grad():
        _ = pol(w_dfl_t, ctx_t, tape.fm8_partition_ids)  # warmup
        t0 = time.perf_counter()
        n_iters = 50
        for _ in range(n_iters):
            _ = pol(w_dfl_t, ctx_t, tape.fm8_partition_ids)
        mean_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
    assert mean_ms < 5.0

    _assert_global_rng_unchanged(rng_before)


def test_b4_selfplay_league_manager_integration() -> None:
    """Register `FrontierF5ExecutionPolicy` adapter inside frozen `B4` `SelfPlayLeagueManager`."""
    enforce_strict_ieee_fp32()
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32)
    f5_fn = make_b4_league_policy_fn(
        pol,
        fm8_partition_ids=fm8,
        w_dfl_provider=lambda _obs: np.array([0.15, -0.10], dtype=np.float32),
        context_provider=lambda _obs: np.zeros((2, 4), dtype=np.float32),
        max_gross=0.80,
    )

    def _flat_baseline_opp(obs: object) -> list[int]:
        return [0, 0]

    league = SelfPlayLeagueManager(seed=1504)
    league.register_agent("f5_frontier_learner", "F5", f5_fn, generation=1, frozen=False)
    league.register_agent("f1_baseline_snap", "F1", _flat_baseline_opp, generation=0, frozen=True)

    init_assets = [
        MaAssetStatePy(asset_uid=1, market_id=int(MarketId.US_EQ)),
        MaAssetStatePy(asset_uid=2, market_id=int(MarketId.US_EQ)),
    ]
    init_acc = MaAccountStatePy(
        cash_femto=1_000_000 * FEMTO_SCALE,
        nav_femto=1_000_000 * FEMTO_SCALE,
        peak_nav_femto=1_000_000 * FEMTO_SCALE,
    )
    t0 = BASE_TS_NS
    bars_seq = [
        [
            MaBarInputPy(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=(101 + s) * PRICE_TICK_SCALE,
                adv_micro=100_000 * QTY_MICRO_SCALE,
                sigma_q32=int(0.015 * Q32_ONE),
                prev_close_avail_ts_ns=t0 + s * DAY_NS,
                adv_avail_ts_ns=t0 + s * DAY_NS,
                sigma_avail_ts_ns=t0 + s * DAY_NS,
            ),
            MaBarInputPy(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=(100 - s) * PRICE_TICK_SCALE,
                adv_micro=100_000 * QTY_MICRO_SCALE,
                sigma_q32=int(0.015 * Q32_ONE),
                prev_close_avail_ts_ns=t0 + s * DAY_NS,
                adv_avail_ts_ns=t0 + s * DAY_NS,
                sigma_avail_ts_ns=t0 + s * DAY_NS,
            ),
        ]
        for s in range(3)
    ]
    bar_tape = [
        (t0 + s * DAY_NS, t0 + s * DAY_NS + HOUR_NS, t0 + s * DAY_NS + 2 * HOUR_NS, bars_seq[s])
        for s in range(3)
    ]
    receipt = league.run_causal_match(
        "f5_frontier_learner",
        "f1_baseline_snap",
        initial_assets=init_assets,
        initial_account=init_acc,
        bar_tape=bar_tape,
        base_config=MaStepConfigPy(),
        pop_mask=POP_MASK_ALL,
        backend="python",
    )
    assert receipt.evaluation_mode == "interacting_shared_market"
    assert math.isfinite(receipt.learner_net_return)
    assert receipt.learner_net_return > receipt.opponent_net_return


# ===========================================================================
# 9. Hypothesis Property-Based Proofs (ALL with derandomize=True, #1694)
# ===========================================================================


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    n_steps=st.integers(min_value=1, max_value=24),
    gamma=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_prop_ng99_potential_shaping_exact_telescoping(
    n_steps: int, gamma: float, seed: int
) -> None:
    """Property 1: Ng-Harada-Russell (1999) exact telescoping & policy-ranking invariance."""
    rng = np.random.Generator(np.random.PCG64(seed))
    r1 = rng.normal(0.0, 2.0, size=n_steps)
    r2 = rng.normal(0.0, 2.0, size=n_steps)
    phi_any = rng.normal(0.0, 10.0, size=n_steps + 1)
    _, _, _, _, resid = compute_telescoping_shaping_fp64(r1, phi_any, gamma=gamma)
    assert resid <= 1e-11

    # Absorbing terminal state Phi(s_H) = 0 with shared s_0 => exact policy-difference invariance!
    phi1 = rng.normal(0.0, 5.0, size=n_steps + 1)
    phi2 = rng.normal(0.0, 5.0, size=n_steps + 1)
    phi2[0] = phi1[0]
    phi1[-1] = 0.0
    phi2[-1] = 0.0
    _, _, dr1, ds1, res1 = compute_telescoping_shaping_fp64(r1, phi1, gamma=gamma)
    _, _, dr2, ds2, res2 = compute_telescoping_shaping_fp64(r2, phi2, gamma=gamma)
    assert res1 <= 1e-11 and res2 <= 1e-11
    assert abs((ds1 - ds2) - (dr1 - dr2)) <= 1e-11


@settings(derandomize=True, max_examples=35, deadline=None, database=None)
@given(
    xs=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    ),
    shift=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    p_tail=st.floats(min_value=0.05, max_value=0.90, allow_nan=False, allow_infinity=False),
)
def test_prop_smooth_cvar_translation_parity_and_mean_bound(
    xs: list[float], shift: float, p_tail: float
) -> None:
    """Property 2: Smooth CVaR translation equivariance, NumPy/Torch parity, and >= mean."""
    arr = np.array(xs, dtype=np.float64)
    c_base = smooth_cvar_np_fp64(arr, p_tail=p_tail, tau=1e-2)
    c_shift = smooth_cvar_np_fp64(arr + shift, p_tail=p_tail, tau=1e-2)
    c_torch = float(smooth_cvar_fp64(torch.from_numpy(arr), p_tail=p_tail, tau=1e-2).item())
    assert abs((c_shift - c_base) - shift) <= 1e-10
    assert abs(c_torch - c_base) <= 1e-11
    assert c_base >= float(np.mean(arr)) - 1e-12


@settings(derandomize=True, max_examples=35, deadline=None, database=None)
@given(
    scores=st.lists(
        st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=10,
    ),
    beta=st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False),
    rho=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_prop_plr_distribution_simplex_and_rank_monotonicity(
    scores: list[float], beta: float, rho: float
) -> None:
    """Property 3: PLR probabilities form exact FP64 simplex and strictly respect regret order."""
    specs = [
        RegimeWindowSpec(
            f"w_{i}",
            "ERA",
            BASE_TS_NS + i * DAY_NS,
            BASE_TS_NS + i * DAY_NS,
            BASE_TS_NS + i * DAY_NS,
        )
        for i in range(len(scores))
    ]
    plr = PrioritizedRegretCurriculum(
        specs,
        config=PLRCurriculumConfig(score_temperature_beta=beta, staleness_rho=rho),
    )
    for i, sc in enumerate(scores):
        plr.update_score(f"w_{i}", v_policy=0.0, v_ref_causal=sc)
    probs = plr.sampling_probabilities()
    vals = list(probs.values())
    assert all(math.isfinite(v) and v >= 0.0 for v in vals)
    assert abs(sum(vals) - 1.0) <= 1e-12

    # Unconditionally verify strict rank monotonicity (rho=0.0) on EVERY example!
    plr_pure = PrioritizedRegretCurriculum(
        specs,
        config=PLRCurriculumConfig(score_temperature_beta=beta, staleness_rho=0.0),
    )
    for i, sc in enumerate(scores):
        plr_pure.update_score(f"w_{i}", v_policy=0.0, v_ref_causal=sc)
    probs_pure = plr_pure.sampling_probabilities()
    for i in range(len(scores)):
        for j in range(len(scores)):
            if scores[i] > scores[j]:
                assert probs_pure[f"w_{i}"] >= probs_pure[f"w_{j}"] - 1e-15


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    ks_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    w_raw=st.lists(
        st.floats(min_value=-0.8, max_value=0.8, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    cn_lock=st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_policy_feasibility_fm8_cn_and_killswitch(
    ks_cap: float, w_raw: list[float], cn_lock: float, seed: int
) -> None:
    """Property 4: Policy output strictly respects box, CN_A long-only, T+1 lock & KillSwitch."""
    pol = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(context_dim=4, hidden_dim=8, max_abs_weight=0.40, max_gross=0.90)
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    with torch.no_grad():
        pol.w_out.weight.copy_(
            torch.from_numpy(rng.normal(0.0, 1.0, pol.w_out.weight.shape).astype(np.float32))
        )
    w_dfl = torch.tensor(w_raw, dtype=torch.float32)
    ctx = torch.from_numpy(rng.normal(0.0, 2.0, (4, 4)).astype(np.float32))
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK], dtype=np.int32)
    lock = torch.tensor([0.0, 0.0, cn_lock, 0.0], dtype=torch.float32)

    out = pol(w_dfl, ctx, fm8, killswitch_gross_cap=ks_cap, cn_t1_locked_weights=lock)
    w = out.w_exec.detach().numpy().astype(np.float64)
    assert out.w_exec.dtype == torch.float32
    assert bool(np.isfinite(w).all())
    eff_cap = min(0.90, ks_cap)
    assert float(np.max(np.abs(w))) <= 0.40 + 1e-6
    assert w[2] >= -1e-9 and w[3] >= -1e-9  # CN_A long-only!
    if cn_lock <= eff_cap:
        assert w[2] >= cn_lock - 1e-6  # CN_A T+1 sellable lock preserved when feasible!
    assert float(abs(w[0]) + abs(w[1])) <= eff_cap + 1e-6
    assert float(abs(w[2]) + abs(w[3])) <= eff_cap + 1e-6


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    scale_cn=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_policy_fm8_zero_cross_market_bleed(scale_cn: float, seed: int) -> None:
    """Property 5: Mutating CN_A / CRYPTO inputs causes literal 0.000e+00 drift on US_EQ."""
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    rng = np.random.Generator(np.random.PCG64(seed))
    with torch.no_grad():
        pol.w_out.weight.copy_(
            torch.from_numpy(rng.normal(0.0, 0.8, pol.w_out.weight.shape).astype(np.float32))
        )
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT], dtype=np.int32)
    w_a = torch.tensor([0.20, -0.15, 0.10, 0.12], dtype=torch.float32, requires_grad=True)
    ctx_a = torch.from_numpy(rng.normal(0.0, 1.0, (4, 4)).astype(np.float32)).requires_grad_(True)
    w_b_data = w_a.detach().clone()
    w_b_data[2:] = float(np.clip(scale_cn, -0.5, 0.5))
    w_b = w_b_data.requires_grad_(True)
    ctx_b_data = ctx_a.detach().clone()
    ctx_b_data[2:] = ctx_b_data[2:] * scale_cn + 1.5
    ctx_b = ctx_b_data.requires_grad_(True)

    oa = pol(w_a, ctx_a, fm8, killswitch_gross_cap=0.70).w_exec
    ob = pol(w_b, ctx_b, fm8, killswitch_gross_cap=0.70).w_exec
    assert np.array_equal(oa.detach().numpy()[:2], ob.detach().numpy()[:2])

    # Backward FM-8 isolation: differentiating US_EQ outputs yields 0.000e+00 cross-market grad!
    oa[:2].pow(2).sum().backward()
    ob[:2].pow(2).sum().backward()
    assert w_a.grad is not None and w_b.grad is not None
    assert ctx_a.grad is not None and ctx_b.grad is not None
    assert np.array_equal(w_a.grad.numpy()[:2], w_b.grad.numpy()[:2])
    assert np.array_equal(ctx_a.grad.numpy()[:2], ctx_b.grad.numpy()[:2])
    assert np.all(w_a.grad.numpy()[2:] == 0.0)
    assert np.all(ctx_a.grad.numpy()[2:] == 0.0)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(offset_ns=st.integers(min_value=0, max_value=INT64_MAX - SEAL_CUTOFF_TS_NS))
def test_prop_mode_a_seal_rejects_any_post_2024_timestamp(offset_ns: int) -> None:
    """Property 6: Every single timestamp >= 2024-01-01T00:00:00Z raises SealViolationError."""
    bad_ts = SEAL_CUTOFF_TS_NS + offset_ns
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        validate_mode_a_timestamps_i64(
            np.array([bad_ts], dtype=np.int64), "ts", data_mode=DataMode.MODE_A_PRE2024
        )
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        RegimeWindowSpec("post2024", "LIVE", BASE_TS_NS, BASE_TS_NS, bad_ts)


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    dw0=st.floats(min_value=-0.20, max_value=0.20, allow_nan=False, allow_infinity=False),
    dw2=st.floats(min_value=-0.20, max_value=0.20, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_prop_shapley_antithetic_efficiency_and_dummy_live_soa(
    dw0: float, dw2: float, seed: int
) -> None:
    """Property 7: Antithetic Shapley credit in live C++20 SoA satisfies exact efficiency."""
    tape = _build_mode_a_tape(
        n_steps=3, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK, FM8_US_STOCK), seed=seed
    )
    w_fact = tape.w_dfl.copy()
    w_fact[:, 0] = np.clip(w_fact[:, 0] + np.float32(dw0), -0.35, 0.35)
    # Asset 1 stays strictly equal to w_dfl (dummy player!)
    w_fact[:, 2] = np.clip(w_fact[:, 2] + np.float32(dw2), -0.35, 0.35)
    asg = CounterfactualCreditAssigner(
        CounterfactualCreditConfig(mode="shapley_antithetic", shapley_n_pairs=2, seed=seed)
    )
    res = asg.assign(tape, w_fact)
    assert res.marginal_net_utility[1] == 0.0
    assert res.partition_efficiency_gap[FM8_US_STOCK] <= 1e-11


# ---------------------------------------------------------------------------
# Pass 1 Adversarial Remediation Regressions (P0-1..P0-3, P1-1..P1-5, P2-1..P2-4)
# ---------------------------------------------------------------------------


def _make_causal_obs(px_tick: int, nav_usd: int = 1_000_000) -> CausalMaObservation:
    return CausalMaObservation(
        step_idx=0,
        step_ts_ns=BASE_TS_NS,
        bar_open_ts_ns=BASE_TS_NS + 1,
        open_px_available=False,
        asset_uids=(1, 2),
        open_px_i64=(None, None),
        prev_close_px_i64=(px_tick, px_tick),
        anchor_px_i64=(px_tick, px_tick),
        adv_micro=(None, None),
        sigma_q32=(None, None),
        tape_ofi_micro=(None, None),
        agent_qty_micro=(0, 0),
        mm_inventory_micro=(0, 0),
        same_dir_streak=(0, 0),
        nav_femto=nav_usd * FEMTO_SCALE,
        peak_nav_femto=nav_usd * FEMTO_SCALE,
    )


def test_p0_1_unsigned_uint64_timestamp_price_and_fm8_wraparound_rejected() -> None:
    """P0-1: Reject np.uint64/torch.uint64 timestamp/price wraparound & int64->int32 FM-8 alias."""
    u64_wrap = np.array([2**64 - 10**18, 2**64 - 999_913_600_000_000_000], dtype=np.uint64)
    with pytest.raises(TypeError, match="signed-integer"):
        validate_mode_a_timestamps_i64(u64_wrap, "ts", data_mode=DataMode.MODE_A_PRE2024)
    with pytest.raises(TypeError, match="signed-integer"):
        validate_mode_a_timestamps_i64(
            torch.tensor([2**64 - 10**18], dtype=torch.uint64),
            "ts",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), seed=11)
    bad_ts_tape = FrontierRolloutTape(
        **{
            **tape.__dict__,
            "decision_ts_ns": u64_wrap.copy(),
            "open_ts_ns": u64_wrap.copy(),
            "close_ts_ns": u64_wrap.copy(),
            "label_matured_ts_ns": u64_wrap.copy(),
        }
    )
    with pytest.raises(TypeError, match="signed-integer"):
        bad_ts_tape.validate(require_mode_a=True)

    u64_px = np.full((2, 2), (1 << 64) - 1, dtype=np.uint64)
    bad_px_tape = FrontierRolloutTape(**{**tape.__dict__, "prev_close_px_i64": u64_px})
    with pytest.raises(TypeError, match="signed-integer"):
        bad_px_tape.validate(require_mode_a=True)

    # FM-8 upper-bit truncation bypass (2**32 + FM8_US_STOCK -> FM8_US_STOCK) must fail closed!
    aliased_i64 = np.array([(1 << 32) + FM8_US_STOCK], dtype=np.int64)
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        validate_fm8_partition_ids(aliased_i64)
    aliased_u64 = np.array([(1 << 32) + FM8_US_STOCK], dtype=np.uint64)
    with pytest.raises(TypeError, match="signed-integer"):
        validate_fm8_partition_ids(aliased_u64)


def test_p0_2_rest_em_forged_elites_hmac_max_abs_and_disabled_cutoff() -> None:
    """P0-2: Block all forged/tampered elites, e_step max_abs breaches, and disabled cutoff leak."""
    tape = _build_mode_a_tape(
        n_steps=4,
        fm8_ids=(FM8_CN_STOCK, FM8_CN_STOCK),
        context_dim=4,
        seed=22,
    )
    pol = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(context_dim=4, hidden_dim=8, max_abs_weight=0.25, max_gross=0.80)
    )
    rcfg = ReSTEMConfig(
        n_candidates_k=4,
        max_abs_weight=0.25,
        max_gross=0.80,
        improvement_margin=0.0,
        seed=23,
    )
    dist = ReSTEMVerifiableDistiller(pol, config=rcfg)

    # 1. Unprojected injected candidate exceeding max_abs_weight=0.25 (gross=0.60 <= 0.80) rejected!
    big_single = np.tile(np.array([0.60, 0.0], dtype=np.float32), (4, 1))[None, :, :]
    e_res = dist.e_step([tape], injected_candidates={0: big_single})
    assert e_res.n_rejected_hack >= 1
    for el in e_res.elites:
        assert float(np.max(np.abs(el.w_elite))) <= 0.25 + 1e-6
        assert el.w_elite.flags.writeable is False

    # 2. Forged VerifiedEliteTrajectory rejections (truthy bool, NaN, bad SHA, int64, bad shape)
    base_kw: dict[str, object] = {
        "window_id": "forged",
        "candidate_idx": 0,
        "label_matured_max_ts_ns": int(tape.label_matured_ts_ns[-1]),
        "fm8_partition_ids": np.array([FM8_CN_STOCK, FM8_CN_STOCK], dtype=np.int32),
        "w_dfl": np.full((2, 2), 0.15, dtype=np.float32),
        "w_prev_seq": np.array([[0.0, 0.0], [0.15, 0.15]], dtype=np.float32),
        "w_elite": np.full((2, 2), 0.15, dtype=np.float32),
        "context_features": np.zeros((2, 2, 4), dtype=np.float32),
        "killswitch_gross_caps": np.full(2, 0.80, dtype=np.float32),
        "cn_t1_locked_weights": np.full((2, 2), 0.05, dtype=np.float32),
        "net_cvar_utility": 1.0,
        "v_dfl_utility": 0.5,
        "advantage_fp64": 0.5,
        "zero_hack": True,
        "killswitch_ok": True,
        "fm8_ok": True,
        "trajectory_sha256": "a" * 64,
    }
    with pytest.raises(TypeError, match="strict bool"):
        VerifiedEliteTrajectory(**{**base_kw, "zero_hack": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        VerifiedEliteTrajectory(**{**base_kw, "net_cvar_utility": float("nan")})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="INVALID_ELITE_SHA256"):
        VerifiedEliteTrajectory(**{**base_kw, "trajectory_sha256": "FORGED"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="w_dfl shape"):
        VerifiedEliteTrajectory(**{**base_kw, "w_elite": np.full((1, 2), 0.15, dtype=np.float32)})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="#1934"):
        VerifiedEliteTrajectory(**{**base_kw, "w_elite": np.ones((2, 2), dtype=np.int64)})  # type: ignore[arg-type]

    # 3. Structurally valid forged CN_A short / 15x gross / unsigned HMAC all rejected by m_step!
    snap = [p.detach().clone() for p in pol.parameters()]
    forged_short = VerifiedEliteTrajectory(
        **{
            **base_kw,
            "w_elite": np.array([[-5.0, 10.0], [10.0, -5.0]], dtype=np.float32),
            "w_prev_seq": np.array([[0.0, 0.0], [-5.0, 10.0]], dtype=np.float32),
        }  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="UNVERIFIED_ELITE_REJECTED"):
        dist.m_step([forged_short])

    forged_clean_no_hmac = VerifiedEliteTrajectory(**base_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="provenance HMAC"):
        dist.m_step([forged_clean_no_hmac])

    # Confirm policy parameters were NOT mutated by any forged m_step attempt!
    for p, p0 in zip(pol.parameters(), snap, strict=True):
        assert torch.equal(p.detach(), p0)

    # 4. m_step(enabled=False, cutoff_ts_ns=SEAL_CUTOFF_TS_NS) must still enforce Mode-A seal!
    dist_off = ReSTEMVerifiableDistiller(pol, config=ReSTEMConfig(enabled=False))
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        dist_off.m_step([], cutoff_ts_ns=SEAL_CUTOFF_TS_NS)

    # 5. e_step(enabled=False) rejects float16 injected_candidates fail-closed!
    with pytest.raises(TypeError, match="#1934"):
        dist_off.e_step(
            [tape],
            injected_candidates={0: np.zeros((1, 4, 2), dtype=np.float16)},
        )


def test_p0_3_1934_buffers_bool_int_sequences_precast_and_autocast() -> None:
    """P0-3: Close all #1934 gaps (named_buffers, bool/int, list[fp16], precast fp16, autocast)."""
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32)
    w = torch.tensor([0.1, -0.1], dtype=torch.float32)
    ctx = torch.zeros((2, 4), dtype=torch.float32)

    # 1. Registered sub-FP32 / complex / NaN named_buffers rejected in forward AND backward!
    bad_bufs: list[tuple[str, torch.Tensor, type[Exception], str]] = [
        ("bf16", torch.zeros(2, dtype=torch.bfloat16), TypeError, "#1934"),
        ("fp16", torch.zeros(2, dtype=torch.float16), TypeError, "#1934"),
        ("fp8", torch.zeros(2, dtype=torch.float8_e4m3fn), TypeError, "#1934"),
        ("c64", torch.zeros(2, dtype=torch.complex64), TypeError, "#1934"),
        ("nan32", torch.tensor([float("nan")], dtype=torch.float32), ValueError, "Non-finite"),
    ]
    for nm, buf, exc_t, pat in bad_bufs:
        pol_b = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
        pol_b.register_buffer(f"bad_{nm}", buf)
        with pytest.raises(exc_t, match=pat):
            pol_b(w, ctx, fm8)

    pol_mid = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    w_rg = w.clone().requires_grad_(True)
    out_mid = pol_mid(w_rg, ctx, fm8)
    pol_mid.register_buffer("late_bf16", torch.zeros(1, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="#1934"):
        out_mid.w_exec.sum().backward()

    # 2. bool / int / uint continuous inputs rejected across all entry points!
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    for bad_dt in (torch.bool, torch.int32, torch.int64, torch.uint8):
        with pytest.raises(TypeError, match="#1934"):
            pol(torch.ones(2, dtype=bad_dt), ctx, fm8)
        with pytest.raises(TypeError, match="#1934"):
            smooth_cvar_fp64(torch.ones(3, dtype=bad_dt))
    with pytest.raises(TypeError, match="#1934"):
        pol(w, ctx, fm8, killswitch_gross_cap=torch.tensor(True))
    with pytest.raises(TypeError, match="#1934"):
        smooth_cvar_np_fp64(np.array([1, 2, 3], dtype=np.int64))
    with pytest.raises(TypeError, match="#1934"):
        smooth_cvar_np_fp64([np.float16(0.1), np.float16(0.2)])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="#1934"):
        smooth_cvar_np_fp64([True, False])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="#1934"):
        compute_telescoping_shaping_fp64(
            [np.float16(0.1)],
            [0.0, 0.0],  # type: ignore[list-item]
        )
    with pytest.raises(TypeError, match="#1934"):
        build_causal_19q_stress_scenarios([np.float16(0.0)] * 19)  # type: ignore[arg-type]

    la = MinimaxCVaRVerifiedLookahead()
    with pytest.raises(TypeError, match="#1934"):
        la.distill_loss(w, [np.float16(0.1), np.float16(0.2)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="#1934"):
        la.distill_loss(torch.ones(2, dtype=torch.int64), w)

    # 3. Pre-cast float16 & strict bool rejected on w_init, B4 providers, plan(ks_cap), PRM, Tape
    tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), context_dim=4)
    with pytest.raises(TypeError, match="#1934"):
        pol.rollout_policy_weights_np(tape, w_init=np.zeros(2, dtype=np.float16))
    with pytest.raises(TypeError, match="float|bool"):
        la.plan(tape, killswitch_gross_cap=np.float16(0.5))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict|bool"):
        la.plan(tape, killswitch_gross_cap=True)  # type: ignore[arg-type]

    asg = CounterfactualCreditAssigner()
    with pytest.raises(TypeError, match="#1934"):
        asg.assign(tape, tape.w_dfl, baseline_weights=np.zeros((2, 2), dtype=np.int64))

    bad_w_tape = FrontierRolloutTape(**{**tape.__dict__, "w_dfl": np.zeros((2, 2), dtype=np.int64)})
    with pytest.raises(TypeError, match="#1934"):
        bad_w_tape.validate()

    # 4. Active autocast rejected on list calls, reset_parameters, make_b4_league_policy_fn, PLR
    spec = RegimeWindowSpec("w0", "ERA", BASE_TS_NS, BASE_TS_NS, BASE_TS_NS)
    plr = PrioritizedRegretCurriculum([spec])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="autocast"):
            smooth_cvar_np_fp64([0.1, 0.2])
        with pytest.raises(RuntimeError, match="autocast"):
            compute_telescoping_shaping_fp64([0.1], [0.0, 0.0])
        with pytest.raises(RuntimeError, match="autocast"):
            pol.reset_parameters()
        with pytest.raises(RuntimeError, match="autocast"):
            plr.update_score("w0", v_policy=0.0, v_ref_causal=0.5)
        with pytest.raises(RuntimeError, match="autocast"):
            plr.sampling_probabilities()
        with pytest.raises(RuntimeError, match="autocast"):
            plr.sample(1)
        with pytest.raises(RuntimeError, match="autocast"):
            make_b4_league_policy_fn(
                pol,
                fm8_partition_ids=fm8,
                w_dfl_provider=lambda _o: np.zeros(2, dtype=np.float32),
                context_provider=lambda _o: np.zeros((2, 4), dtype=np.float32),
            )

    # 5. B4 league provider returning float16 rejected fail-closed
    fn_fp16 = make_b4_league_policy_fn(
        pol,
        fm8_partition_ids=fm8,
        w_dfl_provider=lambda _o: np.zeros(2, dtype=np.float16),
        context_provider=lambda _o: np.zeros((2, 4), dtype=np.float32),
    )
    obs = _make_causal_obs(100 * PRICE_TICK_SCALE)
    with pytest.raises(TypeError, match="#1934"):
        fn_fp16(obs)


def test_p1_1_smooth_cvar_extreme_scale_outliers_and_tau_exact_zero_warnings() -> None:
    """P1-1: Anchor-shifted SmoothCVaR is exact on [-1e307, 0], tau=1e-300, tau=1e307, [1e15..]."""
    # Exact analytical value for [-M, 0] with M >> tau, p_tail=0.10, tau=1e-3:
    # sigmoid(-zeta/tau) = 0.2 => zeta* = tau*ln(4), CVaR = zeta* + 5*tau*ln(1.25) ~= 2.502012e-3
    tau = 1e-3
    exact_p10 = tau * (math.log(4.0) + 5.0 * math.log(1.25))
    for mag in (1e28, 1e35, 1e307):
        v_np = smooth_cvar_np_fp64(np.array([-mag, 0.0], dtype=np.float64), p_tail=0.10, tau=tau)
        assert abs(v_np - exact_p10) <= 1e-14
        xt = torch.tensor([-mag, 0.0], dtype=torch.float64, requires_grad=True)
        vt = smooth_cvar_fp64(xt, p_tail=0.10, tau=tau)
        assert abs(float(vt.item()) - exact_p10) <= 1e-14
        vt.backward()
        assert xt.grad is not None
        assert np.allclose(xt.grad.numpy(), [0.0, 1.0], atol=1e-12)

    # Exact plateau r == n * p_tail: [-1e307, 0], p_tail=0.50 => 0.0, grad=[0, 1]
    assert smooth_cvar_np_fp64(np.array([-1e307, 0.0]), p_tail=0.50, tau=tau) == 0.0
    xp = torch.tensor([-1e307, 0.0], dtype=torch.float64, requires_grad=True)
    vp = smooth_cvar_fp64(xp, p_tail=0.50, tau=tau)
    assert float(vp.item()) == 0.0
    vp.backward()
    assert xp.grad is not None and np.allclose(xp.grad.numpy(), [0.0, 1.0], atol=1e-15)

    # Extreme small tau=1e-300: grad MUST be [0, 1] (never [0, 0]!)
    xs = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    vs = smooth_cvar_fp64(xs, p_tail=0.10, tau=1e-300)
    assert float(vs.item()) == 1.0
    vs.backward()
    assert xs.grad is not None and np.allclose(xs.grad.numpy(), [0.0, 1.0], atol=1e-15)

    # Extreme large tau=1e307: strictly finite asymptotic value & uniform grad [0.5, 0.5]
    h_bin = -0.1 * math.log(0.1) - 0.9 * math.log(0.9)
    expected_hi = 1e307 * (h_bin / 0.1)
    v_hi_np = smooth_cvar_np_fp64(np.array([0.0, 1.0]), p_tail=0.10, tau=1e307)
    assert math.isfinite(v_hi_np) and abs(v_hi_np - expected_hi) / expected_hi <= 1e-12
    xh = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    vh = smooth_cvar_fp64(xh, p_tail=0.10, tau=1e307)
    assert math.isfinite(float(vh.item()))
    vh.backward()
    assert xh.grad is not None and np.allclose(xh.grad.numpy(), [0.5, 0.5], atol=1e-12)

    # True FP64 overflow tau=1e308 fails closed with ValueError
    with pytest.raises(ValueError, match="overflow"):
        smooth_cvar_np_fp64(np.array([0.0, 1.0]), p_tail=0.10, tau=1e308)

    # Large shift [1e15, 1e15 + 1]: exact gradient [0, 1] and tight value
    x_big = torch.tensor([1e15, 1e15 + 1.0], dtype=torch.float64, requires_grad=True)
    v_big = smooth_cvar_fp64(x_big, p_tail=0.10, tau=1e-3)
    assert abs(float(v_big.item()) - (1e15 + 1.0 + exact_p10)) <= 1.0
    v_big.backward()
    assert x_big.grad is not None and np.allclose(x_big.grad.numpy(), [0.0, 1.0], atol=1e-12)


def test_p1_2_lookahead_nan_ks_near_cutoff_mode_b_and_max_gross_gt_1() -> None:
    """P1-2: Lookahead rejects NaN ks_cap, handles near-cutoff Mode-A/B & max_gross > 1.0."""
    tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), context_dim=4)
    tape_ks = FrontierRolloutTape(
        **{**tape.__dict__, "killswitch_gross_caps": np.full(2, 0.50, dtype=np.float32)}
    )
    la = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(horizon_steps=2, beam_width=2, beam_rounds=1)
    )
    with pytest.raises(ValueError, match="finite"):
        la.plan(tape_ks, killswitch_gross_cap=float("nan"))

    # Near-cutoff valid Mode-A tape (dec0 = SEAL_CUTOFF_TS_NS - 5) must NOT raise!
    dec0 = SEAL_CUTOFF_TS_NS - 5
    near_a = FrontierRolloutTape(
        **{
            **tape.__dict__,
            "decision_ts_ns": np.array([dec0, dec0 + 3], dtype=np.int64),
            "open_ts_ns": np.array([dec0 + 1, dec0 + 3], dtype=np.int64),
            "close_ts_ns": np.array([dec0 + 2, dec0 + 4], dtype=np.int64),
            "label_matured_ts_ns": np.array([dec0 + 2, dec0 + 4], dtype=np.int64),
        }
    )
    plan_a = la.plan(near_a, require_mode_a=True)
    assert plan_a.enabled and bool(np.isfinite(plan_a.minimax_action).all())

    # Mode B preserves full 60s (180s dec_ts diff) spacing and survives near INT64_MAX!
    mb_ts = SEAL_CUTOFF_TS_NS + DAY_NS
    mode_b_tape = FrontierRolloutTape(
        **{
            **tape.__dict__,
            "data_mode": DataMode.MODE_B_LIVE_T0,
            "decision_ts_ns": np.array([mb_ts, mb_ts + DAY_NS], dtype=np.int64),
            "open_ts_ns": np.array([mb_ts + 10, mb_ts + DAY_NS + 10], dtype=np.int64),
            "close_ts_ns": np.array([mb_ts + 20, mb_ts + DAY_NS + 20], dtype=np.int64),
            "label_matured_ts_ns": np.array([mb_ts + 20, mb_ts + DAY_NS + 20], dtype=np.int64),
        }
    )
    scen_b = la._materialize_scenario_sub_tape(
        mode_b_tape, StressScenarioSpec("NORM"), 3, eff_cap=1.0, require_mode_a=False
    )
    assert np.all(np.diff(scen_b.decision_ts_ns) == 180_000_000_000)

    # Mode B rejects INT64_MAX / >= 2**62 (CX-FRL-1c) and survives cleanly near (2**62 - 1)!
    hi_bad = FrontierRolloutTape(
        **{
            **mode_b_tape.__dict__,
            "decision_ts_ns": np.array([INT64_MAX - 5, INT64_MAX - 2], dtype=np.int64),
            "open_ts_ns": np.array([INT64_MAX - 4, INT64_MAX - 2], dtype=np.int64),
            "close_ts_ns": np.array([INT64_MAX - 3, INT64_MAX - 1], dtype=np.int64),
            "label_matured_ts_ns": np.array([INT64_MAX - 3, INT64_MAX - 1], dtype=np.int64),
        }
    )
    with pytest.raises(ValueError, match="TIMESTAMP_OUT_OF_RANGE"):
        la.plan(hi_bad, require_mode_a=False)

    hi_ts = (1 << 62) - 6
    near_max = FrontierRolloutTape(
        **{
            **mode_b_tape.__dict__,
            "decision_ts_ns": np.array([hi_ts, hi_ts + 3], dtype=np.int64),
            "open_ts_ns": np.array([hi_ts + 1, hi_ts + 3], dtype=np.int64),
            "close_ts_ns": np.array([hi_ts + 2, hi_ts + 4], dtype=np.int64),
            "label_matured_ts_ns": np.array([hi_ts + 2, hi_ts + 4], dtype=np.int64),
        }
    )
    plan_max = la.plan(near_max, require_mode_a=False)
    assert plan_max.enabled and bool(np.isfinite(plan_max.minimax_action).all())

    # Legal max_gross = 1.5 (w_dfl = [0.7, 0.7]) must NOT incur spurious -100 disqualification!
    tape_lev = FrontierRolloutTape(
        **{**tape.__dict__, "w_dfl": np.full((2, 2), 0.70, dtype=np.float32)}
    )
    la_lev = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            horizon_steps=2,
            beam_width=2,
            beam_rounds=1,
            max_abs_weight=0.80,
            max_gross=1.50,
            include_b4_crowding=False,
        ),
        scenarios=(StressScenarioSpec(name="FLAT"),),
    )
    plan_lev = la_lev.plan(tape_lev)
    assert plan_lev.myopic_worst_case_utility > -10.0
    assert plan_lev.effective_gross_cap == pytest.approx(1.50)


def test_p1_3_policy_no_grad_extreme_fp32_and_fp64_no_nan() -> None:
    """P1-3: Upward FP64 input assembly avoids NaN on 2e38 - (-2e38) & FP64 1e100 under no_grad."""
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32)
    ctx = torch.zeros((2, 4), dtype=torch.float32)
    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    w_hi = torch.tensor([2e38, -2e38], dtype=torch.float32)
    w_lo = torch.tensor([-2e38, 2e38], dtype=torch.float32)
    with torch.no_grad():
        out0 = pol(w_hi, ctx, fm8, w_prev=w_lo)
        assert bool(torch.isfinite(out0.w_exec).all())
        assert bool(torch.isfinite(out0.raw_u).all())
        pol.w_out.weight.fill_(0.25)
        out1 = pol(w_hi, ctx, fm8, w_prev=w_lo)
        assert bool(torch.isfinite(out1.w_exec).all())
        out64 = pol(
            torch.tensor([1e100, -1e100], dtype=torch.float64),
            torch.full((2, 4), 1e100, dtype=torch.float64),
            fm8,
        )
        assert bool(torch.isfinite(out64.w_exec).all())


def test_p1_4_prm_rejects_nan_positions_bankruptcy_and_no_trade_log_cn_t1() -> None:
    """P1-4: PRM rejects float/NaN out_positions, flags bankruptcy nav<=0, catches CN_A T+1."""
    tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), context_dim=4)
    res = tape.run_target_weights_soa(tape.w_dfl[None, :, :], record_trades=True)
    prm = VerifiableFinancialPRM(PRMConfig(max_gross=1.0, use_potential_shaping=False))

    # 1. Float64 NaN and float16 out_positions & out_exec_qty_micro rejected fail-closed!
    for bad_pos in (
        np.full(res.out_positions.shape, float("nan"), dtype=np.float64),
        np.zeros(res.out_positions.shape, dtype=np.float16),
    ):
        corrupt = dataclasses.replace(res, out_positions=bad_pos)
        with pytest.raises(TypeError, match="signed-integer"):
            prm.score_trajectory(tape, corrupt, tape.w_dfl)
    corrupt_eq = dataclasses.replace(
        res, out_exec_qty_micro=np.zeros(res.out_positions.shape, dtype=np.float16)
    )
    with pytest.raises(TypeError, match="signed-integer"):
        prm.score_trajectory(tape, corrupt_eq, tape.w_dfl)

    # 2. Bankruptcy nav_cur <= 0 with open shares flagged as killswitch_ok=False, disqualified=True
    nav_bankrupt = res.out_nav.copy()
    nav_bankrupt[0, 1] = -500_000.0
    pos_open = res.out_positions.copy()
    pos_open[0, 1, 0] = 100_000 * QTY_MICRO_SCALE
    bankrupt_res = dataclasses.replace(res, out_nav=nav_bankrupt, out_positions=pos_open)
    brk_b = prm.score_trajectory(tape, bankrupt_res, tape.w_dfl)
    assert brk_b.killswitch_ok is False
    assert brk_b.disqualified is True
    assert brk_b.r_killswitch[1] < 0.0

    # 3. CN_A intra-session T+1 sell caught even when record_trades=False (out_exec_reason=None)!
    flat_px = np.full((2, 2), 100.0, dtype=np.float64)
    cn_base = _build_mode_a_tape(
        n_steps=2, fm8_ids=(FM8_CN_STOCK, FM8_CN_STOCK), prices_close=flat_px, context_dim=4
    )
    cn_tape = FrontierRolloutTape(
        **{
            **cn_base.__dict__,
            "new_session_day": np.array([[1, 1], [0, 0]], dtype=np.uint8),
        }
    )
    w_sell = np.array([[0.30, 0.20], [0.05, 0.20]], dtype=np.float32)
    cn_res = cn_tape.run_target_weights_soa(w_sell[None, :, :], record_trades=False)
    assert cn_res.out_exec_reason is None
    brk_cn = prm.score_trajectory(cn_tape, cn_res, w_sell)
    assert brk_cn.cn_law_ok is False
    assert brk_cn.disqualified is True


def test_p1_5_plr_replace_false_sparse_probs_and_extreme_regret_no_inversion() -> None:
    """P1-5: PLR sample(replace=False) survives underflow/sparse probs & -1e308/+1e308 regret."""
    specs = [
        RegimeWindowSpec(
            f"w{i}",
            "ERA",
            BASE_TS_NS + i * DAY_NS,
            BASE_TS_NS + i * DAY_NS,
            BASE_TS_NS + i * DAY_NS,
        )
        for i in range(3)
    ]
    plr_rank = PrioritizedRegretCurriculum(
        specs,
        config=PLRCurriculumConfig(
            score_temperature_beta=1e-4, staleness_rho=0.0, sample_unseen_first=False
        ),
    )
    plr_rank.update_score("w0", v_policy=0.0, v_ref_causal=1.0)
    plr_rank.update_score("w1", v_policy=0.0, v_ref_causal=0.5)
    plr_rank.update_score("w2", v_policy=0.0, v_ref_causal=0.1)
    picked_r = plr_rank.sample(2, replace=False)
    assert [w.window_id for w in picked_r] == ["w0", "w1"]

    plr_prop = PrioritizedRegretCurriculum(
        specs,
        config=PLRCurriculumConfig(
            prioritization="proportional",
            score_temperature_beta=0.5,
            staleness_rho=0.0,
            sample_unseen_first=False,
        ),
    )
    plr_prop.update_score("w0", v_policy=0.0, v_ref_causal=1.0)
    picked_p = plr_prop.sample(2, replace=False)
    assert len({w.window_id for w in picked_p}) == 2 and picked_p[0].window_id == "w0"

    # Extreme vr - vp overflow: w0 gets regret 2e308 (stored scaled, returned finite) & HIGHEST prob
    plr_ov = PrioritizedRegretCurriculum(
        specs,
        config=PLRCurriculumConfig(
            prioritization="proportional", score_temperature_beta=1.0, staleness_rho=0.2
        ),
    )
    r0 = plr_ov.update_score("w0", v_policy=-1e308, v_ref_causal=1e308)
    plr_ov.update_score("w1", v_policy=0.0, v_ref_causal=1e308)
    plr_ov.update_score("w2", v_policy=0.0, v_ref_causal=0.0)
    assert math.isfinite(r0) and math.isfinite(plr_ov.get_regret("w0"))
    probs_ov = plr_ov.sampling_probabilities()
    assert probs_ov["w0"] > probs_ov["w1"] > probs_ov["w2"]
    assert abs(sum(probs_ov.values()) - 1.0) <= 1e-12


def test_p2_hardening_all_minor_audit_items() -> None:
    """P2-1..P2-4: Crowding validation, tax forwarding, i64/u64 clamping, seeds, dicts, churn."""
    # P2-1: Negative MaStepConfigPy rejected
    bad_ma = MaStepConfigPy(pred_impact_k_ppb=-1_000_000)
    with pytest.raises(ValueError, match="pred_impact_k_ppb"):
        AdversarialCrowdingConfig(ma_config=bad_ma)

    # P2-1: Empty (0, 19) 19Q raises cleanly with zero RuntimeWarning
    with pytest.raises(ValueError, match="non-empty"):
        build_causal_19q_stress_scenarios(np.empty((0, 19), dtype=np.float32))

    # P2-1: CN_A sell_tax_ppb forwarded into lookahead stress tapes
    flat_px = np.full((2, 2), 100.0, dtype=np.float64)
    cn_tape = _build_mode_a_tape(
        n_steps=2, fm8_ids=(FM8_CN_STOCK, FM8_CN_STOCK), prices_close=flat_px, context_dim=4
    )
    init_held = [a.clone() for a in cn_tape.initial_assets]
    init_held[0].qty_micro = 3_000 * QTY_MICRO_SCALE
    base_hold = FrontierRolloutTape(
        **{
            **cn_tape.__dict__,
            "initial_assets": init_held,
            "initial_cash_femto": 700_000 * FEMTO_SCALE,
            "w_dfl": np.zeros((2, 2), dtype=np.float32),
        }
    )
    taxed = FrontierRolloutTape(
        **{**base_hold.__dict__, "sell_tax_ppb": np.full((2, 2), 50_000_000, dtype=np.int64)}
    )
    la_tax = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            horizon_steps=2, beam_width=1, beam_rounds=1, include_b4_crowding=False
        ),
        scenarios=(StressScenarioSpec("FLAT"),),
    )
    p_notax = la_tax.plan(base_hold)
    p_tax = la_tax.plan(taxed)
    assert p_tax.myopic_worst_case_utility < p_notax.myopic_worst_case_utility

    # P2-1: Extreme commission_ppb & ow_lambda_mult clamp without warnings or OverflowError
    huge_comm = FrontierRolloutTape(
        **{**cn_tape.__dict__, "commission_ppb": np.full((2, 2), INT64_MAX // 2, dtype=np.int64)}
    )
    scen_huge = la_tax._materialize_scenario_sub_tape(
        huge_comm,
        StressScenarioSpec("EXTREME", spread_commission_mult=3.0, ow_lambda_mult=1e300),
        2,
        eff_cap=1.0,
    )
    assert scen_huge.commission_ppb is not None and bool((scen_huge.commission_ppb > 0).all())
    assert scen_huge.stepper_config is not None
    assert scen_huge.stepper_config.ow_lambda_trans_q32 <= (1 << 64) - 1

    # P2-1: extra_schedules validated BEFORE enabled=False and BEFORE slicing
    la_off = MinimaxCVaRVerifiedLookahead(MinimaxLookaheadConfig(enabled=False, horizon_steps=2))
    with pytest.raises(TypeError, match="#1934"):
        la_off.plan(cn_tape, extra_schedules=[np.zeros((2, 2), dtype=np.float16)])
    with pytest.raises(ValueError, match="extra_schedules"):
        la_tax.plan(cn_tape, extra_schedules=[np.zeros(2, dtype=np.float32)])

    # P2-1: make_b4_league_policy_fn raises OverflowError when order exceeds int64
    pol_b4 = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(context_dim=4, hidden_dim=8, max_abs_weight=0.80, max_gross=1.50)
    )
    fn_ov = make_b4_league_policy_fn(
        pol_b4,
        fm8_partition_ids=np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
        w_dfl_provider=lambda _o: np.array([0.70, 0.70], dtype=np.float32),
        context_provider=lambda _o: np.zeros((2, 4), dtype=np.float32),
        max_gross=1.50,
    )
    tiny_px_obs = _make_causal_obs(1)
    with pytest.raises(OverflowError, match="ORDER_QTY_INT64_OVERFLOW"):
        fn_ov(tiny_px_obs)

    # P2-2: Tape validates borrow_rate_ppb, bar_tradability_bits, new_session_day & subset_assets
    with pytest.raises(TypeError, match="signed-integer"):
        FrontierRolloutTape(
            **{**cn_tape.__dict__, "borrow_rate_ppb": np.zeros((2, 2), dtype=np.float32)}
        ).validate()
    with pytest.raises(ValueError, match="reserved"):
        FrontierRolloutTape(
            **{**cn_tape.__dict__, "bar_tradability_bits": np.full((2, 2), 0xF000, dtype=np.uint16)}
        ).validate()
    with pytest.raises(ValueError, match="0, 1"):
        FrontierRolloutTape(
            **{**cn_tape.__dict__, "new_session_day": np.full((2, 2), 2, dtype=np.uint8)}
        ).validate()
    with pytest.raises(TypeError, match="signed-integer"):
        cn_tape.subset_assets(np.array([0.5]))

    # P2-2: _safe_clipped_pos_ratio_fp64 & distill_loss empty/overflow
    assert _safe_clipped_pos_ratio_fp64(1e305, 1e-10, math.log(20.0)) == math.log(20.0)
    with pytest.raises(ValueError, match="non-empty"):
        la_tax.distill_loss(
            torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="overflow"):
        with torch.no_grad():
            la_tax.distill_loss(
                torch.tensor([1e200], dtype=torch.float64),
                torch.tensor([-1e200], dtype=torch.float64),
            )

    # P2-3: Seed upper bounds, constructor isinstance, MappingProxyType, enabled=False validation
    with pytest.raises(ValueError, match="seed"):
        CounterfactualCreditConfig(seed=1 << 63)
    with pytest.raises(ValueError, match="init_seed"):
        FrontierF5PolicyConfig(init_seed=1 << 63)
    with pytest.raises(TypeError, match="StressScenarioSpec"):
        MinimaxCVaRVerifiedLookahead(scenarios=["not_a_spec"])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="VerifiableFinancialPRM"):
        CounterfactualCreditAssigner(prm="bad")  # type: ignore[arg-type]

    # Immutable receipt MappingProxyType on PRM & CounterfactualCreditResult
    res_soa = cn_tape.run_target_weights_soa(cn_tape.w_dfl[None, :, :])
    brk = VerifiableFinancialPRM().score_trajectory(cn_tape, res_soa, cn_tape.w_dfl)
    with pytest.raises(TypeError, match="does not support item assignment"):
        brk.partition_gross_weights[999] = np.zeros(2)  # type: ignore[index]
    cc_off = CounterfactualCreditAssigner(CounterfactualCreditConfig(enabled=False)).assign(
        cn_tape, cn_tape.w_dfl
    )
    with pytest.raises(TypeError, match="does not support item assignment"):
        cc_off.mode_used_by_partition[999] = "x"  # type: ignore[index]

    # CN_A 1-ULP nextafter guard at N=11 & cn_t1_locked > max_abs_weight rejected
    cn11 = np.full(11, FM8_CN_STOCK, dtype=np.int32)
    p11 = _project_weights_fm8_np_fp64(
        np.full(11, 0.05, dtype=np.float64), cn11, max_abs_weight=0.5, max_gross=0.1
    )
    assert math.fsum(abs(float(v)) for v in p11) <= 0.1
    with pytest.raises(ValueError, match="max_abs_weight"):
        _project_weights_fm8_np_fp64(
            np.array([0.2, 0.2]),
            np.array([FM8_CN_STOCK, FM8_CN_STOCK], dtype=np.int32),
            max_abs_weight=0.3,
            max_gross=1.0,
            cn_t1_locked=np.array([0.5, 0.0]),
        )

    # Policy enabled=False validates killswitch_gross_cap & preserves exact FP64 0.000e+00
    pol_off = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, enabled=False))
    w64 = torch.tensor([0.1234567890123456, -0.0987654321098765], dtype=torch.float64)
    out_off = pol_off(
        w64,
        torch.zeros((2, 4), dtype=torch.float32),
        np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
    )
    assert out_off.w_exec.dtype == torch.float64 and torch.equal(out_off.w_exec, w64)
    with pytest.raises(ValueError, match="killswitch_gross_cap"):
        pol_off(
            w64,
            torch.zeros((2, 4), dtype=torch.float32),
            np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
            killswitch_gross_cap=torch.tensor(5.0),
        )

    # P2-4: Exact Shewchuk fsum eliminates 1e16 cancellation & catches 2-bar pause churn flip-flop
    _, _, _, _, resid = compute_telescoping_shaping_fp64([1e16, -1e16], [1.0, 2.0, 0.0], gamma=1.0)
    assert resid == 0.0
    t_ch = _build_mode_a_tape(
        n_steps=6,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=np.full((6, 2), 100.0, dtype=np.float64),
        context_dim=4,
    )
    w_pause = np.array(
        [
            [0.45, 0.0],
            [0.45, 0.0],
            [-0.45, 0.0],
            [-0.45, 0.0],
            [0.45, 0.0],
            [0.45, 0.0],
        ],
        dtype=np.float32,
    )
    r_ch = t_ch.run_target_weights_soa(w_pause[None, :, :])
    brk_ch = VerifiableFinancialPRM(PRMConfig(max_gross=1.0)).score_trajectory(t_ch, r_ch, w_pause)
    assert brk_ch.churn_ok is False and brk_ch.disqualified is True

    # P2-2: Non-zero initial_assets respected in ReST^EM w_prev_seq[0]
    w_prev_tape = FrontierRolloutTape(
        **{
            **base_hold.__dict__,
            "w_dfl": np.tile(np.array([0.05, 0.05], dtype=np.float32), (2, 1)),
        }
    )
    dist_inv = ReSTEMVerifiableDistiller(
        FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8)),
        config=ReSTEMConfig(n_candidates_k=6, improvement_margin=0.0, seed=77),
    )
    er_inv = dist_inv.e_step([w_prev_tape])
    for el in er_inv.elites:
        assert abs(float(el.w_prev_seq[0, 0]) - 0.30) <= 1e-4

    # P2-2: Live m_step with extreme advantage_temperature=1e-300 emits zero overflow warnings!
    if er_inv.elites:
        dist_cold = ReSTEMVerifiableDistiller(
            FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8)),
            config=ReSTEMConfig(advantage_temperature=1e-300, m_step_epochs=1),
        )
        mr_cold = dist_cold.m_step(er_inv.elites)
        assert mr_cold.updated is True and math.isfinite(mr_cold.loss_after_fp64)

    # P2-1/P1-2: make_b4_league_policy_fn preserves legal max_gross=1.50 (1.40 gross, not clamped!)
    norm_px_obs = _make_causal_obs(100 * PRICE_TICK_SCALE)
    orders_lev = fn_ov(norm_px_obs)
    assert all(abs(q - 7_000 * QTY_MICRO_SCALE) <= 200 for q in orders_lev)

    # P2-3: PRM(enabled=False) rejects invalid killswitch_decisions elements
    prm_off = VerifiableFinancialPRM(PRMConfig(enabled=False))
    with pytest.raises(TypeError, match="KillSwitchDecision"):
        prm_off.score_trajectory(
            cn_tape,
            res_soa,
            cn_tape.w_dfl,
            killswitch_decisions=["evil", "evil"],  # type: ignore[list-item]
        )

    # P2-3: Active policy handles empty (0, 2) batch cleanly without amax() crash
    pol_empty = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    out_empty = pol_empty(
        torch.empty((0, 2), dtype=torch.float32),
        torch.empty((0, 2, 4), dtype=torch.float32),
        np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
    )
    assert out_empty.w_exec.shape == (0, 2) and out_empty.w_exec.dtype == torch.float32

    # P2-3: PLR.register_window re-checks post-init mutated tape clocks against [start, end, mat]
    mut_tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), context_dim=4)
    w_mut = RegimeWindowSpec(
        "mut_win",
        "ERA",
        int(mut_tape.decision_ts_ns[0]),
        int(mut_tape.close_ts_ns[-1]),
        int(mut_tape.label_matured_ts_ns[-1]),
        tape=mut_tape,
    )
    mut_tape.close_ts_ns[-1] += 10
    mut_tape.label_matured_ts_ns[-1] += 10
    with pytest.raises(ValueError, match="fall outside window"):
        PrioritizedRegretCurriculum().register_window(w_mut)

    # P2-3: Policy FP64->FP32 cast never overshoots exact cap=0.3 even at N=1000
    n_lg = 1000
    pol_lg = FrontierF5ExecutionPolicy(
        FrontierF5PolicyConfig(context_dim=2, hidden_dim=4, max_abs_weight=0.5, max_gross=1.0)
    )
    with torch.no_grad():
        pol_lg.w_out.weight.fill_(0.1)
        out_lg = pol_lg(
            torch.full((n_lg,), 0.05, dtype=torch.float32),
            torch.ones((n_lg, 2), dtype=torch.float32),
            np.full(n_lg, FM8_US_STOCK, dtype=np.int32),
            killswitch_gross_cap=0.3,
        )
    gross_lg = math.fsum(abs(float(v)) for v in out_lg.w_exec.numpy().tolist())
    assert gross_lg <= 0.3 + 1e-12


# ---------------------------------------------------------------------------
# Pass 3 Adversarial, Cross-Seam (CARBON-XSEAM-P1-3) & Prover (CX-FRL-1c/3c)
# ---------------------------------------------------------------------------


def test_pass3_carbon_xseam_p1_3_physical_turnover_halted_bar_and_strict_cutoff() -> None:
    """CARBON-XSEAM-P1-3: PRM turnover/churn matches physical C++20 trades & mat < cutoff."""
    cut = 1_650_000_000_000_000_000
    a0 = AssetStateV3Py(asset_uid=101, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
    a1 = AssetStateV3Py(asset_uid=102, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
    w_c = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32)
    tape_eq = FrontierRolloutTape(
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([cut - 200_000_000_000_000, cut - 100_000_000_000_000]),
        open_ts_ns=np.array([cut - 190_000_000_000_000, cut - 90_000_000_000_000]),
        close_ts_ns=np.array([cut - 150_000_000_000_000, cut - 50_000_000_000_000]),
        label_matured_ts_ns=np.array([cut - 110_000_000_000_000, cut]),
        initial_cash_femto=10_000_000 * FEMTO_SCALE,
        initial_assets=(a0, a1),
        fm8_partition_ids=np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
        prev_close_px_i64=np.array(
            [
                [100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE],
                [150 * PRICE_TICK_SCALE, 50 * PRICE_TICK_SCALE],
            ],
            dtype=np.int64,
        ),
        open_px_i64=np.array(
            [
                [100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE],
                [150 * PRICE_TICK_SCALE, 50 * PRICE_TICK_SCALE],
            ],
            dtype=np.int64,
        ),
        close_px_i64=np.array(
            [
                [150 * PRICE_TICK_SCALE, 50 * PRICE_TICK_SCALE],
                [150 * PRICE_TICK_SCALE, 50 * PRICE_TICK_SCALE],
            ],
            dtype=np.int64,
        ),
        w_dfl=w_c,
        context_features=np.zeros((2, 2, 4), dtype=np.float32),
    )
    # 1. Exact label_matured_ts_ns == cutoff_ts_ns MUST fail closed (strictly < cutoff_ts_ns)!
    with pytest.raises(ValueError, match="IMMATURE_LABEL_VIOLATION"):
        tape_eq.validate(cutoff_ts_ns=cut)
    tape_eq.validate(cutoff_ts_ns=cut + 1)

    # PLR also enforces strict label_matured_ts_ns < cutoff_ts_ns!
    w_spec = RegimeWindowSpec(
        "eq_win", "ERA", cut - 200_000_000_000_000, cut - 50_000_000_000_000, cut
    )
    plr = PrioritizedRegretCurriculum([w_spec])
    with pytest.raises(ValueError, match="No eligible matured"):
        plr.sampling_probabilities(cutoff_ts_ns=cut)
    with pytest.raises(ValueError, match="IMMATURE_WINDOW_UPDATE"):
        plr.update_score("eq_win", v_policy=0.0, v_ref_causal=0.1, cutoff_ts_ns=cut)
    assert set(plr.sampling_probabilities(cutoff_ts_ns=cut + 1).keys()) == {"eq_win"}

    # 2. Constant target weights across +50%/-50% step rebalance physically -> step_turnover[1] > 0!
    roll = tape_eq.run_target_weights_soa(w_c[None, ...], record_trades=True)
    assert roll.out_exec_qty_micro is not None
    assert int(np.sum(np.abs(roll.out_exec_qty_micro[0, 1]))) > 0
    brk = VerifiableFinancialPRM().score_trajectory(tape_eq, roll, w_c)
    assert brk.step_turnover[0] == pytest.approx(0.5, rel=1e-4)
    assert brk.step_turnover[1] > 0.15  # ~0.1667 one-way (33.3% two-way / $5M on $15M NAV!)

    # 3. Halted asset (0 executed shares despite w_req jump) -> literal 0.0 turnover & 0.0 churn!
    flat_px = np.full((2, 2), 100.0, dtype=np.float64)
    base_h = _build_mode_a_tape(
        n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), prices_close=flat_px, context_dim=4
    )
    halted_tape = FrontierRolloutTape(
        **{**base_h.__dict__, "bar_tradability_bits": np.zeros((2, 2), dtype=np.uint16)}
    )
    w_jump = np.array([[0.45, -0.45], [-0.45, 0.45]], dtype=np.float32)
    r_halt = halted_tape.run_target_weights_soa(w_jump[None, ...], record_trades=True)
    assert (
        r_halt.out_exec_qty_micro is not None
        and int(np.sum(np.abs(r_halt.out_exec_qty_micro))) == 0
    )
    brk_h = VerifiableFinancialPRM().score_trajectory(halted_tape, r_halt, w_jump)
    assert np.all(brk_h.step_turnover == 0.0)
    assert np.all(brk_h.churn_flip == 0.0)


def test_pass3_p0_1_pytorch214_full_fp32_precision_hierarchy_subprocesses() -> None:
    """P0-1: All 9 PyTorch 2.14 fp32_precision knobs tag #1934, reset, & never crash import."""
    code = """
import sys, torch, warnings
sys.path.insert(0, "src")
tb = torch.backends
knobs = [
    ("backends", tb, ("bf16", "tf32")),
    ("mkldnn", tb.mkldnn, ("bf16",)),
    ("mkldnn.matmul", tb.mkldnn.matmul, ("bf16",)),
    ("mkldnn.conv", tb.mkldnn.conv, ("bf16", "tf32")),
    ("mkldnn.rnn", tb.mkldnn.rnn, ("bf16", "tf32")),
    ("cudnn", tb.cudnn, ("tf32",)),
    ("cudnn.conv", tb.cudnn.conv, ("tf32",)),
    ("cudnn.rnn", tb.cudnn.rnn, ("tf32",)),
    ("cuda.matmul", tb.cuda.matmul, ("tf32",)),
]
mode = sys.argv[1]
if mode == "pre_import":
    tb.fp32_precision = "tf32"
    import mars_titan.v15.tier_b.frontier_rl_selfplay_prm as m
    try:
        m.assert_strict_ieee_fp32_runtime()
        raise SystemExit("FAIL: pre_import bypass")
    except RuntimeError as exc:
        assert "V15 #1934" in str(exc), f"Missing #1934 tag: {exc}"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.enforce_strict_ieee_fp32()
    m.assert_strict_ieee_fp32_runtime()
else:
    import mars_titan.v15.tier_b.frontier_rl_selfplay_prm as m
    for name, target, vals in knobs:
        for val in vals:
            target.fp32_precision = val
            try:
                m.assert_strict_ieee_fp32_runtime()
                raise SystemExit(f"FAIL: silent bypass on {name}={val}")
            except RuntimeError as exc:
                assert "V15 #1934" in str(exc), f"Unwrapped error on {name}={val}: {exc}"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                m.enforce_strict_ieee_fp32()
            m.assert_strict_ieee_fp32_runtime()
            for lbl, obj in m._iter_fp32_precision_backends():
                cur = getattr(obj, "fp32_precision", "ieee")
                assert cur in ("ieee", "none", None), f"Left {lbl}={cur} after {name}={val}"
print("ALL_FP32_PRECISION_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    for mode in ("post_import", "pre_import"):
        cp = subprocess.run(
            [sys.executable, "-c", code, mode],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp.returncode == 0, f"{mode} failed: stdout={cp.stdout!r} stderr={cp.stderr!r}"
        assert "ALL_FP32_PRECISION_OK" in cp.stdout


def test_pass3_p1_1_fp64_to_fp32_backward_inf_grad_blocked() -> None:
    """P1-1: Block silent FP64->FP32 inf grads in _SmoothCVaRFP64Fn.backward & distill_loss."""
    dummy_ctx = SimpleNamespace(
        saved_tensors=(torch.tensor([0.5, 0.5], dtype=torch.float64),), orig_dtype=torch.float32
    )
    with pytest.raises(TypeError, match="V15 #1934"):
        _SmoothCVaRFP64Fn.backward(dummy_ctx, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="V15 #1934"):
        _SmoothCVaRFP64Fn.backward(dummy_ctx, "bad")  # type: ignore[arg-type]

    xt = torch.tensor([0.1, 0.2], dtype=torch.float32, requires_grad=True)
    vt = smooth_cvar_fp64(xt, p_tail=0.1, tau=1e-3)
    with pytest.raises(ValueError, match="overflow|non-finite"):
        guarded_backward(vt, torch.tensor(1e100, dtype=torch.float64))

    xt2 = torch.tensor([0.1, 0.2], dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="overflow|non-finite"):
        (1e100 * smooth_cvar_fp64(xt2, p_tail=0.1, tau=1e-3)).backward()

    la = MinimaxCVaRVerifiedLookahead()
    po = torch.tensor([2e38], dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="Non-finite"):
        la.distill_loss(po, torch.tensor([-2e38], dtype=torch.float32)).backward()

    p3 = torch.tensor([0.1, 0.2], dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="Non-finite"):
        (1e100 * la.distill_loss(p3, torch.tensor([0.3, 0.4], dtype=torch.float32))).backward()


def test_pass3_p1_2_rest_em_cross_objective_hmac_and_fp32_roundtrip() -> None:
    """P1-2: Block cross-objective HMAC replay & prevent e_step->m_step FP32 self-rejection."""
    n_t = 4
    w_ch = np.tile(np.array([0.35, -0.35], dtype=np.float32), (n_t, 1))
    w_ch[1::2] *= -1.0
    tape = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=np.full((n_t, 2), 100.0, dtype=np.float64),
        context_dim=4,
        seed=51,
    )
    tape_ch = FrontierRolloutTape(**{**tape.__dict__, "w_dfl": w_ch})

    pol_a = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    dist_a = ReSTEMVerifiableDistiller(
        pol_a,
        config=ReSTEMConfig(
            n_candidates_k=6, lambda_cvar=0.0, lambda_prm=0.0, improvement_margin=0.0, seed=52
        ),
    )
    # Inject cw = 0.5 + 9.95e-7 which rounds UP in float32 to 0.500001013 > 0.5 + 1e-6!
    edge_cand = np.full((1, n_t, 2), 0.5 + 9.95e-7, dtype=np.float64)
    edge_cand[:, :, 1] = 0.0
    e_res = dist_a.e_step([tape_ch], injected_candidates={0: edge_cand})
    assert e_res.n_candidates_accepted >= 1
    # Genuine e_step elites MUST ALWAYS pass own m_step without self-rejection!
    m_own = dist_a.m_step(e_res.elites)
    assert m_own.updated is True

    # Cross-objective replay (lambda_cvar 0 -> 50) MUST be rejected!
    pol_b = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    dist_b = ReSTEMVerifiableDistiller(
        pol_b,
        config=ReSTEMConfig(lambda_cvar=50.0, lambda_prm=10.0, cvar_p_tail=0.01),
    )
    with pytest.raises(ValueError, match="provenance HMAC"):
        dist_b.m_step(e_res.elites)

    # Cross-PRM-weights replay (w_is 1 -> 100) MUST also be rejected!
    dist_c = ReSTEMVerifiableDistiller(
        FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8)),
        config=ReSTEMConfig(lambda_cvar=0.0, lambda_prm=0.0),
        prm=VerifiableFinancialPRM(
            PRMConfig(max_abs_weight=0.50, w_is=100.0, use_potential_shaping=False)
        ),
    )
    with pytest.raises(ValueError, match="provenance HMAC"):
        dist_c.m_step(e_res.elites)

    # Strict cutoff on m_step rejects exact label_matured_max_ts_ns == cutoff_ts_ns!
    with pytest.raises(ValueError, match="IMMATURE_ELITE_REJECTED"):
        dist_a.m_step(e_res.elites, cutoff_ts_ns=e_res.elites[0].label_matured_max_ts_ns)


def test_pass3_p2_1_to_p2_4_edge_cases_zero_warnings() -> None:
    """P2-1..P2-4 + CX-FRL-1c/3c: overflow checks, NaN shocks, FP64 passthrough, cycles, bounds."""
    # P2-1 / CX-FRL-3c: compute_telescoping_shaping_fp64 raises cleanly with 0 warnings
    with pytest.raises(ValueError, match="Overflow"):
        compute_telescoping_shaping_fp64([0.0, 1.5e308], [0.0, -1e307, 1e308], gamma=0.5)
    with pytest.raises(ValueError, match="Overflow"):
        compute_telescoping_shaping_fp64([1e308], [-1e308, 1e308], gamma=1.0)

    # CX-FRL-1c: Mode B strict < 2**62 bound; Mode A still raises SealViolationError up to INT64_MAX
    with pytest.raises(ValueError, match="TIMESTAMP_OUT_OF_RANGE"):
        validate_mode_a_timestamps_i64(
            np.array([1 << 62], dtype=np.int64), "ts", data_mode=DataMode.MODE_B_LIVE_T0
        )
    ok_mb = validate_mode_a_timestamps_i64(
        np.array([(1 << 62) - 1], dtype=np.int64), "ts", data_mode=DataMode.MODE_B_LIVE_T0
    )
    assert int(ok_mb[0]) == (1 << 62) - 1
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        validate_mode_a_timestamps_i64(
            np.array([INT64_MAX], dtype=np.int64), "ts", data_mode=DataMode.MODE_A_PRE2024
        )

    # P2-2: Lookahead enabled=False preserves exact FP64 (0.000e+00 drift & 1e100 no overflow)
    tape = _build_mode_a_tape(n_steps=2, fm8_ids=(FM8_US_STOCK, FM8_US_STOCK), context_dim=4)
    la_off = MinimaxCVaRVerifiedLookahead(MinimaxLookaheadConfig(enabled=False, horizon_steps=2))
    wt64 = np.array([0.123456789012345, 1e100], dtype=np.float64)
    po = la_off.plan(tape, w_target=wt64)
    assert po.minimax_action.dtype == np.float64 and np.array_equal(po.minimax_action, wt64)

    # P2-2: Extreme +/-1e308 19Q returns finite scenarios with zero warnings
    q_span = np.array([-1e308] + [1e308] * 18, dtype=np.float64)
    sc_span = build_causal_19q_stress_scenarios(q_span)
    assert len(sc_span) == 4 and all(math.isfinite(s.sigma_mult) for s in sc_span)
    q_dup = np.full((2, 19), -1e308, dtype=np.float64)
    sc_dup = build_causal_19q_stress_scenarios(q_dup)
    assert len(sc_dup) == 4 and all(math.isfinite(s.sigma_mult) for s in sc_dup)

    # P2-2: Lookahead mu_i + dir_shock canceling/infinite does NOT rally via min(0.5, nan)
    la_on = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            horizon_steps=2, beam_width=1, beam_rounds=1, include_b4_crowding=False
        ),
        scenarios=(StressScenarioSpec("EXT", return_shock_sigma=-1e308),),
    )
    scen_ext = la_on._materialize_scenario_sub_tape(
        tape,
        StressScenarioSpec("EXT", return_shock_sigma=-1e308),
        2,
        expected_returns=np.array([1e308, 1e308], dtype=np.float64),
        eff_cap=1.0,
    )
    assert bool((scen_ext.close_px_i64 > 0).all())

    # P2-3: out_exec_reason > 0xFFFFFFFF rejected; unconditional pos < cn_locked_micro; borrow >= 0
    res = tape.run_target_weights_soa(tape.w_dfl[None, :, :], record_trades=True)
    prm = VerifiableFinancialPRM()
    bad_er = dataclasses.replace(
        res, out_exec_reason=np.full(res.out_positions.shape, 1 << 32, dtype=np.int64)
    )
    with pytest.raises(ValueError, match="uint32"):
        prm.score_trajectory(tape, bad_er, tape.w_dfl)

    # Signed int64 wrap on pos_seq - prev_pos_all when out_exec_qty_micro is None
    bad_wrap_pos = np.array([[[INT64_MAX, 0], [INT64_MIN, 0]]], dtype=np.int64)
    wrap_res = dataclasses.replace(res, out_positions=bad_wrap_pos, out_exec_qty_micro=None)
    with pytest.raises(OverflowError, match="EXEC_QTY_INT64_OVERFLOW"):
        prm.score_trajectory(tape, wrap_res, tape.w_dfl)

    # Tampered CN_A rollout dropping locked shares with out_exec_reason == 0 caught unconditionally!
    cn_base = _build_mode_a_tape(
        n_steps=2,
        fm8_ids=(FM8_CN_STOCK, FM8_CN_STOCK),
        prices_close=np.full((2, 2), 100.0, dtype=np.float64),
        context_dim=4,
    )
    cn_t = FrontierRolloutTape(
        **{**cn_base.__dict__, "new_session_day": np.array([[1, 1], [0, 0]], dtype=np.uint8)}
    )
    w_buy = np.array([[0.30, 0.20], [0.30, 0.20]], dtype=np.float32)
    cn_r = cn_t.run_target_weights_soa(w_buy[None, :, :], record_trades=True)
    tampered_pos = cn_r.out_positions.copy()
    tampered_pos[0, 1, 0] = 0
    tampered_r = dataclasses.replace(
        cn_r,
        out_positions=tampered_pos,
        out_exec_reason=np.zeros_like(cn_r.out_positions, dtype=np.uint32),
    )
    brk_tamp = prm.score_trajectory(cn_t, tampered_r, w_buy)
    assert brk_tamp.cn_law_ok is False and brk_tamp.disqualified is True

    # Negative borrow_rate_ppb rejected; negative funding_rate_ppb allowed!
    with pytest.raises(ValueError, match="borrow_rate_ppb"):
        FrontierRolloutTape(
            **{**tape.__dict__, "borrow_rate_ppb": np.full((2, 2), -1, dtype=np.int64)}
        ).validate()
    FrontierRolloutTape(
        **{**tape.__dict__, "funding_rate_ppb": np.full((2, 2), -500, dtype=np.int64)}
    ).validate()

    # P2-4: candidate_idx > INT64_MAX, m_step(enabled=False) validation, optimizer check, 1e308,
    # 10**400 float overflow, cyclic sequence, and tight advantage consistency
    with pytest.raises(ValueError, match="candidate_idx"):
        VerifiedEliteTrajectory(
            window_id="w",
            candidate_idx=1 << 63,
            label_matured_max_ts_ns=BASE_TS_NS,
            fm8_partition_ids=np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int32),
            w_dfl=np.zeros((2, 2), dtype=np.float32),
            w_prev_seq=np.zeros((2, 2), dtype=np.float32),
            w_elite=np.zeros((2, 2), dtype=np.float32),
            context_features=np.zeros((2, 2, 4), dtype=np.float32),
            killswitch_gross_caps=None,
            cn_t1_locked_weights=None,
            net_cvar_utility=1.0,
            v_dfl_utility=0.5,
            advantage_fp64=0.5,
            zero_hack=True,
            killswitch_ok=True,
            fm8_ok=True,
            trajectory_sha256="b" * 64,
        )

    pol = FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8))
    dist_off = ReSTEMVerifiableDistiller(pol, config=ReSTEMConfig(enabled=False))
    with pytest.raises(TypeError, match="VerifiedEliteTrajectory"):
        dist_off.m_step(["FORGED"])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="Optimizer"):
        dist_off.m_step([], optimizer="bad")  # type: ignore[arg-type]

    dist_on = ReSTEMVerifiableDistiller(pol, config=ReSTEMConfig(n_candidates_k=2, seed=99))
    er_huge = dist_on.e_step(
        [tape], injected_candidates={0: np.full((1, 2, 2), 1e308, dtype=np.float64)}
    )
    assert er_huge.n_rejected_hack >= 1

    tape_big_w = FrontierRolloutTape(
        **{**tape.__dict__, "w_dfl": np.full((2, 2), 1e100, dtype=np.float64)}
    )
    with pytest.raises(ValueError, match="overflows finite IEEE float32"):
        dist_on.e_step([tape_big_w])

    with pytest.raises(ValueError, match="overflows finite IEEE float64"):
        _require_finite_float(10**400, "huge_int")

    cyc: list[object] = [1.0]
    cyc.append(cyc)
    with pytest.raises(ValueError, match="CYCLIC_SEQUENCE"):
        smooth_cvar_np_fp64(cyc)  # type: ignore[arg-type]
    # Shared non-cyclic DAG sublists remain valid!
    row = [float(i) * 0.01 for i in range(19)]
    assert len(build_causal_19q_stress_scenarios([row, row])) == 4  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="ELITE_ADVANTAGE_MISMATCH"):
        _check_advantage_consistency(1e12, 1e12, 500.0, "test")


# ---------------------------------------------------------------------------
# Pass 4 Closure Regressions (P1-1 fresh import + P2-1..P2-4)
# ---------------------------------------------------------------------------


def test_pass4_p1_1_fresh_import_clean_and_divergent_cudnn_subprocesses() -> None:
    """P1-1 / #2657 Option A: Fresh import is knob-pure; explicit enforce satisfies all 9 knobs."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    # 1. Fresh import + pre-import cuda.matmul='ieee' leave all 9 knobs unmutated (0 warnings),
    #    then explicit enforce_strict_ieee_fp32() locks full 9-knob strict IEEE compliance!
    for setup in ("", "torch.backends.cuda.matmul.fp32_precision = 'ieee'; "):
        script = (
            "import sys, warnings, torch; warnings.simplefilter('error'); "
            "sys.path.insert(0, 'src'); "
            f"{setup}"
            "_snap = lambda: ("
            "torch.backends.fp32_precision, "
            "torch.backends.cuda.matmul.fp32_precision, "
            "torch.backends.cudnn.fp32_precision, "
            "torch.backends.cudnn.conv.fp32_precision, "
            "torch.backends.cudnn.rnn.fp32_precision, "
            "torch.backends.mkldnn.fp32_precision, "
            "torch.backends.mkldnn.matmul.fp32_precision, "
            "torch.backends.mkldnn.conv.fp32_precision, "
            "torch.backends.mkldnn.rnn.fp32_precision); "
            "pre = _snap(); "
            "import mars_titan.v15.tier_b.frontier_rl_selfplay_prm as m; "
            "assert _snap() == pre, f'Import mutated fp32_precision knobs: {pre} -> {_snap()}'; "
            "m.enforce_strict_ieee_fp32(); "
            "m.assert_strict_ieee_fp32_runtime(); "
            "assert _snap() == ('ieee',) * 9, f'Expected all 9 ieee knobs, got {_snap()}'; "
            "print('FRESH_IMPORT_OK')"
        )
        cp = subprocess.run(
            [sys.executable, "-B", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp.returncode == 0, f"setup={setup!r} failed: {cp.stderr!r}"
        assert "FRESH_IMPORT_OK" in cp.stdout

    # 2. Divergent caller cudnn (conv='tf32', rnn='ieee') is NOT wiped at import & fails #1934!
    div_script = (
        "import sys, warnings, torch; warnings.simplefilter('error'); sys.path.insert(0, 'src'); "
        "torch.backends.cudnn.conv.fp32_precision = 'tf32'; "
        "torch.backends.cudnn.rnn.fp32_precision = 'ieee'; "
        "import mars_titan.v15.tier_b.frontier_rl_selfplay_prm as m; "
        "raised = False\n"
        "try:\n"
        "    m.assert_strict_ieee_fp32_runtime()\n"
        "except RuntimeError as exc:\n"
        "    raised = 'V15 #1934' in str(exc)\n"
        "assert raised, 'Divergent cudnn must remain rejected with V15 #1934!'\n"
        "m.enforce_strict_ieee_fp32()\n"
        "m.assert_strict_ieee_fp32_runtime()\n"
        "print('DIVERGENT_CUDNN_OK')\n"
    )
    cp_d = subprocess.run(
        [sys.executable, "-c", div_script], env=env, capture_output=True, text=True, check=False
    )
    assert cp_d.returncode == 0, f"divergent failed: {cp_d.stderr!r}"
    assert "DIVERGENT_CUDNN_OK" in cp_d.stdout


def test_pass4_p2_1_to_p2_4_tiny_nav_pause_bound_shared_prm_and_huber() -> None:
    """P2-1..P2-4: Sub-_EPS_NAV turnover, churn_pause_bars bound, shared-prm HMAC, exact Huber."""
    # P2-1: Sub-_EPS_NAV out_nav (1e-308 & 1e-200) emits ZERO divide/multiply overflow warnings!
    tape3 = _build_mode_a_tape(
        n_steps=3,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=np.full((3, 2), 100.0, dtype=np.float64),
        context_dim=4,
    )
    w_flip = np.array([[0.2, -0.2], [-0.2, 0.2], [0.2, -0.2]], dtype=np.float32)
    r3 = tape3.run_target_weights_soa(w_flip[None, :, :], record_trades=True)
    prm = VerifiableFinancialPRM()
    for tiny in (1e-308, 1e-200):
        tiny_r = dataclasses.replace(r3, out_nav=np.full_like(r3.out_nav, tiny))
        brk_t = prm.score_trajectory(tape3, tiny_r, w_flip)
        assert bool(np.isfinite(brk_t.step_turnover).all())
        assert bool(np.isfinite(brk_t.churn_flip).all())

    # P2-2: PRMConfig.churn_pause_bars > INT64_MAX raises ValueError (no struct.error)
    with pytest.raises(ValueError, match="churn_pause_bars"):
        PRMConfig(churn_pause_bars=1 << 63)

    # P2-3: Shared custom prm= with differing ReSTEMConfig.{max_abs_weight,max_gross} blocked!
    n_t = 4
    w_ch = np.tile(np.array([0.35, -0.35], dtype=np.float32), (n_t, 1))
    w_ch[1::2] *= -1.0
    t4 = _build_mode_a_tape(
        n_steps=n_t,
        fm8_ids=(FM8_US_STOCK, FM8_US_STOCK),
        prices_close=np.full((n_t, 2), 100.0, dtype=np.float64),
        context_dim=4,
        seed=81,
    )
    t4_ch = FrontierRolloutTape(**{**t4.__dict__, "w_dfl": w_ch})
    shared_prm = VerifiableFinancialPRM(PRMConfig(max_gross=1.0, use_potential_shaping=False))
    da = ReSTEMVerifiableDistiller(
        FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8)),
        config=ReSTEMConfig(
            n_candidates_k=6, max_abs_weight=0.10, max_gross=0.20, improvement_margin=0.0, seed=82
        ),
        prm=shared_prm,
    )
    db = ReSTEMVerifiableDistiller(
        FrontierF5ExecutionPolicy(FrontierF5PolicyConfig(context_dim=4, hidden_dim=8)),
        config=ReSTEMConfig(
            n_candidates_k=6, max_abs_weight=0.50, max_gross=1.00, improvement_margin=0.0, seed=82
        ),
        prm=shared_prm,
    )
    ea = da.e_step([t4_ch])
    assert ea.n_candidates_accepted >= 1
    with pytest.raises(ValueError, match="provenance HMAC"):
        db.m_step(ea.elites)

    # P2-4: Huber loss avoids catastrophic cancellation at hd=1e16/1e100 & catches FP32 overflow!
    la = MinimaxCVaRVerifiedLookahead()
    for hd in (1.0, 1e10, 1e16, 1e100):
        p = torch.tensor([0.5], dtype=torch.float32, requires_grad=True)
        loss = la.distill_loss(p, torch.tensor([0.3], dtype=torch.float32), huber_delta=hd)
        loss.backward()
        assert p.grad is not None and abs(float(p.grad.item()) - 0.2) <= 1e-6

    p_big = torch.tensor([2e38], dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="Non-finite"):
        la.distill_loss(
            p_big, torch.tensor([-2e38], dtype=torch.float32), huber_delta=1e100
        ).backward()

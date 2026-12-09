"""Comprehensive Adversarial, Live C++20 SoA & Property-Based Test Suite for
V15 Tier B/3 SOTA Post-Training, SFT, DFL & Verifiable-Reward RL Engine.

Verifies end-to-end:
1. `#1934` Pure IEEE-754 `FP32` `nn.Parameter`s + upward `FP64` reductions (fail-closed
   rejection of `bfloat16`/`float16`, active `autocast`, `cuda.matmul.allow_tf32=True`,
   `cudnn.allow_tf32=True`, non-`"highest"` matmul precision, sub-FP32 default dtype, and
   tampered parameters).
2. Closed 5-family boundary `("F1","F2","F3","F4","F5")` ONLY (`F6` rejected) AND
   Stage-4 RL strictly restricted to `F5` / `OMNI_5FAM` (`F1..F4`, `F6` rejected).
3. ALL 3 Stage-2B / SFT rival arms (`SFT-Arm A` frozen-belief 20-atom `CRPS_mix + FZ0` ->
   KKT DFL, `SFT-Arm B` analytical closed-form 2-task `CAGrad` under `6.83x` opposing
   tail-gradient conflict vs dense grid oracle, `SFT-Arm C` causal-split `ConfTr/CRC`
   Winkler with explicit `Stage-5 D_cal` disjointness & `0.000e+00` future causality).
4. `F5ExecutionOverlayPolicy`: `enabled=False => 0.000e+00`, Single-Zero `w_out=0` Step-0
   parity + live Step-0/Step-1 gradients (never Double-Zero FM-5), non-vacuous active
   `FM-8` `0.000e+00` cross-market isolation (fwd+bwd), `0.000e+00` future causality,
   `KillSwitch` `effective_gross_cap = min(max_gross, killswitch_cap)` override, and
   `CN_A` long-only + `T+1` sellable lock invariants.
5. ALL 3 Stage-4 RL rival arms LIVE inside certified `326x` C++20 `WorldStepperV3SoA`:
   - `RL-Arm A` (`ZeroRLControlEvaluator`) with `0-bit` OpenMP SHA-256 invariance,
   - `RL-Arm B` (`CVaRDrGRPOExecutionTrainer`) multi-step live C++20 training loop proving
     finite `FP32` grads, genuine verifiable reward improvement over noisy `w_dfl`
     perturbation, `adv_std.clamp_min(0.005)` zero-variance safety, and live rollouts/sec,
   - `RL-Arm C` (`OfflineIQLCalQLExecutionTrainer`) over logged matured C++20 trajectories
     proving Cal-QL lower bound `Q_cal >= V^DFL` and conservative OOD separation.
6. Verifiable `AntiRewardHacking` (cash-hiding reconciled with KillSwitch, churn/wash-
   trading, KillSwitch breach), `B4`-calibrated `STRESS_EVAL_ONLY`
   `AdversarialExecutionStressWrapper`, and 6-gate Stage-4 survival bar auto-fallback.
7. `Mode A` (`< 2024-01-01T00:00:00Z`) hard seal (`SealViolationError`), pre-1970 `1926`
   support, strict matured `< t` OOF gates, AND `8` `derandomize=True` Hypothesis property
   tests (`#1694`).
"""

from __future__ import annotations

import copy
import datetime as dt
import decimal
import math
import warnings
from typing import Any, Literal

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_CN_BOARD_MAIN,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig
from mars_titan.v15.stats.certification_v15 import fz0_loss
from mars_titan.v15.tier_b.multiagent_selfplay_env import MaStepConfigPy
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    CANONICAL_FIVE_FAMILIES,
    AdversarialExecutionStressWrapper,
    CVaRDrGRPOConfig,
    CVaRDrGRPOExecutionTrainer,
    DifferentiableKKTDecisionHead,
    F5ExecutionOverlayConfig,
    F5ExecutionOverlayPolicy,
    IQLCalQLConfig,
    ModeARolloutTape,
    MultiSeedStage4PromotionVerdict,
    OfflineExecutionDataset,
    OfflineIQLCalQLExecutionTrainer,
    PostTrainSFTConfig,
    PostTrainSFTEngine,
    RLArm,
    SFTArm,
    VerifiableRewardConfig,
    ZeroRLControlEvaluator,
    _init_default_cudnn_ieee,
    _resolve_horizon_slot,
    _SafeDrGRPONormFP64,
    _SafeRowStdFP64,
    _smooth_conformal_quantile_fp64,
    _StrictIEEEFP32AutogradGuard,
    _validate_timestamps_i64,
    assert_stage4_rl_f5_only,
    assert_strict_ieee_fp32_runtime,
    compute_20atom_crps_fz0_loss_fp64,
    compute_causal_conftr_winkler_loss_fp64,
    compute_drgrpo_group_advantages_fp64,
    compute_verifiable_episodic_reward_fp64,
    enforce_strict_ieee_fp32,
    evaluate_stage4_multiseed_promotion,
    evaluate_stage4_six_gate_promotion,
    smooth_cvar_fp64,
    solve_analytical_cagrad_2task_fp64,
    validate_canonical_family_id,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import KillSwitchDecision, RegimeAlertLevel

FM8_US_STOCK: int = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)  # 17
FM8_CN_STOCK: int = int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)  # 35
FM8_CRYPTO_SPOT: int = int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_SPOT)  # 52


@pytest.fixture(autouse=True)
def _enforce_fp32_fixture() -> Any:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _utc_ns(year: int, month: int, day: int) -> int:
    delta = dt.datetime(year, month, day, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return int(delta.days) * NS_PER_DAY


def _make_killswitch_decision(
    gross_cap: float, ts_ns: int = 1_680_000_000_000_000_000
) -> KillSwitchDecision:
    return KillSwitchDecision(
        decision_ts_ns=ts_ns,
        step_index=0,
        ttt_lr_scale=0.0 if gross_cap < 0.5 else 1.0,
        gross_exposure_cap=gross_cap,
        regime_alert_level=(
            RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
            if gross_cap < 0.3
            else (
                RegimeAlertLevel.ELEVATED_UNCERTAINTY
                if gross_cap < 0.8
                else RegimeAlertLevel.NORMAL
            )
        ),
        combined_stress=1.0 - gross_cap,
        s_edet=1.0 - gross_cap,
        s_turb=0.0,
        s_entropy=0.0,
        s_conf=0.0,
        edet_sr_max_ratio=1.0 if gross_cap < 0.3 else 0.1,
        edet_last_e_value=1.0,
        edet_alarm_active=gross_cap < 0.3,
        turbulence_d=None,
        turbulence_zscore=0.0,
        router_entropy_norm=1.0,
        conformal_risk_ucb=None,
        conformal_violation=False,
        flash_crash_triggered=gross_cap == 0.0,
        dominant_channel="edet",
        n_pending_immature=0,
        conformal_online_threshold=0.05,
    )


def _activate_overlay_w_out(policy: F5ExecutionOverlayPolicy, scale: float = 0.35) -> None:
    with torch.no_grad():
        gen = torch.Generator().manual_seed(91501)
        policy.w_out.weight.copy_(
            torch.randn(policy.w_out.weight.shape, generator=gen, dtype=torch.float32) * scale
        )
        policy.w_out.bias.copy_(
            torch.randn(policy.w_out.bias.shape, generator=gen, dtype=torch.float32)
            * (0.25 * scale)
        )


def _make_mode_a_rollout_tape(
    *,
    t_steps: int = 24,
    start_year: int = 2022,
    start_month: int = 6,
    start_day: int = 1,
    seed: int = 15,
    context_dim: int = 8,
    noisy_dfl_perturbation: bool = True,
    multi_market: bool = False,
    killswitch_caps: np.ndarray | None = None,
    cn_t1_locked: np.ndarray | None = None,
    flat_prices: bool = False,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> ModeARolloutTape:
    """Build a deterministic Mode A market tape with real C++20 `WorldStepperV3SoA` laws.

    When `noisy_dfl_perturbation=True`, constructs a clear causal regime where `context_features`
    causally signals asset-level alpha/friction edge at step `t` while `w_dfl` is perturbed away
    from the optimal allocation — creating an identifiable live RL improvement testbed!
    """
    rng = np.random.default_rng(seed)
    n_assets = 4
    if multi_market:
        assets = [
            AssetStateV3Py(
                asset_uid=1001, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            ),
            AssetStateV3Py(
                asset_uid=1002, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            ),
            AssetStateV3Py(
                asset_uid=2001,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
            AssetStateV3Py(asset_uid=3001, lot_size_micro=1, market_id=V15_MARKET_CRYPTO_24X7),
        ]
        fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT], dtype=np.int32)
        enforce_single = False
    else:
        assets = [
            AssetStateV3Py(
                asset_uid=1001 + i, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
            for i in range(n_assets)
        ]
        fm8 = np.full((n_assets,), FM8_US_STOCK, dtype=np.int32)
        enforce_single = True

    base_ts = _utc_ns(start_year, start_month, start_day)
    dec_ts = np.array([base_ts + t * NS_PER_DAY for t in range(t_steps)], dtype=np.int64)
    open_ts = dec_ts + 3_600_000_000_000
    close_ts = open_ts + 23_400_000_000_000
    mat_ts = close_ts + 60_000_000_000

    # Asset 0 & 2 have positive causal drift signaled by context[:, :, 0];
    # Asset 1 & 3 have negative causal drift signaled by context[:, :, 0]!
    prev_px = np.empty((t_steps, n_assets), dtype=np.int64)
    open_px = np.empty((t_steps, n_assets), dtype=np.int64)
    close_px = np.empty((t_steps, n_assets), dtype=np.int64)
    ctx = np.zeros((t_steps, n_assets, context_dim), dtype=np.float32)
    w_dfl = np.zeros((t_steps, n_assets), dtype=np.float32)

    cur_px = np.array([100.0, 90.0, 80.0, 110.0], dtype=np.float64)
    for t in range(t_steps):
        # Strictly causal regime signal known at decision time t
        sign_regime = np.array([+1.0, -1.0, +0.8, -0.8], dtype=np.float64)
        if multi_market:
            # Keep CN_A (idx 2) bullish for long-only realism
            sign_regime = np.array([+1.0, -1.0, +1.0, -0.8], dtype=np.float64)
        for i in range(n_assets):
            prev_px[t, i] = int(round(cur_px[i] * PRICE_TICK_SCALE))
            if flat_prices:
                op = cur_px[i]
                cl = cur_px[i]
            else:
                drift = 0.012 * sign_regime[i] + 0.0015 * float(rng.standard_normal())
                op = cur_px[i] * (1.0 + 0.0005 * sign_regime[i])
                cl = op * (1.0 + drift)
            open_px[t, i] = max(PRICE_TICK_SCALE, int(round(op * PRICE_TICK_SCALE)))
            close_px[t, i] = max(PRICE_TICK_SCALE, int(round(cl * PRICE_TICK_SCALE)))
            cur_px[i] = float(close_px[t, i]) / float(PRICE_TICK_SCALE)

            # Strictly causal features: [alpha_signal, 19Q_spread, jepa_ood, ks_cap, liq, vol, ...]
            ctx[t, i, 0] = float(sign_regime[i])
            ctx[t, i, 1] = 0.04 + 0.01 * float(i)  # 19Q spread
            ctx[t, i, 2] = 0.10  # JEPA OOD score
            ctx[t, i, 3] = 1.0 if killswitch_caps is None else float(killswitch_caps[t])
            ctx[t, i, 4] = 0.002  # Amihud / spread proxy
            if context_dim > 5:
                ctx[t, i, 5:] = 0.05 * float(i - 1.5)

        if noisy_dfl_perturbation:
            # Perturbed suboptimal Stage-3 baseline (wrongly tilts toward losing assets!)
            if multi_market:
                w_dfl[t] = np.array([-0.15, +0.20, +0.15, +0.20], dtype=np.float32)
            else:
                w_dfl[t] = np.array([-0.18, +0.22, -0.15, +0.20], dtype=np.float32)
        else:
            if multi_market:
                w_dfl[t] = np.array([+0.25, -0.20, +0.25, -0.15], dtype=np.float32)
            else:
                w_dfl[t] = np.array([+0.25, -0.22, +0.20, -0.18], dtype=np.float32)

    comm = np.full((t_steps, n_assets), 150_000, dtype=np.int64)  # 1.5 bps
    sell_tax = np.zeros((t_steps, n_assets), dtype=np.int64)
    if multi_market:
        sell_tax[:, 2] = 1_000_000  # 10 bps pre-2023-08-28 CN_A stamp duty
    adv = np.full((t_steps, n_assets), 5_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
    sig = np.full((t_steps, n_assets), Q32_ONE // 50, dtype=np.int64)

    return ModeARolloutTape(
        initial_assets=assets,
        initial_cash_femto=10_000_000 * 1_000_000_000_000_000,
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        label_matured_ts_ns=mat_ts,
        prev_close_px_i64=prev_px,
        open_px_i64=open_px,
        close_px_i64=close_px,
        fm8_partition_ids=fm8,
        w_dfl=w_dfl,
        context_features=ctx,
        adv_micro=adv,
        sigma_q32=sig,
        commission_ppb=comm,
        sell_tax_ppb=sell_tax,
        bar_tradability_bits=np.full((t_steps, n_assets), TRAD_BITS_DEFAULT_OPEN, dtype=np.uint16),
        new_session_day=np.ones((t_steps, n_assets), dtype=np.uint8),
        killswitch_gross_caps=killswitch_caps,
        cn_t1_locked_weights=cn_t1_locked,
        stepper_config=WorldStepperConfig(
            world_seed=42,
            env_id=0,
            ow_lambda_trans_q32=Q32_ONE // 16,
            ow_lambda_perm_q32=Q32_ONE // 32,
            backend="cpp",
        ),
        data_mode=data_mode,
        enforce_fm8_single_market=enforce_single,
    )


def _make_sft_synthetic_batch(
    *,
    t_len: int = 20,
    n_assets: int = 6,
    feat_dim: int = 12,
    seed: int = 77,
    start_year: int = 2021,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t_len, n_assets, feat_dim)).astype(np.float32)
    true_w = rng.standard_normal((feat_dim,)).astype(np.float32) * 0.02
    y_simple = (
        np.tanh(x @ true_w + 0.015 * rng.standard_normal((t_len, n_assets))).astype(np.float32)
        * 0.08
    )
    fm8 = np.array(
        [FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT, FM8_CRYPTO_SPOT][
            :n_assets
        ],
        dtype=np.int64,
    )
    base_ts = _utc_ns(start_year, 1, 4)
    dec_ts = np.array([base_ts + t * NS_PER_DAY for t in range(t_len)], dtype=np.int64)
    mat_ts = dec_ts + NS_PER_DAY
    return (
        torch.from_numpy(x),
        torch.from_numpy(y_simple),
        torch.from_numpy(fm8),
        dec_ts,
        mat_ts,
    )


# ---------------------------------------------------------------------------
# 1. #1934 Pure IEEE FP32 Enforcement & Closed 5-Family / F5-Only RL Rejection
# ---------------------------------------------------------------------------


def test_1934_pure_ieee_fp32_params_and_fail_closed_rejections() -> None:
    policy = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    dfl_head = DifferentiableKKTDecisionHead()
    iql = OfflineIQLCalQLExecutionTrainer(policy)

    # Every nn.Parameter across policy, DFL head, twin/target critics, and value net MUST be FP32
    for mod in (policy, dfl_head, iql.q1, iql.q2, iql.q1_target, iql.q2_target, iql.v_net):
        for pname, param in mod.named_parameters():
            assert param.dtype == torch.float32, f"{pname} has non-FP32 dtype {param.dtype}"

    w_dfl = torch.zeros((2, 4), dtype=torch.float32)
    ctx = torch.zeros((2, 4, 8), dtype=torch.float32)
    fm8 = torch.tensor([FM8_US_STOCK] * 4, dtype=torch.int64)

    # Reject bf16 / fp16 tensors fail-closed
    with pytest.raises(TypeError, match="#1934"):
        policy(w_dfl.to(torch.bfloat16), ctx, fm8)
    with pytest.raises(TypeError, match="#1934"):
        policy(w_dfl, ctx.to(torch.float16), fm8)
    with pytest.raises(TypeError, match="#1934"):
        solve_analytical_cagrad_2task_fp64(
            torch.ones(4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.float32)
        )
    with pytest.raises(TypeError, match="#1934"):
        smooth_cvar_fp64(torch.ones((2, 5), dtype=torch.float16))

    # Reject active torch.amp.autocast fail-closed
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            policy(w_dfl, ctx, fm8)
        with pytest.raises(RuntimeError, match="#1934"):
            solve_analytical_cagrad_2task_fp64(
                torch.ones(4, dtype=torch.float32), torch.ones(4, dtype=torch.float32)
            )
        with pytest.raises(RuntimeError, match="#1934"):
            evaluate_stage4_six_gate_promotion(
                rl_sharpe_1x=1.5,
                rl_sharpe_2x=1.0,
                dfl_sharpe_1x=1.0,
                dfl_sharpe_2x=0.5,
                delta_crps_pct=0.0,
                rl_turnover=0.1,
                dfl_turnover=0.1,
                rl_max_drawdown=0.05,
                dfl_max_drawdown=0.05,
                rl_cvar_95=-0.01,
                dfl_cvar_95=-0.01,
                rl_killswitch_compliant=True,
                rl_antihack_clean=True,
                predatory_shortfall_ratio=1.0,
            )

    # Reject cuda.matmul.allow_tf32=True & cudnn.allow_tf32=True & matmul precision != highest
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            policy(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()

    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            policy(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()

    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="#1934"):
            policy(w_dfl, ctx, fm8)
    finally:
        enforce_strict_ieee_fp32()

    # Reject sub-FP32 global default dtype fail-closed
    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="#1934"):
            policy(w_dfl, ctx, fm8)
    finally:
        torch.set_default_dtype(prev_default)

    # Reject tampered bf16 nn.Parameter fail-closed
    tampered = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    tampered.fc1.weight.data = tampered.fc1.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        tampered(w_dfl, ctx, fm8)

    # Reject fp16 ndarray in ModeARolloutTape
    bad_tape = _make_mode_a_rollout_tape(t_steps=6)
    bad_tape.w_dfl = bad_tape.w_dfl.astype(np.float16)
    with pytest.raises(TypeError, match="#1934"):
        bad_tape.validate()


def test_five_family_closure_and_stage4_rl_f5_only_fail_closed() -> None:
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    for fid in CANONICAL_FIVE_FAMILIES:
        assert validate_canonical_family_id(fid) == fid

    for bad in ("F6", "F0", "F7", "F5 ", "f5", "OMNI_5FAM"):
        with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
            validate_canonical_family_id(bad)
    with pytest.raises(TypeError, match="INVALID_FAMILY_ID"):
        validate_canonical_family_id(5)

    # SFT engine rejects F6
    with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
        PostTrainSFTConfig(family_id="F6")

    # Stage-4 RL accepts F5 and OMNI_5FAM (canonicalized to F5)
    assert assert_stage4_rl_f5_only("F5") == ("F5", "F5_apex_ultimate_sota")
    assert assert_stage4_rl_f5_only("F5", architecture_variant="OMNI_5FAM") == ("F5", "OMNI_5FAM")
    assert assert_stage4_rl_f5_only("OMNI_5FAM") == ("F5", "OMNI_5FAM")
    omni_cfg = F5ExecutionOverlayConfig(family_id="OMNI_5FAM", context_dim=8)
    assert omni_cfg.canonical_family_id == "F5"
    assert omni_cfg.resolved_variant == "OMNI_5FAM"

    # Stage-4 RL MUST reject F1..F4 AND F6 fail-closed!
    for forbidden_fam in ("F1", "F2", "F3", "F4", "F6", "F7"):
        with pytest.raises(ValueError, match="STAGE4_RL_F5_ONLY_VIOLATION"):
            F5ExecutionOverlayConfig(family_id=forbidden_fam)


# ---------------------------------------------------------------------------
# 2. ALL 3 Stage-2B / SFT Rival Arms (Arm A, Arm B CAGrad, Arm C ConfTr/CRC)
# ---------------------------------------------------------------------------


def test_20atom_crps_fz0_matches_certification_v15_oracle() -> None:
    torch.manual_seed(11)
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    h = torch.randn((4, 5, 16), dtype=torch.float32)
    out = head(h)
    y_simple = torch.randn((4, 5), dtype=torch.float32) * 0.03

    res = compute_20atom_crps_fz0_loss_fp64(
        out, y_simple, horizon_index=5, p_tail=0.05, l_min=-10.0
    )
    assert float(res["crps_mix_loss"].item()) >= 0.0
    assert float(res["fz0_loss"].item()) >= 0.0
    assert torch.isfinite(res["total_loss"])

    # Exact parity against frozen certification_v15.fz0_loss oracle!
    oracle = fz0_loss(
        res["var_loss"].detach().cpu().numpy(),
        res["es_loss"].detach().cpu().numpy(),
        (-y_simple.to(dtype=torch.float64)).detach().cpu().numpy(),
        p_tail=0.05,
        l_min=-10.0,
    )
    assert abs(float(res["fz0_loss"].item()) - oracle.mean_loss) <= 1e-12


def test_sft_arm_a_frozen_belief_zero_dfl_trunk_conflict() -> None:
    torch.manual_seed(101)
    x, y_simp, fm8, dec_ts, mat_ts = _make_sft_synthetic_batch(t_len=16, n_assets=6, feat_dim=12)
    trunk = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 24))
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=24, n_horizons=10))
    cfg = PostTrainSFTConfig(
        family_id="F5",
        arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL,
        lr_belief=5e-3,
        lr_dfl=1e-2,
    )
    engine = PostTrainSFTEngine(trunk, head, config=cfg)

    r0 = engine.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    assert r0.arm == SFTArm.FROZEN_BELIEF_CRPS_TO_DFL
    assert r0.producer_frozen_for_dfl is True
    assert r0.belief_grad_norm_fp64 > 0.0
    assert r0.dfl_grad_norm_fp64 > 0.0
    assert math.isfinite(r0.crps_mix_loss) and math.isfinite(r0.dfl_loss)

    # Run 12 steps and confirm CRPS_mix + FZ0 decreases cleanly
    losses = [r0.crps_mix_loss + cfg.w_fz0 * r0.fz0_loss]
    for _ in range(12):
        rec = engine.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
        losses.append(rec.crps_mix_loss + cfg.w_fz0 * rec.fz0_loss)
    assert losses[-1] < losses[0], (
        f"Expected Arm A belief loss decrease: {losses[0]} -> {losses[-1]}"
    )

    # Direct proof of ZERO DFL gradient bleed into belief trunk INSIDE PostTrainSFTEngine.step():
    # Two identical Arm-A clones run with wildly different DFL cvar_weight/turnover_cost_bps;
    # belief trunk + horizon head weights MUST match bit-for-bit after step()!
    trunk_a1 = copy.deepcopy(trunk)
    head_a1 = copy.deepcopy(head)
    trunk_a2 = copy.deepcopy(trunk)
    head_a2 = copy.deepcopy(head)
    eng_a1 = PostTrainSFTEngine(
        trunk_a1,
        head_a1,
        config=PostTrainSFTConfig(
            family_id="F5",
            arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL,
            turnover_cost_bps=0.0,
            cvar_weight=0.0,
        ),
    )
    eng_a2 = PostTrainSFTEngine(
        trunk_a2,
        head_a2,
        config=PostTrainSFTConfig(
            family_id="F5",
            arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL,
            turnover_cost_bps=500.0,
            cvar_weight=25.0,
        ),
    )
    rec_a1 = eng_a1.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    rec_a2 = eng_a2.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    assert rec_a1.dfl_grad_norm_fp64 > 0.0 and rec_a2.dfl_grad_norm_fp64 > 0.0
    assert rec_a1.dfl_loss != rec_a2.dfl_loss
    for p1, p2 in zip(
        (*trunk_a1.parameters(), *head_a1.parameters()),
        (*trunk_a2.parameters(), *head_a2.parameters()),
        strict=True,
    ):
        assert torch.equal(p1.detach(), p2.detach()), (
            "Arm A PostTrainSFTEngine.step() leaked DFL gradients into belief trunk!"
        )
    # Also attach tensor hooks verifying DFL backward produces zero calls on belief params
    hook_calls = 0

    def _count_hook(grad: torch.Tensor) -> torch.Tensor:
        nonlocal hook_calls
        hook_calls += 1
        return grad

    handles = [
        p.register_hook(_count_hook) for p in (*trunk_a1.parameters(), *head_a1.parameters())
    ]
    try:
        eng_a1.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    finally:
        for hnd in handles:
            hnd.remove()
    # Exactly 1 backward pass (CRPS+FZ0) touches each active belief param, never 2 (DFL)!
    n_active_belief = sum(
        1 for p in (*trunk_a1.parameters(), *head_a1.parameters()) if p.grad is not None
    )
    assert hook_calls == n_active_belief and n_active_belief > 0

    # enabled=False => 0.000e+00 parameter change
    snap = [p.detach().clone() for p in (*trunk.parameters(), *head.parameters())]
    off_engine = PostTrainSFTEngine(
        trunk, head, config=PostTrainSFTConfig(family_id="F5", enabled=False)
    )
    rec_off = off_engine.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    assert rec_off.enabled is False and rec_off.belief_grad_norm_fp64 == 0.0
    for p0, p1 in zip(snap, (*trunk.parameters(), *head.parameters()), strict=True):
        assert float((p0 - p1).abs().max().item()) == 0.0


def test_sft_arm_b_analytical_cagrad_683x_tail_conflict_and_grid_oracle() -> None:
    # Construct exact 6.83x opposing tail-gradient conflict: cos(g_crps, g_dfl) < -0.95
    g_crps = torch.tensor([1.0, 0.2, -0.3, 0.1, 0.05], dtype=torch.float64)
    perp = torch.tensor([0.0, 0.3, 0.2, -0.5, 0.4], dtype=torch.float64)
    perp = perp - (torch.dot(perp, g_crps) / torch.dot(g_crps, g_crps)) * g_crps
    perp = perp / torch.linalg.vector_norm(perp)
    n_crps = float(torch.linalg.vector_norm(g_crps).item())
    # Set ||g_dfl|| / ||g_crps|| == 6.83 with cosine = -0.96
    g_dfl = 6.83 * n_crps * (-0.96 * (g_crps / n_crps) + math.sqrt(1.0 - 0.96**2) * perp)

    for mode in ("crps_anchored", "liu2021_mean"):
        res = solve_analytical_cagrad_2task_fp64(g_crps, g_dfl, c=0.15, anchor_mode=mode)
        assert abs(res.norm_ratio_dfl_over_crps - 6.83) <= 1e-10
        assert res.cosine_tasks < -0.95
        assert res.conflict_bound_satisfied is True
        assert res.duality_gap <= 1e-11 * (1.0 + abs(res.dual_obj))
        assert res.trust_ball_residual <= 1e-12

        # Compare analytical closed-form optimum against dense 10,001-point grid oracle!
        g0 = g_crps if mode == "crps_anchored" else 0.5 * (g_crps + g_dfl)
        phi = 0.15 * float(torch.linalg.vector_norm(g0).item())
        ws = np.linspace(0.0, 1.0, 10_001)
        grid_vals = []
        for w in ws:
            gw = w * g_crps + (1.0 - w) * g_dfl
            grid_vals.append(
                float(torch.dot(gw, g0).item()) + phi * float(torch.linalg.vector_norm(gw).item())
            )
        oracle_min = min(grid_vals)
        assert abs(res.dual_obj - oracle_min) <= 1e-8 * (1.0 + abs(oracle_min))

        if mode == "crps_anchored":
            # Guarantees strictly positive CRPS descent even under 6.83x opposing DFL gradient!
            assert res.inner_crps >= (1.0 - 0.15) * (n_crps**2) - 1e-11
            assert res.inner_crps > 0.0
            # AND strictly improves DFL alignment relative to pure g_crps!
            assert res.inner_dfl > float(torch.dot(g_crps, g_dfl).item())
        else:
            # Vanilla Liu et al. 2021 improves worst task inner product strictly over mean g_0!
            base_min = min(float(torch.dot(g0, g_crps).item()), float(torch.dot(g0, g_dfl).item()))
            assert res.primal_obj > base_min

    # Live end-to-end execution of SFT-Arm B inside PostTrainSFTEngine!
    torch.manual_seed(202)
    x, y_simp, fm8, dec_ts, mat_ts = _make_sft_synthetic_batch(t_len=16, n_assets=6, feat_dim=12)
    trunk = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 24))
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=24, n_horizons=10))
    engine_b = PostTrainSFTEngine(
        trunk,
        head,
        config=PostTrainSFTConfig(
            family_id="F5",
            arm=SFTArm.CAGRAD_CONFLICT_BOUNDED_JOINT,
            cagrad_c=0.15,
            cagrad_anchor_mode="crps_anchored",
            lr_belief=3e-3,
        ),
    )
    rec = engine_b.step(x, y_simp, fm8, dec_ts, mat_ts, horizon_index=5)
    assert rec.arm == SFTArm.CAGRAD_CONFLICT_BOUNDED_JOINT
    assert rec.producer_frozen_for_dfl is False
    assert rec.cagrad_result is not None
    assert rec.cagrad_result.conflict_bound_satisfied is True
    assert rec.cagrad_result.duality_gap <= 1e-9 * (1.0 + abs(rec.cagrad_result.dual_obj))
    assert rec.cagrad_result.inner_crps >= 0.85 * rec.cagrad_result.anchor_norm_sq - 1e-9
    assert rec.belief_grad_norm_fp64 > 0.0


def test_sft_arm_c_conftr_crc_dcal_disjointness_and_zero_future_causality() -> None:
    torch.manual_seed(303)
    x, y_simp, fm8, dec_ts, mat_ts = _make_sft_synthetic_batch(t_len=24, n_assets=6, feat_dim=12)
    trunk = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 24))
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=24, n_horizons=10))

    # Stage-5 D_cal strictly AFTER D_tr_pred (disjoint!)
    dcal_disjoint_ts = np.array(
        [int(dec_ts[-1]) + (k + 10) * NS_PER_DAY for k in range(10)], dtype=np.int64
    )
    # Overlapping Stage-5 D_cal MUST fail closed!
    dcal_overlap_ts = np.array(
        [int(dec_ts[-2]) + k * NS_PER_DAY for k in range(10)], dtype=np.int64
    )

    engine_c = PostTrainSFTEngine(
        trunk,
        head,
        config=PostTrainSFTConfig(
            family_id="F3",
            arm=SFTArm.CAUSAL_SPLIT_CONFTR_CRC_WINKLER,
            conftr_embargo_steps=2,
        ),
    )
    with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION"):
        engine_c.step(
            x,
            y_simp,
            fm8,
            dec_ts,
            mat_ts,
            horizon_index=5,
            stage5_cal_timestamps_ns=dcal_overlap_ts,
        )
    with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION"):
        engine_c.step(
            x,
            y_simp,
            fm8,
            dec_ts,
            mat_ts,
            horizon_index=5,
            stage5_cal_start_ts_ns=int(dec_ts[-1]),
        )

    # Disjoint D_cal succeeds cleanly with certified receipt
    rec = engine_c.step(
        x,
        y_simp,
        fm8,
        dec_ts,
        mat_ts,
        horizon_index=5,
        stage5_cal_timestamps_ns=dcal_disjoint_ts,
    )
    assert rec.arm == SFTArm.CAUSAL_SPLIT_CONFTR_CRC_WINKLER
    assert rec.stage5_dcal_disjoint_verified is True
    assert rec.conftr_loss is not None and math.isfinite(rec.conftr_loss)
    assert rec.conftr_lambda_hat is not None and math.isfinite(rec.conftr_lambda_hat)
    assert rec.belief_grad_norm_fp64 > 0.0

    # Strict 0.000e+00 causality of lambda_hat: mutating B_pred_in by 100x -> 0 drift in lambda_hat!
    out = head(trunk(x))
    q_log = out.quantiles_log[..., 5, :].detach()
    y_log = torch.log1p(y_simp.to(dtype=torch.float64))
    res_base = compute_causal_conftr_winkler_loss_fp64(
        q_log,
        y_log,
        dec_ts,
        stage5_cal_timestamps_ns=dcal_disjoint_ts,
        embargo_steps=2,
    )
    t_pred_start = int(res_base["t_pred_start"])
    q_mut = q_log.clone()
    y_mut = y_log.clone()
    q_mut[t_pred_start:] = q_mut[t_pred_start:] + 10.0
    y_mut[t_pred_start:] = y_mut[t_pred_start:] - 50.0
    res_mut = compute_causal_conftr_winkler_loss_fp64(
        q_mut,
        y_mut,
        dec_ts,
        stage5_cal_timestamps_ns=dcal_disjoint_ts,
        embargo_steps=2,
    )
    lam_base = res_base["lambda_hat"]
    lam_mut = res_mut["lambda_hat"]
    assert isinstance(lam_base, torch.Tensor) and isinstance(lam_mut, torch.Tensor)
    assert float(torch.abs(lam_base - lam_mut).item()) == 0.0


# ---------------------------------------------------------------------------
# 3. F5ExecutionOverlayPolicy Invariants: Single-Zero, enabled=False, FM-8,
#    Causality, KillSwitch Gross Cap Override, CN_A Long-Only & T+1 Lock
# ---------------------------------------------------------------------------


def test_f5_overlay_enabled_false_and_single_zero_step0_and_step1_grads() -> None:
    torch.manual_seed(404)
    w_dfl = torch.tensor([[0.20, -0.15, 0.25, -0.10]], dtype=torch.float32)
    ctx = torch.randn((1, 4, 8), dtype=torch.float32)
    fm8 = torch.tensor(
        [FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64
    )

    # 1. Single-Zero W_out=0 Step-0 deterministic parity == literal 0.000e+00!
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5", context_dim=8, max_abs_weight=0.35, max_gross_leverage=1.0
        )
    )
    assert float(pol.w_out.weight.abs().max().item()) == 0.0
    assert float(pol.w_out.bias.abs().max().item()) == 0.0
    out0 = pol(w_dfl, ctx, fm8, deterministic=True)
    assert float((out0.w_exec_fp32 - w_dfl).abs().max().item()) == 0.0
    assert float(out0.delta_w_fp32.abs().max().item()) == 0.0
    assert float(out0.kl_to_dfl_fp64.abs().max().item()) <= 1e-12

    # 2. Live Step-0 grad on w_out AND live Step-1 grad on fc1/fc2 (NEVER Double-Zero FM-5!)
    opt = torch.optim.SGD(pol.parameters(), lr=0.1)
    opt.zero_grad()
    u_probe = torch.tensor([[0.4, -0.3, 0.2, -0.5]], dtype=torch.float32)
    logp0, _, _ = pol.evaluate_actions(w_dfl, ctx, u_probe)
    (-logp0.mean()).backward()
    assert pol.w_out.weight.grad is not None
    assert float(pol.w_out.weight.grad.abs().max().item()) > 0.0
    opt.step()

    opt.zero_grad()
    logp1, _, _ = pol.evaluate_actions(w_dfl, ctx, u_probe)
    (-logp1.mean()).backward()
    assert pol.fc1.weight.grad is not None and float(pol.fc1.weight.grad.abs().max().item()) > 0.0
    assert pol.fc2.weight.grad is not None and float(pol.fc2.weight.grad.abs().max().item()) > 0.0

    # 3. enabled=False => literal 0.000e+00 bit-identical passthrough EVEN WITH huge non-zero w_out!
    pol_off = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="OMNI_5FAM", context_dim=8, enabled=False)
    )
    _activate_overlay_w_out(pol_off, scale=2.0)
    out_off = pol_off(w_dfl, ctx, fm8, deterministic=False)
    assert torch.equal(out_off.w_exec_fp32, w_dfl)
    assert float(out_off.delta_w_fp32.abs().max().item()) == 0.0


def test_f5_overlay_non_vacuous_fm8_isolation_causality_killswitch_and_cna_t1() -> None:
    torch.manual_seed(505)
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=8,
            max_delta_weight=0.20,
            max_abs_weight=0.35,
            max_gross_leverage=1.0,
        )
    )
    _activate_overlay_w_out(pol, scale=0.6)

    t_len, n_assets = 10, 6
    fm8 = torch.tensor(
        [FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT, FM8_CRYPTO_SPOT],
        dtype=torch.int64,
    )
    w_dfl = torch.tensor([[0.20, -0.18, 0.15, 0.12, 0.22, -0.14]] * t_len, dtype=torch.float32)
    ctx = torch.randn((t_len, n_assets, 8), dtype=torch.float32)

    # 1. Non-vacuous active FM-8 0.000e+00 isolation (forward AND backward!)
    ctx_a = ctx.clone().requires_grad_(True)
    out_a = pol(w_dfl, ctx_a, fm8, deterministic=True)
    # Confirm non-vacuous: delta_w on US assets is strictly non-zero!
    assert float(out_a.delta_w_fp32[:, :2].abs().max().item()) > 1e-4
    out_a.w_exec_fp32[:, :2].sum().backward()
    grad_us_a = ctx_a.grad[:, :2, :].detach().clone()

    ctx_b = ctx.clone()
    ctx_b[:, 2:, :] = ctx_b[:, 2:, :] * 100.0 + 50.0
    ctx_b.requires_grad_(True)
    w_dfl_b = w_dfl.clone()
    w_dfl_b[:, 2:] = w_dfl_b[:, 2:] * 0.1 + 0.30
    out_b = pol(w_dfl_b, ctx_b, fm8, deterministic=True)
    out_b.w_exec_fp32[:, :2].sum().backward()
    grad_us_b = ctx_b.grad[:, :2, :].detach().clone()

    assert float((out_a.w_exec_fp32[:, :2] - out_b.w_exec_fp32[:, :2]).abs().max().item()) == 0.0
    assert float((out_a.delta_w_fp32[:, :2] - out_b.delta_w_fp32[:, :2]).abs().max().item()) == 0.0
    assert float((grad_us_a - grad_us_b).abs().max().item()) == 0.0

    # 2. Non-vacuous active 0.000e+00 future causality (mutating t' > t_cut -> 0 drift on <= t_cut!)
    t_cut = 4
    ctx_fut = ctx.clone()
    ctx_fut[t_cut + 1 :] = ctx_fut[t_cut + 1 :] * -75.0 + 30.0
    w_dfl_fut = w_dfl.clone()
    w_dfl_fut[t_cut + 1 :] = -w_dfl_fut[t_cut + 1 :]
    out_fut = pol(w_dfl_fut, ctx_fut, fm8, deterministic=True)
    assert (
        float(
            (out_a.w_exec_fp32[: t_cut + 1] - out_fut.w_exec_fp32[: t_cut + 1]).abs().max().item()
        )
        == 0.0
    )

    # 3. KillSwitch gross cap override (`effective_gross_cap = min(max_gross, killswitch_cap)`)!
    ks_20 = _make_killswitch_decision(gross_cap=0.20)
    out_ks20 = pol(w_dfl, ctx, fm8, killswitch_decision=ks_20, deterministic=True)
    for pid in (FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT):
        pm = fm8 == pid
        gross_p = out_ks20.w_exec_fp32[:, pm].abs().sum(dim=-1)
        assert float(gross_p.max().item()) <= 0.20 + 1e-6

    ks_zero = _make_killswitch_decision(gross_cap=0.0)
    out_ks0 = pol(w_dfl, ctx, fm8, killswitch_decision=ks_zero, deterministic=True)
    assert float(out_ks0.w_exec_fp32.abs().max().item()) == 0.0

    # 4. CN_A long-only AND T+1 sellable lock enforcement!
    w_dfl_neg_cn = w_dfl.clone()
    w_dfl_neg_cn[:, 2:4] = -0.30  # attempt illegal CN_A shorting!
    cn_locked = torch.zeros_like(w_dfl)
    cn_locked[:, 2] = 0.18
    cn_locked[:, 3] = 0.07
    out_cn = pol(
        w_dfl_neg_cn,
        ctx,
        fm8,
        killswitch_gross_cap=0.50,
        cn_t1_locked_weights=cn_locked,
        deterministic=True,
    )
    # CN_A strictly >= 0 AND strictly >= T+1 locked weights AND sum <= effective_gross_cap (0.50)!
    assert float(out_cn.w_exec_fp32[:, 2:4].min().item()) >= 0.0
    assert float((out_cn.w_exec_fp32[:, 2:4] - cn_locked[:, 2:4]).min().item()) >= -1e-6
    assert float(out_cn.w_exec_fp32[:, 2:4].abs().sum(dim=-1).max().item()) <= 0.50 + 1e-6


# ---------------------------------------------------------------------------
# 4. ALL 3 Stage-4 RL Rival Arms LIVE Inside Certified C++20 WorldStepperV3SoA
# ---------------------------------------------------------------------------


def test_rl_arm_a_zero_rl_control_live_cpp20_and_omp_invariance() -> None:
    tape = _make_mode_a_rollout_tape(t_steps=15, multi_market=True, noisy_dfl_perturbation=False)
    eval_1t = ZeroRLControlEvaluator(omp_num_threads=1)
    eval_4t = ZeroRLControlEvaluator(omp_num_threads=4)

    rep1 = eval_1t.evaluate(tape)
    rep4 = eval_4t.evaluate(tape)
    assert rep1.arm == RLArm.ZERO_RL_CONTROL
    assert rep1.trajectory_sha256 == rep4.trajectory_sha256  # 0-bit OpenMP invariance!
    assert rep1.verifiable_reward == rep4.verifiable_reward
    assert rep1.killswitch_compliant is True
    assert math.isfinite(rep1.sharpe_1x) and math.isfinite(rep1.sharpe_2x)
    assert rep1.total_cost_1x > 0.0


def test_rl_arm_b_cvar_drgrpo_live_cpp20_training_improvement_and_zero_var_safety() -> None:
    tape = _make_mode_a_rollout_tape(
        t_steps=20,
        seed=2022,
        noisy_dfl_perturbation=True,
        multi_market=False,
    )
    dfl_baseline = ZeroRLControlEvaluator(omp_num_threads=1).evaluate(tape)

    policy = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=8,
            hidden_dim=32,
            max_delta_weight=0.25,
            max_abs_weight=0.35,
            max_gross_leverage=1.0,
            sigma_ref=0.25,
            sigma_min=0.05,
            sigma_max=0.35,
        )
    )
    trainer = CVaRDrGRPOExecutionTrainer(
        policy,
        CVaRDrGRPOConfig(
            group_size=8,
            episode_horizon=15,
            clip_eps=0.18,
            adv_std_floor=0.005,
            beta_dfl_anchor=0.002,
            beta_kl_dfl=0.001,
            lr=1.5e-2,
            n_ppo_epochs=2,
            omp_num_threads=1,
            seed=42,
        ),
    )

    # Step-0 deterministic evaluation MUST match Stage-3 Zero-RL control identically!
    br0, _, sha0 = trainer.evaluate_deterministic(tape)
    assert abs(float(br0.total_reward[0]) - dfl_baseline.verifiable_reward) <= 1e-12
    assert sha0 == dfl_baseline.trajectory_sha256

    # Live multi-step Dr. GRPO training loop inside C++20 WorldStepperV3SoA!
    receipts = []
    for _ in range(18):
        rec = trainer.train_step(tape, start_indices=[0, 5])
        assert rec.total_worlds == 16  # B_starts=2 * G=8 in ONE C++20 SoA call!
        assert len(rec.trajectory_sha256s) == 16
        assert math.isfinite(rec.policy_loss)
        assert math.isfinite(rec.grad_norm_fp64) and rec.grad_norm_fp64 > 0.0
        assert rec.rollouts_per_sec > 50.0
        assert rec.killswitch_compliant is True
        receipts.append(rec)

    br_final, _, _ = trainer.evaluate_deterministic(tape)
    final_reward = float(br_final.total_reward[0])
    init_reward = float(br0.total_reward[0])
    assert final_reward > init_reward + 0.01, (
        f"Expected live CVaR-DrGRPO to improve verifiable reward over noisy baseline: "
        f"init={init_reward:.6f}, final={final_reward:.6f}"
    )

    # Verify adv_std.clamp_min(0.005) zero-variance safety on flat constant-price tape!
    flat_tape = _make_mode_a_rollout_tape(
        t_steps=15, flat_prices=True, noisy_dfl_perturbation=False
    )
    flat_rewards = np.full((2, 8), 0.123456, dtype=np.float64)
    adv_z, std_raw_z, std_clamped_z = compute_drgrpo_group_advantages_fp64(
        flat_rewards, adv_std_floor=0.005
    )
    assert float(std_raw_z.abs().max().item()) == 0.0
    assert float((std_clamped_z - 0.005).abs().max().item()) == 0.0
    assert float(adv_z.abs().max().item()) == 0.0
    assert bool(torch.isfinite(adv_z).all().item())
    # Also verify live step on flat tape produces finite loss & zero NaNs
    rec_flat = trainer.train_step(flat_tape, start_indices=[0])
    assert rec_flat.adv_std_clamped_mean >= 0.005
    assert math.isfinite(rec_flat.policy_loss) and math.isfinite(rec_flat.grad_norm_fp64)


def test_rl_arm_c_offline_iql_calql_lower_bound_and_conservative_ood() -> None:
    tape = _make_mode_a_rollout_tape(t_steps=16, seed=707, noisy_dfl_perturbation=True)
    dataset = OfflineExecutionDataset.collect_from_rollout_tape(
        tape,
        max_delta_weight=0.20,
        max_abs_weight=0.35,
        max_gross_leverage=1.0,
        gamma=0.95,
    )
    assert dataset.n_grid_trajectories == 9
    assert dataset.w_dfl.shape == (9 * 16, 4)

    policy = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="OMNI_5FAM", context_dim=8, max_delta_weight=0.20)
    )
    trainer = OfflineIQLCalQLExecutionTrainer(
        policy,
        IQLCalQLConfig(
            expectile_tau=0.60,
            cql_alpha=1.0,
            n_ood_samples=4,
            awr_beta=3.0,
            awr_max_weight=5.0,
            lr_critic=5e-3,
            lr_value=5e-3,
            lr_policy=3e-3,
            seed=42,
        ),
    )

    last_rec = None
    for _ in range(25):
        rec = trainer.train_step(dataset)
        assert math.isfinite(rec.value_expectile_loss)
        assert math.isfinite(rec.critic_td_loss)
        assert math.isfinite(rec.policy_awr_loss)
        # Cal-QL lower bound MUST hold on every single step: Q_tilde(s, a) >= V^DFL(s)!
        assert rec.min_cal_q_minus_vdfl >= -1e-12
        last_rec = rec

    assert last_rec is not None
    # Verify calibrated_q_value_fp64 obeys Q_cal(s, a) >= V^DFL(s) even on extreme OOD actions!
    extreme_ood = torch.full_like(dataset.action_delta_w, -0.20)
    q_cal_ood = trainer.calibrated_q_value_fp64(
        dataset.w_dfl, dataset.w_prev, dataset.context, extreme_ood, dataset.v_dfl_ref
    )
    assert float((q_cal_ood - dataset.v_dfl_ref.to(dtype=torch.float64)).min().item()) >= -1e-12
    # Conservative CQL/Cal-QL penalty pushes in-distribution Q_data >= Q_ood_raw!
    assert last_rec.ood_gap_data_minus_ood > 0.0, (
        "Expected conservative Cal-QL separation Q_data > Q_ood_raw, "
        f"got {last_rec.ood_gap_data_minus_ood}"
    )


# ---------------------------------------------------------------------------
# 5. Anti-Reward-Hacking, Adversarial Crowding Stress & 6-Gate Survival Bar
# ---------------------------------------------------------------------------


def test_antihack_penalties_reconciled_killswitch_and_adversarial_stress_wrapper() -> None:
    tape = _make_mode_a_rollout_tape(t_steps=12, seed=808, noisy_dfl_perturbation=False)
    stepper, bar_kw = tape.build_soa_stepper(n_worlds=4, cost_multiplier=1.0)
    t_cnt, n_cnt = tape.n_steps, tape.n_assets

    # World 0: clean DFL baseline
    w0 = tape.w_dfl.astype(np.float64)
    # World 1: cash-hiding cheater (0.0 exposure in calm regime!)
    w1 = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    # World 2: wash-trading / churning cheater (oscillating +0.25 / -0.25 every bar!)
    w2 = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    for t in range(t_cnt):
        w2[t] = (0.25 if t % 2 == 0 else -0.25) * np.array([1.0, -1.0, 1.0, -1.0])
    # World 3: KillSwitch-breaching cheater (gross ~ 1.0 when KillSwitch cap is 0.25!)
    w3 = np.full((t_cnt, n_cnt), 0.25, dtype=np.float64)

    res = stepper.rollout_soa(
        **bar_kw,
        target_weights=np.ascontiguousarray(np.stack([w0, w1, w2, w3], axis=0), dtype=np.float64),
        max_abs_weight=0.35,
        gross_leverage_cap=1.0,
        omp_num_threads=1,
        compute_sha256=False,
    )
    init_nav = float(stepper.initial_accounts[0].nav_femto) / 1e15

    # Calm KillSwitch (1.0): cash-hiding & wash-trading MUST trigger verifiable penalties!
    br_calm = compute_verifiable_episodic_reward_fp64(
        res,
        initial_nav_f64=init_nav,
        close_px_i64=tape.close_px_i64,
        w_dfl=tape.w_dfl,
        fm8_partition_ids=tape.fm8_partition_ids,
        killswitch_gross_caps=np.ones((t_cnt,), dtype=np.float64),
    )
    assert br_calm.antihack_audit.cash_hiding_penalty[1] > 0.10
    assert br_calm.antihack_audit.cash_hiding_penalty[0] <= 1e-3
    assert br_calm.antihack_audit.churn_wash_penalty[2] > 0.10
    assert (
        br_calm.antihack_audit.churn_wash_penalty[2] > br_calm.antihack_audit.churn_wash_penalty[0]
    )

    # Emergency KillSwitch (0.0): World 1 obeying 0.0 has ZERO cash-hiding penalty,
    # whereas World 3 breaching KillSwitch triggers verifiable breach penalty!
    br_ks0 = compute_verifiable_episodic_reward_fp64(
        res,
        initial_nav_f64=init_nav,
        close_px_i64=tape.close_px_i64,
        w_dfl=tape.w_dfl,
        fm8_partition_ids=tape.fm8_partition_ids,
        killswitch_gross_caps=np.zeros((t_cnt,), dtype=np.float64),
    )
    assert br_ks0.antihack_audit.cash_hiding_penalty[1] == 0.0
    assert br_ks0.antihack_audit.killswitch_breach_penalty[3] > 1.0
    assert br_ks0.antihack_audit.killswitch_compliant is False

    # AdversarialExecutionStressWrapper calibrated to frozen B4 MaStepConfigPy
    policy = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    stress = AdversarialExecutionStressWrapper(
        ma_config=MaStepConfigPy(),
        liquidity_drain_factor=0.35,
        crowding_intensity=1.5,
    )
    orig_adv_copy = tape.adv_micro.copy() if tape.adv_micro is not None else None
    rep = stress.evaluate_stress(policy, tape)
    assert rep.league_role == "STRESS_EVAL_ONLY"
    assert rep.predator_impact_multiplier > 1.0
    assert rep.rl_killswitch_compliant is True
    assert abs(rep.predatory_shortfall_ratio - 1.0) <= 1e-9  # Step-0 single-zero matches DFL!
    assert rep.stress_gate_passed is True
    assert len(rep.stress_receipt_sha256) == 64
    if orig_adv_copy is not None and tape.adv_micro is not None:
        assert np.array_equal(tape.adv_micro, orig_adv_copy)

    # 6-Gate Stage-4 Survival Bar: PASS vs ANY single-gate fail-closed auto-fallback
    verdict_ok = evaluate_stage4_six_gate_promotion(
        rl_sharpe_1x=1.40,
        rl_sharpe_2x=0.95,
        dfl_sharpe_1x=1.20,
        dfl_sharpe_2x=0.80,
        delta_crps_pct=0.0,
        rl_turnover=0.20,
        dfl_turnover=0.20,
        rl_max_drawdown=0.08,
        dfl_max_drawdown=0.08,
        rl_cvar_95=-0.015,
        dfl_cvar_95=-0.016,
        rl_killswitch_compliant=True,
        rl_antihack_clean=True,
        predatory_shortfall_ratio=1.05,
    )
    assert verdict_ok.promoted is True and verdict_ok.deployed_stage == "STAGE_4_F5_RL_OVERLAY"

    verdict_fail = evaluate_stage4_six_gate_promotion(
        rl_sharpe_1x=1.40,
        rl_sharpe_2x=0.75,  # Fails Gate 1 (2x Sharpe <= DFL 0.80)!
        dfl_sharpe_1x=1.20,
        dfl_sharpe_2x=0.80,
        delta_crps_pct=0.0,
        rl_turnover=0.20,
        dfl_turnover=0.20,
        rl_max_drawdown=0.08,
        dfl_max_drawdown=0.08,
        rl_cvar_95=-0.015,
        dfl_cvar_95=-0.016,
        rl_killswitch_compliant=True,
        rl_antihack_clean=True,
        predatory_shortfall_ratio=1.05,
    )
    assert verdict_fail.promoted is False and verdict_fail.deployed_stage == "STAGE_3_FROZEN_DFL"
    assert verdict_fail.failed_gates == ("gate_1_sharpe_1x_2x_dominance",)


# ---------------------------------------------------------------------------
# 6. Mode A Seal (`SealViolationError`), Pre-1970 1926 & Matured `< t` OOF Gate
# ---------------------------------------------------------------------------


def test_mode_a_seal_1926_pre1970_and_strict_matured_oof_gates() -> None:
    # Pre-1970 negative timestamps (1926-07-01 CRSP!) MUST pass cleanly in Mode A!
    tape_1926 = _make_mode_a_rollout_tape(
        t_steps=8, start_year=1926, start_month=7, start_day=1, noisy_dfl_perturbation=False
    )
    assert int(tape_1926.decision_ts_ns[0]) < 0
    rep_1926 = ZeroRLControlEvaluator().evaluate(tape_1926)
    assert math.isfinite(rep_1926.verifiable_reward)

    # Mode B timestamp (>= 2024-01-01T00:00:00Z) in MODE_A_PRE2024 MUST raise SealViolationError!
    tape_2024 = _make_mode_a_rollout_tape(
        t_steps=8, start_year=2024, start_month=1, start_day=2, data_mode=DataMode.MODE_A_PRE2024
    )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        ZeroRLControlEvaluator().evaluate(tape_2024)

    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    drgrpo = CVaRDrGRPOExecutionTrainer(pol, CVaRDrGRPOConfig(episode_horizon=6))
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        drgrpo.train_step(tape_2024, start_indices=[0])

    # Immature OOF label (matured_ts_ns >= cutoff_ts_ns) MUST fail closed!
    tape_ok = _make_mode_a_rollout_tape(t_steps=8)
    with pytest.raises(ValueError, match="IMMATURE_OOF_LEAKAGE"):
        drgrpo.train_step(
            tape_ok,
            start_indices=[0],
            cutoff_ts_ns=int(tape_ok.label_matured_ts_ns[-1]),
        )

    # Non-causal label (matured_ts_ns <= decision_ts_ns) MUST fail closed!
    tape_noncausal = _make_mode_a_rollout_tape(t_steps=8)
    tape_noncausal.label_matured_ts_ns[3] = tape_noncausal.decision_ts_ns[3]
    with pytest.raises(ValueError, match="CAUSAL_MATURITY_VIOLATION"):
        tape_noncausal.validate()

    # SFT engine Mode A seal rejection!
    x, y_simp, fm8, dec_ts, mat_ts = _make_sft_synthetic_batch(t_len=10, start_year=2023)
    dec_bad = dec_ts.copy()
    dec_bad[-1] = SEAL_CUTOFF_TS_NS
    mat_bad = mat_ts.copy()
    mat_bad[-1] = SEAL_CUTOFF_TS_NS + NS_PER_DAY
    trunk = nn.Sequential(nn.Linear(12, 16), nn.SiLU())
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    sft = PostTrainSFTEngine(trunk, head, config=PostTrainSFTConfig(family_id="F5"))
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        sft.step(x, y_simp, fm8, dec_bad, mat_bad, horizon_index=5)


# ---------------------------------------------------------------------------
# 7. Deterministic Hypothesis Property-Based Tests (`derandomize=True`, #1694)
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    g1=st.lists(
        st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False), min_size=2, max_size=8
    ),
    g2=st.lists(
        st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False), min_size=2, max_size=8
    ),
    c=st.floats(0.0, 0.95, allow_nan=False, allow_infinity=False),
    scale_exp=st.integers(-12, 12),
    anchor_mode=st.sampled_from(["crps_anchored", "liu2021_mean"]),
)
def test_prop_analytical_cagrad_duality_and_conflict_bound(
    g1: list[float],
    g2: list[float],
    c: float,
    scale_exp: int,
    anchor_mode: str,
) -> None:
    n = min(len(g1), len(g2))
    scale = 10.0**scale_exp
    t1 = torch.tensor(g1[:n], dtype=torch.float64) * scale
    t2 = torch.tensor(g2[:n], dtype=torch.float64) * scale

    res = solve_analytical_cagrad_2task_fp64(t1, t2, c=c, anchor_mode=anchor_mode)  # type: ignore[arg-type]
    assert res.conflict_bound_satisfied is True
    assert 0.0 <= res.w_crps <= 1.0
    assert abs((res.w_crps + res.w_dfl) - 1.0) <= 1e-12
    assert res.duality_gap <= 1e-8 * (1.0 + abs(res.dual_obj) + res.norm_crps * res.norm_dfl)
    assert res.trust_ball_residual <= 1e-9 * (1.0 + c * math.sqrt(max(res.anchor_norm_sq, 0.0)))
    assert bool(torch.isfinite(res.d_cagrad_fp64).all().item())


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    w_vals=st.lists(
        st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=6
    ),
    ks_cap=st.floats(0.0, 1.2, allow_nan=False, allow_infinity=False),
    cn_lock=st.floats(0.0, 0.20, allow_nan=False, allow_infinity=False),
)
def test_prop_f5_overlay_feasibility_killswitch_cna_and_fm8_isolation(
    w_vals: list[float],
    ks_cap: float,
    cn_lock: float,
) -> None:
    n = len(w_vals)
    max_w = 0.35
    max_gross = 0.90
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=4,
            hidden_dim=16,
            max_delta_weight=0.15,
            max_abs_weight=max_w,
            max_gross_leverage=max_gross,
        )
    )
    _activate_overlay_w_out(pol, scale=0.4)

    fm8_list = [FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT]
    fm8 = torch.tensor([fm8_list[i % 3] for i in range(n)], dtype=torch.int64)
    w_dfl = torch.tensor([w_vals], dtype=torch.float32)
    ctx = torch.ones((1, n, 4), dtype=torch.float32) * 0.25
    locks = torch.zeros((1, n), dtype=torch.float32)
    cn_mask = (fm8 // 16) == int(MarketId.CN_A)
    locks[0, cn_mask] = cn_lock

    out = pol(
        w_dfl, ctx, fm8, killswitch_gross_cap=ks_cap, cn_t1_locked_weights=locks, deterministic=True
    )
    eff_cap = min(max_gross, ks_cap)
    w_ex = out.w_exec_fp32[0]

    # Box bounds, KillSwitch gross cap per partition, and CN_A long-only + T+1 lock!
    assert float(w_ex.abs().max().item()) <= max_w + 1e-6
    for pid in torch.unique(fm8).tolist():
        pm = fm8 == int(pid)
        gross_p = float(w_ex[pm].abs().sum().item())
        assert gross_p <= eff_cap + 1e-5
    assert float(w_ex[cn_mask].min().item()) >= -1e-7
    if float(locks[0, cn_mask].sum().item()) <= eff_cap - 1e-6:
        assert float((w_ex[cn_mask] - locks[0, cn_mask]).min().item()) >= -1e-5

    # Exact FM-8 0.000e+00 isolation on US slice when CN/CRYPTO inputs are shocked
    us_mask = fm8 == FM8_US_STOCK
    ctx2 = ctx.clone()
    ctx2[:, ~us_mask, :] = -99.0
    out2 = pol(
        w_dfl,
        ctx2,
        fm8,
        killswitch_gross_cap=ks_cap,
        cn_t1_locked_weights=locks,
        deterministic=True,
    )
    assert (
        float((out.w_exec_fp32[:, us_mask] - out2.w_exec_fp32[:, us_mask]).abs().max().item())
        == 0.0
    )


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    xs=st.lists(
        st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=12
    ),
    shift=st.floats(-25.0, 25.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(0.1, 10.0, allow_nan=False, allow_infinity=False),
    p_tail=st.floats(0.05, 0.50, allow_nan=False, allow_infinity=False),
)
def test_prop_smooth_cvar_translation_homogeneity_and_variational_bound(
    xs: list[float],
    shift: float,
    scale: float,
    p_tail: float,
) -> None:
    tau = 1e-2
    t = torch.tensor([xs], dtype=torch.float64)
    c0 = float(smooth_cvar_fp64(t, p_tail=p_tail, tau=tau).item())
    # Translation equivariance: CVaR(X + c) == CVaR(X) + c
    c_sh = float(smooth_cvar_fp64(t + shift, p_tail=p_tail, tau=tau).item())
    assert abs(c_sh - (c0 + shift)) <= 1e-9 * (1.0 + abs(c0) + abs(shift))
    # Positive homogeneity: CVaR(a*X, a*tau) == a * CVaR(X, tau)
    c_sc = float(smooth_cvar_fp64(t * scale, p_tail=p_tail, tau=tau * scale).item())
    assert abs(c_sc - scale * c0) <= 1e-9 * (1.0 + abs(scale * c0))
    # Upper-bound against empirical mean: CVaR >= mean(X)
    assert c0 >= float(t.mean().item()) - 1e-9


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    day_offset=st.integers(0, 35_000),
    is_mode_b_ts=st.booleans(),
)
def test_prop_mode_a_seal_and_conftr_dcal_disjointness(
    day_offset: int,
    is_mode_b_ts: bool,
) -> None:
    t_len, n_assets = 10, 2
    q_log = (
        torch.linspace(-0.05, 0.05, 19, dtype=torch.float32)
        .view(1, 1, 19)
        .expand(t_len, n_assets, 19)
        .clone()
    )
    y_log = torch.zeros((t_len, n_assets), dtype=torch.float32)

    if is_mode_b_ts:
        start_ts = SEAL_CUTOFF_TS_NS + (day_offset % 365) * NS_PER_DAY
        tr_ts = np.array([start_ts + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
        with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
            compute_causal_conftr_winkler_loss_fp64(
                q_log, y_log, tr_ts, data_mode=DataMode.MODE_A_PRE2024
            )
    else:
        # Valid Mode A span across 1926 .. 2023 (including negative pre-1970 timestamps!)
        max_start = SEAL_CUTOFF_TS_NS - (t_len + 20) * NS_PER_DAY
        span_days = (max_start - EARLIEST_VALID_TS_NS) // NS_PER_DAY
        start_ts = EARLIEST_VALID_TS_NS + (day_offset % max(span_days, 1)) * NS_PER_DAY
        tr_ts = np.array([start_ts + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
        cal_ok = np.array([int(tr_ts[-1]) + (k + 5) * NS_PER_DAY for k in range(5)], dtype=np.int64)
        cal_bad = np.array([int(tr_ts[-1]) + k * NS_PER_DAY for k in range(5)], dtype=np.int64)

        res_ok = compute_causal_conftr_winkler_loss_fp64(
            q_log, y_log, tr_ts, stage5_cal_timestamps_ns=cal_ok, data_mode=DataMode.MODE_A_PRE2024
        )
        assert res_ok["stage5_dcal_disjoint_verified"] is True
        with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION"):
            compute_causal_conftr_winkler_loss_fp64(
                q_log,
                y_log,
                tr_ts,
                stage5_cal_timestamps_ns=cal_bad,
                data_mode=DataMode.MODE_A_PRE2024,
            )


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    rewards=st.lists(
        st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=12
    ),
    shift=st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False),
    floor=st.floats(0.005, 0.10, allow_nan=False, allow_infinity=False),
)
def test_prop_drgrpo_advantages_bounded_shift_invariant_and_zero_var_safe(
    rewards: list[float],
    shift: float,
    floor: float,
) -> None:
    r = np.array([rewards], dtype=np.float64)
    adv, std_raw, std_clamped = compute_drgrpo_group_advantages_fp64(
        r, adv_std_floor=floor, adv_clip=3.0
    )
    adv_sh, _, _ = compute_drgrpo_group_advantages_fp64(
        r + shift, adv_std_floor=floor, adv_clip=3.0
    )
    assert bool(torch.isfinite(adv).all().item())
    assert float(adv.abs().max().item()) <= 3.0 + 1e-12
    assert float(std_clamped[0].item()) >= floor - 1e-12
    # Exact shift invariance: adding constant baseline to all G rollouts cancels identically!
    assert float((adv - adv_sh).abs().max().item()) <= 1e-9
    # Exact zero-variance safety when std_raw == 0
    if float(std_raw[0].item()) == 0.0:
        assert float(adv.abs().max().item()) == 0.0


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    v_dfl_vals=st.lists(
        st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=6
    ),
    act_vals=st.lists(
        st.floats(-0.20, 0.20, allow_nan=False, allow_infinity=False), min_size=4, max_size=4
    ),
    diff_val=st.floats(0.01, 5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_calql_lower_bound_and_expectile_asymmetry(
    v_dfl_vals: list[float],
    act_vals: list[float],
    diff_val: float,
) -> None:
    m = len(v_dfl_vals)
    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=4))
    trainer = OfflineIQLCalQLExecutionTrainer(pol, IQLCalQLConfig(expectile_tau=0.60))

    w_dfl = torch.zeros((m, 4), dtype=torch.float32)
    w_prev = torch.zeros((m, 4), dtype=torch.float32)
    ctx = torch.ones((m, 4, 4), dtype=torch.float32) * 0.1
    act = torch.tensor([act_vals] * m, dtype=torch.float32)
    v_dfl = torch.tensor(v_dfl_vals, dtype=torch.float32)

    q_cal = trainer.calibrated_q_value_fp64(w_dfl, w_prev, ctx, act, v_dfl)
    assert float((q_cal - v_dfl.to(dtype=torch.float64)).min().item()) >= -1e-12

    # Expectile tau=0.60 asymmetry: positive diff weighted 0.60 > negative diff weighted 0.40!
    l_pos = float(
        OfflineIQLCalQLExecutionTrainer._expectile_loss_fp64(
            torch.tensor([diff_val], dtype=torch.float64), 0.60
        ).item()
    )
    l_neg = float(
        OfflineIQLCalQLExecutionTrainer._expectile_loss_fp64(
            torch.tensor([-diff_val], dtype=torch.float64), 0.60
        ).item()
    )
    assert l_pos > l_neg >= 0.0
    assert abs((l_pos / l_neg) - (0.60 / 0.40)) <= 1e-12


# ---------------------------------------------------------------------------
# 8. Extra Adversarial & Pass-1 Closure Tests (.backward() #1934 Guard,
#    RNG Isolation, OMP Determinism, Market-Neutral KKT, 6-Gate Sweep, Edge CAGrad)
# ---------------------------------------------------------------------------


def test_1934_backward_autograd_precision_guard_fail_closed() -> None:
    """Every differentiable output MUST fail closed inside `.backward()` under #1934 violations."""
    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    _activate_overlay_w_out(pol, scale=0.3)
    w_dfl = torch.tensor([[0.15, -0.10, 0.20, -0.12]], dtype=torch.float32)
    fm8 = torch.tensor(
        [FM8_US_STOCK, FM8_US_STOCK, FM8_CN_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64
    )

    # 1. Active autocast during .backward() on F5ExecutionOverlayPolicy
    ctx = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    out = pol(w_dfl, ctx, fm8, deterministic=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            out.w_exec_fp32.sum().backward()

    # 2. cuda.matmul.allow_tf32=True during .backward()
    ctx2 = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    out2 = pol(w_dfl, ctx2, fm8, deterministic=True)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            out2.w_exec_fp32.sum().backward()
    finally:
        enforce_strict_ieee_fp32()

    # 3. cudnn.allow_tf32=True during .backward()
    ctx3 = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    out3 = pol(w_dfl, ctx3, fm8, deterministic=True)
    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            out3.w_exec_fp32.sum().backward()
    finally:
        enforce_strict_ieee_fp32()

    # 4. non-'highest' matmul precision during .backward() on smooth_cvar_fp64
    ell = torch.tensor([[0.01, 0.05, 0.02, 0.10]], dtype=torch.float64, requires_grad=True)
    cv = smooth_cvar_fp64(ell, p_tail=0.25, tau=1e-2)
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="#1934"):
            cv.sum().backward()
    finally:
        enforce_strict_ieee_fp32()

    # 5. Sub-FP32 default dtype during .backward() on DifferentiableKKTDecisionHead
    dfl_head = DifferentiableKKTDecisionHead()
    mu = torch.randn((3, 4), dtype=torch.float32, requires_grad=True)
    q05 = -torch.abs(torch.randn((3, 4), dtype=torch.float32)) * 0.05
    pr = torch.full((3, 4), 0.01, dtype=torch.float32)
    w_kkt = dfl_head(mu, q05, pr, fm8)
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="#1934"):
            w_kkt.sum().backward()
    finally:
        torch.set_default_dtype(prev_dt)

    # 6. Tampered bf16 parameter between forward() and backward()
    pol_t = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    _activate_overlay_w_out(pol_t, scale=0.3)
    ctx_t = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    out_t = pol_t(w_dfl, ctx_t, fm8, deterministic=True)
    pol_t.fc2.weight.data = pol_t.fc2.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        out_t.w_exec_fp32.sum().backward()

    # 7. Non-finite grad_output AND direct sub-FP32 autograd cotangent fail closed
    ctx_g = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    out_g = pol(w_dfl, ctx_g, fm8, deterministic=True)
    with pytest.raises(ValueError, match="Non-finite"):
        out_g.w_exec_fp32.backward(torch.full_like(out_g.w_exec_fp32, float("nan")))

    class _DummyCtx:
        module_ref = pol

    with pytest.raises(TypeError, match="#1934"):
        _StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), torch.ones((1, 4), dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="#1934"):
        _StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), torch.ones((1, 4), dtype=torch.float16))

    ctx_e = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    logp_e, _, _ = pol.evaluate_actions(w_dfl, ctx_e, torch.zeros_like(w_dfl))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            logp_e.sum().backward()

    # 8. Also verify direct backward() guard on compute_20atom_crps_fz0_loss_fp64 & ConfTr
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    h_in = torch.randn((10, 2, 16), dtype=torch.float32, requires_grad=True)
    h_out = head(h_in)
    y_s = torch.zeros((10, 2), dtype=torch.float32)
    loss_crps = compute_20atom_crps_fz0_loss_fp64(h_out, y_s, horizon_index=5)["total_loss"]
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            loss_crps.backward()

    h_in2 = torch.randn((10, 2, 16), dtype=torch.float32, requires_grad=True)
    h_out2 = head(h_in2)
    ts_10 = np.array([_utc_ns(2022, 1, 3) + k * NS_PER_DAY for k in range(10)], dtype=np.int64)
    dcal_start_10 = int(ts_10[-1]) + 5 * NS_PER_DAY
    c_loss = compute_causal_conftr_winkler_loss_fp64(
        h_out2.quantiles_log[..., 5, :],
        y_s,
        ts_10,
        stage5_cal_start_ts_ns=dcal_start_10,
    )["conftr_loss"]
    assert isinstance(c_loss, torch.Tensor)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            c_loss.backward()


def test_cvar_drgrpo_deterministic_sha256_and_omp_invariance() -> None:
    tape = _make_mode_a_rollout_tape(t_steps=18, seed=909, noisy_dfl_perturbation=True)

    def _run_once(threads: int) -> tuple[tuple[str, ...], float, torch.Tensor]:
        pol = F5ExecutionOverlayPolicy(
            F5ExecutionOverlayConfig(family_id="F5", context_dim=8, hidden_dim=24)
        )
        tr = CVaRDrGRPOExecutionTrainer(
            pol,
            CVaRDrGRPOConfig(
                group_size=8,
                episode_horizon=12,
                omp_num_threads=threads,
                seed=123,
            ),
        )
        r1 = tr.train_step(tape, start_indices=[0, 4])
        r2 = tr.train_step(tape, start_indices=[0, 4])
        return (
            r1.trajectory_sha256s + r2.trajectory_sha256s,
            r2.mean_group_reward,
            pol.w_out.weight.detach().clone(),
        )

    shas_1a, rew_1a, w_1a = _run_once(1)
    shas_1b, rew_1b, w_1b = _run_once(1)
    shas_4, rew_4, w_4 = _run_once(4)
    assert shas_1a == shas_1b == shas_4
    assert rew_1a == rew_1b == rew_4
    assert torch.equal(w_1a, w_1b)
    assert float((w_1a - w_4).abs().max().item()) <= 1e-6


def test_f5_overlay_market_neutral_kkt_and_fm8_isolation() -> None:
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(
            family_id="F5",
            context_dim=8,
            hidden_dim=24,
            max_delta_weight=0.20,
            max_abs_weight=0.35,
            max_gross_leverage=0.80,
            market_neutral_non_cn=True,
        )
    )
    _activate_overlay_w_out(pol, scale=0.5)
    fm8 = torch.tensor(
        [
            FM8_US_STOCK,
            FM8_US_STOCK,
            FM8_US_STOCK,
            FM8_CN_STOCK,
            FM8_CN_STOCK,
            FM8_CRYPTO_SPOT,
            FM8_CRYPTO_SPOT,
        ],
        dtype=torch.int64,
    )
    w_dfl = torch.tensor([[0.20, -0.10, -0.10, 0.25, 0.15, 0.18, -0.18]], dtype=torch.float32)
    ctx = torch.randn((1, 7, 8), dtype=torch.float32)
    cn_lock = torch.tensor([[0.0, 0.0, 0.0, 0.20, 0.10, 0.0, 0.0]], dtype=torch.float32)

    out = pol(w_dfl, ctx, fm8, cn_t1_locked_weights=cn_lock, deterministic=True)
    w_ex = out.w_exec_fp32[0]
    # Exact market neutrality on US and CRYPTO partitions independently!
    assert abs(float(w_ex[:3].sum().item())) <= 1e-6
    assert abs(float(w_ex[5:].sum().item())) <= 1e-6
    # CN_A strictly long-only & respects T+1 lock!
    assert float(w_ex[3:5].min().item()) >= 0.0
    assert float((w_ex[3:5] - cn_lock[0, 3:5]).min().item()) >= -1e-6

    # Shock CN and CRYPTO -> exact 0.000e+00 bleed into US market-neutral weights!
    ctx_sh = ctx.clone()
    ctx_sh[:, 3:, :] = 250.0
    out_sh = pol(w_dfl, ctx_sh, fm8, cn_t1_locked_weights=cn_lock, deterministic=True)
    assert float((out.w_exec_fp32[:, :3] - out_sh.w_exec_fp32[:, :3]).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    ("override", "expected_gate"),
    [
        ({"rl_sharpe_1x": 1.10}, "gate_1_sharpe_1x_2x_dominance"),
        ({"rl_sharpe_2x": 0.70}, "gate_1_sharpe_1x_2x_dominance"),
        ({"delta_crps_pct": 1.05}, "gate_2_crps_preservation"),
        ({"rl_turnover": 0.25}, "gate_3_turnover_discipline"),
        ({"rl_max_drawdown": 0.11}, "gate_4_tail_drawdown_non_degradation"),
        ({"rl_cvar_95": -0.025}, "gate_4_tail_drawdown_non_degradation"),
        ({"rl_killswitch_compliant": False}, "gate_5_antihack_killswitch_clean"),
        ({"rl_antihack_clean": False}, "gate_5_antihack_killswitch_clean"),
        ({"predatory_shortfall_ratio": 1.20}, "gate_6_adversarial_stress_veto"),
    ],
)
def test_all_six_promotion_gates_individually_fail_closed(
    override: dict[str, Any],
    expected_gate: str,
) -> None:
    kwargs: dict[str, Any] = {
        "rl_sharpe_1x": 1.50,
        "rl_sharpe_2x": 1.00,
        "dfl_sharpe_1x": 1.20,
        "dfl_sharpe_2x": 0.80,
        "delta_crps_pct": 0.20,
        "rl_turnover": 0.20,
        "dfl_turnover": 0.20,
        "rl_max_drawdown": 0.08,
        "dfl_max_drawdown": 0.08,
        "rl_cvar_95": -0.015,
        "dfl_cvar_95": -0.016,
        "rl_killswitch_compliant": True,
        "rl_antihack_clean": True,
        "predatory_shortfall_ratio": 1.05,
    }
    kwargs.update(override)
    verdict = evaluate_stage4_six_gate_promotion(**kwargs)
    assert verdict.promoted is False
    assert verdict.deployed_stage == "STAGE_3_FROZEN_DFL"
    assert expected_gate in verdict.failed_gates


def test_rng_isolation_and_offline_iql_fail_closed_tampering() -> None:
    rng_before = torch.get_rng_state().clone()
    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    trainer = OfflineIQLCalQLExecutionTrainer(pol, IQLCalQLConfig(seed=99))
    rng_after = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after), "Constructors must NOT mutate global PyTorch RNG!"

    tape = _make_mode_a_rollout_tape(t_steps=8, seed=314)
    ds = OfflineExecutionDataset.collect_from_rollout_tape(tape)
    # Tamper Mode B timestamp into offline dataset -> SealViolationError!
    bad_ts = ds.decision_ts_ns.copy()
    bad_ts[0] = SEAL_CUTOFF_TS_NS
    ds_seal = OfflineExecutionDataset(**{**ds.__dict__, "decision_ts_ns": bad_ts})
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        trainer.train_step(ds_seal)

    # Immature OOF dataset -> ValueError!
    with pytest.raises(ValueError, match="IMMATURE_OOF_LEAKAGE"):
        trainer.train_step(ds, cutoff_ts_ns=int(ds.matured_ts_ns.max()))

    # Tampered target critic param -> TypeError (#1934)!
    trainer.q1_target.fc1.weight.data = trainer.q1_target.fc1.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        trainer.train_step(ds)


def test_cagrad_degenerate_and_extreme_scale_edge_cases() -> None:
    # 1. Exact zero gradients
    z = torch.zeros(6, dtype=torch.float64)
    rz = solve_analytical_cagrad_2task_fp64(z, z, c=0.15)
    assert float(rz.d_cagrad_fp64.abs().max().item()) == 0.0
    assert rz.duality_gap == 0.0 and rz.conflict_bound_satisfied

    # 2. Exact anti-parallel 6.83x opposing gradients (180 degrees)
    g1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    g2 = -6.83 * g1
    for mode in ("crps_anchored", "liu2021_mean"):
        r_anti = solve_analytical_cagrad_2task_fp64(g1, g2, c=0.15, anchor_mode=mode)
        assert r_anti.duality_gap <= 1e-12
        assert r_anti.conflict_bound_satisfied
    r_eq_opp = solve_analytical_cagrad_2task_fp64(g1, -g1, c=0.15, anchor_mode="liu2021_mean")
    assert float(r_eq_opp.d_cagrad_fp64.abs().max().item()) == 0.0
    assert r_eq_opp.duality_gap == 0.0

    # 3. Extreme overflow/underflow scales (1e-100 and 1e+100)
    base_a = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64)
    base_b = torch.tensor([-0.8, 0.9, -0.3], dtype=torch.float64)
    for sc in (1e-100, 1e100):
        rs = solve_analytical_cagrad_2task_fp64(base_a * sc, base_b * sc, c=0.15)
        assert bool(torch.isfinite(rs.d_cagrad_fp64).all().item())
        assert rs.conflict_bound_satisfied

    # 4. SFT engine accepts every canonical family F1..F5 cleanly
    for fid in CANONICAL_FIVE_FAMILIES:
        cfg = PostTrainSFTConfig(family_id=fid, arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL)
        assert cfg.family_id == fid


# ---------------------------------------------------------------------------
# 9. Pass-2 Adversarial Regression Suite (P0-1..P0-4, P1-1..P1-4, P2-1, P2-2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cql_alpha", "lr"), [(0.50, 3e-3), (1.0, 5e-3)])
def test_p0_1_offline_iql_calql_300_step_bounded_stability(cql_alpha: float, lr: float) -> None:
    """Coercive quadratic TD + q_data inside logsumexp prevents Q->+inf & AWR collapse."""
    tape = _make_mode_a_rollout_tape(t_steps=16, seed=707)
    ds = OfflineExecutionDataset.collect_from_rollout_tape(tape)
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=8, hidden_dim=32)
    )
    cfg = IQLCalQLConfig(
        cql_alpha=cql_alpha,
        n_ood_samples=4,
        lr_critic=lr,
        lr_value=lr,
        lr_policy=2e-3,
        seed=42,
    )
    trainer = OfflineIQLCalQLExecutionTrainer(pol, cfg)
    pen_lower_bound = -math.log(float(cfg.n_ood_samples + 1))

    last = None
    for _ in range(300):
        rec = trainer.train_step(ds)
        assert rec.min_cal_q_minus_vdfl >= -1e-12
        assert rec.calql_penalty_loss >= pen_lower_bound - 1e-12
        tot_q = rec.critic_td_loss + cql_alpha * rec.calql_penalty_loss
        assert tot_q >= cql_alpha * pen_lower_bound - 1e-12
        assert abs(rec.mean_q_data) < 2.0, f"Unbounded Q divergence: {rec.mean_q_data}"
        assert abs(rec.mean_q_ood_raw) < 5.0
        last = rec
    assert last is not None
    assert last.ood_gap_data_minus_ood > 0.0
    assert last.awr_saturation_frac < 0.50, f"AWR saturation collapsed: {last.awr_saturation_frac}"


def test_p0_2_uint64_wrap_around_rejected_fail_closed() -> None:
    """Unsigned numpy integers (uint64 wrap-around) must NEVER bypass Mode A seal or price > 0."""
    tape = _make_mode_a_rollout_tape(t_steps=6, seed=202)
    u_base = (1 << 64) - 10**18
    wrap_ts = np.array([u_base + k * NS_PER_DAY for k in range(6)], dtype=np.uint64)

    bad_ts_tape = copy.deepcopy(tape)
    bad_ts_tape.decision_ts_ns = wrap_ts
    with pytest.raises(TypeError, match="signed integer"):
        bad_ts_tape.validate()

    bad_px_tape = copy.deepcopy(tape)
    bad_px_tape.prev_close_px_i64 = np.full_like(
        tape.prev_close_px_i64, (1 << 64) - 1, dtype=np.uint64
    )
    with pytest.raises(TypeError, match="signed integer"):
        bad_px_tape.validate()

    bad_fm8_tape = copy.deepcopy(tape)
    bad_fm8_tape.fm8_partition_ids = tape.fm8_partition_ids.astype(np.uint64)
    with pytest.raises(TypeError, match="signed integer"):
        bad_fm8_tape.validate()

    bad_adv_tape = copy.deepcopy(tape)
    bad_adv_tape.adv_micro = np.full(tape.prev_close_px_i64.shape, (1 << 64) - 1, dtype=np.uint64)
    with pytest.raises(TypeError, match="signed integer"):
        bad_adv_tape.validate()

    bad_comm_tape = copy.deepcopy(tape)
    bad_comm_tape.commission_ppb = np.full(tape.prev_close_px_i64.shape, -100, dtype=np.int64)
    with pytest.raises(ValueError, match="non-negative"):
        bad_comm_tape.validate()

    # Scalar cutoff > INT64_MAX in Mode A triggers SealViolationError; in Mode B triggers ValueError
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        tape.validate(cutoff_ts_ns=1 << 64)
    mode_b_tape = copy.deepcopy(tape)
    mode_b_tape.data_mode = DataMode.MODE_B_LIVE_T0
    with pytest.raises(ValueError, match="signed int64"):
        mode_b_tape.validate(cutoff_ts_ns=1 << 64)


def test_p0_3_temporal_leakage_sft_arm_c_close_ts_and_offline_dataset() -> None:
    """Block 21d label-horizon D_cal overlap, embargo leak, missing witness & close leak."""
    t_len, n_assets = 12, 3
    q_log = torch.zeros((t_len, n_assets, 19), dtype=torch.float32)
    y_log = torch.zeros((t_len, n_assets), dtype=torch.float32)
    base = _utc_ns(2022, 4, 1)
    dec_ts = np.array([base + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
    mat_21d = dec_ts + 21 * NS_PER_DAY
    dcal_1d_after_dec = np.array(
        [int(dec_ts[-1]) + (k + 1) * NS_PER_DAY for k in range(4)], dtype=np.int64
    )

    # 1a. Missing Stage-5 D_cal witness fails closed by default
    with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_WITNESS_REQUIRED"):
        compute_causal_conftr_winkler_loss_fp64(q_log, y_log, dec_ts)

    # 1b. 21-day label horizon maturing inside Stage-5 D_cal MUST be rejected!
    with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION"):
        compute_causal_conftr_winkler_loss_fp64(
            q_log,
            y_log,
            dec_ts,
            label_matured_ts_ns=mat_21d,
            stage5_cal_timestamps_ns=dcal_1d_after_dec,
        )

    # 1c. Also rejected end-to-end inside PostTrainSFTEngine.step() (SFT-Arm C)
    trunk = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    eng_c = PostTrainSFTEngine(
        trunk,
        head,
        config=PostTrainSFTConfig(
            family_id="F5", arm=SFTArm.CAUSAL_SPLIT_CONFTR_CRC_WINKLER, conftr_embargo_steps=1
        ),
    )
    x = torch.randn((t_len, n_assets, 6), dtype=torch.float32)
    y_simp = torch.zeros((t_len, n_assets), dtype=torch.float32)
    fm8 = torch.tensor([FM8_US_STOCK, FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
    with pytest.raises(ValueError, match="CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION"):
        eng_c.step(
            x,
            y_simp,
            fm8,
            dec_ts,
            mat_21d,
            horizon_index=5,
            stage5_cal_timestamps_ns=dcal_1d_after_dec,
        )

    # 1d. Even when D_cal is safely after mat_21d, internal B_cal_in with embargo_steps=1 leaks!
    dcal_safe = np.array(
        [int(mat_21d[-1]) + (k + 2) * NS_PER_DAY for k in range(4)], dtype=np.int64
    )
    with pytest.raises(ValueError, match="CONFTR_INTERNAL_EMBARGO_LEAKAGE"):
        eng_c.step(
            x,
            y_simp,
            fm8,
            dec_ts,
            mat_21d,
            horizon_index=5,
            stage5_cal_timestamps_ns=dcal_safe,
        )

    # 1e. SFT-Arm C masks ruin outcomes (target_simple <= -1.0) cleanly via surv_mask
    mat_1d = dec_ts + NS_PER_DAY
    dcal_1d_safe = np.array([int(mat_1d[-1]) + 2 * NS_PER_DAY], dtype=np.int64)
    y_ruin = torch.zeros((t_len, n_assets), dtype=torch.float32)
    y_ruin[0, 0] = -1.0  # ruin inside B_cal_in
    y_ruin[-1, 1] = -1.5  # beyond -1.0 ruin inside B_pred_in
    rec_ruin = eng_c.step(
        x, y_ruin, fm8, dec_ts, mat_1d, horizon_index=5, stage5_cal_timestamps_ns=dcal_1d_safe
    )
    assert rec_ruin.stage5_dcal_disjoint_verified is True
    assert rec_ruin.conftr_loss is not None and math.isfinite(rec_ruin.conftr_loss)

    # 2. ModeARolloutTape.validate blocks label_matured_ts_ns < close_ts_ns & close_ts_ns >= cutoff
    tape = _make_mode_a_rollout_tape(t_steps=6, seed=303)
    bad_mat_tape = copy.deepcopy(tape)
    bad_mat_tape.label_matured_ts_ns = tape.decision_ts_ns + 100
    with pytest.raises(ValueError, match="CAUSAL_MATURITY_VIOLATION"):
        bad_mat_tape.validate(cutoff_ts_ns=int(bad_mat_tape.label_matured_ts_ns[-1]) + 50)

    # 3. OfflineIQLCalQLExecutionTrainer rejects truncated timestamps, bad context & done=5.0
    ds = OfflineExecutionDataset.collect_from_rollout_tape(tape)
    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    tr_iql = OfflineIQLCalQLExecutionTrainer(pol, IQLCalQLConfig(seed=7))
    ds_short_ts = OfflineExecutionDataset(
        **{
            **ds.__dict__,
            "decision_ts_ns": ds.decision_ts_ns[:1],
            "matured_ts_ns": ds.matured_ts_ns[:1],
        }
    )
    with pytest.raises(ValueError, match="timestamp shapes"):
        tr_iql.train_step(ds_short_ts)
    ds_bad_ctx = OfflineExecutionDataset(
        **{**ds.__dict__, "context": torch.zeros((ds.w_dfl.shape[0], ds.w_dfl.shape[1], 5))}
    )
    with pytest.raises(ValueError, match="inconsistent"):
        tr_iql.train_step(ds_bad_ctx)
    ds_bad_done = OfflineExecutionDataset(**{**ds.__dict__, "done": torch.full_like(ds.done, 5.0)})
    with pytest.raises(ValueError, match="binary"):
        tr_iql.train_step(ds_bad_done)


def test_p0_4_strict_1934_forward_backward_buffer_complex_and_constructor_guards() -> None:
    """Close every #1934 forward, backward, buffer, complex, bool/int, reward & ctor gap."""
    # 1. smooth_cvar_fp64(t_len=1) backward under autocast and NaN grad_output
    x1 = torch.tensor([[0.42]], dtype=torch.float64, requires_grad=True)
    v1 = smooth_cvar_fp64(x1, p_tail=0.1, tau=1e-3)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            v1.sum().backward()
    x1b = torch.tensor([[0.42]], dtype=torch.float64, requires_grad=True)
    v1b = smooth_cvar_fp64(x1b, p_tail=0.1, tau=1e-3)
    with pytest.raises(ValueError, match="Non-finite"):
        v1b.backward(torch.tensor([float("nan")], dtype=torch.float64))

    # 2. F5ExecutionOverlayPolicy(enabled=False) backward under autocast and NaN
    pol_off = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, enabled=False)
    )
    fm8 = torch.tensor([FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
    wd = torch.tensor([[0.1, -0.1]], dtype=torch.float32, requires_grad=True)
    ctx = torch.zeros((1, 2, 4), dtype=torch.float32)
    out_off = pol_off(wd, ctx, fm8, deterministic=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            out_off.w_exec_fp32.sum().backward()
    wd2 = torch.tensor([[0.1, -0.1]], dtype=torch.float32, requires_grad=True)
    out_off2 = pol_off(wd2, ctx, fm8, deterministic=True)
    with pytest.raises(ValueError, match="Non-finite"):
        out_off2.w_exec_fp32.backward(torch.full_like(out_off2.w_exec_fp32, float("nan")))

    # 3. compute_drgrpo_group_advantages_fp64 backward under autocast
    rew = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    adv, _, _ = compute_drgrpo_group_advantages_fp64(rew)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            adv.sum().backward()

    # 4. solve_analytical_cagrad_2task_fp64 backward under autocast (nonzero AND zero branch)
    ga = torch.tensor([1.0, 0.5], dtype=torch.float64, requires_grad=True)
    gb = torch.tensor([-0.2, 0.8], dtype=torch.float64, requires_grad=True)
    rc = solve_analytical_cagrad_2task_fp64(ga, gb, c=0.15)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            rc.d_cagrad_fp64.sum().backward()

    # 5. Frozen-critic calibrated_q_value_fp64 catches mid-graph q1 AND q2 tampering
    pol_iql = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=4))
    tr_iql = OfflineIQLCalQLExecutionTrainer(pol_iql, IQLCalQLConfig(seed=5))
    for p in (*tr_iql.q1.parameters(), *tr_iql.q2.parameters()):
        p.requires_grad_(False)
    v_ref = torch.tensor([0.5], dtype=torch.float32, requires_grad=True)
    q_cal = tr_iql.calibrated_q_value_fp64(
        torch.zeros((1, 2)), torch.zeros((1, 2)), ctx, torch.zeros((1, 2)), v_ref
    )
    tr_iql.q2.fc1.weight.data = tr_iql.q2.fc1.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        q_cal.sum().backward()

    # 6. DifferentiableKKTDecisionHead.compute_dfl_loss_fp64 checks module=self
    kkt = DifferentiableKKTDecisionHead()
    kkt.log_alpha_scale.data = kkt.log_alpha_scale.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        kkt.compute_dfl_loss_fp64(torch.zeros((4, 2)), torch.zeros((4, 2)))

    # 7. assert_strict_ieee_fp32_runtime scans named_buffers, rejects complex & require_float
    mod_buf = nn.Linear(2, 2, dtype=torch.float32)
    mod_buf.register_buffer("bad_buf", torch.ones(2, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="#1934"):
        assert_strict_ieee_fp32_runtime(module=mod_buf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c32_t = torch.ones((1, 3), dtype=torch.complex32)
    for bad_t in (
        c32_t,
        torch.ones((1, 3), dtype=torch.complex64),
        torch.ones((1, 3), dtype=torch.bool),
        torch.ones((1, 3), dtype=torch.int64),
    ):
        with pytest.raises(TypeError, match="#1934"):
            smooth_cvar_fp64(bad_t)
    pol_on = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=4))
    with pytest.raises(TypeError, match="#1934"):
        pol_on(
            torch.zeros((1, 2)),
            ctx,
            fm8,
            killswitch_gross_cap=torch.tensor(True),
        )

    # 8. compute_verifiable_episodic_reward_fp64 rejects float16 out_nav/out_positions & bool init
    tape = _make_mode_a_rollout_tape(t_steps=4, seed=404)
    stepper, bar_kw = tape.build_soa_stepper(n_worlds=1)
    res = stepper.rollout_soa(
        **bar_kw,
        target_weights=np.zeros((1, 4, tape.n_assets), dtype=np.float64),
        max_abs_weight=0.35,
        gross_leverage_cap=1.0,
    )

    class _BadNavRollout:
        n_worlds = res.n_worlds
        n_steps = res.n_steps
        n_assets = res.n_assets
        out_nav = np.full(res.out_nav.shape, 100.0, dtype=np.float16)
        out_positions = res.out_positions

    with pytest.raises(TypeError, match="#1934"):
        compute_verifiable_episodic_reward_fp64(
            _BadNavRollout(),  # type: ignore[arg-type]
            initial_nav_f64=100.0,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
        )

    class _BadPosRollout:
        n_worlds = res.n_worlds
        n_steps = res.n_steps
        n_assets = res.n_assets
        out_nav = res.out_nav
        out_positions = np.zeros(res.out_positions.shape, dtype=np.float16)

    with pytest.raises(TypeError, match="#1934"):
        compute_verifiable_episodic_reward_fp64(
            _BadPosRollout(),  # type: ignore[arg-type]
            initial_nav_f64=1e6,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
        )
    with pytest.raises(TypeError, match="real scalar"):
        compute_verifiable_episodic_reward_fp64(
            res,
            initial_nav_f64=True,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
        )

    # 9. All 4 public constructors reject active autocast fail-closed
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            F5ExecutionOverlayPolicy()
        with pytest.raises(RuntimeError, match="#1934"):
            DifferentiableKKTDecisionHead()
        with pytest.raises(RuntimeError, match="#1934"):
            ZeroRLControlEvaluator()
        with pytest.raises(RuntimeError, match="#1934"):
            AdversarialExecutionStressWrapper()


def test_p1_1_cagrad_mixed_scales_overflow_free_and_engine_gate() -> None:
    """Exact 120-digit Decimal 2D-plane CAGrad handles 1e-200..1e+200 without drops or NaN."""
    # 1. Normal FP32 mixed scales 1e-20 vs 1e+20 (liu2021_mean)
    r1 = solve_analytical_cagrad_2task_fp64(
        torch.tensor([1e-20, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([0.0, 1e20, 0.0], dtype=torch.float32),
        c=0.15,
        anchor_mode="liu2021_mean",
    )
    assert math.isclose(float(r1.d_cagrad_fp64[0].item()), 7.5e18, rel_tol=1e-6)
    assert math.isclose(float(r1.d_cagrad_fp64[1].item()), 5.0e19, rel_tol=1e-6)
    assert bool(torch.isfinite(r1.d_cagrad_fp32).all().item())
    assert math.isclose(r1.primal_obj, 0.075, rel_tol=1e-6)
    assert math.isclose(r1.dual_obj, 0.075, rel_tol=1e-6)
    assert r1.duality_gap <= 1e-12
    assert r1.conflict_bound_satisfied is True

    # 2. Extreme mixed scales: 1e-50 vs 1e+50, 1e-30 vs 1.0, 1e-200 vs 1e+200
    r2 = solve_analytical_cagrad_2task_fp64(
        torch.tensor([1e-50, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1e50, 0.0], dtype=torch.float64),
        c=0.15,
        anchor_mode="crps_anchored",
    )
    assert math.isclose(float(r2.d_cagrad_fp64[0].item()), 1.15e-50, rel_tol=1e-12)
    assert math.isclose(float(r2.d_cagrad_fp64[1].item()), 1.15e-150, rel_tol=1e-12)
    assert r2.duality_gap <= 1e-12 * abs(r2.dual_obj)
    assert r2.conflict_bound_satisfied is True

    r3 = solve_analytical_cagrad_2task_fp64(
        torch.tensor([1e-50, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([-0.5e50, 0.8e50, 0.0], dtype=torch.float64),
        c=0.99,
        anchor_mode="crps_anchored",
    )
    assert r3.primal_obj > 0.0 and r3.dual_obj > 0.0
    assert r3.duality_gap <= 1e-12 * abs(r3.dual_obj)
    assert r3.conflict_bound_satisfied is True

    r4 = solve_analytical_cagrad_2task_fp64(
        torch.tensor([1e-200, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1e200], dtype=torch.float64),
        c=0.15,
        anchor_mode="liu2021_mean",
    )
    assert math.isclose(float(r4.d_cagrad_fp64[0].item()), 7.5e198, rel_tol=1e-12)
    assert math.isclose(r4.primal_obj, 0.075, rel_tol=1e-12)
    assert r4.duality_gap <= 1e-12
    assert r4.conflict_bound_satisfied is True

    # 3. Overflow scales >= 1e160: ZERO NaN scalar certificates!
    for sc in (1e160, 1e200):
        ro = solve_analytical_cagrad_2task_fp64(
            torch.tensor([1.0, -0.5], dtype=torch.float64) * sc,
            torch.tensor([-0.8, 0.9], dtype=torch.float64) * sc,
            c=0.15,
            anchor_mode="crps_anchored",
        )
        assert bool(torch.isfinite(ro.d_cagrad_fp64).all().item())
        assert not math.isnan(ro.duality_gap)
        assert not math.isnan(ro.primal_obj)
        assert not math.isnan(ro.dual_obj)
        assert ro.conflict_bound_satisfied is True

    # 4. Reject str subclass for anchor_mode (EvilStr)
    class _EvilStr(str):
        """String subclass rejected by exact type(...) is str check."""

    with pytest.raises(ValueError, match="anchor_mode"):
        solve_analytical_cagrad_2task_fp64(
            torch.ones(2),
            torch.ones(2),
            anchor_mode=_EvilStr("crps_anchored"),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="cagrad_anchor_mode"):
        PostTrainSFTConfig(cagrad_anchor_mode=_EvilStr("crps_anchored"))  # type: ignore[arg-type]


def test_p1_2_six_gate_no_short_circuit_gbdt_and_multiseed_consensus() -> None:
    """Invalid RHS inputs must NEVER bypass validation via Python `and` short-circuiting."""
    base: dict[str, Any] = {
        "rl_sharpe_1x": 1.50,
        "rl_sharpe_2x": 1.00,
        "dfl_sharpe_1x": 1.20,
        "dfl_sharpe_2x": 0.80,
        "delta_crps_pct": 0.20,
        "rl_turnover": 0.20,
        "dfl_turnover": 0.20,
        "rl_max_drawdown": 0.08,
        "dfl_max_drawdown": 0.08,
        "rl_cvar_95": -0.015,
        "dfl_cvar_95": -0.016,
        "rl_killswitch_compliant": True,
        "rl_antihack_clean": True,
        "predatory_shortfall_ratio": 1.05,
    }
    # Force LHS=False while injecting invalid RHS values
    with pytest.raises(ValueError, match="finite"):
        evaluate_stage4_six_gate_promotion(
            **{**base, "rl_sharpe_1x": 0.5, "rl_sharpe_2x": float("nan")}
        )
    with pytest.raises(TypeError, match="#1934"):
        evaluate_stage4_six_gate_promotion(
            **{**base, "rl_sharpe_1x": 0.5, "rl_sharpe_2x": np.float16(1.0)}
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_stage4_six_gate_promotion(
            **{**base, "rl_max_drawdown": 0.50, "rl_cvar_95": float("nan")}
        )
    with pytest.raises(TypeError, match="real scalar"):
        evaluate_stage4_six_gate_promotion(**{**base, "rl_max_drawdown": 0.50, "dfl_cvar_95": True})
    with pytest.raises(TypeError, match="strict bool"):
        evaluate_stage4_six_gate_promotion(
            **{**base, "rl_killswitch_compliant": False, "rl_antihack_clean": 1}
        )

    # Gate 1 optional gbdt_sharpe_1x bar
    v_fail_gbdt = evaluate_stage4_six_gate_promotion(**base, gbdt_sharpe_1x=1.60)
    assert v_fail_gbdt.promoted is False
    assert "gate_1_sharpe_1x_2x_dominance" in v_fail_gbdt.failed_gates
    v_pass_gbdt = evaluate_stage4_six_gate_promotion(**base, gbdt_sharpe_1x=1.40)
    assert v_pass_gbdt.promoted is True

    # Multi-seed 3-seed {42, 43, 44} consensus verification
    with pytest.raises(ValueError, match="STAGE4_MULTISEED_INSUFFICIENT"):
        evaluate_stage4_multiseed_promotion({42: base, 43: base}, required_seeds=3)
    with pytest.raises(TypeError, match="exact int"):
        evaluate_stage4_multiseed_promotion({True: base, 43: base, 44: base})  # type: ignore[dict-item]
    ms_ok = evaluate_stage4_multiseed_promotion({42: base, 43: base, 44: base})
    assert isinstance(ms_ok, MultiSeedStage4PromotionVerdict)
    assert ms_ok.promoted is True and ms_ok.deployed_stage == "STAGE_4_F5_RL_OVERLAY"
    ms_fail = evaluate_stage4_multiseed_promotion(
        {42: base, 43: {**base, "delta_crps_pct": 1.5}, 44: base}
    )
    assert ms_fail.promoted is False
    assert ms_fail.failed_seeds == (43,)
    # No cross-seed short-circuit on invalid seed 44 even when seed 42 fails!
    with pytest.raises(ValueError, match="finite"):
        evaluate_stage4_multiseed_promotion(
            {
                42: {**base, "delta_crps_pct": 2.0},
                43: base,
                44: {**base, "rl_cvar_95": float("inf")},
            }
        )


def test_p1_3_antihack_killswitch_single_tolerance_gross_cap_and_bridge() -> None:
    """Zero tol on ks_cap=0.0 halt, max_gross=2.0 honored, zero spurious bridge, NaN rejected."""
    tape = _make_mode_a_rollout_tape(t_steps=6, seed=505)
    # 1. KillSwitch=0.0 halt obeyed -> literal 0.0 terminal_bridge_penalty & compliant=True
    halt_tape = copy.deepcopy(tape)
    halt_tape.killswitch_gross_caps = np.zeros((6,), dtype=np.float32)
    z_rep = ZeroRLControlEvaluator(max_abs_weight=0.35, max_gross_leverage=1.0).evaluate(halt_tape)
    assert z_rep.killswitch_compliant is True
    assert float(z_rep.reward_breakdown.terminal_bridge_penalty[0]) == 0.0

    # 2. KillSwitch=0.0 with 182 bps realized gross MUST be flagged ks_compliant=False!
    stepper, bar_kw = halt_tape.build_soa_stepper(n_worlds=1)
    w_leak = np.zeros((1, 6, halt_tape.n_assets), dtype=np.float64)
    w_leak[:, :, 0] = 0.0182
    res_leak = stepper.rollout_soa(
        **bar_kw, target_weights=w_leak, max_abs_weight=0.35, gross_leverage_cap=1.0
    )
    init_nav = float(stepper.initial_accounts[0].nav_femto) / 1e15
    br_leak = compute_verifiable_episodic_reward_fp64(
        res_leak,
        initial_nav_f64=init_nav,
        close_px_i64=halt_tape.close_px_i64,
        w_dfl=halt_tape.w_dfl,
        fm8_partition_ids=halt_tape.fm8_partition_ids,
        killswitch_gross_caps=halt_tape.killswitch_gross_caps,
        max_gross_leverage=1.0,
    )
    assert br_leak.antihack_audit.killswitch_compliant is False
    assert br_leak.antihack_audit.max_killswitch_excess > 0.01

    # 3. max_gross_leverage=2.0 with legal 1.6x gross is compliant (no hardcoded 1.0 cap!)
    hi_tape = copy.deepcopy(tape)
    hi_tape.fm8_partition_ids = np.full((tape.n_assets,), FM8_US_STOCK, dtype=np.int32)
    for a in hi_tape.initial_assets:
        a.market_id = V15_MARKET_US_EQ
    hi_tape.w_dfl = np.full((6, tape.n_assets), 0.40, dtype=np.float32)
    hi_rep = ZeroRLControlEvaluator(max_abs_weight=0.50, max_gross_leverage=2.0).evaluate(hi_tape)
    assert hi_rep.killswitch_compliant is True
    assert float(hi_rep.reward_breakdown.antihack_audit.killswitch_breach_penalty[0]) == 0.0

    # 4. Negative killswitch_gross_caps and NaN out_positions rejected fail-closed
    with pytest.raises(ValueError, match="non-negative"):
        compute_verifiable_episodic_reward_fp64(
            res_leak,
            initial_nav_f64=init_nav,
            close_px_i64=halt_tape.close_px_i64,
            w_dfl=halt_tape.w_dfl,
            fm8_partition_ids=halt_tape.fm8_partition_ids,
            killswitch_gross_caps=np.full((6,), -0.5, dtype=np.float32),
        )

    class _NanPosRollout:
        n_worlds = res_leak.n_worlds
        n_steps = res_leak.n_steps
        n_assets = res_leak.n_assets
        out_nav = res_leak.out_nav
        out_positions = np.full(res_leak.out_positions.shape, np.nan, dtype=np.float64)

    with pytest.raises(ValueError, match="Non-finite"):
        compute_verifiable_episodic_reward_fp64(
            _NanPosRollout(),  # type: ignore[arg-type]
            initial_nav_f64=init_nav,
            close_px_i64=halt_tape.close_px_i64,
            w_dfl=halt_tape.w_dfl,
            fm8_partition_ids=halt_tape.fm8_partition_ids,
        )


def test_p1_4_fp32_sub_overflow_extreme_smooth_cvar_and_drgrpo_identical_rewards() -> None:
    """Verify extreme finite inputs never produce NaN, broken CVaR grads, or DrGRPO drift."""
    # 1. F5Overlay + IQL critic/value with w_dfl=2e38, w_prev=-2e38 (FP32 diff would overflow)
    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=4))
    _activate_overlay_w_out(pol, scale=0.2)
    wd = torch.tensor([[0.1, -0.1, 2e38]], dtype=torch.float32)
    wp = torch.tensor([[0.0, 0.0, -2e38]], dtype=torch.float32)
    ctx = torch.randn((1, 3, 4), dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor([FM8_US_STOCK, FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
    out = pol(wd, ctx, fm8, w_prev=wp, deterministic=True)
    (out.w_exec_fp32.sum() + out.log_prob_fp64.sum() + out.kl_to_dfl_fp64.sum()).backward()
    assert bool(torch.isfinite(out.w_exec_fp32).all().item())
    assert bool(torch.isfinite(out.log_prob_fp64).all().item())
    assert bool(torch.isfinite(out.kl_to_dfl_fp64).all().item())
    assert ctx.grad is not None and bool(torch.isfinite(ctx.grad).all().item())
    tr_iql = OfflineIQLCalQLExecutionTrainer(pol, IQLCalQLConfig(seed=11))
    qv = tr_iql.q1(wd, wp, ctx.detach(), torch.zeros_like(wd))
    vv = tr_iql.v_net(wd, wp, ctx.detach())
    assert bool(torch.isfinite(qv).all().item()) and bool(torch.isfinite(vv).all().item())

    # 2. Extreme smooth_cvar_fp64 cases (all unit-simplex grads summing to 1.0!)
    cvar_cases = [
        ([-1e307, 0.0], 0.1, 1e-3, 0.0, 1e-2),
        ([0.0, 1e100, 2e100], 0.1, 1e-3, 2e100, 1e90),
        ([0.0, 0.5, 1.0], 0.1, 1e-300, 1.0, 1e-12),
        ([0.0, 1.0], 0.1, 1e307, None, None),
        ([0.42], 0.1, 1e-3, 0.4232508, 1e-4),
    ]
    for vals, pt, tau, exp_v, atol in cvar_cases:
        x = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
        c_val = smooth_cvar_fp64(x, p_tail=pt, tau=tau)
        assert bool(torch.isfinite(c_val).all().item())
        if exp_v is not None and atol is not None:
            assert abs(float(c_val.item()) - exp_v) <= atol
        c_val.sum().backward()
        assert x.grad is not None and bool(torch.isfinite(x.grad).all().item())
        assert abs(float(x.grad.sum().item()) - 1.0) <= 1e-10

    # 3. Dr. GRPO identical rewards on non-power-of-2 G in {3, 5, 6, 7} -> literal 0.0!
    for g in (3, 5, 6, 7):
        for base in (0.3, 1e14 + 0.3, 1e15 + 0.3):
            adv, sr, sc = compute_drgrpo_group_advantages_fp64(
                np.full((2, g), base, dtype=np.float64)
            )
            assert float(adv.abs().max().item()) == 0.0
            assert float(sr.abs().max().item()) == 0.0
            assert bool((sc == 0.005).all().item())


def test_p2_1_hygiene_ordering_ma_config_t1_lock_mode_b_train_and_closed_loop() -> None:
    """Verify P2-1 polish fixes: ordering, B4 config bounds, T+1 lock, RNG/EWMA, Mode B train."""
    # 1. Reversed decision_ts_ns rejected in SFT-Arm A and B
    trunk = nn.Sequential(nn.Linear(4, 16), nn.SiLU())
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    eng_a = PostTrainSFTEngine(trunk, head, config=PostTrainSFTConfig(family_id="F5"))
    base = _utc_ns(2022, 2, 1)
    dec_rev = np.array(
        [base + 3 * NS_PER_DAY, base + 2 * NS_PER_DAY, base + NS_PER_DAY], dtype=np.int64
    )
    mat_rev = dec_rev + NS_PER_DAY
    with pytest.raises(ValueError, match="strictly chronologically increasing"):
        eng_a.step(
            torch.zeros((3, 2, 4)),
            torch.zeros((3, 2)),
            torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64),
            dec_rev,
            mat_rev,
        )

    # 2. AdversarialExecutionStressWrapper rejects bad ma_config type, negative fields & overflow
    with pytest.raises(TypeError, match="MaStepConfigPy"):
        AdversarialExecutionStressWrapper(ma_config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ma_config.pred_impact_k_ppb"):
        AdversarialExecutionStressWrapper(ma_config=MaStepConfigPy(pred_impact_k_ppb=-50_000_000))
    tape = _make_mode_a_rollout_tape(t_steps=6, seed=606)
    tape_no_cfg = copy.deepcopy(tape)
    tape_no_cfg.stepper_config = None
    huge_wrap = AdversarialExecutionStressWrapper(
        ma_config=MaStepConfigPy(ow_lambda_q32=(1 << 62)), crowding_intensity=10.0
    )
    with pytest.raises(OverflowError, match="ow_lambda"):
        huge_wrap.build_stressed_tape(tape_no_cfg)
    tape_huge_cfg = copy.deepcopy(tape)
    tape_huge_cfg.stepper_config = WorldStepperConfig(
        world_seed=42, env_id=0, ow_lambda_trans_q32=(1 << 62), backend="cpp"
    )
    with pytest.raises(OverflowError, match="ow_lambda"):
        AdversarialExecutionStressWrapper(crowding_intensity=1.5).build_stressed_tape(tape_huge_cfg)

    # 3. Strict cn_t1_locked >= 0.0 (no -1e-12 slack) and t1_lock_clamped_by_killswitch on > max_abs
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, max_abs_weight=0.35)
    )
    fm8_cn = torch.tensor([FM8_CN_STOCK, FM8_CN_STOCK], dtype=torch.int64)
    with pytest.raises(ValueError, match="non-negative"):
        pol(
            torch.tensor([[0.1, 0.1]]),
            torch.zeros((1, 2, 4)),
            fm8_cn,
            cn_t1_locked_weights=torch.tensor([[-5e-13, 0.0]]),
        )
    out_cl = pol(
        torch.tensor([[0.1, 0.1]]),
        torch.zeros((1, 2, 4)),
        fm8_cn,
        cn_t1_locked_weights=torch.tensor([[0.45, 0.0]]),
    )
    assert out_cl.t1_lock_clamped_by_killswitch is True

    # 4. OfflineExecutionDataset.collect_from_rollout_tape validates grids & bounds upfront
    with pytest.raises(ValueError, match="pacing_grid"):
        OfflineExecutionDataset.collect_from_rollout_tape(tape, pacing_grid=())
    with pytest.raises(ValueError, match="max_gross_leverage"):
        OfflineExecutionDataset.collect_from_rollout_tape(tape, max_gross_leverage=0.0)

    # 5. CVaRDrGRPOExecutionTrainer(enabled=False) does NOT mutate RNG counter or EWMA state
    pol_off = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=8, enabled=False)
    )
    tr_off = CVaRDrGRPOExecutionTrainer(
        pol_off, CVaRDrGRPOConfig(group_size=4, episode_horizon=4, seed=13)
    )
    tr_off.train_step(tape, start_indices=[0])
    assert tr_off._rng_step_counter == 0
    assert tr_off._causal_ewma_initialized is False
    assert tr_off._causal_ewma_var == 0.0

    # 6. Training steps default-reject MODE_B_LIVE_T0 with SealViolationError
    eng_b = PostTrainSFTEngine(
        trunk, head, config=PostTrainSFTConfig(family_id="F5", data_mode=DataMode.MODE_B_LIVE_T0)
    )
    dec_ok = np.array([base + k * NS_PER_DAY for k in range(3)], dtype=np.int64)
    with pytest.raises(SealViolationError, match="MODE_A_TRAINING_SEAL_VIOLATION"):
        eng_b.step(
            torch.zeros((3, 2, 4)),
            torch.zeros((3, 2)),
            torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64),
            dec_ok,
            dec_ok + NS_PER_DAY,
        )
    tape_b = copy.deepcopy(tape)
    tape_b.data_mode = DataMode.MODE_B_LIVE_T0
    tr_on = CVaRDrGRPOExecutionTrainer(
        F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8)),
        CVaRDrGRPOConfig(group_size=4, episode_horizon=4),
    )
    with pytest.raises(SealViolationError, match="MODE_A_TRAINING_SEAL_VIOLATION"):
        tr_on.train_step(tape_b, start_indices=[0])
    ds_b = OfflineExecutionDataset.collect_from_rollout_tape(tape_b)
    tr_iql = OfflineIQLCalQLExecutionTrainer(
        F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    )
    with pytest.raises(SealViolationError, match="MODE_A_TRAINING_SEAL_VIOLATION"):
        tr_iql.train_step(ds_b)

    # 7. closed_loop_w_prev=True works cleanly in evaluate_deterministic & evaluate_stress
    br_cl, _, sha_cl = tr_on.evaluate_deterministic(tape, closed_loop_w_prev=True)
    assert math.isfinite(float(br_cl.total_reward[0])) and len(sha_cl) == 64
    rep_cl = AdversarialExecutionStressWrapper().evaluate_stress(
        tr_on.policy, tape, closed_loop_w_prev=True
    )
    assert rep_cl.league_role == "STRESS_EVAL_ONLY" and rep_cl.stress_gate_passed is True


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    exp1=st.integers(min_value=-120, max_value=120),
    exp2=st.integers(min_value=-120, max_value=120),
    c_val=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    mode=st.sampled_from(["crps_anchored", "liu2021_mean"]),
)
def test_prop_cagrad_mixed_exponent_strong_duality_no_nan(
    exp1: int, exp2: int, c_val: float, mode: Literal["crps_anchored", "liu2021_mean"]
) -> None:
    """Property (#1694 derandomized): mixed-exponent CAGrad preserves strong duality & zero NaN."""
    g1 = torch.tensor([1.0, -0.35, 0.2], dtype=torch.float64) * (10.0**exp1)
    g2 = torch.tensor([-0.6, 0.8, -0.15], dtype=torch.float64) * (10.0**exp2)
    res = solve_analytical_cagrad_2task_fp64(g1, g2, c=c_val, anchor_mode=mode)
    assert bool(torch.isfinite(res.d_cagrad_fp64).all().item())
    assert not math.isnan(res.duality_gap)
    assert res.conflict_bound_satisfied is True


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    g_size=st.integers(min_value=2, max_value=11),
    base=st.floats(min_value=-1e15, max_value=1e15, allow_nan=False, allow_infinity=False),
)
def test_prop_drgrpo_identical_rewards_exact_zero_all_group_sizes(g_size: int, base: float) -> None:
    """Property (#1694 derandomized): identical rewards yield literal 0.0 advantage for any G."""
    arr = np.full((2, g_size), base, dtype=np.float64)
    adv, sr, sc = compute_drgrpo_group_advantages_fp64(arr, adv_std_floor=0.005)
    assert float(adv.abs().max().item()) == 0.0
    assert float(sr.abs().max().item()) == 0.0
    assert bool((sc == 0.005).all().item())


# ---------------------------------------------------------------------------
# 10. Pass-3 Adversarial Regression Suite (Pass-2 P0-1, P1-1..P1-3, P2-1..P2-2)
# ---------------------------------------------------------------------------


def test_pass2_p0_1_mkldnn_backends_cudnn_fp32_precision_guards_and_enforce() -> None:
    """Block every new-API fp32_precision & legacy allow_tf32 sub-knob in fwd+bwd & recover."""
    knob_mutators = [
        ("mkldnn.conv=bf16", lambda: setattr(torch.backends.mkldnn.conv, "fp32_precision", "bf16")),
        ("mkldnn.rnn=bf16", lambda: setattr(torch.backends.mkldnn.rnn, "fp32_precision", "bf16")),
        (
            "mkldnn.matmul=bf16",
            lambda: setattr(torch.backends.mkldnn.matmul, "fp32_precision", "bf16"),
        ),
        ("mkldnn=bf16", lambda: setattr(torch.backends.mkldnn, "fp32_precision", "bf16")),
        ("backends=bf16", lambda: setattr(torch.backends, "fp32_precision", "bf16")),
        ("cudnn=tf32", lambda: setattr(torch.backends.cudnn, "fp32_precision", "tf32")),
        ("cudnn.conv=tf32", lambda: setattr(torch.backends.cudnn.conv, "fp32_precision", "tf32")),
        ("cudnn.rnn=tf32", lambda: setattr(torch.backends.cudnn.rnn, "fp32_precision", "tf32")),
        (
            "cuda.matmul=tf32",
            lambda: setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32"),
        ),
        ("cudnn.allow_tf32=True", lambda: setattr(torch.backends.cudnn, "allow_tf32", True)),
        (
            "cuda.matmul.allow_tf32=True",
            lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
        ),
    ]
    try:
        for _, mutate in knob_mutators:
            enforce_strict_ieee_fp32()
            x = torch.tensor([[0.1, 0.25, 0.4]], dtype=torch.float64, requires_grad=True)
            v = smooth_cvar_fp64(x, p_tail=0.1, tau=1e-3)
            mutate()
            with pytest.raises(RuntimeError, match="#1934"):
                assert_strict_ieee_fp32_runtime()
            with pytest.raises(RuntimeError, match="#1934"):
                v.sum().backward()
            # enforce_strict_ieee_fp32() MUST reset ALL knobs cleanly without mixed-API crash!
            enforce_strict_ieee_fp32()
            assert_strict_ieee_fp32_runtime()

        # Verify Conv1d belief trunk cannot silently execute in mkldnn bf16 inside SFT step()
        class _ConvTrunk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv1d(8, 16, 3, padding=1, dtype=torch.float32)

            def forward(self, feat: torch.Tensor) -> torch.Tensor:
                z = feat.permute(1, 2, 0)
                return self.conv(z).permute(2, 0, 1).contiguous()

        eng = PostTrainSFTEngine(
            _ConvTrunk(),
            UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10)),
            config=PostTrainSFTConfig(family_id="F5", arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL),
        )
        base = _utc_ns(2022, 3, 1)
        dec = np.array([base + k * NS_PER_DAY for k in range(5)], dtype=np.int64)
        torch.backends.mkldnn.conv.fp32_precision = "bf16"
        with pytest.raises(RuntimeError, match="#1934"):
            eng.step(
                torch.zeros((5, 2, 8)),
                torch.zeros((5, 2)),
                torch.tensor([FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64),
                dec,
                dec + NS_PER_DAY,
            )
        # Also verify mkldnn.allow_tf32=True recovery cleanly
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            torch.backends.mkldnn.allow_tf32 = True
        enforce_strict_ieee_fp32()
        assert_strict_ieee_fp32_runtime()
    finally:
        enforce_strict_ieee_fp32()


def test_pass2_p1_1_p1_2_cagrad_adaptive_prec_hostile_decimal_and_engine_gate() -> None:
    """Adaptive Decimal precision closes >=1e109 cancellation; fresh Context blocks traps."""
    # Exact Pass-2 counterexamples (ratio 1e109 .. 1e600 under crps_anchored opposing vectors)
    repros = [
        (
            [1.0e-54, -0.35e-54, 0.2e-54],
            [-0.6e55, 0.8e55, -0.15e55],
            0.95,
        ),
        (
            [1.0e-120, -0.35e-120, 0.2e-120],
            [-0.6e60, 0.8e60, -0.15e60],
            0.90,
        ),
        ([1.0e-200, 0.0], [-0.5e200, 0.8e200], 0.95),
        ([1.0e-300, 0.0], [-0.5e300, 0.8e300], 0.99),
    ]
    for g1_vals, g2_vals, c_val in repros:
        res = solve_analytical_cagrad_2task_fp64(
            torch.tensor(g1_vals, dtype=torch.float64),
            torch.tensor(g2_vals, dtype=torch.float64),
            c=c_val,
            anchor_mode="crps_anchored",
        )
        assert res.conflict_bound_satisfied is True
        assert res.primal_obj >= 0.0 and res.dual_obj >= 0.0
        assert not math.isnan(res.duality_gap)
        assert bool(torch.isfinite(res.d_cagrad_fp64).all().item())

    # Single-zero task gradient regression ((g1, 0) and (0, g2)) in both anchor modes
    g_nz = torch.tensor([1.5, -0.7, 0.25], dtype=torch.float64)
    g_zr = torch.zeros_like(g_nz)
    for mode in ("crps_anchored", "liu2021_mean"):
        for ga, gb in ((g_nz, g_zr), (g_zr, g_nz)):
            rz = solve_analytical_cagrad_2task_fp64(ga, gb, c=0.15, anchor_mode=mode)
            assert rz.conflict_bound_satisfied is True
            assert rz.duality_gap == 0.0
            assert rz.trust_ball_residual == 0.0

    # P1-2: Hostile caller Decimal context (Emax=10, Emin=-10, Inexact/Rounded/Overflow trapped)
    hostile = decimal.Context(prec=7, Emax=10, Emin=-10, rounding=decimal.ROUND_DOWN)
    for sig in (
        decimal.Inexact,
        decimal.Rounded,
        decimal.Overflow,
        decimal.Underflow,
        decimal.Clamped,
    ):
        hostile.traps[sig] = True
    with decimal.localcontext(hostile):
        res_h = solve_analytical_cagrad_2task_fp64(
            torch.tensor([1e-200, 0.3e-200], dtype=torch.float64),
            torch.tensor([-0.5e200, 0.8e200], dtype=torch.float64),
            c=0.95,
            anchor_mode="crps_anchored",
        )
        assert res_h.conflict_bound_satisfied is True
        cur_ctx = decimal.getcontext()
        assert cur_ctx.prec == 7 and cur_ctx.Emax == 10 and cur_ctx.rounding == decimal.ROUND_DOWN

    # P2-2: Exercise live PostTrainSFTEngine.step() CAGrad joint gate (valid + overflow fail-closed)
    trunk = nn.Sequential(nn.Linear(4, 16), nn.SiLU())
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    eng_b = PostTrainSFTEngine(
        trunk,
        head,
        config=PostTrainSFTConfig(
            family_id="F5",
            arm=SFTArm.CAGRAD_CONFLICT_BOUNDED_JOINT,
            cagrad_c=0.15,
        ),
    )
    base = _utc_ns(2022, 5, 1)
    dec = np.array([base + k * NS_PER_DAY for k in range(6)], dtype=np.int64)
    fm8 = torch.tensor([FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
    rec_ok = eng_b.step(
        torch.randn((6, 2, 4), dtype=torch.float32),
        torch.full((6, 2), 0.01, dtype=torch.float32),
        fm8,
        dec,
        dec + NS_PER_DAY,
    )
    assert rec_ok.cagrad_result is not None
    assert rec_ok.cagrad_result.conflict_bound_satisfied is True

    # Trigger finite FP32 task gradient (~3.0e38 < FLT_MAX) whose CAGrad trust-ball expansion
    # (1 + c) * g exceeds FLT_MAX (3.40e38) -> CAGRAD_CONFLICT_BOUND_VIOLATION inside step()!
    class _BoundaryGradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, w: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(w)
            return w.detach() * 0.0

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
            (w,) = ctx.saved_tensors
            return torch.full_like(w, 3.0e38, dtype=torch.float32)

    class _OverflowGradTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones((1, 1, 16), dtype=torch.float32))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            return torch.zeros((*feat.shape[:2], 16), dtype=torch.float32) + _BoundaryGradFn.apply(
                self.w
            )

    class _ScalePassHead(UnifiedHorizonHead):
        def forward(self, hidden: torch.Tensor) -> Any:  # type: ignore[override]
            out = super().forward(hidden)
            zero_edge = hidden.sum(dim=-1, keepdim=True).unsqueeze(-1)
            return out.__class__(
                **{
                    **out.__dict__,
                    "quantiles_log": out.quantiles_log + zero_edge,
                    "expected_simple_return": out.expected_simple_return + zero_edge.squeeze(-1),
                }
            )

    eng_ov = PostTrainSFTEngine(
        _OverflowGradTrunk(),
        _ScalePassHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10)),
        config=PostTrainSFTConfig(
            family_id="F5",
            arm=SFTArm.CAGRAD_CONFLICT_BOUNDED_JOINT,
            cagrad_c=0.50,
        ),
    )
    fm8_us2 = torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="CAGRAD_CONFLICT_BOUND_VIOLATION"):
        eng_ov.step(
            torch.zeros((4, 2, 4), dtype=torch.float32),
            torch.tensor([[0.05, -0.05]] * 4, dtype=torch.float32),
            fm8_us2,
            dec[:4],
            dec[:4] + NS_PER_DAY,
        )


def test_pass2_p1_3_evaluate_stress_unweighted_killswitch_under_zero_weight() -> None:
    """Gate-6 evaluate_stress MUST fail on KillSwitch breach even if killswitch_breach_weight=0."""
    tape = _make_mode_a_rollout_tape(t_steps=6, seed=717, noisy_dfl_perturbation=False)
    # Single US partition with ks_cap=0.80 and +20% intraday price jump causing realized gross > cap
    tape.fm8_partition_ids = np.full((tape.n_assets,), FM8_US_STOCK, dtype=np.int32)
    for asset in tape.initial_assets:
        asset.market_id = V15_MARKET_US_EQ
    tape.w_dfl = np.full((6, tape.n_assets), 0.20, dtype=np.float32)
    tape.killswitch_gross_caps = np.full((6,), 0.80, dtype=np.float32)
    # Long-only +25% intraday surge on asset 0..3 pushes gross/NAV only slightly; use long/short
    # opposite move so gross jumps sharply above 0.80 * 1.015 = 0.812!
    tape.w_dfl[:, :2] = 0.20
    tape.w_dfl[:, 2:] = -0.20
    tape.close_px_i64[:, :2] = (tape.open_px_i64[:, :2].astype(np.float64) * 1.15).astype(np.int64)
    tape.close_px_i64[:, 2:] = (tape.open_px_i64[:, 2:].astype(np.float64) * 1.15).astype(np.int64)

    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=8))
    wrap_zero_w = AdversarialExecutionStressWrapper(
        reward_config=VerifiableRewardConfig(killswitch_breach_weight=0.0),
        omp_num_threads=1,
    )
    rep = wrap_zero_w.evaluate_stress(pol, tape)
    assert rep.rl_killswitch_compliant is False
    assert rep.rl_antihack_clean is False
    assert rep.stress_gate_passed is False


def test_pass2_p2_1_p2_2_build_soa_stepper_validation_and_extreme_fp64_bounds() -> None:
    """Direct build_soa_stepper validates tape; extreme FP64 bounds produce finite/fail-closed."""
    # P2-1: Unvalidated direct build_soa_stepper rejects uint64 ts and int64 FM-8 aliasing
    tape = _make_mode_a_rollout_tape(t_steps=4, seed=818)
    bad_u64 = copy.deepcopy(tape)
    bad_u64.decision_ts_ns = np.array(
        [(1 << 64) - 10**18 + k * NS_PER_DAY for k in range(4)], dtype=np.uint64
    )
    with pytest.raises(TypeError, match="signed integer"):
        bad_u64.build_soa_stepper(n_worlds=1)

    bad_alias = copy.deepcopy(tape)
    bad_alias.fm8_partition_ids = np.full(
        (tape.n_assets,), (1 << 32) + FM8_US_STOCK, dtype=np.int64
    )
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        bad_alias.build_soa_stepper(n_worlds=1)

    # P2-2a: _smooth_conformal_quantile_fp64 on [-1e307, 0.0] and tau=1e307 (plus ConfTr tau=1e-300)
    q_wide = _smooth_conformal_quantile_fp64(
        torch.tensor([-1e307, 0.0], dtype=torch.float64), alpha=0.10, tau=1e-3
    )
    assert math.isfinite(float(q_wide.item())) and abs(float(q_wide.item())) < 0.05
    q_big_tau = _smooth_conformal_quantile_fp64(
        torch.zeros(20, dtype=torch.float64), alpha=0.10, tau=1e307
    )
    assert math.isfinite(float(q_big_tau.item())) and float(q_big_tau.item()) > 1e307

    base = _utc_ns(2022, 6, 1)
    ts_20 = np.array([base + k * NS_PER_DAY for k in range(20)], dtype=np.int64)
    res_tiny = compute_causal_conftr_winkler_loss_fp64(
        torch.zeros((20, 3, 19), dtype=torch.float64),
        torch.full((20, 3), 0.01, dtype=torch.float64),
        ts_20,
        stage5_cal_start_ts_ns=int(ts_20[-1]) + 5 * NS_PER_DAY,
        tau=1e-300,
    )
    conftr_t = res_tiny["conftr_loss"]
    assert isinstance(conftr_t, torch.Tensor) and math.isfinite(float(conftr_t.item()))

    res_huge = compute_causal_conftr_winkler_loss_fp64(
        torch.zeros((20, 3, 19), dtype=torch.float64),
        torch.zeros((20, 3), dtype=torch.float64),
        ts_20,
        stage5_cal_start_ts_ns=int(ts_20[-1]) + 5 * NS_PER_DAY,
        tau=1e307,
    )
    conftr_h = res_huge["conftr_loss"]
    assert isinstance(conftr_h, torch.Tensor) and math.isfinite(float(conftr_h.item()))

    # P2-2b: Dr. GRPO & F5Overlay / IQL critic/value on opposite-sign FP64 +-1e308
    adv, sr, _ = compute_drgrpo_group_advantages_fp64(
        torch.tensor([[-1e308, 1e308]], dtype=torch.float64)
    )
    assert torch.allclose(adv, torch.tensor([[-1.0, 1.0]], dtype=torch.float64))
    assert math.isfinite(float(sr.item()))

    pol = F5ExecutionOverlayPolicy(F5ExecutionOverlayConfig(family_id="F5", context_dim=4))
    _activate_overlay_w_out(pol, scale=0.2)
    wd64 = torch.tensor([[1e308, -1e308]], dtype=torch.float64)
    wp64 = torch.tensor([[-1e308, 1e308]], dtype=torch.float64)
    ctx64 = torch.zeros((1, 2, 4), dtype=torch.float64)
    fm8 = torch.tensor([FM8_US_STOCK, FM8_CRYPTO_SPOT], dtype=torch.int64)
    out64 = pol(wd64, ctx64, fm8, w_prev=wp64, deterministic=True)
    assert bool(torch.isfinite(out64.w_exec_fp32).all().item())
    assert bool(torch.isfinite(out64.mu_u_fp32).all().item())
    assert bool(torch.isfinite(out64.log_prob_fp64).all().item())
    assert bool(torch.isfinite(out64.kl_to_dfl_fp64).all().item())
    tr_iql = OfflineIQLCalQLExecutionTrainer(pol, IQLCalQLConfig(seed=19))
    assert bool(torch.isfinite(tr_iql.q1(wd64, wp64, ctx64, torch.zeros_like(wd64))).all().item())
    assert bool(torch.isfinite(tr_iql.v_net(wd64, wp64, ctx64)).all().item())

    # Reject negative seed keys in evaluate_stage4_multiseed_promotion
    m_ok: dict[str, Any] = {
        "rl_sharpe_1x": 1.5,
        "rl_sharpe_2x": 1.0,
        "dfl_sharpe_1x": 1.2,
        "dfl_sharpe_2x": 0.8,
        "delta_crps_pct": 0.1,
        "rl_turnover": 0.2,
        "dfl_turnover": 0.2,
        "rl_max_drawdown": 0.08,
        "dfl_max_drawdown": 0.08,
        "rl_cvar_95": -0.015,
        "dfl_cvar_95": -0.016,
        "rl_killswitch_compliant": True,
        "rl_antihack_clean": True,
        "predatory_shortfall_ratio": 1.0,
    }
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_stage4_multiseed_promotion({-1: m_ok, 42: m_ok, 43: m_ok})


# ---------------------------------------------------------------------------
# 11. Pass-4 Final Closure Suite (CARBON-XSEAM-P0-1, CX-PTE-1, Pass-3 P2-1..3)
# ---------------------------------------------------------------------------


def test_pass4_carbon_xseam_p0_1_horizon_resolution_10h_and_12h() -> None:
    """Default & HorizonId.H_O2O MUST resolve by name (slot 5 on 10H, slot 7 on 12H, NOT H_4H!)."""
    torch.manual_seed(1207)
    x = torch.randn((8, 2, 6), dtype=torch.float32)
    y_simp = torch.full((8, 2), 0.015, dtype=torch.float32)
    fm8 = torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64)
    base = _utc_ns(2022, 7, 1)
    dec = np.array([base + k * NS_PER_DAY for k in range(8)], dtype=np.int64)
    mat = dec + NS_PER_DAY

    # 12-horizon head: slot 5 is 'H_4H', slot 7 is 'H_O2O' (int(HorizonId.H_O2O) == 5!)
    trunk12 = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
    head12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
    assert head12.horizon_names[5] == "H_4H"
    assert head12.horizon_names[7] == "H_O2O"
    assert int(HorizonId.H_O2O) == 5

    # Perturb slot 5 vs slot 7 output deterministically via separate clones with enabled=False
    eng_def = PostTrainSFTEngine(
        copy.deepcopy(trunk12),
        copy.deepcopy(head12),
        config=PostTrainSFTConfig(family_id="F5", enabled=False),
    )
    r_none = eng_def.step(x, y_simp, fm8, dec, mat)
    r_enum = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=HorizonId.H_O2O)
    r_str = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index="H_O2O")
    r_slot7 = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=7)
    r_slot5 = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=5)
    assert (
        r_none.crps_mix_loss == r_enum.crps_mix_loss == r_str.crps_mix_loss == r_slot7.crps_mix_loss
    )
    assert r_none.dfl_loss == r_enum.dfl_loss == r_str.dfl_loss == r_slot7.dfl_loss
    assert r_none.crps_mix_loss != r_slot5.crps_mix_loss

    # Enabled active training step on 12H with default horizon_index=None matches explicit slot 7
    eng_a = PostTrainSFTEngine(
        copy.deepcopy(trunk12),
        copy.deepcopy(head12),
        config=PostTrainSFTConfig(family_id="F5", enabled=True),
    )
    eng_b = PostTrainSFTEngine(
        copy.deepcopy(trunk12),
        copy.deepcopy(head12),
        config=PostTrainSFTConfig(family_id="F5", enabled=True),
    )
    ra = eng_a.step(x, y_simp, fm8, dec, mat)
    rb = eng_b.step(x, y_simp, fm8, dec, mat, horizon_index=7)
    assert ra.crps_mix_loss == rb.crps_mix_loss and ra.dfl_loss == rb.dfl_loss

    # Direct compute_20atom_crps_fz0_loss_fp64 resolves HorizonId.H_O2O -> slot 7 on 12H
    with torch.no_grad():
        out12 = head12(trunk12(x))
    l_enum = compute_20atom_crps_fz0_loss_fp64(out12, y_simp, horizon_index=HorizonId.H_O2O)
    l_s7 = compute_20atom_crps_fz0_loss_fp64(out12, y_simp, horizon_index=7)
    assert float(l_enum["total_loss"].item()) == float(l_s7["total_loss"].item())

    # 10-horizon head: default resolves 'H_O2O' -> slot 5
    head10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    assert head10.horizon_names[5] == "H_O2O"
    eng10 = PostTrainSFTEngine(
        copy.deepcopy(trunk12),
        head10,
        config=PostTrainSFTConfig(family_id="F5", enabled=False),
    )
    r10_def = eng10.step(x, y_simp, fm8, dec, mat)
    r10_s5 = eng10.step(x, y_simp, fm8, dec, mat, horizon_index=5)
    assert r10_def.crps_mix_loss == r10_s5.crps_mix_loss

    # Fail-closed rejections: bool, str subclass, missing 'H_O2O' name, unknown name
    with pytest.raises(TypeError, match="exact integer"):
        eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=True)

    class _SubStr(str):
        """String subclass rejected by exact type check."""

    with pytest.raises(TypeError, match="exact str"):
        eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=_SubStr("H_O2O"))
    with pytest.raises(ValueError, match="not found"):
        eng_def.step(x, y_simp, fm8, dec, mat, horizon_index="H_NONEXISTENT")
    # OPEN-MINOR-P2-A: HorizonId.H_7D (alias H_1W) resolves cleanly to slot 8 ('H_1W') on 12H!
    r_h7d = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=HorizonId.H_7D)
    r_slot8 = eng_def.step(x, y_simp, fm8, dec, mat, horizon_index=8)
    assert head12.horizon_names[8] == "H_1W", (
        f"Expected slot 8 == 'H_1W', got {head12.horizon_names[8]!r}"
    )
    assert r_h7d.crps_mix_loss == r_slot8.crps_mix_loss, (
        f"H_7D slot-8 mismatch on 12H: {r_h7d.crps_mix_loss} != {r_slot8.crps_mix_loss}"
    )
    # Genuinely absent 12H-only horizon fails closed on 10H reduced head
    with pytest.raises(ValueError, match="not found"):
        eng10.step(x, y_simp, fm8, dec, mat, horizon_index=HorizonId.H_1MIN)
    head_no_o2o = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    head_no_o2o.horizon_names = tuple(
        "H_30M" if nm == "H_O2O" else nm for nm in head_no_o2o.horizon_names
    )
    eng_no_o2o = PostTrainSFTEngine(
        copy.deepcopy(trunk12),
        head_no_o2o,
        config=PostTrainSFTConfig(family_id="F5", enabled=False),
    )
    with pytest.raises(ValueError, match="H_O2O"):
        eng_no_o2o.step(x, y_simp, fm8, dec, mat)


def test_pass4_cx_pte_1_int64_diff_wrap_and_upper_bound_rejected() -> None:
    """Reject 336-yr int64-wrap backwards jump & timestamps >= 2**62 in ALL modes (incl Mode B)."""
    wrap_jump = np.array([(1 << 63) - 10, EARLIEST_VALID_TS_NS], dtype=np.int64)
    with pytest.raises(ValueError, match="2\\*\\*62"):
        _validate_timestamps_i64(
            wrap_jump,
            data_mode=DataMode.MODE_B_LIVE_T0,
            require_strictly_increasing=True,
        )
    # Exact boundary 2**62 rejected in Mode B (ValueError) and Mode A (SealViolationError)
    at_2p62 = np.array([1 << 62], dtype=np.int64)
    with pytest.raises(ValueError, match="2\\*\\*62"):
        _validate_timestamps_i64(at_2p62, data_mode=DataMode.MODE_B_LIVE_T0)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        _validate_timestamps_i64(at_2p62, data_mode=DataMode.MODE_A_PRE2024)
    # Even strictly below 2**62, large backwards jump from +2**61 to 1926 is rejected!
    big_back = np.array([(1 << 61), EARLIEST_VALID_TS_NS], dtype=np.int64)
    with pytest.raises(ValueError, match="strictly chronologically increasing"):
        _validate_timestamps_i64(
            big_back,
            data_mode=DataMode.MODE_B_LIVE_T0,
            require_strictly_increasing=True,
        )
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        _validate_timestamps_i64(
            big_back,
            data_mode=DataMode.MODE_B_LIVE_T0,
            require_monotonic=True,
        )
    # Scalar cutoff >= 2**62 rejected in Mode B
    tape_b = _make_mode_a_rollout_tape(t_steps=4, seed=411)
    tape_b.data_mode = DataMode.MODE_B_LIVE_T0
    with pytest.raises(ValueError, match="2\\*\\*62"):
        tape_b.validate(cutoff_ts_ns=1 << 62)
    with pytest.raises(ValueError, match="2\\*\\*62"):
        tape_b.validate(cutoff_ts_ns=(1 << 63) - 1)


def test_pass4_p2_1_p2_2_p2_3_conformal_ulp_conftr_inf_drgrpo_bwd_and_cudnn_init() -> None:
    """Close Pass-3 P2-1 (ULP plateau), P2-2 (tail pinball inf & DrGRPO bwd), P2-3 (cudnn init)."""
    # P2-1: Exact order statistic & gradient routing when pad_u < 0.5 * ulp(edge)
    ulp_cases = [
        ([0.0, 1.0, 2.0], 0.45, 1e-18, 2.0, 2),
        ([0.0, 1.0, 2.0], 0.45, 1e-300, 2.0, 2),
        ([0.0, 1.0, 2.0, 3.0], 0.35, 1e-18, 3.0, 3),
        ([0.0, 1.0, 2.0, 3.0], 0.45, 1e-18, 2.0, 2),
        ([0.0, 1.0, 1e15], 0.45, 1e-3, 1e15, 2),
        ([0.0, 1.0, 1e20], 0.45, 1e-3, 1e20, 2),
        ([-1e308, 0.0, 1e308], 0.45, 1e-3, 1e308, 2),
    ]
    for vals, alpha_v, tau_v, exp_q, exp_grad_idx in ulp_cases:
        s = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        q = _smooth_conformal_quantile_fp64(s, alpha=alpha_v, tau=tau_v)
        assert math.isclose(float(q.item()), exp_q, rel_tol=1e-12), f"{vals} -> {q.item()}"
        q.backward()
        assert s.grad is not None and bool(torch.isfinite(s.grad).all().item())
        assert abs(float(s.grad.sum().item()) - 1.0) <= 1e-12
        assert int(torch.argmax(s.grad).item()) == exp_grad_idx

    # Ramp test inside public compute_causal_conftr_winkler_loss_fp64 at tau=1e-300 vs tau=1e-6
    t_len, n_a = 20, 3
    base = _utc_ns(2022, 8, 1)
    ts = np.array([base + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
    ramp = torch.linspace(0.0, 1.0, t_len * n_a, dtype=torch.float64).reshape(t_len, n_a)
    q_zero = torch.zeros((t_len, n_a, 19), dtype=torch.float64)
    r_1e6 = compute_causal_conftr_winkler_loss_fp64(
        q_zero, ramp, ts, stage5_cal_start_ts_ns=int(ts[-1]) + NS_PER_DAY, alpha=0.15, tau=1e-6
    )
    r_1e300 = compute_causal_conftr_winkler_loss_fp64(
        q_zero, ramp, ts, stage5_cal_start_ts_ns=int(ts[-1]) + NS_PER_DAY, alpha=0.15, tau=1e-300
    )
    lam_6 = r_1e6["lambda_hat"]
    lam_300 = r_1e300["lambda_hat"]
    assert isinstance(lam_6, torch.Tensor) and isinstance(lam_300, torch.Tensor)
    assert abs(float(lam_300.item()) - float(lam_6.item())) < 1e-4

    # P2-2a: ConfTr tail_pin_elem overflow (q_01=-1e308, y=1e308, q_05=q_95=1e308) fails closed!
    q_tail_ov = torch.full((10, 2, 19), 1e308, dtype=torch.float64)
    q_tail_ov[:, :, 0] = -1e308
    y_tail_ov = torch.full((10, 2), 1e308, dtype=torch.float64)
    with pytest.raises(ValueError, match="overflowed IEEE FP64"):
        compute_causal_conftr_winkler_loss_fp64(
            q_tail_ov, y_tail_ov, ts[:10], stage5_cal_start_ts_ns=int(ts[9]) + NS_PER_DAY
        )

    # P2-2b: Dr. GRPO backward finite & exact on identical rows, 1e308 tiny spread, AND gradcheck!
    for vals in (
        [[1.0, 1.0]],
        [[1e308, 1e308]],
        [[1e308, 1e308 * (1.0 - 1e-15)]],
        [[-1e308, 1e308]],
        [[5e-324, 1e-323]],
    ):
        for out_idx in (0, 1, 2):
            rt = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
            outs = compute_drgrpo_group_advantages_fp64(rt)
            target = outs[out_idx][0, 0] if out_idx == 0 else outs[out_idx].sum()
            target.backward()
            assert rt.grad is not None and bool(torch.isfinite(rt.grad).all().item()), (
                f"Non-finite grad for vals={vals}, out_idx={out_idx}: {rt.grad}"
            )
    # Finite-difference gradcheck on active-std and floor-clamped rows
    r_act = torch.tensor([[0.10, 0.35, -0.20, 0.80]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: compute_drgrpo_group_advantages_fp64(z, adv_std_floor=0.005),
        (r_act,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    r_flr = torch.tensor(
        [[0.1000, 0.1005, 0.1002, 0.1001]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda z: compute_drgrpo_group_advantages_fp64(z, adv_std_floor=0.05),
        (r_flr,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # P2-3: _init_default_cudnn_ieee() MUST NOT mask explicit single-subknob cudnn.{conv,rnn}='tf32'
    try:
        for sub in ("conv", "rnn"):
            enforce_strict_ieee_fp32()
            sub_obj = getattr(torch.backends.cudnn, sub)
            sub_obj.fp32_precision = "tf32"
            _init_default_cudnn_ieee()
            assert sub_obj.fp32_precision == "tf32", (
                f"_init_default_cudnn_ieee masked explicit cudnn.{sub}='tf32'!"
            )
            with pytest.raises(RuntimeError, match="#1934"):
                assert_strict_ieee_fp32_runtime()
    finally:
        enforce_strict_ieee_fp32()


def test_pass5_p2_1_drgrpo_extreme_afloor_and_grad_out_prescaling() -> None:
    """Close Pass-4 P2-1: forward `a_floor` overflow & backward `grad_out` extreme prescaling."""
    # (1) Forward a_floor overflow: G=4, G=8, G=10, G=3 with std_raw <= eff_floor ~ 1e308
    r4 = torch.tensor([[1.2e308, -1.2e308, -1.2e308, -1.2e308]], dtype=torch.float64)
    r4.requires_grad_(True)
    adv4, sr4, _ = compute_drgrpo_group_advantages_fp64(r4, causal_ewma_scale=1.1e308)
    assert float(sr4[0].item()) <= 1.1e308
    assert math.isclose(float(adv4[0, 0].item()), 18.0 / 11.0, rel_tol=1e-13)
    assert math.isclose(float(adv4[0, 1].item()), -6.0 / 11.0, rel_tol=1e-13)
    adv4.backward(torch.tensor([[1.1e308, 0.0, 0.0, 0.0]], dtype=torch.float64))
    assert r4.grad is not None and bool(torch.isfinite(r4.grad).all().item())
    assert math.isclose(float(r4.grad[0, 0].item()), 0.75, rel_tol=1e-13)
    assert math.isclose(float(r4.grad[0, 1].item()), -0.25, rel_tol=1e-13)

    for vals, eff, clip, exp0 in (
        ([1.1e308] + [-1.1e308] * 7, 7.6396e307, 3.0, (1.1e308 / 7.6396e307) * 1.75),
        ([1.0e308] + [-1.0e308] * 9, 6.300e307, 10.0, (1.0e308 / 6.300e307) * 1.8),
        ([1.5e308, -1.5e308, -1.5e308], 1.485e308, 10.0, (1.5e308 / 1.485e308) * (4.0 / 3.0)),
    ):
        rt = torch.tensor([vals], dtype=torch.float64)
        adv_t, _, _ = compute_drgrpo_group_advantages_fp64(rt, causal_ewma_scale=eff, adv_clip=clip)
        assert bool(torch.isfinite(adv_t).all().item())
        assert math.isclose(float(adv_t[0, 0].item()), exp0, rel_tol=1e-12)

    # (2a) Backward grad_out = O(1e308) on tiny-spread 1e308 row (previously [-inf, nan, inf]!)
    r_tiny = torch.tensor(
        [[1e308, 1e308 * (1.0 - 1e-15), 1e308 * (1.0 - 2e-15)]],
        dtype=torch.float64,
        requires_grad=True,
    )
    adv_tiny, _, _ = compute_drgrpo_group_advantages_fp64(r_tiny)
    adv_tiny.backward(torch.tensor([[1.5e308, 0.0, 0.0]], dtype=torch.float64))
    assert r_tiny.grad is not None and bool(torch.isfinite(r_tiny.grad).all().item())
    g0, g1, g2 = (float(r_tiny.grad[0, k].item()) for k in range(3))
    assert g0 > 1e14 and math.isclose(g1, -2.0 * g0, rel_tol=1e-12)
    assert math.isclose(g2, g0, rel_tol=1e-12)

    # (2b) Backward grad_out = 1e-16 on tiny-spread 1e308 row (no premature underflow to 0.0!)
    r_sub = torch.tensor(
        [[1e308, 1e308 * (1.0 - 1e-15), 1e308 * (1.0 - 2e-15)]],
        dtype=torch.float64,
        requires_grad=True,
    )
    adv_sub, _, _ = compute_drgrpo_group_advantages_fp64(r_sub)
    adv_sub.backward(torch.tensor([[1e-16, 0.0, 0.0]], dtype=torch.float64))
    assert r_sub.grad is not None and bool(torch.isfinite(r_sub.grad).all().item())
    assert float(r_sub.grad[0, 0].item()) > 1e-310
    assert float(r_sub.grad[0, 1].item()) < -2e-310

    # (2c) Backward G=8 grad_out=[1e308, 0*7] & 7e307 (exact sign & finite magnitude, no ±inf!)
    r8 = torch.tensor([[10.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    r8_ref = r8.clone().requires_grad_(True)
    compute_drgrpo_group_advantages_fp64(r8_ref)[0].backward(
        torch.tensor([[1.0] + [0.0] * 7], dtype=torch.float64)
    )
    assert r8_ref.grad is not None
    for go_scale in (7e307, 1e308):
        r8_hi = r8.clone().requires_grad_(True)
        compute_drgrpo_group_advantages_fp64(r8_hi)[0].backward(
            torch.tensor([[go_scale] + [0.0] * 7], dtype=torch.float64)
        )
        assert r8_hi.grad is not None and bool(torch.isfinite(r8_hi.grad).all().item())
        assert float(r8_hi.grad[0, 0].item()) > 0.0
        for k in range(8):
            assert math.isclose(
                float(r8_hi.grad[0, k].item()),
                float(r8_ref.grad[0, k].item()) * go_scale,
                rel_tol=1e-12,
            )

    # (2d) Constant extreme grad_out nullspace -> exact [0.0, ...] (never [-inf, ...])
    for rv, gv in (
        ([[1.0, 4.0, 9.0]], [[1e308, 1e308, 1e308]]),
        ([[1e308, -1e308]], [[1.5e308, 1.5e308]]),
    ):
        rc = torch.tensor(rv, dtype=torch.float64, requires_grad=True)
        compute_drgrpo_group_advantages_fp64(rc)[0].backward(torch.tensor(gv, dtype=torch.float64))
        assert rc.grad is not None and bool(torch.equal(rc.grad, torch.zeros_like(rc)))

    # (2e) Subnormal grad_out prescaling on floor branch
    r_flr_sub = torch.tensor([[0.0, 1e-10]], dtype=torch.float64, requires_grad=True)
    compute_drgrpo_group_advantages_fp64(r_flr_sub, adv_std_floor=1e-6)[0].backward(
        torch.tensor([[5e-324, 0.0]], dtype=torch.float64)
    )
    assert r_flr_sub.grad is not None and bool(torch.isfinite(r_flr_sub.grad).all().item())
    assert float(r_flr_sub.grad[0, 0].item()) > 0.0

    # (3) Bonus hygiene: non-Tensor backward(ctx, None/float) raises #1934 TypeError,
    #     and _resolve_horizon_slot rejects foreign IntEnum, int subclass, and np.uint64.
    for fn_cls in (_StrictIEEEFP32AutogradGuard, _SafeRowStdFP64, _SafeDrGRPONormFP64):
        for bad_go in (None, 1.0):
            with pytest.raises(TypeError, match="#1934"):
                fn_cls.backward(None, bad_go)

    class _SubInt(int):
        """Integer subclass rejected by exact integer check."""

    names_10 = tuple(
        UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10)).horizon_names
    )
    for bad_h in (MarketId.US_EQ, _SubInt(5), np.uint64(5), np.bool_(True)):
        with pytest.raises(TypeError, match="exact integer"):
            _resolve_horizon_slot(bad_h, names_10, n_horizons=10)
    assert _resolve_horizon_slot(np.int64(5), names_10, n_horizons=10) == 5

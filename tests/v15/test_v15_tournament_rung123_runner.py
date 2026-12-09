"""Comprehensive E2E, Fail-Closed & Hypothesis (derandomize=True) Tests for Rung 1-2-3 Runner.

Exercises real frozen Tier B modules (`B1` Unified2DatasetTape + PurgedGBDTResidualTeacher +
TabularNeuralResidualModel, `B7` V15Canonical45MetricsEngine + V15EffectiveInfoAutoSizer +
V15FiveStageCurriculumOrchestrator, `B9` HighDensitySourceBundle, and Tier A statistical
certification) with zero stubs or mocks.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from torch import nn

from mars_titan.evaluation.granular_evaluator import QUANTILE_LEVELS_9
from mars_titan.ops.blackwell_fp32_profile import HARDWARE_SPECS, BlackwellProfile
from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    ERA_ABSENT,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    PurgedGBDTResidualTeacher,
    PurgedGBDTTeacherConfig,
)
from mars_titan.v15.tier_b.high_density_public_sources import HighDensitySourceBundle
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    FM8_INSTRUMENT_STRIDE,
)
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    CANONICAL_45_METRIC_NAMES,
    EffectiveInfoInputs,
    FamilyAutoSizePlan,
    Stage5CalibrationCellReceipt,
    Stage5GateReceipt,
    V15EffectiveInfoAutoSizer,
    V15FiveStageCurriculumOrchestrator,
    get_hardware_profile,
)
from mars_titan.v15.tier_b.tournament_rung123_runner import (
    CANONICAL_K_TRIALS,
    CANONICAL_NINE_ROBUSTNESS_PROTOCOLS,
    CANONICAL_RUNG1_CHECK_IDS,
    RTX_PRO_6000_MAX_PARALLEL_SLOTS,
    RTX_PRO_6000_MAX_SMS_PER_SLOT,
    RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB,
    RTX_PRO_6000_TARGET_SLOT_VRAM_GIB,
    RTX_PRO_6000_TOTAL_SMS,
    RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB,
    ArmKillAction,
    ArmTournamentInput,
    CanonicalTournamentRegistry,
    DualDatasetZeroCopyContainer,
    HardwareSchedulerViolationError,
    ModeBOneShotRevealGate,
    ModeBRevealSealError,
    ModeBRevealToken,
    PrecisionPolicyViolationError,
    RivalDistinctionSpec,
    Rung1ScientificSelectionBlockedError,
    Rung2StatisticalConfig,
    Rung3ExecutionSchedule,
    Rung3SlotAssignment,
    Rung3WaveSpec,
    ThreeRungCampaignOrchestrator,
    TrialLedger,
    TrialLedgerViolationError,
    UserApprovalGate,
    UserApprovalGateError,
    UserApprovalReceipt,
    UserApprovalToken,
    ZeroCopySessionStore,
    _run_exact_mcs,
    _validate_module_dtype_and_array,
    assert_canonical_family_or_b1_control,
    assert_pure_ieee_fp32_policy,
    assert_tensor_or_array_fp32_or_fp64,
    compute_cscv_pbo_fp64,
    enforce_pure_ieee_fp32_runtime,
    enforce_w_out_zero_lock,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    Unified2DatasetTape,
    UnifiedDatasetId,
    canonical_session_landmark_ts_ns,
)

_EPOCH_DATE = dt.date(1970, 1, 1)
_US_FM8 = int(MarketId.US_EQ) * FM8_INSTRUMENT_STRIDE + int(InstrumentType.SINGLE_STOCK_US)
_CN_FM8 = int(MarketId.CN_A) * FM8_INSTRUMENT_STRIDE + int(InstrumentType.SINGLE_STOCK_CN)
_CRYPTO_FM8 = int(MarketId.CRYPTO_24X7) * FM8_INSTRUMENT_STRIDE + int(InstrumentType.CRYPTO_PERP)


def _iso_day(iso: str) -> int:
    return (dt.date.fromisoformat(iso) - _EPOCH_DATE).days


def _iso_ts_ns(iso: str) -> int:
    return _iso_day(iso) * NS_PER_DAY


def _us_open_session_close_ts(start_iso: str, n_sessions: int) -> np.ndarray:
    """Return ``n_sessions`` verified NYSE exchange-calendar close UTC ns timestamps."""
    out: list[int] = []
    cur = dt.date.fromisoformat(start_iso)
    while len(out) < n_sessions:
        try:
            out.append(canonical_session_landmark_ts_ns(MarketId.US_EQ, cur, event="close"))
        except ValueError:
            pass
        cur += dt.timedelta(days=1)
    return np.asarray(out, dtype=np.int64)


def _build_mode_a_store(
    *,
    dataset_id: UnifiedDatasetId = UnifiedDatasetId.DATASET_2000_UNIFIED,
    n_sessions: int = 32,
    n_assets: int = 6,
    n_features: int = 8,
    start_iso: str = "2022-01-03",
    include_multi_market: bool = True,
    include_era_absent: bool = True,
    max_host_ram_bytes: int = 32 * (1024**3),
    seed: int = 42,
) -> ZeroCopySessionStore:
    rng = np.random.default_rng(seed)
    store = ZeroCopySessionStore(
        dataset_id,
        data_mode=DataMode.MODE_A_PRE2024,
        max_host_ram_bytes=max_host_ram_bytes,
    )
    t0 = _iso_ts_ns(start_iso)
    n_rows = n_sessions * n_assets
    feats = rng.normal(0.0, 1.0, size=(n_rows, n_features)).astype(np.float32)
    f_pres = np.ones((n_rows, n_features), dtype=np.int8)
    if include_era_absent and n_features >= 2:
        f_pres[:n_assets, -1] = np.int8(ERA_ABSENT)
        feats[:n_assets, -1] = 0.0

    sess = np.repeat(np.arange(n_sessions, dtype=np.int64), n_assets)
    dec = np.repeat(t0 + np.arange(n_sessions, dtype=np.int64) * NS_PER_DAY, n_assets)
    uid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sessions)
    mkt = np.full(n_rows, int(MarketId.US_EQ), dtype=np.int64)
    inst = np.full(n_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    if include_multi_market and n_assets >= 6:
        # Assets 4-5 CN_A SINGLE_STOCK_CN, Asset 6 CRYPTO_24X7 CRYPTO_PERP
        asset_pos = np.tile(np.arange(n_assets), n_sessions)
        cn_mask = (asset_pos == 3) | (asset_pos == 4)
        cr_mask = asset_pos == 5
        mkt[cn_mask] = int(MarketId.CN_A)
        inst[cn_mask] = int(InstrumentType.SINGLE_STOCK_CN)
        mkt[cr_mask] = int(MarketId.CRYPTO_24X7)
        inst[cr_mask] = int(InstrumentType.CRYPTO_PERP)

    store.append_session_arrays(
        features=feats,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        session_id=sess,
        decision_ts_ns=dec,
        feature_presence_i8=f_pres,
        targets=rng.normal(0.0, 0.01, size=n_rows).astype(np.float32),
    )
    return store


def _build_panel_arrays(
    *,
    n_sessions: int,
    n_assets: int = 8,
    signal_strength: float = 0.28,
    start_iso: str = "2020-01-02",
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_rows = n_sessions * n_assets
    bounds = [(s * n_assets, (s + 1) * n_assets) for s in range(n_sessions)]
    aid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sessions)
    d0 = _iso_day(start_iso)
    # Keep strictly < _SEAL_EPOCH_DAY (19723 = 2024-01-01)
    if d0 + n_sessions >= 19723:
        d0 = 19723 - n_sessions - 10
    day = np.repeat(np.arange(d0, d0 + n_sessions, dtype=np.int64), n_assets)

    latent = rng.normal(0.0, 0.014, size=n_rows)
    noise = rng.normal(0.0, 0.014, size=n_rows)
    pred_eps_sd = 0.001
    pred = signal_strength * latent + pred_eps_sd * rng.normal(size=n_rows)
    y = latent + math.sqrt(max(1.0 - signal_strength**2, 0.05)) * noise

    # Exact calibrated conditional residual SD & exact norm.ppf(QUANTILE_LEVELS_9) quantiles!
    res_sd = math.sqrt(
        ((1.0 - signal_strength) ** 2 + max(1.0 - signal_strength**2, 0.05)) * (0.014**2)
        + pred_eps_sd**2
    )
    levels = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    z_q = stats.norm.ppf(levels)
    q = pred[:, None] + res_sd * z_q[None, :]
    vol = np.full(n_rows, 0.018, dtype=np.float64)
    adv = np.full(n_rows, 1.2e7, dtype=np.float64)
    exp = rng.normal(0.0, 1.0, size=(n_rows, 1))

    return {
        "pred": pred,
        "y": y,
        "bounds": bounds,
        "aid": aid,
        "day": day,
        "vol": vol,
        "adv": adv,
        "exp": exp,
        "q": q,
        "quantile_levels": levels,
    }


def _build_full_44_arm_inputs(
    registry: CanonicalTournamentRegistry,
    *,
    n_sessions: int = 1008,
    n_assets: int = 8,
    neural_f5_beats_zero_trunk: bool = True,
    seed: int = 42,
) -> list[ArmTournamentInput]:
    """Build deterministic realistic 44-arm Rung-2 inputs on T>=1000 Mode A sessions."""
    base_panel = _build_panel_arrays(
        n_sessions=n_sessions,
        n_assets=n_assets,
        signal_strength=0.28,
        start_iso="2019-01-02",
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1000)
    common_mkt = rng.normal(0.0, 0.008, size=n_sessions)

    # Strong distinct winners per family; RL arms deliberately fail gates so RL kills cleanly
    strong_winners: dict[str, tuple[float, float]] = {
        "F1_ARM_B": (0.00290, 0.0062),  # beats F1_ARM_A & B1 floor cleanly under K=44 DSR/RW
        "F2_ARM_A": (0.00288, 0.0064),
        "F3_ARM_A": (0.00295, 0.0061),
        "F4_ARM_A": (0.00285, 0.0065),
        "F5_ARM_B": (0.00300, 0.0060) if neural_f5_beats_zero_trunk else (0.0005, 0.0095),
        "F5_ARM_C": (0.00140, 0.0072) if neural_f5_beats_zero_trunk else (0.00290, 0.0063),
    }

    arm_inputs: list[ArmTournamentInput] = []
    for idx, spec in enumerate(registry.arms):
        aid = spec.arm_id
        arm_rng = np.random.default_rng(seed + 5000 + idx * 17)
        if aid == "B1_ARM_A":
            mu2, crps_mean = 0.00055, 0.0088
            sig = 0.0090
            to_val, dd_val, sf_val = 0.12, 0.09, 2.0
            p_scale = 0.85
        elif aid == "B1_ARM_B":
            mu2, crps_mean = 0.00070, 0.0085
            sig = 0.0090
            to_val, dd_val, sf_val = 0.13, 0.085, 2.1
            p_scale = 0.90
        elif aid in strong_winners:
            mu2, crps_mean = strong_winners[aid]
            sig = 0.0085
            to_val, dd_val, sf_val = 0.14, 0.065, 1.9
            p_scale = 1.05
        elif spec.is_stage4_rl_arm:
            # Stage-4 RL fails turnover & seed gates -> auto-killed back to STAGE_3_FROZEN_DFL
            mu2, crps_mean = 0.0009, 0.0086
            sig = 0.0095
            to_val, dd_val, sf_val = 0.35, 0.14, 4.5
            p_scale = 0.70
        elif aid == "F5_ARM_A" and not neural_f5_beats_zero_trunk:
            mu2, crps_mean = 0.0004, 0.0096
            sig = 0.0098
            to_val, dd_val, sf_val = 0.22, 0.12, 3.0
            p_scale = 0.65
        else:
            # Weaker rival arm that should lose to family winner / B1 floor
            mu2 = 0.0002 + 0.00001 * (idx % 7)
            crps_mean = 0.0092 + 0.00005 * (idx % 5)
            sig = 0.0095
            to_val, dd_val, sf_val = 0.19, 0.11, 2.5
            p_scale = 0.75

        r1_seeds: dict[int, np.ndarray] = {}
        r2_seeds: dict[int, np.ndarray] = {}
        idio_base = arm_rng.normal(0.0, sig, size=n_sessions)
        for s_val in (42, 43, 44):
            s_rng = np.random.default_rng(seed + 10_000 + idx * 31 + s_val)
            jitter = s_rng.normal(0.0, 0.0004, size=n_sessions)
            r2 = mu2 + 0.22 * common_mkt + idio_base + jitter
            r1 = r2 + 0.00025
            r1_seeds[s_val] = r1.astype(np.float64)
            r2_seeds[s_val] = r2.astype(np.float64)

        crps_sess = np.full(n_sessions, crps_mean, dtype=np.float64) + arm_rng.normal(
            0.0, 0.0001, size=n_sessions
        )
        pred_arm = base_panel["pred"] * p_scale + arm_rng.normal(
            0.0, 0.0005, size=base_panel["pred"].shape
        )
        arm_inputs.append(
            ArmTournamentInput(
                arm_id=aid,
                market=MarketId.US_EQ,
                pred=pred_arm,
                y=base_panel["y"],
                bounds=base_panel["bounds"],
                aid=base_panel["aid"],
                day=base_panel["day"],
                vol=base_panel["vol"],
                adv=base_panel["adv"],
                exp=base_panel["exp"],
                q=base_panel["q"],
                quantile_levels=base_panel["quantile_levels"],
                net_returns_1x_by_seed=r1_seeds,
                net_returns_2x_by_seed=r2_seeds,
                crps_by_session=crps_sess,
                turnover_mean=to_val,
                max_drawdown=dd_val,
                sim_shortfall_bps=sf_val,
                fm8_partitions=(_US_FM8,),
                origin_cutoff_ts_ns=_iso_ts_ns("2018-12-31"),
                min_eval_decision_ts_ns=_iso_ts_ns("2019-01-02"),
                max_eval_decision_ts_ns=_iso_ts_ns("2023-12-29"),
            )
        )
    return arm_inputs


def _make_certified_stage5_receipt(
    *, n_cal_sessions: int = 600, winner_family_id: str = "F3"
) -> Any:
    """Create a real certified B7 Stage5GateReceipt via V15FiveStageCurriculumOrchestrator."""
    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    rng = np.random.default_rng(7)
    n_rows = 40
    t_end = _iso_ts_ns("2020-01-02") + np.arange(n_rows, dtype=np.int64) * NS_PER_DAY
    l_av = t_end + NS_PER_DAY
    x_mat = rng.normal(0.0, 1.0, size=(n_rows, 6))
    s1 = orch.run_stage1_prefix_jepa(
        origin_id="orig_2021",
        origin_cutoff_ts_ns=_iso_ts_ns("2021-01-04"),
        scaler_fit_end_ts_ns=_iso_ts_ns("2020-12-31"),
        selection_ts_ns=_iso_ts_ns("2020-12-31"),
        target_end_ts_ns=t_end,
        label_avail_ts_ns=l_av,
        prefix_feature_matrix=x_mat,
        fm8_partition_ids=np.full(n_rows, _US_FM8, dtype=np.int64),
    )
    forecasts_by_shard: dict[tuple[str, int], np.ndarray] = {}
    for fid in CANONICAL_FIVE_FAMILIES:
        arr = np.zeros((4, 12, 20), dtype=np.float64)
        for h in range(12):
            arr[:, h, :19] = np.linspace(-0.05, 0.05, 19)
            arr[:, h, 19] = 0.01  # valid p_ruin in [0, 1]
        forecasts_by_shard[(fid, _US_FM8)] = arr
    s2 = orch.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=(s1.origin_id,),
        families=CANONICAL_FIVE_FAMILIES,
        fm8_codes=(_US_FM8,),
        forecasts_by_shard=forecasts_by_shard,
        oof_valid_mask_by_fm8={_US_FM8: np.ones(4, dtype=np.bool_)},
        origin_ts_ns=s1.origin_cutoff_ts_ns,
        maturity_ts_ns=_iso_ts_ns("2021-01-10"),
    )
    dfl_w = {"gamma_risk": 1.0, "gamma_cvar": 0.5, "tau_deadband": 0.002}
    s3 = orch.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=100,
        dec1_last_exit_session=200,
        dec2_start_session=206,
        dec2_last_exit_session=300,
        dec1_fitted_dfl_weights=dfl_w,
        dec2_emitted_dfl_weights=dfl_w,
        dec2_forward_actions=np.zeros((20, 4), dtype=np.float64),
    )
    cal_start = 306
    cal_end = cal_start + n_cal_sessions - 1
    ev_start = cal_end + 7
    return orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id=winner_family_id,
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=300,
        cal_start_session=cal_start,
        cal_last_exit_session=cal_end,
        ev_start_session=ev_start,
        calibration_requests=[
            {
                "market": MarketId.US_EQ,
                "fm8_code": _US_FM8,
                "horizon_code": "H_O2O",
                "n_cal_sessions": n_cal_sessions,
                "n_active_bets": max(1, n_cal_sessions - 20),
                "empirical_risk": 0.01,
                "empirical_block_std": 0.02,
            },
            {
                "market": MarketId.US_EQ,
                "fm8_code": _US_FM8,
                "horizon_code": "H_1Y",
                "n_cal_sessions": n_cal_sessions,
                "n_active_bets": 100,
                "empirical_risk": 0.0,
            },
        ],
        open_d_ev=True,
        unseal_mode_b=False,
    )


# ---------------------------------------------------------------------------
# 1. Registry (K=44), 5-Family Closure, Trial Ledger & Anti-K-Shrinkage Tests
# ---------------------------------------------------------------------------


def test_canonical_registry_k44_brackets_families_and_immutable_digest() -> None:
    reg = CanonicalTournamentRegistry.build_canonical()
    reg2 = CanonicalTournamentRegistry.build_canonical()
    assert reg.k_trials == CANONICAL_K_TRIALS == 44
    assert len(reg.arms) == 44
    assert reg.registry_digest == reg2.registry_digest
    assert len(reg.registry_digest) == 64

    # Exact bracket counts: 2 + 14 + 10 + 4 + 4 + 10 = 44
    assert reg.bracket_counts() == {0: 2, 1: 14, 2: 10, 3: 4, 4: 4, 5: 10}

    # Exact Bracket 1 per-family counts (F4 strictly 2, zero filler; F5 includes Zero-Trunk)
    b1_fams = {fid: len(reg.arms_for_family(fid, bracket_id=1)) for fid in CANONICAL_FIVE_FAMILIES}
    assert b1_fams == {"F1": 3, "F2": 3, "F3": 3, "F4": 2, "F5": 3}
    assert reg.get("F5_ARM_C").is_zero_neural_trunk is True
    assert reg.get("F5_ARM_C").nominal_params_d256 == 0
    assert reg.get("B1_ARM_A").is_zero_neural_trunk is True

    # All rival philosophies across learning stages present
    assert {a.pretrain_arm for a in reg.arms} == {"PT-Arm A", "PT-Arm B", "PT-Arm C"}
    assert {a.sft_arm for a in reg.arms} == {"SFT-Arm A", "SFT-Arm B", "SFT-Arm C"}
    assert {a.rl_arm for a in reg.arms} == {"RL-Arm A", "RL-Arm B", "RL-Arm C"}
    assert {a.opt_arm for a in reg.arms} == {"OPT-Arm A", "OPT-Arm B", "OPT-Arm C"}

    # Every arm enforces pure IEEE FP32 (#1934)
    for arm in reg.arms:
        assert arm.precision_policy == "strict_ieee_fp32"
        assert arm.allow_tf32 is False


def test_sixth_family_f6_and_illegal_stage4_rl_scope_fail_closed() -> None:
    with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
        assert_canonical_family_or_b1_control("F6", allow_b1=True)
    with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
        assert_canonical_family_or_b1_control("B1", allow_b1=False)
    with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ID"):
        RivalDistinctionSpec(
            arm_id="F6_ILLEGAL",
            bracket_id=1,
            bracket_name="FAMILY_ARCHITECTURE",
            axis_label="F6-Arm A",
            family_id="F6",
            control_reference_arm_id="B1_ARM_B",
            repo_class_anchor="illegal.F6",
            philosophy_summary="Forbidden 6th family",
            pretrain_arm="PT-Arm B",
            sft_arm="SFT-Arm A",
            rl_arm="RL-Arm A",
            opt_arm="OPT-Arm B",
            nominal_params_d256=100_000,
            preserve_phase_norm=False,
            agc_mode="standard",
            is_zero_neural_trunk=False,
            is_stage4_rl_arm=False,
            kill_criterion="Must be rejected",
        )
    with pytest.raises(ValueError, match="STAGE4_RL_SCOPE_VIOLATION"):
        RivalDistinctionSpec(
            arm_id="RL_ILLEGAL_F3",
            bracket_id=4,
            bracket_name="POSTTRAINING_RL",
            axis_label="RL-Arm B",
            family_id="F3",
            control_reference_arm_id="F3_ARM_A",
            repo_class_anchor="illegal.RL",
            philosophy_summary="Stage-4 RL illegally placed on F3",
            pretrain_arm="PT-Arm B",
            sft_arm="SFT-Arm A",
            rl_arm="RL-Arm B",
            opt_arm="OPT-Arm B",
            nominal_params_d256=100_000,
            preserve_phase_norm=False,
            agc_mode="standard",
            is_zero_neural_trunk=False,
            is_stage4_rl_arm=True,
            kill_criterion="Must be rejected",
        )


def test_trial_ledger_forbids_unlogged_arms_deletion_and_k_shrinkage() -> None:
    reg = CanonicalTournamentRegistry.build_canonical()
    ledger = TrialLedger(reg)
    r = np.linspace(-0.01, 0.01, 20, dtype=np.float64)

    # Unregistered arm rejected
    with pytest.raises(TrialLedgerViolationError, match="UNREGISTERED_ARM_FORBIDDEN"):
        ledger.record_trial(
            arm_id="SECRET_CHERRY_PICK", seeds=(42,), net_returns_1x=r, net_returns_2x=r
        )

    ledger.record_trial(arm_id="B1_ARM_A", seeds=(42, 43, 44), net_returns_1x=r, net_returns_2x=r)

    # Duplicate rejected
    with pytest.raises(TrialLedgerViolationError, match="DUPLICATE_TRIAL_ENTRY_FORBIDDEN"):
        ledger.record_trial(arm_id="B1_ARM_A", seeds=(42,), net_returns_1x=r, net_returns_2x=r)

    # Post-hoc K shrinkage rejected
    with pytest.raises(TrialLedgerViolationError, match="POST_HOC_K_SHRINKAGE_FORBIDDEN"):
        ledger.assert_honest_k_denominator(43)
    assert ledger.assert_honest_k_denominator(44) == 44

    # Deleting loser rejected
    with pytest.raises(TrialLedgerViolationError, match="TRIAL_DELETION_FORBIDDEN"):
        ledger.remove_trial("B1_ARM_A")

    # Marking killed retains K=44 denominator
    ledger.mark_killed("B1_ARM_A", ("TEST_KILL",))
    assert ledger.effective_k_denominator == 44
    assert ledger.entries()[0].status == "KILLED"


# ---------------------------------------------------------------------------
# 2. Pure IEEE FP32 / Upward FP64 (#1934) Fail-Closed Enforcement Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_policy",
    ["bf16", "bfloat16", "fp16", "float16", "half", "fp8", "tf32", "amp", "autocast", "mixed"],
)
def test_reduced_precision_policies_fail_closed(bad_policy: str) -> None:
    with pytest.raises(PrecisionPolicyViolationError, match="PRECISION_POLICY_VIOLATION"):
        assert_pure_ieee_fp32_policy(bad_policy, check_torch_runtime=False)


def test_active_autocast_and_sub_fp32_tensors_fail_closed() -> None:
    enforce_pure_ieee_fp32_runtime()
    with pytest.raises(PrecisionPolicyViolationError, match="allow_tf32"):
        assert_pure_ieee_fp32_policy("strict_ieee_fp32", allow_tf32=True, check_torch_runtime=False)
    with pytest.raises(PrecisionPolicyViolationError, match="autocast_enabled"):
        assert_pure_ieee_fp32_policy(
            "strict_ieee_fp32", autocast_enabled=True, check_torch_runtime=False
        )

    # Sub-FP32 tensors & arrays rejected
    with pytest.raises(PrecisionPolicyViolationError):
        assert_tensor_or_array_fp32_or_fp64(torch.zeros(4, dtype=torch.bfloat16), "t_bf16")
    with pytest.raises(PrecisionPolicyViolationError):
        assert_tensor_or_array_fp32_or_fp64(torch.zeros(4, dtype=torch.float16), "t_fp16")
    with pytest.raises(PrecisionPolicyViolationError):
        assert_tensor_or_array_fp32_or_fp64(np.zeros(4, dtype=np.float16), "arr_fp16")

    # Active torch.amp.autocast context fails closed everywhere
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionPolicyViolationError, match="autocast"):
            assert_pure_ieee_fp32_policy("strict_ieee_fp32", check_torch_runtime=True)
        with pytest.raises(PrecisionPolicyViolationError, match="autocast"):
            ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
        with pytest.raises(PrecisionPolicyViolationError, match="autocast"):
            ThreeRungCampaignOrchestrator()


# ---------------------------------------------------------------------------
# 3. ZeroCopySessionStore + Real B1 Unified2DatasetTape + B9 Integration Tests
# ---------------------------------------------------------------------------


def test_zero_copy_store_live_b1_tape_b9_and_fail_closed_invariants() -> None:
    # Build tiny valid Mode A B9 HighDensitySourceBundle (FRED bridge + Fed net liq)
    t_b9_obs = _iso_ts_ns("2021-12-20")
    t_b9_av = _iso_ts_ns("2021-12-22")
    fred_df = pd.DataFrame(
        {
            "obs_ts_ns": np.array([t_b9_obs], dtype=np.int64),
            "avail_ts_ns": np.array([t_b9_av], dtype=np.int64),
            "fred_dxy_logret_1d": np.array([0.002], dtype=np.float64),
        }
    )
    b9_bundle = HighDensitySourceBundle(
        data_mode=DataMode.MODE_A_PRE2024,
        fred_bridge=fred_df,
    )

    # Real frozen B1 Unified2DatasetTape with B9 enrichment enabled
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map="daily_only",
        high_density_bundle=b9_bundle,
    )
    n_sess, n_assets, n_feat = 12, 4, 6
    n_rows = n_sess * n_assets
    rng = np.random.default_rng(123)
    feats = rng.normal(0.0, 1.0, size=(n_rows, n_feat))
    uid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sess)
    mkt = np.tile(
        np.array(
            [
                int(MarketId.US_EQ),
                int(MarketId.US_EQ),
                int(MarketId.CN_A),
                int(MarketId.CRYPTO_24X7),
            ],
            dtype=np.int64,
        ),
        n_sess,
    )
    inst = np.tile(
        np.array(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.CRYPTO_PERP),
            ],
            dtype=np.int64,
        ),
        n_sess,
    )
    sess = np.repeat(np.arange(n_sess, dtype=np.int64), n_assets)
    dec = np.repeat(
        _iso_ts_ns("2022-01-03") + np.arange(n_sess, dtype=np.int64) * NS_PER_DAY, n_assets
    )
    batch = tape.ingest_batch(
        features=feats,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
    )
    assert batch.high_density_features_fp32 is not None

    store_ds2 = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        max_host_ram_bytes=64 * 1024 * 1024,
    )
    nbytes = store_ds2.append_unified_batch(batch)
    assert nbytes > 0
    assert store_ds2.total_rows == n_rows
    assert store_ds2.b9_feature_dim == batch.high_density_features_fp32.shape[1]
    assert set(store_ds2.fm8_partitions_present()) == {_US_FM8, _CN_FM8, _CRYPTO_FM8}

    # Double-buffered chunk iteration: pure torch.float32, alternating slot 0/1
    chunks = list(store_ds2.iter_double_buffered_chunks(chunk_sessions=4, pin_memory=True))
    assert len(chunks) == 3
    assert [c.staging_slot_id for c in chunks] == [0, 1, 0]
    for ch in chunks:
        assert ch.features_fp32.dtype == torch.float32
        assert ch.context_fp32.dtype == torch.float32
        assert ch.law_fp32.dtype == torch.float32
        assert ch.b9_features_fp32 is not None and ch.b9_features_fp32.dtype == torch.float32
        assert ch.double_buffer_ring_bytes > 0

    # Cross-dataset mixing fails closed
    store_ds1 = ZeroCopySessionStore(UnifiedDatasetId.DATASET_1926_UNIFIED)
    with pytest.raises(ValueError, match="CROSS_DATASET_MIXING_FORBIDDEN"):
        store_ds1.append_unified_batch(batch)

    # DualDatasetZeroCopyContainer enforces strict DS1 vs DS2 separation
    _build_ds1 = _build_mode_a_store(dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED)
    container = DualDatasetZeroCopyContainer(ds1_store=_build_ds1, ds2_store=store_ds2)
    assert container.combined_resident_bytes == _build_ds1.resident_bytes + store_ds2.resident_bytes

    # Hard RAM cap fails closed
    tiny_store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, max_host_ram_bytes=1024
    )
    with pytest.raises(MemoryError, match="ZERO_COPY_STORE_RAM_CAP_EXCEEDED"):
        tiny_store.append_unified_batch(batch)

    # Mode B timestamp rejected fail-closed
    bad_dec = dec.copy()
    bad_dec[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError):
        store_ds2.append_session_arrays(
            features=feats.astype(np.float32),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            session_id=sess,
            decision_ts_ns=bad_dec,
        )

    # MODE_B store without ModeBRevealToken fails closed
    with pytest.raises(ModeBRevealSealError):
        ZeroCopySessionStore(
            UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_B_LIVE_T0
        )

    # Nonzero ERA_ABSENT (-1) fails closed
    f_bad_era = np.ones((4, 4), dtype=np.float32)
    p_bad_era = np.full((4, 4), np.int8(ERA_ABSENT), dtype=np.int8)
    with pytest.raises(ValueError, match="ERA_ABSENT_NONZERO_VIOLATION"):
        ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED).append_session_arrays(
            features=f_bad_era,
            asset_uid=np.arange(1, 5, dtype=np.int64),
            market_id=np.full(4, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(4, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.zeros(4, dtype=np.int64),
            decision_ts_ns=np.full(4, _iso_ts_ns("2022-01-03"), dtype=np.int64),
            feature_presence_i8=p_bad_era,
        )

    # Sub-FP32 float16 input fails closed
    with pytest.raises(PrecisionPolicyViolationError):
        ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED).append_session_arrays(
            features=np.zeros((4, 4), dtype=np.float16),
            asset_uid=np.arange(1, 5, dtype=np.int64),
            market_id=np.full(4, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(4, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.zeros(4, dtype=np.int64),
            decision_ts_ns=np.full(4, _iso_ts_ns("2022-01-03"), dtype=np.int64),
        )

    # Exact per-slot VRAM budget proof (even heaviest 173.6M D*=1280 model <= 32 GiB / 42 GiB!)
    bud = store_ds2.estimate_slot_memory_budget(
        family_id="F5",
        width=1280,
        depth=5,
        param_count=173_600_000,
        chunk_sessions=32,
        max_assets_per_session=5300,
        feature_dim=256,
        gradient_checkpointing=True,
        hardware_target="rtx_pro_6000_sm120",
    )
    # Honest pure-FP32 activation VRAM reconciles directly with spec §3.3 (~15.98 GiB, NOT ~6 GiB!)
    assert 13.0 <= bud.slot_peak_vram_gib <= 20.0
    assert bud.slot_peak_vram_gib <= RTX_PRO_6000_TARGET_SLOT_VRAM_GIB
    assert bud.slot_peak_vram_gib <= RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB
    assert bud.dual_slot_total_vram_gib <= RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB
    assert bud.within_target_32gib is True
    assert bud.within_hard_cap_42gib is True
    assert bud.within_dual_84gib is True


# ---------------------------------------------------------------------------
# 4. End-to-End Live Integration Test: Rung 1 -> Rung 2 -> Blocked/Approved R3 -> Mode B
# ---------------------------------------------------------------------------


def test_end_to_end_rung1_rung2_hardstop_rung3_and_single_shot_mode_b() -> None:
    # Step 0: Real B1 PurgedGBDTResidualTeacher OOF run on Mode A panel
    n_r1_sess, n_assets = 252, 6
    n_r1_rows = n_r1_sess * n_assets
    rng_g = np.random.default_rng(77)
    x_gbdt = rng_g.normal(0.0, 1.0, size=(n_r1_rows, 6))
    y_gbdt = 0.008 * x_gbdt[:, 0] - 0.004 * x_gbdt[:, 1] + rng_g.normal(0.0, 0.012, size=n_r1_rows)
    sess_g = np.repeat(np.arange(n_r1_sess, dtype=np.int64), n_assets)
    us_close_ts = _us_open_session_close_ts("2022-01-03", n_r1_sess)
    dec_g = np.repeat(us_close_ts, n_assets)
    mkt_g = np.full(n_r1_rows, int(MarketId.US_EQ), dtype=np.int64)
    inst_g = np.full(n_r1_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    pres_g = np.ones((n_r1_rows, 6), dtype=np.int8)

    teacher = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",  # fast deterministic FP64 teacher for CI E2E
            max_horizon_sessions=1,
            purge_gap_sessions=5,
            embargo_sessions=5,
            val_block_sessions=40,
            min_train_sessions=60,
            require_cert_clocks=True,
            seed=42,
        )
    )
    oof_res = teacher.fit_predict_oof(
        x_gbdt,
        y_gbdt,
        session_ids=sess_g,
        market_ids=mkt_g,
        instrument_types=inst_g,
        decision_ts_ns=dec_g,
        public_avail_ts_ns=dec_g,
        matured_at_ts_ns=dec_g + 1,
        presence_i8=pres_g,
    )
    assert int(np.sum(oof_res.oof_valid_mask)) > 0
    assert all(
        r.scaler_receipt is not None and r.scaler_receipt.eligible_for_v15_cert
        for r in oof_res.fold_receipts
    )

    # Initialize orchestrator (exact K=44 canonical registry)
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    assert orch.registry.k_trials == 44

    # Rung 2 blocked before Rung 1 passes
    with pytest.raises(RuntimeError, match="RUNG1_GATE_NOT_PASSED"):
        orch.run_rung2_tournament(arm_inputs=[])

    # Step 1: Rung 1 (GB10, 1 year = 252 Mode A sessions)
    r1_store = _build_mode_a_store(n_sessions=32, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=252, n_assets=6, start_iso="2022-01-03", seed=42)
    r1_report = orch.run_rung1_engineering_gate(
        store=r1_store,
        panel_pred=oof_res.oof_predictions + 0.3 * r1_panel["pred"],
        panel_y=r1_panel["y"],
        panel_bounds=r1_panel["bounds"],
        panel_aid=r1_panel["aid"],
        panel_day=r1_panel["day"],
        panel_market=MarketId.US_EQ,
        panel_vol=r1_panel["vol"],
        panel_adv=r1_panel["adv"],
        panel_exp=r1_panel["exp"],
        panel_q=r1_panel["q"],
        panel_quantile_levels=r1_panel["quantile_levels"],
    )
    assert r1_report.rung1_passed is True
    assert r1_report.n_checks_passed == 12
    assert r1_report.n_checks_total == 12
    assert tuple(c.check_id for c in r1_report.checks) == CANONICAL_RUNG1_CHECK_IDS
    assert r1_report.metrics_45_count == len(CANONICAL_45_METRIC_NAMES) == 45
    assert r1_report.robustness_9_clean is True
    assert r1_report.scientific_selection_permitted is False
    assert r1_report.mode_b_sealed is True
    assert r1_report.power_ceiling.ltt_daily_certifiable is False  # 252 < 347!
    assert r1_report.power_ceiling.annualized_sharpe_se_at_sr1 > 0.95

    # Promoting a model from Rung 1 is permanently forbidden
    with pytest.raises(Rung1ScientificSelectionBlockedError):
        orch.select_winner_from_rung1(r1_report)

    # Step 2: Rung 2 (GB10, Multi-Regime Mode A Tournament, T=1008 >= 1000, ALL K=44 arms!)
    arm_inputs = _build_full_44_arm_inputs(
        orch.registry, n_sessions=1008, n_assets=8, neural_f5_beats_zero_trunk=True, seed=42
    )
    r2_cfg = Rung2StatisticalConfig(
        min_sessions=1000,
        n_bootstrap=200,  # fast deterministic bootstrap for CI; full DSR/SPA/RW/MCS real calls!
        seed=42,
    )

    # Post-hoc K shrinkage in Rung 2 fails closed!
    with pytest.raises(TrialLedgerViolationError, match="POST_HOC_K_SHRINKAGE_FORBIDDEN"):
        orch.run_rung2_tournament(arm_inputs=arm_inputs, config=r2_cfg, reported_k_override=14)

    verdict = orch.run_rung2_tournament(
        arm_inputs=arm_inputs,
        config=r2_cfg,
        require_all_preregistered_arms=True,
    )
    assert verdict.k_trials_preregistered == 44
    assert verdict.k_trials_logged == 44
    assert len(verdict.arm_records) == 44
    assert verdict.n_sessions == 1008
    assert verdict.mode_b_sealed is True
    assert verdict.data_mode == "MODE_A_PRE2024"
    assert verdict.cscv_pbo.n_splits == 252  # C(10, 5)
    assert verdict.cscv_pbo.pbo < 0.25
    assert verdict.spa_vs_b1_2x.p_consistent < 0.05
    assert verdict.surviving_winners_by_family["F1"] == "F1_ARM_B"
    assert verdict.surviving_winners_by_family["F2"] == "F2_ARM_A"
    assert verdict.surviving_winners_by_family["F3"] == "F3_ARM_A"
    assert verdict.surviving_winners_by_family["F4"] == "F4_ARM_A"
    assert verdict.surviving_winners_by_family["F5"] == "F5_ARM_B"
    # Stage-4 RL failed gates -> auto-killed back to STAGE_3_FROZEN_DFL!
    assert verdict.stage4_rl_promoted is False
    assert verdict.deployed_stage == "STAGE_3_FROZEN_DFL"
    assert len(verdict.killed_arms) >= 30
    assert all(
        k.w_out_locked_zero is True and k.rung3_gpu_hours_allocated == 0.0
        for k in verdict.killed_arms
    )

    # Verify enforce_w_out_zero_lock physically zeroes & freezes W_out on a live module
    dummy_mod = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1))
    dummy_mod.add_module("w_out", nn.Linear(8, 1))
    with torch.no_grad():
        dummy_mod.w_out.weight.fill_(1.25)  # type: ignore[union-attr]
        dummy_mod.w_out.bias.fill_(0.5)  # type: ignore[union-attr]
    locked_names = enforce_w_out_zero_lock(dummy_mod, arm_kill=verdict.killed_arms[0])
    assert any("w_out" in n for n in locked_names)
    assert float(torch.max(torch.abs(dummy_mod.w_out.weight)).item()) == 0.0  # type: ignore[union-attr]
    assert dummy_mod.w_out.weight.requires_grad is False  # type: ignore[union-attr]

    # Step 3: HARD STOP UserApprovalGate — Rung 3 MUST block without valid signed receipt!
    with pytest.raises(UserApprovalGateError, match="MISSING_USER_APPROVAL"):
        orch.build_rung3_execution_schedule(approval_receipt=None)

    # Forged signature fails closed
    valid_receipt = orch.approval_gate.sign_approval(
        verdict, approved_by="Gonzalo", max_parallel_slots=2
    )
    assert isinstance(valid_receipt, UserApprovalToken)
    forged_sig_receipt = UserApprovalReceipt(
        rung2_verdict_sha256=valid_receipt.rung2_verdict_sha256,
        registry_digest=valid_receipt.registry_digest,
        approved_by=valid_receipt.approved_by,
        max_parallel_slots=2,
        approved_at_utc_iso=valid_receipt.approved_at_utc_iso,
        approval_nonce=valid_receipt.approval_nonce,
        approval_signature_sha256="f" * 64,
    )
    with pytest.raises(UserApprovalGateError, match="FORGED_APPROVAL_SIGNATURE"):
        orch.build_rung3_execution_schedule(approval_receipt=forged_sig_receipt)

    # Mismatched Rung-2 verdict digest fails closed
    wrong_verdict_receipt = UserApprovalReceipt(
        rung2_verdict_sha256="0" * 64,
        registry_digest=valid_receipt.registry_digest,
        approved_by="Gonzalo",
        max_parallel_slots=2,
        approved_at_utc_iso=valid_receipt.approved_at_utc_iso,
        approval_nonce="wrong-verdict",
        approval_signature_sha256=valid_receipt.approval_signature_sha256,
    )
    with pytest.raises(UserApprovalGateError, match="VERDICT_DIGEST_MISMATCH"):
        orch.build_rung3_execution_schedule(approval_receipt=wrong_verdict_receipt)

    # max_parallel=3 fails closed with ValueError (HardwareSchedulerViolationError)
    with pytest.raises(HardwareSchedulerViolationError, match="HARD_MAX_PARALLEL_CAP_VIOLATION"):
        orch.build_rung3_execution_schedule(
            approval_receipt=valid_receipt, max_parallel_trainings=3
        )
    with pytest.raises(HardwareSchedulerViolationError, match="HARD_MAX_PARALLEL_CAP_VIOLATION"):
        orch.approval_gate.sign_approval(verdict, approved_by="Gonzalo", max_parallel_slots=3)

    # Step 4: Approved Rung 3 Schedule on RTX PRO 6000 Blackwell sm_120 (max_parallel=2)
    r3_sched = orch.build_rung3_execution_schedule(
        approval_receipt=valid_receipt,
        max_parallel_trainings=2,
        b9_high_density_enabled=True,
        store_for_budget=r1_store,
    )
    assert r3_sched.max_parallel_trainings == 2
    assert r3_sched.mode_b_sealed_during_training is True
    assert r3_sched.precision_policy == "strict_ieee_fp32"
    assert r3_sched.allow_tf32 is False
    assert r3_sched.autocast_enabled is False
    assert r3_sched.datasets_scheduled == (
        UnifiedDatasetId.DATASET_1926_UNIFIED.value,
        UnifiedDatasetId.DATASET_2000_UNIFIED.value,
    )
    assert set(r3_sched.autosize_ds1_by_family.keys()) == set(CANONICAL_FIVE_FAMILIES)
    assert set(r3_sched.autosize_ds2_by_family.keys()) == set(CANONICAL_FIVE_FAMILIES)
    assert len(r3_sched.waves) == 4
    for wave in r3_sched.waves:
        assert 1 <= len(wave.slots) <= RTX_PRO_6000_MAX_PARALLEL_SLOTS
        assert wave.combined_peak_vram_gib <= RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB
        assert wave.combined_allocated_sms <= RTX_PRO_6000_TOTAL_SMS
        assert wave.data_mode == "MODE_A_PRE2024"
        assert wave.mode_b_sealed is True
        for slot in wave.slots:
            assert slot.est_peak_vram_gib <= RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB
            assert slot.allocated_sms <= RTX_PRO_6000_MAX_SMS_PER_SLOT
            assert slot.session_store_mode == "pinned_h2d"
            assert slot.precision_policy == "strict_ieee_fp32"
            assert slot.allow_tf32 is False
            assert slot.autocast_enabled is False

    # Step 5: Single-Shot Sealed Mode B (2024->HOY) Reveal Gate via real Stage5GateReceipt
    # First verify 0-certified-cell Stage-5 receipt (n_cal=400 fails UCB) is REJECTED fail-closed!
    s5_uncert = _make_certified_stage5_receipt(n_cal_sessions=400)
    assert s5_uncert.n_certified_cells == 0
    merkle_root = hashlib.sha256(b"preopen-mode-a-merkle-root").hexdigest()
    with pytest.raises(ModeBRevealSealError, match="STAGE5_ZERO_CERTIFIED_CELLS"):
        orch.unlock_single_shot_mode_b_reveal(
            stage5_receipt=s5_uncert,
            preopen_ledger_merkle_root=merkle_root,
            reveal_operator="Gonzalo",
        )

    # Certified Stage-5 receipt (n_cal=600: H_O2O CERTIFIED_PASS, H_1Y UNCERTIFIED_ABSTAIN) unlocks!
    s5_receipt = _make_certified_stage5_receipt(n_cal_sessions=600)
    assert s5_receipt.n_certified_cells == 1
    assert s5_receipt.n_uncertified_abstain_cells == 1
    reveal_token = orch.unlock_single_shot_mode_b_reveal(
        stage5_receipt=s5_receipt,
        preopen_ledger_merkle_root=merkle_root,
        reveal_operator="Gonzalo",
    )
    assert reveal_token.min_reveal_ts_ns == SEAL_CUTOFF_TS_NS
    assert reveal_token.weight_updates_permitted is False
    assert reveal_token.hyperparam_edits_permitted is False
    assert orch.mode_b_gate.is_revealed is True
    assert orch.mode_b_gate.verify_token(reveal_token) is True

    # Authentic token verified by issuing gate unlocks MODE_B_LIVE_T0 ZeroCopySessionStore
    mode_b_store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_B_LIVE_T0,
        mode_b_reveal_token=reveal_token,
        mode_b_gate=orch.mode_b_gate,
    )
    mode_b_store.append_session_arrays(
        features=np.ones((4, 4), dtype=np.float32),
        asset_uid=np.arange(1, 5, dtype=np.int64),
        market_id=np.full(4, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(4, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.zeros(4, dtype=np.int64),
        decision_ts_ns=np.full(4, SEAL_CUTOFF_TS_NS + NS_PER_DAY, dtype=np.int64),
    )
    assert mode_b_store.total_rows == 4

    # Second Mode B reveal attempt fails closed (strictly one-shot!)
    with pytest.raises(ModeBRevealSealError, match="ALREADY_REVEALED_ONE_SHOT"):
        orch.unlock_single_shot_mode_b_reveal(
            stage5_receipt=s5_receipt,
            preopen_ledger_merkle_root=merkle_root,
            reveal_operator="Gonzalo",
        )

    # Post-Mode-B retraining fails closed across ALL rungs!
    with pytest.raises(ModeBRevealSealError, match="POST_MODE_B_RETRAINING_FORBIDDEN"):
        orch.build_rung3_execution_schedule(approval_receipt=valid_receipt)
    with pytest.raises(ModeBRevealSealError, match="POST_MODE_B_RETRAINING_FORBIDDEN"):
        orch.run_rung2_tournament(arm_inputs=arm_inputs, config=r2_cfg)


def test_f5_zero_trunk_oof_control_wins_when_neural_f5_fails() -> None:
    """Verify Zero-Ego F5 kill rule: when neural F5-Arm A/B fail vs F5-Arm C, F5-Arm C wins."""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=24, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=252, n_assets=6, start_iso="2022-01-03", seed=99)
    r1 = orch.run_rung1_engineering_gate(
        store=r1_store,
        panel_pred=r1_panel["pred"],
        panel_y=r1_panel["y"],
        panel_bounds=r1_panel["bounds"],
        panel_aid=r1_panel["aid"],
        panel_day=r1_panel["day"],
        panel_vol=r1_panel["vol"],
        panel_adv=r1_panel["adv"],
        panel_exp=r1_panel["exp"],
        panel_q=r1_panel["q"],
        panel_quantile_levels=r1_panel["quantile_levels"],
    )
    assert r1.rung1_passed is True

    inputs = _build_full_44_arm_inputs(
        orch.registry, n_sessions=1008, n_assets=8, neural_f5_beats_zero_trunk=False, seed=99
    )
    verdict = orch.run_rung2_tournament(
        arm_inputs=inputs, config=Rung2StatisticalConfig(min_sessions=1000, n_bootstrap=150)
    )
    assert verdict.surviving_winners_by_family["F5"] == "F5_ARM_C"
    killed_ids = {k.arm_id for k in verdict.killed_arms}
    assert "F5_ARM_A" in killed_ids
    assert "F5_ARM_B" in killed_ids
    assert "F5_ARM_C" not in killed_ids

    # Approved Rung-3 schedule with max_parallel=1 allocates 0.0 GiB & 0 SMs for F5_ARM_C!
    receipt = orch.approval_gate.sign_approval(verdict, approved_by="Gonzalo", max_parallel_slots=1)
    sched = orch.build_rung3_execution_schedule(approval_receipt=receipt, max_parallel_trainings=1)
    assert sched.max_parallel_trainings == 1
    assert all(len(w.slots) == 1 for w in sched.waves)
    f5_wave_slots = [s for w in sched.waves for s in w.slots if "F5" in s.families_or_stages]
    assert len(f5_wave_slots) == 1
    assert f5_wave_slots[0].est_peak_vram_gib == 0.0
    assert f5_wave_slots[0].allocated_sms == 0
    assert len(f5_wave_slots[0].autosize_plans) == 0


def test_rung2_mode_b_leak_and_backward_origin_leak_fail_closed() -> None:
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=24, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=252, n_assets=6, start_iso="2022-01-03", seed=11)
    orch.run_rung1_engineering_gate(
        store=r1_store,
        panel_pred=r1_panel["pred"],
        panel_y=r1_panel["y"],
        panel_bounds=r1_panel["bounds"],
        panel_aid=r1_panel["aid"],
        panel_day=r1_panel["day"],
        panel_vol=r1_panel["vol"],
        panel_adv=r1_panel["adv"],
        panel_exp=r1_panel["exp"],
        panel_q=r1_panel["q"],
        panel_quantile_levels=r1_panel["quantile_levels"],
    )

    inputs = _build_full_44_arm_inputs(orch.registry, n_sessions=1008, n_assets=6, seed=11)

    # Inject Mode B day (>= 19723 = 2024-01-01) into one arm -> MUST fail closed!
    bad_day = inputs[0].day.copy()
    bad_day[-1] = 19723
    leaked_inputs = [
        ArmTournamentInput(
            **{
                **{
                    f.name: getattr(inputs[0], f.name)
                    for f in inputs[0].__dataclass_fields__.values()
                },
                "day": bad_day,
            }
        ),
        *inputs[1:],
    ]
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024_SEAL_VIOLATION"):
        orch.run_rung2_tournament(
            arm_inputs=leaked_inputs, config=Rung2StatisticalConfig(n_bootstrap=100)
        )

    # Inject backward origin leakage (origin_cutoff_ts_ns > min_eval_decision_ts_ns) -> fails closed
    back_inputs = [
        ArmTournamentInput(
            **{
                **{
                    f.name: getattr(inputs[0], f.name)
                    for f in inputs[0].__dataclass_fields__.values()
                },
                "origin_cutoff_ts_ns": _iso_ts_ns("2020-06-01"),
                "min_eval_decision_ts_ns": _iso_ts_ns("2019-01-02"),
            }
        ),
        *inputs[1:],
    ]
    with pytest.raises(ValueError, match="BACKWARD_ORIGIN_LEAKAGE"):
        orch.run_rung2_tournament(
            arm_inputs=back_inputs, config=Rung2StatisticalConfig(n_bootstrap=100)
        )

    # T < 1000 fails closed
    short_inputs = _build_full_44_arm_inputs(orch.registry, n_sessions=120, n_assets=6, seed=11)
    with pytest.raises(ValueError, match="RUNG2_INSUFFICIENT_SESSIONS"):
        orch.run_rung2_tournament(
            arm_inputs=short_inputs, config=Rung2StatisticalConfig(n_bootstrap=100)
        )


def test_bool_spoofing_rejected_in_approval_and_scheduler() -> None:
    reg = CanonicalTournamentRegistry.build_canonical()
    with pytest.raises(TypeError, match="strict int"):
        UserApprovalReceipt(
            rung2_verdict_sha256="a" * 64,
            registry_digest=reg.registry_digest,
            approved_by="Gonzalo",
            max_parallel_slots=True,  # type: ignore[arg-type]
            approved_at_utc_iso="2026-12-06T00:00:00Z",
            approval_nonce="n1",
            approval_signature_sha256="b" * 64,
        )
    # Verify bool bracket_id & seed are rejected (P2-3, no tautologies per P2-6!)
    assert len(CANONICAL_NINE_ROBUSTNESS_PROTOCOLS) == 9
    with pytest.raises(TypeError, match="strict int"):
        reg.arms_for_family("F1", bracket_id=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        Rung2StatisticalConfig(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even"):
        Rung2StatisticalConfig(cscv_blocks=5)
    with pytest.raises(ValueError, match="finite"):
        Rung2StatisticalConfig(sharpe_2x_min=float("nan"))


def test_adversarial_forged_mode_b_token_matured_labels_and_cscv_guards() -> None:
    # 1. Forged ModeBRevealToken digest fails closed at construction!
    with pytest.raises(ModeBRevealSealError, match="FORGED_MODE_B_REVEAL_DIGEST"):
        ModeBRevealToken(
            stage5_lock_digest="a" * 64,
            rung3_schedule_sha256="b" * 64,
            preopen_ledger_merkle_root="c" * 64,
            winner_family_id="F3",
            winner_model_hash="hash_f3",
            reveal_operator="Attacker",
            revealed_at_utc_iso="2026-12-06T00:00:00Z",
            min_reveal_ts_ns=SEAL_CUTOFF_TS_NS,
            weight_updates_permitted=False,
            hyperparam_edits_permitted=False,
            reveal_digest="d" * 64,
            reveal_signature_hmac_sha256="e" * 64,
        )

    # 2. Label maturing in Mode B (>= 2024-01-01Z) fails closed even if decision_ts_ns < 2024!
    store = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    with pytest.raises(SealViolationError):
        store.append_session_arrays(
            features=np.ones((2, 3), dtype=np.float32),
            asset_uid=np.array([1, 2], dtype=np.int64),
            market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.array([0, 0], dtype=np.int64),
            decision_ts_ns=np.full(2, _iso_ts_ns("2023-12-29"), dtype=np.int64),
            label_avail_ts_ns=np.full(2, _iso_ts_ns("2024-01-05"), dtype=np.int64),
        )

    # 3. require_matured_labels=True strictly excludes unmatured targets (0.000e+00 bleed!)
    t0 = _iso_ts_ns("2022-06-01")
    t1 = t0 + NS_PER_DAY
    t5 = t0 + 5 * NS_PER_DAY
    s_mat_a = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    s_mat_a.append_session_arrays(
        features=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        asset_uid=np.array([1, 2], dtype=np.int64),
        market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.array([0, 1], dtype=np.int64),
        decision_ts_ns=np.array([t0, t1], dtype=np.int64),
        label_avail_ts_ns=np.array([t1, t5], dtype=np.int64),
        targets=np.array([0.01, 0.02], dtype=np.float32),
    )
    s_mat_b = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    s_mat_b.append_session_arrays(
        features=np.array([[1.0, 2.0], [999.0, -999.0]], dtype=np.float32),
        asset_uid=np.array([1, 2], dtype=np.int64),
        market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.array([0, 1], dtype=np.int64),
        decision_ts_ns=np.array([t0, t1], dtype=np.int64),
        label_avail_ts_ns=np.array([t1, t5], dtype=np.int64),
        targets=np.array([0.01, 99.0], dtype=np.float32),
    )
    assert s_mat_a.partition_content_sha256(
        max_decision_ts_ns=t1, require_matured_labels=True
    ) == s_mat_b.partition_content_sha256(max_decision_ts_ns=t1, require_matured_labels=True)
    matured_chunks = list(
        s_mat_a.iter_double_buffered_chunks(
            chunk_sessions=4, max_decision_ts_ns=t1, require_matured_labels=True
        )
    )
    assert len(matured_chunks) == 1
    assert matured_chunks[0].features_fp32.shape == (1, 2)

    # 4. CSCV PBO rejects embargo < 5, odd n_blocks, two-sided embargo wipeout, NaN & float16!
    good_mat = np.random.default_rng(7).normal(0.0, 0.01, size=(200, 4))
    with pytest.raises(ValueError, match="embargo_sessions"):
        compute_cscv_pbo_fp64(good_mat, n_blocks=10, embargo_sessions=4)
    with pytest.raises(ValueError, match="even"):
        compute_cscv_pbo_fp64(good_mat, n_blocks=5, embargo_sessions=5)
    # P1-7: T=200, S=10, emb=10, min_b=10 needs >= 10*(10+20)=300 (must reject two-sided wipeout!)
    with pytest.raises(ValueError, match="CSCV_INSUFFICIENT_SESSIONS"):
        compute_cscv_pbo_fp64(good_mat, n_blocks=10, embargo_sessions=10, min_block_sessions=10)
    bad_nan = good_mat.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_cscv_pbo_fp64(bad_nan, n_blocks=10, embargo_sessions=5)
    with pytest.raises(PrecisionPolicyViolationError):
        compute_cscv_pbo_fp64(good_mat.astype(np.float16), n_blocks=10, embargo_sessions=5)


# ---------------------------------------------------------------------------
# 5. Pass-1 Adversarial Remediation Regressions (ALL 5 P0 + 10 P1 + 6 P2!)
# ---------------------------------------------------------------------------


def test_p0_1_mode_b_cryptographic_seal_spoofed_receipt_and_readonly_store() -> None:
    """P0-1: Block self-hashed ModeBRevealToken, spoofed Stage5GateReceipt, & store mutation."""
    # 1. Self-hashed ModeBRevealToken with attacker-chosen HMAC MUST fail in ZeroCopySessionStore
    payload = {
        "stage5_lock_digest": "a" * 64,
        "rung3_schedule_sha256": "b" * 64,
        "preopen_ledger_merkle_root": "c" * 64,
        "winner_family_id": "F3",
        "winner_model_hash": "forged_hash",
        "reveal_operator": "Attacker",
        "revealed_at_utc_iso": "2026-12-06T00:00:00Z",
        "min_reveal_ts_ns": SEAL_CUTOFF_TS_NS,
    }
    forged_digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    forged_tok = ModeBRevealToken(
        **payload,
        weight_updates_permitted=False,
        hyperparam_edits_permitted=False,
        reveal_digest=forged_digest,
        reveal_signature_hmac_sha256="f" * 64,
    )
    fresh_gate = ModeBOneShotRevealGate()
    # Missing gate fails closed
    with pytest.raises(ModeBRevealSealError, match="MODE_B_SEALED_IN_STORE"):
        ZeroCopySessionStore(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_B_LIVE_T0,
            mode_b_reveal_token=forged_tok,
        )
    # Forged token against unrevealed or different gate fails closed
    with pytest.raises(ModeBRevealSealError, match="MODE_B_SEALED_IN_STORE"):
        ZeroCopySessionStore(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_B_LIVE_T0,
            mode_b_reveal_token=forged_tok,
            mode_b_gate=fresh_gate,
        )
    # Invalid ISO timestamp & whitespace-padded family_id rejected at ModeBRevealToken construction
    with pytest.raises(ValueError, match="ISO-8601"):
        ModeBRevealToken(
            **{**payload, "revealed_at_utc_iso": "NOT_A_DATE_AT_ALL"},
            weight_updates_permitted=False,
            hyperparam_edits_permitted=False,
            reveal_digest=forged_digest,
            reveal_signature_hmac_sha256="f" * 64,
        )
    with pytest.raises(ValueError, match="INVALID_FAMILY_ID"):
        ModeBRevealToken(
            **{**payload, "winner_family_id": " F3 "},
            weight_updates_permitted=False,
            hyperparam_edits_permitted=False,
            reveal_digest=forged_digest,
            reveal_signature_hmac_sha256="f" * 64,
        )

    # 2. Spoofed Stage5GateReceipt subclass, bool n_certified_cells, int d_ev, mode_b_sealed=False
    class _SpoofedStage5(Stage5GateReceipt):
        pass

    valid_s5 = _make_certified_stage5_receipt(n_cal_sessions=600)
    spoof_sub = _SpoofedStage5(
        **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()}
    )
    merkle = "e" * 64
    with pytest.raises(ModeBRevealSealError, match="exact Stage5GateReceipt"):
        fresh_gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_sub,
            rung3_schedule="not_a_schedule",  # type: ignore[arg-type]
            preopen_ledger_merkle_root=merkle,
            reveal_operator="Attacker",
        )
    spoof_bool_cells = Stage5GateReceipt(
        winner_family_id="F3",
        winner_model_hash="h",
        curriculum_lock_digest="a" * 64,
        cal_gap_sessions_after_prior_exit=5,
        ev_gap_sessions_after_cal_exit=5,
        calibration_cells=(),
        n_certified_cells=True,  # type: ignore[arg-type]
        n_uncertified_abstain_cells=0,
        d_ev_opened_once=True,
        mode_b_sealed=True,
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_ZERO_CERTIFIED_CELLS"):
        fresh_gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_bool_cells,
            rung3_schedule="not_a_schedule",  # type: ignore[arg-type]
            preopen_ledger_merkle_root=merkle,
            reveal_operator="Attacker",
        )
    spoof_unsealed = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "mode_b_sealed": False,
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_MODE_B_NOT_SEALED"):
        fresh_gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_unsealed,
            rung3_schedule="not_a_schedule",  # type: ignore[arg-type]
            preopen_ledger_merkle_root=merkle,
            reveal_operator="Attacker",
        )
    spoof_int_dev = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "d_ev_opened_once": 1,  # type: ignore[arg-type]
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_D_EV_NOT_COMPLETED"):
        fresh_gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_int_dev,
            rung3_schedule="not_a_schedule",  # type: ignore[arg-type]
            preopen_ledger_merkle_root=merkle,
            reveal_operator="Attacker",
        )
    spoof_empty_cells = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "calibration_cells": (),
            "n_certified_cells": 1,
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_CERTIFIED_CELL_COUNT_MISMATCH"):
        fresh_gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_empty_cells,
            rung3_schedule="not_a_schedule",  # type: ignore[arg-type]
            preopen_ledger_merkle_root=merkle,
            reveal_operator="Attacker",
        )

    # 3. ZeroCopySessionStore configuration attributes are strictly read-only properties!
    st_ro = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    with pytest.raises(AttributeError):
        st_ro.data_mode = DataMode.MODE_B_LIVE_T0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        st_ro.max_host_ram_bytes = 10**12  # type: ignore[misc]


def test_p0_2_and_p1_9_pure_noise_dsr_bypass_all_five_gates_and_b1_fallback_zero_gpu() -> None:
    """P0-2 & P1-9: Pure-noise clustered arms fail DSR+5 gates; F5_ARM_C failing B1 -> 0 GiB R3!"""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=24, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=252, n_assets=8, start_iso="2022-01-03", seed=31)
    assert (
        orch.run_rung1_engineering_gate(
            store=r1_store,
            panel_pred=r1_panel["pred"],
            panel_y=r1_panel["y"],
            panel_bounds=r1_panel["bounds"],
            panel_aid=r1_panel["aid"],
            panel_day=r1_panel["day"],
            panel_vol=r1_panel["vol"],
            panel_adv=r1_panel["adv"],
            panel_exp=r1_panel["exp"],
            panel_q=r1_panel["q"],
            panel_quantile_levels=r1_panel["quantile_levels"],
        ).rung1_passed
        is True
    )

    # Build 44 weak pure-noise closely-clustered arms (SR ~ 0.25..0.42 < 0.65; bad panel pred)
    n_sess = 1008
    weak_panel = _build_panel_arrays(
        n_sessions=n_sess, n_assets=8, signal_strength=0.01, start_iso="2019-01-02", seed=31
    )
    rng = np.random.default_rng(777)
    base_noise = rng.normal(0.0, 0.01, size=n_sess)
    weak_inputs: list[ArmTournamentInput] = []
    for idx, spec in enumerate(orch.registry.arms):
        mu2 = 0.00018 if spec.bracket_id == 0 else (0.00024 + 1e-6 * (idx % 5))
        r1_s: dict[int, np.ndarray] = {}
        r2_s: dict[int, np.ndarray] = {}
        for sv in (42, 43, 44):
            srng = np.random.default_rng(777 + idx * 13 + sv)
            r2 = mu2 + base_noise + srng.normal(0.0, 0.0003, size=n_sess)
            r2_s[sv] = r2
            r1_s[sv] = r2 + 0.00003
        weak_inputs.append(
            ArmTournamentInput(
                arm_id=spec.arm_id,
                market=MarketId.US_EQ,
                pred=weak_panel["pred"] + rng.normal(0.0, 0.02, size=weak_panel["pred"].shape),
                y=weak_panel["y"],
                bounds=weak_panel["bounds"],
                aid=weak_panel["aid"],
                day=weak_panel["day"],
                vol=weak_panel["vol"],
                adv=weak_panel["adv"],
                exp=weak_panel["exp"],
                q=weak_panel["q"],
                quantile_levels=weak_panel["quantile_levels"],
                net_returns_1x_by_seed=r1_s,
                net_returns_2x_by_seed=r2_s,
                crps_by_session=np.full(n_sess, 0.0090, dtype=np.float64)
                + rng.normal(0.0, 0.0001, size=n_sess),
            )
        )

    verdict = orch.run_rung2_tournament(
        arm_inputs=weak_inputs, config=Rung2StatisticalConfig(min_sessions=1000, n_bootstrap=100)
    )
    # ZERO Bracket >= 1 arms may survive pure noise!
    b_ge1 = [r for r in verdict.arm_records if r.bracket_id >= 1]
    assert all(not r.survived for r in b_ge1)
    # Verify the 5 formerly dead gates actually fire on weak arms!
    all_reasons = {reason.split(":")[0] for r in b_ge1 for reason in r.kill_reasons}
    assert "FAIL_DSR_1X" in all_reasons
    assert "FAIL_DSR_2X" in all_reasons
    assert "FAIL_MIN_SHARPE_2X" in all_reasons
    assert "FAIL_BREAKEVEN_COST_MULT" in all_reasons
    assert "FAIL_PERTURBATION_RETENTION" in all_reasons
    # P1-9: F5_ARM_C failed survival -> MUST fall back to b1_floor_id (NEVER both winner & killed!)
    killed_ids = {k.arm_id for k in verdict.killed_arms}
    assert "F5_ARM_C" in killed_ids
    for fid in CANONICAL_FIVE_FAMILIES:
        assert verdict.surviving_winners_by_family[fid] == verdict.b1_floor_arm_id
        assert verdict.surviving_winners_by_family[fid] not in killed_ids
    # P2-4: TrialLedger.killed_reasons exposes recorded kill reasons
    assert len(orch.ledger.killed_reasons("F5_ARM_C")) >= 1

    # P1-9: Rung 3 MUST allocate 0.0 GiB & 0 SMs & empty plans_map for every killed B1 fallback!
    rcpt = orch.approval_gate.sign_approval(verdict, approved_by="Gonzalo", max_parallel_slots=2)
    sched = orch.build_rung3_execution_schedule(approval_receipt=rcpt, max_parallel_trainings=2)
    for w in sched.waves:
        if w.wave_id in ("R3-P1", "R3-P2"):
            for sl in w.slots:
                assert sl.est_peak_vram_gib == 0.0
                assert sl.allocated_sms == 0
                assert len(sl.autosize_plans) == 0


def test_p0_3_pre_1970_label_maturity_and_missing_maturity_fail_closed() -> None:
    """P0-3: Pre-1970 ts=0 (1970-01-01Z) must NOT leak; missing label_avail_ts_ns fails closed!"""
    t_1969_12_31 = -NS_PER_DAY  # 1969-12-31T00:00:00Z
    st_1926 = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    st_1926.append_session_arrays(
        features=np.array([[1.0, 2.0]], dtype=np.float32),
        asset_uid=np.array([1], dtype=np.int64),
        market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([t_1969_12_31], dtype=np.int64),
        label_avail_ts_ns=np.array([0], dtype=np.int64),  # 1970-01-01Z > 1969-12-31Z!
        targets=np.array([0.99], dtype=np.float32),
    )
    chunks = list(
        st_1926.iter_double_buffered_chunks(
            chunk_sessions=4, max_decision_ts_ns=t_1969_12_31, require_matured_labels=True
        )
    )
    assert len(chunks) == 0  # ZERO unmatured 1970-01-01 labels leaked!

    # Missing label_avail_ts_ns when targets exist MUST fail closed under require_matured_labels!
    st_nolbl = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    st_nolbl.append_session_arrays(
        features=np.array([[1.0, 2.0]], dtype=np.float32),
        asset_uid=np.array([1], dtype=np.int64),
        market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([_iso_ts_ns("2022-01-03")], dtype=np.int64),
        targets=np.array([0.55], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="MATURITY_TIMESTAMPS_REQUIRED_FOR_TARGETS"):
        list(
            st_nolbl.iter_double_buffered_chunks(
                chunk_sessions=4,
                max_decision_ts_ns=_iso_ts_ns("2022-01-03"),
                require_matured_labels=True,
            )
        )

    # Pre-1970 public_avail_ts_ns == 0 (1970-01-01Z > 1969-12-31Z) rejected fail-closed!
    with pytest.raises(ValueError, match="public_avail_ts_ns"):
        ZeroCopySessionStore(UnifiedDatasetId.DATASET_1926_UNIFIED).append_session_arrays(
            features=np.array([[1.0, 2.0]], dtype=np.float32),
            asset_uid=np.array([1], dtype=np.int64),
            market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=np.array([t_1969_12_31], dtype=np.int64),
            public_avail_ts_ns=np.array([0], dtype=np.int64),
        )


def test_p0_4_and_p0_5_mode_a_holes_and_single_seed_bypass_fail_closed() -> None:
    """P0-4 & P0-5: origin/label Mode B leaks, R3 Mode B store, & 1-seed cherry-pick rejected!"""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=24, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=252, n_assets=8, start_iso="2022-01-03", seed=55)

    # P0-4: Rung 1 panel_label_avail_ts_ns >= SEAL_CUTOFF_TS_NS fails closed!
    bad_r1_lbl = np.full(r1_panel["day"].shape, SEAL_CUTOFF_TS_NS + NS_PER_DAY, dtype=np.int64)
    with pytest.raises(SealViolationError):
        orch.run_rung1_engineering_gate(
            store=r1_store,
            panel_pred=r1_panel["pred"],
            panel_y=r1_panel["y"],
            panel_bounds=r1_panel["bounds"],
            panel_aid=r1_panel["aid"],
            panel_day=r1_panel["day"],
            panel_label_avail_ts_ns=bad_r1_lbl,
        )

    assert (
        orch.run_rung1_engineering_gate(
            store=r1_store,
            panel_pred=r1_panel["pred"],
            panel_y=r1_panel["y"],
            panel_bounds=r1_panel["bounds"],
            panel_aid=r1_panel["aid"],
            panel_day=r1_panel["day"],
            panel_vol=r1_panel["vol"],
            panel_adv=r1_panel["adv"],
            panel_exp=r1_panel["exp"],
            panel_q=r1_panel["q"],
            panel_quantile_levels=r1_panel["quantile_levels"],
        ).rung1_passed
        is True
    )

    inputs = _build_full_44_arm_inputs(orch.registry, n_sessions=1008, n_assets=8, seed=55)

    def _replace_arm0(**overrides: Any) -> list[ArmTournamentInput]:
        base = {f.name: getattr(inputs[0], f.name) for f in inputs[0].__dataclass_fields__.values()}
        base.update(overrides)
        return [ArmTournamentInput(**base), *inputs[1:]]

    # P0-4: origin_cutoff_ts_ns in Mode B with min/max=None fails closed!
    with pytest.raises(SealViolationError):
        orch.run_rung2_tournament(
            arm_inputs=_replace_arm0(
                origin_cutoff_ts_ns=SEAL_CUTOFF_TS_NS + 10 * NS_PER_DAY,
                min_eval_decision_ts_ns=None,
                max_eval_decision_ts_ns=None,
            ),
            config=Rung2StatisticalConfig(n_bootstrap=80),
        )
    # P0-4: max_label_avail_ts_ns in Mode B fails closed!
    with pytest.raises(SealViolationError):
        orch.run_rung2_tournament(
            arm_inputs=_replace_arm0(max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS + NS_PER_DAY),
            config=Rung2StatisticalConfig(n_bootstrap=80),
        )
    # P0-4: min_eval > max_eval fails closed!
    with pytest.raises(ValueError, match="INVALID_EVAL_WINDOW"):
        orch.run_rung2_tournament(
            arm_inputs=_replace_arm0(
                min_eval_decision_ts_ns=_iso_ts_ns("2022-01-01"),
                max_eval_decision_ts_ns=_iso_ts_ns("2020-01-01"),
            ),
            config=Rung2StatisticalConfig(n_bootstrap=80),
        )
    # P0-5: Submitting only 1 cherry-picked seed {42} fails closed with SEED_SET_MISMATCH!
    with pytest.raises(ValueError, match="SEED_SET_MISMATCH"):
        orch.run_rung2_tournament(
            arm_inputs=_replace_arm0(
                net_returns_1x_by_seed={42: inputs[0].net_returns_1x_by_seed[42]},
                net_returns_2x_by_seed={42: inputs[0].net_returns_2x_by_seed[42]},
            ),
            config=Rung2StatisticalConfig(n_bootstrap=80),
        )

    # P0-4: Rung 3 rejects MODE_B_LIVE_T0 store_for_budget!
    verdict = orch.run_rung2_tournament(
        arm_inputs=inputs, config=Rung2StatisticalConfig(n_bootstrap=100)
    )
    rcpt1 = orch.approval_gate.sign_approval(verdict, approved_by="Gonzalo", max_parallel_slots=2)
    sched = orch.build_rung3_execution_schedule(approval_receipt=rcpt1, max_parallel_trainings=2)
    # Unlock an independent Mode B gate to obtain a genuine MODE_B_LIVE_T0 store
    aux_gate = ModeBOneShotRevealGate()
    aux_tok = aux_gate.unlock_single_shot_reveal(
        stage5_receipt=_make_certified_stage5_receipt(n_cal_sessions=600),
        rung3_schedule=sched,
        preopen_ledger_merkle_root="a" * 64,
        reveal_operator="Gonzalo",
    )
    mb_store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_B_LIVE_T0,
        mode_b_reveal_token=aux_tok,
        mode_b_gate=aux_gate,
    )
    rcpt2 = orch.approval_gate.sign_approval(verdict, approved_by="Gonzalo", max_parallel_slots=2)
    with pytest.raises(SealViolationError, match="RUNG3_MODE_B_STORE_FORBIDDEN"):
        orch.build_rung3_execution_schedule(
            approval_receipt=rcpt2, max_parallel_trainings=2, store_for_budget=mb_store
        )

    # P1-1: Replay of consumed rcpt1 fails closed + distinct default gates reject cross-key!
    with pytest.raises(UserApprovalGateError, match="APPROVAL_NONCE_REPLAY"):
        orch.approval_gate.verify_or_raise(
            verdict, rcpt1, expected_registry_digest=orch.registry.registry_digest
        )
    other_default_gate = UserApprovalGate()
    with pytest.raises(UserApprovalGateError, match="FORGED_APPROVAL_SIGNATURE"):
        other_default_gate.verify_or_raise(
            verdict, rcpt2, expected_registry_digest=orch.registry.registry_digest
        )
    # P2-5: Schedule SHA-256 changes when n_assets_peak changes & R3-P0/R3-P3 VRAM is programmatic!
    sched_small = orch.build_rung3_execution_schedule(
        approval_receipt=rcpt2, max_parallel_trainings=2, n_assets_peak=1000
    )
    assert sched_small.schedule_sha256 != sched.schedule_sha256
    p3_large = next(w for w in sched.waves if w.wave_id == "R3-P3").slots[0].est_peak_vram_gib
    p3_small = next(w for w in sched_small.waves if w.wave_id == "R3-P3").slots[0].est_peak_vram_gib
    assert p3_large > p3_small


def test_p1_1_approval_receipt_timestamp_and_whitespace_hardening() -> None:
    """P1-1 & P2-1: Reject malformed ISO timestamp & whitespace-padded hex digests/strings."""
    reg = CanonicalTournamentRegistry.build_canonical()
    with pytest.raises(ValueError, match="ISO-8601"):
        UserApprovalReceipt(
            rung2_verdict_sha256="a" * 64,
            registry_digest=reg.registry_digest,
            approved_by="Gonzalo",
            max_parallel_slots=2,
            approved_at_utc_iso="not-an-iso-timestamp",
            approval_nonce="n1",
            approval_signature_sha256="b" * 64,
        )
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        UserApprovalReceipt(
            rung2_verdict_sha256=" " + "a" * 64 + " ",
            registry_digest=reg.registry_digest,
            approved_by="Gonzalo",
            max_parallel_slots=2,
            approved_at_utc_iso="2026-12-06T00:00:00Z",
            approval_nonce="n1",
            approval_signature_sha256="b" * 64,
        )


def test_p1_2_bounded_ram_streaming_era_session_separation_and_mmap_zero_copy() -> None:
    """P1-2 & P2-2: Bounded streaming RAM, zero 1926/2020 session mixing, real mmap_zero_copy!"""
    # 1. Bounded host RAM during iter_double_buffered_chunks & partition_content_sha256
    n_assets, n_feat = 128, 128  # ~2.5 MiB features + context + metadata
    rng = np.random.default_rng(12)
    store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        max_host_ram_bytes=16 * 1024 * 1024,
    )
    t0 = _iso_ts_ns("2021-01-04")
    for slab_i in range(4):
        s_off = slab_i * 10
        n_rows = 10 * n_assets
        store.append_session_arrays(
            features=rng.normal(0.0, 1.0, size=(n_rows, n_feat)).astype(np.float32),
            asset_uid=np.tile(np.arange(1, n_assets + 1, dtype=np.int64), 10),
            market_id=np.full(n_rows, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(n_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.repeat(np.arange(s_off, s_off + 10, dtype=np.int64), n_assets),
            decision_ts_ns=np.repeat(
                t0 + np.arange(s_off, s_off + 10, dtype=np.int64) * NS_PER_DAY, n_assets
            ),
        )
    res_bytes = store.resident_bytes
    assert res_bytes > 2 * 1024 * 1024
    tracemalloc.start()
    tracemalloc.reset_peak()
    h_stream = store.partition_content_sha256()
    n_chunks = 0
    for ch in store.iter_double_buffered_chunks(chunk_sessions=2, pin_memory=False, copy_out=False):
        n_chunks += 1
        assert ch.features_fp32.dtype == torch.float32
    _, peak_extra = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(h_stream) == 64
    assert n_chunks == 20
    # Peak extra RAM MUST stay strictly below 1.25x resident store (old code spiked 2.69x-3.69x!)
    assert peak_extra < int(1.25 * res_bytes)

    # 2. Cross-era session_id=0 collision: 1926 US & 2020 Crypto MUST NOT mix in one chunk!
    st_mix = ZeroCopySessionStore(UnifiedDatasetId.DATASET_1926_UNIFIED)
    t_1926 = _iso_ts_ns("1926-07-01")
    t_2020 = _iso_ts_ns("2020-07-01")
    st_mix.append_session_arrays(
        features=np.ones((2, 4), dtype=np.float32),
        asset_uid=np.array([1, 2], dtype=np.int64),
        market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.array([0, 0], dtype=np.int64),
        decision_ts_ns=np.full(2, t_1926, dtype=np.int64),
    )
    st_mix.append_session_arrays(
        features=np.full((2, 4), 2.0, dtype=np.float32),
        asset_uid=np.array([3, 4], dtype=np.int64),
        market_id=np.full(2, int(MarketId.CRYPTO_24X7), dtype=np.int64),
        instrument_type=np.full(2, int(InstrumentType.CRYPTO_PERP), dtype=np.int64),
        session_id=np.array([0, 0], dtype=np.int64),
        decision_ts_ns=np.full(2, t_2020, dtype=np.int64),
    )
    mix_chunks = list(st_mix.iter_double_buffered_chunks(chunk_sessions=1, pin_memory=False))
    assert len(mix_chunks) == 2
    assert set(mix_chunks[0].decision_ts_ns.tolist()) == {t_1926}
    assert set(mix_chunks[0].market_id.tolist()) == {int(MarketId.US_EQ)}
    assert set(mix_chunks[1].decision_ts_ns.tolist()) == {t_2020}
    assert set(mix_chunks[1].market_id.tolist()) == {int(MarketId.CRYPTO_24X7)}

    # 3. Genuine mmap_zero_copy mode: file-backed np.memmap, identical hash, clean close()!
    with ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, store_mode="mmap_zero_copy"
    ) as mm_store:
        assert mm_store.mmap_backing_dir is not None
        backing_dir = Path(mm_store.mmap_backing_dir)
        assert backing_dir.is_dir()
        f_mm = rng.normal(0.0, 1.0, size=(8, 4)).astype(np.float32)
        mm_store.append_session_arrays(
            features=f_mm,
            asset_uid=np.arange(1, 9, dtype=np.int64),
            market_id=np.full(8, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(8, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.repeat(np.arange(4, dtype=np.int64), 2),
            decision_ts_ns=np.repeat(
                _iso_ts_ns("2022-02-01") + np.arange(4, dtype=np.int64) * NS_PER_DAY, 2
            ),
        )
        assert isinstance(mm_store._slabs[0].features_fp32, np.memmap)
        assert any(backing_dir.glob("*.bin"))
        h_mm = mm_store.partition_content_sha256()
        # Compare against identical pinned_h2d store
        pin_store = ZeroCopySessionStore(
            UnifiedDatasetId.DATASET_2000_UNIFIED, store_mode="pinned_h2d"
        )
        pin_store.append_session_arrays(
            features=f_mm,
            asset_uid=np.arange(1, 9, dtype=np.int64),
            market_id=np.full(8, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(8, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.repeat(np.arange(4, dtype=np.int64), 2),
            decision_ts_ns=np.repeat(
                _iso_ts_ns("2022-02-01") + np.arange(4, dtype=np.int64) * NS_PER_DAY, 2
            ),
        )
        assert h_mm == pin_store.partition_content_sha256()
    assert not backing_dir.exists()

    # 4. P2-2: Failed MemoryError on first append does NOT poison empty store schema!
    cap_store = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED, max_host_ram_bytes=2048)
    with pytest.raises(MemoryError, match="ZERO_COPY_STORE_RAM_CAP_EXCEEDED"):
        cap_store.append_session_arrays(
            features=np.ones((64, 16), dtype=np.float32),
            asset_uid=np.arange(1, 65, dtype=np.int64),
            market_id=np.full(64, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(64, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.zeros(64, dtype=np.int64),
            decision_ts_ns=np.full(64, _iso_ts_ns("2022-01-03"), dtype=np.int64),
        )
    assert cap_store.feature_dim == 0
    # Subsequent smaller append with DIFFERENT feature_dim=3 must succeed cleanly!
    cap_store.append_session_arrays(
        features=np.ones((2, 3), dtype=np.float32),
        asset_uid=np.array([1, 2], dtype=np.int64),
        market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
        instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        session_id=np.zeros(2, dtype=np.int64),
        decision_ts_ns=np.full(2, _iso_ts_ns("2022-01-03"), dtype=np.int64),
    )
    assert cap_store.feature_dim == 3


def test_p1_3_vram_budget_honesty_oom_rejection_and_hardware_allowlist() -> None:
    """P1-3: 248 GiB OOM config cannot pass as within_hard_cap_42gib; bogus GPU fails closed!"""
    st_v = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    oom_bud = st_v.estimate_slot_memory_budget(
        family_id="F3",
        width=2048,
        depth=24,
        param_count=200_000_000,
        chunk_sessions=256,
        max_assets_per_session=5300,
        feature_dim=256,
        gradient_checkpointing=False,
        hardware_target="rtx_pro_6000_sm120",
    )
    assert oom_bud.activations_and_loss_gib > 248.0
    assert oom_bud.slot_peak_vram_gib > 250.0
    assert oom_bud.within_target_32gib is False
    assert oom_bud.within_hard_cap_42gib is False
    assert oom_bud.within_dual_84gib is False

    with pytest.raises(ValueError, match="Unknown hardware profile"):
        st_v.estimate_slot_memory_budget(
            family_id="F1",
            width=256,
            depth=2,
            param_count=1_000_000,
            hardware_target="fake_gpu_9999",
        )


def test_p1_4_exact_mcs_deduplication_excludes_dominated_and_sr_minus6_losers() -> None:
    """P1-4: Constant-diff duplicates trigger genuine deduplicated MCS excluding SR=-6.3 loser!"""
    rng = np.random.default_rng(101)
    n_t = 1008
    good = rng.normal(0.0020, 0.008, size=n_t)
    tied_copy = good.copy()
    const_dominated = good - 0.0010  # strictly worse by constant offset
    terrible = rng.normal(-0.0032, 0.008, size=n_t)  # SR_ann ~ -6.3!
    losses = np.column_stack([-good, -tied_copy, -const_dominated, -terrible])
    inc, pvals = _run_exact_mcs(losses, alpha=0.10, block_length=5.0, replicates=300, seed=42)
    assert 0 in inc
    assert 1 in inc
    assert pvals[0] == pvals[1]
    assert 2 not in inc and pvals[2] == 0.0  # strictly dominated constant-offset copy excluded!
    assert 3 not in inc and pvals[3] < 0.05  # SR=-6.3 loser strictly excluded!


def test_p1_5_enforce_w_out_zero_lock_fallback_weight_bias_and_optimizer_immunity() -> None:
    """P1-5: Fallback locks BOTH weight & bias, clears .grad, and blocks optimizer.step revival!"""
    kill = ArmKillAction(
        arm_id="F1_ARM_C",
        family_id="F1",
        bracket_id=1,
        w_out_locked_zero=True,
        rung3_gpu_hours_allocated=0.0,
        kill_reasons=("TEST_KILL",),
        fallback_arm_id="F1_ARM_B",
    )
    # 1. Plain Sequential with NO w_out/readout/head token in parameter names
    seq = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    with torch.no_grad():
        seq[1].weight.fill_(2.0)  # type: ignore[union-attr]
        seq[1].bias.fill_(1.5)  # type: ignore[union-attr]
    locked = enforce_w_out_zero_lock(seq, arm_kill=kill)
    assert "1.weight" in locked and "1.bias" in locked
    assert float(torch.max(torch.abs(seq[1].weight)).item()) == 0.0  # type: ignore[union-attr]
    assert float(torch.max(torch.abs(seq[1].bias)).item()) == 0.0  # type: ignore[union-attr]
    assert seq[1].weight.requires_grad is False  # type: ignore[union-attr]
    assert seq[1].bias.requires_grad is False  # type: ignore[union-attr]
    x = torch.ones((3, 4), dtype=torch.float32)
    assert float(torch.max(torch.abs(seq(x))).item()) == 0.0

    # 2. Stale .grad + optimizer.step() MUST NOT revive locked w_out!
    class _NamedReadout(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_out = nn.Linear(4, 1)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.w_out(inp)

    mod = _NamedReadout()
    opt = torch.optim.SGD(mod.parameters(), lr=0.1, momentum=0.9)
    loss = mod(x).sum()
    loss.backward()
    assert mod.w_out.weight.grad is not None
    enforce_w_out_zero_lock(mod, arm_kill=kill)
    assert mod.w_out.weight.grad is None
    opt.step()
    assert float(torch.max(torch.abs(mod.w_out.weight)).item()) == 0.0
    # Even if optimizer weight-decay/momentum or caller mutates weight data, pre-hook enforces 0!
    with torch.no_grad():
        mod.w_out.weight.fill_(0.25)
    assert float(torch.max(torch.abs(mod(x))).item()) == 0.0
    assert float(torch.max(torch.abs(mod.w_out.weight)).item()) == 0.0


def test_p1_6_cpu_tf32_matmul_precision_and_default_dtype_fail_before_enforce() -> None:
    """P1-6: CPU TF32 / matmul_precision / default_dtype MUST fail closed BEFORE enforce!"""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=16, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=32, n_assets=8, start_iso="2022-01-03", seed=61)

    # 1. cuda.matmul.allow_tf32 = True on CPU fails both policy check AND run_rung1!
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(PrecisionPolicyViolationError, match="allow_tf32"):
            assert_pure_ieee_fp32_policy("strict_ieee_fp32", check_torch_runtime=True)
        with pytest.raises(PrecisionPolicyViolationError, match="allow_tf32"):
            orch.run_rung1_engineering_gate(
                store=r1_store,
                panel_pred=r1_panel["pred"],
                panel_y=r1_panel["y"],
                panel_bounds=r1_panel["bounds"],
                panel_aid=r1_panel["aid"],
                panel_day=r1_panel["day"],
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False

    # 2. cudnn.allow_tf32 = True on CPU fails closed!
    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(PrecisionPolicyViolationError, match="cudnn.allow_tf32"):
            assert_pure_ieee_fp32_policy("strict_ieee_fp32", check_torch_runtime=True)
    finally:
        torch.backends.cudnn.allow_tf32 = False

    # 3. float32_matmul_precision = "medium" fails closed!
    try:
        torch.set_float32_matmul_precision("medium")
        with pytest.raises(PrecisionPolicyViolationError, match="float32_matmul_precision"):
            assert_pure_ieee_fp32_policy("strict_ieee_fp32", check_torch_runtime=True)
    finally:
        torch.set_float32_matmul_precision("highest")

    # 4. torch default dtype = bfloat16 fails closed!
    try:
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(PrecisionPolicyViolationError, match="default dtype"):
            assert_pure_ieee_fp32_policy("strict_ieee_fp32", check_torch_runtime=True)
    finally:
        torch.set_default_dtype(torch.float32)
        enforce_pure_ieee_fp32_runtime()


def test_p1_8_rung1_non_vacuous_chk12_and_chk09() -> None:
    """P1-8: CHK_12 proves pre_out_diff > 0 -> 0.0; CHK_09 probes nonzero ERA_ABSENT!"""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    # Store with ZERO ERA_ABSENT cells: CHK_09 still runs active negative self-probe!
    st_no_era = _build_mode_a_store(
        n_sessions=20, n_assets=6, include_era_absent=False, start_iso="2022-01-03"
    )
    r1_panel = _build_panel_arrays(n_sessions=64, n_assets=8, start_iso="2022-01-03", seed=81)
    rep = orch.run_rung1_engineering_gate(
        store=st_no_era,
        panel_pred=r1_panel["pred"],
        panel_y=r1_panel["y"],
        panel_bounds=r1_panel["bounds"],
        panel_aid=r1_panel["aid"],
        panel_day=r1_panel["day"],
    )
    assert rep.rung1_passed is True
    by_id = {c.check_id: c for c in rep.checks}
    assert "nonzero probe rejected=True" in by_id["CHK_09_ERA_ABSENT_MASK_HONESTY"].detail
    assert "non-vacuous FP32 round-trip" in by_id["CHK_12_CHECKPOINT_ROUNDTRIP_BIT_EXACT"].detail
    assert "post_param_diff=0.000e+00" in by_id["CHK_12_CHECKPOINT_ROUNDTRIP_BIT_EXACT"].detail


def test_p1_10_rung3_dataclass_invariants_and_multithreaded_oneshot_reveal_gate() -> None:
    """P1-10: Rung3 dataclasses fail closed on NaN/bf16/max_par=999; ModeB gate is thread-safe!"""
    # 1. Rung3SlotAssignment rejects bf16, MODE_B, and VRAM > 42 GiB
    with pytest.raises(PrecisionPolicyViolationError):
        Rung3SlotAssignment(
            slot_id=0,
            work_dir="slot0",
            datasets=("dataset_1926_unified",),
            families_or_stages=("F1",),
            winning_arms=("F1_ARM_B",),
            seeds=(42, 43, 44),
            allocated_sms=94,
            allocated_l2_mb=64,
            vram_cap_gib=42.0,
            est_peak_vram_gib=10.0,
            autosize_plans={},
            mps_active_thread_pct=50,
            vram_fraction=0.4375,
            session_store_mode="pinned_h2d",
            b9_enabled=True,
            data_mode="MODE_A_PRE2024",
            precision_policy="bf16",  # type: ignore[arg-type]
        )
    with pytest.raises(HardwareSchedulerViolationError):
        Rung3SlotAssignment(
            slot_id=0,
            work_dir="slot0",
            datasets=("dataset_1926_unified",),
            families_or_stages=("F1",),
            winning_arms=("F1_ARM_B",),
            seeds=(42, 43, 44),
            allocated_sms=94,
            allocated_l2_mb=64,
            vram_cap_gib=42.0,
            est_peak_vram_gib=999.0,
            autosize_plans={},
            mps_active_thread_pct=50,
            vram_fraction=0.4375,
            session_store_mode="pinned_h2d",
            b9_enabled=True,
            data_mode="MODE_A_PRE2024",
        )
    hw_full = get_hardware_profile("rtx_pro_6000_sm120")
    autosizer = V15EffectiveInfoAutoSizer()
    eff_info = autosizer.compute_effective_information(
        EffectiveInfoInputs(
            market=MarketId.US_EQ,
            horizon_session_counts={"H_O2O": (0, 6_000, 0), "H_1D": (0, 6_000, 0)},
            horizon_autocorrelations={"H_O2O": (0.03, 0.01)},
            cross_sectional_spectrum=np.concatenate([np.array([12.0, 4.0]), np.full(14, 0.5)]),
            spectrum_is_eigenvalues=True,
            modality_tristate_counts=(85, 5, 10),
        )
    )
    plan_f3 = autosizer.size_all_five_families(
        eff_info, hardware=hw_full, n_assets_peak=512, phys_dim=64
    )["F3"]
    bud_store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    bud_f3 = bud_store.estimate_slot_memory_budget(
        family_id="F3",
        width=plan_f3.width,
        depth=plan_f3.depth,
        param_count=plan_f3.param_budget,
        chunk_sessions=32,
        max_assets_per_session=512,
        feature_dim=64,
        gradient_checkpointing=True,
        hardware_target="rtx_pro_6000_sm120",
    )
    valid_slot = Rung3SlotAssignment(
        slot_id=0,
        work_dir="slot0",
        datasets=("dataset_1926_unified",),
        families_or_stages=("F3",),
        winning_arms=("F3_ARM_A",),
        seeds=(42, 43, 44),
        allocated_sms=94,
        allocated_l2_mb=64,
        vram_cap_gib=42.0,
        est_peak_vram_gib=10.0,
        autosize_plans={"F3_DS1": plan_f3},
        mps_active_thread_pct=50,
        vram_fraction=0.4375,
        session_store_mode="pinned_h2d",
        b9_enabled=True,
        data_mode="MODE_A_PRE2024",
    )
    # 2. Rung3WaveSpec rejects NaN combined_peak_vram_gib & sum mismatch!
    with pytest.raises(ValueError, match="finite"):
        Rung3WaveSpec(
            wave_id="W0",
            description="NaN wave",
            slots=(valid_slot,),
            combined_peak_vram_gib=float("nan"),
            combined_allocated_sms=94,
            data_mode="MODE_A_PRE2024",
            mode_b_sealed=True,
        )
    with pytest.raises(HardwareSchedulerViolationError, match="WAVE_VRAM_SUM_MISMATCH"):
        Rung3WaveSpec(
            wave_id="W0",
            description="Mismatch wave",
            slots=(valid_slot,),
            combined_peak_vram_gib=5.0,
            combined_allocated_sms=94,
            data_mode="MODE_A_PRE2024",
            mode_b_sealed=True,
        )
    valid_wave = Rung3WaveSpec(
        wave_id="W0",
        description="Valid wave",
        slots=(valid_slot,),
        combined_peak_vram_gib=10.0,
        combined_allocated_sms=94,
        data_mode="MODE_A_PRE2024",
        mode_b_sealed=True,
    )
    sm120 = HARDWARE_SPECS["sm_120"]
    bp = BlackwellProfile(
        target="sm_120",
        precision="fp32_strict",
        deterministic=True,
        session_store_mode="pinned_h2d",
        mps_enabled=False,
        vram_fraction_per_worker=0.4375,
        detected_device_name=sm120.name,
        detected_compute_capability=(12, 0),
        detected_vram_gb=sm120.vram_gb,
    )
    # 3. Rung3ExecutionSchedule rejects max_parallel_trainings=999
    with pytest.raises(HardwareSchedulerViolationError, match="HARD_MAX_PARALLEL_CAP_VIOLATION"):
        Rung3ExecutionSchedule(
            hardware_profile=hw_full,
            blackwell_profile=bp,
            max_parallel_trainings=999,
            max_vram_per_slot_gib=42.0,
            total_usable_vram_gib=84.0,
            max_sms_per_slot=94,
            datasets_scheduled=("dataset_1926_unified",),
            b9_high_density_enabled=True,
            rung2_verdict_sha256="a" * 64,
            approval_signature_sha256="b" * 64,
            approved_by="Gonzalo",
            autosize_ds1_by_family={"F3": plan_f3},
            autosize_ds2_by_family={"F3": plan_f3},
            slot_memory_budgets={"F3": bud_f3},
            waves=(valid_wave,),
            mode_b_sealed_during_training=True,
            precision_policy="strict_ieee_fp32",
            allow_tf32=False,
            autocast_enabled=False,
            schedule_sha256="c" * 64,
        )

    # 4. Multithreaded 1-shot race on ModeBOneShotRevealGate: strictly 1 succeeds, 7 fail!
    valid_sched = Rung3ExecutionSchedule(
        hardware_profile=hw_full,
        blackwell_profile=bp,
        max_parallel_trainings=1,
        max_vram_per_slot_gib=42.0,
        total_usable_vram_gib=84.0,
        max_sms_per_slot=94,
        datasets_scheduled=("dataset_1926_unified",),
        b9_high_density_enabled=True,
        rung2_verdict_sha256="a" * 64,
        approval_signature_sha256="b" * 64,
        approved_by="Gonzalo",
        autosize_ds1_by_family={"F3": plan_f3},
        autosize_ds2_by_family={"F3": plan_f3},
        slot_memory_budgets={"F3": bud_f3},
        waves=(valid_wave,),
        mode_b_sealed_during_training=True,
        precision_policy="strict_ieee_fp32",
        allow_tf32=False,
        autocast_enabled=False,
        schedule_sha256="c" * 64,
    )
    gate = ModeBOneShotRevealGate()
    s5 = _make_certified_stage5_receipt(n_cal_sessions=600)
    barrier = threading.Barrier(8)

    def _race(_i: int) -> bool:
        barrier.wait()
        try:
            gate.unlock_single_shot_reveal(
                stage5_receipt=s5,
                rung3_schedule=valid_sched,
                preopen_ledger_merkle_root="d" * 64,
                reveal_operator="Gonzalo",
            )
            return True
        except ModeBRevealSealError:
            return False

    with ThreadPoolExecutor(max_workers=8) as ex:
        outcomes = list(ex.map(_race, range(8)))
    assert sum(1 for ok in outcomes if ok) == 1
    assert sum(1 for ok in outcomes if not ok) == 7


def test_p2_1_and_p2_3_registry_bracket_counts_whitespace_validators_and_neg_zero_hash() -> None:
    """P2-1 & P2-3: Strict bracket counts, whitespace rejection, dtype check, -0.0 == +0.0 hash."""
    reg = CanonicalTournamentRegistry.build_canonical()
    # P2-1: Whitespace-padded family_id rejected
    with pytest.raises(ValueError, match="INVALID_FAMILY_ID"):
        assert_canonical_family_or_b1_control(" F1 ")
    # P2-1: Broken 44-arm bracket distribution {0:0, 1:14, 2:30, 3:0, 4:0, 5:0} rejected!
    b1_arms = []
    for a in reg.arms_in_bracket(1):
        d_b1 = {f.name: getattr(a, f.name) for f in a.__dataclass_fields__.values()}
        d_b1["control_reference_arm_id"] = None
        b1_arms.append(RivalDistinctionSpec(**d_b1))
    b2_arm = reg.arms_in_bracket(2)[0]
    broken_44 = list(b1_arms)
    for k in range(30):
        d = {f.name: getattr(b2_arm, f.name) for f in b2_arm.__dataclass_fields__.values()}
        d["arm_id"] = f"FAKE_PT_{k}"
        d["control_reference_arm_id"] = None
        broken_44.append(RivalDistinctionSpec(**d))
    with pytest.raises(ValueError, match="CANONICAL_BRACKET_COUNT_MISMATCH"):
        CanonicalTournamentRegistry(broken_44, enforce_canonical_k44=True)

    # P2-3: Non-floating arrays (str, complex128, int64) rejected by dtype validator
    for bad_arr in (
        np.array(["abc", "def"]),
        np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex128),
        np.array([1, 2, 3], dtype=np.int64),
    ):
        with pytest.raises(TypeError, match="floating-point"):
            _validate_module_dtype_and_array(bad_arr, "bad_arr")

    # P2-3: TrialLedger hashes +0.0 and -0.0 identically
    l_pos = TrialLedger(reg)
    l_neg = TrialLedger(reg)
    r_pos = np.array([0.0, 0.01, -0.01], dtype=np.float64)
    r_neg = np.array([-0.0, 0.01, -0.01], dtype=np.float64)
    e_pos = l_pos.record_trial(
        arm_id="B1_ARM_A", seeds=(42, 43, 44), net_returns_1x=r_pos, net_returns_2x=r_pos
    )
    e_neg = l_neg.record_trial(
        arm_id="B1_ARM_A", seeds=(42, 43, 44), net_returns_1x=r_neg, net_returns_2x=r_neg
    )
    assert e_pos.net_returns_1x_sha256 == e_neg.net_returns_1x_sha256
    assert l_pos.ledger_digest() == l_neg.ledger_digest()

    # P2-3: Pre-1926 epoch day rejected fail-closed!
    from mars_titan.v15.tier_b.tournament_rung123_runner import _assert_mode_a_epoch_days

    with pytest.raises(ValueError, match="INVALID_EPOCH_DAY"):
        _assert_mode_a_epoch_days(
            np.array([-999_999_999], dtype=np.int64), data_mode=DataMode.MODE_A_PRE2024
        )


def test_p1_9_b7_quality_gates_pt_c_vs_pt_b_sft_c_mpiw_and_rl_seed44_gate() -> None:
    """P1-9 & P0-5: Verify PICP_90 gate, PT-Arm C vs B, SFT-Arm C MPIW, & RL seed-44 exact gate."""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=20, n_assets=6, start_iso="2022-01-03")
    r1_panel = _build_panel_arrays(n_sessions=64, n_assets=8, start_iso="2022-01-03", seed=91)
    assert (
        orch.run_rung1_engineering_gate(
            store=r1_store,
            panel_pred=r1_panel["pred"],
            panel_y=r1_panel["y"],
            panel_bounds=r1_panel["bounds"],
            panel_aid=r1_panel["aid"],
            panel_day=r1_panel["day"],
        ).rung1_passed
        is True
    )

    all_44 = {
        a.arm_id: a
        for a in _build_full_44_arm_inputs(orch.registry, n_sessions=1008, n_assets=8, seed=91)
    }

    def _clone(arm_id: str, **ov: Any) -> ArmTournamentInput:
        src = all_44[arm_id]
        d = {f.name: getattr(src, f.name) for f in src.__dataclass_fields__.values()}
        d.update(ov)
        return ArmTournamentInput(**d)

    # 1. Corrupt F1_ARM_B quantiles so picp_90 collapses (~0.50 << 0.87) -> FAIL_PICP_90_CALIBRATION
    f1b = all_44["F1_ARM_B"]
    assert f1b.q is not None
    bad_q = f1b.pred[:, None] + 0.0005 * (f1b.q - f1b.pred[:, None])
    f1b_bad_picp = _clone("F1_ARM_B", q=bad_q)

    # 2. PT_ARM_C__F3 beats PT_ARM_A__F3 but is WORSE than Bracket-1 PT-Arm B F3_ARM_A -> killed!
    f3a = all_44["F3_ARM_A"]
    pt_a_f3 = _clone(
        "PT_ARM_A__F3",
        net_returns_1x_by_seed={s: v * 0.80 for s, v in f3a.net_returns_1x_by_seed.items()},
        net_returns_2x_by_seed={s: v * 0.80 for s, v in f3a.net_returns_2x_by_seed.items()},
        crps_by_session=np.full(1008, 0.0078, dtype=np.float64),
    )
    pt_c_f3 = _clone(
        "PT_ARM_C__F3",
        net_returns_1x_by_seed={s: v * 0.90 for s, v in f3a.net_returns_1x_by_seed.items()},
        net_returns_2x_by_seed={s: v * 0.90 for s, v in f3a.net_returns_2x_by_seed.items()},
        crps_by_session=np.full(1008, 0.0070, dtype=np.float64),  # better than PT-A, worse than B!
    )

    # 3. SFT_ARM_C__TOP_SINGLE beats Sharpe & CRPS but fails 3% MPIW-90 tightening -> killed!
    sft_c = _clone(
        "SFT_ARM_C__TOP_SINGLE",
        net_returns_1x_by_seed={s: v + 0.0004 for s, v in f3a.net_returns_1x_by_seed.items()},
        net_returns_2x_by_seed={s: v + 0.0004 for s, v in f3a.net_returns_2x_by_seed.items()},
        crps_by_session=np.full(1008, 0.0058, dtype=np.float64),
        mpiw_90=0.055,  # control mpiw_90 is ~0.0554 -> only ~0.7% tightening (< 3.0% required!)
    )

    # 4. RL_ARM_B__F5_ARM_B beats host F5_ARM_B on seeds 42 & 43, but LOSES on seed 44!
    f5b = all_44["F5_ARM_B"]
    rl_s1 = {
        42: f5b.net_returns_1x_by_seed[42] + 0.0004,
        43: f5b.net_returns_1x_by_seed[43] + 0.0004,
        44: f5b.net_returns_1x_by_seed[44] - 0.0003,
    }
    rl_s2 = {
        42: f5b.net_returns_2x_by_seed[42] + 0.0004,
        43: f5b.net_returns_2x_by_seed[43] + 0.0004,
        44: f5b.net_returns_2x_by_seed[44] - 0.0003,
    }
    rl_b_f5b = _clone(
        "RL_ARM_B__F5_ARM_B",
        net_returns_1x_by_seed=rl_s1,
        net_returns_2x_by_seed=rl_s2,
        crps_by_session=f5b.crps_by_session,
        turnover_mean=f5b.turnover_mean,
        max_drawdown=f5b.max_drawdown,
        sim_shortfall_bps=f5b.sim_shortfall_bps,
    )

    subset = [
        all_44["B1_ARM_A"],
        all_44["B1_ARM_B"],
        f1b_bad_picp,
        f3a,
        pt_a_f3,
        pt_c_f3,
        sft_c,
        f5b,
        rl_b_f5b,
    ]
    verdict = orch.run_rung2_tournament(
        arm_inputs=subset,
        config=Rung2StatisticalConfig(min_sessions=1000, n_bootstrap=100),
        require_all_preregistered_arms=False,
    )
    recs = {r.arm_id: r for r in verdict.arm_records}
    assert not recs["F1_ARM_B"].survived
    assert any("FAIL_PICP_90_CALIBRATION" in kr for kr in recs["F1_ARM_B"].kill_reasons)
    assert not recs["PT_ARM_C__F3"].survived
    assert any("PT_C_FAILED_TO_BEAT_PT_ARM_B" in kr for kr in recs["PT_ARM_C__F3"].kill_reasons)
    assert not recs["SFT_ARM_C__TOP_SINGLE"].survived
    assert any(
        "SFT_C_INSUFFICIENT_MPIW_TIGHTENING" in kr
        for kr in recs["SFT_ARM_C__TOP_SINGLE"].kill_reasons
    )
    assert not recs["RL_ARM_B__F5_ARM_B"].survived
    assert "RL_GATE1_FAIL_SEED_44_SHARPE_1X" in recs["RL_ARM_B__F5_ARM_B"].kill_reasons
    assert "RL_GATE2_FAIL_SEED_44_SHARPE_2X" in recs["RL_ARM_B__F5_ARM_B"].kill_reasons
    assert verdict.stage4_rl_promoted is False
    assert verdict.deployed_stage == "STAGE_3_FROZEN_DFL"


# ---------------------------------------------------------------------------
# 6. Deterministic Hypothesis Property-Based Suites (derandomize=True, #1694)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    scale_exp=st.integers(min_value=-30, max_value=30),
    n_blocks=st.sampled_from([4, 6, 8, 10]),
    embargo=st.integers(min_value=5, max_value=10),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_cscv_pbo_bounds_and_positive_scale_invariance(
    scale_exp: int, n_blocks: int, embargo: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    # Two-sided embargo (P1-7): every interior OOS block loses 2*embargo rows!
    n_obs = n_blocks * (14 + 2 * embargo)
    mat = rng.normal(0.0, 0.01, size=(n_obs, 6))
    mat[:, 0] += 0.0025  # genuine positive drift column
    res_base = compute_cscv_pbo_fp64(mat, n_blocks=n_blocks, embargo_sessions=embargo)
    res_scaled = compute_cscv_pbo_fp64(
        mat * math.ldexp(1.0, scale_exp), n_blocks=n_blocks, embargo_sessions=embargo
    )
    assert 0.0 <= res_base.pbo <= 1.0
    assert res_base.n_splits == math.comb(n_blocks, n_blocks // 2)
    assert res_base.pbo == res_scaled.pbo
    assert abs(res_base.median_logit - res_scaled.median_logit) <= 1e-12


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    shock_mult=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    shock_add=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    cut_session=st.integers(min_value=1, max_value=10),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_zero_copy_store_exact_fm8_and_prefix_invariance(
    shock_mult: float, shock_add: float, cut_session: int, seed: int
) -> None:
    n_sess, n_assets, n_feat = 14, 6, 4
    rng = np.random.default_rng(seed)
    n_rows = n_sess * n_assets
    t0 = _iso_ts_ns("2021-06-01")
    feats = rng.normal(0.0, 1.0, size=(n_rows, n_feat)).astype(np.float32)
    uid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sess)
    sess = np.repeat(np.arange(n_sess, dtype=np.int64), n_assets)
    dec = np.repeat(t0 + np.arange(n_sess, dtype=np.int64) * NS_PER_DAY, n_assets)
    asset_pos = np.tile(np.arange(n_assets), n_sess)
    mkt = np.where(asset_pos < 3, int(MarketId.US_EQ), int(MarketId.CRYPTO_24X7)).astype(np.int64)
    inst = np.where(
        asset_pos < 3, int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.CRYPTO_PERP)
    ).astype(np.int64)

    store_a = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    store_a.append_session_arrays(
        features=feats,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        session_id=sess,
        decision_ts_ns=dec,
    )

    # Shock strictly CRYPTO partition AND future US rows (> cut_session)
    cut_ts = t0 + cut_session * NS_PER_DAY
    shocked = feats.copy()
    foreign_or_future = (mkt != int(MarketId.US_EQ)) | (dec > cut_ts)
    shocked[foreign_or_future] = shocked[foreign_or_future] * np.float32(shock_mult) + np.float32(
        shock_add
    )
    if not bool(np.all(np.isfinite(shocked))):
        return

    store_b = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    store_b.append_session_arrays(
        features=shocked,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        session_id=sess,
        decision_ts_ns=dec,
    )

    # Non-vacuousness check (P2-6): when shock modifies foreign/future bytes, full hash differs!
    if not np.array_equal(feats, shocked):
        assert store_a.partition_content_sha256() != store_b.partition_content_sha256()
    # US_EQ (fm8=_US_FM8) prefix (<= cut_ts) MUST have exact 0.000e+00 drift!
    h_a = store_a.partition_content_sha256(fm8_code=_US_FM8, max_decision_ts_ns=cut_ts)
    h_b = store_b.partition_content_sha256(fm8_code=_US_FM8, max_decision_ts_ns=cut_ts)
    assert h_a == h_b


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    dec_days_before_1970=st.integers(min_value=1, max_value=10_000),
    lead_days=st.integers(min_value=1, max_value=10_000),
)
def test_prop_pre1970_unmatured_labels_never_leak(
    dec_days_before_1970: int, lead_days: int
) -> None:
    """P0-3 Property: No unmatured pre-1970 label (including ts == 0 = 1970-01-01Z!) ever leaks."""
    dec_ts = -dec_days_before_1970 * NS_PER_DAY
    # Explicitly hit ts == 0 whenever lead_days == dec_days_before_1970
    lbl_ts = min(SEAL_CUTOFF_TS_NS - NS_PER_DAY, dec_ts + lead_days * NS_PER_DAY)
    assert lbl_ts > dec_ts
    st_1926 = ZeroCopySessionStore(UnifiedDatasetId.DATASET_1926_UNIFIED)
    st_1926.append_session_arrays(
        features=np.array([[1.0, 2.0]], dtype=np.float32),
        asset_uid=np.array([1], dtype=np.int64),
        market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([dec_ts], dtype=np.int64),
        label_avail_ts_ns=np.array([lbl_ts], dtype=np.int64),
        targets=np.array([0.42], dtype=np.float32),
    )
    chunks = list(
        st_1926.iter_double_buffered_chunks(
            chunk_sessions=4, max_decision_ts_ns=dec_ts, require_matured_labels=True
        )
    )
    assert len(chunks) == 0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    width=st.sampled_from([128, 256, 512, 768, 1024, 1280, 2048]),
    depth=st.integers(min_value=1, max_value=16),
    chunk_sessions=st.sampled_from([8, 16, 32, 64, 128]),
    max_assets=st.sampled_from([256, 1000, 3000, 5300]),
    grad_ckpt=st.booleans(),
)
def test_prop_vram_budget_never_underestimates_physical_fp32_activations(
    width: int, depth: int, chunk_sessions: int, max_assets: int, grad_ckpt: bool
) -> None:
    """P1-3 Property: Estimated activations ALWAYS >= single-tensor FP32 layer footprint!"""
    st_v = ZeroCopySessionStore(UnifiedDatasetId.DATASET_2000_UNIFIED)
    bud = st_v.estimate_slot_memory_budget(
        family_id="F3",
        width=width,
        depth=depth,
        param_count=50_000_000,
        chunk_sessions=chunk_sessions,
        max_assets_per_session=max_assets,
        feature_dim=256,
        gradient_checkpointing=grad_ckpt,
        hardware_target="rtx_pro_6000_sm120",
    )
    min_phys_gib = (
        float(chunk_sessions * max_assets * width * depth * 4)
        * (0.547 if grad_ckpt else 1.0)
        / float(1024**3)
    )
    assert bud.activations_and_loss_gib >= min_phys_gib
    assert bud.within_hard_cap_42gib == (bud.slot_peak_vram_gib <= 42.0)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(reported_k=st.integers(min_value=1, max_value=100))
def test_prop_trial_ledger_forbids_all_post_hoc_k_shrinkage(reported_k: int) -> None:
    reg = CanonicalTournamentRegistry.build_canonical()
    ledger = TrialLedger(reg)
    if reported_k < CANONICAL_K_TRIALS:
        with pytest.raises(TrialLedgerViolationError, match="POST_HOC_K_SHRINKAGE_FORBIDDEN"):
            ledger.assert_honest_k_denominator(reported_k)
    else:
        assert ledger.assert_honest_k_denominator(reported_k) == reported_k


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    bad_parallel=st.one_of(
        st.integers(min_value=-10, max_value=0), st.integers(min_value=3, max_value=64)
    )
)
def test_prop_max_parallel_hard_cap_always_fails_closed(bad_parallel: int) -> None:
    reg = CanonicalTournamentRegistry.build_canonical()
    with pytest.raises(HardwareSchedulerViolationError, match="HARD_MAX_PARALLEL_CAP_VIOLATION"):
        UserApprovalReceipt(
            rung2_verdict_sha256="a" * 64,
            registry_digest=reg.registry_digest,
            approved_by="Gonzalo",
            max_parallel_slots=bad_parallel,
            approved_at_utc_iso="2026-12-06T00:00:00Z",
            approval_nonce="n1",
            approval_signature_sha256="b" * 64,
        )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(offset_ns=st.integers(min_value=0, max_value=10 * 365 * NS_PER_DAY))
def test_prop_mode_a_store_rejects_all_mode_b_timestamps(offset_ns: int) -> None:
    store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    with pytest.raises(SealViolationError):
        store.append_session_arrays(
            features=np.zeros((2, 3), dtype=np.float32),
            asset_uid=np.array([1, 2], dtype=np.int64),
            market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=np.zeros(2, dtype=np.int64),
            decision_ts_ns=np.array(
                [_iso_ts_ns("2022-01-03"), SEAL_CUTOFF_TS_NS + offset_ns], dtype=np.int64
            ),
        )


# ---------------------------------------------------------------------------
# Pass-3 Independent Audit Remediation Tests (P1-A..P1-D & P2-A..P2-C)
# ---------------------------------------------------------------------------


def _clone_arm_input(src: ArmTournamentInput, **overrides: Any) -> ArmTournamentInput:
    fields = {f.name: getattr(src, f.name) for f in src.__dataclass_fields__.values()}
    fields.update(overrides)
    return ArmTournamentInput(**fields)


def _make_rung1_passed_orchestrator(*, seed: int = 300) -> ThreeRungCampaignOrchestrator:
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    r1_store = _build_mode_a_store(n_sessions=16, n_assets=6, start_iso="2022-01-03", seed=seed)
    r1_panel = _build_panel_arrays(n_sessions=64, n_assets=8, start_iso="2022-01-03", seed=seed)
    rep = orch.run_rung1_engineering_gate(
        store=r1_store,
        panel_pred=r1_panel["pred"],
        panel_y=r1_panel["y"],
        panel_bounds=r1_panel["bounds"],
        panel_aid=r1_panel["aid"],
        panel_day=r1_panel["day"],
    )
    assert rep.rung1_passed is True
    return orch


def test_p1_a_arm_input_nan_scalars_and_nan_quantiles_fail_closed() -> None:
    """P1-A: NaN RL scalars fail closed at init & runtime; NaN q fails without IndexError."""
    panel = _build_panel_arrays(n_sessions=16, n_assets=4, start_iso="2022-01-03", seed=301)
    r_seed = {s: np.zeros(16, dtype=np.float64) for s in (42, 43, 44)}
    base_kwargs: dict[str, Any] = {
        "arm_id": "RL_ARM_B__F5_ARM_B",
        "market": MarketId.US_EQ,
        "pred": panel["pred"],
        "y": panel["y"],
        "bounds": panel["bounds"],
        "aid": panel["aid"],
        "day": panel["day"],
        "net_returns_1x_by_seed": r_seed,
        "net_returns_2x_by_seed": r_seed,
    }
    for fld in ("turnover_mean", "max_drawdown", "sim_shortfall_bps", "mpiw_90"):
        for bad_val in (float("nan"), float("inf"), -0.01):
            with pytest.raises(ValueError, match=fld):
                ArmTournamentInput(**{**base_kwargs, fld: bad_val})
        with pytest.raises(TypeError, match=fld):
            ArmTournamentInput(**{**base_kwargs, fld: True})  # type: ignore[dict-item]

    # Direct _run_exact_mcs rejects non-finite losses fail-closed (never IndexError!)
    bad_mat = np.ones((40, 2), dtype=np.float64)
    bad_mat[3, 1] = float("nan")
    with pytest.raises(ValueError, match="MCS_NON_FINITE_LOSSES"):
        _run_exact_mcs(bad_mat, alpha=0.10, block_length=5, replicates=40, seed=7)

    # Full Rung-2 runtime: NaN in inp.q with crps_by_session=None -> ValueError, NOT IndexError!
    orch = _make_rung1_passed_orchestrator(seed=302)
    reg = orch.registry
    subset_full = _build_full_44_arm_inputs(reg, n_sessions=1008, n_assets=8, seed=302)
    by_id = {x.arm_id: x for x in subset_full}
    q_nan = np.array(by_id["F3_ARM_A"].q, copy=True)
    q_nan[0, 0] = float("nan")
    sub_nan_q = [
        by_id["B1_ARM_A"],
        by_id["B1_ARM_B"],
        _clone_arm_input(by_id["F3_ARM_A"], q=q_nan, crps_by_session=None),
    ]
    with pytest.raises(ValueError, match="NON_FINITE_QUANTILES"):
        orch.run_rung2_tournament(
            arm_inputs=sub_nan_q,
            config=Rung2StatisticalConfig(n_bootstrap=60),
            require_all_preregistered_arms=False,
        )

    # Incomplete quantile spec (q provided without quantile_levels) fails closed!
    sub_inc_q = [
        by_id["B1_ARM_A"],
        by_id["B1_ARM_B"],
        _clone_arm_input(by_id["F3_ARM_A"], quantile_levels=None),
    ]
    with pytest.raises(ValueError, match="QUANTILE_SPEC_INCOMPLETE"):
        orch.run_rung2_tournament(
            arm_inputs=sub_inc_q,
            config=Rung2StatisticalConfig(n_bootstrap=60),
            require_all_preregistered_arms=False,
        )

    # Post-init object.__setattr__ NaN tampering on turnover_mean still caught defensively!
    tampered_rl = _clone_arm_input(by_id["RL_ARM_B__F5_ARM_B"])
    object.__setattr__(tampered_rl, "turnover_mean", float("nan"))
    with pytest.raises(ValueError, match="turnover_mean"):
        orch.run_rung2_tournament(
            arm_inputs=[by_id["B1_ARM_A"], by_id["B1_ARM_B"], tampered_rl],
            config=Rung2StatisticalConfig(n_bootstrap=60),
            require_all_preregistered_arms=False,
        )


def test_p1_b_rung1_chk09_passes_on_pre2000_dataset_1926_unified() -> None:
    """P1-B: Rung-1 CHK_09 negative probe binds store.dataset_id and passes on 1929/1973 DS1."""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    for start_iso, seed in (("1929-09-03", 311), ("1973-01-02", 312)):
        ds1_store = _build_mode_a_store(
            dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
            n_sessions=24,
            n_assets=6,
            include_era_absent=True,
            start_iso=start_iso,
            seed=seed,
        )
        panel = _build_panel_arrays(n_sessions=64, n_assets=8, start_iso=start_iso, seed=seed)
        rep = orch.run_rung1_engineering_gate(
            store=ds1_store,
            panel_pred=panel["pred"],
            panel_y=panel["y"],
            panel_bounds=panel["bounds"],
            panel_aid=panel["aid"],
            panel_day=panel["day"],
        )
        assert rep.rung1_passed is True, [c for c in rep.checks if not c.passed]
        chk9 = {c.check_id: c for c in rep.checks}["CHK_09_ERA_ABSENT_MASK_HONESTY"]
        assert chk9.passed is True
        assert "nonzero probe rejected=True" in chk9.detail


def test_p1_c_rung3_schedule_slot_and_mode_b_reveal_strict_boundaries() -> None:
    """P1-C: Reject BF16 BlackwellProfile, None plans, spoofed Stage-5 cells/gaps & killed F3."""
    hw_full = get_hardware_profile("rtx_pro_6000_sm120")
    sm120 = HARDWARE_SPECS["sm_120"]
    autosizer = V15EffectiveInfoAutoSizer()
    eff_info = autosizer.compute_effective_information(
        EffectiveInfoInputs(
            market=MarketId.US_EQ,
            horizon_session_counts={"H_O2O": (0, 6_000, 0)},
            horizon_autocorrelations={"H_O2O": (0.03, 0.01)},
            cross_sectional_spectrum=np.concatenate([np.array([12.0, 4.0]), np.full(14, 0.5)]),
            spectrum_is_eigenvalues=True,
            modality_tristate_counts=(85, 5, 10),
        )
    )
    plans_5 = autosizer.size_all_five_families(
        eff_info, hardware=hw_full, n_assets_peak=512, phys_dim=64
    )
    plan_f3 = plans_5["F3"]
    plan_f5 = plans_5["F5"]
    bud_store = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    bud_f3 = bud_store.estimate_slot_memory_budget(
        family_id="F3",
        width=plan_f3.width,
        depth=plan_f3.depth,
        param_count=plan_f3.param_budget,
        chunk_sessions=32,
        max_assets_per_session=512,
        feature_dim=64,
        gradient_checkpointing=True,
        hardware_target="rtx_pro_6000_sm120",
    )
    bud_f5 = bud_store.estimate_slot_memory_budget(
        family_id="F5",
        width=plan_f5.width,
        depth=plan_f5.depth,
        param_count=plan_f5.param_budget,
        chunk_sessions=32,
        max_assets_per_session=512,
        feature_dim=64,
        gradient_checkpointing=True,
        hardware_target="rtx_pro_6000_sm120",
    )

    # 1. Rung3SlotAssignment rejects non-FamilyAutoSizePlan & BF16 plan
    with pytest.raises(TypeError, match="FamilyAutoSizePlan"):
        Rung3SlotAssignment(
            slot_id=0,
            work_dir="slot0",
            datasets=("dataset_1926_unified",),
            families_or_stages=("F3",),
            winning_arms=("F3_ARM_A",),
            seeds=(42, 43, 44),
            allocated_sms=94,
            allocated_l2_mb=64,
            vram_cap_gib=42.0,
            est_peak_vram_gib=10.0,
            autosize_plans={"bad": "not_a_plan"},  # type: ignore[dict-item]
            mps_active_thread_pct=50,
            vram_fraction=0.4375,
            session_store_mode="pinned_h2d",
            b9_enabled=True,
            data_mode="MODE_A_PRE2024",
        )
    bad_plan_f3 = FamilyAutoSizePlan(
        **{
            **{f.name: getattr(plan_f3, f.name) for f in plan_f3.__dataclass_fields__.values()},
            "precision_policy": "bf16",  # type: ignore[dict-item]
        }
    )
    with pytest.raises(PrecisionPolicyViolationError):
        Rung3SlotAssignment(
            slot_id=0,
            work_dir="slot0",
            datasets=("dataset_1926_unified",),
            families_or_stages=("F3",),
            winning_arms=("F3_ARM_A",),
            seeds=(42, 43, 44),
            allocated_sms=94,
            allocated_l2_mb=64,
            vram_cap_gib=42.0,
            est_peak_vram_gib=10.0,
            autosize_plans={"F3_DS1": bad_plan_f3},
            mps_active_thread_pct=50,
            vram_fraction=0.4375,
            session_store_mode="pinned_h2d",
            b9_enabled=True,
            data_mode="MODE_A_PRE2024",
        )

    valid_slot_f3 = Rung3SlotAssignment(
        slot_id=0,
        work_dir="slot0",
        datasets=("dataset_1926_unified",),
        families_or_stages=("F3",),
        winning_arms=("F3_ARM_A",),
        seeds=(42, 43, 44),
        allocated_sms=94,
        allocated_l2_mb=64,
        vram_cap_gib=42.0,
        est_peak_vram_gib=10.0,
        autosize_plans={"F3_DS1": plan_f3},
        mps_active_thread_pct=50,
        vram_fraction=0.4375,
        session_store_mode="pinned_h2d",
        b9_enabled=True,
        data_mode="MODE_A_PRE2024",
    )
    valid_wave_f3 = Rung3WaveSpec(
        wave_id="W0",
        description="Valid F3 wave",
        slots=(valid_slot_f3,),
        combined_peak_vram_gib=10.0,
        combined_allocated_sms=94,
        data_mode="MODE_A_PRE2024",
        mode_b_sealed=True,
    )
    bp_fp32 = BlackwellProfile(
        target="sm_120",
        precision="fp32_strict",
        deterministic=True,
        session_store_mode="pinned_h2d",
        mps_enabled=False,
        vram_fraction_per_worker=0.4375,
        detected_device_name=sm120.name,
        detected_compute_capability=(12, 0),
        detected_vram_gb=sm120.vram_gb,
    )
    sched_kwargs: dict[str, Any] = {
        "hardware_profile": hw_full,
        "blackwell_profile": bp_fp32,
        "max_parallel_trainings": 1,
        "max_vram_per_slot_gib": 42.0,
        "total_usable_vram_gib": 84.0,
        "max_sms_per_slot": 94,
        "datasets_scheduled": ("dataset_1926_unified",),
        "b9_high_density_enabled": True,
        "rung2_verdict_sha256": "a" * 64,
        "approval_signature_sha256": "b" * 64,
        "approved_by": "Gonzalo",
        "autosize_ds1_by_family": {"F3": plan_f3},
        "autosize_ds2_by_family": {"F3": plan_f3},
        "slot_memory_budgets": {"F3": bud_f3},
        "waves": (valid_wave_f3,),
        "mode_b_sealed_during_training": True,
        "precision_policy": "strict_ieee_fp32",
        "allow_tf32": False,
        "autocast_enabled": False,
        "schedule_sha256": "c" * 64,
    }

    # 2. Rung3ExecutionSchedule rejects BF16 & TF32 BlackwellProfile (#1934)!
    for bad_prec in ("bf16", "tf32"):
        bp_bad = BlackwellProfile(
            target="sm_120",
            precision=bad_prec,  # type: ignore[arg-type]
            deterministic=True,
            session_store_mode="pinned_h2d",
            mps_enabled=False,
            vram_fraction_per_worker=0.4375,
            detected_device_name=sm120.name,
            detected_compute_capability=(12, 0),
            detected_vram_gb=sm120.vram_gb,
        )
        with pytest.raises(PrecisionPolicyViolationError, match="blackwell_profile"):
            Rung3ExecutionSchedule(**{**sched_kwargs, "blackwell_profile": bp_bad})

    # 3. Rung3ExecutionSchedule rejects None plans & empty/mismatched slot_memory_budgets
    with pytest.raises(TypeError, match="FamilyAutoSizePlan"):
        Rung3ExecutionSchedule(**{**sched_kwargs, "autosize_ds1_by_family": {"F3": None}})
    with pytest.raises(ValueError, match="slot_memory_budgets"):
        Rung3ExecutionSchedule(**{**sched_kwargs, "slot_memory_budgets": {}})
    with pytest.raises(ValueError, match="family_id"):
        Rung3ExecutionSchedule(**{**sched_kwargs, "autosize_ds1_by_family": {"F3": plan_f5}})

    valid_sched = Rung3ExecutionSchedule(**sched_kwargs)
    valid_s5 = _make_certified_stage5_receipt(n_cal_sessions=600, winner_family_id="F3")
    real_cert_cell = next(c for c in valid_s5.calibration_cells if c.certified)
    gate = ModeBOneShotRevealGate()

    # 4. ModeBOneShotRevealGate rejects SimpleNamespace(certified=True)
    spoof_ns = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "calibration_cells": (SimpleNamespace(certified=True),),  # type: ignore[dict-item]
            "n_certified_cells": 1,
            "n_uncertified_abstain_cells": 0,
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_INVALID_CALIBRATION_CELL"):
        gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_ns,
            rung3_schedule=valid_sched,
            preopen_ledger_merkle_root="d" * 64,
            reveal_operator="Attacker",
        )

    # 5. Rejects Stage5CalibrationCellReceipt with status mismatch or insufficient blocks
    bad_status_cell = Stage5CalibrationCellReceipt(
        **{
            **{
                f.name: getattr(real_cert_cell, f.name)
                for f in real_cert_cell.__dataclass_fields__.values()
            },
            "certification_status": "UNCERTIFIED_ABSTAIN",
        }
    )
    spoof_status = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "calibration_cells": (bad_status_cell,),
            "n_certified_cells": 1,
            "n_uncertified_abstain_cells": 0,
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_CELL_CERTIFICATION_MISMATCH"):
        gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_status,
            rung3_schedule=valid_sched,
            preopen_ledger_merkle_root="d" * 64,
            reveal_operator="Attacker",
        )
    bad_blk_cell = Stage5CalibrationCellReceipt(
        **{
            **{
                f.name: getattr(real_cert_cell, f.name)
                for f in real_cert_cell.__dataclass_fields__.values()
            },
            "blocks_available": real_cert_cell.blocks_required - 1,
        }
    )
    spoof_blk = Stage5GateReceipt(
        **{
            **{f.name: getattr(valid_s5, f.name) for f in valid_s5.__dataclass_fields__.values()},
            "calibration_cells": (bad_blk_cell,),
            "n_certified_cells": 1,
            "n_uncertified_abstain_cells": 0,
        }
    )
    with pytest.raises(ModeBRevealSealError, match="STAGE5_CELL_CERTIFICATION_MISMATCH"):
        gate.unlock_single_shot_reveal(
            stage5_receipt=spoof_blk,
            rung3_schedule=valid_sched,
            preopen_ledger_merkle_root="d" * 64,
            reveal_operator="Attacker",
        )

    # 6. Rejects cal_gap < 5 and ev_gap < 5
    for gap_field in ("cal_gap_sessions_after_prior_exit", "ev_gap_sessions_after_cal_exit"):
        spoof_gap = Stage5GateReceipt(
            **{
                **{
                    f.name: getattr(valid_s5, f.name)
                    for f in valid_s5.__dataclass_fields__.values()
                },
                gap_field: 0,
            }
        )
        with pytest.raises(ModeBRevealSealError, match="STAGE5_GAP_VIOLATION"):
            gate.unlock_single_shot_reveal(
                stage5_receipt=spoof_gap,
                rung3_schedule=valid_sched,
                preopen_ledger_merkle_root="d" * 64,
                reveal_operator="Attacker",
            )

    # 7. Rejects unlocking Mode B when winner F3 was KILLED to B1_ARM_A / B1_ARM_B fallback!
    for fallback_arm in ("B1_ARM_A", "B1_ARM_B"):
        killed_slot = Rung3SlotAssignment(
            slot_id=0,
            work_dir="slot0",
            datasets=("dataset_1926_unified",),
            families_or_stages=("F3",),
            winning_arms=(fallback_arm, "SFT-Arm A", "OPT-Arm B"),
            seeds=(42, 43, 44),
            allocated_sms=0,
            allocated_l2_mb=0,
            vram_cap_gib=42.0,
            est_peak_vram_gib=0.0,
            autosize_plans={},
            mps_active_thread_pct=50,
            vram_fraction=0.4375,
            session_store_mode="pinned_h2d",
            b9_enabled=True,
            data_mode="MODE_A_PRE2024",
        )
        killed_wave = Rung3WaveSpec(
            wave_id="R3-P1",
            description="Killed F3 fallback wave",
            slots=(killed_slot,),
            combined_peak_vram_gib=0.0,
            combined_allocated_sms=0,
            data_mode="MODE_A_PRE2024",
            mode_b_sealed=True,
        )
        killed_sched = Rung3ExecutionSchedule(**{**sched_kwargs, "waves": (killed_wave,)})
        with pytest.raises(ModeBRevealSealError, match="STAGE5_WINNER_KILLED_IN_RUNG3_SCHEDULE"):
            gate.unlock_single_shot_reveal(
                stage5_receipt=valid_s5,
                rung3_schedule=killed_sched,
                preopen_ledger_merkle_root="d" * 64,
                reveal_operator="Attacker",
            )

    # 8. Lawful zero-trunk F5_ARM_C control (0.0 GiB) for winner_family_id='F5' IS permitted!
    f5c_slot = Rung3SlotAssignment(
        slot_id=0,
        work_dir="slot0",
        datasets=("dataset_1926_unified",),
        families_or_stages=("F5",),
        winning_arms=("F5_ARM_C", "SFT-Arm A", "OPT-Arm B"),
        seeds=(42, 43, 44),
        allocated_sms=0,
        allocated_l2_mb=0,
        vram_cap_gib=42.0,
        est_peak_vram_gib=0.0,
        autosize_plans={},
        mps_active_thread_pct=50,
        vram_fraction=0.4375,
        session_store_mode="pinned_h2d",
        b9_enabled=True,
        data_mode="MODE_A_PRE2024",
    )
    f5c_wave = Rung3WaveSpec(
        wave_id="R3-P2",
        description="Lawful F5_ARM_C zero-trunk wave",
        slots=(f5c_slot,),
        combined_peak_vram_gib=0.0,
        combined_allocated_sms=0,
        data_mode="MODE_A_PRE2024",
        mode_b_sealed=True,
    )
    f5c_sched = Rung3ExecutionSchedule(
        **{
            **sched_kwargs,
            "autosize_ds1_by_family": {"F5": plan_f5},
            "autosize_ds2_by_family": {"F5": plan_f5},
            "slot_memory_budgets": {"F5": bud_f5},
            "waves": (f5c_wave,),
        }
    )
    s5_f5 = _make_certified_stage5_receipt(n_cal_sessions=600, winner_family_id="F5")
    tok_f5 = gate.unlock_single_shot_reveal(
        stage5_receipt=s5_f5,
        rung3_schedule=f5c_sched,
        preopen_ledger_merkle_root="d" * 64,
        reveal_operator="Gonzalo",
    )
    assert tok_f5.winner_family_id == "F5"
    assert gate.verify_token(tok_f5) is True


def test_p1_d_sft_arm_c_omitted_quantiles_and_mpiw_fail_closed() -> None:
    """P1-D: Omitting q/quantile_levels/mpiw_90 on SFT-Arm C MUST fail closed (never win B3)."""
    orch = _make_rung1_passed_orchestrator(seed=321)
    inputs = _build_full_44_arm_inputs(orch.registry, n_sessions=1008, n_assets=8, seed=321)
    by_id = {x.arm_id: x for x in inputs}
    # Give SFT_ARM_C__TOP_SINGLE superior Sharpe & lower CRPS_mix, but omit q / mpiw_90!
    ctrl_f3 = by_id["F3_ARM_A"]
    rng = np.random.default_rng(322)
    strong_r1 = {
        s: ctrl_f3.net_returns_1x_by_seed[s] + 0.0005 + rng.normal(0.0, 1e-4, 1008)
        for s in (42, 43, 44)
    }
    strong_r2 = {
        s: ctrl_f3.net_returns_2x_by_seed[s] + 0.0005 + rng.normal(0.0, 1e-4, 1008)
        for s in (42, 43, 44)
    }
    low_crps = np.full(1008, 0.004, dtype=np.float64) + rng.uniform(0.0, 1e-4, 1008)
    sft_c_omitted = _clone_arm_input(
        by_id["SFT_ARM_C__TOP_SINGLE"],
        q=None,
        quantile_levels=None,
        mpiw_90=None,
        crps_by_session=low_crps,
        net_returns_1x_by_seed=strong_r1,
        net_returns_2x_by_seed=strong_r2,
    )
    patched = [sft_c_omitted if x.arm_id == "SFT_ARM_C__TOP_SINGLE" else x for x in inputs]
    verdict = orch.run_rung2_tournament(
        arm_inputs=patched,
        config=Rung2StatisticalConfig(n_bootstrap=80),
        require_all_preregistered_arms=True,
    )
    recs = {r.arm_id: r for r in verdict.arm_records}
    sft_c_rec = recs["SFT_ARM_C__TOP_SINGLE"]
    assert sft_c_rec.survived is False
    assert "SFT_C_MISSING_PICP_90" in sft_c_rec.kill_reasons
    assert "SFT_C_MISSING_VAR05_CC_P" in sft_c_rec.kill_reasons
    assert "SFT_C_MISSING_MPIW_90" in sft_c_rec.kill_reasons
    assert verdict.winning_stage_arms["sft"] != "SFT-Arm C"


def test_p2_a_mcs_relative_tolerance_high_and_tiny_scales() -> None:
    """P2-A: _run_exact_mcs matches predictive_ability._varies on both 1e4 and 1e-13 scales."""
    rng = np.random.default_rng(331)
    n_days = 250
    # 1. High-scale (1e4 offset + 5e-12 jitter): must NOT crash with MCS_DEGENERACY_UNRESOLVED!
    base_hi = rng.normal(0.0, 10.0, size=n_days)
    jitter = rng.uniform(-2.5e-12, 2.5e-12, size=n_days)
    alt_hi = rng.normal(0.0, 10.0, size=n_days)
    mat_hi = np.column_stack([base_hi, base_hi + 1.0e4 + jitter, alt_hi])
    inc_hi, p_hi = _run_exact_mcs(mat_hi, alpha=0.10, block_length=5, replicates=120, seed=11)
    assert 0 in inc_hi
    assert 1 not in inc_hi and p_hi[1] == 0.0

    # 2. Tiny-scale (1e-13 independent random losses): must NOT collapse distinct columns!
    good_lo = rng.normal(0.0, 1.0e-13, size=n_days)
    bad_lo = rng.normal(5.0e-13, 1.0e-13, size=n_days)
    mat_lo = np.column_stack([good_lo, bad_lo])
    inc_lo, p_lo = _run_exact_mcs(mat_lo, alpha=0.10, block_length=5, replicates=120, seed=12)
    assert inc_lo == {0}
    assert 1 not in inc_lo
    assert p_lo[1] < 0.10


def test_p2_b_dual_container_readonly_and_append_peak_ram_reduced() -> None:
    """P2-B: DualDatasetZeroCopyContainer stores are read-only & FP32 append avoids double copy."""
    ds1 = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    ds2 = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    )
    cont = DualDatasetZeroCopyContainer(ds1_store=ds1, ds2_store=ds2)
    assert cont.ds1_store is ds1
    assert cont.ds2_store is ds2
    with pytest.raises(AttributeError):
        cont.ds1_store = ds2  # type: ignore[misc]
    with pytest.raises(AttributeError):
        cont.ds2_store = ds1  # type: ignore[misc]

    # Single-slab native FP32 append temporary RAM peak stays well below 2.2x slab_bytes (vs 4.81x)
    rng = np.random.default_rng(341)
    n_rows, n_feat = 16_000, 64  # ~4.1 MiB raw FP32 features
    feats = rng.normal(0.0, 1.0, size=(n_rows, n_feat)).astype(np.float32)
    uid = np.arange(1, n_rows + 1, dtype=np.int64)
    mkt = np.full(n_rows, int(MarketId.US_EQ), dtype=np.int64)
    inst = np.full(n_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess = np.repeat(np.arange(160, dtype=np.int64), 100)
    dec = _iso_ts_ns("2022-01-03") + sess * NS_PER_DAY
    f_pres = np.ones((n_rows, n_feat), dtype=np.int8)
    f_pres[:, 0] = np.int8(ERA_ABSENT)
    feats[:, 0] = np.float32(0.0)

    st_peak = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        max_host_ram_bytes=32 * 1024 * 1024,
        store_mode="pinned_h2d",
    )
    tracemalloc.start()
    try:
        st_peak.append_session_arrays(
            features=feats,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            session_id=sess,
            decision_ts_ns=dec,
            feature_presence_i8=f_pres,
        )
        _cur, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    ratio = peak_b / float(st_peak.resident_bytes)
    assert ratio < 2.2, f"Expected peak/resident < 2.2x (down from 4.81x), got {ratio:.2f}x"


def test_p2_c_partial_subset_single_arm_bracket_mcs_crps_no_free_pass() -> None:
    """P2-C: Single-arm partial bracket runs genuine MCS vs b1_crps_col (no p=1.0 free pass)."""
    orch = _make_rung1_passed_orchestrator(seed=351)
    inputs = _build_full_44_arm_inputs(orch.registry, n_sessions=1008, n_assets=8, seed=351)
    by_id = {x.arm_id: x for x in inputs}
    rng = np.random.default_rng(352)
    good_b1_crps = rng.uniform(0.004, 0.006, size=1008)
    awful_pt_crps = rng.uniform(0.045, 0.055, size=1008)
    sub = [
        _clone_arm_input(by_id["B1_ARM_A"], crps_by_session=good_b1_crps),
        _clone_arm_input(by_id["B1_ARM_B"], crps_by_session=good_b1_crps + 0.001),
        _clone_arm_input(by_id["PT_ARM_C__F3"], crps_by_session=awful_pt_crps),
    ]
    verdict = orch.run_rung2_tournament(
        arm_inputs=sub,
        config=Rung2StatisticalConfig(n_bootstrap=80),
        require_all_preregistered_arms=False,
    )
    pt_rec = {r.arm_id: r for r in verdict.arm_records}["PT_ARM_C__F3"]
    assert pt_rec.survived is False
    assert any(kr.startswith("EXCLUDED_FROM_MCS_90_CRPS") for kr in pt_rec.kill_reasons), (
        f"Expected EXCLUDED_FROM_MCS_90_CRPS on awful single-arm bracket, got {pt_rec.kill_reasons}"
    )


def test_p2_3a_mcs_greedy_pruning_no_outlier_bridge_or_tie_poisoning() -> None:
    """P2-3A: Extreme finite outlier never bridges independent cols or poisons pairwise tie_tol."""
    rng = np.random.default_rng(361)
    n_days = 250
    g = rng.normal(-0.001, 0.0005, size=n_days)
    b = rng.normal(+0.001, 0.0005, size=n_days)
    outlier_hi = np.full(n_days, 1.0e12, dtype=np.float64)
    inc_gb, p_gb = _run_exact_mcs(
        np.column_stack([g, b, outlier_hi]),
        alpha=0.10,
        block_length=5,
        replicates=120,
        seed=21,
    )
    assert inc_gb == {0}
    assert p_gb[0] == 1.0
    assert p_gb[1] < 0.10
    assert p_gb[2] == 0.0

    # Pairwise tie_tol immune to dominated 1e11 column: x+0.001 MUST be excluded (p=0.0)!
    x = rng.normal(0.001, 0.001, size=n_days)
    inc_x, p_x = _run_exact_mcs(
        np.column_stack([x, x + 0.001, x + 1.0e11]),
        alpha=0.10,
        block_length=5,
        replicates=120,
        seed=22,
    )
    assert inc_x == {0}
    assert p_x[0] == 1.0
    assert p_x[1] == 0.0
    assert p_x[2] == 0.0


def test_p2_3b_rung1_chk02_rejects_nan_in_optional_panel_arrays() -> None:
    """P2-3B: Rung-1 CHK_02_ZERO_NAN_INF catches NaN/Inf in optional panel_q/vol/adv/exp."""
    orch = ThreeRungCampaignOrchestrator(seeds=(42, 43, 44))
    store = _build_mode_a_store(n_sessions=16, n_assets=6, start_iso="2022-01-03", seed=371)
    base_panel = _build_panel_arrays(n_sessions=64, n_assets=8, start_iso="2022-01-03", seed=371)

    for key, opt_kw in (
        ("vol", "panel_vol"),
        ("adv", "panel_adv"),
        ("exp", "panel_exp"),
        ("q", "panel_q"),
    ):
        arr = np.array(base_panel[key], copy=True)
        arr.flat[0] = float("nan")
        kwargs: dict[str, Any] = {opt_kw: arr}
        if key == "q":
            kwargs["panel_quantile_levels"] = base_panel["quantile_levels"]
        rep = orch.run_rung1_engineering_gate(
            store=store,
            panel_pred=base_panel["pred"],
            panel_y=base_panel["y"],
            panel_bounds=base_panel["bounds"],
            panel_aid=base_panel["aid"],
            panel_day=base_panel["day"],
            **kwargs,
        )
        chk2 = {c.check_id: c for c in rep.checks}["CHK_02_ZERO_NAN_INF"]
        assert chk2.passed is False
        assert opt_kw in chk2.detail
        assert rep.rung1_passed is False


def test_p2_3c_rung3_dataclasses_snapshot_mappings_immutably() -> None:
    """P2-3C: Mutating caller dicts post-init never corrupts Rung3SlotAssignment/Schedule."""
    hw_full = get_hardware_profile("rtx_pro_6000_sm120")
    sm120 = HARDWARE_SPECS["sm_120"]
    autosizer = V15EffectiveInfoAutoSizer()
    eff_info = autosizer.compute_effective_information(
        EffectiveInfoInputs(
            market=MarketId.US_EQ,
            horizon_session_counts={"H_O2O": (0, 6_000, 0)},
            horizon_autocorrelations={"H_O2O": (0.03, 0.01)},
            cross_sectional_spectrum=np.concatenate([np.array([12.0, 4.0]), np.full(14, 0.5)]),
            spectrum_is_eigenvalues=True,
            modality_tristate_counts=(85, 5, 10),
        )
    )
    plan_f3 = autosizer.size_all_five_families(
        eff_info, hardware=hw_full, n_assets_peak=512, phys_dim=64
    )["F3"]
    bud_f3 = ZeroCopySessionStore(
        UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
    ).estimate_slot_memory_budget(
        family_id="F3",
        width=plan_f3.width,
        depth=plan_f3.depth,
        param_count=plan_f3.param_budget,
        chunk_sessions=32,
        max_assets_per_session=512,
        feature_dim=64,
        gradient_checkpointing=True,
        hardware_target="rtx_pro_6000_sm120",
    )
    mut_slot_plans: dict[str, Any] = {"F3_DS1": plan_f3}
    slot = Rung3SlotAssignment(
        slot_id=0,
        work_dir="slot0",
        datasets=("dataset_1926_unified",),
        families_or_stages=("F3",),
        winning_arms=("F3_ARM_A",),
        seeds=(42, 43, 44),
        allocated_sms=94,
        allocated_l2_mb=64,
        vram_cap_gib=42.0,
        est_peak_vram_gib=10.0,
        autosize_plans=mut_slot_plans,
        mps_active_thread_pct=50,
        vram_fraction=0.4375,
        session_store_mode="pinned_h2d",
        b9_enabled=True,
        data_mode="MODE_A_PRE2024",
    )
    mut_slot_plans["F3_DS1"] = "evil"
    assert slot.autosize_plans["F3_DS1"] is plan_f3
    with pytest.raises(TypeError):
        slot.autosize_plans["F3_DS1"] = "evil"  # type: ignore[index]

    wave = Rung3WaveSpec(
        wave_id="W0",
        description="Immutable mapping test wave",
        slots=(slot,),
        combined_peak_vram_gib=10.0,
        combined_allocated_sms=94,
        data_mode="MODE_A_PRE2024",
        mode_b_sealed=True,
    )
    bp = BlackwellProfile(
        target="sm_120",
        precision="fp32_strict",
        deterministic=True,
        session_store_mode="pinned_h2d",
        mps_enabled=False,
        vram_fraction_per_worker=0.4375,
        detected_device_name=sm120.name,
        detected_compute_capability=(12, 0),
        detected_vram_gb=sm120.vram_gb,
    )
    mut_ds1: dict[str, Any] = {"F3": plan_f3}
    mut_ds2: dict[str, Any] = {"F3": plan_f3}
    mut_bud: dict[str, Any] = {"F3": bud_f3}
    sched = Rung3ExecutionSchedule(
        hardware_profile=hw_full,
        blackwell_profile=bp,
        max_parallel_trainings=1,
        max_vram_per_slot_gib=42.0,
        total_usable_vram_gib=84.0,
        max_sms_per_slot=94,
        datasets_scheduled=("dataset_1926_unified",),
        b9_high_density_enabled=True,
        rung2_verdict_sha256="a" * 64,
        approval_signature_sha256="b" * 64,
        approved_by="Gonzalo",
        autosize_ds1_by_family=mut_ds1,
        autosize_ds2_by_family=mut_ds2,
        slot_memory_budgets=mut_bud,
        waves=(wave,),
        mode_b_sealed_during_training=True,
        precision_policy="strict_ieee_fp32",
        allow_tf32=False,
        autocast_enabled=False,
        schedule_sha256="c" * 64,
    )
    mut_ds1["F3"] = None
    mut_ds2["F3"] = None
    mut_bud["F3"] = None
    assert sched.autosize_ds1_by_family["F3"] is plan_f3
    assert sched.autosize_ds2_by_family["F3"] is plan_f3
    assert sched.slot_memory_budgets["F3"] is bud_f3
    for ro_map in (
        sched.autosize_ds1_by_family,
        sched.autosize_ds2_by_family,
        sched.slot_memory_budgets,
    ):
        with pytest.raises(TypeError):
            ro_map["F3"] = None  # type: ignore[index]

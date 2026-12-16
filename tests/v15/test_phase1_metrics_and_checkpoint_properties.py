"""Phase 1 Permanent Red-Green Property Suite: Metrics, Splits, Hardware, Security & Checkpoints.

Covers (strictly CPU-only, zero Mode B data >= 2024-01-01Z, zero skips):
  - D02: Strict causal `decision_horizon_mask` vs retrospective `[N, 6]` `scoring_horizon_mask`
         with exact 0-ULP invariance of forward outputs to perturbing/NaN-ing `y_ret`.
  - METRIC-01: `V15Canonical45MetricsEngine` honest `None + na_reason` (no fabricated
               calmar/profit_factor), causal CN limit-lock (0-ULP invariance to forward `y`),
               `maturity_day < 19723` Mode A seal, `pinball_mean` spec/impl parity, and
               `G05` Blackwell-only profiles (`RTX 5050` + `B200`, Hopper `sm_90` rejected).
  - OMNI_5FAM: `resolve_family_id("OMNI_5FAM" / "OMNI_5FAM_APEX") == "F5"` & `"F6"` fail-closed.
  - CUR-03 / D04 / M16: Disjoint purged `cal_stage2` vs `cal_rl`, inter-split chronological &
                        maturity purge, real `matured_at_ts_ns` overlap rejection (no silent clamp),
                        eval `alpha[:, 0]` separation from `rl_weights`, and causal `valid_mask`.
  - CUR-07: Dated CN stamp duty (`10 bps` pre-2023-08-28 -> `5 bps` post-2023-08-28) & causal
            CN limit-lock in `granular_evaluator.py`.
  - E16 / E03: Single-annualized DSR threshold (no `sqrt(252)` double-scaling, CRYPTO `365.0`)
               and 0-matched-row fail-closed cohort ablation in `run_wave11`.
  - C02: Fail-closed `artifact_complete_ok=False` on empty/0-pred US dir in relay orchestrator.
  - S01 / Checkpoints: `weights_only=True` default rejecting arbitrary pickle, atomic
                       `fsync+os.replace+.sha256` tamper detection, fail-closed corrupt checkpoint
                       resume, 0-ULP bit-exact full RNG + recurrent-state resume, and
                       `checkpoints.MAX_STATE_BYTES == 32 GiB`.
  - CX-CIDS-1: Permanent anti-regression lock on `candle_image_denoised_signals._fp64_safe_rmsnorm`.
"""

from __future__ import annotations

import copy
import datetime
import math
import pickle
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    deflated_sharpe_ratio,
    evaluate_granular_six_dimensions,
)
from mars_titan.training import checkpoints as mt_checkpoints  # noqa: E402
from mars_titan.v15.contracts.types import DataMode, MarketId, SealViolationError  # noqa: E402
from mars_titan.v15.families.adapter_registry import resolve_family_id  # noqa: E402
from mars_titan.v15.tier_b import candle_image_denoised_signals as cids  # noqa: E402
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (  # noqa: E402
    CANONICAL_45_METRIC_SPECS,
    V15Canonical45MetricsEngine,
    _build_local_cuda_hardware_profile,
    get_hardware_profile,
)


class _DummyPickleBomb:
    """Arbitrary non-allowlisted class that MUST be blocked by `weights_only=True`."""

    def __init__(self, tag: str = "blocked") -> None:
        self.tag = tag


# ---------------------------------------------------------------------------
# 1. D02: Strict Causal/Scoring Split (0-ULP invariance to y_ret & scoring mask)
# ---------------------------------------------------------------------------


def test_d02_eval_forward_zero_ulp_invariant_to_target_returns_and_scoring_mask() -> None:
    import train_and_certify_5families_fp32 as s6

    captured_fwd_keys: list[set[str]] = []
    captured_hm: list[torch.Tensor] = []

    class _SpyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.linspace(0.1, 0.6, 6, dtype=torch.float32))

        def forward(self, batch: dict[str, Any], state: Any = None) -> dict[str, Any]:
            captured_fwd_keys.append(set(batch.keys()))
            hm = batch["horizon_mask"]
            captured_hm.append(hm.detach().clone())
            px = batch["prices"].float()
            base = px[:, :6] * self.w.unsqueeze(0) * hm.unsqueeze(0)
            return {
                "alpha": base,
                "vol_pred": torch.full_like(base, 0.02),
                "final_hidden": px[:, :8].clone(),
            }

    splits = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=2, n_cal=2, n_eval=4, n_assets=12, seed=7
    )
    eval_clean = [dict(sess) for sess in splits["eval"]]
    eval_perturbed: list[dict[str, Any]] = []
    for sess in eval_clean:
        s_mod = dict(sess)
        # Scramble/NaN future target_returns & flip retrospective 2D horizon_mask!
        y_bad = torch.full_like(sess["target_returns"], float("nan"))
        y_bad[:, 0] = -sess["target_returns"][:, 0] * 7.5
        s_mod["target_returns"] = y_bad
        hm_2d = torch.zeros_like(sess["target_returns"])
        hm_2d[::2, 0] = 1.0
        s_mod["horizon_mask"] = hm_2d
        tv_flip = torch.zeros(sess["target_returns"].shape[0], dtype=torch.bool)
        tv_flip[::2] = True
        s_mod["target_valid_mask"] = tv_flip
        eval_perturbed.append(s_mod)

    bw = s6.build_blackwell_profile("cpu", precision="fp32_strict")
    model = _SpyModel()
    res_a = s6._eval_split_and_collect_arrays(
        model,
        eval_clean,
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    hm_a = [t.clone() for t in captured_hm]
    captured_hm.clear()
    captured_fwd_keys.clear()

    res_b = s6._eval_split_and_collect_arrays(
        model,
        eval_perturbed,
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    hm_b = [t.clone() for t in captured_hm]

    # Forward NEVER receives target_returns or target_valid_mask
    for keys in captured_fwd_keys:
        assert "target_returns" not in keys
        assert "target_valid_mask" not in keys
    # 0-ULP bit-identical forward horizon_mask AND alpha predictions!
    for ta, tb in zip(hm_a, hm_b, strict=True):
        assert torch.equal(ta, tb)
    np.testing.assert_array_equal(res_a["split_arrays"]["pred"], res_b["split_arrays"]["pred"])
    # Retrospective scoring mask STILL preserved accurately in target_valid!
    assert not bool(res_b["split_arrays"]["target_valid"].all())
    assert int(res_b["split_arrays"]["target_valid"].sum()) == len(eval_perturbed) * 6


# ---------------------------------------------------------------------------
# 2. METRIC-01: V15Canonical45MetricsEngine + CN limit-lock + seal + G05
# ---------------------------------------------------------------------------


def test_metric01_no_fabricated_calmar_or_profit_factor_and_pinball_spec_parity() -> None:
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=True, enforce_mode_a_seal=True)
    # 4 sessions x 6 assets, strictly positive net returns -> zero drawdown & zero gross loss!
    n_sess, n_a = 4, 6
    pred = np.tile(np.linspace(-1.0, 1.0, n_a), n_sess).astype(np.float64)
    y = np.tile(np.linspace(0.005, 0.025, n_a), n_sess).astype(np.float64)
    aid = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_sess)
    day = np.repeat(np.arange(19500, 19500 + n_sess, dtype=np.int64), n_a)
    bounds = [(i * n_a, (i + 1) * n_a) for i in range(n_sess)]
    q_levels = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    q = y[:, None] + np.linspace(-0.04, 0.04, 9)[None, :]

    res = eng.evaluate_panel(
        pred=pred,
        y=y,
        bounds=bounds,
        aid=aid,
        market=MarketId.US_EQ,
        day=day,
        q=q,
        quantile_levels=q_levels,
        precomputed_net_returns={
            "net_1x": np.array([0.01, 0.015, 0.012, 0.02], dtype=np.float64),
            "net_2x": np.array([0.009, 0.014, 0.011, 0.019], dtype=np.float64),
            "net_3x": np.array([0.008, 0.013, 0.010, 0.018], dtype=np.float64),
        },
    )
    assert len(res) == 45
    assert res["calmar"].value is None
    assert res["calmar"].na_reason == "ZERO_MAX_DRAWDOWN_UNDEFINED_CALMAR"
    assert res["profit_factor"].value is None
    assert res["profit_factor"].na_reason == "ZERO_LOSING_SESSIONS_UNDEFINED_PROFIT_FACTOR"
    assert abs(float(res["crps"].value) - 2.0 * float(res["pinball_mean"].value)) <= 1e-15

    # Verify spec docstring matches trapezoidal quadrature implementation
    spec_map = {s.name: s for s in CANONICAL_45_METRIC_SPECS}
    assert "quadrature" in spec_map["pinball_mean"].window_convention
    assert "w_j" in spec_map["pinball_mean"].formula_ref
    assert "w_j" in spec_map["crps"].formula_ref


def test_metric01_cn_limit_lock_zero_forward_lookahead() -> None:
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=True, enforce_mode_a_seal=True)
    n_a = 6
    bounds = [(0, n_a), (n_a, 2 * n_a)]
    aid = np.tile(np.arange(1, n_a + 1, dtype=np.int64), 2)
    day = np.repeat(np.array([19600, 19601], dtype=np.int64), n_a)
    pred = np.concatenate([np.linspace(-1.0, 1.0, n_a), np.linspace(1.0, -1.0, n_a)]).astype(
        np.float64
    )
    vol = np.full(2 * n_a, 0.02, dtype=np.float64)
    adv = np.full(2 * n_a, 5e7, dtype=np.float64)

    y_calm = np.full(2 * n_a, 0.01, dtype=np.float64)
    # Perturb ONLY session 1's FUTURE return to +0.15 (>= 0.098 CN limit lock threshold)
    y_future_spike = y_calm.copy()
    y_future_spike[n_a:] = 0.15

    p_calm = eng._compute_portfolio_series(
        pred=pred, y=y_calm, vol=vol, adv=adv, aid=aid, bounds=bounds, market_short="CN", day=day
    )
    p_spike = eng._compute_portfolio_series(
        pred=pred,
        y=y_future_spike,
        vol=vol,
        adv=adv,
        aid=aid,
        bounds=bounds,
        market_short="CN",
        day=day,
    )
    # Exact 0.000e+00 change in session 1 execution cost when ONLY forward y[1] spikes!
    assert p_calm["cost_1x"][1] == p_spike["cost_1x"][1]

    # Positive control: when session 0's PAST return spikes (>= 0.098), session 1 pays lock slip!
    y_past_spike = y_calm.copy()
    y_past_spike[:n_a] = 0.15
    p_past = eng._compute_portfolio_series(
        pred=pred,
        y=y_past_spike,
        vol=vol,
        adv=adv,
        aid=aid,
        bounds=bounds,
        market_short="CN",
        day=day,
    )
    assert p_past["cost_1x"][1] > p_calm["cost_1x"][1]


def test_metric01_maturity_day_mode_a_seal_fail_closed() -> None:
    eng = V15Canonical45MetricsEngine(enforce_mode_a_seal=True)
    n_a = 6
    pred = np.linspace(-0.02, 0.02, n_a, dtype=np.float64)
    y = np.linspace(-0.01, 0.01, n_a, dtype=np.float64)
    aid = np.arange(1, n_a + 1, dtype=np.int64)
    day = np.full(n_a, 19720, dtype=np.int64)  # 2023-12-29 (< 19723)
    bounds = [(0, n_a)]

    # Valid maturity 2023-12-31 (19722 < 19723) succeeds
    ok = eng.evaluate_panel(
        pred=pred,
        y=y,
        bounds=bounds,
        aid=aid,
        market=MarketId.US_EQ,
        day=day,
        maturity_day=np.full(n_a, 19722, dtype=np.int64),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert len(ok) == 45

    # Maturity crossing 2024-01-01 (19723) MUST fail closed!
    with pytest.raises(SealViolationError):
        eng.evaluate_panel(
            pred=pred,
            y=y,
            bounds=bounds,
            aid=aid,
            market=MarketId.US_EQ,
            day=day,
            maturity_day=np.full(n_a, 19723, dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )

    with pytest.raises(SealViolationError):
        eng.evaluate_panel(
            pred=pred,
            y=y,
            bounds=bounds,
            aid=aid,
            market=MarketId.US_EQ,
            day=day,
            label_horizon_days=5,
            data_mode=DataMode.MODE_A_PRE2024,
        )


def test_g05_rtx5050_b200_and_hopper_rejection() -> None:
    hw_5050 = get_hardware_profile("rtx_5050_sm120")
    assert hw_5050.arch == "sm_120"
    assert hw_5050.vram_gb == pytest.approx(8.0)
    assert hw_5050.usable_vram_gb == pytest.approx(6.37)
    assert hw_5050.sms == 20
    assert hw_5050.fp32_strict_tflops == pytest.approx(13.63)
    assert hw_5050.bandwidth_gbs == pytest.approx(384.0)
    assert hw_5050.max_workers == 1

    # Local sm_120 disambiguation: 8 GiB / 20 SM RTX 5050 MUST NOT classify as 96 GiB RTX PRO 6000!
    probed_5050 = _build_local_cuda_hardware_profile(
        device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        cap_major=12,
        cap_minor=0,
        per_device_vram_bytes=[8 * 1024**3],
        sms_per_device=20,
        is_integrated=False,
        cpu_cores=16,
    )
    assert probed_5050.profile_id == "local_rtx_5050_sm120"
    assert probed_5050.fp32_strict_tflops == pytest.approx(13.63)
    assert probed_5050.bandwidth_gbs == pytest.approx(384.0)
    assert probed_5050.usable_vram_gb <= 6.37

    hw_b200 = get_hardware_profile("b200_sm100")
    assert hw_b200.arch == "sm_100"
    assert hw_b200.vram_gb == pytest.approx(180.0)

    # Hopper H100 / sm_90 MUST fail closed everywhere!
    for bad_hw in ("h100", "h100_80g", "1x_h100_80g", "h100_sm90", "sm_90", "colab_h100"):
        with pytest.raises(ValueError, match="UNSUPPORTED_HOPPER_HARDWARE"):
            get_hardware_profile(bad_hw)

    with pytest.raises(ValueError, match="UNSUPPORTED_NON_BLACKWELL_HARDWARE"):
        _build_local_cuda_hardware_profile(
            device_name="NVIDIA H100 80GB HBM3",
            cap_major=9,
            cap_minor=0,
            per_device_vram_bytes=[80 * 1024**3],
            sms_per_device=132,
            is_integrated=False,
            cpu_cores=32,
        )


# ---------------------------------------------------------------------------
# 3. OMNI_5FAM Registry + Closed 5-Family F6 Rejection
# ---------------------------------------------------------------------------


def test_adapter_registry_omni_5fam_and_f6_fail_closed() -> None:
    assert resolve_family_id("OMNI_5FAM") == "F5"
    assert resolve_family_id("OMNI_5FAM_APEX") == "F5"
    assert resolve_family_id("omni_5fam_apex") == "F5"
    for fid in ("F1", "F2", "F3", "F4", "F5"):
        assert resolve_family_id(fid) == fid
    for bad in ("F6", "f6", "F6_metacog", "unknown_family"):
        with pytest.raises(ValueError, match="Unknown family identifier"):
            resolve_family_id(bad)


# ---------------------------------------------------------------------------
# 4. CUR-03, D04, M16, Eval alpha[:,0] Separation & Causal valid_mask
# ---------------------------------------------------------------------------


def test_d04_inter_split_overlap_and_purge_fail_closed() -> None:
    import train_and_certify_5families_fp32 as s6

    valid_sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=3, n_cal=3, n_eval=3, n_assets=6, seed=11
    )
    assert s6._assert_pre2024_and_fm8(valid_sp, "US") < s6.PRE_2024_DAY_LIMIT

    # Overlap: val starts on same day as train max_day -> MUST fail closed
    overlap_sp = dict(valid_sp)
    overlap_val = [dict(x) for x in valid_sp["val"]]
    overlap_val[0]["day_int"] = valid_sp["train"][-1]["day_int"].clone()
    overlap_sp["val"] = overlap_val
    with pytest.raises(RuntimeError, match="SPLIT_OVERLAP_VIOLATION"):
        s6._assert_pre2024_and_fm8(overlap_sp, "US")

    # Maturity purge breach: train has 5-day horizon maturing past val start -> MUST fail closed
    with pytest.raises(RuntimeError, match="SPLIT_PURGE_VIOLATION"):
        s6._assert_pre2024_and_fm8(valid_sp, "US", label_horizon_days=5)


def test_cur03_disjoint_purged_cal_stage2_vs_cal_rl_and_m16_fail_closed() -> None:
    import train_and_certify_5families_fp32 as s6

    n_cal_sess, n_ev_sess, n_a = 10, 4, 6
    cal_days = np.repeat(np.arange(19000, 19000 + n_cal_sess, dtype=np.int64), n_a)
    ev_days = np.repeat(np.arange(19020, 19020 + n_ev_sess, dtype=np.int64), n_a)
    base_npz = {
        "cal_pred": np.linspace(-0.02, 0.02, n_cal_sess * n_a, dtype=np.float32),
        "cal_y": np.linspace(-0.01, 0.01, n_cal_sess * n_a, dtype=np.float32),
        "cal_q": np.zeros((n_cal_sess * n_a, 9), dtype=np.float32),
        "cal_vol": np.full(n_cal_sess * n_a, 0.02, dtype=np.float32),
        "cal_adv": np.full(n_cal_sess * n_a, 1e7, dtype=np.float32),
        "cal_exp": np.zeros((n_cal_sess * n_a, 4), dtype=np.float32),
        "cal_aid": np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_cal_sess),
        "cal_day": cal_days,
        "cal_bounds": np.array(
            [(i * n_a, (i + 1) * n_a) for i in range(n_cal_sess)], dtype=np.int64
        ),
        "ev_pred": np.linspace(-0.02, 0.02, n_ev_sess * n_a, dtype=np.float32),
        "ev_y": np.linspace(-0.01, 0.01, n_ev_sess * n_a, dtype=np.float32),
        "ev_q": np.zeros((n_ev_sess * n_a, 9), dtype=np.float32),
        "ev_vol": np.full(n_ev_sess * n_a, 0.02, dtype=np.float32),
        "ev_adv": np.full(n_ev_sess * n_a, 1e7, dtype=np.float32),
        "ev_exp": np.zeros((n_ev_sess * n_a, 4), dtype=np.float32),
        "ev_aid": np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_ev_sess),
        "ev_day": ev_days,
        "ev_bounds": np.array([(i * n_a, (i + 1) * n_a) for i in range(n_ev_sess)], dtype=np.int64),
    }
    fam_npzs = {"F1_super_champ": base_npz}
    s2_npzs, rl_npzs = s6._split_cal_disjoint_stage2_vs_rl(fam_npzs, purge_days=1)
    s2_days = set(s2_npzs["F1_super_champ"]["cal_day"].tolist())
    rl_days = set(rl_npzs["F1_super_champ"]["cal_day"].tolist())
    assert s2_days.isdisjoint(rl_days)
    assert max(s2_days) + 1 < min(rl_days)
    assert max(rl_days) < int(ev_days.min())

    # M16: explicit matured_at_ts_ns crossing into eval MUST raise (never silently clamp!)
    bad_m16 = dict(base_npz)
    day_ns = 86_400_000_000_000
    bad_m16["cal_decision_ts_ns"] = cal_days * day_ns
    bad_m16["cal_matured_at_ts_ns"] = (cal_days + 30) * day_ns  # matures past ev_days=19020!
    with pytest.raises(ValueError, match="M16_MATURITY_OVERLAP_INTO_EVAL"):
        s6.run_stage6_real_stage2({"F1_super_champ": bad_m16}, market="US", device_str="cpu")


def test_eval_preserves_alpha_and_separates_rl_weights_with_causal_valid_mask() -> None:
    import train_and_certify_5families_fp32 as s6

    class _DetModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.ones(1))

        def forward(self, batch: dict[str, Any], state: Any = None) -> dict[str, Any]:
            px = batch["prices"].float()
            a = px[:, :6] * 0.01
            return {
                "alpha": a,
                "vol_pred": torch.full_like(a, 0.02),
                "final_hidden": px[:, :8],
            }

    seen_w_prev: list[torch.Tensor] = []

    class _Overlay(nn.Module):
        def forward(
            self,
            w_b: torch.Tensor,
            az: torch.Tensor,
            vz: torch.Tensor,
            wp: torch.Tensor,
            noise: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            seen_w_prev.append(wp.detach().clone())
            w_out = (w_b * 0.5 + 0.05).clamp(-0.2, 0.2)
            return w_out, torch.zeros((), dtype=torch.float64)

    splits = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=2, n_cal=2, n_eval=3, n_assets=8, seed=19
    )
    bw = s6.build_blackwell_profile("cpu", precision="fp32_strict")
    m = _DetModel()
    res_no_ov = s6._eval_split_and_collect_arrays(
        m,
        splits["eval"],
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    m.v15_posttrain_overlay = _Overlay()
    res_with_ov = s6._eval_split_and_collect_arrays(
        m,
        splits["eval"],
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    # Forecast `pred` is 0-ULP identical (overlay NEVER overwrites alpha[:, 0]!)
    np.testing.assert_array_equal(
        res_no_ov["split_arrays"]["pred"], res_with_ov["split_arrays"]["pred"]
    )
    # Separate rl_weights emitted AND w_prev tracked non-zero on session 1+!
    assert "rl_weights" in res_with_ov["split_arrays"]
    assert not np.allclose(
        res_with_ov["split_arrays"]["rl_weights"], res_with_ov["split_arrays"]["pred"]
    )
    assert float(seen_w_prev[0].abs().sum()) == 0.0
    assert float(seen_w_prev[1].abs().sum()) > 0.0

    # Causal valid_mask excludes uninvestable & NaN rows without consulting target_valid_mask
    h = torch.ones((4, 8), dtype=torch.float32)
    h[3, 0] = float("nan")
    batch_m = {
        "is_investable_liq": torch.tensor([True, False, True, True]),
        "target_valid_mask": torch.tensor([False, True, False, True]),  # MUST be ignored!
    }
    vm = s6._resolve_causal_asset_valid_mask(batch_m, h, torch.tensor([17, 17, -1, 17]))
    assert vm.tolist() == [True, False, False, False]


# ---------------------------------------------------------------------------
# 5. CUR-07: Dated CN Stamp Duty (10 -> 5 bps on 2023-08-28) & Causal Limit Lock
# ---------------------------------------------------------------------------


def test_cur07_granular_evaluator_dated_cn_stamp_duty_and_causal_lock() -> None:
    n_a = 6
    bounds = [(0, n_a), (n_a, 2 * n_a)]
    aid = np.tile(np.arange(1, n_a + 1, dtype=np.int64), 2)
    pred = np.concatenate([np.linspace(-1.0, 1.0, n_a), np.linspace(1.0, -1.0, n_a)]).astype(
        np.float64
    )
    y = np.full(2 * n_a, 0.005, dtype=np.float64)
    vol = np.full(2 * n_a, 0.02, dtype=np.float64)
    adv = np.full(2 * n_a, 5e7, dtype=np.float64)

    pre_cut_day = (datetime.date(2023, 8, 24) - datetime.date(1970, 1, 1)).days
    post_cut_day = (datetime.date(2023, 8, 28) - datetime.date(1970, 1, 1)).days
    rep_pre = evaluate_granular_six_dimensions(
        y=y,
        pred=pred,
        bounds=bounds,
        volatility=vol,
        liquidity=adv,
        asset_ids=aid,
        market="CN",
        day=np.repeat(np.array([pre_cut_day, pre_cut_day + 1], dtype=np.int64), n_a),
    )
    rep_post = evaluate_granular_six_dimensions(
        y=y,
        pred=pred,
        bounds=bounds,
        volatility=vol,
        liquidity=adv,
        asset_ids=aid,
        market="CN",
        day=np.repeat(np.array([post_cut_day, post_cut_day + 1], dtype=np.int64), n_a),
    )
    # Post-2023-08-28 statutory stamp cut (10 -> 5 bps) MUST strictly lower stamp & linear cost!
    assert float(rep_post["dim6_economics"]["cn_stamp_tax_bps_cost"]) < float(
        rep_pre["dim6_economics"]["cn_stamp_tax_bps_cost"]
    )
    assert float(rep_post["dim6_economics"]["linear_cost_bps"]) < float(
        rep_pre["dim6_economics"]["linear_cost_bps"]
    )

    # Zero forward lookahead in cn_limit_lock_rate: spiking session 1 future y does NOT flip lock!
    y_spike_s1 = y.copy()
    y_spike_s1[n_a:] = 0.15
    rep_spike = evaluate_granular_six_dimensions(
        y=y_spike_s1,
        pred=pred,
        bounds=bounds,
        volatility=vol,
        liquidity=adv,
        asset_ids=aid,
        market="CN",
        day=np.repeat(np.array([post_cut_day, post_cut_day + 1], dtype=np.int64), n_a),
    )
    assert float(rep_spike["dim6_economics"]["cn_limit_lock_rate"]) == 0.0


# ---------------------------------------------------------------------------
# 6. E16 (DSR Single-Annualization) & E03 (0-Row Fail-Closed Cohort Ablation)
# ---------------------------------------------------------------------------


def test_e16_dsr_single_annualization_and_e03_zero_matched_rows_fail_closed(tmp_path: Path) -> None:
    import run_wave11_apex_vs_external_sota_gpu_fp32 as w11

    rng = np.random.default_rng(123)
    n_s, n_a = 20, 6
    bounds = np.array([(i * n_a, (i + 1) * n_a) for i in range(n_s)], dtype=np.int64)
    days = np.repeat(np.arange(19100, 19100 + n_s, dtype=np.int64), n_a)
    for tag, aid_offset, seed_off in (("a", 0, 1), ("b", 1000, 2)):
        r_loc = np.random.default_rng(123 + seed_off)
        p = r_loc.normal(0.0, 0.02, size=n_s * n_a).astype(np.float32)
        y = (0.3 * p + r_loc.normal(0.0, 0.015, size=n_s * n_a)).astype(np.float32)
        np.savez(
            tmp_path / f"run_{tag}.npz",
            ev_pred=p,
            ev_y=y,
            ev_vol=np.full(n_s * n_a, 0.02, dtype=np.float32),
            ev_adv=np.full(n_s * n_a, 2e7, dtype=np.float32),
            ev_exp=np.zeros((n_s * n_a, 3), dtype=np.float32),
            ev_aid=np.tile(np.arange(1 + aid_offset, n_a + 1 + aid_offset, dtype=np.int64), n_s),
            ev_day=days,
            ev_bounds=bounds,
        )

    # E03: completely disjoint asset_ids (0 common rows) MUST NOT copy rep_b_full!
    ab = w11.compute_matched_vs_expanded_universe_attribution(
        tmp_path / "run_a.npz", tmp_path / "run_b.npz", market="US"
    )
    assert ab["dataset_b_matched_rows"] == 0
    assert ab["matched_cohort_valid"] is False
    assert ab["na_reason"] == "ZERO_MATCHED_ROWS"
    assert ab["dataset_b_matched_cohort_metrics"] == {"rank_ic": None, "sr_1x": None, "sr_2x": None}
    assert ab["delta_matched_training_effect"] == {"rank_ic": None, "sr_1x": None, "sr_2x": None}

    # E16: sr0_threshold_ann MUST equal single-annualized dsr_res["sr_threshold"] (no 15.87x bloat!)
    recs = [
        {"record_id": "run_a", "market": "US", "npz_path": str(tmp_path / "run_a.npz")},
        {"record_id": "run_b", "market": "US", "npz_path": str(tmp_path / "run_b.npz")},
    ]
    dsr_map = w11.compute_campaign_multiplicity_dsr(recs, npz_dir=tmp_path)
    sa = w11.extract_session_eval_series(tmp_path / "run_a.npz", market="US")["net_ret_1x"]
    sb = w11.extract_session_eval_series(tmp_path / "run_b.npz", market="US")["net_ret_1x"]
    t_sh = [float(np.mean(x) / np.std(x, ddof=1)) for x in (sa, sb)]
    ref_dsr = deflated_sharpe_ratio(
        sa, n_trials=2, periods_per_year=252.0, trial_sharpes=t_sh, trial_sharpes_annualized=False
    )
    assert dsr_map["run_a"]["sr0_threshold_ann"] == round(float(ref_dsr["sr_threshold"]), 3)
    # Guard against regression back to sqrt(252) double-scaling!
    assert dsr_map["run_a"]["sr0_threshold_ann"] < float(ref_dsr["sr_threshold"]) * 2.0 + 1e-3
    _ = rng


# ---------------------------------------------------------------------------
# 7. C02: Fail-Closed Artifact Completeness on 0-Pred / Empty Directory
# ---------------------------------------------------------------------------


def test_c02_relay_orchestrator_artifact_completeness_fail_closed(tmp_path: Path) -> None:
    import colab_rtx_pro_6000_relay_orchestrator as relay

    empty_dir = tmp_path / "empty_us"
    empty_dir.mkdir()
    res_empty = relay.audit_node_artifact_completeness(empty_dir, market="US")
    assert res_empty["complete"] is False
    assert res_empty["has_canonical_npz"] is False
    assert res_empty["has_checkpoints"] is False

    # Partial dir (checkpoint only, 0 predictions) MUST still report complete=False!
    partial_dir = tmp_path / "partial_us"
    partial_dir.mkdir()
    (partial_dir / "best_model.pt").write_bytes(b"x")
    res_partial = relay.audit_node_artifact_completeness(partial_dir, market="US")
    assert res_partial["complete"] is False

    # Complete dir (checkpoint + canonical .npz + certification JSON) -> complete=True
    full_dir = tmp_path / "full_us"
    full_dir.mkdir()
    (full_dir / "best_model.pt").write_bytes(b"x")
    (full_dir / "F1_super_champ.npz").write_bytes(b"x")
    (full_dir / "stage6_certification_US.json").write_text("{}", encoding="utf-8")
    res_full = relay.audit_node_artifact_completeness(full_dir, market="US")
    assert res_full["complete"] is True

    # Completed campaign sync on 0-pred US dir MUST fail closed on artifact completeness!
    drive_run = tmp_path / "drive_empty_us"
    cache_l = tmp_path / "cache_l"
    cache_d = tmp_path / "cache_d"
    daemon = relay.PeriodicAtomicSyncDaemon(
        local_run_dir=empty_dir,
        drive_run_dir=drive_run,
        local_cache_dir=cache_l,
        drive_cache_dir=cache_d,
        local_optuna_journal=tmp_path / "opt_l.log",
        drive_optuna_journal=tmp_path / "opt_d.log",
        interval_seconds=60.0,
        campaign_id="c02_test",
        node="node_a_us",
        effective_market="US",
    )
    rep = daemon.sync_once(verify_sha256=True, tag="final", require_artifact_complete=True)
    assert rep["verified_ok"] is False
    import json

    man = json.loads((drive_run / "export_manifest.json").read_text(encoding="utf-8"))
    assert man["artifact_complete_ok"] is False
    assert man["verified_ok"] is False


# ---------------------------------------------------------------------------
# 8. S01, Fail-Closed Corrupt Checkpoint, Atomic .sha256, Bit-Exact Resume & 32 GiB Cap
# ---------------------------------------------------------------------------


def test_s01_checkpoints_32gib_cap_safe_load_tamper_and_bit_exact_resume(tmp_path: Path) -> None:
    import train_and_certify_5families_fp32 as s6

    assert mt_checkpoints.MAX_STATE_BYTES == 32 * 1024**3

    # S01: arbitrary custom class pickle MUST be rejected by _safe_torch_load (weights_only=True!)
    bad_pickle = tmp_path / "evil.pt"
    torch.save({"payload": _DummyPickleBomb("pwn")}, bad_pickle)
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        s6._safe_torch_load(bad_pickle, map_location="cpu")

    # Build real tiny model + optimizer + full RNG + recurrent state
    torch.manual_seed(999)
    np.random.seed(999)
    random.seed(999)
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    drop_gen = torch.Generator().manual_seed(777)

    x_step = torch.randn(3, 4)
    loss = model(x_step).pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()

    rec_state = {"fast_mem": torch.randn(2, 4), "phase": torch.randn(4)}
    ckpt_path = tmp_path / "last_checkpoint.pt"
    policy_fp = s6._stopping_policy_fingerprint(
        stop_mode="fixed",
        min_abs_erank=1.0,
        min_erank_ratio=0.1,
        overfit_gap_patience=3,
        overfit_gap_tol=0.05,
    )
    payload = dict(
        record_id="test_rec_1",
        stopping_policy_fingerprint=policy_fp,
        epochs_run=1,
        opt_steps_done=1,
        wd_step_cur=0,
        wd_total_steps=4,
        best_val_ic=0.05,
        best_val_score=0.05,
        best_val_epoch=1,
        model_state_dict=s6._tree_to_cpu_clone(model.state_dict()),
        optimizer_state_dict=s6._tree_to_cpu_clone(opt.state_dict()),
        best_sd=s6._tree_to_cpu_clone(model.state_dict()),
        conv_ctrl_state=None,
        weight_ema_state=None,
        asam_state=None,
        drop_gen_state=drop_gen.get_state().detach().cpu(),
        soup_state=None,
        torch_cpu_rng_state=torch.get_rng_state().detach().cpu(),
        torch_cuda_rng_state=None,
        numpy_rng_state=s6._pack_np_rng_primitive(np.random.get_state()),
        python_rng_state=s6._pack_py_rng_primitive(random.getstate()),
        recurrent_state=s6._tree_to_cpu_clone(rec_state),
        v15_posttrain_overlay_sd=None,
    )
    digest = s6._atomic_torch_save_with_sha256(payload, ckpt_path)
    assert len(digest) == 64
    assert (tmp_path / "last_checkpoint.pt.sha256").is_file()

    # Expected next draws immediately after checkpoint boundary
    expected_torch_draw = torch.randn(5)
    expected_np_draw = np.random.standard_normal(5)
    expected_py_draw = [random.random() for _ in range(5)]
    expected_dg_draw = torch.rand(5, generator=drop_gen)

    # Perturb live model & RNG states to simulate process restart
    with torch.no_grad():
        model.weight.zero_()
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)
    drop_gen.manual_seed(1)

    resumed = s6._try_resume_five_family_checkpoint(
        last_ckpt_p=ckpt_path,
        record_id="test_rec_1",
        cur_policy_fp=policy_fp,
        reopen_false_erank_guard=False,
        eff_max_epochs=5,
        model=model,
        opt=opt,
        conv_ctrl=None,
        soup=None,
        weight_ema=None,
        asam=None,
        drop_gen=drop_gen,
        defaults=dict(
            best_val_ic=-1e9,
            best_val_score=-1e9,
            best_val_epoch=0,
            opt_steps_done=0,
            wd_step_cur=0,
            wd_total_steps=4,
        ),
        device=torch.device("cpu"),
    )
    assert resumed is not None
    assert resumed["epochs_run"] == 1
    assert torch.equal(resumed["recurrent_state"]["fast_mem"], rec_state["fast_mem"])
    assert torch.equal(resumed["recurrent_state"]["phase"], rec_state["phase"])
    # Bit-exact 0-ULP RNG resume across ALL 4 RNG streams!
    assert torch.equal(torch.randn(5), expected_torch_draw)
    np.testing.assert_array_equal(np.random.standard_normal(5), expected_np_draw)
    assert [random.random() for _ in range(5)] == expected_py_draw
    assert torch.equal(torch.rand(5, generator=drop_gen), expected_dg_draw)

    # Fail-closed on corrupt / tampered checkpoint (NO silent return None!)
    raw_bytes = bytearray(ckpt_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(RuntimeError, match="CHECKPOINT_SHA256_MISMATCH"):
        s6._try_resume_five_family_checkpoint(
            last_ckpt_p=ckpt_path,
            record_id="test_rec_1",
            cur_policy_fp=policy_fp,
            reopen_false_erank_guard=False,
            eff_max_epochs=5,
            model=model,
            opt=opt,
            conv_ctrl=None,
            soup=None,
            weight_ema=None,
            asam=None,
            drop_gen=drop_gen,
            defaults=dict(
                best_val_ic=-1e9,
                best_val_score=-1e9,
                best_val_epoch=0,
                opt_steps_done=0,
                wd_step_cur=0,
                wd_total_steps=4,
            ),
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------------------------
# 9. CX-CIDS-1 Permanent Anti-Regression Lock (`_fp64_safe_rmsnorm`)
# ---------------------------------------------------------------------------


def test_cx_cids_1_extreme_scale_rmsnorm_exact_grad_lock() -> None:
    x = torch.tensor([[1e10]], dtype=torch.float32, requires_grad=True)
    w = torch.tensor([1e30], dtype=torch.float32)
    y = cids._fp64_safe_rmsnorm(x, w, eps=1.0)
    y.sum().backward()
    assert x.grad is not None
    assert bool(torch.isfinite(x.grad).all())
    assert abs(float(x.grad.item()) - 1.0) <= 1e-6


@given(
    exp_x=st.integers(min_value=-18, max_value=18),
    exp_w=st.integers(min_value=-12, max_value=18),
)
@settings(max_examples=25, deadline=None, derandomize=True, database=None)
def test_cx_cids_1_hypothesis_finite_grad_across_scales(exp_x: int, exp_w: int) -> None:
    scale_x = float(10.0**exp_x)
    scale_w = float(10.0**exp_w)
    x = torch.tensor(
        [[scale_x, -2.0 * scale_x, 0.5 * scale_x]], dtype=torch.float32, requires_grad=True
    )
    w = torch.tensor([scale_w, scale_w, scale_w], dtype=torch.float32)
    y = cids._fp64_safe_rmsnorm(x, w, eps=1e-6)
    loss = (y / max(scale_w, 1e-12)).sum()
    loss.backward()
    assert x.grad is not None
    assert bool(torch.isfinite(y).all())
    assert bool(torch.isfinite(x.grad).all())
    assert math.isfinite(float(loss.item()))


# ---------------------------------------------------------------------------
# 10. Phase 1 Hostile-Audit Defect Locks (#82 D1-D6)
# ---------------------------------------------------------------------------


def test_d1_omni_5fam_routes_to_f5_and_preserves_rl_mode() -> None:
    import train_and_certify_5families_fp32 as s6

    for cid in s6.EXTENDED_CHAMPION_ORDER:
        spec = s6.resolve_champion_spec(cid, "US_2013", "US")
        fid = s6._resolve_v15_family_id_for_spec(spec)
        assert fid in ("F1", "F2", "F3", "F4", "F5")
    omni_spec = s6.resolve_champion_spec("MARS_TITAN_OMNI_5FAM_APEX", "US_2013", "US")
    omni_fid = s6._resolve_v15_family_id_for_spec(omni_spec)
    assert omni_fid == "F5"
    assert s6._resolve_effective_posttrain_mode(omni_fid, enabled=True, mode="sft_rl") == "sft_rl"
    assert s6._resolve_effective_posttrain_mode(omni_fid, enabled=True, mode="rl") == "rl"
    assert s6._resolve_effective_posttrain_mode("F1", enabled=True, mode="sft_rl") == "sft"
    assert s6._resolve_effective_posttrain_mode("F1", enabled=True, mode="rl") == "off"


def test_d2_granular_evaluator_and_phd_obs_calmar_none_on_zero_dd() -> None:
    import train_and_certify_5families_fp32 as s6

    rng = np.random.default_rng(8202)
    n_sess, n_a = 10, 12
    preds, ys, qs, vols, advs, exps, aids, bounds, days = [], [], [], [], [], [], [], [], []
    off = 0
    for s in range(n_sess):
        # Monotonically profitable signal -> zero max drawdown on 1x net curve
        p = np.linspace(-1.0, 1.0, n_a, dtype=np.float64)
        y = 0.02 * p + 0.005
        q_off = np.array([-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
        q = p[:, None] + q_off[None, :]
        preds.append(p)
        ys.append(y)
        qs.append(q)
        vols.append(np.full(n_a, 0.02))
        advs.append(np.full(n_a, 1e9))
        exps.append(rng.normal(0.0, 1.0, size=(n_a, 4)))
        aids.append(np.arange(n_a, dtype=np.int64))
        bounds.append((off, off + n_a))
        days.append(np.full(n_a, 19500 + s, dtype=np.int64))
        off += n_a
    rep = evaluate_granular_six_dimensions(
        y=np.concatenate(ys),
        pred=np.concatenate(preds),
        bounds=bounds,
        quantiles=np.concatenate(qs),
        volatility=np.concatenate(vols),
        liquidity=np.concatenate(advs),
        exposures=np.concatenate(exps),
        asset_ids=np.concatenate(aids),
        market="US",
        day=np.concatenate(days),
    )
    assert rep["dim6_economics"]["max_drawdown_1x"] == 0.0
    assert rep["dim6_economics"]["calmar_1x"] is None

    obs = s6._compute_phd_observability(
        y_all=np.concatenate(ys),
        pred_all=np.concatenate(preds),
        q_all=np.concatenate(qs),
        bounds_l=bounds,
        ics=[1.0] * n_sess,
        rep_six_dim=rep,
    )
    assert obs["calmar_1x"] is None


def test_d3_safe_torch_load_missing_sha256_sidecar_fails_closed(tmp_path: Path) -> None:
    import train_and_certify_5families_fp32 as s6

    ckpt_p = tmp_path / "strict_ckpt.pt"
    s6._atomic_torch_save_with_sha256({"w": torch.tensor([1.0, 2.0])}, ckpt_p)
    loaded = s6._safe_torch_load(ckpt_p, verify_sha256=True)
    assert torch.equal(loaded["w"], torch.tensor([1.0, 2.0]))

    sha_p = tmp_path / "strict_ckpt.pt.sha256"
    sha_p.unlink()
    with pytest.raises(RuntimeError, match="CHECKPOINT_SHA256_MISSING"):
        s6._safe_torch_load(ckpt_p, verify_sha256=True)


def test_d4_cur03_multiday_horizon_and_matured_ts_ns_and_ev_boundary_purge() -> None:
    import train_and_certify_5families_fp32 as s6

    ns_day = 86_400_000_000_000

    def _mk_npz(
        n_cal: int, *, start_day: int = 19000, mat_offset_days: int | None = None
    ) -> dict[str, dict[str, np.ndarray]]:
        n_a = 4
        cal_day = np.repeat(np.arange(start_day, start_day + n_cal, dtype=np.int64), n_a)
        cal_bounds = np.asarray([(i * n_a, (i + 1) * n_a) for i in range(n_cal)], dtype=np.int64)
        ev_day = np.repeat(np.array([start_day + n_cal], dtype=np.int64), n_a)
        d: dict[str, np.ndarray] = {
            "cal_pred": np.zeros(n_cal * n_a, dtype=np.float32),
            "cal_y": np.zeros(n_cal * n_a, dtype=np.float32),
            "cal_day": cal_day,
            "cal_bounds": cal_bounds,
            "ev_day": ev_day,
        }
        if mat_offset_days is not None:
            d["cal_matured_at_ts_ns"] = (cal_day + int(mat_offset_days)) * ns_day
            d["cal_decision_ts_ns"] = cal_day * ns_day
            d["ev_decision_ts_ns"] = ev_day * ns_day
        return {"F1_super_champ": d}

    # Hostile repro 1: h=5 with cal=19000..19009, ev=19010 MUST fail closed (no bleed into ev!)
    with pytest.raises(ValueError, match="CUR03_INSUFFICIENT_CAL_SESSIONS_AFTER_PURGE"):
        s6._split_cal_disjoint_stage2_vs_rl(_mk_npz(10), purge_days=1, label_horizon_days=5)

    # Hostile repro 2: cal_matured_at_ts_ns at day+5 without label_horizon_days MUST fail closed!
    with pytest.raises(ValueError, match="CUR03_INSUFFICIENT_CAL_SESSIONS_AFTER_PURGE"):
        s6._split_cal_disjoint_stage2_vs_rl(_mk_npz(20, mat_offset_days=5), purge_days=1)

    # Valid multi-day h=5 split (30 cal days, ev at day 19030) purges BOTH s2->rl AND rl->ev!
    s2, rl = s6._split_cal_disjoint_stage2_vs_rl(
        _mk_npz(30, mat_offset_days=5), purge_days=1, label_horizon_days=5
    )
    s2_max = int(np.max(s2["F1_super_champ"]["cal_day"]))
    rl_min = int(np.min(rl["F1_super_champ"]["cal_day"]))
    rl_max = int(np.max(rl["F1_super_champ"]["cal_day"]))
    assert s2_max + 5 < rl_min
    assert rl_max + 5 < 19030


def test_d5_unverified_sm120_sku_rejected_and_b200_tflops_75() -> None:
    gib = 1024**3
    for sku_name, vram_gib, sms in (
        ("NVIDIA GeForce RTX 5060", 8, 30),
        ("NVIDIA GeForce RTX 5060 Ti", 16, 36),
        ("NVIDIA GeForce RTX 5070", 12, 48),
        ("NVIDIA GeForce RTX 5080", 24, 84),
        ("NVIDIA GeForce RTX 5090", 32, 170),
    ):
        with pytest.raises(ValueError, match="UNSUPPORTED_UNVERIFIED_SM120_SKU"):
            _build_local_cuda_hardware_profile(
                device_name=sku_name,
                cap_major=12,
                cap_minor=0,
                per_device_vram_bytes=[vram_gib * gib],
                sms_per_device=sms,
                is_integrated=False,
                cpu_cores=16,
                host_total_bytes=64 * gib,
                host_available_bytes=48 * gib,
            )

    b200 = get_hardware_profile("b200_sm100")
    assert b200.fp32_strict_tflops == pytest.approx(75.0)
    assert b200.bandwidth_gbs == pytest.approx(7700.0)


def test_d6_posttrain_overlay_and_recurrent_state_persist_and_restore(tmp_path: Path) -> None:
    import train_and_certify_5families_fp32 as s6

    from mars_titan.v15.tier_b.v15_frontier_integration import ResidualExecutionOverlayPolicy

    torch.manual_seed(8206)
    ov_orig = ResidualExecutionOverlayPolicy(hidden_dim=32, max_delta=0.15, max_abs_weight=0.05)
    with torch.no_grad():
        for p in ov_orig.parameters():
            p.add_(0.05)
    ov_orig.eval()
    ov_sd = s6._tree_to_cpu_clone(ov_orig.state_dict())

    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(3, 4)).sum().backward()
    opt.step()
    dg = torch.Generator().manual_seed(17)
    policy_fp = s6._stopping_policy_fingerprint(
        stop_mode="fixed",
        min_abs_erank=1.005,
        min_erank_ratio=0.0,
        overfit_gap_patience=3,
        overfit_gap_tol=0.025,
    )
    ckpt_p = tmp_path / "last_checkpoint.pt"
    s6._atomic_torch_save_with_sha256(
        dict(
            record_id="rec_ov",
            stopping_policy_fingerprint=policy_fp,
            epochs_run=1,
            opt_steps_done=1,
            wd_step_cur=0,
            wd_total_steps=1,
            best_val_ic=0.1,
            best_val_score=0.1,
            best_val_epoch=1,
            model_state_dict=s6._tree_to_cpu_clone(model.state_dict()),
            optimizer_state_dict=s6._tree_to_cpu_clone(opt.state_dict()),
            best_sd=s6._tree_to_cpu_clone(model.state_dict()),
            conv_ctrl_state=None,
            weight_ema_state=None,
            asam_state=None,
            drop_gen_state=dg.get_state().detach().cpu(),
            soup_state=None,
            recurrent_state={"h": torch.tensor([3.25, -1.5])},
            v15_posttrain_overlay_sd=ov_sd,
        ),
        ckpt_p,
    )
    res = s6._try_resume_five_family_checkpoint(
        last_ckpt_p=ckpt_p,
        record_id="rec_ov",
        cur_policy_fp=policy_fp,
        reopen_false_erank_guard=False,
        eff_max_epochs=1,
        model=model,
        opt=opt,
        conv_ctrl=None,
        soup=None,
        weight_ema=None,
        asam=None,
        drop_gen=dg,
        defaults=dict(
            best_val_ic=-1e9,
            best_val_score=-1e9,
            best_val_epoch=0,
            opt_steps_done=0,
            wd_step_cur=0,
            wd_total_steps=1,
        ),
        device=torch.device("cpu"),
    )
    assert res is not None
    assert res["v15_posttrain_overlay_sd"] is not None
    assert torch.equal(res["recurrent_state"]["h"], torch.tensor([3.25, -1.5]))

    ov_restored = s6._restore_v15_posttrain_overlay_from_sd(
        res["v15_posttrain_overlay_sd"], device=torch.device("cpu"), max_abs_weight=0.05
    )
    wb = torch.tensor([0.04, -0.04, 0.02, -0.02], dtype=torch.float32)
    az = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32)
    vz = torch.tensor([0.2, 0.1, -0.2, -0.1], dtype=torch.float32)
    wp = torch.zeros_like(wb)
    with torch.no_grad():
        w_orig, _ = ov_orig(wb, az, vz, wp, noise=None)
        w_rest, _ = ov_restored(wb, az, vz, wp, noise=None)
    assert torch.equal(w_orig, w_rest)

    # Non-finite overlay tensor fails closed in Phase A!
    bad_ov_sd = copy.deepcopy(ov_sd)
    first_k = next(iter(bad_ov_sd))
    bad_ov_sd[first_k] = torch.full_like(bad_ov_sd[first_k], float("nan"))
    bad_p = tmp_path / "bad_ov.pt"
    s6._atomic_torch_save_with_sha256(
        dict(
            record_id="rec_ov",
            stopping_policy_fingerprint=policy_fp,
            epochs_run=1,
            opt_steps_done=1,
            wd_step_cur=0,
            wd_total_steps=1,
            best_val_ic=0.1,
            best_val_score=0.1,
            best_val_epoch=1,
            model_state_dict=s6._tree_to_cpu_clone(model.state_dict()),
            optimizer_state_dict=s6._tree_to_cpu_clone(opt.state_dict()),
            best_sd=s6._tree_to_cpu_clone(model.state_dict()),
            conv_ctrl_state=None,
            weight_ema_state=None,
            asam_state=None,
            drop_gen_state=dg.get_state().detach().cpu(),
            soup_state=None,
            v15_posttrain_overlay_sd=bad_ov_sd,
        ),
        bad_p,
    )
    with pytest.raises(RuntimeError, match="Non-finite or invalid overlay tensor"):
        s6._try_resume_five_family_checkpoint(
            last_ckpt_p=bad_p,
            record_id="rec_ov",
            cur_policy_fp=policy_fp,
            reopen_false_erank_guard=False,
            eff_max_epochs=1,
            model=model,
            opt=opt,
            conv_ctrl=None,
            soup=None,
            weight_ema=None,
            asam=None,
            drop_gen=dg,
            defaults=dict(
                best_val_ic=-1e9,
                best_val_score=-1e9,
                best_val_epoch=0,
                opt_steps_done=0,
                wd_step_cur=0,
                wd_total_steps=1,
            ),
            device=torch.device("cpu"),
        )

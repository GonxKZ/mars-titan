"""Exhaustive 4-Pillar Test Suite for V15 Tier B Mejoras B & C:
- ``MarketPhysicsJEPA`` (`src/mars_titan/v15/tier_b/market_physics_jepa.py`)
- ``RegimeShiftKillSwitch`` & ``OrthogonalRegimeMoERouter``
  (`src/mars_titan/v15/tier_b/regime_killswitch_ttt.py`)

Implements ALL 4 mandatory testing pillars:
  1. Numerical gradient verification (`torch.autograd.gradcheck` in native FP64).
  2. Differential testing against independent exact FP64 / Tier A references.
  3. Property-based testing (`hypothesis` `@given` with `derandomize=True`).
  4. Mutation / positive-control fault-injection testing (0 surviving mutants).
"""

from __future__ import annotations

import datetime as dt
import math
from enum import StrEnum

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.autograd import gradcheck

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZONS,
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    NS_PER_DAY,
    HorizonId,
)
from mars_titan.v15.contracts.types import (
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    INTRADAY_ERA_START_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import assert_zero_drift_disabled
from mars_titan.v15.stats.certification_v15 import shiryaev_roberts_e_detector, wwz26_e_value
from mars_titan.v15.tier_b.market_physics_jepa import (
    CANONICAL_12_INTRADAY_MASK,
    CANONICAL_12_MIN_DURATION_NS,
    INACTIVE_FM8_PARTITION_ID,
    NUM_JEPA_HORIZONS,
    PADDING_TS_NS,
    MarketPhysicsJEPA,
    MarketPhysicsJEPAConfig,
    MarketPhysicsTargets,
    _load_exchange_session_schedule_ns,
    build_physics_presence_flags,
    derive_market_calendar_target_end_ts_ns,
    produce_fm8_partitioned_physics_targets,
    produce_market_physics_targets_from_panel,
    produce_orderflow_liquidity_target_fp64,
    produce_rmt_absorption_shift_target_fp64,
    produce_tail_shape_target_fp64,
    produce_vol_jump_vrp_target_fp64,
    recommended_ema_momentum,
    sigreg_anticollapse_loss_fp64,
    summarize_tail_shape_from_19q_fp64,
    validate_temporal_separation,
    vicreg_anticollapse_loss_fp64,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    NUM_MACRO_VOL_REGIMES,
    KillSwitchConfig,
    MacroVolRegime,
    OrthogonalRegimeMoEConfig,
    OrthogonalRegimeMoERouter,
    RegimeAlertLevel,
    RegimeShiftKillSwitch,
    _selective_risk_eb_ucb_fp64,
    apply_exposure_cap,
    apply_ttt_brake,
    encode_fm8_partition_id,
    load_state_dict_atomic,
    min_zero_loss_certifiable_blocks,
    miras_yaad_pseudo_huber_scale,
    normalized_shannon_entropy_fp64,
)

# Canonical pre-1992 and post-2000 Mode A timestamps (signed int64 UTC ns)
TS_1985_MID: int = 487_641_600_000_000_000  # 1985-06-15T00:00:00Z (< 1992-01-01Z)
TS_2001_MID: int = 992_563_200_000_000_000  # 2001-06-15T00:00:00Z (US intraday yes, CN no!)
TS_2015_MID: int = 1_434_326_400_000_000_000  # 2015-06-15T00:00:00Z (in [2000, 2024))
TS_2024_POST: int = SEAL_CUTOFF_TS_NS + NS_PER_DAY  # 2024-01-02T00:00:00Z (>= Mode A seal)

# Canonical legal FM-8 partition IDs
US_STOCK_PID: int = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
US_CRSP_PID: int = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926)
CN_STOCK_PID: int = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
CRYPTO_SPOT_PID: int = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)


def _make_exchange_daily_closes_ns(
    market_id: MarketId,
    start_ts_ns: int,
    n_sessions: int,
) -> np.ndarray:
    """Build ``n_sessions`` consecutive real exchange daily close UTC ns timestamps."""
    if market_id == MarketId.CRYPTO_24X7:
        return start_ts_ns + np.arange(n_sessions, dtype=np.int64) * NS_PER_DAY
    cal_code = "XNYS" if market_id == MarketId.US_EQ else "XSHG"
    _, closes, _, _, _, _, _ = _load_exchange_session_schedule_ns(cal_code)
    if start_ts_ns >= int(closes[0]):
        idx = int(np.searchsorted(closes, start_ts_ns, side="left"))
        return closes[idx : idx + n_sessions].copy()
    out: list[int] = []
    cur_sec = int(start_ts_ns // 1_000_000_000)
    cur_date = (dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(seconds=cur_sec)).date()
    while len(out) < n_sessions:
        if cur_date.weekday() < 5:
            ts_dt = dt.datetime(cur_date.year, cur_date.month, cur_date.day, 21, 0, tzinfo=dt.UTC)
            epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            out.append(int((ts_dt - epoch).total_seconds()) * 10**9)
        cur_date += dt.timedelta(days=1)
    return np.array(out, dtype=np.int64)


def _make_common_us_cn_daily_ts_ns(start_date: dt.date, n_sessions: int) -> np.ndarray:
    """Build ``n_sessions`` UTC 15:00Z clocks on dates open on BOTH XNYS and XSHG."""
    _, _, _, _, xnys_dates, _, _ = _load_exchange_session_schedule_ns("XNYS")
    _, _, _, _, xshg_dates, _, _ = _load_exchange_session_schedule_ns("XSHG")
    common = sorted(d for d in (frozenset(xnys_dates) & frozenset(xshg_dates)) if d >= start_date)
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return np.array(
        [
            int((dt.datetime(d.year, d.month, d.day, 15, 0, tzinfo=dt.UTC) - epoch).total_seconds())
            * 10**9
            for d in common[:n_sessions]
        ],
        dtype=np.int64,
    )


def _make_sample_physics_targets(
    batch: int,
    horizons: int,
    *,
    seed: int = 11,
    dtype: torch.dtype = torch.float32,
) -> MarketPhysicsTargets:
    gen = torch.Generator().manual_seed(seed)
    return MarketPhysicsTargets(
        delta_rmt_top_k=torch.randn((batch, horizons, 4), generator=gen, dtype=dtype),
        rv_jv_vrp_state=torch.randn((batch, horizons, 4), generator=gen, dtype=dtype),
        ofi_vpin_amihud_state=torch.randn((batch, horizons, 4), generator=gen, dtype=dtype),
        tail_shape_state=torch.randn((batch, horizons, 4), generator=gen, dtype=dtype),
    )


# ===========================================================================
# GROUP A: MarketPhysicsJEPA Functional, Temporal, Anti-Collapse & Era Tests
# ===========================================================================


def test_jepa_rejects_temporal_overlap_and_mode_a_seal() -> None:
    cfg = MarketPhysicsJEPAConfig(
        input_dim=16, hidden_dim=16, latent_dim=12, predictor_hidden_dim=24
    )
    jepa = MarketPhysicsJEPA(cfg)

    ctx_x = torch.randn(4, 16, dtype=torch.float32)
    tgt_x = torch.randn(4, NUM_JEPA_HORIZONS, 16, dtype=torch.float32)
    ctx_ts = torch.full((4,), TS_2015_MID, dtype=torch.int64)

    # Exact equality (target_start == context_max) MUST fail closed
    with pytest.raises(ValueError, match="TEMPORAL_SEPARATION_VIOLATION"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=ctx_ts,
            target_start_ts_ns=ctx_ts.clone(),
            target_end_ts_ns=ctx_ts + NS_PER_DAY,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        )

    # Strict overlap (target_start < context_max) MUST fail closed
    with pytest.raises(ValueError, match="TEMPORAL_SEPARATION_VIOLATION"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=ctx_ts,
            target_start_ts_ns=ctx_ts - 1,
            target_end_ts_ns=ctx_ts + NS_PER_DAY,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        )

    # Inverted target window (target_end < target_start) MUST fail closed
    with pytest.raises(ValueError, match="TEMPORAL_ORDER_VIOLATION"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=ctx_ts,
            target_start_ts_ns=ctx_ts + 100,
            target_end_ts_ns=ctx_ts + 50,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        )

    # INT64_MIN sentinel and float timestamp MUST fail closed
    with pytest.raises(ValueError, match="INT64_MIN"):
        validate_temporal_separation(INT64_MIN, TS_2015_MID, target_end_ts_ns=TS_2015_MID)
    with pytest.raises(TypeError, match="int64"):
        validate_temporal_separation(torch.tensor([1.0]), torch.tensor([2.0]))

    # Mode A hard seal (< 2024-01-01T00:00:00Z) MUST reject post-2024 targets
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=ctx_ts,
            target_start_ts_ns=torch.full((4,), SEAL_CUTOFF_TS_NS, dtype=torch.int64),
            target_end_ts_ns=torch.full((4,), SEAL_CUTOFF_TS_NS + NS_PER_DAY, dtype=torch.int64),
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Mode B allows >= 2024-01-01Z cleanly (with explicit target_end_ts_ns)
    out_b = jepa.compute_pretraining_loss(
        context_x=ctx_x,
        target_x=tgt_x,
        context_max_avail_ts_ns=torch.full((4,), TS_2024_POST, dtype=torch.int64),
        target_start_ts_ns=torch.full((4,), TS_2024_POST + NS_PER_DAY, dtype=torch.int64),
        target_end_ts_ns=torch.full((4,), TS_2024_POST + 2 * NS_PER_DAY, dtype=torch.int64),
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        data_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert math.isfinite(float(out_b.total_loss.item()))

    # Strict IEEE FP32/FP64 policy rejects float16
    with pytest.raises(TypeError, match="FP32/FP64"):
        jepa.encode_context(ctx_x.half())

    # Active NaN rejected fail-closed
    bad_x = ctx_x.clone()
    bad_x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        jepa.encode_context(bad_x)


def test_jepa_stop_gradient_ema_target_and_update() -> None:
    cfg = MarketPhysicsJEPAConfig(
        input_dim=16, hidden_dim=16, latent_dim=12, predictor_hidden_dim=24
    )
    jepa = MarketPhysicsJEPA(cfg)

    for p in jepa.target_encoder.parameters():
        assert p.requires_grad is False

    gen = torch.Generator().manual_seed(77)
    ctx_x = torch.randn(8, 16, generator=gen, dtype=torch.float32)
    tgt_x = torch.randn(8, NUM_JEPA_HORIZONS, 16, generator=gen, dtype=torch.float32)
    ctx_ts = torch.full((8,), TS_2015_MID, dtype=torch.int64)
    tgt_ts = ctx_ts + NS_PER_DAY
    tgt_end = tgt_ts + NS_PER_DAY
    targets = _make_sample_physics_targets(8, NUM_JEPA_HORIZONS, seed=78)

    out = jepa.compute_pretraining_loss(
        context_x=ctx_x,
        target_x=tgt_x,
        context_max_avail_ts_ns=ctx_ts,
        target_start_ts_ns=tgt_ts,
        target_end_ts_ns=tgt_end,
        physics_targets=targets,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert out.z_target_detached.requires_grad is False
    out.total_loss.backward()

    # Exact 0.000e+00 gradients on every EMA target parameter
    for p in jepa.target_encoder.parameters():
        assert p.grad is None

    # Context encoder & predictor received live finite non-zero gradients
    ctx_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for p in jepa.context_encoder.parameters()
        if p.grad is not None
    )
    assert ctx_grad_norm > 0.0 and math.isfinite(ctx_grad_norm)

    # Defense-in-depth: even if caller forcibly sets requires_grad_(True) on target_encoder,
    # encode_target_nograd STILL blocks all gradient flow!
    jepa.zero_grad()
    for p in jepa.target_encoder.parameters():
        p.requires_grad_(True)
    out2 = jepa.compute_pretraining_loss(
        context_x=ctx_x,
        target_x=tgt_x,
        context_max_avail_ts_ns=ctx_ts,
        target_start_ts_ns=tgt_ts,
        target_end_ts_ns=tgt_end,
        physics_targets=targets,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    out2.total_loss.backward()
    for p in jepa.target_encoder.parameters():
        assert p.grad is None

    # Verify exact FP64 EMA update math
    with torch.no_grad():
        for p in jepa.context_encoder.parameters():
            p.add_(0.25)
    before_tgt = [p.detach().clone().double() for p in jepa.target_encoder.parameters()]
    ctx_vals = [p.detach().clone().double() for p in jepa.context_encoder.parameters()]
    m_used = jepa.update_ema_target(momentum=0.90)
    assert m_used == 0.90
    assert int(jepa.ema_step_count.item()) == 1
    for p_after, p_old, p_ctx in zip(
        jepa.target_encoder.parameters(), before_tgt, ctx_vals, strict=True
    ):
        assert p_after.requires_grad is False
        expected = (0.90 * p_old + 0.10 * p_ctx).to(dtype=p_after.dtype)
        assert float((p_after - expected).abs().max().item()) <= 1e-6

    assert 0.996 <= recommended_ema_momentum(5, 100) <= 1.0


def test_jepa_vicreg_and_sigreg_anticollapse() -> None:
    gen = torch.Generator().manual_seed(101)
    healthy = torch.randn(128, 16, generator=gen, dtype=torch.float64)
    collapsed = torch.full((128, 16), 3.14159, dtype=torch.float64)

    # Collinear embeddings: every feature is an identical copy of feature 0 (unit variance, max cov)
    col0 = torch.randn(128, 1, generator=gen, dtype=torch.float64)
    col0 = (col0 - col0.mean()) / col0.std()
    collinear = col0.expand(128, 16).clone()

    vic_healthy = vicreg_anticollapse_loss_fp64(healthy, allow_unkeyed_single_partition=True)
    vic_collapsed = vicreg_anticollapse_loss_fp64(collapsed, allow_unkeyed_single_partition=True)
    vic_collinear = vicreg_anticollapse_loss_fp64(collinear, allow_unkeyed_single_partition=True)

    # Collapsed constant embeddings penalized heavily on variance hinge vs healthy
    assert float(vic_collapsed.variance_loss.item()) > 0.95
    assert float(vic_healthy.variance_loss.item()) < 0.15
    assert float(vic_collapsed.total_anticollapse_loss.item()) > 5.0 * float(
        vic_healthy.total_anticollapse_loss.item()
    )

    # Collinear redundant embeddings penalized heavily on off-diagonal covariance
    assert float(vic_collinear.covariance_loss.item()) > 10.0
    assert float(vic_healthy.covariance_loss.item()) < 0.5

    # SIGReg Epps-Pulley penalizes collapsed embeddings strongly vs healthy isotropic Gaussian
    sig_healthy = sigreg_anticollapse_loss_fp64(healthy, allow_unkeyed_single_partition=True)
    sig_collapsed = sigreg_anticollapse_loss_fp64(collapsed, allow_unkeyed_single_partition=True)
    assert float(sig_collapsed.item()) > 10.0 * float(sig_healthy.item())

    # Heavy-tailed crisis spike (|h| ~ 1e4): SIGReg gradients remain provably bounded & finite!
    spike = healthy.clone()
    spike[0] = 1e4
    spike.requires_grad_(True)
    sig_spike = sigreg_anticollapse_loss_fp64(
        spike, n_slices=32, sigma=1.0, allow_unkeyed_single_partition=True
    )
    sig_spike.backward()
    assert spike.grad is not None
    assert bool(torch.isfinite(spike.grad).all().item())
    # Exact LeJEPA Thm 4 bound per direction <= 4 * sigma^2 / N -> norm per row bounded tightly
    assert float(spike.grad[0].abs().max().item()) <= 4.0 / 128.0 + 1e-6

    # Single-sample edge case (M < 2) yields exact finite 0.0 without NaN grads
    single = torch.randn(1, 16, dtype=torch.float64, requires_grad=True)
    vic_1 = vicreg_anticollapse_loss_fp64(single, allow_unkeyed_single_partition=True)
    sig_1 = sigreg_anticollapse_loss_fp64(single, allow_unkeyed_single_partition=True)
    assert vic_1.active is False
    assert float(vic_1.total_anticollapse_loss.item()) == 0.0
    assert float(sig_1.item()) == 0.0
    (vic_1.total_anticollapse_loss + sig_1).backward()
    assert single.grad is not None and float(single.grad.abs().max().item()) == 0.0


def test_jepa_pre1992_era_absent_intraday_zero_grad() -> None:
    cfg = MarketPhysicsJEPAConfig(
        input_dim=16,
        hidden_dim=16,
        latent_dim=12,
        predictor_hidden_dim=24,
        require_post1992_for_ofi_vpin=True,
    )
    jepa = MarketPhysicsJEPA(cfg)

    gen = torch.Generator().manual_seed(55)
    b = 8
    ctx_x = torch.randn(b, 16, generator=gen, dtype=torch.float32)
    tgt_x = torch.randn(b, NUM_JEPA_HORIZONS, 16, generator=gen, dtype=torch.float32)
    # Inject NaNs into pre-1992 intraday slots (0..5) to verify honest masking never leaks NaNs!
    tgt_x[:, :6, :] = float("nan")

    targets = _make_sample_physics_targets(b, NUM_JEPA_HORIZONS, seed=56)
    assert targets.ofi_vpin_amihud_state is not None
    assert targets.delta_rmt_top_k is not None
    # Inject NaNs in pre-1992 intraday targets & entire flow target tensor
    targets.delta_rmt_top_k[:, :6, :] = float("nan")
    targets.ofi_vpin_amihud_state[:, :, :] = float("nan")

    ctx_ts = torch.full((b,), TS_1985_MID, dtype=torch.int64)
    tgt_ts = ctx_ts + NS_PER_DAY
    tgt_end = tgt_ts + NS_PER_DAY

    out = jepa.compute_pretraining_loss(
        context_x=ctx_x,
        target_x=tgt_x,
        context_max_avail_ts_ns=ctx_ts,
        target_start_ts_ns=tgt_ts,
        target_end_ts_ns=tgt_end,
        physics_targets=targets,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )

    # Intraday slots 0..5 MUST be [ERA_ABSENT] = -1; daily+ slots 6..11 MUST be FRESH = +1
    assert bool((out.horizon_presence_flags[:, :6] == ERA_ABSENT).all().item())
    assert bool((out.horizon_presence_flags[:, 6:] == int(EraTag.FRESH)).all().item())
    assert out.head_active_counts["ofi_vpin_amihud_state"] == 0
    assert out.head_active_counts["delta_rmt_top_k"] == b * 6
    assert math.isfinite(float(out.total_loss.item()))

    out.total_loss.backward()

    # Exact 0.000e+00 grad on masked flow_head AND masked intraday horizon embeddings 0..5!
    assert jepa.flow_head.weight.grad is not None
    assert jepa.flow_head.bias.grad is not None
    assert float(jepa.flow_head.weight.grad.abs().max().item()) == 0.0
    assert float(jepa.flow_head.bias.grad.abs().max().item()) == 0.0

    h_grad = jepa.latent_predictor.horizon_embeddings.weight.grad
    assert h_grad is not None
    assert float(h_grad[:6].abs().max().item()) == 0.0
    assert float(h_grad[6:].abs().max().item()) > 0.0

    # Active daily+ heads receive finite non-zero gradients
    for head in (jepa.rmt_head, jepa.vol_head, jepa.tail_head):
        assert head.weight.grad is not None
        assert bool(torch.isfinite(head.weight.grad).all().item())
        assert float(head.weight.grad.abs().max().item()) > 0.0

    # Case 2: Pre-1992 intraday-only batch -> ALL 4 physics heads receive literal 0.000e+00 grad!
    jepa.zero_grad()
    intraday_slots = [0, 1, 2, 3, 4, 5]
    targets_intra = _make_sample_physics_targets(b, 6, seed=57)
    out_intra = jepa.compute_pretraining_loss(
        context_x=ctx_x,
        target_x=torch.zeros(b, 6, 16, dtype=torch.float32),
        context_max_avail_ts_ns=ctx_ts,
        target_start_ts_ns=tgt_ts,
        target_end_ts_ns=tgt_end,
        horizon_slots=intraday_slots,
        physics_targets=targets_intra,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    out_intra.total_loss.backward()
    for head in (jepa.rmt_head, jepa.vol_head, jepa.flow_head, jepa.tail_head):
        assert head.weight.grad is not None
        assert float(head.weight.grad.abs().max().item()) == 0.0

    # Case 3: Trying to forge FRESH=+1 on pre-1992 intraday MUST raise ValueError fail-closed!
    forged_presence = torch.ones((b, NUM_JEPA_HORIZONS), dtype=torch.int8)
    with pytest.raises(ValueError, match="ERA_HONESTY_VIOLATION"):
        build_physics_presence_flags(ctx_ts, explicit_presence_flags=forged_presence)


def test_jepa_disabled_zero_drift_rng_isolation_single_zero_and_tail19q() -> None:
    # 1. Isolated init RNG check (enabled=False AND enabled=True never mutate global RNG)
    torch.manual_seed(999)
    ref_draw = torch.randn(12, dtype=torch.float32)

    torch.manual_seed(999)
    jepa_off = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=16, hidden_dim=16, latent_dim=12, enabled=False)
    )
    draw_after_off = torch.randn(12, dtype=torch.float32)
    assert_zero_drift_disabled(draw_after_off, ref_draw, label="jepa_off_rng_isolation")

    torch.manual_seed(999)
    jepa_on = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=16, hidden_dim=16, latent_dim=12, enabled=True)
    )
    draw_after_on = torch.randn(12, dtype=torch.float32)
    assert_zero_drift_disabled(draw_after_on, ref_draw, label="jepa_on_rng_isolation")

    # 2. enabled=False => literal 0.000e+00 drift on bridge_hidden
    hidden = torch.randn(2, 5, 16, dtype=torch.float32)
    out_off = jepa_off.bridge_hidden(hidden)
    assert out_off is hidden
    assert_zero_drift_disabled(out_off, hidden, label="jepa_bridge_disabled")

    # 3. Single-Zero W_out=0 init => 0.000e+00 initial diff + live step-0 W_out grad + step-1 enc
    out_step0 = jepa_on.bridge_hidden(hidden)
    assert_zero_drift_disabled(out_step0, hidden, label="jepa_single_zero_init")

    target_h = torch.randn_like(hidden)
    loss0 = ((out_step0 - target_h) ** 2).mean()
    loss0.backward()
    assert jepa_on.w_out.weight.grad is not None
    assert float(jepa_on.w_out.weight.grad.abs().max().item()) > 0.0

    # Take 1 SGD step -> encoder receives live non-zero gradient on step 1
    with torch.no_grad():
        jepa_on.w_out.weight.sub_(0.1 * jepa_on.w_out.weight.grad)
    jepa_on.zero_grad()
    out_step1 = jepa_on.bridge_hidden(hidden)
    assert float((out_step1 - hidden).abs().max().item()) > 0.0
    ((out_step1 - target_h) ** 2).mean().backward()
    enc_grad_max = max(
        float(p.grad.abs().max().item())
        for p in jepa_on.context_encoder.parameters()
        if p.grad is not None
    )
    assert enc_grad_max > 0.0

    # 4. Extreme 1929/2008/2020 hidden state |h| ~ 1e4 stays finite
    extreme_h = torch.randn(4, 16, dtype=torch.float32) * 1e4
    out_ext = jepa_on.bridge_hidden(extreme_h)
    assert bool(torch.isfinite(out_ext).all().item())

    # 5. Canonical 19Q + p_ruin tail-shape summary verification
    taus = torch.tensor(CANONICAL_19Q_TAUS, dtype=torch.float64)
    # Asymmetric left-skewed quantile curve
    q_log = (taus - 0.50) * 0.20 - 0.15 * torch.relu(0.50 - taus) ** 2
    p_ruin = torch.tensor([0.02], dtype=torch.float64)
    summary = summarize_tail_shape_from_19q_fp64(q_log.unsqueeze(0), p_ruin)
    assert summary.shape == (1, 4)
    assert bool(torch.isfinite(summary).all().item())
    assert float(summary[0, 0].item()) < 0.0  # negative Bowley skew
    assert float(summary[0, 1].item()) > 0.0  # positive Moors tail span
    assert float(summary[0, 2].item()) > 0.0  # positive left-tail ES severity
    expected_ruin_logit = math.log((0.02 + 1e-6) / (0.98 + 1e-6))
    assert abs(float(summary[0, 3].item()) - expected_ruin_logit) < 1e-12
    assert len(CANONICAL_12_HORIZONS) == NUM_JEPA_HORIZONS == 12
    assert CANONICAL_12_INTRADAY_MASK == (
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    )


# ===========================================================================
# GROUP B: RegimeShiftKillSwitch Causal, Shock & Fail-Closed Tests
# ===========================================================================


def _commit_and_step_wwz(
    ks: RegimeShiftKillSwitch,
    *,
    start_ts: int,
    mat_ts: int,
    loss: float,
    var_loss: float,
    es_loss: float,
    **step_kwargs: object,
):
    """Prospectively register a WWZ26 forecast at ``start_ts``, deliver at ``mat_ts``, and step."""
    fid = ks.register_wwz26_forecast(
        bet_start_ts_ns=start_ts,
        bet_matured_ts_ns=mat_ts,
        var_loss=var_loss,
        es_loss=es_loss,
        register_ts_ns=start_ts,
    )
    ks.deliver_wwz26_outcome(forecast_id=fid, realized_loss=loss, current_ts_ns=mat_ts)
    return ks.step(decision_ts_ns=mat_ts, **step_kwargs)  # type: ignore[arg-type]


def _build_calm_stream(n_steps: int = 100, *, seed: int = 123) -> list[dict[str, object]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    events: list[dict[str, object]] = []
    # Standard normal loss L ~ N(0, 0.01^2): VaR_0.05 = 0.0164485, ES_0.05 = 0.0206271
    var_95 = 0.016448536269514722
    es_95 = 0.020627128075074257
    for t in range(n_steps):
        ts = TS_2015_MID + t * NS_PER_DAY
        obs = rng.normal(0.0, 0.01, size=(4,))
        loss = float(rng.normal(0.0, 0.01))
        events.append(
            {
                "decision_ts_ns": ts,
                "realized_loss": loss,
                "var_loss": var_95,
                "es_loss": es_95,
                "bet_start_ts_ns": ts,
                "bet_matured_ts_ns": ts + NS_PER_DAY,
                "obs_vector": obs,
                "router_probs": np.array([0.88, 0.04, 0.04, 0.04], dtype=np.float64),
                "conformal_risk_ucb": 0.025,
            }
        )
    return events


def test_killswitch_zero_future_mutation_invariance_and_delayed_maturity() -> None:
    base_events = _build_calm_stream(100, seed=202)
    ks_a = RegimeShiftKillSwitch()
    ks_b = RegimeShiftKillSwitch()

    mutated_events = [dict(ev) for ev in base_events]
    cut = 60
    for t in range(cut + 1, len(mutated_events)):
        mutated_events[t]["realized_loss"] = 0.50
        mutated_events[t]["obs_vector"] = np.full(4, 5.0, dtype=np.float64)
        mutated_events[t]["router_probs"] = np.full(4, 0.25, dtype=np.float64)
        mutated_events[t]["conformal_risk_ucb"] = 0.99

    dec_a = ks_a.evaluate_stream(base_events)
    dec_b = ks_b.evaluate_stream(mutated_events)

    # Exact 0.000e+00 drift on every decision <= cut
    for t in range(cut + 1):
        assert dec_a[t].ttt_lr_scale == dec_b[t].ttt_lr_scale
        assert dec_a[t].gross_exposure_cap == dec_b[t].gross_exposure_cap
        assert dec_a[t].combined_stress == dec_b[t].combined_stress
        assert dec_a[t].edet_sr_max_ratio == dec_b[t].edet_sr_max_ratio
        assert dec_a[t].turbulence_zscore == dec_b[t].turbulence_zscore
        assert dec_a[t].router_entropy_norm == dec_b[t].router_entropy_norm
        assert dec_a[t].regime_alert_level == dec_b[t].regime_alert_level

    # Post-cut crisis shock MUST trigger structural break abstention in mutated stream
    assert dec_b[-1].regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert dec_b[-1].ttt_lr_scale == 0.0
    assert dec_b[-1].gross_exposure_cap == 0.0

    # Delayed-maturity queue test: loss submitted at t=10 maturing at t=20 MUST NOT leak at t=10..19
    ks_delay = RegimeShiftKillSwitch()
    ks_clean = RegimeShiftKillSwitch()
    for t in range(25):
        ts = TS_2015_MID + t * NS_PER_DAY
        kwargs_clean: dict[str, object] = {
            "decision_ts_ns": ts,
            "router_probs": np.array([0.9, 0.04, 0.03, 0.03]),
        }
        kwargs_delay = dict(kwargs_clean)
        if t == 10:
            kwargs_delay.update(
                realized_loss=5.0,
                var_loss=0.02,
                es_loss=0.02,  # boundary violation -> E = +inf upon maturity!
                bet_start_ts_ns=ts,
                bet_matured_ts_ns=TS_2015_MID + 20 * NS_PER_DAY,
            )
        d_c = ks_clean.step(**kwargs_clean)
        d_d = ks_delay.step(**kwargs_delay)
        if t < 20:
            assert d_d.ttt_lr_scale == d_c.ttt_lr_scale
            assert d_d.gross_exposure_cap == d_c.gross_exposure_cap
            assert d_d.edet_alarm_active is False
            if t >= 10:
                assert d_d.n_pending_immature == 1
        elif t == 20:
            assert d_d.edet_alarm_active is True
            assert d_d.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
            assert d_d.ttt_lr_scale == 0.0
            assert d_d.gross_exposure_cap == 0.0


def test_killswitch_calm_stationary_stays_normal() -> None:
    events = _build_calm_stream(120, seed=303)
    ks = RegimeShiftKillSwitch()
    decisions = ks.evaluate_stream(events)

    normal_frac = sum(d.regime_alert_level == RegimeAlertLevel.NORMAL for d in decisions) / len(
        decisions
    )
    assert normal_frac >= 0.95
    assert decisions[-1].regime_alert_level == RegimeAlertLevel.NORMAL
    assert decisions[-1].ttt_lr_scale >= 0.95
    assert decisions[-1].gross_exposure_cap >= 0.95


def test_killswitch_2008_2020_structural_break_and_flash_crash_abstain() -> None:
    # Scenario A: Sustained 2008/2020 tail-loss structural break via WWZ26 E-Detector
    events = _build_calm_stream(80, seed=404)
    for t in range(55, 80):
        events[t]["realized_loss"] = 0.15  # > 7x ES_95 -> massive WWZ26 e-value explosion
    ks_break = RegimeShiftKillSwitch()
    decs_break = ks_break.evaluate_stream(events)
    pre_break_normal = (
        sum(d.regime_alert_level == RegimeAlertLevel.NORMAL for d in decs_break[:55]) / 55.0
    )
    assert pre_break_normal >= 0.90
    assert decs_break[54].regime_alert_level == RegimeAlertLevel.NORMAL
    assert any(d.edet_alarm_active for d in decs_break[55:])
    final_d = decs_break[-1]
    assert final_d.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert final_d.ttt_lr_scale == 0.0
    assert final_d.ttt_momentum_scale == 0.0
    assert final_d.gross_exposure_cap == 0.0
    assert apply_ttt_brake(1e-3, final_d) == 0.0
    weights_in = np.array([0.4, -0.3, 0.2, -0.1], dtype=np.float64)
    weights_out = apply_exposure_cap(weights_in, final_d)
    assert isinstance(weights_out, np.ndarray)
    assert float(np.sum(np.abs(weights_out))) == 0.0

    # Scenario B: Single-tick flash-crash spike (12-sigma correlated jump)
    events_fc = _build_calm_stream(70, seed=405)
    events_fc[62]["obs_vector"] = np.array([0.12, -0.12, 0.12, -0.12], dtype=np.float64)
    # Inject second shock at t=65 to prove baseline was NOT poisoned by tick 62!
    events_fc[65]["obs_vector"] = np.array([-0.12, 0.12, -0.12, 0.12], dtype=np.float64)
    ks_fc = RegimeShiftKillSwitch()
    decs_fc = ks_fc.evaluate_stream(events_fc)
    assert decs_fc[61].regime_alert_level == RegimeAlertLevel.NORMAL
    for shock_t in (62, 65):
        assert decs_fc[shock_t].flash_crash_triggered is True
        assert decs_fc[shock_t].regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
        assert decs_fc[shock_t].ttt_lr_scale == 0.0
        assert decs_fc[shock_t].ttt_momentum_scale == 0.0
        assert decs_fc[shock_t].gross_exposure_cap == 0.0

    # Scenario C: Conformal selective risk violation + SAR/DeYO low-entropy collapse + MIRAS-Yaad
    ks_conf = RegimeShiftKillSwitch(
        KillSwitchConfig(conformal_alpha=0.05, conformal_break_margin=0.05)
    )
    d_ok = ks_conf.step(decision_ts_ns=TS_2015_MID, conformal_risk_ucb=0.04)
    assert d_ok.regime_alert_level == RegimeAlertLevel.NORMAL
    assert d_ok.gross_exposure_cap == 1.0
    d_breach = ks_conf.step(decision_ts_ns=TS_2015_MID + NS_PER_DAY, conformal_risk_ucb=0.12)
    assert d_breach.conformal_violation is True
    assert d_breach.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_breach.gross_exposure_cap == 0.0
    assert d_breach.ttt_lr_scale == 0.0

    # SAR/DeYO spurious low-entropy collapse: router puts 0.999 on 1 expert during elevated turb!
    ks_sar = RegimeShiftKillSwitch()
    d_sar = ks_sar.step(
        decision_ts_ns=TS_2015_MID,
        turbulence_zscore=3.2,
        router_probs=np.array([0.999, 0.0004, 0.0003, 0.0003], dtype=np.float64),
    )
    assert d_sar.spurious_collapse_detected is True
    assert d_sar.request_fast_weight_reset is True
    assert d_sar.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_sar.ttt_lr_scale == 0.0
    assert d_sar.ttt_momentum_scale == 0.0
    assert d_sar.gross_exposure_cap == 0.0

    # MIRAS-Yaad Pseudo-Huber clipping smoothly bounds extreme shock gradients to delta
    assert miras_yaad_pseudo_huber_scale(0.0, delta=2.0) == 1.0
    assert abs(1e4 * miras_yaad_pseudo_huber_scale(1e4, delta=2.0) - 2.0) < 1e-6

    # Streaming delayed-maturity session-embargoed selective conformal + CA-OCRC integration
    ks_stream_c = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_effective_horizon_sessions=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_alpha=0.05,
            conformal_delta=0.05,
            conformal_break_margin=0.05,
        )
    )
    # Stream 360 clean zero-loss sessions -> forms 180 embargoed blocks (>= 174) -> stays NORMAL!
    dec_clean_last = None
    for t in range(360):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec_clean_last = ks_stream_c.step(
            decision_ts_ns=ts,
            conformal_score=0.95,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_emit_ts_ns=ts,
            conformal_matured_ts_ns=ts + 2 * NS_PER_DAY,
            conformal_include_prob=1.0,
            conformal_session_id=t,
        )
    assert dec_clean_last is not None
    assert dec_clean_last.conformal_ready is True
    assert dec_clean_last.conformal_risk_ucb is not None
    assert dec_clean_last.conformal_risk_ucb <= 0.05
    assert dec_clean_last.conformal_violation is False
    assert dec_clean_last.regime_alert_level == RegimeAlertLevel.NORMAL
    assert dec_clean_last.n_pending_immature == 2

    # Inject 50 high-loss external sessions -> triggers STRUCTURAL_BREAK_ABSTAIN
    dec_c_last = None
    for t in range(360, 410):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec_c_last = ks_stream_c.step(
            decision_ts_ns=ts,
            conformal_loss=0.80,
            conformal_selected=True,
            conformal_emit_ts_ns=ts,
            conformal_matured_ts_ns=ts + 2 * NS_PER_DAY,
            conformal_include_prob=1.0,
            conformal_session_id=t,
            conformal_is_external=True,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"crash_{t}",
        )
    assert dec_c_last is not None
    assert dec_c_last.conformal_ready is True
    assert dec_c_last.conformal_risk_ucb is not None
    assert dec_c_last.conformal_violation is True
    assert dec_c_last.n_pending_immature == 2
    assert dec_c_last.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert dec_c_last.ttt_lr_scale == 0.0 and dec_c_last.gross_exposure_cap == 0.0


def test_killswitch_nonfinite_and_invalid_inputs_fail_closed() -> None:
    # Policy 1 (default="raise"): raises ValueError atomically without mutating state!
    ks_ref = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    ks_mut = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))

    valid_step = {
        "decision_ts_ns": TS_2015_MID,
        "obs_vector": np.array([0.01, -0.01, 0.005, 0.002], dtype=np.float64),
        "router_probs": np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float64),
    }
    ks_ref.step(**valid_step)
    ks_mut.step(**valid_step)

    for bad_kwargs in (
        {"decision_ts_ns": TS_2015_MID + NS_PER_DAY, "turbulence_zscore": float("nan")},
        {"decision_ts_ns": TS_2015_MID + NS_PER_DAY, "turbulence_zscore": float("inf")},
        {
            "decision_ts_ns": TS_2015_MID + NS_PER_DAY,
            "obs_vector": np.array([0.0, float("nan"), 0.0, 0.0]),
        },
        {
            "decision_ts_ns": TS_2015_MID + NS_PER_DAY,
            "router_probs": np.array([0.5, float("inf"), 0.25, 0.25]),
        },
        {"decision_ts_ns": TS_2015_MID + NS_PER_DAY, "conformal_risk_ucb": float("nan")},
        {
            "decision_ts_ns": TS_2015_MID + NS_PER_DAY,
            "realized_loss": float("nan"),
            "var_loss": 0.02,
            "es_loss": 0.03,
        },
        # Incoherent ES < VaR rejected atomically
        {
            "decision_ts_ns": TS_2015_MID + NS_PER_DAY,
            "realized_loss": 0.01,
            "var_loss": 0.05,
            "es_loss": 0.02,
        },
        # Dimension mismatch rejected atomically
        {
            "decision_ts_ns": TS_2015_MID + NS_PER_DAY,
            "obs_vector": np.array([0.01, 0.02]),
        },
    ):
        with pytest.raises(ValueError):
            ks_mut.step(**bad_kwargs)

    # Next valid tick MUST match clean reference bit-identically (proving atomicity!)
    next_valid = {
        "decision_ts_ns": TS_2015_MID + 2 * NS_PER_DAY,
        "obs_vector": np.array([-0.005, 0.004, -0.002, 0.001], dtype=np.float64),
        "router_probs": np.array([0.82, 0.06, 0.06, 0.06], dtype=np.float64),
    }
    assert ks_mut.step(**next_valid) == ks_ref.step(**next_valid)

    # Policy 2 ("abstain"): returns safe full abstention with zero NaNs and zero state corruption
    ks_safe = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    ks_safe.step(**valid_step)
    dec_abstain = ks_safe.step(
        decision_ts_ns=TS_2015_MID + NS_PER_DAY,
        obs_vector=np.array([float("nan"), 0.0, 0.0, 0.0]),
    )
    assert dec_abstain.nonfinite_failsafe_triggered is True
    assert dec_abstain.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert dec_abstain.ttt_lr_scale == 0.0
    assert dec_abstain.gross_exposure_cap == 0.0
    assert math.isfinite(dec_abstain.combined_stress)

    # Non-monotonic timestamp and Mode A seal check
    with pytest.raises(ValueError, match="NON_MONOTONIC"):
        ks_ref.step(decision_ts_ns=TS_2015_MID)
    ks_mode_a = RegimeShiftKillSwitch(KillSwitchConfig(data_mode=DataMode.MODE_A_PRE2024))
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        ks_mode_a.step(decision_ts_ns=SEAL_CUTOFF_TS_NS)


# ===========================================================================
# GROUP C: OrthogonalRegimeMoERouter Functional, Orthogonality & Bridge Tests
# ===========================================================================


def test_orthogonal_moe_disabled_zero_drift_rng_isolation_and_single_zero() -> None:
    torch.manual_seed(777)
    ref_draw = torch.randn(10, dtype=torch.float32)

    torch.manual_seed(777)
    moe_off = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=16, regime_context_dim=4, expert_ffn_dim=20, enabled=False
        )
    )
    assert_zero_drift_disabled(torch.randn(10, dtype=torch.float32), ref_draw, label="moe_off_rng")

    torch.manual_seed(777)
    moe_on = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=16, regime_context_dim=4, expert_ffn_dim=20, enabled=True
        )
    )
    assert_zero_drift_disabled(torch.randn(10, dtype=torch.float32), ref_draw, label="moe_on_rng")

    hidden = torch.randn(2, 8, 16, dtype=torch.float32)
    reg_ctx = torch.randn(2, 8, 4, dtype=torch.float32)

    # enabled=False => exact input object & 0.000e+00 drift
    out_off = moe_off(hidden, regime_context=reg_ctx)
    assert out_off is hidden
    assert_zero_drift_disabled(out_off, hidden, label="moe_disabled_identity")

    # enabled=True at Single-Zero W_out=0 init => 0.000e+00 initial diff
    res0 = moe_on(hidden, regime_context=reg_ctx, return_details=True)
    assert res0.enabled is True
    assert_zero_drift_disabled(res0.output, hidden, label="moe_single_zero_init")
    assert res0.regime_names == (
        MacroVolRegime.CALM_CONTANGO.name,
        MacroVolRegime.STRESS_BACKWARDATION.name,
        MacroVolRegime.INFLATION_RATE_SHOCK.name,
        MacroVolRegime.LIQUIDITY_PANIC.name,
    )

    # Backward at step 0 gives non-zero W_out grad + finite grads on ALL 4 regime specialists
    tgt = torch.randn_like(hidden)
    loss0 = ((res0.output - tgt) ** 2).mean() + res0.total_aux_loss
    loss0.backward()
    assert moe_on.w_out.weight.grad is not None
    assert float(moe_on.w_out.weight.grad.abs().max().item()) > 0.0
    for k_idx, expert in enumerate(moe_on.experts):
        for p in expert.parameters():
            assert p.grad is not None, f"missing grad on regime expert {k_idx}"
            assert bool(torch.isfinite(p.grad).all().item())
            assert float(p.grad.abs().max().item()) > 0.0

    # Step 1 after 1 SGD update: task loss alone flows live finite grads through all 4 regimes
    with torch.no_grad():
        moe_on.w_out.weight.sub_(0.1 * moe_on.w_out.weight.grad)
    moe_on.zero_grad()
    # Explicitly activate all 4 regimes across 4 samples
    priors = torch.eye(NUM_MACRO_VOL_REGIMES, dtype=torch.float32).repeat(4, 1).view(2, 8, 4) * 8.0
    res1 = moe_on(hidden, regime_context=reg_ctx, regime_prior_logits=priors, return_details=True)
    assert float((res1.output - hidden).abs().max().item()) > 0.0
    ((res1.output - tgt) ** 2).mean().backward()
    for k_idx, expert in enumerate(moe_on.experts):
        g_norm = sum(
            float(p.grad.abs().sum().item()) for p in expert.parameters() if p.grad is not None
        )
        assert g_norm > 0.0 and math.isfinite(g_norm), f"dead task grad on expert {k_idx}"


def test_orthogonal_moe_drives_distinct_regime_experts_and_entropy_bridge() -> None:
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=16,
            expert_ffn_dim=16,
            top_k=2,
            lambda_orthogonality=1.0,
        )
    )
    # Deliberately collapse all 4 experts to near-identical weights (max_offdiag ~ 1.0)
    with torch.no_grad():
        base_up = moe.experts[0].w_up.weight.clone()
        base_down = moe.experts[0].w_down.weight.clone()
        gen = torch.Generator().manual_seed(314)
        for k in range(1, NUM_MACRO_VOL_REGIMES):
            moe.experts[k].w_up.weight.copy_(
                base_up + 1e-3 * torch.randn_like(base_up, generator=gen)
            )
            moe.experts[k].w_down.weight.copy_(
                base_down + 1e-3 * torch.randn_like(base_down, generator=gen)
            )

    ortho_before, _, max_cos_before = moe.compute_orthogonality_loss_fp64()
    assert float(max_cos_before.item()) > 0.99
    assert float(ortho_before.item()) > 2.5

    opt = torch.optim.Adam(moe.experts.parameters(), lr=0.05)
    for _ in range(120):
        opt.zero_grad()
        loss_o, _, _ = moe.compute_orthogonality_loss_fp64()
        loss_o.backward()
        opt.step()

    ortho_after, gram_after, max_cos_after = moe.compute_orthogonality_loss_fp64()
    assert float(ortho_after.item()) < 0.01 * float(ortho_before.item())
    assert float(max_cos_after.item()) < 0.05
    # Diagonal norms remain ~1.0 (no zero-weight collapse!)
    diag = torch.diag(gram_after)
    assert bool((diag > 0.99).all().item())

    # Uniform router logits yield router_entropy_norm == 1.0 even with sparse top_k=2!
    moe_u = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=16, expert_ffn_dim=16, top_k=2)
    )
    with torch.no_grad():
        moe_u.router_hidden_proj.weight.zero_()
        moe_u.router_hidden_proj.bias.zero_()
    h_u = torch.randn(4, 16, dtype=torch.float32)
    out_uniform = moe_u(h_u, return_details=True)
    assert float(out_uniform.router_entropy_norm.min().item()) >= 1.0 - 1e-12

    # High entropy from OrthogonalRegimeMoERouter seamlessly escalates RegimeShiftKillSwitch
    ks = RegimeShiftKillSwitch()
    dec_ood = ks.step(
        decision_ts_ns=TS_2015_MID,
        router_entropy_norm=float(out_uniform.router_entropy_norm[0].item()),
    )
    assert dec_ood.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert dec_ood.ttt_lr_scale == 0.0
    assert dec_ood.gross_exposure_cap == 0.0

    # Historical-only Loss-Free bias shifts Top-K selection WITHOUT distorting output weights!
    moe_lf = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=2)
    )
    h_lf = torch.randn(4, 8, dtype=torch.float32)
    # Give expert 0 and 1 highest logits, while expert 2 & 3 had zero past load
    priors_lf = torch.tensor([[1.0, 0.9, 0.7, 0.0]] * 4, dtype=torch.float32)
    res_before_b = moe_lf(
        h_lf,
        regime_prior_logits=priors_lf,
        decision_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
        return_details=True,
    )
    # Historical updates from 50 COMPLETED past sessions strictly prior to future query time!
    last_bias = None
    for s in range(50):
        last_bias = moe_lf.update_historical_load_bias(
            [0.5, 0.5, 0.0, 0.0],
            completed_session_id=s,
            as_of_ts_ns=TS_2015_MID + (s + 1) * NS_PER_DAY,
            fm8_partition_id=US_STOCK_PID,
            update_rate=0.05,
        )
    assert last_bias is not None
    assert float(last_bias[2].item()) > 0.0
    assert float(last_bias[0].item()) < 0.0
    # Query strictly AFTER the 50 completed sessions -> selection shifts to experts 2 & 3
    res_after_b = moe_lf(
        h_lf,
        regime_prior_logits=priors_lf,
        decision_ts_ns=TS_2015_MID + 60 * NS_PER_DAY,
        fm8_partition_id=US_STOCK_PID,
        return_details=True,
    )
    assert float(res_after_b.router_probs[:, 2:].sum().item()) > float(
        res_before_b.router_probs[:, 2:].sum().item()
    )
    # Historical query AT TS_2015_MID (before those sessions) stays bit-identical (0.000e+00)!
    res_past_b = moe_lf(
        h_lf,
        regime_prior_logits=priors_lf,
        decision_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
        return_details=True,
    )
    assert_zero_drift_disabled(
        res_past_b.router_probs, res_before_b.router_probs, label="moe_historical_bias_causality"
    )

    # Extreme |h| = 1e4 produces finite outputs and finite grads
    h_ext = torch.randn(4, 16, dtype=torch.float32) * 1e4
    out_ext = moe_u(h_ext, return_details=True)
    assert bool(torch.isfinite(out_ext.output).all().item())
    (out_ext.output.pow(2).mean() + out_ext.total_aux_loss).backward()
    for p in moe_u.parameters():
        if p.grad is not None:
            assert bool(torch.isfinite(p.grad).all().item())


# ===========================================================================
# PILLAR 1: Numerical Gradient Verification (`torch.autograd.gradcheck` FP64)
# ===========================================================================


def test_pillar1_gradcheck_market_physics_jepa_fp64() -> None:
    cfg = MarketPhysicsJEPAConfig(
        input_dim=4,
        hidden_dim=4,
        latent_dim=4,
        predictor_hidden_dim=6,
        rmt_dim=2,
        vol_dim=2,
        flow_dim=2,
        tail_dim=2,
        sigreg_n_slices=8,
        sigreg_n_knots=9,
        lambda_sigreg=0.3,
        lambda_vicreg_var=0.5,
        lambda_vicreg_cov=0.2,
    )
    jepa = MarketPhysicsJEPA(cfg).double()
    # Non-zero bridge_w_out so bridge_hidden gradients flow through full encoder + bridge
    with torch.no_grad():
        gen_w = torch.Generator().manual_seed(11)
        jepa.bridge_w_out.weight.copy_(
            torch.randn((4, 4), generator=gen_w, dtype=torch.float64) * 0.3
        )

    gen = torch.Generator().manual_seed(12)
    h_in = torch.randn((3, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda x: jepa.bridge_hidden(x),
        (h_in,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Gradcheck standalone C^inf SIGReg anti-collapse loss
    z_sig = torch.randn((5, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda z: sigreg_anticollapse_loss_fp64(
            z, n_slices=8, n_knots=9, seed=19, allow_unkeyed_single_partition=True
        ),
        (z_sig,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Gradcheck MarketPhysicsJEPA.compute_pretraining_loss w.r.t. context_x (away from ReLU kink)
    ctx_x = (torch.randn((5, 4), generator=gen, dtype=torch.float64) * 0.4).requires_grad_(True)
    tgt_x = torch.randn((5, 2, 4), generator=gen, dtype=torch.float64)
    ctx_ts = torch.full((5,), TS_2015_MID, dtype=torch.int64)
    tgt_ts = ctx_ts + NS_PER_DAY
    pt = MarketPhysicsTargets(
        delta_rmt_top_k=torch.randn((5, 2, 2), generator=gen, dtype=torch.float64),
        rv_jv_vrp_state=torch.randn((5, 2, 2), generator=gen, dtype=torch.float64),
        ofi_vpin_amihud_state=torch.randn((5, 2, 2), generator=gen, dtype=torch.float64),
        tail_shape_state=torch.randn((5, 2, 2), generator=gen, dtype=torch.float64),
    )

    def _loss_fn(x: torch.Tensor) -> torch.Tensor:
        return jepa.compute_pretraining_loss(
            context_x=x,
            target_x=tgt_x,
            context_max_avail_ts_ns=ctx_ts,
            target_start_ts_ns=tgt_ts,
            target_end_ts_ns=tgt_ts + 5 * NS_PER_DAY,
            horizon_slots=[6, 8],
            physics_targets=pt,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        ).total_loss

    assert gradcheck(_loss_fn, (ctx_x,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_pillar1_gradcheck_orthogonal_regime_moe_fp64() -> None:
    cfg = OrthogonalRegimeMoEConfig(
        hidden_dim=4,
        regime_context_dim=3,
        expert_ffn_dim=4,
        top_k=None,  # smooth soft routing for exact C^inf gradcheck across all 4 experts
        lambda_load_balance=0.05,
        lambda_orthogonality=0.25,
    )
    moe = OrthogonalRegimeMoERouter(cfg).double()
    with torch.no_grad():
        gen_w = torch.Generator().manual_seed(21)
        moe.w_out.weight.copy_(torch.randn((4, 4), generator=gen_w, dtype=torch.float64) * 0.3)

    gen = torch.Generator().manual_seed(22)
    h_in = torch.randn((3, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    r_in = torch.randn((3, 3), generator=gen, dtype=torch.float64, requires_grad=True)

    # P1-B2-11: Full vector-output gradcheck (every individual coordinate, NO output.sum()
    # cancellation blind spot!) + auxiliary losses gradcheck!
    assert gradcheck(
        lambda h, r: moe(h, regime_context=r, return_details=True).output,
        (h_in, r_in),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert gradcheck(
        lambda h, r: moe(h, regime_context=r, return_details=True).total_aux_loss,
        (h_in, r_in),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    # Also inspect full off-token Jacobian block d(output[i, c]) / d(h[j, :]) == 0 for i != j!
    full_jac_h = torch.autograd.functional.jacobian(
        lambda h: moe(h, regime_context=r_in.detach(), return_details=True).output,
        h_in.detach().clone().requires_grad_(True),
    )  # shape (3, 4, 3, 4)
    for tok_i in range(3):
        for tok_j in range(3):
            if tok_i != tok_j:
                assert float(full_jac_h[tok_i, :, tok_j, :].abs().max().item()) == 0.0

    # P1-B2-11: Gradcheck ACTUAL production `moe.compute_simbal_router_orthogonality_fp64()`
    # RIGHT AT exact orthonormal router weight R^T R == I_4 (probing inside the Charbonnier
    # neighborhood eps=1e-10 << simbal_eps=1e-8) AND near identity (I + 5e-10), plus explicit
    # positive control verifying non-smooth `abs(diff)` kink FAILS the exact same gate!
    r_eye = torch.eye(NUM_MACRO_VOL_REGIMES, dtype=torch.float64, requires_grad=True)

    def _prod_simbal_at_eye(r_w: torch.Tensor) -> torch.Tensor:
        orig_w = moe.router_hidden_proj._parameters["weight"]
        try:
            moe.router_hidden_proj._parameters["weight"] = r_w
            return moe.compute_simbal_router_orthogonality_fp64()
        finally:
            moe.router_hidden_proj._parameters["weight"] = orig_w

    assert gradcheck(_prod_simbal_at_eye, (r_eye,), eps=1e-10, atol=1e-9, rtol=1e-5)
    r_near = (torch.eye(NUM_MACRO_VOL_REGIMES, dtype=torch.float64) + 5e-11).requires_grad_(True)
    assert gradcheck(_prod_simbal_at_eye, (r_near,), eps=1e-10, atol=1e-6, rtol=1e-4)

    # Positive control: non-smooth L1 `abs(diff)` kink MUST FAIL this exact smoothness gate!
    def _kink_simbal_at_eye(r_w: torch.Tensor) -> torch.Tensor:
        r_mat = r_w.T
        diff = r_mat.T @ r_mat - torch.eye(NUM_MACRO_VOL_REGIMES, dtype=torch.float64)
        return diff.abs().sum() / float(NUM_MACRO_VOL_REGIMES)

    with pytest.raises(Exception):  # noqa: B017
        gradcheck(
            _kink_simbal_at_eye,
            (r_near.detach().clone().requires_grad_(True),),
            eps=1e-10,
            atol=1e-6,
            rtol=1e-4,
        )

    # P1-B2-11: Gradcheck ACTUAL production `moe.compute_orthogonality_loss_fp64()` directly
    # with substituted specialist parameter tensors (zero test-local formula duplication!)
    e0_up = moe.experts[0].w_up.weight.detach().clone().requires_grad_(True)
    e1_down = moe.experts[1].w_down.weight.detach().clone().requires_grad_(True)

    def _prod_ortho_param_fn(w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
        orig_w0 = moe.experts[0].w_up._parameters["weight"]
        orig_w1 = moe.experts[1].w_down._parameters["weight"]
        try:
            moe.experts[0].w_up._parameters["weight"] = w0
            moe.experts[1].w_down._parameters["weight"] = w1
            ortho_loss, _, _ = moe.compute_orthogonality_loss_fp64()
            return ortho_loss
        finally:
            moe.experts[0].w_up._parameters["weight"] = orig_w0
            moe.experts[1].w_down._parameters["weight"] = orig_w1

    assert gradcheck(_prod_ortho_param_fn, (e0_up, e1_down), eps=1e-6, atol=1e-6, rtol=1e-4)


# ===========================================================================
# PILLAR 2: Differential Testing vs Independent Exact FP64 / Tier A References
# ===========================================================================


def test_pillar2_differential_exact_fp64_references() -> None:
    rng = np.random.Generator(np.random.PCG64(505))

    # 1. VICReg vs naive exact FP64 NumPy reference (large offset tests cancellation immunity)
    z_np = rng.normal(loc=100.0, scale=0.4, size=(48, 8))
    vic = vicreg_anticollapse_loss_fp64(
        torch.from_numpy(z_np), gamma=1.0, eps=1e-4, allow_unkeyed_single_partition=True
    )
    z_c = z_np - np.mean(z_np, axis=0, keepdims=True)
    cov_ref = (z_c.T @ z_c) / float(z_np.shape[0] - 1)
    std_ref = np.sqrt(np.diag(cov_ref) + 1e-4)
    var_ref = float(np.mean(np.maximum(0.0, 1.0 - std_ref)))
    off_ref = cov_ref.copy()
    np.fill_diagonal(off_ref, 0.0)
    cov_loss_ref = float(np.sum(off_ref**2) / z_np.shape[1])
    assert abs(float(vic.variance_loss.item()) - var_ref) <= 1e-12
    assert abs(float(vic.covariance_loss.item()) - cov_loss_ref) <= 1e-12

    # 2. SIGReg vs independent complex-exponential NumPy quadrature reference
    z_sig = rng.normal(0.0, 1.2, size=(20, 6))
    sig_val = float(
        sigreg_anticollapse_loss_fp64(
            torch.from_numpy(z_sig),
            n_slices=16,
            n_knots=17,
            sigma=1.0,
            t_max=3.0,
            seed=99,
            allow_unkeyed_single_partition=True,
        ).item()
    )
    gen = torch.Generator(device="cpu").manual_seed(99)
    dirs = torch.randn((6, 16), generator=gen, dtype=torch.float64).numpy()
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    u = z_sig @ dirs
    t_grid = np.linspace(-3.0, 3.0, 17, dtype=np.float64)
    dt = 6.0 / 16.0
    trap = np.full(17, dt, dtype=np.float64)
    trap[0] *= 0.5
    trap[-1] *= 0.5
    w_q = trap * np.exp(-(t_grid**2))
    phi_ref = np.exp(-0.5 * (t_grid**2))
    ecf = np.mean(np.exp(1j * u[:, :, None] * t_grid[None, None, :]), axis=0)
    sig_ref = float(np.mean(np.sum((np.abs(ecf - phi_ref[None, :]) ** 2) * w_q[None, :], axis=1)))
    assert abs(sig_val - sig_ref) <= 1e-12

    # 3. Log-space Shiryaev-Roberts E-Detector parity with Tier A `shiryaev_roberts_e_detector`
    gammas = (0.10, 0.25, 0.50)
    a_min = 200.0
    n_t = 35
    losses = rng.normal(0.005, 0.015, size=n_t)
    losses[25:] += 0.05  # mild shift that stays well below FP64 overflow
    v_f, e_f = 0.02, 0.03
    e_mat = np.array(
        [
            [wwz26_e_value(float(losses[t]), v_f, e_f, p_tail=0.05, gamma=g) for g in gammas]
            for t in range(n_t)
        ],
        dtype=np.float64,
    )
    sr_tier_a = shiryaev_roberts_e_detector(e_mat, a_min=a_min)
    r_traj_ref = np.asarray(sr_tier_a["r_trajectories"], dtype=np.float64)
    thresh_ref = np.asarray(sr_tier_a["thresholds"], dtype=np.float64)
    ratio_ref = np.max(r_traj_ref / thresh_ref[None, :], axis=1)

    ks = RegimeShiftKillSwitch(KillSwitchConfig(sr_a_min=a_min, sr_gammas=gammas))
    for t in range(n_t):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec = _commit_and_step_wwz(
            ks,
            start_ts=ts - NS_PER_DAY,
            mat_ts=ts,
            loss=float(losses[t]),
            var_loss=v_f,
            es_loss=e_f,
        )
        assert abs(dec.edet_sr_max_ratio - float(ratio_ref[t])) <= 1e-12 * max(
            1.0, float(ratio_ref[t])
        )
        # Also verify direct closed-form SR sum_{s=0}^t prod_{i=s}^t e_i on detector 0
        sr_direct = sum(float(np.prod(e_mat[s : t + 1, 0])) for s in range(t + 1))
        assert abs(sr_direct - float(r_traj_ref[t, 0])) <= 1e-11 * max(1.0, sr_direct)

    # 4. Streaming Mahalanobis Turbulence parity with direct explicit `np.linalg.inv` reference
    obs_seq = rng.normal(0.0, 0.02, size=(45, 4))
    ks_t = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-6)
    )
    decs_t = [
        ks_t.step(decision_ts_ns=TS_2015_MID + t * NS_PER_DAY, obs_vector=obs_seq[t])
        for t in range(45)
    ]
    # Check exact parity at t=35 (strictly lagged window [5, 35))
    hist = obs_seq[5:35]
    mu_r = np.mean(hist, axis=0)
    cen_r = hist - mu_r[None, :]
    cov_r = (cen_r.T @ cen_r) / 29.0
    tr_r = max(float(np.trace(cov_r)) / 4.0, 1e-6)
    cov_s = 0.85 * cov_r + 0.15 * tr_r * np.eye(4) + 1e-6 * np.eye(4)
    diff_r = obs_seq[35] - mu_r
    d_ref = float(diff_r @ np.linalg.inv(cov_s) @ diff_r) / 4.0
    assert decs_t[35].turbulence_d is not None
    assert abs(decs_t[35].turbulence_d - d_ref) <= 1e-10 * max(1.0, d_ref)

    # 5. Normalized Shannon entropy exact formula parity
    probs_test = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float64)
    h_ref = float(-np.sum(probs_test * np.log(probs_test)) / math.log(4.0))
    assert abs(normalized_shannon_entropy_fp64(probs_test) - h_ref) <= 1e-14


# ===========================================================================
# PILLAR 3: Property-Based Testing (`hypothesis`, deterministic)
# ===========================================================================


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    ctx_ts=st.integers(min_value=-1_000_000_000_000_000_000, max_value=SEAL_CUTOFF_TS_NS - 10_000),
    gap=st.integers(min_value=-1_000, max_value=1_000),
)
def test_pillar3_hypothesis_temporal_separation_and_era_honesty(ctx_ts: int, gap: int) -> None:
    tgt_ts = ctx_ts + gap
    tgt_end = tgt_ts + 100
    if gap <= 0:
        with pytest.raises(ValueError, match="TEMPORAL_SEPARATION_VIOLATION"):
            validate_temporal_separation(
                ctx_ts, tgt_ts, target_end_ts_ns=tgt_end, data_mode=DataMode.MODE_A_PRE2024
            )
    else:
        validate_temporal_separation(
            ctx_ts, tgt_ts, target_end_ts_ns=tgt_end, data_mode=DataMode.MODE_A_PRE2024
        )
        flags = build_physics_presence_flags(torch.tensor([ctx_ts], dtype=torch.int64))
        if ctx_ts < INTRADAY_ERA_START_TS_NS:
            assert bool((flags[0, :6] == ERA_ABSENT).all().item())
        else:
            assert bool((flags[0, :6] == int(EraTag.FRESH)).all().item())
        assert bool((flags[0, 6:] == int(EraTag.FRESH)).all().item())


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    z_lo=st.floats(min_value=-5.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    delta_z=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    weights_raw=st.lists(
        st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    ucb=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_pillar3_hypothesis_killswitch_bounds_and_monotonicity(
    z_lo: float,
    delta_z: float,
    weights_raw: list[float],
    ucb: float,
) -> None:
    arr = np.asarray(weights_raw, dtype=np.float64)
    probs = arr / float(np.sum(arr))
    ent = normalized_shannon_entropy_fp64(probs)
    assert 0.0 <= ent <= 1.0

    ks1 = RegimeShiftKillSwitch()
    ks2 = RegimeShiftKillSwitch()
    d1 = ks1.step(
        decision_ts_ns=TS_2015_MID,
        turbulence_zscore=z_lo,
        router_probs=probs,
        conformal_risk_ucb=ucb,
    )
    d2 = ks2.step(
        decision_ts_ns=TS_2015_MID,
        turbulence_zscore=z_lo + delta_z,
        router_probs=probs,
        conformal_risk_ucb=ucb,
    )
    for d in (d1, d2):
        assert 0.0 <= d.ttt_lr_scale <= 1.0
        assert 0.0 <= d.gross_exposure_cap <= 1.0
        assert 0.0 <= d.combined_stress <= 1.0
        assert math.isfinite(d.ttt_lr_scale) and math.isfinite(d.gross_exposure_cap)

    # Higher turbulence z-score MUST monotonically tighten or hold brakes (never loosen!)
    assert d2.combined_stress >= d1.combined_stress - 1e-12
    assert d2.ttt_lr_scale <= d1.ttt_lr_scale + 1e-12
    assert d2.gross_exposure_cap <= d1.gross_exposure_cap + 1e-12


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    scale_exp=st.floats(min_value=-6.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    top_k=st.sampled_from([None, 1, 2, 3, 4]),
    perm=st.permutations([0, 1, 2, 3, 4, 5]),
)
def test_pillar3_hypothesis_moe_router_invariants(
    scale_exp: float,
    top_k: int | None,
    perm: list[int],
) -> None:
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=top_k)
    )
    with torch.no_grad():
        gen_w = torch.Generator().manual_seed(61)
        moe.w_out.weight.copy_(torch.randn((8, 8), generator=gen_w) * 0.2)

    gen = torch.Generator().manual_seed(62)
    h = torch.randn((6, 8), generator=gen, dtype=torch.float32) * (10.0**scale_exp)
    res = moe(h, return_details=True)

    assert bool(torch.isfinite(res.output).all().item())
    assert float((res.router_probs.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5
    assert bool((res.router_entropy_norm >= 0.0).all().item())
    assert bool((res.router_entropy_norm <= 1.0).all().item())
    assert float(res.orthogonality_loss.item()) >= 0.0

    # Exact token permutation equivariance AND single-token perturbation isolation!
    idx = torch.tensor(perm, dtype=torch.long)
    res_p = moe(h[idx], return_details=True)
    assert_zero_drift_disabled(res_p.output, res.output[idx], label="moe_permutation_equivariance")

    # P1-B2-11: Full per-coordinate off-token Jacobian block d(out[0, c]) / d(h[1:, :]) == 0.0
    # (differentiates EVERY coordinate individually so +s/-s cancellation cannot slip through!)
    h_jac = h.detach().clone().requires_grad_(True)
    out_jac = moe(h_jac, return_details=True)
    for c_idx in range(out_jac.output.shape[-1]):
        grad_tok0_c = torch.autograd.grad(out_jac.output[0, c_idx], h_jac, retain_graph=True)[0]
        assert float(grad_tok0_c[1:].abs().max().item()) == 0.0

    # Perturb ONLY token 1 -> token 0 output AND input gradient MUST have 0.000e+00 drift!
    h_base = h.detach().clone().requires_grad_(True)
    out_b = moe(h_base, return_details=True)
    (out_b.output.sum() + out_b.total_aux_loss).backward()
    assert h_base.grad is not None
    grad0_base = h_base.grad[0].detach().clone()

    h_pert = h.detach().clone()
    h_pert[1] = h_pert[1] + 5.0 * (10.0**scale_exp)
    h_pert.requires_grad_(True)
    out_p = moe(h_pert, return_details=True)
    (out_p.output.sum() + out_p.total_aux_loss).backward()
    assert h_pert.grad is not None
    assert_zero_drift_disabled(out_p.output[0], out_b.output[0], label="moe_single_tok_fwd_iso")
    assert_zero_drift_disabled(h_pert.grad[0], grad0_base, label="moe_single_tok_grad_iso")


# ===========================================================================
# PILLAR 4: Mutation / Positive-Control Fault-Injection Tests (0 Survivors)
# ===========================================================================


def test_pillar4_mutation_fault_injection_zero_survivors() -> None:
    """Every counted mutant is killed by the EXACT SAME verifier predicate that PASSES on prod."""
    killed_mutants: list[str] = []

    def _assert_mutant_killed(name: str, verifier, prod_impl, mutant_impl) -> None:
        # 1. Production MUST pass the verifier cleanly
        verifier(prod_impl)
        # 2. Mutated implementation MUST FAIL the exact same verifier!
        with pytest.raises(AssertionError):
            verifier(mutant_impl)
        killed_mutants.append(name)

    # Mutant M1: Inject fault directly into production validate_temporal_separation call path
    def _verify_strict_temporal_sep(validator) -> None:
        try:
            validator(TS_2015_MID, TS_2015_MID, target_end_ts_ns=TS_2015_MID + NS_PER_DAY)
        except ValueError:
            return
        raise AssertionError("Temporal validator failed to reject target_start == context_max")

    def _mutant_weak_temporal(ctx_t: int, tgt_t: int, *, target_end_ts_ns: int) -> None:
        # Fault injected into production validation: shifts target_start by +1ns (weakens > to >=)
        validate_temporal_separation(ctx_t, tgt_t + 1, target_end_ts_ns=target_end_ts_ns + 1)

    _assert_mutant_killed(
        "M1_off_by_1_temporal_overlap",
        _verify_strict_temporal_sep,
        validate_temporal_separation,
        _mutant_weak_temporal,
    )

    # Mutant M2: Pre-1992 era-honesty guard bypassed via post-1992 clock injection into prod
    def _verify_pre1992_era_guard(flag_builder) -> None:
        try:
            flag_builder(
                torch.tensor([TS_1985_MID], dtype=torch.int64),
                explicit_presence_flags=torch.ones((1, NUM_JEPA_HORIZONS), dtype=torch.int8),
            )
        except ValueError:
            return
        raise AssertionError("Era guard failed to reject forged pre-1992 FRESH intraday flag")

    def _mutant_unverified_flags(ctx_ts: torch.Tensor, *, explicit_presence_flags: torch.Tensor):
        # Fault injected into production build_physics_presence_flags: disables pre-1992 check
        return build_physics_presence_flags(
            torch.full_like(ctx_ts, TS_2015_MID),
            explicit_presence_flags=explicit_presence_flags,
        )

    _assert_mutant_killed(
        "M2_forged_pre1992_intraday",
        _verify_pre1992_era_guard,
        build_physics_presence_flags,
        _mutant_unverified_flags,
    )

    # Mutant M3: Missing stop-grad on EMA target encoder (real target_encoder called w/o no_grad)
    jepa_m3 = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    )
    x_m3 = torch.randn(4, 8, dtype=torch.float32)

    def _verify_target_stop_grad(encode_fn) -> None:
        for p in jepa_m3.target_encoder.parameters():
            p.requires_grad_(True)
        z = encode_fn(x_m3)
        assert not z.requires_grad, "Target embedding must not carry autograd graph!"

    _assert_mutant_killed(
        "M3_broken_stop_grad_target",
        _verify_target_stop_grad,
        jepa_m3.encode_target_nograd,
        jepa_m3.target_encoder,
    )

    # Mutant M4: 1-step lookahead leak injected directly into RegimeShiftKillSwitch.evaluate_stream
    events_m4 = _build_calm_stream(50, seed=808)
    mut_events_m4 = [dict(ev) for ev in events_m4]
    mut_events_m4[40]["turbulence_zscore"] = 9.0

    def _verify_zero_future_leak(eval_fn) -> None:
        s1 = eval_fn(events_m4)
        s2 = eval_fn(mut_events_m4)
        assert s1[39] == s2[39], f"Future shock leaked to t=39: {s1[39]} vs {s2[39]}"

    def _prod_eval_m4(ev_list: list[dict[str, object]]) -> list[float]:
        return [d.ttt_lr_scale for d in RegimeShiftKillSwitch().evaluate_stream(ev_list)]

    def _mutant_1step_lookahead(ev_list: list[dict[str, object]]) -> list[float]:
        ks_l = RegimeShiftKillSwitch()
        out: list[float] = []
        for idx in range(len(ev_list)):
            ev_cur = dict(ev_list[idx])
            if idx + 1 < len(ev_list) and "turbulence_zscore" in ev_list[idx + 1]:
                ev_cur["turbulence_zscore"] = ev_list[idx + 1]["turbulence_zscore"]
            out.append(ks_l.step(**ev_cur).ttt_lr_scale)
        return out

    _assert_mutant_killed(
        "M4_1step_lookahead_killswitch",
        _verify_zero_future_leak,
        _prod_eval_m4,
        _mutant_1step_lookahead,
    )

    # Mutant M5: Sign-flipped TTT brake injected via subclass of RegimeShiftKillSwitch.step
    def _verify_crisis_brake_monotonic(ks_cls) -> None:
        calm_s = ks_cls().step(decision_ts_ns=TS_2015_MID, turbulence_zscore=0.0).ttt_lr_scale
        crisis_s = ks_cls().step(decision_ts_ns=TS_2015_MID, turbulence_zscore=8.0).ttt_lr_scale
        assert calm_s >= 0.99 and crisis_s == 0.0, (
            f"Brake failed crisis abstention: calm={calm_s}, crisis={crisis_s}"
        )

    class _FlippedBrakeKillSwitch(RegimeShiftKillSwitch):
        def step(self, **kwargs: object):  # type: ignore[override]
            d = super().step(**kwargs)  # type: ignore[arg-type]
            return type(d)(**{**d.__dict__, "ttt_lr_scale": 1.0 - d.ttt_lr_scale})

    _assert_mutant_killed(
        "M5_sign_flipped_ttt_brake",
        _verify_crisis_brake_monotonic,
        RegimeShiftKillSwitch,
        _FlippedBrakeKillSwitch,
    )

    # Mutant M6: Double-zero FM-5 deadlock (zeroing BOTH out_norm_w and w_out kills step-0 grad!)
    h_m6 = torch.randn(4, 8, dtype=torch.float32)
    tgt_m6 = torch.randn_like(h_m6)

    def _verify_step0_single_zero_grad(moe_builder) -> None:
        m = moe_builder()
        out = m(h_m6)
        ((out - tgt_m6) ** 2).mean().backward()
        assert m.w_out.weight.grad is not None
        assert float(m.w_out.weight.grad.abs().max().item()) > 0.0, "FM-5 zero-grad deadlock!"

    def _prod_moe_m6() -> OrthogonalRegimeMoERouter:
        return OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))

    def _mutant_double_zero_moe() -> OrthogonalRegimeMoERouter:
        m = _prod_moe_m6()
        with torch.no_grad():
            m.out_norm_w.zero_()
        return m

    _assert_mutant_killed(
        "M6_double_zero_fm5_deadlock",
        _verify_step0_single_zero_grad,
        _prod_moe_m6,
        _mutant_double_zero_moe,
    )

    # Mutant M7 & M9 (P1-B2-11): Full off-token Jacobian block verifier differentiates EVERY
    # individual output coordinate d(out[0, c])/d(h[1:, :]), catching BOTH straight-through mean
    # coupling AND Astra's exact +s/-s cancellation mutant (which passes naive output[0].sum()!)
    h_m7 = torch.randn(4, 8, dtype=torch.float64)

    def _verify_direct_cross_token_jacobian(moe_inst: OrthogonalRegimeMoERouter) -> None:
        h_a = h_m7.clone().requires_grad_(True)
        r_a = moe_inst(h_a, return_details=True)
        for c_idx in range(r_a.output.shape[-1]):
            jac_tok0_c = torch.autograd.grad(r_a.output[0, c_idx], h_a, retain_graph=True)[0]
            max_off = float(jac_tok0_c[1:].abs().max().item())
            assert max_off == 0.0, (
                f"Nonzero cross-token Jacobian d(out[0, {c_idx}])/d(h[1:]): {max_off}"
            )
        # Also verify perturbation isolation on output and total_aux_loss gradient
        (r_a.output.sum() + r_a.total_aux_loss).backward()
        assert h_a.grad is not None
        g0_a = h_a.grad[0].detach().clone()

        h_b = h_m7.clone()
        h_b[1] = h_b[1] + 7.5
        h_b.requires_grad_(True)
        r_b = moe_inst(h_b, return_details=True)
        (r_b.output.sum() + r_b.total_aux_loss).backward()
        assert h_b.grad is not None
        assert float((r_a.output[0] - r_b.output[0]).abs().max().item()) == 0.0
        assert float((g0_a - h_b.grad[0]).abs().max().item()) == 0.0

    moe_m7 = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=1)
    ).double()
    with torch.no_grad():
        moe_m7.w_out.weight.copy_(torch.randn((8, 8), dtype=torch.float64) * 0.2)

    class _GradOnlyCoupledMoE(OrthogonalRegimeMoERouter):
        """Injects straight-through gradient-only cross-token coupling into production forward!"""

        def forward(self, hidden: torch.Tensor, **kwargs: object):  # type: ignore[override]
            mu = hidden.mean(dim=0, keepdim=True)
            h_ste = hidden + (
                mu - mu.detach()
            )  # identical forward values, nonzero cross-token grad!
            return super().forward(h_ste, **kwargs)  # type: ignore[arg-type]

    moe_m7_mut = _GradOnlyCoupledMoE(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=1)
    ).double()
    moe_m7_mut.load_state_dict(moe_m7.state_dict())

    _assert_mutant_killed(
        "M7_cross_token_ste_grad_only_coupling",
        _verify_direct_cross_token_jacobian,
        moe_m7,
        moe_m7_mut,
    )

    # Exact Astra P1-B2-11 cancellation mutant: adds +s to out[0, 0] and -s to out[0, 1] where
    # s = h[1, 0] - h[1, 0].detach()! Naive output[0].sum() cancels (+1 + -1 == 0) and SURVIVES,
    # while our full per-coordinate off-token Jacobian verifier KILLS it cleanly!
    class _CancellingCrossTokenMoE(OrthogonalRegimeMoERouter):
        def forward(self, hidden: torch.Tensor, **kwargs: object):  # type: ignore[override]
            res = super().forward(hidden, **kwargs)  # type: ignore[arg-type]
            s = hidden[1, 0] - hidden[1, 0].detach()
            mask_pos = torch.zeros_like(res.output)
            mask_pos[0, 0] = 1.0
            mask_neg = torch.zeros_like(res.output)
            mask_neg[0, 1] = 1.0
            bad_out = res.output + s * mask_pos - s * mask_neg
            return type(res)(**{**res.__dict__, "output": bad_out})

    moe_m9_mut = _CancellingCrossTokenMoE(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=1)
    ).double()
    moe_m9_mut.load_state_dict(moe_m7.state_dict())
    # Positive control: confirm naive output[0].sum() DOES let this cancellation mutant pass!
    h_naive = h_m7.clone().requires_grad_(True)
    r_naive = moe_m9_mut(h_naive, return_details=True)
    g_naive = torch.autograd.grad(r_naive.output[0].sum(), h_naive)[0]
    assert float(g_naive[1:].abs().max().item()) == 0.0
    # And confirm our upgraded full off-token Jacobian verifier KILLS it!
    _assert_mutant_killed(
        "M9_cross_token_cancellation_direction",
        _verify_direct_cross_token_jacobian,
        moe_m7,
        moe_m9_mut,
    )

    # Mutant M8 (P1-B2-11): Inject log-SR cap into RegimeShiftKillSwitch._apply_matured_edet_bet!
    def _verify_sr_holds_alarm(ks_cls) -> None:
        ks = ks_cls(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=200.0))
        _commit_and_step_wwz(
            ks,
            start_ts=TS_2015_MID - NS_PER_DAY,
            mat_ts=TS_2015_MID,
            loss=5e20,
            var_loss=0.0,
            es_loss=1.0,
        )
        d2 = _commit_and_step_wwz(
            ks,
            start_ts=TS_2015_MID,
            mat_ts=TS_2015_MID + NS_PER_DAY,
            loss=5e-21,
            var_loss=0.0,
            es_loss=1.0,
        )
        assert d2.edet_alarm_active is True, "SR detector prematurely released brake on R=1000!"

    class _CappedSRKillSwitch(RegimeShiftKillSwitch):
        def _apply_matured_edet_bet(self, bet, *, seq, journal=None) -> bool:
            ok = super()._apply_matured_edet_bet(bet, seq=seq, journal=journal)
            self._sr_log_r = np.minimum(self._sr_log_r, 40.0)  # fault injected into prod state!
            return ok

    _assert_mutant_killed(
        "M8_capped_sr_premature_brake_release",
        _verify_sr_holds_alarm,
        RegimeShiftKillSwitch,
        _CappedSRKillSwitch,
    )

    assert len(killed_mutants) == 9
    assert abs(sum(CANONICAL_19Q_WEIGHTS) - 1.0) <= 1e-15


# ===========================================================================
# GROUP D: Exhaustive Astra Pass 1A Closure Regressions (4 P0 + 11 P1 + 5 P2)
# ===========================================================================


def test_regression_p0_b2_1_jepa_hard_seal_full_window_unsigned_and_padding() -> None:
    cfg = MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    jepa = MarketPhysicsJEPA(cfg)
    ctx_x = torch.randn(2, 8, dtype=torch.float32)
    tgt_x = torch.randn(2, NUM_JEPA_HORIZONS, 8, dtype=torch.float32)

    # 1. Dec 2023 target with US_EQ derives calendar end >= 2024; omitting market/FM-8 fails closed
    ts_2023_dec = SEAL_CUTOFF_TS_NS - 15 * NS_PER_DAY
    with pytest.raises(ValueError, match="FM8_PARTITION_OR_HOMOGENEOUS_PAIR_REQUIRED"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=torch.full((2,), ts_2023_dec - NS_PER_DAY, dtype=torch.int64),
            target_start_ts_ns=torch.full((2,), ts_2023_dec, dtype=torch.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        jepa.compute_pretraining_loss(
            context_x=ctx_x,
            target_x=tgt_x,
            context_max_avail_ts_ns=torch.full((2,), ts_2023_dec - NS_PER_DAY, dtype=torch.int64),
            target_start_ts_ns=torch.full((2,), ts_2023_dec, dtype=torch.int64),
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # 2. All-false valid_mask MUST STILL reject post-cutoff clocks AND bad target_end types/NaT!
    all_false = torch.zeros((2,), dtype=torch.bool)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            torch.full((2,), TS_2015_MID, dtype=torch.int64),
            torch.full((2,), TS_2024_POST, dtype=torch.int64),
            target_end_ts_ns=torch.full((2,), TS_2024_POST + NS_PER_DAY, dtype=torch.int64),
            valid_mask=all_false,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    with pytest.raises(ValueError, match="INT64_MIN"):
        validate_temporal_separation(
            torch.full((2,), PADDING_TS_NS, dtype=torch.int64),
            torch.full((2,), PADDING_TS_NS, dtype=torch.int64),
            target_end_ts_ns=torch.full((2,), INT64_MIN, dtype=torch.int64),
            valid_mask=all_false,
        )
    with pytest.raises(TypeError, match="signed integer"):
        validate_temporal_separation(
            torch.full((2,), PADDING_TS_NS, dtype=torch.int64),
            torch.full((2,), PADDING_TS_NS, dtype=torch.int64),
            target_end_ts_ns=torch.tensor([1.0, 2.0], dtype=torch.float64),
            valid_mask=all_false,
        )

    # 3. Explicit PADDING_TS_NS passes when masked False, rejected when active True!
    vm_mix = torch.tensor([True, False], dtype=torch.bool)
    validate_temporal_separation(
        torch.tensor([TS_2015_MID, PADDING_TS_NS], dtype=torch.int64),
        torch.tensor([TS_2015_MID + NS_PER_DAY, PADDING_TS_NS], dtype=torch.int64),
        target_end_ts_ns=torch.tensor(
            [TS_2015_MID + 2 * NS_PER_DAY, PADDING_TS_NS], dtype=torch.int64
        ),
        valid_mask=vm_mix,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    with pytest.raises(ValueError, match="PADDING_TS_NS_IN_ACTIVE_SAMPLE"):
        validate_temporal_separation(
            torch.tensor([PADDING_TS_NS, PADDING_TS_NS], dtype=torch.int64),
            torch.tensor([TS_2015_MID, PADDING_TS_NS], dtype=torch.int64),
            target_end_ts_ns=torch.tensor(
                [TS_2015_MID + NS_PER_DAY, PADDING_TS_NS], dtype=torch.int64
            ),
            valid_mask=vm_mix,
        )

    # 4. Unsigned uint64 wraparound (2**64 - 1 -> -1) and out-of-range int / foreign Enum rejected!
    if hasattr(torch, "uint64"):
        u64 = torch.tensor([2**64 - 1], dtype=torch.uint64)
        with pytest.raises(TypeError, match="signed integer"):
            validate_temporal_separation(u64, torch.tensor([TS_2015_MID], dtype=torch.int64))
    with pytest.raises(ValueError, match="signed int64 range"):
        validate_temporal_separation(TS_2015_MID, INT64_MAX + 1)
    with pytest.raises(TypeError, match="signed int64"):
        validate_temporal_separation(MarketId.US_EQ, TS_2015_MID)  # type: ignore[arg-type]


def test_regression_p0_b2_2_immature_nonfinite_payload_zero_leak_before_maturity() -> None:
    # 1. Immature WWZ26 bet submitted at t=10 maturing at t=20: NaN vs 0.0 -> 0.000e+00 at t=10..19
    for policy in ("raise", "abstain"):
        ks_clean = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy=policy))
        ks_nan = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy=policy))
        for t in range(20):
            ts = TS_2015_MID + t * NS_PER_DAY
            kw_c: dict[str, object] = {
                "decision_ts_ns": ts,
                "router_probs": np.array([0.90, 0.04, 0.03, 0.03]),
            }
            kw_n = dict(kw_c)
            if t == 10:
                mat_ts = TS_2015_MID + 20 * NS_PER_DAY
                kw_c.update(
                    realized_loss=0.0,
                    var_loss=0.02,
                    es_loss=0.03,
                    bet_start_ts_ns=ts,
                    bet_matured_ts_ns=mat_ts,
                )
                kw_n.update(
                    realized_loss=float("nan"),
                    var_loss=0.02,
                    es_loss=0.03,
                    bet_start_ts_ns=ts,
                    bet_matured_ts_ns=mat_ts,
                )
            dc = ks_clean.step(**kw_c)
            dn = ks_nan.step(**kw_n)
            assert dc == dn

        # At exact maturity t=20, policy fires!
        ts20 = TS_2015_MID + 20 * NS_PER_DAY
        if policy == "raise":
            with pytest.raises(ValueError, match="NON_FINITE"):
                ks_nan.step(decision_ts_ns=ts20)
        else:
            d20 = ks_nan.step(decision_ts_ns=ts20)
            assert d20.nonfinite_failsafe_triggered is True
            assert d20.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
            assert d20.ttt_lr_scale == 0.0 and d20.gross_exposure_cap == 0.0

    # 2. Same zero-leak proof for immature conformal_loss = NaN maturing at t=20
    ks_cc = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    ks_cn = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    t10 = TS_2015_MID + 10 * NS_PER_DAY
    t20 = TS_2015_MID + 20 * NS_PER_DAY
    d_cc = ks_cc.step(
        decision_ts_ns=t10,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    d_cn = ks_cn.step(
        decision_ts_ns=t10,
        conformal_loss=float("nan"),
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    assert d_cc == d_cn
    d_mat = ks_cn.step(decision_ts_ns=t20)
    assert d_mat.nonfinite_failsafe_triggered is True
    assert d_mat.ttt_lr_scale == 0.0 and d_mat.gross_exposure_cap == 0.0

    # 3. Separated register_wwz26_forecast / deliver_wwz26_outcome rejects premature delivery!
    ks_sep = RegimeShiftKillSwitch()
    fid = ks_sep.register_wwz26_forecast(
        bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=0.02, es_loss=0.03
    )
    with pytest.raises(ValueError, match="PREMATURE_OUTCOME_DELIVERY"):
        ks_sep.deliver_wwz26_outcome(forecast_id=fid, realized_loss=0.0, current_ts_ns=t20 - 1)
    ks_sep.deliver_wwz26_outcome(forecast_id=fid, realized_loss=0.0, current_ts_ns=t20)
    d_sep = ks_sep.step(decision_ts_ns=t20)
    assert d_sep.regime_alert_level == RegimeAlertLevel.NORMAL


def test_regression_p0_b2_3_uncapped_sr_no_premature_brake_release() -> None:
    # Exact Astra witness: gamma=1, VaR=0, ES=1, p=0.05, losses 5e20 then 5e-21
    # Exact R_1 = 1e22, R_2 = (1 + 1e22) * 1e-19 = 1000.0 >= 200.0 (ratio = 5.0)!
    ks = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=200.0))
    d1 = _commit_and_step_wwz(
        ks,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=5e20,
        var_loss=0.0,
        es_loss=1.0,
    )
    assert d1.edet_alarm_active is True
    assert d1.ttt_lr_scale == 0.0 and d1.gross_exposure_cap == 0.0

    d2 = _commit_and_step_wwz(
        ks,
        start_ts=TS_2015_MID,
        mat_ts=TS_2015_MID + NS_PER_DAY,
        loss=5e-21,
        var_loss=0.0,
        es_loss=1.0,
    )
    assert math.isclose(d2.edet_sr_max_ratio, 5.0, rel_tol=1e-12)
    assert d2.edet_alarm_active is True
    assert d2.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d2.ttt_lr_scale == 0.0 and d2.gross_exposure_cap == 0.0


def test_regression_p0_b2_4_streaming_conformal_window_sizing_and_recovery() -> None:
    assert min_zero_loss_certifiable_blocks(0.05, 0.05) == 174

    # Undersized conformal_max_blocks=12 and embargo_gap < horizon MUST fail closed at config init!
    with pytest.raises(ValueError, match="conformal_max_blocks"):
        KillSwitchConfig(conformal_max_blocks=12, conformal_alpha=0.05, conformal_delta=0.05)
    with pytest.raises(ValueError, match="conformal_embargo_gap"):
        KillSwitchConfig(conformal_embargo_gap=2, conformal_effective_horizon_sessions=5)

    # Full streaming lifecycle: warmup (not ready -> NORMAL) -> ready clean (NORMAL) ->
    # breach (STRUCTURAL_BREAK_ABSTAIN) -> clean recovery (NORMAL)!
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_effective_horizon_sessions=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_alpha=0.05,
            conformal_delta=0.05,
            conformal_break_margin=0.05,
        )
    )
    # 1. Warmup (first 100 sessions -> 50 blocks < 174): explicit conformal_ready=False, NORMAL!
    for t in range(100):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec = ks.step(
            decision_ts_ns=ts,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=t,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"life_{t}",
        )
        assert dec.conformal_ready is False
        assert dec.conformal_risk_ucb is None
        assert dec.regime_alert_level == RegimeAlertLevel.NORMAL

    # 2. Reach >= 174 clean blocks (sessions 100..369 -> 185 blocks): stays NORMAL with UCB <= 0.05!
    dec_ready = None
    for t in range(100, 370):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec_ready = ks.step(
            decision_ts_ns=ts,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=t,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"life_{t}",
        )
    assert dec_ready is not None
    assert dec_ready.conformal_ready is True
    assert dec_ready.conformal_risk_ucb is not None and dec_ready.conformal_risk_ucb <= 0.05
    assert dec_ready.regime_alert_level == RegimeAlertLevel.NORMAL
    assert dec_ready.ttt_lr_scale == 1.0 and dec_ready.gross_exposure_cap == 1.0

    # 3. Inject 40 high-loss sessions -> triggers STRUCTURAL_BREAK_ABSTAIN
    dec_breach = None
    for t in range(370, 410):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec_breach = ks.step(
            decision_ts_ns=ts,
            conformal_loss=1.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=t,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"life_{t}",
        )
    assert dec_breach is not None
    assert dec_breach.conformal_violation is True
    assert dec_breach.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert dec_breach.ttt_lr_scale == 0.0 and dec_breach.gross_exposure_cap == 0.0

    # 4. Stream 410 subsequent clean sessions (evicts breach blocks) -> recovers back to NORMAL!
    dec_rec = None
    for t in range(410, 820):
        ts = TS_2015_MID + t * NS_PER_DAY
        dec_rec = ks.step(
            decision_ts_ns=ts,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=t,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"life_{t}",
        )
    assert dec_rec is not None
    assert dec_rec.conformal_ready is True
    assert dec_rec.conformal_risk_ucb is not None and dec_rec.conformal_risk_ucb <= 0.05
    assert dec_rec.regime_alert_level == RegimeAlertLevel.NORMAL
    assert dec_rec.ttt_lr_scale == 1.0 and dec_rec.gross_exposure_cap == 1.0


def test_regression_p1_b2_1_clocked_physics_target_producers_on_known_panel() -> None:
    rng = np.random.Generator(np.random.PCG64(909))
    t_len, n_assets = 80, 6
    # Calm uncorrelated context [0..44] -> correlated high-vol shock target [45..79]
    ret = rng.normal(0.0, 0.005, size=(t_len, n_assets))
    common_shock = rng.normal(-0.02, 0.04, size=(t_len - 45, 1))
    ret[45:] = common_shock + rng.normal(0.0, 0.004, size=(t_len - 45, n_assets))
    ret[60, :] = -0.25  # explicit ruin exceedance jump!

    # Direct producer checks on known transition
    rmt_t = produce_rmt_absorption_shift_target_fp64(ret[15:45], ret[45:75], top_k=1)
    assert rmt_t.shape == (4,) and np.isfinite(rmt_t).all()
    assert rmt_t[0] > 0.25  # absorption ratio surged under common crisis factor!

    vol_t = produce_vol_jump_vrp_target_fp64(ret[15:45], ret[45:75])
    assert vol_t.shape == (4,) and np.isfinite(vol_t).all()
    assert vol_t[0] > 1.0  # log-RV surged strongly!
    assert vol_t[1] > 0.0  # BNS jump share positive from -0.25 crash bar!

    tail_t = produce_tail_shape_target_fp64(ret[45:75], ruin_threshold=-0.20)
    assert tail_t.shape == (4,) and np.isfinite(tail_t).all()
    assert tail_t[2] > 0.0  # positive left-tail ES severity

    # Pre-1992 orderflow producer enforces [ERA_ABSENT] = -1 honestly!
    _, flag_pre = produce_orderflow_liquidity_target_fp64(
        context_max_avail_ts_ns=TS_1985_MID,
        target_start_ts_ns=TS_1985_MID + NS_PER_DAY,
        target_end_ts_ns=TS_1985_MID + 5 * NS_PER_DAY,
        buy_volume=np.ones((5, n_assets)),
        sell_volume=np.ones((5, n_assets)),
        abs_returns=np.abs(ret[45:50]),
        dollar_volume=np.full((5, n_assets), 1e6),
    )
    assert flag_pre == ERA_ABSENT

    # Full panel producer -> wired directly into MarketPhysicsJEPA.compute_pretraining_loss!
    # Real XNYS daily closes (zero weekends/holidays!): H_7D resolves exact >= +7 civil days via
    # Tier A resolve_weekly_h7d_exit_session_idx, H_1MTH = 21 trading sessions!
    ts_post = _make_exchange_daily_closes_ns(MarketId.US_EQ, TS_2015_MID, t_len)
    us_pids = np.full(n_assets, US_STOCK_PID, dtype=np.int64)
    buy_v = rng.uniform(200.0, 400.0, size=(t_len, n_assets))
    sell_v = rng.uniform(500.0, 900.0, size=(t_len, n_assets))
    dol_v = (buy_v + sell_v) * 100.0
    targets_post, ctx_ts, tgt_s, tgt_e = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_post,
        panel_returns=ret,
        context_indices=[35, 44],
        context_window=25,
        horizon_slots=[8, 9],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    # Verify exact produced clocks (H_7D >= +7 civil days, H_1MTH = 21 trading sessions)!
    assert int(ctx_ts[1].item()) == int(ts_post[44])
    assert int(tgt_s[1, 0].item()) == int(ts_post[45])
    assert int(tgt_e[1, 0].item()) - int(ctx_ts[1].item()) >= 7 * NS_PER_DAY
    assert int(tgt_e[1, 0].item()) == int(ts_post[49])  # XNYS 5 trading sessions = 7 civil days
    assert int(tgt_s[1, 1].item()) == int(ts_post[45])
    assert int(tgt_e[1, 1].item()) == int(ts_post[65])  # 1M = 21 trading sessions
    assert targets_post.rv_jv_vrp_state is not None
    ref_vol_1w = produce_vol_jump_vrp_target_fp64(ret[20:45], ret[45:50])
    assert np.allclose(targets_post.rv_jv_vrp_state[1, 0].numpy(), ref_vol_1w, atol=1e-12)

    jepa = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    ).double()
    out_j = jepa.compute_pretraining_loss(
        context_x=torch.randn(2, 8, dtype=torch.float64),
        target_x=torch.randn(2, 2, 8, dtype=torch.float64),
        context_max_avail_ts_ns=ctx_ts,
        target_start_ts_ns=tgt_s,
        target_end_ts_ns=tgt_e,
        horizon_slots=[8, 9],
        physics_targets=targets_post,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert all(out_j.head_active_counts[k] == 4 for k in out_j.head_active_counts)
    assert math.isfinite(float(out_j.total_loss.item()))

    # Pre-1992 panel produces ERA_ABSENT for flow head while daily+ RMT/vol/tail stay active!
    ts_pre = _make_exchange_daily_closes_ns(MarketId.US_EQ, TS_1985_MID, t_len)
    targets_pre, ctx_pre, tgt_s_pre, tgt_e_pre = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_pre,
        panel_returns=ret,
        context_indices=[35, 44],
        context_window=25,
        horizon_slots=[8, 9],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert targets_pre.flow_presence_flags is not None
    assert bool((targets_pre.flow_presence_flags == ERA_ABSENT).all().item())
    out_pre = jepa.compute_pretraining_loss(
        context_x=torch.randn(2, 8, dtype=torch.float64),
        target_x=torch.randn(2, 2, 8, dtype=torch.float64),
        context_max_avail_ts_ns=ctx_pre,
        target_start_ts_ns=tgt_s_pre,
        target_end_ts_ns=tgt_e_pre,
        horizon_slots=[8, 9],
        physics_targets=targets_pre,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert out_pre.head_active_counts["ofi_vpin_amihud_state"] == 0
    assert out_pre.head_active_counts["delta_rmt_top_k"] == 4


def test_regression_p1_b2_2_3_4_and_p2_b2_3_jepa_numerics() -> None:
    # P1-B2-2: Exact 5% tail cell truncation witness: q[:3]=[-1,-1,0], q50=0, iqr=1 -> 0.75 exact!
    q19 = torch.zeros((1, 19), dtype=torch.float64)
    q19[0, 0] = -1.0
    q19[0, 1] = -1.0
    q19[0, 2] = 0.0
    q19[0, 6] = -0.5  # q25
    q19[0, 9] = 0.0  # q50
    q19[0, 12] = 0.5  # q75 -> iqr = 1.0
    summary = summarize_tail_shape_from_19q_fp64(q19, torch.tensor([0.05], dtype=torch.float64))
    assert math.isclose(float(summary[0, 2].item()), 0.75, rel_tol=0.0, abs_tol=1e-14)

    # P1-B2-3: 0-valid and 1-valid inputs containing masked NaN/+inf/-inf -> finite 0.0 & 0.0 grad!
    for n_valid in (0, 1):
        z = torch.tensor(
            [
                [1.0, -2.0],
                [float("nan"), float("inf")],
                [float("-inf"), float("nan")],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        vm = torch.tensor([n_valid == 1, False, False], dtype=torch.bool)
        vic = vicreg_anticollapse_loss_fp64(z, valid_mask=vm, allow_unkeyed_single_partition=True)
        sig = sigreg_anticollapse_loss_fp64(z, valid_mask=vm, allow_unkeyed_single_partition=True)
        assert float(vic.total_anticollapse_loss.item()) == 0.0
        assert float(sig.item()) == 0.0
        (vic.total_anticollapse_loss + sig).backward()
        assert z.grad is not None
        assert bool(torch.isfinite(z.grad).all().item())
        assert float(z.grad.abs().max().item()) == 0.0

    # P1-B2-4: Exact +2**53 shift witness -> cov loss == 4.0 and exact gradients!
    base = torch.tensor([[0.0, 0.0], [2.0, 2.0]], dtype=torch.float64, requires_grad=True)
    shifted = (
        (torch.tensor([[0.0, 0.0], [2.0, 2.0]], dtype=torch.float64) + float(2**53))
        .detach()
        .requires_grad_(True)
    )
    vic_base = vicreg_anticollapse_loss_fp64(base, allow_unkeyed_single_partition=True)
    vic_shift = vicreg_anticollapse_loss_fp64(shifted, allow_unkeyed_single_partition=True)
    assert math.isclose(float(vic_base.covariance_loss.item()), 4.0, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(float(vic_shift.covariance_loss.item()), 4.0, rel_tol=0.0, abs_tol=1e-14)
    vic_base.total_anticollapse_loss.backward()
    vic_shift.total_anticollapse_loss.backward()
    assert base.grad is not None and shifted.grad is not None
    assert float((base.grad - shifted.grad).abs().max().item()) <= 1e-13

    # P2-B2-3: Representable operating range rejects underflow/overflow extremes fail-closed!
    with pytest.raises(ValueError, match="sigma"):
        sigreg_anticollapse_loss_fp64(
            torch.randn(4, 4, dtype=torch.float64),
            sigma=1e-200,
            allow_unkeyed_single_partition=True,
        )
    with pytest.raises(ValueError, match="eps"):
        vicreg_anticollapse_loss_fp64(
            torch.randn(4, 4, dtype=torch.float64),
            eps=1e-200,
            allow_unkeyed_single_partition=True,
        )
    with pytest.raises(ValueError, match="sigreg_sigma"):
        MarketPhysicsJEPAConfig(sigreg_sigma=1e-200)
    with pytest.raises(ValueError, match="simbal_eps"):
        OrthogonalRegimeMoEConfig(simbal_eps=1e-200)
    with pytest.raises(ValueError, match="ortho_eps"):
        OrthogonalRegimeMoEConfig(ortho_eps=1e-200)
    with pytest.raises(ValueError, match="router_temperature"):
        OrthogonalRegimeMoEConfig(router_temperature=1e-200)


def test_regression_p1_b2_5_6_conformal_ipw_binding_and_selective_risk() -> None:
    # P1-B2-5: Explored decision (pi=0.05, loss=1.0) moves CA-OCRC threshold 0.5 -> 1.0 exact!
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_alpha=0.05,
            conformal_step_size=0.05,
            conformal_exploration_prob=0.05,
            conformal_seed=77,
        )
    )
    explored_id = None
    rejected_id = None
    ts_cur = TS_2015_MID
    for i in range(200):
        ts_cur = TS_2015_MID + i * NS_PER_DAY
        d = ks.step(decision_ts_ns=ts_cur, conformal_score=0.1)  # below init threshold 0.5
        assert d.conformal_decision_id is not None
        if d.conformal_decision_selected and explored_id is None:
            assert math.isclose(float(d.conformal_decision_propensity or 0.0), 0.05, abs_tol=1e-12)
            explored_id = d.conformal_decision_id
        elif (not d.conformal_decision_selected) and rejected_id is None:
            rejected_id = d.conformal_decision_id
        if explored_id is not None and rejected_id is not None:
            break
    assert explored_id is not None and rejected_id is not None

    # Recording a rejected decision as selected MUST raise ValueError!
    with pytest.raises(ValueError, match="contradicts recorded decision"):
        ks.step(
            decision_ts_ns=ts_cur + NS_PER_DAY,
            conformal_decision_id=rejected_id,
            conformal_selected=True,
            conformal_loss=0.0,
            conformal_matured_ts_ns=ts_cur + NS_PER_DAY,
        )

    # DR-SCRC Horvitz-Thompson (CE-4): recording explored abstention (score=0.1 < threshold=0.5,
    # pi=0.05, loss=1.0) binds exact 1/pi=20.0 IPW weight without exploding threshold 0.5 -> 1.0!
    d_ipw = ks.step(
        decision_ts_ns=ts_cur + NS_PER_DAY,
        conformal_decision_id=explored_id,
        conformal_loss=1.0,
        conformal_matured_ts_ns=ts_cur + NS_PER_DAY,
    )
    assert math.isclose(float(ks._ca_ocrc.last_ipw_weight), 20.0, abs_tol=1e-12)
    assert math.isclose(d_ipw.conformal_online_threshold, 0.5, abs_tol=1e-12)
    # Direct target-policy selection (score=0.8 >= threshold=0.5, pi=1.0, loss=1.0) updates
    # threshold by exact step_size * (1.0 - alpha) = 0.05 * 0.95 = +0.0475 -> 0.5475!
    d_sel = ks.step(decision_ts_ns=ts_cur + 2 * NS_PER_DAY, conformal_score=0.8)
    assert d_sel.conformal_decision_selected is True
    assert d_sel.conformal_decision_id is not None
    d_upd = ks.step(
        decision_ts_ns=ts_cur + 3 * NS_PER_DAY,
        conformal_decision_id=d_sel.conformal_decision_id,
        conformal_loss=1.0,
        conformal_matured_ts_ns=ts_cur + 3 * NS_PER_DAY,
    )
    assert math.isclose(d_upd.conformal_online_threshold, 0.5475, abs_tol=1e-12)

    # External outcome omitting conformal_include_prob or conformal_selected MUST fail closed!
    with pytest.raises(ValueError, match="explicit conformal_selected and conformal_include_prob"):
        ks.step(decision_ts_ns=ts_cur + 4 * NS_PER_DAY, conformal_loss=0.2)

    # P1-B2-6 (Part A): 25 same-session records MUST NOT create 2 blocks!
    ks_same = RegimeShiftKillSwitch()
    d_same = None
    for k in range(25):
        d_same = ks_same.step(
            decision_ts_ns=TS_2015_MID + k * 1_000_000,  # same UTC day/session!
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
        )
    assert d_same is not None
    assert d_same.conformal_n_blocks <= 1
    assert d_same.conformal_ready is False
    assert d_same.conformal_risk_ucb is None

    # P1-B2-6 (Part B): Exact Astra witness: 300 blocks × (1 selected loss=1 + 99 abstained)
    # -> realized selective risk == 1.0 -> UCB MUST be 1.0 (NOT 0.03879!) and trigger break!
    ks_sel = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=300,
            conformal_max_block_rows=100,
            conformal_alpha=0.05,
            conformal_delta=0.05,
        )
    )
    d_sel_last = None
    # 600 distinct sessions with block_size=1, embargo_gap=1 -> 300 embargoed session blocks
    for s in range(600):
        base_ts = TS_2015_MID + s * NS_PER_DAY
        # 1 selected with loss=1.0 + 99 abstained per session
        ks_sel.step(
            decision_ts_ns=base_ts,
            conformal_loss=1.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_session_expected_rows=100,
            conformal_external_decision_id=f"sel_{s}_0",
        )
        for j in range(1, 100):
            d_sel_last = ks_sel.step(
                decision_ts_ns=base_ts + j * 1_000,
                conformal_loss=0.0,
                conformal_selected=False,
                conformal_include_prob=0.05,
                conformal_session_id=s,
                conformal_session_expected_selected=1,
                conformal_session_expected_rows=100,
                conformal_external_decision_id=f"sel_{s}_{j}",
            )
    assert d_sel_last is not None
    assert d_sel_last.conformal_ready is True
    assert d_sel_last.conformal_n_blocks == 300
    assert d_sel_last.conformal_risk_ucb is not None
    assert math.isclose(d_sel_last.conformal_risk_ucb, 1.0, abs_tol=1e-12)
    assert d_sel_last.conformal_violation is True
    assert d_sel_last.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_sel_last.ttt_lr_scale == 0.0 and d_sel_last.gross_exposure_cap == 0.0


def test_regression_p1_b2_7_8_and_p2_b2_2_moe_causal_bias_and_gradient_isolation() -> None:
    # P1-B2-7: Idempotent per-(partition, session) bias updates + strict `< decision_ts_ns` lookup!
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=2)
    )
    t_s1 = TS_2015_MID + NS_PER_DAY
    b1 = moe.update_historical_load_bias(
        [0.8, 0.2, 0.0, 0.0],
        completed_session_id=1,
        as_of_ts_ns=t_s1,
        fm8_partition_id=US_STOCK_PID,
        update_rate=0.1,
    )
    # Replaying identical (US_STOCK_PID, session=1) MUST be idempotent (zero drift toward clip!)
    b1_replay = moe.update_historical_load_bias(
        [0.8, 0.2, 0.0, 0.0],
        completed_session_id=1,
        as_of_ts_ns=t_s1,
        fm8_partition_id=US_STOCK_PID,
        update_rate=0.1,
    )
    assert_zero_drift_disabled(b1_replay, b1, label="moe_idempotent_replay")
    # Conflicting replay on same (partition, session) MUST raise ValueError!
    with pytest.raises(ValueError, match="CONFLICTING_SESSION_LOAD_BIAS_UPDATE"):
        moe.update_historical_load_bias(
            [0.25, 0.25, 0.25, 0.25],
            completed_session_id=1,
            as_of_ts_ns=t_s1,
            fm8_partition_id=US_STOCK_PID,
            update_rate=0.1,
        )

    # Calling forward without fm8_partition_id or decision_ts_ns when history exists MUST fail!
    h_q = torch.randn(2, 8, dtype=torch.float32)
    with pytest.raises(ValueError, match="FM8_PARTITION_ID_REQUIRED"):
        moe(h_q)
    with pytest.raises(ValueError, match="decision_ts_ns is required"):
        moe(h_q, fm8_partition_id=US_STOCK_PID)

    # Future session (as_of == decision_ts) and foreign partition (CN_STOCK_PID) yield 0.000e+00!
    bias_eq, _ = moe.lookup_causal_load_snapshot(decision_ts_ns=t_s1, fm8_partition_id=US_STOCK_PID)
    bias_foreign, _ = moe.lookup_causal_load_snapshot(
        decision_ts_ns=t_s1 + NS_PER_DAY, fm8_partition_id=CN_STOCK_PID
    )
    bias_after, _ = moe.lookup_causal_load_snapshot(
        decision_ts_ns=t_s1 + 1, fm8_partition_id=US_STOCK_PID
    )
    assert float(np.max(np.abs(bias_eq))) == 0.0
    assert float(np.max(np.abs(bias_foreign))) == 0.0
    assert float(np.max(np.abs(bias_after))) > 0.0

    # P1-B2-8: Exact Astra 2-token witness (`top_k=1`, uniform token 0, perturb ONLY token 1 /
    # other market) -> literal 0.000e+00 drift on BOTH forward output AND input gradient of tok 0!
    moe_iso = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=8,
            expert_ffn_dim=8,
            top_k=1,
            lambda_load_balance=1.0,
            load_balance_mode="isolated_prior",
        )
    ).double()
    with torch.no_grad():
        moe_iso.w_out.weight.copy_(torch.randn((8, 8), dtype=torch.float64) * 0.2)
    # Record a non-uniform past session on US_STOCK_PID so isolated_prior has live non-zero LB grad!
    moe_iso.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    parts = torch.tensor([US_STOCK_PID, CN_STOCK_PID], dtype=torch.int64)
    ts_dec = torch.full((2,), TS_2015_MID + NS_PER_DAY, dtype=torch.int64)

    h1 = torch.tensor(
        [[0.0] * 8, [3.0, -2.0, 1.0, 0.5, -1.0, 2.0, -0.5, 1.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r1 = moe_iso(h1, decision_ts_ns=ts_dec, fm8_partition_id=parts, return_details=True)
    (r1.output.sum() + r1.total_aux_loss).backward()
    assert h1.grad is not None
    g0_1 = h1.grad[0].detach().clone()

    h2 = torch.tensor(
        [[0.0] * 8, [-4.0, 5.0, -3.0, 2.5, 4.0, -1.0, 3.5, -2.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r2 = moe_iso(h2, decision_ts_ns=ts_dec, fm8_partition_id=parts, return_details=True)
    (r2.output.sum() + r2.total_aux_loss).backward()
    assert h2.grad is not None
    assert_zero_drift_disabled(r2.output[0], r1.output[0], label="moe_cross_market_fwd")
    assert_zero_drift_disabled(h2.grad[0], g0_1, label="moe_cross_market_grad")

    # P2-B2-2: Disabled MoE details return internally consistent entropy==1.0 & available==False!
    moe_dis = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, enabled=False)
    )
    res_dis = moe_dis(torch.randn(3, 8, dtype=torch.float32), return_details=True)
    assert res_dis.enabled is False
    assert res_dis.router_diagnostics_available is False
    assert bool(torch.allclose(res_dis.router_entropy_norm, torch.ones(3, dtype=torch.float64)))


def test_regression_p1_b2_9_10_and_p2_b2_1_4_5_killswitch_numerics_and_atomicity() -> None:
    # P1-B2-9 (Part A): Subnormal WWZ26 witness: gamma=1, VaR=0, loss=ES=2**-1074, p=0.05 -> 20.0!
    sub = math.ldexp(1.0, -1074)
    assert sub > 0.0
    ks_sub = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05))
    d_sub = _commit_and_step_wwz(
        ks_sub,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=sub,
        var_loss=0.0,
        es_loss=sub,
    )
    assert math.isclose(d_sub.edet_last_e_value, 20.0, rel_tol=0.0, abs_tol=1e-13)
    # Huge loss against subnormal ES - VaR cleanly yields +inf (never OverflowError!)
    ks_sub_hi = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05))
    d_sub_hi = _commit_and_step_wwz(
        ks_sub_hi,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=1e308,
        var_loss=0.0,
        es_loss=sub,
    )
    assert math.isinf(d_sub_hi.edet_last_e_value) and d_sub_hi.edet_alarm_active is True

    # P1-B2-9 (Part B): conformal_include_prob=NaN obeys nonfinite_policy="abstain" (not crash!)
    ks_pi = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    d_pi = ks_pi.step(
        decision_ts_ns=TS_2015_MID,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=float("nan"),
    )
    assert d_pi.nonfinite_failsafe_triggered is True
    assert d_pi.ttt_lr_scale == 0.0 and d_pi.gross_exposure_cap == 0.0

    # P1-B2-10: Warmup shock [10000, 0, ..., 0] (30 obs) -> next obs [1.0] STILL triggers break!
    ks_w = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-6)
    )
    for t in range(30):
        val = 10_000.0 if t == 0 else 0.0
        dw = ks_w.step(
            decision_ts_ns=TS_2015_MID + t * NS_PER_DAY,
            obs_vector=np.array([val], dtype=np.float64),
        )
        assert dw.turbulence_ready is False
    d_shock = ks_w.step(
        decision_ts_ns=TS_2015_MID + 30 * NS_PER_DAY,
        obs_vector=np.array([1.0], dtype=np.float64),
    )
    assert d_shock.turbulence_ready is True
    assert d_shock.turbulence_d is not None and d_shock.turbulence_d > 800_000.0
    assert d_shock.flash_crash_triggered is True
    assert d_shock.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # P1-B2-10: k_dim + 2 > turb_window raises ValueError fail-closed!
    ks_dim = RegimeShiftKillSwitch(KillSwitchConfig(turb_window=6, turb_min_obs=4))
    with pytest.raises(ValueError, match="turb_window >= k_dim \\+ 2"):
        ks_dim.step(decision_ts_ns=TS_2015_MID, obs_vector=np.zeros(5, dtype=np.float64))

    # P2-B2-1: Calm interior observation with default gammas=(0.10, 0.25, 0.50) -> max_e == 0.9!
    ks_calm = RegimeShiftKillSwitch()
    d_calm_e = _commit_and_step_wwz(
        ks_calm,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=0.0,
        var_loss=0.02,
        es_loss=0.03,
    )
    assert math.isclose(d_calm_e.edet_last_e_value, 0.9, rel_tol=0.0, abs_tol=1e-14)

    # P2-B2-4: Out-of-int64 timestamp rejected; 10 -> abstain@20 -> 15 rollback rejected!
    ks_clk = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    with pytest.raises(ValueError, match="signed int64 range"):
        ks_clk.step(decision_ts_ns=1 << 63)
    ks_clk.step(decision_ts_ns=TS_2015_MID + 10 * NS_PER_DAY)
    d_abs = ks_clk.step(
        decision_ts_ns=TS_2015_MID + 20 * NS_PER_DAY,
        turbulence_zscore=float("nan"),
    )
    assert d_abs.nonfinite_failsafe_triggered is True
    with pytest.raises(ValueError, match="NON_MONOTONIC_STREAM_TIMESTAMP"):
        ks_clk.step(decision_ts_ns=TS_2015_MID + 15 * NS_PER_DAY)

    # P2-B2-5: apply_exposure_cap rejects NaN weights under "raise", zeroes under "abstain"!
    d_pos = RegimeShiftKillSwitch().step(decision_ts_ns=TS_2015_MID)
    assert d_pos.gross_exposure_cap == 1.0
    bad_w_np = np.array([float("nan"), 0.2], dtype=np.float64)
    bad_w_pt = torch.tensor([float("nan"), 0.2], dtype=torch.float64)
    with pytest.raises(ValueError, match="NON_FINITE_PORTFOLIO_WEIGHTS"):
        apply_exposure_cap(bad_w_np, d_pos, nonfinite_policy="raise")
    with pytest.raises(ValueError, match="NON_FINITE_PORTFOLIO_WEIGHTS"):
        apply_exposure_cap(bad_w_pt, d_pos, nonfinite_policy="raise")
    safe_np = apply_exposure_cap(bad_w_np, d_pos, nonfinite_policy="abstain")
    safe_pt = apply_exposure_cap(bad_w_pt, d_pos, nonfinite_policy="abstain")
    assert isinstance(safe_np, np.ndarray) and float(np.sum(np.abs(safe_np))) == 0.0
    assert isinstance(safe_pt, torch.Tensor) and float(safe_pt.abs().sum().item()) == 0.0


# ===========================================================================
# GROUP E: Bug-to-Property Universal Hypothesis Suite & Implicit Invariants
# (#1694 permanent quality mandate — every fixed bug generalized across domain)
# ===========================================================================


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    ctx_ts=st.integers(min_value=-1_388_534_400_000_000_000, max_value=SEAL_CUTOFF_TS_NS - 10),
    gap_days=st.integers(min_value=1, max_value=20),
    slot=st.integers(min_value=0, max_value=NUM_JEPA_HORIZONS - 1),
    all_masked_false=st.booleans(),
)
def test_property_p0_b2_1_full_window_mode_a_seal_padding_and_int64_bounds(
    ctx_ts: int,
    gap_days: int,
    slot: int,
    all_masked_false: bool,
) -> None:
    """Universal property for P0-B2-1: Mode A seals full window BEFORE masking + padding algebra."""
    tgt_start = ctx_ts + gap_days * NS_PER_DAY
    dur_ns = CANONICAL_12_MIN_DURATION_NS[slot]
    tgt_end = tgt_start + dur_ns
    vm = torch.tensor([not all_masked_false, False], dtype=torch.bool)
    ctx_t = torch.tensor([ctx_ts, PADDING_TS_NS], dtype=torch.int64)
    tgt_t = torch.tensor([tgt_start, PADDING_TS_NS], dtype=torch.int64)
    end_t = torch.tensor([tgt_end, PADDING_TS_NS], dtype=torch.int64)

    crosses_seal = (tgt_start >= SEAL_CUTOFF_TS_NS) or (tgt_end >= SEAL_CUTOFF_TS_NS)
    if crosses_seal:
        # Even when all_masked_false=True, non-padding post-seal clocks MUST raise!
        with pytest.raises(SealViolationError):
            validate_temporal_separation(
                ctx_t,
                tgt_t,
                target_end_ts_ns=end_t,
                valid_mask=vm,
                data_mode=DataMode.MODE_A_PRE2024,
            )
    else:
        validate_temporal_separation(
            ctx_t,
            tgt_t,
            target_end_ts_ns=end_t,
            valid_mask=vm,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Implicit invariant: PADDING_TS_NS in an active row ALWAYS raises ValueError!
    with pytest.raises(ValueError, match="PADDING_TS_NS_IN_ACTIVE_SAMPLE"):
        validate_temporal_separation(
            torch.tensor([PADDING_TS_NS], dtype=torch.int64),
            torch.tensor([ctx_ts], dtype=torch.int64),
            target_end_ts_ns=torch.tensor([ctx_ts + NS_PER_DAY], dtype=torch.int64),
            valid_mask=torch.tensor([True], dtype=torch.bool),
            data_mode=DataMode.MODE_B_LIVE_T0,
        )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    submit_t=st.integers(min_value=0, max_value=5),
    delay=st.integers(min_value=1, max_value=6),
    policy=st.sampled_from(["raise", "abstain"]),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    channel=st.sampled_from(["wwz", "conformal"]),
)
def test_property_p0_b2_2_immature_payload_invariance_and_maturity_trigger(
    submit_t: int,
    delay: int,
    policy: str,
    bad_val: float,
    channel: str,
) -> None:
    """Property for P0-B2-2: immature nonfinite payload yields 0.000e+00 drift pre-maturity."""
    ks_c = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy=policy))  # type: ignore[arg-type]
    ks_b = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy=policy))  # type: ignore[arg-type]
    mat_t = submit_t + delay
    mat_ts = TS_2015_MID + mat_t * NS_PER_DAY

    for t in range(mat_t):
        ts = TS_2015_MID + t * NS_PER_DAY
        kw_c: dict[str, object] = {"decision_ts_ns": ts}
        kw_b: dict[str, object] = {"decision_ts_ns": ts}
        if t == submit_t:
            if channel == "wwz":
                kw_c.update(
                    realized_loss=0.0,
                    var_loss=0.02,
                    es_loss=0.03,
                    bet_start_ts_ns=ts,
                    bet_matured_ts_ns=mat_ts,
                )
                kw_b.update(
                    realized_loss=bad_val,
                    var_loss=0.02,
                    es_loss=0.03,
                    bet_start_ts_ns=ts,
                    bet_matured_ts_ns=mat_ts,
                )
            else:
                kw_c.update(
                    conformal_loss=0.0,
                    conformal_selected=True,
                    conformal_include_prob=1.0,
                    conformal_emit_ts_ns=ts,
                    conformal_matured_ts_ns=mat_ts,
                )
                kw_b.update(
                    conformal_loss=bad_val,
                    conformal_selected=True,
                    conformal_include_prob=1.0,
                    conformal_emit_ts_ns=ts,
                    conformal_matured_ts_ns=mat_ts,
                )
        assert ks_c.step(**kw_c) == ks_b.step(**kw_b)

    if policy == "raise":
        with pytest.raises(ValueError, match="NON_FINITE"):
            ks_b.step(decision_ts_ns=mat_ts)
    else:
        d_mat = ks_b.step(decision_ts_ns=mat_ts)
        assert d_mat.nonfinite_failsafe_triggered is True
        assert d_mat.ttt_lr_scale == 0.0 and d_mat.gross_exposure_cap == 0.0


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    exp_scale=st.integers(min_value=-1074, max_value=280),
    gamma=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    p_tail=st.floats(min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False),
    k_mult=st.sampled_from([0.0, 0.5, 1.0, 2.0]),
)
def test_property_p0_b2_3_and_p1_b2_9_and_p2_b2_1_wwz26_scale_invariance_and_uncapped_sr(
    exp_scale: int,
    gamma: float,
    p_tail: float,
    k_mult: float,
) -> None:
    """Universal property for P0-B2-3, P1-B2-9, P2-B2-1 & New P1-B2-9: exact FP64 oracle."""
    d_scale = math.ldexp(1.0, exp_scale)
    loss_val = k_mult * d_scale
    # New P1-B2-9: Compute oracle from the actual represented FP64 loss_val and d_scale
    # (when 0.5 * 2**-1074 rounds to 0.0 in IEEE-754 binary64, the represented ratio is 0.0!)
    if loss_val == 0.0:
        expected_e = 1.0 - gamma
    else:
        m_l, e_l = math.frexp(loss_val)
        m_e, e_e = math.frexp(d_scale)
        rep_ratio = (m_l / m_e) * math.ldexp(1.0, e_l - e_e)
        expected_e = 1.0 - gamma + gamma * (rep_ratio / p_tail)

    ks = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(gamma,), wwz26_p_tail=p_tail))
    dec = _commit_and_step_wwz(
        ks,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=loss_val,
        var_loss=0.0,
        es_loss=d_scale,
    )
    assert math.isclose(dec.edet_last_e_value, expected_e, rel_tol=1e-12, abs_tol=1e-13)


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    alpha=st.floats(min_value=0.03, max_value=0.25, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.01, max_value=0.20, allow_nan=False, allow_infinity=False),
    m_abstain=st.integers(min_value=0, max_value=25),
)
def test_property_p0_b2_4_and_p1_b2_6_conformal_min_blocks_and_selective_risk_dominance(
    alpha: float,
    delta: float,
    m_abstain: int,
) -> None:
    """Universal property for P0-B2-4 & P1-B2-6: tight min blocks & zero abstention dilution."""
    b_min = min_zero_loss_certifiable_blocks(alpha, delta)
    assert b_min >= 2
    zero_err = np.zeros(b_min, dtype=np.float64)
    full_sel = np.ones(b_min, dtype=np.float64)
    no_under = np.zeros(b_min, dtype=np.bool_)

    # Zero-loss stream at exact b_min blocks MUST certify <= alpha!
    ucb_zero = _selective_risk_eb_ucb_fp64(
        zero_err, full_sel, no_under, delta=delta, check_alpha=alpha
    )
    assert ucb_zero <= alpha + 1e-12

    # Undersized window (< b_min) MUST be rejected by KillSwitchConfig fail-closed!
    if b_min > 2:
        with pytest.raises(ValueError, match="conformal_max_blocks"):
            KillSwitchConfig(
                conformal_alpha=alpha, conformal_delta=delta, conformal_max_blocks=b_min - 1
            )

    # Abstention dilution invariance: 1 selected loss=1 + m_abstain abstained -> UCB == 1.0 ALWAYS!
    mass = 1.0 / float(1 + m_abstain)
    b_err_100 = np.full(b_min, mass, dtype=np.float64)
    b_sel_100 = np.full(b_min, mass, dtype=np.float64)
    ucb_100 = _selective_risk_eb_ucb_fp64(
        b_err_100, b_sel_100, no_under, delta=delta, check_alpha=alpha
    )
    assert math.isclose(ucb_100, 1.0, abs_tol=1e-12)


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    shift_exp=st.integers(min_value=0, max_value=51),
    n_valid=st.sampled_from([0, 1]),
    q_inc=st.lists(
        st.floats(min_value=1e-3, max_value=0.5, allow_nan=False, allow_infinity=False),
        min_size=18,
        max_size=18,
    ),
)
def test_property_p1_b2_2_3_4_jepa_shift_tail_and_masked_nan_invariants(
    shift_exp: int,
    n_valid: int,
    q_inc: list[float],
) -> None:
    """Property for P1-B2-2/3/4: 5% cell ES, +2**k shift invariance & masked-NaN safety."""
    # 1. Exact 5% truncated-cell ES across arbitrary monotonic 19Q curves
    q_vals = np.cumsum(np.array([-2.0, *q_inc], dtype=np.float64))
    q_t = torch.from_numpy(q_vals).unsqueeze(0)
    summ = summarize_tail_shape_from_19q_fp64(q_t, torch.tensor([0.05], dtype=torch.float64))
    es_exact = 0.35 * q_vals[0] + 0.40 * q_vals[1] + 0.25 * q_vals[2]
    iqr_exact = max(q_vals[12] - q_vals[6], 1e-6)
    expected_ratio = (q_vals[9] - es_exact) / iqr_exact
    assert math.isclose(float(summ[0, 2].item()), expected_ratio, rel_tol=1e-12, abs_tol=1e-12)

    # 2. Exact constant-shift invariance of VICReg covariance, variance, AND gradients up to +2**51
    base = torch.tensor([[0.0, 0.0], [2.0, 4.0], [4.0, 2.0]], dtype=torch.float64)
    shift = float(1 << shift_exp)
    x0 = base.clone().requires_grad_(True)
    x1 = (base + shift).detach().clone().requires_grad_(True)
    v0 = vicreg_anticollapse_loss_fp64(x0, allow_unkeyed_single_partition=True)
    v1 = vicreg_anticollapse_loss_fp64(x1, allow_unkeyed_single_partition=True)
    assert math.isclose(
        float(v0.variance_loss.item()), float(v1.variance_loss.item()), rel_tol=1e-12, abs_tol=1e-12
    )
    assert math.isclose(
        float(v0.covariance_loss.item()),
        float(v1.covariance_loss.item()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    v0.total_anticollapse_loss.backward()
    v1.total_anticollapse_loss.backward()
    assert x0.grad is not None and x1.grad is not None
    assert float((x0.grad - x1.grad).abs().max().item()) <= 1e-12

    # 3. Masked NaN/Inf with n_valid in {0, 1} yields exact finite 0.0 loss & 0.0 grad!
    z_nan = torch.tensor(
        [[1.0, -1.0], [float("nan"), float("inf")], [float("-inf"), float("nan")]],
        dtype=torch.float64,
        requires_grad=True,
    )
    vm = torch.tensor([n_valid == 1, False, False], dtype=torch.bool)
    l_v = vicreg_anticollapse_loss_fp64(
        z_nan, valid_mask=vm, allow_unkeyed_single_partition=True
    ).total_anticollapse_loss
    l_s = sigreg_anticollapse_loss_fp64(z_nan, valid_mask=vm, allow_unkeyed_single_partition=True)
    assert float(l_v.item()) == 0.0 and float(l_s.item()) == 0.0
    (l_v + l_s).backward()
    assert z_nan.grad is not None and bool(torch.isfinite(z_nan.grad).all().item())
    assert float(z_nan.grad.abs().max().item()) == 0.0


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    n_shocks=st.integers(min_value=1, max_value=10),
    shock_exp=st.floats(min_value=2.0, max_value=8.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=500),
)
def test_property_p1_b2_10_mad_warmup_50pct_breakdown_immunity(
    n_shocks: int,
    shock_exp: float,
    seed: int,
) -> None:
    """Universal property for P1-B2-10: up to 10/30 extreme warmup shocks never blind detector."""
    rng = np.random.Generator(np.random.PCG64(seed))
    shock_idx = set(rng.choice(30, size=n_shocks, replace=False).tolist())
    shock_mag = 10.0**shock_exp

    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-6)
    )
    for t in range(30):
        v = shock_mag if t in shock_idx else 0.0
        dw = ks.step(
            decision_ts_ns=TS_2015_MID + t * NS_PER_DAY,
            obs_vector=np.array([v], dtype=np.float64),
        )
        assert dw.turbulence_ready is False
    d_post = ks.step(
        decision_ts_ns=TS_2015_MID + 30 * NS_PER_DAY,
        obs_vector=np.array([1.0], dtype=np.float64),
    )
    assert d_post.turbulence_ready is True
    assert d_post.turbulence_d is not None and d_post.turbulence_d > 1e5
    assert d_post.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    replays=st.integers(min_value=1, max_value=5),
    top_k=st.sampled_from([None, 1, 2, 3, 4]),
    lb_mode=st.sampled_from(["isolated_prior", "partition_pooled"]),
    pert_scale=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_property_p1_b2_7_8_moe_idempotence_causality_and_fm8_grad_isolation(
    replays: int,
    top_k: int | None,
    lb_mode: str,
    pert_scale: float,
) -> None:
    """Universal property for P1-B2-7 & P1-B2-8: idempotent bias + 0.000e+00 FM-8 fwd/bwd bleed."""
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=8,
            expert_ffn_dim=8,
            top_k=top_k,
            lambda_load_balance=0.5,
            load_balance_mode=lb_mode,  # type: ignore[arg-type]
        )
    ).double()
    with torch.no_grad():
        gen_w = torch.Generator().manual_seed(144)
        moe.w_out.weight.copy_(torch.randn((8, 8), generator=gen_w, dtype=torch.float64) * 0.2)

    ts_s1 = TS_2015_MID
    b_first = moe.update_historical_load_bias(
        [0.7, 0.2, 0.05, 0.05],
        completed_session_id=10,
        as_of_ts_ns=ts_s1,
        fm8_partition_id=US_STOCK_PID,
        update_rate=0.1,
    )
    # Idempotence: f^replays(s, e) == f(s, e)
    for _ in range(replays):
        b_rep = moe.update_historical_load_bias(
            [0.7, 0.2, 0.05, 0.05],
            completed_session_id=10,
            as_of_ts_ns=ts_s1,
            fm8_partition_id=US_STOCK_PID,
            update_rate=0.1,
        )
        assert_zero_drift_disabled(b_rep, b_first, label="moe_prop_idempotence")

    # FM-8 forward AND input-gradient zero-bleed across distinct canonical partitions US vs CN!
    parts = torch.tensor([US_STOCK_PID, CN_STOCK_PID], dtype=torch.int64)
    ts_dec = torch.full((2,), ts_s1 + NS_PER_DAY, dtype=torch.int64)
    gen = torch.Generator().manual_seed(145)
    h_base = torch.randn((2, 8), generator=gen, dtype=torch.float64)

    h1 = h_base.clone().requires_grad_(True)
    r1 = moe(h1, decision_ts_ns=ts_dec, fm8_partition_id=parts, return_details=True)
    (r1.output.sum() + r1.total_aux_loss).backward()
    assert h1.grad is not None
    g0_1 = h1.grad[0].detach().clone()

    h2 = h_base.clone()
    h2[1] = h2[1] + pert_scale
    h2.requires_grad_(True)
    r2 = moe(h2, decision_ts_ns=ts_dec, fm8_partition_id=parts, return_details=True)
    (r2.output.sum() + r2.total_aux_loss).backward()
    assert h2.grad is not None

    assert_zero_drift_disabled(r2.output[0], r1.output[0], label="moe_prop_fm8_fwd")
    assert_zero_drift_disabled(h2.grad[0], g0_1, label="moe_prop_fm8_grad")

    # Foreign-token REMOVAL preserves US gradient within 1 FP64 ULP (BLAS dgemv vs dgemm)
    h_solo = h_base[:1].clone().requires_grad_(True)
    r_solo = moe(
        h_solo,
        decision_ts_ns=ts_dec[:1],
        fm8_partition_id=parts[:1],
        return_details=True,
    )
    (r_solo.output.sum() + r_solo.total_aux_loss).backward()
    assert h_solo.grad is not None
    assert float((h_solo.grad[0] - g0_1).abs().max().item()) <= 1e-14


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    t_abs_days=st.integers(min_value=1, max_value=50),
    back_days=st.integers(min_value=1, max_value=10),
    weights_raw=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    bad_idx=st.integers(min_value=0, max_value=3),
)
def test_property_p1_b2_9_and_p2_b2_4_5_rollback_atomicity_clock_and_exposure_cap(
    t_abs_days: int,
    back_days: int,
    weights_raw: list[float],
    bad_idx: int,
) -> None:
    """Universal property for P1-B2-9, P2-B2-4, P2-B2-5: atomicity, clock monotonicity & cap."""
    # 1. Abstention advances emitted clock -> rollback strictly rejected
    ks_a = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    t0 = TS_2015_MID
    t_abs = t0 + t_abs_days * NS_PER_DAY
    ks_a.step(decision_ts_ns=t0)
    d_abs = ks_a.step(decision_ts_ns=t_abs, conformal_include_prob=float("nan"))
    assert d_abs.nonfinite_failsafe_triggered is True
    with pytest.raises(ValueError, match="NON_MONOTONIC_STREAM_TIMESTAMP"):
        ks_a.step(decision_ts_ns=t_abs - back_days)

    # 2. Transactional atomicity under "raise": failed step leaves bit-identical sibling state
    ks_ref = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    ks_err = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    ks_ref.step(decision_ts_ns=t0, obs_vector=np.array([0.01, -0.01], dtype=np.float64))
    ks_err.step(decision_ts_ns=t0, obs_vector=np.array([0.01, -0.01], dtype=np.float64))
    with pytest.raises(ValueError):
        ks_err.step(
            decision_ts_ns=t_abs,
            obs_vector=np.array([0.02, -0.02], dtype=np.float64),
            conformal_loss=1.5,  # invalid > 1.0 triggers mid-step rollback!
            conformal_selected=True,
            conformal_include_prob=1.0,
        )
    next_ts = t_abs + NS_PER_DAY
    assert ks_err.step(
        decision_ts_ns=next_ts, obs_vector=np.array([0.005, 0.005], dtype=np.float64)
    ) == ks_ref.step(decision_ts_ns=next_ts, obs_vector=np.array([0.005, 0.005], dtype=np.float64))

    # 3. apply_exposure_cap postcondition on both finite and NaN-corrupted portfolio weights
    d_ok = ks_ref.step(decision_ts_ns=next_ts + NS_PER_DAY)
    w_arr = np.asarray(weights_raw, dtype=np.float64)
    capped = apply_exposure_cap(w_arr, d_ok, nonfinite_policy="raise")
    assert isinstance(capped, np.ndarray)
    assert np.isfinite(capped).all()
    assert float(np.sum(np.abs(capped))) <= d_ok.gross_exposure_cap + 1e-12

    w_bad = w_arr.copy()
    w_bad[bad_idx] = float("nan")
    with pytest.raises(ValueError, match="NON_FINITE_PORTFOLIO_WEIGHTS"):
        apply_exposure_cap(w_bad, d_ok, nonfinite_policy="raise")
    w_safe = apply_exposure_cap(w_bad, d_ok, nonfinite_policy="abstain")
    assert isinstance(w_safe, np.ndarray) and float(np.sum(np.abs(w_safe))) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    start_ts=st.sampled_from([-631_152_000_000_000_000, TS_1985_MID, TS_2015_MID]),
    ctx_win=st.integers(min_value=8, max_value=14),
    slot_pair=st.sampled_from([(6, 1), (8, 5)]),
    seed=st.integers(min_value=1, max_value=200),
)
def test_property_p1_b2_1_panel_producers_zero_future_bleed_and_pre1992_honesty(
    start_ts: int,
    ctx_win: int,
    slot_pair: tuple[int, int],
    seed: int,
) -> None:
    """Property for P1-B2-1 & New P1-B2-2: 0.000e+00 bleed beyond target_end (incl NaN)."""
    h_slot, h_bars = slot_pair
    rng = np.random.Generator(np.random.PCG64(seed))
    t_len = ctx_win + h_bars + 8
    ts_arr = _make_exchange_daily_closes_ns(MarketId.US_EQ, start_ts, t_len)
    us_pids = np.full(4, US_STOCK_PID, dtype=np.int64)
    ret = rng.normal(0.0, 0.01, size=(t_len, 4))
    buy_v = rng.uniform(100.0, 500.0, size=(t_len, 4))
    sell_v = rng.uniform(100.0, 500.0, size=(t_len, 4))
    dol_v = (buy_v + sell_v) * 50.0

    ctx_idx = ctx_win - 1
    t1, _, _, tgt_e1 = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_arr,
        panel_returns=ret,
        context_indices=[ctx_idx],
        context_window=ctx_win,
        horizon_slots=[h_slot],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    end_idx = int(np.searchsorted(ts_arr, int(tgt_e1[0, 0].item())))
    # Mutate all panel rows strictly AFTER resolved target_end to NaN (New P1-B2-2)!
    ret_mut = ret.copy()
    ret_mut[end_idx + 1 :] = float("nan")
    t2, _, _, _ = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_arr,
        panel_returns=ret_mut,
        context_indices=[ctx_idx],
        context_window=ctx_win,
        horizon_slots=[h_slot],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert t1.delta_rmt_top_k is not None and t2.delta_rmt_top_k is not None
    assert t1.rv_jv_vrp_state is not None and t2.rv_jv_vrp_state is not None
    assert t1.ofi_vpin_amihud_state is not None and t2.ofi_vpin_amihud_state is not None
    assert t1.tail_shape_state is not None and t2.tail_shape_state is not None
    assert_zero_drift_disabled(t1.delta_rmt_top_k, t2.delta_rmt_top_k, label="prod_rmt_future")
    assert_zero_drift_disabled(t1.rv_jv_vrp_state, t2.rv_jv_vrp_state, label="prod_vol_future")
    assert_zero_drift_disabled(
        t1.ofi_vpin_amihud_state, t2.ofi_vpin_amihud_state, label="prod_flow_future"
    )
    assert_zero_drift_disabled(t1.tail_shape_state, t2.tail_shape_state, label="prod_tail_future")
    assert t1.flow_presence_flags is not None
    if int(ts_arr[ctx_idx]) < INTRADAY_ERA_START_TS_NS:
        assert int(t1.flow_presence_flags[0, 0].item()) == ERA_ABSENT
    else:
        assert int(t1.flow_presence_flags[0, 0].item()) == int(EraTag.FRESH)


# ===========================================================================
# GROUP F: Exhaustive Codex Astra Max Pass 2A Closure Regressions &
#          Deterministic Hypothesis Bug-to-Property Suite (5 P0 + 15 P1 + 3 P2)
# ===========================================================================


def test_pass2a_p0_b2_1_calendar_seal_and_empty_tensor_bypass_closed() -> None:
    """P0-B2-1: Friday 2023-12-29 21:00Z XNYS -> 2024-01-02 21:00Z sealed; empty tensor rejected."""
    # Exact Astra witness: Friday 2023-12-29 21:00:00Z (1703883600s) -> next XNYS close is
    # Tuesday 2024-01-02 21:00:00Z (1704229200s >= SEAL_CUTOFF_TS_NS)!
    ts_fri_2023_12_29_close = 1_703_883_600_000_000_000
    ts_tue_2024_01_02_close = 1_704_229_200_000_000_000
    derived_end = derive_market_calendar_target_end_ts_ns(
        torch.tensor([[ts_fri_2023_12_29_close]], dtype=torch.int64),
        horizon_slots=[6],  # H_1D (1 trading session)
        market_id=MarketId.US_EQ,
    )
    assert int(derived_end[0, 0].item()) == ts_tue_2024_01_02_close
    assert int(derived_end[0, 0].item()) >= SEAL_CUTOFF_TS_NS

    # Must raise SealViolationError in Mode A when using XNYS calendar derivation!
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            torch.tensor([ts_fri_2023_12_29_close - NS_PER_DAY], dtype=torch.int64),
            torch.tensor([[ts_fri_2023_12_29_close]], dtype=torch.int64),
            market_id=MarketId.US_EQ,
            horizon_slots=[6],
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Omitting BOTH target_end_ts_ns and market_id MUST fail closed!
    with pytest.raises(ValueError, match="EXPLICIT_TARGET_END_REQUIRED"):
        validate_temporal_separation(
            torch.tensor([TS_2015_MID], dtype=torch.int64),
            torch.tensor([[TS_2015_MID + NS_PER_DAY]], dtype=torch.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Exact Astra empty-tensor shape bypass witness: torch.empty((0, 1, 1), int64) MUST reject!
    with pytest.raises(ValueError, match="EMPTY_TENSOR_BYPASS_REJECTED"):
        validate_temporal_separation(
            torch.tensor([TS_2015_MID], dtype=torch.int64),
            torch.tensor([[TS_2015_MID + NS_PER_DAY]], dtype=torch.int64),
            target_end_ts_ns=torch.empty((0, 1, 1), dtype=torch.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )


def test_pass2a_p0_b2_3_log_space_wwz26_extreme_witness() -> None:
    """P0-B2-3: (ES=1, L=5e306)x2 -> (ES=2**1000, L=2**-30) yields R ~ 1.73834e307 & keeps alarm."""
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05, sr_a_min=100.0)
    )
    t0 = TS_2015_MID
    _commit_and_step_wwz(
        ks,
        start_ts=t0 - NS_PER_DAY,
        mat_ts=t0,
        loss=5e306,
        var_loss=0.0,
        es_loss=1.0,
    )
    _commit_and_step_wwz(
        ks,
        start_ts=t0,
        mat_ts=t0 + NS_PER_DAY,
        loss=5e306,
        var_loss=0.0,
        es_loss=1.0,
    )
    d3 = _commit_and_step_wwz(
        ks,
        start_ts=t0 + NS_PER_DAY,
        mat_ts=t0 + 2 * NS_PER_DAY,
        loss=math.ldexp(1.0, -30),
        var_loss=0.0,
        es_loss=math.ldexp(1.0, 1000),
    )
    # Independent log arithmetic: log(R_3) = 2*log(1e308) + log(2^-30 / (0.05 * 2^1000))
    # => R_3 = 1.73833895196...e307, ratio = R_3 / 100 = 1.73833895196...e305!
    expected_log_r3 = 2.0 * math.log(1e308) + (-math.log(0.05) - 1030.0 * math.log(2.0))
    expected_ratio = math.exp(expected_log_r3 - math.log(100.0))
    assert d3.edet_alarm_active is True
    assert d3.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d3.ttt_lr_scale == 0.0 and d3.gross_exposure_cap == 0.0
    assert math.isclose(d3.edet_sr_max_ratio, expected_ratio, rel_tol=1e-11)


def test_pass2a_p1_b2_9_promoted_p0_per_item_quarantine_and_retryable_ids() -> None:
    """P1-B2-9 [P0]: Valid sibling WWZ R=2000 persists past conformal NaN; raise IDs stay usable."""
    # Part A ("abstain"): exact Astra t=10 -> t=20 -> t=21 witness!
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(
            sr_gammas=(1.0,),
            wwz26_p_tail=0.05,
            sr_a_min=100.0,
            nonfinite_policy="abstain",
        )
    )
    t10 = TS_2015_MID + 10 * NS_PER_DAY
    t20 = TS_2015_MID + 20 * NS_PER_DAY
    t21 = TS_2015_MID + 21 * NS_PER_DAY
    d10 = ks.step(
        decision_ts_ns=t10,
        realized_loss=100.0,
        var_loss=0.0,
        es_loss=1.0,
        bet_start_ts_ns=t10,
        bet_matured_ts_ns=t20,
        conformal_loss=float("nan"),
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    assert d10.regime_alert_level == RegimeAlertLevel.NORMAL and d10.n_pending_immature == 2

    # At t=20: conformal NaN quarantined, WWZ R=2000 committed!
    d20 = ks.step(decision_ts_ns=t20)
    assert d20.nonfinite_failsafe_triggered is True
    assert d20.gross_exposure_cap == 0.0 and d20.ttt_lr_scale == 0.0
    assert math.isclose(d20.edet_sr_max_ratio, 20.0, rel_tol=1e-12)

    # At t=21 (calm channels): committed WWZ R=2000 alarm MUST persist (gross_cap == 0.0)!
    d21 = ks.step(decision_ts_ns=t21)
    assert d21.edet_alarm_active is True
    assert math.isclose(d21.edet_sr_max_ratio, 20.0, rel_tol=1e-12)
    assert d21.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d21.ttt_lr_scale == 0.0 and d21.gross_exposure_cap == 0.0

    # Part B ("raise"): failed split delivery MUST NOT consume forecast_id or decision_id!
    ks_r = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), nonfinite_policy="raise"))
    fid = ks_r.register_wwz26_forecast(
        bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=0.0, es_loss=1.0
    )
    with pytest.raises(ValueError, match="NON_FINITE"):
        ks_r.deliver_wwz26_outcome(forecast_id=fid, realized_loss=float("nan"), current_ts_ns=t20)
    # Retry same forecast_id with finite loss MUST succeed!
    ks_r.deliver_wwz26_outcome(forecast_id=fid, realized_loss=100.0, current_ts_ns=t20)
    d_ok = ks_r.step(decision_ts_ns=t20)
    assert d_ok.edet_alarm_active is True and math.isclose(d_ok.edet_sr_max_ratio, 10.0)

    dec_id, _, _, _ = ks_r.decide_conformal(0.9, decision_ts_ns=t20)
    with pytest.raises(ValueError, match="NON_FINITE"):
        ks_r.deliver_conformal_outcome(
            decision_id=dec_id, matured_ts_ns=t21, loss=float("nan"), current_ts_ns=t21
        )
    # Retry same decision_id with valid loss MUST succeed!
    ks_r.deliver_conformal_outcome(
        decision_id=dec_id, matured_ts_ns=t21, loss=1.0, current_ts_ns=t21
    )
    d_c = ks_r.step(decision_ts_ns=t21)
    assert d_c.conformal_online_threshold > 0.5


def test_pass2a_new_p0_b2_1_and_new_p0_b2_2_delivery_clock_and_direct_ucb_latch() -> None:
    """New P0-B2-1 & New P0-B2-2: Unified event clock, delivery observability & direct UCB latch."""
    t10 = TS_2015_MID + 10 * NS_PER_DAY
    t20 = TS_2015_MID + 20 * NS_PER_DAY
    t100 = TS_2015_MID + 100 * NS_PER_DAY

    # Exact Astra WWZ witness: deliver [10, 20] at t=100 -> step(20) MUST raise!
    ks1 = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=100.0))
    fid = ks1.register_wwz26_forecast(
        bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=0.0, es_loss=1.0
    )
    ks1.deliver_wwz26_outcome(forecast_id=fid, realized_loss=100.0, current_ts_ns=t100)
    with pytest.raises(ValueError, match="NON_MONOTONIC_EVENT_CLOCK"):
        ks1.step(decision_ts_ns=t20)
    # Step at t=100 observes it cleanly!
    d100 = ks1.step(decision_ts_ns=t100)
    assert d100.edet_alarm_active is True

    # Exact Astra Conformal witness: deliver at t=100 -> decide_conformal(20) & step(20) raise!
    ks2 = RegimeShiftKillSwitch()
    did, _, _, _ = ks2.decide_conformal(0.9, decision_ts_ns=t10)
    ks2.deliver_conformal_outcome(decision_id=did, matured_ts_ns=t20, loss=1.0, current_ts_ns=t100)
    with pytest.raises(ValueError, match="NON_MONOTONIC_EVENT_CLOCK"):
        ks2.decide_conformal(0.9, decision_ts_ns=t20)
    with pytest.raises(ValueError, match="NON_MONOTONIC_EVENT_CLOCK"):
        ks2.step(decision_ts_ns=t20)

    # New P0-B2-2: Direct UCB breach persists across ticks with no new evidence until superseded!
    ks3 = RegimeShiftKillSwitch()
    d_breach = ks3.step(decision_ts_ns=t10, conformal_risk_ucb=0.20)
    assert d_breach.gross_exposure_cap == 0.0 and d_breach.conformal_violation is True
    # Tick t+1 with NO new evidence MUST retain breach (NEVER silently release to 1.0)!
    d_hold = ks3.step(decision_ts_ns=t10 + NS_PER_DAY)
    assert d_hold.conformal_risk_ucb == 0.20
    assert d_hold.conformal_violation is True
    assert d_hold.gross_exposure_cap == 0.0
    assert d_hold.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    # Superseding with fresh admissible clean UCB releases cleanly to NORMAL!
    d_clear = ks3.step(decision_ts_ns=t10 + 2 * NS_PER_DAY, conformal_risk_ucb=0.01)
    assert d_clear.regime_alert_level == RegimeAlertLevel.NORMAL
    assert d_clear.gross_exposure_cap == 1.0


def test_pass2a_p1_b2_1_and_new_p1_b2_1_2_jepa_panel_horizon_era_fm8_and_window_finiteness() -> (
    None
):
    """P1-B2-1, New P1-B2-1, New P1-B2-2: Horizon bars, CN 2001 era, FM-8 split, unused NaN."""
    rng = np.random.Generator(np.random.PCG64(707))
    t_len = 50
    ts_us = _make_exchange_daily_closes_ns(MarketId.US_EQ, TS_2015_MID, t_len)
    us_pids = np.full(4, US_STOCK_PID, dtype=np.int64)
    cn_pids = np.full(4, CN_STOCK_PID, dtype=np.int64)
    ret_us = rng.normal(0.0, 0.01, size=(t_len, 4))
    buy_v = rng.uniform(100.0, 300.0, size=(t_len, 4))
    sell_v = rng.uniform(100.0, 300.0, size=(t_len, 4))
    dol_v = (buy_v + sell_v) * 100.0

    # P1-B2-1 (1): 5 daily bars tagged H_1D MUST fail closed!
    with pytest.raises(ValueError, match="HORIZON_BAR_FREQUENCY_MISMATCH"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_us,
            panel_returns=ret_us,
            context_indices=[30],
            context_window=20,
            horizon_bars=[5],
            horizon_slots=[6],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
        )

    # P1-B2-1 (2): CN 2001 panel supplied with microstructure MUST get flow_presence == ERA_ABSENT!
    ts_cn_2001 = _make_exchange_daily_closes_ns(MarketId.CN_A, TS_2001_MID, t_len)
    t_cn_2001, _, _, _ = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_cn_2001,
        panel_returns=ret_us,
        context_indices=[30],
        context_window=20,
        horizon_slots=[6, 8],
        market_id=MarketId.CN_A,
        instrument_type=InstrumentType.SINGLE_STOCK_CN,
        asset_fm8_partition_ids=cn_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
    )
    assert t_cn_2001.flow_presence_flags is not None
    assert bool((t_cn_2001.flow_presence_flags == ERA_ABSENT).all().item())

    # New P1-B2-1 (1): Mixed US+CN panel rejected by single-partition producer!
    mixed_parts = np.array([US_STOCK_PID, US_STOCK_PID, CN_STOCK_PID, CN_STOCK_PID], dtype=np.int64)
    with pytest.raises(ValueError, match="FM8_MIXED_PARTITION_REJECTED"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_us,
            panel_returns=ret_us,
            context_indices=[30],
            context_window=20,
            horizon_slots=[6],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            bar_frequency="1d",
            asset_fm8_partition_ids=mixed_parts,
        )

    # New P1-B2-1 (2): Partitioned producer holds US targets at 0.000e+00 drift when CN surges 100x!
    # 2015-07-06..2015-08-28: 40 consecutive real sessions with authentic per-exchange closes!
    t_len_c = 40
    ts_july6 = int(dt.datetime(2015, 7, 6, tzinfo=dt.UTC).timestamp()) * 1_000_000_000
    ts_us_common = _make_exchange_daily_closes_ns(MarketId.US_EQ, ts_july6, t_len_c)
    ts_cn_common = _make_exchange_daily_closes_ns(MarketId.CN_A, ts_july6, t_len_c)
    ts_by_pid = {US_STOCK_PID: ts_us_common, CN_STOCK_PID: ts_cn_common}
    ret_mixed_a = np.full((t_len_c, 4), 0.01, dtype=np.float64)
    ret_mixed_a[:, :2] = rng.normal(0.0, 0.01, size=(t_len_c, 2))
    ret_mixed_a[:, 2:] = rng.normal(0.0, 0.01, size=(t_len_c, 2))
    ret_mixed_b = ret_mixed_a.copy()
    ret_mixed_b[31:, 2:] = 1.0  # CN surges 0.01 -> 1.0!
    part_a = produce_fm8_partitioned_physics_targets(
        panel_ts_ns=ts_by_pid,
        panel_returns=ret_mixed_a,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        asset_instrument_types=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        context_indices=[30],
        context_window=20,
        horizon_slots=[6, 8],
        bar_frequency="1d",
    )
    part_b = produce_fm8_partitioned_physics_targets(
        panel_ts_ns=ts_by_pid,
        panel_returns=ret_mixed_b,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        asset_instrument_types=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        context_indices=[30],
        context_window=20,
        horizon_slots=[6, 8],
        bar_frequency="1d",
    )
    assert US_STOCK_PID in part_a and CN_STOCK_PID in part_a
    assert part_a[US_STOCK_PID][0].rv_jv_vrp_state is not None
    assert part_b[US_STOCK_PID][0].rv_jv_vrp_state is not None
    assert_zero_drift_disabled(
        part_a[US_STOCK_PID][0].rv_jv_vrp_state,
        part_b[US_STOCK_PID][0].rv_jv_vrp_state,
        label="fm8_us_vol_zero_bleed_from_cn_surge",
    )

    # New P1-B2-1 (3): Partitioned VICReg & SIGReg -> 0.000e+00 US grad drift when CN changes!
    z_us = torch.randn(4, 6, dtype=torch.float64)
    z_cn1 = torch.randn(4, 6, dtype=torch.float64)
    z_cn2 = z_cn1 * 100.0 + 50.0
    p_ids = torch.tensor([US_STOCK_PID] * 4 + [CN_STOCK_PID] * 4, dtype=torch.int64)

    za = torch.cat([z_us, z_cn1], dim=0).detach().clone().requires_grad_(True)
    zb = torch.cat([z_us, z_cn2], dim=0).detach().clone().requires_grad_(True)
    la = vicreg_anticollapse_loss_fp64(
        za, fm8_partition_ids=p_ids
    ).total_anticollapse_loss + sigreg_anticollapse_loss_fp64(za, fm8_partition_ids=p_ids)
    lb = vicreg_anticollapse_loss_fp64(
        zb, fm8_partition_ids=p_ids
    ).total_anticollapse_loss + sigreg_anticollapse_loss_fp64(zb, fm8_partition_ids=p_ids)
    la.backward()
    lb.backward()
    assert za.grad is not None and zb.grad is not None
    assert_zero_drift_disabled(za.grad[:4], zb.grad[:4], label="vicreg_sigreg_fm8_us_grad")

    # New P1-B2-2: Short implied_var rejected up front (never emits FRESH NaN)!
    with pytest.raises(ValueError, match="implied_var"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_us,
            panel_returns=ret_us,
            context_indices=[30],
            context_window=20,
            horizon_slots=[6],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
            implied_var=np.ones((10, 4), dtype=np.float64),  # too short!
        )


def test_pass2a_p1_b2_5_6_and_new_p1_b2_3_5_conformal_ids_sessions_phases_order_and_memory() -> (
    None
):
    """P1-B2-5/6 & New P1-B2-3/5: Strict IDs, emission-bound sessions, phase stability, O(1) RAM."""
    # P1-B2-5: decision_id=1.9/True and forecast_id=1.9/True raise TypeError leaving ID 1 usable!
    ks = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=100.0))
    t0 = TS_2015_MID
    t1 = t0 + NS_PER_DAY
    fid = ks.register_wwz26_forecast(
        bet_start_ts_ns=t0, bet_matured_ts_ns=t1, var_loss=0.0, es_loss=1.0
    )
    assert fid == 1
    with pytest.raises(TypeError, match="non-boolean integer ID"):
        ks.deliver_wwz26_outcome(
            forecast_id=1.9,
            realized_loss=0.0,
            current_ts_ns=t1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="non-boolean integer ID"):
        ks.deliver_wwz26_outcome(
            forecast_id=True,
            realized_loss=0.0,
            current_ts_ns=t1,  # type: ignore[arg-type]
        )
    # Genuine forecast_id=1 MUST remain usable!
    ks.deliver_wwz26_outcome(forecast_id=1, realized_loss=0.0, current_ts_ns=t1)

    did, _, _, _ = ks.decide_conformal(0.9, decision_ts_ns=t1)
    assert did == 1
    with pytest.raises(TypeError, match="non-boolean integer ID"):
        ks.deliver_conformal_outcome(
            decision_id=1.9,  # type: ignore[arg-type]
            matured_ts_ns=t1 + NS_PER_DAY,
            loss=0.0,
            current_ts_ns=t1 + NS_PER_DAY,
        )
    with pytest.raises(TypeError, match="non-boolean integer ID"):
        ks.deliver_conformal_outcome(
            decision_id=True,  # type: ignore[arg-type]
            matured_ts_ns=t1 + NS_PER_DAY,
            loss=0.0,
            current_ts_ns=t1 + NS_PER_DAY,
        )
    # Genuine decision_id=1 MUST remain usable!
    ks.deliver_conformal_outcome(
        decision_id=1, matured_ts_ns=t1 + NS_PER_DAY, loss=0.0, current_ts_ns=t1 + NS_PER_DAY
    )

    # P1-B2-6 (Part A): 347 decisions at ONE instant CANNOT forge 347 sessions!
    ks_f = RegimeShiftKillSwitch()
    ids_same: list[int] = []
    for _ in range(347):
        d_i, _, _, _ = ks_f.decide_conformal(0.9, decision_ts_ns=t0)
        ids_same.append(d_i)
    # Attempting to override session_id at delivery MUST fail closed!
    with pytest.raises(ValueError, match="CONFORMAL_SESSION_ID_MISMATCH"):
        ks_f.deliver_conformal_outcome(
            decision_id=ids_same[0],
            matured_ts_ns=t1,
            loss=0.0,
            current_ts_ns=t1,
            session_id=999_999,
        )
    # Delivering all 347 honestly stays strictly 1 session -> conformal_ready=False, UCB=None!
    for d_i in ids_same:
        ks_f.deliver_conformal_outcome(
            decision_id=d_i, matured_ts_ns=t1, loss=0.0, current_ts_ns=t1
        )
    d_one = ks_f.step(decision_ts_ns=t1)
    assert d_one.conformal_ready is False
    assert d_one.conformal_risk_ucb is None
    assert d_one.conformal_n_blocks <= 1

    # P1-B2-6 (Part B): Alternating losses 0, 1, 0, 1, ... at sessions 480..483 MUST stay UCB==1.0!
    ks_alt = RegimeShiftKillSwitch(KillSwitchConfig(conformal_max_block_rows=1))
    ucbs_480_483: list[float] = []
    for s in range(484):
        d_s = ks_alt.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=float(s % 2),
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
        if 480 <= s <= 483:
            assert d_s.conformal_risk_ucb is not None
            ucbs_480_483.append(d_s.conformal_risk_ucb)
    assert len(ucbs_480_483) == 4
    assert all(math.isclose(u, 1.0, abs_tol=1e-12) for u in ucbs_480_483)

    # New P1-B2-3: Delivered feedback at t drains BEFORE step(t, conformal_score=0.52) selects!
    ks_ord = RegimeShiftKillSwitch(
        KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=0.05, conformal_seed=123)
    )
    d_init, sel_init, pi_init, th_init = ks_ord.decide_conformal(0.9, decision_ts_ns=t0)
    assert sel_init is True and pi_init == 1.0 and th_init == 0.5
    ks_ord.deliver_conformal_outcome(
        decision_id=d_init, matured_ts_ns=t1, loss=1.0, current_ts_ns=t1
    )
    # Threshold moves 0.5 + 0.05*(1 - 0.05) = 0.5475 BEFORE evaluating score=0.52!
    d_step = ks_ord.step(decision_ts_ns=t1, conformal_score=0.52)
    assert d_step.conformal_decision_threshold is not None
    assert math.isclose(d_step.conformal_decision_threshold, 0.5475, abs_tol=1e-12)
    assert math.isclose(d_step.conformal_online_threshold, 0.5475, abs_tol=1e-12)
    # Because 0.52 < 0.5475, propensity MUST be exploration_prob (0.05), NOT deterministic 1.0!
    assert d_step.conformal_decision_propensity is not None
    assert math.isclose(d_step.conformal_decision_propensity, 0.05, abs_tol=1e-12)

    # New P1-B2-5: 2,000 resolved identified decisions retire completely + bounded threshold_history
    ks_mem = RegimeShiftKillSwitch()
    prev_dec_id: int | None = None
    for i in range(2_001):
        ti = t0 + i * NS_PER_DAY
        if prev_dec_id is not None:
            ks_mem.step(
                decision_ts_ns=ti,
                conformal_decision_id=prev_dec_id,
                conformal_loss=0.0,
                conformal_matured_ts_ns=ti,
            )
        if i < 2_000:
            d_out = ks_mem.step(decision_ts_ns=ti, conformal_score=0.9)
            assert d_out.conformal_decision_id is not None
            prev_dec_id = d_out.conformal_decision_id
    assert len(ks_mem._conf_open_decisions) == 0
    assert len(ks_mem._conf_inflight_ids) == 0
    assert len(ks_mem._ca_ocrc._recorded_decisions) == 0
    assert (
        len(ks_mem._ca_ocrc.threshold_history) <= ks_mem.config.conformal_threshold_history_maxlen
    )
    # Replay of retired ID 1 MUST STILL be rejected!
    with pytest.raises(ValueError, match="Unknown or already-recorded"):
        ks_mem.deliver_conformal_outcome(
            decision_id=1,
            matured_ts_ns=t0 + 2_002 * NS_PER_DAY,
            loss=0.0,
            current_ts_ns=t0 + 2_002 * NS_PER_DAY,
        )


def test_pass2a_p1_b2_7_8_and_new_p1_b2_4_moe_partitions_insertion_and_checkpoint_roundtrip() -> (
    None
):
    """P1-B2-7/8 & New P1-B2-4: Reject omitted/0 partition, exact 0.45 grad, state_dict parity."""
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=8,
            expert_ffn_dim=8,
            top_k=1,
            lambda_load_balance=1.0,
            load_balance_mode="isolated_prior",
        )
    ).double()

    # P1-B2-7: Omitting fm8_partition_id raises TypeError; passing illegal 0 raises ValueError!
    with pytest.raises(TypeError):
        moe.update_historical_load_bias(
            [0.7, 0.1, 0.1, 0.1], completed_session_id=1, as_of_ts_ns=TS_2015_MID
        )  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        moe.update_historical_load_bias(
            [0.7, 0.1, 0.1, 0.1],
            completed_session_id=1,
            as_of_ts_ns=TS_2015_MID,
            fm8_partition_id=0,
        )
    with pytest.raises(TypeError):
        moe.lookup_causal_load_snapshot(decision_ts_ns=TS_2015_MID)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        moe.lookup_causal_load_snapshot(decision_ts_ns=TS_2015_MID, fm8_partition_id=0)

    # P1-B2-8: Exact Astra witness: uniform logits, prior [0.7, 0.1, 0.1, 0.1] -> dL_lb/dz_0 == 0.45
    # regardless of inserting, activating, or masking foreign CN tokens!
    with torch.no_grad():
        moe.router_hidden_proj.weight.zero_()
        moe.router_hidden_proj.bias.zero_()
    moe.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    ts_q = TS_2015_MID + NS_PER_DAY

    # 1 active US token alone
    p_solo = torch.zeros((1, 4), dtype=torch.float64, requires_grad=True)
    h_solo = torch.zeros((1, 8), dtype=torch.float64)
    r_solo = moe(
        h_solo,
        regime_prior_logits=p_solo,
        decision_ts_ns=ts_q,
        fm8_partition_id=US_STOCK_PID,
        return_details=True,
    )
    r_solo.load_balance_loss.backward()
    assert p_solo.grad is not None
    assert math.isclose(float(p_solo.grad[0, 0].item()), 0.45, abs_tol=1e-12)

    # Insert 2 active CN tokens -> US first-logit derivative MUST remain EXACT 0.45!
    p_ins = torch.zeros((3, 4), dtype=torch.float64, requires_grad=True)
    h_ins = torch.zeros((3, 8), dtype=torch.float64)
    parts_ins = torch.tensor([US_STOCK_PID, CN_STOCK_PID, CN_STOCK_PID], dtype=torch.int64)
    r_ins = moe(
        h_ins,
        regime_prior_logits=p_ins,
        decision_ts_ns=ts_q,
        fm8_partition_id=parts_ins,
        return_details=True,
    )
    r_ins.load_balance_loss.backward()
    assert p_ins.grad is not None
    assert_zero_drift_disabled(p_ins.grad[0], p_solo.grad[0], label="moe_p1_b2_8_insert_cn")
    assert math.isclose(float(p_ins.grad[0, 0].item()), 0.45, abs_tol=1e-12)

    # Masking CN token out -> US first-logit derivative STILL EXACT 0.45!
    p_msk = torch.zeros((3, 4), dtype=torch.float64, requires_grad=True)
    vm_msk = torch.tensor([True, True, False], dtype=torch.bool)
    r_msk = moe(
        h_ins,
        regime_prior_logits=p_msk,
        valid_mask=vm_msk,
        decision_ts_ns=ts_q,
        fm8_partition_id=parts_ins,
        return_details=True,
    )
    r_msk.load_balance_loss.backward()
    assert p_msk.grad is not None
    assert_zero_drift_disabled(p_msk.grad[0], p_solo.grad[0], label="moe_p1_b2_8_mask_cn")

    # New P1-B2-4: state_dict() -> fresh load_state_dict() preserves lookup, routing & replay!
    moe.update_historical_load_bias(
        [0.1, 0.1, 0.7, 0.1],
        completed_session_id=2,
        as_of_ts_ns=TS_2015_MID + 2 * NS_PER_DAY,
        fm8_partition_id=CN_STOCK_PID,
        update_rate=0.2,
    )
    sd = moe.state_dict()
    moe_restored = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=8,
            expert_ffn_dim=8,
            top_k=1,
            lambda_load_balance=1.0,
            load_balance_mode="isolated_prior",
        )
    ).double()
    moe_restored.load_state_dict(sd)

    for pid in (US_STOCK_PID, CN_STOCK_PID):
        b_live, l_live = moe.lookup_causal_load_snapshot(
            decision_ts_ns=TS_2015_MID + 5 * NS_PER_DAY, fm8_partition_id=pid
        )
        b_res, l_res = moe_restored.lookup_causal_load_snapshot(
            decision_ts_ns=TS_2015_MID + 5 * NS_PER_DAY, fm8_partition_id=pid
        )
        assert np.array_equal(b_live, b_res) and np.array_equal(l_live, l_res)

    h_rt = torch.randn((2, 8), dtype=torch.float64)
    p_rt = torch.tensor([US_STOCK_PID, CN_STOCK_PID], dtype=torch.int64)
    o_live = moe(
        h_rt,
        decision_ts_ns=TS_2015_MID + 5 * NS_PER_DAY,
        fm8_partition_id=p_rt,
        return_details=True,
    )
    o_res = moe_restored(
        h_rt,
        decision_ts_ns=TS_2015_MID + 5 * NS_PER_DAY,
        fm8_partition_id=p_rt,
        return_details=True,
    )
    assert_zero_drift_disabled(o_res.output, o_live.output, label="moe_ckpt_routing_parity")
    assert_zero_drift_disabled(o_res.router_probs, o_live.router_probs, label="moe_ckpt_probs")
    # Idempotent replay on restored router succeeds; conflicting replay raises!
    b_idem = moe_restored.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    assert bool(torch.isfinite(b_idem).all().item())
    with pytest.raises(ValueError, match="CONFLICTING_SESSION_LOAD_BIAS_UPDATE"):
        moe_restored.update_historical_load_bias(
            [0.25, 0.25, 0.25, 0.25],
            completed_session_id=1,
            as_of_ts_ns=TS_2015_MID,
            fm8_partition_id=US_STOCK_PID,
        )


def test_pass2a_new_p1_b2_6_7_8_and_p2_b2_3_and_new_p2_1_2() -> None:
    """New P1-B2-6/7/8, P2-B2-3, New P2-B2-1/2: 1e200/1e300 turb, cfg NaN, FP32 cap, 1e308 skew."""
    # New P1-B2-6: 30 alternating +-1e200 warmup + 1e300 query -> exact D ~ 9.6667e199 & ABSTAIN!
    ks_t = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-6)
    )
    for t in range(30):
        val = 1e200 if (t % 2 == 0) else -1e200
        ks_t.step(
            decision_ts_ns=TS_2015_MID + t * NS_PER_DAY,
            obs_vector=np.array([val], dtype=np.float64),
        )
    d_huge = ks_t.step(
        decision_ts_ns=TS_2015_MID + 30 * NS_PER_DAY,
        obs_vector=np.array([1e300], dtype=np.float64),
    )
    expected_d = (29.0 / 30.0) * 1e200  # 9.666666666666667e199
    assert d_huge.turbulence_d is not None
    assert math.isclose(d_huge.turbulence_d, expected_d, rel_tol=1e-12)
    assert d_huge.flash_crash_triggered is True
    assert d_huge.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_huge.gross_exposure_cap == 0.0 and d_huge.ttt_lr_scale == 0.0

    # New P1-B2-7: Non-finite safety coefficients & zero turb_z_eps MUST fail closed!
    with pytest.raises(ValueError, match="exposure_brake_power"):
        KillSwitchConfig(exposure_brake_power=float("nan"))
    with pytest.raises(ValueError, match="ttt_brake_power"):
        KillSwitchConfig(ttt_brake_power=float("inf"))
    with pytest.raises(ValueError, match="turb_z_eps"):
        KillSwitchConfig(turb_z_eps=0.0)

    # New P1-B2-8: Bool/int weights rejected; FP32 [1, 1, 1] enforces literal gross_fp64 <= 1.0!
    d_cap1 = RegimeShiftKillSwitch().step(decision_ts_ns=TS_2015_MID)
    assert d_cap1.gross_exposure_cap == 1.0
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        apply_exposure_cap(torch.tensor([True, True]), d_cap1)
    with pytest.raises(TypeError, match="float32/float64"):
        apply_exposure_cap(np.array([1, 1], dtype=np.int64), d_cap1)
    w_fp32 = torch.ones(3, dtype=torch.float32)
    out_fp32 = apply_exposure_cap(w_fp32, d_cap1)
    assert isinstance(out_fp32, torch.Tensor) and out_fp32.dtype == torch.float32
    assert float(out_fp32.to(dtype=torch.float64).abs().sum().item()) <= 1.0

    # P2-B2-3: Joint overflowing SIGReg & MoE router settings rejected fail-closed!
    with pytest.raises(ValueError, match="sigreg"):
        MarketPhysicsJEPAConfig(sigreg_t_max=1e308, sigreg_sigma=1e308)
    with pytest.raises(ValueError, match="sigma|t_max"):
        sigreg_anticollapse_loss_fp64(
            torch.randn(4, 4, dtype=torch.float64), t_max=1e308, sigma=1e308
        )
    with pytest.raises(ValueError, match="router_softcap"):
        OrthogonalRegimeMoEConfig(router_softcap=1e308, router_temperature=1e-6)

    # New P2-B2-1: Constant 19Q curve at 1e308 produces exact finite skew == 0.0 (no Inf - Inf)!
    q_huge = torch.full((2, 19), 1e308, dtype=torch.float64)
    s_huge = summarize_tail_shape_from_19q_fp64(q_huge, torch.full((2,), 0.05, dtype=torch.float64))
    assert bool(torch.isfinite(s_huge).all().item())
    assert float(s_huge[:, 0].abs().max().item()) == 0.0

    # New P2-B2-2: Explicit bet_start_ts_ns = INT64_MIN rejected fail-closed!
    ks_min = RegimeShiftKillSwitch()
    with pytest.raises(ValueError, match="INT64_MIN"):
        ks_min.step(
            decision_ts_ns=INT64_MIN + 1,
            realized_loss=0.0,
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=INT64_MIN,
            bet_matured_ts_ns=INT64_MIN + 2,
        )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    scale_exp=st.integers(min_value=0, max_value=240),
    shock_gap=st.integers(min_value=10, max_value=60),
)
def test_property_pass2a_new_p1_b2_6_turbulence_scale_invariance(
    scale_exp: int,
    shock_gap: int,
) -> None:
    """Bug-to-Property for New P1-B2-6: 1-D alternating +-10^k warmup + 10^(k+gap) query."""
    base = 10.0**scale_exp
    query = 10.0 ** (scale_exp + shock_gap)
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-6)
    )
    for t in range(30):
        v = base if (t % 2 == 0) else -base
        ks.step(
            decision_ts_ns=TS_2015_MID + t * NS_PER_DAY,
            obs_vector=np.array([v], dtype=np.float64),
        )
    d = ks.step(
        decision_ts_ns=TS_2015_MID + 30 * NS_PER_DAY,
        obs_vector=np.array([query], dtype=np.float64),
    )
    expected_d = (29.0 / 30.0) * (10.0 ** (2 * shock_gap))
    assert d.turbulence_d is not None
    assert math.isclose(d.turbulence_d, expected_d, rel_tol=1e-5)
    assert d.flash_crash_triggered is True
    assert d.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d.gross_exposure_cap == 0.0 and d.ttt_lr_scale == 0.0


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    w_vals=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=12,
    ),
    z_stress=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    use_fp32=st.booleans(),
)
def test_property_pass2a_new_p1_b2_8_exact_returned_dtype_gross_cap(
    w_vals: list[float],
    z_stress: float,
    use_fp32: bool,
) -> None:
    """Property for New P1-B2-8: returned representation literally obeys gross_fp64 <= cap."""
    d = RegimeShiftKillSwitch().step(decision_ts_ns=TS_2015_MID, turbulence_zscore=z_stress)
    dtype = torch.float32 if use_fp32 else torch.float64
    w_t = torch.tensor(w_vals, dtype=dtype)
    out_t = apply_exposure_cap(w_t, d)
    assert isinstance(out_t, torch.Tensor) and out_t.dtype == dtype
    gross_fp64 = float(out_t.to(dtype=torch.float64).abs().sum().item())
    assert gross_fp64 <= d.gross_exposure_cap

    np_dtype = np.float32 if use_fp32 else np.float64
    w_np = np.asarray(w_vals, dtype=np_dtype)
    out_np = apply_exposure_cap(w_np, d)
    assert isinstance(out_np, np.ndarray) and out_np.dtype == np_dtype
    gross_np = float(np.sum(np.abs(out_np.astype(np.float64))))
    assert gross_np <= d.gross_exposure_cap


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    n_cn=st.integers(min_value=0, max_value=5),
    cn_scale=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    lb_mode=st.sampled_from(["isolated_prior", "partition_pooled"]),
)
def test_property_pass2a_p1_b2_8_moe_foreign_insertion_masking_zero_grad_drift(
    n_cn: int,
    cn_scale: float,
    lb_mode: str,
) -> None:
    """Property for P1-B2-8: inserting/scaling foreign CN tokens => 0.000e+00 US grad drift."""
    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(
            hidden_dim=8,
            expert_ffn_dim=8,
            top_k=2,
            lambda_load_balance=1.0,
            load_balance_mode=lb_mode,  # type: ignore[arg-type]
        )
    ).double()
    moe.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    ts_q = TS_2015_MID + NS_PER_DAY
    gen = torch.Generator().manual_seed(404)
    h_us = torch.randn((2, 8), generator=gen, dtype=torch.float64)

    h0 = h_us.clone().requires_grad_(True)
    r0 = moe(h0, decision_ts_ns=ts_q, fm8_partition_id=US_STOCK_PID, return_details=True)
    (r0.output.sum() + r0.total_aux_loss).backward()
    assert h0.grad is not None
    g_us_ref = h0.grad.detach().clone()

    h_cn = torch.randn((n_cn, 8), generator=gen, dtype=torch.float64) * cn_scale
    h_mix = torch.cat([h_us, h_cn], dim=0).detach().clone().requires_grad_(True)
    parts = torch.tensor([US_STOCK_PID] * 2 + [CN_STOCK_PID] * n_cn, dtype=torch.int64)
    r_mix = moe(h_mix, decision_ts_ns=ts_q, fm8_partition_id=parts, return_details=True)
    (r_mix.output.sum() + r_mix.total_aux_loss).backward()
    assert h_mix.grad is not None
    assert_zero_drift_disabled(h_mix.grad[:2], g_us_ref, label="prop_moe_foreign_insert_grad")


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    emit_day=st.integers(min_value=1, max_value=10),
    mat_delay=st.integers(min_value=1, max_value=5),
    deliv_delay=st.integers(min_value=1, max_value=10),
)
def test_property_pass2a_new_p0_b2_1_unified_delivery_clock_causality(
    emit_day: int,
    mat_delay: int,
    deliv_delay: int,
) -> None:
    """Property for New P0-B2-1: delivery at t_deliv > t_mat rejects backdated step(t_mat)."""
    t_emit = TS_2015_MID + emit_day * NS_PER_DAY
    t_mat = t_emit + mat_delay * NS_PER_DAY
    t_deliv = t_mat + deliv_delay * NS_PER_DAY

    ks = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=100.0))
    fid = ks.register_wwz26_forecast(
        bet_start_ts_ns=t_emit, bet_matured_ts_ns=t_mat, var_loss=0.0, es_loss=1.0
    )
    ks.deliver_wwz26_outcome(forecast_id=fid, realized_loss=100.0, current_ts_ns=t_deliv)
    with pytest.raises(ValueError, match="NON_MONOTONIC_EVENT_CLOCK"):
        ks.step(decision_ts_ns=t_mat)
    d_ok = ks.step(decision_ts_ns=t_deliv)
    assert d_ok.edet_alarm_active is True


# ===========================================================================
# GROUP G: Exhaustive Codex Astra Max Pass 3A Closure Regressions &
#          Deterministic Hypothesis Bug-to-Property Suite (7 P0 + 13 P1 + 5 P2)
# ===========================================================================


def test_pass3a_p0_b2_1_intraday_weekend_seal_xshg_2023_breaks_and_no_loophole() -> None:
    """P0-B2-1: Sat 2023-12-30 12:00Z H_1MIN seals to Tue 2024-01-02 14:31Z; XSHG 2023 & breaks."""
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)

    def _utc_ns(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
        return int((dt.datetime(y, m, d, hh, mm, tzinfo=dt.UTC) - epoch).total_seconds()) * 10**9

    # 1. Exact Astra witness: Sat 2023-12-30 12:00Z XNYS H_1MIN -> Tue 2024-01-02 14:31Z >= SEAL!
    ts_sat_2023_12_30 = _utc_ns(2023, 12, 30, 12, 0)
    ts_tue_2024_01_02_1431 = _utc_ns(2024, 1, 2, 14, 31)
    end_sat = derive_market_calendar_target_end_ts_ns(
        torch.tensor([[ts_sat_2023_12_30]], dtype=torch.int64),
        horizon_slots=[0],  # H_1MIN
        market_id=MarketId.US_EQ,
    )
    assert int(end_sat[0, 0].item()) == ts_tue_2024_01_02_1431
    assert int(end_sat[0, 0].item()) >= SEAL_CUTOFF_TS_NS

    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            torch.tensor([ts_sat_2023_12_30 - 60_000_000_000], dtype=torch.int64),
            torch.tensor([[ts_sat_2023_12_30]], dtype=torch.int64),
            market_id=MarketId.US_EQ,
            horizon_slots=[0],
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # 2. Exact Astra witness: 2023 XSHG calendar query MUST load cleanly within 2026-12-31 bound!
    # CN 2023-06-15 03:29Z (11:29 CST, 1 min before CN lunch 11:30-13:00 CST) + 2 active mins
    # -> 05:01Z (13:01 CST, honoring the 90-minute CN lunch break!).
    ts_cn_pre_lunch = _utc_ns(2023, 6, 15, 3, 29)
    ts_cn_post_lunch_5m = _utc_ns(2023, 6, 15, 5, 4)  # 1m pre-lunch + 4m post-lunch = 5m
    end_cn_5m = derive_market_calendar_target_end_ts_ns(
        torch.tensor([[ts_cn_pre_lunch]], dtype=torch.int64),
        horizon_slots=[1],  # H_5MIN
        market_id=MarketId.CN_A,
    )
    assert int(end_cn_5m[0, 0].item()) == ts_cn_post_lunch_5m

    # CN Fri 2023-12-29 07:00Z (15:00 CST close) H_1D rolls to Tue 2024-01-02 >= SEAL -> blocked!
    ts_cn_2023_end = _utc_ns(2023, 12, 29, 7, 0)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            torch.tensor([ts_cn_2023_end - NS_PER_DAY], dtype=torch.int64),
            torch.tensor([[ts_cn_2023_end]], dtype=torch.int64),
            market_id=MarketId.CN_A,
            horizon_slots=[6],
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # 3. NYSE Black Friday early close 2023-11-24 17:59Z (12:59 EST, closes 13:00 EST) + 5 active
    # mins -> rolls to Monday 2023-11-27 14:34Z (09:34 EST)!
    ts_bf_1259 = _utc_ns(2023, 11, 24, 17, 59)
    ts_mon_0934 = _utc_ns(2023, 11, 27, 14, 34)
    end_bf = derive_market_calendar_target_end_ts_ns(
        torch.tensor([[ts_bf_1259]], dtype=torch.int64),
        horizon_slots=[1],  # H_5MIN
        market_id=MarketId.US_EQ,
    )
    assert int(end_bf[0, 0].item()) == ts_mon_0934

    # 4. Standalone validate_temporal_separation no longer accepts require_target_end=False loophole
    with pytest.raises(TypeError):
        validate_temporal_separation(  # type: ignore[call-arg]
            TS_2015_MID, TS_2015_MID + NS_PER_DAY, require_target_end=False
        )


def test_pass3a_p1_b2_9_new_p0_b2_1_2_quarantine_retry_and_companions() -> None:
    """P1-B2-9 [P0], New P0-B2-1 & New P0-B2-2: Atomic drain, no wedge, retryable IDs, companion."""
    t10 = TS_2015_MID + 10 * NS_PER_DAY
    t11 = TS_2015_MID + 11 * NS_PER_DAY
    t20 = TS_2015_MID + 20 * NS_PER_DAY
    t21 = TS_2015_MID + 21 * NS_PER_DAY

    # 1. Exact Astra P1-B2-9 [P0] + New P0-B2-1 witness under "abstain":
    # Queue valid WWZ [10,20] (gamma=1, VaR=0, ES=1, L=100 => R=2000) AND conformal loss=1.5!
    # Call step(20, router_entropy_norm=NaN): MUST commit R=2000, quarantine 1.5 without raising,
    # advance clocks to 20 (blocking step(11)!), and keep R=2000 alarm on step(21) (NOT wedged!).
    ks_abs = RegimeShiftKillSwitch(
        KillSwitchConfig(
            sr_gammas=(1.0,),
            wwz26_p_tail=0.05,
            sr_a_min=100.0,
            nonfinite_policy="abstain",
        )
    )
    d10 = ks_abs.step(
        decision_ts_ns=t10,
        realized_loss=100.0,
        var_loss=0.0,
        es_loss=1.0,
        bet_start_ts_ns=t10,
        bet_matured_ts_ns=t20,
        conformal_loss=1.5,  # delayed out-of-range loss!
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    assert d10.n_pending_immature == 2 and d10.regime_alert_level == RegimeAlertLevel.NORMAL

    d20 = ks_abs.step(decision_ts_ns=t20, router_entropy_norm=float("nan"))
    assert d20.nonfinite_failsafe_triggered is True
    assert d20.gross_exposure_cap == 0.0 and d20.ttt_lr_scale == 0.0
    assert math.isclose(d20.edet_sr_max_ratio, 20.0, rel_tol=1e-12)
    assert d20.n_pending_immature == 0
    # Clocks MUST have advanced to t20 -> backdating to t11 fails closed!
    with pytest.raises(ValueError, match="NON_MONOTONIC_STREAM_TIMESTAMP"):
        ks_abs.step(decision_ts_ns=t11)
    # Subsequent tick t21 succeeds (NEVER wedged!) and retains R=2000 alarm!
    d21 = ks_abs.step(decision_ts_ns=t21)
    assert d21.edet_alarm_active is True
    assert math.isclose(d21.edet_sr_max_ratio, 20.0, rel_tol=1e-12)
    assert d21.gross_exposure_cap == 0.0 and d21.ttt_lr_scale == 0.0

    # 2. Exact Astra P1-B2-9 [P0] + New P0-B2-1 witness under "raise":
    # Delayed invalid identified conformal outcome (1.5) + valid WWZ [10,20] (R=2000):
    # - step(20) raises ValueError AND rolls back R=0 & clocks=10 -> step(11) leaks ZERO alarm!
    # - Bad item is evicted & dec_id released from inflight -> caller corrects dec_id & retries!
    ks_r = RegimeShiftKillSwitch(
        KillSwitchConfig(
            sr_gammas=(1.0,),
            wwz26_p_tail=0.05,
            sr_a_min=100.0,
            nonfinite_policy="raise",
        )
    )
    dec_id, _, _, _ = ks_r.decide_conformal(0.9, decision_ts_ns=t10)
    ks_r.step(
        decision_ts_ns=t10,
        realized_loss=100.0,
        var_loss=0.0,
        es_loss=1.0,
        bet_start_ts_ns=t10,
        bet_matured_ts_ns=t20,
        conformal_decision_id=dec_id,
        conformal_loss=1.5,  # invalid > 1.0 maturing at t20!
        conformal_matured_ts_ns=t20,
    )
    with pytest.raises(ValueError, match="conformal_loss"):
        ks_r.step(decision_ts_ns=t20)
    # Zero future-alarm leak into earlier decision t11!
    d11 = ks_r.step(decision_ts_ns=t11)
    assert d11.edet_alarm_active is False and d11.edet_sr_max_ratio == 0.0
    assert d11.gross_exposure_cap == 1.0
    # Corrected retry for dec_id succeeds & commits BOTH valid WWZ R=2000 and dec_id ONCE!
    ks_r.deliver_conformal_outcome(
        decision_id=dec_id, matured_ts_ns=t20, loss=0.0, current_ts_ns=t20
    )
    d20_ok = ks_r.step(decision_ts_ns=t20)
    assert d20_ok.edet_alarm_active is True
    assert math.isclose(d20_ok.edet_sr_max_ratio, 20.0, rel_tol=1e-12)
    assert d20_ok.conformal_online_threshold < 0.5  # loss=0.0 lowered threshold cleanly!
    # Next tick t21 does NOT double-commit WWZ!
    d21_ok = ks_r.step(decision_ts_ns=t21)
    assert math.isclose(d21_ok.edet_sr_max_ratio, 20.0, rel_tol=1e-12)

    # 3. Exact Astra New P0-B2-2 witness: admissible direct UCB breach & valid inline WWZ survive
    # a companion NaN channel under "abstain"!
    ks_c = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    d_bad = ks_c.step(decision_ts_ns=t10, conformal_risk_ucb=0.20, turbulence_zscore=float("nan"))
    assert d_bad.nonfinite_failsafe_triggered is True and d_bad.gross_exposure_cap == 0.0
    d_next = ks_c.step(decision_ts_ns=t11)
    assert d_next.conformal_risk_ucb == 0.20
    assert d_next.conformal_violation is True
    assert d_next.gross_exposure_cap == 0.0
    assert d_next.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # Valid prospective WWZ outcome maturing on a faulty companion tick also persists!
    ks_w = RegimeShiftKillSwitch(
        KillSwitchConfig(
            sr_gammas=(1.0,),
            wwz26_p_tail=0.05,
            sr_a_min=100.0,
            nonfinite_policy="abstain",
        )
    )
    fid_w = ks_w.register_wwz26_forecast(
        bet_start_ts_ns=t10 - NS_PER_DAY,
        bet_matured_ts_ns=t10,
        var_loss=0.0,
        es_loss=1.0,
    )
    ks_w.deliver_wwz26_outcome(forecast_id=fid_w, realized_loss=100.0, current_ts_ns=t10)
    ks_w.step(
        decision_ts_ns=t10,
        turbulence_zscore=float("nan"),
    )
    d_w_next = ks_w.step(decision_ts_ns=t11)
    assert d_w_next.edet_alarm_active is True
    assert math.isclose(d_w_next.edet_sr_max_ratio, 20.0, rel_tol=1e-12)
    assert d_w_next.gross_exposure_cap == 0.0

    # decide_conformal draining fresh ready streaming evidence clears stale latched direct UCB!
    ks_dc = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_effective_horizon_sessions=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_alpha=0.05,
            conformal_delta=0.05,
        )
    )
    # Build 369 clean sessions (184 blocks >= 174)
    for s in range(369):
        ks_dc.step(
            decision_ts_ns=TS_2015_MID + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    t_370 = TS_2015_MID + 370 * NS_PER_DAY
    t_371 = TS_2015_MID + 371 * NS_PER_DAY
    # Latch a direct UCB breach at day 370 AND issue decision for day 370
    d_latch = ks_dc.step(decision_ts_ns=t_370, conformal_risk_ucb=0.20, conformal_score=0.9)
    assert d_latch.gross_exposure_cap == 0.0 and d_latch.conformal_decision_id is not None
    # Deliver clean outcome at day 371 -> decide_conformal drains it and clears stale 0.20 latch!
    ks_dc.deliver_conformal_outcome(
        decision_id=d_latch.conformal_decision_id,
        matured_ts_ns=t_371,
        loss=0.0,
        current_ts_ns=t_371,
    )
    ks_dc.decide_conformal(0.9, decision_ts_ns=t_371)
    # Inspect immediately at t_371 (before day 371's newly minted decision matures at t_372!)
    d_post_dc = ks_dc.step(decision_ts_ns=t_371)
    assert d_post_dc.conformal_risk_ucb is not None and d_post_dc.conformal_risk_ucb <= 0.05
    assert d_post_dc.gross_exposure_cap == 1.0


def test_pass3a_p0_b2_add1_add2_add3_wwz_reverse_delivery_backdate_and_foreign_enum() -> None:
    """P0-B2-Add1/2/3: Reverse WWZ delivery R~2001, backdate rejection & foreign StrEnum reject."""
    t10 = TS_2015_MID + 10 * NS_PER_DAY
    t20 = TS_2015_MID + 20 * NS_PER_DAY
    t30 = TS_2015_MID + 30 * NS_PER_DAY
    t100 = TS_2015_MID + 100 * NS_PER_DAY

    # 1. Exact Astra P0-B2-Add1 witness: register [10,20] & [20,30]; deliver [20,30] at 30 with
    # e=1; deliver [10,20] at 100 with e=2000 -> chronological SR R = (1 + 2000)*1 = 2001 -> ALARM!
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05, sr_a_min=200.0)
    )
    fid1 = ks.register_wwz26_forecast(
        bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=0.0, es_loss=1.0
    )
    fid2 = ks.register_wwz26_forecast(
        bet_start_ts_ns=t20, bet_matured_ts_ns=t30, var_loss=0.0, es_loss=1.0
    )
    ks.deliver_wwz26_outcome(forecast_id=fid2, realized_loss=0.05, current_ts_ns=t30)  # e == 1.0
    d30 = ks.step(decision_ts_ns=t30)
    assert d30.edet_alarm_active is False
    assert math.isclose(d30.edet_sr_max_ratio, 1.0 / 200.0, rel_tol=1e-12)

    ks.deliver_wwz26_outcome(forecast_id=fid1, realized_loss=100.0, current_ts_ns=t100)  # e == 2000
    d100 = ks.step(decision_ts_ns=t100)
    assert d100.edet_alarm_active is True
    assert math.isclose(d100.edet_sr_max_ratio, 2001.0 / 200.0, rel_tol=1e-12)
    assert d100.gross_exposure_cap == 0.0 and d100.ttt_lr_scale == 0.0
    # After both settle with no open forecasts, interval buffer compacts to O(1)!
    assert len(ks._edet_applied_intervals) == 0

    # 2. Exact Astra P0-B2-Add2 witness: backdated forecast registration after event at 100 fails!
    with pytest.raises(ValueError, match="BACKDATED_WWZ26_FORECAST"):
        ks.register_wwz26_forecast(
            bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=1e6, es_loss=1e6
        )
    with pytest.raises(ValueError, match="BACKDATED_WWZ26_FORECAST"):
        ks.register_wwz26_forecast(
            bet_start_ts_ns=t10,
            bet_matured_ts_ns=t20,
            var_loss=1e6,
            es_loss=1e6,
            register_ts_ns=t100,
        )
    with pytest.raises(ValueError, match="UNCOMMITTED_WWZ26_FORECAST"):
        ks.step(
            decision_ts_ns=t100,
            realized_loss=0.0,
            var_loss=1e6,
            es_loss=1e6,
            bet_start_ts_ns=t10,
            bet_matured_ts_ns=t20,
        )

    # 3. Exact Astra P0-B2-Add3 witness: foreign StrEnum masquerading as MODE_B_LIVE_T0 rejected!
    foreign_mode_cls = StrEnum("Other", {"RESEARCH": "MODE_B_LIVE_T0"})
    spoof = foreign_mode_cls.RESEARCH
    with pytest.raises(TypeError, match="FOREIGN_DATA_MODE_REJECTED"):
        validate_temporal_separation(
            TS_2024_POST,
            TS_2024_POST + NS_PER_DAY,
            target_end_ts_ns=TS_2024_POST + 2 * NS_PER_DAY,
            data_mode=spoof,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="FOREIGN_DATA_MODE_REJECTED"):
        KillSwitchConfig(data_mode=spoof)  # type: ignore[arg-type]


def test_pass3a_p1_b2_1_new_p1_b2_1_2_add1_add2_jepa_calendar_fm8_fp32_and_mixed_horizons() -> None:
    """P1-B2-1, New P1-B2-1/2, P1-B2-Add1/2: Sessions, H_7D, CRSP, FM-8, FP32 Inf, -1 masked."""
    rng = np.random.Generator(np.random.PCG64(313))
    t_len = 50
    ret = rng.normal(0.0, 0.01, size=(t_len, 4))
    buy_v = rng.uniform(100.0, 300.0, size=(t_len, 4))
    sell_v = rng.uniform(100.0, 300.0, size=(t_len, 4))
    dol_v = (buy_v + sell_v) * 100.0
    us_pids = np.full(4, US_STOCK_PID, dtype=np.int64)

    # 1. P1-B2-1: Weekend-advancing daily equity timestamps (2015-07-29 -> 2015-08-03) REJECTED!
    ts_bad_weekends = TS_2015_MID + np.arange(t_len, dtype=np.int64) * NS_PER_DAY
    with pytest.raises(ValueError, match="NON_SESSION_BAR_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_bad_weekends,
            panel_returns=ret,
            context_indices=[30],
            context_window=20,
            horizon_slots=[8],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
        )

    # Real XNYS trading sessions across Thanksgiving week 2015 (2015-11-25 Wed -> 2015-12-02 Wed =
    # 4 trading sessions, NOT blindly 5 rows!): H_7D resolves exact >= +7 civil days!
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    ts_oct_2015 = (
        int((dt.datetime(2015, 10, 15, 0, 0, tzinfo=dt.UTC) - epoch).total_seconds()) * 10**9
    )
    ts_xnys = _make_exchange_daily_closes_ns(MarketId.US_EQ, ts_oct_2015, t_len)
    nov25_idx = next(
        i
        for i in range(t_len)
        if (epoch + dt.timedelta(seconds=int(ts_xnys[i] // 10**9))).date() == dt.date(2015, 11, 25)
    )
    _, ctx_tg, _, tgt_e_tg = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_xnys,
        panel_returns=ret,
        context_indices=[nov25_idx],
        context_window=20,
        horizon_slots=[8],  # H_7D
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
    )
    exit_date = (epoch + dt.timedelta(seconds=int(tgt_e_tg[0, 0].item() // 10**9))).date()
    assert exit_date == dt.date(2015, 12, 2)  # exact +7 civil days across Thanksgiving holiday!
    assert int(tgt_e_tg[0, 0].item()) - int(ctx_tg[0].item()) >= 7 * NS_PER_DAY

    # Modern 2015 CRSP_PORTFOLIO_1926 MUST mark intraday & flow ERA_ABSENT in EVERY era!
    crsp_pids = np.full(4, US_CRSP_PID, dtype=np.int64)
    ts_us_2015 = _make_exchange_daily_closes_ns(MarketId.US_EQ, TS_2015_MID, t_len)
    t_crsp, _, _, _ = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_us_2015,
        panel_returns=ret,
        context_indices=[30],
        context_window=20,
        horizon_slots=[0, 6],  # H_1MIN + H_1D
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.CRSP_PORTFOLIO_1926,
        asset_fm8_partition_ids=crsp_pids,
        bar_frequency="1d",
        buy_volume=buy_v,
        sell_volume=sell_v,
        dollar_volume=dol_v,
    )
    assert t_crsp.horizon_presence_flags is not None
    assert int(t_crsp.horizon_presence_flags[0, 0].item()) == ERA_ABSENT  # H_1MIN absent
    assert int(t_crsp.horizon_presence_flags[0, 1].item()) == int(EraTag.FRESH)  # H_1D fresh
    assert t_crsp.flow_presence_flags is not None
    assert bool((t_crsp.flow_presence_flags == ERA_ABSENT).all().item())  # flow absent!

    # 2. New P1-B2-1: Omitting asset_fm8_partition_ids & unkeyed VICReg/SIGReg fail closed;
    # mixed US/CN 2001 batch marks US minute FRESH and CN minute ERA_ABSENT per row!
    with pytest.raises(ValueError, match="FM8_ASSET_PARTITIONS_REQUIRED"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_us_2015,
            panel_returns=ret,
            context_indices=[30],
            context_window=20,
            horizon_slots=[6],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            bar_frequency="1d",
        )
    with pytest.raises(ValueError, match="FM8_PARTITION_IDS_REQUIRED"):
        vicreg_anticollapse_loss_fp64(torch.randn(4, 4, dtype=torch.float64))
    with pytest.raises(ValueError, match="FM8_PARTITION_IDS_REQUIRED"):
        sigreg_anticollapse_loss_fp64(torch.randn(4, 4, dtype=torch.float64))

    jepa = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    )
    ctx_2001 = torch.full((2,), TS_2001_MID, dtype=torch.int64)
    out_mix_2001 = jepa.compute_pretraining_loss(
        context_x=torch.randn(2, 8),
        target_x=torch.randn(2, 2, 8),
        context_max_avail_ts_ns=ctx_2001,
        target_start_ts_ns=ctx_2001 + 60_000_000_000,
        target_end_ts_ns=ctx_2001 + NS_PER_DAY,
        horizon_slots=[0, 6],  # H_1MIN, H_1D
        fm8_partition_ids=torch.tensor([US_STOCK_PID, CN_STOCK_PID], dtype=torch.int64),
    )
    # Row 0 (US 2001 >= 1992): H_1MIN FRESH (+1); Row 1 (CN 2001 < 2006): H_1MIN ERA_ABSENT (-1)!
    assert int(out_mix_2001.horizon_presence_flags[0, 0].item()) == int(EraTag.FRESH)
    assert int(out_mix_2001.horizon_presence_flags[1, 0].item()) == ERA_ABSENT
    assert int(out_mix_2001.horizon_presence_flags[0, 1].item()) == int(EraTag.FRESH)
    assert int(out_mix_2001.horizon_presence_flags[1, 1].item()) == int(EraTag.FRESH)

    # 3. New P1-B2-2: target implied_var=1e40 with dtype=torch.float32 MUST raise (never FRESH Inf!)
    iv_overflow = np.zeros((t_len, 4), dtype=np.float64)
    iv_overflow[31:] = 1e40
    with pytest.raises(ValueError, match="NON-FINITE"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_us_2015,
            panel_returns=ret,
            context_indices=[30],
            context_window=20,
            horizon_slots=[8],  # H_7D (>= 2 target bars -> active vol head!)
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
            implied_var=iv_overflow,
            dtype=torch.float32,
        )

    # 4. P1-B2-Add1: [H_1MIN, H_1D] daily panel feeds cleanly into compute_pretraining_loss!
    t_mixed_h, c_mh, ts_mh, te_mh = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_us_2015,
        panel_returns=ret,
        context_indices=[28, 30],
        context_window=20,
        horizon_slots=[HorizonId.H_1MIN, HorizonId.H_1D],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1d",
        dtype=torch.float64,
    )
    assert int(ts_mh[0, 0].item()) == PADDING_TS_NS
    assert t_mixed_h.horizon_presence_flags is not None
    assert bool((t_mixed_h.horizon_presence_flags[:, 0] == ERA_ABSENT).all().item())
    assert bool((t_mixed_h.horizon_presence_flags[:, 1] == int(EraTag.FRESH)).all().item())
    jepa64 = jepa.double()
    jepa64.zero_grad()
    out_mh = jepa64.compute_pretraining_loss(
        context_x=torch.randn(2, 8, dtype=torch.float64),
        target_x=torch.randn(2, 2, 8, dtype=torch.float64),
        context_max_avail_ts_ns=c_mh,
        target_start_ts_ns=ts_mh,
        target_end_ts_ns=te_mh,
        horizon_slots=[HorizonId.H_1MIN, HorizonId.H_1D],
        physics_targets=t_mixed_h,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert math.isfinite(float(out_mh.total_loss.item()))
    out_mh.total_loss.backward()
    h_emb_g = jepa64.latent_predictor.horizon_embeddings.weight.grad
    assert h_emb_g is not None
    assert float(h_emb_g[0].abs().max().item()) == 0.0
    assert float(h_emb_g[6].abs().max().item()) > 0.0

    # 5. P1-B2-Add2: Canonical B1 inactive partition ID -1 accepted ONLY on valid_mask=False!
    z_pad = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    p_pad = torch.tensor([US_STOCK_PID, US_STOCK_PID, INACTIVE_FM8_PARTITION_ID], dtype=torch.int64)
    vm_pad = torch.tensor([True, True, False], dtype=torch.bool)
    l_v = vicreg_anticollapse_loss_fp64(z_pad, valid_mask=vm_pad, fm8_partition_ids=p_pad)
    l_s = sigreg_anticollapse_loss_fp64(z_pad, valid_mask=vm_pad, fm8_partition_ids=p_pad)
    assert math.isfinite(float(l_v.total_anticollapse_loss.item()))
    assert math.isfinite(float(l_s.item()))
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        vicreg_anticollapse_loss_fp64(
            z_pad, valid_mask=torch.ones(3, dtype=torch.bool), fm8_partition_ids=p_pad
        )

    moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8)
    ).double()
    moe.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    h_moe = torch.randn(2, 8, dtype=torch.float64)
    p_moe = torch.tensor([US_STOCK_PID, INACTIVE_FM8_PARTITION_ID], dtype=torch.int64)
    vm_moe = torch.tensor([True, False], dtype=torch.bool)
    res_moe = moe(
        h_moe,
        valid_mask=vm_moe,
        decision_ts_ns=TS_2015_MID + NS_PER_DAY,
        fm8_partition_id=p_moe,
        return_details=True,
    )
    assert bool(torch.isfinite(res_moe.output).all().item())
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        moe(
            h_moe,
            valid_mask=torch.ones(2, dtype=torch.bool),
            decision_ts_ns=TS_2015_MID + NS_PER_DAY,
            fm8_partition_id=p_moe,
            return_details=True,
        )


def test_pass3a_p1_b2_6_and_new_p1_b2_3_5_6_7_8_killswitch_hardening() -> None:
    """P1-B2-6 & New P1-B2-3/5/6/7/8: Calendar session binding, arrival order, RAM, scaling, cap."""
    t0 = TS_2015_MID
    t1 = t0 + NS_PER_DAY

    # 1. P1-B2-6: 348 observations 1 ns apart inside ONE session supplying session_id=0..347
    # MUST be rejected fail-closed!
    ks_s = RegimeShiftKillSwitch()
    ks_s.decide_conformal(0.9, decision_ts_ns=t0, session_id=0)
    with pytest.raises(ValueError, match="CONFLICTING_SESSION_ID_FOR_SESSION_DAY"):
        ks_s.decide_conformal(0.9, decision_ts_ns=t0 + 1, session_id=1)

    # Identified feedback maturing at emission (matured_ts_ns == emit_ts_ns) rejected!
    d_h, _, _, _ = ks_s.decide_conformal(0.9, decision_ts_ns=t0 + 2, session_id=0)
    with pytest.raises(ValueError, match="PREMATURE_HORIZON_MATURITY"):
        ks_s.deliver_conformal_outcome(
            decision_id=d_h, matured_ts_ns=t0 + 2, loss=0.0, current_ts_ns=t0 + 2
        )

    # 2. New P1-B2-3 (Part A): Inline mature feedback for an OLDER decision ID updates threshold
    # 0.50 -> 0.5475 BEFORE scoring conformal_score=0.52 (matching split API identically!).
    cfg_ord = KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=0.05, conformal_seed=123)
    ks_inline = RegimeShiftKillSwitch(cfg_ord)
    ks_split = RegimeShiftKillSwitch(cfg_ord)
    id_in, _, _, _ = ks_inline.decide_conformal(0.9, decision_ts_ns=t0)
    id_sp, _, _, _ = ks_split.decide_conformal(0.9, decision_ts_ns=t0)
    d_in = ks_inline.step(
        decision_ts_ns=t1,
        conformal_score=0.52,
        conformal_decision_id=id_in,
        conformal_loss=1.0,
        conformal_matured_ts_ns=t1,
    )
    ks_split.deliver_conformal_outcome(
        decision_id=id_sp, matured_ts_ns=t1, loss=1.0, current_ts_ns=t1
    )
    d_sp = ks_split.step(decision_ts_ns=t1, conformal_score=0.52)
    assert d_in.conformal_decision_threshold is not None
    assert math.isclose(d_in.conformal_decision_threshold, 0.5475, abs_tol=1e-12)
    assert d_in.conformal_decision_threshold == d_sp.conformal_decision_threshold
    assert d_in.conformal_decision_propensity == d_sp.conformal_decision_propensity
    assert d_in.conformal_decision_selected == d_sp.conformal_decision_selected

    # New P1-B2-3 (Part B): Late arrivals with step_size=1.0 arriving as (loss=1 @ t=30, mat=20)
    # then (loss=0 @ t=40, mat=10) yield IDENTICAL 0.95 with or without intermediate drain at t=30!
    cfg_arr = KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=1.0, conformal_seed=77)
    t_e1, t_e2 = t0 + 1 * NS_PER_DAY, t0 + 2 * NS_PER_DAY
    t_m1, t_m2 = t0 + 10 * NS_PER_DAY, t0 + 20 * NS_PER_DAY
    t_d1, t_d2 = t0 + 30 * NS_PER_DAY, t0 + 40 * NS_PER_DAY
    ks_inter = RegimeShiftKillSwitch(cfg_arr)
    ks_batch = RegimeShiftKillSwitch(cfg_arr)
    for ks_cur in (ks_inter, ks_batch):
        did_old, _, _, _ = ks_cur.decide_conformal(0.9, decision_ts_ns=t_e1)
        did_new, _, _, _ = ks_cur.decide_conformal(0.9, decision_ts_ns=t_e2)
        ks_cur.deliver_conformal_outcome(
            decision_id=did_new, matured_ts_ns=t_m2, loss=1.0, current_ts_ns=t_d1
        )
        if ks_cur is ks_inter:
            ks_cur.step(decision_ts_ns=t_d1)  # intermediate drain at t=30!
        ks_cur.deliver_conformal_outcome(
            decision_id=did_old, matured_ts_ns=t_m1, loss=0.0, current_ts_ns=t_d2
        )
    th_inter = ks_inter.step(decision_ts_ns=t_d2).conformal_online_threshold
    th_batch = ks_batch.step(decision_ts_ns=t_d2).conformal_online_threshold
    assert math.isclose(th_inter, 0.95, abs_tol=1e-12)
    assert math.isclose(th_batch, 0.95, abs_tol=1e-12)

    # 3. New P1-B2-5: Delayed long-dated backlog (1,000 disjoint pending items) runs cleanly via
    # O(log N) heap + O(1) delta journaling without copying pending queues!
    ks_q = RegimeShiftKillSwitch()
    for i in range(1_000):
        ti = t0 + i * NS_PER_DAY
        b_start_i = t0 + (2_000 + 2 * i) * NS_PER_DAY
        d_q = ks_q.step(
            decision_ts_ns=ti,
            realized_loss=0.0,
            var_loss=0.02,
            es_loss=0.03,
            bet_start_ts_ns=b_start_i,
            bet_matured_ts_ns=b_start_i + NS_PER_DAY,
        )
        assert d_q.n_pending_immature == i + 1

    # 4. Exact Astra New P1-B2-6 witness: 30x [1e308, 0], turb_eig_floor=1e-40, query [1e308, 1e-18]
    # -> exact D = 1e-36 / (2 * 1.15e-40) = 4347.826086956522 -> flash crash ABSTAIN!
    ks_mix = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-40)
    )
    for k in range(30):
        ks_mix.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([1e308, 0.0], dtype=np.float64),
        )
    d_mix = ks_mix.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1e308, 1e-18], dtype=np.float64),
    )
    expected_d_mix = 1e-36 / (2.0 * 1.15e-40)
    assert d_mix.turbulence_d is not None
    assert math.isclose(d_mix.turbulence_d, expected_d_mix, rel_tol=1e-10)
    assert d_mix.flash_crash_triggered is True
    assert d_mix.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_mix.gross_exposure_cap == 0.0 and d_mix.ttt_lr_scale == 0.0

    # 5. Exact Astra New P1-B2-7 witnesses:
    # (a) w=(0, 1e308, 0, 1e308), z=4.25, ucb=0.085 -> combined_stress=0.98 -> ABSTAIN!
    ks_wmax = RegimeShiftKillSwitch(
        KillSwitchConfig(w_edet=0.0, w_turb=1e308, w_entropy=0.0, w_conf=1e308)
    )
    d_wmax = ks_wmax.step(decision_ts_ns=t0, turbulence_zscore=4.25, conformal_risk_ucb=0.085)
    assert math.isclose(d_wmax.s_turb, 0.784, abs_tol=1e-12)
    assert math.isclose(d_wmax.s_conf, 0.784, abs_tol=1e-12)
    assert math.isclose(d_wmax.combined_stress, 0.98, abs_tol=1e-12)
    assert d_wmax.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_wmax.gross_exposure_cap == 0.0

    # (b) Subnormal include_prob=2**-1074 MUST be rejected (blocks Inf * 0 = NaN threshold!)
    with pytest.raises(ValueError, match="conformal_exploration_prob"):
        KillSwitchConfig(conformal_exploration_prob=math.ldexp(1.0, -1074))
    ks_ipw = RegimeShiftKillSwitch()
    with pytest.raises(ValueError, match="UNREPRESENTABLE_IPW_PROPENSITY"):
        ks_ipw.step(
            decision_ts_ns=t0,
            conformal_loss=0.05,
            conformal_selected=True,
            conformal_include_prob=math.ldexp(1.0, -1074),
        )

    # 6. Exact Astra New P1-B2-8 witnesses:
    # (a) [1.0, 2**-53, 2**-53] at cap=1.0 -> exact math.fsum(|out|) <= 1.0 (any order!)
    d_cap1 = RegimeShiftKillSwitch().step(decision_ts_ns=t0)
    assert d_cap1.gross_exposure_cap == 1.0
    w_ord_np = np.array([1.0, math.ldexp(1.0, -53), math.ldexp(1.0, -53)], dtype=np.float64)
    c_ord_np = apply_exposure_cap(w_ord_np, d_cap1)
    assert isinstance(c_ord_np, np.ndarray)
    assert math.fsum(abs(float(x)) for x in c_ord_np.tolist()) <= 1.0
    assert float(np.sum(np.abs(c_ord_np[::-1]))) <= 1.0

    w_ord_pt = torch.from_numpy(w_ord_np.copy())
    c_ord_pt = apply_exposure_cap(w_ord_pt, d_cap1)
    assert isinstance(c_ord_pt, torch.Tensor)
    assert math.fsum(abs(float(x)) for x in c_ord_pt.tolist()) <= 1.0

    # (b) [1e308, 1e308] at cap=1.0 -> proportional [0.5, 0.5] (NEVER liquidated to [0, 0]!)
    w_big_np = np.array([1e308, 1e308], dtype=np.float64)
    c_big_np = apply_exposure_cap(w_big_np, d_cap1)
    assert isinstance(c_big_np, np.ndarray) and np.allclose(c_big_np, [0.5, 0.5], atol=1e-15)
    c_big_pt = apply_exposure_cap(torch.tensor([1e308, 1e308], dtype=torch.float64), d_cap1)
    assert isinstance(c_big_pt, torch.Tensor)
    assert torch.allclose(c_big_pt, torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-15)


def test_pass3a_p1_b2_add3_and_all_5_p2_fixes() -> None:
    """P1-B2-Add3 (MoE restore) + all 5 P2s (WWZ display, skew, scalar iv, complex flags, huber)."""
    # 1. P1-B2-Add3: set_extra_state rejects empty history + 1 legal session record!
    moe = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
    moe.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    corrupt_extra = {
        "format_version": 1,
        "partition_bias_history": {},
        "partition_session_records": [(US_STOCK_PID, 1, TS_2015_MID, [0.7, 0.1, 0.1, 0.1], 0.01)],
    }
    with pytest.raises(ValueError, match="INCONSISTENT_MOE_EXTRA_STATE"):
        moe.set_extra_state(corrupt_extra)
    # Failed set_extra_state MUST leave prior valid state intact!
    assert US_STOCK_PID in moe._partition_bias_history

    # Loading legacy checkpoint WITHOUT _extra_state:
    # - strict=True raises RuntimeError (requires reconstruction for stateful replay)
    # - strict=False clears unrelated prior history cleanly (top-level & nested!)
    legacy_sd = {k: v for k, v in moe.state_dict().items() if not k.endswith("_extra_state")}
    with pytest.raises(RuntimeError, match="_extra_state"):
        moe.load_state_dict(legacy_sd, strict=True)
    assert US_STOCK_PID in moe._partition_bias_history  # strict=True failure preserved state

    moe.load_state_dict(legacy_sd, strict=False)
    assert len(moe._partition_bias_history) == 0
    assert len(moe._partition_bias_ts) == 0
    assert len(moe._partition_session_records) == 0

    # Nested nn.Module wrapper:
    # - strict=True missing moe._extra_state raises AND preserves live child routing history!
    # - strict=False onto populated child ALSO refuses silent stale history until preflighted!
    # - Explicit prepare_stateless_legacy_state_dict resets cleanly!
    wrapper = torch.nn.Module()
    wrapper.moe = OrthogonalRegimeMoERouter(
        OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8)
    )
    wrapper.moe.update_historical_load_bias(
        [0.7, 0.1, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2015_MID,
        fm8_partition_id=US_STOCK_PID,
    )
    nested_legacy = {
        k: v for k, v in wrapper.state_dict().items() if not k.endswith("_extra_state")
    }
    with pytest.raises(RuntimeError, match="MISSING_MOE_EXTRA_STATE"):
        wrapper.load_state_dict(nested_legacy, strict=True)
    assert US_STOCK_PID in wrapper.moe._partition_bias_history  # live history 100% preserved!
    assert len(wrapper.moe._partition_session_records) == 1
    with pytest.raises(RuntimeError, match="MISSING_MOE_EXTRA_STATE"):
        wrapper.load_state_dict(nested_legacy, strict=False)
    assert US_STOCK_PID in wrapper.moe._partition_bias_history
    migrated = OrthogonalRegimeMoERouter.prepare_stateless_legacy_state_dict(
        nested_legacy, prefix="moe."
    )
    wrapper.load_state_dict(migrated, strict=True)
    assert len(wrapper.moe._partition_bias_history) == 0

    # 2. P0-B2-3 residual [P2]: representable e=1e308 displays exact finite 1e308 (NOT Inf)!
    ks_disp = RegimeShiftKillSwitch(
        KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05, sr_a_min=100.0)
    )
    d_e308 = _commit_and_step_wwz(
        ks_disp,
        start_ts=TS_2015_MID - NS_PER_DAY,
        mat_ts=TS_2015_MID,
        loss=5e306,
        var_loss=0.0,
        es_loss=1.0,
    )
    assert math.isfinite(d_e308.edet_last_e_value)
    assert math.isclose(d_e308.edet_last_e_value, 1e308, rel_tol=1e-12)
    assert math.isfinite(d_e308.edet_sr_max_ratio)
    assert math.isclose(d_e308.edet_sr_max_ratio, 1e306, rel_tol=1e-12)

    # 3. P2-B2-Add1: Nonconstant extreme quantile curve gives exact skew -0.0526315789474!
    q_ext = np.interp(
        np.arange(19, dtype=np.float64),
        [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0],
        [-1.1e308, -1e308, -5e307, 0.0, 5e307, 9e307, 1e308],
    )
    summ_ext = summarize_tail_shape_from_19q_fp64(
        torch.from_numpy(q_ext).unsqueeze(0), torch.tensor([0.05], dtype=torch.float64)
    )
    expected_skew = (9.0 + (-10.0) - 2.0 * 0.0) / (9.0 - (-10.0))  # exact -1/19 = -0.0526315789474!
    assert math.isclose(float(summ_ext[0, 0].item()), expected_skew, rel_tol=1e-12)

    # 4. P2-B2-Add2: Scalar context_implied_var=0.04 & target_implied_var=0.09 work cleanly!
    rng = np.random.Generator(np.random.PCG64(515))
    vol_scalar = produce_vol_jump_vrp_target_fp64(
        rng.normal(0.0, 0.01, size=(20, 4)),
        rng.normal(0.0, 0.01, size=(10, 4)),
        context_implied_var=0.04,
        target_implied_var=0.09,
    )
    assert vol_scalar.shape == (4,) and np.isfinite(vol_scalar).all()

    # 5. P2-B2-Add3: Complex flags (1+7j) rejected with TypeError in BOTH presence & per-head!
    complex_flags = torch.tensor([[1 + 7j]], dtype=torch.complex64)
    with pytest.raises(TypeError, match="signed integer"):
        build_physics_presence_flags(
            torch.tensor([TS_2015_MID], dtype=torch.int64),
            horizon_slots=[6],
            explicit_presence_flags=complex_flags,
        )
    jepa = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    )
    with pytest.raises(TypeError, match="signed integer"):
        jepa.compute_pretraining_loss(
            context_x=torch.randn(1, 8),
            target_x=torch.randn(1, 1, 8),
            context_max_avail_ts_ns=torch.tensor([TS_2015_MID], dtype=torch.int64),
            target_start_ts_ns=torch.tensor([TS_2015_MID + NS_PER_DAY], dtype=torch.int64),
            target_end_ts_ns=torch.tensor([TS_2015_MID + 2 * NS_PER_DAY], dtype=torch.int64),
            horizon_slots=[6],
            physics_targets=MarketPhysicsTargets(
                delta_rmt_top_k=torch.zeros(1, 1, 4),
                rmt_presence_flags=complex_flags,
            ),
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        )

    # 6. P2-B2-Add4: miras_yaad_pseudo_huber_scale(1e308, delta=0.5) == 5e-309 (no hypot overflow!)
    hub = miras_yaad_pseudo_huber_scale(1e308, delta=0.5)
    assert math.isclose(hub, 5e-309, rel_tol=1e-12)


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    losses=st.lists(
        st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=4,
    ),
    perm=st.data(),
)
def test_property_pass3a_wwz_reverse_delivery_matches_chronological_oracle(
    losses: list[float],
    perm: st.DataObject,
) -> None:
    """Property (P0-B2-Add1): Disjoint WWZ bets delivered in ANY order match chronological SR."""
    n = len(losses)
    order = perm.draw(st.permutations(list(range(n))))
    cfg = KillSwitchConfig(sr_gammas=(0.25, 1.0), wwz26_p_tail=0.05, sr_a_min=100.0)
    ks_chrono = RegimeShiftKillSwitch(cfg)
    ks_perm = RegimeShiftKillSwitch(cfg)

    t0 = TS_2015_MID
    for i in range(n):
        t_s = t0 + i * 10 * NS_PER_DAY
        t_m = t0 + (i + 1) * 10 * NS_PER_DAY
        fid_c = ks_chrono.register_wwz26_forecast(
            bet_start_ts_ns=t_s, bet_matured_ts_ns=t_m, var_loss=0.0, es_loss=1.0
        )
        ks_chrono.deliver_wwz26_outcome(
            forecast_id=fid_c, realized_loss=losses[i], current_ts_ns=t_m
        )
        ks_chrono.step(decision_ts_ns=t_m)
    d_ref = ks_chrono.step(decision_ts_ns=t0 + (n + 10) * 10 * NS_PER_DAY)

    fids_p = [
        ks_perm.register_wwz26_forecast(
            bet_start_ts_ns=t0 + i * 10 * NS_PER_DAY,
            bet_matured_ts_ns=t0 + (i + 1) * 10 * NS_PER_DAY,
            var_loss=0.0,
            es_loss=1.0,
        )
        for i in range(n)
    ]

    base_deliv = t0 + (n + 1) * 10 * NS_PER_DAY
    for step_k, idx in enumerate(order):
        t_d = base_deliv + step_k * NS_PER_DAY
        ks_perm.deliver_wwz26_outcome(
            forecast_id=fids_p[idx], realized_loss=losses[idx], current_ts_ns=t_d
        )
        ks_perm.step(decision_ts_ns=t_d)
    d_got = ks_perm.step(decision_ts_ns=base_deliv + (n + 5) * NS_PER_DAY)

    assert d_got.edet_alarm_active == d_ref.edet_alarm_active
    assert math.isclose(
        d_got.edet_sr_max_ratio, d_ref.edet_sr_max_ratio, rel_tol=1e-11, abs_tol=1e-12
    )
    assert len(ks_perm._edet_applied_intervals) == 0


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    big_exp=st.integers(min_value=50, max_value=308),
    small_exp=st.integers(min_value=-18, max_value=0),
    big_w_exp=st.integers(min_value=100, max_value=308),
    tiny_k=st.integers(min_value=1, max_value=4),
)
def test_property_pass3a_mixed_scale_turbulence_and_fsum_gross_cap(
    big_exp: int,
    small_exp: int,
    big_w_exp: int,
    tiny_k: int,
) -> None:
    """Property (New P1-B2-6 & New P1-B2-8): Mixed-scale turbulence exact + fsum gross cap."""
    big_v = 10.0**big_exp
    small_v = 10.0**small_exp
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-40)
    )
    for i in range(30):
        ks.step(
            decision_ts_ns=TS_2015_MID + i * NS_PER_DAY,
            obs_vector=np.array([big_v, 0.0], dtype=np.float64),
        )
    d_q = ks.step(
        decision_ts_ns=TS_2015_MID + 30 * NS_PER_DAY,
        obs_vector=np.array([big_v, small_v], dtype=np.float64),
    )
    expected_d = (small_v * small_v) / (2.0 * 1.15e-40)
    assert d_q.turbulence_d is not None
    assert math.isclose(d_q.turbulence_d, expected_d, rel_tol=1e-10)
    assert d_q.flash_crash_triggered is True

    d_cap1 = RegimeShiftKillSwitch().step(decision_ts_ns=TS_2015_MID)
    # Order-independent fsum postcondition with tiny 2**-53 tails
    w_tail = np.array([1.0] + [math.ldexp(1.0, -53)] * (2 * tiny_k), dtype=np.float64)
    c_tail = apply_exposure_cap(w_tail, d_cap1)
    assert isinstance(c_tail, np.ndarray)
    assert math.fsum(abs(float(x)) for x in c_tail.tolist()) <= 1.0
    assert float(np.sum(np.abs(c_tail[::-1]))) <= 1.0

    # Overflow-safe proportional cap on [10**big_w_exp, 10**big_w_exp]
    w_huge = np.array([10.0**big_w_exp, 10.0**big_w_exp], dtype=np.float64)
    c_huge = apply_exposure_cap(w_huge, d_cap1)
    assert isinstance(c_huge, np.ndarray) and np.allclose(c_huge, [0.5, 0.5], atol=1e-15)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    l1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    l2=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ns_delta=st.integers(min_value=1, max_value=80_000 * 10**9),
)
def test_property_pass3a_conformal_arrival_order_and_calendar_session_invariants(
    l1: float,
    l2: float,
    ns_delta: int,
) -> None:
    """Property (New P1-B2-3 & P1-B2-6): Arrival-order invariance + same-day session lock."""
    t0 = TS_2015_MID  # 2015-06-15T00:00:00Z (00:00 UTC -> +80,000s stays inside SAME UTC day!)
    # 1. Same-day distinct session_id fabrication ALWAYS fails closed!
    ks_s = RegimeShiftKillSwitch()
    ks_s.decide_conformal(0.9, decision_ts_ns=t0, session_id=10)
    with pytest.raises(ValueError, match="CONFLICTING_SESSION_ID_FOR_SESSION_DAY"):
        ks_s.decide_conformal(0.9, decision_ts_ns=t0 + ns_delta, session_id=11)

    # 2. Late arrival ordering (l1 arrives at t=30 with mat=20; l2 arrives at t=40 with mat=10)
    # gives identical online threshold with or without intermediate drain at t=30!
    cfg = KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=1.0, conformal_seed=91)
    t_e1, t_e2 = t0 + 1 * NS_PER_DAY, t0 + 2 * NS_PER_DAY
    t_m1, t_m2 = t0 + 10 * NS_PER_DAY, t0 + 20 * NS_PER_DAY
    t_d1, t_d2 = t0 + 30 * NS_PER_DAY, t0 + 40 * NS_PER_DAY
    ks_a = RegimeShiftKillSwitch(cfg)
    ks_b = RegimeShiftKillSwitch(cfg)
    for ks_cur in (ks_a, ks_b):
        id_1, _, _, _ = ks_cur.decide_conformal(0.9, decision_ts_ns=t_e1)
        id_2, _, _, _ = ks_cur.decide_conformal(0.9, decision_ts_ns=t_e2)
        ks_cur.deliver_conformal_outcome(
            decision_id=id_2, matured_ts_ns=t_m2, loss=l1, current_ts_ns=t_d1
        )
        if ks_cur is ks_a:
            ks_cur.step(decision_ts_ns=t_d1)
        ks_cur.deliver_conformal_outcome(
            decision_id=id_1, matured_ts_ns=t_m1, loss=l2, current_ts_ns=t_d2
        )
    th_a = ks_a.step(decision_ts_ns=t_d2).conformal_online_threshold
    th_b = ks_b.step(decision_ts_ns=t_d2).conformal_online_threshold
    assert math.isclose(th_a, th_b, rel_tol=0.0, abs_tol=1e-14)


# ===========================================================================
# GROUP H: Exhaustive Pass 4A-B2 Closures (8 P0 + 9 P1 + 4 P2) + Properties
# ===========================================================================


def test_pass4a_p0_1_4_5_6_7_8_killswitch_p0_blockers() -> None:
    """Pass 4A KillSwitch P0s: a-priori max_block_rows, propensity/10**400, rollback, latch, WWZ."""
    t0 = TS_2015_MID

    # P0 #1 (P0-B2-New1): Predeclared a-priori conformal_max_block_rows required & enforced!
    ks_unbounded = RegimeShiftKillSwitch(
        KillSwitchConfig(conformal_block_size=1, conformal_embargo_gap=1, conformal_max_blocks=200)
    )
    d_unb = None
    for s in range(348):
        d_unb = ks_unbounded.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
        )
    assert d_unb is not None
    assert d_unb.conformal_ready is False and d_unb.conformal_risk_ucb is None

    # Predeclaring 10,000 max rows/block prevents 348 clean 1-row sessions from certifying < 0.05!
    ks_10k = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=10_000,
        )
    )
    d_10k = None
    for s in range(348):
        d_10k = ks_10k.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    assert d_10k is not None
    assert d_10k.conformal_ready is True
    assert d_10k.conformal_risk_ucb is not None and d_10k.conformal_risk_ucb > 0.05

    # Exceeding predeclared conformal_max_block_rows=1 invalidates certification fail-closed
    # WITHOUT wedging subsequent ticks (Pass 5A P0.1)!
    ks_cap1 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    for s in range(347):
        ks_cap1.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    ks_cap1.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="cap_347_a",
    )
    d_cap_exc = ks_cap1.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY + 1_000,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="cap_347_b",
    )
    assert d_cap_exc.conformal_ready is False
    assert d_cap_exc.conformal_risk_ucb == 1.0
    assert d_cap_exc.gross_exposure_cap == 0.0
    assert d_cap_exc.n_pending_immature == 0

    # P0 #4 (P1-B2-9 [P0]): nextafter(0.05, 0) rejected strictly at admission; 10**400 quarantined!
    t10 = t0 + 10 * NS_PER_DAY
    t20 = t0 + 20 * NS_PER_DAY
    t21 = t0 + 21 * NS_PER_DAY
    ks_pi = RegimeShiftKillSwitch(KillSwitchConfig(conformal_exploration_prob=0.05))
    with pytest.raises(ValueError, match="min_propensity"):
        ks_pi.step(
            decision_ts_ns=t10,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=math.nextafter(0.05, 0.0),
            conformal_emit_ts_ns=t10,
            conformal_matured_ts_ns=t20,
        )

    ks_ovf = RegimeShiftKillSwitch(
        KillSwitchConfig(
            sr_gammas=(1.0,),
            wwz26_p_tail=0.05,
            sr_a_min=100.0,
            nonfinite_policy="abstain",
        )
    )
    ks_ovf.step(
        decision_ts_ns=t10,
        realized_loss=100.0,
        var_loss=0.0,
        es_loss=1.0,
        bet_start_ts_ns=t10,
        bet_matured_ts_ns=t20,
        conformal_loss=10**400,  # type: ignore[arg-type]
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    d20_ovf = ks_ovf.step(decision_ts_ns=t20)
    assert d20_ovf.nonfinite_failsafe_triggered is True
    assert d20_ovf.edet_alarm_active is True
    d21_ovf = ks_ovf.step(decision_ts_ns=t21)
    assert d21_ovf.edet_alarm_active is True and d21_ovf.gross_exposure_cap == 0.0

    # P0 #5 (New P0-B2-1): Rejected step(20, conformal_score=NaN) rolls back inner CA-OCRC clock
    # AND restores older-ID inflight membership cleanly!
    ks_rb = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    t11 = t0 + 11 * NS_PER_DAY
    ks_rb.step(decision_ts_ns=t10)
    with pytest.raises(ValueError, match="NON_FINITE"):
        ks_rb.step(decision_ts_ns=t20, conformal_score=float("nan"))
    d11_rb = ks_rb.step(decision_ts_ns=t11)
    assert d11_rb.decision_ts_ns == t11

    ks_rb2 = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    old_id, _, _, _ = ks_rb2.decide_conformal(0.9, decision_ts_ns=t10)
    with pytest.raises(ValueError, match="NON_FINITE"):
        ks_rb2.step(
            decision_ts_ns=t20,
            conformal_decision_id=old_id,
            conformal_loss=0.0,
            conformal_matured_ts_ns=t20,
            conformal_score=float("nan"),
        )
    assert old_id not in ks_rb2._conf_inflight_ids
    # Retrying old_id at t20 MUST succeed cleanly!
    d20_rb2 = ks_rb2.step(
        decision_ts_ns=t20,
        conformal_decision_id=old_id,
        conformal_loss=0.0,
        conformal_matured_ts_ns=t20,
    )
    assert d20_rb2.conformal_online_threshold < 0.5

    # P0 #6 (New P0-B2-2): Pruned old day-0 session MUST NOT clear latched direct UCB 0.20!
    ks_lat = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    day0_id, _, _, _ = ks_lat.decide_conformal(0.9, decision_ts_ns=t0, session_id=0)
    for s in range(1, 501):
        ks_lat.step(
            decision_ts_ns=t0 + (s + 1) * NS_PER_DAY,
            conformal_emit_ts_ns=t0 + s * NS_PER_DAY,
            conformal_matured_ts_ns=t0 + (s + 1) * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    t502 = t0 + 502 * NS_PER_DAY
    d_br = ks_lat.step(decision_ts_ns=t502, conformal_risk_ucb=0.20)
    assert d_br.gross_exposure_cap == 0.0
    ks_lat.deliver_conformal_outcome(
        decision_id=day0_id, matured_ts_ns=t502, loss=0.0, current_ts_ns=t502
    )
    ks_lat.decide_conformal(0.9, decision_ts_ns=t502 + NS_PER_DAY, session_id=503)
    d_after = ks_lat.step(decision_ts_ns=t502 + 2 * NS_PER_DAY)
    assert d_after.conformal_risk_ucb == 0.20
    assert d_after.gross_exposure_cap == 0.0 and d_after.conformal_violation is True

    # P0 #6 (Part B): 30x +-1.7e308 warmup + z=7 + another +-1.7e308 under "abstain" never drops z!
    ks_t308 = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, nonfinite_policy="abstain")
    )
    for k in range(30):
        sign = 1.0 if (k % 2 == 0) else -1.0
        ks_t308.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([sign * 1.7e308], dtype=np.float64),
            turbulence_zscore=7.0 if k == 29 else None,
        )
    d_t308 = ks_t308.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1.7e308], dtype=np.float64),
    )
    assert d_t308.turbulence_d is not None and math.isfinite(d_t308.turbulence_d)
    assert d_t308.nonfinite_failsafe_triggered is False

    # P0 #7 (P0-B2-Add2): Inline [90, 100] at t=100 after R=2000 on [10, 20] MUST be rejected!
    ks_ret = RegimeShiftKillSwitch(
        KillSwitchConfig(sr_gammas=(1.0,), wwz26_p_tail=0.05, sr_a_min=100.0)
    )
    t90 = t0 + 90 * NS_PER_DAY
    t100 = t0 + 100 * NS_PER_DAY
    d_r2000 = _commit_and_step_wwz(
        ks_ret, start_ts=t10, mat_ts=t20, loss=100.0, var_loss=0.0, es_loss=1.0
    )
    assert d_r2000.edet_alarm_active is True and d_r2000.gross_exposure_cap == 0.0
    ks_ret.step(decision_ts_ns=t100)
    with pytest.raises(ValueError, match="UNCOMMITTED_WWZ26_FORECAST"):
        ks_ret.step(
            decision_ts_ns=t100,
            realized_loss=0.0,
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=t90,
            bet_matured_ts_ns=t100,
        )
    d_hold_r = ks_ret.step(decision_ts_ns=t100 + NS_PER_DAY)
    assert d_hold_r.edet_alarm_active is True and d_hold_r.gross_exposure_cap == 0.0

    # P0 #8 (P0-B2-New3): Registering overlapping [10, 20] twice rejected at admission!
    ks_ovl = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(1.0,), sr_a_min=100.0))
    ks_ovl.register_wwz26_forecast(
        bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=0.0, es_loss=1.0
    )
    with pytest.raises(ValueError, match="OVERLAPPING_WWZ26_FORECAST_REJECTED"):
        ks_ovl.register_wwz26_forecast(
            bet_start_ts_ns=t10, bet_matured_ts_ns=t20, var_loss=100.0, es_loss=101.0
        )


def test_pass4a_p0_2_3_and_p1_1_2_7_jepa_calendar_seal_fm8_and_o2o() -> None:
    """Pass 4A JEPA P0s & P1s: intraday/O2O seal, empty/unavailable seal, sessions, DST, FM-8."""
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)

    def _ts_utc(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
        return int((dt.datetime(y, m, d, hh, mm, tzinfo=dt.UTC) - epoch).total_seconds()) * 10**9

    rng = np.random.Generator(np.random.PCG64(4404))
    us_pids = np.full(4, US_STOCK_PID, dtype=np.int64)

    # P0 #2 (P0-B2-1) Repro 1: Minute panel [Fri 20:58, 20:59, 21:00Z, Sat 12:00Z] REJECTED!
    ts_sat_min = np.array(
        [
            _ts_utc(2023, 12, 29, 20, 58),
            _ts_utc(2023, 12, 29, 20, 59),
            _ts_utc(2023, 12, 29, 21, 0),
            _ts_utc(2023, 12, 30, 12, 0),
        ],
        dtype=np.int64,
    )
    ret4 = rng.normal(0.0, 0.005, size=(4, 4))
    with pytest.raises(ValueError, match="NON_SESSION_INTRADAY_BAR_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_sat_min,
            panel_returns=ret4,
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1MIN],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1m",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # True Tue 2024-01-02 14:31Z rollover raises SealViolationError in Mode A (passes in Mode B!)
    ts_tue_min = ts_sat_min.copy()
    ts_tue_min[3] = _ts_utc(2024, 1, 2, 14, 31)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_tue_min,
            panel_returns=ret4,
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1MIN],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1m",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    t_b, _, _, te_b = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_tue_min,
        panel_returns=ret4,
        context_indices=[2],
        context_window=3,
        horizon_slots=[HorizonId.H_1MIN],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids,
        bar_frequency="1m",
        data_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert int(te_b[0, 0].item()) == _ts_utc(2024, 1, 2, 14, 31)

    # P0 #2 (P0-B2-1) Repro 2: Thu Dec 28 daily close panel H_O2O MUST require open evidence & seal!
    ts_dec28 = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2023, 12, 26), 4)
    with pytest.raises(ValueError, match="H_O2O_REQUIRES_OPEN_EVIDENCE"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_dec28,
            panel_returns=ret4,
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_O2O],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # With true open clocks & open prices extending to Tue Jan 2 -> SealViolationError under Mode A!
    opens_xnys, closes_xnys, _, _, _, d2i_xnys, _ = _load_exchange_session_schedule_ns("XNYS")
    i_dec26 = d2i_xnys[dt.date(2023, 12, 26)]
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=closes_xnys[i_dec26 : i_dec26 + 5].copy(),
            panel_open_ts_ns=opens_xnys[i_dec26 : i_dec26 + 5].copy(),
            panel_open_prices=np.full((5, 4), 100.0, dtype=np.float64),
            panel_returns=rng.normal(0.0, 0.01, size=(5, 4)),
            context_indices=[2],  # Thu Dec 28 -> O2O ends Tue Jan 2 open >= SEAL!
            context_window=3,
            horizon_slots=[HorizonId.H_O2O],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0 #3 (P0-B2-New2): Daily Jan 2-5 2024 panel with only H_1MIN MUST raise SealViolationError!
    ts_jan24 = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2024, 1, 2), 4)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_jan24,
            panel_returns=ret4,
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1MIN],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # Standalone validator with scalar post-seal ctx/end & empty target_start MUST seal!
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            TS_2024_POST,
            torch.empty((0,), dtype=torch.int64),
            target_end_ts_ns=TS_2024_POST + NS_PER_DAY,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P1 #1 (P1-B2-1):
    # (a) Omitting Thu 2015-06-18 jumps Wed H_1D to Fri -> REJECTED!
    ts_jun15 = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2015, 6, 15), 6)
    ts_skip_thu = np.delete(ts_jun15, 3)  # removes Thu 2015-06-18!
    with pytest.raises(ValueError, match="MISSING_EXCHANGE_SESSION_BAR"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_skip_thu,
            panel_returns=rng.normal(0.0, 0.01, size=(5, 4)),
            context_indices=[2],  # Wed 2015-06-17
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
        )
    # (b) Pre-1970 Thanksgiving 1969-11-27 REJECTED!
    ts_1969_tg = np.array(
        [
            _ts_utc(1969, 11, 24, 21, 0),
            _ts_utc(1969, 11, 25, 21, 0),
            _ts_utc(1969, 11, 26, 21, 0),
            _ts_utc(1969, 11, 27, 21, 0),  # Thanksgiving 1969 holiday!
            _ts_utc(1969, 11, 28, 21, 0),
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="NON_SESSION_BAR_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_1969_tg,
            panel_returns=rng.normal(0.0, 0.01, size=(5, 4)),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids,
            bar_frequency="1d",
        )
    # (c) DST shift: Fri 2023-03-10 21:00Z + H_7D -> exact Fri 2023-03-17 20:00:00Z (NOT Mar 20)!
    end_dst = derive_market_calendar_target_end_ts_ns(
        _ts_utc(2023, 3, 10, 21, 0),
        horizon_slots=[HorizonId.H_7D],
        market_id=MarketId.US_EQ,
    )
    assert int(end_dst[0].item()) == _ts_utc(2023, 3, 17, 20, 0)
    # (d) CN inception aligns exactly with B1 1990-12-19 01:30Z (01:00Z is ERA_ABSENT)!
    fl_cn = build_physics_presence_flags(
        torch.tensor(
            [_ts_utc(1990, 12, 19, 1, 0), _ts_utc(1990, 12, 19, 1, 30)], dtype=torch.int64
        ),
        horizon_slots=[HorizonId.H_1D],
        market_id=MarketId.CN_A,
        instrument_type=InstrumentType.SINGLE_STOCK_CN,
    )
    assert int(fl_cn[0, 0].item()) == ERA_ABSENT
    assert int(fl_cn[1, 0].item()) == int(EraTag.FRESH)

    # P1 #2 (New P1-B2-1): Bare market_id=US_EQ rejected in loss; float key 52.9 rejected in cal!
    jepa = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, hidden_dim=8, latent_dim=6, predictor_hidden_dim=12)
    )
    with pytest.raises(ValueError, match="FM8_PARTITION_OR_HOMOGENEOUS_PAIR_REQUIRED"):
        jepa.compute_pretraining_loss(
            context_x=torch.randn(2, 8),
            target_x=torch.randn(2, 2, 8),
            context_max_avail_ts_ns=torch.full((2,), TS_2015_MID, dtype=torch.int64),
            target_start_ts_ns=torch.full((2,), TS_2015_MID + NS_PER_DAY, dtype=torch.int64),
            target_end_ts_ns=torch.full((2,), TS_2015_MID + 2 * NS_PER_DAY, dtype=torch.int64),
            horizon_slots=[HorizonId.H_1MIN, HorizonId.H_1D],
            market_id=MarketId.US_EQ,
        )
    with pytest.raises(TypeError, match="signed integer"):
        derive_market_calendar_target_end_ts_ns(
            torch.tensor([TS_2015_MID], dtype=torch.int64),
            horizon_slots=[HorizonId.H_1D],
            fm8_partition_ids=torch.tensor([52.9], dtype=torch.float64),
        )

    # P1 #7 (P1-B2-Add2): market_id=US_EQ, keys=[17, -1], mask=[True, False] with pre-seal start
    # & omitted target_end SUCCEEDS cleanly (and still seals masked row under Mode A)!
    ctx_m = torch.tensor(
        [_ts_utc(2015, 6, 15, 20, 0), _ts_utc(2015, 6, 15, 20, 0)], dtype=torch.int64
    )
    tgt_m = torch.tensor(
        [_ts_utc(2015, 6, 16, 20, 0), _ts_utc(2015, 6, 16, 20, 0)], dtype=torch.int64
    )
    out_m = jepa.compute_pretraining_loss(
        context_x=torch.randn(2, 8),
        target_x=torch.randn(2, 1, 8),
        context_max_avail_ts_ns=ctx_m,
        target_start_ts_ns=tgt_m,
        horizon_slots=[HorizonId.H_1D],
        market_id=MarketId.US_EQ,
        fm8_partition_ids=torch.tensor(
            [US_STOCK_PID, INACTIVE_FM8_PARTITION_ID], dtype=torch.int64
        ),
        valid_mask=torch.tensor([True, False], dtype=torch.bool),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert math.isfinite(float(out_m.total_loss.item()))


def test_pass4a_p1_3_4_5_6_8_9_and_all_4_p2_closures() -> None:
    """Pass 4A remaining P1s (calendar conformal, O(N) WWZ, turb, Fortran cap, MoE, 2x) + 4 P2s."""
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)

    def _ts_utc(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
        return int((dt.datetime(y, m, d, hh, mm, tzinfo=dt.UTC) - epoch).total_seconds()) * 10**9

    t0 = TS_2015_MID

    # P1 #3 (P1-B2-6): Closed exchange Saturdays rejected under US_EQ; INT64_MAX overflow blocked!
    ks_us = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_session_market_id=MarketId.US_EQ,
            conformal_max_block_rows=1,
        )
    )
    sat_ts = _ts_utc(2015, 6, 20, 15, 0)  # Saturday!
    with pytest.raises(ValueError, match="NON_SESSION_CONFORMAL_EMISSION"):
        ks_us.decide_conformal(0.9, decision_ts_ns=sat_ts)
    ks_max = RegimeShiftKillSwitch()
    with pytest.raises(ValueError, match="TEMPORAL_OVERFLOW"):
        ks_max.decide_conformal(0.9, decision_ts_ns=INT64_MAX - 10)
    assert len(ks_max._conf_open_decisions) == 0  # NO ID allocated on overflow!

    # P1 #4 (New P1-B2-5):
    # (a) 1 unresolved earliest WWZ bet + 300 later disjoint bets settles cleanly with O(log N)!
    ks_lin = RegimeShiftKillSwitch(KillSwitchConfig(sr_gammas=(0.5,), sr_a_min=100.0))
    ks_lin.register_wwz26_forecast(
        bet_start_ts_ns=t0, bet_matured_ts_ns=t0 + NS_PER_DAY, var_loss=0.0, es_loss=1.0
    )
    for i in range(1, 301):
        s_i = t0 + (2 * i) * NS_PER_DAY
        e_i = s_i + NS_PER_DAY
        fid_i = ks_lin.register_wwz26_forecast(
            bet_start_ts_ns=s_i, bet_matured_ts_ns=e_i, var_loss=0.0, es_loss=1.0
        )
        ks_lin.deliver_wwz26_outcome(forecast_id=fid_i, realized_loss=0.0, current_ts_ns=e_i)
        ks_lin.step(decision_ts_ns=e_i)
    assert len(ks_lin._edet_applied_intervals) == 300
    assert len(ks_lin._edet_applied_starts) == 300
    # (b) 150 immediately quarantined losses on fresh controller leave 0 retired heap entries!
    ks_clean_heap = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    for i in range(150):
        s_i = t0 + (2 * i) * NS_PER_DAY
        e_i = s_i + NS_PER_DAY
        ks_clean_heap.step(
            decision_ts_ns=s_i,
            realized_loss=float("nan"),
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=s_i,
            bet_matured_ts_ns=e_i,
        )
        ks_clean_heap.step(decision_ts_ns=e_i)
    assert len(ks_clean_heap._edet_pending_starts_heap) == 0

    # P1 #5 (New P1-B2-6): 15x -1e-18, 14x +1e-18, 1x 1e308 + query 1e-16 -> D ~ 2720.00937!
    ks_out = RegimeShiftKillSwitch(
        KillSwitchConfig(turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-40)
    )
    warmup_vals = ([-1e-18] * 15) + ([1e-18] * 14) + [1e308]
    for k, val in enumerate(warmup_vals):
        ks_out.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([val], dtype=np.float64),
        )
    d_out = ks_out.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1e-16], dtype=np.float64),
    )
    assert d_out.turbulence_d is not None
    assert math.isclose(d_out.turbulence_d, 2720.00937, rel_tol=1e-4)
    assert d_out.flash_crash_triggered is True
    assert d_out.gross_exposure_cap == 0.0

    # P1 #6 (New P1-B2-8): Fortran-ordered FP32 (2, 2, 3) ones at cap=1.0 -> exact gross <= 1.0!
    d_cap1 = RegimeShiftKillSwitch().step(decision_ts_ns=t0)
    w_f32 = np.asfortranarray(np.ones((2, 2, 3), dtype=np.float32))
    assert w_f32.flags["F_CONTIGUOUS"]
    capped_f32 = apply_exposure_cap(w_f32, d_cap1)
    assert isinstance(capped_f32, np.ndarray)
    assert capped_f32.shape == (2, 2, 3) and capped_f32.dtype == np.float32
    for row in capped_f32.reshape(-1, 3):
        assert math.fsum(abs(float(x)) for x in row.tolist()) <= 1.0

    # P1 #8 (P1-B2-Add3): set_extra_state rejects INT64_MIN timestamps!
    moe = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
    bad_ts_extra = {
        "format_version": 1,
        "partition_bias_history": {
            US_STOCK_PID: [
                {
                    "as_of_ts_ns": INT64_MIN,
                    "completed_session_id": 1,
                    "bias": [0.0, 0.0, 0.0, 0.0],
                    "past_loads": [0.25, 0.25, 0.25, 0.25],
                }
            ]
        },
        "partition_session_records": [(US_STOCK_PID, 1, INT64_MIN, [0.25, 0.25, 0.25, 0.25], 0.01)],
    }
    with pytest.raises(ValueError, match="signed int64 range"):
        moe.set_extra_state(bad_ts_extra)

    # P1 #9 (P1-B2-New): Same-emission conformal feedback binds to generated ID (no double count!)
    ks_same = RegimeShiftKillSwitch(
        KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=0.05, conformal_seed=11)
    )
    t1 = t0 + NS_PER_DAY
    d_emit = ks_same.step(
        decision_ts_ns=t0,
        conformal_score=0.9,
        conformal_loss=1.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t0,
        conformal_matured_ts_ns=t1,
    )
    assert d_emit.conformal_decision_id is not None
    # Delivering same ID again tomorrow MUST raise (already bound in-flight)!
    with pytest.raises(ValueError, match="Unknown or already-recorded"):
        ks_same.deliver_conformal_outcome(
            decision_id=d_emit.conformal_decision_id,
            matured_ts_ns=t1,
            loss=1.0,
            current_ts_ns=t1,
        )
    d_tom = ks_same.step(decision_ts_ns=t1)
    assert math.isclose(d_tom.conformal_online_threshold, 0.5475, abs_tol=1e-12)

    # P2 #1 (P2-B2-Add1): Outer q99=1e308 MUST NOT erase central skew!
    q_outer = torch.zeros((1, 19), dtype=torch.float64)
    q_outer[0, 15:18] = 1e-20  # q90..q97.5 = 1e-20
    q_outer[0, 18] = 1e308  # q99 = 1e308
    s_def = summarize_tail_shape_from_19q_fp64(
        q_outer, torch.tensor([0.05], dtype=torch.float64), eps=1e-6
    )
    assert math.isclose(float(s_def[0, 0].item()), 1e-14, rel_tol=1e-12)
    s_small = summarize_tail_shape_from_19q_fp64(
        q_outer, torch.tensor([0.05], dtype=torch.float64), eps=1e-20
    )
    assert math.isclose(float(s_small[0, 0].item()), 1.0, rel_tol=1e-12)

    # P2 #2 (P2-B2-New1): Scalar clocks + market_id=US_EQ + horizon_slots=[0] passes cleanly!
    c_sc, t_sc = validate_temporal_separation(
        _ts_utc(2015, 6, 15, 15, 0),
        _ts_utc(2015, 6, 15, 15, 1),
        market_id=MarketId.US_EQ,
        horizon_slots=[0],
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert c_sc.shape == (1,) and t_sc.shape == (1,)

    # P2 #3 (P2-B2-New2): buy=1.5e308, sell=0.5e308 -> exact OFI=0.5, VPIN=0.5 (zero overflow!)
    flow_big, f_flag = produce_orderflow_liquidity_target_fp64(
        context_max_avail_ts_ns=t0,
        target_start_ts_ns=t0 + NS_PER_DAY,
        target_end_ts_ns=t0 + 2 * NS_PER_DAY,
        buy_volume=np.array([1.5e308], dtype=np.float64),
        sell_volume=np.array([0.5e308], dtype=np.float64),
        abs_returns=np.array([0.0], dtype=np.float64),
        dollar_volume=np.array([1.0], dtype=np.float64),
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert f_flag == int(EraTag.FRESH)
    assert math.isclose(float(flow_big[0]), 0.5, rel_tol=1e-12)
    assert math.isclose(float(flow_big[1]), 0.5, rel_tol=1e-12)

    # P2 #4 (P2-B2-New3): Fresh "abstain" with ONLY router_entropy_norm=NaN -> honest flags!
    ks_hon = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    d_hon = ks_hon.step(decision_ts_ns=t0, router_entropy_norm=float("nan"))
    assert d_hon.nonfinite_failsafe_triggered is True
    assert d_hon.gross_exposure_cap == 0.0 and d_hon.ttt_lr_scale == 0.0
    assert d_hon.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
    assert d_hon.edet_alarm_active is False
    assert d_hon.conformal_violation is False
    assert d_hon.flash_crash_triggered is False


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    outer_exp=st.integers(min_value=0, max_value=308),
    vol_exp=st.integers(min_value=0, max_value=307),
    b_ratio=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
    s_ratio=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
    cap_rows=st.integers(min_value=2, max_value=4),
)
def test_property_pass4a_bug_to_property_suite(
    outer_exp: int,
    vol_exp: int,
    b_ratio: float,
    s_ratio: float,
    cap_rows: int,
) -> None:
    """Pass 4A deterministic Bug-to-Property suite: Fortran cap, tail-skew, flow, outlier turb."""
    t0 = TS_2015_MID

    # 1. Fortran-ordered multi-dim FP32 cap ALWAYS satisfies fsum(|row|) <= 1.0!
    d_cap1 = RegimeShiftKillSwitch().step(decision_ts_ns=t0)
    w_f = np.asfortranarray(np.ones((2, cap_rows, 3), dtype=np.float32))
    c_f = apply_exposure_cap(w_f, d_cap1)
    assert isinstance(c_f, np.ndarray) and c_f.shape == w_f.shape
    for row in c_f.reshape(-1, 3):
        assert math.fsum(abs(float(x)) for x in row.tolist()) <= 1.0

    # 2. Extreme outer q99 = 10**outer_exp NEVER alters central skew!
    q_cur = torch.zeros((1, 19), dtype=torch.float64)
    q_cur[0, 15:18] = 1e-20
    q_cur[0, 18] = 10.0**outer_exp
    s_cur = summarize_tail_shape_from_19q_fp64(
        q_cur, torch.tensor([0.05], dtype=torch.float64), eps=1e-20
    )
    assert math.isclose(float(s_cur[0, 0].item()), 1.0, rel_tol=1e-12)

    # 3. Orderflow OFI/VPIN are scale-invariant across 307 orders of magnitude!
    scale_v = 10.0**vol_exp
    flow_v, flag_v = produce_orderflow_liquidity_target_fp64(
        context_max_avail_ts_ns=t0,
        target_start_ts_ns=t0 + NS_PER_DAY,
        target_end_ts_ns=t0 + 2 * NS_PER_DAY,
        buy_volume=np.array([b_ratio * scale_v], dtype=np.float64),
        sell_volume=np.array([s_ratio * scale_v], dtype=np.float64),
        abs_returns=np.array([0.0], dtype=np.float64),
        dollar_volume=np.array([1.0], dtype=np.float64),
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
    )
    assert flag_v == int(EraTag.FRESH)
    exp_ofi = (b_ratio - s_ratio) / (b_ratio + s_ratio)
    assert math.isclose(float(flow_v[0]), exp_ofi, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(flow_v[1]), abs(exp_ofi), rel_tol=1e-12, abs_tol=1e-12)

    # 4. Single extreme outlier 10**outer_exp on +-1e-18 history NEVER masks 1e-16 flash crash!
    if outer_exp >= 10:
        ks_o = RegimeShiftKillSwitch(
            KillSwitchConfig(
                turb_window=30, turb_min_obs=30, turb_shrinkage=0.15, turb_eig_floor=1e-40
            )
        )
        for k, v in enumerate(([-1e-18] * 15) + ([1e-18] * 14) + [10.0**outer_exp]):
            ks_o.step(
                decision_ts_ns=t0 + k * NS_PER_DAY,
                obs_vector=np.array([v], dtype=np.float64),
            )
        d_q = ks_o.step(
            decision_ts_ns=t0 + 30 * NS_PER_DAY,
            obs_vector=np.array([1e-16], dtype=np.float64),
        )
        assert d_q.turbulence_d is not None and d_q.turbulence_d > 2000.0
        assert d_q.flash_crash_triggered is True and d_q.gross_exposure_cap == 0.0


# ---------------------------------------------------------------------------
# Group I: Pass 5A-B2 Exhaustive Closures (ALL 17 items: 7 P0 + 8 P1 + 2 P2)
# ---------------------------------------------------------------------------


def _ts_utc(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
    return int(dt.datetime(y, m, d, hh, mm, tzinfo=dt.UTC).timestamp()) * 1_000_000_000


def test_pass5a_p0_1_4_5_6_7_conformal_bounds_eviction_latch_ordinal_and_survival_bias() -> None:
    """Pass 5A P0.1, P0.4, P0.5, P0.6, P0.7: Conformal bounds, eviction, latch, ordinals & bias."""
    t0 = TS_2015_MID

    # P0.1 (Part A): Even phase UCB=1 MUST NOT skip odd-phase row-bound excess check!
    ks_odd_exc = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    for s in range(347):
        ks_odd_exc.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=(1.0 if (s % 2 == 0) else 0.0),
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    ks_odd_exc.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="odd_347_a",
    )
    d_odd_exc = ks_odd_exc.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY + 1_000,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="odd_347_b",
    )
    assert d_odd_exc.conformal_ready is False
    assert d_odd_exc.conformal_risk_ucb == 1.0
    assert d_odd_exc.gross_exposure_cap == 0.0

    # P0.1 (Part B): Delayed 2-row delivery exceeding bound=1 invalidates WITHOUT wedging queue!
    ks_nw = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    for s in range(347):
        ks_nw.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    t347 = t0 + 347 * NS_PER_DAY
    t348 = t0 + 348 * NS_PER_DAY
    id_a, _, _, _ = ks_nw.decide_conformal(0.9, decision_ts_ns=t347, session_id=347)
    id_b, _, _, _ = ks_nw.decide_conformal(0.9, decision_ts_ns=t347 + 1_000, session_id=347)
    ks_nw.deliver_conformal_outcome(
        decision_id=id_a, matured_ts_ns=t348, loss=0.0, current_ts_ns=t348
    )
    ks_nw.deliver_conformal_outcome(
        decision_id=id_b, matured_ts_ns=t348 + 1_000, loss=0.0, current_ts_ns=t348 + 1_000
    )
    d_nw = ks_nw.step(decision_ts_ns=t348 + 1_000)
    assert d_nw.conformal_ready is False
    assert d_nw.conformal_risk_ucb == 1.0
    assert d_nw.gross_exposure_cap == 0.0
    assert d_nw.n_pending_immature == 0
    # Subsequent empty ticks MUST NOT wedge or raise!
    d_nw_next = ks_nw.step(decision_ts_ns=t348 + NS_PER_DAY)
    assert d_nw_next.conformal_ready is False
    assert d_nw_next.gross_exposure_cap == 0.0

    # P0.4 (Part A): 10**5000 under "raise" evicts cleanly without hitting Python's 4300-digit cap!
    ks_big = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    t10 = t0 + 10 * NS_PER_DAY
    t20 = t0 + 20 * NS_PER_DAY
    ks_big.step(
        decision_ts_ns=t10,
        conformal_loss=10**5000,  # type: ignore[arg-type]
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10,
        conformal_matured_ts_ns=t20,
    )
    ks_big.step(
        decision_ts_ns=t10 + 1_000,
        conformal_loss=1.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_emit_ts_ns=t10 + 1_000,
        conformal_matured_ts_ns=t20,
    )
    with pytest.raises(ValueError, match="NON_FINITE_KILLSWITCH_INPUT.*bit_length="):
        ks_big.step(decision_ts_ns=t20)
    # 10**5000 item was evicted; retry MUST succeed and commit the valid sibling cleanly!
    d_big_retry = ks_big.step(decision_ts_ns=t20)
    assert d_big_retry.n_pending_immature == 0
    assert d_big_retry.conformal_online_threshold > 0.5

    # P0.4 (Part B): Unselected external obs with include_prob=0.0 rejected at admission!
    ks_unsel = RegimeShiftKillSwitch(KillSwitchConfig(conformal_exploration_prob=0.05))
    with pytest.raises(ValueError, match="include_prob > 0"):
        ks_unsel.step(
            decision_ts_ns=t10,
            conformal_loss=0.0,
            conformal_selected=False,
            conformal_include_prob=0.0,
            conformal_emit_ts_ns=t10,
            conformal_matured_ts_ns=t20,
        )
    assert len(ks_unsel._conf_pending) == 0

    # P0.5: Retained day 0 OUTSIDE final trimmed scored blocks (2..401) MUST NOT clear .20 latch!
    ks_p05 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    day0_id, _, _, _ = ks_p05.decide_conformal(0.9, decision_ts_ns=t0, session_id=0)
    for s in range(1, 402):
        ks_p05.step(
            decision_ts_ns=t0 + (s + 1) * NS_PER_DAY,
            conformal_emit_ts_ns=t0 + s * NS_PER_DAY,
            conformal_matured_ts_ns=t0 + (s + 1) * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ext_{s}",
        )
    t403 = t0 + 403 * NS_PER_DAY
    d_p05_latch = ks_p05.step(decision_ts_ns=t403, conformal_risk_ucb=0.20)
    assert d_p05_latch.gross_exposure_cap == 0.0
    ks_p05.deliver_conformal_outcome(
        decision_id=day0_id, matured_ts_ns=t403, loss=0.0, current_ts_ns=t403
    )
    # Day 0 is retained in _conf_session_aggs (402 entries) yet lies outside scored days 2..401!
    ks_p05.decide_conformal(0.9, decision_ts_ns=t403, session_id=403)
    d_p05_after = ks_p05.step(decision_ts_ns=t403)
    assert d_p05_after.conformal_risk_ucb == 0.20
    assert d_p05_after.gross_exposure_cap == 0.0 and d_p05_after.conformal_violation is True

    # P0.6: LRU eviction of caller session IDs CANNOT double-count 174 XNYS sessions into 348!
    xnys_closes = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2015, 1, 2), 700)
    ks_p06 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_session_market_id=MarketId.US_EQ,
            conformal_min_horizon_ns=1,
        )
    )
    for i in range(174):
        ts_i = int(xnys_closes[i])
        ks_p06.step(
            decision_ts_ns=ts_i + 1,
            conformal_emit_ts_ns=ts_i,
            conformal_matured_ts_ns=ts_i + 1,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=i,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"p06_orig_{i}",
        )
    # Emit 512 later genuine sessions to force _day_bucket_to_session LRU eviction
    t_future_mat = int(xnys_closes[699])
    for j in range(174, 174 + 512):
        ks_p06.decide_conformal(
            0.9,
            decision_ts_ns=int(xnys_closes[j]),
            session_id=j,
            min_matured_ts_ns=t_future_mat,
        )
    t_attack = int(xnys_closes[174 + 512])
    d_p06 = None
    for i in range(174):
        ts_i = int(xnys_closes[i])
        d_p06 = ks_p06.step(
            decision_ts_ns=t_attack + i,
            conformal_emit_ts_ns=ts_i,
            conformal_matured_ts_ns=ts_i + 1,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=174 + i,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"p06_dup_{i}",
        )
    assert d_p06 is not None
    assert len(ks_p06._conf_session_aggs) == 174
    assert d_p06.conformal_n_blocks <= 87
    assert d_p06.conformal_ready is False

    # P0.7 (Part A — Internal survival bias): 800 sessions × 2 selected IDs; settle loss=0 promptly,
    # delay loss=1 beyond audit tick -> conservative UCB > 0.50 & gross_exposure_cap == 0.0!
    ks_p07 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=400,
            conformal_max_block_rows=2,
            conformal_alpha=0.05,
            conformal_delta=0.05,
        )
    )
    delayed_ids: list[tuple[int, int]] = []
    for s in range(800):
        ts_s = t0 + s * NS_PER_DAY
        id_win, sel_w, _, _ = ks_p07.decide_conformal(0.95, decision_ts_ns=ts_s, session_id=s)
        id_lose, sel_l, _, _ = ks_p07.decide_conformal(
            0.95, decision_ts_ns=ts_s + 1_000, session_id=s
        )
        assert sel_w is True and sel_l is True
        ts_mat = ts_s + NS_PER_DAY
        delayed_ids.append((id_lose, ts_mat))
        # Deliver ONLY the winning trade on day s+1; withhold the losing trade!
        ks_p07.deliver_conformal_outcome(
            decision_id=id_win, matured_ts_ns=ts_mat, loss=0.0, current_ts_ns=ts_mat
        )
    t_audit = t0 + 800 * NS_PER_DAY
    d_p07 = ks_p07.step(decision_ts_ns=t_audit)
    assert d_p07.conformal_ready is True
    assert d_p07.conformal_risk_ucb is not None and d_p07.conformal_risk_ucb > 0.50
    assert d_p07.conformal_violation is True
    assert d_p07.gross_exposure_cap == 0.0

    # P0.7 (Part B — External feeds without completeness evidence NEVER certify safety!)
    ks_ext_unv = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    d_unv = None
    for s in range(360):
        d_unv = ks_ext_unv.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
        )
    assert d_unv is not None
    assert d_unv.conformal_ready is False
    assert d_unv.conformal_risk_ucb is None


def test_pass5a_p0_2_3_and_p1_1_and_p2_1_2_jepa_o2o_clocks_seal_schedule_and_numerics() -> None:
    """Pass 5A P0.2, P0.3, P1.1, P2.1, P2.2: O2O zero-leakage, empty seal, schedules & numerics."""
    opens_xnys, closes_xnys, _, _, _, d2i_xnys, _ = _load_exchange_session_schedule_ns("XNYS")
    us_pids2 = [US_STOCK_PID, US_STOCK_PID]

    # P0.2: June 15-19, 2015 XNYS O2O -> mutating Friday 20:00Z close gives 0.000e+00 drift!
    i_jun15 = d2i_xnys[dt.date(2015, 6, 15)]
    ts_jun15_19 = closes_xnys[i_jun15 : i_jun15 + 5].copy()
    op_jun15_19 = opens_xnys[i_jun15 : i_jun15 + 5].copy()
    open_px = np.array(
        [[100.0, 100.0], [100.5, 99.8], [101.0, 100.2], [101.5, 100.4], [102.0, 101.1]],
        dtype=np.float64,
    )
    ret_a = np.zeros((5, 2), dtype=np.float64)
    ret_a[:4] = np.array([[0.002, -0.001], [0.001, 0.002], [-0.001, 0.001], [0.003, -0.002]])
    ret_b = ret_a.copy()
    ret_b[4, :] = 0.10  # Mutate ONLY Friday 20:00Z close return 0.0 -> 0.10!

    tgt_a, _, _, te_a = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_jun15_19,
        panel_open_ts_ns=op_jun15_19,
        panel_open_prices=open_px,
        panel_returns=ret_a,
        context_indices=[2],  # Wednesday close
        context_window=3,
        horizon_slots=[HorizonId.H_O2O],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1d",
    )
    tgt_b, _, _, te_b = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_jun15_19,
        panel_open_ts_ns=op_jun15_19,
        panel_open_prices=open_px,
        panel_returns=ret_b,
        context_indices=[2],
        context_window=3,
        horizon_slots=[HorizonId.H_O2O],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1d",
    )
    assert int(te_a[0, 0].item()) == _ts_utc(2015, 6, 19, 13, 30)
    assert int(te_b[0, 0].item()) == int(te_a[0, 0].item())
    # Unsupported multi-bar heads MUST be honestly ERA_ABSENT (-1); tail head is FRESH!
    assert tgt_a.vol_presence_flags is not None
    assert tgt_a.rmt_presence_flags is not None
    assert tgt_a.flow_presence_flags is not None
    assert tgt_a.tail_presence_flags is not None
    assert int(tgt_a.vol_presence_flags[0, 0].item()) == ERA_ABSENT
    assert int(tgt_a.rmt_presence_flags[0, 0].item()) == ERA_ABSENT
    assert int(tgt_a.flow_presence_flags[0, 0].item()) == ERA_ABSENT
    assert int(tgt_a.tail_presence_flags[0, 0].item()) == int(EraTag.FRESH)
    assert_zero_drift_disabled(tgt_a.rv_jv_vrp_state, tgt_b.rv_jv_vrp_state, label="o2o_vol")
    assert_zero_drift_disabled(tgt_a.tail_shape_state, tgt_b.tail_shape_state, label="o2o_tail")
    # Partitioned producer MUST forward open clocks & open prices cleanly!
    part_o2o = produce_fm8_partitioned_physics_targets(
        panel_ts_ns=ts_jun15_19,
        panel_open_ts_ns=op_jun15_19,
        panel_open_prices=open_px,
        panel_returns=ret_a,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ],
        asset_instrument_types=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
        context_indices=[2],
        context_window=3,
        horizon_slots=[HorizonId.H_O2O],
        bar_frequency="1d",
    )
    assert int(part_o2o[US_STOCK_PID][3][0, 0].item()) == _ts_utc(2015, 6, 19, 13, 30)
    assert_zero_drift_disabled(
        part_o2o[US_STOCK_PID][0].tail_shape_state, tgt_a.tail_shape_state, label="part_o2o_tail"
    )

    # P0.3 (Part A): Public JEPA loss on empty (0,8) batch with scalar Mode A post-seal clocks &
    # enabled=False MUST raise SealViolationError BEFORE broadcasting to empty tensors!
    jepa_off = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, latent_dim=8, hidden_dim=16, enabled=False)
    )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        jepa_off.compute_pretraining_loss(
            context_x=torch.empty((0, 8), dtype=torch.float32),
            target_x=torch.empty((0, 1, 8), dtype=torch.float32),
            context_max_avail_ts_ns=torch.tensor(SEAL_CUTOFF_TS_NS, dtype=torch.int64),
            target_start_ts_ns=torch.tensor(SEAL_CUTOFF_TS_NS + 1, dtype=torch.int64),
            target_end_ts_ns=torch.empty((0, 1), dtype=torch.int64),
            horizon_slots=[HorizonId.H_1MIN],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.3 (Part B): Panel path validates clocks & seal BEFORE converting FP32 returns to FP64!
    class _TrapFP32Array:
        def __init__(self) -> None:
            self.read_called = False
            self._arr = np.zeros((4, 2), dtype=np.float32)

        def __array__(self, dtype=None, copy=None):  # type: ignore[no-untyped-def]
            if dtype is not None and np.dtype(dtype) == np.float64:
                self.read_called = True
                raise AssertionError("EAGER_FP64_CONVERSION_BEFORE_SEAL")
            return self._arr

    trap = _TrapFP32Array()
    ts_post_seal = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2024, 1, 2), 4)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_post_seal,
            panel_returns=trap,  # type: ignore[arg-type]
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids2,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    assert trap.read_called is False

    # P1.1 (Part A): Daily Thu bar timestamped at 13:30Z open MUST be rejected as premature!
    ts_bad_thu = closes_xnys[i_jun15 : i_jun15 + 4].copy()
    ts_bad_thu[3] = opens_xnys[i_jun15 + 3]  # Thu 13:30Z open instead of 20:00Z close!
    with pytest.raises(ValueError, match="PREMATURE_DAILY_CLOSE_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_bad_thu,
            panel_returns=np.zeros((4, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids2,
            bar_frequency="1d",
        )

    # P1.1 (Part B): Nov 22, 2023 close -> Nov 24 Black Friday 18:00Z early close = 210 1m bars!
    i_nov22 = d2i_xnys[dt.date(2023, 11, 22)]
    nov22_close = int(closes_xnys[i_nov22])
    nov24_open = int(opens_xnys[i_nov22 + 1])
    nov24_close = int(closes_xnys[i_nov22 + 1])
    min_ns = 60_000_000_000
    assert (nov24_close - nov24_open) // min_ns == 210
    ctx_1m = np.array([nov22_close - (19 - k) * min_ns for k in range(20)], dtype=np.int64)
    bf_1m = np.array([nov24_open + (k + 1) * min_ns for k in range(210)], dtype=np.int64)
    ts_bf = np.concatenate([ctx_1m, bf_1m])
    ret_bf = np.random.Generator(np.random.PCG64(77)).normal(0.0, 0.001, size=(ts_bf.size, 2))
    tgt_bf, _, _, te_bf = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_bf,
        panel_returns=ret_bf,
        context_indices=[19],
        context_window=20,
        horizon_slots=[HorizonId.H_1D],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1m",
    )
    assert int(te_bf[0, 0].item()) == nov24_close
    assert tgt_bf.vol_presence_flags is not None
    assert int(tgt_bf.vol_presence_flags[0, 0].item()) == int(EraTag.FRESH)
    assert tgt_bf.rv_jv_vrp_state is not None
    assert bool(torch.isfinite(tgt_bf.rv_jv_vrp_state).all().item())

    # P2.1: Flat 1e308 quantile curve with p_ruin=0.5, eps=1e-20 -> exact [0, 0, 0, 0]!
    q_flat = torch.full((1, 19), 1e308, dtype=torch.float64)
    s_flat = summarize_tail_shape_from_19q_fp64(
        q_flat, torch.tensor([0.5], dtype=torch.float64), eps=1e-20
    )
    assert bool(torch.isfinite(s_flat).all().item())
    assert_zero_drift_disabled(s_flat, torch.zeros((1, 4), dtype=torch.float64), label="flat_1e308")

    # P2.2: Batched (2,) XNYS clocks + horizon_slots=[0] + omitted end -> clean (2, 1) validation!
    c2 = torch.tensor(
        [_ts_utc(2015, 6, 15, 14, 30), _ts_utc(2015, 6, 16, 14, 30)], dtype=torch.int64
    )
    s2 = c2 + 1_000_000_000
    sep_out, e_out = validate_temporal_separation(
        c2,
        s2,
        horizon_slots=[HorizonId.H_1MIN],
        market_id=MarketId.US_EQ,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert tuple(sep_out.shape) == (2, 1)
    assert tuple(e_out.shape) == (2, 1)


def test_pass5a_p1_2_3_4_5_6_7_8_wwz_avl_turb_perm_moe_atomic_int64min_same_emit_and_collapse() -> (
    None
):
    """Pass 5A P1.2-P1.8: Heap rollback, AVL O(log N), perm-safe turb, atomic MoE, IDs, collapse."""
    t0 = TS_2015_MID

    # P1.2: 1,000 failed step(10) with inline WWZ [20, 30] + conformal_score=NaN -> 0 heap leak!
    ks_heap = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    for _ in range(1_000):
        with pytest.raises(ValueError, match="NON_FINITE"):
            ks_heap.step(
                decision_ts_ns=t0 + 10,
                realized_loss=0.0,
                var_loss=0.0,
                es_loss=1.0,
                bet_start_ts_ns=t0 + 20,
                bet_matured_ts_ns=t0 + 30,
                conformal_score=float("nan"),
            )
    assert len(ks_heap._edet_pending) == 0
    assert len(ks_heap._edet_pending_starts_heap) == 0
    assert len(ks_heap._edet_committed_tree) == 0

    # P1.3: 1,000 descending-start [2i, 2i+1] registrations use O(log N) AVL tree & block overlaps!
    ks_avl = RegimeShiftKillSwitch()
    for i in range(999, -1, -1):
        ks_avl.register_wwz26_forecast(
            bet_start_ts_ns=t0 + 2 * i + 2,
            bet_matured_ts_ns=t0 + 2 * i + 3,
            var_loss=0.0,
            es_loss=1.0,
            register_ts_ns=t0,
        )
    assert len(ks_avl._edet_committed_tree) == 1_000
    with pytest.raises(ValueError, match="OVERLAPPING_WWZ26_FORECAST_REJECTED"):
        ks_avl.register_wwz26_forecast(
            bet_start_ts_ns=t0 + 500,
            bet_matured_ts_ns=t0 + 502,
            var_loss=0.0,
            es_loss=1.0,
            register_ts_ns=t0,
        )

    # P1.4: Grouped 15x +1.7e308 then 15x -1.7e308 + query 0.0 -> exact D == 0.0 (zero stall!)
    for pol in ("raise", "abstain"):
        ks_grp = RegimeShiftKillSwitch(
            KillSwitchConfig(turb_window=30, turb_min_obs=30, nonfinite_policy=pol)
        )
        for k in range(30):
            val = 1.7e308 if k < 15 else -1.7e308
            ks_grp.step(
                decision_ts_ns=t0 + k * NS_PER_DAY,
                obs_vector=np.array([val], dtype=np.float64),
            )
        d_zero = ks_grp.step(
            decision_ts_ns=t0 + 30 * NS_PER_DAY,
            obs_vector=np.array([0.0], dtype=np.float64),
        )
        assert d_zero.turbulence_d == 0.0
        assert d_zero.nonfinite_failsafe_triggered is False
        d_ext = ks_grp.step(
            decision_ts_ns=t0 + 31 * NS_PER_DAY,
            obs_vector=np.array([1.7e308], dtype=np.float64),
        )
        assert d_ext.turbulence_d is not None and math.isfinite(d_ext.turbulence_d)
        assert d_ext.nonfinite_failsafe_triggered is False

    # P1.5: Failed nested strict loads NEVER mutate live routing history OR descendant weights!
    class _Wrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(8, 8)
            self.moe = OrthogonalRegimeMoERouter(
                OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8)
            )

    wrap = _Wrapper()
    with torch.no_grad():
        wrap.moe.w_out.weight.fill_(0.25)
    wrap.moe.update_historical_load_bias(
        [0.4, 0.3, 0.2, 0.1],
        completed_session_id=1,
        as_of_ts_ns=t0,
        fm8_partition_id=US_STOCK_PID,
    )
    orig_w_out = wrap.moe.w_out.weight.detach().clone()
    orig_bias, orig_loads = wrap.moe.lookup_causal_load_snapshot(
        decision_ts_ns=t0 + 1, fm8_partition_id=US_STOCK_PID
    )

    # Witness A: valid empty moe._extra_state + omitted moe.w_out.weight -> preserves BOTH!
    sd_a = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in wrap.state_dict().items()
    }
    sd_a["moe._extra_state"] = OrthogonalRegimeMoERouter.empty_extra_state()
    del sd_a["moe.w_out.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        wrap.load_state_dict(sd_a, strict=True)
    b_a, l_a = wrap.moe.lookup_causal_load_snapshot(
        decision_ts_ns=t0 + 1, fm8_partition_id=US_STOCK_PID
    )
    assert np.array_equal(b_a, orig_bias) and np.array_equal(l_a, orig_loads)
    assert torch.equal(wrap.moe.w_out.weight, orig_w_out)

    # Witness B: omitted moe._extra_state + replacement moe.w_out.weight -> preserves BOTH!
    sd_b = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in wrap.state_dict().items()
    }
    del sd_b["moe._extra_state"]
    sd_b["moe.w_out.weight"] = torch.full_like(orig_w_out, 9.0)
    with pytest.raises(RuntimeError, match="MISSING_MOE_EXTRA_STATE"):
        wrap.load_state_dict(sd_b, strict=True)
    b_b, l_b = wrap.moe.lookup_causal_load_snapshot(
        decision_ts_ns=t0 + 1, fm8_partition_id=US_STOCK_PID
    )
    assert np.array_equal(b_b, orig_bias) and np.array_equal(l_b, orig_loads)
    assert torch.equal(wrap.moe.w_out.weight, orig_w_out)

    # Witness C: load_state_dict_atomic preserves even sibling module weights on failure!
    orig_head = wrap.head.weight.detach().clone()
    sd_c = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in wrap.state_dict().items()
    }
    sd_c["head.weight"] = torch.full_like(orig_head, -3.0)
    del sd_c["moe.w_out.weight"]
    with pytest.raises(RuntimeError):
        load_state_dict_atomic(wrap, sd_c, strict=True)
    assert torch.equal(wrap.head.weight, orig_head)
    assert torch.equal(wrap.moe.w_out.weight, orig_w_out)

    # P1.6: Live MoE writer rejects completed_session_id=INT64_MIN before mutating history!
    moe_i64 = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
    with pytest.raises(ValueError, match="signed int64 range"):
        moe_i64.update_historical_load_bias(
            [0.25, 0.25, 0.25, 0.25],
            completed_session_id=INT64_MIN,
            as_of_ts_ns=t0,
            fm8_partition_id=US_STOCK_PID,
        )
    assert len(moe_i64._partition_bias_history) == 0

    # P1.7: Combined step(score=0.9, loss=1.0, selected=True, include_prob=1.0) omitting BOTH clocks
    # binds strictly to newly minted ID -> threshold moves to 0.5475 ONCE (never 0.595)!
    ks_p17 = RegimeShiftKillSwitch(
        KillSwitchConfig(conformal_alpha=0.05, conformal_step_size=0.05, conformal_seed=11)
    )
    d_p17_0 = ks_p17.step(
        decision_ts_ns=t0,
        conformal_score=0.9,
        conformal_loss=1.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
    )
    assert d_p17_0.conformal_decision_id is not None
    assert math.isclose(d_p17_0.conformal_online_threshold, 0.5, abs_tol=1e-12)
    t1 = t0 + NS_PER_DAY
    with pytest.raises(ValueError, match="Unknown or already-recorded"):
        ks_p17.deliver_conformal_outcome(
            decision_id=d_p17_0.conformal_decision_id,
            matured_ts_ns=t1,
            loss=1.0,
            current_ts_ns=t1,
        )
    d_p17_1 = ks_p17.step(decision_ts_ns=t1)
    assert math.isclose(d_p17_1.conformal_online_threshold, 0.5475, abs_tol=1e-12)

    # P1.8: Companion NaN under "abstain" MUST NOT suppress genuine routing collapse & reset!
    ks_p18 = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="abstain"))
    d_p18 = ks_p18.step(
        decision_ts_ns=t0,
        router_entropy_norm=0.0,
        turbulence_zscore=7.0,
        conformal_include_prob=float("nan"),
    )
    assert d_p18.nonfinite_failsafe_triggered is True
    assert d_p18.spurious_collapse_detected is True
    assert d_p18.request_fast_weight_reset is True


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    perm_seed=st.integers(min_value=0, max_value=10_000),
    scale_exp=st.sampled_from([-18, 0, 100, 308]),
    flat_sign=st.sampled_from([-1.0, 1.0]),
)
def test_pass5a_hypothesis_bug_to_property_suite(
    perm_seed: int,
    scale_exp: int,
    flat_sign: float,
) -> None:
    """Deterministic Hypothesis Bug-to-Property invariants for Pass 5A closures (#1694)."""
    t0 = TS_2015_MID
    rng = np.random.Generator(np.random.PCG64(perm_seed))
    mag = 1.7e308 if scale_exp == 308 else (10.0**scale_exp)

    # Property 1: Any permutation of 15x +mag and 15x -mag yields exact D == 0.0 on query 0.0!
    vals = np.array(([mag] * 15) + ([-mag] * 15), dtype=np.float64)
    rng.shuffle(vals)
    ks_p = RegimeShiftKillSwitch(KillSwitchConfig(turb_window=30, turb_min_obs=30))
    for k, v in enumerate(vals):
        ks_p.step(decision_ts_ns=t0 + k * NS_PER_DAY, obs_vector=np.array([float(v)]))
    d0 = ks_p.step(decision_ts_ns=t0 + 30 * NS_PER_DAY, obs_vector=np.array([0.0]))
    assert d0.turbulence_d == 0.0

    # Property 2: Flat 19Q curve at flat_sign * mag with p_ruin=0.5, eps=1e-20 -> exact zeros!
    q_f = torch.full((1, 19), flat_sign * mag, dtype=torch.float64)
    s_f = summarize_tail_shape_from_19q_fp64(
        q_f, torch.tensor([0.5], dtype=torch.float64), eps=1e-20
    )
    assert bool(torch.isfinite(s_f).all().item())
    assert float(s_f.abs().max().item()) == 0.0

    # Property 3: Arbitrary insertion order of 40 disjoint intervals into AVL tree blocks overlaps!
    order = list(range(40))
    rng.shuffle(order)
    ks_i = RegimeShiftKillSwitch()
    for idx in order:
        ks_i.register_wwz26_forecast(
            bet_start_ts_ns=t0 + 2 * idx + 2,
            bet_matured_ts_ns=t0 + 2 * idx + 3,
            var_loss=0.0,
            es_loss=1.0,
            register_ts_ns=t0,
        )
    assert len(ks_i._edet_committed_tree) == 40
    with pytest.raises(ValueError, match="OVERLAPPING_WWZ26_FORECAST_REJECTED"):
        ks_i.register_wwz26_forecast(
            bet_start_ts_ns=t0 + 2 * order[0] + 2,
            bet_matured_ts_ns=t0 + 2 * order[0] + 4,
            var_loss=0.0,
            es_loss=1.0,
            register_ts_ns=t0,
        )


# ---------------------------------------------------------------------------
# Group J: Pass 6A-B2 Exhaustive Closures (ALL 19 items: 8 P0 + 8 P1 + 3 P2)
# ---------------------------------------------------------------------------


def test_pass6a_p0_1_2_3_4_5_killswitch_replay_stale_cert_quarantine_overflow_and_hardstop() -> (
    None
):
    """Pass 6A P0.1–P0.5: Replay idempotency, emission refresh, ext quarantine, overflow, break."""
    t0 = TS_2015_MID

    # P0.1: Replaying 800 winning external rows CANNOT fill missing losing trades & certify 50%!
    ks_rep = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=400,
            conformal_max_block_rows=2,
            conformal_alpha=0.05,
            conformal_delta=0.05,
        )
    )
    for s in range(800):
        ts_e = t0 + s * NS_PER_DAY
        ts_m = ts_e + NS_PER_DAY
        ks_rep.step(
            decision_ts_ns=ts_m,
            conformal_emit_ts_ns=ts_e,
            conformal_matured_ts_ns=ts_m,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=2,
            conformal_session_expected_rows=2,
            conformal_external_decision_id=f"trade_{s}_win",
        )
    t_replay = t0 + 801 * NS_PER_DAY
    d_rep = None
    for s in range(800):
        ts_e = t0 + s * NS_PER_DAY
        ts_m = ts_e + NS_PER_DAY
        d_rep = ks_rep.step(
            decision_ts_ns=t_replay + s,
            conformal_emit_ts_ns=ts_e,
            conformal_matured_ts_ns=ts_m,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=2,
            conformal_session_expected_rows=2,
            conformal_external_decision_id=f"trade_{s}_win",
        )
    assert d_rep is not None
    assert d_rep.conformal_risk_ucb is not None and d_rep.conformal_risk_ucb > 0.50
    assert d_rep.conformal_violation is True
    assert d_rep.gross_exposure_cap == 0.0

    # Conflicting replay of same external_decision_id with different loss raises fail-closed!
    with pytest.raises(ValueError, match="CONFLICTING_EXTERNAL_DECISION_REPLAY"):
        ks_rep.step(
            decision_ts_ns=t_replay + 1_000,
            conformal_emit_ts_ns=t0 + 799 * NS_PER_DAY,
            conformal_matured_ts_ns=t0 + 800 * NS_PER_DAY,
            conformal_loss=1.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=799,
            conformal_session_expected_selected=2,
            conformal_session_expected_rows=2,
            conformal_external_decision_id="trade_799_win",
        )

    # Anonymous external rows WITHOUT conformal_external_decision_id NEVER certify even when
    # 400 clean blocks would otherwise yield EB UCB = 0.02157 < alpha = 0.05!
    ks_anon = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=400,
            conformal_max_block_rows=1,
            conformal_alpha=0.05,
            conformal_delta=0.05,
        )
    )
    d_anon = None
    for s in range(800):
        d_anon = ks_anon.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
        )
    assert d_anon is not None
    assert d_anon.conformal_ready is False and d_anon.conformal_risk_ucb is None

    # P0.2 (Part A): Emitting a 2nd selected internal ID in an already-settled session invalidates
    # the cached bound=1 certificate IMMEDIATELY (before maturity, including on empty ticks)!
    ks_p02 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_min_horizon_ns=1_000_000,
        )
    )
    for s in range(400):
        ts_s = t0 + s * NS_PER_DAY
        did, _, _, _ = ks_p02.decide_conformal(0.9, decision_ts_ns=ts_s, session_id=s)
        ks_p02.deliver_conformal_outcome(
            decision_id=did,
            matured_ts_ns=ts_s + 1_000_000,
            loss=0.0,
            current_ts_ns=ts_s + 1_000_000,
        )
    t_last = t0 + 399 * NS_PER_DAY + 2_000_000
    d_ok = ks_p02.step(decision_ts_ns=t_last)
    assert d_ok.conformal_ready is True and d_ok.gross_exposure_cap == 1.0
    # Emit a 2nd selected ID inside already-settled session 399 (maturing 1 hour later)!
    ks_p02.decide_conformal(
        0.9,
        decision_ts_ns=t_last + 1_000,
        session_id=399,
        min_matured_ts_ns=t_last + 3_600_000_000_000,
    )
    d_empty = ks_p02.step(decision_ts_ns=t_last + 2_000)
    assert d_empty.conformal_ready is False
    assert d_empty.conformal_risk_ucb == 1.0
    assert d_empty.gross_exposure_cap == 0.0

    # P0.2 (Part B): Split quarantine under "abstain" refreshes certificate on next empty tick!
    ks_sq = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_min_horizon_ns=1_000_000,
            nonfinite_policy="abstain",
        )
    )
    for s in range(360):
        ts_s = t0 + s * NS_PER_DAY
        did, _, _, _ = ks_sq.decide_conformal(0.9, decision_ts_ns=ts_s, session_id=s)
        ks_sq.deliver_conformal_outcome(
            decision_id=did,
            matured_ts_ns=ts_s + 1_000_000,
            loss=0.0,
            current_ts_ns=ts_s + 1_000_000,
        )
    d_sq0 = ks_sq.step(decision_ts_ns=t0 + 360 * NS_PER_DAY)
    assert d_sq0.conformal_ready is True and d_sq0.gross_exposure_cap == 1.0
    for s in range(361, 411):
        ts_s = t0 + s * NS_PER_DAY
        did, _, _, _ = ks_sq.decide_conformal(0.9, decision_ts_ns=ts_s, session_id=s)
        ks_sq.deliver_conformal_outcome(
            decision_id=did,
            matured_ts_ns=ts_s + 1_000_000,
            loss=float("nan"),
            current_ts_ns=ts_s + 1_000_000,
        )
    # Next tick (after clearing split quarantine flag) MUST reflect the 50 unit losses!
    ks_sq.step(decision_ts_ns=t0 + 412 * NS_PER_DAY)
    d_sq_after = ks_sq.step(decision_ts_ns=t0 + 413 * NS_PER_DAY)
    assert d_sq_after.conformal_violation is True
    assert d_sq_after.gross_exposure_cap == 0.0

    # P0.3: Under "abstain", 400 new external sessions delivering matured NaN MUST NOT vanish &
    # restore old 200-block certificate / full exposure!
    ks_p03 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            nonfinite_policy="abstain",
        )
    )
    for s in range(400):
        ks_p03.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"c_{s}",
        )
    for s in range(400, 800):
        d_nan = ks_p03.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=float("nan"),
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"q_{s}",
        )
        assert d_nan.nonfinite_failsafe_triggered is True
    d_p03_empty = ks_p03.step(decision_ts_ns=t0 + 801 * NS_PER_DAY)
    assert d_p03_empty.conformal_risk_ucb == 1.0
    assert d_p03_empty.conformal_violation is True
    assert d_p03_empty.gross_exposure_cap == 0.0

    # P0.4 (Part A — Warm-up): 2 matured rows in 1 session with bound=1 invalidates IMMEDIATELY!
    ks_warm = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    ks_warm.step(
        decision_ts_ns=t0,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=0,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="w0",
    )
    d_warm_exc = ks_warm.step(
        decision_ts_ns=t0 + 1_000,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=0,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="w1",
    )
    assert d_warm_exc.conformal_ready is False
    assert d_warm_exc.conformal_risk_ucb == 1.0
    assert d_warm_exc.gross_exposure_cap == 0.0
    assert d_warm_exc.ttt_lr_scale == 0.0

    # P0.4 (Part B — INT64_MAX overflow): 1 internal + delayed external expected_rows=INT64_MAX
    # compares pure Python int cleanly (no OverflowError, no queue wedge!)
    ks_i64 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    for s in range(348):
        ks_i64.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"i64_{s}",
        )
    t348 = t0 + 348 * NS_PER_DAY
    t349 = t0 + 349 * NS_PER_DAY
    did_348, _, _, _ = ks_i64.decide_conformal(0.9, decision_ts_ns=t348, session_id=348)
    ks_i64.deliver_conformal_outcome(
        decision_id=did_348, matured_ts_ns=t349, loss=0.0, current_ts_ns=t349
    )
    # Queue delayed external row with expected_rows=INT64_MAX (sum 1 + (2**63-1) == 2**63!)
    ks_i64.step(
        decision_ts_ns=t349,
        conformal_emit_ts_ns=t348,
        conformal_matured_ts_ns=t349 + NS_PER_DAY,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=348,
        conformal_session_expected_selected=1,
        conformal_session_expected_rows=INT64_MAX,
        conformal_external_decision_id="huge_ext_row",
    )
    d_i64_mat = ks_i64.step(decision_ts_ns=t349 + NS_PER_DAY)
    assert d_i64_mat.conformal_ready is False
    assert d_i64_mat.conformal_risk_ucb == 1.0
    assert d_i64_mat.gross_exposure_cap == 0.0
    assert d_i64_mat.n_pending_immature == 0
    d_i64_next = ks_i64.step(decision_ts_ns=t349 + 2 * NS_PER_DAY)
    assert d_i64_next.gross_exposure_cap == 0.0

    # P0.5: Explicit certificate invalidation MUST hard-stop even when conformal_break_margin=10!
    ks_m10 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_break_margin=10.0,
            hard_gross_floor_min=0.0,
        )
    )
    for s in range(347):
        ks_m10.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"m10_{s}",
        )
    ks_m10.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="m10_347a",
    )
    d_m10 = ks_m10.step(
        decision_ts_ns=t0 + 347 * NS_PER_DAY + 1_000,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=347,
        conformal_session_expected_selected=2,
        conformal_external_decision_id="m10_347b",
    )
    assert d_m10.conformal_ready is False
    assert d_m10.s_conf == 1.0
    assert d_m10.gross_exposure_cap == 0.0
    assert d_m10.ttt_lr_scale == 0.0
    assert d_m10.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN


def test_pass6a_p0_6_7_8_and_p1_1_5_6_7_8_and_p2_1_2_3_jepa_crypto_o2o_seal_iv_and_numerics() -> (
    None
):
    """Pass 6A P0.6–P0.8, P1.1/5/6/7/8 & P2.1–P2.3: Crypto O2O, Mode A preflight, IV & numerics."""
    opens_xnys, closes_xnys, _, _, _, d2i_xnys, _ = _load_exchange_session_schedule_ns("XNYS")
    us_pids2 = [US_STOCK_PID, US_STOCK_PID]
    crypto_pids2 = [CRYPTO_SPOT_PID, CRYPTO_SPOT_PID]

    # P0.6: Crypto daily H_O2O MUST bind open clocks to their UTC session day & reject spoof!
    ts_c = np.array(
        [
            _ts_utc(2023, 12, 28, 23, 59),
            _ts_utc(2023, 12, 29, 23, 59),
            _ts_utc(2023, 12, 30, 23, 59),
            _ts_utc(2023, 12, 31, 23, 59),
            _ts_utc(2024, 1, 1, 23, 59),
        ],
        dtype=np.int64,
    )
    op_spoof = np.array(
        [
            _ts_utc(2023, 12, 28, 0, 0),
            _ts_utc(2023, 12, 29, 0, 0),
            _ts_utc(2023, 12, 30, 0, 0),
            _ts_utc(2023, 12, 31, 0, 0),
            _ts_utc(2023, 12, 31, 0, 0) + 1,  # Spoofed Dec 31 + 1ns on Jan 1 row!
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="H_O2O_CRYPTO_OPEN_SESSION_MISMATCH"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_c,
            panel_open_ts_ns=op_spoof,
            panel_open_prices=np.full((5, 2), 100.0, dtype=np.float64),
            panel_returns=np.zeros((5, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_O2O],
            market_id=MarketId.CRYPTO_24X7,
            instrument_type=InstrumentType.CRYPTO_SPOT,
            asset_fm8_partition_ids=crypto_pids2,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # Honest Jan 1 00:00Z open MUST trigger Mode A SealViolationError!
    op_honest = op_spoof.copy()
    op_honest[4] = _ts_utc(2024, 1, 1, 0, 0)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_c,
            panel_open_ts_ns=op_honest,
            panel_open_prices=np.full((5, 2), 100.0, dtype=np.float64),
            panel_returns=np.zeros((5, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_O2O],
            market_id=MarketId.CRYPTO_24X7,
            instrument_type=InstrumentType.CRYPTO_SPOT,
            asset_fm8_partition_ids=crypto_pids2,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.7 (Part A): Disabled empty batch with Dec 29 XNYS start, H_1D, omitted end -> SealError!
    i_dec29 = d2i_xnys[dt.date(2023, 12, 29)]
    dec29_close = int(closes_xnys[i_dec29])
    jepa_off = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, latent_dim=8, hidden_dim=16, enabled=False)
    )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        jepa_off.compute_pretraining_loss(
            context_x=torch.empty((0, 8), dtype=torch.float32),
            target_x=torch.empty((0, 1, 8), dtype=torch.float32),
            context_max_avail_ts_ns=torch.tensor(dec29_close - NS_PER_DAY, dtype=torch.int64),
            target_start_ts_ns=torch.tensor(dec29_close, dtype=torch.int64),
            target_end_ts_ns=None,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.7 (Part B): Nonempty daily panel with NaN in pre-seal context + post-seal target ->
    # SealViolationError MUST fire BEFORE context data conversion!
    ts_cross = closes_xnys[i_dec29 - 2 : i_dec29 + 2].copy()  # Dec 27, 28, 29, Jan 2
    ret_nan_ctx = np.zeros((4, 2), dtype=np.float32)
    ret_nan_ctx[0, 0] = np.float32("nan")
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_cross,
            panel_returns=ret_nan_ctx,
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=us_pids2,
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.7 (Part C) / Pass 7A P0.4: Non-tautological lazy sentinel verifies read_called==True on
    # a valid pre-seal run AND read_called==False when Mode A seal rejects!
    class _LazyReadSentinelPanel:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype
            self.read_called = False

        def __getitem__(self, item: object) -> np.ndarray:
            self.read_called = True
            return self._data[item]  # type: ignore[index]

    ts_pre_ok = closes_xnys[i_dec29 - 6 : i_dec29 - 2].copy()
    sentinel_ok = _LazyReadSentinelPanel(np.zeros((4, 2), dtype=np.float32))
    produce_fm8_partitioned_physics_targets(
        panel_ts_ns=ts_pre_ok,
        panel_returns=sentinel_ok,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ],
        asset_instrument_types=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
        context_indices=[2],
        context_window=3,
        horizon_slots=[HorizonId.H_1D],
        bar_frequency="1d",
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert sentinel_ok.read_called is True

    trap_part = _LazyReadSentinelPanel(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_fm8_partitioned_physics_targets(
            panel_ts_ns=ts_cross,
            panel_returns=trap_part,
            asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ],
            asset_instrument_types=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )
    assert trap_part.read_called is False

    # P0.8: Shared 1-D implied_var with distinct XNYS/XSHG clocks rejected without avail clocks,
    # and strictly causal (0.000e+00 US->CN leak!) when paired with implied_var_avail_ts_ns!
    t_iv = 12
    ts_us_iv = _make_exchange_daily_closes_ns(MarketId.US_EQ, _ts_utc(2015, 7, 6), t_iv)
    ts_cn_iv = _make_exchange_daily_closes_ns(MarketId.CN_A, _ts_utc(2015, 7, 6), t_iv)
    rng_iv = np.random.Generator(np.random.PCG64(42))
    ret_iv = rng_iv.normal(0.0, 0.01, size=(t_iv, 4))
    shared_iv_a = np.full(t_iv, 0.04, dtype=np.float64)
    with pytest.raises(ValueError, match="SHARED_IMPLIED_VAR_CLOCK_MISMATCH"):
        produce_fm8_partitioned_physics_targets(
            panel_ts_ns={US_STOCK_PID: ts_us_iv, CN_STOCK_PID: ts_cn_iv},
            panel_returns=ret_iv,
            asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
            asset_instrument_types=[
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_CN,
                InstrumentType.SINGLE_STOCK_CN,
            ],
            context_indices=[5],
            context_window=4,
            horizon_slots=[HorizonId.H_7D],
            bar_frequency="1d",
            implied_var=shared_iv_a,
        )
    # With explicit US-close availability clocks (shifted by 1 prior US print so day 0 has a prior
    # print), mutating the final 20:00Z US print produces 0.000e+00 drift on CN 07:00Z VRP!
    iv_avail = np.concatenate([[int(ts_cn_iv[0]) - NS_PER_DAY], ts_us_iv])
    iv_vals_a = np.full(t_iv + 1, 0.04, dtype=np.float64)
    iv_vals_b = iv_vals_a.copy()
    iv_vals_b[-1] += 0.10  # Mutate final 20:00Z US print!
    p_iv_a = produce_fm8_partitioned_physics_targets(
        panel_ts_ns={US_STOCK_PID: ts_us_iv, CN_STOCK_PID: ts_cn_iv},
        panel_returns=ret_iv,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        asset_instrument_types=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        context_indices=[5],
        context_window=4,
        horizon_slots=[HorizonId.H_7D],
        bar_frequency="1d",
        implied_var=iv_vals_a,
        implied_var_avail_ts_ns=iv_avail,
    )
    p_iv_b = produce_fm8_partitioned_physics_targets(
        panel_ts_ns={US_STOCK_PID: ts_us_iv, CN_STOCK_PID: ts_cn_iv},
        panel_returns=ret_iv,
        asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        asset_instrument_types=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        context_indices=[5],
        context_window=4,
        horizon_slots=[HorizonId.H_7D],
        bar_frequency="1d",
        implied_var=iv_vals_b,
        implied_var_avail_ts_ns=iv_avail,
    )
    assert p_iv_a[CN_STOCK_PID][0].rv_jv_vrp_state is not None
    assert p_iv_b[CN_STOCK_PID][0].rv_jv_vrp_state is not None
    assert_zero_drift_disabled(
        p_iv_a[CN_STOCK_PID][0].rv_jv_vrp_state,
        p_iv_b[CN_STOCK_PID][0].rv_jv_vrp_state,
        label="cn_vrp_zero_us_close_iv_leak",
    )

    # P1.1: Daily XSHG context crossing inception (Dec 17-18, 1990) MUST be rejected!
    ts_pre_cn = np.array(
        [
            _ts_utc(1990, 12, 17, 7, 0),
            _ts_utc(1990, 12, 18, 7, 0),
            _ts_utc(1990, 12, 19, 7, 0),
            _ts_utc(1990, 12, 20, 7, 0),
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="PRE_INCEPTION_EXCHANGE_BAR_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_pre_cn,
            panel_returns=np.zeros((4, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.CN_A,
            instrument_type=InstrumentType.SINGLE_STOCK_CN,
            asset_fm8_partition_ids=[CN_STOCK_PID, CN_STOCK_PID],
            bar_frequency="1d",
        )

    # P1.5: Crypto daily validation binds to EACH sample's ci (rejects gap at ci=2 with [2, 6]!)
    day_offsets = [0, 1, 2, 4, 5, 6, 7, 8]
    ts_gap = np.array([TS_2015_MID + d * NS_PER_DAY for d in day_offsets], dtype=np.int64)
    with pytest.raises(ValueError, match="MISSING_EXCHANGE_SESSION_BAR"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_gap,
            panel_returns=np.zeros((len(day_offsets), 2), dtype=np.float64),
            context_indices=[2, 6],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.CRYPTO_24X7,
            instrument_type=InstrumentType.CRYPTO_SPOT,
            asset_fm8_partition_ids=crypto_pids2,
            bar_frequency="1d",
        )

    # P1.6: Complete right-labelled XNYS 1m panel with [H_1D, H_O2O] keeps H_1D FRESH & H_O2O honest
    i_jun17 = d2i_xnys[dt.date(2015, 6, 17)]  # Wed
    min_ns = 60_000_000_000
    wed_close = int(closes_xnys[i_jun17])
    thu_open = int(opens_xnys[i_jun17 + 1])
    thu_close = int(closes_xnys[i_jun17 + 1])
    fri_open = int(opens_xnys[i_jun17 + 2])
    fri_close = int(closes_xnys[i_jun17 + 2])
    n_thu = (thu_close - thu_open) // min_ns
    n_fri = (fri_close - fri_open) // min_ns
    ts_1m_o2o = np.concatenate(
        [
            np.array([wed_close - (9 - k) * min_ns for k in range(10)], dtype=np.int64),
            np.array([thu_open + (k + 1) * min_ns for k in range(n_thu)], dtype=np.int64),
            np.array([fri_open + (k + 1) * min_ns for k in range(n_fri)], dtype=np.int64),
        ]
    )
    ret_1m_o2o = np.random.Generator(np.random.PCG64(99)).normal(
        0.0, 0.001, size=(ts_1m_o2o.size, 2)
    )
    # Without open prices: H_1D is FRESH, H_O2O is ERA_ABSENT (never crashes!)
    tgt_1m_no_op, _, _, _ = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_1m_o2o,
        panel_returns=ret_1m_o2o,
        context_indices=[9],
        context_window=10,
        horizon_slots=[HorizonId.H_1D, HorizonId.H_O2O],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1m",
    )
    assert tgt_1m_no_op.vol_presence_flags is not None
    assert tgt_1m_no_op.tail_presence_flags is not None
    assert int(tgt_1m_no_op.vol_presence_flags[0, 0].item()) == int(EraTag.FRESH)
    assert int(tgt_1m_no_op.tail_presence_flags[0, 1].item()) == ERA_ABSENT
    # With open clocks + open prices: BOTH H_1D AND H_O2O (tail) are FRESH!
    tgt_1m_op, _, _, te_1m_op = produce_market_physics_targets_from_panel(
        panel_ts_ns=ts_1m_o2o,
        panel_returns=ret_1m_o2o,
        panel_open_ts_ns=np.array([thu_open, fri_open], dtype=np.int64),
        panel_open_prices=np.array([[100.0, 100.0], [101.0, 99.0]], dtype=np.float64),
        context_indices=[9],
        context_window=10,
        horizon_slots=[HorizonId.H_1D, HorizonId.H_O2O],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1m",
    )
    assert tgt_1m_op.tail_presence_flags is not None
    assert int(tgt_1m_op.tail_presence_flags[0, 1].item()) == int(EraTag.FRESH)
    assert int(te_1m_op[0, 1].item()) == fri_open

    # P1.7: JEPA supervised Huber gradients MUST have 0.000e+00 drift when CN rows are appended!
    pred_us = torch.full((1, 1, 4), 2.0, dtype=torch.float64, requires_grad=True)
    tgt_us = torch.zeros((1, 1, 4), dtype=torch.float64)
    loss_us, _ = MarketPhysicsJEPA._masked_huber_fp64(
        pred_us,
        tgt_us,
        torch.ones((1, 1), dtype=torch.bool),
        beta=1.0,
        name="tail",
        fm8_partition_ids=torch.tensor([[US_STOCK_PID]], dtype=torch.int64),
    )
    loss_us.backward()
    assert pred_us.grad is not None
    assert torch.allclose(pred_us.grad, torch.full((1, 1, 4), 0.25, dtype=torch.float64))

    pred_mix = (
        torch.cat(
            [
                torch.full((1, 1, 4), 2.0, dtype=torch.float64),
                torch.zeros((1, 1, 4), dtype=torch.float64),
            ],
            dim=0,
        )
        .detach()
        .requires_grad_(True)
    )
    tgt_mix = torch.zeros((2, 1, 4), dtype=torch.float64)
    loss_mix, _ = MarketPhysicsJEPA._masked_huber_fp64(
        pred_mix,
        tgt_mix,
        torch.ones((2, 1), dtype=torch.bool),
        beta=1.0,
        name="tail",
        fm8_partition_ids=torch.tensor([[US_STOCK_PID], [CN_STOCK_PID]], dtype=torch.int64),
    )
    loss_mix.backward()
    assert pred_mix.grad is not None
    assert_zero_drift_disabled(pred_mix.grad[:1], pred_us.grad, label="jepa_huber_us_cn_isolation")

    # P1.8: Public VICReg helper on D=1 [-1e308, +1e308] and D=2 extreme orthogonal/mixed scales!
    z_ext = torch.tensor([[-1e308], [1e308]], dtype=torch.float64, requires_grad=True)
    vic_ext = vicreg_anticollapse_loss_fp64(z_ext, allow_unkeyed_single_partition=True)
    assert math.isclose(
        float(vic_ext.mean_feature_std.item()), 1.4142135623730951e308, rel_tol=1e-12
    )
    assert float(vic_ext.variance_loss.item()) == 0.0
    assert float(vic_ext.covariance_loss.item()) == 0.0
    assert float(vic_ext.total_anticollapse_loss.item()) == 0.0
    vic_ext.total_anticollapse_loss.backward()
    assert z_ext.grad is not None and bool(torch.isfinite(z_ext.grad).all().item())

    z_ext2_zero = torch.tensor(
        [[-1e308, 1e308], [1e308, 1e308]], dtype=torch.float64, requires_grad=True
    )
    vic_ext2_zero = vicreg_anticollapse_loss_fp64(z_ext2_zero, allow_unkeyed_single_partition=True)
    assert float(vic_ext2_zero.covariance_loss.item()) == 0.0
    assert math.isfinite(float(vic_ext2_zero.mean_feature_std.item()))
    vic_ext2_zero.total_anticollapse_loss.backward()
    assert z_ext2_zero.grad is not None and bool(torch.isfinite(z_ext2_zero.grad).all().item())

    z_ext2 = torch.tensor(
        [[-1e200, 1e-200], [1e200, -1e-200]], dtype=torch.float64, requires_grad=True
    )
    vic_ext2 = vicreg_anticollapse_loss_fp64(z_ext2, allow_unkeyed_single_partition=True)
    assert math.isclose(float(vic_ext2.max_offdiag_cov_abs.item()), 2.0, rel_tol=1e-12)
    assert math.isclose(float(vic_ext2.covariance_loss.item()), 4.0, rel_tol=1e-12)
    assert math.isfinite(float(vic_ext2.mean_feature_std.item()))
    vic_ext2.total_anticollapse_loss.backward()
    assert z_ext2.grad is not None and bool(torch.isfinite(z_ext2.grad).all().item())

    # P2.1: Exact 19Q denominator mantissa/exponent + log-difference ruin logit!
    q_p21 = torch.full((1, 19), float(2**1023), dtype=torch.float64)
    q_p21[0, 17] = float(2**1023 + 2**971)  # q97.5
    q_p21[0, 18] = float(2**1023 + 2**971)  # q99
    s_p21 = summarize_tail_shape_from_19q_fp64(
        q_p21, torch.tensor([0.5], dtype=torch.float64), eps=3.0 * (2.0**-54)
    )
    expected_kurt_p21 = math.ldexp(0.5 / 0.75, 1024)  # exact 2**1025 / 3 = 1.1984620899082105e308
    assert math.isclose(float(s_p21[0, 1].item()), expected_kurt_p21, rel_tol=1e-15)
    s_rl = summarize_tail_shape_from_19q_fp64(
        torch.zeros((1, 19), dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        eps=1e-310,
    )
    assert math.isclose(float(s_rl[0, 3].item()), 713.8013788281541, rel_tol=1e-12)

    # P2.2: Single-horizon promotion uniform across explicit (2,1) end AND B=1 omitted end!
    c2 = torch.tensor(
        [_ts_utc(2015, 6, 15, 14, 30), _ts_utc(2015, 6, 16, 14, 30)], dtype=torch.int64
    )
    s2 = c2 + 1_000_000_000
    e21 = (s2 + 60_000_000_000).unsqueeze(-1)
    sep21, e21_out = validate_temporal_separation(
        c2, s2, target_end_ts_ns=e21, horizon_slots=[HorizonId.H_1MIN]
    )
    assert tuple(sep21.shape) == (2, 1) and tuple(e21_out.shape) == (2, 1)
    c1 = c2[:1]
    s1 = s2[:1]
    sep11, e11_out = validate_temporal_separation(
        c1,
        s1,
        horizon_slots=[HorizonId.H_1MIN],
        market_id=MarketId.US_EQ,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert tuple(sep11.shape) == (1, 1) and tuple(e11_out.shape) == (1, 1)

    # P2.3: Extreme positive open prices (1e-300 -> 1e300) compute finite O2O log return!
    i_jun15 = d2i_xnys[dt.date(2015, 6, 15)]
    op_px_ext = np.full((5, 2), 100.0, dtype=np.float64)
    op_px_ext[3, :] = 1e-300
    op_px_ext[4, :] = 1e300
    tgt_ext_op, _, _, _ = produce_market_physics_targets_from_panel(
        panel_ts_ns=closes_xnys[i_jun15 : i_jun15 + 5].copy(),
        panel_open_ts_ns=opens_xnys[i_jun15 : i_jun15 + 5].copy(),
        panel_open_prices=op_px_ext,
        panel_returns=np.zeros((5, 2), dtype=np.float64),
        context_indices=[2],
        context_window=3,
        horizon_slots=[HorizonId.H_O2O],
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        asset_fm8_partition_ids=us_pids2,
        bar_frequency="1d",
    )
    assert tgt_ext_op.tail_presence_flags is not None
    assert tgt_ext_op.tail_shape_state is not None
    assert int(tgt_ext_op.tail_presence_flags[0, 0].item()) == int(EraTag.FRESH)
    assert bool(torch.isfinite(tgt_ext_op.tail_shape_state).all().item())


def test_pass6a_p1_2_3_4_wwz_heap_dedup_turb_tiny_shrink_and_fresh_moe_assign() -> None:
    """Pass 6A P1.2–P1.4: WWZ start-heap dedup, tiny-shrink turbulence, fresh MoE & assign."""
    t0 = TS_2015_MID

    # P1.2: 1 valid + 1,000 invalid disjoint inline bets drained under "raise" -> exact 1 entry!
    ks_dedup = RegimeShiftKillSwitch(KillSwitchConfig(nonfinite_policy="raise"))
    ks_dedup.step(
        decision_ts_ns=t0,
        realized_loss=0.0,
        var_loss=0.0,
        es_loss=1.0,
        bet_start_ts_ns=t0 + 2,
        bet_matured_ts_ns=t0 + 3,
    )
    for k in range(1, 1_001):
        ks_dedup.step(
            decision_ts_ns=t0,
            realized_loss=float("nan"),
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=t0 + 2 * k + 2,
            bet_matured_ts_ns=t0 + 2 * k + 3,
        )
    t_drain = t0 + 5_000
    for _ in range(1_000):
        with pytest.raises(ValueError, match="NON_FINITE_KILLSWITCH_INPUT"):
            ks_dedup.step(decision_ts_ns=t_drain)
    assert len(ks_dedup._edet_pending) == 1
    assert len(ks_dedup._edet_pending_starts_heap) == 1
    d_final = ks_dedup.step(decision_ts_ns=t_drain)
    assert d_final.n_pending_immature == 0
    assert len(ks_dedup._edet_pending_starts_heap) == 0

    # P1.3: 30x [±1.7e308, 0] with turb_shrinkage=2**-1074 & turb_eig_floor=1e-40 -> D == 0.0!
    ks_tiny = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=2.0**-1074,
            turb_eig_floor=1e-40,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        s_val = 1.7e308 if (k < 15) else -1.7e308
        ks_tiny.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([s_val, 0.0], dtype=np.float64),
        )
    d_tiny = ks_tiny.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([0.0, 0.0], dtype=np.float64),
    )
    assert d_tiny.turbulence_d == 0.0
    assert d_tiny.nonfinite_failsafe_triggered is False

    # P1.4 (Part A): Fresh nested MoE router with omitted _extra_state + replacement w_out ->
    # strict=True raises BEFORE mutating w_out!
    class _FreshWrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(8, 8)
            self.moe = OrthogonalRegimeMoERouter(
                OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8)
            )

    fw = _FreshWrap()
    orig_w = fw.moe.w_out.weight.detach().clone()
    sd_fresh = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in fw.state_dict().items()
    }
    del sd_fresh["moe._extra_state"]
    sd_fresh["moe.w_out.weight"] = torch.ones_like(orig_w)
    with pytest.raises(RuntimeError, match="MISSING_MOE_EXTRA_STATE"):
        fw.load_state_dict(sd_fresh, strict=True)
    assert torch.equal(fw.moe.w_out.weight, orig_w)

    # P1.4 (Part B): load_state_dict_atomic(..., assign=True) restores exact FP32 sibling binding!
    orig_head_param = fw.head.weight
    orig_head_vals = fw.head.weight.detach().clone()
    assert orig_head_param.dtype == torch.float32
    sd_assign = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in fw.state_dict().items()
    }
    sd_assign["head.weight"] = torch.full((8, 8), 5.0, dtype=torch.float64)
    del sd_assign["moe.w_out.weight"]
    with pytest.raises(RuntimeError):
        load_state_dict_atomic(fw, sd_assign, strict=True, assign=True)
    assert fw.head.weight is orig_head_param
    assert fw.head.weight.dtype == torch.float32
    assert torch.equal(fw.head.weight, orig_head_vals)


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    eps_mult=st.integers(min_value=3, max_value=15),
    ruin_exp=st.integers(min_value=10, max_value=310),
    shrink_exp=st.sampled_from([20, 200, 600, 1074]),
    n_replays=st.integers(min_value=1, max_value=4),
)
def test_pass6a_hypothesis_bug_to_property_suite(
    eps_mult: int,
    ruin_exp: int,
    shrink_exp: int,
    n_replays: int,
) -> None:
    """Deterministic Hypothesis Bug-to-Property invariants for Pass 6A closures (#1694)."""
    # Property 1: Exact 19Q denominator mantissa/exponent at 2**1023 + 2**971 (eps_mult >= 3)!
    eps_val = float(eps_mult) * (2.0**-54)
    q = torch.full((1, 19), float(2**1023), dtype=torch.float64)
    q[0, 17] = float(2**1023 + 2**971)
    q[0, 18] = float(2**1023 + 2**971)
    s = summarize_tail_shape_from_19q_fp64(q, torch.tensor([0.5], dtype=torch.float64), eps=eps_val)
    expected_kurt = math.ldexp(1.0 / float(eps_mult), 971 + 54)
    assert math.isclose(float(s[0, 1].item()), expected_kurt, rel_tol=1e-14)

    # Property 2: Finite ruin logit at p_ruin=1.0 across eps in [1e-310, 1e-10]!
    eps_rl = 10.0 ** (-ruin_exp)
    s_rl = summarize_tail_shape_from_19q_fp64(
        torch.zeros((1, 19), dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        eps=eps_rl,
    )
    assert math.isfinite(float(s_rl[0, 3].item()))
    expected_rl = math.log1p(eps_rl) - math.log(eps_rl)
    assert math.isclose(float(s_rl[0, 3].item()), expected_rl, rel_tol=1e-14)

    # Property 3: Turbulence [±1.7e308, 0] with shrink=2**-shrink_exp yields exact D == 0.0!
    t0 = TS_2015_MID
    ks_t = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=2.0 ** (-shrink_exp),
            turb_eig_floor=1e-40,
        )
    )
    for k in range(30):
        ks_t.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([1.7e308 if k < 15 else -1.7e308, 0.0], dtype=np.float64),
        )
    d_z = ks_t.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY, obs_vector=np.array([0.0, 0.0], dtype=np.float64)
    )
    assert d_z.turbulence_d == 0.0

    # Property 4: Replaying same external trade ID N times NEVER inflates n_ext_selected!
    ks_r = RegimeShiftKillSwitch()
    for r in range(n_replays + 1):
        ks_r.step(
            decision_ts_ns=t0 + NS_PER_DAY + r,
            conformal_emit_ts_ns=t0,
            conformal_matured_ts_ns=t0 + NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=0,
            conformal_session_expected_selected=2,
            conformal_external_decision_id="only_winner",
        )
    agg0 = next(iter(ks_r._conf_session_aggs.values()))
    assert agg0.n_ext_selected == 1 and agg0.n_rows == 1


# ===========================================================================
# GROUP K: PASS 7A-B2 CLOSURE TESTS (ALL 6 P0 + 4 P1 + 6 P2 + HYPOTHESIS)
# ===========================================================================


def test_pass7a_p0_1_5_6_and_p1_1_2_and_p2_6_killswitch_moe_hardening() -> None:
    """Pass 7A P0.1/5/6, P1.1/2 & P2.6: Non-finite pi, margin=10 hardstop, rows, collinear, MoE."""
    t0 = TS_2015_MID

    # P0.1: Non-finite conformal_include_prob (NaN/+Inf) under "abstain" MUST retain declared
    # external sessions with conservative unit loss 1.0 (NEVER restore older clean certificate!).
    ks_pi = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            nonfinite_policy="abstain",
        )
    )
    for s in range(400):
        ks_pi.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"clean_{s}",
        )
    for s in range(401, 801):
        ks_pi.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=1.0,
            conformal_selected=True,
            conformal_include_prob=float("nan") if (s % 2 == 0) else float("inf"),
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_session_expected_rows=1,
            conformal_external_decision_id=f"badpi_{s}",
        )
    d_pi = ks_pi.step(decision_ts_ns=t0 + 802 * NS_PER_DAY)
    assert d_pi.conformal_violation is True
    assert d_pi.conformal_risk_ucb == 1.0
    assert d_pi.gross_exposure_cap == 0.0
    assert d_pi.ttt_lr_scale == 0.0
    assert d_pi.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # P0.5: Anonymous quarantined external NaN population (ready=False, ucb=1.0) under
    # conformal_break_margin=10.0 MUST hard-stop (s_conf=1.0, cap=0.0, ttt=0.0, ABSTAIN)!
    ks_m10 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
            conformal_break_margin=10.0,
            nonfinite_policy="abstain",
        )
    )
    for s in range(400):
        ks_m10.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"ok_{s}",
        )
    for s in range(400, 800):
        ks_m10.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=float("nan"),
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=None,
        )
    d_m10 = ks_m10.step(decision_ts_ns=t0 + 801 * NS_PER_DAY)
    assert d_m10.conformal_ready is False
    assert d_m10.conformal_risk_ucb == 1.0
    assert d_m10.s_conf == 1.0
    assert d_m10.gross_exposure_cap == 0.0
    assert d_m10.ttt_lr_scale == 0.0
    assert d_m10.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # P0.6: External conformal_session_expected_rows > conformal_max_block_rows MUST invalidate
    # immediately even when conformal_session_expected_selected=None (both warm-up AND ready)!
    ks_rows = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    d_rw = ks_rows.step(
        decision_ts_ns=t0,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=0,
        conformal_session_expected_selected=None,
        conformal_session_expected_rows=10,
        conformal_external_decision_id="x0",
    )
    assert d_rw.conformal_ready is False
    assert d_rw.conformal_risk_ucb == 1.0
    assert d_rw.gross_exposure_cap == 0.0
    assert ks_rows._last_conf_invalidated is True
    assert d_rw.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # Also verify after 400 clean certified sessions!
    ks_rows_r = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    for s in range(400):
        ks_rows_r.step(
            decision_ts_ns=t0 + s * NS_PER_DAY,
            conformal_loss=0.0,
            conformal_selected=True,
            conformal_include_prob=1.0,
            conformal_session_id=s,
            conformal_session_expected_selected=1,
            conformal_external_decision_id=f"c_{s}",
        )
    d_rr = ks_rows_r.step(
        decision_ts_ns=t0 + 400 * NS_PER_DAY,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=400,
        conformal_session_expected_selected=None,
        conformal_session_expected_rows=10,
        conformal_external_decision_id="x_400",
    )
    assert d_rr.conformal_ready is False
    assert d_rr.conformal_risk_ucb == 1.0
    assert d_rr.gross_exposure_cap == 0.0
    assert ks_rows_r._last_conf_invalidated is True

    # P1.1: Collinear 2-coord [+-1, +-1] and [+-1.7e308, +-1.7e308] under turb_shrinkage=2**-1074
    # & turb_eig_floor=1e-40 MUST NEVER crash Cholesky and MUST return exact analytical distances!
    for scale in (1.0, 1.7e308):
        for q_kind, q_vec in (
            ("zero", [0.0, 0.0]),
            ("par", [scale, scale]),
            ("ort", [scale, -scale]),
        ):
            ks_col = RegimeShiftKillSwitch(
                KillSwitchConfig(
                    turb_window=30,
                    turb_min_obs=30,
                    turb_shrinkage=2.0**-1074,
                    turb_eig_floor=1e-40,
                    nonfinite_policy="raise",
                )
            )
            for k in range(30):
                v = scale if k < 15 else -scale
                ks_col.step(
                    decision_ts_ns=t0 + k * NS_PER_DAY,
                    obs_vector=np.array([v, v], dtype=np.float64),
                )
            d_col = ks_col.step(
                decision_ts_ns=t0 + 30 * NS_PER_DAY,
                obs_vector=np.array(q_vec, dtype=np.float64),
            )
            assert d_col.turbulence_d is not None
            if q_kind == "zero":
                assert d_col.turbulence_d == 0.0
            elif q_kind == "par":
                assert math.isclose(d_col.turbulence_d, 29.0 / 60.0, rel_tol=1e-12)
            else:
                assert d_col.flash_crash_triggered is True
                if scale == 1.0:
                    assert math.isclose(d_col.turbulence_d, 1e40, rel_tol=1e-10)

    # P1.2: Unexpected "bogus._extra_state" (top-level & nested) AND meta tensors (assign=False)
    # MUST fail strict=True load_state_dict with ZERO mutation to w_out or _partition_bias_history!
    moe_top = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
    moe_top.update_historical_load_bias(
        [0.4, 0.2, 0.2, 0.2], completed_session_id=1, as_of_ts_ns=100, fm8_partition_id=US_STOCK_PID
    )
    orig_w_top = moe_top.w_out.weight.detach().clone()
    sd_bogus = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in moe_top.state_dict().items()
    }
    sd_bogus["w_out.weight"] = torch.ones_like(orig_w_top)
    sd_bogus["_extra_state"] = OrthogonalRegimeMoERouter.empty_extra_state()
    sd_bogus["bogus._extra_state"] = {"junk": 1}
    with pytest.raises(RuntimeError, match="Unexpected key"):
        moe_top.load_state_dict(sd_bogus, strict=True)
    assert torch.equal(moe_top.w_out.weight, orig_w_top)
    assert len(moe_top._partition_bias_history.get(US_STOCK_PID, [])) == 1

    class _NestedMoEWrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = OrthogonalRegimeMoERouter(
                OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8)
            )

    wrap = _NestedMoEWrap()
    wrap.moe.update_historical_load_bias(
        [0.4, 0.2, 0.2, 0.2], completed_session_id=1, as_of_ts_ns=100, fm8_partition_id=US_STOCK_PID
    )
    orig_w_nest = wrap.moe.w_out.weight.detach().clone()
    sd_nest_bogus = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in wrap.state_dict().items()
    }
    sd_nest_bogus["moe.w_out.weight"] = torch.ones_like(orig_w_nest)
    sd_nest_bogus["moe._extra_state"] = OrthogonalRegimeMoERouter.empty_extra_state()
    sd_nest_bogus["moe.bogus._extra_state"] = {"junk": 1}
    with pytest.raises(RuntimeError, match="Unexpected key"):
        wrap.load_state_dict(sd_nest_bogus, strict=True)
    assert torch.equal(wrap.moe.w_out.weight, orig_w_nest)
    assert len(wrap.moe._partition_bias_history.get(US_STOCK_PID, [])) == 1

    sd_nest_meta = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in wrap.state_dict().items()
    }
    sd_nest_meta["moe.w_out.weight"] = torch.empty((8, 8), dtype=torch.float32, device="meta")
    sd_nest_meta["moe._extra_state"] = OrthogonalRegimeMoERouter.empty_extra_state()
    with pytest.raises(RuntimeError, match="meta tensor"):
        wrap.load_state_dict(sd_nest_meta, strict=True)
    assert torch.equal(wrap.moe.w_out.weight, orig_w_nest)
    assert len(wrap.moe._partition_bias_history.get(US_STOCK_PID, [])) == 1

    # P2.6: KillSwitchConfig rejects conformal_max_block_rows > INT64_MAX (e.g. 10**400) up front!
    with pytest.raises(ValueError, match="conformal_max_block_rows"):
        KillSwitchConfig(conformal_max_block_rows=10**400)


def test_pass7a_p0_2_3_4_and_p1_3_4_and_p2_1_2_3_4_5_jepa_seal_preflight_grad_and_calendar() -> (
    None
):
    """Pass 7A P0.2/3/4, P1.3/4 & P2.1–P2.5: Mode A seal, IV map, preflight, grads & calendar."""
    opens_xnys, closes_xnys, _, _, _, d2i_xnys, _ = _load_exchange_session_schedule_ns("XNYS")
    opens_xshg, closes_xshg, _, _, _, d2i_xshg, _ = _load_exchange_session_schedule_ns("XSHG")

    # P0.2 (Witness A): validate_temporal_separation(empty_ctx, dec29, end=None) -> SealError!
    dec29_us = int(closes_xnys[d2i_xnys[dt.date(2023, 12, 29)]])
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        validate_temporal_separation(
            torch.empty((0,), dtype=torch.int64),
            dec29_us,
            target_end_ts_ns=None,
            market_id=MarketId.US_EQ,
            horizon_slots=[HorizonId.H_1D],
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.2 (Witness B): compute_pretraining_loss empty batch + empty fm8_partition_ids +
    # market_id=None + scalar dec31 + end=None MUST fail closed (EXPLICIT_TARGET_END_REQUIRED)!
    jepa_off = MarketPhysicsJEPA(
        MarketPhysicsJEPAConfig(input_dim=8, latent_dim=8, hidden_dim=16, enabled=False)
    )
    dec31_noon = _ts_utc(2023, 12, 31, 12, 0)
    with pytest.raises(ValueError, match="EXPLICIT_TARGET_END_REQUIRED"):
        jepa_off.compute_pretraining_loss(
            context_x=torch.empty((0, 8)),
            target_x=torch.empty((0, 1, 8)),
            context_max_avail_ts_ns=torch.tensor(dec31_noon - NS_PER_DAY),
            target_start_ts_ns=torch.tensor(dec31_noon),
            target_end_ts_ns=None,
            horizon_slots=[HorizonId.H_1D],
            fm8_partition_ids=torch.empty((0,), dtype=torch.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P0.3: Shared 1-D implied_var with empty {} or partial {US: ts_us} implied_var_avail_ts_ns
    # MUST raise SHARED_IMPLIED_VAR_CLOCK_MISMATCH (no US->CN VRP leak!).
    i_us_iv = d2i_xnys[dt.date(2015, 7, 6)]
    i_cn_iv = d2i_xshg[dt.date(2015, 7, 6)]
    ts_us_iv = closes_xnys[i_us_iv : i_us_iv + 12].copy()
    ts_cn_iv = closes_xshg[i_cn_iv : i_cn_iv + 12].copy()
    ret_iv = np.random.Generator(np.random.PCG64(42)).normal(0.0, 0.01, size=(12, 4))
    iv_shared = np.full(12, 0.04, dtype=np.float64)
    for bad_avail in ({}, {US_STOCK_PID: ts_us_iv}, {US_STOCK_PID: ts_us_iv, CN_STOCK_PID: None}):
        with pytest.raises(ValueError, match="SHARED_IMPLIED_VAR_CLOCK_MISMATCH"):
            produce_fm8_partitioned_physics_targets(
                panel_ts_ns={US_STOCK_PID: ts_us_iv, CN_STOCK_PID: ts_cn_iv},
                panel_returns=ret_iv,
                asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
                asset_instrument_types=[
                    InstrumentType.SINGLE_STOCK_US,
                    InstrumentType.SINGLE_STOCK_US,
                    InstrumentType.SINGLE_STOCK_CN,
                    InstrumentType.SINGLE_STOCK_CN,
                ],
                context_indices=[5],
                context_window=4,
                horizon_slots=[HorizonId.H_7D],
                bar_frequency="1d",
                implied_var=iv_shared,
                implied_var_avail_ts_ns=bad_avail,  # type: ignore[arg-type]
            )

    # P0.4: Multi-partition preflight checks ALL partitions' Mode A seals BEFORE reading US NaN!
    i_us_pre = d2i_xnys[dt.date(2023, 12, 20)]
    i_cn_post = d2i_xshg[dt.date(2023, 12, 29)]
    ts_us_pre = closes_xnys[i_us_pre - 2 : i_us_pre + 2].copy()
    ts_cn_post = closes_xshg[i_cn_post - 2 : i_cn_post + 2].copy()
    ret_us_nan = np.zeros((4, 4), dtype=np.float32)
    ret_us_nan[0, 0] = np.float32("nan")
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        produce_fm8_partitioned_physics_targets(
            panel_ts_ns={US_STOCK_PID: ts_us_pre, CN_STOCK_PID: ts_cn_post},
            panel_returns=ret_us_nan,
            asset_market_ids=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
            asset_instrument_types=[
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_CN,
                InstrumentType.SINGLE_STOCK_CN,
            ],
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P1.3: VICReg active variance hinge at z=[[-1e308], [1e308]], gamma=1.5e308 -> exact +-0.7071!
    z_huge = torch.tensor([[-1e308], [1e308]], dtype=torch.float64, requires_grad=True)
    vic_huge = vicreg_anticollapse_loss_fp64(
        z_huge, allow_unkeyed_single_partition=True, gamma=1.5e308
    )
    vic_huge.total_anticollapse_loss.backward()
    assert z_huge.grad is not None
    assert math.isclose(float(z_huge.grad[0, 0].item()), 1.0 / math.sqrt(2.0), rel_tol=1e-14)
    assert math.isclose(float(z_huge.grad[1, 0].item()), -1.0 / math.sqrt(2.0), rel_tol=1e-14)

    # P1.4: summarize_tail_shape_from_19q_fp64 passes torch.autograd.gradcheck on BOTH symmetric
    # (exact d(skew)/d(q10,q50,q90) = [+3.75, -7.50, +3.75]) AND asymmetric 19Q curves!
    q_sym = torch.linspace(-0.2, 0.2, 19, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    p_sym = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    s_sym = summarize_tail_shape_from_19q_fp64(q_sym, p_sym)
    s_sym[0, 0].backward()
    assert q_sym.grad is not None
    assert math.isclose(float(q_sym.grad[0, 3].item()), 3.75, rel_tol=1e-12)
    assert math.isclose(float(q_sym.grad[0, 9].item()), -7.50, rel_tol=1e-12)
    assert math.isclose(float(q_sym.grad[0, 15].item()), 3.75, rel_tol=1e-12)

    q_sym_gc = torch.linspace(-0.2, 0.2, 19, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    p_gc = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda q, p: summarize_tail_shape_from_19q_fp64(q, p),
        (q_sym_gc, p_gc),
        eps=1e-6,
        atol=1e-5,
    )
    q_asym_gc = (
        (
            torch.linspace(-0.2, 0.2, 19, dtype=torch.float64)
            + torch.linspace(0.0, 0.1, 19, dtype=torch.float64) ** 2
        )
        .unsqueeze(0)
        .requires_grad_(True)
    )
    assert torch.autograd.gradcheck(
        lambda q, p: summarize_tail_shape_from_19q_fp64(q, p),
        (q_asym_gc, p_gc),
        eps=1e-6,
        atol=1e-5,
    )

    # P2.1: validate_temporal_separation with horizon_slots=None & valid_mask=(2, 12) succeeds!
    t_v = _ts_utc(2015, 6, 15, 14, 30)
    c2 = torch.tensor([t_v, t_v + NS_PER_DAY], dtype=torch.int64)
    c_out, t_out = validate_temporal_separation(
        c2,
        c2 + 10**9,
        valid_mask=torch.ones((2, 12), dtype=torch.bool),
        market_id=MarketId.US_EQ,
        horizon_slots=None,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert c_out.shape == (2, 12) and t_out.shape == (2, 12)

    # P2.2: Intraday equity H_O2O validates horizon_bars BEFORE continuing!
    i_jun17 = d2i_xnys[dt.date(2015, 6, 17)]
    min_ns = 60_000_000_000
    wed_close = int(closes_xnys[i_jun17])
    thu_open = int(opens_xnys[i_jun17 + 1])
    thu_close = int(closes_xnys[i_jun17 + 1])
    fri_open = int(opens_xnys[i_jun17 + 2])
    fri_close = int(closes_xnys[i_jun17 + 2])
    ts_1m_o2o = np.concatenate(
        [
            np.array([wed_close - (9 - k) * min_ns for k in range(10)], dtype=np.int64),
            np.array(
                [thu_open + (k + 1) * min_ns for k in range((thu_close - thu_open) // min_ns)],
                dtype=np.int64,
            ),
            np.array(
                [fri_open + (k + 1) * min_ns for k in range((fri_close - fri_open) // min_ns)],
                dtype=np.int64,
            ),
        ]
    )
    ret_1m_o2o = np.zeros((ts_1m_o2o.size, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="HORIZON_BAR_FREQUENCY_MISMATCH"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_1m_o2o,
            panel_returns=ret_1m_o2o,
            panel_open_ts_ns=np.array([thu_open, fri_open], dtype=np.int64),
            panel_open_prices=np.array([[100.0, 100.0], [101.0, 99.0]], dtype=np.float64),
            context_indices=[9],
            context_window=10,
            horizon_slots=[HorizonId.H_O2O],
            horizon_bars=[99999],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=[US_STOCK_PID, US_STOCK_PID],
            bar_frequency="1m",
        )
    with pytest.raises(ValueError, match="HORIZON_BAR_FREQUENCY_MISMATCH"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_1m_o2o,
            panel_returns=ret_1m_o2o,
            context_indices=[9],
            context_window=10,
            horizon_slots=[HorizonId.H_O2O],
            horizon_bars=[99999],
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            asset_fm8_partition_ids=[US_STOCK_PID, US_STOCK_PID],
            bar_frequency="1m",
        )

    # P2.3: Daily Crypto H_O2O rejects 47.97h non-midnight span!
    ts_c23 = np.array(
        [
            _ts_utc(2023, 12, 27, 23, 59),
            _ts_utc(2023, 12, 28, 23, 59),
            _ts_utc(2023, 12, 29, 23, 59),
            _ts_utc(2023, 12, 30, 23, 59),
            _ts_utc(2023, 12, 31, 23, 59),
        ],
        dtype=np.int64,
    )
    op_c23 = np.array(
        [
            _ts_utc(2023, 12, 27, 0, 0),
            _ts_utc(2023, 12, 28, 0, 0),
            _ts_utc(2023, 12, 29, 0, 0),
            _ts_utc(2023, 12, 30, 0, 0),
            _ts_utc(2023, 12, 31, 23, 58),  # 47.97h span!
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="H_O2O_CRYPTO_OPEN_SESSION_MISMATCH"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_c23,
            panel_open_ts_ns=op_c23,
            panel_open_prices=np.full((5, 2), 100.0, dtype=np.float64),
            panel_returns=np.zeros((5, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_O2O],
            market_id=MarketId.CRYPTO_24X7,
            instrument_type=InstrumentType.CRYPTO_SPOT,
            asset_fm8_partition_ids=[CRYPTO_SPOT_PID, CRYPTO_SPOT_PID],
            bar_frequency="1d",
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # P2.4: Daily Crypto context crossing 2014-01-01 inception rejects pre-inception bars!
    ts_c_pre = np.array(
        [
            _ts_utc(2013, 12, 30, 23, 59),
            _ts_utc(2013, 12, 31, 23, 59),
            _ts_utc(2014, 1, 1, 23, 59),
            _ts_utc(2014, 1, 2, 23, 59),
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="PRE_INCEPTION_EXCHANGE_BAR_TIMESTAMP"):
        produce_market_physics_targets_from_panel(
            panel_ts_ns=ts_c_pre,
            panel_returns=np.zeros((4, 2), dtype=np.float64),
            context_indices=[2],
            context_window=3,
            horizon_slots=[HorizonId.H_1D],
            market_id=MarketId.CRYPTO_24X7,
            instrument_type=InstrumentType.CRYPTO_SPOT,
            asset_fm8_partition_ids=[CRYPTO_SPOT_PID, CRYPTO_SPOT_PID],
            bar_frequency="1d",
        )

    # P2.5: Public sigreg_anticollapse_loss_fp64 fails closed on extreme [-1e308, 1e308]!
    with pytest.raises(ValueError, match="NON_FINITE_SIGREG_"):
        sigreg_anticollapse_loss_fp64(
            torch.tensor([[-1e308], [1e308]], dtype=torch.float64),
            allow_unkeyed_single_partition=True,
        )


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    col_exp=st.sampled_from([0, 50, 150, 308]),
    shrink_exp=st.sampled_from([60, 300, 1074]),
    vic_exp=st.integers(min_value=160, max_value=308),
    q_scale_exp=st.integers(min_value=-6, max_value=6),
    exp_rows=st.integers(min_value=2, max_value=20),
)
def test_pass7a_hypothesis_bug_to_property_suite(
    col_exp: int,
    shrink_exp: int,
    vic_exp: int,
    q_scale_exp: int,
    exp_rows: int,
) -> None:
    """#1694 Deterministic Bug-to-Property invariants for Pass 7A P0.6, P1.1, P1.3, P1.4."""
    t0 = TS_2015_MID

    # Property 1 (P1.1): Collinear [+-scale, +-scale] with tiny shrinkage gives exact 29/60!
    scale = 1.7 * (10.0**col_exp) if col_exp == 308 else (10.0**col_exp)
    ks_c = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=2.0 ** (-shrink_exp),
            turb_eig_floor=1e-40,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        v = scale if k < 15 else -scale
        ks_c.step(decision_ts_ns=t0 + k * NS_PER_DAY, obs_vector=np.array([v, v], dtype=np.float64))
    d_p = ks_c.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY, obs_vector=np.array([scale, scale], dtype=np.float64)
    )
    assert d_p.turbulence_d is not None
    assert math.isclose(d_p.turbulence_d, 29.0 / 60.0, rel_tol=1e-11)

    # Property 2 (P1.3): VICReg active hinge grad is exact +-1/sqrt(2) across scales 1e160..1e308!
    v_sc = 10.0**vic_exp
    z_p = torch.tensor([[-v_sc], [v_sc]], dtype=torch.float64, requires_grad=True)
    vic_p = vicreg_anticollapse_loss_fp64(
        z_p, allow_unkeyed_single_partition=True, gamma=1.5 * v_sc
    )
    vic_p.total_anticollapse_loss.backward()
    assert z_p.grad is not None
    assert math.isclose(float(z_p.grad[0, 0].item()), 1.0 / math.sqrt(2.0), rel_tol=1e-13)
    assert math.isclose(float(z_p.grad[1, 0].item()), -1.0 / math.sqrt(2.0), rel_tol=1e-13)

    # Property 3 (P1.4): Symmetric 19Q curve has exact nonzero skewness gradient [1/D, -2/D, 1/D]!
    qs = 10.0**q_scale_exp
    q_s = (
        (torch.linspace(-1.0, 1.0, 19, dtype=torch.float64) * qs).unsqueeze(0).requires_grad_(True)
    )
    s_out = summarize_tail_shape_from_19q_fp64(q_s, torch.tensor([0.1], dtype=torch.float64))
    s_out[0, 0].backward()
    den_exact = float((q_s[0, 15] - q_s[0, 3]).item())
    assert q_s.grad is not None
    assert math.isclose(float(q_s.grad[0, 3].item()), 1.0 / den_exact, rel_tol=1e-11)
    assert math.isclose(float(q_s.grad[0, 9].item()), -2.0 / den_exact, rel_tol=1e-11)
    assert math.isclose(float(q_s.grad[0, 15].item()), 1.0 / den_exact, rel_tol=1e-11)

    # Property 4 (P0.6): External expected_rows > max_block_rows invalidates (exp_selected=None)!
    ks_er = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_block_size=1,
            conformal_embargo_gap=1,
            conformal_max_blocks=200,
            conformal_max_block_rows=1,
        )
    )
    d_er = ks_er.step(
        decision_ts_ns=t0,
        conformal_loss=0.0,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_session_id=0,
        conformal_session_expected_selected=None,
        conformal_session_expected_rows=exp_rows,
        conformal_external_decision_id="er0",
    )
    assert d_er.gross_exposure_cap == 0.0 and ks_er._last_conf_invalidated is True


# ===========================================================================
# GROUP L: PASS 8A-B2 CLOSURE TESTS (ALL 3 P1 + 4 P2 + HYPOTHESIS)
# ===========================================================================


def test_pass8a_p1_1_2_3_and_p2_1_2_3_closures() -> None:
    """Pass 8A P1.1–P1.3 & P2.1–P2.3: Exact collinear turbulence, strict #1934 & numerics."""
    t0 = TS_2015_MID

    # P1.1 Witness A: 3-D multi-scale collinear [+-1e20, +-1e20, +-1.0] (shrink=2**-1074, ef=1e-40)
    ks3 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=2.0**-1074,
            turb_eig_floor=1e-40,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        s = 1.0 if k < 15 else -1.0
        ks3.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([s * 1e20, s * 1e20, s * 1.0], dtype=np.float64),
        )
    d3 = ks3.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1e-2, -1e-2, 0.0], dtype=np.float64),
    )
    assert d3.turbulence_d is not None
    assert math.isclose(d3.turbulence_d, 2.0e36 / 3.0, rel_tol=1e-12)
    assert d3.flash_crash_triggered is True and d3.gross_exposure_cap == 0.0
    assert d3.regime_alert_level == RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN

    # P1.1 Witness B: Non-subnormal config (shrink=1e-20, ef=1e-24), 3-D [+-1e10, +-1e10, +-1.0]
    ks3n = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=1e-20,
            turb_eig_floor=1e-24,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        s = 1.0 if k < 15 else -1.0
        ks3n.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([s * 1e10, s * 1e10, s * 1.0], dtype=np.float64),
        )
    d3n = ks3n.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1e8, -1e8, 0.0], dtype=np.float64),
    )
    assert d3n.turbulence_d is not None
    assert math.isclose(d3n.turbulence_d, 9.666666666666668e15, rel_tol=1e-10)
    assert d3n.flash_crash_triggered is True and d3n.gross_exposure_cap == 0.0

    # P1.1 Witness C: ALL 20 random 2-D collinear seeds [v, 0.3*v] catch the flash crash!
    for seed in range(20):
        rng = np.random.Generator(np.random.PCG64(seed))
        vs15 = rng.normal(0.0, 1.0, size=15)
        vs = np.concatenate([vs15, -vs15])
        ks2 = RegimeShiftKillSwitch(
            KillSwitchConfig(
                turb_window=30,
                turb_min_obs=30,
                turb_shrinkage=1e-30,
                turb_eig_floor=1e-30,
                nonfinite_policy="raise",
            )
        )
        for k in range(30):
            ks2.step(
                decision_ts_ns=t0 + k * NS_PER_DAY,
                obs_vector=np.array([vs[k], 0.3 * vs[k]], dtype=np.float64),
            )
        d2 = ks2.step(
            decision_ts_ns=t0 + 30 * NS_PER_DAY,
            obs_vector=np.array([-0.3e-9, 1.0e-9], dtype=np.float64),
        )
        assert d2.turbulence_d is not None and d2.turbulence_d > 1e10
        assert d2.flash_crash_triggered is True and d2.gross_exposure_cap == 0.0

    # P1.2: OrthogonalRegimeMoERouter atomic preflight on int64/bool (assign=True), sparse COO
    # (assign=False), bf16/fp16 (assign=True & False), AND direct expert bf16 mutation!
    bad_moe_cases = [
        (
            "int64_assign",
            lambda sd: sd.__setitem__(
                "router_hidden_proj.weight",
                torch.zeros_like(sd["router_hidden_proj.weight"], dtype=torch.int64),
            ),
            True,
        ),
        (
            "bool_assign",
            lambda sd: sd.__setitem__(
                "router_hidden_proj.weight",
                torch.zeros_like(sd["router_hidden_proj.weight"], dtype=torch.bool),
            ),
            True,
        ),
        (
            "sparse_copy",
            lambda sd: sd.__setitem__(
                "router_hidden_proj.weight", sd["router_hidden_proj.weight"].to_sparse()
            ),
            False,
        ),
        (
            "bf16_assign",
            lambda sd: sd.__setitem__("w_out.weight", sd["w_out.weight"].to(torch.bfloat16)),
            True,
        ),
        (
            "fp16_copy",
            lambda sd: sd.__setitem__("w_out.weight", sd["w_out.weight"].to(torch.float16)),
            False,
        ),
    ]
    for _lbl, mut_fn, assign_flag in bad_moe_cases:
        m = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
        m.update_historical_load_bias(
            [0.4, 0.2, 0.2, 0.2],
            completed_session_id=1,
            as_of_ts_ns=100,
            fm8_partition_id=US_STOCK_PID,
        )
        orig_w = m.w_out.weight.detach().clone()
        sd_m = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in m.state_dict().items()
        }
        sd_m["w_out.weight"] = torch.ones_like(orig_w)
        sd_m["_extra_state"] = OrthogonalRegimeMoERouter.empty_extra_state()
        mut_fn(sd_m)
        with pytest.raises(RuntimeError):
            m.load_state_dict(sd_m, strict=True, assign=assign_flag)
        assert torch.equal(m.w_out.weight, orig_w)
        assert len(m._partition_bias_history.get(US_STOCK_PID, [])) == 1

    # Direct .to(bfloat16) on MoE or single expert rejected in forward() (#1934)!
    m_bf = OrthogonalRegimeMoERouter(OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8))
    m_bf.experts[0].to(torch.bfloat16)
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        m_bf(
            torch.randn(2, 8, dtype=torch.float32),
            decision_ts_ns=torch.tensor([200, 200]),
            fm8_partition_id=torch.tensor([US_STOCK_PID, US_STOCK_PID]),
        )

    # P1.3: apply_exposure_cap & MarketPhysicsJEPA strict #1934 IEEE FP32/FP64 enforcement!
    dec = RegimeShiftKillSwitch().step(decision_ts_ns=t0)
    for bad_w in (
        torch.ones((2, 4), dtype=torch.bfloat16),
        torch.ones((2, 4), dtype=torch.float16),
        np.ones((2, 4), dtype=np.float16),
    ):
        with pytest.raises(TypeError):
            apply_exposure_cap(bad_w, dec)

    jepa = MarketPhysicsJEPA(MarketPhysicsJEPAConfig(input_dim=8, latent_dim=8, hidden_dim=16))
    orig_fc1 = jepa.context_encoder.fc1.weight.detach().clone()
    sd_bf16 = {
        k: (v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in jepa.state_dict().items()
    }
    with pytest.raises(RuntimeError, match="Non-IEEE dtype"):
        jepa.load_state_dict(sd_bf16, strict=True, assign=True)
    assert torch.equal(jepa.context_encoder.fc1.weight, orig_fc1)
    # Direct .to(bfloat16) rejected on encode_context, predict_future_latents, heads & bridge!
    jepa_bf = MarketPhysicsJEPA(MarketPhysicsJEPAConfig(input_dim=8, latent_dim=8, hidden_dim=16))
    jepa_bf.to(torch.bfloat16)
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        jepa_bf.encode_context(torch.randn(2, 8, dtype=torch.float32))
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        jepa_bf.predict_future_latents(torch.randn(2, 8, dtype=torch.float32))
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        jepa_bf.predict_physics_heads(torch.randn(2, 1, 8, dtype=torch.float32))
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        jepa_bf.bridge_hidden(torch.randn(2, 16, dtype=torch.float32))

    # P2.1: validate_temporal_separation with B == H >= 2 and valid_mask=(B, H)!
    tv = _ts_utc(2015, 6, 15, 14, 30)
    c12 = torch.tensor([tv + k * NS_PER_DAY for k in range(12)], dtype=torch.int64)
    c_out12, t_out12 = validate_temporal_separation(
        c12,
        c12 + 10**9,
        valid_mask=torch.ones((12, 12), dtype=torch.bool),
        market_id=MarketId.US_EQ,
        horizon_slots=None,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert c_out12.shape == (12, 12) and t_out12.shape == (12, 12)
    c_out2, t_out2 = validate_temporal_separation(
        c12[:2],
        c12[:2] + 10**9,
        valid_mask=torch.ones((2, 2), dtype=torch.bool),
        market_id=MarketId.US_EQ,
        horizon_slots=[HorizonId.H_1D, HorizonId.H_7D],
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert c_out2.shape == (2, 2) and t_out2.shape == (2, 2)

    # P2.2: vicreg_anticollapse_loss_fp64 with cov_weight=0.0 on huge correlated embeddings!
    z_c0 = torch.tensor([[-1e308, -1e308], [1e308, 1e308]], dtype=torch.float64, requires_grad=True)
    vic_c0 = vicreg_anticollapse_loss_fp64(
        z_c0, allow_unkeyed_single_partition=True, gamma=1.5e308, cov_weight=0.0
    )
    vic_c0.total_anticollapse_loss.backward()
    assert math.isfinite(float(vic_c0.total_anticollapse_loss.item()))
    assert z_c0.grad is not None and bool(torch.isfinite(z_c0.grad).all().item())
    assert math.isclose(float(z_c0.grad[0, 0].item()), 0.5 / math.sqrt(2.0), rel_tol=1e-13)

    # P2.3: _ExactMantExpRatioFn backward on symmetric subnormal quantiles (eps < den < 2^-1023)
    # emits +-inf (exact overflowing Jacobian) and ZERO NaNs!
    q_sub = (
        (torch.linspace(-1.0, 1.0, 19, dtype=torch.float64) * (2.0**-1050))
        .unsqueeze(0)
        .requires_grad_(True)
    )
    s_sub = summarize_tail_shape_from_19q_fp64(
        q_sub, torch.tensor([0.1], dtype=torch.float64), eps=2.0**-1070
    )
    s_sub[0, 0].backward()
    assert q_sub.grad is not None and not bool(torch.isnan(q_sub.grad).any().item())
    assert math.isinf(float(q_sub.grad[0, 3].item())) and float(q_sub.grad[0, 3].item()) > 0.0
    assert math.isinf(float(q_sub.grad[0, 9].item())) and float(q_sub.grad[0, 9].item()) < 0.0
    assert math.isinf(float(q_sub.grad[0, 15].item())) and float(q_sub.grad[0, 15].item()) > 0.0


@settings(max_examples=16, deadline=None, derandomize=True, database=None)
@given(
    big_exp=st.sampled_from([6, 12, 20]),
    seed_i=st.integers(min_value=0, max_value=19),
    sub_exp=st.sampled_from([1040, 1050, 1060]),
)
def test_pass8a_hypothesis_bug_to_property_suite(
    big_exp: int,
    seed_i: int,
    sub_exp: int,
) -> None:
    """#1694 Deterministic Bug-to-Property invariants for Pass 8A P1.1 & P2.3."""
    t0 = TS_2015_MID

    # Property 1 (P1.1): 3-D multi-scale collinear [+-10^E, +-10^E, +-1] catches orthogonal spike!
    big_s = 10.0**big_exp
    ks3 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=2.0**-1074,
            turb_eig_floor=1e-40,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        sgn = 1.0 if k < 15 else -1.0
        ks3.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([sgn * big_s, sgn * big_s, sgn], dtype=np.float64),
        )
    d3 = ks3.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([1e-2, -1e-2, 0.0], dtype=np.float64),
    )
    assert d3.turbulence_d is not None
    assert math.isclose(d3.turbulence_d, 2.0e36 / 3.0, rel_tol=1e-11)
    assert d3.flash_crash_triggered is True and d3.gross_exposure_cap == 0.0

    # Property 2 (P1.1): Random 2-D collinear [v, 0.3*v] catches orthogonal spike across seeds!
    rng = np.random.Generator(np.random.PCG64(seed_i))
    vs15 = rng.normal(0.0, 1.0, size=15)
    vs = np.concatenate([vs15, -vs15])
    ks2 = RegimeShiftKillSwitch(
        KillSwitchConfig(
            turb_window=30,
            turb_min_obs=30,
            turb_shrinkage=1e-30,
            turb_eig_floor=1e-30,
            nonfinite_policy="raise",
        )
    )
    for k in range(30):
        ks2.step(
            decision_ts_ns=t0 + k * NS_PER_DAY,
            obs_vector=np.array([vs[k], 0.3 * vs[k]], dtype=np.float64),
        )
    d2 = ks2.step(
        decision_ts_ns=t0 + 30 * NS_PER_DAY,
        obs_vector=np.array([-0.3e-9, 1.0e-9], dtype=np.float64),
    )
    assert d2.turbulence_d is not None and d2.turbulence_d > 1e10
    assert d2.flash_crash_triggered is True and d2.gross_exposure_cap == 0.0

    # Property 3 (P2.3): Symmetric subnormal 19Q curve NEVER produces NaN gradients!
    q_s = (
        (torch.linspace(-1.0, 1.0, 19, dtype=torch.float64) * (2.0 ** (-sub_exp)))
        .unsqueeze(0)
        .requires_grad_(True)
    )
    s_s = summarize_tail_shape_from_19q_fp64(
        q_s, torch.tensor([0.1], dtype=torch.float64), eps=2.0**-1070
    )
    s_s[0, 0].backward()
    assert q_s.grad is not None and not bool(torch.isnan(q_s.grad).any().item())

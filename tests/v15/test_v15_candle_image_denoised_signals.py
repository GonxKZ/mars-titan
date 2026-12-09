"""Comprehensive adversarial, property-based & benchmark test suite for V15 Tier B/3
Causal Multi-Stage Denoising & Anti-Aliased Candlestick Image CNN Signal Engine.

Covers:
- Pure IEEE FP32 / upward FP64 (#1934) parameter & runtime enforcement (rejecting bf16/fp16/
  autocast/TF32/sub-FP32 default dtype fail-closed)
- Strictly 5 canonical families ("F1".."F5") ONLY + fail-closed input/timestamp/Mode-A validation
- Literal 0.000e+00 future causality (future-mutation AND prefix-truncation invariance) across
  CausalDenoisingCascade, CausalCandlestickImageRenderer, and activated-W_out CNN Bridge
- Literal 0.000e+00 FM-8 cross-market isolation (US vs CN vs CRYPTO, forward AND backward)
- Exact multiplicative price-scale invariance (<= 1e-6; literal 0.000e+00 in FP64 & 2^k FP32)
- Honest ERA_ABSENT (-1) & 1926-1962 close-only safety (zero synthetic wicks/volume, NaN-poison
  invariance, 100% absent zero-delta & zero-warning under -W error)
- Genuine synthetic SNR / MSE improvement proof across 4 market regimes + volume-confirmed jump
  preservation + phantom wick/spike crushing + exact Savitzky-Golay polynomial reproduction +
  anti-aliasing sub-pixel coverage conservation + anti-hallucination confidence gate damping
- Bit-exact enabled=False => 0.000e+00, Single-Zero W_out=0 Step-0/Step-1 live gradient flow
  (never Double-Zero FM-5), isolated init RNG, all 3 rival ablation arms, W in {5, 20, 60}, and
  live vectorized throughput benchmark (images/sec).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import time
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.candle_image_denoised_signals import (
    CANONICAL_FIVE_FAMILIES,
    CANONICAL_WINDOW_BARS,
    DENOISED_GEOMETRY_FEATURE_NAMES,
    FLAT_BAR_LOG_SPAN_FLOOR,
    NUM_CANDLE_IMAGE_CHANNELS,
    NUM_GEOMETRY_FEATURES,
    PRESENCE_ERA_ABSENT,
    PRESENCE_FRESH,
    PRESENCE_STALE_PIT,
    AntiHallucinationConfidenceGate,
    CandleImageRendererConfig,
    CandleVisualBridgeConfig,
    CausalCandlestickImageRenderer,
    CausalDenoisingCascade,
    CausalDenoisingConfig,
    DenoisedCandleVisualSignalBridge,
    SignalArmMode,
    _masked_sg_wls_batch_fp64,
    _StrictIEEEFP32AutogradGuard,
    assert_strict_ieee_fp32_runtime,
    compute_causal_savitzky_golay_kernels_fp64,
    encode_fm8_partition_id,
    enforce_strict_ieee_fp32,
    extract_denoised_candle_geometry_fp32,
)


@pytest.fixture(autouse=True)
def _strict_fp32_runtime_fixture() -> Any:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _make_synthetic_ohlcv(
    *,
    t_len: int = 80,
    seed: int = 7,
    base_price: float = 100.0,
    trend_slope: float = 0.003,
    sine_amp: float = 0.15,
    sine_period: float = 40.0,
    noise_std: float = 0.025,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, np.ndarray]:
    """Generate clean, valid OHLCV sequence ``(T, 5)`` and latent log-price ``y_true``."""
    rng = np.random.default_rng(seed)
    t_grid = np.arange(t_len, dtype=np.float64)
    y_true = sine_amp * np.sin(2.0 * math.pi * t_grid / sine_period) + trend_slope * t_grid
    y_obs = y_true + noise_std * rng.standard_normal(t_len)
    close = base_price * np.exp(y_obs)
    open_p = close * np.exp(0.004 * rng.standard_normal(t_len))
    uw = np.abs(0.007 * rng.standard_normal(t_len)) + 1e-4
    lw = np.abs(0.007 * rng.standard_normal(t_len)) + 1e-4
    high = np.maximum(open_p, close) * np.exp(uw)
    low = np.minimum(open_p, close) * np.exp(-lw)
    vol = 1.0e5 * np.exp(0.25 * rng.standard_normal(t_len))
    arr = np.stack((open_p, high, low, close, vol), axis=-1)
    return torch.tensor(arr, dtype=dtype), y_true


def _activate_w_out_nonzero(bridge: DenoisedCandleVisualSignalBridge, scale: float = 0.25) -> None:
    """Set terminal ``w_out`` strictly non-zero for non-vacuous invariance testing."""
    with torch.no_grad():
        gen = torch.Generator().manual_seed(9915)
        w = bridge.confidence_gate.w_out.weight
        b = bridge.confidence_gate.w_out.bias
        w.copy_(torch.randn(w.shape, generator=gen, dtype=torch.float32) * scale)
        b.copy_(torch.randn(b.shape, generator=gen, dtype=torch.float32) * (scale * 0.5))


def _utc_ns(year: int, month: int, day: int) -> int:
    delta = dt.datetime(year, month, day, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return int(delta.days) * NS_PER_DAY


# ---------------------------------------------------------------------------
# 1. #1934 Pure IEEE FP32 Enforcement, 5-Family Closure & Fail-Closed Guards
# ---------------------------------------------------------------------------


def test_strict_fp32_params_and_five_canonical_families_only() -> None:
    for fam in CANONICAL_FIVE_FAMILIES:
        for arm in SignalArmMode:
            cfg = CandleVisualBridgeConfig(family_id=fam, hidden_dim=32, arm_mode=arm)
            bridge = DenoisedCandleVisualSignalBridge(cfg)
            assert bridge.family_id == fam
            params = list(bridge.named_parameters())
            assert len(params) > 0
            for p_name, param in params:
                assert param.dtype == torch.float32, f"{fam}/{arm}/{p_name}: {param.dtype}"

    # Strictly 5 canonical families ONLY — reject any 6th family or malformed ID fail-closed!
    for bad_fam in ("F6", "F0", "F7", "", "family_1", "OMNI"):
        with pytest.raises(ValueError, match="canonical"):
            CandleVisualBridgeConfig(family_id=bad_fam, hidden_dim=32)
    with pytest.raises(TypeError):
        CandleVisualBridgeConfig(family_id=1, hidden_dim=32)  # type: ignore[arg-type]


def test_precision_policy_1934_rejects_bf16_fp16_autocast_tf32_fail_closed() -> None:
    ohlcv, _ = _make_synthetic_ohlcv(t_len=24, dtype=torch.float32)
    win = ohlcv[:20].unsqueeze(0).unsqueeze(0)  # (1, 1, 20, 5)
    hidden = torch.randn(1, 1, 32, dtype=torch.float32)

    cascade = CausalDenoisingCascade()
    renderer = CausalCandlestickImageRenderer()
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=32))

    # Reject bf16 / fp16 / int32 inputs fail-closed across all 3 components
    for bad_dtype in (torch.bfloat16, torch.float16, torch.int32):
        bad_ohlcv = win.to(dtype=bad_dtype)
        with pytest.raises(TypeError, match="#1934"):
            cascade.denoise(bad_ohlcv)
        with pytest.raises(TypeError, match="#1934"):
            renderer.render_window(bad_ohlcv)
        with pytest.raises(TypeError, match="#1934"):
            bridge(hidden, bad_ohlcv)
        with pytest.raises(TypeError, match="#1934"):
            bridge(hidden.to(dtype=bad_dtype), win)

    # Reject NumPy float16 / complex128 inputs fail-closed (avoid float16 volume overflow)
    for bad_np in (
        np.full((1, 1, 20, 5), 100.0, dtype=np.float16),
        win.numpy().astype(np.complex128),
    ):
        with pytest.raises(TypeError, match="#1934"):
            cascade.denoise(bad_np)

    # Reject active torch.amp.autocast context fail-closed (even when enabled=False!)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            cascade.denoise(win)
        with pytest.raises(RuntimeError, match="#1934"):
            renderer.render_window(win)
        with pytest.raises(RuntimeError, match="#1934"):
            bridge(hidden, win)
        with pytest.raises(RuntimeError, match="#1934"):
            bridge(hidden, win, enabled=False)

    # Reject allow_tf32=True and non-highest matmul precision fail-closed
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            cascade.denoise(win)
        with pytest.raises(RuntimeError, match="#1934"):
            bridge(hidden, win)
    finally:
        enforce_strict_ieee_fp32()

    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            assert_strict_ieee_fp32_runtime(check_cudnn_tf32=True)
    finally:
        enforce_strict_ieee_fp32()

    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="#1934"):
            renderer.render_window(win)
    finally:
        enforce_strict_ieee_fp32()

    # Reject sub-FP32 global default dtype fail-closed (#1934)
    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="#1934"):
            cascade.denoise(win)
    finally:
        torch.set_default_dtype(prev_default)

    # Reject tampered non-FP32 nn.Parameter fail-closed
    bridge_tampered = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=32))
    bridge_tampered.geom_proj.weight.data = bridge_tampered.geom_proj.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        bridge_tampered(hidden, win)


def test_fail_closed_validators_timestamps_mode_a_and_ohlc_integrity() -> None:
    ohlcv, _ = _make_synthetic_ohlcv(t_len=20, dtype=torch.float32)
    cascade = CausalDenoisingCascade()

    # Pre-1970 negative timestamps (1926 CRSP!) MUST pass cleanly in Mode A!
    ts_1926 = np.array([_utc_ns(1926, 7, 1) + i * NS_PER_DAY for i in range(20)], dtype=np.int64)
    assert ts_1926[0] < 0
    out_1926 = cascade.denoise(ohlcv, timestamps_ns=ts_1926, data_mode=DataMode.MODE_A_PRE2024)
    assert out_1926.denoised_ohlcv_fp32.shape == (20, 5)

    # Mode A seal violation (>= 2024-01-01T00:00:00Z) MUST fail closed with SealViolationError!
    ts_2024 = np.array([SEAL_CUTOFF_TS_NS + i * NS_PER_DAY for i in range(20)], dtype=np.int64)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        cascade.denoise(ohlcv, timestamps_ns=ts_2024, data_mode=DataMode.MODE_A_PRE2024)
    # Mode B accepts 2024+ timestamps cleanly!
    out_live = cascade.denoise(ohlcv, timestamps_ns=ts_2024, data_mode=DataMode.MODE_B_LIVE_T0)
    assert out_live.denoised_ohlcv_fp32.shape == (20, 5)

    # Reject pre-1926, INT64_MIN, non-monotonic timestamps
    ts_pre = np.array(
        [EARLIEST_VALID_TS_NS - NS_PER_DAY + i * NS_PER_DAY for i in range(20)], dtype=np.int64
    )
    with pytest.raises(ValueError, match="EARLIEST_VALID_TS_NS"):
        cascade.denoise(ohlcv, timestamps_ns=ts_pre)

    ts_nat = ts_1926.copy()
    ts_nat[5] = -(1 << 63)
    with pytest.raises(ValueError, match="INT64_MIN"):
        cascade.denoise(ohlcv, timestamps_ns=ts_nat)

    ts_bad_order = ts_1926.copy()
    ts_bad_order[6] = ts_bad_order[5] - NS_PER_DAY
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        cascade.denoise(ohlcv, timestamps_ns=ts_bad_order)

    # Reject illegal EraTag, illegal FM-8 partition, High < Low, negative price/volume, strict bool
    bad_pres = np.full(20, 2, dtype=np.int8)
    with pytest.raises(ValueError, match="illegal EraTag"):
        cascade.denoise(ohlcv, presence_i8=bad_pres)

    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        cascade.denoise(ohlcv.unsqueeze(0), fm8_partition_ids=torch.tensor([99], dtype=torch.int64))

    bad_hl = ohlcv.clone()
    bad_hl[5, 1] = bad_hl[5, 2] * 0.5  # High < Low
    with pytest.raises(ValueError, match="High < Low"):
        cascade.denoise(bad_hl)

    bad_neg_price = ohlcv.clone()
    bad_neg_price[3, 3] = -1.0
    with pytest.raises(ValueError, match="Non-positive close"):
        cascade.denoise(bad_neg_price)

    bad_neg_vol = ohlcv.clone()
    bad_neg_vol[4, 4] = -5.0
    with pytest.raises(ValueError, match="Negative volume"):
        cascade.denoise(bad_neg_vol)

    with pytest.raises(TypeError, match="strict bool"):
        CandleVisualBridgeConfig(enabled=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Strict Causality (0.000e+00 Future Mutation & Prefix Truncation Drift)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("w_bars", CANONICAL_WINDOW_BARS)
@pytest.mark.parametrize("arm_mode", list(SignalArmMode))
def test_exact_zero_future_causality_activated_bridge_and_renderer(
    w_bars: int,
    arm_mode: SignalArmMode,
) -> None:
    t_len = max(w_bars + 24, 48)
    t_cut = w_bars + 10
    ohlcv_a, _ = _make_synthetic_ohlcv(t_len=t_len, seed=101 + w_bars)
    ohlcv_b, _ = _make_synthetic_ohlcv(t_len=t_len, seed=202 + w_bars)
    ohlcv_seq = torch.stack((ohlcv_a, ohlcv_b), dim=0).unsqueeze(0)  # (B=1, N=2, T, 5)
    pres = torch.full((1, 2, t_len), PRESENCE_FRESH, dtype=torch.int8)
    pres[0, 1, 3] = PRESENCE_ERA_ABSENT
    pres[0, 0, 7] = PRESENCE_STALE_PIT

    torch.manual_seed(77)
    hidden_seq = torch.randn(1, 2, t_len, 32, dtype=torch.float32)

    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F2", hidden_dim=32, arm_mode=arm_mode)
    )
    _activate_w_out_nonzero(bridge, scale=0.3)

    # Base run
    out_base = bridge.forward_sequence(hidden_seq, ohlcv_seq, window_bars=w_bars, presence_i8=pres)
    # Verify test is NON-VACUOUS (bridge actually alters hidden!)
    active_delta = (
        (out_base.hidden_out[:, :, : t_cut + 1] - hidden_seq[:, :, : t_cut + 1]).abs().max().item()
    )
    assert active_delta > 1e-4, f"Vacuous causality test: active_delta={active_delta}"

    # Violently mutate ALL future bars > t_cut in OHLCV, hidden, and presence!
    ohlcv_mut = ohlcv_seq.clone()
    ohlcv_mut[:, :, t_cut + 1 :, :4] = ohlcv_mut[:, :, t_cut + 1 :, :4] * 37.5
    ohlcv_mut[:, :, t_cut + 1 :, 4] = 9.9e9
    hidden_mut = hidden_seq.clone()
    hidden_mut[:, :, t_cut + 1 :, :] = -42.0
    pres_mut = pres.clone()
    pres_mut[:, :, t_cut + 1 :] = PRESENCE_ERA_ABSENT

    out_mut = bridge.forward_sequence(
        hidden_mut, ohlcv_mut, window_bars=w_bars, presence_i8=pres_mut
    )

    assert (
        out_base.hidden_out[:, :, : t_cut + 1] - out_mut.hidden_out[:, :, : t_cut + 1]
    ).abs().max().item() == 0.0
    assert (
        out_base.delta[:, :, : t_cut + 1] - out_mut.delta[:, :, : t_cut + 1]
    ).abs().max().item() == 0.0
    assert (
        out_base.effective_gate[:, :, : t_cut + 1] - out_mut.effective_gate[:, :, : t_cut + 1]
    ).abs().max().item() == 0.0
    assert (
        out_base.hallucination_risk_gate[:, :, : t_cut + 1]
        - out_mut.hallucination_risk_gate[:, :, : t_cut + 1]
    ).abs().max().item() == 0.0
    assert out_base.geometric_features is not None and out_mut.geometric_features is not None
    assert (
        out_base.geometric_features[:, :, : t_cut + 1]
        - out_mut.geometric_features[:, :, : t_cut + 1]
    ).abs().max().item() == 0.0
    if arm_mode == SignalArmMode.DENOISED_CANDLE_CNN:
        assert out_base.candle_images is not None and out_mut.candle_images is not None
        assert (
            out_base.candle_images[:, :, : t_cut + 1] - out_mut.candle_images[:, :, : t_cut + 1]
        ).abs().max().item() == 0.0


def test_exact_zero_prefix_truncation_invariance_cascade_and_renderer() -> None:
    ohlcv, _ = _make_synthetic_ohlcv(t_len=72, seed=55, dtype=torch.float64)
    t_cut = 41
    cascade = CausalDenoisingCascade()
    full = cascade.denoise(ohlcv)
    trunc = cascade.denoise(ohlcv[: t_cut + 1])

    for field_name in (
        "denoised_ohlcv_fp32",
        "denoised_log_ohlc_fp32",
        "denoised_log_close_fp32",
        "trend_level_log_fp32",
        "causal_slope_fp32",
        "causal_curvature_fp32",
        "causal_realized_vol_fp32",
        "raw_snr_db_fp32",
        "snr_db_fp32",
        "noise_suppression_ratio_fp32",
        "hallucination_risk_gate_fp32",
    ):
        a = getattr(full, field_name)[: t_cut + 1]
        b = getattr(trunc, field_name)
        assert (a - b).abs().max().item() == 0.0, f"Prefix drift in {field_name}"

    renderer = CausalCandlestickImageRenderer()
    img_full, _ = renderer.render_rolling_sequence(ohlcv, window_bars=20)
    img_trunc, _ = renderer.render_rolling_sequence(ohlcv[: t_cut + 1], window_bars=20)
    assert (img_full[: t_cut + 1] - img_trunc).abs().max().item() == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=14, max_value=45),
    cut_frac=st.floats(min_value=0.3, max_value=0.8),
    thr_mode=st.sampled_from(["bayesshrink", "visushrink"]),
    seed=st.integers(min_value=1, max_value=10_000),
    has_gap=st.booleans(),
)
def test_hypothesis_future_causality_property(
    t_len: int,
    cut_frac: float,
    thr_mode: str,
    seed: int,
    has_gap: bool,
) -> None:
    t_cut = max(2, min(t_len - 2, int(t_len * cut_frac)))
    ohlcv, _ = _make_synthetic_ohlcv(t_len=t_len, seed=seed, dtype=torch.float32)
    pres = torch.full((t_len,), PRESENCE_FRESH, dtype=torch.int8)
    if has_gap:
        pres[t_cut // 2] = PRESENCE_ERA_ABSENT
        ohlcv[t_cut // 2] = float("nan")

    cfg = CausalDenoisingConfig(wavelet_threshold_mode=thr_mode)  # type: ignore[arg-type]
    renderer = CausalCandlestickImageRenderer(CandleImageRendererConfig(denoising_config=cfg))

    imgs_base, den_base = renderer.render_rolling_sequence(ohlcv, window_bars=5, presence_i8=pres)
    ohlcv_mut = ohlcv.clone()
    ohlcv_mut[t_cut + 1 :, :4] = 7777.0
    ohlcv_mut[t_cut + 1 :, 4] = 1e11
    imgs_mut, den_mut = renderer.render_rolling_sequence(ohlcv_mut, window_bars=5, presence_i8=pres)

    assert (
        den_base.denoised_ohlcv_fp32[: t_cut + 1] - den_mut.denoised_ohlcv_fp32[: t_cut + 1]
    ).abs().max().item() == 0.0
    assert (
        den_base.hallucination_risk_gate_fp32[: t_cut + 1]
        - den_mut.hallucination_risk_gate_fp32[: t_cut + 1]
    ).abs().max().item() == 0.0
    assert (imgs_base[: t_cut + 1] - imgs_mut[: t_cut + 1]).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 3. Exact FM-8 Cross-Market Isolation (0.000e+00 Forward AND Backward Bleed)
# ---------------------------------------------------------------------------


def test_exact_zero_fm8_cross_market_isolation_fwd_and_bwd() -> None:
    w_bars = 20
    us_o, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=11, base_price=150.0)
    cn_o, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=22, base_price=25.0)
    cr_o, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=33, base_price=42000.0)
    ohlcv_base = (
        torch.stack((us_o, cn_o, cr_o), dim=0).unsqueeze(0).clone().requires_grad_(True)
    )  # (B=1, N=3, W, 5)

    fm8_ids = torch.tensor(
        [
            [
                encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
                encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
                encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
            ]
        ],
        dtype=torch.int64,
    )

    torch.manual_seed(314)
    hidden_base = torch.randn(1, 3, 48, dtype=torch.float32, requires_grad=True)

    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F3", hidden_dim=48)
    )
    _activate_w_out_nonzero(bridge, scale=0.35)

    out_base = bridge(hidden_base, ohlcv_base, fm8_partition_ids=fm8_ids)
    # Verify non-vacuous activation on US asset
    assert (out_base.hidden_out[0, 0] - hidden_base[0, 0]).abs().max().item() > 1e-4

    # Backward strictly from US loss -> ZERO gradient into CN & CRYPTO hidden states!
    loss_us_base = out_base.hidden_out[0, 0].square().sum()
    loss_us_base.backward()
    assert hidden_base.grad is not None
    assert ohlcv_base.grad is not None
    us_hgrad_base = hidden_base.grad[0, 0].detach().clone()
    us_ograd_base = ohlcv_base.grad[0, 0].detach().clone()
    assert hidden_base.grad[0, 1:].abs().max().item() == 0.0
    assert ohlcv_base.grad[0, 1:].abs().max().item() == 0.0
    pgrads_base = {
        k: p.grad.detach().clone() for k, p in bridge.named_parameters() if p.grad is not None
    }

    # Mutate CN & CRYPTO violently in BOTH hidden and OHLCV + set CRYPTO ERA_ABSENT
    bridge.zero_grad()
    hidden_mut = hidden_base.detach().clone()
    hidden_mut[0, 1:] = hidden_mut[0, 1:] * -19.0 + 100.0
    hidden_mut.requires_grad_(True)

    ohlcv_mut = ohlcv_base.detach().clone()
    ohlcv_mut[0, 1, :, :4] = ohlcv_mut[0, 1, :, :4] * 17.0
    ohlcv_mut[0, 2, :, :] = float("nan")
    ohlcv_mut.requires_grad_(True)
    pres_mut = torch.full((1, 3, w_bars), PRESENCE_FRESH, dtype=torch.int8)
    pres_mut[0, 2, :] = PRESENCE_ERA_ABSENT

    out_mut = bridge(hidden_mut, ohlcv_mut, presence_i8=pres_mut, fm8_partition_ids=fm8_ids)

    # Literal 0.000e+00 forward drift on US asset across ALL outputs
    assert (out_base.hidden_out[0, 0] - out_mut.hidden_out[0, 0]).abs().max().item() == 0.0
    assert (out_base.delta[0, 0] - out_mut.delta[0, 0]).abs().max().item() == 0.0
    assert out_base.candle_images is not None and out_mut.candle_images is not None
    assert (out_base.candle_images[0, 0] - out_mut.candle_images[0, 0]).abs().max().item() == 0.0
    assert out_base.geometric_features is not None and out_mut.geometric_features is not None
    assert (
        out_base.geometric_features[0, 0] - out_mut.geometric_features[0, 0]
    ).abs().max().item() == 0.0

    # Literal 0.000e+00 backward drift on US hidden.grad AND every parameter gradient!
    loss_us_mut = out_mut.hidden_out[0, 0].square().sum()
    loss_us_mut.backward()
    assert hidden_mut.grad is not None
    assert ohlcv_mut.grad is not None
    assert (us_hgrad_base - hidden_mut.grad[0, 0]).abs().max().item() == 0.0
    assert hidden_mut.grad[0, 1:].abs().max().item() == 0.0
    assert (us_ograd_base - ohlcv_mut.grad[0, 0]).abs().max().item() == 0.0
    assert ohlcv_mut.grad[0, 1:].abs().max().item() == 0.0
    assert torch.isfinite(ohlcv_mut.grad).all().item()
    for k, g_base in pgrads_base.items():
        g_mut = dict(bridge.named_parameters())[k].grad
        assert g_mut is not None
        assert (g_base - g_mut).abs().max().item() == 0.0, f"FM-8 param grad bleed in {k}"


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    scale_cn=st.floats(min_value=0.05, max_value=50.0),
    shift_h=st.floats(min_value=-20.0, max_value=20.0),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_hypothesis_fm8_isolation_property(scale_cn: float, shift_h: float, seed: int) -> None:
    o1, _ = _make_synthetic_ohlcv(t_len=12, seed=seed)
    o2, _ = _make_synthetic_ohlcv(t_len=12, seed=seed + 1)
    ohlcv = torch.stack((o1, o2), dim=0)
    h = torch.randn(2, 16, dtype=torch.float32)
    fm8 = torch.tensor(
        [
            encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        ],
        dtype=torch.int64,
    )
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    _activate_w_out_nonzero(bridge, scale=0.2)

    out1 = bridge(h, ohlcv, fm8_partition_ids=fm8)
    ohlcv_m = ohlcv.clone()
    ohlcv_m[1, :, :4] = ohlcv_m[1, :, :4] * scale_cn
    h_m = h.clone()
    h_m[1] = h_m[1] + shift_h
    out2 = bridge(h_m, ohlcv_m, fm8_partition_ids=fm8)
    assert (out1.hidden_out[0] - out2.hidden_out[0]).abs().max().item() == 0.0
    assert out1.candle_images is not None and out2.candle_images is not None
    assert (out1.candle_images[0] - out2.candle_images[0]).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. Exact Multiplicative Price-Scale Invariance (<= 1e-6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_factor", [1e-6, 0.001, 7.3, 1000.0, 1024.0, 1e6])
def test_exact_price_scale_invariance_images_geometry_and_bridge(scale_factor: float) -> None:
    ohlcv_f64, _ = _make_synthetic_ohlcv(t_len=20, seed=404, dtype=torch.float64)
    win = ohlcv_f64.unsqueeze(0).unsqueeze(0)  # (1, 1, 20, 5)
    win_scaled = win.clone()
    win_scaled[..., :4] = win_scaled[..., :4] * scale_factor

    renderer = CausalCandlestickImageRenderer()
    img1, den1 = renderer.render_window(win)
    img2, den2 = renderer.render_window(win_scaled)

    # Exact <= 1e-6 image scale invariance (literally 0.000e+00 on FP64 inputs!)
    assert (img1 - img2).abs().max().item() <= 1e-6
    assert (den1.snr_db_fp32 - den2.snr_db_fp32).abs().max().item() <= 1e-6
    assert (
        den1.noise_suppression_ratio_fp32 - den2.noise_suppression_ratio_fp32
    ).abs().max().item() <= 1e-6
    assert (
        den1.hallucination_risk_gate_fp32 - den2.hallucination_risk_gate_fp32
    ).abs().max().item() <= 1e-6

    # 1-homogeneous denoised price equivariance: denoise(c * P) == c * denoise(P)
    rel_price_err = (
        (
            (
                den1.denoised_ohlcv_fp32[..., :4].double() * scale_factor
                - den2.denoised_ohlcv_fp32[..., :4].double()
            ).abs()
            / (den2.denoised_ohlcv_fp32[..., :4].double().abs().clamp(min=1e-30))
        )
        .max()
        .item()
    )
    assert rel_price_err <= 1e-5

    # Geometric features & activated CNN bridge invariance
    g1 = extract_denoised_candle_geometry_fp32(den1)
    g2 = extract_denoised_candle_geometry_fp32(den2)
    assert (g1 - g2).abs().max().item() <= 1e-6

    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=32))
    _activate_w_out_nonzero(bridge, scale=0.3)
    h = torch.randn(1, 1, 32, dtype=torch.float32)
    b1 = bridge(h, win)
    b2 = bridge(h, win_scaled)
    assert (b1.hidden_out - b2.hidden_out).abs().max().item() <= 1e-6


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    scale_exp=st.floats(min_value=-6.0, max_value=6.0),
    w_bars=st.sampled_from([5, 20]),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_hypothesis_price_scale_invariance_property(
    scale_exp: float,
    w_bars: int,
    seed: int,
) -> None:
    c_mult = 10.0**scale_exp
    ohlcv, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=seed, dtype=torch.float64)
    scaled = ohlcv.clone()
    scaled[..., :4] = scaled[..., :4] * c_mult

    renderer = CausalCandlestickImageRenderer()
    img1, den1 = renderer.render_window(ohlcv)
    img2, den2 = renderer.render_window(scaled)
    assert (img1 - img2).abs().max().item() <= 1e-6
    g1 = extract_denoised_candle_geometry_fp32(den1)
    g2 = extract_denoised_candle_geometry_fp32(den2)
    assert (g1 - g2).abs().max().item() <= 1e-6


# ---------------------------------------------------------------------------
# 5. Honest ERA_ABSENT (-1) & 1926-1962 Close-Only Historical Safety
# ---------------------------------------------------------------------------


def test_close_only_1926_era_zero_hallucinated_wicks_and_volume() -> None:
    w_bars = 20
    ohlcv_base, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=1926, dtype=torch.float32)
    ts_1926 = np.array(
        [_utc_ns(1926, 7, 1) + i * NS_PER_DAY for i in range(w_bars)], dtype=np.int64
    )

    # Historical 1926-1962 CRSP: Close is FRESH/STALE, O/H/L & Volume are ERA_ABSENT (-1)!
    pres = torch.full((1, 1, w_bars), PRESENCE_FRESH, dtype=torch.int8)
    pres[0, 0, 5] = PRESENCE_STALE_PIT
    pres[0, 0, 12] = PRESENCE_ERA_ABSENT
    ohlc_pres = torch.full((1, 1, w_bars), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    vol_pres = torch.full((1, 1, w_bars), PRESENCE_ERA_ABSENT, dtype=torch.int8)

    # Poison O, H, L, V with NaN (and missing bar 12 Close with NaN!)
    win_nan = ohlcv_base.clone().unsqueeze(0).unsqueeze(0)
    win_nan[..., 0:3] = float("nan")
    win_nan[..., 4] = float("nan")
    win_nan[0, 0, 12, 3] = float("nan")

    # Poison O, H, L, V with wild extreme values to prove they are NEVER read!
    win_wild = win_nan.clone()
    win_wild[..., 0:3] = -9999.0
    win_wild[..., 4] = 1e25
    win_wild[0, 0, 12, 3] = -12345.0

    renderer = CausalCandlestickImageRenderer()
    img_nan, den_nan = renderer.render_window(
        win_nan,
        presence_i8=pres,
        ohlc_presence_i8=ohlc_pres,
        volume_presence_i8=vol_pres,
        timestamps_ns=ts_1926,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    img_wild, den_wild = renderer.render_window(
        win_wild,
        presence_i8=pres,
        ohlc_presence_i8=ohlc_pres,
        volume_presence_i8=vol_pres,
        timestamps_ns=ts_1926,
        data_mode=DataMode.MODE_A_PRE2024,
    )

    assert bool(torch.isfinite(img_nan).all().item())
    # Literal 0.000e+00 on Channel 1 (wicks) and Channel 2 (volume) — ZERO synthetic fabrication!
    assert img_nan[0, 0, 1].abs().max().item() == 0.0
    assert img_nan[0, 0, 2].abs().max().item() == 0.0
    # Channel 0 (close marker) & Channel 3 (trend curve) remain active and crisp on fresh bars!
    assert img_nan[0, 0, 0, :, 19].abs().max().item() > 0.2
    assert img_nan[0, 0, 3, :, 19].max().item() > 0.5
    # Channel 5 encodes honest 1.0 = FRESH, 0.5 = STALE_PIT, 0.0 = ERA_ABSENT!
    assert (img_nan[0, 0, 5, :, 0] - 1.0).abs().max().item() == 0.0
    assert (img_nan[0, 0, 5, :, 5] - 0.5).abs().max().item() == 0.0
    assert img_nan[0, 0, 5, :, 12].abs().max().item() == 0.0
    # Missing bar 12 has ALL 6 channels exact 0.0!
    assert img_nan[0, 0, :, :, 12].abs().max().item() == 0.0
    # Exact 0.000e+00 invariance to poisoning absent O/H/L/V & absent bar slots!
    assert (img_nan - img_wild).abs().max().item() == 0.0

    # Check geometric features: OHLC/volume-only features == 0.0; close-to-close YZ vol > 0!
    geom = extract_denoised_candle_geometry_fp32(den_nan)
    assert bool(torch.isfinite(geom).all().item())
    name_to_idx = {n: i for i, n in enumerate(DENOISED_GEOMETRY_FEATURE_NAMES)}
    for absent_feat in (
        "last_body_ratio",
        "mean_body_ratio",
        "last_wick_asymmetry",
        "mean_wick_asymmetry",
        "garman_klass_vol",
        "marubozu_doji_entropy",
        "volume_price_divergence",
    ):
        assert geom[0, 0, name_to_idx[absent_feat]].item() == 0.0, f"{absent_feat} fabricated!"
    assert geom[0, 0, name_to_idx["yang_zhang_vol"]].item() > 0.0

    # 100% ERA_ABSENT window -> exact 0.000e+00 image & bridge delta even with non-zero w_out!
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=32))
    _activate_w_out_nonzero(bridge, scale=0.4)
    all_absent_pres = torch.full((1, 1, w_bars), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    all_nan = torch.full((1, 1, w_bars, 5), float("nan"), dtype=torch.float32)
    h = torch.randn(1, 1, 32, dtype=torch.float32, requires_grad=True)
    out_abs = bridge(h, all_nan, presence_i8=all_absent_pres)
    assert out_abs.candle_images is not None
    assert out_abs.candle_images.abs().max().item() == 0.0
    assert out_abs.hallucination_risk_gate.item() == 0.0
    assert out_abs.effective_gate.item() == 0.0
    assert out_abs.delta.abs().max().item() == 0.0
    assert (out_abs.hidden_out - h).abs().max().item() == 0.0
    out_abs.hidden_out.sum().backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())
    # Parameter grads from 100% ERA_ABSENT window MUST be 0.0!
    for p_name, p in bridge.named_parameters():
        if p.grad is not None:
            assert p.grad.abs().max().item() == 0.0, f"Non-zero grad on ERA_ABSENT in {p_name}"


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    close_only=st.booleans(),
    vol_absent=st.booleans(),
    all_absent=st.booleans(),
)
def test_hypothesis_era_absent_honesty_and_nan_safety(
    seed: int,
    close_only: bool,
    vol_absent: bool,
    all_absent: bool,
) -> None:
    w_bars = 12
    ohlcv, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=seed)
    pres = torch.full(
        (w_bars,), PRESENCE_ERA_ABSENT if all_absent else PRESENCE_FRESH, dtype=torch.int8
    )
    ohlc_p = torch.full(
        (w_bars,),
        PRESENCE_ERA_ABSENT if (close_only or all_absent) else PRESENCE_FRESH,
        dtype=torch.int8,
    )
    vol_p = torch.full(
        (w_bars,),
        PRESENCE_ERA_ABSENT if (vol_absent or all_absent) else PRESENCE_FRESH,
        dtype=torch.int8,
    )

    if all_absent:
        ohlcv[:] = float("nan")
    else:
        if close_only:
            ohlcv[:, 0:3] = float("nan")
        if vol_absent:
            ohlcv[:, 4] = float("nan")

    renderer = CausalCandlestickImageRenderer()
    img, den = renderer.render_window(
        ohlcv, presence_i8=pres, ohlc_presence_i8=ohlc_p, volume_presence_i8=vol_p
    )
    assert bool(torch.isfinite(img).all().item())
    assert bool(torch.isfinite(den.hallucination_risk_gate_fp32).all().item())
    if close_only or all_absent:
        assert img[1].abs().max().item() == 0.0
    if vol_absent or all_absent:
        assert img[2].abs().max().item() == 0.0
    if all_absent:
        assert img.abs().max().item() == 0.0
        assert den.hallucination_risk_gate_fp32.abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 6. Genuine SNR Improvement, Volume-Jump Preservation, SG Exactness & Anti-Aliasing
# ---------------------------------------------------------------------------


def test_causal_savitzky_golay_exact_polynomial_reproduction_zero_lag() -> None:
    # Verify exact polynomial reproduction H @ V == I and zero-lag level/slope/curvature!
    for w_len in (5, 9, 11):
        h_mat = compute_causal_savitzky_golay_kernels_fp64(w_len, poly_order=2, exp_decay=0.92)
        tau = np.arange(-(w_len - 1), 1, dtype=np.float64)
        v_mat = np.column_stack((np.ones(w_len), tau, 0.5 * tau * tau))
        assert np.max(np.abs(h_mat @ v_mat - np.eye(3))) <= 1e-12

    # Feed exact quadratic log-price y(t) = 0.004 * t + 0.5 * 0.0002 * t^2 (zero noise!)
    t_len = 40
    t_grid = np.arange(t_len, dtype=np.float64)
    c1, c2 = 0.004, 0.0002
    y_quad = c1 * t_grid + 0.5 * c2 * (t_grid**2)
    close = 100.0 * np.exp(y_quad)
    ohlcv = torch.tensor(
        np.stack((close, close * 1.001, close * 0.999, close, np.full(t_len, 1e5)), axis=-1),
        dtype=torch.float64,
    )
    cascade = CausalDenoisingCascade()
    out = cascade.denoise(ohlcv)

    # Check steady-state t >= 15: exact causal slope = c1 + c2 * t and exact curvature = c2!
    for t_i in range(15, t_len):
        expected_slope = c1 + c2 * float(t_i)
        assert abs(float(out.causal_slope_fp32[t_i]) - expected_slope) <= 5e-4
        assert abs(float(out.causal_curvature_fp32[t_i]) - c2) <= 2e-4


def test_genuine_synthetic_snr_improvement_spikes_wicks_and_volume_confirmed_jumps() -> None:
    cascade = CausalDenoisingCascade()
    rng = np.random.default_rng(123)
    t_len = 160
    t_grid = np.arange(t_len, dtype=np.float64)
    sl = slice(30, t_len)

    # Regime 1: Noisy linear trend -> strong positive SNR gain (> +3 dB)
    y_lin = 0.005 * t_grid
    y_lin_obs = y_lin + 0.035 * rng.standard_normal(t_len)
    c_lin = 100.0 * np.exp(y_lin_obs)
    ohlcv_lin = torch.tensor(
        np.stack((c_lin, c_lin * 1.005, c_lin * 0.995, c_lin, np.full(t_len, 1e5)), axis=-1),
        dtype=torch.float64,
    )
    out_lin = cascade.denoise(ohlcv_lin)
    mse_raw_lin = float(np.mean((y_lin_obs[sl] - y_lin[sl]) ** 2))
    mse_den_lin = float(
        np.mean(
            np.log(
                out_lin.denoised_ohlcv_fp32[sl, 3].double().numpy() / (100.0 * np.exp(y_lin[sl]))
            )
            ** 2
        )
    )
    snr_gain_lin = 10.0 * math.log10(mse_raw_lin / mse_den_lin)
    assert snr_gain_lin >= 3.0, (
        f"Expected >= +3.0 dB on noisy linear trend, got {snr_gain_lin:.2f} dB"
    )

    # Regime 2: Noisy sine + 3 low-volume phantom spikes + 4 phantom wicks -> SNR gain >= +5 dB
    y_sin = 0.25 * np.sin(2.0 * math.pi * t_grid / 60.0) + 0.003 * t_grid
    spikes = np.zeros(t_len)
    spikes[[45, 90, 130]] = [0.35, -0.40, 0.30]
    y_sin_obs = y_sin + 0.035 * rng.standard_normal(t_len) + spikes
    c_sin = 100.0 * np.exp(y_sin_obs)
    o_sin = c_sin * np.exp(0.005 * rng.standard_normal(t_len))
    uw_true = np.abs(0.008 * rng.standard_normal(t_len))
    lw_true = np.abs(0.008 * rng.standard_normal(t_len))
    uw_obs = uw_true.copy()
    lw_obs = lw_true.copy()
    uw_obs[[55, 105]] += 0.35  # low-volume phantom upper wicks
    lw_obs[[75, 120]] += 0.30  # low-volume phantom lower wicks
    h_sin = np.maximum(o_sin, c_sin) * np.exp(uw_obs)
    l_sin = np.minimum(o_sin, c_sin) * np.exp(-lw_obs)
    vol_norm = 1e5 * np.exp(0.15 * rng.standard_normal(t_len))
    ohlcv_sin = torch.tensor(
        np.stack((o_sin, h_sin, l_sin, c_sin, vol_norm), axis=-1), dtype=torch.float64
    )
    out_sin = cascade.denoise(ohlcv_sin)
    mse_raw_sin = float(np.mean((y_sin_obs[sl] - y_sin[sl]) ** 2))
    mse_den_sin = float(
        np.mean(
            np.log(
                out_sin.denoised_ohlcv_fp32[sl, 3].double().numpy() / (100.0 * np.exp(y_sin[sl]))
            )
            ** 2
        )
    )
    snr_gain_sin = 10.0 * math.log10(mse_raw_sin / mse_den_sin)
    assert snr_gain_sin >= 5.0, f"Expected >= +5.0 dB on noisy+spikes, got {snr_gain_sin:.2f} dB"
    # Verify low-volume phantom spikes & phantom wicks were caught and crushed (>= 80% wick cut)
    assert bool(out_sin.spike_clamped_mask[45].item())
    assert bool(out_sin.spike_clamped_mask[90].item())
    assert bool(out_sin.wick_clamped_mask[55].item())
    assert bool(out_sin.wick_clamped_mask[75].item())
    d55 = out_sin.denoised_ohlcv_fp32[55]
    uw_den_55 = math.log(float(d55[1]) / max(float(d55[0]), float(d55[3])))
    assert uw_den_55 < 0.20 * float(uw_obs[55]), (
        f"Phantom wick not crushed: {uw_den_55} vs {uw_obs[55]}"
    )
    assert float(out_sin.noise_suppression_ratio_fp32[sl].mean().item()) > 0.5

    # Regime 3: Volume-confirmed genuine regime break MUST be preserved AND still improve SNR!
    y_jmp = 0.002 * t_grid + 0.25 * (t_grid >= 80)
    y_jmp_obs = y_jmp + 0.030 * rng.standard_normal(t_len)
    c_jmp = 100.0 * np.exp(y_jmp_obs)
    vol_jmp = 1e5 * np.exp(0.10 * rng.standard_normal(t_len))
    vol_jmp[80] = 6.5e5  # 6.5x causal median volume -> full confirmation!
    ohlcv_jmp = torch.tensor(
        np.stack((c_jmp, c_jmp * 1.005, c_jmp * 0.995, c_jmp, vol_jmp), axis=-1),
        dtype=torch.float64,
    )
    out_jmp = cascade.denoise(ohlcv_jmp)
    assert float(out_jmp.volume_confirmed_jump_fp32[80].item()) >= 0.99
    assert not bool(out_jmp.spike_clamped_mask[80].item())
    jump_preserved = float(
        out_jmp.denoised_log_close_fp32[80].item() - out_jmp.denoised_log_close_fp32[79].item()
    )
    assert jump_preserved >= 0.16, f"Volume-confirmed jump overly attenuated: {jump_preserved}"
    mse_raw_jmp = float(np.mean((y_jmp_obs[sl] - y_jmp[sl]) ** 2))
    mse_den_jmp = float(
        np.mean(
            np.log(
                out_jmp.denoised_ohlcv_fp32[sl, 3].double().numpy() / (100.0 * np.exp(y_jmp[sl]))
            )
            ** 2
        )
    )
    assert 10.0 * math.log10(mse_raw_jmp / mse_den_jmp) >= 2.0


def test_anti_hallucination_gate_damps_pure_noise_flatlines_and_stale_bars() -> None:
    cascade = CausalDenoisingCascade()
    t_len = 60

    # 1. Strong clean uptrend with tiny noise -> high gate
    clean_trend, _ = _make_synthetic_ohlcv(
        t_len=t_len, seed=1, trend_slope=0.015, sine_amp=0.0, noise_std=0.002
    )
    # 2. Pure white noise with ZERO trend -> low gate (anti-hallucination abstention!)
    pure_noise, _ = _make_synthetic_ohlcv(
        t_len=t_len, seed=2, trend_slope=0.0, sine_amp=0.0, noise_std=0.08
    )
    # 3. Dead flatline (zero signal) -> low gate
    flat = torch.full((t_len, 5), 100.0, dtype=torch.float32)

    g_clean = float(cascade.denoise(clean_trend).hallucination_risk_gate_fp32[-1].item())
    g_noise = float(cascade.denoise(pure_noise).hallucination_risk_gate_fp32[-1].item())
    g_flat = float(cascade.denoise(flat).hallucination_risk_gate_fp32[-1].item())

    # 4. STALE_PIT bar strictly damped relative to identical FRESH bar
    pres_stale = torch.full((t_len,), PRESENCE_FRESH, dtype=torch.int8)
    pres_stale[-1] = PRESENCE_STALE_PIT
    g_stale = float(
        cascade.denoise(clean_trend, presence_i8=pres_stale).hallucination_risk_gate_fp32[-1].item()
    )

    assert 0.80 < g_clean <= 1.0
    assert 0.0 <= g_noise < 0.35
    assert 0.0 <= g_flat < 0.15
    assert g_clean > g_noise + 0.45
    assert g_clean > g_flat + 0.65
    assert math.isclose(g_stale, 0.5 * g_clean, rel_tol=1e-5, abs_tol=1e-6)


def test_anti_aliasing_subpixel_coverage_conservation_and_continuity() -> None:
    renderer = CausalCandlestickImageRenderer(
        CandleImageRendererConfig(image_height=32, denoise_before_render=False)
    )

    # Build a 4-bar window on log-prices [0, 0.4]; perturb bar 2 close by tiny subpixel shift
    def _make_win(shift: float) -> torch.Tensor:
        o = np.array([100.0, 110.0, 115.0 * math.exp(shift), 140.0])
        c = np.array([105.0, 112.0, 118.0 * math.exp(shift), 145.0])
        h = np.maximum(o, c) * 1.02
        lo = np.minimum(o, c) * 0.98
        v = np.array([1e5, 2e5, 1.5e5, 3e5])
        return torch.tensor(np.stack((o, h, lo, c, v), axis=-1), dtype=torch.float64)

    img_a, _ = renderer.render_window(_make_win(0.0))
    img_b, _ = renderer.render_window(_make_win(0.0005))  # tiny subpixel shift (~0.04 px)
    # Smooth sub-pixel continuity: no discontinuous binary 1.0 jump!
    ch0_jump = (img_a[0, :, 2] - img_b[0, :, 2]).abs().max().item()
    assert 0.0 < ch0_jump < 0.10, f"Aliasing jump detected: {ch0_jump}"

    # Verify exact analytical vertical coverage conservation on EVERY bar:
    # sum_r ch0[r, w] == sign(c - o) * |u_c - u_o| * H (P2-2 non-vacuous oracle check!)
    win_a = _make_win(0.0).numpy()
    lp = np.log(win_a[:, :4] / win_a[-1, 3])
    hl = lp[:, 1] - lp[:, 2]
    tr = hl.copy()
    tr[1:] = np.maximum.reduce(
        [
            hl[1:],
            np.abs(lp[1:, 3] - lp[:-1, 3]),
            np.abs(lp[1:, 1] - lp[:-1, 3]),
            np.abs(lp[1:, 2] - lp[:-1, 3]),
        ]
    )
    med_tr = float(np.median(tr))
    raw_span = float(lp[:, 1].max() - lp[:, 2].min())
    span_core = max(raw_span, 8.0 * med_tr, FLAT_BAR_LOG_SPAN_FLOOR)
    span = span_core * (1.0 + 2.0 * 0.05)
    for w_idx in range(4):
        expected_px = (
            float(np.sign(lp[w_idx, 3] - lp[w_idx, 0]))
            * (abs(float(lp[w_idx, 3] - lp[w_idx, 0])) / span)
            * 32.0
        )
        col_sum = float(img_a[0, :, w_idx].sum().item())
        assert math.isclose(col_sum, expected_px, rel_tol=1e-5, abs_tol=1e-5), (
            f"bar {w_idx}: col_sum={col_sum} vs expected={expected_px}"
        )
    assert float(img_a[0, :, 2].min().item()) >= 0.0  # bullish bar strictly >= 0


# ---------------------------------------------------------------------------
# 7. enabled=False => 0.000e+00, Single-Zero W_out=0, Isolated RNG, Empty Batch, Throughput
# ---------------------------------------------------------------------------


def test_enabled_false_zero_drift_isolated_rng_and_single_zero_gradient_flow() -> None:
    # Verify isolated init RNG does NOT mutate global torch CPU RNG!
    torch.manual_seed(2026)
    rng_before = torch.get_rng_state().clone()
    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(
            family_id="F5", hidden_dim=32, enabled=True, isolate_init_rng=True, init_seed=15031
        )
    )
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "Isolated init RNG mutated global RNG!"

    ohlcv, _ = _make_synthetic_ohlcv(t_len=20, seed=88, trend_slope=0.012, noise_std=0.005)
    win = ohlcv.unsqueeze(0).unsqueeze(0)  # (1, 1, 20, 5)
    h = torch.randn(1, 1, 32, dtype=torch.float32, requires_grad=True)

    # 1. Step-0 Single-Zero W_out == 0: exact 0.000e+00 forward delta!
    assert bridge.confidence_gate.w_out.weight.abs().max().item() == 0.0
    assert bridge.confidence_gate.w_out.bias.abs().max().item() == 0.0
    out_s0 = bridge(h, win)
    assert out_s0.delta.abs().max().item() == 0.0
    assert (out_s0.hidden_out - h).abs().max().item() == 0.0
    assert out_s0.effective_gate.item() > 0.4

    # 2. Step-0 Backward: w_out.weight.grad & w_out.bias.grad MUST be LIVE & NON-ZERO (no FM-5!)
    loss_s0 = (out_s0.hidden_out * torch.linspace(-1.0, 1.0, 32)).sum()
    loss_s0.backward()
    assert bridge.confidence_gate.w_out.weight.grad is not None
    assert bridge.confidence_gate.w_out.bias.grad is not None
    assert bridge.confidence_gate.w_out.weight.grad.abs().max().item() > 1e-4
    assert bridge.confidence_gate.w_out.bias.grad.abs().max().item() > 1e-4

    # 3. Take 1 SGD step -> Step-1 delta is non-zero & ALL upstream layers get live finite grads!
    opt = torch.optim.SGD(bridge.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()
    h1 = h.detach().clone().requires_grad_(True)
    out_s1 = bridge(h1, win)
    assert out_s1.delta.abs().max().item() > 1e-4
    loss_s1 = out_s1.hidden_out.square().sum()
    loss_s1.backward()

    for p_name, param in bridge.named_parameters():
        assert param.grad is not None, f"Missing Step-1 grad on {p_name}"
        assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite Step-1 grad on {p_name}"
        assert param.grad.abs().max().item() > 0.0, f"Dead zero Step-1 grad on {p_name}"

    # 4. enabled=False override returns bit-identical pass-through (0.000e+00) with non-zero w_out!
    rng_pre_off = torch.get_rng_state().clone()
    out_off = bridge(h1, win, enabled=False)
    assert out_off.enabled is False
    assert out_off.hidden_out is h1
    assert out_off.delta.abs().max().item() == 0.0
    assert out_off.candle_images is None
    assert torch.equal(rng_pre_off, torch.get_rng_state())

    # 5. reset_single_zero() restores exact 0.000e+00 Step-0 delta!
    bridge.reset_single_zero()
    out_reset = bridge(h1, win)
    assert out_reset.delta.abs().max().item() == 0.0


def test_empty_batch_and_all_three_rival_arms_and_live_throughput_benchmark() -> None:
    # Empty leading batch (B=0, N=4) handled cleanly without crashing
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    h_empty = torch.zeros((0, 4, 16), dtype=torch.float32)
    w_empty = torch.zeros((0, 4, 20, 5), dtype=torch.float32)
    out_empty = bridge(h_empty, w_empty)
    assert out_empty.hidden_out.shape == (0, 4, 16)
    assert out_empty.candle_images is not None
    assert out_empty.candle_images.shape == (0, 4, NUM_CANDLE_IMAGE_CHANNELS, 32, 20)
    assert out_empty.geometric_features is not None
    assert out_empty.geometric_features.shape == (0, 4, NUM_GEOMETRY_FEATURES)

    # All 3 rival ablation arms execute cleanly for W in {5, 20, 60}
    ohlcv_60, _ = _make_synthetic_ohlcv(t_len=60, seed=707)
    for arm in SignalArmMode:
        b_arm = DenoisedCandleVisualSignalBridge(
            CandleVisualBridgeConfig(family_id="F4", hidden_dim=24, arm_mode=arm)
        )
        for w_len in CANONICAL_WINDOW_BARS:
            h_in = torch.randn(2, 3, 24, dtype=torch.float32)
            w_in = ohlcv_60[:w_len].view(1, 1, w_len, 5).expand(2, 3, w_len, 5).contiguous()
            res = b_arm(h_in, w_in)
            assert res.arm_mode == arm
            assert res.hidden_out.shape == (2, 3, 24)
            assert res.geometric_features is not None
            assert res.geometric_features.shape == (2, 3, NUM_GEOMETRY_FEATURES)
            if arm == SignalArmMode.DENOISED_CANDLE_CNN:
                assert res.candle_images is not None
                assert res.candle_images.shape == (2, 3, NUM_CANDLE_IMAGE_CHANNELS, 32, w_len)
            else:
                assert res.candle_images is None

    # Live vectorized CPU throughput benchmark (H=32, W=20, pure PyTorch vs matplotlib!)
    renderer = CausalCandlestickImageRenderer()
    b_cnt, n_cnt, w_bars = 8, 64, 20  # 512 images/batch
    batch_w = ohlcv_60[:w_bars].view(1, 1, w_bars, 5).expand(b_cnt, n_cnt, w_bars, 5).contiguous()
    # Warmup
    _, pre_den = renderer.render_window(batch_w)
    _ = renderer.render_from_denoised_window(pre_den)

    n_iters = 5
    full_dts: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        imgs, _ = renderer.render_window(batch_w)
        full_dts.append(time.perf_counter() - t0)
    dt_full_med = sorted(full_dts)[n_iters // 2]
    full_ips = (b_cnt * n_cnt) / max(dt_full_med, 1e-9)

    rast_dts: list[float] = []
    for _ in range(n_iters):
        t1 = time.perf_counter()
        imgs_r = renderer.render_from_denoised_window(pre_den)
        rast_dts.append(time.perf_counter() - t1)
    dt_rast_med = sorted(rast_dts)[n_iters // 2]
    rast_ips = (b_cnt * n_cnt) / max(dt_rast_med, 1e-9)

    assert imgs.shape == (b_cnt, n_cnt, NUM_CANDLE_IMAGE_CHANNELS, 32, w_bars)
    assert imgs_r.shape == (b_cnt, n_cnt, NUM_CANDLE_IMAGE_CHANNELS, 32, w_bars)
    # Conservative CI-safe floor (>= 500 full / >= 2,000 raster images/sec even under heavy load)
    assert full_ips >= 500.0, f"Full denoise+render throughput too slow: {full_ips:.1f} img/s"
    assert rast_ips >= 2000.0, f"Pure rasterizer throughput too slow: {rast_ips:.1f} img/s"


def test_edge_cases_short_series_leading_absent_nan_grad_geometry_and_config_guards() -> None:
    cascade = CausalDenoisingCascade()
    renderer = CausalCandlestickImageRenderer()
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    _activate_w_out_nonzero(bridge, scale=0.2)

    o20, _ = _make_synthetic_ohlcv(t_len=20, seed=909)
    # 1. Short series T in {1, 2, 3}, W_bars=2, and 1D prefix + FP64 hidden dtype preservation
    for t_len in (1, 2, 3):
        d_short = cascade.denoise(o20[:t_len])
        assert bool(torch.isfinite(d_short.denoised_ohlcv_fp32).all().item())
        assert bool(torch.isfinite(d_short.hallucination_risk_gate_fp32).all().item())
    img_w2, _ = renderer.render_window(o20[:2])
    assert img_w2.shape == (NUM_CANDLE_IMAGE_CHANNELS, 32, 2)
    h64 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    out64 = bridge(h64, o20)
    assert out64.hidden_out.dtype == torch.float64 and out64.hidden_out.shape == (16,)

    # 2. Leading ERA_ABSENT with NaN + requires_grad on ohlcv_window -> finite & 0.0 absent grad!
    o_lead = o20.clone()
    o_lead[:6] = float("nan")
    o_lead.requires_grad_(True)
    p_lead = torch.full((20,), PRESENCE_FRESH, dtype=torch.int8)
    p_lead[:6] = PRESENCE_ERA_ABSENT
    h_lead = torch.randn(16, dtype=torch.float32, requires_grad=True)
    out_lead = bridge(h_lead, o_lead, presence_i8=p_lead)
    assert out_lead.candle_images is not None
    assert out_lead.candle_images[:, :, :6].abs().max().item() == 0.0
    out_lead.hidden_out.sum().backward()
    assert h_lead.grad is not None and bool(torch.isfinite(h_lead.grad).all().item())
    if o_lead.grad is not None:
        assert bool(torch.isfinite(o_lead.grad).all().item())
        assert o_lead.grad[:6].abs().max().item() == 0.0

    # 3. Analytical geometry checks: Marubozu vs Doji vs Balanced entropy & volume-price divergence
    raw_renderer = CausalCandlestickImageRenderer(
        CandleImageRendererConfig(denoise_before_render=False)
    )
    # Pure Doji with longer upper wick and zero volume
    o_doji = torch.tensor(np.tile([100.0, 106.0, 98.0, 100.0, 0.0], (12, 1)), dtype=torch.float64)
    img_doji, den_doji = raw_renderer.render_window(o_doji)
    assert img_doji[0].abs().max().item() == 0.0  # Doji body == 0
    assert img_doji[1].max().item() > 0.5  # Wicks visible
    assert img_doji[2].abs().max().item() == 0.0  # Zero volume histogram
    g_doji = extract_denoised_candle_geometry_fp32(den_doji)
    idx_map = {n: i for i, n in enumerate(DENOISED_GEOMETRY_FEATURE_NAMES)}
    assert abs(g_doji[idx_map["last_body_ratio"]].item()) <= 1e-6
    assert g_doji[idx_map["last_wick_asymmetry"]].item() > 0.3
    assert abs(g_doji[idx_map["marubozu_doji_entropy"]].item()) <= 1e-6

    # Exact 1/3 Marubozu + 1/3 Balanced + 1/3 Doji -> normalized entropy == 1.0!
    rows_mix = []
    for _ in range(4):
        rows_mix.append([100.0, 110.0, 100.0, 110.0, 1e5])  # Marubozu |body|/range = 1.0
        rows_mix.append([100.0, 110.0, 95.0, 106.0, 1e5])  # Balanced ~0.40
        rows_mix.append([100.0, 108.0, 92.0, 100.5, 1e5])  # Doji ~0.03
    _, den_mix = raw_renderer.render_window(torch.tensor(rows_mix, dtype=torch.float64))
    g_mix = extract_denoised_candle_geometry_fp32(den_mix)
    assert abs(g_mix[idx_map["marubozu_doji_entropy"]].item() - 1.0) <= 1e-5

    # 4. Custom end_indices in render_rolling_sequence + fail-closed invalid bounds
    imgs_sel, _ = renderer.render_rolling_sequence(o20, window_bars=5, end_indices=[0, 5, 19])
    assert imgs_sel.shape == (3, NUM_CANDLE_IMAGE_CHANNELS, 32, 5)
    with pytest.raises(ValueError, match="out of range"):
        renderer.render_rolling_sequence(o20, window_bars=5, end_indices=[20])
    with pytest.raises(ValueError, match="non-empty"):
        renderer.render_rolling_sequence(o20, window_bars=5, end_indices=[])

    # 5. Config dataclass fail-closed validation
    with pytest.raises(ValueError, match="divisible by 4"):
        CandleVisualBridgeConfig(cnn_base_channels=6)
    with pytest.raises(ValueError, match="Unsupported arm_mode"):
        CandleVisualBridgeConfig(arm_mode="invalid_arm")
    with pytest.raises(ValueError, match="volume_full_confirm_ratio"):
        CausalDenoisingConfig(volume_confirm_ratio=3.0, volume_full_confirm_ratio=2.0)
    with pytest.raises(ValueError, match="Unsupported wavelet_threshold_mode"):
        CausalDenoisingConfig(wavelet_threshold_mode="sureshrink")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 8. Pass-2 Regression & Property-Based Tests (P0-1, P1-1..P1-3, P2-1, Bwd Causality)
# ---------------------------------------------------------------------------


def test_p0_1_precision_1934_backward_and_public_entry_points_fail_closed() -> None:
    ohlcv, _ = _make_synthetic_ohlcv(t_len=20, seed=512, dtype=torch.float32)
    win = ohlcv.unsqueeze(0)  # (1, 20, 5)
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    _activate_w_out_nonzero(bridge, scale=0.25)

    # 1. backward() under active autocast(bf16) MUST raise RuntimeError(#1934)
    h1 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    out1 = bridge(h1, win)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            out1.hidden_out.square().sum().backward()

    # 2. backward() under allow_tf32=True MUST raise RuntimeError(#1934)
    h2 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    out2 = bridge(h2, win)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            out2.hidden_out.square().sum().backward()
    finally:
        enforce_strict_ieee_fp32()

    # 3. backward() under float32_matmul_precision="medium" MUST raise RuntimeError(#1934)
    h3 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    out3 = bridge(h3, win)
    try:
        torch.set_float32_matmul_precision("medium")
        with pytest.raises(RuntimeError, match="#1934"):
            out3.hidden_out.square().sum().backward()
    finally:
        enforce_strict_ieee_fp32()

    # 4. backward() under default_dtype=float16 MUST raise RuntimeError(#1934)
    h4 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    out4 = bridge(h4, win)
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="#1934"):
            out4.hidden_out.square().sum().backward()
    finally:
        torch.set_default_dtype(prev_dt)

    # 5. backward() after post-forward parameter tamper MUST raise TypeError(#1934)
    b_tamper = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    h5 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    out5 = b_tamper(h5, win)
    b_tamper.geom_proj.weight.data = b_tamper.geom_proj.weight.data.to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        out5.hidden_out.sum().backward()

    # 6. Direct autograd guard backward rejects non-FP32 grad_output fail-closed
    class _GuardCtx:
        module_ref = None

    for bad_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="#1934"):
            _StrictIEEEFP32AutogradGuard.backward(_GuardCtx(), torch.ones(4, dtype=bad_dt))

    # 7. Standalone AntiHallucinationConfidenceGate fwd + bwd #1934 guards
    gate_mod = AntiHallucinationConfidenceGate(16, 8)
    hf = torch.randn(2, 16, dtype=torch.float32, requires_grad=True)
    gv = torch.ones(2, dtype=torch.float32)
    sv = torch.full((2,), 10.0, dtype=torch.float32)
    nv = torch.full((2,), 0.5, dtype=torch.float32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            gate_mod(hf, gv, sv, nv)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            gate_mod(hf, gv, sv, nv)
    finally:
        enforce_strict_ieee_fp32()
    with pytest.raises(TypeError, match="#1934"):
        gate_mod(hf.to(torch.bfloat16), gv, sv, nv)
    with pytest.raises(TypeError, match="#1934"):
        gate_mod(hf, gv, sv, nv, scale_regime=torch.zeros((2, 2), dtype=torch.float16))
    gate_bf16 = AntiHallucinationConfidenceGate(16, 8).to(torch.bfloat16)
    with pytest.raises(TypeError, match="#1934"):
        gate_bf16(hf, gv, sv, nv)
    d_ok, _ = gate_mod(hf, gv, sv, nv)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            d_ok.sum().backward()

    # 8. render_from_denoised_window & extract_denoised_candle_geometry_fp32 reject bf16/fp16
    renderer = CausalCandlestickImageRenderer()
    den_ok = CausalDenoisingCascade().denoise(win)
    for bad_dt in (torch.bfloat16, torch.float16):
        den_bad = dataclasses.replace(
            den_ok, denoised_log_ohlc_fp32=den_ok.denoised_log_ohlc_fp32.to(bad_dt)
        )
        with pytest.raises(TypeError, match="#1934"):
            renderer.render_from_denoised_window(den_bad)
        with pytest.raises(TypeError, match="#1934"):
            extract_denoised_candle_geometry_fp32(den_bad)


def test_p1_1_ce_denoise_2_flat_bar_floor_suppresses_rounding_dust_and_micro_drift() -> None:
    renderer = CausalCandlestickImageRenderer()
    cascade = CausalDenoisingCascade()
    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    _activate_w_out_nonzero(bridge, scale=0.25)

    flat_exact = torch.tensor(
        np.tile([100.0, 100.0, 100.0, 100.0, 1e5], (20, 1)), dtype=torch.float64
    )
    flat_body_dust = torch.tensor(
        np.tile([100.0 - 5e-7, 100.0 + 5e-7, 100.0 - 5e-7, 100.0 + 5e-7, 1e5], (20, 1)),
        dtype=torch.float64,
    )
    flat_asym_dust = torch.tensor(
        np.tile([100.0, 100.0 + 5e-7, 100.0 - 1e-7, 100.0, 1e5], (20, 1)), dtype=torch.float64
    )

    _, den_flat = renderer.render_window(flat_exact)
    geom_flat = extract_denoised_candle_geometry_fp32(den_flat)
    for dust in (flat_body_dust, flat_asym_dust):
        img_d, den_d = renderer.render_window(dust)
        geom_d = extract_denoised_candle_geometry_fp32(den_d)
        # Pixel heights stay < 0.005 px (never explode to 29.09/32 px!)
        assert float(img_d[0, :, -1].abs().sum().item()) < 0.005
        assert float(img_d[1, :, -1].abs().sum().item()) < 0.005
        # Ratios stay near 0.0 (never explode to +-1.0 / +-0.667!)
        assert abs(float(geom_d[0].item())) < 0.002
        assert abs(float(geom_d[2].item())) < 0.002
        assert float((geom_d - geom_flat).norm().item()) < 0.005
        assert float(den_d.hallucination_risk_gate_fp32[-1].item()) < 0.01

    # 0.1 bps micro-drift + 5e-7 dust MUST be gated down (never gate=0.893!)
    t_grid = np.arange(20, dtype=np.float64)
    c_micro = 100.0 * np.exp(1e-5 * t_grid)
    micro = torch.tensor(
        np.stack(
            [c_micro - 5e-7, c_micro + 5e-7, c_micro - 5e-7, c_micro, np.full(20, 1e5)], axis=-1
        ),
        dtype=torch.float64,
    )
    den_micro = cascade.denoise(micro)
    assert float(den_micro.hallucination_risk_gate_fp32[-1].item()) < 0.15

    # Gradient w.r.t. ohlcv on flat window with 1e-5 perturbation stays bounded (never 1.27e6!)
    o_tiny = flat_exact.clone()
    o_tiny[-1, 3] += 1e-5
    o_tiny[-1, 1] += 1e-5
    o_tiny = o_tiny.unsqueeze(0).requires_grad_(True)
    h_t = torch.randn(1, 16, dtype=torch.float32)
    out_tiny = bridge(h_t, o_tiny)
    out_tiny.hidden_out.square().sum().backward()
    if o_tiny.grad is not None:
        assert bool(torch.isfinite(o_tiny.grad).all().item())
        assert float(o_tiny.grad.detach().abs().max().item()) < 100.0


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    dust_bp=st.floats(min_value=1e-9, max_value=5e-7),
    price_scale=st.floats(min_value=1.0, max_value=1000.0),
)
def test_hypothesis_p1_1_flat_bar_dust_stability(dust_bp: float, price_scale: float) -> None:
    d_abs = price_scale * dust_bp
    row = [price_scale - d_abs, price_scale + d_abs, price_scale - d_abs, price_scale + d_abs, 1e5]
    win = torch.tensor(np.tile(row, (12, 1)), dtype=torch.float64)
    renderer = CausalCandlestickImageRenderer()
    img, den = renderer.render_window(win)
    geom = extract_denoised_candle_geometry_fp32(den)
    assert float(img[0, :, -1].abs().sum().item()) < 0.5
    assert abs(float(geom[0].item())) < 0.02


def test_p1_2_causal_scale_regime_film_differentiates_5bps_vs_500bps() -> None:
    def _shape_window(amp: float) -> torch.Tensor:
        rng = np.random.default_rng(17)
        t_g = np.arange(20, dtype=np.float64)
        y = amp * np.sin(2.0 * math.pi * t_g / 20.0) + (amp / 20.0) * t_g
        c = 100.0 * np.exp(y)
        o = c * np.exp(0.08 * amp * rng.standard_normal(20))
        h = np.maximum(o, c) * np.exp(0.10 * amp * np.abs(rng.standard_normal(20)))
        lo = np.minimum(o, c) * np.exp(-0.10 * amp * np.abs(rng.standard_normal(20)))
        return torch.tensor(np.stack((o, h, lo, c, np.full(20, 1e5)), axis=-1), dtype=torch.float64)

    w_5bps = _shape_window(0.00025).unsqueeze(0)
    w_500bps = _shape_window(0.025).unsqueeze(0)
    h_in = torch.randn(1, 16, dtype=torch.float32)

    assert "ln_span" in DENOISED_GEOMETRY_FEATURE_NAMES
    assert "ln_causal_med_tr" in DENOISED_GEOMETRY_FEATURE_NAMES

    for arm in SignalArmMode:
        bridge = DenoisedCandleVisualSignalBridge(
            CandleVisualBridgeConfig(hidden_dim=16, arm_mode=arm)
        )
        _activate_w_out_nonzero(bridge, scale=0.3)
        o5 = bridge(h_in, w_5bps)
        o500 = bridge(h_in, w_500bps)
        assert o5.scale_regime is not None and o500.scale_regime is not None
        assert float((o500.scale_regime[0, 0] - o5.scale_regime[0, 0]).detach().item()) > 3.5
        assert float((o500.scale_regime[0, 1] - o5.scale_regime[0, 1]).detach().item()) > 3.5

        rel_diff = float(
            (o500.delta - o5.delta).detach().norm().item()
            / max(float(o500.delta.detach().norm().item()), 1e-12)
        )
        assert rel_diff >= 0.15, f"Arm {arm} blind to 100x vol shift: rel_diff={rel_diff:.4f}"

        if arm == SignalArmMode.DENOISED_CANDLE_CNN:
            assert bridge.visual_cnn is not None and o500.candle_images is not None
            z5 = torch.tensor(
                [
                    [
                        (float(o5.scale_regime[0, 0].detach().item()) - math.log(0.02)) / 2.5,
                        (float(o5.scale_regime[0, 1].detach().item()) - math.log(0.005)) / 2.5,
                    ]
                ],
                dtype=torch.float32,
            )
            z500 = torch.tensor(
                [
                    [
                        (float(o500.scale_regime[0, 0].detach().item()) - math.log(0.02)) / 2.5,
                        (float(o500.scale_regime[0, 1].detach().item()) - math.log(0.005)) / 2.5,
                    ]
                ],
                dtype=torch.float32,
            )
            v5 = bridge.visual_cnn(o500.candle_images, scale_z=z5)
            v500 = bridge.visual_cnn(o500.candle_images, scale_z=z500)
            assert float((v500 - v5).detach().abs().max().item()) > 0.1

        # Exact multiplicative price-scale invariance preserved alongside FiLM conditioning!
        for c_scale in (1e-6, 1000.0, 1e6):
            w_scaled = w_500bps.clone()
            w_scaled[..., :4] = w_scaled[..., :4] * c_scale
            o_scaled = bridge(h_in, w_scaled)
            assert (
                float((o500.hidden_out - o_scaled.hidden_out).detach().abs().max().item()) <= 1e-6
            )


def test_p1_3_close_only_1926_gap_and_rolling_left_pad_polarity() -> None:
    raw_ren = CausalCandlestickImageRenderer(CandleImageRendererConfig(denoise_before_render=False))

    # 1. Rising close-only series with interior ERA_ABSENT gap at bar 2: bar 3 rose 105 -> 110!
    c_gap = torch.tensor([100.0, 105.0, float("nan"), 110.0, 120.0, 130.0], dtype=torch.float64)
    o_gap = torch.full((6, 5), float("nan"), dtype=torch.float64)
    o_gap[:, 3] = c_gap
    pres_gap = torch.tensor([1, 1, -1, 1, 1, 1], dtype=torch.int8)
    abs6 = torch.full((6,), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    img_gap, _ = raw_ren.render_window(
        o_gap, presence_i8=pres_gap, ohlc_presence_i8=abs6, volume_presence_i8=abs6
    )
    assert float(img_gap[0, :, 3].max().item()) > 0.0
    assert float(img_gap[0, :, 3].min().item()) >= 0.0
    assert float(img_gap[0, :, 2].abs().max().item()) == 0.0

    # 2. Rolling window t=2 (W=5) on rising close-only: slot 2 is first real bar (neutral +0.5).
    c_rise = torch.tensor([100.0, 105.0, 110.0, 120.0, 130.0], dtype=torch.float64)
    o_rise = torch.full((5, 5), float("nan"), dtype=torch.float64)
    o_rise[:, 3] = c_rise
    abs5 = torch.full((5,), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    img_roll, _ = raw_ren.render_rolling_sequence(
        o_rise, window_bars=5, ohlc_presence_i8=abs5, volume_presence_i8=abs5
    )
    slot2 = img_roll[2, 0, :, 2]
    assert float(slot2.max().item()) > 0.0
    assert float(slot2.min().item()) >= 0.0
    assert float(slot2.max().item()) <= 0.5 + 1e-6


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(gap_idx=st.integers(min_value=1, max_value=4))
def test_hypothesis_p1_3_monotone_rising_close_only_never_negative(gap_idx: int) -> None:
    prices = [100.0 * (1.05**i) for i in range(7)]
    c_t = torch.tensor(prices, dtype=torch.float64)
    c_t[gap_idx] = float("nan")
    ohlcv = torch.full((7, 5), float("nan"), dtype=torch.float64)
    ohlcv[:, 3] = c_t
    pres = torch.full((7,), PRESENCE_FRESH, dtype=torch.int8)
    pres[gap_idx] = PRESENCE_ERA_ABSENT
    abs7 = torch.full((7,), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    raw_ren = CausalCandlestickImageRenderer(CandleImageRendererConfig(denoise_before_render=False))
    img, _ = raw_ren.render_window(
        ohlcv, presence_i8=pres, ohlc_presence_i8=abs7, volume_presence_i8=abs7
    )
    assert float(img[0].min().item()) >= 0.0
    assert float(img[0, :, gap_idx + 1].max().item()) > 0.0


def test_p2_1_sg_exp_decay_config_bounds_and_degenerate_shape_guards() -> None:
    for bad_decay in (1e-50, 1e-300, 0.05):
        with pytest.raises(ValueError, match="exp_decay"):
            compute_causal_savitzky_golay_kernels_fp64(11, poly_order=2, exp_decay=bad_decay)
        with pytest.raises(ValueError, match="sg_exp_decay"):
            CausalDenoisingConfig(sg_exp_decay=bad_decay)

    with pytest.raises(ValueError, match="hampel_min_obs"):
        CausalDenoisingConfig(hampel_window=5, hampel_min_obs=10)

    with pytest.raises(ValueError, match="wavelet_levels"):
        CausalDenoisingConfig(wavelet_levels=1050)

    ohlcv, _ = _make_synthetic_ohlcv(t_len=12, seed=71)
    den = CausalDenoisingCascade().denoise(ohlcv)
    den_w0 = dataclasses.replace(den, denoised_ohlcv_fp32=den.denoised_ohlcv_fp32[:0, :])
    with pytest.raises(ValueError, match="W_bars >= 1"):
        extract_denoised_candle_geometry_fp32(den_w0)

    bridge = DenoisedCandleVisualSignalBridge(CandleVisualBridgeConfig(hidden_dim=16))
    with pytest.raises(ValueError, match="ndim >= 1"):
        bridge(torch.tensor(1.0, dtype=torch.float32), ohlcv)


@pytest.mark.parametrize("arm_mode", list(SignalArmMode))
def test_exact_zero_backward_causality_forward_sequence(arm_mode: SignalArmMode) -> None:
    t_len, t_cut, w_bars = 24, 13, 5
    o_base, _ = _make_synthetic_ohlcv(t_len=t_len, seed=303)
    o_seq1 = o_base.unsqueeze(0).clone().requires_grad_(True)
    torch.manual_seed(81)
    h_seq1 = torch.randn(1, t_len, 16, dtype=torch.float32, requires_grad=True)

    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F1", hidden_dim=16, arm_mode=arm_mode)
    )
    _activate_w_out_nonzero(bridge, scale=0.3)

    out1 = bridge.forward_sequence(h_seq1, o_seq1, window_bars=w_bars)
    out1.hidden_out[:, : t_cut + 1].square().sum().backward()
    assert h_seq1.grad is not None
    h_g1 = h_seq1.grad.detach().clone()
    o_g1 = None if o_seq1.grad is None else o_seq1.grad.detach().clone()
    p_g1 = {k: p.grad.detach().clone() for k, p in bridge.named_parameters() if p.grad is not None}
    assert float(h_g1[:, t_cut + 1 :].abs().max().item()) == 0.0
    if o_g1 is not None:
        assert float(o_g1[:, t_cut + 1 :].abs().max().item()) == 0.0

    bridge.zero_grad()
    o_seq2 = o_base.unsqueeze(0).clone()
    o_seq2[:, t_cut + 1 :, :4] = o_seq2[:, t_cut + 1 :, :4] * 25.0
    o_seq2[:, t_cut + 1 :, 4] = 8e8
    o_seq2.requires_grad_(True)
    h_seq2 = h_seq1.detach().clone()
    h_seq2[:, t_cut + 1 :] = -99.0
    h_seq2.requires_grad_(True)

    out2 = bridge.forward_sequence(h_seq2, o_seq2, window_bars=w_bars)
    out2.hidden_out[:, : t_cut + 1].square().sum().backward()
    assert h_seq2.grad is not None
    assert float((h_g1[:, : t_cut + 1] - h_seq2.grad[:, : t_cut + 1]).abs().max().item()) == 0.0
    if o_g1 is not None and o_seq2.grad is not None:
        assert float((o_g1[:, : t_cut + 1] - o_seq2.grad[:, : t_cut + 1]).abs().max().item()) == 0.0
    for k, gb in p_g1.items():
        gm = dict(bridge.named_parameters())[k].grad
        assert gm is not None
        assert float((gb - gm).abs().max().item()) == 0.0, f"Bwd causality drift in {k}"


# ===========================================================================
# Section 9 — Pass-2 Audit Remediation Regression Tests (P1-1, P1-2, P2-1, P2-2)
# ===========================================================================


def _run_under_1934_violation(mode: str, fn: Any) -> None:
    """Invoke ``fn()`` under one of the 4 strict #1934 runtime policy violations."""
    if mode == "autocast_bf16":
        with pytest.raises(RuntimeError, match="1934"):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                fn()
    elif mode == "allow_tf32":
        prev = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            with pytest.raises(RuntimeError, match="1934"):
                fn()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
    elif mode == "matmul_medium":
        prev_prec = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium")
            with pytest.raises(RuntimeError, match="1934"):
                fn()
        finally:
            torch.set_float32_matmul_precision(prev_prec)
    elif mode == "default_fp16":
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            with pytest.raises(RuntimeError, match="1934"):
                fn()
        finally:
            torch.set_default_dtype(prev_dt)
    else:
        raise AssertionError(f"Unknown mode: {mode}")


def test_pass3_p1_1_backward_1934_guards_non_module_and_auxiliary_outputs() -> None:
    base, _ = _make_synthetic_ohlcv(t_len=20, seed=401)
    cascade = CausalDenoisingCascade(CausalDenoisingConfig())
    ren_den = CausalCandlestickImageRenderer(CandleImageRendererConfig(image_height=32))
    ren_raw = CausalCandlestickImageRenderer(
        CandleImageRendererConfig(image_height=32, denoise_before_render=False)
    )
    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F1", hidden_dim=16)
    )
    _activate_w_out_nonzero(bridge, scale=0.25)

    modes = ("autocast_bf16", "allow_tf32", "matmul_medium", "default_fp16")
    diff_cascade_fields = (
        "denoised_ohlcv_fp32",
        "denoised_log_ohlc_fp32",
        "denoised_log_close_fp32",
        "trend_level_log_fp32",
        "causal_slope_fp32",
        "causal_curvature_fp32",
    )

    for mode in modes:
        # 1. All 6 differentiable CausalDenoisingCascade.denoise outputs
        for fname in diff_cascade_fields:
            xr = base.unsqueeze(0).clone().requires_grad_(True)
            den = cascade.denoise(xr)
            t_out = getattr(den, fname)
            assert t_out.requires_grad, f"{fname} must be differentiable"
            _run_under_1934_violation(mode, lambda t=t_out: t.square().sum().backward())

        # 2. Renderer (denoised, raw passthrough, and rolling sequence)
        for ren in (ren_den, ren_raw):
            xr = base.unsqueeze(0).clone().requires_grad_(True)
            img, den_r = ren.render_window(xr)
            assert img.requires_grad
            _run_under_1934_violation(mode, lambda t=img: t.square().sum().backward())
            xr2 = base.unsqueeze(0).clone().requires_grad_(True)
            _, den_r2 = ren.render_window(xr2)
            assert den_r2.denoised_ohlcv_fp32.requires_grad
            _run_under_1934_violation(
                mode, lambda t=den_r2.denoised_ohlcv_fp32: t.square().sum().backward()
            )
            _ = den_r

        xr_seq = base.unsqueeze(0).clone().requires_grad_(True)
        img_seq, _ = ren_den.render_rolling_sequence(xr_seq, window_bars=5)
        assert img_seq.requires_grad
        _run_under_1934_violation(mode, lambda t=img_seq: t.square().sum().backward())

        # 3. extract_denoised_candle_geometry_fp32 (denoised + raw)
        for ren in (ren_den, ren_raw):
            xr_g = base.unsqueeze(0).clone().requires_grad_(True)
            _, den_g = ren.render_window(xr_g)
            geom = extract_denoised_candle_geometry_fp32(den_g)
            assert geom.requires_grad
            _run_under_1934_violation(mode, lambda t=geom: t.square().sum().backward())

        # 4. Auxiliary CandleSignalBridgeOutput tensors
        for aux_name in (
            "candle_images",
            "geometric_features",
            "denoised_ohlcv",
            "scale_regime",
        ):
            xr_b = base.unsqueeze(0).clone().requires_grad_(True)
            h_b = torch.zeros(1, 16, dtype=torch.float32, requires_grad=True)
            out_b = bridge(h_b, xr_b)
            t_aux = getattr(out_b, aux_name)
            assert t_aux is not None and t_aux.requires_grad
            _run_under_1934_violation(mode, lambda t=t_aux: t.square().sum().backward())

    # 5. Literal bf16 autocast loss repro from Pass 2 audit report
    xr_lit = base.unsqueeze(0).clone().requires_grad_(True)
    img_lit, _ = ren_den.render_window(xr_lit)
    proj = torch.ones(20, 20, dtype=torch.float32) * 0.05
    with pytest.raises(RuntimeError, match="1934"):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            (img_lit @ proj).square().sum().backward()

    # 6. Mid-graph floating bf16 buffer tamper on bridge fails closed in backward()
    bridge_buf = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F2", hidden_dim=16)
    )
    _activate_w_out_nonzero(bridge_buf, scale=0.25)
    xr_t = base.unsqueeze(0).clone().requires_grad_(True)
    h_t = torch.zeros(1, 16, dtype=torch.float32, requires_grad=True)
    out_t = bridge_buf(h_t, xr_t)
    bridge_buf.register_buffer("_tamper_bf16", torch.zeros(1, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="1934"):
        out_t.hidden_out.square().sum().backward()


@pytest.mark.parametrize(
    ("sg_window", "sg_exp_decay"),
    [(24, 0.1), (40, 0.2), (100, 0.5), (350, 0.1), (24, 1.0)],
)
def test_pass3_p1_2_masked_sg_wls_rank_safe_under_extreme_decay_and_halts(
    sg_window: int, sg_exp_decay: float
) -> None:
    cas = CausalDenoisingCascade(
        CausalDenoisingConfig(sg_window=sg_window, sg_poly_order=2, sg_exp_decay=sg_exp_decay)
    )
    patterns = (
        (0, sg_window - 2, sg_window - 1),
        (0, 1, sg_window - 1),
        (0, sg_window - 1),
        (0, 1, 2),
    )
    for idxs in patterns:
        x = torch.full((1, sg_window, 5), float("nan"), dtype=torch.float64)
        p = torch.full((1, sg_window), PRESENCE_ERA_ABSENT, dtype=torch.int8)
        for j, i in enumerate(idxs):
            v = 100.0 + 2.5 * j
            x[0, i] = torch.tensor([v, v * 1.01, v * 0.99, v, 1e5], dtype=torch.float64)
            p[0, i] = PRESENCE_FRESH
        x_req = x.clone().requires_grad_(True)
        out = cas.denoise(x_req, presence_i8=p)
        assert torch.isfinite(out.denoised_ohlcv_fp32).all().item()
        assert torch.isfinite(out.trend_level_log_fp32).all().item()
        assert torch.isfinite(out.causal_slope_fp32).all().item()
        assert torch.isfinite(out.causal_curvature_fp32).all().item()
        loss = (
            out.trend_level_log_fp32.square().sum()
            + out.causal_slope_fp32.square().sum()
            + out.causal_curvature_fp32.square().sum()
        )
        loss.backward()
        assert x_req.grad is not None
        assert torch.isfinite(x_req.grad).all().item()

    # Well-conditioned gapped quadratic must still reproduce exact (c0, c1, c2) & 0.0 batch bleed
    tau = torch.arange(-10, 1, dtype=torch.float64)
    c0, c1, c2 = 4.6, -0.03, 0.004
    y_quad = (c0 + c1 * tau + 0.5 * c2 * tau * tau).unsqueeze(0)
    v_quad = torch.ones((1, 11), dtype=torch.bool)
    v_quad[0, 3] = False
    v_quad[0, 7] = False
    lv1, sl1, cv1 = _masked_sg_wls_batch_fp64(y_quad, v_quad, poly_order=2, exp_decay=0.92)
    assert abs(float(lv1[0].item()) - c0) < 1e-12
    assert abs(float(sl1[0].item()) - c1) < 1e-12
    assert abs(float(cv1[0].item()) - c2) < 1e-12

    y_pair = torch.cat((y_quad, y_quad * -17.0 + 99.0), dim=0)
    v_pair = torch.cat((v_quad, torch.zeros_like(v_quad)), dim=0)
    v_pair[1, 0] = True
    lv2, sl2, cv2 = _masked_sg_wls_batch_fp64(y_pair, v_pair, poly_order=2, exp_decay=0.92)
    assert float((lv1[0] - lv2[0]).abs().item()) == 0.0
    assert float((sl1[0] - sl2[0]).abs().item()) == 0.0
    assert float((cv1[0] - cv2[0]).abs().item()) == 0.0


@pytest.mark.parametrize("arm_mode", list(SignalArmMode))
def test_pass3_p2_1_fp64_fm8_prefix_ohlcv_grad_exact_zero(arm_mode: SignalArmMode) -> None:
    w_bars = 20
    us_o, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=501, base_price=150.0)
    cr_o, _ = _make_synthetic_ohlcv(t_len=w_bars, seed=502, base_price=42000.0)
    o_base = torch.stack((us_o, cr_o), dim=0).unsqueeze(0).to(torch.float64).requires_grad_(True)
    fm8_ids = torch.tensor(
        [
            [
                encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
                encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
            ]
        ],
        dtype=torch.int64,
    )
    torch.manual_seed(77)
    h_base = torch.randn(1, 2, 24, dtype=torch.float32, requires_grad=True)
    bridge = DenoisedCandleVisualSignalBridge(
        CandleVisualBridgeConfig(family_id="F4", hidden_dim=24, arm_mode=arm_mode)
    )
    _activate_w_out_nonzero(bridge, scale=0.35)

    out_base = bridge(h_base, o_base, fm8_partition_ids=fm8_ids)
    out_base.hidden_out[0, 0].square().sum().backward()
    assert o_base.grad is not None and h_base.grad is not None
    og_base = o_base.grad[0, 0].detach().clone()
    hg_base = h_base.grad[0, 0].detach().clone()
    assert float(o_base.grad[0, 1].abs().max().item()) == 0.0

    bridge.zero_grad()
    o_mut = o_base.detach().clone()
    o_mut[0, 1] = float("nan")
    o_mut.requires_grad_(True)
    p_mut = torch.full((1, 2, w_bars), PRESENCE_FRESH, dtype=torch.int8)
    p_mut[0, 1, :] = PRESENCE_ERA_ABSENT
    h_mut = h_base.detach().clone()
    h_mut[0, 1] = -88.0
    h_mut.requires_grad_(True)

    out_mut = bridge(h_mut, o_mut, presence_i8=p_mut, fm8_partition_ids=fm8_ids)
    out_mut.hidden_out[0, 0].square().sum().backward()
    assert o_mut.grad is not None and h_mut.grad is not None
    assert float((out_base.hidden_out[0, 0] - out_mut.hidden_out[0, 0]).abs().max().item()) == 0.0
    assert float((hg_base - h_mut.grad[0, 0]).abs().max().item()) == 0.0
    # Both prefix [0..sg_window-2] and steady [sg_window-1..W-1] FP64 grads must be 0.000e+00!
    assert float((og_base - o_mut.grad[0, 0]).abs().max().item()) == 0.0
    assert float(o_mut.grad[0, 1].abs().max().item()) == 0.0


def test_pass3_p2_2_renderer_flat_bar_ch4_continuity_and_close_only_deadband() -> None:
    ren_raw = CausalCandlestickImageRenderer(
        CandleImageRendererConfig(image_height=32, denoise_before_render=False)
    )
    ren_den = CausalCandlestickImageRenderer(CandleImageRendererConfig(image_height=32))

    # 1. Raw-mode Ch4 continuity: exact flat 100.0 vs 5e-7 rounding dust (zero step jump!)
    w_flat = torch.full((1, 20, 5), 100.0, dtype=torch.float64)
    w_flat[..., 4] = 1e4
    w_dust = w_flat.clone()
    w_dust[0, 10:, 1] = 100.0 + 5e-7
    w_dust[0, 10:, 3] = 100.0 + 5e-7
    img_flat, _ = ren_raw.render_window(w_flat)
    img_dust, _ = ren_raw.render_window(w_dust)
    ch4_jump = float((img_dust[0, 4] - img_flat[0, 4]).abs().max().item())
    assert ch4_jump < 1e-3, f"Unexpected raw Ch4 discontinuity on 5e-7 dust: {ch4_jump}"

    # Also continuous across the FLAT_BAR_LOG_SPAN_FLOOR = 1e-4 boundary
    def _span_win(log_span: float) -> torch.Tensor:
        w = torch.full((1, 20, 5), 100.0, dtype=torch.float64)
        w[..., 4] = 1e4
        hi = 100.0 * math.exp(0.5 * log_span)
        lo = 100.0 * math.exp(-0.5 * log_span)
        w[0, :, 1] = hi
        w[0, :, 2] = lo
        w[0, 10:, 3] = hi
        w[0, :10, 3] = lo
        return w

    img_lo, _ = ren_raw.render_window(_span_win(0.95 * FLAT_BAR_LOG_SPAN_FLOOR))
    img_hi, _ = ren_raw.render_window(_span_win(1.05 * FLAT_BAR_LOG_SPAN_FLOOR))
    assert float((img_hi[0, 4] - img_lo[0, 4]).abs().max().item()) < 0.05

    # 2. Close-only 1926 rounding dust stays neutral (+0.5 sign), real >= 2 bps moves retain +/-1
    c_dust = torch.tensor(
        [100.0, 100.0 + 5e-7, 100.0 - 5e-7, 100.0 + 3e-7, 100.0 - 2e-7], dtype=torch.float64
    )
    o_co_dust = torch.full((1, 5, 5), float("nan"), dtype=torch.float64)
    o_co_dust[0, :, 3] = c_dust
    pres = torch.full((1, 5), PRESENCE_FRESH, dtype=torch.int8)
    absent = torch.full((1, 5), PRESENCE_ERA_ABSENT, dtype=torch.int8)
    for ren in (ren_raw, ren_den):
        img_co, _ = ren.render_window(
            o_co_dust, presence_i8=pres, ohlc_presence_i8=absent, volume_presence_i8=absent
        )
        assert float(img_co[0, 0].min().item()) >= 0.0
        col_sums = img_co[0, 0].sum(dim=0)
        # Neutral marker sum = +0.5 * (2 * 0.55 px) = +0.55 (NOT flipping to +/-1.10!)
        assert torch.allclose(col_sums, torch.full_like(col_sums, 0.55), atol=1e-4)

    c_real = torch.tensor([100.0, 100.03, 99.97, 100.05, 99.95], dtype=torch.float64)
    o_co_real = torch.full((1, 5, 5), float("nan"), dtype=torch.float64)
    o_co_real[0, :, 3] = c_real
    img_real, _ = ren_raw.render_window(
        o_co_real, presence_i8=pres, ohlc_presence_i8=absent, volume_presence_i8=absent
    )
    real_sums = img_real[0, 0].sum(dim=0)
    assert math.isclose(float(real_sums[0].item()), 0.55, abs_tol=1e-3)
    assert float(real_sums[1].item()) > 0.9
    assert float(real_sums[2].item()) < -0.9
    assert float(real_sums[3].item()) > 0.9
    assert float(real_sums[4].item()) < -0.9

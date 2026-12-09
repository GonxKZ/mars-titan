"""Comprehensive adversarial test suite for V15 External SOTA Rivals Benchmark Suite.

Verifies all 6 clean Mode-A external SOTA rivals (``EXT-1..EXT-6``), ``KronosQuarantineGuard``
(``EXT-KRONOS`` hard cutoff ``2024-06-30``), ``ExternalSotaVictoryGate`` (``K_total = 51``),
pure IEEE-754 ``FP32`` + upward ``FP64`` reductions (``#1934``, fwd & bwd), ``0.000e+00``
future causality (with ``NaN`` injection), ``0.000e+00`` ``FM-8`` cross-market isolation
(with ``1e6`` and ``NaN`` injection), honest ``ERA_ABSENT (-1)`` masking, direct ``B7``
45-metric consumption, and 6 ``derandomize=True`` Hypothesis property tests (``#1694``).
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterator
from contextlib import contextmanager

import exchange_calendars as xcals
import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.external_sota_rivals_suite import (
    CANONICAL_EXTERNAL_RIVAL_IDS,
    CANONICAL_FIVE_FAMILIES,
    CANONICAL_K_TOTAL,
    EXTERNAL_RIVAL_ROLE,
    KRONOS_EARLIEST_CLEAN_TS_NS,
    KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS,
    NUM_CANONICAL_QUANTILES,
    QUARANTINED_KRONOS_RIVAL_ID,
    CandidateSeriesInput,
    CausalLeftMovingAverage,
    DLinearExternalConfig,
    DLinearExternalRival,
    ExternalRivalMetadata,
    ExternalRivalSeriesInput,
    ExternalSotaRivalRegistry,
    ExternalSotaVictoryGate,
    ExternalSotaVictoryGateConfig,
    ITransformerExternalConfig,
    ITransformerExternalRival,
    KronosQuarantineGuard,
    MasterAAAI24ExternalConfig,
    MasterAAAI24ExternalRival,
    MonotoneQuantile19Head,
    PatchTSTExternalConfig,
    PatchTSTExternalRival,
    PeriodicNumericalEmbedding,
    PrecisionPolicyViolationError,
    PretrainContaminationError,
    PurgedGBDTExternalAdapter,
    PurgedGBDTExternalConfig,
    StrictIEEEFP32AutogradGuard,
    TabMBatchEnsembleLinear,
    TabMRealMLPExternalConfig,
    TabMRealMLPExternalRival,
    _calibrate_quantiles_from_residuals_fp64,
    _require_finite_float,
    _run_scale_safe_mcs_fp64,
    _validate_timestamps_ns,
    assert_strict_ieee_fp32_runtime,
    causal_scale_only_rms_normalize,
    compute_embargoed_cscv_pbo_fp64,
    enforce_strict_ieee_fp32,
    extract_point_prediction,
    strict_fp32_backward,
    to_b7_panel_inputs,
)
from mars_titan.v15.tier_b.gbdt_neural_residual import PurgedGBDTTeacherConfig
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    CANONICAL_45_METRIC_NAMES,
    MetricEvaluationRecord,
    V15Canonical45MetricsEngine,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import compute_fm8_partition_codes

# ---------------------------------------------------------------------------
# Deterministic Fixtures & Helpers
# ---------------------------------------------------------------------------

_US_EQ_CODE = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
_CN_EQ_CODE = int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)
_CR_SPOT_CODE = int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_SPOT)


@contextmanager
def _preserve_torch_precision_flags() -> Iterator[None]:
    prev_default = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(prev_default)
        enforce_strict_ieee_fp32()


def _make_utc_ns(year: int, month: int, day: int, hour: int = 14, minute: int = 30) -> int:
    stamp = dt.datetime(year, month, day, hour, minute, 0, tzinfo=dt.UTC)
    delta = stamp - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


def _build_weekday_timestamps_ns(start_date: dt.date, count: int, hour: int = 14) -> np.ndarray:
    out: list[int] = []
    cur = start_date
    epoch = dt.date(1970, 1, 1)
    while len(out) < count:
        if cur.weekday() < 5:
            days = (cur - epoch).days
            out.append(days * NS_PER_DAY + hour * 3_600 * 1_000_000_000)
        cur += dt.timedelta(days=1)
    return np.array(out, dtype=np.int64)


def _build_neural_rival(
    rival_id: str,
    *,
    input_dim: int = 6,
    num_horizons: int = 2,
    output_mode: str = "quantiles_19",
    lookback: int = 8,
) -> torch.nn.Module:
    if rival_id == "EXT-2":
        return TabMRealMLPExternalRival(
            TabMRealMLPExternalConfig(
                input_dim=input_dim,
                num_horizons=num_horizons,
                d_model=16,
                num_layers=2,
                ensemble_size=4,
                num_frequencies=3,
                embed_dim_per_feature=4,
                output_mode=output_mode,  # type: ignore[arg-type]
                init_seed=202,
            )
        )
    if rival_id == "EXT-3":
        return MasterAAAI24ExternalRival(
            MasterAAAI24ExternalConfig(
                input_dim=input_dim,
                num_horizons=num_horizons,
                d_model=16,
                t_nhead=4,
                s_nhead=2,
                num_layers=1,
                output_mode=output_mode,  # type: ignore[arg-type]
                init_seed=303,
            )
        )
    if rival_id == "EXT-4":
        return PatchTSTExternalRival(
            PatchTSTExternalConfig(
                input_dim=input_dim,
                num_horizons=num_horizons,
                patch_len=3,
                stride=2,
                d_model=16,
                n_heads=4,
                num_layers=2,
                norm_window=8,
                max_patches=16,
                output_mode=output_mode,  # type: ignore[arg-type]
                init_seed=404,
            )
        )
    if rival_id == "EXT-5":
        return ITransformerExternalRival(
            ITransformerExternalConfig(
                input_dim=input_dim,
                lookback=lookback,
                num_horizons=num_horizons,
                d_model=16,
                n_heads=4,
                num_layers=2,
                output_mode=output_mode,  # type: ignore[arg-type]
                init_seed=505,
            )
        )
    if rival_id == "EXT-6":
        return DLinearExternalRival(
            DLinearExternalConfig(
                input_dim=input_dim,
                lookback=lookback,
                kernel_size=4,
                num_horizons=num_horizons,
                d_hidden=16,
                individual=True,
                output_mode=output_mode,  # type: ignore[arg-type]
                init_seed=606,
            )
        )
    raise ValueError(f"Unknown neural rival_id={rival_id!r}")


_NEURAL_RIVAL_IDS = ("EXT-2", "EXT-3", "EXT-4", "EXT-5", "EXT-6")


def _make_mixed_fm8_ids() -> np.ndarray:
    """6 assets across 3 distinct legal FM-8 partitions: 2 US, 2 CN, 2 CRYPTO."""
    mkts = np.array(
        [
            MarketId.US_EQ,
            MarketId.US_EQ,
            MarketId.CN_A,
            MarketId.CN_A,
            MarketId.CRYPTO_24X7,
            MarketId.CRYPTO_24X7,
        ],
        dtype=np.int64,
    )
    insts = np.array(
        [
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_SPOT,
        ],
        dtype=np.int64,
    )
    return compute_fm8_partition_codes(mkts, insts)


def _build_exchange_open_timestamps_ns(
    calendar_name: str, start_date: str, count: int
) -> np.ndarray:
    cal = xcals.get_calendar(calendar_name)
    end_d = dt.date.fromisoformat(start_date) + dt.timedelta(days=count * 3 + 30)
    sessions = cal.sessions_in_range(start_date, end_d.isoformat())[:count]
    assert len(sessions) == count
    # Add 5 minutes after official open so origin lies strictly inside verified open session.
    return np.array(
        [int(cal.session_open(s).value) + 300_000_000_000 for s in sessions],
        dtype=np.int64,
    )


def _make_gbdt_panel(
    *,
    n_sessions: int = 38,
    n_us: int = 4,
    n_cn: int = 4,
    n_features: int = 5,
    n_horizons: int = 2,
    seed: int = 77,
    cn_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Build deterministic multi-market Mode-A panel satisfying B1 exchange-calendar clocks."""
    rng = np.random.default_rng(seed)
    us_ts = _build_exchange_open_timestamps_ns("XNYS", "2022-02-01", n_sessions)
    cn_ts = _build_exchange_open_timestamps_ns("XSHG", "2022-02-01", n_sessions)
    rows_x: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    rows_sess: list[np.ndarray] = []
    rows_mkt: list[np.ndarray] = []
    rows_inst: list[np.ndarray] = []
    rows_dec: list[np.ndarray] = []
    rows_pub: list[np.ndarray] = []
    rows_mat: list[np.ndarray] = []

    w_us = np.linspace(0.015, -0.01, n_features)
    w_cn = np.linspace(-0.012, 0.018, n_features)

    for s in range(n_sessions):
        xu = rng.standard_normal((n_us, n_features)).astype(np.float64)
        xc = (rng.standard_normal((n_cn, n_features)) * cn_scale).astype(np.float64)
        yu_base = xu @ w_us + 0.005 * rng.standard_normal(n_us)
        yc_base = (xc / max(abs(cn_scale), 1e-9)) @ w_cn + 0.005 * rng.standard_normal(n_cn)
        yu = np.column_stack(
            [yu_base + 0.002 * h * xu[:, h % n_features] for h in range(n_horizons)]
        )
        yc = np.column_stack(
            [
                yc_base - 0.002 * h * (xc[:, h % n_features] / max(abs(cn_scale), 1e-9))
                for h in range(n_horizons)
            ]
        )

        rows_x.extend([xu, xc])
        rows_y.extend([yu, yc])
        rows_sess.extend([np.full(n_us, s, dtype=np.int64), np.full(n_cn, s, dtype=np.int64)])
        rows_mkt.extend(
            [
                np.full(n_us, int(MarketId.US_EQ), dtype=np.int64),
                np.full(n_cn, int(MarketId.CN_A), dtype=np.int64),
            ]
        )
        rows_inst.extend(
            [
                np.full(n_us, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
                np.full(n_cn, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64),
            ]
        )
        rows_dec.extend(
            [np.full(n_us, us_ts[s], dtype=np.int64), np.full(n_cn, cn_ts[s], dtype=np.int64)]
        )
        rows_pub.extend(
            [
                np.full(n_us, us_ts[s] - 60_000_000_000, dtype=np.int64),
                np.full(n_cn, cn_ts[s] - 60_000_000_000, dtype=np.int64),
            ]
        )
        rows_mat.extend(
            [
                np.full(n_us, us_ts[s] + NS_PER_DAY, dtype=np.int64),
                np.full(n_cn, cn_ts[s] + NS_PER_DAY, dtype=np.int64),
            ]
        )

    return {
        "x": np.vstack(rows_x).astype(np.float32),
        "y": np.vstack(rows_y).astype(np.float32),
        "session_ids": np.concatenate(rows_sess),
        "market_ids": np.concatenate(rows_mkt),
        "instrument_types": np.concatenate(rows_inst),
        "decision_ts_ns": np.concatenate(rows_dec),
        "public_avail_ts_ns": np.concatenate(rows_pub),
        "matured_at_ts_ns": np.concatenate(rows_mat),
    }


def _make_victory_series(
    *,
    n_sessions: int = 260,
    cand_mu: float = 0.0028,
    cand_sigma: float = 0.0080,
    cand_crps_mu: float = 0.0085,
    rival_mu: float = 0.0005,
    rival_sigma: float = 0.0100,
    rival_crps_mu: float = 0.0105,
    seed: int = 1234,
) -> tuple[CandidateSeriesInput, dict[str, ExternalRivalSeriesInput]]:
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n_sessions) * 0.003
    r_cand = (cand_mu + 0.3 * common + rng.standard_normal(n_sessions) * cand_sigma).astype(
        np.float64
    )
    c_cand = np.clip(cand_crps_mu + 0.0008 * rng.standard_normal(n_sessions), 1e-4, None).astype(
        np.float64
    )

    rivals: dict[str, ExternalRivalSeriesInput] = {}
    for idx, rid in enumerate(CANONICAL_EXTERNAL_RIVAL_IDS):
        r_j = (
            rival_mu + 0.00004 * idx + 0.3 * common + rng.standard_normal(n_sessions) * rival_sigma
        ).astype(np.float64)
        c_j = np.clip(
            rival_crps_mu + 0.00015 * idx + 0.0009 * rng.standard_normal(n_sessions),
            1e-4,
            None,
        ).astype(np.float64)
        rivals[rid] = ExternalRivalSeriesInput(
            rival_id=rid,
            net_returns_2x=r_j,
            crps_mix_by_session=c_j,
        )

    cand = CandidateSeriesInput(
        candidate_id="F5_omni_apex_winner",
        family_id="F5",
        net_returns_2x=r_cand,
        crps_mix_by_session=c_cand,
    )
    return cand, rivals


# ---------------------------------------------------------------------------
# 1. Registry, Role Seal & Strictly 5 Canonical Families (Zero 6th Family)
# ---------------------------------------------------------------------------


def test_registry_locks_external_role_and_five_canonical_families() -> None:
    reg = ExternalSotaRivalRegistry()
    assert reg.canonical_families == ("F1", "F2", "F3", "F4", "F5")
    assert reg.k_total == 51 == CANONICAL_K_TOTAL
    assert reg.mode_a_rival_ids() == ("EXT-1", "EXT-2", "EXT-3", "EXT-4", "EXT-5", "EXT-6")
    assert len(reg.specs) == 7

    for rid in CANONICAL_EXTERNAL_RIVAL_IDS:
        spec = reg.get(rid)
        assert spec.role == EXTERNAL_RIVAL_ROLE
        assert spec.is_canonical_family is False
        assert spec.mode_a_eligible is True
        assert spec.canonical_families == CANONICAL_FIVE_FAMILIES

    k_spec = reg.get(QUARANTINED_KRONOS_RIVAL_ID)
    assert k_spec.mode_a_eligible is False
    assert k_spec.pretrain_cutoff_date == "2024-06-30"
    assert k_spec.earliest_clean_ts_ns == KRONOS_EARLIEST_CLEAN_TS_NS

    # Digest determinism & immutability
    d1 = reg.digest_sha256()
    d2 = ExternalSotaRivalRegistry().digest_sha256()
    assert d1 == d2 and len(d1) == 64
    with pytest.raises(TypeError):
        reg.specs["F6"] = k_spec  # type: ignore[index]

    # Reject any attempt to impersonate a 6th family or flip role
    with pytest.raises(ValueError, match="FORBIDDEN_FAMILY_ALIAS"):
        ExternalRivalMetadata(
            rival_id="F6", name="Fake6", paradigm="p", citation="c", param_count=0
        )
    with pytest.raises(ValueError, match="INVALID_EXTERNAL_RIVAL_ROLE"):
        ExternalRivalMetadata(
            rival_id="EXT-9",
            name="BadRole",
            paradigm="p",
            citation="c",
            param_count=0,
            role="CANONICAL_FAMILY",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="canonical family"):
        ExternalRivalMetadata(
            rival_id="EXT-9",
            name="BadFlag",
            paradigm="p",
            citation="c",
            param_count=0,
            is_canonical_family=True,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 2. Pure FP32 Params, Monotone 19Q, Live Gradients & Isolated Init RNG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
@pytest.mark.parametrize("output_mode", ["quantiles_19", "point"])
def test_neural_rivals_fp32_params_shapes_and_all_live_gradients(
    rival_id: str, output_mode: str
) -> None:
    enforce_strict_ieee_fp32()
    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()
    model = _build_neural_rival(rival_id, input_dim=6, num_horizons=2, output_mode=output_mode)
    # Isolated init RNG: global state must remain bit-exact untouched!
    assert torch.equal(rng_before, torch.get_rng_state())

    meta = model.describe()  # type: ignore[operator]
    assert meta.role == EXTERNAL_RIVAL_ROLE
    assert meta.is_canonical_family is False
    assert meta.param_count > 0

    for pname, p in model.named_parameters():
        assert p.dtype == torch.float32, f"{rival_id}.{pname} dtype={p.dtype}"
    for bname, b in model.named_buffers():
        if b.is_floating_point():
            assert b.dtype == torch.float32, f"{rival_id}.{bname} dtype={b.dtype}"

    gen = torch.Generator().manual_seed(123)
    x = torch.randn(2, 6, 12, 6, generator=gen, dtype=torch.float32)
    x.requires_grad_(True)
    fm8 = _make_mixed_fm8_ids()
    ts = _build_weekday_timestamps_ns(dt.date(2023, 1, 2), 12)

    out = model(x, fm8_partition_ids=fm8, timestamps_ns=ts)
    assert out.dtype == torch.float32
    assert bool(torch.isfinite(out).all().item())
    if output_mode == "quantiles_19":
        assert out.shape == (2, 6, 2, NUM_CANONICAL_QUANTILES)
        diffs = out[..., 1:] - out[..., :-1]
        assert bool((diffs >= 0.0).all().item()), f"{rival_id} quantile crossing detected!"
        pt_med = extract_point_prediction(out, method="median")
        pt_mean = extract_point_prediction(out, method="quadrature_mean")
        assert isinstance(pt_med, torch.Tensor) and pt_med.shape == (2, 6, 2)
        assert isinstance(pt_mean, torch.Tensor) and pt_mean.shape == (2, 6, 2)
    else:
        assert out.shape == (2, 6, 2)

    # Non-vacuous weighted loss so median AND lower/upper quantile gaps all have live grads!
    w_loss = torch.linspace(0.5, 1.5, out.numel(), dtype=torch.float32).reshape_as(out)
    loss = ((out * w_loss) ** 2).mean()
    strict_fp32_backward(loss)

    assert x.grad is not None and x.grad.dtype == torch.float32
    assert bool(torch.isfinite(x.grad).all().item())
    assert float(x.grad.abs().sum().item()) > 0.0

    # Every single parameter must receive a finite, strictly non-zero gradient!
    for pname, p in model.named_parameters():
        assert p.grad is not None, f"{rival_id}.{pname} missing grad"
        assert p.grad.dtype == torch.float32, f"{rival_id}.{pname} grad dtype={p.grad.dtype}"
        assert bool(torch.isfinite(p.grad).all().item()), f"{rival_id}.{pname} non-finite grad"
        # Rel bias buckets beyond observed distance in PatchTST stay 0 by construction.
        if "rel_bias" in pname:
            assert float(p.grad[:, :4].abs().sum().item()) > 0.0
        else:
            assert float(p.grad.abs().sum().item()) > 0.0, f"{rival_id}.{pname} has dead zero grad!"


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
def test_neural_rivals_actually_learn_synthetic_signal(rival_id: str) -> None:
    """Non-strawman check: loss strictly decreases over gradient steps on a causal signal."""
    enforce_strict_ieee_fp32()
    model = _build_neural_rival(rival_id, input_dim=4, num_horizons=1, output_mode="point")
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(2, 6, 10, 4, generator=gen, dtype=torch.float32)
    y = (0.6 * x[:, :, -1, 0] - 0.4 * x[:, :, -1, 1] + 0.25 * x[:, :, -2, 2]).unsqueeze(-1)
    fm8 = _make_mixed_fm8_ids()

    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad()
        pred = model(x, fm8_partition_ids=fm8)
        loss = torch.mean((pred - y) ** 2)
        strict_fp32_backward(loss)
        opt.step()
        losses.append(float(loss.detach().item()))
    assert losses[-1] < losses[0] * 0.5, (
        f"{rival_id} failed to reduce loss: {losses[0]} -> {losses[-1]}"
    )


def test_tabm_static_3d_and_member_diversity() -> None:
    enforce_strict_ieee_fp32()
    model = TabMRealMLPExternalRival(input_dim=5, num_horizons=1, d_model=16, ensemble_size=6)
    gen = torch.Generator().manual_seed(7)
    x3 = torch.randn(2, 4, 5, generator=gen, dtype=torch.float32)
    mem = model(x3, return_member_preds=True)
    agg = model(x3)
    assert mem.shape == (2, 4, 6, 1, 19)
    assert agg.shape == (2, 4, 1, 19)
    # Members must be genuinely diverse (not identical copies!)
    assert float((mem[:, :, 0] - mem[:, :, 1]).abs().max().item()) > 1e-4
    # Default output matches exact upward FP64 mean across K members
    expected = mem.to(dtype=torch.float64).mean(dim=2).to(dtype=torch.float32)
    assert float((agg - expected).abs().max().item()) == 0.0


def test_master_requires_fm8_and_couples_within_same_partition() -> None:
    enforce_strict_ieee_fp32()
    model = MasterAAAI24ExternalRival(
        input_dim=5, num_horizons=1, d_model=16, t_nhead=4, s_nhead=2, num_layers=2
    )
    x = torch.randn(2, 4, 8, 5, dtype=torch.float32)
    with pytest.raises(ValueError, match="FM8_PARTITION_REQUIRED"):
        model(x)

    # Single-asset (N=1) needs no cross-asset mask
    out_single = model(x[:, :1, :, :])
    assert out_single.shape == (2, 1, 1, 19) and bool(torch.isfinite(out_single).all().item())

    # Same-partition peer perturbation MUST change asset 0 (proves SAttention is non-vacuous!)
    fm8 = np.array([_US_EQ_CODE, _US_EQ_CODE, _CN_EQ_CODE, _CN_EQ_CODE], dtype=np.int64)
    out_a = model(x, fm8_partition_ids=fm8)
    x_peer = x.clone()
    x_peer[:, 1, :, :] += 3.5
    out_b = model(x_peer, fm8_partition_ids=fm8)
    assert float((out_a[:, 0] - out_b[:, 0]).abs().max().item()) > 1e-4
    # Meanwhile CN partition stays bit-exact 0.000e+00!
    assert float((out_a[:, 2:] - out_b[:, 2:]).abs().max().item()) == 0.0

    # Per-batch (B, N) partition codes + explicit market_context
    model_ctx = MasterAAAI24ExternalRival(
        input_dim=5, market_context_dim=3, d_model=16, t_nhead=4, s_nhead=2
    )
    fm8_bn = np.array(
        [
            [_US_EQ_CODE, _CN_EQ_CODE, _US_EQ_CODE, _CR_SPOT_CODE],
            [_CN_EQ_CODE, _CN_EQ_CODE, _CR_SPOT_CODE, _US_EQ_CODE],
        ],
        dtype=np.int64,
    )
    ctx = torch.randn(2, 4, 8, 3, dtype=torch.float32)
    out_ctx = model_ctx(x, market_context=ctx, fm8_partition_ids=fm8_bn)
    assert out_ctx.shape == (2, 4, 1, 19) and bool(torch.isfinite(out_ctx).all().item())


def test_dlinear_exact_left_aligned_causal_ma_and_shared_mode() -> None:
    enforce_strict_ieee_fp32()
    model = DLinearExternalRival(input_dim=3, lookback=6, kernel_size=4, individual=True)
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(1, 2, 10, 3, generator=gen, dtype=torch.float32)
    trend, seasonal = model.decompose(x)
    # Exact left-aligned average at every t: mean(x[max(0, t-3) : t+1])
    for t in range(10):
        lo = max(0, t - 3)
        ref = x[:, :, lo : t + 1, :].to(dtype=torch.float64).mean(dim=2).to(dtype=torch.float32)
        assert float((trend[:, :, t, :] - ref).abs().max().item()) == 0.0
    # Reconstruction identity trend + seasonal == x
    assert float(((trend + seasonal) - x).abs().max().item()) <= 1e-6

    # Shared-channel DLinear-S mode works & receives all live grads
    model_s = DLinearExternalRival(
        input_dim=3, lookback=6, kernel_size=4, individual=False, use_causal_scale_norm=False
    )
    out_s = model_s(x)
    assert out_s.shape == (1, 2, 1, 19)
    strict_fp32_backward((out_s**2).mean())
    for p in model_s.parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item())


def test_patchtst_and_itransformer_sequence_matches_single_step() -> None:
    enforce_strict_ieee_fp32()
    gen = torch.Generator().manual_seed(29)
    x = torch.randn(1, 3, 12, 4, generator=gen, dtype=torch.float32)
    for rid in ("EXT-4", "EXT-5", "EXT-6"):
        m = _build_neural_rival(rid, input_dim=4, num_horizons=1, lookback=6)
        seq_out = m.forward_sequence(x)  # type: ignore[operator]
        for t0 in (0, 3, 7, 11):
            step_out = m(x, decision_step=t0)
            diff = float((seq_out[:, :, t0] - step_out).abs().max().item())
            assert diff <= 2e-6, f"{rid} step {t0} seq vs single mismatch: {diff}"


# ---------------------------------------------------------------------------
# 3. 0.000e+00 Future Causality (with 1e6 AND NaN Future Injection — Fwd & Bwd!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
def test_zero_future_lookahead_with_1e6_and_nan_injection(rival_id: str) -> None:
    enforce_strict_ieee_fp32()
    model = _build_neural_rival(rival_id, input_dim=5, num_horizons=1, lookback=6)
    fm8 = _make_mixed_fm8_ids()
    gen = torch.Generator().manual_seed(314)
    x_base = torch.randn(2, 6, 14, 5, generator=gen, dtype=torch.float32)
    t0 = 7

    # Single-step forward(decision_step=t0): clean vs truncated vs 1e6 future vs NaN future
    out_clean = model(x_base, fm8_partition_ids=fm8, decision_step=t0)
    out_trunc = model(x_base[:, :, : t0 + 1, :], fm8_partition_ids=fm8)
    assert float((out_clean - out_trunc).abs().max().item()) == 0.0

    x_huge = x_base.clone()
    x_huge[:, :, t0 + 1 :, :] = 1e6
    out_huge = model(x_huge, fm8_partition_ids=fm8, decision_step=t0)
    assert float((out_clean - out_huge).abs().max().item()) == 0.0

    x_nan = x_base.clone()
    x_nan[:, :, t0 + 1 :, :] = float("nan")
    out_nan = model(x_nan, fm8_partition_ids=fm8, decision_step=t0, strict_finite_inputs=True)
    assert bool(torch.isfinite(out_nan).all().item())
    assert float((out_clean - out_nan).abs().max().item()) == 0.0

    # Sequence forward_sequence: 0.000e+00 fwd AND bwd on prefix [0..t0] under NaN future!
    model.zero_grad()
    xb = x_base.clone().requires_grad_(True)
    seq_base = model.forward_sequence(xb, fm8_partition_ids=fm8)  # type: ignore[operator]
    strict_fp32_backward((seq_base[:, :, : t0 + 1] ** 2).mean())
    assert xb.grad is not None
    xgrad_base = xb.grad[:, :, : t0 + 1].detach().clone()
    assert float(xb.grad[:, :, t0 + 1 :].abs().max().item()) == 0.0
    pgrads_base = {
        k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad()
    xn = x_base.clone()
    xn[:, :, t0 + 1 :, :] = float("nan")
    xn.requires_grad_(True)
    seq_nan = model.forward_sequence(xn, fm8_partition_ids=fm8)  # type: ignore[operator]
    assert bool(torch.isfinite(seq_nan[:, :, : t0 + 1]).all().item())
    assert float((seq_base[:, :, : t0 + 1] - seq_nan[:, :, : t0 + 1]).abs().max().item()) == 0.0
    # Future corrupted steps MUST honestly emit NaN (zero silent NaN swallowing!)
    assert bool(torch.isnan(seq_nan[:, :, t0 + 1 :]).all().item())

    strict_fp32_backward((seq_nan[:, :, : t0 + 1] ** 2).mean())
    assert xn.grad is not None
    assert bool(torch.isfinite(xn.grad[:, :, : t0 + 1]).all().item())
    assert float((xgrad_base - xn.grad[:, :, : t0 + 1]).abs().max().item()) == 0.0
    for k, p in model.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item())
        assert float((pgrads_base[k] - p.grad).abs().max().item()) == 0.0

    # strict_finite_inputs=True fails closed on active NaN inside prefix!
    with pytest.raises(ValueError, match="Non-finite"):
        model(xn, fm8_partition_ids=fm8, decision_step=t0 + 1, strict_finite_inputs=True)


# ---------------------------------------------------------------------------
# 4. 0.000e+00 FM-8 Cross-Market Isolation (with 1e6 AND Active NaN Injection!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
def test_zero_fm8_cross_market_bleed_with_1e6_and_nan(rival_id: str) -> None:
    enforce_strict_ieee_fp32()
    model = _build_neural_rival(rival_id, input_dim=5, num_horizons=1, lookback=6)
    fm8 = _make_mixed_fm8_ids()  # [US, US, CN, CN, CRYPTO, CRYPTO]
    gen = torch.Generator().manual_seed(2718)
    x_base = torch.randn(2, 6, 10, 5, generator=gen, dtype=torch.float32)

    model.zero_grad()
    xb = x_base.clone().requires_grad_(True)
    out_base = model(xb, fm8_partition_ids=fm8)
    strict_fp32_backward((out_base[:, :2] ** 2).mean())
    assert xb.grad is not None
    us_xgrad_base = xb.grad[:, :2].detach().clone()
    assert float(xb.grad[:, 2:].abs().max().item()) == 0.0
    pgrads_base = {
        k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None
    }

    # Inject +1e6 into CN (cols 2:4) and raw ACTIVE NaN into CRYPTO (cols 4:6)
    model.zero_grad()
    xm = x_base.clone()
    xm[:, 2:4, :, :] = 1e6
    xm[:, 4:6, :, :] = float("nan")
    xm.requires_grad_(True)
    out_mut = model(xm, fm8_partition_ids=fm8)

    # US (cols 0:2): literal 0.000e+00 forward drift!
    assert bool(torch.isfinite(out_mut[:, :2]).all().item())
    assert float((out_base[:, :2] - out_mut[:, :2]).abs().max().item()) == 0.0
    # CN finite despite 1e6 scale; CRYPTO honestly NaN!
    assert bool(torch.isfinite(out_mut[:, 2:4]).all().item())
    assert bool(torch.isnan(out_mut[:, 4:6]).all().item())

    # US backward: literal 0.000e+00 grad drift on BOTH x.grad[us] and ALL param.grads!
    strict_fp32_backward((out_mut[:, :2] ** 2).mean())
    assert xm.grad is not None
    assert bool(torch.isfinite(xm.grad[:, :2]).all().item())
    assert float((us_xgrad_base - xm.grad[:, :2]).abs().max().item()) == 0.0
    assert float(xm.grad[:, 2:].abs().max().item()) == 0.0
    for k, p in model.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item())
        assert float((pgrads_base[k] - p.grad).abs().max().item()) == 0.0

    # Illegal FM-8 partition codes and mismatch rejected fail-closed!
    bad_fm8 = fm8.copy()
    bad_fm8[0] = 999
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_CODE"):
        model(x_base, fm8_partition_ids=bad_fm8)
    with pytest.raises(ValueError, match="FM8_PARTITION_MISMATCH"):
        model(
            x_base,
            fm8_partition_ids=fm8,
            market_ids=np.full(6, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(6, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        )


# ---------------------------------------------------------------------------
# 5. ERA_ABSENT (-1) Safety & Presence Mask Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
def test_era_absent_honesty_with_nan_and_extreme_payloads(rival_id: str) -> None:
    enforce_strict_ieee_fp32()
    model = _build_neural_rival(rival_id, input_dim=5, num_horizons=1, lookback=6)
    fm8 = _make_mixed_fm8_ids()
    gen = torch.Generator().manual_seed(808)
    x = torch.randn(2, 6, 10, 5, generator=gen, dtype=torch.float32)

    pres = torch.ones((2, 6, 10, 5), dtype=torch.int8)
    # Asset 1 (same US partition as Asset 0!) fully ERA_ABSENT; feature 4 absent on Asset 0
    pres[:, 1, :, :] = ERA_ABSENT
    pres[:, 0, :, 4] = ERA_ABSENT
    # Entire CRYPTO partition (assets 4, 5) fully ERA_ABSENT
    pres[:, 4:6, :, :] = ERA_ABSENT

    x_zero = x.clone()
    x_zero[:, 1, :, :] = 0.0
    x_zero[:, 0, :, 4] = 0.0
    x_zero[:, 4:6, :, :] = 0.0

    x_poison = x.clone()
    x_poison[:, 1, :, :] = float("nan")
    x_poison[:, 0, :, 4] = float("inf")
    x_poison[:, 4:6, :, :] = 1e30

    out_zero = model(x_zero, presence_i8=pres, fm8_partition_ids=fm8, strict_finite_inputs=True)
    out_poison = model(x_poison, presence_i8=pres, fm8_partition_ids=fm8, strict_finite_inputs=True)
    assert bool(torch.isfinite(out_poison).all().item())
    assert float((out_zero - out_poison).abs().max().item()) == 0.0
    # Fully ERA_ABSENT rows MUST emit exact 0.0 across all 19 quantiles!
    assert float(out_poison[:, 1].abs().max().item()) == 0.0
    assert float(out_poison[:, 4:6].abs().max().item()) == 0.0

    # Reject bad presence dtype and out-of-range values
    with pytest.raises(TypeError, match="int8"):
        model(x, presence_i8=pres.to(torch.int64), fm8_partition_ids=fm8)
    bad_pres = pres.clone()
    bad_pres[0, 0, 0, 0] = 2
    with pytest.raises(ValueError, match="tristate"):
        model(x, presence_i8=bad_pres, fm8_partition_ids=fm8)


# ---------------------------------------------------------------------------
# 6. EXT-1 (PurgedGBDTExternalAdapter) Live Causality, FM-8 & ERA_ABSENT
# ---------------------------------------------------------------------------


def test_ext1_purged_gbdt_adapter_oof_predict_causality_fm8_and_era_absent() -> None:
    enforce_strict_ieee_fp32()
    t_cfg = PurgedGBDTTeacherConfig(
        backend="auto",
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        val_block_sessions=5,
        min_train_sessions=12,
        n_estimators=12,
        max_depth=3,
        leaf_embedding_dim=8,
        data_mode=DataMode.MODE_A_PRE2024,
        require_cert_clocks=True,
        min_active_samples=8,
        seed=42,
    )
    adapter = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=2, teacher_config=t_cfg, min_cal_residuals=8)
    )
    assert adapter.parameter_count() == 0
    assert adapter.describe().role == EXTERNAL_RIVAL_ROLE
    assert adapter.describe().is_canonical_family is False

    panel = _make_gbdt_panel(n_sessions=36, n_us=4, n_cn=4, n_features=5, n_horizons=2, seed=101)
    oof = adapter.fit_predict_oof(
        panel["x"],
        panel["y"],
        session_ids=panel["session_ids"],
        market_ids=panel["market_ids"],
        instrument_types=panel["instrument_types"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    assert oof.point_fp32.dtype == np.float32 and oof.point_fp32.shape == (288, 2)
    assert oof.quantiles_19_fp32.dtype == np.float32 and oof.quantiles_19_fp32.shape == (288, 2, 19)
    assert bool(np.any(oof.oof_valid_mask))
    assert bool(np.all(np.isfinite(oof.quantiles_19_fp32)))
    assert bool(np.all(np.diff(oof.quantiles_19_fp32, axis=-1) >= 0.0))

    # Strict FM-8 isolation in fit_predict_oof: scale CN features by 1e6 -> US OOF is 0.000e+00!
    panel_cn_big = _make_gbdt_panel(
        n_sessions=36, n_us=4, n_cn=4, n_features=5, n_horizons=2, seed=101, cn_scale=1e6
    )
    adapter_cn = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=2, teacher_config=t_cfg, min_cal_residuals=8)
    )
    oof_cn = adapter_cn.fit_predict_oof(
        panel_cn_big["x"],
        panel_cn_big["y"],
        session_ids=panel_cn_big["session_ids"],
        market_ids=panel_cn_big["market_ids"],
        instrument_types=panel_cn_big["instrument_types"],
        decision_ts_ns=panel_cn_big["decision_ts_ns"],
        public_avail_ts_ns=panel_cn_big["public_avail_ts_ns"],
        matured_at_ts_ns=panel_cn_big["matured_at_ts_ns"],
    )
    us_mask = panel["market_ids"] == int(MarketId.US_EQ)
    assert float(np.max(np.abs(oof.point_fp32[us_mask] - oof_cn.point_fp32[us_mask]))) == 0.0
    assert (
        float(np.max(np.abs(oof.quantiles_19_fp32[us_mask] - oof_cn.quantiles_19_fp32[us_mask])))
        == 0.0
    )

    # Prefix causality: truncating panel at session 30 gives 0.000e+00 identical OOF on <= 29!
    keep = panel["session_ids"] < 30
    adapter_pre = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=2, teacher_config=t_cfg, min_cal_residuals=8)
    )
    oof_pre = adapter_pre.fit_predict_oof(
        panel["x"][keep],
        panel["y"][keep],
        session_ids=panel["session_ids"][keep],
        market_ids=panel["market_ids"][keep],
        instrument_types=panel["instrument_types"][keep],
        decision_ts_ns=panel["decision_ts_ns"][keep],
        public_avail_ts_ns=panel["public_avail_ts_ns"][keep],
        matured_at_ts_ns=panel["matured_at_ts_ns"][keep],
    )
    assert float(np.max(np.abs(oof.point_fp32[keep] - oof_pre.point_fp32))) == 0.0
    assert float(np.max(np.abs(oof.quantiles_19_fp32[keep] - oof_pre.quantiles_19_fp32))) == 0.0

    # predict_tensor with future NaN injection + other-market NaN injection + ERA_ABSENT
    t_future = _make_utc_ns(2023, 6, 1, 15, 0)
    ts_panel = np.array([t_future - NS_PER_DAY, t_future, t_future + NS_PER_DAY], dtype=np.int64)
    x_ten = torch.randn(1, 4, 3, 5, dtype=torch.float32)
    mkts = np.array(
        [MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        dtype=np.int64,
    )
    insts = np.array(
        [
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        dtype=np.int64,
    )
    p_clean = adapter.predict_tensor(
        x_ten, market_ids=mkts, instrument_types=insts, decision_ts_ns=ts_panel, decision_step=1
    )
    assert p_clean.dtype == torch.float32 and p_clean.shape == (1, 4, 2, 19)

    x_bad = x_ten.clone()
    x_bad[:, :, 2, :] = float("nan")  # future step
    x_bad[:, 2:, 1, :] = float("nan")  # CN market active NaN
    p_bad = adapter.predict_tensor(
        x_bad, market_ids=mkts, instrument_types=insts, decision_ts_ns=ts_panel, decision_step=1
    )
    assert float((p_clean[:, :2] - p_bad[:, :2]).abs().max().item()) == 0.0
    assert bool(torch.isnan(p_bad[:, 2:]).all().item())

    # ERA_ABSENT row returns exact 0.0 even with NaN payload
    pres = torch.ones((1, 4, 3, 5), dtype=torch.int8)
    pres[:, 2:, :, :] = ERA_ABSENT
    p_abs = adapter.predict_tensor(
        x_bad,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_panel,
        presence_i8=pres,
        decision_step=1,
        strict_finite_inputs=True,
    )
    assert float(p_abs[:, 2:].abs().max().item()) == 0.0
    assert float((p_clean[:, :2] - p_abs[:, :2]).abs().max().item()) == 0.0

    # Reject float16 input and Mode A >= 2024 timestamp
    with pytest.raises(PrecisionPolicyViolationError):
        adapter.predict(
            panel["x"][:4].astype(np.float16),
            market_ids=mkts,
            instrument_types=insts,
            decision_ts_ns=np.full(4, t_future, dtype=np.int64),
        )
    with pytest.raises(SealViolationError):
        adapter.predict(
            panel["x"][:4],
            market_ids=mkts,
            instrument_types=insts,
            decision_ts_ns=np.full(4, SEAL_CUTOFF_TS_NS, dtype=np.int64),
        )


# ---------------------------------------------------------------------------
# 7. #1934 Fail-Closed Precision Guards (Forward AND Backward!) + Mode A Seal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival_id", _NEURAL_RIVAL_IDS)
def test_1934_precision_guards_fail_closed_fwd_and_bwd(rival_id: str) -> None:
    enforce_strict_ieee_fp32()
    model = _build_neural_rival(rival_id, input_dim=4, num_horizons=1, lookback=4)
    fm8 = _make_mixed_fm8_ids()
    x = torch.randn(1, 6, 6, 4, dtype=torch.float32)

    # Reject sub-FP32 & FP64 input tensors
    for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
        with pytest.raises(PrecisionPolicyViolationError):
            model(x.to(dtype=bad_dt), fm8_partition_ids=fm8)

    # Reject casting methods
    with pytest.raises(PrecisionPolicyViolationError):
        model.half()
    with pytest.raises(PrecisionPolicyViolationError):
        model.bfloat16()
    with pytest.raises(PrecisionPolicyViolationError):
        model.double()
    with pytest.raises(PrecisionPolicyViolationError):
        model.to(dtype=torch.bfloat16)

    # Forward under autocast / allow_tf32 / cudnn.allow_tf32 / non-highest matmul precision
    with _preserve_torch_precision_flags():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(PrecisionPolicyViolationError):
                model(x, fm8_partition_ids=fm8)

    with _preserve_torch_precision_flags():
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(PrecisionPolicyViolationError):
            model(x, fm8_partition_ids=fm8)

    with _preserve_torch_precision_flags():
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(PrecisionPolicyViolationError):
            model(x, fm8_partition_ids=fm8)

    with _preserve_torch_precision_flags():
        torch.set_float32_matmul_precision("high")
        with pytest.raises(PrecisionPolicyViolationError):
            model(x, fm8_partition_ids=fm8)

    # Backward fail-closed under autocast, allow_tf32, non-highest precision, & mutated param!
    for mode_case in ("autocast", "matmul_tf32", "cudnn_tf32", "matmul_high", "mutated_param"):
        model.zero_grad()
        out = model(x, fm8_partition_ids=fm8)
        loss = (out**2).mean()
        with _preserve_torch_precision_flags():
            if mode_case == "autocast":
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    with pytest.raises(PrecisionPolicyViolationError):
                        loss.backward()
            elif mode_case == "matmul_tf32":
                torch.backends.cuda.matmul.allow_tf32 = True
                with pytest.raises(PrecisionPolicyViolationError):
                    loss.backward()
            elif mode_case == "cudnn_tf32":
                torch.backends.cudnn.allow_tf32 = True
                with pytest.raises(PrecisionPolicyViolationError):
                    loss.backward()
            elif mode_case == "matmul_high":
                torch.set_float32_matmul_precision("high")
                with pytest.raises(PrecisionPolicyViolationError):
                    loss.backward()
            elif mode_case == "mutated_param":
                first_p = next(model.parameters())
                orig = first_p.data.clone()
                try:
                    first_p.data = orig.to(torch.bfloat16)
                    with pytest.raises(PrecisionPolicyViolationError):
                        loss.backward()
                finally:
                    first_p.data = orig

    # Mode A seal rejection on >= 2024-01-01T00:00:00Z
    ts_bad = np.array([SEAL_CUTOFF_TS_NS - (5 - i) * NS_PER_DAY for i in range(6)], dtype=np.int64)
    assert ts_bad[-1] == SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError):
        model(x, fm8_partition_ids=fm8, timestamps_ns=ts_bad, data_mode=DataMode.MODE_A_PRE2024)


def test_non_fp32_grad_output_rejected_in_backward() -> None:
    enforce_strict_ieee_fp32()

    class _DummyCtx:
        module_ref = None

    for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
        g_bad = torch.ones((2, 3), dtype=bad_dt)
        with pytest.raises(PrecisionPolicyViolationError, match="grad_output"):
            StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), g_bad)

        model = DLinearExternalRival(input_dim=3, lookback=4, kernel_size=2)
        out = model(torch.randn(1, 2, 4, 3, dtype=torch.float32))
        with pytest.raises(PrecisionPolicyViolationError, match="grad_output"):
            strict_fp32_backward(out, torch.ones_like(out, dtype=bad_dt))


# ---------------------------------------------------------------------------
# 8. Direct B7 V15Canonical45MetricsEngine Integration (All 6 Rivals!)
# ---------------------------------------------------------------------------


def test_all_six_rivals_feed_b7_45_metrics_engine_directly() -> None:
    enforce_strict_ieee_fp32()
    engine = V15Canonical45MetricsEngine(require_factor_exposures_for_neutralized_ic=False)
    bsz, n_assets, t_len, n_feat = 8, 6, 10, 4
    rng = np.random.default_rng(55)
    x = torch.from_numpy(rng.standard_normal((bsz, n_assets, t_len, n_feat)).astype(np.float32))
    y = (0.01 * rng.standard_normal(bsz * n_assets)).astype(np.float64)
    aid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), bsz)
    us_codes = np.full(n_assets, _US_EQ_CODE, dtype=np.int64)
    day = np.repeat(np.arange(19_000, 19_000 + bsz, dtype=np.int64), n_assets)

    # Fit EXT-1 once for US
    p_gbdt = _make_gbdt_panel(n_sessions=30, n_us=6, n_cn=2, n_features=n_feat, n_horizons=1)
    ext1 = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(
            num_horizons=1,
            teacher_config=PurgedGBDTTeacherConfig(
                max_horizon_sessions=1,
                purge_gap_sessions=2,
                embargo_sessions=5,
                val_block_sessions=5,
                min_train_sessions=10,
                n_estimators=8,
                max_depth=2,
                min_active_samples=6,
            ),
        )
    )
    ext1.fit_predict_oof(
        p_gbdt["x"],
        p_gbdt["y"],
        session_ids=p_gbdt["session_ids"],
        market_ids=p_gbdt["market_ids"],
        instrument_types=p_gbdt["instrument_types"],
        decision_ts_ns=p_gbdt["decision_ts_ns"],
        public_avail_ts_ns=p_gbdt["public_avail_ts_ns"],
        matured_at_ts_ns=p_gbdt["matured_at_ts_ns"],
    )
    ts_eval = _build_weekday_timestamps_ns(dt.date(2023, 5, 1), t_len)
    preds_by_rival: dict[str, torch.Tensor] = {
        "EXT-1": ext1.predict_tensor(
            x,
            market_ids=np.full(n_assets, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(n_assets, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            decision_ts_ns=ts_eval,
        )
    }
    for rid in _NEURAL_RIVAL_IDS:
        m = _build_neural_rival(rid, input_dim=n_feat, num_horizons=1, lookback=6)
        preds_by_rival[rid] = m(x, fm8_partition_ids=us_codes)

    for rid, pred_t in preds_by_rival.items():
        b7_in = to_b7_panel_inputs(pred_t, horizon_index=0)
        recs = engine.evaluate_panel(
            pred=b7_in["pred"],
            y=y,
            bounds=b7_in["bounds"],
            aid=aid,
            market=MarketId.US_EQ,
            q=b7_in["q"],
            quantile_levels=b7_in["quantile_levels"],
            day=day,
            data_mode=DataMode.MODE_A_PRE2024,
        )
        assert set(recs.keys()) == set(CANONICAL_45_METRIC_NAMES), f"{rid} missing B7 metrics"
        for key in ("crps", "rank_ic", "sharpe_1x", "sharpe_2x"):
            if key in recs and recs[key].value is not None:
                assert math.isfinite(float(recs[key].value)), f"{rid}.{key} non-finite"


# ---------------------------------------------------------------------------
# 9. KronosQuarantineGuard (Strict 2024-06-30 Pretrain Cutoff)
# ---------------------------------------------------------------------------


def test_kronos_quarantine_guard_blocks_pre_july_2024_and_allows_clean() -> None:
    guard = KronosQuarantineGuard()
    assert guard.earliest_clean_ts_ns == 1_719_792_000_000_000_000

    # Hard-banned contaminated dates & 1-ns boundary
    for bad_date in ("2023-12-31", "2024-01-01", "2024-06-30", "2024-06-30T23:59:59Z"):
        with pytest.raises(PretrainContaminationError) as exc_info:
            guard.check_date(bad_date, data_mode=DataMode.MODE_B_LIVE_T0)
        assert isinstance(exc_info.value, ValueError)

    with pytest.raises(PretrainContaminationError):
        guard.check_timestamps(
            KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS, data_mode=DataMode.MODE_B_LIVE_T0
        )

    # Mode A banned unconditionally even with post-July-2024 timestamp
    with pytest.raises(PretrainContaminationError, match="MODE_A"):
        guard.check_timestamps(KRONOS_EARLIEST_CLEAN_TS_NS, data_mode=DataMode.MODE_A_PRE2024)

    # Mixed array with even 1 contaminated timestamp fails closed!
    with pytest.raises(PretrainContaminationError):
        guard.check_timestamps(
            [KRONOS_EARLIEST_CLEAN_TS_NS + NS_PER_DAY, KRONOS_EARLIEST_CLEAN_TS_NS - 1],
            data_mode=DataMode.MODE_B_LIVE_T0,
        )

    # Relaxing guard cutoff is forbidden
    with pytest.raises(PretrainContaminationError, match="RELAXATION"):
        KronosQuarantineGuard(earliest_clean_ts_ns=KRONOS_EARLIEST_CLEAN_TS_NS - 1)

    # Clean 2024-07-01T00:00:00Z passes with deterministic SHA-256 receipt
    rec1 = guard.check_date("2024-07-01", data_mode=DataMode.MODE_B_LIVE_T0)
    rec2 = guard.check_timestamps(KRONOS_EARLIEST_CLEAN_TS_NS, data_mode=DataMode.MODE_B_LIVE_T0)
    assert rec1.permitted is True
    assert rec1.min_decision_ts_ns == KRONOS_EARLIEST_CLEAN_TS_NS
    assert rec1.sha256_digest == rec2.sha256_digest and len(rec1.sha256_digest) == 64

    # Strict context-window quarantine option
    strict_g = KronosQuarantineGuard(require_clean_context_window=True)
    with pytest.raises(PretrainContaminationError, match="CONTEXT_WINDOW"):
        strict_g.check_timestamps(
            KRONOS_EARLIEST_CLEAN_TS_NS,
            data_mode=DataMode.MODE_B_LIVE_T0,
            context_window_start_ts_ns=_make_utc_ns(2024, 5, 1),
        )
    rec_ctx = strict_g.check_timestamps(
        _make_utc_ns(2024, 9, 1),
        data_mode=DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns=KRONOS_EARLIEST_CLEAN_TS_NS,
    )
    assert rec_ctx.context_window_clean is True

    # guard_call never calls fn when blocked
    called = False

    def _cb(v: int) -> int:
        nonlocal called
        called = True
        return v * 2

    with pytest.raises(PretrainContaminationError):
        guard.guard_call(
            _cb,
            decision_ts_ns=_make_utc_ns(2024, 6, 30, 12, 0),
            data_mode=DataMode.MODE_B_LIVE_T0,
            args=(21,),
        )
    assert called is False
    val, rec_cb = guard.guard_call(
        _cb,
        decision_ts_ns=KRONOS_EARLIEST_CLEAN_TS_NS,
        data_mode=DataMode.MODE_B_LIVE_T0,
        args=(21,),
    )
    assert called is True and val == 42 and rec_cb.permitted is True

    # Sentinel / naive datetime / epoch-day checks
    with pytest.raises(ValueError, match="timezone-aware"):
        guard.check_date(dt.datetime(2024, 7, 2, 12, 0))
    with pytest.raises(ValueError, match="sentinel"):
        guard.check_timestamps(INT64_MIN)
    with pytest.raises(PretrainContaminationError):
        guard.check_epoch_days((dt.date(2024, 6, 30) - dt.date(1970, 1, 1)).days)
    assert guard.check_epoch_days((dt.date(2024, 7, 1) - dt.date(1970, 1, 1)).days).permitted

    # Unsigned integer wraparound (np.uint64 & torch.uint64) and > int64 overflow rejected!
    with pytest.raises(TypeError):
        guard.check_timestamps(np.array([2**64 - 10**18], dtype=np.uint64))
    with pytest.raises(TypeError):
        guard.check_timestamps(torch.tensor([2**64 - 10**18], dtype=torch.uint64))
    with pytest.raises(ValueError, match="overflows signed int64"):
        guard.check_timestamps(1 << 64)


def test_proactive_hardening_uint64_evil_str_constructor_autocast_and_1e38_scale() -> None:
    enforce_strict_ieee_fp32()

    class _EvilStr(str):
        """Strict-str subclass rejected by type(x) is str checks."""

    with pytest.raises(ValueError):
        extract_point_prediction(
            torch.zeros(1, 1, 19, dtype=torch.float32), method=_EvilStr("median")
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        to_b7_panel_inputs(
            np.zeros((1, 2, 1, 19), dtype=np.float32), point_method=_EvilStr("median")
        )  # type: ignore[arg-type]

    # Constructors reject active autocast fail-closed (#1934)
    with _preserve_torch_precision_flags():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(PrecisionPolicyViolationError):
                DLinearExternalRival(input_dim=4, lookback=4)
            with pytest.raises(PrecisionPolicyViolationError):
                PurgedGBDTExternalAdapter(num_horizons=1)

    # Extreme 1e38 FP32 inputs stay 100% finite (no overflow NaN/Inf!) across all neural rivals
    fm8 = _make_mixed_fm8_ids()
    x_ext = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32).view(1, 1, 1, 4)
    x_ext = x_ext.expand(1, 6, 8, 4).contiguous() * 1e38
    for rid in _NEURAL_RIVAL_IDS:
        m = _build_neural_rival(rid, input_dim=4, num_horizons=1, lookback=6)
        out = m(x_ext, fm8_partition_ids=fm8)
        assert out.dtype == torch.float32
        assert bool(torch.isfinite(out).all().item()), f"{rid} overflowed on 1e38 inputs!"
        assert bool(((out[..., 1:] - out[..., :-1]) >= 0.0).all().item())

    # torch.uint64 rejected for fm8_partition_ids / timestamps_ns
    m3 = _build_neural_rival("EXT-3", input_dim=4, num_horizons=1)
    x_sm = torch.randn(1, 6, 4, 4, dtype=torch.float32)
    with pytest.raises(TypeError, match="signed integer"):
        m3(x_sm, fm8_partition_ids=torch.tensor(fm8, dtype=torch.uint64))
    with pytest.raises(TypeError, match="signed integer"):
        m3(
            x_sm,
            fm8_partition_ids=fm8,
            timestamps_ns=torch.full((4,), 2**64 - 10**18, dtype=torch.uint64),
        )


# ---------------------------------------------------------------------------
# 10. ExternalSotaVictoryGate (K_total = 51) Superiority & Adversarial Rejects
# ---------------------------------------------------------------------------


def test_victory_gate_passes_superior_candidate_and_determinism() -> None:
    cand, rivals = _make_victory_series(
        n_sessions=260,
        cand_mu=0.0032,
        cand_sigma=0.0070,
        cand_crps_mu=0.0075,
        rival_mu=0.0003,
        rival_sigma=0.0100,
        rival_crps_mu=0.0105,
        seed=2025,
    )
    ts = _build_weekday_timestamps_ns(dt.date(2022, 1, 3), 260)
    gate = ExternalSotaVictoryGate(
        ExternalSotaVictoryGateConfig(k_total=51, n_bootstrap=300, mcs_replicates=300, seed=42)
    )
    v1 = gate.evaluate(cand, rivals, data_mode=DataMode.MODE_A_PRE2024, timestamps_ns=ts)
    v2 = gate.evaluate(
        cand,
        list(reversed(list(rivals.values()))),
        data_mode=DataMode.MODE_A_PRE2024,
        timestamps_ns=ts,
    )

    assert v1.passed is True, f"Expected pass, failed gates: {v1.failure_reasons}"
    assert v1.k_total == 51 and v1.effective_trials == 51.0
    assert v1.dsr_ls_gumbel >= 0.95 and v1.dsr_blp_classic >= 0.95 and v1.dsr_boot >= 0.95
    assert v1.pbo_result.pbo < 0.20 and v1.pbo_result.n_splits == math.comb(10, 5)
    assert v1.max_spa_ret_p < 0.05 and v1.max_spa_crps_p < 0.05
    assert v1.max_rw_ret_p_adj < 0.05 and v1.max_rw_crps_p_adj < 0.05
    assert v1.candidate_in_mcs_crps is True and v1.external_survivors_mcs_crps == ()
    assert v1.candidate_in_mcs_ret is True and v1.external_survivors_mcs_ret == ()
    assert v1.delta_sharpe_2x >= 0.30
    assert v1.crps_skill >= 0.015
    assert len(v1.verdict_sha256) == 64 and v1.verdict_sha256 == v2.verdict_sha256
    assert v1.inputs_sha256 == v2.inputs_sha256

    # Flipping a single entry changes BOTH hashes!
    r_mut = cand.net_returns_2x.copy()
    r_mut[0] += 1e-6
    cand_mut = CandidateSeriesInput(
        candidate_id=cand.candidate_id,
        family_id=cand.family_id,
        net_returns_2x=r_mut,
        crps_mix_by_session=cand.crps_mix_by_session,
    )
    v3 = gate.evaluate(cand_mut, rivals, data_mode=DataMode.MODE_A_PRE2024, timestamps_ns=ts)
    assert v3.inputs_sha256 != v1.inputs_sha256 and v3.verdict_sha256 != v1.verdict_sha256


def test_victory_gate_rejects_weak_noise_single_rival_loss_and_clone() -> None:
    gate = ExternalSotaVictoryGate(
        ExternalSotaVictoryGateConfig(k_total=51, n_bootstrap=250, mcs_replicates=250, seed=7)
    )

    # (a) Pure zero-mean noise candidate
    cand_noise, rivals = _make_victory_series(
        n_sessions=260, cand_mu=0.0, cand_sigma=0.012, cand_crps_mu=0.0110, seed=99
    )
    vn = gate.evaluate(cand_noise, rivals)
    assert vn.passed is False
    assert not vn.gate_results["dsr_k51"]
    assert not vn.gate_results["delta_sharpe_2x"]
    assert not vn.gate_results["crps_skill"]

    # (b) Beats 5/6 rivals strongly, loses to EXT-3 alone -> MUST fail!
    cand_sup, rivals_s = _make_victory_series(
        n_sessions=260,
        cand_mu=0.0030,
        cand_sigma=0.0070,
        cand_crps_mu=0.0075,
        rival_mu=0.0002,
        rival_crps_mu=0.0105,
        seed=100,
    )
    rivals_s["EXT-3"] = ExternalRivalSeriesInput(
        rival_id="EXT-3",
        net_returns_2x=cand_sup.net_returns_2x + 0.0010,
        crps_mix_by_session=cand_sup.crps_mix_by_session * 0.90,
    )
    v_one = gate.evaluate(cand_sup, rivals_s)
    assert v_one.passed is False
    assert not v_one.gate_results["spa_ret_all_rivals"]
    assert not v_one.gate_results["rw_stepm_ret_all_rivals"]
    assert not v_one.gate_results["mcs_95_crps_zero_external"]

    # (c) Beats returns cleanly, misses CRPS skill (< 1.5%) -> MUST fail!
    cand_bad_crps, rivals_c = _make_victory_series(
        n_sessions=260,
        cand_mu=0.0032,
        cand_sigma=0.0070,
        cand_crps_mu=0.01045,
        rival_crps_mu=0.0105,
        seed=101,
    )
    vc = gate.evaluate(cand_bad_crps, rivals_c)
    assert vc.passed is False and not vc.gate_results["crps_skill"]

    # (d) Exact clone of EXT-1 (zero-variance differential -> equivalence tie in MCS!)
    rivals_clone = dict(rivals_c)
    rivals_clone["EXT-1"] = ExternalRivalSeriesInput(
        rival_id="EXT-1",
        net_returns_2x=cand_sup.net_returns_2x.copy(),
        crps_mix_by_session=cand_sup.crps_mix_by_session.copy(),
    )
    v_cl = gate.evaluate(cand_sup, rivals_clone)
    assert v_cl.passed is False
    assert "EXT-1" in v_cl.external_survivors_mcs_ret

    # (e) Degenerate constant returns -> fail closed without crash!
    cand_const = CandidateSeriesInput(
        candidate_id="F1_const",
        family_id="F1",
        net_returns_2x=np.full(260, 0.001, dtype=np.float64),
        crps_mix_by_session=cand_sup.crps_mix_by_session,
    )
    v_deg = gate.evaluate(cand_const, rivals_c)
    assert v_deg.passed is False
    assert "CANDIDATE_DEGENERATE_ZERO_VARIANCE_RETURNS" in v_deg.failure_reasons


def test_victory_gate_extended_checks_kronos_guard_and_contract_errors() -> None:
    rng = np.random.default_rng(777)
    cand_base, rivals_base = _make_victory_series(
        n_sessions=260,
        cand_mu=0.0032,
        cand_sigma=0.0070,
        cand_crps_mu=0.0075,
        rival_mu=0.0002,
        rival_crps_mu=0.0105,
        seed=777,
    )
    cand_ext = CandidateSeriesInput(
        candidate_id="F3_winner",
        family_id="F3",
        net_returns_2x=cand_base.net_returns_2x,
        crps_mix_by_session=cand_base.crps_mix_by_session,
        net_returns_3x=cand_base.net_returns_2x - 0.0003,
        neutralized_ic_by_session=np.full(260, 0.045, dtype=np.float64),
        var05_cc_p=0.22,
        crash_max_drawdown=0.10,
        market_net_returns_2x={
            "US_EQ": 0.004 + 0.007 * rng.standard_normal(120),
            "CN_A": 0.004 + 0.008 * rng.standard_normal(120),
            "CRYPTO_24X7": 0.004 + 0.010 * rng.standard_normal(120),
        },
    )
    rivals_ext = {
        rid: ExternalRivalSeriesInput(
            rival_id=rid,
            net_returns_2x=rv.net_returns_2x,
            crps_mix_by_session=rv.crps_mix_by_session,
            neutralized_ic_by_session=np.full(260, 0.025, dtype=np.float64),
            crash_max_drawdown=0.22,
            market_net_returns_2x={
                "US_EQ": 0.0001 + 0.010 * rng.standard_normal(120),
                "CN_A": 0.0002 + 0.010 * rng.standard_normal(120),
                "CRYPTO_24X7": 0.0001 + 0.013 * rng.standard_normal(120),
            },
        )
        for rid, rv in rivals_base.items()
    }
    gate = ExternalSotaVictoryGate(n_bootstrap=250, mcs_replicates=250, seed=19)
    v_ok = gate.evaluate(cand_ext, rivals_ext)
    assert v_ok.passed is True
    assert v_ok.gate_results["sharpe_3x"] is True
    assert v_ok.gate_results["delta_neutralized_ic"] is True
    assert v_ok.gate_results["var05_cc_p"] is True
    assert v_ok.gate_results["crash_mdd_reduction"] is True
    assert v_ok.gate_results["per_market_fm8_universality"] is True

    # Failing a single extended gate (per-market US_EQ loss) flips passed -> False!
    cand_bad_us = CandidateSeriesInput(
        candidate_id=cand_ext.candidate_id,
        family_id=cand_ext.family_id,
        net_returns_2x=cand_ext.net_returns_2x,
        crps_mix_by_session=cand_ext.crps_mix_by_session,
        market_net_returns_2x={
            "US_EQ": -0.003 + 0.008 * rng.standard_normal(120),
            "CN_A": cand_ext.market_net_returns_2x["CN_A"],  # type: ignore[index]
            "CRYPTO_24X7": cand_ext.market_net_returns_2x["CRYPTO_24X7"],  # type: ignore[index]
        },
    )
    v_bad_us = gate.evaluate(cand_bad_us, rivals_ext)
    assert v_bad_us.passed is False
    assert v_bad_us.gate_results["per_market_fm8_universality"] is False

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="NON_CANONICAL_FAMILY_REJECTED"):
        CandidateSeriesInput(
            candidate_id="bad",
            family_id="F6",
            net_returns_2x=cand_base.net_returns_2x,
            crps_mix_by_session=cand_base.crps_mix_by_session,
        )
    with pytest.raises(ValueError, match="k_total"):
        ExternalSotaVictoryGateConfig(k_total=50)
    with pytest.raises(ValueError, match="MISSING_EXTERNAL_RIVALS"):
        gate.evaluate(cand_base, {k: v for k, v in rivals_base.items() if k != "EXT-6"})
    with pytest.raises(ValueError, match="finite"):
        CandidateSeriesInput(
            candidate_id="nan_var",
            family_id="F1",
            net_returns_2x=cand_base.net_returns_2x,
            crps_mix_by_session=cand_base.crps_mix_by_session,
            var05_cc_p=float("nan"),
        )
    with pytest.raises(PrecisionPolicyViolationError):
        CandidateSeriesInput(
            candidate_id="fp16",
            family_id="F1",
            net_returns_2x=cand_base.net_returns_2x.astype(np.float16),
            crps_mix_by_session=cand_base.crps_mix_by_session,
        )

    # EXT-KRONOS blocked in Mode A and pre-2024-07-01 Mode B, allowed strictly >= 2024-07-01Z!
    rivals_with_kronos = dict(rivals_base)
    rivals_with_kronos[QUARANTINED_KRONOS_RIVAL_ID] = ExternalRivalSeriesInput(
        rival_id=QUARANTINED_KRONOS_RIVAL_ID,
        net_returns_2x=rivals_base["EXT-6"].net_returns_2x,
        crps_mix_by_session=rivals_base["EXT-6"].crps_mix_by_session,
    )
    with pytest.raises(PretrainContaminationError):
        gate.evaluate(cand_base, rivals_with_kronos, data_mode=DataMode.MODE_A_PRE2024)
    ts_early_b = _build_weekday_timestamps_ns(dt.date(2024, 2, 1), 260)
    with pytest.raises(PretrainContaminationError):
        gate.evaluate(
            cand_base,
            rivals_with_kronos,
            data_mode=DataMode.MODE_B_LIVE_T0,
            timestamps_ns=ts_early_b,
        )
    ts_clean_b = _build_weekday_timestamps_ns(dt.date(2024, 7, 1), 260)
    v_kb = gate.evaluate(
        cand_base, rivals_with_kronos, data_mode=DataMode.MODE_B_LIVE_T0, timestamps_ns=ts_clean_b
    )
    assert QUARANTINED_KRONOS_RIVAL_ID in v_kb.rival_ids and v_kb.passed is True


def test_mcs_scale_relative_deduplication_extreme_scales() -> None:
    rng = np.random.default_rng(13)
    base = rng.standard_normal(120)
    # Tiny 1e-13 distinct columns must NOT falsely collapse into one equivalence class!
    tiny = np.column_stack([base * 1e-13, (base + 2.0 + 0.5 * rng.standard_normal(120)) * 1e-13])
    inc_t, p_t = _run_scale_safe_mcs_fp64(
        tiny, alpha=0.05, block_length=4.0, replicates=150, seed=1
    )
    assert inc_t == {0} and p_t[1] < 0.05

    # Huge 1e4 column with sub-ulp 1e-13 drift must deduplicate cleanly without RuntimeError!
    huge_a = 1e4 + rng.standard_normal(120)
    huge_b = huge_a + 1e-13 * rng.standard_normal(120)
    huge_c = huge_a + 5.0 + rng.standard_normal(120)
    inc_h, _ = _run_scale_safe_mcs_fp64(
        np.column_stack([huge_a, huge_b, huge_c]),
        alpha=0.05,
        block_length=4.0,
        replicates=150,
        seed=2,
    )
    assert 0 in inc_h and 2 not in inc_h


# ---------------------------------------------------------------------------
# 11. Hypothesis Property Tests (ALL derandomize=True per #1694!)
# ---------------------------------------------------------------------------


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=4, max_value=14),
    kernel_size=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
    shock=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
)
def test_prop_dlinear_left_ma_exact_causality(
    t_len: int, kernel_size: int, seed: int, shock: float
) -> None:
    enforce_strict_ieee_fp32()
    model = DLinearExternalRival(input_dim=3, lookback=min(t_len, 6), kernel_size=kernel_size)
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 2, t_len, 3, generator=gen, dtype=torch.float32)
    t0 = t_len // 2 - 1
    tr_a, se_a = model.decompose(x)
    x_mut = x.clone()
    x_mut[:, :, t0 + 1 :, :] = shock
    tr_b, se_b = model.decompose(x_mut)
    assert float((tr_a[:, :, : t0 + 1] - tr_b[:, :, : t0 + 1]).abs().max().item()) == 0.0
    assert float((se_a[:, :, : t0 + 1] - se_b[:, :, : t0 + 1]).abs().max().item()) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    scale=st.floats(min_value=1e-4, max_value=1e3, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
    n_h=st.integers(min_value=1, max_value=4),
)
def test_prop_monotone_quantile19_head_never_crosses(scale: float, seed: int, n_h: int) -> None:
    enforce_strict_ieee_fp32()
    head = MonotoneQuantile19Head(
        d_model=12, num_horizons=n_h, use_spread_modulation=True, init_seed=seed
    )
    gen = torch.Generator().manual_seed(seed + 17)
    h = torch.randn(2, 5, 12, generator=gen, dtype=torch.float32) * float(scale)
    ls = torch.randn(2, 5, 1, generator=gen, dtype=torch.float32) * 3.0
    q19 = head(h, log_scale=ls)
    assert q19.dtype == torch.float32 and q19.shape == (2, 5, n_h, 19)
    assert bool(torch.isfinite(q19).all().item())
    assert bool(((q19[..., 1:] - q19[..., :-1]) >= 0.0).all().item())


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=4, max_value=14),
    win=st.one_of(st.none(), st.integers(min_value=1, max_value=8)),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_causal_scale_only_rms_strict_prefix_invariance(
    t_len: int, win: int | None, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 2, t_len, 4, generator=gen, dtype=torch.float32)
    act = torch.ones_like(x, dtype=torch.bool)
    t0 = t_len // 2 - 1
    xn_a, sc_a = causal_scale_only_rms_normalize(x, act, window=win)
    xm = x.clone()
    xm[:, :, t0 + 1 :, :] = 1e5
    xn_b, sc_b = causal_scale_only_rms_normalize(xm, act, window=win)
    assert float((xn_a[:, :, : t0 + 1] - xn_b[:, :, : t0 + 1]).abs().max().item()) == 0.0
    assert float((sc_a[:, :, : t0 + 1] - sc_b[:, :, : t0 + 1]).abs().max().item()) == 0.0
    assert bool((sc_a > 0.0).all().item())


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    offset_ns=st.integers(min_value=-10 * NS_PER_DAY, max_value=10 * NS_PER_DAY),
)
def test_prop_kronos_quarantine_exact_nanosecond_boundary(offset_ns: int) -> None:
    guard = KronosQuarantineGuard()
    ts = KRONOS_EARLIEST_CLEAN_TS_NS + offset_ns
    assert ts >= EARLIEST_VALID_TS_NS
    if offset_ns < 0:
        with pytest.raises(PretrainContaminationError):
            guard.check_timestamps(ts, data_mode=DataMode.MODE_B_LIVE_T0)
    else:
        rec = guard.check_timestamps(ts, data_mode=DataMode.MODE_B_LIVE_T0)
        assert rec.permitted is True and rec.min_decision_ts_ns == ts


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    perm_idx=st.permutations([0, 1, 2, 3, 4, 5]),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_prop_master_fm8_isolation_arbitrary_asset_permutations(
    perm_idx: list[int], seed: int
) -> None:
    enforce_strict_ieee_fp32()
    model = MasterAAAI24ExternalRival(
        input_dim=4, num_horizons=1, d_model=12, t_nhead=3, s_nhead=2, init_seed=303
    )
    base_fm8 = _make_mixed_fm8_ids()[np.array(perm_idx, dtype=np.int64)]
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 6, 5, 4, generator=gen, dtype=torch.float32)
    out_a = model(x, fm8_partition_ids=base_fm8)
    xm = x.clone()
    non_us = base_fm8 != _US_EQ_CODE
    xm[:, non_us, :, :] = float("nan")
    out_b = model(xm, fm8_partition_ids=base_fm8)
    us_sel = base_fm8 == _US_EQ_CODE
    assert float((out_a[:, us_sel] - out_b[:, us_sel]).abs().max().item()) == 0.0
    assert bool(torch.isnan(out_b[:, non_us]).all().item())


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    s_blocks=st.sampled_from([4, 6, 8]),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    bad_idx=st.integers(min_value=0, max_value=49),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_prop_cscv_pbo_bounds_and_nonfinite_rejection(
    s_blocks: int, bad_val: float, bad_idx: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    n_obs = s_blocks * 16  # 16 >= 2*5 + 4
    mat = rng.standard_normal((n_obs, 4)).astype(np.float64) * 0.01
    res = compute_embargoed_cscv_pbo_fp64(
        mat, n_blocks=s_blocks, embargo_sessions=5, min_block_sessions=4
    )
    assert 0.0 <= res.pbo <= 1.0
    assert res.n_splits == math.comb(s_blocks, s_blocks // 2)

    bad_r = np.zeros(50, dtype=np.float64)
    bad_r[bad_idx] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        CandidateSeriesInput(
            candidate_id="F1_bad",
            family_id="F1",
            net_returns_2x=bad_r,
            crps_mix_by_session=np.full(50, 0.01, dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# Pass-2 Independent Adversarial Audit Regression Suite (#2316: P0-1..P2-5)
# ---------------------------------------------------------------------------


def test_p0_1_submodules_helpers_and_fp32_precision_knobs_fail_closed() -> None:
    """Every public submodule, helper, scalar validator, and PyTorch 2.14 fp32 knob fails closed."""
    enforce_strict_ieee_fp32()
    # 1. Submodule autocast rejection in __init__, forward, and backward + dtype casts
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionPolicyViolationError):
            PeriodicNumericalEmbedding(4, 8, init_seed=1)
        with pytest.raises(PrecisionPolicyViolationError):
            TabMBatchEnsembleLinear(4, 8, 2, init_seed=1)
        with pytest.raises(PrecisionPolicyViolationError):
            CausalLeftMovingAverage(3)
        with pytest.raises(PrecisionPolicyViolationError):
            MonotoneQuantile19Head(8, 2)
        with pytest.raises(PrecisionPolicyViolationError):
            KronosQuarantineGuard()
        with pytest.raises(PrecisionPolicyViolationError):
            ExternalSotaVictoryGate()
        with pytest.raises(PrecisionPolicyViolationError):
            compute_embargoed_cscv_pbo_fp64(np.zeros((80, 2), dtype=np.float64), n_blocks=4)

    pne = PeriodicNumericalEmbedding(4, 8, init_seed=1)
    tlin = TabMBatchEnsembleLinear(4, 8, 2, init_seed=1)
    cma = CausalLeftMovingAverage(3)
    qhead = MonotoneQuantile19Head(8, 2)

    for mod in (pne, tlin, cma, qhead):
        with pytest.raises(PrecisionPolicyViolationError):
            mod.half()
        with pytest.raises(PrecisionPolicyViolationError):
            mod.bfloat16()
        with pytest.raises(PrecisionPolicyViolationError):
            mod.double()
        with pytest.raises(PrecisionPolicyViolationError):
            mod.to(dtype=torch.bfloat16)
        with pytest.raises(PrecisionPolicyViolationError):
            mod.type(torch.bfloat16)

    # Input dtype rejection across bf16/fp16/fp64/complex64 (+ fp8 if present)
    bad_dtypes = [torch.bfloat16, torch.float16, torch.float64, torch.complex64]
    if hasattr(torch, "float8_e4m3fn"):
        bad_dtypes.append(torch.float8_e4m3fn)
    act_pne = torch.ones(1, 2, 4, dtype=torch.bool)
    act_cma3 = torch.ones(1, 2, 3, 4, dtype=torch.bool)
    for dt_bad in bad_dtypes:
        x_pne = torch.zeros(1, 2, 4).to(dtype=dt_bad)
        x_tlin = torch.zeros(1, 2, 4).to(dtype=dt_bad)
        x_cma = torch.zeros(1, 2, 3, 4).to(dtype=dt_bad)
        x_qh = torch.zeros(1, 2, 8).to(dtype=dt_bad)
        with pytest.raises(PrecisionPolicyViolationError):
            pne(x_pne, act_pne)
        with pytest.raises(PrecisionPolicyViolationError):
            tlin(x_tlin)
        with pytest.raises(PrecisionPolicyViolationError):
            cma(x_cma, act_cma3)
        with pytest.raises(PrecisionPolicyViolationError):
            qhead(x_qh)

    # Backward autocast rejection on submodule outputs
    xp = torch.randn(1, 2, 4, dtype=torch.float32, requires_grad=True)
    yp = pne(xp, act_pne)
    with (
        torch.autocast(device_type="cpu", dtype=torch.bfloat16),
        pytest.raises(PrecisionPolicyViolationError),
    ):
        yp.sum().backward()

    xt = torch.randn(1, 2, 4, dtype=torch.float32, requires_grad=True)
    yt = tlin(xt)
    with (
        torch.autocast(device_type="cpu", dtype=torch.bfloat16),
        pytest.raises(PrecisionPolicyViolationError),
    ):
        yt.sum().backward()

    xc = torch.randn(1, 2, 4, 4, dtype=torch.float32, requires_grad=True)
    tr, _ = cma(xc, torch.ones(1, 2, 4, 4, dtype=torch.bool))
    with (
        torch.autocast(device_type="cpu", dtype=torch.bfloat16),
        pytest.raises(PrecisionPolicyViolationError),
    ):
        tr.sum().backward()

    # Tampered bf16 parameter rejected in DLinear.decompose and submodule forwards
    dlin = DLinearExternalRival(input_dim=4, num_horizons=2, lookback=4, kernel_size=3)
    dlin.decomp.register_buffer("tamper_buf", torch.ones(1, dtype=torch.bfloat16))
    with pytest.raises(PrecisionPolicyViolationError):
        dlin.decompose(torch.randn(1, 2, 4, 4, dtype=torch.float32))

    # Helpers reject autocast and np.float16 scalars
    q_sample = torch.linspace(-1.0, 1.0, 19, dtype=torch.float32).view(1, 1, 1, 19)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionPolicyViolationError):
            extract_point_prediction(q_sample)
        with pytest.raises(PrecisionPolicyViolationError):
            to_b7_panel_inputs(q_sample)
    with pytest.raises(PrecisionPolicyViolationError):
        _require_finite_float(np.float16(0.5), "alpha")

    # PyTorch 2.14 new fp32_precision knobs (mkldnn='bf16', backends='tf32')
    with _preserve_torch_precision_flags():
        if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "fp32_precision"):
            torch.backends.mkldnn.fp32_precision = "bf16"
            with pytest.raises(PrecisionPolicyViolationError):
                assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()
        if hasattr(torch.backends, "fp32_precision"):
            torch.backends.fp32_precision = "tf32"
            with pytest.raises(PrecisionPolicyViolationError):
                assert_strict_ieee_fp32_runtime()
            enforce_strict_ieee_fp32()
        assert_strict_ieee_fp32_runtime()


def test_p0_2_ext1_historical_routing_requires_maturity_clock_and_enforces_embargo() -> None:
    """EXT-1 blocks historical routing without matured_at_ts_ns and enforces purge+embargo gap."""
    enforce_strict_ieee_fp32()
    panel = _make_gbdt_panel(n_sessions=42, n_us=4, n_cn=4, n_features=4, n_horizons=1, seed=81)
    t_cfg_nomat = PurgedGBDTTeacherConfig(
        backend="auto",
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        val_block_sessions=5,
        min_train_sessions=12,
        n_estimators=10,
        max_depth=3,
        leaf_embedding_dim=8,
        data_mode=DataMode.MODE_A_PRE2024,
        require_cert_clocks=False,
        min_active_samples=8,
        seed=42,
    )
    t_cfg = PurgedGBDTTeacherConfig(
        backend="auto",
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        val_block_sessions=5,
        min_train_sessions=12,
        n_estimators=10,
        max_depth=3,
        leaf_embedding_dim=8,
        data_mode=DataMode.MODE_A_PRE2024,
        require_cert_clocks=True,
        min_active_samples=8,
        seed=42,
    )
    # 1. Fitted without matured_at_ts_ns -> historical routing MUST fail closed!
    no_mat = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=1, teacher_config=t_cfg_nomat, min_cal_residuals=4)
    )
    no_mat.fit_predict_oof(
        panel["x"],
        panel["y"],
        session_ids=panel["session_ids"],
        market_ids=panel["market_ids"],
        instrument_types=panel["instrument_types"],
        decision_ts_ns=panel["decision_ts_ns"],
    )
    probe_mask = (panel["market_ids"] == int(MarketId.US_EQ)) & (panel["session_ids"] == 30)
    with pytest.raises(ValueError, match="MATURITY_CLOCK_REQUIRED_FOR_HISTORICAL_ROUTING"):
        no_mat.predict(
            panel["x"][probe_mask],
            market_ids=panel["market_ids"][probe_mask],
            instrument_types=panel["instrument_types"][probe_mask],
            decision_ts_ns=panel["decision_ts_ns"][probe_mask],
            allow_historical_fold_routing=True,
        )

    # 2. Fitted WITH matured_at_ts_ns -> shocking target inside purge+embargo gap (s=39 for s=41)
    # cannot bleed into s=41 OOF or historical residual archive (total_gap=7 -> release at s+8).
    y_base = panel["y"].copy()
    y_shock = panel["y"].copy()
    us_sess = panel["session_ids"]
    us_only = panel["market_ids"] == int(MarketId.US_EQ)
    ad_a = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=1, teacher_config=t_cfg, min_cal_residuals=4)
    )
    oof_a = ad_a.fit_predict_oof(
        panel["x"],
        y_base,
        session_ids=us_sess,
        market_ids=panel["market_ids"],
        instrument_types=panel["instrument_types"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    # Also verify P2-2 read-only ndarray flags on OOF & predict outputs
    assert oof_a.quantiles_19_fp32.flags.writeable is False
    assert oof_a.point_fp32.flags.writeable is False
    assert oof_a.oof_valid_mask.flags.writeable is False

    # Shock a late OOF session (s=39) and evaluate s=41 (gap = 2 <= total_gap = 7 -> excluded!)
    shock_mask = us_only & (us_sess == 39)
    eval_mask = us_only & (us_sess == 41)
    y_shock[shock_mask] += 50.0
    ad_b = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=1, teacher_config=t_cfg, min_cal_residuals=4)
    )
    oof_b = ad_b.fit_predict_oof(
        panel["x"],
        y_shock,
        session_ids=us_sess,
        market_ids=panel["market_ids"],
        instrument_types=panel["instrument_types"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    # In the final OOF fold (neither s=39 nor s=41 is in any training fold), predictions and
    # embargoed residual quantiles at s=41 MUST be bit-identical (0.000e+00 drift)!
    assert bool(oof_a.oof_valid_mask[eval_mask].all())
    assert np.allclose(oof_a.point_fp32[eval_mask], oof_b.point_fp32[eval_mask], atol=0.0, rtol=0.0)
    assert np.allclose(
        oof_a.quantiles_19_fp32[eval_mask],
        oof_b.quantiles_19_fp32[eval_mask],
        atol=0.0,
        rtol=0.0,
    )
    hist_a = ad_a.predict(
        panel["x"][eval_mask],
        market_ids=panel["market_ids"][eval_mask],
        instrument_types=panel["instrument_types"][eval_mask],
        decision_ts_ns=panel["decision_ts_ns"][eval_mask],
        public_avail_ts_ns=panel["public_avail_ts_ns"][eval_mask],
        allow_historical_fold_routing=True,
    )
    hist_b = ad_b.predict(
        panel["x"][eval_mask],
        market_ids=panel["market_ids"][eval_mask],
        instrument_types=panel["instrument_types"][eval_mask],
        decision_ts_ns=panel["decision_ts_ns"][eval_mask],
        public_avail_ts_ns=panel["public_avail_ts_ns"][eval_mask],
        allow_historical_fold_routing=True,
    )
    assert hist_a.quantiles_19_fp32.flags.writeable is False
    assert np.allclose(hist_a.quantiles_19_fp32, hist_b.quantiles_19_fp32, atol=0.0, rtol=0.0)


def test_p0_3_mcs_greedy_pruning_no_outlier_bridging_and_extreme_scales() -> None:
    """MCS eliminates dominated constant cols even with 1e14 outlier and survives 1e-200 / 1e200."""
    n = 120
    rng = np.random.default_rng(314)
    # 1. Constant [0.02, 0.01, 1e14] -> ONLY col 1 (0.01) survives
    m1 = np.column_stack([np.full(n, 0.02), np.full(n, 0.01), np.full(n, 1e14)])
    inc1, pv1 = _run_scale_safe_mcs_fp64(
        m1, alpha=0.05, method="R", block_length=5, replicates=200, seed=7
    )
    assert inc1 == {1}
    assert pv1[0] == 0.0 and pv1[2] == 0.0 and pv1[1] == 1.0

    # 2. Outlier 1e15 cannot bridge g_var(0.01) and b_var(0.50)
    g_var = 0.01 + 0.002 * rng.standard_normal(n)
    b_var = 0.50 + 0.002 * rng.standard_normal(n)
    m2 = np.column_stack([np.full(n, 1e15), g_var, b_var])
    inc2, pv2 = _run_scale_safe_mcs_fp64(
        m2, alpha=0.05, method="R", block_length=5, replicates=200, seed=11
    )
    assert inc2 == {1}
    assert pv2[0] == 0.0 and pv2[2] < 0.05

    # 3. Non-transitive [1e15 + 5*noise, 0.01, 1e15 + 6*noise] does NOT crash and picks 0.01
    noise = rng.standard_normal(n)
    m3 = np.column_stack([1e15 + 5.0 * noise, np.full(n, 0.01), 1e15 + 6.0 * noise])
    inc3, pv3 = _run_scale_safe_mcs_fp64(
        m3, alpha=0.05, method="R", block_length=5, replicates=200, seed=13
    )
    assert inc3 == {1} and pv3[0] == 0.0 and pv3[2] == 0.0

    # 4. Extreme 1e-200 and 1e200 scales + mixed-scale matrix (no FloatingPointError)
    for scale in (1e-200, 1e200):
        ms = np.column_stack([g_var * scale, b_var * scale])
        incs, _ = _run_scale_safe_mcs_fp64(
            ms, alpha=0.05, method="R", block_length=5, replicates=200, seed=17
        )
        assert incs == {0}

    m_mix = np.column_stack([g_var * 1e-200, b_var * 1e-200, 1e200 + 1e190 * np.abs(noise)])
    inc_mix, pv_mix = _run_scale_safe_mcs_fp64(
        m_mix, alpha=0.05, method="R", block_length=5, replicates=200, seed=19
    )
    assert inc_mix == {0} and pv_mix[2] == 0.0

    # 5. E2E VictoryGate with EXT-1 = c_cand + 0.003 and EXT-6 = 1e14 eliminates EXT-1!
    cand, rivals = _make_victory_series(n_sessions=260, seed=707)
    rivals["EXT-1"] = ExternalRivalSeriesInput(
        rival_id="EXT-1",
        net_returns_2x=rivals["EXT-1"].net_returns_2x,
        crps_mix_by_session=cand.crps_mix_by_session + 0.003,
    )
    rivals["EXT-6"] = ExternalRivalSeriesInput(
        rival_id="EXT-6",
        net_returns_2x=rivals["EXT-6"].net_returns_2x,
        crps_mix_by_session=np.full_like(cand.crps_mix_by_session, 1e14),
    )
    gate = ExternalSotaVictoryGate(n_bootstrap=120, mcs_replicates=120, seed=707)
    verdict = gate.evaluate(cand, rivals, data_mode=DataMode.MODE_A_PRE2024)
    assert verdict.pairwise["EXT-1"].mcs_crps_pvalue == 0.0
    assert verdict.pairwise["EXT-1"].mcs_crps_included is False
    assert verdict.pairwise["EXT-6"].mcs_crps_pvalue == 0.0


def test_p0_4_kronos_guard_blocks_setattr_tampering_and_subclassing() -> None:
    """KronosQuarantineGuard cannot be subclassed or bypassed via object.__setattr__."""
    guard = KronosQuarantineGuard()
    object.__setattr__(guard, "earliest_clean_ts_ns", 1)
    with pytest.raises(PretrainContaminationError, match="KRONOS_CUTOFF_RELAXATION_FORBIDDEN"):
        guard.check_timestamps(_make_utc_ns(2024, 1, 1, 0, 0), data_mode=DataMode.MODE_B_LIVE_T0)

    with pytest.raises(TypeError, match="cannot be subclassed"):

        class _EvilKronosGuard(KronosQuarantineGuard):
            """Attempted subclass blocked by __init_subclass__."""


def test_p1_1_patchtst_forward_matches_forward_sequence_beyond_max_patches() -> None:
    """EXT-4 PatchTST forward(decision_step=t0) matches forward_sequence[:,:,t0] for deep layers."""
    enforce_strict_ieee_fp32()
    for stride, max_p, t_len in ((2, 4, 20), (1, 2, 8)):
        model = PatchTSTExternalRival(
            PatchTSTExternalConfig(
                input_dim=3,
                num_horizons=2,
                patch_len=2,
                stride=stride,
                max_patches=max_p,
                d_model=16,
                n_heads=2,
                num_layers=2,
                init_seed=19,
            )
        )
        gen = torch.Generator().manual_seed(23)
        x = torch.randn(1, 2, t_len, 3, generator=gen, dtype=torch.float32)
        seq = model.forward_sequence(x)
        for t0 in range(t_len):
            step = model(x, decision_step=t0)
            diff = float((seq[:, :, t0] - step).abs().max().item())
            assert diff <= 2e-6, f"mismatch at stride={stride} max_p={max_p} t0={t0}: {diff}"


def test_p1_2_trial_corr_matrix_validation_and_input_digest_binding() -> None:
    """trial_corr_matrix rejects asymmetric, non-unit-diag, out-of-range, and non-PSD matrices."""
    cand, rivals = _make_victory_series(n_sessions=200, seed=55)
    gate = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=55
    )
    k = CANONICAL_K_TOTAL
    bad_mats = [
        -np.eye(k, dtype=np.float64),
        np.zeros((k, k), dtype=np.float64),
        np.eye(k, dtype=np.float64) + 100.0 * np.triu(np.ones((k, k)), k=1),
        np.eye(k, dtype=np.float64) * 1.05,
        # Symmetric, unit diag, entries in [-1, 1], but negative eigenvalue (-1.0)
        np.where(np.eye(k, dtype=bool), 1.0, -0.5),
    ]
    for bm in bad_mats:
        with pytest.raises(ValueError, match="INVALID_TRIAL_CORR_MATRIX"):
            gate.evaluate(cand, rivals, trial_corr_matrix=bm)

    valid_corr = 0.5 * np.eye(k, dtype=np.float64) + 0.5 * np.ones((k, k), dtype=np.float64)
    v_none = gate.evaluate(cand, rivals)
    v_corr = gate.evaluate(cand, rivals, trial_corr_matrix=valid_corr)
    assert v_none.inputs_sha256 != v_corr.inputs_sha256
    assert 1.0 <= v_corr.effective_trials < float(k)


def test_p1_3_symmetric_optional_gates_and_zero_vol_positive_rival() -> None:
    """Asymmetric omission, market subsetting/length mismatch, and zero-vol +return rival fail."""
    cand, rivals = _make_victory_series(n_sessions=200, seed=88)
    gate = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=88
    )
    rng = np.random.default_rng(88)
    # 1. Rival sets crash_max_drawdown while candidate omits -> fail closed
    rivals_cmdd = dict(rivals)
    rivals_cmdd["EXT-1"] = ExternalRivalSeriesInput(
        rival_id="EXT-1",
        net_returns_2x=rivals["EXT-1"].net_returns_2x,
        crps_mix_by_session=rivals["EXT-1"].crps_mix_by_session,
        crash_max_drawdown=0.20,
    )
    v_cmdd = gate.evaluate(cand, rivals_cmdd)
    assert v_cmdd.passed is False
    assert v_cmdd.gate_results["crash_mdd_reduction"] is False
    assert "INCOMPLETE_CRASH_MAX_DRAWDOWN" in v_cmdd.failure_reasons

    # 2. Rivals set {US_EQ, CN_A}, candidate omits CN_A (cherry-picking) -> fail closed
    m_us = 0.004 + 0.008 * rng.standard_normal(60)
    m_cn = -0.001 + 0.008 * rng.standard_normal(60)
    cand_sub = CandidateSeriesInput(
        candidate_id=cand.candidate_id,
        family_id=cand.family_id,
        net_returns_2x=cand.net_returns_2x,
        crps_mix_by_session=cand.crps_mix_by_session,
        market_net_returns_2x={"US_EQ": m_us},
    )
    rivals_full_mkt = {
        rid: ExternalRivalSeriesInput(
            rival_id=rid,
            net_returns_2x=rv.net_returns_2x,
            crps_mix_by_session=rv.crps_mix_by_session,
            market_net_returns_2x={"US_EQ": m_us * 0.1, "CN_A": m_cn},
        )
        for rid, rv in rivals.items()
    }
    v_sub = gate.evaluate(cand_sub, rivals_full_mkt)
    assert v_sub.passed is False
    assert v_sub.gate_results["per_market_fm8_universality"] is False
    assert "MISSING_MARKET_RETURNS_CANDIDATE_CN_A" in v_sub.failure_reasons

    # 3. Rival supplies mismatched per-market length -> fail closed
    rivals_len = dict(rivals_full_mkt)
    rivals_len["EXT-2"] = ExternalRivalSeriesInput(
        rival_id="EXT-2",
        net_returns_2x=rivals["EXT-2"].net_returns_2x,
        crps_mix_by_session=rivals["EXT-2"].crps_mix_by_session,
        market_net_returns_2x={"US_EQ": m_us[:40], "CN_A": m_cn},
    )
    cand_both = CandidateSeriesInput(
        candidate_id=cand.candidate_id,
        family_id=cand.family_id,
        net_returns_2x=cand.net_returns_2x,
        crps_mix_by_session=cand.crps_mix_by_session,
        market_net_returns_2x={"US_EQ": m_us, "CN_A": m_us},
    )
    v_len = gate.evaluate(cand_both, rivals_len)
    assert v_len.gate_results["per_market_fm8_universality"] is False
    assert "MARKET_RETURNS_LENGTH_MISMATCH_EXT-2_US_EQ" in v_len.failure_reasons

    # 4. Zero-volatility strictly positive constant-return rival fails delta_sharpe_2x & per-market
    rivals_const = dict(rivals)
    rivals_const["EXT-3"] = ExternalRivalSeriesInput(
        rival_id="EXT-3",
        net_returns_2x=np.full_like(cand.net_returns_2x, 0.005),
        crps_mix_by_session=rivals["EXT-3"].crps_mix_by_session,
    )
    v_const = gate.evaluate(cand, rivals_const)
    assert v_const.passed is False
    assert v_const.gate_results["delta_sharpe_2x"] is False
    assert "RIVAL_ZERO_VOL_POSITIVE_RETURN:EXT-3" in v_const.failure_reasons

    rivals_mkt_const = dict(rivals_full_mkt)
    rivals_mkt_const["EXT-4"] = ExternalRivalSeriesInput(
        rival_id="EXT-4",
        net_returns_2x=rivals["EXT-4"].net_returns_2x,
        crps_mix_by_session=rivals["EXT-4"].crps_mix_by_session,
        market_net_returns_2x={"US_EQ": np.full(60, 0.005), "CN_A": m_cn},
    )
    v_mc = gate.evaluate(cand_both, rivals_mkt_const)
    assert v_mc.gate_results["per_market_fm8_universality"] is False
    assert "RIVAL_ZERO_VOL_POSITIVE_MARKET_RETURN:EXT-4:US_EQ" in v_mc.failure_reasons


def test_p1_4_signed_zero_digest_subnormal_crps_extreme_1e308_and_config_binding() -> None:
    """-0.0 == +0.0 digests; subnormal CRPS & 1e308 returns safe; config & b7_metrics bind."""
    cand, rivals = _make_victory_series(n_sessions=200, seed=99)
    gate_a = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=99
    )
    # 1. Signed zero canonicalization
    r_pos = cand.net_returns_2x.copy()
    r_neg = cand.net_returns_2x.copy()
    c_pos = cand.crps_mix_by_session.copy()
    c_neg = cand.crps_mix_by_session.copy()
    r_pos[0] = 0.0
    r_neg[0] = -0.0
    c_pos[0] = 0.0
    c_neg[0] = -0.0
    cp = CandidateSeriesInput("c", "F1", r_pos, c_pos)
    cn = CandidateSeriesInput("c", "F1", r_neg, c_neg)
    vp = gate_a.evaluate(cp, rivals)
    vn = gate_a.evaluate(cn, rivals)
    assert vp.inputs_sha256 == vn.inputs_sha256
    assert vp.verdict_sha256 == vn.verdict_sha256

    # 2. Config threshold & b7_metrics binding in SHA-256 digests
    gate_b = ExternalSotaVictoryGate(
        min_dsr=0.96,
        cscv_n_blocks=6,
        cscv_min_block_sessions=8,
        n_bootstrap=100,
        mcs_replicates=100,
        seed=99,
    )
    assert gate_b.evaluate(cp, rivals).verdict_sha256 != vp.verdict_sha256

    rec_m = MetricEvaluationRecord(
        name="sharpe_2x",
        value=1.5,
        computable=True,
        na_reason=None,
        n_obs=200,
        population="all",
        unit="ratio",
        direction="higher_is_better",
        formula_ref="B7:1",
    )
    cp_b7 = CandidateSeriesInput("c", "F1", r_pos, c_pos, b7_metrics={"sharpe_2x": rec_m})
    assert gate_a.evaluate(cp_b7, rivals).inputs_sha256 != vp.inputs_sha256

    # 3. Subnormal rival CRPS (1e-320) fails crps_skill cleanly without overflowing _format_fp64
    rivals_sub = dict(rivals)
    rivals_sub["EXT-1"] = ExternalRivalSeriesInput(
        rival_id="EXT-1",
        net_returns_2x=rivals["EXT-1"].net_returns_2x,
        crps_mix_by_session=np.full_like(cand.crps_mix_by_session, 1e-320),
    )
    v_sub = gate_a.evaluate(cand, rivals_sub)
    assert v_sub.gate_results["crps_skill"] is False
    assert "CRPS_SKILL_RATIO_OVERFLOW" in v_sub.failure_reasons
    assert len(v_sub.verdict_sha256) == 64

    # 4. Extreme 1e308 vs -1e308 returns produce zero OverflowError / FloatingPointError
    cand_big = CandidateSeriesInput(
        "c_big",
        "F1",
        np.full(200, 1e308, dtype=np.float64),
        np.full(200, 1e200, dtype=np.float64),
    )
    rivals_big = {
        rid: ExternalRivalSeriesInput(
            rival_id=rid,
            net_returns_2x=np.full(200, -1e308, dtype=np.float64),
            crps_mix_by_session=np.full(200, 1e200 * (1.1 + 0.01 * i), dtype=np.float64),
        )
        for i, rid in enumerate(CANONICAL_EXTERNAL_RIVAL_IDS)
    }
    v_big = gate_a.evaluate(cand_big, rivals_big)
    assert len(v_big.verdict_sha256) == 64
    assert math.isfinite(v_big.pairwise["EXT-1"].mean_ret_diff)


def test_p1_5_inactive_cell_masking_and_backward_nan_safety() -> None:
    """CausalLeftMovingAverage & causal_scale_only_rms_normalize block inactive values & 0*NaN."""
    enforce_strict_ieee_fp32()
    cma = CausalLeftMovingAverage(3)
    act = torch.tensor([[[[False], [True], [True]]]], dtype=torch.bool)
    for bad in (999.0, float("nan")):
        x = torch.tensor([[[[bad], [2.0], [3.0]]]], dtype=torch.float32)
        trend, seas = cma(x, active_mask=act)
        assert float(trend[0, 0, 1, 0].item()) == 2.0
        assert float(trend[0, 0, 2, 0].item()) == 2.5
        assert float(seas[0, 0, 0, 0].item()) == 0.0
        assert bool(torch.isfinite(trend).all().item())

    xr = torch.tensor([[[[float("nan")], [2.0], [3.0]]]], dtype=torch.float32, requires_grad=True)
    xn, sc = causal_scale_only_rms_normalize(xr, act)
    (xn.sum() + sc.sum()).backward()
    assert xr.grad is not None
    assert bool(torch.isfinite(xr.grad).all().item())
    assert float(xr.grad[0, 0, 0, 0].item()) == 0.0

    with pytest.raises(TypeError):
        causal_scale_only_rms_normalize(xr.detach(), act, prior_var=True)  # type: ignore[arg-type]
    x_empty = torch.empty(1, 1, 0, 2, dtype=torch.float32)
    a_empty = torch.empty(1, 1, 0, 2, dtype=torch.bool)
    xe_n, xe_s = causal_scale_only_rms_normalize(x_empty, a_empty)
    assert xe_n.shape == (1, 1, 0, 2) and xe_s.shape == (1, 1, 0, 2)


def test_p1_6_p1_7_whitespace_ids_and_master_market_context_validation() -> None:
    """Whitespace-padded identifiers fail closed; MASTER validates market_context before slicing."""
    enforce_strict_ieee_fp32()
    with pytest.raises(ValueError, match="whitespace"):
        ExternalRivalMetadata(rival_id=" F6", name="x", paradigm="p", citation="c", param_count=0)
    with pytest.raises(ValueError, match="whitespace"):
        CandidateSeriesInput(
            candidate_id=" cand ",
            family_id="F1",
            net_returns_2x=np.zeros(5, dtype=np.float64),
            crps_mix_by_session=np.ones(5, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="whitespace"):
        CandidateSeriesInput(
            candidate_id="cand",
            family_id="F1",
            net_returns_2x=np.zeros(5, dtype=np.float64),
            crps_mix_by_session=np.ones(5, dtype=np.float64),
            market_net_returns_2x={" US_EQ ": np.zeros(5, dtype=np.float64)},
        )

    master = MasterAAAI24ExternalRival(
        MasterAAAI24ExternalConfig(
            input_dim=4,
            market_context_dim=3,
            num_horizons=1,
            d_model=12,
            t_nhead=3,
            s_nhead=2,
            init_seed=7,
        )
    )
    fm8 = _make_mixed_fm8_ids()
    x = torch.randn(1, 6, 5, 4, dtype=torch.float32)
    # 3D bf16 market_context -> PrecisionPolicyViolationError (NOT IndexError!)
    with pytest.raises(PrecisionPolicyViolationError):
        master(
            x,
            fm8_partition_ids=fm8,
            market_context=torch.zeros(1, 6, 3, dtype=torch.bfloat16),
            decision_step=2,
        )
    # Wrong T_ctx != T even when decision_step=2 < T_ctx -> ValueError!
    with pytest.raises(ValueError, match="shape"):
        master(
            x,
            fm8_partition_ids=fm8,
            market_context=torch.zeros(1, 6, 4, 3, dtype=torch.float32),
            decision_step=2,
        )
    # ERA_ABSENT asset with NaN in market_context allowed under strict_finite_inputs=True
    pres = torch.ones(1, 6, 5, dtype=torch.int8)
    pres[:, 0, :] = ERA_ABSENT
    mctx = torch.randn(1, 6, 5, 3, dtype=torch.float32)
    mctx[:, 0, :, :] = float("nan")
    out = master(
        x,
        presence_i8=pres,
        fm8_partition_ids=fm8,
        market_context=mctx,
        strict_finite_inputs=True,
    )
    assert float(out[:, 0].abs().max().item()) == 0.0
    assert bool(torch.isfinite(out).all().item())


def test_p2_1_to_p2_4_misc_hardening_regressions() -> None:
    """Covers CSCV tie invariance & n_blocks cap, EXT-1 predict_tensor, Kronos & head edges."""
    enforce_strict_ieee_fp32()
    # P2-1: CSCV tie invariance under column reversal + n_blocks > 20 rejected
    rng = np.random.default_rng(404)
    col_a = 0.002 + 0.01 * rng.standard_normal(96)
    col_b = col_a.copy()
    col_c = -0.001 + 0.01 * rng.standard_normal(96)
    mat_fwd = np.column_stack([col_a, col_b, col_c])
    mat_rev = np.column_stack([col_c, col_b, col_a])
    res_f = compute_embargoed_cscv_pbo_fp64(
        mat_fwd, n_blocks=4, embargo_sessions=5, min_block_sessions=6, candidate_col=0
    )
    res_r = compute_embargoed_cscv_pbo_fp64(
        mat_rev, n_blocks=4, embargo_sessions=5, min_block_sessions=6, candidate_col=2
    )
    assert res_f.pbo == res_r.pbo
    assert abs(res_f.candidate_is_win_rate - res_r.candidate_is_win_rate) <= 1e-12
    assert abs(res_f.median_logit - res_r.median_logit) <= 1e-12
    with pytest.raises(ValueError, match="<= 20"):
        compute_embargoed_cscv_pbo_fp64(
            np.zeros((1000, 2), dtype=np.float64), n_blocks=22, embargo_sessions=5
        )
    with pytest.raises(ValueError, match="<= 20"):
        ExternalSotaVictoryGateConfig(cscv_n_blocks=22)

    # P2-2: EXT-1 predict_tensor N==T ambiguity, empty T==0, all-NaN unfitted partition
    panel = _make_gbdt_panel(n_sessions=36, n_us=4, n_cn=4, n_features=4, n_horizons=1, seed=91)
    ad = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(
            num_horizons=1,
            teacher_config=PurgedGBDTTeacherConfig(
                backend="auto",
                max_horizon_sessions=1,
                purge_gap_sessions=2,
                embargo_sessions=5,
                val_block_sessions=5,
                min_train_sessions=12,
                n_estimators=8,
                max_depth=3,
                leaf_embedding_dim=8,
                data_mode=DataMode.MODE_A_PRE2024,
                require_cert_clocks=True,
                min_active_samples=8,
                seed=42,
            ),
            min_cal_residuals=4,
        )
    )
    ad.fit_predict_oof(
        panel["x"],
        panel["y"],
        session_ids=panel["session_ids"],
        market_ids=panel["market_ids"],
        instrument_types=panel["instrument_types"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    fut_ts = _build_exchange_open_timestamps_ns("XNYS", "2023-06-01", 3)
    with pytest.raises(ValueError, match="AMBIGUOUS_DECISION_TS_SHAPE"):
        ad.predict_tensor(
            torch.zeros(1, 3, 3, 4, dtype=torch.float32),
            market_ids=np.full(3, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(3, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            decision_ts_ns=fut_ts.reshape(1, 3),
        )
    ok_t = ad.predict_tensor(
        torch.zeros(1, 3, 3, 4, dtype=torch.float32),
        market_ids=np.full(3, int(MarketId.US_EQ), dtype=np.int64),
        instrument_types=np.full(3, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        decision_ts_ns=fut_ts.reshape(1, 3),
        decision_ts_axis="time",
    )
    assert ok_t.shape == (1, 3, 1, 19)
    with pytest.raises(ValueError):
        ad.predict_tensor(
            torch.empty(1, 2, 0, 4, dtype=torch.float32),
            market_ids=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            decision_ts_ns=np.empty(0, dtype=np.int64),
        )
    # Unfitted CRYPTO partition with all-NaN active rows must still fail closed!
    with pytest.raises(KeyError):
        ad.predict(
            np.full((2, 4), np.nan, dtype=np.float32),
            market_ids=np.full(2, int(MarketId.CRYPTO_24X7), dtype=np.int64),
            instrument_types=np.full(2, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64),
            decision_ts_ns=fut_ts[:2],
            public_avail_ts_ns=fut_ts[:2] - 60_000_000_000,
            strict_finite_inputs=False,
        )

    # P2-3: Kronos edge cases (INT64_MIN, 10**30, -10**25, lowercase z + ns, ts==0, clocks)
    guard = KronosQuarantineGuard()
    with pytest.raises(ValueError):
        guard.check_epoch_days(INT64_MIN)
    with pytest.raises(ValueError):
        guard.check_epoch_days(10**30)
    with pytest.raises(PretrainContaminationError):
        KronosQuarantineGuard(earliest_clean_ts_ns=-(10**25))
    r_ns0 = guard.check_date("2024-07-01T00:00:00.000000000Z")
    r_ns9 = guard.check_date("2024-07-01T00:00:00.000000999z")
    assert r_ns9.min_decision_ts_ns - r_ns0.min_decision_ts_ns == 999
    assert r_ns0.sha256_digest != r_ns9.sha256_digest
    with pytest.raises(ValueError, match="nanosecond"):
        guard.check_date("2024-07-01T00:00:00.1234567891Z")
    with pytest.raises(PretrainContaminationError):
        guard.check_timestamps(0, data_mode=DataMode.MODE_B_LIVE_T0)
    r_clk = guard.check_timestamps(
        [KRONOS_EARLIEST_CLEAN_TS_NS],
        public_avail_ts_ns=[KRONOS_EARLIEST_CLEAN_TS_NS - 10],
        label_matured_ts_ns=[KRONOS_EARLIEST_CLEAN_TS_NS + NS_PER_DAY],
    )
    assert r_clk.sha256_digest != r_ns0.sha256_digest
    with pytest.raises(ValueError, match="PUBLIC_AVAIL_LOOKAHEAD"):
        guard.check_timestamps(
            [KRONOS_EARLIEST_CLEAN_TS_NS],
            public_avail_ts_ns=[KRONOS_EARLIEST_CLEAN_TS_NS + 1],
        )
    with pytest.raises(ValueError, match="LABEL_MATURED_BEFORE_DECISION"):
        guard.check_timestamps(
            [KRONOS_EARLIEST_CLEAN_TS_NS],
            label_matured_ts_ns=[KRONOS_EARLIEST_CLEAN_TS_NS - 1],
        )

    # P2-4: Guard.backward non-tensor, MonotoneQuantile19Head 1e38 no NaN, quantile -5e-13, etc.
    class _DummyCtx:
        module_ref = None

    with pytest.raises(PrecisionPolicyViolationError):
        StrictIEEEFP32AutogradGuard.backward(_DummyCtx(), 1.0)  # type: ignore[arg-type]

    qh = MonotoneQuantile19Head(4, 1)
    with torch.no_grad():
        qh.proj.weight.fill_(1.0)
        qh.proj.bias.zero_()
    q_ext = qh(torch.full((1, 1, 4), 1e38, dtype=torch.float32))
    assert bool(torch.isfinite(q_ext).all().item())
    assert bool(((q_ext[..., 1:] - q_ext[..., :-1]) >= 0.0).all().item())

    q_cross = np.zeros((1, 1, 1, 19), dtype=np.float64)
    q_cross[..., 5] = -5e-13
    with pytest.raises(ValueError, match="monotonicity"):
        to_b7_panel_inputs(q_cross)
    with pytest.raises(ValueError):
        to_b7_panel_inputs(np.zeros((1, 1, 1), dtype=np.float64), point_method="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_point_prediction(np.array(1.0, dtype=np.float64))
    with pytest.raises(TypeError):
        PeriodicNumericalEmbedding(4, 8, init_seed=True)
    with pytest.raises(TypeError):
        TabMBatchEnsembleLinear(4, 8, 2, init_seed=True)


# ---------------------------------------------------------------------------
# Pass-3 Unified Closure Regression Tests (#2387: Cross-Seam, Prover, P1/P2)
# ---------------------------------------------------------------------------


def test_pass3_cross_seam_lo_hac_zero_ns_kronos_taint_and_cx_esr_2() -> None:
    """Covers CARBON-XSEAM-P0-2 (sharpe_lo_hac), P0-5 (0 ns), P1-2 (ctx taint), and CX-ESR-2."""
    from mars_titan.v15.stats.certification_v15 import lo_2002_sharpe

    enforce_strict_ieee_fp32()
    # 1. CARBON-XSEAM-P0-2: ExternalSotaVictoryGate reports sharpe_lo_hac (not inflated sharpe_lo)
    cand, rivals = _make_victory_series(n_sessions=252, seed=2025)
    gate = ExternalSotaVictoryGate(
        periods_per_year=252.0,
        cscv_n_blocks=6,
        cscv_min_block_sessions=8,
        n_bootstrap=100,
        mcs_replicates=100,
        seed=2025,
    )
    verdict = gate.evaluate(cand, rivals, data_mode=DataMode.MODE_A_PRE2024)
    lo_ref = lo_2002_sharpe(cand.net_returns_2x, q=252)
    assert verdict.candidate_sharpe_lo_2x is not None
    assert math.isclose(
        verdict.candidate_sharpe_lo_2x, float(lo_ref.sharpe_lo_hac), rel_tol=0.0, abs_tol=1e-12
    )

    # 2. CARBON-XSEAM-P0-5: _validate_timestamps_ns allows legitimate 0 ns (1970-01-01Z),
    # while still rejecting INT64_MIN, >= 2**62, and backwards jumps without int64 wraparound.
    ts_epoch = np.array([-NS_PER_DAY, 0, NS_PER_DAY], dtype=np.int64)
    checked = _validate_timestamps_ns(
        ts_epoch, batch_size=1, time_len=3, data_mode=DataMode.MODE_A_PRE2024
    )
    assert int(checked[1]) == 0
    with pytest.raises(ValueError, match="INT64_MIN"):
        _validate_timestamps_ns(
            np.array([INT64_MIN, 0, NS_PER_DAY], dtype=np.int64),
            batch_size=1,
            time_len=3,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    with pytest.raises(ValueError, match="2\\*\\*62"):
        _validate_timestamps_ns(
            np.array([0, 1 << 62], dtype=np.int64),
            batch_size=1,
            time_len=2,
            data_mode=DataMode.MODE_B_LIVE_T0,
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        _validate_timestamps_ns(
            np.array([NS_PER_DAY, 0], dtype=np.int64),
            batch_size=1,
            time_len=2,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # KronosQuarantineGuard MUST still reject ts == 0 with PretrainContaminationError!
    guard = KronosQuarantineGuard()
    with pytest.raises(PretrainContaminationError):
        guard.check_timestamps(0, data_mode=DataMode.MODE_B_LIVE_T0)

    # 3. CARBON-XSEAM-P1-2: context_overlaps_pretrain taint flag & strict VictoryGate propagation
    rec_omitted = guard.check_timestamps(KRONOS_EARLIEST_CLEAN_TS_NS)
    assert rec_omitted.context_window_clean is None
    assert rec_omitted.context_overlaps_pretrain is True
    rec_overlap = guard.check_timestamps(
        _make_utc_ns(2024, 8, 1),
        context_window_start_ts_ns=KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS,
    )
    assert rec_overlap.context_window_clean is False
    assert rec_overlap.context_overlaps_pretrain is True
    rec_clean = guard.check_timestamps(
        _make_utc_ns(2024, 8, 1),
        context_window_start_ts_ns=KRONOS_EARLIEST_CLEAN_TS_NS,
    )
    assert rec_clean.context_window_clean is True
    assert rec_clean.context_overlaps_pretrain is False
    assert rec_overlap.sha256_digest != rec_clean.sha256_digest

    strict_guard = KronosQuarantineGuard(require_clean_context_window=True)
    with pytest.raises(PretrainContaminationError, match="KRONOS_CONTEXT_WINDOW_REQUIRED"):
        strict_guard.check_timestamps(KRONOS_EARLIEST_CLEAN_TS_NS)

    rivals_k = dict(rivals)
    rivals_k[QUARANTINED_KRONOS_RIVAL_ID] = ExternalRivalSeriesInput(
        rival_id=QUARANTINED_KRONOS_RIVAL_ID,
        net_returns_2x=rivals["EXT-1"].net_returns_2x,
        crps_mix_by_session=rivals["EXT-1"].crps_mix_by_session,
    )
    ts_b = _build_weekday_timestamps_ns(dt.date(2024, 7, 1), 252)
    v_k_default = gate.evaluate(
        cand, rivals_k, data_mode=DataMode.MODE_B_LIVE_T0, timestamps_ns=ts_b
    )
    assert v_k_default.kronos_quarantine_receipt is not None
    assert v_k_default.kronos_quarantine_receipt.context_overlaps_pretrain is True

    strict_gate = ExternalSotaVictoryGate(
        require_clean_kronos_context_window=True,
        cscv_n_blocks=6,
        cscv_min_block_sessions=8,
        n_bootstrap=100,
        mcs_replicates=100,
        seed=2025,
    )
    with pytest.raises(PretrainContaminationError, match="KRONOS_CONTEXT_WINDOW_REQUIRED"):
        strict_gate.evaluate(cand, rivals_k, data_mode=DataMode.MODE_B_LIVE_T0, timestamps_ns=ts_b)
    with pytest.raises(PretrainContaminationError, match="KRONOS_CONTEXT_WINDOW_CONTAMINATION"):
        strict_gate.evaluate(
            cand,
            rivals_k,
            data_mode=DataMode.MODE_B_LIVE_T0,
            timestamps_ns=ts_b,
            kronos_context_window_start_ts_ns=KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS,
        )
    v_k_clean = strict_gate.evaluate(
        cand,
        rivals_k,
        data_mode=DataMode.MODE_B_LIVE_T0,
        timestamps_ns=ts_b,
        kronos_context_window_start_ts_ns=KRONOS_EARLIEST_CLEAN_TS_NS,
    )
    assert v_k_clean.kronos_quarantine_receipt is not None
    assert v_k_clean.kronos_quarantine_receipt.context_overlaps_pretrain is False
    assert v_k_clean.kronos_quarantine_receipt.context_window_clean is True

    # 4. CX-ESR-2: earliest_clean_ts_ns > INT64_MAX rejected (e.g. 1 << 70)
    with pytest.raises(ValueError, match="signed int64"):
        KronosQuarantineGuard(earliest_clean_ts_ns=1 << 70)
    with pytest.raises(ValueError, match="signed int64"):
        KronosQuarantineGuard(earliest_clean_ts_ns=(1 << 63))


def test_pass3_p1_1_kronos_check_date_rejects_frac_tz_and_handles_compact_iso_ns() -> None:
    """Fractional-sec tz offsets rejected fail-closed; compact ISO preserves exact 9-digit ns."""
    guard = KronosQuarantineGuard()
    for bad_iso in (
        "2024-07-01T00:00:00+00:00:00.5",
        "2024-07-01T00:00:00+00:00:00.000001",
        "2024-07-01T02:00:00+02:00:00.000000999",
        "2024-07-01T00:00:00+000000.5",
        "20240701T000000.0000000001z",
        "2024-07-01T000000.0000000001Z",
        "2024-07-01T00:00:60Z",
        "2024-07-01T24:00:00Z",
        "2024-07-01T00:00:00+24:00",
        "2024-07-01T00:00:00",
    ):
        with pytest.raises(ValueError):
            guard.check_date(bad_iso, data_mode=DataMode.MODE_B_LIVE_T0)

    # Integer-second positive tz shifting before 2024-07-01T00:00:00Z -> PretrainContaminationError
    with pytest.raises(PretrainContaminationError):
        guard.check_date("2024-07-01T02:00:00+02:00:01", data_mode=DataMode.MODE_B_LIVE_T0)

    # Compact ISO preserves exact 9-digit nanoseconds and distinct digests
    r_c0 = guard.check_date("20240701T000000.000000000Z")
    r_c9 = guard.check_date("20240701T000000.000000999Z")
    r_m9 = guard.check_date("2024-07-01T000000.000000999z")
    assert r_c9.min_decision_ts_ns - r_c0.min_decision_ts_ns == 999
    assert r_c9.min_decision_ts_ns == r_m9.min_decision_ts_ns
    assert r_c0.sha256_digest != r_c9.sha256_digest
    assert guard.check_date("20240701").min_decision_ts_ns == KRONOS_EARLIEST_CLEAN_TS_NS


def test_pass3_p1_2_mixin_to_tensor_kwarg_blocked_across_all_9_modules() -> None:
    """_StrictIEEEFP32ModuleMixin.to(tensor=bf16/fp16/fp64) blocks mutation on all 9 classes."""
    enforce_strict_ieee_fp32()
    modules = [
        PeriodicNumericalEmbedding(4, 8, init_seed=1),
        TabMBatchEnsembleLinear(4, 8, 2, init_seed=1),
        CausalLeftMovingAverage(3),
        MonotoneQuantile19Head(8, 2),
        TabMRealMLPExternalRival(input_dim=4, num_horizons=1, d_model=8, ensemble_size=2),
        MasterAAAI24ExternalRival(input_dim=4, num_horizons=1, d_model=8, t_nhead=2, s_nhead=2),
        PatchTSTExternalRival(input_dim=4, num_horizons=1, d_model=8, n_heads=2, num_layers=1),
        ITransformerExternalRival(input_dim=4, num_horizons=1, d_model=8, n_heads=2, num_layers=1),
        DLinearExternalRival(input_dim=4, num_horizons=1, lookback=4, kernel_size=3),
    ]
    for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
        bad_t = torch.zeros(1, dtype=bad_dt)
        for mod in modules:
            with pytest.raises(PrecisionPolicyViolationError):
                mod.to(tensor=bad_t)
            for p in mod.parameters():
                assert p.dtype == torch.float32
    # Earlier invalid positional dtype cannot be masked by later torch.float32
    with pytest.raises(PrecisionPolicyViolationError):
        modules[0].to(torch.bfloat16, torch.float32)


def test_pass3_p1_3_mcs_extreme_multiscale_and_oscillating_no_crash() -> None:
    """MCS survives 1e80/1e-80, 1e100/1e-100, 1e160/1e-160, 1e20/1e-160, and oscillating 1e200."""
    n = 120
    rng = np.random.default_rng(777)
    g = 0.01 + 0.002 * rng.standard_normal(n)
    b = 0.50 + 0.002 * rng.standard_normal(n)
    u = np.abs(rng.standard_normal(n)) + 1.0
    osc = np.sin(np.linspace(0.0, 20.0 * math.pi, n))

    for hi, lo in (
        (1e160, 1e-160),
        (1e120, 1e-120),
        (1e100, 1e-100),
        (1e100, 1e-80),
        (1e20, 1e-160),
        (1e80, 1e-80),
        (1e50, 1e-120),
    ):
        mat = np.column_stack([g * lo, b * lo, u * hi])
        inc, pv = _run_scale_safe_mcs_fp64(
            mat, alpha=0.05, method="R", block_length=5, replicates=120, seed=17
        )
        assert inc == {0} and pv[2] == 0.0

    # Oscillating 1e200*sin(t) alongside 1e-200 columns (cannot strictly peel!) for both R & max
    mat_osc = np.column_stack([g * 1e-200, b * 1e-200, 1e200 * osc])
    for meth in ("R", "max"):
        inc_o, pv_o = _run_scale_safe_mcs_fp64(
            mat_osc,
            alpha=0.05,
            method=meth,  # type: ignore[arg-type]
            block_length=5,
            replicates=120,
            seed=29,
        )
        assert len(inc_o) >= 1 and 0 in inc_o
        assert all(0.0 <= pv_o[k] <= 1.0 and math.isfinite(pv_o[k]) for k in range(3))

    # E2E VictoryGate with 1e160/1e-160 CRPS and 1e200*sin/1e-200 returns under -W error
    cand, rivals = _make_victory_series(n_sessions=200, seed=313)
    osc200 = np.sin(np.linspace(0.0, 30.0 * math.pi, 200))
    cand_e = CandidateSeriesInput(
        "c_ms", "F1", cand.net_returns_2x * 1e-200, cand.crps_mix_by_session * 1e-160
    )
    rivals_e = {
        rid: ExternalRivalSeriesInput(
            rival_id=rid,
            net_returns_2x=(1e200 * osc200 if rid == "EXT-6" else rv.net_returns_2x * 1e-200),
            crps_mix_by_session=(
                (1.0 + np.abs(osc200)) * 1e160
                if rid == "EXT-6"
                else rv.crps_mix_by_session * 1e-160
            ),
        )
        for rid, rv in rivals.items()
    }
    gate = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=313
    )
    v_e = gate.evaluate(cand_e, rivals_e)
    assert len(v_e.verdict_sha256) == 64


def test_pass3_p1_4_p1_5_subnormal_crash_mdd_and_rms_inactive_grad_nan() -> None:
    """Subnormal crash_max_drawdown=1e-320 fails cleanly; rms_norm blocks grad_output[inact]=NaN."""
    enforce_strict_ieee_fp32()
    # P1-4: subnormal crash_max_drawdown on EXT-1 and EXT-3
    cand, rivals = _make_victory_series(n_sessions=200, seed=414)
    cand_m = CandidateSeriesInput(
        cand.candidate_id,
        cand.family_id,
        cand.net_returns_2x,
        cand.crps_mix_by_session,
        crash_max_drawdown=0.5,
    )
    gate = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=414
    )
    for bad_rid in ("EXT-1", "EXT-3"):
        rivals_m = {
            rid: ExternalRivalSeriesInput(
                rival_id=rid,
                net_returns_2x=rv.net_returns_2x,
                crps_mix_by_session=rv.crps_mix_by_session,
                crash_max_drawdown=(1e-320 if rid == bad_rid else 0.8),
            )
            for rid, rv in rivals.items()
        }
        vm = gate.evaluate(cand_m, rivals_m)
        assert vm.passed is False
        assert vm.gate_results["crash_mdd_reduction"] is False
        assert "CRASH_MDD_RATIO_OVERFLOW" in vm.failure_reasons
        assert len(vm.verdict_sha256) == 64

    # P1-5: grad_output[inactive]=NaN must NOT leak NaN into earlier active steps (win=None & 3)
    for win in (None, 3):
        xr = torch.tensor([[[[1.0], [2.0], [3.0]]]], dtype=torch.float32, requires_grad=True)
        act = torch.tensor([[[[True], [True], [False]]]], dtype=torch.bool)
        xn, _ = causal_scale_only_rms_normalize(xr, act, window=win)
        g_out = torch.tensor([[[[1.0], [1.0], [float("nan")]]]], dtype=torch.float32)
        xn.backward(g_out)
        assert xr.grad is not None
        assert bool(torch.isfinite(xr.grad).all().item()), f"NaN grad leak for window={win}"
        assert float(xr.grad[0, 0, 2, 0].item()) == 0.0


def test_pass3_p2_1_to_p2_3_bounds_edges_and_sparse_weekly_ext1_parity() -> None:
    """Covers periods_per_year bounds, all P2-2 micro-edges, and sparse/weekly EXT-1 parity."""
    enforce_strict_ieee_fp32()
    # P2-1: periods_per_year bounds [1.0, 525_960.0]
    for bad_ppy in (0.1, 0.4, 0.99, 1e6, 1e10, 1e308):
        with pytest.raises(ValueError, match="periods_per_year"):
            ExternalSotaVictoryGateConfig(periods_per_year=bad_ppy)
    assert ExternalSotaVictoryGateConfig(periods_per_year=1.0).periods_per_year == 1.0
    assert ExternalSotaVictoryGateConfig(periods_per_year=525_960.0).periods_per_year == 525_960.0

    # P2-2 micro-edges
    _, empty_s = causal_scale_only_rms_normalize(
        torch.empty(1, 2, 0, 4, dtype=torch.float32),
        torch.empty(1, 2, 0, 4, dtype=torch.bool),
        prior_var=1e308,
    )
    assert empty_s.shape == (1, 2, 0, 4) and empty_s.dtype == torch.float32
    with pytest.raises(ValueError, match="overflows IEEE float64"):
        _require_finite_float(10**400, "huge")
    ep_big = extract_point_prediction(np.full((1, 1, 19), 1e100, dtype=np.float64), method="median")
    assert isinstance(ep_big, np.ndarray) and ep_big.dtype == np.float32
    ep_qm = extract_point_prediction(
        np.full((1, 1, 19), 1e100, dtype=np.float64), method="quadrature_mean"
    )
    assert isinstance(ep_qm, np.ndarray) and ep_qm.dtype == np.float32
    tabm = TabMRealMLPExternalRival(input_dim=4, num_horizons=1, d_model=8, ensemble_size=2)
    with pytest.raises(TypeError):
        tabm(torch.randn(1, 2, 4, dtype=torch.float32), presence_i8="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected >=1D tensor h"):
        MonotoneQuantile19Head(4, 1)(torch.tensor(1.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="immutable tuple"):
        ExternalRivalMetadata(
            rival_id="EXT-1",
            name="x",
            paradigm="p",
            citation="c",
            param_count=0,
            canonical_families=["F1", "F2", "F3", "F4", "F5"],  # type: ignore[arg-type]
        )
    with pytest.raises(PrecisionPolicyViolationError):
        ExternalRivalMetadata(
            rival_id="EXT-1",
            name="x",
            paradigm="p",
            citation="c",
            param_count=0,
            precision_policy="bf16",
        )
    bad_rec = MetricEvaluationRecord(
        name="m",
        value=np.float16(0.5),  # type: ignore[arg-type]
        computable=True,
        na_reason=None,
        n_obs=5,
        population="all",
        unit="r",
        direction="higher_is_better",
        formula_ref="B7:1",
    )
    with pytest.raises(PrecisionPolicyViolationError):
        CandidateSeriesInput(
            "c",
            "F1",
            np.zeros(5, dtype=np.float64),
            np.ones(5, dtype=np.float64),
            b7_metrics={"m": bad_rec},
        )
    q_cal = _calibrate_quantiles_from_residuals_fp64(
        0.0,
        np.array([1e160, 2e160, 3e160], dtype=np.float64),
        min_cal_residuals=10,
        default_scale=0.01,
        min_scale=1e-6,
    )
    assert q_cal.shape == (19,) and bool(np.all(np.diff(q_cal) >= 0.0))

    # Duck-typed fake _kronos_guard rejected with TypeError in VictoryGate.evaluate
    cand_s, rivals_s = _make_victory_series(n_sessions=200, seed=515)
    rivals_sk = dict(rivals_s)
    rivals_sk[QUARANTINED_KRONOS_RIVAL_ID] = ExternalRivalSeriesInput(
        rival_id=QUARANTINED_KRONOS_RIVAL_ID,
        net_returns_2x=rivals_s["EXT-1"].net_returns_2x,
        crps_mix_by_session=rivals_s["EXT-1"].crps_mix_by_session,
    )
    g_fake = ExternalSotaVictoryGate(
        cscv_n_blocks=6, cscv_min_block_sessions=8, n_bootstrap=100, mcs_replicates=100, seed=515
    )
    g_fake._kronos_guard = object()  # type: ignore[assignment]
    with pytest.raises(TypeError, match="INVALID_KRONOS_GUARD"):
        g_fake.evaluate(
            cand_s,
            rivals_sk,
            data_mode=DataMode.MODE_B_LIVE_T0,
            timestamps_ns=_build_weekday_timestamps_ns(dt.date(2024, 7, 1), 200),
        )

    # P2-3: Sparse/weekly EXT-1 panel (every 5th NYSE open session) bit-exact OOF == hist_routing
    n_wk = 45
    all_nyse = _build_exchange_open_timestamps_ns("XNYS", "2021-01-04", n_wk * 5)
    wk_ts = all_nyse[::5][:n_wk]
    rng = np.random.default_rng(616)
    n_u = 4
    xw = np.vstack([rng.standard_normal((n_u, 4)) for _ in range(n_wk)]).astype(np.float32)
    yw = np.vstack([0.01 * rng.standard_normal((n_u, 1)) for _ in range(n_wk)]).astype(np.float32)
    sw = np.repeat(np.arange(n_wk, dtype=np.int64), n_u)
    mw = np.full(n_wk * n_u, int(MarketId.US_EQ), dtype=np.int64)
    iw = np.full(n_wk * n_u, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    dw = np.repeat(wk_ts, n_u)
    pw = dw - 60_000_000_000
    mtw = dw + 2 * NS_PER_DAY
    t_cfg_wk = PurgedGBDTTeacherConfig(
        backend="auto",
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        val_block_sessions=5,
        min_train_sessions=12,
        n_estimators=8,
        max_depth=3,
        leaf_embedding_dim=8,
        data_mode=DataMode.MODE_A_PRE2024,
        require_cert_clocks=True,
        min_active_samples=8,
        seed=42,
    )
    ad1 = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=1, teacher_config=t_cfg_wk, min_cal_residuals=4)
    )
    oof1 = ad1.fit_predict_oof(
        xw,
        yw,
        session_ids=sw,
        market_ids=mw,
        instrument_types=iw,
        decision_ts_ns=dw,
        public_avail_ts_ns=pw,
        matured_at_ts_ns=mtw,
    )
    yw_shock = yw.copy()
    yw_shock[sw == 35] += 500.0  # gap to q_s=42 is 7 == total_gap -> MUST be excluded by BOTH!
    ad2 = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(num_horizons=1, teacher_config=t_cfg_wk, min_cal_residuals=4)
    )
    oof2 = ad2.fit_predict_oof(
        xw,
        yw_shock,
        session_ids=sw,
        market_ids=mw,
        instrument_types=iw,
        decision_ts_ns=dw,
        public_avail_ts_ns=pw,
        matured_at_ts_ns=mtw,
    )
    qm = sw == 42
    assert bool(oof1.oof_valid_mask[qm].all())
    assert np.array_equal(oof1.quantiles_19_fp32[qm], oof2.quantiles_19_fp32[qm])
    hp1 = ad1.predict(
        xw[qm],
        market_ids=mw[qm],
        instrument_types=iw[qm],
        decision_ts_ns=dw[qm],
        public_avail_ts_ns=pw[qm],
        allow_historical_fold_routing=True,
    )
    hp2 = ad2.predict(
        xw[qm],
        market_ids=mw[qm],
        instrument_types=iw[qm],
        decision_ts_ns=dw[qm],
        public_avail_ts_ns=pw[qm],
        allow_historical_fold_routing=True,
    )
    assert np.array_equal(hp1.quantiles_19_fp32, hp2.quantiles_19_fp32)
    assert np.array_equal(oof1.quantiles_19_fp32[qm], hp1.quantiles_19_fp32)


def test_pass4_p1_1_and_p2_1_to_p2_3_final_micro_closures() -> None:
    """Covers Pass-3 P1-1 (EXT-1 predict pub==0 ns), P2-1 (MCS max), P2-2 (tz/ASCII), P2-3."""
    enforce_strict_ieee_fp32()

    # P1-1: PurgedGBDTExternalAdapter.predict allows legitimate 0 ns (1970-01-01T00:00:00Z)
    # public_avail_ts_ns in BOTH live and historical-fold routing modes!
    us_ts = _build_exchange_open_timestamps_ns("XNYS", "2022-02-01", 56)
    rng = np.random.default_rng(704)
    n_fit = 42
    n_u = 4
    x_fit = rng.standard_normal((n_fit * n_u, 4)).astype(np.float32)
    y_fit = (0.01 * rng.standard_normal((n_fit * n_u, 1))).astype(np.float32)
    s_fit = np.repeat(np.arange(n_fit, dtype=np.int64), n_u)
    m_fit = np.full(n_fit * n_u, int(MarketId.US_EQ), dtype=np.int64)
    i_fit = np.full(n_fit * n_u, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    d_fit = np.repeat(us_ts[:n_fit], n_u)
    p_fit = d_fit - 60_000_000_000
    mt_fit = d_fit + NS_PER_DAY
    ad = PurgedGBDTExternalAdapter(
        PurgedGBDTExternalConfig(
            num_horizons=1,
            teacher_config=PurgedGBDTTeacherConfig(
                backend="auto",
                max_horizon_sessions=1,
                purge_gap_sessions=2,
                embargo_sessions=5,
                val_block_sessions=5,
                min_train_sessions=12,
                n_estimators=8,
                max_depth=3,
                leaf_embedding_dim=8,
                data_mode=DataMode.MODE_A_PRE2024,
                require_cert_clocks=True,
                min_active_samples=8,
                seed=42,
            ),
            min_cal_residuals=4,
        )
    )
    ad.fit_predict_oof(
        x_fit,
        y_fit,
        session_ids=s_fit,
        market_ids=m_fit,
        instrument_types=i_fit,
        decision_ts_ns=d_fit,
        public_avail_ts_ns=p_fit,
        matured_at_ts_ns=mt_fit,
    )
    # Query after 1970-01-01T00:00:00Z with public_avail_ts_ns == 0 ns (both live & hist=True)
    d_live = np.full(n_u, us_ts[50], dtype=np.int64)
    assert int(d_live[0]) > 0
    pub_zero = np.zeros(n_u, dtype=np.int64)
    out_live = ad.predict(
        x_fit[:n_u],
        market_ids=m_fit[:n_u],
        instrument_types=i_fit[:n_u],
        decision_ts_ns=d_live,
        public_avail_ts_ns=pub_zero,
    )
    assert bool(np.all(np.isfinite(out_live.quantiles_19_fp32)))
    post_epoch_idx = int(np.nonzero(us_ts[:n_fit] > 0)[0][-1])
    hm = s_fit == post_epoch_idx
    out_hist = ad.predict(
        x_fit[hm],
        market_ids=m_fit[hm],
        instrument_types=i_fit[hm],
        decision_ts_ns=d_fit[hm],
        public_avail_ts_ns=pub_zero,
        allow_historical_fold_routing=True,
    )
    assert bool(np.all(np.isfinite(out_hist.quantiles_19_fp32)))

    # P2-1: MCS(method="max") on opposing canceling columns ([0,+osc,-osc] & 1e121..1e308) 0 warns
    n = 120
    osc = np.sin(np.linspace(0.0, 20.0 * math.pi, n))
    g_col = 0.01 + 0.002 * rng.standard_normal(n)
    m_unit = np.column_stack([np.zeros(n, dtype=np.float64), osc, -osc])
    inc_u, pv_u = _run_scale_safe_mcs_fp64(
        m_unit, alpha=0.05, method="max", block_length=5, replicates=120, seed=11
    )
    assert len(inc_u) >= 1 and all(
        math.isfinite(pv_u[k]) and 0.0 <= pv_u[k] <= 1.0 for k in range(3)
    )
    for hi, lo in ((1e121, 1e-40), (1e160, 1e-160), (1e200, 1e-200), (1e308, 1e-308)):
        m_opp = np.column_stack([g_col * lo, osc * hi, -osc * hi])
        inc_m, pv_m = _run_scale_safe_mcs_fp64(
            m_opp, alpha=0.05, method="max", block_length=5, replicates=120, seed=13
        )
        assert len(inc_m) >= 1
        assert all(math.isfinite(pv_m[k]) and 0.0 <= pv_m[k] <= 1.0 for k in range(3))

    # P2-2: Naive-like tzinfo (utcoffset() -> None), Unicode digits, and trailing newline rejected
    class _NaiveLikeTZ(dt.tzinfo):
        """tzinfo returning None from utcoffset(), per Python naive datetime semantics."""

        def utcoffset(self, dt_obj: dt.datetime | None) -> dt.timedelta | None:
            return None

        def dst(self, dt_obj: dt.datetime | None) -> dt.timedelta | None:
            return None

        def tzname(self, dt_obj: dt.datetime | None) -> str | None:
            return None

    guard = KronosQuarantineGuard()
    with pytest.raises(ValueError, match="timezone-aware"):
        guard.check_date(dt.datetime(2024, 6, 30, 21, 0, tzinfo=_NaiveLikeTZ()))
    for bad_s in (
        "２０２４-07-01",
        "２０２４-07-01T00:00:00Z",
        "٢٠٢٤-٠٧-٠١T٠٠:٠٠:٠٠Z",
        "2024-07-01T00:00:00.０００Z",
        "2024-07-01T00:00:00+００:００",
        "2024-07-01\n",
        "2024-07-01T00:00:00Z\n",
        " 2024-07-01 ",
    ):
        with pytest.raises(ValueError):
            guard.check_date(bad_s)

    # P2-3: _calibrate_quantiles_from_residuals_fp64 quantile branch on ±1e308 (0 warns) & EvilStr
    res_ext = np.array([-1e308] * 10 + [1e308] * 10, dtype=np.float64)
    q_ext = _calibrate_quantiles_from_residuals_fp64(
        0.0, res_ext, min_cal_residuals=8, default_scale=0.01, min_scale=1e-6
    )
    assert q_ext.shape == (19,) and bool(np.all(np.isfinite(q_ext)))
    assert bool(np.all(q_ext[1:] >= q_ext[:-1]))

    class _EvilFamStr(str):
        """String subclass blocked inside ExternalRivalMetadata.canonical_families."""

    with pytest.raises(ValueError, match="immutable tuple"):
        ExternalRivalMetadata(
            rival_id="EXT-1",
            name="x",
            paradigm="p",
            citation="c",
            param_count=0,
            canonical_families=(_EvilFamStr("F1"), "F2", "F3", "F4", "F5"),
        )

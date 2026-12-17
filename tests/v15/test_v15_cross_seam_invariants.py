"""Comprehensive cross-seam property & live-data regression suite for V15 Tier A/B/C3.

Covers:
  - Item 1 (`P0-XSEAM-B1-SCALER`): `PurgedScalerV15` UTC `0 ns`, `INT64_MIN`/`PADDING_TS_NS`,
    strict-bool `allow_pre_1926` (`1850-01-01Z`), unsigned/bool/float rejection.
  - Item 2 (`P0-XSEAM-B1-SCALER`): B1 forwarding of `allow_pre_1926` across
    `FM8PartitionedScalerBank.fit`, `Unified2DatasetTape.fit_scalers`, and
    `PurgedGBDTResidualTeacher.fit_predict_oof` (inner calibrator + outer model) under
    `require_cert_clocks=True` (including live `shiller_ie_data_pit4m` & `INDPRO` Parquets).
  - Item 3 (`CARBON-XSEAM-P0-5`): `types.py` (`assert_utc_ns_int64`, `DataVintage`,
    `TypedScalarField`) and `zero_noise_purifier.py` (`_enforce_mode_a_timestamps_np`,
    `FeaturePurityGate.evaluate`) strict-bool `allow_pre_1926`, valid `0 ns`, sentinel and
    unsigned/bool/float rejection.
  - Item 4 (`CARBON-XSEAM-P1-1`, `P0-4`, `P2-3`): `dataset_era_adapter.py` full `#1934`
    pure IEEE FP32 enforcement (all 9 PyTorch 2.14 `fp32_precision` knobs, legacy flags,
    default dtype, `bf16`/`fp16`/`fp8`/`fp4`/`complex*`, params & buffers, autograd
    `.backward()` hook guard, clean-boot `-W error` import), 9 legal vs 12 illegal Chimera
    FM-8 partitions in `compute_fm8_partition_ids`, and vectorized NumPy
    `columns_have_invariant_identity` oracle parity.
  - Item 5 (`CARBON-XSEAM-P2-2`): `market_physics_jepa._preflight_panel_request` unsigned
    & bool wraparound rejection on `asset_fm8_partition_ids` and `_asset_col_indices`.
  - Item 6 (`CX-CIDS-1`): `candle_image_denoised_signals._fp64_safe_rmsnorm` exact
    140-digit `Decimal` cancellation-free VJP (`D=1`, near-one-hot `D>=2`, equal-dominant,
    zero, `±1e300`, `±1e-300`, non-contiguous, independent `requires_grad`, `once_differentiable`).
  - Item 7: `scripts/train_and_certify_5families_fp32.py` `_STEP_MUTABLE_BUFFER_TOKENS`
    (`balance_bias`, `router_balance_bias`) & `_select_agc_params` B6 hook integration.
  - Item 8: `autotuner_sota.build_sota_optimizer` `#1934` fail-closed `muon_hybrid` BF16
    rejection and pure IEEE FP32 roundtrip.
  - Addendum #10 (`#2468`): `blackwell_fp32_profile` PyTorch 2.14 mixed-API safety on all
    9 `fp32_precision` knobs without crashing or Intel-XPU `mkldnn` warnings under `-W error`.
  - Cross-seam regression checks for `CARBON-XSEAM-P0-1..5`, `P1-1..3`, `P2-2`, and
    read-only `P1-4` credit-spread history verification.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import math
import os
import subprocess
import sys
import warnings
from collections import UserList, deque
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.models.mmarrs.autotuner_sota import ScheduleFreeAdamW, build_sota_optimizer
from mars_titan.ops.blackwell_fp32_profile import (
    WideModelActivationAndVRAMController,
    _iter_torch_fp32_precision_nodes,
    _read_fp32_precision_knobs,
    _restore_torch_precision_flags,
    _snapshot_torch_precision_flags,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    build_blackwell_profile,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    DataVintage,
    EraTag,
    ExecutionClock,
    HorizonId,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    ReturnKind,
    ScalarUnit,
    SealViolationError,
    SemanticMismatchError,
    TimestampPrecision,
    ToolProvenance,
    TypedScalarField,
    assert_utc_ns_int64,
)
from mars_titan.v15.data_pipeline.zero_noise_purifier import (
    FeaturePurityGateConfig,
    FeaturePurityGateV15,
    ZeroNoisePurifierPipelineV15,
    _enforce_mode_a_timestamps_np,
    _validate_int64_array_strict,
    causal_hampel_mad_filter_fp64,
)
from mars_titan.v15.families.dataset_era_adapter import (
    LEGAL_FM8_PARTITION_IDS,
    DatasetEra,
    DatasetEraAdapter,
    DatasetEraAdapterConfig,
    _assert_no_autocast_active,
    _StrictFP32BackwardGuardFn,
    columns_have_invariant_identity,
    compute_fm8_partition_ids,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.rl_worlds.exact_math_py import AssetStateV3Py
from mars_titan.v15.stats.certification_v15 import lo_2002_sharpe
from mars_titan.v15.stats.purged_scaler_v15 import (
    EARLIEST_PRE_1926_TS_NS as SCALER_EARLIEST_PRE_1926_TS_NS,
)
from mars_titan.v15.stats.purged_scaler_v15 import (
    INT64_MIN_SENTINEL,
    MAX_VALID_TS_NS,
    MIN_VALID_TS_NS,
    PurgedScalerV15,
    _is_valid_ts_scalar,
    _valid_ts_mask,
)
from mars_titan.v15.stats.purged_scaler_v15 import (
    PADDING_TS_NS as SCALER_PADDING_TS_NS,
)
from mars_titan.v15.tier_b import candle_image_denoised_signals as cids
from mars_titan.v15.tier_b.external_sota_rivals_suite import (
    CANONICAL_EXTERNAL_RIVAL_IDS,
    CandidateSeriesInput,
    ExternalRivalSeriesInput,
    ExternalSotaVictoryGate,
    ExternalSotaVictoryGateConfig,
    KronosQuarantineGuard,
    PretrainContaminationError,
)
from mars_titan.v15.tier_b.factors_technical_indices_analytics import (
    FactorConditionedProjectionBridge,
    FactorProjectionBridgeConfig,
)
from mars_titan.v15.tier_b.frontier_rl_selfplay_prm import (
    FrontierRolloutTape,
    VerifiableFinancialPRM,
)
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    PurgedGBDTResidualTeacher,
    PurgedGBDTTeacherConfig,
    hash_leaf_indices_to_embedding,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    V15IntraFamilyCoupling,
    apply_v15_optional_factor_bridge,
)
from mars_titan.v15.tier_b.market_physics_jepa import _preflight_panel_request
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import PostTrainSFTEngine
from mars_titan.v15.tier_b.sota_decision_models import (
    _CANONICAL_FM8_PARTITION_SLOTS,
    V15SotaDecisionStack,
    _resolve_asset_partition_groups,
    _resolve_partition_gross_budgets,
    fm8_partition_code,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    FM8PartitionedScalerBank,
    Unified2DatasetTape,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_CLEAN_ROOT = Path("/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024")
LIVE_HD_ROOT = Path("/home/gpic/.local/state/mars-titan/v15_high_density_sources/modeA_pre2024")
DAY_NS: int = 86_400_000_000_000
CANONICAL_9_FM8: frozenset[int] = frozenset({17, 18, 22, 23, 35, 38, 39, 52, 53})
EXPECTED_1850_NS: int = -3_786_825_600_000_000_000
ZERO_SHA256: str = "0" * 64
NON_BOOL_FLAGS: tuple[Any, ...] = (1, 0, np.bool_(True), np.bool_(False), "true", "false", None)


def _reference_columns_have_invariant_identity(
    u: np.ndarray,
    m: np.ndarray,
    i: np.ndarray,
    e: np.ndarray | None,
    vm: np.ndarray,
) -> bool:
    """Exact scalar reference oracle for `columns_have_invariant_identity`."""
    b, t, n = u.shape
    if t <= 1 or b == 0 or n == 0:
        return True
    for b_i in range(b):
        seen: list[tuple[Any, ...]] = []
        for n_i in range(n):
            col_idx = [t_i for t_i in range(t) if bool(vm[b_i, t_i, n_i])]
            if not col_idx:
                continue
            r0 = col_idx[0]
            ref_u = u[b_i, r0, n_i]
            ref_m = m[b_i, r0, n_i]
            ref_i = i[b_i, r0, n_i]
            ref_e = e[b_i, r0, n_i] if e is not None else 1
            for t_i in col_idx:
                if not bool(u[b_i, t_i, n_i] == ref_u):
                    return False
                if not bool(m[b_i, t_i, n_i] == ref_m):
                    return False
                if not bool(i[b_i, t_i, n_i] == ref_i):
                    return False
                if e is not None and not bool(e[b_i, t_i, n_i] == ref_e):
                    return False
            key = (ref_u, ref_m, ref_i, ref_e)
            for prev in seen:
                if (
                    bool(prev[0] == key[0])
                    and bool(prev[1] == key[1])
                    and bool(prev[2] == key[2])
                    and bool(prev[3] == key[3])
                ):
                    return False
            seen.append(key)
    return True


def _decimal_rmsnorm_vjp(
    x_vals: list[float],
    w_vals: list[float],
    g_vals: list[float],
    eps_val: float,
) -> tuple[list[float], list[float], list[float]]:
    """140-digit exact Decimal oracle for RMSNorm forward and backward VJPs."""
    with localcontext() as ctx:
        ctx.prec = 140
        d = Decimal(len(x_vals))
        xs = [Decimal.from_float(float(v)) for v in x_vals]
        ws = [Decimal.from_float(float(v)) for v in w_vals]
        gs = [Decimal.from_float(float(v)) for v in g_vals]
        eps = Decimal.from_float(float(eps_val))
        msq = sum((v * v for v in xs), Decimal(0)) / d
        rad = msq + eps
        if rad == 0:
            zeros = [0.0] * len(x_vals)
            return zeros, zeros, zeros
        r = rad.sqrt()
        ys = [w * x / r for x, w in zip(xs, ws, strict=True)]
        us = [g * w for g, w in zip(gs, ws, strict=True)]
        if len(x_vals) == 1:
            gxs = [us[0] * eps / (r * r * r)] if eps > 0 else [Decimal(0)]
        else:
            dot_ux = sum((u * x for u, x in zip(us, xs, strict=True)), Decimal(0))
            r3 = d * r * r * r
            gxs = [u / r - (dot_ux / r3) * x for u, x in zip(us, xs, strict=True)]
        gws = [g * x / r for g, x in zip(gs, xs, strict=True)]
        return [float(v) for v in ys], [float(v) for v in gxs], [float(v) for v in gws]


def _make_nyse_open_timestamps_around_1970(n_sess: int) -> np.ndarray:
    """Return `n_sess` strictly increasing UTC timestamps on real Mon-Fri open NYSE dates."""
    import datetime as dt

    # 1969-11-03 .. 1970-03+, skipping weekends and NYSE holidays (incl. 1970-01-01)
    holidays = {
        dt.date(1969, 11, 27),
        dt.date(1969, 12, 25),
        dt.date(1970, 1, 1),
        dt.date(1970, 2, 23),
        dt.date(1970, 3, 27),
    }
    cur = dt.date(1969, 11, 3)
    out: list[int] = []
    while len(out) < n_sess:
        if cur.weekday() < 5 and cur not in holidays:
            # 16:00:00Z = 11:00 EST (strictly inside historical 1969-1970 10:00-15:30 NYSE hours)
            stamp = dt.datetime(cur.year, cur.month, cur.day, 16, 0, 0, tzinfo=dt.UTC)
            out.append(int(stamp.timestamp()) * 1_000_000_000)
        cur += dt.timedelta(days=1)
    return np.asarray(out, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. Item 1 — PurgedScalerV15 (`P0-XSEAM-B1-SCALER`)
# ---------------------------------------------------------------------------


def test_purged_scaler_constants_match_canonical_contracts() -> None:
    assert SCALER_PADDING_TS_NS == INT64_MIN + 1 == PADDING_TS_NS, "PADDING_TS_NS mismatch"
    assert SCALER_EARLIEST_PRE_1926_TS_NS == EXPECTED_1850_NS == EARLIEST_PRE_1926_TS_NS, (
        "EARLIEST_PRE_1926_TS_NS must equal 1850-01-01T00:00:00Z"
    )
    assert _is_valid_ts_scalar(0) is True, "0 ns (1970-01-01Z) must be valid UTC"
    assert _is_valid_ts_scalar(INT64_MIN_SENTINEL) is False, "INT64_MIN must be invalid"
    assert _is_valid_ts_scalar(SCALER_PADDING_TS_NS) is False, "PADDING_TS_NS must be invalid"
    assert _is_valid_ts_scalar(INT64_MIN_SENTINEL, allow_pre_1926=True) is False, (
        "INT64_MIN must stay invalid with allow_pre_1926=True"
    )
    assert _is_valid_ts_scalar(SCALER_PADDING_TS_NS, allow_pre_1926=True) is False, (
        "PADDING_TS_NS must stay invalid with allow_pre_1926=True"
    )


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    pre_ts=st.integers(min_value=EXPECTED_1850_NS, max_value=EARLIEST_VALID_TS_NS - 1),
    too_early_delta=st.integers(min_value=1, max_value=10**15),
    zero_role=st.sampled_from(["pub", "mat", "val_start", "train_cutoff"]),
)
def test_prop_purged_scaler_zero_ns_and_pre_1926_certification(
    pre_ts: int,
    too_early_delta: int,
    zero_role: str,
) -> None:
    """Valid UTC 0 ns certifies across all 4 clocks; pre-1926 pub needs allow_pre_1926=True."""
    n_sess = 45
    sess = np.arange(n_sess, dtype=np.int64)
    mkt = np.ones(n_sess, dtype=np.int64)
    x = np.linspace(-2.0, 2.0, n_sess * 2, dtype=np.float64).reshape(n_sess, 2)
    base = np.arange(n_sess, dtype=np.int64) * DAY_NS - 10 * DAY_NS  # base[10] == 0

    if zero_role == "pub":
        pub, mat, vs, tc = base.copy(), base + 1, int(base[40]), int(base[29])
    elif zero_role == "mat":
        pub, mat, vs, tc = base - 1, base.copy(), int(base[40]), int(base[29])
    elif zero_role == "val_start":
        # Shift so val_start_ts == 0 and retained rows are negative pre-1970
        shifted = (sess - 40) * DAY_NS
        pub, mat, vs, tc = shifted - 2, shifted - 1, 0, int(shifted[29])
    else:
        shifted = (sess - 29) * DAY_NS
        pub, mat, vs, tc = shifted - 2, shifted + 1, int(shifted[40]), 0

    sc = PurgedScalerV15(
        market_id=1,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        require_cert_clocks=True,
        min_active_samples=8,
    )
    sc.fit(
        x,
        sess,
        val_start_session=40,
        market_ids=mkt,
        matured_at_ts_ns=mat,
        val_start_ts_ns=vs,
        public_available_ts_ns=pub,
        train_cutoff_ts_ns=tc,
    )
    assert sc.eligible_for_v15_cert is True, f"zero_role={zero_role} must certify"
    assert sc.cert_receipt_ is not None and sc.cert_receipt_.ineligible_reasons == (), (
        f"unexpected ineligible_reasons={sc.cert_receipt_}"
    )

    # Pre-1926 pub fails when allow_pre_1926=False and certifies when allow_pre_1926=True
    pub_pre = base.copy() - 10
    pub_pre[0] = pre_ts
    with pytest.raises(ValueError, match="INVALID_OR_SENTINEL_PUBLICATION_TIMESTAMP"):
        PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
            min_active_samples=8,
        ).fit(
            x,
            sess,
            val_start_session=40,
            market_ids=mkt,
            matured_at_ts_ns=base + 10,
            val_start_ts_ns=int(base[40]),
            public_available_ts_ns=pub_pre,
            train_cutoff_ts_ns=int(base[29]),
            allow_pre_1926=False,
        )

    sc_pre = PurgedScalerV15(
        market_id=1,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        require_cert_clocks=True,
        min_active_samples=8,
    ).fit(
        x,
        sess,
        val_start_session=40,
        market_ids=mkt,
        matured_at_ts_ns=base + 10,
        val_start_ts_ns=int(base[40]),
        public_available_ts_ns=pub_pre,
        train_cutoff_ts_ns=int(base[29]),
        allow_pre_1926=True,
    )
    assert sc_pre.eligible_for_v15_cert is True, (
        "pre-1926 pub must certify with allow_pre_1926=True"
    )

    # Pre-1850 pub fails even with allow_pre_1926=True
    pub_too_early = base.copy() - 10
    pub_too_early[0] = EXPECTED_1850_NS - too_early_delta
    with pytest.raises(ValueError, match="INVALID_OR_SENTINEL_PUBLICATION_TIMESTAMP"):
        PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
            min_active_samples=8,
        ).fit(
            x,
            sess,
            val_start_session=40,
            market_ids=mkt,
            matured_at_ts_ns=base + 10,
            val_start_ts_ns=int(base[40]),
            public_available_ts_ns=pub_too_early,
            train_cutoff_ts_ns=int(base[29]),
            allow_pre_1926=True,
        )

    # Pre-1926 maturity MUST still fail even when allow_pre_1926=True
    mat_pre = base.copy() + 10
    mat_pre[0] = pre_ts
    with pytest.raises(ValueError, match="INVALID_OR_SENTINEL_MATURITY_TIMESTAMP"):
        PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
            min_active_samples=8,
        ).fit(
            x,
            sess,
            val_start_session=40,
            market_ids=mkt,
            matured_at_ts_ns=mat_pre,
            val_start_ts_ns=int(base[40]),
            public_available_ts_ns=pub_pre,
            train_cutoff_ts_ns=int(base[29]),
            allow_pre_1926=True,
        )


def test_purged_scaler_rejects_unsigned_bool_float_and_non_bool_flag() -> None:
    x = np.ones((30, 2), dtype=np.float64)
    sess = np.arange(30, dtype=np.int64)
    ts = np.arange(30, dtype=np.int64) * DAY_NS
    sc = PurgedScalerV15(
        market_id=1,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        require_cert_clocks=True,
        min_active_samples=4,
    )
    for bad_flag in NON_BOOL_FLAGS:
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            sc.fit(x, sess, val_start_session=25, allow_pre_1926=bad_flag)
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            _is_valid_ts_scalar(0, allow_pre_1926=bad_flag)
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            _valid_ts_mask(ts, allow_pre_1926=bad_flag)

    # Scalar unsigned / bool / float rejection
    for u_val in (np.uint8(1), np.uint16(1), np.uint32(1), np.uint64(1)):
        with pytest.raises(TypeError, match="rejecting unsigned"):
            _is_valid_ts_scalar(u_val)  # type: ignore[arg-type]
    with pytest.raises(OverflowError, match="exceeds signed int64 bounds"):
        _is_valid_ts_scalar(np.uint64(1 << 63))  # type: ignore[arg-type]
    for bad_sc in (True, False, np.bool_(True), 1.5, 0.0):
        with pytest.raises(TypeError, match="cannot be|must be an integer"):
            _is_valid_ts_scalar(bad_sc)  # type: ignore[arg-type]

    # Array unsigned / bool / mixed-bool list / float rejection
    for u_dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        with pytest.raises(TypeError, match="rejecting unsigned"):
            _valid_ts_mask(np.zeros(4, dtype=u_dt))
    with pytest.raises(OverflowError, match="exceeds|unsigned values > INT64_MAX"):
        _valid_ts_mask(np.array([np.uint64((1 << 64) - 1)], dtype=np.uint64))
    with pytest.raises(TypeError, match="boolean/timedelta/datetime"):
        _valid_ts_mask(np.array([True, False], dtype=np.bool_))
    with pytest.raises(TypeError, match="cannot be bool"):
        _valid_ts_mask([True, 1])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must have signed integer dtype"):
        _valid_ts_mask(np.array([0.0, 1.5], dtype=np.float64))
    assert bool(
        np.array_equal(
            _valid_ts_mask(
                np.array(
                    [INT64_MIN_SENTINEL, SCALER_PADDING_TS_NS, 0, MIN_VALID_TS_NS, MAX_VALID_TS_NS],
                    dtype=np.int64,
                )
            ),
            np.array([False, False, True, True, False]),
        )
    ), "mask mismatch on sentinels vs valid 0 ns"


# ---------------------------------------------------------------------------
# 2. Item 2 — B1 `allow_pre_1926` Forwarding under `require_cert_clocks=True`
# ---------------------------------------------------------------------------


def test_b1_scaler_bank_tape_and_gbdt_certify_zero_ns_and_live_pre1926_parquets() -> None:
    """Exercise all 3 B1 PurgedScalerV15.fit sites with require_cert_clocks=True on live data."""
    pq = pytest.importorskip("pyarrow.parquet")
    shiller_path = LIVE_CLEAN_ROOT / "macro_shiller" / "shiller_ie_data_pit4m.parquet"
    indpro_path = LIVE_CLEAN_ROOT / "macro_fred" / "INDPRO.parquet"
    if not shiller_path.is_file() or not indpro_path.is_file():
        pytest.skip("live Mode A shiller/INDPRO parquets not mounted on disk")

    sh_tbl = pq.read_table(shiller_path)
    ind_tbl = pq.read_table(indpro_path)
    sh_1871_avail = int(sh_tbl["avail_ts_ns"][0].as_py())
    sh_1871_mkt = int(sh_tbl["avail_market_ts_ns"][0].as_py())
    ind_1919_avail = int(ind_tbl["avail_ts_ns"][0].as_py())
    sh_zero_rows = np.where(sh_tbl["avail_market_ts_ns"].to_numpy() == 0)[0]
    assert sh_zero_rows.size >= 1, "expected legitimate 0 ns (1970-01-01Z) in shiller parquet"
    assert EXPECTED_1850_NS <= sh_1871_avail < EARLIEST_VALID_TS_NS, (
        f"unexpected shiller 1871 avail_ts_ns={sh_1871_avail}"
    )
    assert EXPECTED_1850_NS <= ind_1919_avail < EARLIEST_VALID_TS_NS, (
        f"unexpected INDPRO 1919 avail_ts_ns={ind_1919_avail}"
    )

    n_sess = 65
    dec = _make_nyse_open_timestamps_around_1970(n_sess)
    # Locate the first open NYSE session >= 1970-01-02 (so pub=0 ns is strictly causal <= dec)
    idx_1970 = int(np.searchsorted(dec, 0))
    assert 10 <= idx_1970 <= 45, f"expected 1970-01-02 inside training window, got idx={idx_1970}"
    sess = np.arange(n_sess, dtype=np.int64)
    mkt = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    inst = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uid = np.full(n_sess, 1001, dtype=np.int64)
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 1.0, size=(n_sess, 3))
    y = 0.25 * x[:, 0] - 0.15 * x[:, 1] + rng.normal(0.0, 0.05, size=n_sess)
    pub = dec - 3_600_000_000_000
    pub[0] = sh_1871_mkt
    pub[1] = ind_1919_avail
    pub[idx_1970] = 0  # Real 1970-01-01T00:00:00Z Shiller avail_market_ts_ns on 1970-01-02 open!
    mat = dec + 3_600_000_000_000

    # Site 1: FM8PartitionedScalerBank.fit (require_cert_clocks=True)
    bank = FM8PartitionedScalerBank(
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        require_cert_clocks=True,
        min_active_samples=8,
    ).fit(
        x,
        sess,
        mkt,
        inst,
        val_start_session=58,
        decision_ts_ns=dec,
        public_avail_ts_ns=pub,
        matured_at_ts_ns=mat,
        allow_pre_1926=True,
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    sc_fitted = bank.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sc_fitted.eligible_for_v15_cert is True, "FM8PartitionedScalerBank scaler must certify"
    assert (
        sc_fitted.cert_receipt_ is not None and sc_fitted.cert_receipt_.ineligible_reasons == ()
    ), f"unexpected bank ineligible_reasons={sc_fitted.cert_receipt_}"

    # Site 1b: Unified2DatasetTape.fit_scalers (require_cert_clocks=True)
    tape = Unified2DatasetTape(
        "dataset_1926_unified",
        data_mode=DataMode.MODE_A_PRE2024,
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        require_cert_clocks=True,
        min_active_samples=8,
    )
    tape.fit_scalers(
        features=x,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        session_id=sess,
        val_start_session=58,
        decision_ts_ns=dec,
        public_avail_ts_ns=pub,
        matured_at_ts_ns=mat,
        feature_stream_map="daily_only",
        allow_pre_1926=True,
    )
    tape_sc = tape.scaler_bank.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert tape_sc.eligible_for_v15_cert is True, "Unified2DatasetTape scaler must certify"

    # Sites 2 & 3: PurgedGBDTResidualTeacher._fit_causal_calibrator (L673) AND
    # _fit_single_partition_model (L818) with DEFAULT require_cert_clocks=True + calibrate_oof=True!
    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        max_horizon_sessions=1,
        purge_gap_sessions=2,
        embargo_sessions=5,
        min_train_sessions=36,
        val_block_sessions=10,
        min_active_samples=8,
        require_cert_clocks=True,
        calibrate_oof=True,
    )
    teacher = PurgedGBDTResidualTeacher(cfg)
    oof_res = teacher.fit_predict_oof(
        x,
        y,
        session_ids=sess,
        market_ids=mkt,
        instrument_types=inst,
        decision_ts_ns=dec,
        public_avail_ts_ns=pub,
        matured_at_ts_ns=mat,
        fit_final_live_models=True,
        allow_pre_1926=True,
    )
    assert bool(np.any(np.isfinite(oof_res.oof_predictions))), "expected finite OOF predictions"
    assert len(teacher._final_models) >= 1, "expected fitted final live model"
    final_m = teacher._final_models[key]
    assert final_m.scaler.eligible_for_v15_cert is True, "outer GBDT scaler must certify"
    assert final_m.inner_cal_scaler is not None, (
        "expected inner calibrator scaler to be fitted (exercises L673)"
    )
    assert final_m.inner_cal_scaler.eligible_for_v15_cert is True, (
        "inner calibrator scaler must certify"
    )

    # Without allow_pre_1926=True, pre-1926 shiller timestamp MUST still fail closed!
    with pytest.raises(
        ValueError,
        match="public_avail_ts_ns contains invalid value .* < min allowed -1388534400000000000",
    ):
        PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
            x,
            y,
            session_ids=sess,
            market_ids=mkt,
            instrument_types=inst,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
            matured_at_ts_ns=mat,
            allow_pre_1926=False,
        )


# ---------------------------------------------------------------------------
# 3. Item 3 — `types.py` (`CARBON-XSEAM-P0-5`) & `zero_noise_purifier.py`
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    pre_ts=st.integers(min_value=EXPECTED_1850_NS, max_value=EARLIEST_VALID_TS_NS - 10),
    dec_ts=st.sampled_from([EARLIEST_VALID_TS_NS, -1, 0, 1, SEAL_CUTOFF_TS_NS - 10_000]),
)
def test_prop_types_vintage_and_typed_scalar_pre1926_and_zero_ns(
    pre_ts: int,
    dec_ts: int,
) -> None:
    """DataVintage & TypedScalarField honor allow_pre_1926, valid 0 ns, and decision >= 1926."""
    assert assert_utc_ns_int64(0, data_mode=DataMode.MODE_A_PRE2024) == 0, "0 ns must pass"
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError, match="forbidden INT64_MIN/PADDING_TS_NS"):
            assert_utc_ns_int64(bad_sent, allow_pre_1926=True)
        with pytest.raises(ValueError, match="forbidden INT64_MIN/PADDING_TS_NS"):
            assert_utc_ns_int64(bad_sent, allow_pre_1926=False)

    assert (
        assert_utc_ns_int64(pre_ts, data_mode=DataMode.MODE_A_PRE2024, allow_pre_1926=True)
        == pre_ts
    ), "pre-1926 >= 1850 must pass when allow_pre_1926=True"
    with pytest.raises(ValueError, match="precedes EARLIEST_VALID_TS_NS"):
        assert_utc_ns_int64(pre_ts, data_mode=DataMode.MODE_A_PRE2024, allow_pre_1926=False)
    with pytest.raises(ValueError, match="precedes EARLIEST_PRE_1926_TS_NS"):
        assert_utc_ns_int64(EXPECTED_1850_NS - 1, allow_pre_1926=True)

    dv = DataVintage(
        period_end_ts_ns=pre_ts,
        public_available_ts_ns=pre_ts + 5,
        historical_arrival_ts_ns=pre_ts + 9,
        retrieved_at_ts_ns=SEAL_CUTOFF_TS_NS + DAY_NS,
        decision_cutoff_ts_ns=dec_ts,
        ts_precision=TimestampPrecision.SECOND,
        data_mode=DataMode.MODE_A_PRE2024,
        revision_seq=0,
        edition_sha256=ZERO_SHA256,
        source_ledger_sha256=ZERO_SHA256,
        effective_ts_ns=pre_ts + 5,
        allow_pre_1926=True,
    )
    assert dv.period_end_ts_ns == pre_ts, "DataVintage period_end mismatch"

    # decision_cutoff_ts_ns MUST stay >= 1926-01-01Z even with allow_pre_1926=True
    with pytest.raises(ValueError, match="decision_cutoff_ts_ns.*precedes EARLIEST_VALID_TS_NS"):
        DataVintage(
            period_end_ts_ns=pre_ts,
            public_available_ts_ns=pre_ts + 1,
            historical_arrival_ts_ns=None,
            retrieved_at_ts_ns=0,
            decision_cutoff_ts_ns=pre_ts + 2,
            ts_precision=TimestampPrecision.SECOND,
            data_mode=DataMode.MODE_A_PRE2024,
            revision_seq=0,
            edition_sha256=ZERO_SHA256,
            source_ledger_sha256=ZERO_SHA256,
            allow_pre_1926=True,
        )

    prov = ToolProvenance("carbon_T11_woodbury_eigen_v1", "1.0.0", "0123456789abcdef")
    tsf = TypedScalarField(
        asset_uid=7,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_O2O,
        scalar_unit=ScalarUnit.LOG_RETURN,
        return_kind=ReturnKind.LOG_INCREMENT,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quantile_level_ppm=-1,
        decision_ts_ns=dec_ts,
        vintage_and_arrival_ts_ns=(pre_ts, pre_ts + 5),
        label_window_ns=(dec_ts, dec_ts + 100, dec_ts + 200),
        expires_at_ts_ns=dec_ts + 300,
        tool_provenance=prov,
        presence_and_absence_state=(EraTag.STALE_PIT, LabelAbsentReason.OK),
        value_fp64=0.125,
        data_mode=DataMode.MODE_A_PRE2024,
        allow_pre_1926=True,
    )
    assert len(tsf.attribute_tuple()) == 13, "TypedScalarField must keep 13 canonical attributes"
    # Default allow_pre_1926=False rejects pre-1926 public_available_ts_ns
    with pytest.raises(ValueError, match="public_available_ts_ns.*precedes EARLIEST_VALID_TS_NS"):
        TypedScalarField(
            asset_uid=7,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_O2O,
            scalar_unit=ScalarUnit.LOG_RETURN,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=-1,
            decision_ts_ns=dec_ts,
            vintage_and_arrival_ts_ns=(pre_ts, None),
            label_window_ns=(dec_ts, dec_ts + 100, dec_ts + 200),
            expires_at_ts_ns=dec_ts + 300,
            tool_provenance=prov,
            presence_and_absence_state=(EraTag.STALE_PIT, LabelAbsentReason.OK),
        )
    # decision_ts_ns < 1926 rejected even with allow_pre_1926=True
    with pytest.raises(ValueError, match="decision_ts_ns.*precedes EARLIEST_VALID_TS_NS"):
        TypedScalarField(
            asset_uid=7,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_O2O,
            scalar_unit=ScalarUnit.LOG_RETURN,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=-1,
            decision_ts_ns=pre_ts + 5,
            vintage_and_arrival_ts_ns=(pre_ts, None),
            label_window_ns=(dec_ts, dec_ts + 100, dec_ts + 200),
            expires_at_ts_ns=dec_ts + 300,
            tool_provenance=prov,
            presence_and_absence_state=(EraTag.STALE_PIT, LabelAbsentReason.OK),
            allow_pre_1926=True,
        )


def test_types_strict_bool_and_live_shiller_1871_data_vintage() -> None:
    prov = ToolProvenance("carbon_T11_woodbury_eigen_v1", "1.0.0", "0123456789abcdef")
    for bad_flag in NON_BOOL_FLAGS:
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            assert_utc_ns_int64(0, allow_pre_1926=bad_flag)
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            DataVintage(
                period_end_ts_ns=0,
                public_available_ts_ns=0,
                historical_arrival_ts_ns=0,
                retrieved_at_ts_ns=0,
                decision_cutoff_ts_ns=0,
                ts_precision=TimestampPrecision.SECOND,
                data_mode=DataMode.MODE_A_PRE2024,
                revision_seq=0,
                edition_sha256=ZERO_SHA256,
                source_ledger_sha256=ZERO_SHA256,
                allow_pre_1926=bad_flag,
            )
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            TypedScalarField(
                asset_uid=1,
                market_id=MarketId.US_EQ,
                horizon_id=HorizonId.H_O2O,
                scalar_unit=ScalarUnit.LOG_RETURN,
                return_kind=ReturnKind.LOG_INCREMENT,
                execution_clock=ExecutionClock.NEXT_OPEN,
                quantile_level_ppm=-1,
                decision_ts_ns=0,
                vintage_and_arrival_ts_ns=(0, 0),
                label_window_ns=(0, 10, 20),
                expires_at_ts_ns=30,
                tool_provenance=prov,
                presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
                allow_pre_1926=bad_flag,
            )

    # PIT violation pub=0 > dec=-1 still rejected
    with pytest.raises(SemanticMismatchError, match="PIT violation"):
        TypedScalarField(
            asset_uid=1,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_O2O,
            scalar_unit=ScalarUnit.LOG_RETURN,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=-1,
            decision_ts_ns=-1,
            vintage_and_arrival_ts_ns=(0, None),
            label_window_ns=(-1, 10, 20),
            expires_at_ts_ns=30,
            tool_provenance=prov,
            presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        )

    shiller_path = LIVE_CLEAN_ROOT / "macro_shiller" / "shiller_ie_data_pit4m.parquet"
    if shiller_path.is_file():
        pq = pytest.importorskip("pyarrow.parquet")
        sh = pq.read_table(shiller_path)
        dv0 = DataVintage(
            period_end_ts_ns=int(sh["period_end_ts_ns"][0].as_py()),
            public_available_ts_ns=int(sh["avail_ts_ns"][0].as_py()),
            historical_arrival_ts_ns=int(sh["avail_ts_ns"][0].as_py()),
            retrieved_at_ts_ns=int(sh["retrieved_at_ts_ns"][0].as_py()),
            decision_cutoff_ts_ns=EARLIEST_VALID_TS_NS + DAY_NS,
            ts_precision=TimestampPrecision.SECOND,
            data_mode=DataMode.MODE_A_PRE2024,
            revision_seq=0,
            edition_sha256=ZERO_SHA256,
            source_ledger_sha256=ZERO_SHA256,
            allow_pre_1926=True,
        )
        assert dv0.period_end_ts_ns < EARLIEST_VALID_TS_NS, "expected 1871 period_end"


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    pre_ts=st.integers(min_value=EXPECTED_1850_NS, max_value=EARLIEST_VALID_TS_NS - 1),
    u64_hi=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
)
def test_prop_zero_noise_purifier_timestamps_pre1926_zero_ns_and_casts(
    pre_ts: int,
    u64_hi: int,
) -> None:
    """_enforce_mode_a_timestamps_np allows 0 ns, guards allow_pre_1926, blocks bad casts."""
    ok_zero = _enforce_mode_a_timestamps_np(
        np.array([EARLIEST_VALID_TS_NS, -1, 0, 1, SEAL_CUTOFF_TS_NS - 1], dtype=np.int64),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert int(ok_zero[2]) == 0, "0 ns must be preserved"

    arr_pre = np.array([pre_ts, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="1926-01-01Z"):
        _enforce_mode_a_timestamps_np(arr_pre, data_mode=DataMode.MODE_A_PRE2024)
    got = _enforce_mode_a_timestamps_np(
        arr_pre, data_mode=DataMode.MODE_A_PRE2024, allow_pre_1926=True
    )
    assert int(got[0]) == pre_ts, "pre-1926 timestamp must pass when allow_pre_1926=True"

    with pytest.raises(ValueError, match="1850-01-01Z"):
        _enforce_mode_a_timestamps_np(
            np.array([EXPECTED_1850_NS - 1], dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
            allow_pre_1926=True,
        )
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError, match="INT64_MIN / PADDING_TS_NS"):
            _enforce_mode_a_timestamps_np(
                np.array([bad_sent], dtype=np.int64),
                data_mode=DataMode.MODE_A_PRE2024,
                allow_pre_1926=True,
            )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024 seal violation"):
        _enforce_mode_a_timestamps_np(
            np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
            allow_pre_1926=True,
        )
    with pytest.raises(OverflowError, match="INT64_MAX"):
        _enforce_mode_a_timestamps_np(
            np.array([np.uint64(u64_hi)], dtype=np.uint64),
            data_mode=DataMode.MODE_A_PRE2024,
        )
    for u_dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        with pytest.raises(TypeError, match="rejecting unsigned"):
            _enforce_mode_a_timestamps_np(
                np.array([0, 1], dtype=u_dt), data_mode=DataMode.MODE_A_PRE2024
            )
    with pytest.raises(TypeError, match="boolean/timedelta/datetime"):
        _enforce_mode_a_timestamps_np(
            np.array([True, False], dtype=np.bool_), data_mode=DataMode.MODE_A_PRE2024
        )
    with pytest.raises(TypeError, match="cannot contain bool"):
        _enforce_mode_a_timestamps_np(
            [True, 1],  # type: ignore[arg-type]
            data_mode=DataMode.MODE_A_PRE2024,
        )
    with pytest.raises(TypeError, match="signed integer dtype"):
        _enforce_mode_a_timestamps_np(
            np.array([0.0, 1.5], dtype=np.float64), data_mode=DataMode.MODE_A_PRE2024
        )
    for bad_flag in NON_BOOL_FLAGS:
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            _enforce_mode_a_timestamps_np(
                np.array([0], dtype=np.int64),
                data_mode=DataMode.MODE_A_PRE2024,
                allow_pre_1926=bad_flag,
            )

    # FeaturePurityGateV15.evaluate forwards allow_pre_1926 cleanly
    gate = FeaturePurityGateV15(
        FeaturePurityGateConfig(
            dataset_era="dataset_1926",
            data_mode=DataMode.MODE_A_PRE2024,
            max_horizon_sessions=2,
            purge_gap_sessions=2,
            embargo_sessions=2,
        )
    )
    rng = np.random.default_rng(17)
    t_len = 40
    feats = rng.normal(0.0, 1.0, size=(t_len, 2))
    tgts = rng.normal(0.0, 1.0, size=(t_len,))
    s_ids = np.arange(t_len, dtype=np.int64)
    ts_arr = EARLIEST_VALID_TS_NS + s_ids * DAY_NS
    ts_arr[0] = pre_ts
    with pytest.raises(ValueError, match="1926-01-01Z"):
        gate.evaluate(feats, tgts, s_ids, val_start_session=32, timestamps_ns=ts_arr)
    res = gate.evaluate(
        feats, tgts, s_ids, val_start_session=32, timestamps_ns=ts_arr, allow_pre_1926=True
    )
    assert res.n_retained_train_sessions > 0, "FeaturePurityGate must retain sessions"


# ---------------------------------------------------------------------------
# 4. Item 4 — `dataset_era_adapter.py` (`#1934`, Chimera FM-8, Vectorized Identity)
# ---------------------------------------------------------------------------


def test_dataset_era_adapter_clean_boot_subprocess_no_warnings() -> None:
    """Fresh Python process importing dataset_era_adapter under -W error passes #1934 cleanly."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import torch;"
        "b = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.conv.fp32_precision, "
        "torch.backends.cudnn.rnn.fp32_precision);"
        "from mars_titan.v15.families.dataset_era_adapter import _assert_no_autocast_active;"
        "a = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.conv.fp32_precision, "
        "torch.backends.cudnn.rnn.fp32_precision);"
        "assert a == b, f'import mutated cudnn: {b!r} -> {a!r}';"
        "from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs;"
        "enforce_strict_ieee_fp32_knobs();"
        "_assert_no_autocast_active('fresh_boot')"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clean boot failed: stderr={proc.stderr!r}"


def test_dataset_era_adapter_full_1934_9knobs_dtypes_buffers_and_backward_guard() -> None:
    """Verify all 9 PyTorch 2.14 knobs, legacy flags, default dtype, low-prec/complex, backward."""
    snap = _snapshot_torch_precision_flags()
    orig_default = torch.get_default_dtype()
    try:
        be = torch.backends
        knob_targets: list[tuple[str, Any, str]] = [
            ("backends", be, "tf32"),
            ("cuda.matmul", be.cuda.matmul, "tf32"),
            ("cudnn", be.cudnn, "tf32"),
            ("cudnn.conv", be.cudnn.conv, "tf32"),
            ("cudnn.rnn", be.cudnn.rnn, "tf32"),
            ("mkldnn", be.mkldnn, "tf32"),
            ("mkldnn.matmul", be.mkldnn.matmul, "tf32"),
            ("mkldnn.conv", be.mkldnn.conv, "tf32"),
            ("mkldnn.rnn", be.mkldnn.rnn, "tf32"),
        ]
        for label, node, bad_val in knob_targets:
            _restore_torch_precision_flags(snap)
            try:
                node.fp32_precision = bad_val
            except (AttributeError, RuntimeError):
                continue
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                _assert_no_autocast_active(f"probe_{label}")

        # Legacy matmul precision & allow_tf32 flags
        for mp_bad in ("high", "medium"):
            _restore_torch_precision_flags(snap)
            torch.set_float32_matmul_precision(mp_bad)
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                _assert_no_autocast_active("probe_mp")

        _restore_torch_precision_flags(snap)
        be.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            _assert_no_autocast_active("probe_cuda_tf32")

        _restore_torch_precision_flags(snap)
        be.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            _assert_no_autocast_active("probe_cudnn_tf32")

        # Default dtype guard
        _restore_torch_precision_flags(snap)
        for bad_def in (torch.float16, torch.bfloat16):
            torch.set_default_dtype(bad_def)
            with pytest.raises(RuntimeError, match="default dtype"):
                _assert_no_autocast_active("probe_default_dtype")
            torch.set_default_dtype(orig_default)

        # Autocast guard
        _restore_torch_precision_flags(snap)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="autocast is forbidden"):
                _assert_no_autocast_active("probe_autocast")

        # Forbidden tensor dtypes (bf16, fp16, fp8*, fp4*, complex*) on inputs & named_buffers
        candidate_names = (
            "bfloat16",
            "float16",
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
            "complex32",
            "complex64",
            "complex128",
        )
        for dt_name in candidate_names:
            dt_obj = getattr(torch, dt_name, None)
            if not isinstance(dt_obj, torch.dtype):
                continue
            # Construct via uint8.view(dt_obj) so Float4_e2m1fn_x2/BComplex32 work even when
            # torch.use_deterministic_algorithms(True) + fill_uninitialized_memory=True are active.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="ComplexHalf support is experimental")
                bad_t = torch.zeros((2 * dt_obj.itemsize,), dtype=torch.uint8).view(dt_obj)
            with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
                _assert_no_autocast_active("probe_input", tensors=(bad_t,))
            holder = nn.Module()
            holder.register_buffer("bad_buf", bad_t)
            with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
                _assert_no_autocast_active("probe_buf", module=holder)

        # Autograd .backward() hook guard for both enabled=True and enabled=False
        for is_enabled in (True, False):
            _restore_torch_precision_flags(snap)
            adapter = DatasetEraAdapter(
                DatasetEraAdapterConfig(
                    dataset_era=DatasetEra.DATASET_2000,
                    data_mode=DataMode.MODE_A_PRE2024,
                    hidden_dim=8,
                    enabled=is_enabled,
                )
            )
            feat = torch.randn((1, 2, 2, 4), dtype=torch.float32, requires_grad=True)
            batch = adapter.ingest(
                features=feat,
                asset_uid=torch.tensor([10, 11], dtype=torch.int64),
                market_id=torch.full((2,), int(MarketId.US_EQ), dtype=torch.int64),
                instrument_type=torch.full(
                    (2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor(
                    [1_600_000_000_000_000_000, 1_600_086_400_000_000_000], dtype=torch.int64
                ),
            )
            h = torch.randn((1, 2, 2, 8), dtype=torch.float32, requires_grad=True)
            out = adapter.modulate_hidden(h, batch)
            if not is_enabled:
                assert float((out - h).abs().max().item()) == 0.0, (
                    "enabled=False must be bit-exact 0.000e+00 identity"
                )
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    out.sum().backward()

            # Also verify TF32 flip between forward and backward raises on .backward()!
            h2 = torch.randn((1, 2, 2, 8), dtype=torch.float32, requires_grad=True)
            out2 = adapter.modulate_hidden(h2, batch)
            be.cudnn.conv.fp32_precision = "tf32"
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                out2.sum().backward()
            _restore_torch_precision_flags(snap)
    finally:
        torch.set_default_dtype(orig_default)
        _restore_torch_precision_flags(snap)


def test_compute_fm8_partition_ids_9_legal_and_12_illegal_chimera_pairs() -> None:
    """Allow ONLY the 9 canonical FM-8 partitions and reject all 12 illegal Chimera pairs."""
    assert LEGAL_FM8_PARTITION_IDS == CANONICAL_9_FM8, (
        f"LEGAL_FM8_PARTITION_IDS={LEGAL_FM8_PARTITION_IDS} != {CANONICAL_9_FM8}"
    )
    legal_count = 0
    illegal_count = 0
    for mkt in MarketId:
        for inst in InstrumentType:
            code = int(mkt) * 16 + int(inst)
            mt = torch.tensor([int(mkt)], dtype=torch.int64)
            it = torch.tensor([int(inst)], dtype=torch.int64)
            if code in CANONICAL_9_FM8:
                legal_count += 1
                got = compute_fm8_partition_ids(mt, it)
                assert int(got.item()) == code, f"expected {code}, got {got.item()}"
            else:
                illegal_count += 1
                with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                    compute_fm8_partition_ids(mt, it)
                # Masked-out Chimera slot (valid_mask=False) emits -1 cleanly
                masked = compute_fm8_partition_ids(
                    mt, it, valid_mask=torch.tensor([False], dtype=torch.bool)
                )
                assert int(masked.item()) == -1, "masked slot must return -1"
    assert legal_count == 9 and illegal_count == 12, (
        f"expected 9 legal + 12 illegal, got {legal_count} + {illegal_count}"
    )

    # Inactive slot holding INT64_MAX must NOT overflow mkt * 16
    over_m = torch.tensor([int(MarketId.US_EQ), INT64_MAX], dtype=torch.int64)
    over_i = torch.tensor([int(InstrumentType.SINGLE_STOCK_US), INT64_MIN], dtype=torch.int64)
    vm = torch.tensor([True, False], dtype=torch.bool)
    res = compute_fm8_partition_ids(over_m, over_i, valid_mask=vm)
    assert res.tolist() == [17, -1], f"unexpected masked overflow output {res.tolist()}"

    # Reject unsigned uint* and bool dtypes
    for bad_dt in (torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.bool):
        with pytest.raises(TypeError, match="signed integer dtype"):
            compute_fm8_partition_ids(
                torch.tensor([1], dtype=bad_dt), torch.tensor([1], dtype=torch.int64)
            )


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    b=st.integers(min_value=0, max_value=3),
    t=st.integers(min_value=0, max_value=5),
    n=st.integers(min_value=0, max_value=5),
    seed=st.integers(min_value=0, max_value=5000),
    use_epoch=st.booleans(),
    transpose_nc=st.booleans(),
)
def test_prop_columns_have_invariant_identity_vectorized_parity(
    b: int,
    t: int,
    n: int,
    seed: int,
    use_epoch: bool,
    transpose_nc: bool,
) -> None:
    """Vectorized NumPy columns_have_invariant_identity matches scalar oracle bit-for-bit."""
    rng = np.random.default_rng(seed)
    # Build mostly-invariant base panel, then randomly inject swaps / dupes / late starts
    base_u = rng.integers(0, max(1, n + 2), size=(b, 1, n), dtype=np.int64)
    base_m = rng.integers(1, 4, size=(b, 1, n), dtype=np.int16)
    base_i = rng.integers(1, 8, size=(b, 1, n), dtype=np.int8)
    base_e = rng.integers(1, 3, size=(b, 1, n), dtype=np.int32)
    u = np.broadcast_to(base_u, (b, t, n)).copy()
    m = np.broadcast_to(base_m, (b, t, n)).copy()
    i = np.broadcast_to(base_i, (b, t, n)).copy()
    e = np.broadcast_to(base_e, (b, t, n)).copy() if use_epoch else None
    vm = rng.random((b, t, n)) > 0.35

    if b > 0 and t > 1 and n > 0 and seed % 3 == 0:
        u[rng.integers(b), rng.integers(t), rng.integers(n)] = 9999
    if b > 0 and t > 1 and n > 0 and seed % 5 == 0 and e is not None:
        e[rng.integers(b), rng.integers(t), rng.integers(n)] = 77

    ut = torch.from_numpy(u)
    mt = torch.from_numpy(m)
    it = torch.from_numpy(i)
    et = torch.from_numpy(e) if e is not None else None
    vmt = torch.from_numpy(vm)
    if transpose_nc:
        ut = ut.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        mt = mt.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        it = it.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        if et is not None:
            et = et.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        vmt = vmt.permute(2, 1, 0).contiguous().permute(2, 1, 0)

    got = columns_have_invariant_identity(ut, mt, it, et, vmt)
    ref = _reference_columns_have_invariant_identity(u, m, i, e, vm)
    assert got is ref, f"parity mismatch: got={got}, ref={ref} (b={b},t={t},n={n},seed={seed})"


def test_columns_have_invariant_identity_nan_inf_and_same_uid_diff_epoch() -> None:
    """Check NaN (active False / masked True), ±Inf, single-row, and same-uid diff-epoch."""
    m = torch.ones((1, 3, 2), dtype=torch.int64)
    i = torch.ones((1, 3, 2), dtype=torch.int64)
    # Active NaN -> False (both n_valid=1 and n_valid>=2)
    u_nan = torch.tensor([[[float("nan"), 2.0], [1.0, 2.0], [1.0, 2.0]]], dtype=torch.float64)
    vm_single = torch.tensor([[[True, True], [False, True], [False, True]]], dtype=torch.bool)
    assert columns_have_invariant_identity(u_nan, m, i, valid_mask=vm_single) is False, (
        "active NaN with n_valid=1 must return False"
    )
    # Masked-out NaN -> True
    vm_masked = torch.tensor([[[False, True], [True, True], [True, True]]], dtype=torch.bool)
    assert columns_have_invariant_identity(u_nan, m, i, valid_mask=vm_masked) is True, (
        "masked-out NaN must be ignored"
    )
    # +Inf vs -Inf distinct columns -> True; duplicate +Inf -> False; flip -Inf->+Inf -> False
    u_inf_ok = torch.tensor(
        [
            [
                [float("inf"), float("-inf")],
                [float("inf"), float("-inf")],
                [float("inf"), float("-inf")],
            ]
        ],
        dtype=torch.float64,
    )
    assert columns_have_invariant_identity(u_inf_ok, m, i) is True, "+Inf vs -Inf are distinct"
    u_inf_dup = torch.full((1, 3, 2), float("inf"), dtype=torch.float64)
    assert columns_have_invariant_identity(u_inf_dup, m, i) is False, "duplicate +Inf must fail"
    # Same asset_uid across 2 columns but distinct listing_epoch_id -> True
    u_same = torch.full((1, 3, 2), 42, dtype=torch.int64)
    ep_diff = torch.tensor([[[1, 2], [1, 2], [1, 2]]], dtype=torch.int64)
    assert columns_have_invariant_identity(u_same, m, i, listing_epoch_id=ep_diff) is True, (
        "distinct listing_epoch_id must keep columns distinct"
    )
    assert columns_have_invariant_identity(u_same, m, i, listing_epoch_id=None) is False, (
        "duplicate (u,m,i) without distinct epoch must fail"
    )


# ---------------------------------------------------------------------------
# 5. Item 5 — `market_physics_jepa.py` (`CARBON-XSEAM-P2-2`)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(u64_bad=st.sampled_from([0, 17, (1 << 63), (1 << 64) - 1]))
def test_prop_jepa_preflight_rejects_unsigned_and_bool_partition_ids(u64_bad: int) -> None:
    """_preflight_panel_request rejects uint* and bool asset_fm8_partition_ids before int64."""
    # Real 1969-11 open NYSE weekdays shifted +5h to 21:00Z (after 15:30 EST exchange close)
    ts = _make_nyse_open_timestamps_around_1970(10) + 5 * 3_600_000_000_000
    rets = np.zeros((10, 2), dtype=np.float64)
    base_kw: dict[str, Any] = dict(
        panel_ts_ns=ts,
        panel_returns=rets,
        context_indices=[5],
        context_window=4,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        horizon_slots=("H_1D",),
    )
    for u_dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        val = u64_bad if u_dt is np.uint64 else min(u64_bad, int(np.iinfo(u_dt).max))
        with pytest.raises(TypeError, match="signed integer dtype"):
            _preflight_panel_request(
                **base_kw, asset_fm8_partition_ids=np.array([val, val], dtype=u_dt)
            )
    with pytest.raises(TypeError, match="signed integer dtype"):
        _preflight_panel_request(
            **base_kw, asset_fm8_partition_ids=np.array([True, True], dtype=np.bool_)
        )
    with pytest.raises(TypeError, match="rejecting bool"):
        _preflight_panel_request(**base_kw, asset_fm8_partition_ids=[True, 17])
    with pytest.raises(TypeError, match="rejecting unsigned"):
        _preflight_panel_request(**base_kw, asset_fm8_partition_ids=[np.uint64(17), np.uint64(17)])
    with pytest.raises(OverflowError, match="exceeds signed int64 bounds"):
        _preflight_panel_request(**base_kw, asset_fm8_partition_ids=[1 << 63, 17])
    with pytest.raises(TypeError, match="_asset_col_indices must have signed integer dtype"):
        _preflight_panel_request(
            **base_kw,
            asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
            _asset_col_indices=np.array([0, 1], dtype=np.uint64),
        )
    # Signed int8/int16/int32/int64 matching 17 passes cleanly
    for s_dt in (np.int8, np.int16, np.int32, np.int64):
        req = _preflight_panel_request(
            **base_kw, asset_fm8_partition_ids=np.array([17, 17], dtype=s_dt)
        )
        assert req.market_id == MarketId.US_EQ and req.ts_arr.shape == (10,), (
            f"signed dtype {s_dt} must pass preflight"
        )


# ---------------------------------------------------------------------------
# 6. Item 6 — `candle_image_denoised_signals._fp64_safe_rmsnorm` (`CX-CIDS-1`)
# ---------------------------------------------------------------------------


def test_cids_fp64_safe_rmsnorm_closes_cx_cids_1_and_adversarial_decimal_cases() -> None:
    """Close CX-CIDS-1 (27/27) and verify <=1e-12 rel error vs 140-digit Decimal."""
    cases: list[tuple[str, list[float], list[float], list[float], float]] = [
        ("CX-CIDS-1 D=1", [1e10], [1e30], [1.0], 1.0),
        ("CX-CIDS-1 D=1 neg", [-1e10], [1e30], [1.0], 1.0),
        ("near-1hot D=2 (1e10,10)", [1e10, 10.0], [1e30, 1e30], [1.0, 0.0], 1.0),
        ("near-1hot D=2 (1e10,1e-20)", [1e10, 1e-20], [1e30, 1e30], [1.0, 0.0], 1.0),
        ("near-1hot D=2 aligned", [1e10, 10.0], [1e30, 1e30], [1.0, 1e-9], 1.0),
        ("zero-coord mixed w", [1e10, 0.0], [1e30, 1e-200], [1.0, 1.0], 1.0),
        ("mixed-scale w*g", [1.5, -2.5], [1e300, 1e-300], [1e-300, 1e300], 1e-6),
        ("x=0 eps=1e-6", [0.0, 0.0, 0.0], [2.0, -3.0, 4.0], [1.0, 0.5, -2.0], 1e-6),
        ("x=0 eps=0.0", [0.0, 0.0], [1.0, 2.0], [1.0, -1.0], 0.0),
        ("x=+-1e300", [1e300, -1e300], [1.5, 2.5], [1.0, -0.5], 1.0),
        ("x=+-1e-300 eps=1e-6", [1e-300, -2e-300], [1.5, 2.5], [1.0, -0.5], 1e-6),
        ("x=1e-300 w=1e300 eps=1e200", [1e-300], [1e300], [1.0], 1e200),
        ("equal-dom D=3", [1e10, 1e10, 10.0], [1e30, 1e30, 1e30], [1.0, 1.0, 0.0], 1.0),
        ("equal-dom D=4 tiny", [1e10, 1e10, 1e-20, -1e10], [1e30] * 4, [1.0, 1.0, 0.0, -1.0], 1.0),
        (
            "near-1hot D=4 aligned",
            [1e10, 10.0, -20.0, 5.0],
            [1e30] * 4,
            [1.0, 1e-9, -2e-9, 5e-10],
            1.0,
        ),
    ]
    for lbl, xv, wv, gv, ev in cases:
        x = torch.tensor(xv, dtype=torch.float64, requires_grad=True)
        w = torch.tensor(wv, dtype=torch.float64, requires_grad=True)
        g = torch.tensor(gv, dtype=torch.float64)
        y = cids._fp64_safe_rmsnorm(x, w, eps=ev)
        y.backward(g)
        assert x.grad is not None and w.grad is not None, f"{lbl}: missing grads"
        ry, rgx, rgw = _decimal_rmsnorm_vjp(xv, wv, gv, ev)
        for tag, got, ref in (
            ("y", y.detach().tolist(), ry),
            ("gx", x.grad.tolist(), rgx),
            ("gw", w.grad.tolist(), rgw),
        ):
            for a, b in zip(got, ref, strict=True):
                assert math.isfinite(a), f"{lbl} {tag} non-finite {a}"
                if b == 0.0:
                    assert abs(a) <= 1e-300, f"{lbl} {tag} expected 0, got {a}"
                else:
                    rel = abs(a - b) / abs(b)
                    assert rel <= 1e-12, f"{lbl} {tag}: got={a!r} ref={b!r} rel={rel:.3e}"

    # Non-contiguous tensor, independent requires_grad, float32, empty, and create_graph=True
    base = torch.randn((3, 4, 2), dtype=torch.float64).transpose(1, 2)  # (3, 2, 4) non-contiguous
    assert not base.is_contiguous(), "expected non-contiguous test tensor"
    for req_x, req_w in ((True, False), (False, True), (True, True), (False, False)):
        xt = base.clone().detach().transpose(1, 2).transpose(1, 2).requires_grad_(req_x)
        wt = torch.linspace(0.5, 2.0, 4, dtype=torch.float64, requires_grad=req_w)
        yt = cids._fp64_safe_rmsnorm(xt, wt, eps=1e-6)
        assert yt.dtype == torch.float64 and bool(torch.isfinite(yt).all().item()), (
            "expected finite float64 output"
        )
        if req_x or req_w:
            yt.sum().backward()
            assert (xt.grad is not None) is req_x, "xt.grad presence mismatch"
            assert (wt.grad is not None) is req_w, "wt.grad presence mismatch"

    x_cg = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    w_cg = torch.tensor([1.0, 1.0], dtype=torch.float64)
    y_cg = cids._fp64_safe_rmsnorm(x_cg, w_cg, eps=1e-6)
    with pytest.raises(RuntimeError, match="once_differentiable|derivative|does not require grad"):
        gx_cg = torch.autograd.grad(y_cg.sum(), x_cg, create_graph=True)[0]
        torch.autograd.grad(gx_cg.sum(), x_cg)

    # Empty tensor preserves shape and dtype
    xe = torch.empty((0, 4), dtype=torch.float32, requires_grad=True)
    we = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    ye = cids._fp64_safe_rmsnorm(xe, we, eps=1e-6)
    assert tuple(ye.shape) == (0, 4) and ye.dtype == torch.float64, "empty shape/dtype mismatch"

    # Invalid eps & forbidden dtypes
    xv1 = torch.ones((2,), dtype=torch.float64)
    for bad_eps in (-1e-12, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="eps must be finite >= 0.0"):
            cids._fp64_safe_rmsnorm(xv1, xv1, eps=bad_eps)
    for bad_eps_t in (True, False, "1e-6", None):
        with pytest.raises(TypeError, match="eps must be a finite real float"):
            cids._fp64_safe_rmsnorm(xv1, xv1, eps=bad_eps_t)  # type: ignore[arg-type]
    for bad_dt in (torch.bfloat16, torch.float16, torch.complex64):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            cids._fp64_safe_rmsnorm(torch.ones((2,), dtype=bad_dt), xv1)


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    d=st.integers(min_value=1, max_value=6),
    scale_exp=st.integers(min_value=-120, max_value=120),
    eps=st.sampled_from([0.0, 1e-12, 1e-6, 1.0, 1e6]),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_cids_fp64_safe_rmsnorm_matches_decimal(
    d: int,
    scale_exp: int,
    eps: float,
    seed: int,
) -> None:
    """Randomized RMSNorm forward + backward match 140-digit Decimal across 1e-120..1e120."""
    rng = np.random.default_rng(seed)
    sc = 10.0**scale_exp
    xv = (rng.normal(0.0, 1.0, size=d) * sc).tolist()
    wv = rng.uniform(-3.0, 3.0, size=d).tolist()
    gv = rng.normal(0.0, 1.0, size=d).tolist()
    x = torch.tensor(xv, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(wv, dtype=torch.float64, requires_grad=True)
    y = cids._fp64_safe_rmsnorm(x, w, eps=eps)
    y.backward(torch.tensor(gv, dtype=torch.float64))
    assert x.grad is not None and w.grad is not None, "missing grads"
    ry, rgx, rgw = _decimal_rmsnorm_vjp(xv, wv, gv, eps)
    for tag, got, ref in (
        ("y", y.detach().tolist(), ry),
        ("gx", x.grad.tolist(), rgx),
        ("gw", w.grad.tolist(), rgw),
    ):
        for a, b in zip(got, ref, strict=True):
            assert math.isfinite(a), f"{tag} non-finite {a}"
            if b == 0.0:
                assert abs(a) <= 1e-300, f"{tag} expected 0, got {a}"
            elif math.isfinite(b):
                rel = abs(a - b) / max(abs(b), 1e-300)
                assert rel <= 1e-11, f"{tag}: got={a!r} ref={b!r} rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 7. Item 7 — `scripts/train_and_certify_5families_fp32.py` Tokens & AGC
# ---------------------------------------------------------------------------


def test_train_and_certify_step_mutable_buffers_and_b6_agc_exclusion() -> None:
    """Verify balance_bias/router_balance_bias tokens and B6 agc_excluded_param_ids hook."""
    script_path = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    spec = importlib.util.spec_from_file_location("_v15_train_cert_mod", script_path)
    assert spec is not None and spec.loader is not None, f"cannot load {script_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    for bname in (
        "blocks.0.moe.balance_bias",
        "arsenal.router_balance_bias",
        "core.tool_balance_bias",
        "ssa.aux_balance_bias",
    ):
        assert mod._is_step_mutable_buffer(bname) is True, (
            f"expected {bname!r} in _STEP_MUTABLE_BUFFER_TOKENS"
        )
    assert "balance_bias" in mod._STEP_MUTABLE_BUFFER_TOKENS, "missing balance_bias token"
    assert "router_balance_bias" in mod._STEP_MUTABLE_BUFFER_TOKENS, (
        "missing router_balance_bias token"
    )

    class _B6HookChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep_w = nn.Parameter(torch.ones(4, 4))
            self.hook_excl_w = nn.Parameter(torch.ones(4, 4))

        def agc_excluded_param_ids(self) -> frozenset[int]:
            return frozenset({id(self.hook_excl_w)})

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(4, 4)
            self.b6_child = _B6HookChild()
            self.moe_router = nn.Linear(4, 2)

    m = _Wrapper()
    selected = mod._select_agc_params(m, "exclude_f4")
    assert selected is not None, "exclude_f4 must return parameter list"
    sel_ids = {id(p) for p in selected}
    assert id(m.trunk.weight) in sel_ids, "trunk param must stay AGC-clipped"
    assert id(m.b6_child.keep_w) in sel_ids, "non-excluded child param must stay AGC-clipped"
    assert id(m.b6_child.hook_excl_w) not in sel_ids, "agc_excluded_param_ids() must be excluded"
    assert id(m.moe_router.weight) not in sel_ids, "B6 moe_router must be excluded"


# ---------------------------------------------------------------------------
# 8. Item 8 — `autotuner_sota.py` `#1934` Policy
# ---------------------------------------------------------------------------


def test_autotuner_muon_hybrid_rejects_bf16_and_passes_pure_fp32() -> None:
    """muon_hybrid fails closed on bf16/fp16; pure float32 roundtrip passes both optimizers."""
    for bad_dt in (torch.bfloat16, torch.float16):
        m_bad = nn.Sequential(nn.Linear(8, 8)).to(bad_dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            build_sota_optimizer(m_bad, optimizer_type="muon_hybrid", lr=1e-2)

    torch.manual_seed(11)
    base = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 4)).to(torch.float32)
    x = torch.randn(10, 8, dtype=torch.float32)
    y = torch.randn(10, 4, dtype=torch.float32)

    def _assert_sd_bit_exact(a: Any, b: Any, path: str = "state_dict") -> None:
        assert type(a) is type(b), f"{path}: type mismatch {type(a).__name__} != {type(b).__name__}"
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.shape == b.shape, f"{path}: tensor metadata mismatch"
            assert torch.equal(a, b), f"{path}: tensor values differ after state_dict reload"
        elif isinstance(a, dict):
            assert set(a.keys()) == set(b.keys()), f"{path}: key mismatch"
            for k in a:
                _assert_sd_bit_exact(a[k], b[k], f"{path}[{k!r}]")
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), f"{path}: length mismatch"
            for idx, (va, vb) in enumerate(zip(a, b, strict=True)):
                _assert_sd_bit_exact(va, vb, f"{path}[{idx}]")
        else:
            assert a == b, f"{path}: scalar mismatch {a!r} != {b!r}"

    for kind in ("muon_hybrid", "schedule_free_adamw"):
        m = copy.deepcopy(base)
        p0 = [p.detach().clone() for p in m.parameters()]
        opt = build_sota_optimizer(m, optimizer_type=kind, lr=1e-2, weight_decay=1e-3)
        for step_i in range(4):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(m(x), y)
            assert bool(torch.isfinite(loss).item()), f"{kind} step {step_i}: non-finite loss"
            loss.backward()
            opt.step()
        max_move = max(
            float((p.detach() - q).abs().max().item())
            for p, q in zip(m.parameters(), p0, strict=True)
        )
        assert max_move > 0.0, f"{kind}: weights failed to move after 4 FP32 steps"
        if isinstance(opt, ScheduleFreeAdamW):
            opt.eval()
            opt.train()
        sd_before = copy.deepcopy(opt.state_dict())
        opt.load_state_dict(sd_before)
        _assert_sd_bit_exact(sd_before, opt.state_dict(), f"{kind}.state_dict")
        for p in m.parameters():
            assert p.dtype == torch.float32 and bool(torch.isfinite(p).all().item()), (
                f"{kind} parameter corrupted"
            )


# ---------------------------------------------------------------------------
# 9. Addendum #10 (`#2468`) — `blackwell_fp32_profile.py` PyTorch 2.14 Safety
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    conv_mode=st.sampled_from(["ieee", "tf32", "none"]),
    rnn_mode=st.sampled_from(["ieee", "tf32", "none"]),
    matmul_mode=st.sampled_from(["ieee", "tf32", "none"]),
    mkldnn_mm_mode=st.sampled_from(["ieee", "tf32", "none"]),
)
def test_prop_blackwell_fp32_profile_pytorch214_mixed_api_and_restore(
    conv_mode: str,
    rnn_mode: str,
    matmul_mode: str,
    mkldnn_mm_mode: str,
) -> None:
    """Zero crash after V15 strict-FP32 imports; neutralizes all 9 knobs and restores exactly."""
    outer_snap = _snapshot_torch_precision_flags()
    try:
        # Exact #2468 trigger sequence (setting parent knobs to 'ieee' first)
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"

        # Apply arbitrary asymmetric child presets
        torch.backends.cudnn.conv.fp32_precision = conv_mode
        torch.backends.cudnn.rnn.fp32_precision = rnn_mode
        torch.backends.cuda.matmul.fp32_precision = matmul_mode
        torch.backends.mkldnn.matmul.fp32_precision = mkldnn_mm_mode
        before = _read_fp32_precision_knobs()

        with blackwell_precision_context("fp32_strict", device="cpu"):
            inside = _read_fp32_precision_knobs()
            assert all(v == "ieee" for v in inside.values() if v is not None), (
                f"expected all 9 knobs == 'ieee' inside fp32_strict, got {inside}"
            )
            _assert_no_autocast_active("inside_blackwell_ctx")

        after = _read_fp32_precision_knobs()
        assert after == before, f"knobs not restored: {after} != {before}"

        # Also verify apply_blackwell_fp32_profile directly after setting parent knobs='ieee'
        info = apply_blackwell_fp32_profile(build_blackwell_profile("auto"), apply_env=False)
        applied = _read_fp32_precision_knobs()
        assert all(v == "ieee" for v in applied.values() if v is not None), (
            f"apply_blackwell_fp32_profile failed to set all 9 knobs to ieee: {applied}"
        )
        _restore_torch_precision_flags(info["previous_flags"])
        restored = _read_fp32_precision_knobs()
        assert restored == before, f"previous_flags restore mismatch: {restored} != {before}"
    finally:
        _restore_torch_precision_flags(outer_snap)


# ---------------------------------------------------------------------------
# 10. Cross-Seam Matrix Checks (`CARBON-XSEAM-P0-1..4`, `P1-1..3`, `P2-2`, `P1-4`)
# ---------------------------------------------------------------------------


def test_cross_seam_p0_1_to_4_p1_1_to_3_and_p2_2_closures() -> None:
    """Verify previously closed cross-seam invariants stay locked end-to-end."""
    # P0-1: PostTrainSFTEngine.step default horizon_index=None; 12H HorizonId.H_O2O -> slot 7
    def_h = inspect.signature(PostTrainSFTEngine.step).parameters["horizon_index"].default
    assert def_h is None, f"expected horizon_index default None, got {def_h!r}"
    uhead12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
    hout = uhead12(torch.zeros(1, 4, 16, dtype=torch.float32))
    q_mod = hout.quantiles_log.clone()
    q_mod[:, 0, 5, :] = -0.45 + torch.linspace(-0.20, -0.05, 19)
    q_mod[:, 0, 7, :] = +0.15 + torch.linspace(+0.05, +0.25, 19)
    hout2 = replace(hout, quantiles_log=q_mod)
    assert V15IntraFamilyCoupling._resolve_horizon_output_index(hout2, None) == 7, (
        "12H None must resolve to slot 7 (H_O2O)"
    )
    assert V15IntraFamilyCoupling._resolve_horizon_output_index(hout2, HorizonId.H_O2O) == 7, (
        "12H HorizonId.H_O2O must resolve to slot 7, never slot 5 (H_4H)"
    )
    kelly = [
        m
        for m in V15SotaDecisionStack().modules()
        if callable(getattr(m, "forward_from_horizon_output", None))
    ][0]
    k_none = kelly.forward_from_horizon_output(hout2, torch.full((1, 4), 0.2), horizon_idx=None)
    k_enum = kelly.forward_from_horizon_output(
        hout2, torch.full((1, 4), 0.2), horizon_idx=HorizonId.H_O2O
    )
    assert float((k_none.dist_variance - k_enum.dist_variance).abs().max().item()) == 0.0, (
        "B5 Kelly must map HorizonId.H_O2O identically to H_O2O slot 7"
    )

    # P0-2: ExternalSotaVictoryGate uses HAC Lo (2002) Sharpe matching Rung 1-2-3
    rng = np.random.default_rng(2026)
    r_c = rng.normal(0.0010, 0.01, size=252)
    ts_252 = np.arange(252, dtype=np.int64) * DAY_NS + 1_600_000_000_000_000_000
    cand = CandidateSeriesInput(
        "F5_t", "F5", net_returns_2x=r_c, crps_mix_by_session=np.full(252, 0.01)
    )
    rivals = [
        ExternalRivalSeriesInput(
            rid, net_returns_2x=r_c - 0.0005, crps_mix_by_session=np.full(252, 0.02)
        )
        for rid in CANONICAL_EXTERNAL_RIVAL_IDS
    ]
    verdict = ExternalSotaVictoryGate(
        ExternalSotaVictoryGateConfig(n_bootstrap=100, mcs_replicates=100)
    ).evaluate(cand, rivals, data_mode=DataMode.MODE_A_PRE2024, timestamps_ns=ts_252)
    lo_hac = lo_2002_sharpe(r_c, q=252).sharpe_lo_hac
    assert math.isclose(verdict.candidate_sharpe_lo_2x, lo_hac, rel_tol=1e-9), (
        f"VictoryGate Lo Sharpe {verdict.candidate_sharpe_lo_2x} != HAC {lo_hac}"
    )

    # P0-3 & P1-1: STALE_PIT (0) active in B8 & B6 bridges; autocast rejected
    bridge = FactorConditionedProjectionBridge(
        FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4)
    )
    with torch.no_grad():
        bridge.w_out.weight.fill_(0.25)
    h0 = torch.ones(2, 3, 8, dtype=torch.float32)
    ff = torch.full((2, 3, 4), 2.5, dtype=torch.float32)
    out_stale = bridge(
        h0, ff, factor_presence_i8=torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=torch.int8)
    )
    out_absent = bridge(
        h0, ff, factor_presence_i8=torch.full((2, 3, 4), int(EraTag.ERA_ABSENT), dtype=torch.int8)
    )
    out_b6 = apply_v15_optional_factor_bridge(
        h0, bridge, ff, factor_mask=torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=torch.int16)
    )
    assert float((out_stale - h0).abs().max().item()) > 0.0, "STALE_PIT must not be wiped out in B8"
    assert float((out_b6 - h0).abs().max().item()) > 0.0, (
        "int16 STALE_PIT must not be wiped out in B6"
    )
    assert float((out_absent - h0).abs().max().item()) == 0.0, "ERA_ABSENT must stay 0.0"
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bridge(h0, ff, factor_presence_i8=torch.ones((2, 3, 4), dtype=torch.int8))

    # P0-4: B5 uses 9 canonical FM-8 slots and rejects illegal Chimera pair
    assert _CANONICAL_FM8_PARTITION_SLOTS == 9, (
        f"expected 9 slots, got {_CANONICAL_FM8_PARTITION_SLOTS}"
    )
    all9_pg = _resolve_asset_partition_groups(9, asset_partition_ids=sorted(CANONICAL_9_FM8))
    budgets = _resolve_partition_gross_budgets(
        all9_pg, total_gross_cap=1.0, explicit_partitioning=True
    )
    assert math.isclose(sum(budgets), 1.0, rel_tol=1e-12), (
        f"stranded FM-8 budget: sum={sum(budgets)}"
    )
    with pytest.raises(ValueError, match="ILLEGAL|FM-8|LEGAL_FM8_PARTITION_IDS"):
        fm8_partition_code(MarketId.CN_A, InstrumentType.CRYPTO_PERP)

    # P1-2: KronosQuarantineGuard flags & blocks overlapping pretrain context window
    rec_taint = KronosQuarantineGuard().check_timestamps(
        np.array([1_719_792_000_000_000_000], dtype=np.int64),
        data_mode=DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns=1_688_169_600_000_000_000,
    )
    assert rec_taint.context_overlaps_pretrain is True, "overlapping context must set taint flag"
    with pytest.raises(PretrainContaminationError, match="KRONOS_CONTEXT_WINDOW_CONTAMINATION"):
        KronosQuarantineGuard(require_clean_context_window=True).check_timestamps(
            np.array([1_719_792_000_000_000_000], dtype=np.int64),
            data_mode=DataMode.MODE_B_LIVE_T0,
            context_window_start_ts_ns=1_688_169_600_000_000_000,
        )

    # P1-3: FrontierRolloutTape rejects label_matured == cutoff; PRM tracks physical turnover > 0
    cut = 1_650_000_000_000_000_000
    a0 = AssetStateV3Py(asset_uid=101, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
    a1 = AssetStateV3Py(asset_uid=102, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
    w_const = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32)
    tape_eq = FrontierRolloutTape(
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([cut - 200 * DAY_NS, cut - 100 * DAY_NS], dtype=np.int64),
        open_ts_ns=np.array([cut - 199 * DAY_NS, cut - 99 * DAY_NS], dtype=np.int64),
        close_ts_ns=np.array([cut - 198 * DAY_NS, cut - 98 * DAY_NS], dtype=np.int64),
        label_matured_ts_ns=np.array([cut - 150 * DAY_NS, cut], dtype=np.int64),
        initial_cash_femto=10_000_000 * 10**15,
        initial_assets=(a0, a1),
        fm8_partition_ids=np.array([17, 17], dtype=np.int32),
        prev_close_px_i64=np.array(
            [[100_000_000, 100_000_000], [150_000_000, 50_000_000]], dtype=np.int64
        ),
        open_px_i64=np.array(
            [[100_000_000, 100_000_000], [150_000_000, 50_000_000]], dtype=np.int64
        ),
        close_px_i64=np.array(
            [[150_000_000, 50_000_000], [150_000_000, 50_000_000]], dtype=np.int64
        ),
        w_dfl=w_const,
        context_features=np.zeros((2, 2, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="label_matured_ts_ns|cutoff"):
        tape_eq.validate(cutoff_ts_ns=cut)
    tape_ok = replace(
        tape_eq,
        label_matured_ts_ns=np.array([cut - 150 * DAY_NS, cut - 1], dtype=np.int64),
    )
    tape_ok.validate(cutoff_ts_ns=cut)
    roll = tape_ok.run_target_weights_soa(w_const[None, ...])
    prm_res = VerifiableFinancialPRM().score_trajectory(tape_ok, roll, w_const)
    assert float(prm_res.step_turnover[1]) > 0.1, (
        f"expected physical turnover > 0.1 on ±50% drift, got {prm_res.step_turnover.tolist()}"
    )

    # P2-2: GBDT hash_leaf_indices_to_embedding rejects uint64 wraparound
    with pytest.raises(TypeError, match="signed integer dtype"):
        hash_leaf_indices_to_embedding(
            np.array([[np.uint64((1 << 64) - 1)]], dtype=np.uint64), embed_dim=8
        )


def test_readonly_carbon_xseam_p1_4_credit_spread_coverage_check() -> None:
    """Read-only observation of P1-4 ICE BofA rolling window vs DBAA/DAAA full history."""
    dbaa_p = LIVE_CLEAN_ROOT / "macro_fred" / "DBAA.parquet"
    daaa_p = LIVE_CLEAN_ROOT / "macro_fred" / "DAAA.parquet"
    bofa_p = LIVE_HD_ROOT / "pack1_fred" / "fred_BAMLH0A3HYC.parquet"
    if not (dbaa_p.is_file() and daaa_p.is_file() and bofa_p.is_file()):
        pytest.skip("live Mode A credit-spread parquets not mounted on disk")
    pq = pytest.importorskip("pyarrow.parquet")
    dbaa_rows = pq.read_table(dbaa_p, columns=["obs_date"]).num_rows
    daaa_rows = pq.read_table(daaa_p, columns=["obs_date"]).num_rows
    bofa_rows = pq.read_table(bofa_p, columns=["obs_date"]).num_rows
    assert dbaa_rows == 9536 and daaa_rows == 10295, (
        f"unexpected DBAA/DAAA rows: {dbaa_rows}, {daaa_rows}"
    )
    assert bofa_rows == 17, f"expected known rolling-window ICE BofA row count 17, got {bofa_rows}"


# ---------------------------------------------------------------------------
# 11. Pass 2 Adversarial Audit & Carbon Re-Verification Regression Suite
# ---------------------------------------------------------------------------


def _decimal_rmsnorm_oracle_800(
    xv: list[float],
    wv: list[float],
    gv: list[float],
    eps: float,
) -> tuple[list[float], list[float], list[float]]:
    """Exact 800-digit Decimal oracle for RMSNorm forward and VJP (no finite differences)."""
    with localcontext() as ctx:
        ctx.prec = 800
        d = len(xv)
        xs = [Decimal.from_float(float(v)) for v in xv]
        ws = [Decimal.from_float(float(v)) for v in wv]
        gs = [Decimal.from_float(float(v)) for v in gv]
        ed = Decimal.from_float(float(eps))
        dd = Decimal(d)
        nsq = sum((a * a for a in xs), Decimal(0))
        rsq = nsq / dd + ed
        if rsq == 0:
            zeros = [0.0] * d
            return zeros, list(zeros), list(zeros)
        r = rsq.sqrt()
        us = [g * w for g, w in zip(gs, ws, strict=True)]
        ey = [float((a * w) / r) for a, w in zip(xs, ws, strict=True)]
        egw = [float((g * a) / r) for g, a in zip(gs, xs, strict=True)]
        if d == 1:
            if nsq == 0:
                egx = [float(us[0] / r)]
            elif ed == 0:
                egx = [0.0]
            else:
                egx = [float((ed * us[0]) / (rsq * r))]
            return ey, egx, egw
        dot = sum((u * a for u, a in zip(us, xs, strict=True)), Decimal(0))
        r3 = rsq * r
        egx = []
        for a, u in zip(xs, us, strict=True):
            if nsq == 0:
                val = u / r
            else:
                perp = (u * nsq - a * dot) / (nsq * r)
                rad = (ed * dot * a) / (nsq * r3) if ed > 0 else Decimal(0)
                val = perp + rad
            egx.append(float(val))
        return ey, egx, egw


def _assert_fp64_matches_decimal(
    name: str,
    got_list: list[float],
    exp_list: list[float],
    *,
    rel_tol: float = 5e-15,
) -> None:
    min_normal = 2.2250738585072014e-308
    for idx, (got, exp) in enumerate(zip(got_list, exp_list, strict=True)):
        if math.isinf(exp):
            assert math.isinf(got) and (got > 0.0) == (exp > 0.0), (
                f"{name}[{idx}]: expected {exp!r}, got {got!r}"
            )
        elif exp == 0.0:
            assert got == 0.0, f"{name}[{idx}]: expected exact 0.0, got {got!r}"
        elif abs(exp) < min_normal:
            assert abs(got - exp) <= 1.0e-323, (
                f"{name}[{idx}] subnormal mismatch: got={got!r}, exp={exp!r}"
            )
        else:
            rel = abs(got - exp) / abs(exp)
            assert rel <= rel_tol, (
                f"{name}[{idx}]: rel={rel:.3e} > {rel_tol:.1e} (got={got!r}, exp={exp!r})"
            )


def test_pass2_rmsnorm_p1_1_nan_inf_propagation_and_batch_isolation() -> None:
    """P1-1: NaN and ±Inf rows propagate IEEE-754 non-finites without erasing rows or leaking."""
    for eps in (0.0, 1.0):
        x = torch.tensor([float("nan"), 1.0], dtype=torch.float64, requires_grad=True)
        w = torch.ones(2, dtype=torch.float64, requires_grad=True)
        y = cids._fp64_safe_rmsnorm(x, w, eps=eps)
        y.sum().backward()
        assert bool(torch.isnan(y).all().item()), f"eps={eps}: expected all-NaN y, got {y}"
        assert x.grad is not None and bool(torch.isnan(x.grad).all().item()), (
            f"eps={eps}: expected all-NaN grad_x, got {x.grad}"
        )
        assert w.grad is not None and bool(torch.isnan(w.grad).all().item()), (
            f"eps={eps}: expected all-NaN grad_w, got {w.grad}"
        )

    xb = torch.tensor([[float("nan"), 1.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    wb = torch.ones(2, dtype=torch.float64, requires_grad=True)
    yb = cids._fp64_safe_rmsnorm(xb, wb, eps=1.0)
    yb.sum().backward()
    assert bool(torch.isnan(yb[0]).all().item()), f"row 0 y must be NaN, got {yb[0]}"
    assert bool(torch.isfinite(yb[1]).all().item()), f"row 1 y corrupted by row 0 NaN: {yb[1]}"
    assert xb.grad is not None and bool(torch.isnan(xb.grad[0]).all().item()), (
        f"row 0 grad_x must be NaN, got {xb.grad[0]}"
    )
    assert bool(torch.isfinite(xb.grad[1]).all().item()), (
        f"row 1 grad_x corrupted by row 0 NaN: {xb.grad[1]}"
    )
    assert wb.grad is not None and bool(torch.isnan(wb.grad).all().item()), (
        f"shared weight grad must propagate row 0 NaN, got {wb.grad}"
    )

    xi = torch.tensor([float("inf"), 1.0], dtype=torch.float64, requires_grad=True)
    wi = torch.ones(2, dtype=torch.float64, requires_grad=True)
    yi = cids._fp64_safe_rmsnorm(xi, wi, eps=1.0)
    yi.sum().backward()
    assert math.isnan(float(yi[0].item())) and float(yi[1].item()) == 0.0, (
        f"unexpected Inf forward output: {yi}"
    )
    assert xi.grad is not None and bool(torch.isnan(xi.grad).all().item()), (
        f"Inf row must yield NaN grad_x, got {xi.grad}"
    )
    assert wi.grad is not None and math.isnan(float(wi.grad[0].item())), (
        f"Inf entry grad_w[0] must be NaN, got {wi.grad}"
    )
    assert float(wi.grad[1].item()) == 0.0, f"finite entry grad_w[1] must be 0.0, got {wi.grad}"


def test_pass2_rmsnorm_p1_2_and_p2_c_800digit_decimal_extreme_repros() -> None:
    """P1-2 + OPEN-MINOR-P2-C: All audit/Carbon overflow, subnormal, and cancellation repros."""
    repros: list[tuple[str, list[float], list[float], list[float], float]] = [
        ("overflow_finite_tail", [1.0, 1.0, 1e-200], [1e308, 1.0, 1.0], [1e20, 0.0, 0.0], 0.0),
        ("subnorm_min", [5e-324, 5e-324], [1.0, 1.0], [1.0, -1.0], 0.0),
        ("subnorm_1e_310", [1e-310, 1e-310], [1.0, 1.0], [1.0, -1.0], 0.0),
        ("normal_inf_neg_inf", [1.0, 1.0], [1e308, 1.0], [1e5, 0.0], 0.0),
        ("unit_pivot_cancel", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e8, -1e8, 1e-10], 1e-6),
        ("tied_large_1e_8", [1e10, 1e10, 1.0], [1e20, 1e20, 1.0], [1.0, -1.0, 1e-8], 1.0),
        ("tied_large_exact_0", [1e10, 1e10, 1.0], [1e20, 1e20, 1.0], [1.0, -1.0, 0.0], 1.0),
        ("tied_huge_w_0", [1e10, 1e10, 1e-200], [1e308, 1e308, 1e10], [1.0, -1.0, 0.0], 1.0),
        (
            "d64_xd_sum",
            [1.0, 1.0] + [1e-20] * 61 + [-1.0],
            [1.0] * 64,
            [0.0, 1.0] + [1.0] * 62,
            0.0,
        ),
        ("carbon_p2c_1e17_eps0", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e17, 1.0, -1e17], 0.0),
        ("carbon_p2c_1e17_eps1", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e17, 1.0, -1e17], 1.0),
        ("carbon_p2c_1e300_gap", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1e300, 1e-300, -1e300], 0.0),
        ("four_term_band_cancel", [1.0] * 4, [1.0] * 4, [1e100, 1e100, -2e100, 1e-100], 0.0),
        ("tiny_x_eps_dom_20", [1e-20, 1e-20], [1.0, 1.0], [1.0, 0.0], 1.0),
        ("tiny_x_eps_dom_150", [1e-150, 1e-150], [1.0, 1.0], [1.0, 0.0], 1.0),
        ("unit_x_eps_1e40", [1.0, 1.0], [1.0, 1.0], [1.0, 0.0], 1e40),
        ("near1hot_400bit", [1e10, 1e-120], [1.0, 1.0], [1.0, 0.0], 0.0),
        ("eqdom_tiny_tail", [1e10, 1e10, 1e-20], [1e30, 1e30, 1.0], [1.0, 1.0, 0.0], 0.0),
        ("cx_cids_1_canonical", [1e10], [1e30], [1.0], 1.0),
    ]
    for name, xv, wv, gv, eps in repros:
        x = torch.tensor(xv, dtype=torch.float64, requires_grad=True)
        w = torch.tensor(wv, dtype=torch.float64, requires_grad=True)
        g = torch.tensor(gv, dtype=torch.float64)
        y = cids._fp64_safe_rmsnorm(x, w, eps=eps)
        y.backward(g)
        assert x.grad is not None and w.grad is not None, f"{name}: missing gradients"
        ey, egx, egw = _decimal_rmsnorm_oracle_800(xv, wv, gv, eps)
        _assert_fp64_matches_decimal(f"{name}.y", y.detach().tolist(), ey, rel_tol=1e-15)
        _assert_fp64_matches_decimal(f"{name}.gx", x.grad.tolist(), egx, rel_tol=1e-15)
        _assert_fp64_matches_decimal(f"{name}.gw", w.grad.tolist(), egw, rel_tol=1e-15)


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    d=st.integers(min_value=1, max_value=5),
    exps_x=st.lists(st.integers(min_value=-900, max_value=900), min_size=5, max_size=5),
    exps_w=st.lists(st.integers(min_value=-900, max_value=900), min_size=5, max_size=5),
    exps_g=st.lists(st.integers(min_value=-900, max_value=900), min_size=5, max_size=5),
    signs=st.lists(st.sampled_from([-1.0, 0.0, 1.0]), min_size=15, max_size=15),
    mants=st.lists(
        st.floats(min_value=0.5, max_value=0.999999, allow_nan=False), min_size=15, max_size=15
    ),
    eps=st.sampled_from([0.0, 5e-324, 1e-12, 1e-6, 1.0, 1e40, 1e300]),
)
def test_prop_pass2_rmsnorm_extreme_exponent_decimal_parity(
    d: int,
    exps_x: list[int],
    exps_w: list[int],
    exps_g: list[int],
    signs: list[float],
    mants: list[float],
    eps: float,
) -> None:
    """Property: _fp64_safe_rmsnorm matches 800-digit Decimal across ±900 binary exponent spans."""
    xv = [signs[i] * math.ldexp(mants[i], exps_x[i]) for i in range(d)]
    wv = [signs[5 + i] * math.ldexp(mants[5 + i], exps_w[i]) for i in range(d)]
    gv = [signs[10 + i] * math.ldexp(mants[10 + i], exps_g[i]) for i in range(d)]
    x = torch.tensor(xv, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(wv, dtype=torch.float64, requires_grad=True)
    g = torch.tensor(gv, dtype=torch.float64)
    y = cids._fp64_safe_rmsnorm(x, w, eps=eps)
    y.backward(g)
    assert x.grad is not None and w.grad is not None, "missing grads on extreme exponent input"
    ey, egx, egw = _decimal_rmsnorm_oracle_800(xv, wv, gv, eps)
    _assert_fp64_matches_decimal("prop.y", y.detach().tolist(), ey, rel_tol=5e-15)
    _assert_fp64_matches_decimal("prop.gx", x.grad.tolist(), egx, rel_tol=5e-15)
    _assert_fp64_matches_decimal("prop.gw", w.grad.tolist(), egw, rel_tol=5e-15)


def test_pass2_rmsnorm_p2_1_and_open_p1_d_strict_fp32_runtime_and_direct_calls() -> None:
    """P2-1 + OPEN-P1-D: #1934 autocast/9-knob/dtype checks on RMSNorm & direct Function calls."""
    x32 = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    w32 = torch.tensor([1.0, 1.0], dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            cids._fp64_safe_rmsnorm(x32, w32)

    y_ok = cids._fp64_safe_rmsnorm(x32, w32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            y_ok.sum().backward()

    # Empty-tensor backward hook must also enforce #1934 autocast guard
    x_empty = torch.empty((0, 2), dtype=torch.float32, requires_grad=True)
    y_empty = cids._fp64_safe_rmsnorm(x_empty, w32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            y_empty.sum().backward()

    # All 9 PyTorch 2.14 fp32_precision knobs flipped to tf32 must fail closed in fwd & bwd
    snap = _snapshot_torch_precision_flags()
    try:
        for label, node in _iter_torch_fp32_precision_nodes():
            if node is None:
                continue
            cids.enforce_strict_ieee_fp32()
            y_pre = cids._fp64_safe_rmsnorm(x32.detach().requires_grad_(True), w32)
            node.fp32_precision = "tf32"
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                cids._fp64_safe_rmsnorm(x32, w32)
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                y_pre.sum().backward()
            cids.enforce_strict_ieee_fp32()
            assert _read_fp32_precision_knobs()[label] == "ieee", f"failed to restore {label}"
    finally:
        _restore_torch_precision_flags(snap)

    # Direct static _FP64SafeRMSNormFn.forward / .backward reject non-Tensor & non-FP32/FP64
    class _Ctx:
        saved_tensors: tuple[torch.Tensor, ...] = ()
        needs_input_grad: tuple[bool, bool, bool] = (True, True, False)
        caller: str = "DirectTest"

    bad_vals: tuple[Any, ...] = (
        None,
        "bad",
        123,
        torch.ones(2, dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.float16),
        torch.ones(2, dtype=torch.complex64),
    )
    for bad in bad_vals:
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            cids._FP64SafeRMSNormFn.forward(_Ctx(), bad, w32, 1.0)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            cids._FP64SafeRMSNormFn.forward(_Ctx(), x32, bad, 1.0)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            cids._FP64SafeRMSNormFn.backward(_Ctx(), bad)
    with pytest.raises(ValueError, match="eps must be finite >= 0.0"):
        cids._FP64SafeRMSNormFn.forward(_Ctx(), x32, w32, -1.0)

    # dataset_era_adapter._StrictFP32BackwardGuardFn.backward rejects non-Tensor (allows None)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        _StrictFP32BackwardGuardFn.backward(_Ctx(), "bad")  # type: ignore[arg-type]
    assert _StrictFP32BackwardGuardFn.backward(_Ctx(), None) == (None, None), (  # type: ignore[arg-type]
        "None grad_out must pass through as (None, None)"
    )


def test_pass2_jepa_p1_3_strict_col_indices_and_timedelta64_rejection() -> None:
    """P1-3: _preflight_panel_request rejects all unsafe _asset_col_indices & timedelta64 inputs."""
    base_close = 1_609_794_000_000_000_000  # 2021-01-04T21:00:00Z (NYSE close)
    ts = np.array([base_close + i * DAY_NS for i in range(6)], dtype=np.int64)
    op = ts - 6 * 3_600_000_000_000
    rets = np.zeros((6, 3), dtype=np.float64)
    common: dict[str, Any] = dict(
        panel_ts_ns=ts,
        panel_returns=rets,
        context_indices=[3],
        context_window=2,
        market_id=MarketId.US,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        horizon_slots=("H_1D",),
    )

    bad_type_cols: tuple[Any, ...] = (
        [True, 0],
        np.array([0.9, 1.7], dtype=np.float64),
        np.array([True, 0], dtype=object),
        np.array([np.uint64(0), np.uint64(1)], dtype=object),
        [np.uint64(1), np.int64(0)],
        [np.uint8(0), np.int8(1)],
        np.array([0, 1], dtype="timedelta64[ns]"),
        np.array([0, 1], dtype="datetime64[ns]"),
        [np.timedelta64(0, "ns"), np.timedelta64(1, "ns")],
    )
    for bad_c in bad_type_cols:
        with pytest.raises(TypeError, match="signed integer"):
            _preflight_panel_request(
                **common,
                asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
                _asset_col_indices=bad_c,
            )

    with pytest.raises(OverflowError, match="signed int64 bounds"):
        _preflight_panel_request(
            **common,
            asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
            _asset_col_indices=[1 << 63, 0],
        )

    for bad_val_c, pat in (
        ([-1, 0], "out-of-bounds"),
        ([0, 3], "out-of-bounds"),
        ([0, 0], "unique"),
        (np.array([[0, 1]], dtype=np.int64), "1-D"),
    ):
        with pytest.raises(ValueError, match=pat):
            _preflight_panel_request(
                **common,
                asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
                _asset_col_indices=bad_val_c,
            )

    # timedelta64[ns] rejected on asset_fm8_partition_ids (array & list) and all sibling clocks
    for bad_pids in (
        np.array([17, 17, 17], dtype="timedelta64[ns]"),
        [np.timedelta64(17, "ns")] * 3,
    ):
        with pytest.raises(TypeError, match="signed integer"):
            _preflight_panel_request(**common, asset_fm8_partition_ids=bad_pids)

    with pytest.raises(TypeError, match="signed integer"):
        _preflight_panel_request(
            **{**common, "panel_ts_ns": ts.view("timedelta64[ns]")},
            asset_fm8_partition_ids=np.array([17, 17, 17], dtype=np.int64),
        )
    with pytest.raises(TypeError, match="signed integer"):
        _preflight_panel_request(
            **common,
            panel_open_ts_ns=op.view("timedelta64[ns]"),
            asset_fm8_partition_ids=np.array([17, 17, 17], dtype=np.int64),
        )
    with pytest.raises(TypeError, match="signed integer"):
        _preflight_panel_request(
            **common,
            implied_var_avail_ts_ns=ts.view("timedelta64[ns]"),
            asset_fm8_partition_ids=np.array([17, 17, 17], dtype=np.int64),
        )
    with pytest.raises(TypeError, match="real numeric"):
        _preflight_panel_request(
            **{**common, "panel_returns": np.zeros((6, 3), dtype="timedelta64[ns]")},
            asset_fm8_partition_ids=np.array([17, 17, 17], dtype=np.int64),
        )


def test_pass2_gbdt_p2_b_nested_bool_and_timedelta64_rejection() -> None:
    """OPEN-MINOR-P2-B: hash_leaf_indices_to_embedding rejects nested bool/unsigned/timedelta64."""
    for bad_seq in (
        [[True, 1]],
        ([False, 2],),
        [[np.bool_(True), 0]],
        [[np.uint8(1), 2]],
        [[np.timedelta64(1, "ns"), np.timedelta64(2, "ns")]],
        np.array([[1, 2]], dtype="timedelta64[ns]"),
        np.array([[1, 2]], dtype="datetime64[ns]"),
        np.array([[True, 1]], dtype=object),
    ):
        with pytest.raises(TypeError, match="bool|signed integer|integer dtype|timedelta"):
            hash_leaf_indices_to_embedding(bad_seq, embed_dim=8)  # type: ignore[arg-type]

    with pytest.raises(OverflowError, match="signed int64 bounds"):
        hash_leaf_indices_to_embedding([[1 << 63, 0]], embed_dim=8)  # type: ignore[arg-type]

    emb_ok = hash_leaf_indices_to_embedding([[1, 2], [3, 4]], embed_dim=8)
    assert emb_ok.shape == (2, 8) and bool(np.isfinite(emb_ok).all()), (
        f"valid signed int list failed: shape={emb_ok.shape}"
    )


def test_pass2_zero_noise_purifier_p2_2_timedelta64_uint64_and_fit_purged_pre1926() -> None:
    """P2-2: _validate_int64_array_strict blocks timedelta64, keeps uint64 ValueError."""
    with pytest.raises(TypeError, match="timedelta"):
        _validate_int64_array_strict(np.array([17, 18], dtype="timedelta64[ns]"), "ts")
    with pytest.raises(TypeError, match="datetime"):
        _validate_int64_array_strict(np.array([17, 18], dtype="datetime64[ns]"), "ts")
    with pytest.raises(TypeError, match="timedelta"):
        causal_hampel_mad_filter_fp64(
            np.ones(4, dtype=np.float64),
            timestamps_ns=np.array([0, 1, 2, 3], dtype="timedelta64[ns]"),
        )
    # Must preserve ValueError(match="uint64") contract for uint64 > INT64_MAX
    with pytest.raises(ValueError, match="uint64"):
        _validate_int64_array_strict(np.array([(1 << 63) + 5], dtype=np.uint64), "ts")

    # ZeroNoisePurifierPipelineV15.fit_purged forwards strict-bool allow_pre_1926
    rng = np.random.default_rng(7)
    n_t = 40
    feats = rng.standard_normal((n_t, 2))
    targets = rng.standard_normal(n_t)
    sess = np.arange(n_t, dtype=np.int64)
    ts_pre = np.array([EXPECTED_1850_NS + i * DAY_NS for i in range(n_t)], dtype=np.int64)
    aids = np.zeros(n_t, dtype=np.int64)
    pipe = ZeroNoisePurifierPipelineV15(
        gate_config=FeaturePurityGateConfig(
            dataset_era="dataset_1926",
            data_mode=DataMode.MODE_A_PRE2024,
            max_horizon_sessions=2,
            purge_gap_sessions=2,
            embargo_sessions=1,
        ),
        hampel_window=5,
    )
    with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
        pipe.fit_purged(
            feats,
            targets,
            sess,
            val_start_session=30,
            timestamps_ns=ts_pre,
            asset_ids=aids,
            allow_pre_1926=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="1926-01-01Z"):
        pipe.fit_purged(
            feats,
            targets,
            sess,
            val_start_session=30,
            timestamps_ns=ts_pre,
            asset_ids=aids,
            allow_pre_1926=False,
        )
    res_ok = pipe.fit_purged(
        feats,
        targets,
        sess,
        val_start_session=30,
        timestamps_ns=ts_pre,
        asset_ids=aids,
        allow_pre_1926=True,
    )
    assert (
        pipe.is_fitted
        and res_ok.is_clean_mask.shape == (2,)
        and res_ok.n_retained_train_sessions > 0
    ), f"fit_purged(allow_pre_1926=True) failed: fitted={pipe.is_fitted}"


def test_pass2_blackwell_wide_model_controller_all_9_knobs_and_mixed_api() -> None:
    """WideModelActivationAndVRAMController enforces & catches all 9 PyTorch 2.14 knobs cleanly."""
    snap = _snapshot_torch_precision_flags()
    prev_dt = torch.get_default_dtype()
    ctrl = WideModelActivationAndVRAMController("cpu", precision="fp32_strict")
    try:
        ctrl.enforce_strict_fp32(apply_env=False)
        status = ctrl.assert_strict_fp32_active()
        assert status["strict_fp32_verified"] is True, f"unexpected status: {status}"
        knobs = _read_fp32_precision_knobs()
        assert all(v == "ieee" for v in knobs.values()), f"expected all 9 ieee, got {knobs}"

        for label, node in _iter_torch_fp32_precision_nodes():
            if node is None:
                continue
            ctrl.enforce_strict_fp32(apply_env=False)
            node.fp32_precision = "tf32"
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                ctrl.assert_strict_fp32_active()
            ctrl.enforce_strict_fp32(apply_env=False)
            assert ctrl.assert_strict_fp32_active()["strict_fp32_verified"] is True, (
                f"controller failed to recover after {label}='tf32'"
            )

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                ctrl.assert_strict_fp32_active()

        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            ctrl.assert_strict_fp32_active()
    finally:
        torch.set_default_dtype(prev_dt)
        _restore_torch_precision_flags(snap)


def test_pass2_train_script_p2_3_narrow_module_not_found() -> None:
    """P2-3: _select_agc_params must narrow exception to target ModuleNotFoundError only."""
    script_p = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    tree = ast.parse(script_p.read_text(encoding="utf-8"))
    fn_nodes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_select_agc_params"
    ]
    assert len(fn_nodes) == 1, f"expected 1 _select_agc_params, found {len(fn_nodes)}"
    handlers = [n for n in ast.walk(fn_nodes[0]) if isinstance(n, ast.ExceptHandler)]
    assert len(handlers) == 1, (
        f"expected 1 except handler in _select_agc_params, got {len(handlers)}"
    )
    h = handlers[0]
    assert isinstance(h.type, ast.Name) and h.type.id == "ModuleNotFoundError", (
        f"expected narrow ModuleNotFoundError, got {ast.dump(h.type) if h.type else None}"
    )
    src_seg = ast.get_source_segment(script_p.read_text(encoding="utf-8"), h) or ""
    assert "mars_titan.v15.tier_b.intra_family_deep_coupling" in src_seg and "raise" in src_seg, (
        f"handler must re-raise transitive ModuleNotFoundError: {src_seg!r}"
    )


# ---------------------------------------------------------------------------
# 12. Pass 3 Audit Regression Suite (`P2-1`..`P2-5` + Sibling Hardening)
# ---------------------------------------------------------------------------


def test_pass3_p2_1_enforce_resets_sub_fp32_default_dtype_and_preserves_fp64() -> None:
    """P2-1: enforce_* resets bf16/fp16 default_dtype to fp32 while preserving fp64."""
    snap = _snapshot_torch_precision_flags()
    prev_dt = torch.get_default_dtype()
    ctrl = WideModelActivationAndVRAMController("cpu", precision="fp32_strict")
    try:
        for sub_dt in (torch.bfloat16, torch.float16):
            torch.set_default_dtype(sub_dt)
            cids.enforce_strict_ieee_fp32()
            assert torch.get_default_dtype() == torch.float32, (
                f"cids.enforce_strict_ieee_fp32 left {torch.get_default_dtype()}"
            )
            cids.assert_strict_ieee_fp32_runtime()

            torch.set_default_dtype(sub_dt)
            ctrl.enforce_strict_fp32(apply_env=False)
            assert torch.get_default_dtype() == torch.float32, (
                f"ctrl.enforce_strict_fp32 left {torch.get_default_dtype()}"
            )
            assert ctrl.assert_strict_fp32_active()["strict_fp32_verified"] is True, (
                "ctrl.assert_strict_fp32_active must succeed after enforce"
            )

            # Scoped context enforces fp32 inside and restores prior default_dtype on exit
            torch.set_default_dtype(sub_dt)
            with blackwell_precision_context(build_blackwell_profile("cpu")):
                assert torch.get_default_dtype() == torch.float32, (
                    "context must reset sub-FP32 default_dtype inside scope"
                )
            assert torch.get_default_dtype() == sub_dt, (
                f"context must restore {sub_dt}, got {torch.get_default_dtype()}"
            )

        # Preserve torch.float64 untouched
        torch.set_default_dtype(torch.float64)
        cids.enforce_strict_ieee_fp32()
        assert torch.get_default_dtype() == torch.float64, "cids clobbered float64 default_dtype"
        ctrl.enforce_strict_fp32(apply_env=False)
        assert torch.get_default_dtype() == torch.float64, "ctrl clobbered float64 default_dtype"
    finally:
        torch.set_default_dtype(prev_dt)
        _restore_torch_precision_flags(snap)


def test_pass3_p2_2_batched_grad_w_efdd_overflow_cancel_subnorm_and_nonfin() -> None:
    """P2-2: Batched grad_w reduces in un-clamped EFDD prior to final ldexp (0 NaN/cancel)."""
    # 1) +-1.5e308 cancelling overflow with residual +1.0 -> exact [sqrt(2), 0.0]
    x_ov = torch.tensor([[1.0, 0.0]] * 3, dtype=torch.float64)
    w_ov = torch.ones(2, dtype=torch.float64, requires_grad=True)
    g_ov = torch.tensor([[1.5e308, 0.0], [1.0, 0.0], [-1.5e308, 0.0]], dtype=torch.float64)
    cids._fp64_safe_rmsnorm(x_ov, w_ov, eps=0.0).backward(g_ov)
    assert w_ov.grad is not None, "missing w_ov.grad"
    assert abs(float(w_ov.grad[0].item()) - math.sqrt(2.0)) <= 1e-15, (
        f"overflow cancel grad_w[0]={w_ov.grad[0].item()!r}, expected sqrt(2)"
    )
    assert float(w_ov.grad[1].item()) == 0.0, f"expected 0.0, got {w_ov.grad[1].item()!r}"

    # 2) Pure +-1.5e308 exact zero
    w_ov2 = torch.ones(2, dtype=torch.float64, requires_grad=True)
    cids._fp64_safe_rmsnorm(
        torch.tensor([[1.0, 0.0]] * 2, dtype=torch.float64), w_ov2, eps=0.0
    ).backward(torch.tensor([[1.5e308, 0.0], [-1.5e308, 0.0]], dtype=torch.float64))
    assert w_ov2.grad is not None and w_ov2.grad.tolist() == [0.0, 0.0], (
        f"expected [0.0, 0.0], got {w_ov2.grad}"
    )

    # 3) Opposing finite batch cancellation ([1e20, 1, -1e20] and [1e8, 1e-10, -1e8])
    for big, small in ((1e20, 1.0), (1e8, 1e-10)):
        w_c = torch.ones(2, dtype=torch.float64, requires_grad=True)
        cids._fp64_safe_rmsnorm(
            torch.tensor([[1.0, 1.0]] * 3, dtype=torch.float64), w_c, eps=0.0
        ).backward(torch.tensor([[big, 0.0], [small, 0.0], [-big, 0.0]], dtype=torch.float64))
        assert w_c.grad is not None and abs(float(w_c.grad[0].item()) - small) <= small * 1e-15, (
            f"batch cancel ({big}, {small}): got {w_c.grad}"
        )

    # 4) 1000 sub-min-subnormal rows accumulating to representable subnormal
    n_rows = 1000
    x_sub = torch.tensor([[1e-200, 1.0]] * n_rows, dtype=torch.float64)
    w_sub = torch.ones(2, dtype=torch.float64, requires_grad=True)
    g_sub = torch.tensor([[1e-124, 0.0]] * n_rows, dtype=torch.float64)
    cids._fp64_safe_rmsnorm(x_sub, w_sub, eps=0.0).backward(g_sub)
    with localcontext() as dctx:
        dctx.prec = 200
        exp_sub = float(
            Decimal(n_rows)
            * Decimal.from_float(1e-200)
            * Decimal.from_float(1e-124)
            * Decimal(2).sqrt()
        )
    assert w_sub.grad is not None and abs(float(w_sub.grad[0].item()) - exp_sub) <= 1e-323, (
        f"subnormal batch grad_w[0]={w_sub.grad[0].item()!r}, expected {exp_sub!r}"
    )

    # 5) Mixed (+inf) + (-inf) across non-finite rows yields NaN (never silently cancelled)
    w_nf = torch.ones(2, dtype=torch.float64, requires_grad=True)
    cids._fp64_safe_rmsnorm(
        torch.tensor([[1.0, 1.0]] * 3, dtype=torch.float64), w_nf, eps=0.0
    ).backward(
        torch.tensor([[1.0, 0.0], [float("inf"), 0.0], [float("-inf"), 0.0]], dtype=torch.float64)
    )
    assert w_nf.grad is not None and math.isnan(float(w_nf.grad[0].item())), (
        f"(+inf)+(-inf) must give NaN, got {w_nf.grad}"
    )
    assert float(w_nf.grad[1].item()) == 0.0, f"clean col 1 must be 0.0, got {w_nf.grad}"


def test_pass3_p2_3_efdd_vl_limb_split_eliminates_intra_band_phantoms() -> None:
    """P2-3: Splitting 106-bit vl limbs eliminates intra-band truncation across gaps 1..50."""
    # Exact-zero dot(u, x) == 0 across gap = 1..50 (incl. scaled by 2**950)
    x_z = torch.tensor([1.0, 1.0, 1.0, 1.3, -1.3, 1.0], dtype=torch.float64, requires_grad=True)
    w_z = torch.ones(6, dtype=torch.float64)
    for gap in range(1, 51):
        x_t = x_z.detach().requires_grad_(True)
        scale = math.ldexp(1.0, gap)
        g_t = torch.tensor(
            [scale * 1.25, -scale * 0.75, -scale * 0.5, 1.7, 1.7, 0.0], dtype=torch.float64
        )
        cids._fp64_safe_rmsnorm(x_t, w_z, eps=0.0).backward(g_t)
        assert x_t.grad is not None and float(x_t.grad[5].item()) == 0.0, (
            f"gap={gap}: phantom grad_x[5]={x_t.grad[5].item()!r}, expected exact 0.0"
        )

    # Scaled by 2**950
    x_big = x_z.detach().requires_grad_(True)
    s950 = math.ldexp(1.0, 950)
    s987 = math.ldexp(1.0, 987)
    g_big = torch.tensor(
        [s987 * 1.25, -s987 * 0.75, -s987 * 0.5, 1.7 * s950, 1.7 * s950, 0.0],
        dtype=torch.float64,
    )
    cids._fp64_safe_rmsnorm(x_big, w_z, eps=0.0).backward(g_big)
    assert x_big.grad is not None and float(x_big.grad[5].item()) == 0.0, (
        f"2**950 scaled phantom grad_x[5]={x_big.grad[5].item()!r}"
    )

    # Wrong-sign repro with g[5] = 2**-75 (gap=35..38)
    w_s = [1.0, 1.0, 1.0, 1.7, 1.7, 1.0]
    for gap in (35, 36, 37, 38):
        xv = [1.0, 1.0, 1.0, 1.3, -1.3, 1.0]
        sc = math.ldexp(1.0, gap)
        gv = [sc * 1.25, -sc * 0.75, -sc * 0.5, 1.0, 1.0, math.ldexp(1.0, -75)]
        xt = torch.tensor(xv, dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(w_s, dtype=torch.float64, requires_grad=True)
        cids._fp64_safe_rmsnorm(xt, wt, eps=0.0).backward(torch.tensor(gv, dtype=torch.float64))
        _, egx, _ = _decimal_rmsnorm_oracle_800(xv, w_s, gv, 0.0)
        assert xt.grad is not None, "missing xt.grad"
        _assert_fp64_matches_decimal(f"p2_3_gap{gap}.gx", xt.grad.tolist(), egx, rel_tol=1e-15)

    # 32x ratio repro (gap = 1..50)
    xv5 = [1.0] * 5
    wv5 = [1.0, 1.0 + math.ldexp(1.0, -52), 1.0, 1.0, 1.0]
    for gap in (1, 5, 12, 24, 36, 37, 50):
        sc = math.ldexp(1.0, gap)
        gv5 = [sc, 1.0 + math.ldexp(1.0, -52), -(1.0 + math.ldexp(1.0, -51)), -sc, 0.0]
        xt5 = torch.tensor(xv5, dtype=torch.float64, requires_grad=True)
        wt5 = torch.tensor(wv5, dtype=torch.float64, requires_grad=True)
        cids._fp64_safe_rmsnorm(xt5, wt5, eps=0.0).backward(torch.tensor(gv5, dtype=torch.float64))
        _, egx5, _ = _decimal_rmsnorm_oracle_800(xv5, wv5, gv5, 0.0)
        assert xt5.grad is not None, "missing xt5.grad"
        _assert_fp64_matches_decimal(f"p2_3_32x_g{gap}.gx", xt5.grad.tolist(), egx5, rel_tol=1e-15)


def test_pass3_p2_4_direct_empty_last_dim_and_autograd_guard_non_tensor() -> None:
    """P2-4: Direct _FP64SafeRMSNormFn.apply handles (2, 0)/(0, 4); guard checks type first."""
    for shape_x, shape_w in (((2, 0), (0,)), ((0, 4), (4,)), ((0, 0), (0,))):
        x_e = torch.empty(shape_x, dtype=torch.float64, requires_grad=True)
        w_e = torch.empty(shape_w, dtype=torch.float64, requires_grad=True)
        y_e = cids._FP64SafeRMSNormFn.apply(x_e, w_e, 1e-6)
        assert isinstance(y_e, torch.Tensor) and tuple(y_e.shape) == shape_x, (
            f"unexpected empty output shape: {y_e}"
        )
        y_e.sum().backward()
        assert x_e.grad is not None and tuple(x_e.grad.shape) == shape_x, (
            f"bad x.grad shape for {shape_x}"
        )
        assert w_e.grad is not None and tuple(w_e.grad.shape) == shape_w, (
            f"bad w.grad shape for {shape_w}"
        )

    class _DummyGuardCtx:
        module_ref = None

    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        cids._StrictIEEEFP32AutogradGuard.backward(_DummyGuardCtx(), "bad")  # type: ignore[arg-type]


def test_pass3_p2_5_userlist_deque_maskedarray_and_cyclic_rejection() -> None:
    """P2-5: UserList, deque, np.ma.MaskedArray, and cyclic sequences rejected across validators."""
    base_close = 1_609_794_000_000_000_000
    ts = np.array([base_close + i * DAY_NS for i in range(6)], dtype=np.int64)
    rets = np.zeros((6, 3), dtype=np.float64)
    common: dict[str, Any] = dict(
        panel_ts_ns=ts,
        panel_returns=rets,
        context_indices=[3],
        context_window=2,
        market_id=MarketId.US,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        horizon_slots=("H_1D",),
    )

    for bad_cols, pat in (
        (UserList([True, 0]), "signed integer"),
        (deque([True, 0]), "signed integer"),
        (np.ma.array([0, 1], mask=[True, False]), "MaskedArray"),
    ):
        with pytest.raises(TypeError, match=pat):
            _preflight_panel_request(
                **common,
                asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
                _asset_col_indices=bad_cols,  # type: ignore[arg-type]
            )

    cyc_ul: UserList[Any] = UserList()
    cyc_ul.append(cyc_ul)
    with pytest.raises(ValueError, match="cyclic"):
        _preflight_panel_request(
            **common,
            asset_fm8_partition_ids=np.array([17, 17], dtype=np.int64),
            _asset_col_indices=cyc_ul,  # type: ignore[arg-type]
        )

    # GBDT hash_leaf_indices_to_embedding
    for bad_lids, pat in (
        (UserList([[True, 1]]), "bool"),
        (deque([[True, 1]]), "bool"),
        (np.ma.array([[1, 2]], mask=[[True, False]]), "MaskedArray"),
    ):
        with pytest.raises(TypeError, match=pat):
            hash_leaf_indices_to_embedding(bad_lids, embed_dim=8)  # type: ignore[arg-type]

    # Shared non-cyclic DAG row reference must still succeed cleanly
    shared_row = [1, 2]
    dag_rows: Any = [shared_row, shared_row]
    emb_dag = hash_leaf_indices_to_embedding(dag_rows, embed_dim=8)
    assert emb_dag.shape == (2, 8) and bool(np.array_equal(emb_dag[0], emb_dag[1])), (
        "shared DAG row reference must be accepted cleanly"
    )
    with pytest.raises(ValueError, match="cyclic"):
        hash_leaf_indices_to_embedding(cyc_ul, embed_dim=8)  # type: ignore[arg-type]

    # zero_noise_purifier._validate_int64_array_strict
    for bad_ts, pat in (
        (UserList([True, 1]), "bool"),
        (deque([True, 1]), "bool"),
        (np.ma.array([1, 2], mask=[True, False]), "MaskedArray"),
    ):
        with pytest.raises(TypeError, match=pat):
            _validate_int64_array_strict(bad_ts, "ts")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cyclic"):
        _validate_int64_array_strict(cyc_ul, "ts")  # type: ignore[arg-type]

    # purged_scaler_v15 sibling _valid_ts_mask
    for bad_ps, pat in (
        (UserList([True, 0]), "bool|integer"),
        (deque([True, 0]), "bool|integer"),
        (np.ma.array([0, DAY_NS], mask=[True, False]), "MaskedArray"),
    ):
        with pytest.raises(TypeError, match=pat):
            _valid_ts_mask(bad_ps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cyclic"):
        _valid_ts_mask(cyc_ul)  # type: ignore[arg-type]

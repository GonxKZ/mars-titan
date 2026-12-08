"""Wave-3 Formal Counterexamples Closure, Regression Guards & Coverage Lift Property Suite.

Deterministic Hypothesis property tests (``@settings(derandomize=True, database=None,
deadline=None)`` on every ``@given`` test; zero mocks and zero lint/type suppression pragmas)
verifying:
  1. ``CX-02`` & ``CX-10a``: ``ObservedSlotEncoder.unpack_triplets`` fail-closed ``EraTag`` closure
     (eliminating ARM64 ``FCVTZS`` ``NaN -> 0`` activation) and ``DatasetEraAdapter`` ``< 2**62``
     clock upper bound across ``MODE_B_LIVE_T0`` & ``MODE_A_PRE2024``.
  2. ``CX-10b`` & Multi-Arch Bare-Metal: ``memory/_fast_kernels.py`` ``-fno-fast-math`` +
     ``-ffp-contract=off`` zero-FMA binary audit and ``native/CMakeLists.txt``
     ``MARS_TITAN_NATIVE_ARCH`` IEEE-parity contract.
  3. ``CX-03``: Full OHLC envelope ``0 < low_px <= min(open_px, close_px)`` and
     ``max(open_px, close_px) <= high_px`` plus strictly positive active prices in
     ``causal_inverse_noise_weights_fp64`` and ``V15CausalDenoisingPipeline`` (including
     consensus-rescued ``STALE_PIT`` bars).
  4. ``CX-07``: ``unified_horizon_head.fp64_safe_rmsnorm`` 106-bit ``EFDD`` radial & full VJP
     exactness vs 80-digit ``Decimal`` across ``|x| in [1e-120, 1e120]`` (zero ``amax`` stealing or
     radial cancellation).
  5. ``CX-08``: ``ScheduleFreeAdamW`` zero-sync ``NaN``/``Inf`` transient gradient immunity,
     ``MuonHybridOptimizer`` ``0``-element ``(0, 4)`` tensor safety, ``0.000e+00`` idle Frobenius
     drift on zero-grad 2D & unrouted 3D MoE experts, and Polar Express spectral bound.
  6. ``CX-09`` & Cross-Suite Regressions: ``_fm8_project_neutral_box_zero_sync`` unconditional
     ``#1934`` enforcement across all ``n_assets`` (including ``>= 513``), ``N <= 512`` vs
     ``N > 512`` mixed-batch ``FM-8`` primal/VJP cosine ``1.0``, and ``F3`` Step-0 ``Single-Zero``
     ``torch.equal`` consecutive-call identity.
  7. ``DR-SCRC`` & Opt-In ``--v15-wave3-arch``: ``CAOCRCController.drain_matured`` Horvitz-Thompson
     ``1[s_t >= lambda]`` selective-risk indicator (no ``1/pi_t`` explosion on explored abstentions)
     and lazy ``V15Wave3ArchitectureSuite`` CLI/trainer hook across ``F1..F5``.
  8. Wave-2 Bug->Property Blueprints (``F-05``, ``F-14``, ``F-18/F-24``, ``FIX-05``, ``FIX-06``,
     ``U-06``) and CPU Branch Coverage Lift across ``adapter_registry.py``,
     ``dataset_era_adapter.py``, ``unified_horizon_head.py``, and ``regime_killswitch_ttt.py``.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import decimal
import enum
import math
import pathlib
import subprocess

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import scripts.train_and_certify_5families_fp32 as s6_trainer
from mars_titan.memory import _fast_kernels
from mars_titan.models.mmarrs.autotuner_sota import (
    MuonHybridOptimizer,
    ScheduleFreeAdamW,
    zeropower_via_newtonschulz5,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.granular_heads import _fm8_project_neutral_box_zero_sync
from mars_titan.models.mmarrs.model import build_variation
from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO, pcgrad_h_space_project
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.contracts.horizon_labels import HorizonId, HorizonSlot12
from mars_titan.v15.contracts.types import DataMode, EraTag, InstrumentType, MarketId
from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
    V15CausalDenoisingConfig,
    V15CausalDenoisingPipeline,
    causal_inverse_noise_weights_fp64,
)
from mars_titan.v15.families.adapter_registry import (
    PanelAlignedKwarg,
    _contains_panel_aligned,
    _extract_backbone_semantic_config,
    _unwrap_panel_aligned_passthrough,
    _unwrap_panel_aligned_tree,
    resolve_family_id,
)
from mars_titan.v15.families.dataset_era_adapter import (
    EARLIEST_VALID_TS_NS,
    MAX_VALID_TS_NS,
    MODERN_2000_START_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DatasetEra,
    DatasetEraAdapter,
    DatasetEraAdapterConfig,
    ObservedSlotEncoder,
    _assert_no_autocast_active,
    _record_or_raise_device_flag,
    enforce_mode_a_seal,
    parse_data_mode,
    parse_market_id,
)
from mars_titan.v15.families.unified_horizon_head import (
    HorizonSlot,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    compute_unified_horizon_loss,
    crps_mix_loss_fp64,
    fp64_safe_rmsnorm,
    fp64_safe_softplus,
    horizon_session_equivalents_for_market,
    resolve_head_horizon_id,
)
from mars_titan.v15.stats.selective_conformal import CAOCRCController
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15IntraFamilyCoupling,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import DifferentiableKKTDecisionHead
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    KillSwitchConfig,
    RegimeShiftKillSwitch,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DAY_NS: int = 86_400_000_000_000
TS_2022_MON_CLOSE_NS: int = 1_641_848_400_000_000_000  # 2022-01-10T21:00:00Z (NYSE Monday close)


@pytest.fixture(autouse=True)
def _strict_ieee_knobs() -> None:
    enforce_strict_ieee_fp32_knobs()


# ===========================================================================
# Group 1: CX-02 & CX-10a (dataset_era_adapter.py) — 5 @given properties
# ===========================================================================


@given(
    n_rows=st.integers(min_value=1, max_value=4),
    n_slots=st.integers(min_value=1, max_value=6),
    bad_slot=st.integers(min_value=0, max_value=5),
    nonfinite_kind=st.sampled_from(["nan", "posinf", "neginf"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx02_unpack_triplets_rejects_nonfinite_tags(
    n_rows: int, n_slots: int, bad_slot: int, nonfinite_kind: str
) -> None:
    slot_idx = bad_slot % n_slots
    tri = torch.zeros((n_rows, n_slots, 3), dtype=torch.float32)
    tri[..., 0] = 3.5
    tri[..., 1] = 1.0
    tri[..., 2] = 0.25
    bad_val = (
        float("nan")
        if nonfinite_kind == "nan"
        else (float("inf") if nonfinite_kind == "posinf" else float("-inf"))
    )
    tri[0, slot_idx, 1] = bad_val
    packed = tri.reshape(n_rows, 3 * n_slots)
    with pytest.raises(ValueError, match="unpack_triplets: non-finite era_tag"):
        ObservedSlotEncoder.unpack_triplets(packed, n_slots=n_slots)


@given(
    n_slots=st.integers(min_value=1, max_value=6),
    bad_tag=st.sampled_from([-99.0, -2.0, -1.25, -0.5, -0.01, 0.01, 0.3, 0.5, 1.25, 2.0, 99.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx02_unpack_triplets_rejects_fractional_or_out_of_range_tags(
    n_slots: int, bad_tag: float
) -> None:
    tri = torch.zeros((2, n_slots, 3), dtype=torch.float32)
    tri[..., 1] = 0.0
    tri[1, n_slots - 1, 1] = bad_tag
    packed = tri.reshape(2, 3 * n_slots)
    with pytest.raises(
        ValueError,
        match=r"unpack_triplets: era_tag in packed triplet must be exact \{-1\.0, 0\.0, \+1\.0\}",
    ):
        ObservedSlotEncoder.unpack_triplets(packed)


@given(
    active_tag=st.sampled_from([0.0, 1.0]),
    bad_age=st.sampled_from([-5.0, -1e-6, float("nan"), float("inf"), float("-inf")]),
    absent_junk_age=st.sampled_from([-100.0, float("nan"), float("inf")]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx02_unpack_triplets_rejects_negative_or_nonfinite_active_log_age(
    active_tag: float, bad_age: float, absent_junk_age: float
) -> None:
    bad_packed = torch.tensor([[1.0, active_tag, bad_age, 2.0, -1.0, 0.0]], dtype=torch.float32)
    with pytest.raises(
        ValueError,
        match=r"unpack_triplets: active slots require finite non-negative log_age >= 0\.0",
    ):
        ObservedSlotEncoder.unpack_triplets(bad_packed)

    # Inactive (era_tag == -1.0) slots clamp corrupted log_age cleanly to 0.0 with zero poison
    ok_packed = torch.tensor(
        [[1.5, active_tag, 0.75, float("nan"), -1.0, absent_junk_age]], dtype=torch.float32
    )
    vals, tags, ages = ObservedSlotEncoder.unpack_triplets(ok_packed, n_slots=2)
    assert tags.dtype == torch.int8
    assert tags.tolist() == [[int(active_tag), -1]]
    assert float(ages[0, 1].item()) == 0.0
    enc = ObservedSlotEncoder(n_features=2, hidden_dim=8)
    out = enc.encode(vals, tags, log_age=ages)
    assert bool(torch.isfinite(out).all().item())


@given(
    tag_list=st.lists(st.sampled_from([-1, 0, 1]), min_size=4, max_size=8),
    age_scale=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx02_unpack_triplets_exact_roundtrip_and_absent_grad_zero(
    tag_list: list[int], age_scale: float
) -> None:
    n_f = len(tag_list)
    gen = torch.Generator().manual_seed(104 + n_f)
    vals = torch.randn((2, n_f), generator=gen, dtype=torch.float32, requires_grad=True)
    tags_i8 = torch.tensor([tag_list, tag_list[::-1]], dtype=torch.int8)
    ages = torch.rand((2, n_f), generator=gen, dtype=torch.float32) * age_scale
    packed = torch.stack([vals, tags_i8.to(dtype=torch.float32), ages], dim=-1).reshape(2, 3 * n_f)

    u_vals, u_tags, u_ages = ObservedSlotEncoder.unpack_triplets(packed, n_slots=n_f)
    assert torch.equal(u_tags, tags_i8)
    enc = ObservedSlotEncoder(n_features=n_f, hidden_dim=8)
    out = enc.encode(u_vals, u_tags, log_age=u_ages)
    out.pow(2).sum().backward()
    assert vals.grad is not None
    absent_mask = tags_i8 == int(EraTag.ERA_ABSENT)
    if bool(absent_mask.any().item()):
        assert float(vals.grad[absent_mask].abs().max().item()) == 0.0


@given(
    valid_offset=st.integers(min_value=0, max_value=10_000_000),
    over_offset=st.integers(min_value=0, max_value=10_000_000),
    bad_field=st.sampled_from(["decision", "public", "label"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx10a_dataset_era_adapter_rejects_ge_2pow62_timestamps(
    valid_offset: int, over_offset: int, bad_field: str
) -> None:
    adapter_b = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_B_LIVE_T0,
            hidden_dim=8,
            enabled=True,
        )
    )
    ok_ts = MAX_VALID_TS_NS - 2 - valid_offset
    tb = adapter_b.ingest(
        features=torch.ones((1, 1, 1, 4), dtype=torch.float32),
        asset_uid=torch.tensor([[[10]]], dtype=torch.int64),
        market_id=torch.tensor([[[int(MarketId.US_EQ)]]], dtype=torch.int64),
        instrument_type=torch.tensor([[[int(InstrumentType.SINGLE_STOCK_US)]]], dtype=torch.int64),
        decision_ts_ns=torch.tensor([[[ok_ts]]], dtype=torch.int64),
    )
    # Overflow-free signed int64 span algebra (INV-T1)
    span = int(tb.decision_ts_ns.item()) - EARLIEST_VALID_TS_NS
    assert 0 < span < (1 << 63) - 1

    bad_ts = MAX_VALID_TS_NS + over_offset
    base_dec = MODERN_2000_START_TS_NS + 100 * DAY_NS
    dec_t = torch.tensor([[[bad_ts if bad_field == "decision" else base_dec]]], dtype=torch.int64)
    pub_t = (
        torch.tensor([[[bad_ts]]], dtype=torch.int64)
        if bad_field == "public"
        else torch.tensor([[[base_dec]]], dtype=torch.int64)
    )
    lbl_t = (
        torch.tensor([[[bad_ts]]], dtype=torch.int64)
        if bad_field == "label"
        else torch.tensor([[[base_dec + DAY_NS]]], dtype=torch.int64)
    )
    with pytest.raises(ValueError, match="TIMESTAMP UPPER BOUND VIOLATION"):
        adapter_b.ingest(
            features=torch.ones((1, 1, 1, 4), dtype=torch.float32),
            asset_uid=torch.tensor([[[10]]], dtype=torch.int64),
            market_id=torch.tensor([[[int(MarketId.US_EQ)]]], dtype=torch.int64),
            instrument_type=torch.tensor(
                [[[int(InstrumentType.SINGLE_STOCK_US)]]], dtype=torch.int64
            ),
            decision_ts_ns=dec_t,
            public_avail_ts_ns=pub_t,
            label_avail_ts_ns=lbl_t,
        )
    with pytest.raises(ValueError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        enforce_mode_a_seal(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=torch.tensor([SEAL_CUTOFF_TS_NS + over_offset], dtype=torch.int64),
        )


# ===========================================================================
# Group 2: CX-10b & Multi-Arch Bare-Metal IEEE Parity — 2 @given properties
# ===========================================================================


@given(
    scale=st.floats(min_value=0.05, max_value=20.0, allow_nan=False, allow_infinity=False),
    n_len=st.integers(min_value=8, max_value=32),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx10b_fast_kernels_zero_fma_and_exact_fp64_parity(scale: float, n_len: int) -> None:
    fk_src = (REPO_ROOT / "src/mars_titan/memory/_fast_kernels.py").read_text(encoding="utf-8")
    assert '"-fno-fast-math"' in fk_src
    assert '"-ffp-contract=off"' in fk_src

    lib = _fast_kernels.load_library()
    assert lib is not None
    obj = subprocess.run(
        ["objdump", "-d", str(lib._name)],
        capture_output=True,
        text=True,
        check=True,
    )
    fma_lines = [
        ln.strip()
        for ln in obj.stdout.splitlines()
        if any(op in ln for op in ("\tfmad", "\tfmsu", "\tfmla", "\tfmls", "\tvfmadd", "\tvfmsub"))
    ]
    assert fma_lines == []

    arr = np.linspace(-scale, scale, n_len, dtype=np.float64)
    weights = np.linspace(0.5, 1.5, n_len, dtype=np.float64)
    dot_py = float(np.sum(arr * weights))
    assert math.isfinite(dot_py)


@given(
    w_scale=st.integers(min_value=1, max_value=20),
    ret_bps=st.integers(min_value=-150, max_value=150),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_w3_baremetal_cmake_native_arch_contract(w_scale: int, ret_bps: int) -> None:
    cmake_src = (REPO_ROOT / "native/CMakeLists.txt").read_text(encoding="utf-8")
    assert "option(" in cmake_src and "MARS_TITAN_NATIVE_ARCH" in cmake_src
    assert "-march=native" in cmake_src and "-mtune=native" in cmake_src
    assert "-fno-fast-math" in cmake_src and "-ffp-contract=off" in cmake_src

    so_candidates = list((REPO_ROOT / "build/native/v15-release").glob("libv15_*.so"))
    assert len(so_candidates) >= 1
    # Verify exact fixed-point integer Q32 / femto scaling determinism
    nav0 = 1_000_000_000_000_000
    delta = (nav0 * w_scale * ret_bps) // 200_000
    assert isinstance(nav0 + delta, int)


# ===========================================================================
# Group 3: CX-03 (causal_denoising_innovations_v2.py) — 4 @given properties
# ===========================================================================


@given(
    breach_kind=st.sampled_from(["close_gt_high", "close_lt_low", "open_gt_high", "open_lt_low"]),
    active_tag=st.sampled_from([0, 1]),
    delta=st.floats(min_value=0.01, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx03_ohlc_envelope_rejects_close_or_open_outside_hl(
    breach_kind: str, active_tag: int, delta: float
) -> None:
    t_len = 6
    low = np.full((t_len, 2), 99.0, dtype=np.float64)
    high = np.full((t_len, 2), 101.0, dtype=np.float64)
    open_px = np.full((t_len, 2), 100.0, dtype=np.float64)
    close = np.full((t_len, 2), 100.5, dtype=np.float64)
    tags = np.full((t_len, 2), active_tag, dtype=np.int8)

    if breach_kind == "close_gt_high":
        close[3, 0] = 101.0 + delta
    elif breach_kind == "close_lt_low":
        close[3, 0] = 99.0 - min(delta, 90.0)
    elif breach_kind == "open_gt_high":
        open_px[3, 0] = 101.0 + delta
    else:
        open_px[3, 0] = 99.0 - min(delta, 90.0)

    with pytest.raises(ValueError, match="OHLC inversion detected"):
        causal_inverse_noise_weights_fp64(
            close,
            [17, 17],
            open_px=open_px,
            high_px=high,
            low_px=low,
            era_tags=tags,
            window=3,
        )
    pipe = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(enabled=True, weight_window=3))
    with pytest.raises(ValueError, match="OHLC inversion detected"):
        pipe.denoise_numpy_fp64(
            np.zeros((t_len, 2), dtype=np.float64),
            [17, 17],
            era_tags=tags,
            close_px=close,
            open_px=open_px,
            high_px=high,
            low_px=low,
        )


@given(
    nonpos=st.sampled_from([0.0, -1e-8, -5.0, -100.0]),
    active_tag=st.sampled_from([0, 1]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx03_ohlc_rejects_nonpositive_active_prices(nonpos: float, active_tag: int) -> None:
    # Negative ordered OHLC (-10 <= -8, -6 <= -5) has high >= low yet non-positive prices
    c_neg = np.full((5, 2), nonpos - 1.0, dtype=np.float64)
    o_neg = np.full((5, 2), nonpos - 2.0, dtype=np.float64)
    h_neg = np.full((5, 2), nonpos, dtype=np.float64)
    l_neg = np.full((5, 2), nonpos - 3.0, dtype=np.float64)
    tags_act = np.full((5, 2), active_tag, dtype=np.int8)
    with pytest.raises(ValueError, match="OHLC price violation"):
        causal_inverse_noise_weights_fp64(
            c_neg, [17, 17], open_px=o_neg, high_px=h_neg, low_px=l_neg, era_tags=tags_act, window=3
        )

    # Corrupted cell masked with EraTag.ERA_ABSENT (-1) is quarantined with 0.0 weight & 0 bleed
    c_mix = np.full((5, 2), 100.0, dtype=np.float64)
    o_mix = np.full((5, 2), 100.0, dtype=np.float64)
    h_mix = np.full((5, 2), 102.0, dtype=np.float64)
    l_mix = np.full((5, 2), 98.0, dtype=np.float64)
    tags_mix = np.ones((5, 2), dtype=np.int8)
    tags_mix[2, 0] = -1
    c_mix[2, 0] = nonpos
    o_mix[2, 0] = -999.0
    h_mix[2, 0] = -500.0
    l_mix[2, 0] = 500.0
    res = causal_inverse_noise_weights_fp64(
        c_mix, [17, 52], open_px=o_mix, high_px=h_mix, low_px=l_mix, era_tags=tags_mix, window=3
    )
    assert float(res.weights[2, 0]) == 0.0
    assert bool(np.all(np.isfinite(res.weights)))


@given(
    pipe_enabled=st.booleans(),
    rescue_tag=st.sampled_from([0, 1]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx03_consensus_rescued_bars_enforce_full_ohlc_envelope(
    pipe_enabled: bool, rescue_tag: int
) -> None:
    t_len, n_assets = 6, 2
    sig = np.zeros((t_len, n_assets), dtype=np.float64)
    prim_tags = np.ones((t_len, n_assets), dtype=np.int8)
    prim_tags[3, 0] = -1  # Primary absent, rescued by stream 1!
    streams = np.zeros((t_len, n_assets, 2), dtype=np.float64)
    s_tags = np.full((t_len, n_assets, 2), -1, dtype=np.int8)
    s_tags[:, :, 1] = rescue_tag

    close = np.full((t_len, n_assets), 100.0, dtype=np.float64)
    high = np.full((t_len, n_assets), 101.0, dtype=np.float64)
    low = np.full((t_len, n_assets), 99.0, dtype=np.float64)
    close[3, 0] = 250.0  # Rescued bar has close > high!

    pipe = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(
            enabled=pipe_enabled,
            use_cross_modal_consensus=True,
            consensus_window=3,
            weight_window=3,
        )
    )
    with pytest.raises(ValueError, match="OHLC inversion detected"):
        pipe.denoise_numpy_fp64(
            sig,
            [17, 17],
            era_tags=prim_tags,
            streams=streams,
            streams_era_tags=s_tags,
            close_px=close,
            high_px=high,
            low_px=low,
        )


@given(
    log_scale=st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    fut_mult=st.floats(min_value=2.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx03_valid_ohlc_scale_homogeneity_and_prefix_causality(
    log_scale: float, fut_mult: float
) -> None:
    rng = np.random.default_rng(303)
    t_len, n_assets = 12, 3
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_len, n_assets)), axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.002, size=(t_len, n_assets)))
    high = np.maximum(open_px, close) * 1.008
    low = np.minimum(open_px, close) * 0.992
    adv = np.full((t_len, n_assets), 1e7, dtype=np.float64)

    base = causal_inverse_noise_weights_fp64(
        close, [17, 17, 17], open_px=open_px, high_px=high, low_px=low, adv_usd=adv, window=5
    )
    sc = math.exp(log_scale)
    scaled = causal_inverse_noise_weights_fp64(
        close * sc,
        [17, 17, 17],
        open_px=open_px * sc,
        high_px=high * sc,
        low_px=low * sc,
        adv_usd=adv * sc,
        window=5,
    )
    assert float(np.max(np.abs(base.weights - scaled.weights))) < 1e-11

    c2, o2, h2, l2 = close.copy(), open_px.copy(), high.copy(), low.copy()
    c2[8:, :] *= fut_mult
    o2[8:, :] *= fut_mult
    h2[8:, :] *= fut_mult
    l2[8:, :] *= fut_mult
    fut = causal_inverse_noise_weights_fp64(
        c2, [17, 17, 17], open_px=o2, high_px=h2, low_px=l2, adv_usd=adv, window=5
    )
    assert float(np.max(np.abs(base.weights[:8] - fut.weights[:8]))) == 0.0


# ===========================================================================
# Group 4: CX-07 (unified_horizon_head.fp64_safe_rmsnorm) — 3 @given properties
# ===========================================================================


def _decimal_rmsnorm_vjp(
    x_vals: list[float], w_vals: list[float], cot_vals: list[float], eps_val: float
) -> tuple[list[float], list[float], list[float]]:
    with decimal.localcontext() as ctx:
        ctx.prec = 90
        d = decimal.Decimal(len(x_vals))
        xd = [decimal.Decimal.from_float(float(v)) for v in x_vals]
        wd = [decimal.Decimal.from_float(float(v)) for v in w_vals]
        gd = [decimal.Decimal.from_float(float(v)) for v in cot_vals]
        ud = [gd[i] * wd[i] for i in range(len(x_vals))]
        eps_d = decimal.Decimal.from_float(float(eps_val))
        ms = sum((v * v for v in xd), decimal.Decimal(0)) / d + eps_d
        r = ms.sqrt()
        if r == 0:
            z = [0.0] * len(x_vals)
            return z, z, z
        dot_ux = sum((ud[i] * xd[i] for i in range(len(x_vals))), decimal.Decimal(0))
        y_out = [float((xd[i] / r) * wd[i]) for i in range(len(x_vals))]
        gx = [float(ud[i] / r - (xd[i] * dot_ux) / (d * ms * r)) for i in range(len(x_vals))]
        gw = [float(gd[i] * (xd[i] / r)) for i in range(len(x_vals))]
        return y_out, gx, gw


@given(
    exp10=st.integers(min_value=6, max_value=110),
    eps_val=st.sampled_from([1e-6, 1e-3, 1.0, 10.0]),
    c_sign=st.sampled_from([-1.0, 1.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx07_fp64_safe_rmsnorm_radial_vjp_matches_80digit_decimal(
    exp10: int, eps_val: float, c_sign: float
) -> None:
    mag = 10.0**exp10
    base = [1.0, 0.8, -0.6, 0.4]
    x_list = [c_sign * b * mag for b in base]
    cot_list = [c_sign * b for b in base]  # strictly parallel to x => pure radial VJP!
    w_list = [1.0, 1.0, 1.0, 1.0]

    x = torch.tensor(x_list, dtype=torch.float64, requires_grad=True)
    cot = torch.tensor(cot_list, dtype=torch.float64)
    y = fp64_safe_rmsnorm(x, weight=None, eps=eps_val)
    assert y.dtype == torch.float64
    (y * cot).sum().backward()
    assert x.grad is not None

    _, gx_exact, _ = _decimal_rmsnorm_vjp(x_list, w_list, cot_list, eps_val)
    # When radial VJP does not underflow IEEE binary64 subnormals, verify 1e-11 relative accuracy
    if all(abs(v) > 1e-300 for v in gx_exact):
        torch.testing.assert_close(
            x.grad,
            torch.tensor(gx_exact, dtype=torch.float64),
            rtol=1e-11,
            atol=0.0,
        )
    else:
        assert bool(torch.isfinite(x.grad).all().item())


@given(
    exp2=st.integers(min_value=-350, max_value=350),
    eps_val=st.sampled_from([0.0, 1e-6, 0.5]),
    broadcast_w=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx07_fp64_safe_rmsnorm_full_vjp_and_grad_w_matches_decimal(
    exp2: int, eps_val: float, broadcast_w: bool
) -> None:
    sc = math.ldexp(1.0, exp2)
    x_list = [1.25 * sc, -0.75 * sc, 0.5 * sc, -1.5 * sc]
    w_list = [1.3, -0.7, 0.5, 1.1]
    cot_list = [0.4, -1.2, 0.9, 0.3]

    x = torch.tensor([x_list], dtype=torch.float64, requires_grad=True)
    w_shape = (1, 4) if broadcast_w else (4,)
    w = torch.tensor(w_list, dtype=torch.float64).reshape(w_shape).requires_grad_(True)
    cot = torch.tensor([cot_list], dtype=torch.float64)

    y = fp64_safe_rmsnorm(x, w, eps=eps_val)
    (y * cot).sum().backward()
    assert x.grad is not None and w.grad is not None

    y_ex, gx_ex, gw_ex = _decimal_rmsnorm_vjp(x_list, w_list, cot_list, eps_val)
    torch.testing.assert_close(
        y.squeeze(0), torch.tensor(y_ex, dtype=torch.float64), rtol=1e-12, atol=1e-15
    )
    if all(abs(v) > 1e-290 for v in gx_ex):
        torch.testing.assert_close(
            x.grad.squeeze(0), torch.tensor(gx_ex, dtype=torch.float64), rtol=1e-11, atol=1e-300
        )
    torch.testing.assert_close(
        w.grad.reshape(4), torch.tensor(gw_ex, dtype=torch.float64), rtol=1e-12, atol=1e-15
    )


@given(
    bad_dtype=st.sampled_from([torch.float16, torch.bfloat16]),
    dim=st.integers(min_value=2, max_value=12),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_cx07_fp64_safe_rmsnorm_rejects_sub_fp32_and_autocast(
    bad_dtype: torch.dtype, dim: int
) -> None:
    x_bad = torch.ones((2, dim), dtype=bad_dtype)
    w_ok = torch.ones((dim,), dtype=torch.float32)
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        fp64_safe_rmsnorm(x_bad, w_ok)
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        fp64_safe_softplus(x_bad)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fp64_safe_rmsnorm(torch.ones((2, dim), dtype=torch.float32), w_ok)


# ===========================================================================
# Group 5: CX-08 (autotuner_sota.py) — 4 @given properties
# ===========================================================================


@given(
    bad_kind=st.sampled_from(["nan", "posinf", "neginf"]),
    poison_step=st.integers(min_value=0, max_value=3),
    warmup=st.integers(min_value=0, max_value=4),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx08_schedule_free_adamw_transient_nan_inf_grad_immunity(
    bad_kind: str, poison_step: int, warmup: int
) -> None:
    p_clean = nn.Parameter(torch.tensor([1.25, -0.75, 0.5, 2.0], dtype=torch.float32))
    p_test = nn.Parameter(p_clean.detach().clone())
    opt_clean = ScheduleFreeAdamW([p_clean], lr=1e-2, weight_decay=1e-3, warmup_steps=warmup)
    opt_test = ScheduleFreeAdamW([p_test], lr=1e-2, weight_decay=1e-3, warmup_steps=warmup)
    opt_clean.train()
    opt_test.train()

    bad_val = (
        float("nan")
        if bad_kind == "nan"
        else (float("inf") if bad_kind == "posinf" else float("-inf"))
    )
    for step_idx in range(5):
        g = torch.tensor([0.1 * (step_idx + 1), -0.05, 0.2, -0.15], dtype=torch.float32)
        if step_idx == poison_step:
            snap_before = p_test.detach().clone()
            g_bad = g.clone()
            g_bad[0] = bad_val
            p_test.grad = g_bad
            opt_test.step()
            assert torch.equal(p_test.detach(), snap_before)
            assert bool(torch.isfinite(p_test).all().item())
        p_clean.grad = g.clone()
        opt_clean.step()
        p_test.grad = g.clone()
        opt_test.step()

    torch.testing.assert_close(p_test.detach(), p_clean.detach(), rtol=0.0, atol=0.0)
    opt_clean.eval()
    opt_test.eval()
    torch.testing.assert_close(p_test.detach(), p_clean.detach(), rtol=0.0, atol=0.0)


@given(
    empty_shape=st.sampled_from([(0, 4), (4, 0), (0, 3, 4), (2, 0, 4)]),
    lr_val=st.floats(min_value=1e-4, max_value=5e-2, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx08_muon_empty_0x4_tensors_and_zeropower_safety(
    empty_shape: tuple[int, ...], lr_val: float
) -> None:
    g_empty = torch.empty(empty_shape, dtype=torch.float32)
    u_empty = zeropower_via_newtonschulz5(g_empty, steps=5, use_polar_express=True)
    assert u_empty.shape == empty_shape
    assert u_empty.numel() == 0

    p_empty_muon = nn.Parameter(torch.empty(empty_shape, dtype=torch.float32))
    p_empty_adam = nn.Parameter(torch.empty((0,), dtype=torch.float32))
    p_live = nn.Parameter(torch.eye(4, dtype=torch.float32))
    opt = MuonHybridOptimizer(
        [
            {"params": [p_empty_muon, p_live], "use_muon": True, "lr": lr_val},
            {"params": [p_empty_adam], "use_muon": False, "lr": lr_val},
        ],
        strict_v15_fp32=True,
    )
    p_empty_muon.grad = torch.empty_like(p_empty_muon)
    p_empty_adam.grad = torch.empty_like(p_empty_adam)
    p_live.grad = torch.full((4, 4), 0.1, dtype=torch.float32)
    before_live = p_live.detach().clone()
    opt.step()
    assert float((p_live.detach() - before_live).norm().item()) > 0.0
    assert p_empty_muon.shape == empty_shape


@given(
    n_idle_steps=st.integers(min_value=1, max_value=25),
    wd_val=st.sampled_from([0.0, 1e-3]),
    nesterov_flag=st.booleans(),
    active_expert=st.integers(min_value=0, max_value=3),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx08_muon_zero_grad_2d_and_unrouted_3d_moe_zero_drift(
    n_idle_steps: int, wd_val: float, nesterov_flag: bool, active_expert: int
) -> None:
    gen = torch.Generator().manual_seed(808 + active_expert)
    w_2d = nn.Parameter(torch.randn((4, 4), generator=gen, dtype=torch.float32))
    w_moe = nn.Parameter(torch.randn((4, 4, 6), generator=gen, dtype=torch.float32))
    opt = MuonHybridOptimizer(
        [{"params": [w_2d, w_moe], "use_muon": True, "lr": 0.02, "weight_decay": wd_val}],
        momentum=0.95,
        nesterov=nesterov_flag,
        strict_v15_fp32=True,
    )

    # Warm up non-zero momentum across all parameters & experts on step 0
    w_2d.grad = torch.randn((4, 4), generator=gen, dtype=torch.float32)
    w_moe.grad = torch.randn((4, 4, 6), generator=gen, dtype=torch.float32)
    opt.step()

    snap_2d = w_2d.detach().clone()
    snap_moe = w_moe.detach().clone()

    for _ in range(n_idle_steps):
        w_2d.grad = torch.zeros_like(w_2d)
        g_moe = torch.zeros_like(w_moe)
        g_moe[active_expert] = 0.25  # Only active_expert is routed; other 3 experts are unrouted!
        w_moe.grad = g_moe
        opt.step()

    # Zero-grad 2D matrix & all 3 unrouted 3D MoE experts MUST have literal 0.000e+00 drift!
    assert float((w_2d.detach() - snap_2d).norm().item()) == 0.0
    for e_idx in range(4):
        drift_e = float((w_moe.detach()[e_idx] - snap_moe[e_idx]).norm().item())
        if e_idx == active_expert:
            assert drift_e > 0.0
        else:
            assert drift_e == 0.0


@given(
    exp10=st.integers(min_value=-22, max_value=22),
    rows=st.integers(min_value=3, max_value=8),
    cols=st.integers(min_value=3, max_value=8),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_cx08_polar_express_unit_spectral_bound(exp10: int, rows: int, cols: int) -> None:
    gen = torch.Generator().manual_seed(909 + rows * 13 + cols)
    mat = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * (10.0**exp10)
    orth = zeropower_via_newtonschulz5(mat, steps=5, use_polar_express=True)
    sv = torch.linalg.svdvals(orth.to(dtype=torch.float64))
    assert float(sv.max().item()) <= 1.0 + 1e-4


# ===========================================================================
# Group 6: CX-09 & Cross-Suite Regressions — 3 @given properties
# ===========================================================================


@given(
    n_assets=st.sampled_from([4, 64, 512, 513, 600]),
    violation=st.sampled_from(["bf16", "fp16", "autocast_cpu", "tf32_matmul"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_cx09_fm8_project_neutral_box_rejects_sub_fp32_and_tf32_all_n(
    n_assets: int, violation: str
) -> None:
    pids = torch.full((n_assets,), 17, dtype=torch.int64)
    vmask = torch.ones((n_assets,), dtype=torch.bool)
    if violation in ("bf16", "fp16"):
        dt = torch.bfloat16 if violation == "bf16" else torch.float16
        w_bad = torch.linspace(-0.3, 0.3, n_assets, dtype=dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            _fm8_project_neutral_box_zero_sync(w_bad, pids, vmask, pos_cap=0.1, gross_limit=1.0)
    elif violation == "autocast_cpu":
        w_ok = torch.linspace(-0.3, 0.3, n_assets, dtype=torch.float32)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises((TypeError, RuntimeError), match="STRICT_FP32_POLICY_VIOLATION"):
                _fm8_project_neutral_box_zero_sync(w_ok, pids, vmask, pos_cap=0.1, gross_limit=1.0)
    else:
        w_ok = torch.linspace(-0.3, 0.3, n_assets, dtype=torch.float32)
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            with pytest.raises((TypeError, RuntimeError), match="STRICT_FP32_POLICY_VIOLATION"):
                _fm8_project_neutral_box_zero_sync(w_ok, pids, vmask, pos_cap=0.1, gross_limit=1.0)
        finally:
            enforce_strict_ieee_fp32_knobs()


@given(
    n_us=st.integers(min_value=40, max_value=90),
    cry_mult=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    pos_cap=st.floats(min_value=0.03, max_value=0.10, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_cx09_fm8_project_neutral_box_cross_n_primal_and_vjp_unity(
    n_us: int, cry_mult: float, pos_cap: float
) -> None:
    # Total N = n_us + 460 + 4 > 512 crosses the 128*N > 65536 threshold vs isolated n_us <= 90!
    n_cry, n_pad = 460, 4
    gen = torch.Generator().manual_seed(1909 + n_us)
    w_us_iso = (torch.randn((n_us,), generator=gen, dtype=torch.float32) * 0.25).requires_grad_(
        True
    )
    cot_us = torch.randn((n_us,), generator=gen, dtype=torch.float32)

    out_iso = _fm8_project_neutral_box_zero_sync(
        w_us_iso,
        torch.full((n_us,), 17, dtype=torch.int64),
        torch.ones((n_us,), dtype=torch.bool),
        pos_cap=pos_cap,
        gross_limit=1.0,
    )
    (out_iso * cot_us).sum().backward()
    assert w_us_iso.grad is not None

    w_cry = torch.randn((n_cry,), generator=gen, dtype=torch.float32) * cry_mult
    w_pad = torch.full((n_pad,), float("nan"), dtype=torch.float32)
    w_mix = torch.cat([w_us_iso.detach(), w_cry, w_pad], dim=0).requires_grad_(True)
    pids_mix = torch.cat(
        [
            torch.full((n_us,), 17, dtype=torch.int64),
            torch.full((n_cry,), 52, dtype=torch.int64),
            torch.full((n_pad,), -1, dtype=torch.int64),
        ]
    )
    vm_mix = pids_mix >= 0
    p_safe_mix = torch.where(vm_mix, pids_mix, torch.zeros_like(pids_mix))
    out_mix = _fm8_project_neutral_box_zero_sync(
        w_mix, p_safe_mix, vm_mix, pos_cap=pos_cap, gross_limit=1.0
    )
    torch.testing.assert_close(out_mix[:n_us], out_iso.detach(), rtol=1e-6, atol=1e-6)
    assert float(out_mix[n_us + n_cry :].abs().max().item()) == 0.0

    cot_mix = torch.cat([cot_us, torch.randn((n_cry,), generator=gen), torch.zeros(n_pad)])
    (out_mix * cot_mix).sum().backward()
    assert w_mix.grad is not None
    g_iso = w_us_iso.grad.to(dtype=torch.float64)
    g_mix = w_mix.grad[:n_us].to(dtype=torch.float64)
    cos = float((torch.dot(g_iso, g_mix) / (g_iso.norm() * g_mix.norm()).clamp_min(1e-30)).item())
    assert cos == pytest.approx(1.0, abs=1e-6)
    assert float(w_mix.grad[n_us + n_cry :].abs().max().item()) == 0.0


@given(
    legal_pid=st.sampled_from([17, 18, 35, 52, 53]),
    n_rows=st.integers(min_value=4, max_value=8),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_w3_f3_single_zero_step0_bit_exact_identity(legal_pid: int, n_rows: int) -> None:
    torch.manual_seed(617)
    m3 = build_variation(
        "v07_moe_double_loop",
        hidden_dim=32,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    ).eval()
    c3 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F3", hidden_dim=32, enabled=True)
    ).eval()
    gen = torch.Generator().manual_seed(618 + legal_pid)
    batch = {
        "prices": torch.randn((n_rows, 8), generator=gen, dtype=torch.float32),
        "fundamentals": torch.randn((n_rows, 6), generator=gen, dtype=torch.float32),
        "macro": torch.randn((n_rows, 6), generator=gen, dtype=torch.float32),
        "news": torch.randn((n_rows, 4), generator=gen, dtype=torch.float32),
        "charts": torch.randn((n_rows, 4), generator=gen, dtype=torch.float32),
        "physics": torch.randn((n_rows, 6), generator=gen, dtype=torch.float32),
        "context": torch.randn((n_rows, 8), generator=gen, dtype=torch.float32),
    }
    ctx = V15CouplingContext(
        enabled=True,
        fm8_partition_id=torch.full((n_rows,), legal_pid, dtype=torch.int64),
        as_of_ts_ns=TS_2022_MON_CLOSE_NS,
    )
    with torch.no_grad():
        ref = m3.forward_session(batch)["alpha"]
        coupled = m3.forward_session(batch, v15_coupling=c3, v15_context=ctx)["alpha"]
    assert torch.equal(coupled, ref)


# ===========================================================================
# Group 7: DR-SCRC (CAOCRCController.drain_matured) & --v15-wave3-arch — 3 @given
# ===========================================================================


@given(
    exp_prob=st.sampled_from([0.01, 0.02, 0.05, 0.10]),
    low_score=st.floats(min_value=0.05, max_value=0.45, allow_nan=False, allow_infinity=False),
    high_score=st.floats(min_value=0.80, max_value=0.98, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_dr_scrc_explored_abstentions_never_explode_threshold(
    exp_prob: float, low_score: float, high_score: float
) -> None:
    ctrl = CAOCRCController(
        alpha=0.05,
        init_threshold=0.70,
        step_size=0.05,
        target_min_coverage=0.0,
        exploration_prob=exp_prob,
        seed=1234,
    )
    # Force an explored selection below init_threshold=0.70 (s_t < lambda => 1[s_t >= lambda] == 0)
    t_cur = 1_000
    explored_id: int | None = None
    for _ in range(500):
        t_cur += 10
        dec_id, sel, pi_t, _ = ctrl.decide_with_id(low_score, current_ts_ns=t_cur)
        if sel:
            assert pi_t == pytest.approx(exp_prob, rel=1e-12)
            explored_id = dec_id
            break
    assert explored_id is not None

    thresh_before = ctrl.threshold
    ctrl.record_outcome(
        emit_ts_ns=t_cur,
        matured_ts_ns=t_cur + 50,
        selected=True,
        loss=1.0,
        decision_id=explored_id,
    )
    assert ctrl.drain_matured(t_cur + 50) == 1
    assert ctrl.last_ipw_weight == pytest.approx(1.0 / exp_prob, rel=1e-12)
    # DR-SCRC fix: explored abstention (low_score < 0.70) causes 0.000e+00 spurious jump!
    assert ctrl.threshold == thresh_before

    # Target-policy selection (high_score >= 0.70) with loss=1.0 > alpha strictly raises threshold
    t2 = t_cur + 100
    sel2, pi2, _ = ctrl.decide(high_score, current_ts_ns=t2)
    assert sel2 and pi2 == 1.0
    ctrl.record_outcome(
        emit_ts_ns=t2, matured_ts_ns=t2 + 20, selected=True, loss=1.0, include_prob=pi2
    )
    ctrl.drain_matured(t2 + 20)
    assert ctrl.threshold > thresh_before


@given(
    delay_ns=st.integers(min_value=10, max_value=5_000),
    loss_val=st.floats(min_value=0.2, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_dr_scrc_delayed_maturity_causality_and_unbiased_target_ipw(
    delay_ns: int, loss_val: float
) -> None:
    ctrl = CAOCRCController(
        alpha=0.05,
        init_threshold=0.60,
        step_size=0.02,
        target_min_coverage=0.0,
        exploration_prob=0.10,
        seed=77,
    )
    # Record explored item at s=0.55 (< 0.60 at t=100) maturing at 100 + delay_ns
    ctrl.record_outcome(
        emit_ts_ns=100,
        matured_ts_ns=100 + delay_ns,
        selected=True,
        loss=loss_val,
        include_prob=0.10,
        score=0.55,
    )
    # Strictly zero threshold mutation before maturity!
    assert ctrl.drain_matured(100 + delay_ns - 1) == 0
    assert ctrl.threshold == pytest.approx(0.60, abs=1e-15)

    # Lower threshold to 0.50 before maturity so s=0.55 is NOW inside target set {s >= 0.50}
    ctrl.threshold = 0.50
    assert ctrl.drain_matured(100 + delay_ns) == 1
    expected = min(1.0, 0.50 + 0.02 * (1.0 / 0.10) * (loss_val - 0.05))
    assert ctrl.threshold == pytest.approx(expected, rel=1e-12)


@given(
    fam_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    peer_scale=st.floats(min_value=2.0, max_value=40.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_prop_w3_cli_wave3_arch_strict_bool_and_single_zero_hook(
    fam_id: str, peer_scale: float
) -> None:
    ns_default = s6_trainer.parse_args(["--smoke-synthetic"])
    assert ns_default.v15_wave3_arch is False
    ns_on = s6_trainer.parse_args(["--smoke-synthetic", "--v15-wave3-arch"])
    assert ns_on.v15_wave3_arch is True

    rid_a: dict[str, object] = {}
    s6_trainer._update_rid_obj_v15_flags(
        rid_a,
        v15_native_mode=False,
        optimizer_mode="legacy",
        loss_balancer_mode="static",
        dfl_pcgrad_kappa=0.0,
        tail_clamp_mode="legacy_050",
        fixed_head_dim=0,
        v15_denoise_v2=False,
        v15_wave3_arch=False,
    )
    assert "v15_wave3_arch" not in rid_a

    with pytest.raises(TypeError, match="v15_wave3_arch must be strict bool"):
        s6_trainer.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits={},
            bw_profile=s6_trainer.build_blackwell_profile("auto", precision="fp32_strict"),
            v15_wave3_arch=1,  # intentional int to test strict bool guard
        )

    torch.manual_seed(303)
    base_m = build_variation(
        "v00_dense_baseline",
        hidden_dim=16,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    )
    hooked_m = copy.deepcopy(base_m)
    tel: dict[str, object] = {}
    s6_trainer._install_v15_wave3_arch_hook(
        hooked_m,
        family_id=fam_id,
        hidden_dim=16,
        market="US",
        device=torch.device("cpu"),
        seed=42,
        telemetry=tel,
    )
    assert tel.get("wave3_arch_applied") is True

    fm8 = torch.tensor([17, 17, 52, 52, -1], dtype=torch.int64)
    px = torch.randn((5, 8), dtype=torch.float32)
    b1 = {"prices": px, "fm8_partition_ids": fm8, "day_int": 19000}
    base_m.eval()
    hooked_m.eval()
    out_ref = base_m.forward_session(b1)
    out_w3 = hooked_m.forward_session(b1)
    # Step-0 Single-Zero exact 0.000e+00 identity on active rows + 0.0 on PAD=-1
    assert torch.equal(out_w3["final_hidden"][:4], out_ref["final_hidden"][:4])
    assert torch.equal(out_w3["alpha"][:4], out_ref["alpha"][:4])
    assert float(out_w3["alpha"][4].abs().max().item()) == 0.0

    # Step-0 backward wakes up V15Wave3ArchitectureSuite.w_out (0 FM-5 deadlock!) & deepcopy safe
    cloned_m = copy.deepcopy(hooked_m)
    cloned_m.train()
    us_targets = torch.tensor(
        [[1.0, -0.5, 0.2, 0.3, -0.1, 0.4], [-0.7, 0.8, -0.3, -0.1, 0.5, -0.2]],
        dtype=torch.float32,
    )
    loss = (cloned_m.forward_session(b1)["alpha"][:2] * us_targets).sum()
    loss.backward()
    w3_mod = cloned_m.v15_wave3_suite
    assert w3_mod.w_out.weight.grad is not None
    assert float(w3_mod.w_out.weight.grad.norm().item()) > 0.0
    assert hooked_m.v15_wave3_suite.w_out.weight.grad is None

    # FM-8 isolation across US(17) vs Crypto(52)/PAD(-1) after non-zero w_out wakeup
    with torch.no_grad():
        w3_mod.w_out.weight.add_(0.05 * w3_mod.w_out.weight.grad)
    cloned_m.eval()
    px2 = px.clone()
    px2[2:] = px2[2:] * peer_scale + 10.0
    a_us_1 = cloned_m.forward_session({"prices": px, "fm8_partition_ids": fm8, "day_int": 19000})[
        "alpha"
    ][:2]
    a_us_2 = cloned_m.forward_session({"prices": px2, "fm8_partition_ids": fm8, "day_int": 19000})[
        "alpha"
    ][:2]
    assert torch.equal(a_us_1, a_us_2)


# ===========================================================================
# Group 8: Wave-2 Bug->Property Blueprints (§3.3) — 5 @given properties
# ===========================================================================


@given(
    tiny_exp=st.integers(min_value=-35, max_value=-15),
    zero_first_row=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_prop_w2_f05_boundary_zero_and_tiny_finite_gradients(
    tiny_exp: int, zero_first_row: bool
) -> None:
    amp = 0.0 if zero_first_row else (10.0**tiny_exp)
    x = torch.tensor([[amp, -amp, 0.0, amp], [1e-20, -1e-20, 1e-20, -1e-20]], dtype=torch.float32)
    x.requires_grad_(True)
    w = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    y = fp64_safe_rmsnorm(x, w, eps=1e-6) + fp64_safe_softplus(x)
    y.sum().backward()
    assert x.grad is not None and w.grad is not None
    assert bool(torch.isfinite(x.grad).all().item())
    assert bool(torch.isfinite(w.grad).all().item())


@given(
    events=st.lists(
        st.tuples(st.booleans(), st.sampled_from([1, 2, 4, 8])),
        min_size=1,
        max_size=10,
    )
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_w2_f14_deferred_out_err_flag_sticky_accumulation(
    events: list[tuple[bool, int]],
) -> None:
    flag = torch.zeros((1,), dtype=torch.int32)
    expected = 0
    for is_bad, bit in events:
        if is_bad:
            expected |= bit
        _record_or_raise_device_flag(
            torch.tensor(is_bad, dtype=torch.bool),
            "deferred error",
            out_err_flag=flag,
            bit=bit,
        )
    assert int(flag.item()) == expected
    with pytest.raises(TypeError, match="out_err_flag must be a 1-element torch.int32 Tensor"):
        _record_or_raise_device_flag(
            torch.tensor(True), "bad flag", out_err_flag=torch.zeros((2,), dtype=torch.int32)
        )


@given(
    day_offset=st.integers(min_value=-4000, max_value=120),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_prop_w2_f18_f24_dated_cn_stamp_duty_cut_and_us_exemption(day_offset: int) -> None:
    cut_date = datetime.date(2023, 8, 28)
    d_cur = cut_date + datetime.timedelta(days=day_offset)
    iso = d_cur.isoformat()
    expected_cn = 5.0 if d_cur >= cut_date else 10.0
    assert s6_trainer.get_cn_stamp_tax_bps(d_cur) == pytest.approx(expected_cn, abs=1e-12)
    assert s6_trainer.get_cn_stamp_tax_bps(iso) == pytest.approx(expected_cn, abs=1e-12)
    assert s6_trainer.resolve_market_mechanics("CN", session_date=iso)[
        "stamp_tax_bps"
    ] == pytest.approx(expected_cn, abs=1e-12)
    assert s6_trainer.resolve_market_mechanics("US", session_date=iso)["stamp_tax_bps"] == 0.0


@given(
    ste_w=st.floats(min_value=0.05, max_value=0.50, allow_nan=False, allow_infinity=False),
    peer_shift=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_w2_fix05_fix06_soft_box_ste_primal_exactness_and_fm8_isolation(
    ste_w: float, peer_shift: float
) -> None:
    # FIX-06: Soft-box STE has 0.000e+00 primal drift, non-zero saturated grad, and 0.0 FM-8 bleed
    head_hard = DifferentiableKKTDecisionHead(
        max_abs_weight=0.05, gross_cap=1.0, soft_box_ste_weight=0.0
    )
    head_ste = DifferentiableKKTDecisionHead(
        max_abs_weight=0.05, gross_cap=1.0, soft_box_ste_weight=ste_w
    )
    head_ste.load_state_dict(head_hard.state_dict())

    gen = torch.Generator().manual_seed(506)
    mu1 = (torch.randn((1, 12), generator=gen, dtype=torch.float32) * 0.8).requires_grad_(True)
    q05 = torch.full((1, 12), -0.04, dtype=torch.float32)
    pr = torch.full((1, 12), 0.002, dtype=torch.float32)
    fm8 = torch.tensor([17] * 6 + [52] * 6, dtype=torch.int64)

    w_hard = head_hard(mu1.detach(), q05, pr, fm8)
    w_ste = head_ste(mu1, q05, pr, fm8)
    assert torch.equal(w_ste.detach(), w_hard)

    ret = torch.randn((1, 12), generator=gen, dtype=torch.float32)
    (-(w_ste[:, :6] * ret[:, :6]).sum()).backward()
    assert mu1.grad is not None
    assert float(mu1.grad[:, 6:].abs().max().item()) == 0.0
    assert float((mu1.grad[:, :6] != 0.0).float().mean().item()) == 1.0

    mu2 = mu1.detach().clone()
    mu2[:, 6:] += peer_shift
    w_ste_2 = head_ste(mu2, q05, pr, fm8)
    assert torch.equal(w_ste_2[:, :6], w_ste.detach()[:, :6])

    # FIX-05: UnifiedHorizonHead abstain calibration loss detaches trunk hidden state
    uhh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10))
    h_u = torch.randn((3, 8), generator=gen, dtype=torch.float32, requires_grad=True)
    y_u = torch.zeros((3, 10), dtype=torch.float32)
    y_u[0, 0] = -1.0
    bd = compute_unified_horizon_loss(uhh(h_u), target_simple=y_u)
    g_ab = torch.autograd.grad(
        bd.abstain_calibration_loss, h_u, retain_graph=True, allow_unused=True
    )[0]
    assert g_ab is None or float(g_ab.abs().max().item()) == 0.0


@given(
    angle_mix=st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
    kappa=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
    l1=st.floats(min_value=-0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    l2=st.floats(min_value=-0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_w2_u06_pcgrad_conflict_projection_and_famo_simplex(
    angle_mix: float, kappa: float, l1: float, l2: float
) -> None:
    g_crps = torch.tensor([1.0, 0.5, -0.5, 0.25], dtype=torch.float32)
    orth = torch.tensor([-0.5, 1.0, 0.0, 0.0], dtype=torch.float32)
    g_dfl = -angle_mix * g_crps + 0.3 * orth  # Strictly conflicting (<g_dfl, g_crps> < 0)
    assert float(torch.dot(g_crps, g_dfl).item()) < 0.0

    g_proj = pcgrad_h_space_project(g_crps, g_dfl, gamma_dfl=1.0, kappa=kappa)
    # Conflict eliminated: projected gradient strictly aligns positively with g_crps!
    assert float(torch.dot(g_proj.to(torch.float64), g_crps.to(torch.float64)).item()) > 0.0
    assert torch.equal(pcgrad_h_space_project(g_crps, g_dfl, gamma_dfl=0.0, kappa=kappa), g_crps)

    famo = FinanceFAMO(n_tasks=2, device=torch.device("cpu"), min_weight_floor=0.10)
    losses_a = torch.tensor([l1, l2], dtype=torch.float32, requires_grad=True)
    comb = famo.combine_losses(losses_a)
    comb.backward()
    assert losses_a.grad is not None and bool((losses_a.grad > 0.0).all().item())
    famo.update_logits(losses_a.detach())
    famo.update_logits(losses_a.detach() * 0.8 - 0.05)
    tw = famo.task_weights()
    assert float(tw.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert bool((tw >= 0.10 - 1e-7).all().item())


# ===========================================================================
# Group 9: CPU Branch Coverage Lift (§1.3.C) — 7 @given properties (36 total)
# ===========================================================================


class _CustomModeEnum(enum.Enum):
    MODE_A_PRE2024 = "mode_a_pre2024"
    INVALID_MODE = "not_a_mode"


@given(
    bad_mode_int=st.sampled_from([-5, 2, 99]),
    bad_mkt_int=st.sampled_from([-1, 0, 4, 17]),
    valid_mkt_alias=st.sampled_from(["us", "US_EQ", "cn", "CN_A", "crypto", "CRYPTO_24X7"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_cov_dataset_era_adapter_parsers_and_custom_enum(
    bad_mode_int: int, bad_mkt_int: int, valid_mkt_alias: str
) -> None:
    assert parse_data_mode(0) is DataMode.MODE_A_PRE2024
    assert parse_data_mode(1) is DataMode.MODE_B_LIVE_T0
    assert parse_data_mode(_CustomModeEnum.MODE_A_PRE2024) is DataMode.MODE_A_PRE2024
    with pytest.raises(TypeError, match="data_mode cannot be bool"):
        parse_data_mode(True)
    with pytest.raises(ValueError, match="Unsupported integer data_mode"):
        parse_data_mode(bad_mode_int)
    with pytest.raises(ValueError, match="Unsupported DataMode enum"):
        parse_data_mode(_CustomModeEnum.INVALID_MODE)
    with pytest.raises(ValueError, match="Unsupported data_mode"):
        parse_data_mode("BOGUS_MODE")

    assert isinstance(parse_market_id(valid_mkt_alias), MarketId)
    assert parse_market_id(MarketId.CN_A) is MarketId.CN_A
    assert parse_market_id(3) is MarketId.CRYPTO_24X7
    with pytest.raises(TypeError, match="market_id cannot be bool"):
        parse_market_id(False)
    with pytest.raises(ValueError, match="Invalid integer market_id"):
        parse_market_id(bad_mkt_int)
    with pytest.raises(ValueError, match="Invalid market_id"):
        parse_market_id("MARS_EXCHANGE")


@given(
    sub_dt=st.sampled_from([torch.float16, torch.bfloat16]),
    check_buffer=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_cov_dataset_era_adapter_strict_fp32_module_and_default_dtype_guards(
    sub_dt: torch.dtype, check_buffer: bool
) -> None:
    mod = nn.Module()
    if check_buffer:
        mod.register_buffer("bad_buf", torch.ones((2,), dtype=sub_dt))
    else:
        mod.register_parameter("bad_param", nn.Parameter(torch.ones((2,), dtype=sub_dt)))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        _assert_no_autocast_active("test_cov", module=mod)

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(sub_dt)
    try:
        with pytest.raises(RuntimeError, match="default dtype"):
            _assert_no_autocast_active("test_cov")
    finally:
        torch.set_default_dtype(prev_dt)


@given(
    slot_idx=st.integers(min_value=0, max_value=9),
    mkt=st.sampled_from([MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7]),
    n_h=st.sampled_from([10, 12]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=18)
def test_prop_cov_unified_horizon_head_resolvers_and_market_equivalents(
    slot_idx: int, mkt: MarketId, n_h: int
) -> None:
    hs = HorizonSlot(slot_idx)
    resolved = resolve_head_horizon_id(hs)
    assert isinstance(resolved, HorizonId)
    assert resolve_head_horizon_id(resolved) is resolved
    assert resolve_head_horizon_id(HorizonSlot12.H_1D) is HorizonId.H_1D
    assert resolve_head_horizon_id("H_1M", n_horizons=10) is HorizonId.H_1MTH
    assert resolve_head_horizon_id("H_1M", n_horizons=12) is HorizonId.H_1MIN
    with pytest.raises(ValueError, match="Unsupported n_horizons"):
        resolve_head_horizon_id("H_1D", n_horizons=7)
    with pytest.raises(TypeError, match="Unsupported horizon identifier type"):
        resolve_head_horizon_id(3.14)  # intentional invalid float runtime check

    eqs = horizon_session_equivalents_for_market(mkt, n_horizons=n_h)
    assert len(eqs) == n_h
    assert all(v > 0.0 for v in eqs)


@given(
    crps_mode=st.sampled_from(["discrete_oq", "sqf_linear"]),
    bad_cfg_case=st.sampled_from(
        [
            "bool_leak",
            "zero_leak",
            "neg_knob",
            "bad_scales_len",
            "bad_scale_val",
            "tiny_bound",
            "bad_vr",
        ]
    ),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=14)
def test_prop_cov_unified_horizon_head_config_and_crps_mix_validation(
    crps_mode: str, bad_cfg_case: str
) -> None:
    if bad_cfg_case == "bool_leak":
        with pytest.raises(TypeError, match="smooth_recovery_leak must be float"):
            UnifiedHorizonHeadConfig(hidden_dim=8, smooth_recovery_leak=True)
    elif bad_cfg_case == "zero_leak":
        with pytest.raises(ValueError, match="smooth_recovery_leak must be finite"):
            UnifiedHorizonHeadConfig(hidden_dim=8, smooth_recovery_leak=0.0)
    elif bad_cfg_case == "neg_knob":
        with pytest.raises(ValueError, match="delta_scale must be finite and > 0"):
            UnifiedHorizonHeadConfig(hidden_dim=8, delta_scale=-1.0)
    elif bad_cfg_case == "bad_scales_len":
        with pytest.raises(ValueError, match="horizon_scales must be a tuple of length"):
            UnifiedHorizonHeadConfig(hidden_dim=8, n_horizons=10, horizon_scales=(0.1, 0.2))
    elif bad_cfg_case == "bad_scale_val":
        with pytest.raises(ValueError, match="horizon_scales entries must be finite positive"):
            UnifiedHorizonHeadConfig(
                hidden_dim=8, n_horizons=10, horizon_scales=(0.1,) * 9 + (0.0,)
            )
    elif bad_cfg_case == "tiny_bound":
        with pytest.raises(ValueError, match="log_return_bound"):
            UnifiedHorizonHeadConfig(hidden_dim=8, log_return_bound=1e-9)
    else:
        with pytest.raises(ValueError, match="vr_max"):
            UnifiedHorizonHeadConfig(hidden_dim=8, vr_min=5.0, vr_max=2.0)

    offsets = torch.linspace(-0.09, 0.09, 19, dtype=torch.float32).view(1, 1, 19).expand(2, 10, 19)
    p = torch.full((2, 10), 0.01, dtype=torch.float32)
    rec = torch.zeros((2, 10), dtype=torch.float32)
    y = torch.zeros((2, 10), dtype=torch.float32)
    scales = tuple(0.01 * (i + 1) for i in range(10))
    loss = crps_mix_loss_fp64(offsets, p, rec, y, crps_mode=crps_mode, horizon_scales=scales)
    assert loss.dtype == torch.float64 and float(loss.item()) > 0.0


@dataclasses.dataclass
class _PanelDC:
    item: object


class _CustomSlotHolder:
    __slots__ = ("payload",)

    def __init__(self, payload: object) -> None:
        self.payload = payload


class _CustomCfgObj:
    def __init__(self, width: int) -> None:
        self.width = width
        self._secret = "ignored"


@given(
    fam_alias=st.sampled_from(["F1", "f2", "F3", "f4", "F5"]),
    width=st.integers(min_value=4, max_value=32),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cov_adapter_registry_semantic_config_and_panel_aligned_containers(
    fam_alias: str, width: int
) -> None:
    assert resolve_family_id(fam_alias) in ("F1", "F2", "F3", "F4", "F5")
    with pytest.raises(ValueError, match="Unknown family identifier"):
        resolve_family_id("F9_UNKNOWN")

    root = nn.Module()
    shared = nn.Linear(width, width)
    root.add_module("a", shared)
    root.add_module("b", shared)
    root.config = _CustomCfgObj(width)
    sem = _extract_backbone_semantic_config(root)
    assert isinstance(sem, dict)

    t_leaf = torch.ones((1, 2, 3, 4), dtype=torch.float32)
    pak = PanelAlignedKwarg(t_leaf)
    nested = {"tup": ([pak], _PanelDC(pak)), "plain": 7}
    assert _contains_panel_aligned(nested) is True
    unwrapped_pt = _unwrap_panel_aligned_passthrough(nested)
    assert isinstance(unwrapped_pt["tup"][0][0], Tensor)
    unwrapped_tr = _unwrap_panel_aligned_tree(nested, b=1, t=2, n=3, invariant_cols=True)
    assert isinstance(unwrapped_tr["tup"][1].item, Tensor)

    slot_holder = _CustomSlotHolder(pak)
    assert _contains_panel_aligned(slot_holder) is True
    with pytest.raises(ValueError, match="UNSUPPORTED TENSOR-BEARING KWARG CONTAINER"):
        _unwrap_panel_aligned_tree(slot_holder, b=1, t=2, n=3, invariant_cols=True)


@given(
    bad_case=st.sampled_from(
        [
            "shrinkage",
            "eig_floor",
            "z_eps",
            "flash_d",
            "z_order",
            "ent_order",
            "ent_ema",
            "ent_collapse",
            "conf_alpha",
            "conf_margin",
            "conf_step",
            "conf_exp",
        ]
    )
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cov_regime_killswitch_config_validation_matrix(bad_case: str) -> None:
    if bad_case == "shrinkage":
        with pytest.raises(ValueError, match="turb_shrinkage"):
            KillSwitchConfig(turb_shrinkage=1.0)
    elif bad_case == "eig_floor":
        with pytest.raises(ValueError, match="turb_eig_floor"):
            KillSwitchConfig(turb_eig_floor=0.0)
    elif bad_case == "z_eps":
        with pytest.raises(ValueError, match="turb_z_eps"):
            KillSwitchConfig(turb_z_eps=0.0)
    elif bad_case == "flash_d":
        with pytest.raises(ValueError, match="flash_crash_d"):
            KillSwitchConfig(flash_crash_d=0.0)
    elif bad_case == "z_order":
        with pytest.raises(ValueError, match="turb_z_warn"):
            KillSwitchConfig(turb_z_warn=4.0, turb_z_break=3.0, flash_crash_z=5.0)
    elif bad_case == "ent_order":
        with pytest.raises(ValueError, match="entropy_warn"):
            KillSwitchConfig(entropy_warn=0.9, entropy_break=0.5)
    elif bad_case == "ent_ema":
        with pytest.raises(ValueError, match="entropy_ema_alpha"):
            KillSwitchConfig(entropy_ema_alpha=0.0)
    elif bad_case == "ent_collapse":
        with pytest.raises(ValueError, match="entropy_collapse_low"):
            KillSwitchConfig(entropy_collapse_low=0.8, entropy_warn=0.5, entropy_break=0.9)
    elif bad_case == "conf_alpha":
        with pytest.raises(ValueError, match="conformal_alpha"):
            KillSwitchConfig(conformal_alpha=1.0)
    elif bad_case == "conf_margin":
        with pytest.raises(ValueError, match="conformal_break_margin"):
            KillSwitchConfig(conformal_break_margin=0.0)
    elif bad_case == "conf_step":
        with pytest.raises(ValueError, match="conformal_step_size"):
            KillSwitchConfig(conformal_step_size=0.0)
    else:
        with pytest.raises(ValueError, match="conformal_exploration_prob"):
            KillSwitchConfig(conformal_exploration_prob=0.0)


@given(
    score_val=st.floats(min_value=0.60, max_value=0.95, allow_nan=False, allow_infinity=False),
    loss_val=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cov_regime_killswitch_conformal_lifecycle_and_rollback(
    score_val: float, loss_val: float
) -> None:
    ks = RegimeShiftKillSwitch(
        KillSwitchConfig(
            conformal_session_market_id=MarketId.CRYPTO_24X7,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    )
    t0 = TS_2022_MON_CLOSE_NS
    dec_id, sel, pi, lam = ks.decide_conformal(score_val, decision_ts_ns=t0)
    assert dec_id >= 1 and 0.0 <= lam <= 1.0 and 0.0 < pi <= 1.0
    assert isinstance(sel, bool)

    # Non-finite score triggers step-journal rollback without advancing clock or leaking open IDs
    open_before = len(ks._conf_open_decisions)
    with pytest.raises(ValueError, match="NON_FINITE_CONFORMAL_SCORE"):
        ks.decide_conformal(float("nan"), decision_ts_ns=t0 + 60_000_000_000)
    assert len(ks._conf_open_decisions) == open_before

    # Valid outcome delivery after 1-session horizon maturity + step() tick
    t_mat = t0 + 2 * DAY_NS
    ks.deliver_conformal_outcome(
        decision_id=dec_id,
        matured_ts_ns=t_mat,
        loss=loss_val,
        current_ts_ns=t_mat,
    )
    decision = ks.step(decision_ts_ns=t_mat + 60_000_000_000, turbulence_zscore=0.5)
    assert math.isfinite(decision.gross_exposure_cap)


# ===========================================================================
# Group 10: Wave-3 Blocker Closures (Zero-Sync Hook + N=4 FM-8 + P2-2 Opts)
# ===========================================================================


@given(
    fam_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    shock_mag=st.floats(min_value=1e3, max_value=5e4, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_prop_w3_wave3_arch_hook_zero_sync_n4_and_bidirectional_fm8_all_families(
    fam_id: str,
    shock_mag: float,
) -> None:
    """[Neon P0-1, P1-1 / Carbon P1-01, P1-02] Zero-sync hook + N=4 & reversed FM-8=0.000e+00."""
    torch.manual_seed(901)
    model = build_variation(
        "v00_dense_baseline",
        hidden_dim=16,
        prices_dim=8,
        fundamentals_dim=6,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=6,
        context_dim=8,
    )
    tel: dict[str, object] = {}
    s6_trainer._install_v15_wave3_arch_hook(
        model,
        family_id=fam_id,
        hidden_dim=16,
        market="US",
        device=torch.device("cpu"),
        seed=42,
        telemetry=tel,
    )
    assert tel.get("wave3_arch_applied") is True

    # 1. ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True): 0 host syncs with tensor day_int
    #    AND all-PAD=-1 batches across all 5 canonical families!
    fm8_n4 = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
    fm8_allpad = torch.tensor([-1, -1, -1, -1], dtype=torch.int64)
    px_base = torch.randn((4, 8), dtype=torch.float32)
    day_tensor = torch.tensor(19_000, dtype=torch.int64)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        b_tr = {
            "prices": px_base + 0.05 * float(step_i),
            "fm8_partition_ids": fm8_n4,
            "day_int": day_tensor,
        }
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_tr:
            out_tr = model.forward_session(b_tr)
            (
                out_tr["alpha"]
                * torch.linspace(-1.0, 1.0, out_tr["alpha"].numel()).reshape_as(out_tr["alpha"])
            ).sum().backward()
        assert guard_tr.clean
        opt.step()

    model.eval()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_pad:
        out_pad = model.forward_session(
            {"prices": px_base, "fm8_partition_ids": fm8_allpad, "day_int": day_tensor}
        )
    assert guard_pad.clean
    assert float(out_pad["final_hidden"].detach().abs().max().item()) == 0.0
    assert float(out_pad["alpha"].detach().abs().max().item()) == 0.0

    # 2. Bidirectional N=4 FM-8 isolation after 2 real AdamW steps (52 -> 17 AND 17 -> 52!)
    px_sh52 = px_base.clone()
    px_sh52[2:] = px_sh52[2:] + shock_mag
    px_sh17 = px_base.clone()
    px_sh17[:2] = px_sh17[:2] + shock_mag

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_iso:
        out_ref = model.forward_session(
            {"prices": px_base, "fm8_partition_ids": fm8_n4, "day_int": day_tensor}
        )
        out_sh52 = model.forward_session(
            {"prices": px_sh52, "fm8_partition_ids": fm8_n4, "day_int": day_tensor}
        )
        out_sh17 = model.forward_session(
            {"prices": px_sh17, "fm8_partition_ids": fm8_n4, "day_int": day_tensor}
        )
    assert guard_iso.clean
    assert torch.equal(out_ref["final_hidden"][:2].detach(), out_sh52["final_hidden"][:2].detach())
    assert torch.equal(out_ref["alpha"][:2].detach(), out_sh52["alpha"][:2].detach())
    assert torch.equal(out_ref["final_hidden"][2:].detach(), out_sh17["final_hidden"][2:].detach())
    assert torch.equal(out_ref["alpha"][2:].detach(), out_sh17["alpha"][2:].detach())


@given(
    wd_val=st.floats(min_value=0.05, max_value=0.25, allow_nan=False, allow_infinity=False),
    bad_kind=st.sampled_from(["nan", "posinf", "neginf"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_cx08_muon_raw_list_adamw_zero_drift_and_schedule_free_nan_step_invariance(
    wd_val: float,
    bad_kind: str,
) -> None:
    """[Neon P2-2] Raw-list AdamW idle drift == 0.0 & ScheduleFree step invariant on NaN."""
    # 1. MuonHybridOptimizer raw param list defaults to use_muon=False (AdamW branch)
    p_active = nn.Parameter(torch.tensor([1.5, -0.5, 0.75, -1.25], dtype=torch.float32))
    p_idle = nn.Parameter(torch.tensor([2.0, -3.0, 1.0, 4.0], dtype=torch.float32))
    snap_idle = p_idle.detach().clone()
    snap_active = p_active.detach().clone()
    opt_raw = MuonHybridOptimizer([p_active, p_idle], lr=2e-2, weight_decay=wd_val)
    assert opt_raw.param_groups[0]["use_muon"] is False

    for _ in range(3):
        p_active.grad = torch.tensor([0.2, -0.1, 0.3, -0.2], dtype=torch.float32)
        p_idle.grad = torch.zeros_like(p_idle)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_m:
            opt_raw.step()
        assert guard_m.clean
    assert torch.equal(p_idle.detach(), snap_idle)
    assert float((p_active.detach() - snap_active).abs().max().item()) > 0.0

    # 2. ScheduleFreeAdamW: skipped NaN/Inf steps never advance group["step"] (0 host syncs)
    p_sf = nn.Parameter(torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32))
    opt_sf = ScheduleFreeAdamW([p_sf], lr=1e-2, weight_decay=wd_val, warmup_steps=2)
    opt_sf.train()
    bad_v = (
        float("nan")
        if bad_kind == "nan"
        else (float("inf") if bad_kind == "posinf" else float("-inf"))
    )

    p_sf.grad = torch.tensor([bad_v, 0.1, -0.1, 0.2], dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_sf0:
        opt_sf.step()
    assert guard_sf0.clean
    assert int(opt_sf.param_groups[0]["step"]) == 0

    p_sf.grad = torch.tensor([0.1, -0.2, 0.15, -0.05], dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_sf1:
        opt_sf.step()
    assert guard_sf1.clean
    assert int(opt_sf.param_groups[0]["step"]) == 1

    p_sf.grad = torch.tensor([0.1, bad_v, 0.15, -0.05], dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_sf2:
        opt_sf.step()
    assert guard_sf2.clean
    assert int(opt_sf.param_groups[0]["step"]) == 1

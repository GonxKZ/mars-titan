"""V15 Formal Invariants & Bug-to-Property Verification Suite (Tier A + Tier B).

Implements the permanent V15 quality mandate:
- Every fixed Codex GPT-6.2 Astra Max Pass 1–3 bug class across Tier A and Tier B
  is generalized into a deterministic Hypothesis (``derandomize=True``) universal
  property-based test sweeping the full input domain.
- Every implicit algebraic, temporal, isolation, conservation, execution, and
  cryptographic invariant is tested directly with exact mathematical oracles
  (``fractions.Fraction``, exact zero-bleed ``0.000e+00``, 0-bit C++20 <-> Python
  SHA-256 parity, variational inequalities, and RFC 9162 / RFC 3161 soundness).

Run fast in parallel:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        pytest -n 8 --dist=worksteal -q tests/v15/test_v15_formal_invariants_properties.py
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts import asset_uid as auid
from mars_titan.v15.contracts import corporate_actions as ca
from mars_titan.v15.contracts import fredholm_kkt as fk
from mars_titan.v15.contracts import horizon_labels as hl
from mars_titan.v15.contracts import indifference as ind
from mars_titan.v15.contracts import mt15_tlv as mt15
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    FxMode,
    HorizonId,
    InstrumentType,
    MarketId,
    RawReturnCurrency,
    ReturnKind,
    SealViolationError,
    assert_utc_ns_int64,
)
from mars_titan.v15.data_pipeline import causal_derived_indices as cdi
from mars_titan.v15.data_pipeline import eastmoney_allowlist as ea
from mars_titan.v15.data_pipeline import intraday_1m_rescue as i1m
from mars_titan.v15.data_pipeline import multiscale_phd_context as mpc
from mars_titan.v15.data_pipeline import quantmind_causal_v15 as qm
from mars_titan.v15.data_pipeline import zero_noise_purifier as znp
from mars_titan.v15.families import adapter_registry as fam_reg
from mars_titan.v15.kernels import exact_numerics as en
from mars_titan.v15.kernels import ssa_cross_sectional as scs
from mars_titan.v15.kernels import ssa_temporal as st_mod
from mars_titan.v15.rl_worlds import exact_math_py as emp
from mars_titan.v15.rl_worlds import exchange_laws as ex_laws
from mars_titan.v15.rl_worlds import world_stepper_v3 as ws3
from mars_titan.v15.stats import certification_v15 as c15
from mars_titan.v15.stats import purged_scaler_v15 as ps15
from mars_titan.v15.stats import selective_conformal as sc
from mars_titan.v15.tier_b import capacity_niche_router as cnr
from mars_titan.v15.tier_b import dynamic_economic_graph as deg
from mars_titan.v15.tier_b import gbdt_neural_residual as gnr
from mars_titan.v15.tier_b import intra_family_deep_coupling as idc
from mars_titan.v15.tier_b import market_physics_jepa as mpj
from mars_titan.v15.tier_b import multiagent_selfplay_env as mse
from mars_titan.v15.tier_b import narrative_surprise_fusion as nsf
from mars_titan.v15.tier_b import preopen_audit_ledger as pal
from mars_titan.v15.tier_b import regime_killswitch_ttt as rkt
from mars_titan.v15.tier_b import sota_decision_models as sdm
from mars_titan.v15.tier_b import unified_2dataset_tape as u2d

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MAX_VALID_TS_NS = 1 << 62
NS_PER_DAY = 86_400 * 1_000_000_000
NS_PER_HOUR = 3_600 * 1_000_000_000
CANONICAL_5_FAMILIES = ("F1", "F2", "F3", "F4", "F5")

# Module-level cached native bridges so Hypothesis examples never reload/recompile .so libs
_CACHED_MA_BRIDGE: mse.V15MultiAgentNativeBridge | None = None
_CACHED_WORLD_BRIDGE: Any = None


def _get_ma_bridge() -> mse.V15MultiAgentNativeBridge:
    global _CACHED_MA_BRIDGE
    if _CACHED_MA_BRIDGE is None:
        _CACHED_MA_BRIDGE = mse.V15MultiAgentNativeBridge()
    return _CACHED_MA_BRIDGE


def _get_world_bridge() -> Any:
    global _CACHED_WORLD_BRIDGE
    if _CACHED_WORLD_BRIDGE is None:
        _CACHED_WORLD_BRIDGE = emp.V15NativeWorldSimBridge()
    return _CACHED_WORLD_BRIDGE


def _activate_terminal_weight(
    param: torch.Tensor,
    *,
    seed: int,
    scale: float = 0.25,
) -> None:
    """Deterministically activate a Single-Zero terminal projection weight (P0-1 anti-vacuousness).

    Uses a local CPU ``torch.Generator`` so global RNG state is never perturbed, and asserts the
    activated tensor is strictly non-zero and finite.
    """
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        w = torch.randn(param.shape, generator=gen, dtype=torch.float64) * float(scale)
        param.copy_(w.to(device=param.device, dtype=param.dtype))
    assert float(param.detach().abs().max().item()) > 0.0


# Fast, deterministic Hypothesis profiles (derandomize=True for -n 8 reproducibility)
FAST_SETTINGS = settings(derandomize=True, max_examples=24, deadline=None, database=None)
MED_SETTINGS = settings(derandomize=True, max_examples=12, deadline=None, database=None)
HEAVY_SETTINGS = settings(derandomize=True, max_examples=5, deadline=None, database=None)


# ---------------------------------------------------------------------------
# Reusable strategies
# ---------------------------------------------------------------------------

st_valid_mode_a_ts = st.one_of(
    # Pre-1970 negative signed UTC timestamps (1926-01-01 .. 1969-12-30)
    st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=-NS_PER_DAY),
    # Post-1970 positive Mode A timestamps (1970-01-02 .. 2023-12-30)
    st.integers(min_value=NS_PER_DAY, max_value=SEAL_CUTOFF_TS_NS - NS_PER_DAY),
)

st_uint64_wrap = st.integers(min_value=1 << 63, max_value=(1 << 64) - 1)


# ===========================================================================
# GROUP 1: TIME & CLOCK ALGEBRA (Contracts, SSA, Data Pipeline, Tier B1-B6)
# ===========================================================================


class TestTimeClockAlgebraProperties:
    """Formal invariants for signed int64 clock closure, non-aliasing, and bitemporal seals."""

    @FAST_SETTINGS
    @given(
        ts_valid=st_valid_mode_a_ts,
        u64_bad=st_uint64_wrap,
        extra_post_seal=st.integers(min_value=0, max_value=365 * NS_PER_DAY),
        pre_1926_delta=st.integers(min_value=1, max_value=10 * 365 * NS_PER_DAY),
    )
    def test_prop_ta1_signed_int64_closure_and_non_aliasing(
        self,
        ts_valid: int,
        u64_bad: int,
        extra_post_seal: int,
        pre_1926_delta: int,
    ) -> None:
        """Signed UTC [1926-01-01Z, 2^62) accepted; uint64 wrap, INT64_MIN, bool, foreign Enum fail
        closed.

        Covers: Pass 3B 3B-P1-1, P0-B1-1, P0-B1-5, P0-B2-1, P1-B3-6, P2-B2-4.
        """
        # 1. Valid signed Mode A timestamp (including negative pre-1970) accepted everywhere.
        assert assert_utc_ns_int64(ts_valid, data_mode=DataMode.MODE_A_PRE2024) == ts_valid
        checked = u2d.as_checked_int64_1d(np.array([ts_valid], dtype=np.int64), "ts")
        assert int(checked[0]) == ts_valid
        u2d.enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([ts_valid], dtype=np.int64),
        )

        # 2. Mode A seal rejects >= 2024-01-01Z.
        post_seal = SEAL_CUTOFF_TS_NS + extra_post_seal
        with pytest.raises(SealViolationError):
            assert_utc_ns_int64(post_seal, data_mode=DataMode.MODE_A_PRE2024)
        with pytest.raises(SealViolationError):
            u2d.enforce_mode_a_timestamps(
                DataMode.MODE_A_PRE2024,
                decision_ts_ns=np.array([post_seal], dtype=np.int64),
            )

        # 3. Pre-1926, INT64_MIN, bool, and uint64 >= 2^63 wrap-around ALWAYS fail closed.
        pre_1926 = EARLIEST_VALID_TS_NS - pre_1926_delta
        for bad_val in (INT64_MIN, pre_1926, True, False, u64_bad):
            with pytest.raises((TypeError, ValueError, OverflowError)):
                assert_utc_ns_int64(bad_val, data_mode=DataMode.MODE_A_PRE2024)
            with pytest.raises((TypeError, ValueError, OverflowError)):
                u2d.as_checked_int64_1d([bad_val], "ts", min_val=EARLIEST_VALID_TS_NS)

        u64_arr = np.array([u64_bad], dtype=np.uint64)
        with pytest.raises((TypeError, ValueError, OverflowError)):
            u2d.as_checked_int64_1d(u64_arr, "ts")

        # 4. Foreign Enum coercion MUST fail closed (never coerce MarketId.US_EQ==1 into Mode B!).
        for foreign in (
            MarketId.US_EQ,
            MarketId.CN_A,
            InstrumentType.SINGLE_STOCK_US,
            EraTag.FRESH,
        ):
            with pytest.raises(TypeError):
                u2d.coerce_data_mode(foreign)

        # 5. Tier B5 AdaHedge & Governor & B6 MoE reject uint64/INT64_MIN/bool/Mode-A-2024.
        agg = sdm.CausalAdaHedgeFixedShareAggregator(
            sdm.AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        gov = sdm.ConformalDecisionEValueGovernor(
            sdm.ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        coup = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(
                family_id="F3",
                hidden_dim=4,
                n_moe_experts=4,
                moe_ffn_dim=8,
                data_mode=DataMode.MODE_A_PRE2024,
            )
        )
        h_small = torch.zeros(1, 2, 4, dtype=torch.float64)
        for bad_ts in (True, INT64_MIN, pre_1926, post_seal, np.uint64(u64_bad)):
            with pytest.raises((TypeError, ValueError, SealViolationError, OverflowError)):
                agg.get_weights(
                    MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=bad_ts
                )  # type: ignore[arg-type]
            with pytest.raises((TypeError, ValueError, SealViolationError, OverflowError)):
                # type: ignore[arg-type]
                gov.step(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=bad_ts)
            with pytest.raises((TypeError, ValueError, SealViolationError, OverflowError)):
                # type: ignore[arg-type]
                coup.apply_moe_regime_coupling(h_small, fm8_partition_id=17, as_of_ts_ns=bad_ts)

    @FAST_SETTINGS
    @given(
        t_start=st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=-100 * NS_PER_DAY),
        t_end=st.integers(min_value=100 * NS_PER_DAY, max_value=SEAL_CUTOFF_TS_NS - NS_PER_DAY),
        n_mid=st.integers(min_value=2, max_value=6),
    )
    def test_prop_ta2_overflow_free_monotonicity_across_1926_to_2023(
        self,
        t_start: int,
        t_end: int,
        n_mid: int,
    ) -> None:
        """Wide signed spans (1926->2023 and > 2^62 spans) preserve monotonicity without np.diff
        overflow.

        Covers: Pass 1B/3B P1-B3-6, P1-B2-1, P0-B1-1.
        """
        # Construct strictly increasing grid spanning negative pre-1970 to positive 2023.
        ts_grid = np.linspace(t_start, t_end, n_mid + 2, dtype=np.float64).astype(np.int64)
        ts_grid[0] = t_start
        ts_grid[-1] = t_end
        # Ensure strict monotonicity despite float64 rounding
        for i in range(1, ts_grid.size):
            if ts_grid[i] <= ts_grid[i - 1]:
                ts_grid[i] = ts_grid[i - 1] + 1
        t_len = int(ts_grid.size)

        # StatisticalBarPanel (B3): accepts valid wide span and rejects ANY inversion + uint64.
        ts_2d = np.stack([ts_grid, ts_grid], axis=1)
        rets = np.zeros((t_len, 2), dtype=np.float64)
        uids = np.array([1001, 1002], dtype=np.int64)
        mkts = np.array([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=np.int64)
        insts = np.array(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=np.int64,
        )
        panel = deg.StatisticalBarPanel(ts_2d, rets, uids, mkts, insts)
        assert panel.bar_avail_ts_ns.shape == (t_len, 2)

        # Invert last two timestamps -> MUST raise ValueError.
        ts_inv = ts_2d.copy()
        ts_inv[-1, 0], ts_inv[-2, 0] = ts_inv[-2, 0], ts_inv[-1, 0]
        with pytest.raises(ValueError):
            deg.StatisticalBarPanel(ts_inv, rets, uids, mkts, insts)

        # Unsigned uint64 wrap -> MUST raise TypeError/ValueError pre-cast.
        ts_u64 = np.full((t_len, 2), (1 << 64) - 1, dtype=np.uint64)
        with pytest.raises((TypeError, ValueError)):
            deg.StatisticalBarPanel(ts_u64, rets, uids, mkts, insts)

        # asof_align_pit (Tier A): exact causal alignment over negative->positive span.
        vals = np.arange(1, t_len + 1, dtype=np.float64)
        aligned, age = cdi.asof_align_pit(ts_grid, ts_grid, vals)
        np.testing.assert_allclose(aligned, vals, rtol=0.0, atol=0.0)
        assert np.all(age == 0)

    @FAST_SETTINGS
    @given(
        start_offset_days=st.integers(min_value=1, max_value=360),
        horizon_idx=st.integers(min_value=0, max_value=11),
        all_false_mask=st.booleans(),
    )
    def test_prop_ta3_bitemporal_ordering_and_mode_a_full_window_closure(
        self,
        start_offset_days: int,
        horizon_idx: int,
        all_false_mask: bool,
    ) -> None:
        """Mode A seal enforces full-window closure ``target_start + horizon_dur < 2024-01-01Z``.

        Even when ``target_end_ts_ns=None`` OR ``valid_mask`` is all-False, JEPA MUST reject
        any supervised target whose minimum maturity window crosses the Mode A seal.
        Covers: P0-B2-1, Pass 3B P1-15.
        """
        target_start = SEAL_CUTOFF_TS_NS - start_offset_days * NS_PER_DAY
        ctx_avail = target_start - NS_PER_HOUR
        min_dur = int(mpj.CANONICAL_12_MIN_DURATION_NS[horizon_idx])
        crosses_seal = (target_start + min_dur) >= SEAL_CUTOFF_TS_NS

        vm = torch.tensor([False] if all_false_mask else [True], dtype=torch.bool)
        c_t = torch.tensor([ctx_avail], dtype=torch.int64)
        s_t = torch.tensor([target_start], dtype=torch.int64)
        e_t = torch.tensor([target_start + min_dur], dtype=torch.int64)

        # Missing target_end_ts_ns MUST fail closed when require_target_end=True (Pass 2A P0-B2-1).
        with pytest.raises((ValueError, SealViolationError)):
            mpj.validate_temporal_separation(
                c_t,
                s_t,
                target_end_ts_ns=None,
                valid_mask=vm,
                data_mode=DataMode.MODE_A_PRE2024,
            )

        if crosses_seal:
            with pytest.raises(SealViolationError):
                mpj.validate_temporal_separation(
                    c_t,
                    s_t,
                    target_end_ts_ns=e_t,
                    valid_mask=vm,
                    data_mode=DataMode.MODE_A_PRE2024,
                )
        else:
            ok_sep, _ = mpj.validate_temporal_separation(
                c_t,
                s_t,
                target_end_ts_ns=e_t,
                valid_mask=vm,
                data_mode=DataMode.MODE_A_PRE2024,
            )
            assert ok_sep.shape == (1,)

        # Explicit PADDING_TS_NS on masked row passes even when active rows exist.
        pad = mpj.PADDING_TS_NS
        ctx_out, start_out = mpj.validate_temporal_separation(
            torch.tensor([pad], dtype=torch.int64),
            torch.tensor([pad], dtype=torch.int64),
            target_end_ts_ns=torch.tensor([pad], dtype=torch.int64),
            valid_mask=torch.tensor([False], dtype=torch.bool),
            data_mode=DataMode.MODE_A_PRE2024,
        )
        assert int(ctx_out[0].item()) == pad and int(start_out[0].item()) == pad

        # INT64_MIN is NEVER accepted as valid timestamp (always fails closed).
        with pytest.raises(ValueError):
            mpj.validate_temporal_separation(
                torch.tensor([INT64_MIN], dtype=torch.int64),
                torch.tensor([target_start], dtype=torch.int64),
                valid_mask=torch.tensor([False], dtype=torch.bool),
                data_mode=DataMode.MODE_A_PRE2024,
            )

    @FAST_SETTINGS
    @given(
        sym_a=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=8),
        sym_b=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=8),
        year=st.integers(min_value=1990, max_value=2023),
        month=st.integers(min_value=1, max_value=12),
        day=st.integers(min_value=1, max_value=28),
        epoch=st.integers(min_value=1, max_value=5),
    )
    def test_prop_ta4_asset_uid_canonical_grammar_bijection_and_62bit_closure(
        self,
        sym_a: str,
        sym_b: str,
        year: int,
        month: int,
        day: int,
        epoch: int,
    ) -> None:
        """62-bit Asset UID closure ``0 < uid < 2^62``, spot!=perp, grammar rejects colons & ISO
        week dates.

        Covers: Pass 1A/2A/3A P0-1, P1-19, P2-4, P1-B3-2.
        """
        date_iso = f"{year:04d}-{month:02d}-{day:02d}"
        d_spot = auid.build_crypto_asset_descriptor(
            sym_a, listing_date_iso=date_iso, is_perp_only=False, listing_epoch_id=epoch
        )
        d_perp = auid.build_crypto_asset_descriptor(
            sym_a, listing_date_iso=date_iso, is_perp_only=True, listing_epoch_id=epoch
        )
        uid_spot = auid.compute_asset_uid_from_descriptor(
            d_spot.market_id,
            d_spot.exchange_code,
            d_spot.canonical_symbol,
            d_spot.listing_date_iso,
            d_spot.instrument_type,
            listing_epoch_id=d_spot.listing_epoch_id,
        )
        uid_perp = auid.compute_asset_uid_from_descriptor(
            d_perp.market_id,
            d_perp.exchange_code,
            d_perp.canonical_symbol,
            d_perp.listing_date_iso,
            d_perp.instrument_type,
            listing_epoch_id=d_perp.listing_epoch_id,
        )
        assert 0 < uid_spot < MAX_VALID_TS_NS
        assert 0 < uid_perp < MAX_VALID_TS_NS
        assert uid_spot != uid_perp

        if sym_a != sym_b:
            d_other = auid.build_crypto_asset_descriptor(
                sym_b, listing_date_iso=date_iso, is_perp_only=False, listing_epoch_id=epoch
            )
            uid_other = auid.compute_asset_uid_from_descriptor(
                d_other.market_id,
                d_other.exchange_code,
                d_other.canonical_symbol,
                d_other.listing_date_iso,
                d_other.instrument_type,
                listing_epoch_id=d_other.listing_epoch_id,
            )
            assert uid_other != uid_spot

        # Ambiguous delimiter ':' or non-canonical ISO week spelling MUST fail closed.
        with pytest.raises(ValueError):
            auid.build_equity_asset_descriptor("US", f"{sym_a}:BAD", listing_date_iso=date_iso)
        with pytest.raises(ValueError):
            auid.build_equity_asset_descriptor("US", sym_a, listing_date_iso=f"{year:04d}-W01-1")

    @FAST_SETTINGS
    @given(
        year=st.integers(min_value=1992, max_value=2023),
        month=st.integers(min_value=1, max_value=12),
        day=st.integers(min_value=1, max_value=28),
    )
    def test_prop_ta5_exchange_calendar_landmarks_dst_and_early_closes(
        self,
        year: int,
        month: int,
        day: int,
    ) -> None:
        """Exact exchange calendar landmarks: open < close on sessions, non-sessions rejected, exact
        early closes.

        Covers: Pass 1A/2A/3A P0-11, P0-B1-7, Pass 1C P1-2.
        """
        d = dt.date(year, month, day)
        # Weekend dates MUST always be rejected for US and CN equities.
        if d.weekday() >= 5:
            with pytest.raises(ValueError):
                u2d.canonical_session_landmark_ts_ns(MarketId.US_EQ, d, event="close")
            with pytest.raises(ValueError):
                u2d.canonical_session_landmark_ts_ns(MarketId.CN_A, d, event="close")
        else:
            # On valid weekdays, either both open & close exist with open < close, or both fail
            # closed.
            for mkt in (MarketId.US_EQ, MarketId.CN_A):
                try:
                    t_open = u2d.canonical_session_landmark_ts_ns(mkt, d, event="open")
                    t_close = u2d.canonical_session_landmark_ts_ns(mkt, d, event="close")
                except ValueError:
                    # Non-session holiday -> both open and close must reject consistently.
                    with pytest.raises(ValueError):
                        u2d.canonical_session_landmark_ts_ns(mkt, d, event="close")
                else:
                    assert EARLIEST_VALID_TS_NS <= t_open < t_close < SEAL_CUTOFF_TS_NS

        # Exact audited historical landmarks (Black Friday 1992 14:00 ET = 19:00Z, 2023 13:00 ET =
        # 18:00Z, holidays).
        bf_1992_close = u2d.canonical_session_landmark_ts_ns(
            MarketId.US_EQ, dt.date(1992, 11, 27), event="close"
        )
        assert bf_1992_close == int(
            dt.datetime(1992, 11, 27, 19, 0, tzinfo=dt.UTC).timestamp() * 1e9
        )
        bf_2023_close = u2d.canonical_session_landmark_ts_ns(
            MarketId.US_EQ, dt.date(2023, 11, 24), event="close"
        )
        assert bf_2023_close == int(
            dt.datetime(2023, 11, 24, 18, 0, tzinfo=dt.UTC).timestamp() * 1e9
        )
        with pytest.raises(ValueError):
            u2d.canonical_session_landmark_ts_ns(
                MarketId.US_EQ, dt.date(2018, 12, 5), event="close"
            )
        with pytest.raises(ValueError):
            u2d.canonical_session_landmark_ts_ns(MarketId.CN_A, dt.date(2023, 10, 4), event="close")

        # Executable intraday label cannot mature on closed Saturday (2023-07-22) or CN lunch.
        sat_ts = int(dt.datetime(2023, 7, 22, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9)
        with pytest.raises(ValueError):
            hl.resolve_intraday_active_window_ns(MarketId.US_EQ, sat_ts, 60)

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=500),
        shock=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        n_extra=st.integers(min_value=1, max_value=4),
    )
    def test_prop_ta6_open_session_leaf_non_backdating_and_int64_min_nat_exclusion(
        self,
        seed: int,
        shock: float,
        n_extra: int,
    ) -> None:
        """Open-session short leaves NEVER backdate when future sessions append; INT64_MIN NaT peers
        excluded.

        Covers: Pass 3B P0-9, P0-10, P2-6.
        """
        g = torch.Generator().manual_seed(seed)
        tssa = st_mod.TemporalSSA(
            d_model=8,
            n_heads=2,
            n_kv_heads=2,
            block_size=4,
            top_k_blocks=2,
            window_size=4,
            dense_threshold=2,
            enabled=True,
        )
        _activate_terminal_weight(tssa.w_out.weight, seed=seed + 11, scale=0.35)
        tssa.eval()

        # Prefix: single open-session token at ts=100, dec=100.
        x1 = torch.randn(1, 2, 8, generator=g, dtype=torch.float32)
        ts1 = torch.tensor([[100, 110]], dtype=torch.int64)
        dec1 = torch.tensor([[100, 110]], dtype=torch.int64)
        sess1 = torch.tensor([[0, 0]], dtype=torch.int64)

        with torch.no_grad():
            y1 = tssa(
                x1,
                ts_avail_ns=ts1,
                decision_ts_ns=dec1,
                session_ids=sess1,
                force_sparse=True,
                final_block_complete=False,
            )
            # Non-vacuousness guard: terminal w_out MUST be active so residual branch is live!
            assert float((y1 - x1).abs().max().item()) > 1e-4

            # Append strictly later unavailable session with arbitrary shock.
            x_ext = torch.cat([x1, torch.full((1, n_extra, 8), shock, dtype=torch.float32)], dim=1)
            ts_ext = torch.cat(
                [ts1, torch.tensor([[1000 + 10 * i for i in range(n_extra)]], dtype=torch.int64)],
                dim=1,
            )
            dec_ext = torch.cat(
                [dec1, torch.tensor([[1000 + 10 * i for i in range(n_extra)]], dtype=torch.int64)],
                dim=1,
            )
            sess_ext = torch.cat(
                [sess1, torch.full((1, n_extra), 1, dtype=torch.int64)],
                dim=1,
            )
            y2 = tssa(
                x_ext,
                ts_avail_ns=ts_ext,
                decision_ts_ns=dec_ext,
                session_ids=sess_ext,
                force_sparse=True,
                final_block_complete=False,
            )
        assert float((y2[:, :2, :] - y1).abs().max().item()) == 0.0

        # P2-6: final_block_complete=True without session_ids MUST raise ValueError.
        with pytest.raises(ValueError):
            tssa(
                x1,
                ts_avail_ns=ts1,
                decision_ts_ns=dec1,
                session_ids=None,
                final_block_complete=True,
            )

        # P0-10: CrossSectionalSSA excludes INT64_MIN (NaT) peer with 0.000e+00 drift.
        cssa = scs.CrossSectionalSSA(
            d_model=8, n_heads=2, n_landmarks=4, k_peer=2, dense_threshold=8
        )
        _activate_terminal_weight(cssa.w_out.weight, seed=seed + 13, scale=0.35)
        cssa.eval()
        x_cs = torch.randn(3, 8, generator=g, dtype=torch.float32)
        uids = torch.tensor([101, 102, 103], dtype=torch.int64)
        mkts = torch.tensor([1, 1, 1], dtype=torch.int64)
        insts = torch.tensor([1, 1, 1], dtype=torch.int64)
        ts_a = torch.tensor([1000, 1000, INT64_MIN], dtype=torch.int64)
        dec_c = torch.tensor([1000, 1000, 1000], dtype=torch.int64)
        x_cs_mut = x_cs.clone()
        x_cs_mut[2] = float(shock)
        with torch.no_grad():
            out_a = cssa(
                x_cs,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_a,
                decision_ts_ns=dec_c,
            )
            assert float((out_a[:2] - x_cs[:2]).abs().max().item()) > 1e-4
            out_b = cssa(
                x_cs_mut,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_a,
                decision_ts_ns=dec_c,
            )
        assert float((out_a[:2] - out_b[:2]).abs().max().item()) == 0.0

    @FAST_SETTINGS
    @given(
        t0=st.integers(
            min_value=EARLIEST_VALID_TS_NS + NS_PER_DAY,
            max_value=SEAL_CUTOFF_TS_NS - 10 * NS_PER_DAY,
        ),
        delay_ns=st.integers(min_value=10, max_value=NS_PER_DAY),
        bad_payload=st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e200]),
    )
    def test_prop_ta7_immature_future_payload_zero_bleed_and_monotonic_clock(
        self,
        t0: int,
        delay_ns: int,
        bad_payload: float,
    ) -> None:
        """Immature future NaN/Inf/huge payloads cause literal 0.000e+00 drift prior to maturity +
        clock rollback fails.

        Covers: P0-B2-2, P2-B2-4, B5 deferred queues.
        """
        t_mat = t0 + delay_ns
        t_mid = t0 + delay_ns // 2
        if t_mid >= t_mat:
            t_mid = t0

        # 1. RegimeShiftKillSwitch (B2)
        ks_clean = rkt.RegimeShiftKillSwitch(rkt.KillSwitchConfig(nonfinite_policy="raise"))
        ks_poison = rkt.RegimeShiftKillSwitch(rkt.KillSwitchConfig(nonfinite_policy="raise"))
        d_c = ks_clean.step(
            decision_ts_ns=t0,
            realized_loss=0.0,
            var_loss=0.01,
            es_loss=0.02,
            bet_start_ts_ns=t0,
            bet_matured_ts_ns=t_mat,
        )
        d_p = ks_poison.step(
            decision_ts_ns=t0,
            realized_loss=bad_payload,
            var_loss=0.01,
            es_loss=0.02,
            bet_start_ts_ns=t0,
            bet_matured_ts_ns=t_mat,
        )
        assert d_c.gross_exposure_cap == d_p.gross_exposure_cap
        assert d_c.regime_alert_level == d_p.regime_alert_level

        # Clock rollback MUST raise ValueError
        with pytest.raises(ValueError):
            ks_clean.step(decision_ts_ns=t0 - 1)

        # 2. CausalAdaHedgeFixedShareAggregator (B5)
        agg_c = sdm.CausalAdaHedgeFixedShareAggregator(
            sdm.AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        agg_p = sdm.CausalAdaHedgeFixedShareAggregator(
            sdm.AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        agg_c.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t0,
            matured_ts_ns=t_mat,
            losses=[0.1] * 5,
        )
        agg_p.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t0,
            matured_ts_ns=t_mat,
            losses=[bad_payload] * 5,
        )
        wc = agg_c.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_mid)
        wp = agg_p.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_mid)
        assert float(np.max(np.abs(wc - wp))) == 0.0
        with pytest.raises(ValueError):
            agg_c.get_weights(
                MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_mid - 1
            )

        # 3. ConformalDecisionEValueGovernor (B5)
        gov_c = sdm.ConformalDecisionEValueGovernor(
            sdm.ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        gov_p = sdm.ConformalDecisionEValueGovernor(
            sdm.ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        gov_c.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t0,
            matured_ts_ns=t_mat,
            decision_loss=0.05,
            net_return=0.01,
        )
        gov_p.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t0,
            matured_ts_ns=t_mat,
            decision_loss=bad_payload,
            net_return=bad_payload,
        )
        gc = gov_c.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t_mid,
            killswitch_gross_cap=1.0,
        )
        gp = gov_p.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t_mid,
            killswitch_gross_cap=1.0,
        )
        assert gc.effective_gross_cap == gp.effective_gross_cap
        assert gc.cdt_lambda == gp.cdt_lambda
        with pytest.raises(ValueError):
            gov_c.step(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=t_mid - 1,
                killswitch_gross_cap=1.0,
            )


# ===========================================================================
# GROUP 2: ISOLATION, PREFIX & EQUIVARIANCE ALGEBRA
# ===========================================================================


class TestIsolationEquivarianceProperties:
    """Formal invariants for FM-8 fwd+bwd zero-bleed, permutation equivariance, prefix invariance,
    5-family closure.
    """

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=500),
        pert=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    )
    def test_prop_iso1_fm8_forward_and_backward_zero_bleed(self, seed: int, pert: float) -> None:
        """Hard FM-8 (market_id, instrument_type) literal 0.000e+00 zero-bleed in BOTH forward AND
        backward gradients.

        Covers: Pass 1B/3B P0-14, P1-B2-8, P1-B3-4, B5/B6 FM-8 isolation.
        """
        g = torch.Generator().manual_seed(seed)
        t0 = 1_600_000_000_000_000_000

        # 1. CrossSectionalSSA (Tier A): US (idx 0,1) vs CN (idx 2,3) with active w_out!
        cssa = scs.CrossSectionalSSA(
            d_model=8, n_heads=2, n_landmarks=4, k_peer=2, dense_threshold=8
        )
        _activate_terminal_weight(cssa.w_out.weight, seed=seed + 17, scale=0.35)
        x_base = torch.randn(4, 8, generator=g, dtype=torch.float32)
        uids = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
        mkts = torch.tensor(
            [int(MarketId.US_EQ), int(MarketId.US_EQ), int(MarketId.CN_A), int(MarketId.CN_A)],
            dtype=torch.int64,
        )
        insts = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        )
        ts_a = torch.full((4,), t0, dtype=torch.int64)
        dec_c = torch.full((4,), t0, dtype=torch.int64)

        xa = x_base.clone().requires_grad_(True)
        xb = x_base.clone()
        xb[2:] = xb[2:] + float(pert)
        xb.requires_grad_(True)
        oa = cssa(
            xa,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_a,
            decision_ts_ns=dec_c,
        )
        ob = cssa(
            xb,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_a,
            decision_ts_ns=dec_c,
        )
        # Non-vacuousness: residual attention branch MUST be active!
        assert float((oa[:2] - xa[:2]).abs().max().item()) > 1e-4
        assert float((oa[:2] - ob[:2]).abs().max().item()) == 0.0
        oa[:2].sum().backward()
        ob[:2].sum().backward()
        assert xa.grad is not None and xb.grad is not None
        assert float((xa.grad[:2] - 1.0).abs().max().item()) > 1e-5
        assert float((xa.grad[:2] - xb.grad[:2]).abs().max().item()) == 0.0
        assert float(xa.grad[2:].abs().max().item()) == 0.0

        # 2. OrthogonalRegimeMoERouter (B2, isolated_prior): active w_out across distinct FM-8
        # partitions!
        moe = rkt.OrthogonalRegimeMoERouter(
            rkt.OrthogonalRegimeMoEConfig(
                hidden_dim=8,
                n_experts=4,
                expert_ffn_dim=8,
                top_k=1,
                load_balance_mode="isolated_prior",
                enabled=True,
            )
        )
        _activate_terminal_weight(moe.w_out.weight, seed=seed + 19, scale=0.35)
        h_moe_base = torch.randn(1, 2, 8, generator=g, dtype=torch.float64)
        hm1 = h_moe_base.clone().requires_grad_(True)
        hm2 = h_moe_base.clone()
        hm2[0, 1] = hm2[0, 1] + float(pert)
        hm2.requires_grad_(True)
        p_us = (int(MarketId.US_EQ) << 4) | int(InstrumentType.SINGLE_STOCK_US)
        p_cn = (int(MarketId.CN_A) << 4) | int(InstrumentType.SINGLE_STOCK_CN)
        p_ids = torch.tensor([[p_us, p_cn]], dtype=torch.int64)
        # Illegal cross-market partition code (e.g., CN_A | US_ETF = 34) MUST fail closed (P1-B2-7)!
        with pytest.raises(ValueError):
            moe(
                hm1.detach(),
                fm8_partition_id=torch.tensor([[p_us, 34]], dtype=torch.int64),
                decision_ts_ns=t0,
                return_details=True,
            )
        om1 = moe(hm1, fm8_partition_id=p_ids, decision_ts_ns=t0, return_details=True)
        om2 = moe(hm2, fm8_partition_id=p_ids, decision_ts_ns=t0, return_details=True)
        assert float((om1.output[0, 0] - hm1[0, 0]).abs().max().item()) > 1e-4
        assert float((om1.output[0, 0] - om2.output[0, 0]).abs().max().item()) == 0.0
        (om1.output[0, 0].sum() + om1.load_balance_loss).backward()
        (om2.output[0, 0].sum() + om2.load_balance_loss).backward()
        assert hm1.grad is not None and hm2.grad is not None
        assert float((hm1.grad[0, 0] - 1.0).abs().max().item()) > 1e-5
        assert float((hm1.grad[0, 0] - hm2.grad[0, 0]).abs().max().item()) == 0.0

        # 3. V15IntraFamilyCoupling.compute_end_to_end_decision_head (B6) with active
        # decision_score_w_out and non-vacuous quadratic loss (since neutral sum(w) == 0!).
        coup = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(
                family_id="F1",
                hidden_dim=8,
                n_moe_experts=4,
                moe_ffn_dim=8,
                dfl_market_neutral=True,
                dfl_max_weight=0.5,
                dfl_gross_cap=1.0,
            )
        )
        _activate_terminal_weight(coup.decision_score_w_out.weight, seed=seed + 21, scale=0.08)
        hc_base = torch.randn(1, 4, 8, generator=g, dtype=torch.float64)
        # Ensure US pair (0, 1) has distinct hidden vectors so neutral scores are strictly non-zero
        hc_base[0, 1] = hc_base[0, 0] + torch.linspace(0.2, 0.9, 8, dtype=torch.float64)
        hc1 = hc_base.clone().requires_grad_(True)
        hc2 = hc_base.clone()
        hc2[0, 2:] = hc2[0, 2:] + float(pert)
        hc2.requires_grad_(True)
        m_row = mkts.unsqueeze(0)
        i_row = insts.unsqueeze(0)
        p_budgets = {17: 0.5, 35: 0.5}
        oc1 = coup.compute_end_to_end_decision_head(
            hc1, market_ids=m_row, instrument_types=i_row, partition_gross_budgets=p_budgets
        )
        oc2 = coup.compute_end_to_end_decision_head(
            hc2, market_ids=m_row, instrument_types=i_row, partition_gross_budgets=p_budgets
        )
        # Non-vacuous interior US weights (strictly non-zero and below box cap 0.5)
        us_max = float(oc1.weights[0, :2].abs().max().item())
        assert 1e-4 < us_max < 0.499
        assert float((oc1.weights[0, :2] - oc2.weights[0, :2]).abs().max().item()) == 0.0
        (oc1.weights[0, :2] ** 2).sum().backward()
        (oc2.weights[0, :2] ** 2).sum().backward()
        assert hc1.grad is not None and hc2.grad is not None
        assert float(hc1.grad[0, :2].abs().max().item()) > 1e-6
        assert float((hc1.grad[0, :2] - hc2.grad[0, :2]).abs().max().item()) == 0.0
        assert float(hc1.grad[0, 2:].abs().max().item()) == 0.0

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=200),
        cn_shock=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    )
    def test_prop_iso2_fm8_partition_seed_and_scaler_rank_isolation(
        self,
        seed: int,
        cn_shock: float,
    ) -> None:
        """Partition-independent BLAKE2b seeds in GBDT teacher + FM-8 zero-bleed in scaler bank &
        ranks.

        Covers: P1-B1-1, P1-B1-3, P1-B1-4.
        """
        rng = np.random.default_rng(seed)
        n_sess = 40
        sess = np.arange(n_sess, dtype=np.int64)
        _, closes_cn = u2d._get_exchange_session_bounds_ns(MarketId.CN_A)
        _, closes_us = u2d._get_exchange_session_bounds_ns(MarketId.US_EQ)
        # Real consecutive XSHG & XNYS trading sessions (strictly Mode A pre-2024, P0-B1-New!).
        cn_pre = closes_cn[closes_cn < SEAL_CUTOFF_TS_NS - 10 * NS_PER_DAY]
        us_pre = closes_us[closes_us < SEAL_CUTOFF_TS_NS - 10 * NS_PER_DAY]
        dec_cn = np.asarray(cn_pre[-n_sess - 5 : -5], dtype=np.int64)
        pub_cn = dec_cn - NS_PER_HOUR
        mat_cn = dec_cn + NS_PER_HOUR
        dec_us = np.asarray(us_pre[-n_sess - 5 : -5], dtype=np.int64)
        pub_us = dec_us - NS_PER_HOUR
        mat_us = dec_us + NS_PER_HOUR

        x_cn = rng.normal(size=(n_sess, 3)).astype(np.float64)
        y_cn = (x_cn[:, 0] - 0.5 * x_cn[:, 1]).astype(np.float64)
        m_cn = np.full(n_sess, int(MarketId.CN_A), dtype=np.int64)
        i_cn = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64)

        cfg = gnr.PurgedGBDTTeacherConfig(
            backend="gbr",
            n_estimators=4,
            max_depth=2,
            learning_rate=0.5,
            min_train_sessions=12,
            val_block_sessions=5,
            purge_gap_sessions=2,
            embargo_sessions=5,
            max_horizon_sessions=1,
            calibrate_oof=False,
            seed=seed,
        )
        t_cn_only = gnr.PurgedGBDTResidualTeacher(cfg)
        res_cn_only = t_cn_only.fit_predict_oof(
            x_cn,
            y_cn,
            session_ids=sess,
            market_ids=m_cn,
            instrument_types=i_cn,
            decision_ts_ns=dec_cn,
            public_avail_ts_ns=pub_cn,
            matured_at_ts_ns=mat_cn,
        )

        # Add an earlier-sorting US partition with arbitrary shock -> CN OOF must have 0.000e+00
        # drift!
        x_us = rng.normal(loc=cn_shock, scale=2.0, size=(n_sess, 3)).astype(np.float64)
        y_us = rng.normal(loc=cn_shock, size=n_sess).astype(np.float64)
        m_us = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
        i_us = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

        t_both = gnr.PurgedGBDTResidualTeacher(cfg)
        res_both = t_both.fit_predict_oof(
            np.vstack([x_us, x_cn]),
            np.concatenate([y_us, y_cn]),
            session_ids=np.concatenate([sess, sess]),
            market_ids=np.concatenate([m_us, m_cn]),
            instrument_types=np.concatenate([i_us, i_cn]),
            decision_ts_ns=np.concatenate([dec_us, dec_cn]),
            public_avail_ts_ns=np.concatenate([pub_us, pub_cn]),
            matured_at_ts_ns=np.concatenate([mat_us, mat_cn]),
        )
        cn_slice = res_both.oof_predictions[n_sess:]
        valid = np.isfinite(res_cn_only.oof_predictions)
        assert bool(np.array_equal(valid, np.isfinite(cn_slice)))
        if valid.any():
            assert (
                float(np.max(np.abs(res_cn_only.oof_predictions[valid] - cn_slice[valid]))) == 0.0
            )

        # Cross-sectional ranks: cross-session & cross-partition 0.000e+00 isolation + zero-sum.
        vals = np.array([1.0, 2.0, 3.0, cn_shock], dtype=np.float64)
        r_sess = np.array([0, 0, 0, 1], dtype=np.int64)
        r_dec = np.array([dec_us[0], dec_us[0], dec_us[0], dec_us[1]], dtype=np.int64)
        r_mkt = np.full(4, int(MarketId.US_EQ), dtype=np.int64)
        r_inst = np.full(4, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
        ranks = u2d.compute_fm8_cross_sectional_ranks(
            vals, r_mkt, r_inst, session_ids=r_sess, decision_ts_ns=r_dec
        )
        np.testing.assert_allclose(ranks[:3], [-1.0, 0.0, 1.0], rtol=0.0, atol=1e-15)
        assert ranks[3] == 0.0
        assert abs(float(np.sum(ranks[:3]))) <= 1e-12

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=500),
        perm=st.permutations([0, 1, 2, 3]),
    )
    def test_prop_iso3_literal_permutation_equivariance(self, seed: int, perm: list[int]) -> None:
        """Permutation equivariance across CrossSectionalSSA, DFL (B4 & B5), B6 DecisionHead, and
        CapacityRouter.

        Covers: Pass 1B/3B permutation equivariance, P0-B4-1, P1-B3-9.
        """
        g = torch.Generator().manual_seed(seed)
        p_idx = torch.tensor(perm, dtype=torch.int64)
        inv_perm = [0] * 4
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        inv_idx = torch.tensor(inv_perm, dtype=torch.int64)
        t0 = 1_600_000_000_000_000_000

        # 1. CrossSectionalSSA: exact 0.000e+00 permutation equivariance (canonical UID sort
        # inside, with active non-zero w_out!).
        cssa = scs.CrossSectionalSSA(
            d_model=8, n_heads=2, n_landmarks=4, k_peer=3, dense_threshold=8
        )
        _activate_terminal_weight(cssa.w_out.weight, seed=seed + 23, scale=0.35)
        cssa.eval()
        x = torch.randn(4, 8, generator=g, dtype=torch.float32)
        uids = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        mkts = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
        insts = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
        ts = torch.full((4,), t0, dtype=torch.int64)
        with torch.no_grad():
            o1 = cssa(
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts,
                decision_ts_ns=ts,
            )
            assert float((o1 - x).abs().max().item()) > 1e-4
            o2 = cssa(
                x[p_idx],
                asset_uid=uids[p_idx],
                market_id=mkts[p_idx],
                instrument_type=insts[p_idx],
                ts_avail_ns=ts,
                decision_ts_ns=ts,
            )
        assert float((o2[inv_idx] - o1).abs().max().item()) == 0.0

        # 2. B4 DifferentiableDFLPortfolioLayer permutation equivariance
        dfl4 = mse.DifferentiableDFLPortfolioLayer(
            market_neutral=True, max_weight=0.35, gross_cap=1.0, init_output_gate=1.0, enabled=True
        )
        scores = torch.randn(1, 4, generator=g, dtype=torch.float64)
        w1, _, _, _ = dfl4.project_weights(scores)
        w2, _, _, _ = dfl4.project_weights(scores[:, p_idx])
        assert float((w2[:, inv_idx] - w1).abs().max().item()) <= 1e-12

        # 3. B4 CapacityAwareLiquidityRouter permutation equivariance (including zero-impact ties!)
        router = cnr.CapacityAwareLiquidityRouter(max_single_weight=0.5)
        cands = [
            cnr.CapacityCandidateAsset(
                asset_uid=100 + i,
                symbol=f"SYM{i}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=t0,
                p_mid_primary=100.0,
                r_hat_cons_long=0.04 if i < 2 else 0.03,
                r_hat_cons_short=-0.04,
                adv_21d_nominal=5e7,
                sigma_daily=0.02,
                adv_avail_ts_ns=t0 - NS_PER_HOUR,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=t0 - NS_PER_HOUR,
                y_impact=0.0 if i < 2 else 0.6,
                eta_quad=0.0 if i < 2 else 0.05,
                phi_max=0.05,
            )
            for i in range(4)
        ]
        r1 = router.route_capital(cands, target_aum_base=1e6, portfolio_decision_ts_ns=t0)
        r2 = router.route_capital(
            [cands[i] for i in perm], target_aum_base=1e6, portfolio_decision_ts_ns=t0
        )
        m1 = {a.asset_uid: a.routed_notional_base for a in r1.assessments}
        m2 = {a.asset_uid: a.routed_notional_base for a in r2.assessments}
        assert max(abs(m1[k] - m2[k]) for k in m1) <= 1e-9

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=300),
        future_shock=st.floats(
            min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False
        ),
        ext_len=st.integers(min_value=1, max_value=6),
    )
    def test_prop_iso4_exact_prefix_invariance_across_extensions(
        self,
        seed: int,
        future_shock: float,
        ext_len: int,
    ) -> None:
        """Exact 0.000e+00 prefix invariance across length/threshold/block extensions.

        Covers: Pass 3B 3B-P1-3, P0-9, P1-B1-2, P1-18, 3A-P0-1.
        """
        g = torch.Generator().manual_seed(seed)
        # 1. TemporalSSA crossing dense_threshold=8 -> 8 + ext_len (bit-identical 0.000e+00 prefix
        # with active non-zero w_out!).
        tssa = st_mod.TemporalSSA(
            d_model=8,
            n_heads=2,
            n_kv_heads=2,
            block_size=4,
            top_k_blocks=2,
            window_size=4,
            dense_threshold=8,
            enabled=True,
        )
        _activate_terminal_weight(tssa.w_out.weight, seed=seed + 29, scale=0.35)
        tssa.eval()
        x_pref = torch.randn(1, 8, 8, generator=g, dtype=torch.float32)
        ts_pref = torch.arange(1, 9, dtype=torch.int64).unsqueeze(0) * NS_PER_DAY
        x_full = torch.cat(
            [x_pref, torch.full((1, ext_len, 8), future_shock, dtype=torch.float32)], dim=1
        )
        ts_full = torch.arange(1, 9 + ext_len, dtype=torch.int64).unsqueeze(0) * NS_PER_DAY
        with torch.no_grad():
            y_pref = tssa(x_pref, ts_avail_ns=ts_pref, decision_ts_ns=ts_pref)
            assert float((y_pref - x_pref).abs().max().item()) > 1e-4
            y_full = tssa(x_full, ts_avail_ns=ts_full, decision_ts_ns=ts_full)
        assert float((y_full[:, :8, :] - y_pref).abs().max().item()) == 0.0

        # 2. fracdiff_ffd_causal_fp64 & causal_rolling_zscore_1d: appending arbitrary future shock
        # -> 0.000e+00 drift (n_pref=320 > FFD window=282 so >= 16 finite outputs ALWAYS verified!).
        rng = np.random.default_rng(seed)
        n_pref = 320
        s_pref = rng.normal(loc=10.0, scale=1.0, size=n_pref)
        s_ext = np.concatenate([s_pref, np.full(ext_len, future_shock)])
        f_pref = znp.fracdiff_ffd_causal_fp64(s_pref, d=0.4, thresh=1e-4)
        f_ext = znp.fracdiff_ffd_causal_fp64(s_ext, d=0.4, thresh=1e-4)
        ok_f = np.isfinite(f_pref)
        assert int(ok_f.sum()) >= 16
        assert bool(np.array_equal(ok_f, np.isfinite(f_ext[:n_pref])))
        assert float(np.max(np.abs(f_pref[ok_f] - f_ext[:n_pref][ok_f]))) == 0.0

        z_pref = cdi.causal_rolling_zscore_1d(s_pref, window=16, min_obs=8)
        z_ext = cdi.causal_rolling_zscore_1d(s_ext, window=16, min_obs=8)
        ok_z = np.isfinite(z_pref)
        assert int(ok_z.sum()) >= 16
        assert bool(np.array_equal(ok_z, np.isfinite(z_ext[:n_pref])))
        assert float(np.max(np.abs(z_pref[ok_z] - z_ext[:n_pref][ok_z]))) == 0.0

        # 3. BVC volume clock (multiscale_phd_context): exact prefix invariance on future tape
        # append (sufficient volume so >= 2 completed VPIN buckets ALWAYS verified!).
        c_p = np.exp(np.cumsum(rng.normal(0.0, 0.01, size=12))) * 100.0
        v_p = rng.uniform(40.0, 80.0, size=12)
        c_e = np.concatenate([c_p, np.full(ext_len, max(abs(future_shock), 1.0))])
        v_e = np.concatenate([v_p, np.full(ext_len, 1e4)])
        bvc_p = mpc.bvc_volume_clock_toxicity_fp64(c_p, v_p, bucket_volume=40.0, n_vpin_buckets=4)
        bvc_e = mpc.bvc_volume_clock_toxicity_fp64(c_e, v_e, bucket_volume=40.0, n_vpin_buckets=4)
        np.testing.assert_array_equal(
            bvc_p["completed_buckets_cum"], bvc_e["completed_buckets_cum"][:12]
        )
        ok_v = np.isfinite(bvc_p["vpin_volume_clock"])
        assert int(ok_v.sum()) >= 1
        assert (
            float(
                np.max(
                    np.abs(bvc_p["vpin_volume_clock"][ok_v] - bvc_e["vpin_volume_clock"][:12][ok_v])
                )
            )
            == 0.0
        )

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=300),
        scale=st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_iso5_disabled_zero_drift_single_zero_and_rng_isolation(
        self,
        seed: int,
        scale: float,
    ) -> None:
        """enabled=False => 0.000e+00 pass-through & zero RNG consumption; Single-Zero W_out=0
        step-0 identity + live grad.

        Covers: Pass 1B P1-14, P1-B1-5, P1-B4-5, B5/B6 additive-only guarantees.
        """
        g = torch.Generator().manual_seed(seed)

        # 1. Global RNG isolation on disabled construction for B5 & B6 additive modules.
        rng0 = torch.get_rng_state().clone()
        sk_dis = sdm.DistributionalSpectralKellyHead(sdm.SpectralKellyConfig(enabled=False))
        dfl5_dis = sdm.SmoothProximalFactorNeutralDFLLayer(sdm.ProximalDFLConfig(enabled=False))
        ow_dis = sdm.DifferentiableMultiHorizonOWScheduler(sdm.MultiHorizonOWConfig(enabled=False))
        nash_dis = sdm.DifferentiableEntropicNashLayer(enabled=False)
        coup_dis = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(
                family_id="F1", hidden_dim=8, n_moe_experts=4, moe_ffn_dim=8, enabled=False
            )
        )
        rng1 = torch.get_rng_state()
        assert bool(torch.equal(rng0, rng1)), "Disabled module init mutated global torch RNG!"

        # 2. enabled=False => literal 0.000e+00 pass-through even with ACTIVATED non-zero terminal
        # weights (strictly non-coincidental bypass, P1-3!).
        _activate_terminal_weight(coup_dis.trunk_w_out.weight, seed=seed + 31, scale=0.35)
        _activate_terminal_weight(sk_dis.out_proj.weight, seed=seed + 33, scale=0.35)
        h = torch.randn(1, 3, 8, generator=g, dtype=torch.float64) * scale
        h_out, _ = coup_dis(h)
        assert float((h_out - h).abs().max().item()) == 0.0
        # Counterfactual: enabling coup with the same activated trunk_w_out produces non-zero delta!
        coup_en = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(
                family_id="F1", hidden_dim=8, n_moe_experts=4, moe_ffn_dim=8, enabled=True
            )
        )
        coup_en.load_state_dict(coup_dis.state_dict())
        h_en, _ = coup_en(h)
        assert float((h_en - h).abs().max().item()) > 1e-6

        q19 = torch.linspace(-0.2, 0.2, 19, dtype=torch.float64).view(1, 1, 19) * scale
        base_s = torch.randn(1, 1, generator=g, dtype=torch.float64) * scale
        sk_out = sk_dis(q19, base_s)
        assert float((sk_out.score_out - base_s).abs().max().item()) == 0.0
        sk_en = sdm.DistributionalSpectralKellyHead(sdm.SpectralKellyConfig(enabled=True))
        sk_en.load_state_dict(sk_dis.state_dict())
        assert float((sk_en(q19, base_s).score_out - base_s).abs().max().item()) > 1e-6

        sc4 = torch.randn(1, 2, 4, generator=g, dtype=torch.float64) * scale
        rt4 = torch.randn(1, 2, 4, generator=g, dtype=torch.float64) * 0.01
        pw4 = torch.tensor([[0.1, -0.1, 0.05, -0.05]], dtype=torch.float64)
        bw4 = torch.full((1, 2, 4), 0.05, dtype=torch.float64)
        dfl5_out = dfl5_dis(sc4, rt4, prev_weights=pw4, baseline_weights=bw4)
        pw4_exp = pw4.unsqueeze(1).expand_as(dfl5_out.weights)
        assert float((dfl5_out.weights - pw4_exp).abs().max().item()) == 0.0
        assert float(dfl5_out.trades.abs().max().item()) == 0.0
        assert float(dfl5_out.total_loss.item()) == 0.0
        # Also test bit-exact 0.000e+00 delegation when wrapping base_dfl with enabled=False
        base_dfl = mse.DifferentiableDFLPortfolioLayer(
            market_neutral=True, max_weight=0.35, gross_cap=1.0, init_output_gate=1.0, enabled=True
        )
        dfl5_wrap = sdm.SmoothProximalFactorNeutralDFLLayer(
            sdm.ProximalDFLConfig(enabled=False), base_dfl=base_dfl
        )
        ref_b4 = base_dfl(sc4[0], rt4[0], prev_weights=pw4[0])
        wrap_out = dfl5_wrap(sc4[0], rt4[0], prev_weights=pw4[0])
        assert float((wrap_out.weights - ref_b4.weights).abs().max().item()) == 0.0
        assert float((wrap_out.total_loss - ref_b4.total_loss).abs().item()) == 0.0

        # B4 DifferentiableDFLPortfolioLayer enabled=False preserves prev_weights & 0.0 loss
        # (P1-B4-5)
        dfl4_dis = mse.DifferentiableDFLPortfolioLayer(enabled=False)
        dfl4_out = dfl4_dis(sc4[0], rt4[0], prev_weights=pw4[0])
        assert float(dfl4_out.total_loss.item()) == 0.0
        assert (
            float(
                (dfl4_out.weights - pw4[0].unsqueeze(0).expand_as(dfl4_out.weights))
                .abs()
                .max()
                .item()
            )
            == 0.0
        )

        # B5 OW enabled=False returns exact baseline_weights
        ow_out = ow_dis(sc4[0], pw4[0], baseline_weights=bw4[0])
        assert float((ow_out.weights - bw4[0]).abs().max().item()) == 0.0

        # B5 EntropicNash enabled=False returns exact baseline strategies
        b_row = torch.tensor([0.3, 0.7], dtype=torch.float64)
        b_col = torch.tensor([0.6, 0.4], dtype=torch.float64)
        n_out = nash_dis(
            torch.randn(2, 2, generator=g, dtype=torch.float64),
            baseline_row=b_row,
            baseline_col=b_col,
        )
        assert float((n_out.row_strategy - b_row).abs().max().item()) == 0.0
        assert float((n_out.col_strategy - b_col).abs().max().item()) == 0.0

        # 3. Single-Zero W_out=0 step-0 exact identity + live step-0 non-zero W_out grad (P1-B1-5).
        tab_model = gnr.TabularNeuralResidualModel(
            tabular_dim=4,
            hidden_dim=8,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=0,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
            enable_tree_branch=True,
            use_gbdt_direct_skip=True,
            init_seed=seed,
        ).double()
        x_tab = torch.randn(4, 4, generator=g, dtype=torch.float64) * scale
        anchor = torch.randn(4, 1, generator=g, dtype=torch.float64) * scale
        pred0 = tab_model(x_tab, gbdt_oof_pred=anchor)
        assert float((pred0 - anchor.squeeze(-1)).abs().max().item()) == 0.0
        ((pred0 - (anchor.squeeze(-1) + 1.0)) ** 2).mean().backward()
        w_out_grad = tab_model.tree_branch.w_out.weight.grad
        assert w_out_grad is not None and float(w_out_grad.abs().max().item()) > 0.0

    @FAST_SETTINGS
    @given(
        bad_name=st.text(min_size=0, max_size=12).filter(
            lambda s: s.strip().upper() not in CANONICAL_5_FAMILIES
        ),
    )
    def test_prop_iso6_strict_five_family_closure_f1_to_f5_only(self, bad_name: str) -> None:
        """Strict 5-family closure: ONLY F1..F5 are canonical families; ANY 6th/silo string fails
        closed.

        Covers: #1677, #1682 across families/adapter_registry, B5 sota_decision_models, B6
        intra_family_deep_coupling.
        """
        assert tuple(fam_reg.CANONICAL_FAMILY_IDS) == CANONICAL_5_FAMILIES
        assert tuple(idc.V15FamilyHookRegistry.canonical_families()) == CANONICAL_5_FAMILIES

        # Explicitly check canonical 5 succeed
        for fid in CANONICAL_5_FAMILIES:
            assert idc.assert_canonical_family_id(fid) == fid

        # Any string outside F1..F5 MUST fail closed in B6 registry and B5 configs
        with pytest.raises((ValueError, KeyError, PermissionError, TypeError)):
            idc.assert_canonical_family_id(bad_name)
        with pytest.raises((ValueError, KeyError, TypeError)):
            sdm.AdaHedgeConfig(member_names=("m0",), member_families={"m0": bad_name})
        with pytest.raises((ValueError, KeyError, TypeError)):
            sdm.ConformalEValueConfig(sleeve_names=("s0",), sleeve_families={"s0": bad_name})

        # Explicitly reject legacy standalone silo names
        for silo in ("F6", "F0", "OMNI", "3MEM", "V12_6", "V12_5", "B5", "B6"):
            with pytest.raises((ValueError, KeyError, PermissionError)):
                idc.assert_canonical_family_id(silo)

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=300),
        n_valid=st.integers(min_value=0, max_value=3),
        poison=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    )
    def test_prop_iso7_era_absent_masked_nan_zero_fwd_and_bwd_contamination(
        self,
        seed: int,
        n_valid: int,
        poison: float,
    ) -> None:
        """Masked / ERA_ABSENT (-1) NaN/Inf NEVER contaminates forward loss or active gradients.

        Covers: P1-B2-3, P1-B3-7, P0-B1-4, B6 ERA_ABSENT honesty.
        """
        g = torch.Generator().manual_seed(seed)
        n_total = 4
        z = torch.randn(n_total, 4, generator=g, dtype=torch.float64)
        mask = torch.zeros(n_total, dtype=torch.bool)
        if n_valid > 0:
            mask[:n_valid] = True
        z[~mask] = poison
        z.requires_grad_(True)

        # 1. VICReg & SIGReg (B2): 0-valid, 1-valid, and multi-valid with masked NaN/Inf -> finite
        # loss & zero padded grad (and canonical inactive -1 partition on masked rows, P1-B2-Add2).
        p_vr = torch.where(
            mask,
            torch.full((n_total,), 17, dtype=torch.int64),
            torch.full((n_total,), -1, dtype=torch.int64),
        )
        vr = mpj.vicreg_anticollapse_loss_fp64(z, valid_mask=mask, fm8_partition_ids=p_vr)
        assert torch.isfinite(vr.total_anticollapse_loss)
        vr.total_anticollapse_loss.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()
        assert float(z.grad[~mask].abs().max().item()) == 0.0

        z2 = z.detach().clone().requires_grad_(True)
        sr = mpj.sigreg_anticollapse_loss_fp64(
            z2,
            valid_mask=mask,
            n_slices=8,
            n_knots=9,
            allow_unkeyed_single_partition=True,
        )
        assert torch.isfinite(sr)
        sr.backward()
        assert z2.grad is not None and torch.isfinite(z2.grad).all()
        assert float(z2.grad[~mask].abs().max().item()) == 0.0

        # 2. B6 V15IntraFamilyCoupling.apply_jepa_physics_conditioning: ERA_ABSENT (-1) with NaN ->
        # 0.000e+00 drift & zero grad (with jepa_w_out.weight explicitly activated, P0-1!).
        coup = idc.V15IntraFamilyCoupling(
            idc.V15DeepCouplingConfig(family_id="F1", hidden_dim=4, physics_latent_dim=4)
        )
        _activate_terminal_weight(coup.jepa_w_out.weight, seed=seed + 37, scale=0.35)
        h_in = torch.randn(1, n_total, 4, generator=g, dtype=torch.float64, requires_grad=True)
        phys = torch.randn(1, n_total, 4, generator=g, dtype=torch.float64)
        era = torch.where(
            mask,
            torch.ones(n_total, dtype=torch.int8),
            torch.full((n_total,), -1, dtype=torch.int8),
        ).unsqueeze(0)
        phys[0, ~mask] = poison
        phys.requires_grad_(True)
        out_p = coup.apply_jepa_physics_conditioning(h_in, physics_latent=phys, era_mask=era)
        assert torch.isfinite(out_p).all()
        # Non-vacuousness: active valid rows MUST be genuinely modulated by physics_latent!
        if n_valid > 0:
            assert float((out_p[0, :n_valid] - h_in[0, :n_valid]).abs().max().item()) > 1e-4
        # Masked rows MUST be bit-identical pass-through to h_in!
        assert float((out_p[0, ~mask] - h_in[0, ~mask]).abs().max().item()) == 0.0
        (out_p**2).sum().backward()
        assert phys.grad is not None and torch.isfinite(phys.grad).all()
        if n_valid > 0:
            assert float(phys.grad[0, :n_valid].abs().max().item()) > 1e-6
        assert float(phys.grad[0, ~mask].abs().max().item()) == 0.0


# ===========================================================================
# GROUP 3: EXACT ARITHMETIC, FIXED-POINT & CONSERVATION LAWS
# ===========================================================================


class TestExactArithmeticConservationProperties:
    """Formal invariants for error-free transforms, NAV conservation, C++20 0-bit parity, Farkas,
    extreme scales.
    """

    @FAST_SETTINGS
    @given(
        a=st.floats(min_value=-1e140, max_value=1e140, allow_nan=False, allow_infinity=False),
        b=st.floats(min_value=-1e140, max_value=1e140, allow_nan=False, allow_infinity=False),
        x_q32=st.integers(min_value=0, max_value=20 << 32),
    )
    def test_prop_arith1_error_free_transforms_and_exp_neg_q32(
        self,
        a: float,
        b: float,
        x_q32: int,
    ) -> None:
        """Exact Fraction EFT identities for two_sum/two_prod_f64 + <=1 ULP monotonicity for
        exp_neg_q32_py.

        Covers: Pass 1B P0-1, P1-2, exact_numerics EFTs.
        """
        # Knuth TwoSum exact identity in Q (no overflow in [-1e140, 1e140]).
        s, err = en.two_sum(a, b)
        assert (Fraction(a) + Fraction(b)) == (Fraction(s) + Fraction(err))

        # Dekker/Veltkamp TwoProd exact identity in Q whenever no subnormal underflow occurs.
        if (a == 0.0 or b == 0.0) or (abs(a) * abs(b) >= 2.0**-969):
            p, pe = en.two_prod_f64(a, b)
            assert (Fraction(a) * Fraction(b)) == (Fraction(p) + Fraction(pe))

        # Sealed exp_neg_q32_py: monotone non-increasing & <= 1 ULP vs math.exp(-x / 2^32).
        y0 = emp.exp_neg_q32_py(x_q32)
        y1 = emp.exp_neg_q32_py(x_q32 + 1)
        assert 0 <= y1 <= y0 <= (1 << 32)
        exact_f = math.exp(-float(x_q32) / float(1 << 32)) * float(1 << 32)
        assert abs(float(y0) - exact_f) <= 1.5

    @settings(derandomize=True, max_examples=3, deadline=None, database=None)
    @given(
        n_divs=st.integers(min_value=66, max_value=69),
        div_px_cents=st.integers(min_value=1, max_value=50),
        open_px_cents=st.integers(min_value=5000, max_value=9500),
    )
    def test_prop_arith2_corporate_actions_nav_conservation_relist_and_unlimited_dividends(
        self,
        n_divs: int,
        div_px_cents: int,
        open_px_cents: int,
    ) -> None:
        """NAV conservation cash + receivable + mtm == nav across >64 dividends, relists, split
        overflow, and replay.

        Covers: Pass 1A/3A P1-5, Pass 1B/3B P0-4, 2B-P0-5, 2B-P1-3, 3B-P1-2.
        """
        # 1. Tier A CorporateActionLedgerV15: exact Decimal NAV conservation + failed split rollback
        # + retry atomicity.
        ledger = ca.CorporateActionLedgerV15(initial_cash="100000.00")
        ledger.execute_trade(asset_uid=101, delta_qty="10", exec_price="100.00")
        nav0 = ledger.total_equity_femto({101: "100.00"})
        assert nav0 == 100_000 * 10**15

        # Ex-dividend conserving NAV: stock drops by d, receivable rises by qty*d -> NAV unchanged!
        d_str = f"{div_px_cents / 100:.2f}"
        ex_px = Decimal("100.00") - Decimal(d_str)
        ledger.apply_ex_dividend(
            corp_event_id="div_1",
            asset_uid=101,
            dividend_per_share=d_str,
            ex_price=ex_px,
            ex_date_iso="2023-05-01",
            pay_date_iso="2023-05-15",
        )
        assert ledger.total_equity_femto({101: ex_px}) == nav0

        # Duplicate replay of div_1 MUST fail closed without mutating NAV (fail-closed idempotence
        # guard!).
        with pytest.raises((ca.DuplicateCorporateEventError, ValueError)):
            ledger.apply_ex_dividend(
                corp_event_id="div_1",
                asset_uid=101,
                dividend_per_share=d_str,
                ex_price=ex_px,
                ex_date_iso="2023-05-01",
                pay_date_iso="2023-05-15",
            )
        assert ledger.total_equity_femto({101: ex_px}) == nav0

        # Early settlement before pay_date MUST fail closed without consuming div_1!
        with pytest.raises(ValueError):
            ledger.settle_dividend_pay_date("div_1", settlement_date_iso="2023-05-10")
        # Valid settlement on pay_date converts receivable -> cash with exact NAV conservation!
        ledger.settle_dividend_pay_date("div_1", settlement_date_iso="2023-05-15")
        assert ledger.open_receivables_femto() == 0
        assert ledger.total_equity_femto({101: ex_px}) == nav0

        # Split overflow (2^62 microshares * 2) MUST reject AND leave position & event_id untouched
        # (Pass 3A P1-5).
        ovf_ledger = ca.CorporateActionLedgerV15(initial_cash="100000000000000.00")
        huge_qty = Decimal(1 << 62) / Decimal(1_000_000)
        ovf_ledger.execute_trade(asset_uid=202, delta_qty=huge_qty, exec_price="0.000001")
        with pytest.raises((ValueError, OverflowError)):
            ovf_ledger.apply_split(
                corp_event_id="sp_ovf", asset_uid=202, ratio_num=2, ratio_den=1, ex_price="0.000001"
            )
        assert ovf_ledger.position_micro(202) == (1 << 62)

        # 2. Tier A WorldStepperV3 (C++20 backend): >64 chronological dividends (3B-P1-2), ex-date
        # missing close (2B-P0-5), and terminal delist -> explicit relist epoch transition!
        one_share = 1_000_000
        px_100 = 100 * 1_000_000_000
        init_asset = emp.AssetStateV3Py(
            asset_uid=101,
            market_id=int(MarketId.US_EQ),
            qty_micro=one_share,
            sellable_start_micro=one_share,
            last_valid_mark_px_i64=px_100,
            listing_epoch_id=1,
            tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
        )
        stepper = ws3.WorldStepperV3(
            [init_asset],
            initial_cash_femto=900 * 10**15,
            config=ws3.WorldStepperConfig(backend="cpp"),
            bridge=_get_world_bridge(),
            initial_mark_prices_i64=[px_100],
        )
        t_base = 1_600_000_000_000_000_000
        div_px = div_px_cents * 10_000_000  # 1e9 per $1
        for k in range(1, n_divs + 1):
            t_dec = t_base + (2 * k - 1) * NS_PER_DAY
            t_op = t_dec + NS_PER_HOUR
            t_cl = t_op + 6 * NS_PER_HOUR
            bar_ex = emp.BarInputV3Py(
                prev_close_px_i64=px_100,
                open_px_i64=px_100,
                close_px_i64=px_100,
                adv_micro=100 * one_share,
                sigma_q32=1 << 26,
                bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                target_delta_qty_micro=0,
                ex_corp_event_id=k,
                dividend_px_i64=div_px,
            )
            r_ex = stepper.step([bar_ex], decision_ts_ns=t_dec, open_ts_ns=t_op, close_ts_ns=t_cl)
            assert r_ex.status == emp.V15_SIM_OK
            mtm_ex = stepper.assets[0].qty_micro * stepper.assets[0].last_valid_mark_px_i64
            assert (
                r_ex.account.cash_femto + r_ex.account.receivable_femto + mtm_ex
                == r_ex.account.nav_femto
            )

            t_dec2 = t_base + (2 * k) * NS_PER_DAY
            bar_pay = emp.BarInputV3Py(
                prev_close_px_i64=px_100,
                open_px_i64=px_100,
                close_px_i64=px_100,
                adv_micro=100 * one_share,
                sigma_q32=1 << 26,
                bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                target_delta_qty_micro=0,
                pay_corp_event_id=k,
                pay_dividend_px_i64=div_px,
            )
            r_pay = stepper.step(
                [bar_pay],
                decision_ts_ns=t_dec2,
                open_ts_ns=t_dec2 + NS_PER_HOUR,
                close_ts_ns=t_dec2 + 7 * NS_PER_HOUR,
            )
            assert r_pay.status == emp.V15_SIM_OK
            assert r_pay.account.receivable_femto == 0
            mtm_pay = stepper.assets[0].qty_micro * stepper.assets[0].last_valid_mark_px_i64
            assert r_pay.account.cash_femto + mtm_pay == r_pay.account.nav_femto

        # Exact total dividend cash credited across >64 dividends (contiguous range compaction!)
        expected_cash = 900 * 10**15 + n_divs * (div_px * one_share)
        assert stepper.account.cash_femto == expected_cash
        assert stepper.assets[0].settled_range_lo == 1
        assert stepper.assets[0].settled_range_hi >= 1

        # Replay of compacted event_id=1 MUST be a 100% idempotent no-op!
        t_rep = t_base + (2 * n_divs + 2) * NS_PER_DAY
        r_rep = stepper.step(
            [
                emp.BarInputV3Py(
                    prev_close_px_i64=px_100,
                    open_px_i64=open_px_cents * 10_000_000,
                    close_px_i64=px_100,
                    adv_micro=100 * one_share,
                    sigma_q32=1 << 26,
                    bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                    target_delta_qty_micro=0,
                    ex_corp_event_id=1,
                    dividend_px_i64=div_px,
                )
            ],
            decision_ts_ns=t_rep,
            open_ts_ns=t_rep + NS_PER_HOUR,
            close_ts_ns=t_rep + 7 * NS_PER_HOUR,
        )
        assert r_rep.status == emp.V15_SIM_OK
        assert r_rep.account.cash_femto == expected_cash
        assert r_rep.account.receivable_femto == 0

        # Non-contiguous settled range (Pass 4B): settling 1001..1066 MUST NOT suppress unseen ID 1!
        init_nc = emp.AssetStateV3Py(
            asset_uid=102,
            market_id=int(MarketId.US_EQ),
            qty_micro=one_share,
            sellable_start_micro=one_share,
            last_valid_mark_px_i64=px_100,
            listing_epoch_id=1,
            tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
        )
        st_nc = ws3.WorldStepperV3(
            [init_nc],
            initial_cash_femto=900 * 10**15,
            config=ws3.WorldStepperConfig(backend="cpp"),
            bridge=_get_world_bridge(),
            initial_mark_prices_i64=[px_100],
        )
        for j in range(66):
            eid = 1001 + j
            td1 = t_base + (2 * j + 1) * NS_PER_DAY
            r1 = st_nc.step(
                [
                    emp.BarInputV3Py(
                        prev_close_px_i64=px_100,
                        open_px_i64=px_100,
                        close_px_i64=px_100,
                        adv_micro=100 * one_share,
                        sigma_q32=1 << 26,
                        bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                        target_delta_qty_micro=0,
                        ex_corp_event_id=eid,
                        dividend_px_i64=div_px,
                    )
                ],
                decision_ts_ns=td1,
                open_ts_ns=td1 + NS_PER_HOUR,
                close_ts_ns=td1 + 7 * NS_PER_HOUR,
            )
            assert r1.status == emp.V15_SIM_OK
            td2 = t_base + (2 * j + 2) * NS_PER_DAY
            r2 = st_nc.step(
                [
                    emp.BarInputV3Py(
                        prev_close_px_i64=px_100,
                        open_px_i64=px_100,
                        close_px_i64=px_100,
                        adv_micro=100 * one_share,
                        sigma_q32=1 << 26,
                        bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                        target_delta_qty_micro=0,
                        pay_corp_event_id=eid,
                        pay_dividend_px_i64=div_px,
                    )
                ],
                decision_ts_ns=td2,
                open_ts_ns=td2 + NS_PER_HOUR,
                close_ts_ns=td2 + 7 * NS_PER_HOUR,
            )
            assert r2.status == emp.V15_SIM_OK
        assert st_nc.assets[0].settled_range_lo == 1001
        td_unseen = t_base + 200 * NS_PER_DAY
        r_unseen = st_nc.step(
            [
                emp.BarInputV3Py(
                    prev_close_px_i64=px_100,
                    open_px_i64=px_100,
                    close_px_i64=px_100,
                    adv_micro=100 * one_share,
                    sigma_q32=1 << 26,
                    bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                    target_delta_qty_micro=0,
                    ex_corp_event_id=1,
                    dividend_px_i64=div_px,
                )
            ],
            decision_ts_ns=td_unseen,
            open_ts_ns=td_unseen + NS_PER_HOUR,
            close_ts_ns=td_unseen + 7 * NS_PER_HOUR,
        )
        assert r_unseen.status == emp.V15_SIM_OK
        assert r_unseen.account.receivable_femto == div_px * one_share

        # 3. Ex-date missing close (2B-P0-5: close_px_i64=0 preserves NAV via open/prev mark!)
        #    followed by terminal delist -> explicit allow_relist=1 epoch bump!
        td_miss = t_base + 202 * NS_PER_DAY
        r_miss = st_nc.step(
            [
                emp.BarInputV3Py(
                    prev_close_px_i64=px_100,
                    open_px_i64=open_px_cents * 10_000_000,
                    close_px_i64=0,
                    adv_micro=100 * one_share,
                    sigma_q32=1 << 26,
                    bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                    target_delta_qty_micro=0,
                    ex_corp_event_id=2,
                    dividend_px_i64=div_px,
                )
            ],
            decision_ts_ns=td_miss,
            open_ts_ns=td_miss + NS_PER_HOUR,
            close_ts_ns=td_miss + 7 * NS_PER_HOUR,
        )
        assert r_miss.status == emp.V15_SIM_OK
        mtm_miss = st_nc.assets[0].qty_micro * st_nc.assets[0].last_valid_mark_px_i64
        assert (
            r_miss.account.cash_femto + r_miss.account.receivable_femto + mtm_miss
            == r_miss.account.nav_femto
        )
        # Terminal delist liquidates position to recovery cash with exact NAV conservation
        td_del = t_base + 204 * NS_PER_DAY
        rec_px = 50 * 1_000_000_000
        r_del = st_nc.step(
            [
                emp.BarInputV3Py(
                    prev_close_px_i64=px_100,
                    open_px_i64=px_100,
                    close_px_i64=px_100,
                    adv_micro=100 * one_share,
                    sigma_q32=1 << 26,
                    bar_tradability_bits=emp.TRAD_BIT_DELIST_TERMINAL,
                    delist_recovery_px_i64=rec_px,
                    target_delta_qty_micro=0,
                )
            ],
            decision_ts_ns=td_del,
            open_ts_ns=td_del + NS_PER_HOUR,
            close_ts_ns=td_del + 7 * NS_PER_HOUR,
        )
        assert r_del.status == emp.V15_SIM_OK
        assert st_nc.assets[0].qty_micro == 0 and st_nc.assets[0].delisted_permanently == 1
        assert r_del.account.cash_femto + r_del.account.receivable_femto == r_del.account.nav_femto
        # Explicit relist increments listing_epoch_id and clears delisted_permanently
        td_rel = t_base + 206 * NS_PER_DAY
        r_rel = st_nc.step(
            [
                emp.BarInputV3Py(
                    prev_close_px_i64=px_100,
                    open_px_i64=px_100,
                    close_px_i64=px_100,
                    adv_micro=100 * one_share,
                    sigma_q32=1 << 26,
                    bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
                    allow_relist=1,
                    target_delta_qty_micro=0,
                )
            ],
            decision_ts_ns=td_rel,
            open_ts_ns=td_rel + NS_PER_HOUR,
            close_ts_ns=td_rel + 7 * NS_PER_HOUR,
        )
        assert r_rel.status == emp.V15_SIM_OK
        assert st_nc.assets[0].delisted_permanently == 0
        assert st_nc.assets[0].listing_epoch_id == 2

    @HEAVY_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=200),
        qty_delta=st.integers(min_value=-500_000, max_value=500_000),
        flag_bool=st.booleans(),
    )
    def test_prop_arith3_cpp20_python_zero_bit_sha256_parity_and_rollback(
        self,
        seed: int,
        qty_delta: int,
        flag_bool: bool,
    ) -> None:
        """0-bit C++20 <-> Python SHA-256 parity + bool wire flags +
        INT64_MIN/UINT32_MAX/reserved-byte guards.

        Covers: Pass 1B/3B P0-3, P1-1, 3B-P2-1, P1-B4-1, P1-B4-2, P1-B4-3.
        """
        t0 = 1_600_000_000_000_000_000
        px = 100 * 1_000_000_000
        one_share = 1_000_000

        # 1. Tier A WorldStepperV3 C++20 <-> Python verify_parity (incl. bool wire flags 3B-P2-1!)
        init_a = emp.AssetStateV3Py(
            asset_uid=101,
            market_id=int(MarketId.US_EQ),
            qty_micro=one_share,
            sellable_start_micro=one_share,
            last_valid_mark_px_i64=px,
            listing_epoch_id=1,
            tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
        )
        st_par = ws3.WorldStepperV3(
            [init_a],
            initial_cash_femto=1_000_000 * 10**15,
            config=ws3.WorldStepperConfig(world_seed=seed, backend="verify_parity"),
            bridge=_get_world_bridge(),
            initial_mark_prices_i64=[px],
        )
        bar_ok = emp.BarInputV3Py(
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            adv_micro=100 * one_share,
            sigma_q32=1 << 26,
            bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
            target_delta_qty_micro=qty_delta,
            uptick_flag=flag_bool,  # type: ignore[arg-type]
            new_session_day=flag_bool,  # type: ignore[arg-type]
            has_book_l2=False,  # type: ignore[arg-type]
        )
        rec = st_par.step(
            [bar_ok],
            decision_ts_ns=t0,
            open_ts_ns=t0 + NS_PER_HOUR,
            close_ts_ns=t0 + 7 * NS_PER_HOUR,
        )
        assert rec.status == emp.V15_SIM_OK
        assert len(rec.step_sha256) == 64

        # INT64_MIN target_delta_qty_micro & reserved tradability bits MUST fail closed identically
        # in C++20 & Python AND roll back account + asset state bit-for-bit (P0-3, P1-3)!
        acc_before = replace(st_par.account)
        asset_before = replace(st_par.assets[0])
        bar_min = emp.BarInputV3Py(
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            adv_micro=100 * one_share,
            sigma_q32=1 << 26,
            bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN,
            target_delta_qty_micro=INT64_MIN,
        )
        t1 = t0 + NS_PER_DAY
        with pytest.raises((ValueError, RuntimeError)):
            st_par.step(
                [bar_min],
                decision_ts_ns=t1,
                open_ts_ns=t1 + NS_PER_HOUR,
                close_ts_ns=t1 + 7 * NS_PER_HOUR,
            )
        assert st_par.account == acc_before
        assert st_par.assets[0] == asset_before

        bar_reserved = emp.BarInputV3Py(
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            adv_micro=100 * one_share,
            sigma_q32=1 << 26,
            bar_tradability_bits=emp.TRAD_BITS_DEFAULT_OPEN | emp.TRAD_BITS_RESERVED_MASK,
            target_delta_qty_micro=0,
        )
        with pytest.raises((ValueError, RuntimeError)):
            st_par.step(
                [bar_reserved],
                decision_ts_ns=t1,
                open_ts_ns=t1 + NS_PER_HOUR,
                close_ts_ns=t1 + 7 * NS_PER_HOUR,
            )
        assert st_par.account == acc_before
        assert st_par.assets[0] == asset_before

        # 2. Tier B4 MultiAgent C++20 <-> Python parity + UINT32_MAX streak saturation!
        bridge = _get_ma_bridge()
        ma_asset = mse.MaAssetStatePy(
            asset_uid=101,
            market_id=int(MarketId.US_EQ),
            agent_qty_micro=one_share,
            last_valid_mark_px_i64=px,
            # P1-B4-1: UINT32_MAX must saturate to 1_000_000, NEVER wrap to 0!
            same_dir_streak=0xFFFF_FFFF,
            last_order_sign=1,
            tradability_bits=15,
        )
        ma_acc = mse.MaAccountStatePy(
            cash_femto=1_000_000 * 10**15,
            nav_femto=1_000_000 * 10**15 + px * one_share,
            peak_nav_femto=1_000_000 * 10**15 + px * one_share,
            next_step_idx=0,
        )
        ma_bar = mse.MaBarInputPy(
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            adv_micro=100 * one_share,
            sigma_q32=1 << 26,
            tape_avail_ts_ns=t0 - NS_PER_HOUR,
            prev_close_avail_ts_ns=t0 - NS_PER_HOUR,
            adv_avail_ts_ns=t0 - NS_PER_HOUR,
            sigma_avail_ts_ns=t0 - NS_PER_HOUR,
            agent_order_qty_micro=max(abs(qty_delta), 10_000),
            bar_tradability_bits=15,
        )
        ma_cfg = mse.MaStepConfigPy(
            world_seed=seed,
            episode_id=1,
            step_idx=0,
            step_ts_ns=t0,
            bar_open_ts_ns=t0 + NS_PER_HOUR,
            bar_close_ts_ns=t0 + 7 * NS_PER_HOUR,
        )
        st_cpp, a_cpp, acc_cpp, out_cpp, digest_cpp = bridge.step_multiagent(
            ma_cfg, [ma_asset], [ma_bar], ma_acc
        )
        st_py, a_py, acc_py, out_py = mse.step_multiagent_py(ma_cfg, [ma_asset], [ma_bar], ma_acc)
        assert st_cpp == st_py == 0
        assert a_cpp[0].same_dir_streak == a_py[0].same_dir_streak == 1_000_000
        digest_py = mse.sha256_ma_state_digest_py(a_py, acc_py, out_py)
        assert digest_cpp == digest_py

    @FAST_SETTINGS
    @given(
        exp_pert=st.integers(min_value=20, max_value=52),
        c_rhs=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
        gross_cap0=st.floats(min_value=0.1, max_value=0.8, allow_nan=False, allow_infinity=False),
    )
    def test_prop_arith4_farkas_exact_soundness_and_fredholm_kkt_feasibility(
        self,
        exp_pert: int,
        c_rhs: float,
        gross_cap0: float,
    ) -> None:
        """Farkas Mutual Exclusion Theorem (exact Fraction soundness) + Fredholm per-period
        gross/CVaR checks.

        Covers: Pass 1A/2A/3A P1-3, P1-4.
        """
        # 1. Exact feasible near-singular system: x1 + x2 = 0, x1 + (1 + 2^-k) x2 <= -c_rhs
        #    Exact primal feasible solution: x = (c_rhs * 2^k, -c_rhs * 2^k).
        # Candidate dual ray y_eq = [-0.5], y_ub = [+0.5] has residual 2^-(k+1) -> MUST be rejected
        # (is_valid=False)!
        eps = 2.0 ** (-exp_pert)
        A_eq = np.array([[1.0, 1.0]], dtype=np.float64)
        b_eq = np.array([0.0], dtype=np.float64)
        A_ub = np.array([[1.0, 1.0 + eps]], dtype=np.float64)
        b_ub = np.array([-c_rhs], dtype=np.float64)
        cert_fake = fk.validate_farkas_certificate(
            A_eq=A_eq,
            b_eq=b_eq,
            A_ub=A_ub,
            b_ub=b_ub,
            y_eq=np.array([-0.5]),
            y_ub=np.array([0.5]),
        )
        assert not cert_fake.is_valid

        # 2. Genuinely infeasible system: x1 + x2 = 0, x1 + x2 <= -c_rhs (contradiction 0 <= -c_rhs
        # < 0!)
        A_ub_inf = np.array([[1.0, 1.0]], dtype=np.float64)
        cert_true = fk.validate_farkas_certificate(
            A_eq=A_eq,
            b_eq=b_eq,
            A_ub=A_ub_inf,
            b_ub=b_ub,
            y_eq=np.array([-1.0]),
            y_ub=np.array([1.0]),
        )
        assert cert_true.is_valid
        # Independent exact Fraction verification of Farkas dual conditions!
        f_a = [
            Fraction(A_eq[0, j]) * Fraction(-1.0) + Fraction(A_ub_inf[0, j]) * Fraction(1.0)
            for j in range(2)
        ]
        assert all(v == 0 for v in f_a)
        f_b = Fraction(b_eq[0]) * Fraction(-1.0) + Fraction(b_ub[0]) * Fraction(1.0)
        assert f_b < 0

        # 3. Fredholm KKT mixed [finite, +inf] per-period gross cap enforced on period 0 (P1-3).
        prob = fk.FredholmProblem(
            mu_hat=np.array([[0.10, -0.10], [0.05, -0.05]], dtype=np.float64),
            w0=np.array([0.0, 0.0], dtype=np.float64),
            u_min=np.full((2, 2), -1.0, dtype=np.float64),
            u_max=np.full((2, 2), 1.0, dtype=np.float64),
            sigma=np.eye(2, dtype=np.float64) * 0.04,
            lambda_risk=1.0,
            gross_l1_max=np.array([gross_cap0, float("inf")], dtype=np.float64),
            enforce_neutrality=True,
        )
        sol = fk.solve_fredholm_joint_kkt(prob)
        assert sol.status == fk.FredholmStatus.OPTIMAL
        assert float(np.sum(np.abs(sol.W[0]))) <= gross_cap0 + 1e-6
        assert abs(float(np.sum(sol.W[0]))) <= 1e-6

        # CVaR cap with scenarios=None MUST fail closed (P1-3).
        prob_bad_cvar = fk.FredholmProblem(
            mu_hat=np.array([[0.1, -0.1]], dtype=np.float64),
            w0=np.array([0.0, 0.0], dtype=np.float64),
            u_min=np.full((1, 2), -0.5),
            u_max=np.full((1, 2), 0.5),
            sigma=np.eye(2, dtype=np.float64) * 0.04,
            lambda_risk=1.0,
            cvar_max=0.05,
            scenarios=None,
        )
        with pytest.raises(ValueError):
            fk.solve_fredholm_joint_kkt(prob_bad_cvar)

    @FAST_SETTINGS
    @given(
        scale_exp=st.sampled_from([-1074, -500, -50, 0, 50, 200]),
        shift_exp=st.sampled_from([0, 20, 40, 50, 53]),
        q_ratio=st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False),
        nom_pct=st.floats(min_value=-5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
        inf_pct=st.floats(min_value=-5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_arith5_shift_2p53_and_extreme_scale_invariance(
        self,
        scale_exp: int,
        shift_exp: int,
        q_ratio: float,
        nom_pct: float,
        inf_pct: float,
    ) -> None:
        """Shift (+2^53) and extreme scale (2^-1074..1e300) invariance across KPSS, VICReg,
        SphereRetract, RMSNorm, Entmax15, DGKS, MP, Fisher, LOO.

        Covers: Pass 1B/3B P1-19, P1-20, P2-4, P1-B2-4, P2-B1-2, P2-B1-3, P1-B3-8, Pass 1A P1-13,
        P2-5.
        """
        # 1. KPSS scale & shift invariance down to subnormal 2^-1074 (zero OverflowError!).
        base_x = np.arange(0, 64, dtype=np.float64) * 2.0
        k0 = znp.kpss_test_fp64(base_x, regression="c", nlags=0).stat
        sc_x = np.ldexp(base_x, scale_exp) if scale_exp >= -1020 else base_x * (2.0**scale_exp)
        k_sc = znp.kpss_test_fp64(sc_x, regression="c", nlags=0).stat
        assert math.isfinite(k_sc) and abs(k_sc - k0) <= 1e-10
        if shift_exp <= 53:
            sh_x = base_x + float(1 << shift_exp)
            k_sh = znp.kpss_test_fp64(sh_x, regression="c", nlags=0).stat
            assert math.isfinite(k_sh) and abs(k_sh - k0) <= 1e-10

        # 2. VICReg shift invariance under +2^shift_exp (up to 2^50 exact integers).
        z_vr = torch.tensor([[0.0, 0.0], [2.0, 2.0], [4.0, 0.0]], dtype=torch.float64)
        vr0 = mpj.vicreg_anticollapse_loss_fp64(z_vr, allow_unkeyed_single_partition=True)
        sh_v = float(1 << min(shift_exp, 50))
        vr_sh = mpj.vicreg_anticollapse_loss_fp64(z_vr + sh_v, allow_unkeyed_single_partition=True)
        assert abs(float(vr_sh.covariance_loss.item()) - float(vr0.covariance_loss.item())) <= 1e-11
        assert abs(float(vr_sh.variance_loss.item()) - float(vr0.variance_loss.item())) <= 1e-11

        # 3. Scale-invariant sphere retraction (B6 & Tier A DualSSABridge) across 1e-300..1e300.
        r_exp = max(-300, min(300, scale_exp))
        r_h = math.ldexp(1.0, r_exp) if -1020 <= r_exp <= 1020 else 1.0
        h_vec = torch.tensor([[r_h, 0.0]], dtype=torch.float64)
        d_vec = torch.tensor([[0.0, r_h * 0.5]], dtype=torch.float64)
        out_sr = idc.scale_invariant_sphere_retract_fp64(h_vec, d_vec)
        assert torch.isfinite(out_sr).all()
        out_norm = float(torch.linalg.vector_norm(out_sr, dim=-1).item())
        assert abs(out_norm - r_h) <= 1e-13 * r_h

        # 4. fp64_safe_rmsnorm (B1 & B6) at x=0, 1e-200, 1e300.
        w_rms = torch.ones(3, dtype=torch.float64)
        for val in (0.0, 1e-200, 1e200):
            x_r = torch.tensor([[val, -val, val]], dtype=torch.float64, requires_grad=True)
            y_r = gnr.fp64_safe_rmsnorm(x_r, w_rms, eps=1e-6)
            assert torch.isfinite(y_r).all()
            y_r.sum().backward()
            assert x_r.grad is not None and torch.isfinite(x_r.grad).all()

        # 5. Entmax15 shift invariance + zero VJP under tied logits with 1e308 cotangent (P2-B1-2).
        logits = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float64, requires_grad=True)
        p_e = gnr.entmax15(logits, dim=-1)
        assert abs(float(p_e.sum().item()) - 1.0) <= 1e-14 and bool((p_e >= 0.0).all())
        p_e.backward(torch.full_like(p_e, 1e308))
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        assert float(logits.grad.abs().max().item()) == 0.0

        # 6. DGKS unit-scaled DD64 orthogonality across extreme scales (P1-B3-8).
        dg_s = 10.0 ** max(-200, min(200, scale_exp // 5))
        ev_v = np.array([1.0, 2.0, 3.0], dtype=np.float64) * dg_s
        pr_v = np.array([3.0, 4.0, 5.0], dtype=np.float64) * dg_s
        proj, resid, nov, cos = nsf._dgks_orthogonal_decomposition_fp64(ev_v, pr_v)
        # Scale-safe inner product check: <resid, prior> == 0 and proj + resid == ev!
        ev_u = ev_v / dg_s
        pr_u = pr_v / dg_s
        res_u = resid / dg_s
        proj_u = proj / dg_s
        assert abs(float(np.dot(res_u, pr_u))) <= 1e-14 * float(
            np.linalg.norm(ev_u) * np.linalg.norm(pr_u)
        )
        assert float(np.max(np.abs((proj_u + res_u) - ev_u))) <= 1e-14 * float(np.linalg.norm(ev_u))
        assert abs(nov * nov + cos * cos - 1.0) <= 1e-12

        # 7. Marchenko-Pastur support: for ALL q > 0, lambda_minus == (1 - sqrt(q))^2 >= 0 & exact
        # zero-atom mass.
        lam_m, lam_p, zero_atom = znp.marchenko_pastur_support_fp64(q_ratio, sigma_sq=1.0)
        assert abs(lam_m - (1.0 - math.sqrt(q_ratio)) ** 2) <= 1e-14
        assert abs(lam_p - (1.0 + math.sqrt(q_ratio)) ** 2) <= 1e-14
        assert abs(zero_atom - max(0.0, 1.0 - 1.0 / q_ratio)) <= 1e-14

        # 8. Exact Fisher real rate formula (decimal units, Pass 1A P1-13).
        r_real = float(cdi.compute_fisher_real_rate(nom_pct, inf_pct))
        r_exact = (1.0 + nom_pct / 100.0) / (1.0 + inf_pct / 100.0) - 1.0
        assert abs(r_real - r_exact) <= 1e-14

        # 9. LOO return & centered vol: 0.000e+00 self-bleed + no cancellation at 1e-10 jitter (Pass
        # 1A P0-10/P2-5).
        r_peers = np.array(
            [0.1, 0.1 + 1e-10, 0.1 - 1e-10, 0.1 + 2e-10, 0.1 - 2e-10, 0.1], dtype=np.float64
        )
        w_eq = np.ones(6, dtype=np.float64)
        v_ok = np.ones(6, dtype=bool)
        loo_m1, loo_v1, _ = cdi.compute_loo_return_and_vol_1d(r_peers, w_eq, v_ok, min_peers=5)
        r_mut = r_peers.copy()
        r_mut[0] = 999.0
        loo_m2, loo_v2, _ = cdi.compute_loo_return_and_vol_1d(r_mut, w_eq, v_ok, min_peers=5)
        assert loo_m1[0] == loo_m2[0] and loo_v1[0] == loo_v2[0]
        assert loo_v1[0] > 1e-11  # non-zero centered volatility preserved!

    @FAST_SETTINGS
    @given(
        scale_exp=st.sampled_from([-1074, -500, -10, 0, 10, 200, 900]),
        p_tail=st.floats(min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False),
        gamma=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        z_hi=st.floats(min_value=0.5, max_value=30.0, allow_nan=False, allow_infinity=False),
        dz=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_arith6_wwz26_scale_invariance_uncapped_sr_and_dsr_subnormal(
        self,
        scale_exp: int,
        p_tail: float,
        gamma: float,
        z_hi: float,
        dz: float,
    ) -> None:
        """WWZ26 scale invariance across 2^-1074..2^900, uncapped log-SR monotonicity, and DSR
        subnormal survival.

        Covers: Pass 3B P1-11, P0-B2-3, P1-B2-9, plus CE-TA-1 & CE-TA-2!
        """
        c_scale = math.ldexp(1.0, scale_exp) if scale_exp >= -1022 else 2.0**scale_exp
        # Exact theoretical e-value at L=1, v=0, e=1: (1 - gamma) + gamma / p_tail
        expected = (1.0 - gamma) + gamma / p_tail
        ev = c15.wwz26_e_value(
            loss=c_scale, var_loss=0.0, es_loss=c_scale, p_tail=p_tail, gamma=gamma
        )
        assert math.isfinite(ev)
        assert abs(ev - expected) <= 1e-11 * max(1.0, expected)

        # Tier A WWZ26 huge opposite-sign bounds (1e308, -1e308, 1e308) MUST NOT produce NaN
        # (CE-TA-1).
        ev_ext = c15.wwz26_e_value(
            loss=1e308, var_loss=-1e308, es_loss=1e308, p_tail=p_tail, gamma=gamma
        )
        assert math.isfinite(ev_ext) and abs(ev_ext - expected) <= 1e-11 * max(1.0, expected)

        # Tier A SR detector MUST NOT produce NaN on [1e250, 1e250, 0.0] (CE-TA-2).
        sr_res = c15.shiryaev_roberts_e_detector(np.array([[1e250], [1e250], [0.0]]), a_min=200.0)
        traj = np.asarray(sr_res["r_trajectories"], dtype=np.float64).ravel()
        assert not bool(np.isnan(traj).any())
        assert traj[2] == 0.0

        # Tier B2 RegimeShiftKillSwitch uncapped log-SR keeps alarm active on [5e20 -> 5e-21]
        # (P0-B2-3).
        ks = rkt.RegimeShiftKillSwitch(
            rkt.KillSwitchConfig(
                sr_gammas=(1.0,),
                wwz26_p_tail=0.05,
                sr_a_min=200.0,
            )
        )
        t0 = 1_600_000_000_000_000_000
        ks.step(
            decision_ts_ns=t0,
            realized_loss=5e20,
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=t0,
            bet_matured_ts_ns=t0 + NS_PER_HOUR,
        )
        ks.step(
            decision_ts_ns=t0 + NS_PER_DAY,
            realized_loss=5e-21,
            var_loss=0.0,
            es_loss=1.0,
            bet_start_ts_ns=t0 + NS_PER_DAY,
            bet_matured_ts_ns=t0 + NS_PER_DAY + NS_PER_HOUR,
        )
        d2 = ks.step(decision_ts_ns=t0 + 2 * NS_PER_DAY)
        assert d2.edet_alarm_active and d2.gross_exposure_cap == 0.0

        # DSR_EO: monotone non-increasing p-value in z, and subnormal survival at z=38.483 (Pass 3B
        # P1-11).
        r_lo = c15.dsr_eo(z_hi, n_trials=1, sr_se=1.0)
        r_hi = c15.dsr_eo(z_hi + dz, n_trials=1, sr_se=1.0)
        assert r_hi.p_value <= r_lo.p_value + 1e-15
        assert c15.dsr_eo(38.483, n_trials=1, sr_se=1.0).p_value > 0.0

    @MED_SETTINGS
    @given(
        n_rows_small=st.integers(min_value=1, max_value=2),
        n_rows_big=st.integers(min_value=4, max_value=8),
        seed=st.integers(min_value=1, max_value=200),
    )
    def test_prop_arith7_row_weighted_ltt_coverage_caocrc_atomicity_and_scaler_bounds(
        self,
        n_rows_small: int,
        n_rows_big: int,
        seed: int,
    ) -> None:
        """Row-weighted LTT never certifies coverage above true row fraction; CA-OCRC retry atomic;
        PurgedScaler pre-1970 & GATE_QM3.

        Covers: Pass 3B 3B-P0-1, P1-8, P1-9, P1-10, 3B-P1-1.
        """
        # 1. Row-weighted LTT (3B-P0-1): contiguous sessions 0..n_sessions-1 with block_size=1,
        # embargo_gap=1
        # retains even sessions s = 0, 2, 4, ...; alternate row counts across retained blocks so
        # true
        #    row-weighted coverage on retained blocks == 2 / (n_rows_small + n_rows_big).
        n_blocks = 80
        true_cov = 2.0 / float(n_rows_small + n_rows_big)
        scores_list, losses_list, sess_list = [], [], []
        for s_idx in range(2 * n_blocks):
            retained_ord = s_idx // 2
            n_b = n_rows_small if (retained_ord % 2 == 0) else n_rows_big
            # Select exactly 1 row per session (score=1.0, error=0.0); rest unselected (score=0.0).
            scores_list.append(np.array([1.0] + [0.0] * (n_b - 1), dtype=np.float64))
            losses_list.append(np.zeros(n_b, dtype=np.float64))
            sess_list.append(np.full(n_b, s_idx, dtype=np.int64))
        cal = sc.LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            min_coverage_lcb=min(0.95, true_cov + 0.15),
            max_block_rows=n_rows_big,
            allow_zero_variance_errors=True,
        )
        res = cal.calibrate(
            scores=np.concatenate(scores_list),
            errors=np.concatenate(losses_list),
            candidate_thresholds=np.array([0.5], dtype=np.float64),
            session_ids=np.concatenate(sess_list),
            effective_horizon_sessions=1,
        )
        assert abs(float(res.empirical_coverages[0]) - true_cov) <= 1e-12
        assert not res.feasible

        # 2. CA-OCRC atomicity (P1-9 + Pass 4B): rejected record_outcome preserves decision_id!
        ctrl = sc.CAOCRCController(alpha=0.1, exploration_prob=0.05, seed=seed)
        t0 = 1_600_000_000_000_000_000
        dec_id, sel, inc_p, _ = ctrl.decide_with_id(score=0.9, current_ts_ns=t0)
        # Invalid call (NaN loss or non-integer matured_ts_ns) MUST fail without consuming dec_id!
        with pytest.raises(ValueError):
            ctrl.record_outcome(
                loss=float("nan"),
                selected=sel,
                include_prob=inc_p,
                emit_ts_ns=t0,
                matured_ts_ns=t0 + NS_PER_DAY,
                decision_id=dec_id,
            )
        with pytest.raises((TypeError, ValueError)):
            ctrl.record_outcome(
                loss=0.05,
                selected=sel,
                include_prob=inc_p,
                emit_ts_ns=t0,
                matured_ts_ns=float("nan"),  # type: ignore[arg-type]
                decision_id=dec_id,
            )
        # Corrected retry MUST succeed!
        ctrl.record_outcome(
            loss=0.05,
            selected=sel,
            include_prob=inc_p,
            emit_ts_ns=t0,
            matured_ts_ns=t0 + NS_PER_DAY,
            decision_id=dec_id,
        )
        # Duplicate reuse after success MUST fail!
        with pytest.raises(ValueError):
            ctrl.record_outcome(
                loss=0.05,
                selected=sel,
                include_prob=inc_p,
                emit_ts_ns=t0,
                matured_ts_ns=t0 + NS_PER_DAY,
                decision_id=dec_id,
            )

        # 3. PurgedScalerV15 pre-1970 certification (3B-P1-1) + relaxed GATE_QM3 rejection (P1-10).
        rng = np.random.default_rng(seed)
        n_s = 60
        sess_1960 = np.arange(n_s, dtype=np.int64)
        t_1960 = -315_619_200_000_000_000 + sess_1960 * NS_PER_DAY  # 1960-01-01Z (negative int64!)
        x_sc = rng.normal(size=(n_s, 3))
        scaler = ps15.PurgedScalerV15(
            max_horizon_sessions=1,
            purge_gap_sessions=2,
            embargo_sessions=5,
            min_active_samples=16,
            require_cert_clocks=True,
        )
        scaler.fit(
            x_sc,
            session_ids=sess_1960,
            val_start_session=45,
            matured_at_ts_ns=t_1960 + NS_PER_DAY,
            val_start_ts_ns=int(t_1960[45]),
            public_available_ts_ns=t_1960 - NS_PER_HOUR,
            train_cutoff_ts_ns=int(t_1960[44]),
        )
        assert scaler.eligible_for_v15_cert
        with pytest.raises(ValueError):
            scaler.audit_transform_health(x_sc[:40], max_saturation_rate=0.05)  # looser than 0.005!

    @FAST_SETTINGS
    @given(
        mag_exp=st.sampled_from([1, 10, 20, 30, 150, 250]),
        shift_exp=st.sampled_from([0, 20, 40, 50, 52]),
        n_steps=st.integers(min_value=2, max_value=5),
        payoff_scale_exp=st.sampled_from([-12, -3, 0, 3, 12]),
    )
    def test_prop_arith8_b5_b6_extreme_scale_and_shift_invariants(
        self,
        mag_exp: int,
        shift_exp: int,
        n_steps: int,
        payoff_scale_exp: int,
    ) -> None:
        """Universal property tests locking ALL 7 newly discovered B5/B6 formal counterexamples
        (CE-B5-1..5, CE-B6-1..2).
        """
        mag = 10.0**mag_exp
        # 1. CE-B6-1 & CE-B5-1: exact neutrality across extreme scores ±10^250 (no fixed-bisection
        # failure!).
        z4 = torch.tensor([[mag, -mag, 0.0, 1.0]], dtype=torch.float64)
        lo4 = torch.full((1, 4), -0.3, dtype=torch.float64)
        hi4 = torch.full((1, 4), 0.3, dtype=torch.float64)
        w_b6 = idc.project_box_neutral_exact_fp64(
            z4, lo4, hi4, torch.tensor([0.0], dtype=torch.float64)
        )
        assert torch.isfinite(w_b6).all()
        assert abs(float(w_b6.sum().item())) <= 1e-12
        assert bool((w_b6 >= lo4 - 1e-12).all() and (w_b6 <= hi4 + 1e-12).all())

        w_b5 = sdm.project_box_neutral_gross_exact(
            z4, lo4, hi4, market_neutral=True, target_sum=0.0, gross_cap=1.0
        )
        assert torch.isfinite(w_b5).all()
        assert abs(float(w_b5.sum().item())) <= 1e-10
        assert float(w_b5.abs().sum().item()) <= 1.0 + 1e-10

        # 2. CE-B6-2 & CE-B5-2: smooth_prox_l1_impact32 finite fwd & bwd + odd symmetry up to
        # ±10^250!
        z_p = torch.tensor([[mag, -mag]], dtype=torch.float64, requires_grad=True)
        wp0 = torch.zeros_like(z_p)
        o_b6 = idc.smooth_prox_l1_impact32_fp64(z_p, wp0, c_l1=0.01, eta_impact=0.05)
        assert torch.isfinite(o_b6).all()
        assert abs(float((o_b6[0, 0] + o_b6[0, 1]).item())) <= 1e-12 * max(
            1.0, float(o_b6.abs().max().item())
        )
        o_b6.sum().backward()
        assert z_p.grad is not None and torch.isfinite(z_p.grad).all()

        z_p2 = torch.tensor([[mag, -mag]], dtype=torch.float64, requires_grad=True)
        o_b5 = sdm.smooth_prox_l1_impact32(z_p2, wp0, c_l1=0.01, eta_impact32=0.05)
        assert torch.isfinite(o_b5).all()
        o_b5.sum().backward()
        assert z_p2.grad is not None and torch.isfinite(z_p2.grad).all()

        # 3. CE-B5-3: CausalAdaHedgeFixedShareAggregator multi-step exact-integer shift invariance
        # (+2^52).
        t0 = 1_600_000_000_000_000_000
        sh_int = float(1 << shift_exp)
        a_ref = sdm.CausalAdaHedgeFixedShareAggregator(
            sdm.AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        a_sh = sdm.CausalAdaHedgeFixedShareAggregator(
            sdm.AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        for step in range(n_steps):
            l_base = [0.0, 1.0, 2.0, 3.0, 4.0]
            a_ref.submit_feedback(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                emit_ts_ns=t0 + step * 100,
                matured_ts_ns=t0 + step * 100 + 10,
                losses=l_base,
            )
            a_sh.submit_feedback(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                emit_ts_ns=t0 + step * 100,
                matured_ts_ns=t0 + step * 100 + 10,
                losses=[sh_int + v for v in l_base],
            )
        t_q = t0 + n_steps * 100 + 50
        w_ref = a_ref.get_weights(
            MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_q
        )
        w_sh = a_sh.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_q)
        assert float(np.max(np.abs(w_ref - w_sh))) <= 1e-11
        assert abs(float(w_sh.sum()) - 1.0) <= 1e-12 and bool(np.all(w_sh >= 0.0))

        # 4. CE-B5-4: DifferentiableEntropicNashLayer constant payoff shift invariance up to +2^50.
        nash_l = sdm.DifferentiableEntropicNashLayer(tau=0.5)
        m_base = torch.tensor([[1.0, -2.0], [-3.0, 4.0]], dtype=torch.float64)
        sh_n = float(1 << min(shift_exp, 50))
        on1 = nash_l(m_base)
        on2 = nash_l(m_base + sh_n)
        assert float((on1.row_strategy - on2.row_strategy).abs().max().item()) <= 1e-8
        assert float(on2.fixed_point_residual.item()) <= 1e-8

        # 5. CE-B5-5 & P1-B5-18: PDCFRPlusPSROMetaSolver positive scale & constant shift invariance.
        s_pay = 10.0**payoff_scale_exp
        solver = sdm.PDCFRPlusPSROMetaSolver(
            sdm.PDCFRPlusConfig(target_nash_conv=1e-6 * max(1.0, s_pay))
        )
        m_np = np.array([[1.0, -2.0], [-3.0, 4.0]], dtype=np.float64) * s_pay
        sol = solver.solve(m_np)
        assert sol.converged
        assert sol.nash_conv_rel <= 1e-6
        assert abs(float(sol.row_strategy.sum()) - 1.0) <= 1e-12
        assert abs(float(sol.col_strategy.sum()) - 1.0) <= 1e-12
        # Minimax sandwich: min_j (x^T M)_j <= x^T M y <= max_i (M y)_i
        assert sol.col_best_response_value <= sol.game_value + 1e-9 * max(1.0, s_pay)
        assert sol.game_value <= sol.row_best_response_value + 1e-9 * max(1.0, s_pay)


# ===========================================================================
# GROUP 4: EXECUTION, CAPACITY, DECISION MODELS & CRYPTOGRAPHIC INTEGRITY
# ===========================================================================


class TestExecutionCapacityCryptoProperties:
    """Formal invariants for water-filling, KKT variational optimality, CCCA, MT15 TLV,
    RFC 9162 Merkle soundness, and Pre-Open TSA.
    """

    @FAST_SETTINGS
    @given(
        aum_lo=st.floats(min_value=1e5, max_value=5e6, allow_nan=False, allow_infinity=False),
        aum_mult=st.floats(min_value=2.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        zero_impact=st.booleans(),
        r_long=st.floats(min_value=0.01, max_value=0.08, allow_nan=False, allow_infinity=False),
    )
    def test_prop_exec1_indifference_bounds_and_waterfilling_budget_monotonicity(
        self,
        aum_lo: float,
        aum_mult: float,
        zero_impact: bool,
        r_long: float,
    ) -> None:
        """Indifference bounds never emit 1e12 on missing ADV/phi=0; water-filling conserves
        sum<=AUM & AUM monotonicity.

        Covers: Pass 1A/2A/3A P0-12, P0-B4-1, P1-B4-10, P1-B4-11.
        """
        # 1. Missing ADV with phi_max=0 MUST return q_star_rec==0 (never 1e12!).
        inp = ind.IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            p_mid_primary=100.0,
            reference_notional_base=10_000.0,
            r_hat_cons_long=r_long,
            r_hat_cons_short=-r_long,
            phi_max_primary=0.0,
            adv_base_primary=None,
            y_impact_primary=0.0,
            eta_quad_primary=0.0,
        )
        res_ind = ind.compute_indifference_bounds(inp)
        assert 0.0 <= res_ind.chosen_sizes.q_star_rec <= res_ind.chosen_sizes.q_max == 0.0

        # 2. CapacityAwareLiquidityRouter: strict budget sum <= AUM, single-weight cap, AUM
        # monotonicity.
        t0 = 1_600_000_000_000_000_000
        router = cnr.CapacityAwareLiquidityRouter(max_single_weight=0.5)
        cands = [
            cnr.CapacityCandidateAsset(
                asset_uid=100 + i,
                symbol=f"A{i}",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=t0,
                p_mid_primary=100.0,
                r_hat_cons_long=r_long,
                r_hat_cons_short=-r_long,
                adv_21d_nominal=2e7 * (i + 1),
                sigma_daily=0.02,
                adv_avail_ts_ns=t0 - NS_PER_HOUR,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=t0 - NS_PER_HOUR,
                y_impact=0.0 if zero_impact else 0.6,
                eta_quad=0.0 if zero_impact else 0.05,
                phi_max=0.05,
            )
            for i in range(3)
        ]
        aum_hi = aum_lo * aum_mult
        r_lo = router.route_capital(cands, target_aum_base=aum_lo, portfolio_decision_ts_ns=t0)
        r_hi = router.route_capital(cands, target_aum_base=aum_hi, portfolio_decision_ts_ns=t0)
        assert r_lo.total_routed_notional_base <= aum_lo * (1.0 + 1e-12)
        assert r_hi.total_routed_notional_base <= aum_hi * (1.0 + 1e-12)
        for a in r_lo.assessments:
            assert a.routed_weight <= 0.5 + 1e-12
        # AUM monotonicity: larger AUM cannot increase portfolio net alpha bps!
        assert r_hi.routed_portfolio_net_alpha_bps <= r_lo.routed_portfolio_net_alpha_bps + 1e-7

        # Duplicate UID MUST fail closed (P1-B4-11)!
        with pytest.raises(ValueError):
            router.route_capital(
                [cands[0], cands[0]], target_aum_base=aum_lo, portfolio_decision_ts_ns=t0
            )

        # Missing CPI MUST fail closed to indeterminate 0.0 (P1-B4-10)!
        c_no_cpi = replace(cands[0], cpi_as_of=None, cpi_avail_ts_ns=None)
        r_nocpi = router.route_capital(
            [c_no_cpi], target_aum_base=aum_lo, portfolio_decision_ts_ns=t0
        )
        assert r_nocpi.total_routed_notional_base == 0.0

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=300),
        beta_exp=st.sampled_from([-200, -17, -6, 0, 6]),
        alpha_cvar=st.floats(min_value=0.2, max_value=0.9, allow_nan=False, allow_infinity=False),
    )
    def test_prop_exec2_kkt_variational_inequality_dual_cvar_ccca_and_ow_parity(
        self,
        seed: int,
        beta_exp: int,
        alpha_cvar: float,
    ) -> None:
        """Euclidean projection VI <w-z, v-w> >= 0, dual CVaR cap, CCCA conservation, and
        OW==Fredholm parity.

        Covers: P0-B4-3, P1-B4-6, P1-B4-7, P1-B4-9, B5 CCCA & OW scheduler.
        """
        g = torch.Generator().manual_seed(seed)

        # 1. Exact Euclidean projection Variational Inequality (P1-B4-6) in B4 DFL
        dfl4 = mse.DifferentiableDFLPortfolioLayer(
            market_neutral=True, max_weight=0.4, gross_cap=1.0, init_output_gate=1.0, enabled=True
        )
        z = torch.randn(1, 4, generator=g, dtype=torch.float64) * 2.0
        w, nr, br, gr = dfl4.project_weights(z)
        assert nr <= 1e-10 and br <= 1e-10 and gr <= 1e-10
        # Construct feasible comparison point v (neutral, box<=0.4, L1<=1.0)
        v_raw = torch.randn(1, 4, generator=g, dtype=torch.float64)
        v_raw = v_raw - v_raw.mean(dim=-1, keepdim=True)
        v_scale = max(
            1.0, float(v_raw.abs().max().item()) / 0.4, float(v_raw.abs().sum().item()) / 1.0
        )
        v = v_raw / v_scale
        vi = float(((w - z) * (v - w)).sum().item())
        assert vi >= -1e-9

        # 2. B4 dual_cvar_regret_weights exact cap 1/(alpha*B) & simplex across 200+ orders of beta
        # (P1-B4-9).
        losses = torch.randn(5, generator=g, dtype=torch.float64).abs()
        q = mse.dual_cvar_regret_weights(losses, alpha=alpha_cvar, beta=10.0**beta_exp)
        cap = 1.0 / (5.0 * alpha_cvar)
        assert abs(float(q.sum().item()) - 1.0) <= 1e-12
        assert bool((q >= -1e-15).all())
        assert float(q.max().item()) <= cap + 1e-11

        # 3. B5 SmoothProximalFactorNeutralDFLLayer: exact CCCA 4-channel sum == net_returns!
        dfl5 = sdm.SmoothProximalFactorNeutralDFLLayer(
            sdm.ProximalDFLConfig(enabled=True, market_neutral=True, max_weight=0.35, gross_cap=1.0)
        )
        sc_t = torch.randn(2, 4, generator=g, dtype=torch.float64) * 0.5
        rt_t = torch.randn(2, 4, generator=g, dtype=torch.float64) * 0.02
        fac_b = torch.randn(2, 4, 2, generator=g, dtype=torch.float64)
        out5 = dfl5(sc_t, rt_t, factor_exposures=fac_b)
        ccca_sum = out5.r_alpha + out5.r_beta + out5.r_impact + out5.r_shadow
        assert float((ccca_sum - out5.net_returns).abs().max().item()) <= 1e-12

        # 4. B5 DifferentiableMultiHorizonOWScheduler == Tier A solve_fredholm_joint_kkt
        # (unconstrained parity <= 1e-9)!
        mu_np = torch.randn(2, 3, generator=g, dtype=torch.float64).numpy() * 0.05
        w0_np = np.array([0.05, -0.03, -0.02], dtype=np.float64)
        sig_np = np.eye(3, dtype=np.float64) * 0.04
        rho_ow = 0.5
        lam_ow = 0.02
        gam_tmp = 0.01
        ow = sdm.DifferentiableMultiHorizonOWScheduler(
            sdm.MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=True,
                apply_box_projection=False,
                ridge_eps=0.0,
                enabled=True,
            )
        )
        ow_out = ow(
            torch.as_tensor(mu_np),
            torch.as_tensor(w0_np),
            sigma=torch.as_tensor(sig_np),
            rho=rho_ow,
            ow_lambda=lam_ow,
            gamma_temp=gam_tmp,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
        )
        # Build matching symmetric OW Toeplitz kernel G_sym[t, s] = lam_ow * rho^{|t-s|}
        h_len = 2
        g_sym = np.array(
            [[lam_ow * (rho_ow ** abs(i - j)) for j in range(h_len)] for i in range(h_len)],
            dtype=np.float64,
        )
        fk_prob = fk.FredholmProblem(
            mu_hat=mu_np,
            w0=w0_np,
            u_min=np.full((h_len, 3), -10.0),
            u_max=np.full((h_len, 3), 10.0),
            sigma=sig_np,
            lambda_risk=1.0,
            G_sym=g_sym,
            gamma_l2=np.full((h_len, 3), gam_tmp),
            enforce_neutrality=True,
        )
        fk_sol = fk.solve_fredholm_joint_kkt(fk_prob)
        assert fk_sol.status == fk.FredholmStatus.OPTIMAL
        assert (
            float(np.max(np.abs(ow_out.unconstrained_weights.detach().numpy() - fk_sol.W))) <= 1e-9
        )

    @FAST_SETTINGS
    @given(
        shift_c=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        ks_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_exec3_spectral_kelly_coherent_risk_and_governor_cap_invariants(
        self,
        shift_c: float,
        ks_cap: float,
    ) -> None:
        """Spectral risk monotonicity & translation equivariance; Governor min-cap & permanent
        latch.

        Covers: B5 DistributionalSpectralKellyHead & ConformalDecisionEValueGovernor.
        """
        sk = sdm.DistributionalSpectralKellyHead(sdm.SpectralKellyConfig(enabled=True))
        q_base = torch.linspace(-0.08, 0.10, 19, dtype=torch.float64).view(1, 1, 19)
        base_s = torch.zeros(1, 1, dtype=torch.float64)
        o0 = sk(q_base, base_s)
        sr0 = float(o0.spectral_risk.detach().item())
        # 1. Monotonicity: shifting log-quantiles UP strictly decreases loss spectral risk!
        up = abs(shift_c) + 0.01
        o_up = sk(q_base + up, base_s)
        assert float(o_up.spectral_risk.detach().item()) < sr0
        # 2. Exact coherent cash-translation equivariance in simple-return space:
        #    SR(r + c) == SR(r) - c (kills 0.5x scaling mutation M8!).
        r_base = torch.expm1(q_base)
        c_trans = 0.01 + 0.2 * abs(shift_c)
        o_sh = sk(torch.log1p(r_base + c_trans), base_s)
        assert abs((sr0 - float(o_sh.spectral_risk.detach().item())) - c_trans) <= 1e-11
        # 3. Exact coherent positive homogeneity in simple-return space: SR(lam * r) == lam * SR(r)!
        lam = 1.0 + 0.5 * abs(shift_c)
        o_sc = sk(torch.log1p(r_base * lam), base_s)
        assert abs(float(o_sc.spectral_risk.detach().item()) - lam * sr0) <= 1e-11
        # 4. Rejects non-monotonic quantiles
        with pytest.raises(ValueError):
            sk(torch.flip(q_base, dims=[-1]), base_s)

        # Governor: effective_gross_cap == min(ks_cap, cdt_gross_cap) ALWAYS + degradation latch
        # permanent!
        gov = sdm.ConformalDecisionEValueGovernor(
            sdm.ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024, deg_alarm_level=0.05)
        )
        t0 = 1_600_000_000_000_000_000
        d0 = gov.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t0,
            killswitch_gross_cap=ks_cap,
        )
        assert abs(d0.effective_gross_cap - min(ks_cap, d0.cdt_gross_cap)) <= 1e-12

        # Trigger degradation latch via severe negative returns -> MUST stay latched even after
        # positive recovery!
        for k in range(1, 45):
            ts_e = t0 + k * NS_PER_DAY
            gov.submit_outcome(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                emit_ts_ns=ts_e,
                matured_ts_ns=ts_e + NS_PER_HOUR,
                decision_loss=0.9,
                net_return=-0.50,
            )
            gov.step(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=ts_e + 2 * NS_PER_HOUR,
                killswitch_gross_cap=1.0,
            )
        d_latched = gov.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t0 + 46 * NS_PER_DAY,
            killswitch_gross_cap=1.0,
        )
        assert d_latched.degradation_latched
        # Feed benign positive recovery -> latch MUST remain True!
        for k in range(47, 55):
            ts_e = t0 + k * NS_PER_DAY
            gov.submit_outcome(
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                emit_ts_ns=ts_e,
                matured_ts_ns=ts_e + NS_PER_HOUR,
                decision_loss=0.0,
                net_return=0.20,
            )
        d_rec = gov.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t0 + 56 * NS_PER_DAY,
            killswitch_gross_cap=1.0,
        )
        assert d_rec.degradation_latched

    @FAST_SETTINGS
    @given(
        quote_seq=st.integers(min_value=1, max_value=1_000_000),
        flip_byte_idx=st.integers(min_value=0, max_value=200),
        flip_bit=st.integers(min_value=0, max_value=7),
    )
    def test_prop_exec4_mt15_tlv_canonical_roundtrip_and_tamper_resistance(
        self,
        quote_seq: int,
        flip_byte_idx: int,
        flip_bit: int,
    ) -> None:
        """MT15 TLV canonical encode->decode roundtrip exact equality + ANY 1-bit flip fails
        CRC32C/HMAC.

        Covers: Pass 1A/2A/3A P1-2, P1-B4-13.
        """
        tkt = mt15.build_golden_v1_ticket(quote_seq_primary=quote_seq)
        canonical = mt15.encode_mt15_ticket(tkt)
        decoded = mt15.decode_mt15_ticket(canonical)
        assert decoded == tkt

        # Transport frame + HMAC-SHA256 verification
        secret = b"v15-formal-prover-hmac-key-32bytes!!"
        sig = mt15.sign_mt15_hmac_sha256(canonical, secret)
        assert mt15.verify_mt15_hmac_sha256(canonical, secret, sig)
        frame = mt15.encode_mt15_transport_frame(canonical)
        msg_back, tkt_back = mt15.decode_mt15_transport_frame(frame)
        assert msg_back == canonical and tkt_back == tkt

        # Single bit flip anywhere in canonical payload MUST break HMAC!
        idx_c = flip_byte_idx % len(canonical)
        tampered_c = bytearray(canonical)
        tampered_c[idx_c] ^= 1 << flip_bit
        assert not mt15.verify_mt15_hmac_sha256(bytes(tampered_c), secret, sig)

        # Single bit flip anywhere in transport frame MUST fail CRC32C / frame decoding!
        idx_f = flip_byte_idx % len(frame)
        tampered_f = bytearray(frame)
        tampered_f[idx_f] ^= 1 << flip_bit
        with pytest.raises((mt15.MT15DecodeError, mt15.MT15UnknownTagError, ValueError)):
            mt15.decode_mt15_transport_frame(bytes(tampered_f))

    @FAST_SETTINGS
    @given(
        leaves=st.lists(st.binary(min_size=1, max_size=48), min_size=2, max_size=12),
        data=st.data(),
    )
    def test_prop_exec5_rfc9162_merkle_domain_separation_and_proof_soundness(
        self,
        leaves: list[bytes],
        data: st.DataObject,
    ) -> None:
        """RFC 9162 domain separation (0x00 leaf != 0x01 node), exact inclusion & consistency proofs
        + tamper fail.

        Covers: B4 PreOpenCryptographicAuditLedger Merkle soundness.
        """
        n = len(leaves)
        root = pal.rfc9162_merkle_tree_hash(leaves)
        assert len(root) == 32

        # Domain separation: hashing internal node concatenation as a leaf NEVER equals node hash!
        h_l = pal.rfc9162_leaf_hash(leaves[0])
        h_r = pal.rfc9162_leaf_hash(leaves[1])
        assert pal.rfc9162_leaf_hash(h_l + h_r) != pal.rfc9162_node_hash(h_l, h_r)
        assert pal.rfc9162_leaf_hash(b"\x01" + h_l + h_r) != pal.rfc9162_node_hash(h_l, h_r)

        # Inclusion proof for random leaf index passes on valid leaf and FAILS on 1-bit tamper!
        idx = data.draw(st.integers(min_value=0, max_value=n - 1))
        proof = pal.rfc9162_inclusion_proof(leaves, idx)
        assert pal.verify_rfc9162_inclusion_proof(leaves[idx], idx, n, proof, root)
        bad_leaf = bytearray(leaves[idx])
        bad_leaf[0] ^= 0x01
        assert not pal.verify_rfc9162_inclusion_proof(bytes(bad_leaf), idx, n, proof, root)

        # Consistency proof for prefix 1 <= m <= n passes on valid prefix root and FAILS on tampered
        # root!
        m = data.draw(st.integers(min_value=1, max_value=n))
        root_m = pal.rfc9162_merkle_tree_hash(leaves[:m])
        c_proof = pal.rfc9162_consistency_proof(leaves, m)
        assert pal.verify_rfc9162_consistency_proof(m, n, root_m, root, c_proof)
        bad_root = bytearray(root)
        bad_root[0] ^= 0x80
        assert not pal.verify_rfc9162_consistency_proof(m, n, root_m, bytes(bad_root), c_proof)

    @MED_SETTINGS
    @given(
        nonce_a=st.integers(min_value=0, max_value=(1 << 96) - 1),
        nonce_b=st.integers(min_value=0, max_value=(1 << 96) - 1),
        accuracy_ns=st.integers(min_value=1, max_value=1_000_000_000),
    )
    def test_prop_exec6_preopen_tsa_ledger_invariants_and_resumable_rollback(
        self,
        tmp_path_factory: pytest.TempPathFactory,
        nonce_a: int,
        nonce_b: int,
        accuracy_ns: int,
    ) -> None:
        """Pre-open TSA inequality (commit + accuracy < open), pre-open binding, H_1Y maturity, DER
        nonce, resumable load_jsonl & rollback.

        Covers: P0-B4-4, P0-B4-5, P0-B4-6, P0-B4-7, P2-B4-1, P2-B4-2.
        """
        # 1. DER nonce encoding: injective on nonnegative ints (no 63-bit wrap!), rejects < 0.
        digest = b"\xab" * 32
        der_a = pal.build_rfc3161_timestamp_request_der(digest, nonce=nonce_a)
        der_b = pal.build_rfc3161_timestamp_request_der(digest, nonce=nonce_b)
        if nonce_a == nonce_b:
            assert der_a == der_b
        else:
            assert der_a != der_b
        with pytest.raises(ValueError):
            pal.build_rfc3161_timestamp_request_der(digest, nonce=-1)

        # 2. Pre-open TSA accuracy boundary: commit + accuracy == open MUST fail closed (strict '<'
        # required!) AND non-canonical NYSE open/close MUST fail closed (P0-B4-6).
        epoch_day_2023_03_28 = (dt.date(2023, 3, 28) - dt.date(1970, 1, 1)).days
        t_open = int(u2d.session_open_ts_ns(MarketId.US_EQ, epoch_day_2023_03_28))
        t_close = int(u2d.session_close_ts_ns(MarketId.US_EQ, epoch_day_2023_03_28))
        with pytest.raises((pal.LedgerClockError, ValueError)):
            pal.default_horizon_maturity_clocks(t_open - 1, t_close)
        hmac_key = b"v15-formal-ledger-secret-key-32b!"
        ledger = pal.PreOpenCryptographicAuditLedger(hmac_secret_key=hmac_key)
        wwz0 = pal.WWZ26AuditState()
        h_preds = {h: 0.01 for h in pal.CANONICAL_12_HORIZONS}
        mat_clocks = pal.default_horizon_maturity_clocks(t_open, t_close)

        # Boundary commit + accuracy == open -> MUST raise PostOpenCommitError at payload
        # validation!
        with pytest.raises((pal.PostOpenCommitError, ValueError)):
            pal.PreOpenPredictionPayload(
                market_id=MarketId.US_EQ,
                execution_mode=DataMode.MODE_A_PRE2024,
                commit_ts_ns=t_open - accuracy_ns,
                market_open_ts_ns=t_open,
                market_close_ts_ns=t_close,
                horizon_predictions=h_preds,
                weights={101: 0.1},
                p_abstain=0.0,
                wwz26_state=wwz0,
                model_sha256="a" * 64,
                dataset_manifest_sha256="b" * 64,
                var_loss_forecast=0.01,
                es_loss_forecast=0.02,
                wwz26_gamma=0.25,
                horizon_matured_ts_ns=mat_clocks,
                tsa_accuracy_ns=accuracy_ns,
            )
        assert len(ledger.records) == 0  # transactional rollback atomicity!

        # Strict commit + accuracy < open -> succeeds!
        p_valid = pal.PreOpenPredictionPayload(
            market_id=MarketId.US_EQ,
            execution_mode=DataMode.MODE_A_PRE2024,
            commit_ts_ns=t_open - accuracy_ns - 1,
            market_open_ts_ns=t_open,
            market_close_ts_ns=t_close,
            horizon_predictions=h_preds,
            weights={101: 0.1},
            p_abstain=0.0,
            wwz26_state=wwz0,
            model_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            var_loss_forecast=0.01,
            es_loss_forecast=0.02,
            wwz26_gamma=0.25,
            horizon_matured_ts_ns=mat_clocks,
            tsa_accuracy_ns=accuracy_ns,
        )
        rec_c = ledger.commit_pre_open(p_valid)
        assert len(ledger.records) == 1

        # 3. H_1Y cannot reveal at first daily close (P0-B4-6), AND failed reveal leaves ledger
        # untouched!
        with pytest.raises((pal.PrematureRevealError, ValueError)):
            ledger.reveal_post_close(
                target_commit_chain_hash=rec_c.chain_hash,
                reveal_ts_ns=t_close + 1,
                realized_horizon_returns={HorizonId.H_1Y: 0.05},
                realized_portfolio_return=0.01,
            )
        assert len(ledger.records) == 1

        # 4. Post-close override of pre-open bound VaR/ES/gamma MUST fail closed (P0-B4-5)!
        with pytest.raises(ValueError):
            ledger.reveal_post_close(
                target_commit_chain_hash=rec_c.chain_hash,
                reveal_ts_ns=t_close + 1,
                realized_horizon_returns={HorizonId.H_1D: 0.01},
                realized_portfolio_return=0.01,
                var_loss_forecast=0.99,  # disagrees with committed 0.01!
            )
        assert len(ledger.records) == 1

        # 5. JSONL persistence roundtrip rebuilds indexes for post-restart reveal & chain verify
        # (P2-B4-2)!
        tmp_dir: Path = tmp_path_factory.mktemp("ledger_rt")
        jpath = tmp_dir / "audit.jsonl"
        ledger.write_jsonl(jpath)
        reloaded = pal.PreOpenCryptographicAuditLedger.load_jsonl(jpath, hmac_secret_key=hmac_key)
        reloaded.reveal_post_close(
            target_commit_chain_hash=rec_c.chain_hash,
            reveal_ts_ns=t_close + 1,
            realized_horizon_returns={HorizonId.H_1D: 0.01},
            realized_portfolio_return=0.01,
        )
        vr = reloaded.verify_chain()
        assert vr.ok and vr.n_commits == 1 and vr.n_reveals == 1


# ===========================================================================
# GROUP 5: DATA PIPELINE CAUSALITY, GRAPH DUAL-STATE & WAVE-2 SYSTEMIC PROOFS
# ===========================================================================


class TestDataPipelineGraphAndWave2Properties:
    """Universal properties for Tier A data pipelines, B3 dual-state graph, and Wave-2/3 proofs."""

    @FAST_SETTINGS
    @given(
        minute_offset=st.integers(min_value=0, max_value=1438),
        extra_col_val=st.floats(
            min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False
        ),
        hamming_bits=st.integers(min_value=0, max_value=3),
    )
    def test_prop_ta8_intraday_1m_eastmoney_quantmind_causality(
        self,
        minute_offset: int,
        extra_col_val: float,
        hamming_bits: int,
    ) -> None:
        """Exact +60s bar availability, Mode A Dec-31 23:59Z seal, Eastmoney denylist, QuantMind
        SimHash & scope.

        Covers: Pass 1C P0-4, Pass 1A/3A P1-10, P1-18, P1-19.
        """
        # 1. Exact contractual +60s availability & Mode A Dec-31 23:59Z boundary exclusion.
        dec31_start = SEAL_CUTOFF_TS_NS - NS_PER_DAY
        bar_open = dec31_start + minute_offset * 60 * 1_000_000_000
        avail = int(i1m.bar_avail_ts_ns("US", np.array([bar_open], dtype=np.int64))[0])
        assert avail == bar_open + 60 * 1_000_000_000
        assert avail < SEAL_CUTOFF_TS_NS
        # CN BAR_END contractual completion equals exact ts_ns (never shifts earlier or +60s).
        avail_cn = int(i1m.bar_avail_ts_ns("CN", np.array([bar_open], dtype=np.int64))[0])
        assert avail_cn == bar_open
        # Final US/CRYPTO bar 23:59Z completes AT 2024-01-01T00:00:00Z -> violates Mode A seal!
        bar_2359 = SEAL_CUTOFF_TS_NS - 60 * 1_000_000_000
        assert int(i1m.bar_avail_ts_ns("US", np.array([bar_2359], dtype=np.int64))[0]) == (
            SEAL_CUTOFF_TS_NS
        )

        # 2. Eastmoney denylist strips lookahead outcome columns (Pass 1A/3A P1-10).
        for bad_col in (
            "REPURPROGRESS",
            "FINISHDATE",
            "UPDATEDATE",
            "ASSIGN_PROGRESS",
            "D1_CLOSE_ADJCHRATE",
            "EX_DIVIDEND_DAYS",
        ):
            assert ea.match_denylist_reason(bad_col) is not None
        with pytest.raises(ValueError):
            ea.assert_no_lookahead_columns(["NOTICEDATE", "FINISHDATE"])

        # 3. QuantMind SimHash Hamming distance metric axioms + canonical Tier A UID parity (P1-19).
        h1 = qm.simhash_64(f"fed rate decision headline {extra_col_val:.3f}")
        assert qm.hamming_distance_64(h1, h1) == 0
        mask = (1 << hamming_bits) - 1
        h2 = h1 ^ mask
        assert qm.hamming_distance_64(h1, h2) == hamming_bits
        assert qm.hamming_distance_64(h2, h1) == hamming_bits
        qm_uid = qm.compute_event_asset_uid("US", "EQUITY_CS", "AAPL")
        tier_a_uid = auid.build_equity_asset_descriptor("US", "AAPL").asset_uid
        assert qm_uid == tier_a_uid == 0x1192001181E8213C

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=300),
        future_shock=st.floats(
            min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False
        ),
        pre_1996_year=st.integers(min_value=1926, max_value=1995),
    )
    def test_prop_iso8_dynamic_graph_dual_state_staggered_clock_and_surprise_quarantine(
        self,
        seed: int,
        future_shock: float,
        pre_1996_year: int,
    ) -> None:
        """Dual-state self-future isolation (P0-B3-1), staggered clock 0-edges (P1-B3-5), pre-1996
        options & quarantine.

        Covers: P0-B3-1, P1-B3-1, P1-B3-2, P1-B3-3, P1-B3-5, P2-B3-2.
        """
        # 1. Staggered clock reverse precedence: source clock > dest clock at EVERY lag -> 0
        # lead-lag edges (P1-B3-5).
        t_len = 24
        idx = np.arange(t_len, dtype=np.int64)
        base_t = 1_600_000_000_000_000_000
        ts_src = base_t + idx * 10 + 20
        ts_dst = base_t + idx * 10 + 1
        ts_2d = np.stack([ts_src, ts_dst], axis=1)
        r_src = np.sin(idx * 0.5 + seed)
        r_dst = np.roll(r_src, 1)
        panel = deg.StatisticalBarPanel(
            bar_avail_ts_ns=ts_2d,
            returns=np.stack([r_src, r_dst], axis=1),
            asset_uids=np.array([101, 102], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=np.int64,
            ),
        )
        graph_engine = deg.DynamicEconomicGraphV15(
            deg.DynamicEconomicGraphConfig(layer2_contemp_weight=0.0, layer2_lag_weight=1.0)
        )
        graph_engine.set_statistical_panel(panel)
        t_dec = int(ts_2d.max()) + 100
        nodes = [
            deg.GraphNodeState(
                asset_uid=101,
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                avail_ts_ns=int(ts_src[-1]),
                decision_ts_ns=t_dec,
            ),
            deg.GraphNodeState(
                asset_uid=102,
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                avail_ts_ns=int(ts_dst[-1]),
                decision_ts_ns=t_dec,
            ),
        ]
        snap = graph_engine.build_causal_snapshot(nodes)
        # Source clock > dest clock at every lag => zero directed lead-lag edges 101 -> 102!
        dst_edges = snap.neighbors_by_dst.get(102, ())
        assert len(dst_edges) == 0

        # 2. Pre-1996 options boundary (P1-B3-1): pre-1996 defaults to ERA_ABSENT & rejects FRESH!
        t_pre = int(dt.datetime(pre_1996_year, 6, 15, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9)
        obs = nsf.PreEventMarketObservation(
            asset_uid=101,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            obs_ts_ns=t_pre,
            avail_ts_ns=t_pre,
            price_runup_5d_1d=0.0,
            realized_vol_20d=0.0,
        )
        assert obs.options_presence == EraTag.ERA_ABSENT
        with pytest.raises(ValueError):
            nsf.PreEventMarketObservation(
                asset_uid=101,
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                obs_ts_ns=t_pre,
                avail_ts_ns=t_pre,
                price_runup_5d_1d=0.0,
                options_presence=EraTag.FRESH,
            )

        # 3. Log-space exponential decay (P2-B3-2): 1e308 aged 1200 half-lives == 1e308 * 2^-1200!
        decayed = deg._apply_exponential_decay_fp64(1e308, age=1200.0, half_life=1.0)
        expected_dec = math.ldexp(1e308 / (2.0**600), -600)
        assert math.isfinite(decayed) and abs(decayed - expected_dec) <= 1e-11 * expected_dec

        # 4. Dual-state self-future isolation in CausalSupplyChainMessagePasser (P0-B3-1) with
        #    ACTIVATED non-zero w_out!
        g_mp = torch.Generator().manual_seed(seed + 41)
        mp_graph = deg.DynamicEconomicGraphV15(
            deg.DynamicEconomicGraphConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        t_src_av = base_t + 100
        t_dst_dec = base_t + 200
        t_dst_fut = base_t + 500
        mp_graph.add_fundamental_edge(
            deg.FundamentalEdgeRecord(
                src_asset_uid=101,
                dst_asset_uid=102,
                filing_avail_ts_ns=base_t,
                base_weight=0.8,
            )
        )
        mp_en = deg.CausalSupplyChainMessagePasser(
            deg.SupplyChainMessagePasserConfig(
                d_model=8, n_heads=2, data_mode=DataMode.MODE_A_PRE2024, enabled=True
            )
        ).double()
        _activate_terminal_weight(mp_en.w_out.weight, seed=seed + 43, scale=0.35)
        mp_en.eval()
        h_src_base = torch.randn(2, 8, generator=g_mp, dtype=torch.float64)
        h_src_mut = h_src_base.clone()
        # Mutate destination's future source-side state (avail=t_dst_fut > t_dst_dec) by shock
        h_src_mut[1] = h_src_mut[1] + float(future_shock)
        h_dst = torch.randn(2, 8, generator=g_mp, dtype=torch.float64)
        uid_t = torch.tensor([101, 102], dtype=torch.int64)
        mkt_t = torch.tensor([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=torch.int64)
        inst_t = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        src_av_t = torch.tensor([t_src_av, t_dst_fut], dtype=torch.int64)
        dec_t = torch.tensor([t_dst_dec, t_dst_dec], dtype=torch.int64)
        dst_av_t = torch.tensor([t_src_av, t_src_av], dtype=torch.int64)
        with torch.no_grad():
            out_m1 = mp_en(
                h_src_base,
                asset_uid=uid_t,
                market_id=mkt_t,
                instrument_type=inst_t,
                avail_ts_ns=src_av_t,
                decision_ts_ns=dec_t,
                graph=mp_graph,
                dest_node_states=h_dst,
                dest_state_avail_ts_ns=dst_av_t,
            )
            out_m2 = mp_en(
                h_src_mut,
                asset_uid=uid_t,
                market_id=mkt_t,
                instrument_type=inst_t,
                avail_ts_ns=src_av_t,
                decision_ts_ns=dec_t,
                graph=mp_graph,
                dest_node_states=h_dst,
                dest_state_avail_ts_ns=dst_av_t,
            )
        # Non-vacuous message passing on dst=102 AND literal 0.000e+00 drift from future_shock!
        assert float((out_m1[1] - h_dst[1]).abs().max().item()) > 1e-4
        assert float((out_m1[1] - out_m2[1]).abs().max().item()) == 0.0
        # P0-B3-1: Even with enabled=False, future dest_state_avail_ts_ns > dec_t MUST fail closed!
        with pytest.raises((deg.ReverseTimeEdgeError, ValueError)):
            mp_en(
                h_src_base,
                asset_uid=uid_t,
                market_id=mkt_t,
                instrument_type=inst_t,
                avail_ts_ns=src_av_t,
                decision_ts_ns=dec_t,
                graph=mp_graph,
                dest_node_states=h_dst,
                dest_state_avail_ts_ns=torch.tensor([t_src_av, t_dst_fut], dtype=torch.int64),
                enabled=False,
            )

        # 5. Narrative surprise quarantine (P1-B3-2 / P1-B3-3): post-decision event carrying
        #    future_shock is excluded from decompose_stream with 0.000e+00 drift!
        decomp = nsf.SurpriseResidualDecomposer(
            nsf.SurpriseDecomposerConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        ev_past = nsf.NarrativeEventRecord(
            event_id="ev_past",
            asset_uid=101,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            event_type="earnings_8k",
            pub_ts_ns=base_t,
            arrival_ts_ns=base_t + 50,
            event_embedding=np.array([1.0, 0.5, -0.25, 0.75], dtype=np.float64),
            actual_signal=0.2,
        )
        ev_future = nsf.NarrativeEventRecord(
            event_id="ev_future",
            asset_uid=101,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            event_type="earnings_8k",
            pub_ts_ns=base_t + 500,
            arrival_ts_ns=base_t + 600,
            event_embedding=np.array([future_shock, -future_shock, 1.0, 0.0], dtype=np.float64),
            actual_signal=float(future_shock),
        )
        s_clean = decomp.decompose_stream([ev_past], decision_ts_ns=base_t + 200)
        s_with_fut = decomp.decompose_stream([ev_past, ev_future], decision_ts_ns=base_t + 200)
        assert len(s_clean) == 1 and len(s_with_fut) == 1
        assert abs(s_clean[0].raw_surprise - s_with_fut[0].raw_surprise) == 0.0
        assert np.array_equal(
            s_clean[0].narrative_surprise_embedding, s_with_fut[0].narrative_surprise_embedding
        )
        with pytest.raises((nsf.CausalClockViolationError, nsf.QuarantinedEventError, ValueError)):
            decomp.decompose_stream(
                [ev_past, ev_future], decision_ts_ns=base_t + 200, reject_post_decision=True
            )

    @FAST_SETTINGS
    @given(
        shift_exp=st.sampled_from([0, 20, 40, 48, 50, 52]),
        col0_exp=st.sampled_from([0, 50, 150, 200]),
        p_tail=st.floats(min_value=0.15, max_value=0.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_arith9_wave2_cvar_translation_multiscale_factor_and_pass4b_exact(
        self,
        shift_exp: int,
        col0_exp: int,
        p_tail: float,
    ) -> None:
        """Locks Wave-2 systemic CVaR cash-translation (CE-B4-1/B5-7/B6-4), multi-scale factor neut
        (CE-B5-6/B6-3), and Pass 4B exact BVC/barrier.

        Covers: CE-B4-1, CE-B5-6, CE-B5-7, CE-B6-3, CE-B6-4, Pass 4B P1-18, P0-8.
        """
        # 1. Exact rational BVC non-promotion (Pass 4B P1-18): [0.5 - 2^-54, 0.5] sum < 1.0 -> [0,
        # 0]!
        bvc = mpc.bvc_volume_clock_toxicity_fp64(
            np.array([100.0, 101.0, 102.0], dtype=np.float64),
            np.array([0.5 - 2.0**-54, 0.5, 2.0**-54], dtype=np.float64),
            bucket_volume=1.0,
            n_vpin_buckets=2,
        )
        np.testing.assert_array_equal(
            bvc["completed_buckets_cum"], np.array([0, 0, 1], dtype=np.int64)
        )

        # 2. Exact Triple-Barrier R >= 1.0 floor with ZERO 1e-12 downward fuzz (Pass 4B P0-8).
        tb = ex_laws.evaluate_triple_barrier_policy(
            tp_pct=1.0 - 2.0**-53, sl_pct=1.0, min_reward_risk_ratio=1.0
        )
        assert not tb.approved

        # 3. Wave-2 CE-B4-1 / CE-B5-7 / CE-B6-4: Smooth CVaR coherent cash-translation axiom
        # sum(dCVaR/dL) == 1.0!
        sh = float(1 << shift_exp)
        base_vals = [0.0, 2.0, 4.0]
        shifted_vals = [sh + v for v in base_vals]

        # Base reference gradient (unshifted)
        l_base = torch.tensor([base_vals], dtype=torch.float64, requires_grad=True)
        c_base = idc.envelope_smooth_cvar_fp64(l_base, p_tail=p_tail, tau=0.01)
        c_base.sum().backward()
        g_base = l_base.grad.detach().clone()
        assert abs(float(g_base.sum().item()) - 1.0) <= 1e-10

        # B6 envelope_smooth_cvar_fp64
        l_b6 = torch.tensor([shifted_vals], dtype=torch.float64, requires_grad=True)
        c_b6 = idc.envelope_smooth_cvar_fp64(l_b6, p_tail=p_tail, tau=0.01)
        c_b6.sum().backward()
        assert l_b6.grad is not None and abs(float(l_b6.grad.sum().item()) - 1.0) <= 1e-10
        assert float((l_b6.grad - g_base).abs().max().item()) <= 1e-10

        # B5 envelope_smooth_cvar_cinf
        l_b5 = torch.tensor([shifted_vals], dtype=torch.float64, requires_grad=True)
        c_b5 = sdm.envelope_smooth_cvar_cinf(l_b5, p_tail=p_tail, tau=0.01)
        c_b5.sum().backward()
        assert l_b5.grad is not None and abs(float(l_b5.grad.sum().item()) - 1.0) <= 1e-10
        assert float((l_b5.grad - g_base).abs().max().item()) <= 1e-10

        # B4 _envelope_smooth_cvar
        l_b4 = torch.tensor(shifted_vals, dtype=torch.float64, requires_grad=True)
        c_b4 = mse._envelope_smooth_cvar(l_b4, p_tail=p_tail, tau=0.01)
        c_b4.sum().backward()
        assert l_b4.grad is not None and abs(float(l_b4.grad.sum().item()) - 1.0) <= 1e-10
        assert float((l_b4.grad - g_base[0]).abs().max().item()) <= 1e-10

        # 4. Wave-2 CE-B5-6 / CE-B6-3: Multi-scale factor neutralization (col0=10^200, col1=1.0)
        # exact column invariance!
        c0 = 10.0**col0_exp
        sc_v = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64)
        b_ms = torch.tensor([[[c0, 1.0], [-c0, 2.0], [c0, -1.0], [-c0, -2.0]]], dtype=torch.float64)
        b_col1 = torch.tensor([[1.0, 2.0, -1.0, -2.0]], dtype=torch.float64)
        o_b6_fac = idc._differentiable_factor_neutralize_fp64(sc_v, b_ms, ridge_lambda=1e-4)
        assert torch.isfinite(o_b6_fac).all()
        assert abs(float((o_b6_fac * b_col1).sum().item())) <= 1e-3

        o_b5_fac = sdm.differentiable_factor_neutralize_fp64(sc_v, b_ms, ridge_lambda=1e-4)
        assert torch.isfinite(o_b5_fac).all()
        assert abs(float((o_b5_fac * b_col1).sum().item())) <= 1e-3

        # 5. Wave-3 CE-B4-2 / CE-B5-8 / CE-B6-5: Smooth CVaR exact coherence under +/-1e100
        #    outliers and extreme tail probability p_tail=1e-20 across ALL THREE (B4, B5, B6)!
        for vals in ([-1e100, 0.0, 2.0, 4.0], [0.0, 2.0, 4.0, 1e100]):
            xb4 = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
            yb4 = mse._envelope_smooth_cvar(xb4, p_tail=0.6, tau=0.01)
            gb4 = torch.autograd.grad(yb4.sum(), xb4)[0]
            assert abs(float(gb4.sum().item()) - 1.0) <= 1e-10
            xb5 = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
            yb5 = sdm.envelope_smooth_cvar_cinf(xb5, p_tail=0.6, tau=0.01)
            gb5 = torch.autograd.grad(yb5.sum(), xb5)[0]
            assert abs(float(gb5.sum().item()) - 1.0) <= 1e-10
            xb6 = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
            yb6 = idc.envelope_smooth_cvar_fp64(xb6, p_tail=0.6, tau=0.01)
            gb6 = torch.autograd.grad(yb6.sum(), xb6)[0]
            assert abs(float(gb6.sum().item()) - 1.0) <= 1e-10
            if vals[0] < 0.0:
                assert abs(float(yb4.detach().item()) - 2.502804215279) <= 1e-6
                assert abs(float(yb5.detach().item()) - 2.502804215279) <= 1e-6
                assert abs(float(yb6.detach().item()) - 2.502804215279) <= 1e-6

        for fn_cvar in (
            mse._envelope_smooth_cvar,
            sdm.envelope_smooth_cvar_cinf,
            idc.envelope_smooth_cvar_fp64,
        ):
            xz = torch.zeros((1, 4), dtype=torch.float64, requires_grad=True)
            yz = fn_cvar(xz, p_tail=1e-20, tau=0.01)
            gz = torch.autograd.grad(yz.sum(), xz)[0]
            assert abs(float(gz.sum().item()) - 1.0) <= 1e-9
            assert abs(float(yz.detach().item()) - 0.01 * (1.0 - math.log(1e-20))) <= 1e-6

        # 6. Wave-4 CE-B4-3 / CE-B5-9 / CE-B6-6 + P1-B6-5: Wide-gap integer-split non-cancelling
        #    plateau lock & extreme +/-1e308 / near-integer boundary coherence across B4, B5, B6!
        for fn_cvar in (
            mse._envelope_smooth_cvar,
            sdm.envelope_smooth_cvar_cinf,
            idc.envelope_smooth_cvar_fp64,
        ):
            for g_vals, g_p, g_exact in (
                ([-1e20, 0.0, 2.0, 4.0], 0.75, 2.0),
                ([-1e20, -1e20, 2.0, 4.0], 0.50, 3.0),
            ):
                xg = torch.tensor([g_vals], dtype=torch.float64, requires_grad=True)
                yg = fn_cvar(xg, p_tail=g_p, tau=1e-4)
                gg = torch.autograd.grad(yg.sum(), xg)[0]
                assert abs(float(yg.detach().item()) - g_exact) <= 1e-9
                assert abs(float(gg.sum().item()) - 1.0) <= 1e-10
            # Extreme symmetric [-1e308, +1e308] @ 0.50 & near-integer p=0.25-1e-13
            xsym = torch.tensor([[-1e308, 1e308]], dtype=torch.float64, requires_grad=True)
            ysym = fn_cvar(xsym, p_tail=0.5, tau=1e-4)
            gsym = torch.autograd.grad(ysym.sum(), xsym)[0]
            assert abs(float(ysym.detach().item()) - 1e308) <= 1e-12 * 1e308
            assert abs(float(gsym.sum().item()) - 1.0) <= 1e-10
            xni = torch.tensor(
                [[-1e300, -1e300, -1e300, 0.0]], dtype=torch.float64, requires_grad=True
            )
            yni = fn_cvar(xni, p_tail=0.25 - 1e-13, tau=0.01)
            gni = torch.autograd.grad(yni.sum(), xni)[0]
            assert 0.0 <= float(yni.detach().item()) <= 1e-6
            assert abs(float(gni.sum().item()) - 1.0) <= 1e-10
            # CE-B5-10 closed across B4/B5/B6: singleton [0.0] at p_tail=1e-250, tau=1e100
            xsing = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
            ysing = fn_cvar(xsing, p_tail=1e-250, tau=1e100)
            gsing = torch.autograd.grad(ysing.sum(), xsing)[0]
            assert math.isfinite(float(ysing.detach().item()))
            assert abs(float(ysing.detach().item()) - 5.76646273245e102) <= 1e94
            assert abs(float(gsing.sum().item()) - 1.0) <= 1e-10

        # 7. Wave-5 CE-B5-11 / CE-B6-7 & P1-B4-8: Constant-row huge-tau (1e308) & subnormal-tau
        #    (2^-1074) exact coherence locked across ALL THREE (B4, B5, B6) — 23/23 CLOSED!
        for fn_cvar in (
            mse._envelope_smooth_cvar,
            sdm.envelope_smooth_cvar_cinf,
            idc.envelope_smooth_cvar_fp64,
        ):
            x_huge_t = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
            y_huge_t = fn_cvar(x_huge_t, p_tail=0.5, tau=1e308)
            g_huge_t = torch.autograd.grad(y_huge_t.sum(), x_huge_t)[0]
            assert abs(float(y_huge_t.detach().item()) - 2.0 * math.log(2.0) * 1e308) <= 1e296
            assert abs(float(g_huge_t.sum().item()) - 1.0) <= 1e-12
            x_sub_t = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
            y_sub_t = fn_cvar(x_sub_t, p_tail=0.5, tau=math.ldexp(1.0, -1074))
            g_sub_t = torch.autograd.grad(y_sub_t.sum(), x_sub_t)[0]
            assert math.isfinite(float(y_sub_t.detach().item()))
            assert abs(float(g_sub_t.sum().item()) - 1.0) <= 1e-12

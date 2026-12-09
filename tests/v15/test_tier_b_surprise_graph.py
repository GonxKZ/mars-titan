"""Exhaustive 4-Pillar Test Suite for V15 Tier B Mejora D (Wall 3: Surprise + 3-Layer Graph).

Covers all required functional invariants and ALL 4 mandatory testing pillars:
1. Pillar 1 — Numerical Gradient Verification (``torch.autograd.gradcheck`` in FP64) for
   ``CausalNarrativeMicrostructureFuser``, ``smooth_orthogonal_surprise_torch`` (at cold-start
   ``p=0``), and ``CausalSupplyChainMessagePasser`` (with positive AND negative signed edges).
2. Pillar 2 — Differential Testing against independent naive exact FP64 references.
3. Pillar 3 — Property-Based Fuzzing (``hypothesis`` with ``derandomize=True``) over clocks,
   permutations, extreme magnitudes (``1e-10``..``1e10``), ``NaN``, ``±inf``, and ``INT64_MIN``.
4. Pillar 4 — Mutation / Positive-Control Testing verifying 100% mutant kill rate (0 survivors).
"""

from __future__ import annotations

import datetime as dt
import decimal
import math
import sys
from enum import IntEnum
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.autograd.gradcheck import GradcheckError

from mars_titan.v15.contracts.asset_uid import compute_asset_uid
from mars_titan.v15.contracts.types import (
    INT64_MIN,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
    TimestampPrecision,
)
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    CausalNewsEventV15,
    EventScope,
    compute_event_asset_uid,
)
from mars_titan.v15.kernels.exact_numerics import (
    assert_fp64_parity,
    assert_zero_drift_disabled,
)
from mars_titan.v15.tier_b.dynamic_economic_graph import (
    CANONICAL_MACRO_FACTORS,
    EDGE_FEATURE_DIM,
    NS_PER_DAY,
    NS_PER_HOUR,
    CausalGraphSnapshot,
    CausalSupplyChainMessagePasser,
    DynamicEconomicGraphConfig,
    DynamicEconomicGraphV15,
    FM8IsolationViolationError,
    FundamentalEdgeRecord,
    GraphNodeState,
    MacroFactorExposureRecord,
    MacroShockRecord,
    ReverseTimeEdgeError,
    StatisticalBarPanel,
    SupplyChainMessagePasserConfig,
    _apply_exponential_decay_fp64,
    rmt_marchenko_pastur_denoise_corr_fp64,
    rmt_rectangular_lead_lag_fp64,
    skew_symmetric_lead_lag_fp64,
)
from mars_titan.v15.tier_b.narrative_surprise_fusion import (
    NS_PER_MINUTE,
    OPTIONS_ERA_START_TS_NS,
    CausalClockViolationError,
    CausalNarrativeMicrostructureFuser,
    NarrativeEventRecord,
    NarrativeMicrostructureFuserConfig,
    PostArrivalMicroBar,
    PreEventMarketObservation,
    QuarantinedEventError,
    SurpriseDecomposerConfig,
    SurpriseResidualDecomposer,
    UnrepresentableOrthogonalizationError,
    _exact_sfrac_terms_div_sqrt_to_fp64,
    _exact_sqrt_fraction_to_fp64,
    _scaled_attention_logits_fp64_torch,
    _sfrac_terms_to_fp64,
    compute_bns_jump_variation_fp64,
    compute_integrated_ofi_fp64,
    from_quantmind_event,
    pack_post_arrival_micro_bars,
    smooth_orthogonal_surprise_torch,
    summarize_microstructure_confirmation,
)


def _utc_ns(year: int, month: int, day: int, hour: int = 0, minute: int = 0, sec: int = 0) -> int:
    return int(
        round(dt.datetime(year, month, day, hour, minute, sec, tzinfo=dt.UTC).timestamp() * 1e9)
    )


def _uid(market: MarketId, inst: InstrumentType, key: str) -> int:
    return compute_asset_uid(market, inst, key, listing_epoch_id=1)


# ===========================================================================
# Part 1: SurpriseResidualDecomposer Functional & Causal Invariant Tests
# ===========================================================================


class TestSurpriseResidualDecomposer:
    """Verify dual clocks, zero-peek prior, priced-in exhaustion, FM-8, and Mode A seal."""

    def test_future_mutation_invariance_exact_zero(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "NVDA")
        t_pub = _utc_ns(2023, 6, 15, 20, 5)
        t_arr = _utc_ns(2023, 6, 15, 20, 6)
        t_dec = _utc_ns(2023, 6, 15, 20, 15)

        target = NarrativeEventRecord(
            event_id="ev_target",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="earnings",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            event_embedding=np.array([0.8, 0.4, -0.2, 0.5], dtype=np.float64),
            actual_signal=1.25,
            speaker_or_issuer_key="NVDA",
        )
        prior_ev = NarrativeEventRecord(
            event_id="ev_prior",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub - 3 * NS_PER_DAY,
            arrival_ts_ns=t_pub - 3 * NS_PER_DAY + NS_PER_MINUTE,
            event_embedding=np.array([0.3, 0.2, 0.1, -0.4], dtype=np.float64),
            actual_signal=0.4,
            speaker_or_issuer_key="NVDA",
        )
        concurrent_ev_a = NarrativeEventRecord(
            event_id="ev_concurrent",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_pub,
            event_embedding=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            actual_signal=5.0,
            speaker_or_issuer_key="NVDA",
        )
        future_ev_a = NarrativeEventRecord(
            event_id="ev_future",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub + NS_PER_DAY,
            arrival_ts_ns=t_pub + NS_PER_DAY + NS_PER_MINUTE,
            event_embedding=np.array([-5.0, 9.0, 2.0, -8.0], dtype=np.float64),
            actual_signal=-9.0,
            speaker_or_issuer_key="NVDA",
        )
        obs_pre = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.04,
            sector_runup_5d_1d=0.01,
            implied_vol=0.42,
            vol_skew=0.15,
            macro_consensus=0.25,
            realized_vol_20d=0.35,
            momentum_20d=0.06,
        )
        obs_at_pub_a = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub,
            avail_ts_ns=t_pub,
            price_runup_5d_1d=0.01,
            macro_consensus=0.0,
        )
        obs_future_a = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_dec,
            avail_ts_ns=t_dec + NS_PER_HOUR,
            price_runup_5d_1d=-0.50,
            macro_consensus=-10.0,
        )

        # Heavily mutated concurrent & future records (still pre-2024 in Mode A)
        concurrent_ev_b = NarrativeEventRecord(
            event_id="ev_concurrent",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_pub + 10 * NS_PER_MINUTE,
            event_embedding=np.array([1e6, -1e6, 5e5, -2e5], dtype=np.float64),
            actual_signal=-1e6,
            speaker_or_issuer_key="NVDA",
        )
        future_ev_b = NarrativeEventRecord(
            event_id="ev_future",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub + 2 * NS_PER_DAY,
            arrival_ts_ns=t_pub + 2 * NS_PER_DAY,
            event_embedding=np.array([9e6, 9e6, 9e6, 9e6], dtype=np.float64),
            actual_signal=9e6,
            speaker_or_issuer_key="NVDA",
        )
        obs_at_pub_b = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub,
            avail_ts_ns=t_pub,
            price_runup_5d_1d=1e5,
            macro_consensus=1e5,
        )
        obs_future_b = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_dec,
            avail_ts_ns=t_dec + 5 * NS_PER_HOUR,
            price_runup_5d_1d=1e6,
            macro_consensus=1e6,
        )

        dec = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        res_a = dec.decompose_event(
            target,
            decision_ts_ns=t_dec,
            history_events=[prior_ev, concurrent_ev_a, future_ev_a],
            pre_event_market_obs=[obs_pre, obs_at_pub_a, obs_future_a],
        )
        res_b = dec.decompose_event(
            target,
            decision_ts_ns=t_dec,
            history_events=[future_ev_b, concurrent_ev_b, prior_ev],
            pre_event_market_obs=[obs_future_b, obs_pre, obs_at_pub_b],
        )

        assert_zero_drift_disabled(
            res_a.narrative_surprise_embedding,
            res_b.narrative_surprise_embedding,
            label="surprise_emb_future_mutation",
        )
        assert_zero_drift_disabled(
            res_a.expected_prior.expected_embedding,
            res_b.expected_prior.expected_embedding,
            label="prior_emb_future_mutation",
        )
        assert_zero_drift_disabled(
            res_a.scalar_feature_vector(),
            res_b.scalar_feature_vector(),
            label="surprise_scalars_future_mutation",
        )
        assert res_a.expected_prior.n_prior_events_used == 1
        assert res_b.expected_prior.n_prior_events_used == 1

        stream_a = dec.decompose_stream(
            [prior_ev, target, future_ev_a],
            decision_ts_ns=t_dec,
            pre_event_market_obs=[obs_pre, obs_future_a],
            reject_post_decision=False,
        )
        stream_b = dec.decompose_stream(
            [future_ev_b, target, prior_ev],
            decision_ts_ns=t_dec,
            pre_event_market_obs=[obs_future_b, obs_pre],
            reject_post_decision=False,
        )
        assert len(stream_a) == len(stream_b) == 2
        for ra, rb in zip(stream_a, stream_b, strict=True):
            assert_zero_drift_disabled(
                ra.scalar_feature_vector(),
                rb.scalar_feature_vector(),
                label="stream_future_mutation",
            )

    def test_rejects_arrival_before_pub_post_decision_and_mode_a_seal(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "AAPL")
        t_pub = _utc_ns(2023, 5, 10, 14, 0)
        t_dec = _utc_ns(2023, 5, 10, 14, 30)

        with pytest.raises(CausalClockViolationError):
            NarrativeEventRecord(
                event_id="bad_clock",
                asset_uid=uid,
                market_id=MarketId.US_EQ,
                event_type="sec_8k",
                pub_ts_ns=t_pub,
                arrival_ts_ns=t_pub - 1,
                event_embedding=np.ones(4, dtype=np.float64),
                actual_signal=1.0,
            )

        dec = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        late_ev = NarrativeEventRecord(
            event_id="post_decision_arr",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="sec_8k",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_dec + 1,
            event_embedding=np.ones(4, dtype=np.float64),
            actual_signal=1.0,
        )
        with pytest.raises(CausalClockViolationError):
            dec.decompose_event(late_ev, decision_ts_ns=t_dec)
        with pytest.raises(CausalClockViolationError):
            dec.decompose_stream([late_ev], decision_ts_ns=t_dec, reject_post_decision=True)

        date_only_ev = NarrativeEventRecord(
            event_id="date_only_eq",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="macro",
            pub_ts_ns=t_dec,
            arrival_ts_ns=t_dec,
            event_embedding=np.ones(4, dtype=np.float64),
            actual_signal=0.5,
            precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        )
        with pytest.raises(CausalClockViolationError):
            dec.decompose_event(date_only_ev, decision_ts_ns=t_dec)

        post2024_ev = NarrativeEventRecord(
            event_id="post2024",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="fomc",
            pub_ts_ns=SEAL_CUTOFF_TS_NS,
            arrival_ts_ns=SEAL_CUTOFF_TS_NS,
            event_embedding=np.ones(4, dtype=np.float64),
            actual_signal=0.5,
        )
        with pytest.raises(SealViolationError):
            dec.decompose_event(post2024_ev, decision_ts_ns=SEAL_CUTOFF_TS_NS)

        res_mode_b = dec.decompose_event(
            post2024_ev,
            decision_ts_ns=SEAL_CUTOFF_TS_NS + NS_PER_HOUR,
            data_mode=DataMode.MODE_B_LIVE_T0,
        )
        assert math.isfinite(res_mode_b.standardized_surprise)

    def test_identical_positive_headline_unpriced_vs_priced_in_sell_the_news(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "AMD")
        t_pub = _utc_ns(2023, 8, 2, 20, 15)
        t_arr = _utc_ns(2023, 8, 2, 20, 16)
        t_dec = _utc_ns(2023, 8, 2, 20, 30)

        headline_emb = np.array([0.9, 0.3, -0.1, 0.2, 0.5, -0.3], dtype=np.float64)
        headline_ev = NarrativeEventRecord(
            event_id="ev_pos_earnings_beat",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="earnings",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            event_embedding=headline_emb,
            actual_signal=1.0,
            speaker_or_issuer_key="AMD",
        )

        # Scenario A: flat/negative drift (-2%), no repeated prior tone -> genuine unpriced shock
        obs_flat_neg = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=-0.02,
            sector_runup_5d_1d=-0.01,
            implied_vol=0.25,
            realized_vol_20d=0.25,
            vol_skew=0.0,
            macro_consensus=0.0,
        )

        # Scenario B: +20% pre-announcement run-up + 3 repeated positive headlines -> priced-in!
        obs_runup_20pct = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.20,
            sector_runup_5d_1d=0.04,
            implied_vol=0.38,
            realized_vol_20d=0.25,
            vol_skew=0.35,
            macro_consensus=0.10,
            momentum_20d=0.18,
        )
        repeated_prior_events = [
            NarrativeEventRecord(
                event_id=f"prior_pos_{k}",
                asset_uid=uid,
                market_id=MarketId.US_EQ,
                event_type="news",
                pub_ts_ns=t_pub - (k + 1) * NS_PER_DAY,
                arrival_ts_ns=t_pub - (k + 1) * NS_PER_DAY + NS_PER_MINUTE,
                event_embedding=headline_emb,
                actual_signal=1.0,
                speaker_or_issuer_key="AMD",
            )
            for k in range(3)
        ]

        decomposer = SurpriseResidualDecomposer()
        res_unpriced = decomposer.decompose_event(
            headline_ev,
            decision_ts_ns=t_dec,
            history_events=[],
            pre_event_market_obs=[obs_flat_neg],
        )
        res_priced_in = decomposer.decompose_event(
            headline_ev,
            decision_ts_ns=t_dec,
            history_events=repeated_prior_events,
            pre_event_market_obs=[obs_runup_20pct],
        )

        assert res_unpriced.standardized_surprise > 2.0
        assert res_unpriced.effective_surprise > 2.0
        assert res_unpriced.priced_in_exhaustion < 0.05
        assert res_unpriced.embedding_novelty_ratio == pytest.approx(1.0, abs=1e-12)

        assert res_priced_in.standardized_surprise < 0.0
        assert res_priced_in.effective_surprise < 0.0
        assert res_priced_in.priced_in_exhaustion > 0.90
        assert res_priced_in.embedding_novelty_ratio < 1e-12
        assert res_priced_in.cosine_alignment_with_prior == pytest.approx(1.0, abs=1e-12)

        dot_orth = float(
            np.dot(
                res_priced_in.narrative_surprise_embedding,
                res_priced_in.expected_prior.expected_embedding,
            )
        )
        assert abs(dot_orth) <= 1e-14
        recon = res_priced_in.projected_embedding + res_priced_in.narrative_surprise_embedding
        assert np.max(np.abs(recon - headline_emb)) <= 1e-14

    def test_pre1996_options_era_absent_honesty_and_micro_helpers(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "IBM")
        t_pub = _utc_ns(1990, 4, 18, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        ev = NarrativeEventRecord(
            event_id="ev_1990",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="earnings",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            event_embedding=np.array([1.0, 0.0, 0.5], dtype=np.float64),
            actual_signal=1.0,
            speaker_role="ceo_qa",
        )
        assert ev.speaker_or_issuer_key.endswith(":ceo_qa")

        obs_1990 = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.0,
            implied_vol=None,
            vol_skew=0.99,  # Must be ignored because options_presence == ERA_ABSENT!
            realized_vol_20d=0.22,
            options_presence=EraTag.ERA_ABSENT,
        )
        res = SurpriseResidualDecomposer().decompose_event(
            ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_1990]
        )
        assert res.expected_prior.options_presence == EraTag.ERA_ABSENT
        assert res.expected_prior.implied_vol is None
        assert res.expected_prior.vol_skew == 0.0
        assert res.priced_in_exhaustion == 0.0

        # Integrated OFI (L1 fallback and multi-level PC1 weighted) + BNS Jump Variation
        assert compute_integrated_ofi_fp64([0.75]) == pytest.approx(0.75, abs=1e-14)
        iofi = compute_integrated_ofi_fp64([1.0, 0.5, 0.25], pc1_weights=[0.5, 0.3, 0.2])
        assert iofi == pytest.approx(0.70, abs=1e-14)

        rets_smooth = np.full(10, 0.01, dtype=np.float64)
        rv_s, bv_s, jv_s = compute_bns_jump_variation_fp64(rets_smooth)
        assert rv_s == pytest.approx(1e-3, abs=1e-14)
        assert jv_s == 0.0 and bv_s > rv_s

        rets_jump = np.array([0.001, 0.001, 0.10, 0.001, 0.001], dtype=np.float64)
        rv_j, bv_j, jv_j = compute_bns_jump_variation_fp64(rets_jump)
        assert jv_j > 0.009 and rv_j > bv_j

    def test_fm8_isolation_and_quantmind_event_bridge(self) -> None:
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "MSFT")
        t_pub = _utc_ns(2023, 4, 25, 20, 5)
        t_arr = _utc_ns(2023, 4, 25, 20, 6)
        t_dec = _utc_ns(2023, 4, 25, 20, 15)

        qm_ev = CausalNewsEventV15(
            source="us_sec_8k",
            event_id="qm_8k_001",
            headline="Microsoft beats cloud revenue expectations",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            market="US",
            ticker="MSFT",
            asset_uid=uid_us,
        )
        rec_us = from_quantmind_event(
            qm_ev,
            event_embedding=np.array([1.0, -0.5, 0.25], dtype=np.float64),
            actual_signal=1.1,
            event_type="sec_8k",
            speaker_or_issuer_key="SHARED_KEY",
        )
        cn_prior = NarrativeEventRecord(
            event_id="cn_prior_001",
            asset_uid=uid_us,
            market_id=MarketId.CN_A,
            event_type="cninfo",
            pub_ts_ns=t_pub - NS_PER_DAY,
            arrival_ts_ns=t_pub - NS_PER_DAY + NS_PER_MINUTE,
            event_embedding=np.array([1.0, -0.5, 0.25], dtype=np.float64),
            actual_signal=50.0,
            speaker_or_issuer_key="SHARED_KEY",
        )
        dec = SurpriseResidualDecomposer()
        r_clean = dec.decompose_event(rec_us, decision_ts_ns=t_dec, history_events=[])
        r_with_cn = dec.decompose_event(rec_us, decision_ts_ns=t_dec, history_events=[cn_prior])
        assert_zero_drift_disabled(
            r_clean.scalar_feature_vector(),
            r_with_cn.scalar_feature_vector(),
            label="decomposer_fm8_isolation",
        )
        assert r_with_cn.expected_prior.n_prior_events_used == 0


# ===========================================================================
# Part 2: CausalNarrativeMicrostructureFuser Tests
# ===========================================================================


class TestCausalNarrativeMicrostructureFuser:
    """Verify post-arrival bar gating, off-switch RNG isolation, Single-Zero W_out=0, safety."""

    def _make_sample_inputs(self, *, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(777)
        b_sz, d_m, s_dim, sca_dim, m_bars, m_dim = 2, 16, 8, 4, 6, 5
        t_pub = _utc_ns(2023, 7, 10, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 6 * NS_PER_MINUTE

        hidden = torch.randn((b_sz, d_m), generator=g, dtype=dtype)
        s_emb = torch.randn((b_sz, s_dim), generator=g, dtype=dtype)
        s_sca = torch.randn((b_sz, sca_dim), generator=g, dtype=dtype)
        micro = torch.randn((b_sz, m_bars, m_dim), generator=g, dtype=dtype)

        # Bar 0 pre-arrival (<arr), 1..3 causal post-arrival [arr, dec], 4..5 future (>dec)
        bar_ts_row = torch.tensor(
            [
                t_arr - NS_PER_MINUTE,
                t_arr,
                t_arr + NS_PER_MINUTE,
                t_arr + 5 * NS_PER_MINUTE,
                t_dec + NS_PER_MINUTE,
                t_dec + 15 * NS_PER_MINUTE,
            ],
            dtype=torch.int64,
        )
        bar_ts = bar_ts_row.unsqueeze(0).expand(b_sz, m_bars).clone()
        h_idx = torch.tensor([[0, 0, 0, 1, 0, 2], [0, 0, 0, 1, 0, 2]], dtype=torch.int64)
        return {
            "hidden": hidden,
            "surprise_emb": s_emb,
            "surprise_scalars": s_sca,
            "micro_bars": micro,
            "bar_avail_ts_ns": bar_ts,
            "bar_horizon_idx": h_idx,
            "pub_ts_ns": torch.full((b_sz,), t_pub, dtype=torch.int64),
            "arrival_ts_ns": torch.full((b_sz,), t_arr, dtype=torch.int64),
            "decision_ts_ns": torch.full((b_sz,), t_dec, dtype=torch.int64),
        }

    def test_post_decision_and_pre_arrival_bar_mutation_exact_zero(self) -> None:
        cfg = NarrativeMicrostructureFuserConfig(
            d_model=16, surprise_dim=8, scalar_dim=4, micro_dim=5, n_heads=4
        )
        mod = CausalNarrativeMicrostructureFuser(cfg)
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.eye(16, dtype=torch.float32) * 0.25)

        inp_a = self._make_sample_inputs()
        out_a, diag_a = mod(**inp_a, return_diagnostics=True)
        assert diag_a.n_active_bars_total == 6

        inp_b = {k: v.clone() for k, v in inp_a.items()}
        inp_b["micro_bars"][:, 0, :] = 1e6
        inp_b["micro_bars"][:, 4, :] = -1e7
        inp_b["micro_bars"][:, 5, :] = 9e6
        inp_b["bar_avail_ts_ns"][:, 5] += 2 * NS_PER_HOUR

        out_b = mod(**inp_b)
        assert_zero_drift_disabled(out_a, out_b, label="fuser_post_decision_bar_mutation")

        inp_c = {k: v.clone() for k, v in inp_a.items()}
        inp_c["micro_bars"][:, 2, :] += 5.0
        out_c = mod(**inp_c)
        assert float((out_c - out_a).abs().max().item()) > 1e-4

        perm = torch.tensor([5, 3, 0, 2, 4, 1], dtype=torch.int64)
        inp_p = {k: v.clone() for k, v in inp_a.items()}
        inp_p["micro_bars"] = inp_p["micro_bars"][:, perm, :]
        inp_p["bar_avail_ts_ns"] = inp_p["bar_avail_ts_ns"][:, perm]
        inp_p["bar_horizon_idx"] = inp_p["bar_horizon_idx"][:, perm]
        out_p = mod(**inp_p)
        assert_zero_drift_disabled(out_a, out_p, label="fuser_bar_permutation_invariance")

    def test_disabled_off_switch_rng_isolation_and_single_zero_w_out(self) -> None:
        torch.manual_seed(12345)
        rng_before = torch.get_rng_state().clone()
        cfg_dis = NarrativeMicrostructureFuserConfig(
            d_model=16, surprise_dim=8, scalar_dim=4, micro_dim=5, n_heads=4, enabled=False
        )
        mod_dis = CausalNarrativeMicrostructureFuser(cfg_dis)
        assert torch.equal(rng_before, torch.get_rng_state())

        cfg_en = NarrativeMicrostructureFuserConfig(
            d_model=16, surprise_dim=8, scalar_dim=4, micro_dim=5, n_heads=4, enabled=True
        )
        mod_en = CausalNarrativeMicrostructureFuser(cfg_en)
        assert torch.equal(rng_before, torch.get_rng_state())

        inp = self._make_sample_inputs()
        out_dis = mod_dis(**inp)
        assert out_dis is inp["hidden"]
        assert_zero_drift_disabled(out_dis, inp["hidden"], label="fuser_disabled")
        assert torch.equal(rng_before, torch.get_rng_state())

        out_step0 = mod_en(**inp)
        assert_zero_drift_disabled(out_step0, inp["hidden"], label="fuser_single_zero_init")

        target = torch.ones_like(out_step0)
        loss0 = ((out_step0 - target) ** 2).mean()
        loss0.backward()
        assert mod_en.w_out.weight.grad is not None
        assert float(mod_en.w_out.weight.grad.abs().max().item()) > 1e-6

        with torch.no_grad():
            mod_en.w_out.weight.sub_(0.1 * mod_en.w_out.weight.grad)
        mod_en.zero_grad()
        out_step1 = mod_en(**inp)
        loss1 = ((out_step1 - target) ** 2).mean()
        loss1.backward()
        for name, param in mod_en.named_parameters():
            assert param.grad is not None, f"Missing grad on {name}"
            assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite grad on {name}"
            assert float(param.grad.abs().max().item()) > 0.0, f"Zero grad on {name}"

    def test_pack_and_summarize_post_arrival_bars_and_all_masked_safety(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "TSLA")
        t_pub = _utc_ns(2023, 9, 12, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 10 * NS_PER_MINUTE
        bars = [
            PostArrivalMicroBar(uid, MarketId.US_EQ, t_arr - NS_PER_MINUTE, 1, 0.9, 0.5, 0.3),
            PostArrivalMicroBar(uid, MarketId.US_EQ, t_arr + NS_PER_MINUTE, 1, 0.8, 0.2, 0.4),
            PostArrivalMicroBar(uid, MarketId.US_EQ, t_arr + 5 * NS_PER_MINUTE, 5, 0.6, 0.1, 0.2),
            PostArrivalMicroBar(uid, MarketId.US_EQ, t_dec + NS_PER_MINUTE, 15, -99.0, 99.0, 99.0),
        ]
        summary = summarize_microstructure_confirmation(
            bars,
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
        )
        assert summary.n_bars_used == 2
        assert summary.n_bars_1m == 1
        assert summary.n_bars_5m == 1
        assert summary.n_bars_15m == 0
        assert summary.mean_ofi == pytest.approx(0.7, abs=1e-12)

        _, _, _, b_mask = pack_post_arrival_micro_bars(
            bars,
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
            max_bars=4,
        )
        assert int(b_mask.sum().item()) == 2

        cfg = NarrativeMicrostructureFuserConfig(
            d_model=16, surprise_dim=8, scalar_dim=4, micro_dim=5, n_heads=4
        )
        mod = CausalNarrativeMicrostructureFuser(cfg)
        with torch.no_grad():
            mod.w_out.weight.fill_(0.05)
        inp = self._make_sample_inputs()
        inp["bar_avail_ts_ns"] = (
            inp["decision_ts_ns"].unsqueeze(-1).expand(2, 6) + 5 * NS_PER_MINUTE
        )
        inp["hidden"].requires_grad_(True)
        out_empty, diag_empty = mod(**inp, return_diagnostics=True)
        assert diag_empty.n_active_bars_total == 0
        assert bool(torch.isfinite(out_empty).all().item())
        out_empty.sum().backward()
        assert inp["hidden"].grad is not None
        assert bool(torch.isfinite(inp["hidden"].grad).all().item())

        inp_seal = self._make_sample_inputs()
        inp_seal["decision_ts_ns"].fill_(SEAL_CUTOFF_TS_NS)
        with pytest.raises(SealViolationError):
            mod(**inp_seal)


# ===========================================================================
# Part 3: DynamicEconomicGraphV15 & CausalSupplyChainMessagePasser Tests
# ===========================================================================


class TestDynamicEconomicGraphAndMessagePasser:
    """Verify UTC cross-market propagation, reverse-time 0.000e+00, PIT filings, RMT, ties."""

    def test_taiwan_cn_0200z_to_us_1430z_and_us_2100z_to_cn_0700z_zero_leak(self) -> None:
        uid_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "688981.SH")
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "NVDA")

        t_filing = _utc_ns(2023, 3, 1, 12, 0)
        t_cn_delay = _utc_ns(2023, 6, 15, 2, 0)  # 02:00Z factory delay
        t_cn_dec = _utc_ns(2023, 6, 15, 7, 0)  # 07:00Z CN close / decision
        t_us_open = _utc_ns(2023, 6, 15, 14, 30)  # 14:30Z US open decision
        t_us_close = _utc_ns(2023, 6, 15, 21, 0)  # 21:00Z US close

        graph = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(data_mode=DataMode.MODE_A_PRE2024)
        )
        graph.add_fundamental_edge(
            FundamentalEdgeRecord(
                src_asset_uid=uid_cn,
                dst_asset_uid=uid_us,
                filing_avail_ts_ns=t_filing,
                base_weight=0.80,
                relation_type="supplier_to_customer",
                source_filing="sec_10k",
            )
        )
        graph.add_fundamental_edge(
            FundamentalEdgeRecord(
                src_asset_uid=uid_us,
                dst_asset_uid=uid_cn,
                filing_avail_ts_ns=t_filing,
                base_weight=0.80,
                relation_type="customer_to_supplier",
                source_filing="cninfo",
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                uid_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "CNY_USD", 0.7, t_filing
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CNY_USD", 0.6, t_filing
            )
        )
        graph.add_macro_shock(MacroShockRecord("CNY_USD", shock_zscore=2.0, avail_ts_ns=t_cn_delay))

        nodes_base = [
            GraphNodeState(
                asset_uid=uid_cn,
                market_id=MarketId.CN_A,
                instrument_type=InstrumentType.SINGLE_STOCK_CN,
                avail_ts_ns=t_cn_delay,
                decision_ts_ns=t_cn_dec,
                signal_value=3.0,
            ),
            GraphNodeState(
                asset_uid=uid_us,
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                avail_ts_ns=t_us_close,
                decision_ts_ns=t_us_open,
                signal_value=1.0,
            ),
        ]
        nodes_mutated_us = [
            nodes_base[0],
            GraphNodeState(
                asset_uid=uid_us,
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                avail_ts_ns=t_us_close,
                decision_ts_ns=t_us_open,
                signal_value=1.0e6,
            ),
        ]

        prop_base, snap_base = graph.propagate_signals_fp64(nodes_base)
        prop_mut, _ = graph.propagate_signals_fp64(nodes_mutated_us)

        assert prop_base[uid_us] > 0.5
        assert len(snap_base.neighbors_by_dst[uid_us]) == 1
        assert snap_base.neighbors_by_dst[uid_us][0].src_asset_uid == uid_cn
        assert snap_base.neighbors_by_dst[uid_us][0].is_cross_market is True

        assert len(snap_base.neighbors_by_dst[uid_cn]) == 0
        assert snap_base.n_rejected_reverse_time == 1
        assert prop_base[uid_cn] == 0.0
        assert prop_mut[uid_cn] == 0.0
        assert abs(prop_mut[uid_cn] - prop_base[uid_cn]) == 0.0

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=16, n_heads=4, max_neighbors=8)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(16, dtype=torch.float32) * 0.4)

        g = torch.Generator().manual_seed(99)
        h_src_base = torch.randn((2, 16), generator=g, dtype=torch.float32)
        h_src_mut = h_src_base.clone()
        h_src_mut[1] += 1e6  # Mutate US 21:00Z broadcast close state!
        h_dst_causal = torch.randn((2, 16), generator=g, dtype=torch.float32)
        t_us_preopen = _utc_ns(2023, 6, 15, 14, 25)  # Strictly <= US 14:30Z decision!

        uids = torch.tensor([uid_cn, uid_us], dtype=torch.int64)
        mkts = torch.tensor([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=torch.int64)
        insts = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        avails = torch.tensor([t_cn_delay, t_us_close], dtype=torch.int64)
        dest_avails = torch.tensor([t_cn_delay, t_us_preopen], dtype=torch.int64)
        decs = torch.tensor([t_cn_dec, t_us_open], dtype=torch.int64)

        # P0-B3-1 fail-closed guard: calling without causal dest_node_states MUST reject
        # US 21:00Z > US 14:30Z instead of letting US echo its own 21:00Z future state!
        with pytest.raises(ReverseTimeEdgeError, match="Destination query/residual state clock"):
            mp(
                h_src_base,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                avail_ts_ns=avails,
                decision_ts_ns=decs,
                graph=graph,
            )

        out_base = mp(
            h_src_base,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=avails,
            decision_ts_ns=decs,
            graph=graph,
            dest_node_states=h_dst_causal,
            dest_state_avail_ts_ns=dest_avails,
        )
        out_mut = mp(
            h_src_mut,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=avails,
            decision_ts_ns=decs,
            graph=graph,
            dest_node_states=h_dst_causal,
            dest_state_avail_ts_ns=dest_avails,
        )
        # CN 02:00Z propagates non-zero residual onto US 14:30Z causal pre-open state:
        assert float((out_base[1] - h_dst_causal[1]).abs().max().item()) > 1e-4
        # Mutating US 21:00Z close changes BOTH CN 07:00Z AND US 14:30Z by EXACT 0.000e+00!
        assert_zero_drift_disabled(out_base[0], out_mut[0], label="cn_0700z_vs_us_2100z_mutation")
        assert_zero_drift_disabled(out_base[1], out_mut[1], label="us_1430z_vs_us_2100z_mutation")

        with pytest.raises(ReverseTimeEdgeError):
            graph.assert_causal_edge_allowed(src_node=nodes_base[1], dst_node=nodes_base[0])

        same_clock_cn = GraphNodeState(
            uid_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t_us_open, t_us_open, 1.0
        )
        same_clock_us = GraphNodeState(
            uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_us_open, t_us_open, 1.0
        )
        with pytest.raises(FM8IsolationViolationError):
            graph.assert_causal_edge_allowed(src_node=same_clock_cn, dst_node=same_clock_us)

        t_prev_us = _utc_ns(2023, 6, 14, 21, 0)
        t_cn_open = _utc_ns(2023, 6, 15, 1, 30)
        nodes_us_to_cn = [
            GraphNodeState(
                uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_prev_us, t_prev_us, 2.5
            ),
            GraphNodeState(
                uid_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t_cn_open, t_cn_open, 0.0
            ),
        ]
        prop_prev, _ = graph.propagate_signals_fp64(nodes_us_to_cn)
        assert prop_prev[uid_cn] > 0.3

    def test_future_filing_zero_contribution_and_staleness_decay(self) -> None:
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "SUP1")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CUS1")
        t_dec = _utc_ns(2023, 6, 15, 14, 30)
        t_tomorrow = t_dec + NS_PER_DAY

        g_future = DynamicEconomicGraphV15()
        g_future.add_fundamental_edge(
            FundamentalEdgeRecord(
                src_asset_uid=u1,
                dst_asset_uid=u2,
                filing_avail_ts_ns=t_tomorrow,
                base_weight=5.0,
                half_life_days=90.0,
            )
        )
        nodes = [
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 4.0),
            GraphNodeState(u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0),
        ]
        prop_fut, snap_fut = g_future.propagate_signals_fp64(nodes)
        assert prop_fut[u2] == 0.0
        assert snap_fut.n_active_edges == 0
        assert snap_fut.n_rejected_future_filing == 1

        g_fresh = DynamicEconomicGraphV15()
        g_fresh.add_fundamental_edge(
            FundamentalEdgeRecord(u1, u2, t_dec, base_weight=1.0, half_life_days=90.0)
        )
        g_stale = DynamicEconomicGraphV15()
        g_stale.add_fundamental_edge(
            FundamentalEdgeRecord(
                u1, u2, t_dec - 90 * NS_PER_DAY, base_weight=1.0, half_life_days=90.0
            )
        )
        w_fresh = g_fresh.build_causal_snapshot(nodes).neighbors_by_dst[u2][0].weight
        w_stale = g_stale.build_causal_snapshot(nodes).neighbors_by_dst[u2][0].weight
        assert w_fresh == pytest.approx(1.0, abs=1e-14)
        assert w_stale == pytest.approx(0.5, abs=1e-14)

    def test_tied_weight_canonical_order_and_exact_zero_permutation_equivariance(self) -> None:
        uids = sorted(
            _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"TIE_{k}") for k in range(6)
        )
        dst_uid = uids[0]
        src_uids = uids[1:]
        t_dec = _utc_ns(2023, 7, 1, 14, 30)

        graph_a = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(max_neighbors=3))
        graph_b = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(max_neighbors=3))
        for s_uid in src_uids:
            graph_a.add_fundamental_edge(
                FundamentalEdgeRecord(s_uid, dst_uid, t_dec, base_weight=0.50)
            )
        for s_uid in reversed(src_uids):
            graph_b.add_fundamental_edge(
                FundamentalEdgeRecord(s_uid, dst_uid, t_dec, base_weight=0.50)
            )

        base_nodes = [
            GraphNodeState(
                u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, float(i + 1)
            )
            for i, u in enumerate(uids)
        ]
        snap_a = graph_a.build_causal_snapshot(base_nodes)
        snap_b = graph_b.build_causal_snapshot(list(reversed(base_nodes)))

        chosen_a = [e.src_asset_uid for e in snap_a.neighbors_by_dst[dst_uid]]
        chosen_b = [e.src_asset_uid for e in snap_b.neighbors_by_dst[dst_uid]]
        assert chosen_a == src_uids[:3]
        assert chosen_b == src_uids[:3]

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=16, n_heads=4, max_neighbors=3)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(16, dtype=torch.float32) * 0.35)

        rng_t = torch.Generator().manual_seed(2024)
        x_base = torch.randn((6, 16), generator=rng_t, dtype=torch.float32)
        uid_t = torch.tensor(uids, dtype=torch.int64)
        mkt_t = torch.full((6,), int(MarketId.US_EQ), dtype=torch.int64)
        inst_t = torch.full((6,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
        ts_t = torch.full((6,), t_dec, dtype=torch.int64)

        out_ref = mp(
            x_base,
            asset_uid=uid_t,
            market_id=mkt_t,
            instrument_type=inst_t,
            avail_ts_ns=ts_t,
            decision_ts_ns=ts_t,
            graph=graph_a,
        )
        assert float((out_ref[0] - x_base[0]).abs().max().item()) > 1e-4

        np_rng = np.random.default_rng(123)
        for trial in range(5):
            perm = torch.tensor(np_rng.permutation(6).tolist(), dtype=torch.int64)
            inv_perm = torch.argsort(perm)
            out_perm = mp(
                x_base[perm],
                asset_uid=uid_t[perm],
                market_id=mkt_t[perm],
                instrument_type=inst_t[perm],
                avail_ts_ns=ts_t[perm],
                decision_ts_ns=ts_t[perm],
                graph=graph_b,
            )
            assert_zero_drift_disabled(
                out_perm[inv_perm], out_ref, label=f"tied_weight_perm_trial_{trial}"
            )

    def test_layer2_rmt_denoising_skew_lead_lag_future_invariance_and_fm8(self) -> None:
        rng = np.random.default_rng(42)
        t_len, n_us, n_cn = 80, 10, 4
        noise_rets = rng.standard_normal((t_len, n_us))
        c_noise, diag_noise = rmt_marchenko_pastur_denoise_corr_fp64(noise_rets)
        assert diag_noise.wishart_df == t_len - 1
        assert diag_noise.q_ratio == pytest.approx(n_us / (t_len - 1), abs=1e-14)
        assert diag_noise.lambda_plus == pytest.approx((1.0 + math.sqrt(n_us / (t_len - 1))) ** 2)
        assert diag_noise.n_signal_eigenvalues == 0
        assert float(np.max(np.abs(c_noise - np.eye(n_us)))) == 0.0

        f1 = rng.standard_normal((t_len, 1))
        f2 = rng.standard_normal((t_len, 1))
        sig_rets = np.zeros((t_len, n_us), dtype=np.float64)
        sig_rets[:, :5] = 1.5 * f1 + 0.3 * rng.standard_normal((t_len, 5))
        sig_rets[:, 5:] = 1.5 * f2 + 0.3 * rng.standard_normal((t_len, 5))
        c_sig, diag_sig = rmt_marchenko_pastur_denoise_corr_fp64(sig_rets)
        assert diag_sig.n_signal_eigenvalues == 2
        assert float(c_sig[0, 1]) > 0.7
        assert abs(float(c_sig[0, 6])) < 0.25

        # Market-mode stripping check on a common-factor + 2-sector matrix
        mkt_f = rng.standard_normal((t_len, 1))
        mkt_rets = 1.8 * mkt_f + sig_rets
        c_with_mkt, _ = rmt_marchenko_pastur_denoise_corr_fp64(mkt_rets, strip_market_mode=False)
        c_stripped, _ = rmt_marchenko_pastur_denoise_corr_fp64(mkt_rets, strip_market_mode=True)
        # Cross-sector correlation drops sharply once common market mode is stripped
        assert float(c_stripped[0, 6]) < float(c_with_mkt[0, 6]) - 0.3

        us_uids = [
            _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"US_{k}") for k in range(n_us)
        ]
        cn_uids = [
            _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, f"CN_{k}") for k in range(n_cn)
        ]
        all_uids = np.array(us_uids + cn_uids, dtype=np.int64)
        all_mkts = np.array(
            [int(MarketId.US_EQ)] * n_us + [int(MarketId.CN_A)] * n_cn, dtype=np.int64
        )
        all_insts = np.array(
            [int(InstrumentType.SINGLE_STOCK_US)] * n_us
            + [int(InstrumentType.SINGLE_STOCK_CN)] * n_cn,
            dtype=np.int64,
        )
        t0 = _utc_ns(2023, 1, 10, 21, 0)
        bar_ts = np.array([t0 + d * NS_PER_DAY for d in range(t_len)], dtype=np.int64)
        t_cut = int(bar_ts[69])

        cn_rets = rng.standard_normal((t_len, n_cn))
        rets_a = np.concatenate([sig_rets, cn_rets], axis=1)
        rets_b = rets_a.copy()
        rets_b[70:, :] = 1e5
        rets_b[:70, n_us:] += 1e4

        g_a = DynamicEconomicGraphV15()
        g_a.set_statistical_panel(
            StatisticalBarPanel(bar_ts, rets_a, all_uids, all_mkts, all_insts)
        )
        g_b = DynamicEconomicGraphV15()
        g_b.set_statistical_panel(
            StatisticalBarPanel(bar_ts, rets_b, all_uids, all_mkts, all_insts)
        )

        us_nodes = [
            GraphNodeState(u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_cut, t_cut, 1.0)
            for u in us_uids
        ]
        snap_a = g_a.build_causal_snapshot(us_nodes)
        snap_b = g_b.build_causal_snapshot(us_nodes)
        assert snap_a.n_active_edges > 0
        assert_zero_drift_disabled(
            snap_a.nbr_weights, snap_b.nbr_weights, label="layer2_rmt_future_and_fm8_invariance"
        )

        # Asymmetric skew-symmetric lead-lag (col 0 leads col 1 by 1 bar!)
        t_ll = 150
        leader = rng.standard_normal(t_ll + 1)
        panel_ll = rng.standard_normal((t_ll + 1, 4)) * 0.25
        panel_ll[:, 0] = leader
        panel_ll[1:, 1] = 0.85 * leader[:-1] + 0.15 * rng.standard_normal(t_ll)
        ll_rect = rmt_rectangular_lead_lag_fp64(panel_ll[:-1], panel_ll[1:])
        assert float(ll_rect[0, 1]) > 0.6
        asym = skew_symmetric_lead_lag_fp64(panel_ll[:-1], panel_ll[1:])
        assert float(np.max(np.abs(asym + asym.T))) <= 1e-14
        assert float(asym[0, 1]) > 0.25 and float(asym[1, 0]) < -0.25

    def test_layer3_macro_factors_bipartite_and_mode_a_seal(self) -> None:
        assert len(CANONICAL_MACRO_FACTORS) == 5
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "XOM")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CVX")
        t_exp = _utc_ns(2023, 5, 1, 14, 30)
        t_dec = _utc_ns(2023, 5, 10, 14, 30)

        g_no_shock = DynamicEconomicGraphV15()
        g_with_shock = DynamicEconomicGraphV15()
        for g in (g_no_shock, g_with_shock):
            for f in ("RATES_10Y_2Y", "DXY", "HY_OAS", "CNY_USD", "COMMODITIES"):
                g.add_macro_exposure(
                    MacroFactorExposureRecord(
                        u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f, 0.5, t_exp
                    )
                )
                g.add_macro_exposure(
                    MacroFactorExposureRecord(
                        u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f, 0.5, t_exp
                    )
                )
        g_with_shock.add_macro_shock(
            MacroShockRecord("COMMODITIES", shock_zscore=3.0, avail_ts_ns=t_dec - NS_PER_HOUR)
        )
        g_no_shock.add_macro_shock(
            MacroShockRecord("COMMODITIES", shock_zscore=99.0, avail_ts_ns=t_dec + NS_PER_HOUR)
        )

        nodes = [
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 1.0),
            GraphNodeState(u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 1.0),
        ]
        w_no = g_no_shock.build_causal_snapshot(nodes).neighbors_by_dst[u2][0].weight
        w_yes = g_with_shock.build_causal_snapshot(nodes).neighbors_by_dst[u2][0].weight
        assert w_yes > w_no * 1.4

        with pytest.raises(SealViolationError):
            g_no_shock.add_fundamental_edge(
                FundamentalEdgeRecord(u1, u2, SEAL_CUTOFF_TS_NS, base_weight=1.0)
            )
        with pytest.raises(SealViolationError):
            g_no_shock.add_macro_shock(MacroShockRecord("DXY", 1.0, SEAL_CUTOFF_TS_NS))
        with pytest.raises(SealViolationError):
            g_no_shock.add_macro_exposure(
                MacroFactorExposureRecord(
                    u1,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    "DXY",
                    0.5,
                    SEAL_CUTOFF_TS_NS,
                )
            )
        post_node = GraphNodeState(
            u1,
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            SEAL_CUTOFF_TS_NS,
            SEAL_CUTOFF_TS_NS,
        )
        with pytest.raises(SealViolationError):
            g_no_shock.build_causal_snapshot([post_node])

        g_mode_b = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(data_mode=DataMode.MODE_B_LIVE_T0)
        )
        g_mode_b.add_fundamental_edge(
            FundamentalEdgeRecord(u1, u2, SEAL_CUTOFF_TS_NS, base_weight=1.0)
        )
        snap_b = g_mode_b.build_causal_snapshot(
            [
                post_node,
                GraphNodeState(
                    u2,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    SEAL_CUTOFF_TS_NS,
                    SEAL_CUTOFF_TS_NS,
                ),
            ]
        )
        assert snap_b.n_active_edges == 1

    def test_message_passer_disabled_rng_isolation_and_single_zero(self) -> None:
        torch.manual_seed(54321)
        rng0 = torch.get_rng_state().clone()
        mp_dis = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=16, n_heads=4, enabled=False)
        )
        assert torch.equal(rng0, torch.get_rng_state())

        mp_en = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=16, n_heads=4, enabled=True)
        )
        assert torch.equal(rng0, torch.get_rng_state())

        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A1")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A2")
        t_dec = _utc_ns(2023, 6, 1, 14, 30)
        graph = DynamicEconomicGraphV15()
        # Two distinct incoming neighbors into u2 so multi-neighbor softmax attention is live!
        graph.add_fundamental_edge(FundamentalEdgeRecord(u0, u2, t_dec, base_weight=0.9))
        graph.add_fundamental_edge(FundamentalEdgeRecord(u1, u2, t_dec, base_weight=0.6))

        g = torch.Generator().manual_seed(11)
        x = torch.randn((3, 16), generator=g, dtype=torch.float32)
        uids = torch.tensor([u0, u1, u2], dtype=torch.int64)
        mkts = torch.full((3,), int(MarketId.US_EQ), dtype=torch.int64)
        insts = torch.full((3,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
        ts = torch.full((3,), t_dec, dtype=torch.int64)

        out_dis = mp_dis(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=graph,
        )
        assert out_dis is x
        assert_zero_drift_disabled(out_dis, x, label="mp_disabled")

        out0 = mp_en(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=graph,
        )
        assert_zero_drift_disabled(out0, x, label="mp_single_zero_init")
        loss0 = ((out0 - 1.0) ** 2).mean()
        loss0.backward()
        assert mp_en.w_out.weight.grad is not None
        assert float(mp_en.w_out.weight.grad.abs().max().item()) > 1e-6

        with torch.no_grad():
            mp_en.w_out.weight.sub_(0.1 * mp_en.w_out.weight.grad)
        mp_en.zero_grad()
        out1 = mp_en(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=graph,
        )
        loss1 = ((out1 - 1.0) ** 2).mean()
        loss1.backward()
        for name, p in mp_en.named_parameters():
            assert p.grad is not None, f"Missing grad on {name}"
            assert bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad on {name}"
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {name}"


# ===========================================================================
# PILLAR 1: Numerical Gradient Verification (torch.autograd.gradcheck in FP64)
# ===========================================================================


class TestPillar1GradcheckFP64:
    """Verify exact analytic vs finite-diff gradients (rtol<=1e-4, atol<=1e-6) in FP64."""

    def test_pillar1_gradcheck_smooth_orthogonal_cold_start_and_fuser(self) -> None:
        # 1A. Cold-start p == 0 AND non-zero p smooth orthogonalization FP64 gradcheck!
        g_s = torch.Generator().manual_seed(17)
        e_in = torch.randn((2, 6), generator=g_s, dtype=torch.float64, requires_grad=True)
        p_cold = torch.zeros((2, 6), dtype=torch.float64, requires_grad=True)
        p_warm = torch.randn((2, 6), generator=g_s, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda e, p: smooth_orthogonal_surprise_torch(e, p, eps=1e-6),
            (e_in, p_cold),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda e, p: smooth_orthogonal_surprise_torch(e, p, eps=1e-8),
            (e_in, p_warm),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )

        # 1B. Full CausalNarrativeMicrostructureFuser FP64 gradcheck (inputs + all params)
        cfg = NarrativeMicrostructureFuserConfig(
            d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2, init_seed=42
        )
        mod = CausalNarrativeMicrostructureFuser(cfg).double()
        with torch.no_grad():
            g_w = torch.Generator().manual_seed(101)
            mod.w_out.weight.copy_(torch.randn_like(mod.w_out.weight, generator=g_w) * 0.2)

        t_pub = _utc_ns(2023, 5, 10, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        g_in = torch.Generator().manual_seed(202)
        hidden = torch.randn((2, 8), generator=g_in, dtype=torch.float64, requires_grad=True)
        s_emb = torch.randn((2, 4), generator=g_in, dtype=torch.float64, requires_grad=True)
        s_sca = torch.randn((2, 4), generator=g_in, dtype=torch.float64, requires_grad=True)
        micro = torch.randn((2, 4, 5), generator=g_in, dtype=torch.float64, requires_grad=True)

        bar_ts = torch.tensor(
            [
                [
                    t_arr - NS_PER_MINUTE,
                    t_arr,
                    t_arr + 2 * NS_PER_MINUTE,
                    t_dec + NS_PER_MINUTE,
                ],
                [
                    t_arr - NS_PER_MINUTE,
                    t_dec + NS_PER_MINUTE,
                    t_dec + 2 * NS_PER_MINUTE,
                    t_dec + 3 * NS_PER_MINUTE,
                ],
            ],
            dtype=torch.int64,
        )
        h_idx = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]], dtype=torch.int64)
        pub_t = torch.full((2,), t_pub, dtype=torch.int64)
        arr_t = torch.full((2,), t_arr, dtype=torch.int64)
        dec_t = torch.full((2,), t_dec, dtype=torch.int64)

        def _fn(
            h: torch.Tensor, se: torch.Tensor, ss: torch.Tensor, mb: torch.Tensor
        ) -> torch.Tensor:
            return mod(
                h,
                se,
                ss,
                mb,
                bar_ts,
                pub_ts_ns=pub_t,
                arrival_ts_ns=arr_t,
                decision_ts_ns=dec_t,
                bar_horizon_idx=h_idx,
            )

        assert torch.autograd.gradcheck(
            _fn,
            (hidden, s_emb, s_sca, micro),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
            check_undefined_grad=False,
        )

        loss = _fn(hidden.detach(), s_emb.detach(), s_sca.detach(), micro.detach()).pow(2).sum()
        mod.zero_grad()
        loss.backward()
        eps_fd = 1e-6
        for name, param in mod.named_parameters():
            assert param.grad is not None
            flat_p = param.data.view(-1)
            flat_g = param.grad.detach().clone().view(-1)
            for idx in range(min(4, flat_p.numel())):
                orig = float(flat_p[idx].item())
                with torch.no_grad():
                    flat_p[idx] = orig + eps_fd
                    lp = float(
                        _fn(hidden.detach(), s_emb.detach(), s_sca.detach(), micro.detach())
                        .pow(2)
                        .sum()
                        .item()
                    )
                    flat_p[idx] = orig - eps_fd
                    lm = float(
                        _fn(hidden.detach(), s_emb.detach(), s_sca.detach(), micro.detach())
                        .pow(2)
                        .sum()
                        .item()
                    )
                    flat_p[idx] = orig
                num_g = (lp - lm) / (2.0 * eps_fd)
                ana_v = float(flat_g[idx].item())
                assert abs(ana_v - num_g) <= 1e-6 + 1e-4 * abs(num_g), (
                    f"Param {name}[{idx}] grad mismatch: analytic={ana_v}, fd={num_g}"
                )

    def test_pillar1_gradcheck_supply_chain_message_passer_signed_edges(self) -> None:
        cfg = SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=88)
        mod = CausalSupplyChainMessagePasser(cfg).double()
        with torch.no_grad():
            g_w = torch.Generator().manual_seed(303)
            mod.w_out.weight.copy_(torch.randn_like(mod.w_out.weight, generator=g_w) * 0.25)

        u0 = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "600519.SH")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "AAPL")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "MSFT")
        t_cn = _utc_ns(2023, 6, 15, 2, 0)
        t_us = _utc_ns(2023, 6, 15, 14, 30)

        graph = DynamicEconomicGraphV15()
        # Positive supplier edge AND negative competitor edge!
        graph.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t_cn, base_weight=0.8, sign=1.0))
        graph.add_fundamental_edge(
            FundamentalEdgeRecord(
                u1, u2, t_cn, base_weight=0.6, sign=-1.0, relation_type="competitor"
            )
        )
        graph.add_fundamental_edge(FundamentalEdgeRecord(u0, u2, t_cn, base_weight=0.5, sign=1.0))
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "DXY", 0.5, t_cn
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", -0.7, t_cn
            )
        )

        g_in = torch.Generator().manual_seed(404)
        x = torch.randn((3, 8), generator=g_in, dtype=torch.float64, requires_grad=True)
        uids = torch.tensor([u0, u1, u2], dtype=torch.int64)
        mkts = torch.tensor(
            [int(MarketId.CN_A), int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=torch.int64
        )
        insts = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
            ],
            dtype=torch.int64,
        )
        avails = torch.tensor([t_cn, t_us, t_us], dtype=torch.int64)
        decs = torch.tensor([t_cn, t_us, t_us], dtype=torch.int64)

        def _fn(node_x: torch.Tensor) -> torch.Tensor:
            return mod(
                node_x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                avail_ts_ns=avails,
                decision_ts_ns=decs,
                graph=graph,
            )

        assert torch.autograd.gradcheck(
            _fn, (x,), eps=1e-6, atol=1e-6, rtol=1e-4, check_undefined_grad=False
        )

        loss = _fn(x.detach()).pow(2).sum()
        mod.zero_grad()
        loss.backward()
        eps_fd = 1e-6
        for name, param in mod.named_parameters():
            assert param.grad is not None
            flat_p = param.data.view(-1)
            flat_g = param.grad.detach().clone().view(-1)
            for idx in range(min(4, flat_p.numel())):
                orig = float(flat_p[idx].item())
                with torch.no_grad():
                    flat_p[idx] = orig + eps_fd
                    lp = float(_fn(x.detach()).pow(2).sum().item())
                    flat_p[idx] = orig - eps_fd
                    lm = float(_fn(x.detach()).pow(2).sum().item())
                    flat_p[idx] = orig
                num_g = (lp - lm) / (2.0 * eps_fd)
                ana_v = float(flat_g[idx].item())
                assert abs(ana_v - num_g) <= 1e-6 + 1e-4 * abs(num_g), (
                    f"Param {name}[{idx}] grad mismatch: analytic={ana_v}, fd={num_g}"
                )


# ===========================================================================
# PILLAR 2: Differential Testing vs Independent Naive Exact FP64 References
# ===========================================================================


class TestPillar2DifferentialFP64Reference:
    """Compare all FP32/FP64 engines against independent textbook naive FP64 references."""

    def test_pillar2_differential_surprise_decomposer_vs_naive_fp64(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "META")
        t_pub = _utc_ns(2023, 6, 20, 14, 0)
        t_arr = t_pub + 30 * 1_000_000_000
        t_dec = t_pub + 5 * NS_PER_MINUTE

        hist = [
            NarrativeEventRecord(
                event_id=f"h_{i}",
                asset_uid=uid,
                market_id=MarketId.US_EQ,
                event_type="news",
                pub_ts_ns=t_pub - (i + 1) * 2 * NS_PER_DAY,
                arrival_ts_ns=t_pub - (i + 1) * 2 * NS_PER_DAY + NS_PER_MINUTE,
                event_embedding=np.array([0.4 + 0.1 * i, -0.2, 0.7 - 0.1 * i], dtype=np.float64),
                actual_signal=0.3 + 0.25 * i,
                speaker_or_issuer_key="META",
            )
            for i in range(4)
        ]
        target = NarrativeEventRecord(
            event_id="tgt",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="earnings",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            event_embedding=np.array([0.9, 0.5, -0.4], dtype=np.float64),
            actual_signal=1.6,
            speaker_or_issuer_key="META",
        )
        obs = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.07,
            sector_runup_5d_1d=0.02,
            implied_vol=0.36,
            realized_vol_20d=0.30,
            vol_skew=0.12,
            macro_consensus=0.35,
            momentum_20d=0.05,
        )

        cfg = SurpriseDecomposerConfig()
        res = SurpriseResidualDecomposer(cfg).decompose_event(
            target, decision_ts_ns=t_dec, history_events=hist, pre_event_market_obs=[obs]
        )

        hl_ns = cfg.half_life_days * NS_PER_DAY
        raw_w = [math.exp(-math.log(2.0) * (t_pub - h.arrival_ts_ns) / hl_ns) for h in hist]
        w_sum = sum(raw_w)
        norm_w = [w / w_sum for w in raw_w]
        prior_strength = w_sum / (w_sum + cfg.prior_shrinkage)
        mu_e = sum(w * h.event_embedding for w, h in zip(norm_w, hist, strict=True))
        mu_a = sum(w * h.actual_signal for w, h in zip(norm_w, hist, strict=True))
        mean_a = sum(h.actual_signal for h in hist) / len(hist)
        sd_a = math.sqrt(sum((h.actual_signal - mean_a) ** 2 for h in hist) / (len(hist) - 1))

        e_vec = target.event_embedding
        proj_ref = (float(np.dot(e_vec, mu_e)) / float(np.dot(mu_e, mu_e))) * mu_e
        resid_ref = e_vec - proj_ref

        assert obs.implied_vol is not None
        vol_ann = max(obs.implied_vol, obs.realized_vol_20d, cfg.vol_floor_annual)
        sigma_5d = max(math.sqrt(5.0 / 252.0) * vol_ann, cfg.vol_5d_floor)
        sigma_20d = max(math.sqrt(20.0 / 252.0) * vol_ann, 2.0 * cfg.vol_5d_floor)
        runup_z = obs.price_runup_5d_1d / sigma_5d
        sec_z = obs.sector_runup_5d_1d / sigma_5d
        mom20_z = obs.momentum_20d / sigma_20d
        exp_sig_ref = (
            obs.macro_consensus
            + cfg.hist_tone_weight * prior_strength * (mu_a - obs.macro_consensus)
            + cfg.runup_prior_weight * math.asinh(runup_z)
            + cfg.sector_runup_weight * math.asinh(sec_z)
            + cfg.momentum_20d_weight * math.asinh(mom20_z)
            + cfg.skew_prior_weight * math.tanh(obs.vol_skew)
        )
        std_surp_ref = (target.actual_signal - exp_sig_ref) / max(sd_a, cfg.surprise_scale_floor)

        assert np.max(np.abs(res.expected_prior.expected_embedding - mu_e)) <= 1e-13
        assert np.max(np.abs(res.narrative_surprise_embedding - resid_ref)) <= 1e-13
        assert abs(res.expected_prior.expected_signal - exp_sig_ref) <= 1e-13
        assert abs(res.standardized_surprise - std_surp_ref) <= 1e-13

    @staticmethod
    def _ref_rmsnorm_1d(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        w64 = np.asarray(w, dtype=np.float64)
        rms = math.sqrt(float(np.mean(x64 * x64)) + eps)
        return (x64 / rms) * w64

    @staticmethod
    def _ref_sigmoid(x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-x64))

    def _independent_fuser_reference_fp64(
        self,
        sd: dict[str, torch.Tensor],
        *,
        hidden: np.ndarray,
        surprise_emb: np.ndarray,
        surprise_scalars: np.ndarray,
        micro_bars: np.ndarray,
        bar_avail_ts_ns: np.ndarray,
        arrival_ts_ns: np.ndarray,
        decision_ts_ns: np.ndarray,
        bar_horizon_idx: np.ndarray,
        n_heads: int,
        softcap: float,
    ) -> np.ndarray:
        """100% independent explicit loop-based NumPy FP64 reference (ZERO module self-calls)."""
        h_nw = sd["h_norm_weight"].detach().cpu().numpy().astype(np.float64)
        n_nw = sd["narr_norm_weight"].detach().cpu().numpy().astype(np.float64)
        f_nw = sd["fuse_norm_weight"].detach().cpu().numpy().astype(np.float64)
        np_w = sd["narr_proj.weight"].detach().cpu().numpy().astype(np.float64)
        np_b = sd["narr_proj.bias"].detach().cpu().numpy().astype(np.float64)
        mp_w = sd["micro_proj.weight"].detach().cpu().numpy().astype(np.float64)
        mp_b = sd["micro_proj.bias"].detach().cpu().numpy().astype(np.float64)
        he_w = sd["horizon_embed.weight"].detach().cpu().numpy().astype(np.float64)
        wq = sd["w_q.weight"].detach().cpu().numpy().astype(np.float64)
        wk = sd["w_k.weight"].detach().cpu().numpy().astype(np.float64)
        wv = sd["w_v.weight"].detach().cpu().numpy().astype(np.float64)
        mg_w = sd["micro_gate.weight"].detach().cpu().numpy().astype(np.float64)
        mg_b = sd["micro_gate.bias"].detach().cpu().numpy().astype(np.float64)
        og_w = sd["out_gate.weight"].detach().cpu().numpy().astype(np.float64)
        og_b = sd["out_gate.bias"].detach().cpu().numpy().astype(np.float64)
        wo = sd["w_out.weight"].detach().cpu().numpy().astype(np.float64)

        n_rows, d_model = hidden.shape
        head_dim = d_model // n_heads
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
        out = np.zeros((n_rows, d_model), dtype=np.float64)

        for i in range(n_rows):
            h_i = np.asarray(hidden[i], dtype=np.float64)
            h_norm = self._ref_rmsnorm_1d(h_i, h_nw)
            narr_in = np.concatenate(
                [
                    h_norm,
                    np.asarray(surprise_emb[i], dtype=np.float64),
                    np.asarray(surprise_scalars[i], dtype=np.float64),
                ]
            )
            q_narr = self._ref_rmsnorm_1d(np_w @ narr_in + np_b, n_nw)

            t_arr = int(arrival_ts_ns[i])
            t_dec = int(decision_ts_ns[i])
            valid_slots: list[tuple[int, int, int]] = []
            for m in range(micro_bars.shape[1]):
                t_b = int(bar_avail_ts_ns[i, m])
                if t_arr <= t_b <= t_dec:
                    valid_slots.append((t_b, int(bar_horizon_idx[i, m]), m))
            valid_slots.sort()

            ctx = np.zeros(d_model, dtype=np.float64)
            if valid_slots:
                m_toks = []
                for t_b, h_idx, m in valid_slots:
                    dt_min = float(t_b - t_arr) / float(NS_PER_MINUTE)
                    dt_feat = math.log1p(min(max(dt_min, 0.0), 1440.0))
                    m_in = np.concatenate(
                        [np.asarray(micro_bars[i, m], dtype=np.float64), np.array([dt_feat])]
                    )
                    m_toks.append(mp_w @ m_in + mp_b + he_w[h_idx])

                q_full = wq @ q_narr
                k_list = [wk @ tok for tok in m_toks]
                v_list = [wv @ tok for tok in m_toks]

                for head in range(n_heads):
                    sl = slice(head * head_dim, (head + 1) * head_dim)
                    qh = q_full[sl]
                    logits = np.array(
                        [
                            softcap * math.tanh((float(np.dot(qh, km[sl])) * inv_sqrt_d) / softcap)
                            for km in k_list
                        ],
                        dtype=np.float64,
                    )
                    shifted = logits - float(np.max(logits))
                    exps = np.exp(shifted)
                    attn = exps / float(np.sum(exps))
                    acc = np.zeros(head_dim, dtype=np.float64)
                    for aw, vm in zip(attn.tolist(), v_list, strict=True):
                        acc += aw * vm[sl]
                    ctx[sl] = acc

            has_micro = 1.0 if valid_slots else 0.0
            g_micro = self._ref_sigmoid(mg_w @ np.concatenate([q_narr, ctx]) + mg_b) * has_micro
            fused = self._ref_rmsnorm_1d(q_narr + g_micro * ctx, f_nw)
            g_out = self._ref_sigmoid(og_w @ np.concatenate([h_norm, fused]) + og_b)
            out[i] = h_i + wo @ (g_out * fused)
        return out

    def _independent_message_passer_reference_fp64(
        self,
        sd: dict[str, torch.Tensor],
        *,
        src_states: np.ndarray,
        dst_states: np.ndarray,
        snap: CausalGraphSnapshot,
        canon_orig_idx: list[int],
        n_heads: int,
        softcap: float,
    ) -> np.ndarray:
        """100% independent explicit loop-based NumPy FP64 graph attention reference."""
        pn_w = sd["pre_norm_weight"].detach().cpu().numpy().astype(np.float64)
        mn_w = sd["msg_norm_weight"].detach().cpu().numpy().astype(np.float64)
        wq = sd["w_q.weight"].detach().cpu().numpy().astype(np.float64)
        wk = sd["w_k.weight"].detach().cpu().numpy().astype(np.float64)
        wv = sd["w_v.weight"].detach().cpu().numpy().astype(np.float64)
        eb_w = sd["w_edge_bias.weight"].detach().cpu().numpy().astype(np.float64)
        eb_b = sd["w_edge_bias.bias"].detach().cpu().numpy().astype(np.float64)
        ev_w = sd["w_edge_val.weight"].detach().cpu().numpy().astype(np.float64)
        gp_w = sd["gate_proj.weight"].detach().cpu().numpy().astype(np.float64)
        gp_b = sd["gate_proj.bias"].detach().cpu().numpy().astype(np.float64)
        wo = sd["w_out.weight"].detach().cpu().numpy().astype(np.float64)

        n_total, d_model = dst_states.shape
        n_valid = len(canon_orig_idx)
        head_dim = d_model // n_heads
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

        h_dst_c = [self._ref_rmsnorm_1d(dst_states[orig_i], pn_w) for orig_i in canon_orig_idx]
        h_src_c = [self._ref_rmsnorm_1d(src_states[orig_i], pn_w) for orig_i in canon_orig_idx]
        q_c = [wq @ hd for hd in h_dst_c]
        k_c = [wk @ hs for hs in h_src_c]
        v_c = [wv @ hs for hs in h_src_c]

        out = np.zeros((n_total, d_model), dtype=np.float64)
        for c in range(n_valid):
            orig_i = canon_orig_idx[c]
            active_slots = [k for k in range(snap.nbr_valid.shape[1]) if bool(snap.nbr_valid[c, k])]
            if not active_slots:
                out[orig_i] = np.asarray(dst_states[orig_i], dtype=np.float64)
                continue

            msg = np.zeros(d_model, dtype=np.float64)
            for head in range(n_heads):
                sl = slice(head * head_dim, (head + 1) * head_dim)
                qh = q_c[c][sl]
                logits = []
                vals = []
                for slot in active_slots:
                    u = int(snap.nbr_indices[c, slot])
                    ef = np.asarray(snap.nbr_edge_features[c, slot], dtype=np.float64)
                    w_val = float(snap.nbr_weights[c, slot])
                    kh = k_c[u][sl]
                    vh = v_c[u][sl] + (ev_w @ ef)[sl]
                    eb_h = float((eb_w @ ef + eb_b)[head])
                    raw_l = float(np.dot(qh, kh)) * inv_sqrt_d + eb_h + math.log1p(max(w_val, 0.0))
                    logits.append(softcap * math.tanh(raw_l / softcap))
                    vals.append(vh)
                l_arr = np.asarray(logits, dtype=np.float64)
                exps = np.exp(l_arr - float(np.max(l_arr)))
                attn = exps / float(np.sum(exps))
                acc = np.zeros(head_dim, dtype=np.float64)
                for aw, vh in zip(attn.tolist(), vals, strict=True):
                    acc += aw * vh
                msg[sl] = acc

            msg_normed = self._ref_rmsnorm_1d(msg, mn_w)
            tot_w = sum(float(snap.nbr_weights[c, slot]) for slot in active_slots)
            gate = self._ref_sigmoid(
                gp_w @ np.concatenate([h_dst_c[c], msg_normed]) + gp_b
            ) * math.tanh(tot_w)
            out[orig_i] = np.asarray(dst_states[orig_i], dtype=np.float64) + wo @ (
                gate * msg_normed
            )
        return out

    def test_pillar2_differential_fuser_fp32_vs_naive_fp64(self) -> None:
        cfg = NarrativeMicrostructureFuserConfig(
            d_model=12, surprise_dim=6, scalar_dim=4, micro_dim=5, n_heads=3, init_seed=19
        )
        mod_f32 = CausalNarrativeMicrostructureFuser(cfg)
        with torch.no_grad():
            g_w = torch.Generator().manual_seed(55)
            mod_f32.w_out.weight.copy_(torch.randn_like(mod_f32.w_out.weight, generator=g_w) * 0.2)

        t_pub = _utc_ns(2023, 8, 1, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 6 * NS_PER_MINUTE
        g = torch.Generator().manual_seed(66)
        h = torch.randn((3, 12), generator=g, dtype=torch.float32)
        se = torch.randn((3, 6), generator=g, dtype=torch.float32)
        ss = torch.randn((3, 4), generator=g, dtype=torch.float32)
        mb = torch.randn((3, 5, 5), generator=g, dtype=torch.float32)
        # Unsorted bar timestamps (including pre-arrival & post-decision bars!)
        b_ts = torch.tensor(
            [
                [
                    t_dec + NS_PER_MINUTE,
                    t_arr + 5 * NS_PER_MINUTE,
                    t_arr - NS_PER_MINUTE,
                    t_arr + NS_PER_MINUTE,
                    t_arr,
                ]
            ],
            dtype=torch.int64,
        ).expand(3, 5)
        h_idx = torch.tensor([[2, 1, 0, 0, 0]], dtype=torch.int64).expand(3, 5)
        pub_t = torch.full((3,), t_pub, dtype=torch.int64)
        arr_t = torch.full((3,), t_arr, dtype=torch.int64)
        dec_t = torch.full((3,), t_dec, dtype=torch.int64)

        out_f32 = mod_f32(
            h,
            se,
            ss,
            mb,
            b_ts,
            pub_ts_ns=pub_t,
            arrival_ts_ns=arr_t,
            decision_ts_ns=dec_t,
            bar_horizon_idx=h_idx,
        )
        ref_fp64 = self._independent_fuser_reference_fp64(
            mod_f32.state_dict(),
            hidden=h.numpy(),
            surprise_emb=se.numpy(),
            surprise_scalars=ss.numpy(),
            micro_bars=mb.numpy(),
            bar_avail_ts_ns=b_ts.numpy(),
            arrival_ts_ns=arr_t.numpy(),
            decision_ts_ns=dec_t.numpy(),
            bar_horizon_idx=h_idx.numpy(),
            n_heads=cfg.n_heads,
            softcap=cfg.softcap,
        )
        assert_fp64_parity(out_f32, ref_fp64, tol=1e-5, label="fuser_fp32_vs_indep_loop_fp64")

        # Also prove FP64 module matches the independent loop reference to <= 1e-12!
        mod_f64 = CausalNarrativeMicrostructureFuser(cfg).double()
        mod_f64.load_state_dict({k: v.double() for k, v in mod_f32.state_dict().items()})
        out_f64 = mod_f64(
            h.double(),
            se.double(),
            ss.double(),
            mb.double(),
            b_ts,
            pub_ts_ns=pub_t,
            arrival_ts_ns=arr_t,
            decision_ts_ns=dec_t,
            bar_horizon_idx=h_idx,
        )
        assert_fp64_parity(out_f64, ref_fp64, tol=1e-12, label="fuser_fp64_vs_indep_loop_fp64")

    def test_pillar2_differential_graph_and_message_passer_vs_naive_fp64(self) -> None:
        u0 = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "601318.SH")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "JPM")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "GS")
        t_fil = _utc_ns(2023, 4, 1, 10, 0)
        t_cn = _utc_ns(2023, 6, 15, 2, 0)
        t_us = _utc_ns(2023, 6, 15, 14, 30)

        graph = DynamicEconomicGraphV15()
        graph.add_fundamental_edge(
            FundamentalEdgeRecord(u0, u1, t_fil, base_weight=0.9, half_life_days=180.0)
        )
        graph.add_fundamental_edge(
            FundamentalEdgeRecord(u1, u2, t_fil, base_weight=0.7, half_life_days=180.0)
        )
        # Sub-unit 2-factor betas ([0.3, 0.4] -> unit [0.6, 0.8]; [0.4, 0.3] -> unit [0.8, 0.6])
        # proving full unit-L2 Layer 3 normalization with non-trivial shared HY_OAS overlap 0.48!
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "HY_OAS", 0.3, t_fil
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "CNY_USD", 0.4, t_fil
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "HY_OAS", 0.4, t_fil
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 0.3, t_fil
            )
        )
        graph.add_macro_shock(
            MacroShockRecord("HY_OAS", shock_zscore=1.5, avail_ts_ns=t_cn, half_life_hours=48.0)
        )

        nodes = [
            GraphNodeState(u0, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t_cn, t_cn, 2.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_us, t_us, -1.0),
            GraphNodeState(u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_us, t_us, 0.5),
        ]
        prop, snap = graph.propagate_signals_fp64(nodes)

        dt_days = (t_us - t_fil) / NS_PER_DAY
        w1_ref = graph.config.layer1_weight * 0.9 * (2.0 ** (-dt_days / 180.0))
        dt_hrs = (t_us - t_cn) / NS_PER_HOUR
        amp_ref = 1.0 + 1.5 * (2.0 ** (-dt_hrs / 48.0))
        w3_ref = graph.config.layer3_weight * (0.6 * 0.8 * amp_ref)
        w_tot_ref = abs(w1_ref) + abs(w3_ref)
        prop_u1_ref = ((w1_ref + w3_ref) / (1.0 + w_tot_ref)) * 2.0

        assert abs(snap.neighbors_by_dst[u1][0].weight - w_tot_ref) <= 1e-13
        assert abs(prop[u1] - prop_u1_ref) <= 1e-13

        mp_cfg = SupplyChainMessagePasserConfig(
            d_model=12, n_heads=3, max_neighbors=4, init_seed=71
        )
        mp_f32 = CausalSupplyChainMessagePasser(mp_cfg)
        with torch.no_grad():
            g_w = torch.Generator().manual_seed(72)
            mp_f32.w_out.weight.copy_(torch.randn_like(mp_f32.w_out.weight, generator=g_w) * 0.25)

        g_x = torch.Generator().manual_seed(73)
        x_src = torch.randn((3, 12), generator=g_x, dtype=torch.float32)
        x_dst = torch.randn((3, 12), generator=g_x, dtype=torch.float32)
        uids_t = torch.tensor([u0, u1, u2], dtype=torch.int64)
        mkts_t = torch.tensor(
            [int(MarketId.CN_A), int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=torch.int64
        )
        insts_t = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
            ],
            dtype=torch.int64,
        )
        avails_t = torch.tensor([t_cn, t_us, t_us], dtype=torch.int64)
        decs_t = torch.tensor([t_cn, t_us, t_us], dtype=torch.int64)

        out32, diag32 = mp_f32(
            x_src,
            asset_uid=uids_t,
            market_id=mkts_t,
            instrument_type=insts_t,
            avail_ts_ns=avails_t,
            decision_ts_ns=decs_t,
            graph=graph,
            dest_node_states=x_dst,
            dest_state_avail_ts_ns=avails_t,
            return_diagnostics=True,
        )
        assert diag32.snapshot is not None
        canon_orig = sorted(range(3), key=lambda idx: int(uids_t[idx].item()))
        ref_mp_fp64 = self._independent_message_passer_reference_fp64(
            mp_f32.state_dict(),
            src_states=x_src.numpy(),
            dst_states=x_dst.numpy(),
            snap=diag32.snapshot,
            canon_orig_idx=canon_orig,
            n_heads=mp_cfg.n_heads,
            softcap=mp_cfg.softcap,
        )
        assert_fp64_parity(out32, ref_mp_fp64, tol=1e-5, label="mp_fp32_vs_indep_loop_fp64")

        mp_f64 = CausalSupplyChainMessagePasser(mp_cfg).double()
        mp_f64.load_state_dict({k: v.double() for k, v in mp_f32.state_dict().items()})
        out64 = mp_f64(
            x_src.double(),
            asset_uid=uids_t,
            market_id=mkts_t,
            instrument_type=insts_t,
            avail_ts_ns=avails_t,
            decision_ts_ns=decs_t,
            graph=graph,
            dest_node_states=x_dst.double(),
            dest_state_avail_ts_ns=avails_t,
        )
        assert_fp64_parity(out64, ref_mp_fp64, tol=1e-12, label="mp_fp64_vs_indep_loop_fp64")


# ===========================================================================
# PILLAR 3: Property-Based Testing (hypothesis, derandomize=True)
# ===========================================================================


class TestPillar3PropertyBasedFuzzing:
    """Deterministic Hypothesis fuzzing over clocks, permutations, extreme scales, NaN/Inf."""

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.integers(min_value=-10, max_value=10),
        runup=st.floats(min_value=-0.8, max_value=3.0, allow_nan=False, allow_infinity=False),
        actual_sig=st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
        fut_mut=st.floats(min_value=-1e8, max_value=1e8, allow_nan=False, allow_infinity=False),
        lag_hours=st.integers(min_value=1, max_value=240),
    )
    def test_pillar3_hypothesis_surprise_orthogonality_and_causality(
        self,
        scale_exp: int,
        runup: float,
        actual_sig: float,
        fut_mut: float,
        lag_hours: int,
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "FUZZ_US")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        t_arr = t_pub + 10 * 1_000_000_000
        t_dec = t_arr + NS_PER_MINUTE
        sc = 10.0**scale_exp

        e_tgt = np.array([1.2, -0.7, 0.4, 0.9], dtype=np.float64) * sc
        e_pri = np.array([0.8, -0.5, 0.2, 0.6], dtype=np.float64) * sc

        prior = NarrativeEventRecord(
            event_id="p0",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub - lag_hours * NS_PER_HOUR,
            arrival_ts_ns=t_pub - lag_hours * NS_PER_HOUR + 1_000_000_000,
            event_embedding=e_pri,
            actual_signal=0.5,
        )
        target = NarrativeEventRecord(
            event_id="t0",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="earnings",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            event_embedding=e_tgt,
            actual_signal=actual_sig,
        )
        future_ev = NarrativeEventRecord(
            event_id="f0",
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            event_type="news",
            pub_ts_ns=t_pub + NS_PER_HOUR,
            arrival_ts_ns=t_pub + 2 * NS_PER_HOUR,
            event_embedding=np.full(4, fut_mut, dtype=np.float64),
            actual_signal=fut_mut,
        )
        obs_pre = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=runup,
        )
        obs_fut = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub,
            avail_ts_ns=t_pub,
            price_runup_5d_1d=fut_mut,
        )

        dec = SurpriseResidualDecomposer()
        r1 = dec.decompose_event(
            target, decision_ts_ns=t_dec, history_events=[prior], pre_event_market_obs=[obs_pre]
        )
        r2 = dec.decompose_event(
            target,
            decision_ts_ns=t_dec,
            history_events=[prior, future_ev],
            pre_event_market_obs=[obs_pre, obs_fut],
        )

        assert bool(np.isfinite(r1.scalar_feature_vector()).all())
        assert 0.0 <= r1.priced_in_exhaustion <= 1.0
        assert 0.0 <= r1.embedding_novelty_ratio <= 1.0
        norm_p = float(np.linalg.norm(r1.expected_prior.expected_embedding))
        norm_prod = float(np.linalg.norm(e_tgt)) * norm_p
        if norm_prod > 0.0:
            orth_err = abs(
                float(np.dot(r1.narrative_surprise_embedding, r1.expected_prior.expected_embedding))
            )
            assert orth_err <= 1e-14 * norm_prod
        assert_zero_drift_disabled(
            r1.scalar_feature_vector(), r2.scalar_feature_vector(), label="hyp_surp"
        )

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        edge_exp=st.integers(min_value=-10, max_value=10),
        perm_seed=st.integers(min_value=0, max_value=10_000),
        clock_offsets_h=st.lists(st.integers(min_value=0, max_value=24), min_size=4, max_size=4),
    )
    def test_pillar3_hypothesis_graph_clocks_permutations_and_extremes(
        self,
        edge_exp: int,
        perm_seed: int,
        clock_offsets_h: list[int],
    ) -> None:
        base_t = _utc_ns(2023, 6, 15, 0, 0)
        t_fil = _utc_ns(2023, 5, 1, 0, 0)
        w_val = 10.0**edge_exp

        cn_m, cn_i = MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN
        us_m, us_i = MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US
        specs = [
            (_uid(cn_m, cn_i, "C0"), cn_m, cn_i),
            (_uid(cn_m, cn_i, "C1"), cn_m, cn_i),
            (_uid(us_m, us_i, "U0"), us_m, us_i),
            (_uid(us_m, us_i, "U1"), us_m, us_i),
        ]
        nodes = [
            GraphNodeState(
                asset_uid=u,
                market_id=m,
                instrument_type=it,
                avail_ts_ns=base_t + off * NS_PER_HOUR,
                decision_ts_ns=base_t + off * NS_PER_HOUR,
                signal_value=float(idx + 1),
            )
            for idx, ((u, m, it), off) in enumerate(zip(specs, clock_offsets_h, strict=True))
        ]
        graph = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(edge_eps=0.0))
        for i in range(4):
            for j in range(4):
                if i != j:
                    graph.add_fundamental_edge(
                        FundamentalEdgeRecord(specs[i][0], specs[j][0], t_fil, base_weight=w_val)
                    )

        prop_ref, snap_ref = graph.propagate_signals_fp64(nodes)
        node_by_uid = {nd.asset_uid: nd for nd in nodes}
        for dst_uid, edges in snap_ref.neighbors_by_dst.items():
            dst_nd = node_by_uid[dst_uid]
            keys = [(-e.weight, e.src_asset_uid) for e in edges]
            assert keys == sorted(keys), "Canonical (weight DESC, src_asset_uid ASC) violated!"
            for e in edges:
                src_nd = node_by_uid[e.src_asset_uid]
                assert src_nd.avail_ts_ns <= dst_nd.decision_ts_ns
                if src_nd.fm8_partition != dst_nd.fm8_partition:
                    assert src_nd.avail_ts_ns < dst_nd.decision_ts_ns
                assert math.isfinite(e.weight)

        perm_idx = np.random.default_rng(perm_seed).permutation(4).tolist()
        prop_perm, snap_perm = graph.propagate_signals_fp64([nodes[i] for i in perm_idx])
        assert_zero_drift_disabled(snap_ref.nbr_weights, snap_perm.nbr_weights, label="hyp_perm_w")
        for u in prop_ref:
            assert prop_ref[u] == prop_perm[u]

    def test_pillar3_fail_closed_edge_values_nan_inf_int64_min(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "EDGE")
        t_ok = _utc_ns(2023, 5, 1, 14, 0)

        for bad_float in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                NarrativeEventRecord(
                    "e", uid, MarketId.US_EQ, "news", t_ok, t_ok, np.array([bad_float]), 1.0
                )
            with pytest.raises(ValueError):
                FundamentalEdgeRecord(uid, uid + 1, t_ok, base_weight=bad_float)
            with pytest.raises(ValueError):
                MacroShockRecord("DXY", shock_zscore=bad_float, avail_ts_ns=t_ok)

        with pytest.raises(ValueError):
            NarrativeEventRecord(
                "e_min", uid, MarketId.US_EQ, "news", INT64_MIN, INT64_MIN, np.ones(2), 1.0
            )
        with pytest.raises(ValueError):
            GraphNodeState(uid, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, INT64_MIN, t_ok)

        # Reject unsorted StatisticalBarPanel and padding UID=-1 in from_quantmind_event
        unsorted_ts = np.array([t_ok + NS_PER_DAY, t_ok], dtype=np.int64)
        with pytest.raises(ValueError, match="monotonically non-decreasing"):
            StatisticalBarPanel(
                unsorted_ts,
                np.zeros((2, 1), dtype=np.float64),
                np.array([uid], dtype=np.int64),
                np.array([int(MarketId.US_EQ)], dtype=np.int64),
                np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )
        qm_pad = CausalNewsEventV15(
            source="us_sec_8k",
            event_id="bad_pad",
            headline="test",
            pub_ts_ns=t_ok,
            arrival_ts_ns=t_ok,
            market="US",
            ticker="AAPL",
            asset_uid=-1,
        )
        with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
            from_quantmind_event(qm_pad, event_embedding=np.ones(2), actual_signal=1.0)

        # Zero-bar (M == 0) safe execution in CausalNarrativeMicrostructureFuser
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2
            )
        )
        with torch.no_grad():
            fuser.w_out.weight.fill_(0.05)
        out_m0, diag_m0 = fuser(
            torch.ones((2, 8)),
            torch.ones((2, 4)),
            torch.ones((2, 4)),
            torch.zeros((2, 0, 5)),
            torch.zeros((2, 0), dtype=torch.int64),
            pub_ts_ns=torch.full((2,), t_ok, dtype=torch.int64),
            arrival_ts_ns=torch.full((2,), t_ok, dtype=torch.int64),
            decision_ts_ns=torch.full((2,), t_ok, dtype=torch.int64),
            return_diagnostics=True,
        )
        assert bool(torch.isfinite(out_m0).all().item())
        assert diag_m0.n_active_bars_total == 0


# ===========================================================================
# PILLAR 4: Mutation / Positive-Control Testing (0 Surviving Mutants!)
# ===========================================================================


class TestPillar4MutationKillSuite:
    """Inject 10 real production-path fault mutants and prove invariants kill 100% (0 survivors)."""

    def test_pillar4_mutation_suite_kills_all_defects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "MUT_US")
        uid_us2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "MUT_US2")
        uid_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "MUT_CN")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE
        killed_mutants: list[str] = []

        # --- M1: Off-by-1 lookahead in SurpriseResidualDecomposer._select_latest_pre_event_obs ---
        target_ev = NarrativeEventRecord(
            "m1_tgt",
            uid_us,
            MarketId.US_EQ,
            "earnings",
            t_pub,
            t_arr,
            np.array([1.0, 0.5, -0.3], dtype=np.float64),
            1.0,
        )
        obs_pre = PreEventMarketObservation(
            uid_us, MarketId.US_EQ, t_pub - NS_PER_DAY, t_pub - NS_PER_HOUR, price_runup_5d_1d=0.01
        )
        obs_at_pub_a = PreEventMarketObservation(
            uid_us, MarketId.US_EQ, t_pub, t_pub, price_runup_5d_1d=0.01
        )
        obs_at_pub_b = PreEventMarketObservation(
            uid_us, MarketId.US_EQ, t_pub, t_pub, price_runup_5d_1d=0.95
        )

        def _check_prior_zero_peek(decomposer: SurpriseResidualDecomposer) -> None:
            r_a = decomposer.decompose_event(
                target_ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_pre, obs_at_pub_a]
            )
            r_b = decomposer.decompose_event(
                target_ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_pre, obs_at_pub_b]
            )
            assert_zero_drift_disabled(
                r_a.scalar_feature_vector(), r_b.scalar_feature_vector(), label="m1_prior_peek"
            )

        class _MutantM1PriorOffByOne(SurpriseResidualDecomposer):
            def _compute_expected_prior(self, event, history_events, pre_event_market_obs):  # type: ignore[override]
                # BUG: shifts obs at exact pub_ts back by 1 ns -> simulates <= instead of strict <!
                shifted = [
                    PreEventMarketObservation(
                        asset_uid=o.asset_uid,
                        market_id=o.market_id,
                        obs_ts_ns=o.obs_ts_ns - 1,
                        avail_ts_ns=o.avail_ts_ns - 1,
                        price_runup_5d_1d=o.price_runup_5d_1d,
                        sector_runup_5d_1d=o.sector_runup_5d_1d,
                        implied_vol=o.implied_vol,
                        realized_vol_20d=o.realized_vol_20d,
                        vol_skew=o.vol_skew,
                        macro_consensus=o.macro_consensus,
                        momentum_20d=o.momentum_20d,
                        options_presence=o.options_presence,
                        instrument_type=o.instrument_type,
                    )
                    if o.avail_ts_ns == event.pub_ts_ns
                    else o
                    for o in pre_event_market_obs
                ]
                return super()._compute_expected_prior(event, history_events, shifted)

        _check_prior_zero_peek(SurpriseResidualDecomposer())
        with pytest.raises(AssertionError):
            _check_prior_zero_peek(_MutantM1PriorOffByOne())
        killed_mutants.append("M1_decomposer_prior_off_by_1_obs")

        # --- M2: Quarantined history leak inside SurpriseResidualDecomposer ---
        fomc_tgt = from_quantmind_event(
            CausalNewsEventV15(
                source="us_fomc",
                event_id="fomc_m2",
                headline="FOMC holds rates",
                pub_ts_ns=t_pub,
                arrival_ts_ns=t_arr,
                market="US",
                ticker="",
                is_macro=True,
            ),
            event_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            actual_signal=0.5,
        )
        quar_hist = from_quantmind_event(
            CausalNewsEventV15(
                source="us_fnspid",
                event_id="scraper_m2",
                headline="Unaccredited blog noise",
                pub_ts_ns=t_pub - NS_PER_HOUR,
                arrival_ts_ns=t_pub - NS_PER_HOUR,
                market="US",
                ticker="",
            ),
            event_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            actual_signal=99.0,
            speaker_or_issuer_key=fomc_tgt.speaker_or_issuer_key,
        )

        def _check_quarantine_isolation(decomposer: SurpriseResidualDecomposer) -> None:
            r0 = decomposer.decompose_event(fomc_tgt, decision_ts_ns=t_dec, history_events=[])
            r1 = decomposer.decompose_event(
                fomc_tgt, decision_ts_ns=t_dec, history_events=[quar_hist]
            )
            assert r1.expected_prior.n_prior_events_used == 0
            assert_zero_drift_disabled(
                r0.scalar_feature_vector(), r1.scalar_feature_vector(), label="m2_quarantine"
            )

        class _MutantM2QuarantineLeak(SurpriseResidualDecomposer):
            def _compute_expected_prior(self, event, history_events, pre_event_market_obs):  # type: ignore[override]
                unquarantined = [
                    NarrativeEventRecord(
                        event_id=h.event_id,
                        asset_uid=h.asset_uid,
                        market_id=h.market_id,
                        instrument_type=h.instrument_type,
                        event_type=h.event_type,
                        pub_ts_ns=h.pub_ts_ns,
                        arrival_ts_ns=h.arrival_ts_ns,
                        event_embedding=h.event_embedding,
                        actual_signal=h.actual_signal,
                        speaker_or_issuer_key=h.speaker_or_issuer_key,
                        scope=EventScope.MACRO_ROOT,  # BUG: drops quarantine tag!
                        source="us_fomc",
                    )
                    for h in history_events
                ]
                return super()._compute_expected_prior(event, unquarantined, pre_event_market_obs)

        _check_quarantine_isolation(SurpriseResidualDecomposer())
        with pytest.raises(AssertionError):
            _check_quarantine_isolation(_MutantM2QuarantineLeak())
        killed_mutants.append("M2_decomposer_quarantine_leak")

        # --- M3: Off-by-1 ns future microbar admission in CausalNarrativeMicrostructureFuser ---
        fcfg = NarrativeMicrostructureFuserConfig(
            d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2, init_seed=41
        )
        fuser_clean = CausalNarrativeMicrostructureFuser(fcfg)
        with torch.no_grad():
            fuser_clean.w_out.weight.copy_(torch.eye(8) * 0.3)

        g_f = torch.Generator().manual_seed(42)
        h_f = torch.randn((2, 8), generator=g_f)
        se_f = torch.randn((2, 4), generator=g_f)
        ss_f = torch.randn((2, 4), generator=g_f)
        mb_a = torch.randn((2, 2, 5), generator=g_f)
        mb_b = mb_a.clone()
        mb_b[:, 1, :] = 1e4  # Mutate the bar at decision + 1 ns!
        b_ts_1ns = torch.tensor([[t_arr, t_dec + 1]], dtype=torch.int64).expand(2, 2)
        pub_f = torch.full((2,), t_pub, dtype=torch.int64)
        arr_f = torch.full((2,), t_arr, dtype=torch.int64)
        dec_f = torch.full((2,), t_dec, dtype=torch.int64)

        def _check_fuser_1ns_bar_isolation(mod: CausalNarrativeMicrostructureFuser) -> None:
            oa = mod(
                h_f,
                se_f,
                ss_f,
                mb_a,
                b_ts_1ns,
                pub_ts_ns=pub_f,
                arrival_ts_ns=arr_f,
                decision_ts_ns=dec_f,
            )
            ob = mod(
                h_f,
                se_f,
                ss_f,
                mb_b,
                b_ts_1ns,
                pub_ts_ns=pub_f,
                arrival_ts_ns=arr_f,
                decision_ts_ns=dec_f,
            )
            assert_zero_drift_disabled(oa, ob, label="m3_bar_1ns")

        class _MutantM3BarOffBy1ns(CausalNarrativeMicrostructureFuser):
            def forward(self, *args, **kwargs):  # type: ignore[override]
                kwargs = dict(kwargs)
                kwargs["decision_ts_ns"] = kwargs["decision_ts_ns"] + 1  # BUG: +1 ns cutoff!
                return super().forward(*args, **kwargs)

        fuser_m3 = _MutantM3BarOffBy1ns(fcfg)
        fuser_m3.load_state_dict(fuser_clean.state_dict())
        _check_fuser_1ns_bar_isolation(fuser_clean)
        with pytest.raises(AssertionError):
            _check_fuser_1ns_bar_isolation(fuser_m3)
        killed_mutants.append("M3_fuser_bar_off_by_1ns_lookahead")

        # --- M4: Single-operation pre-projection mask bypass killed by micro_proj.weight.grad ---
        mb_nan = mb_a.clone()
        mb_nan[:, 1, :] = float("nan")

        def _check_fuser_future_nan_immunity(mod: CausalNarrativeMicrostructureFuser) -> None:
            mod.zero_grad(set_to_none=True)
            out_clean_m4 = mod(
                h_f,
                se_f,
                ss_f,
                mb_a,
                b_ts_1ns,
                pub_ts_ns=pub_f,
                arrival_ts_ns=arr_f,
                decision_ts_ns=dec_f,
            )
            out_clean_m4.sum().backward()
            assert mod.micro_proj.weight.grad is not None
            grad_clean = mod.micro_proj.weight.grad.detach().clone()

            mod.zero_grad(set_to_none=True)
            out_n = mod(
                h_f,
                se_f,
                ss_f,
                mb_nan,
                b_ts_1ns,
                pub_ts_ns=pub_f,
                arrival_ts_ns=arr_f,
                decision_ts_ns=dec_f,
            )
            assert bool(torch.isfinite(out_n).all().item())
            assert_zero_drift_disabled(
                out_n.detach(), out_clean_m4.detach(), label="m4_nan_future_zero_drift"
            )
            out_n.sum().backward()
            assert mod.micro_proj.weight.grad is not None
            assert bool(torch.isfinite(mod.micro_proj.weight.grad).all().item())
            assert_zero_drift_disabled(
                mod.micro_proj.weight.grad.detach(), grad_clean, label="m4_micro_proj_grad"
            )

        _check_fuser_future_nan_immunity(fuser_clean)
        orig_torch_where = torch.where
        where_bypass_hits = 0

        def _mutant_bypass_first_bar_mask_only(
            cond: torch.Tensor, x: torch.Tensor, y: torch.Tensor
        ):
            nonlocal where_bypass_hits
            # Bypass ONLY the single pre-projection input mask (leave micro_tok mask intact!)
            if (
                where_bypass_hits == 0
                and x.ndim == 3
                and x.shape[-1] == fcfg.micro_dim
                and not bool(torch.isfinite(x).all().item())
            ):
                where_bypass_hits += 1
                return x
            return orig_torch_where(cond, x, y)

        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch, "where", _mutant_bypass_first_bar_mask_only)
            with pytest.raises(AssertionError):
                _check_fuser_future_nan_immunity(fuser_clean)
        assert where_bypass_hits == 1
        killed_mutants.append("M4_fuser_future_nan_preproj_leak")

        # --- M5: P0-B3-1 Destination echoes its own future 21:00Z state at 14:30Z ---
        t_fil = _utc_ns(2023, 3, 1, 12, 0)
        t_cn_02 = _utc_ns(2023, 6, 15, 2, 0)
        t_cn_07 = _utc_ns(2023, 6, 15, 7, 0)
        t_us_1425 = _utc_ns(2023, 6, 15, 14, 25)
        t_us_1430 = _utc_ns(2023, 6, 15, 14, 30)
        t_us_2100 = _utc_ns(2023, 6, 15, 21, 0)

        g_p0 = DynamicEconomicGraphV15()
        g_p0.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_fil, base_weight=1.0))
        mp_cfg = SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=51)
        mp_clean = CausalSupplyChainMessagePasser(mp_cfg)
        with torch.no_grad():
            mp_clean.w_out.weight.copy_(torch.eye(8) * 0.3)

        h_src_0 = torch.randn((2, 8), generator=torch.Generator().manual_seed(52))
        h_src_1 = h_src_0.clone()
        h_src_1[1] += 1e5
        h_dst_c = torch.randn((2, 8), generator=torch.Generator().manual_seed(53))
        uids_2 = torch.tensor([uid_cn, uid_us], dtype=torch.int64)
        mkts_2 = torch.tensor([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=torch.int64)
        insts_2 = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        av_2 = torch.tensor([t_cn_02, t_us_2100], dtype=torch.int64)
        dav_2 = torch.tensor([t_cn_02, t_us_1425], dtype=torch.int64)
        dc_2 = torch.tensor([t_cn_07, t_us_1430], dtype=torch.int64)

        def _check_us_1430_immune_to_us_2100(mod: CausalSupplyChainMessagePasser) -> None:
            o0 = mod(
                h_src_0,
                asset_uid=uids_2,
                market_id=mkts_2,
                instrument_type=insts_2,
                avail_ts_ns=av_2,
                decision_ts_ns=dc_2,
                graph=g_p0,
                dest_node_states=h_dst_c,
                dest_state_avail_ts_ns=dav_2,
            )
            o1 = mod(
                h_src_1,
                asset_uid=uids_2,
                market_id=mkts_2,
                instrument_type=insts_2,
                avail_ts_ns=av_2,
                decision_ts_ns=dc_2,
                graph=g_p0,
                dest_node_states=h_dst_c,
                dest_state_avail_ts_ns=dav_2,
            )
            assert_zero_drift_disabled(o0[1], o1[1], label="m5_us_self_future")

        class _MutantM5EchoSourceState(CausalSupplyChainMessagePasser):
            def forward(self, node_states, **kwargs):  # type: ignore[override]
                # BUG: ignores dest_node_states and echoes source node_states (P0-B3-1!)
                out = super().forward(node_states, **kwargs)
                return node_states + (out - kwargs["dest_node_states"])

        mp_m5 = _MutantM5EchoSourceState(mp_cfg)
        mp_m5.load_state_dict(mp_clean.state_dict())
        _check_us_1430_immune_to_us_2100(mp_clean)
        with pytest.raises(AssertionError):
            _check_us_1430_immune_to_us_2100(mp_m5)
        killed_mutants.append("M5_mp_dest_future_echo_p0")

        # --- M6: Cross-market FM-8 same-clock leak in DynamicEconomicGraphV15 ---
        def _check_fm8_same_clock_blocked(gr: DynamicEconomicGraphV15) -> None:
            cn_eq = GraphNodeState(
                uid_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t_dec, t_dec, 3.0
            )
            us_eq = GraphNodeState(
                uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0
            )
            prop, snap = gr.propagate_signals_fp64([cn_eq, us_eq])
            assert len(snap.neighbors_by_dst[uid_us]) == 0
            assert prop[uid_us] == 0.0

        class _MutantM6SameClockLeak(DynamicEconomicGraphV15):
            def build_causal_snapshot(self, nodes, **kwargs):  # type: ignore[override]
                # BUG: shifts src clock back by 1 ns to bypass strict < FM-8 check!
                tweaked = [
                    GraphNodeState(
                        n.asset_uid,
                        n.market_id,
                        n.instrument_type,
                        n.avail_ts_ns - 1 if n.market_id == MarketId.CN_A else n.avail_ts_ns,
                        n.decision_ts_ns,
                        n.signal_value,
                    )
                    for n in nodes
                ]
                return super().build_causal_snapshot(tweaked, **kwargs)

        g_m6_clean = DynamicEconomicGraphV15()
        g_m6_clean.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_fil, 1.0))
        g_m6_mut = _MutantM6SameClockLeak()
        g_m6_mut.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_fil, 1.0))
        _check_fm8_same_clock_blocked(g_m6_clean)
        with pytest.raises(AssertionError):
            _check_fm8_same_clock_blocked(g_m6_mut)
        killed_mutants.append("M6_graph_fm8_same_clock_bypass")

        # --- M7: Layer 2 staggered-clock self-column lag bug (P1-B3-5 mutant!) ---
        base_ns = _utc_ns(2023, 1, 10, 14, 30)
        n_rows = 65
        ts_stagger = np.column_stack(
            [
                base_ns + 10 * np.arange(n_rows, dtype=np.int64) + 20,  # src AFTER dst!
                base_ns + 10 * np.arange(n_rows, dtype=np.int64) + 1,
            ]
        )
        pat = np.tile(np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64), 17)[:n_rows]
        dst_r = np.roll(pat, 1)
        dst_r[0] = 0.0
        panel_stag = StatisticalBarPanel(
            bar_avail_ts_ns=ts_stagger,
            returns=np.column_stack([pat, dst_r]),
            asset_uids=np.array([uid_us, uid_us2], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=np.int64,
            ),
        )
        t_cut_stag = int(ts_stagger.max()) + 100
        stag_nodes = [
            GraphNodeState(
                uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_cut_stag, t_cut_stag, 1.0
            ),
            GraphNodeState(
                uid_us2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_cut_stag, t_cut_stag, 0.0
            ),
        ]

        def _check_staggered_lead_lag_zero(gr: DynamicEconomicGraphV15) -> None:
            snap = gr.build_causal_snapshot(stag_nodes)
            assert len(snap.neighbors_by_dst[uid_us2]) == 0

        g_stag_cfg = DynamicEconomicGraphConfig(
            layer2_contemp_weight=0.0, layer2_lag_weight=1.0, layer2_lags=(1,)
        )
        g_m7_clean = DynamicEconomicGraphV15(g_stag_cfg)
        g_m7_clean.set_statistical_panel(panel_stag)
        _check_staggered_lead_lag_zero(g_m7_clean)

        class _MutantM7SelfColumnLag(DynamicEconomicGraphV15):
            def _compute_layer2_partition_cache(  # type: ignore[override]
                self, nodes_canon, **kwargs
            ):
                # BUG: passes synchronous timestamps to reproduce self-column t[:-1] < t[1:] bug!
                sync_panel = StatisticalBarPanel(
                    bar_avail_ts_ns=base_ns + 10 * np.arange(n_rows, dtype=np.int64),
                    returns=panel_stag.returns,
                    asset_uids=panel_stag.asset_uids,
                    market_ids=panel_stag.market_ids,
                    instrument_types=panel_stag.instrument_types,
                )
                orig = self._stat_panel
                self._stat_panel = sync_panel
                try:
                    return super()._compute_layer2_partition_cache(nodes_canon, **kwargs)
                finally:
                    self._stat_panel = orig

        g_m7_mut = _MutantM7SelfColumnLag(g_stag_cfg)
        g_m7_mut.set_statistical_panel(panel_stag)
        with pytest.raises(AssertionError):
            _check_staggered_lead_lag_zero(g_m7_mut)
        killed_mutants.append("M7_graph_layer2_staggered_clock_bypass")

        # --- M8: Dropped src_asset_uid ASC tie-breaker on tied edge weights ---
        u_a = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "TIE_M8_A")
        u_b = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "TIE_M8_B")
        u_dst = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "TIE_M8_D")
        g_m8_clean = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(max_neighbors=1))
        g_m8_clean.add_fundamental_edge(FundamentalEdgeRecord(u_a, u_dst, t_fil, 0.5))
        g_m8_clean.add_fundamental_edge(FundamentalEdgeRecord(u_b, u_dst, t_fil, 0.5))
        n_m8 = [
            GraphNodeState(u_a, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 1.0),
            GraphNodeState(u_b, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 2.0),
            GraphNodeState(
                u_dst, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0
            ),
        ]

        def _check_tied_tiebreak(gr: DynamicEconomicGraphV15) -> None:
            p1, s1 = gr.propagate_signals_fp64(n_m8, max_neighbors=1)
            p2, s2 = gr.propagate_signals_fp64(list(reversed(n_m8)), max_neighbors=1)
            dst_cidx = s1.canonical_node_uids.index(u_dst)
            min_src = min(u_a, u_b)
            min_cidx = s1.canonical_node_uids.index(min_src)
            # Check BOTH metadata AND emitted neighbor tensors + propagated signal!
            assert s1.neighbors_by_dst[u_dst][0].src_asset_uid == min_src
            assert s2.neighbors_by_dst[u_dst][0].src_asset_uid == min_src
            assert int(s1.nbr_indices[dst_cidx, 0]) == min_cidx
            assert int(s2.nbr_indices[dst_cidx, 0]) == min_cidx
            assert np.array_equal(s1.nbr_indices, s2.nbr_indices)
            assert np.array_equal(s1.nbr_edge_features, s2.nbr_edge_features)
            assert p1[u_dst] == p2[u_dst]

        class _MutantM8ReverseTiebreak(DynamicEconomicGraphV15):
            def _sort_candidate_edges(self, cand_edges):  # type: ignore[override]
                # BUG injected directly AT neighbor selection: reverses tied src_asset_uid order!
                cand_edges.sort(key=lambda e: (-e.weight, -e.src_asset_uid))

        g_m8_mut = _MutantM8ReverseTiebreak(DynamicEconomicGraphConfig(max_neighbors=1))
        g_m8_mut.add_fundamental_edge(FundamentalEdgeRecord(u_a, u_dst, t_fil, 0.5))
        g_m8_mut.add_fundamental_edge(FundamentalEdgeRecord(u_b, u_dst, t_fil, 0.5))
        _check_tied_tiebreak(g_m8_clean)
        with pytest.raises(AssertionError):
            _check_tied_tiebreak(g_m8_mut)
        killed_mutants.append("M8_graph_broken_tied_weight_tiebreaker")

        # --- M9: Off-by-1ns future filing lookahead in DynamicEconomicGraphV15._compute_layer1 ---
        def _check_1ns_future_filing_zero(gr: DynamicEconomicGraphV15) -> None:
            n_src = GraphNodeState(
                uid_cn,
                MarketId.CN_A,
                InstrumentType.SINGLE_STOCK_CN,
                t_dec - NS_PER_HOUR,
                t_dec,
                5.0,
            )
            n_dst = GraphNodeState(
                uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0
            )
            prop, snap = gr.propagate_signals_fp64([n_src, n_dst])
            assert prop[uid_us] == 0.0 and snap.n_rejected_future_filing == 1

        class _MutantM9FilingOffBy1ns(DynamicEconomicGraphV15):
            def _compute_layer1_for_target(
                self, dst_uid, target_decision_ts_ns, allowed_src_uids, **kwargs
            ):  # type: ignore[override]
                return super()._compute_layer1_for_target(
                    dst_uid,
                    target_decision_ts_ns + 1,
                    allowed_src_uids,
                    **kwargs,  # BUG: +1 ns!
                )

        g_m9_clean = DynamicEconomicGraphV15()
        g_m9_clean.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_dec + 1, 2.0))
        g_m9_mut = _MutantM9FilingOffBy1ns()
        g_m9_mut.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_dec + 1, 2.0))
        _check_1ns_future_filing_zero(g_m9_clean)
        with pytest.raises(AssertionError):
            _check_1ns_future_filing_zero(g_m9_mut)
        killed_mutants.append("M9_graph_filing_off_by_1ns_lookahead")

        # --- M10: Sign-flipped gradient hook on real smooth_orthogonal_surprise_torch ---
        e_probe = torch.tensor([1.3, -0.8, 0.5], dtype=torch.float64, requires_grad=True)
        p_probe = torch.tensor([0.4, 0.9, -0.2], dtype=torch.float64, requires_grad=True)
        # Positive control: clean production kernel passes FP64 gradcheck!
        assert torch.autograd.gradcheck(
            lambda ev, pr: smooth_orthogonal_surprise_torch(ev, pr),
            (e_probe, p_probe),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )

        # Inject a real backward sign-flip hook onto the production kernel's output tensor!
        def _mutated_orth(ev: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
            y = smooth_orthogonal_surprise_torch(ev, pr)
            y.register_hook(lambda g: -g)
            return y

        with pytest.raises(GradcheckError):
            torch.autograd.gradcheck(
                _mutated_orth, (e_probe, p_probe), eps=1e-6, atol=1e-6, rtol=1e-4
            )
        killed_mutants.append("M10_production_sign_flipped_grad_hook")

        assert len(killed_mutants) == 10
        assert EDGE_FEATURE_DIM == 8
        assert monkeypatch is not None


# ===========================================================================
# PASS 1B AUDIT REMEDIATION REGRESSION SUITE (ALL 1 P0 + 9 P1 + 5 P2)
# ===========================================================================


class TestPass1BAuditRemediation:
    """Dedicated reproducers proving closure of every Pass 1B finding (P0-B3-1..P2-B3-5)."""

    def test_p0_b3_1_dual_state_causal_us_1430z_and_downstream_next_day(self) -> None:
        uid_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "688981.SH")
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "NVDA")
        uid_cn_next = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "002371.SZ")

        t_fil = _utc_ns(2023, 3, 1, 12, 0)
        t_cn_02 = _utc_ns(2023, 6, 15, 2, 0)
        t_cn_07 = _utc_ns(2023, 6, 15, 7, 0)
        t_us_1425 = _utc_ns(2023, 6, 15, 14, 25)
        t_us_1430 = _utc_ns(2023, 6, 15, 14, 30)
        t_us_2100 = _utc_ns(2023, 6, 15, 21, 0)
        t_next_0130 = _utc_ns(2023, 6, 16, 1, 30)

        graph = DynamicEconomicGraphV15()
        graph.add_fundamental_edge(FundamentalEdgeRecord(uid_cn, uid_us, t_fil, 0.9))
        graph.add_fundamental_edge(FundamentalEdgeRecord(uid_us, uid_cn, t_fil, 0.9))
        graph.add_fundamental_edge(FundamentalEdgeRecord(uid_us, uid_cn_next, t_fil, 0.9))

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=7)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(8) * 0.5)

        g = torch.Generator().manual_seed(11)
        src_0 = torch.randn((3, 8), generator=g)
        src_1 = src_0.clone()
        src_1[1] += 1e6  # Mutate US 21:00Z close state!
        dst_causal = torch.randn((3, 8), generator=g)

        uids = torch.tensor([uid_cn, uid_us, uid_cn_next], dtype=torch.int64)
        mkts = torch.tensor(
            [int(MarketId.CN_A), int(MarketId.US_EQ), int(MarketId.CN_A)], dtype=torch.int64
        )
        insts = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        )
        avails = torch.tensor([t_cn_02, t_us_2100, t_next_0130], dtype=torch.int64)
        dest_avails = torch.tensor([t_cn_02, t_us_1425, t_next_0130], dtype=torch.int64)
        decs = torch.tensor([t_cn_07, t_us_1430, t_next_0130], dtype=torch.int64)

        # Partial dest arguments MUST fail closed
        with pytest.raises(ValueError, match="dest_node_states and dest_state_avail_ts_ns"):
            mp(
                src_0,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                avail_ts_ns=avails,
                decision_ts_ns=decs,
                graph=graph,
                dest_node_states=dst_causal,
            )

        out0 = mp(
            src_0,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=avails,
            decision_ts_ns=decs,
            graph=graph,
            dest_node_states=dst_causal,
            dest_state_avail_ts_ns=dest_avails,
        )
        out1 = mp(
            src_1,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=avails,
            decision_ts_ns=decs,
            graph=graph,
            dest_node_states=dst_causal,
            dest_state_avail_ts_ns=dest_avails,
        )
        # Neither CN 07:00Z NOR US 14:30Z observes US 21:00Z close (0.000e+00 drift)!
        assert_zero_drift_disabled(out0[0], out1[0], label="p0_cn_0700z")
        assert_zero_drift_disabled(out0[1], out1[1], label="p0_us_1430z")
        # Next-day CN 01:30Z DOES strictly observe US 21:00Z close!
        assert float((out1[2] - out0[2]).abs().max().item()) > 1e-4

    def test_p1_b3_1_pre1996_options_boundary_and_missing_vs_zero_rv(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "GE")
        t_pub = _utc_ns(1990, 5, 10, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE
        assert t_pub < OPTIONS_ERA_START_TS_NS

        ev = NarrativeEventRecord(
            "ev_1990_default",
            uid,
            MarketId.US_EQ,
            "earnings",
            t_pub,
            t_arr,
            np.array([1.0, 0.0], dtype=np.float64),
            1.0,
        )
        # Exact Astra reproducer: NO manual ERA_ABSENT, zero run-up, realized_vol_20d=0.0!
        obs_1990_default = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_pub - NS_PER_DAY,
            avail_ts_ns=t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.0,
            realized_vol_20d=0.0,
        )
        assert obs_1990_default.options_presence == EraTag.ERA_ABSENT
        assert obs_1990_default.implied_vol is None
        assert obs_1990_default.realized_vol_20d == 0.0

        res = SurpriseResidualDecomposer().decompose_event(
            ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_1990_default]
        )
        assert res.expected_prior.options_presence == EraTag.ERA_ABSENT
        assert res.expected_prior.implied_vol is None
        assert res.expected_prior.realized_vol_20d == 0.0
        assert res.priced_in_exhaustion == 0.0  # NOT 0.124353!

        # Pre-1996 claiming EraTag.FRESH MUST fail closed!
        with pytest.raises(ValueError, match="Pre-1996"):
            PreEventMarketObservation(
                asset_uid=uid,
                market_id=MarketId.US_EQ,
                obs_ts_ns=t_pub - NS_PER_DAY,
                avail_ts_ns=t_pub - NS_PER_HOUR,
                price_runup_5d_1d=0.0,
                implied_vol=0.25,
                options_presence=EraTag.FRESH,
            )

        # Missing realized_vol_20d=None != observed 0.0; STALE_PIT ignores IV/skew
        t_2023 = _utc_ns(2023, 5, 10, 14, 0)
        ev_2023 = NarrativeEventRecord(
            "ev_2023_stale",
            uid,
            MarketId.US_EQ,
            "earnings",
            t_2023,
            t_2023 + NS_PER_MINUTE,
            np.array([1.0, 0.0], dtype=np.float64),
            1.0,
        )
        obs_stale = PreEventMarketObservation(
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            obs_ts_ns=t_2023 - NS_PER_DAY,
            avail_ts_ns=t_2023 - NS_PER_HOUR,
            price_runup_5d_1d=0.0,
            implied_vol=0.90,
            vol_skew=0.80,
            realized_vol_20d=None,
            options_presence=EraTag.STALE_PIT,
        )
        res_stale = SurpriseResidualDecomposer().decompose_event(
            ev_2023, decision_ts_ns=t_2023 + 2 * NS_PER_MINUTE, pre_event_market_obs=[obs_stale]
        )
        assert res_stale.expected_prior.options_presence == EraTag.STALE_PIT
        assert res_stale.expected_prior.implied_vol is None
        assert res_stale.expected_prior.vol_skew == 0.0
        assert res_stale.expected_prior.realized_vol_20d is None
        assert res_stale.priced_in_exhaustion == 0.0

    def test_p1_b3_2_crypto_spot_vs_perp_uid_and_prior_isolation(self) -> None:
        t_pub = _utc_ns(2023, 7, 1, 12, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        qm_spot = CausalNewsEventV15(
            source="crypto_news",
            event_id="btc_spot_1",
            headline="BTC spot ETF filing",
            pub_ts_ns=t_pub - NS_PER_HOUR,
            arrival_ts_ns=t_pub - NS_PER_HOUR,
            market="CRYPTO",
            ticker="BTCUSDT",
            instrument_type="CRYPTO_SPOT",
        )
        qm_perp = CausalNewsEventV15(
            source="crypto_news",
            event_id="btc_perp_1",
            headline="BTC perp funding spike",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            market="CRYPTO",
            ticker="BTCUSDT",
            instrument_type="CRYPTO_PERP",
        )
        rec_spot = from_quantmind_event(
            qm_spot,
            event_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            actual_signal=8.0,
            speaker_or_issuer_key="BTC_DESK",
        )
        rec_perp = from_quantmind_event(
            qm_perp,
            event_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            actual_signal=1.0,
            speaker_or_issuer_key="BTC_DESK",
        )
        assert rec_spot.instrument_type == InstrumentType.CRYPTO_SPOT
        assert rec_perp.instrument_type == InstrumentType.CRYPTO_PERP
        assert rec_spot.asset_uid == compute_event_asset_uid("CRYPTO", "CRYPTO_SPOT", "BTCUSDT")
        assert rec_perp.asset_uid == compute_event_asset_uid("CRYPTO", "CRYPTO_PERP", "BTCUSDT")
        assert rec_spot.asset_uid != rec_perp.asset_uid

        dec = SurpriseResidualDecomposer()
        r_clean = dec.decompose_event(rec_perp, decision_ts_ns=t_dec, history_events=[])
        r_with_spot = dec.decompose_event(rec_perp, decision_ts_ns=t_dec, history_events=[rec_spot])
        assert r_with_spot.expected_prior.n_prior_events_used == 0
        assert_zero_drift_disabled(
            r_clean.scalar_feature_vector(),
            r_with_spot.scalar_feature_vector(),
            label="spot_vs_perp",
        )

    def test_p1_b3_3_quarantined_ambiguous_rejected_and_excluded_from_fomc_prior(self) -> None:
        t_pub = _utc_ns(2023, 7, 26, 18, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        qm_scraper = CausalNewsEventV15(
            source="us_fnspid",
            event_id="scraper_no_ticker",
            headline="Market rumors ahead of Fed",
            pub_ts_ns=t_pub - NS_PER_HOUR,
            arrival_ts_ns=t_pub - NS_PER_HOUR,
            market="US",
            ticker="",
        )
        qm_fomc = CausalNewsEventV15(
            source="us_fomc",
            event_id="fomc_official",
            headline="FOMC raises target range 25bps",
            pub_ts_ns=t_pub,
            arrival_ts_ns=t_arr,
            market="US",
            ticker="",
            is_macro=True,
        )
        rec_quar = from_quantmind_event(
            qm_scraper, event_embedding=np.array([1.0, 0.5], dtype=np.float64), actual_signal=12.0
        )
        rec_fomc = from_quantmind_event(
            qm_fomc, event_embedding=np.array([1.0, 0.5], dtype=np.float64), actual_signal=0.5
        )
        assert rec_quar.scope == EventScope.QUARANTINED_AMBIGUOUS
        assert rec_fomc.scope == EventScope.MACRO_ROOT

        dec = SurpriseResidualDecomposer()
        # Quarantined target MUST raise QuarantinedEventError fail-closed!
        with pytest.raises(QuarantinedEventError):
            dec.decompose_event(rec_quar, decision_ts_ns=t_dec)

        # Quarantined history MUST NOT enter official FOMC prior!
        r_clean = dec.decompose_event(rec_fomc, decision_ts_ns=t_dec, history_events=[])
        r_with_q = dec.decompose_event(rec_fomc, decision_ts_ns=t_dec, history_events=[rec_quar])
        assert r_with_q.expected_prior.n_prior_events_used == 0
        assert_zero_drift_disabled(
            r_clean.scalar_feature_vector(), r_with_q.scalar_feature_vector(), label="fomc_vs_quar"
        )

        # decompose_stream skips quarantined items by default (or rejects if requested)
        stream_res = dec.decompose_stream([rec_quar, rec_fomc], decision_ts_ns=t_dec)
        assert len(stream_res) == 1 and stream_res[0].event_id == "fomc_official"
        with pytest.raises(QuarantinedEventError):
            dec.decompose_stream(
                [rec_quar, rec_fomc], decision_ts_ns=t_dec, reject_quarantined=True
            )

    def test_p1_b3_4_uid_fm8_partition_conflict_rejected(self) -> None:
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "AAPL")
        uid_other = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "600519.SH")
        t0 = _utc_ns(2023, 5, 1, 14, 0)
        t1 = _utc_ns(2023, 5, 2, 14, 30)

        # Legal CN exposure record carrying US query node's UID -> MUST raise on snapshot!
        graph = DynamicEconomicGraphV15()
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                uid_us, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "DXY", 0.9, t0
            )
        )
        graph.add_macro_exposure(
            MacroFactorExposureRecord(
                uid_other, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "DXY", 0.9, t0
            )
        )
        with pytest.raises(FM8IsolationViolationError, match="FM-8 partition conflict"):
            graph.build_causal_snapshot(
                [
                    GraphNodeState(
                        uid_other, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t0, t0, 1.0
                    ),
                    GraphNodeState(
                        uid_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t1, t1, 0.0
                    ),
                ]
            )

        # Conflicting registration against an already-attached US panel also raises immediately!
        g2 = DynamicEconomicGraphV15()
        g2.set_statistical_panel(
            StatisticalBarPanel(
                bar_avail_ts_ns=np.array([t0, t1], dtype=np.int64),
                returns=np.array([[0.01], [0.02]], dtype=np.float64),
                asset_uids=np.array([uid_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )
        )
        with pytest.raises(FM8IsolationViolationError, match="FM-8 partition conflict"):
            g2.add_macro_exposure(
                MacroFactorExposureRecord(
                    uid_us, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "DXY", 0.5, t0
                )
            )

    def test_p1_b3_5_exact_astra_65_row_staggered_clock_zero_lead_lag(self) -> None:
        u_src = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "STAG_SRC")
        u_dst = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "STAG_DST")
        base_ns = _utc_ns(2023, 3, 1, 14, 30)
        n_rows = 65
        idx = np.arange(n_rows, dtype=np.int64)
        # Exact Astra witness: src_ts = 10*i + 20, dst_ts = 10*i + 1 -> src ALWAYS follows dst!
        ts_2d = np.column_stack([base_ns + 10 * idx + 20, base_ns + 10 * idx + 1])
        src_ret = np.tile(np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64), 17)[:n_rows]
        dst_ret = np.zeros(n_rows, dtype=np.float64)
        dst_ret[1:] = src_ret[:-1]

        panel = StatisticalBarPanel(
            bar_avail_ts_ns=ts_2d,
            returns=np.column_stack([src_ret, dst_ret]),
            asset_uids=np.array([u_src, u_dst], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=np.int64,
            ),
        )
        graph = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer2_contemp_weight=0.0, layer2_lag_weight=1.0, layer2_lags=(1,)
            )
        )
        graph.set_statistical_panel(panel)
        t_dec = int(ts_2d.max()) + 100
        snap = graph.build_causal_snapshot(
            [
                GraphNodeState(
                    u_src, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 1.0
                ),
                GraphNodeState(
                    u_dst, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0
                ),
            ]
        )
        assert len(snap.neighbors_by_dst[u_dst]) == 0
        assert len(snap.neighbors_by_dst[u_src]) == 0

    def test_p1_b3_6_reject_uint64_wrap_and_preserve_wide_signed_span(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "UINT_TEST")
        t_ok = _utc_ns(2023, 5, 1, 14, 0)

        # Unsigned uint64(2**64 - 1) MUST be rejected BEFORE int64 narrowing!
        with pytest.raises(TypeError, match="signed integer dtype"):
            StatisticalBarPanel(
                bar_avail_ts_ns=np.array([np.uint64((1 << 64) - 1)], dtype=np.uint64),
                returns=np.array([[0.01]], dtype=np.float64),
                asset_uids=np.array([uid], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )

        # Wide pre-1970 negative signed span (1926 -> 2023) passes WITHOUT np.diff overflow!
        t_1926 = _utc_ns(1926, 1, 1, 0, 0)
        wide_panel = StatisticalBarPanel(
            bar_avail_ts_ns=np.array([t_1926, t_ok], dtype=np.int64),
            returns=np.array([[0.01], [-0.01]], dtype=np.float64),
            asset_uids=np.array([uid], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        )
        assert int(wide_panel.bar_avail_ts_ns[0, 0]) == t_1926

        # PyTorch unsigned tensor (uint64) rejected BEFORE casting to int64 in fuser & MP!
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2
            )
        )
        u64_max = torch.tensor([(1 << 64) - 1], dtype=torch.uint64)
        with pytest.raises(TypeError, match="signed integer dtype"):
            fuser(
                torch.zeros((1, 8)),
                torch.zeros((1, 4)),
                torch.zeros((1, 4)),
                torch.zeros((1, 1, 5)),
                u64_max.unsqueeze(-1),
                pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            )

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4)
        )
        with pytest.raises(TypeError, match="signed integer dtype"):
            mp(
                torch.zeros((1, 8)),
                asset_uid=torch.tensor([uid], dtype=torch.uint64),
                market_id=torch.tensor([int(MarketId.US_EQ)], dtype=torch.int64),
                instrument_type=torch.tensor(
                    [int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64
                ),
                avail_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                graph=DynamicEconomicGraphV15(),
            )

    def test_p1_b3_7_active_only_finiteness_and_nan_padding_immunity(self) -> None:
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PAD_OK_0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PAD_OK_1")
        t_fil = _utc_ns(2023, 4, 1, 10, 0)
        t_dec = _utc_ns(2023, 6, 15, 14, 30)

        graph = DynamicEconomicGraphV15()
        graph.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t_fil, 1.0))

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=12)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(8) * 0.25)

        # Mixed valid + NaN/Inf padded rows: forward AND backward stay 100% finite!
        x_mix = torch.randn((3, 8), generator=torch.Generator().manual_seed(13), requires_grad=True)
        with torch.no_grad():
            x_mix[2, :4] = float("nan")
            x_mix[2, 4:] = float("inf")

        uids_mix = torch.tensor([u0, u1, PADDING_ASSET_UID], dtype=torch.int64)
        mkts_mix = torch.tensor([int(MarketId.US_EQ), int(MarketId.US_EQ), 0], dtype=torch.int64)
        insts_mix = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US), 0],
            dtype=torch.int64,
        )
        ts_mix = torch.tensor([t_dec, t_dec, INT64_MIN], dtype=torch.int64)

        out_mix = mp(
            x_mix,
            asset_uid=uids_mix,
            market_id=mkts_mix,
            instrument_type=insts_mix,
            avail_ts_ns=ts_mix,
            decision_ts_ns=ts_mix,
            graph=graph,
        )
        assert bool(torch.isfinite(out_mix).all().item())
        assert bool((out_mix[2] == 0.0).all().item())
        out_mix.sum().backward()
        assert x_mix.grad is not None and bool(torch.isfinite(x_mix.grad).all().item())
        assert bool((x_mix.grad[2] == 0.0).all().item())

        # All-masked NaN/-inf input returns finite zeros cleanly without raising!
        x_all_bad = torch.full((2, 8), float("nan"), dtype=torch.float32)
        x_all_bad[1] = float("-inf")
        out_empty = mp(
            x_all_bad,
            asset_uid=torch.tensor([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=torch.int64),
            market_id=torch.tensor([0, 0], dtype=torch.int64),
            instrument_type=torch.tensor([0, 0], dtype=torch.int64),
            avail_ts_ns=torch.tensor([INT64_MIN, INT64_MIN], dtype=torch.int64),
            decision_ts_ns=torch.tensor([INT64_MIN, INT64_MIN], dtype=torch.int64),
            graph=graph,
        )
        assert bool(torch.isfinite(out_empty).all().item())
        assert bool((out_empty == 0.0).all().item())

    def test_p1_b3_8_dgks_exact_astra_witness_and_extreme_scale(self) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DGKS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        dec = SurpriseResidualDecomposer()

        for e_vec, p_vec in (
            (
                np.array([100.0, 200.0], dtype=np.float64),
                np.array([300.0, 400.0], dtype=np.float64),
            ),
            (
                np.array([1e250, 2e250], dtype=np.float64),
                np.array([3e250, 4e250], dtype=np.float64),
            ),
        ):
            prior_ev = NarrativeEventRecord(
                "p_dgks",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - NS_PER_HOUR,
                t_pub - NS_PER_HOUR,
                p_vec,
                1.0,
            )
            tgt_ev = NarrativeEventRecord(
                "t_dgks", uid, MarketId.US_EQ, "news", t_pub, t_pub, e_vec, 1.0
            )
            res = dec.decompose_event(tgt_ev, decision_ts_ns=t_pub, history_events=[prior_ev])
            scale = max(float(np.max(np.abs(e_vec))), float(np.max(np.abs(p_vec))), 1.0)
            r_s = res.narrative_surprise_embedding / scale
            p_s = res.expected_prior.expected_embedding / scale
            e_s = e_vec / scale
            rel_err = abs(float(np.dot(r_s, p_s))) / (
                float(np.linalg.norm(e_s)) * float(np.linalg.norm(p_s))
            )
            assert rel_err <= 1e-14

    def test_p2_b3_1_through_p2_b3_5_minor_audit_closures(self) -> None:
        # P2-B3-1: 4 obs, 1 varying + 1 constant column -> q_ratio == 1/3, identity fallback
        arr = np.array([[0.01, 0.05], [-0.02, 0.05], [0.03, 0.05], [-0.01, 0.05]], dtype=np.float64)
        c_mat, diag = rmt_marchenko_pastur_denoise_corr_fp64(arr)
        assert diag.n_assets_active == 1
        assert diag.wishart_df == 3
        assert diag.q_ratio == pytest.approx(1.0 / 3.0, abs=1e-15)
        assert diag.lambda_plus == pytest.approx((1.0 + math.sqrt(1.0 / 3.0)) ** 2, abs=1e-15)
        assert c_mat[0, 1] == 0.0 and c_mat[1, 0] == 0.0

        # P2-B3-2: Log-space staleness decay: 1e308 aged 1200 half-lives == 5.8104127...e-54!
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DECAY_0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DECAY_1")
        t_fil = _utc_ns(2019, 1, 1, 0, 0)
        t_dec = t_fil + 1200 * NS_PER_DAY
        g_dec = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(edge_eps=0.0))
        g_dec.add_fundamental_edge(
            FundamentalEdgeRecord(u0, u1, t_fil, base_weight=1e308, half_life_days=1.0)
        )
        snap_dec = g_dec.build_causal_snapshot(
            [
                GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec),
                GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec),
            ]
        )
        expected_w = math.exp(math.log(1e308) - math.log(2.0) * 1200.0)
        assert snap_dec.neighbors_by_dst[u1][0].weight == pytest.approx(
            expected_w, rel=1e-12, abs=0.0
        )

        # Layer 3 macro shock log-space staleness decay: 1e308 aged 1200 half-lives!
        g_m_dec = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(macro_base_coupling=0.0, layer3_weight=1.0, edge_eps=0.0)
        )
        g_m_dec.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t_fil
            )
        )
        g_m_dec.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t_fil
            )
        )
        g_m_dec.add_macro_shock(
            MacroShockRecord("DXY", shock_zscore=1e308, avail_ts_ns=t_fil, half_life_hours=1.0)
        )
        t_dec_hr = t_fil + 1200 * NS_PER_HOUR
        snap_m_dec = g_m_dec.build_causal_snapshot(
            [
                GraphNodeState(
                    u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec_hr, t_dec_hr
                ),
                GraphNodeState(
                    u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec_hr, t_dec_hr
                ),
            ]
        )
        assert snap_m_dec.neighbors_by_dst[u1][0].weight == pytest.approx(
            expected_w, rel=1e-12, abs=0.0
        )

        # P2-B3-3: FP64 1e300 active microbar rejected by default FP32 fuser,
        # and FP64 1e300 active edge weight rejected by default FP32 message passer!
        g_huge = DynamicEconomicGraphV15()
        g_huge.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t_fil, base_weight=1e300))
        mp_f32 = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4)
        )
        with pytest.raises(ValueError, match="overflow.*finite range of projection dtype"):
            mp_f32(
                torch.zeros((2, 8), dtype=torch.float32),
                asset_uid=torch.tensor([u0, u1], dtype=torch.int64),
                market_id=torch.tensor(
                    [int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=torch.int64
                ),
                instrument_type=torch.tensor(
                    [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=torch.int64,
                ),
                avail_ts_ns=torch.tensor([t_fil, t_fil], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_fil, t_fil], dtype=torch.int64),
                graph=g_huge,
            )
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2
            )
        )
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        mb_huge = torch.full((1, 1, 5), 1e300, dtype=torch.float64)
        with pytest.raises(ValueError, match="overflow.*finite range of projection dtype"):
            fuser(
                torch.zeros((1, 8), dtype=torch.float64),
                torch.zeros((1, 4), dtype=torch.float64),
                torch.zeros((1, 4), dtype=torch.float64),
                mb_huge,
                torch.tensor([[t_ok]], dtype=torch.int64),
                pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            )

        # P2-B3-4: [future, valid] bar diagnostics return aligned mask & attention weights!
        _, f_diag = fuser(
            torch.randn((1, 8), generator=torch.Generator().manual_seed(91)),
            torch.randn((1, 4), generator=torch.Generator().manual_seed(92)),
            torch.randn((1, 4), generator=torch.Generator().manual_seed(93)),
            torch.randn((1, 2, 5), generator=torch.Generator().manual_seed(94)),
            torch.tensor([[t_ok + NS_PER_MINUTE, t_ok]], dtype=torch.int64),  # [future, valid]
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            return_diagnostics=True,
        )
        assert f_diag.causal_bar_mask is not None and f_diag.attention_weights_fp64 is not None
        assert f_diag.causal_bar_mask[0].tolist() == [False, True]
        assert f_diag.attention_weights_fp64[0, 0, 0].item() == 0.0
        assert f_diag.attention_weights_fp64[0, 0, 1].item() == pytest.approx(1.0, abs=1e-14)
        assert f_diag.bar_canon_order is not None and f_diag.bar_canon_order[0].tolist() == [1, 0]

        # P2-B3-5: Offsetting (+1, -1) vs +0.75 under gross_layer_strength vs abs_net_signed!
        u_cancel = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RANK_CANCEL")
        u_clean = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RANK_CLEAN")
        u_target = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RANK_TGT")
        nodes_rank = [
            GraphNodeState(u_cancel, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok),
            GraphNodeState(u_clean, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok),
            GraphNodeState(u_target, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok),
        ]

        def _make_rank_graph(mode_str: str) -> DynamicEconomicGraphV15:
            gr = DynamicEconomicGraphV15(
                DynamicEconomicGraphConfig(
                    layer1_weight=1.0,
                    layer3_weight=1.0,
                    max_neighbors=1,
                    edge_ranking_mode=mode_str,
                )
            )
            # u_cancel -> u_target: L1 = +1.0, L3 = -1.0 (gross = 2.0, net = 0.0)
            gr.add_fundamental_edge(FundamentalEdgeRecord(u_cancel, u_target, t_ok, 1.0, sign=1.0))
            gr.add_macro_exposure(
                MacroFactorExposureRecord(
                    u_cancel, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t_ok
                )
            )
            gr.add_macro_exposure(
                MacroFactorExposureRecord(
                    u_target, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", -1.0, t_ok
                )
            )
            # u_clean -> u_target: L1 = +0.75 (gross = 0.75, net = +0.75)
            gr.add_fundamental_edge(FundamentalEdgeRecord(u_clean, u_target, t_ok, 0.75, sign=1.0))
            return gr

        s_gross = _make_rank_graph("gross_layer_strength").build_causal_snapshot(nodes_rank)
        assert s_gross.neighbors_by_dst[u_target][0].src_asset_uid == u_cancel
        assert s_gross.neighbors_by_dst[u_target][0].weight == pytest.approx(2.0, abs=1e-14)
        assert s_gross.neighbors_by_dst[u_target][0].signed_weight == pytest.approx(0.0, abs=1e-14)

        s_net = _make_rank_graph("abs_net_signed").build_causal_snapshot(nodes_rank)
        assert s_net.neighbors_by_dst[u_target][0].src_asset_uid == u_clean
        assert s_net.neighbors_by_dst[u_target][0].weight == pytest.approx(0.75, abs=1e-14)


# ===========================================================================
# PERMANENT MANDATE (#1694): BUG-TO-PROPERTY & IMPLICIT-INVARIANT PROOFS
# ===========================================================================


class TestBugToPropertyAndImplicitInvariants:
    """Universal deterministic Hypothesis proofs generalizing every P0/P1/P2 bug class
    and verifying hidden/implicit algebraic invariants across the full domain."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        year=st.integers(min_value=1926, max_value=2023),
        src_offsets_h=st.lists(st.integers(min_value=0, max_value=48), min_size=3, max_size=4),
        dec_offsets_h=st.lists(st.integers(min_value=0, max_value=48), min_size=3, max_size=4),
        mut_scale=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        perm_seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p0_b3_1_dual_state_fwd_bwd_zero_bleed_and_perm_equivariance(
        self,
        year: int,
        src_offsets_h: list[int],
        dec_offsets_h: list[int],
        mut_scale: float,
        perm_seed: int,
    ) -> None:
        n_nodes = min(len(src_offsets_h), len(dec_offsets_h))
        src_offs = src_offsets_h[:n_nodes]
        dec_offs = dec_offsets_h[:n_nodes]
        base_ts = _utc_ns(year, 6, 15, 0, 0)
        t_fil = base_ts - 10 * NS_PER_DAY

        partitions = [
            (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
            (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
            (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP),
        ][:n_nodes]
        uids_py = [_uid(m, it, f"PROP_P0_{idx}") for idx, (m, it) in enumerate(partitions)]

        graph = DynamicEconomicGraphV15()
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    graph.add_fundamental_edge(
                        FundamentalEdgeRecord(uids_py[i], uids_py[j], t_fil, 0.75)
                    )

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=77)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(8) * 0.25)

        g = torch.Generator().manual_seed(perm_seed + 1)
        x_src = torch.randn((n_nodes, 8), generator=g, dtype=torch.float32)
        x_dst = torch.randn((n_nodes, 8), generator=g, dtype=torch.float32)
        uids_t = torch.tensor(uids_py, dtype=torch.int64)
        mkts_t = torch.tensor([int(m) for m, _ in partitions], dtype=torch.int64)
        insts_t = torch.tensor([int(it) for _, it in partitions], dtype=torch.int64)
        av_t = torch.tensor([base_ts + o * NS_PER_HOUR for o in src_offs], dtype=torch.int64)
        dc_t = torch.tensor([base_ts + o * NS_PER_HOUR for o in dec_offs], dtype=torch.int64)
        dav_t = dc_t - NS_PER_MINUTE  # Strictly causal destination state clock (<= decision!)

        # (a) Whenever ANY active node has src avail > dec, omitting dest_node_states MUST reject
        #     under BOTH enabled=True AND enabled=False (P0-B3-1)!
        if any(s > d for s, d in zip(src_offs, dec_offs, strict=True)):
            for en_flag in (True, False):
                with pytest.raises(ReverseTimeEdgeError):
                    mp(
                        x_src,
                        asset_uid=uids_t,
                        market_id=mkts_t,
                        instrument_type=insts_t,
                        avail_ts_ns=av_t,
                        decision_ts_ns=dc_t,
                        graph=graph,
                        enabled=en_flag,
                    )

        # (a2) With valid causal dest_node_states, enabled=False returns exact identity with
        #      0.000e+00 drift even when future broadcast node_states are mutated!
        out_dis_base = mp(
            x_src,
            asset_uid=uids_t,
            market_id=mkts_t,
            instrument_type=insts_t,
            avail_ts_ns=av_t,
            decision_ts_ns=dc_t,
            graph=graph,
            dest_node_states=x_dst,
            dest_state_avail_ts_ns=dav_t,
            enabled=False,
        )
        out_dis_mut = mp(
            x_src + mut_scale,
            asset_uid=uids_t,
            market_id=mkts_t,
            instrument_type=insts_t,
            avail_ts_ns=av_t,
            decision_ts_ns=dc_t,
            graph=graph,
            dest_node_states=x_dst,
            dest_state_avail_ts_ns=dav_t,
            enabled=False,
        )
        assert_zero_drift_disabled(x_dst, out_dis_base, label="p0_prop_disabled_id")
        assert_zero_drift_disabled(out_dis_base, out_dis_mut, label="p0_prop_disabled_mut")

        # (b) With causal dest_node_states, check BOTH forward AND backward zero-bleed
        #     for EVERY destination v against ALL future/same-clock-cross-FM8/self sources!
        x_src_req = x_src.clone().requires_grad_(True)
        out_base = mp(
            x_src_req,
            asset_uid=uids_t,
            market_id=mkts_t,
            instrument_type=insts_t,
            avail_ts_ns=av_t,
            decision_ts_ns=dc_t,
            graph=graph,
            dest_node_states=x_dst,
            dest_state_avail_ts_ns=dav_t,
        )
        for dst_i in range(n_nodes):
            # Identify every source u forbidden from influencing dst_i (self, future, or
            # same-clock cross-partition!)
            forbidden = [
                u
                for u in range(n_nodes)
                if u == dst_i
                or src_offs[u] > dec_offs[dst_i]
                or (partitions[u] != partitions[dst_i] and src_offs[u] >= dec_offs[dst_i])
            ]
            x_mut = x_src.clone()
            for u in forbidden:
                x_mut[u] = x_mut[u] + mut_scale
            out_mut = mp(
                x_mut,
                asset_uid=uids_t,
                market_id=mkts_t,
                instrument_type=insts_t,
                avail_ts_ns=av_t,
                decision_ts_ns=dc_t,
                graph=graph,
                dest_node_states=x_dst,
                dest_state_avail_ts_ns=dav_t,
            )
            assert_zero_drift_disabled(
                out_base[dst_i].detach(), out_mut[dst_i], label=f"p0_prop_fwd_{dst_i}"
            )
            # Backward gradient zero-bleed from out[dst_i] to every forbidden source u!
            grad_src = torch.autograd.grad(out_base[dst_i].sum(), x_src_req, retain_graph=True)[0]
            for u in forbidden:
                assert float(grad_src[u].abs().max().item()) == 0.0

        # (c) Implicit Invariant: Exact 0.000e+00 permutation equivariance under dual states!
        perm = torch.tensor(
            np.random.default_rng(perm_seed).permutation(n_nodes).tolist(), dtype=torch.int64
        )
        out_perm = mp(
            x_src[perm],
            asset_uid=uids_t[perm],
            market_id=mkts_t[perm],
            instrument_type=insts_t[perm],
            avail_ts_ns=av_t[perm],
            decision_ts_ns=dc_t[perm],
            graph=graph,
            dest_node_states=x_dst[perm],
            dest_state_avail_ts_ns=dav_t[perm],
        )
        assert_zero_drift_disabled(out_base[perm].detach(), out_perm, label="p0_prop_perm")

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        year=st.integers(min_value=1926, max_value=2023),
        iv_a=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        iv_b=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        skew_a=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        skew_b=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        rv=st.one_of(
            st.none(),
            st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        ),
        runup_lo=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        runup_delta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p1_b3_1_options_era_boundary_and_exhaustion_monotonicity(
        self,
        year: int,
        iv_a: float,
        iv_b: float,
        skew_a: float,
        skew_b: float,
        rv: float | None,
        runup_lo: float,
        runup_delta: float,
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PROP_OPT")
        t_pub = _utc_ns(year, 5, 15, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + NS_PER_MINUTE
        ev = NarrativeEventRecord(
            "ev_opt",
            uid,
            MarketId.US_EQ,
            "earnings",
            t_pub,
            t_arr,
            np.array([1.0, 0.25], dtype=np.float64),
            1.5,
        )
        dec = SurpriseResidualDecomposer()

        if year < 1996:
            # Pre-1996 MUST auto-classify ERA_ABSENT, reject FRESH, and be 0-drift in IV/skew!
            with pytest.raises(ValueError, match="Pre-1996"):
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t_pub - NS_PER_DAY,
                    t_pub - NS_PER_HOUR,
                    price_runup_5d_1d=runup_lo,
                    implied_vol=iv_a,
                    vol_skew=skew_a,
                    realized_vol_20d=rv,
                    options_presence=EraTag.FRESH,
                )
            obs_a = PreEventMarketObservation(
                uid,
                MarketId.US_EQ,
                t_pub - NS_PER_DAY,
                t_pub - NS_PER_HOUR,
                price_runup_5d_1d=runup_lo,
                implied_vol=iv_a,
                vol_skew=skew_a,
                realized_vol_20d=rv,
            )
            obs_b = PreEventMarketObservation(
                uid,
                MarketId.US_EQ,
                t_pub - NS_PER_DAY,
                t_pub - NS_PER_HOUR,
                price_runup_5d_1d=runup_lo,
                implied_vol=iv_b,
                vol_skew=skew_b,
                realized_vol_20d=rv,
            )
            assert obs_a.options_presence == EraTag.ERA_ABSENT
            assert obs_a.implied_vol is None and obs_a.vol_skew == 0.0
            ra = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_a])
            rb = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_b])
            assert_zero_drift_disabled(
                ra.scalar_feature_vector(), rb.scalar_feature_vector(), label="pre1996_iv_zero"
            )
            assert ra.expected_prior.realized_vol_20d == rv
        else:
            # Post-1996 STALE_PIT MUST also ignore IV & skew with 0.000e+00 drift!
            obs_s1 = PreEventMarketObservation(
                uid,
                MarketId.US_EQ,
                t_pub - NS_PER_DAY,
                t_pub - NS_PER_HOUR,
                price_runup_5d_1d=runup_lo,
                implied_vol=iv_a,
                vol_skew=skew_a,
                realized_vol_20d=rv,
                options_presence=EraTag.STALE_PIT,
            )
            obs_s2 = PreEventMarketObservation(
                uid,
                MarketId.US_EQ,
                t_pub - NS_PER_DAY,
                t_pub - NS_PER_HOUR,
                price_runup_5d_1d=runup_lo,
                implied_vol=iv_b,
                vol_skew=skew_b,
                realized_vol_20d=rv,
                options_presence=EraTag.STALE_PIT,
            )
            rs1 = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_s1])
            rs2 = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_s2])
            assert_zero_drift_disabled(
                rs1.scalar_feature_vector(), rs2.scalar_feature_vector(), label="stale_iv_zero"
            )

        # Implicit Invariant: Exhaustion in [0.0, 1.0] and monotone non-decreasing in aligned run-up
        obs_lo = PreEventMarketObservation(
            uid,
            MarketId.US_EQ,
            t_pub - NS_PER_DAY,
            t_pub - NS_PER_HOUR,
            price_runup_5d_1d=runup_lo,
            realized_vol_20d=rv,
        )
        obs_hi = PreEventMarketObservation(
            uid,
            MarketId.US_EQ,
            t_pub - NS_PER_DAY,
            t_pub - NS_PER_HOUR,
            price_runup_5d_1d=runup_lo + runup_delta,
            realized_vol_20d=rv,
        )
        r_lo = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_lo])
        r_hi = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_hi])
        assert 0.0 <= r_lo.priced_in_exhaustion <= r_hi.priced_in_exhaustion <= 1.0

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        ticker=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=8),
        speaker=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ_", min_size=2, max_size=8),
        year=st.integers(min_value=1926, max_value=2023),
        poison_sig=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        perm_seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p1_b3_2_and_3_instrument_quarantine_and_history_order_invariance(
        self,
        ticker: str,
        speaker: str,
        year: int,
        poison_sig: float,
        perm_seed: int,
    ) -> None:
        t_pub = _utc_ns(year, 7, 15, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + NS_PER_MINUTE
        emb = np.array([0.8, -0.4, 0.5], dtype=np.float64)

        # (a) CRYPTO_SPOT vs CRYPTO_PERP same ticker + same speaker -> distinct UID + 0 bleed!
        rec_spot = from_quantmind_event(
            CausalNewsEventV15(
                source="crypto_news",
                event_id="sp_1",
                headline="spot",
                pub_ts_ns=t_pub - NS_PER_HOUR,
                arrival_ts_ns=t_pub - NS_PER_HOUR,
                market="CRYPTO",
                ticker=ticker,
                instrument_type="CRYPTO_SPOT",
            ),
            event_embedding=emb,
            actual_signal=poison_sig,
            speaker_or_issuer_key=speaker,
        )
        rec_perp = from_quantmind_event(
            CausalNewsEventV15(
                source="crypto_news",
                event_id="pp_1",
                headline="perp",
                pub_ts_ns=t_pub,
                arrival_ts_ns=t_arr,
                market="CRYPTO",
                ticker=ticker,
                instrument_type="CRYPTO_PERP",
            ),
            event_embedding=emb,
            actual_signal=1.0,
            speaker_or_issuer_key=speaker,
        )
        assert rec_spot.asset_uid == compute_event_asset_uid("CRYPTO", "CRYPTO_SPOT", ticker)
        assert rec_perp.asset_uid == compute_event_asset_uid("CRYPTO", "CRYPTO_PERP", ticker)
        assert rec_spot.asset_uid != rec_perp.asset_uid

        # (b) Unaccredited tickerless scraper -> QUARANTINED_AMBIGUOUS -> rejected & 0 bleed!
        rec_quar = from_quantmind_event(
            CausalNewsEventV15(
                source="us_fnspid",
                event_id="q_1",
                headline="rumor",
                pub_ts_ns=t_pub - NS_PER_HOUR,
                arrival_ts_ns=t_pub - NS_PER_HOUR,
                market="US",
                ticker="",
            ),
            event_embedding=emb,
            actual_signal=poison_sig,
            speaker_or_issuer_key=speaker,
        )
        rec_macro = from_quantmind_event(
            CausalNewsEventV15(
                source="us_fomc",
                event_id="m_1",
                headline="fomc",
                pub_ts_ns=t_pub,
                arrival_ts_ns=t_arr,
                market="US",
                ticker="",
                is_macro=True,
            ),
            event_embedding=emb,
            actual_signal=1.0,
            speaker_or_issuer_key=speaker,
        )
        dec = SurpriseResidualDecomposer()
        with pytest.raises(QuarantinedEventError):
            dec.decompose_event(rec_quar, decision_ts_ns=t_dec)

        r_perp_0 = dec.decompose_event(rec_perp, decision_ts_ns=t_dec, history_events=[])
        r_perp_1 = dec.decompose_event(
            rec_perp, decision_ts_ns=t_dec, history_events=[rec_spot, rec_quar]
        )
        assert r_perp_1.expected_prior.n_prior_events_used == 0
        assert_zero_drift_disabled(
            r_perp_0.scalar_feature_vector(), r_perp_1.scalar_feature_vector(), label="prop_inst"
        )

        r_mac_0 = dec.decompose_event(rec_macro, decision_ts_ns=t_dec, history_events=[])
        r_mac_1 = dec.decompose_event(
            rec_macro, decision_ts_ns=t_dec, history_events=[rec_quar, rec_spot]
        )
        assert r_mac_1.expected_prior.n_prior_events_used == 0
        assert_zero_drift_disabled(
            r_mac_0.scalar_feature_vector(), r_mac_1.scalar_feature_vector(), label="prop_quar"
        )

        # (c) Implicit Invariant: Prior history permutation invariance (exact 0.000e+00 drift)!
        hist = [
            NarrativeEventRecord(
                f"h_{k}",
                rec_perp.asset_uid,
                MarketId.CRYPTO_24X7,
                "news",
                t_pub - (k + 1) * NS_PER_DAY,
                t_pub - (k + 1) * NS_PER_DAY + NS_PER_MINUTE,
                emb * (k + 1),
                float(k - 1),
                speaker_or_issuer_key=speaker,
                instrument_type=InstrumentType.CRYPTO_PERP,
            )
            for k in range(4)
        ]
        perm = np.random.default_rng(perm_seed).permutation(len(hist)).tolist()
        ra = dec.decompose_event(rec_perp, decision_ts_ns=t_dec, history_events=hist)
        rb = dec.decompose_event(
            rec_perp, decision_ts_ns=t_dec, history_events=[hist[i] for i in perm]
        )
        assert_zero_drift_disabled(
            ra.narrative_surprise_embedding, rb.narrative_surprise_embedding, label="hist_perm_emb"
        )
        assert_zero_drift_disabled(
            ra.scalar_feature_vector(), rb.scalar_feature_vector(), label="hist_perm_sca"
        )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        uid_val=st.integers(min_value=1, max_value=(1 << 60)),
        p_idx_a=st.integers(min_value=0, max_value=4),
        p_idx_b=st.integers(min_value=0, max_value=4),
    )
    def test_prop_p1_b3_4_uid_fm8_bijection_universal(
        self, uid_val: int, p_idx_a: int, p_idx_b: int
    ) -> None:
        legal_parts = [
            (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            (MarketId.US_EQ, InstrumentType.INDEX_ETF_HEDGE),
            (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
            (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
            (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP),
        ]
        if p_idx_a == p_idx_b:
            return
        m_a, i_a = legal_parts[p_idx_a]
        m_b, i_b = legal_parts[p_idx_b]
        t0 = _utc_ns(2023, 5, 1, 14, 0)

        gr = DynamicEconomicGraphV15()
        gr.add_macro_exposure(MacroFactorExposureRecord(uid_val, m_a, i_a, "DXY", 0.5, t0))
        with pytest.raises(FM8IsolationViolationError):
            gr.add_macro_exposure(MacroFactorExposureRecord(uid_val, m_b, i_b, "HY_OAS", 0.5, t0))
        with pytest.raises(FM8IsolationViolationError):
            gr.build_causal_snapshot([GraphNodeState(uid_val, m_b, i_b, t0, t0, 1.0)])

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_rows=st.integers(min_value=12, max_value=68),
        dt_ns=st.integers(min_value=10, max_value=10_000),
        extra_lag_ns=st.integers(min_value=1, max_value=10_000),
        use_skew=st.booleans(),
        year=st.integers(min_value=1950, max_value=2023),
    )
    def test_prop_p1_b3_5_staggered_reverse_clock_always_zero_lead_lag(
        self, n_rows: int, dt_ns: int, extra_lag_ns: int, use_skew: bool, year: int
    ) -> None:
        u_s = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PROP_S")
        u_d = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PROP_D")
        base_ns = _utc_ns(year, 3, 1, 14, 30)
        idx = np.arange(n_rows, dtype=np.int64)
        # src_ts[i] >= dst_ts[i + 1] ALWAYS!
        dst_ts = base_ns + idx * dt_ns
        src_ts = base_ns + idx * dt_ns + dt_ns + extra_lag_ns
        src_r = np.sin(np.arange(n_rows, dtype=np.float64) * 1.1)
        dst_r = np.zeros(n_rows, dtype=np.float64)
        dst_r[1:] = src_r[:-1]

        panel = StatisticalBarPanel(
            bar_avail_ts_ns=np.column_stack([src_ts, dst_ts]),
            returns=np.column_stack([src_r, dst_r]),
            asset_uids=np.array([u_s, u_d], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array(
                [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
                dtype=np.int64,
            ),
        )
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer2_contemp_weight=0.0,
                layer2_lag_weight=1.0,
                layer2_lags=(1,),
                layer2_use_skew_symmetric_lead_lag=use_skew,
            )
        )
        gr.set_statistical_panel(panel)
        t_cut = int(src_ts[-1]) + 100
        snap = gr.build_causal_snapshot(
            [
                GraphNodeState(u_s, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_cut, t_cut),
                GraphNodeState(u_d, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_cut, t_cut),
            ]
        )
        assert len(snap.neighbors_by_dst[u_d]) == 0
        assert len(snap.neighbors_by_dst[u_s]) == 0

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        u64_val=st.integers(min_value=(1 << 63), max_value=(1 << 64) - 1),
        t_early_y=st.integers(min_value=1926, max_value=1969),
        t_late_y=st.integers(min_value=1970, max_value=2023),
    )
    def test_prop_p1_b3_6_unsigned_rejected_and_wide_signed_monotonic(
        self, u64_val: int, t_early_y: int, t_late_y: int
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PROP_CLK")
        with pytest.raises(TypeError, match="signed integer dtype"):
            StatisticalBarPanel(
                bar_avail_ts_ns=np.array([np.uint64(u64_val)], dtype=np.uint64),
                returns=np.array([[0.01]], dtype=np.float64),
                asset_uids=np.array([uid], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )
        t_e = _utc_ns(t_early_y, 1, 2, 0, 0)
        t_l = _utc_ns(t_late_y, 12, 1, 0, 0)
        assert t_e < 0 < t_l
        ok_panel = StatisticalBarPanel(
            bar_avail_ts_ns=np.array([t_e, t_l], dtype=np.int64),
            returns=np.array([[0.01], [-0.01]], dtype=np.float64),
            asset_uids=np.array([uid], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        )
        assert int(ok_panel.bar_avail_ts_ns[0, 0]) == t_e
        with pytest.raises(ValueError, match="monotonically non-decreasing"):
            StatisticalBarPanel(
                bar_avail_ts_ns=np.array([t_l, t_e], dtype=np.int64),
                returns=np.array([[0.01], [-0.01]], dtype=np.float64),
                asset_uids=np.array([uid], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_valid=st.integers(min_value=0, max_value=4),
        n_pad=st.integers(min_value=1, max_value=3),
        perm_seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p1_b3_7_padded_nan_inf_zero_fwd_and_bwd_contamination(
        self, n_valid: int, n_pad: int, perm_seed: int
    ) -> None:
        t_fil = _utc_ns(2023, 3, 1, 10, 0)
        t_dec = _utc_ns(2023, 6, 15, 14, 30)
        v_uids = [
            _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"PADP_{i}")
            for i in range(n_valid)
        ]
        gr = DynamicEconomicGraphV15()
        for i in range(n_valid):
            for j in range(n_valid):
                if i != j:
                    gr.add_fundamental_edge(FundamentalEdgeRecord(v_uids[i], v_uids[j], t_fil, 0.8))

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, init_seed=31)
        )
        with torch.no_grad():
            mp.w_out.weight.copy_(torch.eye(8) * 0.2)

        n_tot = n_valid + n_pad
        g = torch.Generator().manual_seed(perm_seed + 5)
        x_valid = torch.randn((n_valid, 8), generator=g, dtype=torch.float32)
        x_bad = torch.full((n_pad, 8), float("nan"), dtype=torch.float32)
        if n_pad >= 2:
            x_bad[1] = float("inf")
        if n_pad >= 3:
            x_bad[2] = float("-inf")

        perm = np.random.default_rng(perm_seed).permutation(n_tot).tolist()
        x_all = torch.cat([x_valid, x_bad], dim=0)[perm].clone().requires_grad_(True)
        uids_all = torch.tensor(v_uids + [PADDING_ASSET_UID] * n_pad, dtype=torch.int64)[perm]
        mkts_all = torch.tensor([int(MarketId.US_EQ)] * n_valid + [0] * n_pad, dtype=torch.int64)[
            perm
        ]
        insts_all = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US)] * n_valid + [0] * n_pad, dtype=torch.int64
        )[perm]
        ts_all = torch.tensor([t_dec] * n_valid + [INT64_MIN] * n_pad, dtype=torch.int64)[perm]

        # Also pass explicit all-True node_valid to prove PADDING_ASSET_UID NEVER reactivates!
        out_all = mp(
            x_all,
            asset_uid=uids_all,
            market_id=mkts_all,
            instrument_type=insts_all,
            avail_ts_ns=ts_all,
            decision_ts_ns=ts_all,
            graph=gr,
            node_valid=torch.ones((n_tot,), dtype=torch.bool),
        )
        assert bool(torch.isfinite(out_all).all().item())
        pad_mask = uids_all == PADDING_ASSET_UID
        assert bool((out_all[pad_mask] == 0.0).all().item())

        # Unconditional backward test (INCLUDING n_valid == 0 all-masked NaN/Inf batches!)
        out_all.sum().backward()
        assert x_all.grad is not None and bool(torch.isfinite(x_all.grad).all().item())
        assert bool((x_all.grad[pad_mask] == 0.0).all().item())

        if n_valid > 0:
            # Active rows MUST match unpadded run to exact 0.000e+00!
            out_clean = mp(
                x_valid,
                asset_uid=torch.tensor(v_uids, dtype=torch.int64),
                market_id=torch.full((n_valid,), int(MarketId.US_EQ), dtype=torch.int64),
                instrument_type=torch.full(
                    (n_valid,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                avail_ts_ns=torch.full((n_valid,), t_dec, dtype=torch.int64),
                decision_ts_ns=torch.full((n_valid,), t_dec, dtype=torch.int64),
                graph=gr,
            )
            inv_perm = {orig_i: new_i for new_i, orig_i in enumerate(perm)}
            reindexed = torch.stack([out_all[inv_perm[i]].detach() for i in range(n_valid)], dim=0)
            assert_zero_drift_disabled(out_clean, reindexed, label="prop_pad_exact")

    @settings(max_examples=30, derandomize=True, deadline=None, database=None)
    @given(
        dim=st.integers(min_value=2, max_value=12),
        exp_e=st.integers(min_value=-290, max_value=290),
        exp_p=st.integers(min_value=-290, max_value=290),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p1_b3_8_dgks_300_order_scale_and_pythagorean_conservation(
        self, dim: int, exp_e: int, exp_p: int, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        e_base = rng.standard_normal(dim)
        p_base = rng.standard_normal(dim)
        if np.linalg.norm(e_base) < 1e-6:
            e_base[0] = 1.0
        if np.linalg.norm(p_base) < 1e-6:
            p_base[0] = 1.0
        e_vec = e_base * (10.0**exp_e)
        p_vec = p_base * (10.0**exp_p)

        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PROP_DGKS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        prior_ev = NarrativeEventRecord(
            "p_sc",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub - NS_PER_HOUR,
            t_pub - NS_PER_HOUR,
            p_vec,
            1.0,
        )
        tgt_ev = NarrativeEventRecord("t_sc", uid, MarketId.US_EQ, "news", t_pub, t_pub, e_vec, 1.0)
        res = SurpriseResidualDecomposer().decompose_event(
            tgt_ev, decision_ts_ns=t_pub, history_events=[prior_ev]
        )
        # Rescale independently so ||e_u|| and ||p_u|| never overflow/underflow in check
        e_scale = float(np.max(np.abs(e_vec)))
        p_scale = float(np.max(np.abs(p_vec)))
        r_u = res.narrative_surprise_embedding / e_scale
        pr_u = res.projected_embedding / e_scale
        e_u = e_vec / e_scale
        p_u = res.expected_prior.expected_embedding / p_scale

        rel_orth = abs(float(np.dot(r_u, p_u))) / (
            float(np.linalg.norm(e_u)) * float(np.linalg.norm(p_u))
        )
        assert rel_orth <= 1e-14
        # Decomposition identity: projected + residual == event_emb
        assert float(np.linalg.norm((pr_u + r_u) - e_u)) <= 1e-13 * float(np.linalg.norm(e_u))
        # Implicit Invariant: Pythagorean conservation novelty^2 + cosine^2 == 1.0!
        pyth = res.embedding_novelty_ratio**2 + res.cosine_alignment_with_prior**2
        assert abs(pyth - 1.0) <= 1e-13

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        t_obs=st.integers(min_value=4, max_value=24),
        n_act=st.integers(min_value=0, max_value=4),
        n_const=st.integers(min_value=0, max_value=3),
        log_w=st.floats(min_value=-200.0, max_value=308.0, allow_nan=False, allow_infinity=False),
        age1_hl=st.floats(min_value=0.0, max_value=800.0, allow_nan=False, allow_infinity=False),
        age2_hl=st.floats(min_value=0.0, max_value=800.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p2_b3_1_and_2_rmt_affine_invariance_and_logspace_decay_semigroup(
        self,
        t_obs: int,
        n_act: int,
        n_const: int,
        log_w: float,
        age1_hl: float,
        age2_hl: float,
        seed: int,
    ) -> None:
        # (a) P2-B3-1 + Implicit Invariant: RMT q_ratio (incl. n_tot == 1!), symmetry, unit diag
        n_tot = n_act + n_const
        if n_tot >= 1:
            rng = np.random.default_rng(seed)
            cols = []
            for _ in range(n_act):
                v = rng.standard_normal(t_obs)
                if float(np.std(v)) < 1e-6:
                    v = np.linspace(-1.0, 1.0, t_obs)
                cols.append(v)
            for c_i in range(n_const):
                cols.append(np.full(t_obs, float(c_i) * 0.1 + 0.05, dtype=np.float64))
            x_mat = np.column_stack(cols)
            c1, d1 = rmt_marchenko_pastur_denoise_corr_fp64(x_mat)
            assert d1.n_assets_active == n_act
            assert d1.wishart_df == t_obs - 1
            assert d1.q_ratio == pytest.approx(float(n_act) / float(t_obs - 1), abs=1e-15)
            assert np.allclose(c1, c1.T, atol=0.0, rtol=0.0)
            assert np.allclose(np.diag(c1), 1.0, atol=0.0, rtol=0.0)
            if n_const > 0:
                assert float(np.max(np.abs(c1[:, n_act:] - np.eye(n_tot)[:, n_act:]))) == 0.0

            # Positive scale + shift invariance on active columns!
            scales = np.ones(n_tot, dtype=np.float64)
            shifts = np.zeros(n_tot, dtype=np.float64)
            if n_act > 0:
                scales[:n_act] = np.power(10.0, rng.uniform(-6.0, 6.0, size=n_act))
                shifts[:n_act] = rng.uniform(-1e4, 1e4, size=n_act)
            c2, _ = rmt_marchenko_pastur_denoise_corr_fp64(
                x_mat * scales[None, :] + shifts[None, :]
            )
            assert np.allclose(c1, c2, atol=1e-11, rtol=1e-11)

        # (b) P2-B3-2 + NEW-P2-B3-3: Log-space staleness exactness (abs=0.0!) & monotonicity!
        base_w = 10.0**log_w
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DEC_P0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DEC_P1")
        t_fil = _utc_ns(2015, 1, 1, 0, 0)
        gr = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(edge_eps=0.0))
        gr.add_fundamental_edge(
            FundamentalEdgeRecord(u0, u1, t_fil, base_weight=base_w, half_life_days=1.0)
        )
        t1 = t_fil + int(round(age1_hl * NS_PER_DAY))
        t2 = t1 + int(round(age2_hl * NS_PER_DAY))
        s1 = gr.build_causal_snapshot(
            [
                GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t1, t1),
                GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t1, t1),
            ]
        )
        s2 = gr.build_causal_snapshot(
            [
                GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t2, t2),
                GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t2, t2),
            ]
        )
        w1 = s1.neighbors_by_dst[u1][0].weight if s1.neighbors_by_dst[u1] else 0.0
        w2 = s2.neighbors_by_dst[u1][0].weight if s2.neighbors_by_dst[u1] else 0.0
        assert w2 <= w1
        dt2_days = float(t2 - t_fil) / float(NS_PER_DAY)
        log_expected = math.log(base_w) - math.log(2.0) * dt2_days
        if log_expected < -745.1332191019412:
            assert w2 == 0.0
        else:
            assert w2 == pytest.approx(math.exp(log_expected), rel=1e-11, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        m_bars=st.integers(min_value=2, max_value=6),
        perm_seed=st.integers(min_value=0, max_value=10_000),
        w1_a=st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
        w_other=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p2_b3_3_4_5_fuser_bar_perm_simplex_and_edge_ranking_modes(
        self, m_bars: int, perm_seed: int, w1_a: float, w_other: float
    ) -> None:
        # (a) P2-B3-3 & P2-B3-4: Fuser bar-order permutation invariance, simplex conservation,
        #     diagnostics alignment, and future 1e300 FP64 bar immunity (fwd + bwd)!
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=8, surprise_dim=4, scalar_dim=4, micro_dim=5, n_heads=2, init_seed=81
            )
        )
        with torch.no_grad():
            fuser.w_out.weight.copy_(torch.eye(8) * 0.2)

        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        rng = np.random.default_rng(perm_seed)
        # Mix pre-arrival, causal, and post-decision bars
        bar_offsets_m = rng.integers(-2, 9, size=m_bars).tolist()
        bar_offsets_m[0] = 2  # Guarantee >= 1 causal bar
        bar_offsets_m[1] = 8  # Guarantee >= 1 post-decision future bar
        b_ts = torch.tensor(
            [[t_arr + off * NS_PER_MINUTE for off in bar_offsets_m]], dtype=torch.int64
        )
        h_idx = torch.tensor([rng.integers(0, 3, size=m_bars).tolist()], dtype=torch.int64)

        g = torch.Generator().manual_seed(perm_seed + 3)
        h = torch.randn((1, 8), generator=g, dtype=torch.float64)
        se = torch.randn((1, 4), generator=g, dtype=torch.float64)
        ss = torch.randn((1, 4), generator=g, dtype=torch.float64)
        mb = torch.randn((1, m_bars, 5), generator=g, dtype=torch.float64)
        pub_t = torch.tensor([t_pub], dtype=torch.int64)
        arr_t = torch.tensor([t_arr], dtype=torch.int64)
        dec_t = torch.tensor([t_dec], dtype=torch.int64)

        out_a, diag_a = fuser(
            h,
            se,
            ss,
            mb,
            b_ts,
            pub_ts_ns=pub_t,
            arrival_ts_ns=arr_t,
            decision_ts_ns=dec_t,
            bar_horizon_idx=h_idx,
            return_diagnostics=True,
        )
        perm = torch.tensor(rng.permutation(m_bars).tolist(), dtype=torch.int64)
        out_b, diag_b = fuser(
            h,
            se,
            ss,
            mb[:, perm, :],
            b_ts[:, perm],
            pub_ts_ns=pub_t,
            arrival_ts_ns=arr_t,
            decision_ts_ns=dec_t,
            bar_horizon_idx=h_idx[:, perm],
            return_diagnostics=True,
        )
        # Exact 0.000e+00 bar permutation invariance!
        assert_zero_drift_disabled(out_a, out_b, label="prop_bar_perm")
        assert diag_a.causal_bar_mask is not None and diag_a.attention_weights_fp64 is not None
        assert diag_b.causal_bar_mask is not None and diag_b.attention_weights_fp64 is not None
        # Exact alignment of mask & attention under permutation + probability simplex!
        assert torch.equal(diag_a.causal_bar_mask[:, perm], diag_b.causal_bar_mask)
        assert_zero_drift_disabled(
            diag_a.attention_weights_fp64[:, :, perm],
            diag_b.attention_weights_fp64,
            label="prop_attn_perm",
        )
        invalid_m = ~diag_a.causal_bar_mask[0]
        assert float(diag_a.attention_weights_fp64[0, :, invalid_m].abs().max().item()) == 0.0
        assert torch.allclose(
            diag_a.attention_weights_fp64[0].sum(dim=-1),
            torch.ones(2, dtype=torch.float64),
            atol=1e-14,
        )

        # Future 1e300 FP64 bar MUST yield 0.000e+00 fwd drift AND exact 0.0 bwd grad!
        mb_huge_fut = mb.clone()
        mb_huge_fut[0, 1, :] = 1e300  # slot 1 is guaranteed post-decision!
        mb_huge_fut.requires_grad_(True)
        out_fut = fuser(
            h,
            se,
            ss,
            mb_huge_fut,
            b_ts,
            pub_ts_ns=pub_t,
            arrival_ts_ns=arr_t,
            decision_ts_ns=dec_t,
            bar_horizon_idx=h_idx,
        )
        assert_zero_drift_disabled(out_a, out_fut.detach(), label="prop_fut_1e300")
        out_fut.sum().backward()
        assert mb_huge_fut.grad is not None and bool(torch.isfinite(mb_huge_fut.grad).all().item())
        assert float(mb_huge_fut.grad[0, 1, :].abs().max().item()) == 0.0

        # (b) P2-B3-5: Offsetting (+w1_a, -w1_a) NEVER evicts +w_other under abs_net_signed!
        u_c = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_C")
        u_o = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_O")
        u_t = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_T")
        nds = [
            GraphNodeState(u_c, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_pub, t_pub),
            GraphNodeState(u_o, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_pub, t_pub),
            GraphNodeState(u_t, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_pub, t_pub),
        ]
        gr_net2 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0,
                layer3_weight=1.0,
                macro_base_coupling=w1_a,
                max_neighbors=1,
                edge_ranking_mode="abs_net_signed",
            )
        )
        gr_net2.add_fundamental_edge(FundamentalEdgeRecord(u_c, u_t, t_pub, w1_a, sign=1.0))
        gr_net2.add_macro_exposure(
            MacroFactorExposureRecord(
                u_c, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t_pub
            )
        )
        gr_net2.add_macro_exposure(
            MacroFactorExposureRecord(
                u_t, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", -1.0, t_pub
            )
        )
        gr_net2.add_fundamental_edge(FundamentalEdgeRecord(u_o, u_t, t_pub, w_other, sign=1.0))
        snap_net = gr_net2.build_causal_snapshot(nds)
        assert snap_net.neighbors_by_dst[u_t][0].src_asset_uid == u_o
        assert snap_net.neighbors_by_dst[u_t][0].weight == pytest.approx(w_other, abs=1e-14)


# ===========================================================================
# PASS 2B AUDIT REMEDIATION SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 12 ITEMS)
# ===========================================================================


class TestPass2BAuditClosures:
    """Exact Astra Pass 2B witnesses + deterministic Hypothesis property closures."""

    def test_p0_b3_1_disabled_path_blocks_future_dest_and_preserves_causal_identity(self) -> None:
        uid_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "NVDA")
        t_us_1425 = _utc_ns(2023, 6, 15, 14, 25)
        t_us_1430 = _utc_ns(2023, 6, 15, 14, 30)
        t_us_2100 = _utc_ns(2023, 6, 15, 21, 0)

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, max_neighbors=4, enabled=False)
        )
        gr = DynamicEconomicGraphV15()
        x_future = torch.full((1, 8), 1e6, dtype=torch.float32)
        x_causal = torch.zeros((1, 8), dtype=torch.float32)
        uids = torch.tensor([uid_us], dtype=torch.int64)
        mkts = torch.tensor([int(MarketId.US_EQ)], dtype=torch.int64)
        insts = torch.tensor([int(InstrumentType.SINGLE_STOCK_US)], dtype=torch.int64)

        # Exact Astra witness: 1 active US row, omitted dest args, 21:00Z > 14:30Z, enabled=False!
        with pytest.raises(ReverseTimeEdgeError):
            mp(
                x_future,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                avail_ts_ns=torch.tensor([t_us_2100], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_us_1430], dtype=torch.int64),
                graph=gr,
                enabled=False,
            )

        # With valid causal destination state (14:25Z <= 14:30Z), enabled=False returns
        # bit-exact causal identity (0.000e+00 drift under +1e6 mutation of 21:00Z state!)
        out_0 = mp(
            torch.zeros((1, 8), dtype=torch.float32),
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=torch.tensor([t_us_2100], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_us_1430], dtype=torch.int64),
            graph=gr,
            dest_node_states=x_causal,
            dest_state_avail_ts_ns=torch.tensor([t_us_1425], dtype=torch.int64),
            enabled=False,
        )
        out_1 = mp(
            x_future,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=torch.tensor([t_us_2100], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_us_1430], dtype=torch.int64),
            graph=gr,
            dest_node_states=x_causal,
            dest_state_avail_ts_ns=torch.tensor([t_us_1425], dtype=torch.int64),
            enabled=False,
        )
        assert_zero_drift_disabled(x_causal, out_0, label="p0_dis_id")
        assert_zero_drift_disabled(out_0, out_1, label="p0_dis_mut_zero")

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        ticker=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=8),
    )
    def test_prop_p1_b3_2_all_instrument_aliases_match_canonical_tier_a_uid(
        self, ticker: str
    ) -> None:
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        emb = np.array([1.0, 0.0], dtype=np.float64)

        # Crypto spot & perp aliases MUST match canonical Tier A UIDs and stay distinct!
        spot_canon = compute_event_asset_uid("CRYPTO_24X7", "CRYPTO_SPOT", ticker)
        perp_canon = compute_event_asset_uid("CRYPTO_24X7", "CRYPTO_PERP", ticker)
        assert spot_canon != perp_canon

        for alias in ("CRYPTO_SPOT", "SPOT"):
            rec = from_quantmind_event(
                CausalNewsEventV15(
                    source="crypto_news",
                    event_id=f"s_{alias}",
                    headline="spot",
                    pub_ts_ns=t_pub,
                    arrival_ts_ns=t_pub,
                    market="CRYPTO",
                    ticker=ticker,
                    instrument_type=alias,
                ),
                event_embedding=emb,
                actual_signal=1.0,
            )
            assert rec.instrument_type == InstrumentType.CRYPTO_SPOT
            assert rec.asset_uid == spot_canon

        for alias in ("CRYPTO_PERP", "PERP", "UM_PERP"):
            rec = from_quantmind_event(
                CausalNewsEventV15(
                    source="crypto_news",
                    event_id=f"p_{alias}",
                    headline="perp",
                    pub_ts_ns=t_pub,
                    arrival_ts_ns=t_pub,
                    market="CRYPTO",
                    ticker=ticker,
                    instrument_type=alias,
                ),
                event_embedding=emb,
                actual_signal=1.0,
            )
            assert rec.instrument_type == InstrumentType.CRYPTO_PERP
            assert rec.asset_uid == perp_canon

        # US equity / ETF / Future aliases match canonical Tier A UIDs!
        us_eq_canon = compute_event_asset_uid("US_EQ", "SINGLE_STOCK_US", ticker)
        us_etf_canon = compute_event_asset_uid("US_EQ", "INDEX_ETF_HEDGE", ticker)
        us_fut_canon = compute_event_asset_uid("US_EQ", "INDEX_FUTURE_HEDGE", ticker)
        for alias, exp_inst, exp_uid in (
            ("EQUITY_CS", InstrumentType.SINGLE_STOCK_US, us_eq_canon),
            ("SINGLE_STOCK_US", InstrumentType.SINGLE_STOCK_US, us_eq_canon),
            ("STOCK_US", InstrumentType.SINGLE_STOCK_US, us_eq_canon),
            ("ETF", InstrumentType.INDEX_ETF_HEDGE, us_etf_canon),
            ("US_ETF", InstrumentType.INDEX_ETF_HEDGE, us_etf_canon),
            ("INDEX_ETF_HEDGE", InstrumentType.INDEX_ETF_HEDGE, us_etf_canon),
            ("FUTURE", InstrumentType.INDEX_FUTURE_HEDGE, us_fut_canon),
            ("INDEX_FUTURE_HEDGE", InstrumentType.INDEX_FUTURE_HEDGE, us_fut_canon),
        ):
            rec = from_quantmind_event(
                CausalNewsEventV15(
                    source="us_sec_8k",
                    event_id=f"u_{alias}",
                    headline="us",
                    pub_ts_ns=t_pub,
                    arrival_ts_ns=t_pub,
                    market="US",
                    ticker=ticker,
                    instrument_type=alias,
                ),
                event_embedding=emb,
                actual_signal=1.0,
            )
            assert rec.instrument_type == exp_inst
            assert rec.asset_uid == exp_uid

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        frac_ts=st.floats(min_value=10.1, max_value=1e15, allow_nan=False, allow_infinity=False),
        td_days=st.integers(min_value=1, max_value=10_000),
        td_unit=st.sampled_from(["D", "s", "ms", "us", "ns"]),
    )
    def test_prop_p1_b3_6_reject_timedelta64_datetime64_and_fractional_clocks(
        self, frac_ts: float, td_days: int, td_unit: str
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "TD_TEST")
        # NumPy timedelta64 inherits from SignedInteger — MUST be rejected!
        td_arr = np.array([td_days, td_days + 1], dtype=f"timedelta64[{td_unit}]")
        with pytest.raises(TypeError, match="real signed integer dtype"):
            StatisticalBarPanel(
                bar_avail_ts_ns=td_arr,
                returns=np.zeros((2, 1), dtype=np.float64),
                asset_uids=np.array([uid], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )
        dt_arr = np.array(["2023-01-01", "2023-01-02"], dtype="datetime64[ns]")
        with pytest.raises(TypeError, match="real signed integer dtype"):
            StatisticalBarPanel(
                bar_avail_ts_ns=dt_arr,
                returns=np.zeros((2, 1), dtype=np.float64),
                asset_uids=np.array([uid], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )
        # Fractional float clocks (e.g. pub=arrival=100.9) MUST raise BEFORE int() truncation!
        bad_ev = CausalNewsEventV15(
            source="us_sec_8k",
            event_id="frac_ev",
            headline="frac",
            pub_ts_ns=frac_ts,  # type: ignore[arg-type]
            arrival_ts_ns=frac_ts,  # type: ignore[arg-type]
            market="US",
            ticker="AAPL",
        )
        with pytest.raises(TypeError):
            from_quantmind_event(
                bad_ev, event_embedding=np.array([1.0], dtype=np.float64), actual_signal=1.0
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        e_choice=st.sampled_from(
            [
                (1.0, 0.0),
                (1.5e308, 1.5e308),
                (2.0**-1074, 2.0**-1074),
                (1e-300, -2e-300),
            ]
        ),
        p_choice=st.sampled_from(
            [
                (2.0**-1074, 2.0**-1074),
                (1.0, 0.0),
                (1.5e308, 1.5e308),
                (300.0, 400.0),
            ]
        ),
    )
    def test_prop_p1_b3_8_dgks_subnormal_and_near_dbl_max_exact_witnesses(
        self, e_choice: tuple[float, float], p_choice: tuple[float, float]
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DGKS_EXT")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        e_vec = np.array(e_choice, dtype=np.float64)
        p_vec = np.array(p_choice, dtype=np.float64)

        prior_ev = NarrativeEventRecord(
            "p_ext",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub - NS_PER_HOUR,
            t_pub - NS_PER_HOUR,
            p_vec,
            1.0,
        )
        tgt_ev = NarrativeEventRecord(
            "t_ext", uid, MarketId.US_EQ, "news", t_pub, t_pub, e_vec, 1.0
        )
        if e_choice == (2.0**-1074, 2.0**-1074) and p_choice == (300.0, 400.0):
            with pytest.raises(UnrepresentableOrthogonalizationError):
                SurpriseResidualDecomposer().decompose_event(
                    tgt_ev, decision_ts_ns=t_pub, history_events=[prior_ev]
                )
            return

        res = SurpriseResidualDecomposer().decompose_event(
            tgt_ev, decision_ts_ns=t_pub, history_events=[prior_ev]
        )
        assert bool(np.isfinite(res.narrative_surprise_embedding).all())
        assert bool(np.isfinite(res.projected_embedding).all())

        # Verify relative orthogonality strictly in max-component coordinates!
        e_m = e_vec / float(np.max(np.abs(e_vec)))
        p_m = p_vec / float(np.max(np.abs(p_vec)))
        r_m = res.narrative_surprise_embedding / float(np.max(np.abs(e_vec)))
        pr_m = res.projected_embedding / float(np.max(np.abs(e_vec)))
        rel_orth = abs(float(np.dot(r_m, p_m))) / (
            float(np.linalg.norm(e_m)) * float(np.linalg.norm(p_m))
        )
        assert rel_orth <= 1e-14
        assert float(np.linalg.norm((pr_m + r_m) - e_m)) <= 1e-13 * float(np.linalg.norm(e_m))

        # Exact Astra subnormal witness: e=[1,0], p=[2^-1074, 2^-1074] -> r=[0.5, -0.5]!
        if e_choice == (1.0, 0.0) and p_choice == (2.0**-1074, 2.0**-1074):
            assert np.allclose(res.narrative_surprise_embedding, [0.5, -0.5], atol=1e-14)
        # Exact Astra DBL_MAX witness: e=[1.5e308, 1.5e308], p=[1,0] -> proj=[1.5e308,0]!
        if e_choice == (1.5e308, 1.5e308) and p_choice == (1.0, 0.0):
            assert np.allclose(res.projected_embedding, [1.5e308, 0.0], rtol=1e-14, atol=0.0)
            assert np.allclose(
                res.narrative_surprise_embedding, [0.0, 1.5e308], rtol=1e-14, atol=0.0
            )

    @settings(max_examples=15, derandomize=True, deadline=None, database=None)
    @given(
        mag=st.floats(min_value=1.8e38, max_value=3.0e38, allow_nan=False, allow_infinity=False),
    )
    def test_prop_new_p1_b3_1_fp32_projection_overflow_rejected_before_rmsnorm(
        self, mag: float
    ) -> None:
        # Exact Astra witness: two finite FP32 microbar features (~2e38) + two unit weights ->
        # projection overflows to +inf; MUST raise ValueError (NEVER emit NaN even at W_out=0!)
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=4, surprise_dim=2, scalar_dim=2, micro_dim=3, n_heads=2
            )
        )
        with torch.no_grad():
            fuser.micro_proj.weight.zero_()
            fuser.micro_proj.weight[0, 0] = 1.0
            fuser.micro_proj.weight[0, 1] = 1.0
            fuser.w_out.weight.zero_()

        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        mb_ovf = torch.tensor([[[mag, mag, 0.0]]], dtype=torch.float32)
        with pytest.raises(ValueError, match="overflowed finite range"):
            fuser(
                torch.zeros((1, 4), dtype=torch.float32),
                torch.zeros((1, 2), dtype=torch.float32),
                torch.zeros((1, 2), dtype=torch.float32),
                mb_ovf,
                torch.tensor([[t_ok]], dtype=torch.int64),
                pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            )
        # Same 2e38 values on a FUTURE (non-causal) bar stay finite with 0.000e+00 drift!
        out_fut = fuser(
            torch.zeros((1, 4), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            mb_ovf,
            torch.tensor([[t_ok + NS_PER_MINUTE]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
        )
        assert bool(torch.isfinite(out_fut).all().item())

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        iv_val=st.floats(min_value=0.1, max_value=1.5, allow_nan=False, allow_infinity=False),
        rv_val=st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
    )
    def test_prop_new_p1_b3_2_conflicting_same_clock_obs_rejected_in_both_orders(
        self, iv_val: float, rv_val: float
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CONF_OBS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        t_arr = t_pub + NS_PER_MINUTE
        t_dec = t_arr + NS_PER_MINUTE
        ev = NarrativeEventRecord(
            "ev_conf",
            uid,
            MarketId.US_EQ,
            "earnings",
            t_pub,
            t_arr,
            np.array([1.0, 0.0], dtype=np.float64),
            1.0,
        )
        obs_none = PreEventMarketObservation(
            uid,
            MarketId.US_EQ,
            t_pub - NS_PER_DAY,
            t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.0,
            implied_vol=iv_val,
            realized_vol_20d=None,
            options_presence=EraTag.FRESH,
        )
        obs_rv = PreEventMarketObservation(
            uid,
            MarketId.US_EQ,
            t_pub - NS_PER_DAY,
            t_pub - NS_PER_HOUR,
            price_runup_5d_1d=0.0,
            implied_vol=iv_val,
            realized_vol_20d=rv_val,
            options_presence=EraTag.FRESH,
        )
        dec = SurpriseResidualDecomposer()
        # Both input permutations of conflicting same-clock observations MUST fail closed!
        for pair in ([obs_none, obs_rv], [obs_rv, obs_none]):
            with pytest.raises(ValueError, match="Conflicting PreEventMarketObservation"):
                dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=pair)
        # Identical duplicates deduplicate idempotently!
        r_single = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_rv])
        r_dup = dec.decompose_event(ev, decision_ts_ns=t_dec, pre_event_market_obs=[obs_rv, obs_rv])
        assert_zero_drift_disabled(
            r_single.scalar_feature_vector(), r_dup.scalar_feature_vector(), label="dup_obs_idem"
        )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        t_obs=st.integers(min_value=4, max_value=20),
        n_missing=st.integers(min_value=0, max_value=3),
        early_year=st.integers(min_value=1926, max_value=1969),
    )
    def test_prop_p2_b3_1_and_new_p2_b3_1_2_3_rmt_single_col_and_live_latency_clamp(
        self, t_obs: int, n_missing: int, early_year: int
    ) -> None:
        # P2-B3-1: Single varying column alone OR alongside all-NaN columns reports exact q=1/df!
        col_var = np.linspace(-0.02, 0.03, t_obs, dtype=np.float64)
        cols = [col_var] + [np.full(t_obs, np.nan, dtype=np.float64) for _ in range(n_missing)]
        c_mat, diag = rmt_marchenko_pastur_denoise_corr_fp64(np.column_stack(cols))
        exp_q = 1.0 / float(t_obs - 1)
        assert diag.n_assets_active == 1
        assert diag.n_obs_effective == t_obs
        assert diag.wishart_df == t_obs - 1
        assert diag.q_ratio == pytest.approx(exp_q, rel=1e-14, abs=0.0)
        assert diag.lambda_plus == pytest.approx((1.0 + math.sqrt(exp_q)) ** 2, rel=1e-14, abs=0.0)
        assert np.array_equal(c_mat, np.eye(1 + n_missing, dtype=np.float64))

        # NEW-P2-B3-1: Live Mode B latency from pre-1970 (1926..1969) to INT64_MAX saturates at
        # 1440 min (NEVER wraps negative to 0!)
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=8,
                surprise_dim=4,
                scalar_dim=4,
                micro_dim=5,
                n_heads=2,
                data_mode=DataMode.MODE_B_LIVE_T0,
                init_seed=63,
            )
        )
        with torch.no_grad():
            fuser.w_out.weight.copy_(torch.eye(8) * 0.25)
        t_early = _utc_ns(early_year, 1, 2, 0, 0)
        int64_max = (1 << 63) - 1
        t_cap = t_early + 1440 * NS_PER_MINUTE
        h = torch.ones((1, 8), dtype=torch.float32) * 0.5
        se = torch.ones((1, 4), dtype=torch.float32) * 0.3
        ss = torch.ones((1, 4), dtype=torch.float32) * 0.2
        mb = torch.ones((1, 1, 5), dtype=torch.float32) * 0.4
        out_huge = fuser(
            h,
            se,
            ss,
            mb,
            torch.tensor([[int64_max]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            decision_ts_ns=torch.tensor([int64_max], dtype=torch.int64),
        )
        out_at_cap = fuser(
            h,
            se,
            ss,
            mb,
            torch.tensor([[t_cap]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_cap], dtype=torch.int64),
        )
        out_at_zero = fuser(
            h,
            se,
            ss,
            mb,
            torch.tensor([[t_early]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_early], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_early], dtype=torch.int64),
        )
        assert_zero_drift_disabled(out_huge, out_at_cap, label="live_latency_cap_exact")
        assert float((out_huge - out_at_zero).abs().max().item()) > 1e-4

        # NEW-P2-B3-2: Saturated tanh witness (runup=1.5, rv=None, sig=1.5 -> 1.0 in [0.0, 1.0])
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "SAT_EXH")
        t_2023 = _utc_ns(2023, 5, 15, 14, 0)
        res_sat = SurpriseResidualDecomposer().decompose_event(
            NarrativeEventRecord(
                "sat",
                uid,
                MarketId.US_EQ,
                "earnings",
                t_2023,
                t_2023 + NS_PER_MINUTE,
                np.array([1.0, 0.25], dtype=np.float64),
                1.5,
            ),
            decision_ts_ns=t_2023 + 2 * NS_PER_MINUTE,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t_2023 - NS_PER_DAY,
                    t_2023 - NS_PER_HOUR,
                    price_runup_5d_1d=1.5,
                    realized_vol_20d=None,
                )
            ],
        )
        assert res_sat.priced_in_exhaustion == 1.0


# ===========================================================================
# PASS 3B AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 8 ITEMS)
# ===========================================================================


class TestPass3BAuditClosures:
    """Exact Astra Pass 3B witnesses + deterministic Hypothesis property closures."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        p0=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
        p1=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
        scale_e=st.sampled_from([1.5e308, 1e200, 1.0, 1e-200]),
    )
    def test_prop_p1_b3_8_returned_dgks_subnormal_reject_and_torch_scaled_dot(
        self, p0: float, p1: float, scale_e: float
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P3B_DGKS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        m_sub = 2.0**-1074

        # Exact Astra subnormal witness: e=[2^-1074, 0], p=[p0, p1] (both >0) cannot be
        # represented orthogonally in IEEE FP64 -> MUST raise UnrepresentableOrthogonalizationError
        prior_ev = NarrativeEventRecord(
            "p_sub",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub - NS_PER_HOUR,
            t_pub - NS_PER_HOUR,
            np.array([p0, p1], dtype=np.float64),
            1.0,
        )
        tgt_sub = NarrativeEventRecord(
            "t_sub",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub,
            t_pub,
            np.array([m_sub, 0.0], dtype=np.float64),
            1.0,
        )
        with pytest.raises(UnrepresentableOrthogonalizationError):
            SurpriseResidualDecomposer().decompose_event(
                tgt_sub, decision_ts_ns=t_pub, history_events=[prior_ev]
            )

        # Torch smooth_orthogonal_surprise_torch retains eps^2 unconditionally:
        # exact residual for e=[scale_e, scale_e], p=[1, 1], eps=1e-8 is e * eps^2 / (2 + eps^2)!
        e_t = torch.tensor([scale_e, scale_e], dtype=torch.float64)
        p_t = torch.tensor([1.0, 1.0], dtype=torch.float64)
        out_t = smooth_orthogonal_surprise_torch(e_t, p_t)
        assert bool(torch.isfinite(out_t).all().item())
        eps_sq = Fraction(1e-8) ** 2
        exp_reg = float(Fraction(scale_e) * eps_sq / (Fraction(2) + eps_sq))
        assert torch.equal(out_t, torch.tensor([exp_reg, exp_reg], dtype=torch.float64))

    def test_new_p1_b3_1_graph_fp64_val_add_and_final_residual_overflow_guards(self) -> None:
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "OVF_G0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "OVF_G1")
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        gr = DynamicEconomicGraphV15()
        gr.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t_ok, base_weight=1.0))

        # Witness A: FP32 v_nbr ≈ 2e38 + edge_val ≈ 2e38 promoted to FP64 BEFORE add -> FINITE!
        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=4, n_heads=2, max_neighbors=4, init_seed=7)
        )
        with torch.no_grad():
            mp.w_v.weight.zero_()
            mp.w_v.weight[0, 0] = 2e38
            mp.w_edge_val.weight.zero_()
            mp.w_edge_val.weight[0, 0] = 2e38
            mp.w_out.weight.zero_()
        x_unit = torch.ones((2, 4), dtype=torch.float32)
        uids = torch.tensor([u0, u1], dtype=torch.int64)
        mkts = torch.tensor([int(MarketId.US_EQ), int(MarketId.US_EQ)], dtype=torch.int64)
        insts = torch.tensor(
            [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_US)],
            dtype=torch.int64,
        )
        ts = torch.tensor([t_ok, t_ok], dtype=torch.int64)
        out_vadd = mp(
            x_unit,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=gr,
        )
        assert bool(torch.isfinite(out_vadd).all().item())
        assert_zero_drift_disabled(x_unit, out_vadd, label="graph_fp64_vadd_wout_zero")

        # Witness B: Graph final residual sum with diagonal 1.5e38 w_out (delta strictly finite in
        # FP32; ONLY x_dst + delta overflows at x_dst=3e38, matching ^Final graph residual sum!)
        mp2 = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=4, n_heads=2, max_neighbors=4, init_seed=8)
        )
        with torch.no_grad():
            mp2.w_out.weight.copy_(torch.eye(4, dtype=torch.float32) * 1.5e38)
            mp2.gate_proj.weight.zero_()
            mp2.gate_proj.bias.fill_(5.0)
            mp2.msg_norm_weight.fill_(1.0)
            mp2.w_v.weight.fill_(1.0)
            mp2.w_edge_val.weight.fill_(1.0)
        # First verify delta itself is finite FP32 (~1.1e38) on scale-invariant x_unit = 1.0
        out_g_delta = mp2(
            x_unit,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=gr,
        )
        assert bool(torch.isfinite(out_g_delta).all().item())
        assert float(out_g_delta.abs().max().item()) > 1e38
        # Now x_big = 3e38 keeps identical RMSNorm & finite delta, overflowing ONLY final sum!
        x_big = torch.full((2, 4), 3e38, dtype=torch.float32)
        with pytest.raises(ValueError, match=r"^Final graph residual sum"):
            mp2(
                x_big,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                avail_ts_ns=ts,
                decision_ts_ns=ts,
                graph=gr,
            )

        # Witness C: Fuser final residual sum with diagonal 1.5e38 w_out (P2-B3-Add1: proves
        # delta is finite FP32 first, then matches exact ^Final fused residual sum anchor!)
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=4, surprise_dim=2, scalar_dim=2, micro_dim=3, n_heads=2, init_seed=9
            )
        )
        with torch.no_grad():
            fuser.w_out.weight.copy_(torch.eye(4, dtype=torch.float32) * 1.5e38)
            fuser.out_gate.weight.zero_()
            fuser.out_gate.bias.fill_(5.0)
            fuser.narr_proj.weight.fill_(0.5)
            fuser.narr_proj.bias.fill_(1.0)
        out_f_delta = fuser(
            torch.ones((1, 4), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            torch.zeros((1, 1, 3), dtype=torch.float32),
            torch.tensor([[t_ok]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
        )
        assert bool(torch.isfinite(out_f_delta).all().item())
        assert float(out_f_delta.abs().max().item()) > 1e38
        with pytest.raises(ValueError, match=r"^Final fused residual sum"):
            fuser(
                torch.full((1, 4), 3e38, dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
                torch.zeros((1, 1, 3), dtype=torch.float32),
                torch.tensor([[t_ok]], dtype=torch.int64),
                pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
                decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        mkt=st.sampled_from([MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7]),
        bad_pair=st.sampled_from(
            [
                (MarketId.CRYPTO_24X7, "SINGLE_STOCK_US", InstrumentType.SINGLE_STOCK_US),
                (MarketId.CRYPTO_24X7, "STOCK_US", InstrumentType.SINGLE_STOCK_US),
                (MarketId.CRYPTO_24X7, "EQUITY_CS", InstrumentType.SINGLE_STOCK_US),
                (MarketId.CRYPTO_24X7, "SINGLE_STOCK_CN", InstrumentType.SINGLE_STOCK_CN),
                (MarketId.CRYPTO_24X7, "US_ETF", InstrumentType.INDEX_ETF_HEDGE),
                (MarketId.CN_A, "SINGLE_STOCK_US", InstrumentType.SINGLE_STOCK_US),
                (MarketId.US_EQ, "SINGLE_STOCK_CN", InstrumentType.SINGLE_STOCK_CN),
                (MarketId.US_EQ, "CRYPTO_PERP", InstrumentType.CRYPTO_PERP),
                (MarketId.US_EQ, "PERP", InstrumentType.CRYPTO_PERP),
            ]
        ),
    )
    def test_prop_p1_b3_new1_canonical_market_instrument_alias_legality(
        self, mkt: MarketId, bad_pair: tuple[MarketId, str, InstrumentType]
    ) -> None:
        bad_mkt, bad_str, bad_enum = bad_pair
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        emb = np.array([1.0, 0.0], dtype=np.float64)
        # String alias and equivalent enum MUST BOTH be rejected identically!
        for inst_arg in (bad_str, bad_enum):
            with pytest.raises(ValueError, match="Illegal FM-8 pairing"):
                NarrativeEventRecord(
                    "bad_inst",
                    101,
                    bad_mkt,
                    "news",
                    t_pub,
                    t_pub,
                    emb,
                    1.0,
                    instrument_type=inst_arg,  # type: ignore[arg-type]
                )
        # Market-prefixed ETF aliases rejected on wrong equity market too!
        for m_bad, s_bad in ((MarketId.CN_A, "US_ETF"), (MarketId.US_EQ, "CN_ETF")):
            with pytest.raises(ValueError, match="Illegal FM-8 pairing"):
                NarrativeEventRecord(
                    "bad_etf",
                    101,
                    m_bad,
                    "news",
                    t_pub,
                    t_pub,
                    emb,
                    1.0,
                    instrument_type=s_bad,  # type: ignore[arg-type]
                )
        # Generic EQUITY_CS works ONLY on equity markets (US_EQ / CN_A), never CRYPTO_24X7!
        if mkt == MarketId.CRYPTO_24X7:
            with pytest.raises(ValueError, match="Illegal FM-8 pairing"):
                NarrativeEventRecord(
                    "bad_eqcs",
                    101,
                    mkt,
                    "news",
                    t_pub,
                    t_pub,
                    emb,
                    1.0,
                    instrument_type="EQUITY_CS",  # type: ignore[arg-type]
                )
        else:
            rec_ok = NarrativeEventRecord(
                "ok_eqcs",
                101,
                mkt,
                "news",
                t_pub,
                t_pub,
                emb,
                1.0,
                instrument_type="EQUITY_CS",  # type: ignore[arg-type]
            )
            exp = (
                InstrumentType.SINGLE_STOCK_US
                if mkt == MarketId.US_EQ
                else InstrumentType.SINGLE_STOCK_CN
            )
            assert rec_ok.instrument_type == exp

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        ret_exp=st.integers(min_value=-150, max_value=150),
        beta_scale=st.sampled_from([1.0, 1e10, 1e200, 1.5e308]),
    )
    def test_prop_p1_b3_new2_extreme_scale_layer2_cross_and_layer3_macro_invariance(
        self, ret_exp: int, beta_scale: float
    ) -> None:
        u_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "SC_CN")
        u_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "SC_US")
        base_t = _utc_ns(2023, 5, 1, 2, 0)
        n_bars = 6
        # Strictly matched alternating returns (CN 02:00Z -> US 14:30Z each day)
        ts_cn = np.array([base_t + i * NS_PER_DAY for i in range(n_bars)], dtype=np.int64)
        ts_us = ts_cn + 12 * NS_PER_HOUR
        alt = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)

        def _build_and_prop(scale_r: float, scale_b: float):
            gr = DynamicEconomicGraphV15(
                DynamicEconomicGraphConfig(
                    layer1_weight=0.0,
                    layer2_weight=1.0,
                    layer3_weight=1.0,
                    layer2_lag_weight=0.4,
                    macro_base_coupling=1.0,
                )
            )
            panel = StatisticalBarPanel(
                bar_avail_ts_ns=np.column_stack([ts_cn, ts_us]),
                returns=np.column_stack([alt * scale_r, alt * scale_r]),
                asset_uids=np.array([u_cn, u_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(
                    [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=np.int64,
                ),
            )
            gr.set_statistical_panel(panel)
            for fname in ("DXY", "CNY_USD"):
                gr.add_macro_exposure(
                    MacroFactorExposureRecord(
                        u_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, fname, scale_b, base_t
                    )
                )
                gr.add_macro_exposure(
                    MacroFactorExposureRecord(
                        u_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, fname, scale_b, base_t
                    )
                )
            t_cn_n = int(ts_cn[-1])
            t_us_n = int(ts_us[-1])
            nds = [
                GraphNodeState(
                    u_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, t_cn_n, t_cn_n, 2.0
                ),
                GraphNodeState(
                    u_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_us_n, t_us_n, 0.0
                ),
            ]
            return gr.propagate_signals_fp64(nds)

        prop_ref, snap_ref = _build_and_prop(1.0, 1.0)
        prop_sc, snap_sc = _build_and_prop(10.0**ret_exp, beta_scale)

        e_ref = snap_ref.neighbors_by_dst[u_us][0]
        e_sc = snap_sc.neighbors_by_dst[u_us][0]
        # Layer 2 cross-market correlation == 1.0 -> w_l2 == 0.4 even at ±1e100..±1e150!
        assert e_sc.w_l2_signed == pytest.approx(0.4, rel=1e-12, abs=0.0)
        # Layer 3 unit-normalized betas [1/sqrt(2), 1/sqrt(2)] -> w_l3 == 1.0 even at 1.5e308!
        assert e_sc.w_l3_signed == pytest.approx(1.0, rel=1e-12, abs=0.0)
        assert e_sc.weight == pytest.approx(e_ref.weight, rel=1e-12, abs=0.0)
        assert prop_sc[u_us] == pytest.approx(prop_ref[u_us], rel=1e-12, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_cols=st.integers(min_value=2, max_value=5),
        t_rows=st.integers(min_value=30, max_value=80),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_p1_b3_new3_and_p2_b3_1_strip_single_market_mode_and_short_all_nan(
        self, n_cols: int, t_rows: int, seed: int
    ) -> None:
        # P1-B3-New3: Identical varying columns (1 pure common market eigenvalue > lambda_+)
        # MUST be stripped to exact identity (0.0 off-diagonal) when strip_market_mode=True!
        rng = np.random.default_rng(seed)
        mkt_series = rng.standard_normal(t_rows)
        if float(np.std(mkt_series)) < 1e-6:
            mkt_series = np.linspace(-1.0, 1.0, t_rows)
        pure_mkt = np.tile(mkt_series[:, None], (1, n_cols))
        c_keep, d_keep = rmt_marchenko_pastur_denoise_corr_fp64(pure_mkt, strip_market_mode=False)
        c_strip, d_strip = rmt_marchenko_pastur_denoise_corr_fp64(pure_mkt, strip_market_mode=True)
        assert d_keep.n_signal_eigenvalues == 1 and d_strip.n_signal_eigenvalues == 1
        assert float(np.max(np.abs(c_keep - np.ones((n_cols, n_cols))))) <= 1e-12
        assert np.array_equal(c_strip, np.eye(n_cols, dtype=np.float64))

        # P2-B3-1: Short all-NaN panel (e.g. 2x1) MUST report n_obs_effective == 0, wishart_df == 0
        nan_short = np.full((2, 1), np.nan, dtype=np.float64)
        c_s, d_s = rmt_marchenko_pastur_denoise_corr_fp64(nan_short)
        assert d_s.n_assets_active == 0
        assert d_s.n_obs_effective == 0
        assert d_s.wishart_df == 0
        assert d_s.q_ratio == 0.0
        assert np.array_equal(c_s, np.eye(1, dtype=np.float64))


# ===========================================================================
# PASS 4B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 10 ITEMS)
# ===========================================================================


class TestPass4BAuditClosures:
    """Exact Astra Pass 4B-B3 counterexamples + deterministic Hypothesis property closures."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_e=st.sampled_from([1.5e308, 1e300, 1e150, 1.0, 1e-150]),
        scale_p=st.sampled_from([1.0, 1e50, 1e150, 1e300]),
    )
    def test_prop_p1_b3_8_torch_parallel_exact_zero_and_dgks_event_bound(
        self, scale_e: float, scale_p: float
    ) -> None:
        # Exact regularized parallel residual e * eps^2 / (||p||^2 + eps^2) (never drops eps^2!)
        e_t = torch.tensor([scale_e, scale_e], dtype=torch.float64)
        p_t = torch.tensor([scale_p, scale_p], dtype=torch.float64)
        out_t = smooth_orthogonal_surprise_torch(e_t, p_t, eps=1e-8)
        assert bool(torch.isfinite(out_t).all().item())
        eps_sq = Fraction(1e-8) ** 2
        exp_reg = float(Fraction(scale_e) * eps_sq / (2 * (Fraction(scale_p) ** 2) + eps_sq))
        assert torch.equal(out_t, torch.tensor([exp_reg, exp_reg], dtype=torch.float64))

        # Tiny-scale p & eps ([1e-200, 1e-200], eps=1e-200) MUST NOT underflow denom_sq to 0/0!
        out_tiny = smooth_orthogonal_surprise_torch(
            torch.tensor([1e-200, -1e-200], dtype=torch.float64),
            torch.tensor([1e-200, 1e-200], dtype=torch.float64),
            eps=1e-200,
        )
        assert bool(torch.isfinite(out_tiny).all().item())
        assert torch.equal(out_tiny, torch.tensor([1e-200, -1e-200], dtype=torch.float64))

        # DGKS parallel witness e = p = [1, 1] satisfies event-normalized bound <= 1e-14
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P4B_DGKS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        hist = [
            NarrativeEventRecord(
                "h_par",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - NS_PER_HOUR,
                t_pub - NS_PER_HOUR,
                np.array([1.0, 1.0], dtype=np.float64),
                1.0,
            )
        ]
        tgt = NarrativeEventRecord(
            "t_par",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub,
            t_pub,
            np.array([1.0, 1.0], dtype=np.float64),
            1.0,
        )
        res = SurpriseResidualDecomposer().decompose_event(
            tgt, decision_ts_ns=t_pub, history_events=hist
        )
        r = res.narrative_surprise_embedding
        e_n = float(np.linalg.norm(tgt.event_embedding))
        p_n = float(np.linalg.norm(res.expected_prior.expected_embedding))
        assert abs(float(np.dot(r, res.expected_prior.expected_embedding))) <= 1e-14 * e_n * p_n
        assert float(np.linalg.norm(r)) <= 1e-14 * e_n

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        bad_name=st.sampled_from(["PERP", "CRYPTO_PERP", "SPOT", "SINGLE_STOCK_CN"]),
        spoof_int=st.sampled_from([1, 2, 3, 4, 5]),
    )
    def test_prop_p1_b3_new1_foreign_intenum_cannot_bypass_market_restriction(
        self, bad_name: str, spoof_int: int
    ) -> None:
        # Exact Astra witness: IntEnum("FeedInstrument", {"PERP": 1}).PERP on US_EQ!
        FeedInstrument = IntEnum("FeedInstrument", {bad_name: spoof_int})
        foreign_val = FeedInstrument[bad_name]
        canon_enum = {
            "PERP": InstrumentType.CRYPTO_PERP,
            "CRYPTO_PERP": InstrumentType.CRYPTO_PERP,
            "SPOT": InstrumentType.CRYPTO_SPOT,
            "SINGLE_STOCK_CN": InstrumentType.SINGLE_STOCK_CN,
        }[bad_name]
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        emb = np.array([1.0, 0.0], dtype=np.float64)

        # ALL THREE representations (string, canonical Enum, foreign IntEnum) MUST reject on US_EQ!
        for rep in (bad_name, canon_enum, foreign_val):
            with pytest.raises(ValueError, match="Illegal FM-8 pairing"):
                NarrativeEventRecord(
                    "e_bad",
                    101,
                    MarketId.US_EQ,
                    "news",
                    t_pub,
                    t_pub,
                    emb,
                    1.0,
                    instrument_type=rep,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="Illegal FM-8 pairing"):
                PreEventMarketObservation(
                    101,
                    MarketId.US_EQ,
                    t_pub - NS_PER_HOUR,
                    t_pub - NS_PER_MINUTE,
                    price_runup_5d_1d=0.0,
                    instrument_type=rep,  # type: ignore[arg-type]
                )

        # Graph contracts MUST also reject foreign IntEnum by NAME (not coerce int 1 -> US stock)!
        with pytest.raises(FM8IsolationViolationError):
            GraphNodeState(
                101,
                MarketId.US_EQ,
                foreign_val,
                t_pub,
                t_pub,  # type: ignore[arg-type]
            )
        with pytest.raises(FM8IsolationViolationError):
            MacroFactorExposureRecord(
                101,
                MarketId.US_EQ,
                foreign_val,
                "DXY",
                1.0,
                t_pub,  # type: ignore[arg-type]
            )

        # Positive control: FeedInstrument.PERP on CRYPTO_24X7 resolves by NAME -> CRYPTO_PERP!
        FeedPerp = IntEnum("FeedPerp", {"PERP": 1})
        ev_ok = NarrativeEventRecord(
            "e_ok",
            102,
            MarketId.CRYPTO_24X7,
            "news",
            t_pub,
            t_pub,
            emb,
            1.0,
            instrument_type=FeedPerp.PERP,  # type: ignore[arg-type]
        )
        obs_ok = PreEventMarketObservation(
            102,
            MarketId.CRYPTO_24X7,
            t_pub - NS_PER_HOUR,
            t_pub - NS_PER_MINUTE,
            price_runup_5d_1d=0.0,
            instrument_type=FeedPerp.PERP,  # type: ignore[arg-type]
        )
        nd_ok = GraphNodeState(
            102,
            MarketId.CRYPTO_24X7,
            FeedPerp.PERP,
            t_pub,
            t_pub,  # type: ignore[arg-type]
        )
        assert ev_ok.instrument_type == InstrumentType.CRYPTO_PERP
        assert obs_ok.instrument_type == InstrumentType.CRYPTO_PERP
        assert nd_ok.instrument_type == InstrumentType.CRYPTO_PERP

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        ret_scale=st.sampled_from([1e-300, 1e-100, 1.0, 1e100, 1e308]),
        const_val=st.sampled_from([1e-200, 1.0, 1e60, 1e308]),
        beta_scale=st.sampled_from([1e-200, 0.5, 1.0, 1e100, 1.5e308]),
    )
    def test_prop_p1_b3_new2_layer2_scale_first_constants_and_layer3_unit_norm(
        self, ret_scale: float, const_val: float, beta_scale: float
    ) -> None:
        u_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "P4B_CN")
        u_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P4B_US")
        base_t = _utc_ns(2023, 5, 1, 2, 0)
        ts_cn = np.array([base_t + i * NS_PER_DAY for i in range(6)], dtype=np.int64)
        ts_us = ts_cn + 12 * NS_PER_HOUR

        # Witness A: Astra sign-flip witness x=[1,1,-1,-1,1,-1]*1e308, y=-x -> exact -0.4 & -4/7!
        x_base = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        gr_l2 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=1.0,
                layer3_weight=0.0,
                layer2_lag_weight=0.4,
            )
        )
        gr_l2.set_statistical_panel(
            StatisticalBarPanel(
                bar_avail_ts_ns=np.column_stack([ts_cn, ts_us]),
                returns=np.column_stack([x_base * ret_scale, -x_base * ret_scale]),
                asset_uids=np.array([u_cn, u_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(
                    [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=np.int64,
                ),
            )
        )
        nds = [
            GraphNodeState(
                u_cn,
                MarketId.CN_A,
                InstrumentType.SINGLE_STOCK_CN,
                int(ts_cn[-1]),
                int(ts_cn[-1]),
                2.0,
            ),
            GraphNodeState(
                u_us,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                int(ts_us[-1]),
                int(ts_us[-1]),
                0.0,
            ),
        ]
        prop_l2, snap_l2 = gr_l2.propagate_signals_fp64(nds)
        e_l2 = snap_l2.neighbors_by_dst[u_us][0]
        assert e_l2.w_l2_signed == pytest.approx(-0.4, rel=1e-12, abs=0.0)
        assert prop_l2[u_us] == pytest.approx(-4.0 / 7.0, rel=1e-12, abs=0.0)

        # Witness B: Astra 14-row constant 1e60 panel -> exact n_assets_active == 0, identity!
        const_panel = np.full((14, 2), const_val, dtype=np.float64)
        c_const, d_const = rmt_marchenko_pastur_denoise_corr_fp64(const_panel)
        assert d_const.n_assets_active == 0
        assert np.array_equal(c_const, np.eye(2, dtype=np.float64))
        m_const = rmt_rectangular_lead_lag_fp64(const_panel[:-1], const_panel[1:])
        assert np.array_equal(m_const, np.zeros((2, 2), dtype=np.float64))

        # Witness C: Astra sub-unit Layer 3 macro betas [0.5, 0.5] == [1, 1] == [1.5e308, 1.5e308]!
        gr_l3 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0, layer2_weight=0.0, layer3_weight=1.0, macro_base_coupling=1.0
            )
        )
        for fname in ("DXY", "CNY_USD"):
            gr_l3.add_macro_exposure(
                MacroFactorExposureRecord(
                    u_cn, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, fname, beta_scale, base_t
                )
            )
            gr_l3.add_macro_exposure(
                MacroFactorExposureRecord(
                    u_us, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, fname, beta_scale, base_t
                )
            )
        prop_l3, snap_l3 = gr_l3.propagate_signals_fp64(nds)
        e_l3 = snap_l3.neighbors_by_dst[u_us][0]
        assert e_l3.w_l3_signed == pytest.approx(1.0, rel=1e-12, abs=0.0)
        assert prop_l3[u_us] == pytest.approx(1.0, rel=1e-12, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_val=st.sampled_from([1e37, 2e38, 3e38]),
        gate_bias=st.sampled_from([-2.0, 0.0, 2.0, 10.0]),
        nonzero_gate_w=st.booleans(),
    )
    def test_prop_p1_b3_add1_fuser_fp64_prenorm_2e38_rezero_identity(
        self, scale_val: float, gate_bias: float, nonzero_gate_w: bool
    ) -> None:
        # Exact Astra witness: 1 active bar, q_narr ≈ 2e38, ctx_micro ≈ 2e38,
        # micro_gate.weight=0, micro_gate.bias=2, w_out=0 -> exact finite 0.000e+00 identity!
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=4, surprise_dim=2, scalar_dim=2, micro_dim=3, n_heads=2, init_seed=41
            )
        )
        with torch.no_grad():
            fuser.narr_proj.weight.fill_(0.5)
            fuser.narr_proj.bias.fill_(1.0)
            fuser.narr_norm_weight.fill_(scale_val)
            fuser.micro_proj.weight.fill_(0.5)
            fuser.micro_proj.bias.fill_(1.0)
            fuser.horizon_embed.weight.zero_()
            fuser.w_q.weight.copy_(torch.eye(4, dtype=torch.float32) * 0.5)
            fuser.w_k.weight.copy_(torch.eye(4, dtype=torch.float32) * 0.5)
            fuser.w_v.weight.zero_()
            fuser.w_v.weight.fill_diagonal_(scale_val / 2.5)
            fuser.micro_gate.weight.zero_()
            if nonzero_gate_w:
                # Mixed [+1, -1] signs would trigger FP32 inf - inf = NaN without FP64 micro_gate!
                fuser.micro_gate.weight[:, :4] = 1.0
                fuser.micro_gate.weight[:, 4:] = -1.0
            fuser.micro_gate.bias.fill_(gate_bias)
            fuser.w_out.weight.zero_()
        hidden = torch.tensor([[0.25, -0.5, 0.75, -1.0]], dtype=torch.float32)
        out, diag = fuser(
            hidden,
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 1, 3), dtype=torch.float32),
            torch.tensor([[t_ok]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            return_diagnostics=True,
        )
        assert diag.n_active_bars_total == 1
        assert bool(torch.isfinite(out).all().item())
        assert_zero_drift_disabled(hidden, out, label="p1_b3_add1_2e38_rezero")

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exp_k=st.sampled_from([50, 250, 511]),
    )
    def test_prop_p1_b3_add2_graph_qk_common_scale_attention_and_overflow_reject(
        self, exp_k: int
    ) -> None:
        # Exact Astra witness (at exp_k=511): 2 unit-weight neighbors, d_h=4,
        # q=[2^512, 2^512, 0, 0], k1=[2^511, 2^511, 0, 0], k2=0, eb=[-2^1023, 0] -> exact [0.5, 0.5]
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "QK_A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "QK_B")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "QK_C")
        # Sort so u_k1 < u_k2 strictly for deterministic slot 0 = k1, slot 1 = k2!
        u_lo, u_mid, u_hi = sorted([u0, u1, u2])
        t_ok = _utc_ns(2023, 6, 15, 14, 0)

        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        # Edge u_lo -> u_hi has sign +1.0, u_mid -> u_hi has sign -1.0, BOTH weight 1.0!
        # Using distinct w_l1_signed (+1 vs -1) lets w_edge_bias emit exact eb=[-2^(2*exp_k+1), 0]!
        gr.add_fundamental_edge(FundamentalEdgeRecord(u_lo, u_hi, t_ok, base_weight=1.0, sign=1.0))
        gr.add_fundamental_edge(
            FundamentalEdgeRecord(u_mid, u_hi, t_ok, base_weight=1.0, sign=-1.0)
        )

        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=4, n_heads=1, max_neighbors=2, init_seed=42)
        ).double()

        q_scale = math.ldexp(1.0, exp_k + 1)  # 2^512 when exp_k=511
        k_scale = math.ldexp(1.0, exp_k)  # 2^511 when exp_k=511
        eb_mag = math.ldexp(1.0, 2 * exp_k + 1)  # 2^1023 when exp_k=511
        # RMSNorm([1, 1, 0, 0]) = [sqrt(2), sqrt(2), 0, 0] (exact up to eps=1e-6);
        # scale w_q / w_k by exact rms factor so q=[q_scale, q_scale, 0, 0] & k1=[k_scale, ...]
        rms_two = math.sqrt(0.5 + 1e-6)
        with torch.no_grad():
            mp.pre_norm_weight.fill_(1.0)
            mp.w_q.weight.zero_()
            mp.w_q.weight[0, 0] = q_scale * rms_two
            mp.w_q.weight[1, 1] = q_scale * rms_two
            mp.w_k.weight.zero_()
            mp.w_k.weight[0, 0] = k_scale * rms_two
            mp.w_k.weight[1, 1] = k_scale * rms_two
            mp.w_v.weight.zero_()
            mp.w_v.weight[0, 0] = 1.0
            mp.w_edge_val.weight.zero_()
            # edge_features layout: [w_mag=1, w_l1_sgn={+1,-1}, ...];
            # 0.5*(w_mag + w_l1_sgn) == 1.0 for u_lo (slot 0) and 0.0 for u_mid (slot 1)!
            mp.w_edge_bias.weight.zero_()
            mp.w_edge_bias.weight[0, 0] = -0.5 * eb_mag
            mp.w_edge_bias.weight[0, 1] = -0.5 * eb_mag
            mp.w_edge_bias.bias.zero_()
            mp.w_out.weight.zero_()

        # u_lo: [1, 1, 0, 0] -> k1 = [2^511, 2^511, 0, 0];
        # u_mid: [0, 0, 1, 1] -> k2 = [0, 0, 0, 0];
        # u_hi: [1, 1, 0, 0] -> q  = [2^512, 2^512, 0, 0]
        x = torch.tensor(
            [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        uids = torch.tensor([u_lo, u_mid, u_hi], dtype=torch.int64)
        mkts = torch.tensor([int(MarketId.US_EQ)] * 3, dtype=torch.int64)
        insts = torch.tensor([int(InstrumentType.SINGLE_STOCK_US)] * 3, dtype=torch.int64)
        ts = torch.tensor([t_ok] * 3, dtype=torch.int64)

        out, diag = mp(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=ts,
            decision_ts_ns=ts,
            graph=gr,
            return_diagnostics=True,
        )
        assert bool(torch.isfinite(out).all().item())
        assert diag.attention_weights_fp64 is not None
        # Assert BOTH attention weights equal exact 0.5 on destination u_hi (canonical index 2)!
        attn_hi = diag.attention_weights_fp64[2, 0].tolist()
        assert attn_hi[0] == pytest.approx(0.5, abs=1e-12)
        assert attn_hi[1] == pytest.approx(0.5, abs=1e-12)

        # Genuine unrepresentable FP64 logit overflow (+2^1024 + 2^1023) MUST fail closed!
        if exp_k == 511:
            with torch.no_grad():
                mp.w_k.weight[0, 0] = q_scale * rms_two  # k1 = 2^512 -> dot = 2^1024
                mp.w_k.weight[1, 1] = q_scale * rms_two
                mp.w_edge_bias.weight[0, 0] = 0.5 * eb_mag  # +2^1023 same sign!
                mp.w_edge_bias.weight[0, 1] = 0.5 * eb_mag
            with pytest.raises(ValueError, match="Graph attention logits overflowed"):
                mp(
                    x,
                    asset_uid=uids,
                    market_id=mkts,
                    instrument_type=insts,
                    avail_ts_ns=ts,
                    decision_ts_ns=ts,
                    graph=gr,
                )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        w_edge=st.sampled_from([0.5, 1.0, 1e50, 1e200, 1e308]),
        sig0=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        sig1=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p1_b3_add3_propagate_signals_common_scale_1e308(
        self, w_edge: float, sig0: float, sig1: float
    ) -> None:
        # Exact Astra witness: two 1e308 edges with signal 1.0 -> propagated == 1.0 (NOT 0.0)!
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P3_A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P3_B")
        u2 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P3_C")
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        gr.add_fundamental_edge(FundamentalEdgeRecord(u0, u2, t_ok, base_weight=w_edge))
        gr.add_fundamental_edge(FundamentalEdgeRecord(u1, u2, t_ok, base_weight=w_edge))

        # Exact 1.0 witness
        nds_one = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 1.0),
            GraphNodeState(u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 0.0),
        ]
        prop_one, _ = gr.propagate_signals_fp64(nds_one)
        expected_one = (2.0 * (w_edge / max(1.0, w_edge))) / (
            (1.0 / max(1.0, w_edge)) + 2.0 * (w_edge / max(1.0, w_edge))
        )
        assert prop_one[u2] == pytest.approx(expected_one, rel=1e-12, abs=1e-15)
        if w_edge >= 1e100:
            assert prop_one[u2] == pytest.approx(1.0, rel=1e-12, abs=0.0)

        # General signal property
        nds_gen = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, sig0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, sig1),
            GraphNodeState(u2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 0.0),
        ]
        prop_gen, _ = gr.propagate_signals_fp64(nds_gen)
        scale = max(1.0, w_edge)
        w_s = w_edge / scale
        exp_gen = (w_s / ((1.0 / scale) + 2.0 * w_s)) * (sig0 + sig1)
        assert math.isfinite(prop_gen[u2])
        assert prop_gen[u2] == pytest.approx(exp_gen, rel=1e-12, abs=1e-14)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        act_sig=st.sampled_from([-1e308, -10.0, 0.0, 1.0, 1e308]),
        runup_val=st.sampled_from([0.0, 1.5, 1e200, 1e308]),
        runup_coef=st.sampled_from([0.0, 0.45]),
        rv_val=st.sampled_from([0.2, 10.0, 1e308]),
    )
    def test_prop_p1_b3_add4_scalar_decomposer_never_publishes_nan_or_inf(
        self, act_sig: float, runup_val: float, runup_coef: float, rv_val: float
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P4B_SCALAR")
        t_2023 = _utc_ns(2023, 6, 15, 14, 0)

        # Witness A (Astra): saturation fixture + actual_signal=1e308, default scale=0.5 ->
        # unrepresentable standardized_surprise MUST raise OverflowError (NEVER publish NaN)!
        with pytest.raises(OverflowError):
            SurpriseResidualDecomposer().decompose_event(
                NarrativeEventRecord(
                    "sat_ovf",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_2023,
                    t_2023 + NS_PER_MINUTE,
                    np.array([1.0, 0.0], dtype=np.float64),
                    1e308,
                ),
                decision_ts_ns=t_2023 + 2 * NS_PER_MINUTE,
                pre_event_market_obs=[
                    PreEventMarketObservation(
                        uid,
                        MarketId.US_EQ,
                        t_2023 - NS_PER_DAY,
                        t_2023 - NS_PER_HOUR,
                        price_runup_5d_1d=1.5,
                        realized_vol_20d=None,
                    )
                ],
            )

        # Witness B (Astra): price_runup_5d_1d=1e308, exhaustion_runup_coef=0.0 ->
        # (1) with default small vol -> OverflowError on unrepresentable public runup_zscore;
        # (2) with vol=10.0 (representable runup_zscore) -> finite exhaustion == 0.0, zero NaN!
        cfg_zero = SurpriseDecomposerConfig(exhaustion_runup_coef=0.0)
        with pytest.raises(OverflowError):
            SurpriseResidualDecomposer(cfg_zero).decompose_event(
                NarrativeEventRecord(
                    "run_ovf",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_2023,
                    t_2023,
                    np.array([1.0, 0.0], dtype=np.float64),
                    1.0,
                ),
                decision_ts_ns=t_2023,
                pre_event_market_obs=[
                    PreEventMarketObservation(
                        uid,
                        MarketId.US_EQ,
                        t_2023 - NS_PER_DAY,
                        t_2023 - NS_PER_HOUR,
                        price_runup_5d_1d=1e308,
                        realized_vol_20d=0.2,
                    )
                ],
            )
        res_rep = SurpriseResidualDecomposer(cfg_zero).decompose_event(
            NarrativeEventRecord(
                "run_rep",
                uid,
                MarketId.US_EQ,
                "news",
                t_2023,
                t_2023,
                np.array([1.0, 0.0], dtype=np.float64),
                1.0,
            ),
            decision_ts_ns=t_2023,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t_2023 - NS_PER_DAY,
                    t_2023 - NS_PER_HOUR,
                    price_runup_5d_1d=1e308,
                    sector_runup_5d_1d=1e308,
                    momentum_20d=1e308,
                    realized_vol_20d=10.0,
                )
            ],
        )
        assert res_rep.priced_in_exhaustion == 0.0
        assert math.isfinite(res_rep.effective_surprise)
        assert math.isfinite(res_rep.expected_prior.runup_zscore)

        # Property check: across ALL extreme combinations, EITHER every public scalar is finite
        # OR OverflowError is raised fail-closed — NEVER NaN or Inf!
        dec = SurpriseResidualDecomposer(SurpriseDecomposerConfig(exhaustion_runup_coef=runup_coef))
        try:
            res = dec.decompose_event(
                NarrativeEventRecord(
                    "prop_ev",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_2023,
                    t_2023,
                    np.array([1.0, 0.0], dtype=np.float64),
                    act_sig,
                ),
                decision_ts_ns=t_2023,
                pre_event_market_obs=[
                    PreEventMarketObservation(
                        uid,
                        MarketId.US_EQ,
                        t_2023 - NS_PER_DAY,
                        t_2023 - NS_PER_HOUR,
                        price_runup_5d_1d=runup_val,
                        realized_vol_20d=rv_val,
                    )
                ],
            )
        except OverflowError:
            return
        for val in (
            res.expected_prior.expected_signal,
            res.expected_prior.runup_zscore,
            res.raw_surprise,
            res.surprise_scale,
            res.standardized_surprise,
            res.priced_in_exhaustion,
            res.effective_surprise,
        ):
            assert math.isfinite(val)
        assert 0.0 <= res.priced_in_exhaustion <= 1.0

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        amp=st.sampled_from([0.1, 1.0, 10.0, 1e100]),
        above_thresh=st.booleans(),
    )
    def test_prop_p2_b3_add2_rmt_and_rectangular_enforce_min_std_without_bypass(
        self, amp: float, above_thresh: bool
    ) -> None:
        # Exact Astra witness: 2 identical columns alternating +-1 over 80 rows (sd=1.00631),
        # min_std=2.0 -> BOTH columns inactive (n_assets_active=0, eye(2), zeros(2,2))!
        alt80 = np.where(np.arange(80) % 2 == 0, 1.0, -1.0)
        mat_astra = np.column_stack([alt80, alt80])
        c_a, d_a = rmt_marchenko_pastur_denoise_corr_fp64(mat_astra, min_std=2.0)
        assert d_a.n_assets_active == 0
        assert np.array_equal(c_a, np.eye(2, dtype=np.float64))
        m_a = rmt_rectangular_lead_lag_fp64(mat_astra[:-1], mat_astra[1:], min_std=2.0)
        assert np.array_equal(m_a, np.zeros((2, 2), dtype=np.float64))

        # General scale property: sd_true = amp * sqrt(80 / 79); test min_std strictly above/below!
        mat_sc = mat_astra * amp
        sd_true = amp * math.sqrt(80.0 / 79.0)
        thresh = 0.5 * sd_true if above_thresh else 2.0 * sd_true
        c_s, d_s = rmt_marchenko_pastur_denoise_corr_fp64(mat_sc, min_std=thresh)
        m_s = rmt_rectangular_lead_lag_fp64(mat_sc[:-1], mat_sc[1:], min_std=thresh)
        if above_thresh:
            assert d_s.n_assets_active == 2
            assert float(np.max(np.abs(m_s))) > 0.5
        else:
            assert d_s.n_assets_active == 0
            assert np.array_equal(c_s, np.eye(2, dtype=np.float64))
            assert np.array_equal(m_s, np.zeros((2, 2), dtype=np.float64))

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        ofi_val=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        delta_ofi=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p2_b3_add3_equal_key_microbars_reject_conflict_both_orders(
        self, ofi_val: float, delta_ofi: float
    ) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P4B_BAR")
        t_arr = _utc_ns(2023, 6, 15, 14, 0)
        t_bar = t_arr + NS_PER_MINUTE
        t_dec = t_arr + 5 * NS_PER_MINUTE

        b_pos = PostArrivalMicroBar(
            uid,
            MarketId.US_EQ,
            t_bar,
            horizon_minutes=1,
            ofi=ofi_val,
            jv=0.01,
            spread_expansion=0.1,
        )
        b_neg = PostArrivalMicroBar(
            uid,
            MarketId.US_EQ,
            t_bar,
            horizon_minutes=1,
            ofi=ofi_val + delta_ofi,
            jv=0.01,
            spread_expansion=0.1,
        )

        # Conflicting equal-key bars MUST raise ValueError in BOTH input orders EVEN with max_bars=1
        for ordered in ([b_pos, b_neg], [b_neg, b_pos]):
            with pytest.raises(ValueError, match="Conflicting PostArrivalMicroBar"):
                pack_post_arrival_micro_bars(
                    ordered,
                    asset_uid=uid,
                    market_id=MarketId.US_EQ,
                    arrival_ts_ns=t_arr,
                    decision_ts_ns=t_dec,
                    max_bars=1,
                )
            with pytest.raises(ValueError, match="Conflicting PostArrivalMicroBar"):
                summarize_microstructure_confirmation(
                    ordered,
                    asset_uid=uid,
                    market_id=MarketId.US_EQ,
                    arrival_ts_ns=t_arr,
                    decision_ts_ns=t_dec,
                )

        # Identical duplicates deduplicate cleanly and produce identical outputs!
        f_single, ts_s, h_s, m_s = pack_post_arrival_micro_bars(
            [b_pos],
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
            max_bars=2,
        )
        f_dup, ts_d, h_d, m_d = pack_post_arrival_micro_bars(
            [b_pos, b_pos],
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
            max_bars=2,
        )
        assert torch.equal(f_single, f_dup)
        assert torch.equal(ts_s, ts_d)
        assert torch.equal(h_s, h_d)
        assert torch.equal(m_s, m_d)
        assert int(m_d.sum().item()) == 1
        s_single = summarize_microstructure_confirmation(
            [b_pos],
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
        )
        s_dup = summarize_microstructure_confirmation(
            [b_pos, b_pos],
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_arr,
            decision_ts_ns=t_dec,
        )
        assert s_single == s_dup


# ===========================================================================
# PASS 5B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 10 ITEMS)
# ===========================================================================


class TestPass5BAuditClosures:
    """Exact Astra Pass 5B-B3 witnesses + deterministic Hypothesis property closures."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exp_big=st.sampled_from([200, 500, 700]),
        exp_small=st.sampled_from([-500, -200, -50]),
    )
    def test_prop_p1_b3_8_torch_mixed_scale_forward_and_extreme_backward(
        self, exp_big: int, exp_small: int
    ) -> None:
        # Witness (a): e=[2^700, 2^-500], p=[2^700, 0], eps=2^-600 -> EXACT [0.0, 2^-500]!
        big_v = math.ldexp(1.0, exp_big)
        small_v = math.ldexp(1.0, exp_small)
        e_mix = torch.tensor([big_v, small_v], dtype=torch.float64)
        p_mix = torch.tensor([big_v, 0.0], dtype=torch.float64)
        out_mix = smooth_orthogonal_surprise_torch(e_mix, p_mix, eps=math.ldexp(1.0, -600))
        assert torch.equal(out_mix, torch.tensor([0.0, small_v], dtype=torch.float64))

        # Witness (b): e=[2^1023, 2^1023], p=[1, 1], eps=1 -> backward finite [1/3, 1/3] on e!
        e_ext = torch.tensor(
            [math.ldexp(1.0, 1023), math.ldexp(1.0, 1023)], dtype=torch.float64, requires_grad=True
        )
        p_ext = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
        out_ext = smooth_orthogonal_surprise_torch(e_ext, p_ext, eps=1.0)
        assert bool(torch.isfinite(out_ext).all().item())
        out_ext.sum().backward()
        assert e_ext.grad is not None and p_ext.grad is not None
        assert bool(torch.isfinite(e_ext.grad).all().item())
        assert bool(torch.isfinite(p_ext.grad).all().item())
        assert e_ext.grad.tolist() == pytest.approx([1.0 / 3.0, 1.0 / 3.0], abs=1e-14)
        exp_p_grad = -(4.0 / 9.0) * math.ldexp(1.0, 1023)
        assert p_ext.grad.tolist() == pytest.approx([exp_p_grad, exp_p_grad], rel=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        bad_name=st.sampled_from(["PERP", "CRYPTO_PERP", "SPOT", "SINGLE_STOCK_CN"]),
        spoof_int=st.sampled_from([1, 2, 3, 4]),
    )
    def test_prop_p1_b3_new1_panel_and_scalar_graph_reject_enum_and_str_uniformly(
        self, bad_name: str, spoof_int: int
    ) -> None:
        Feed = IntEnum("Feed", {bad_name: spoof_int})
        foreign_val = Feed[bad_name]
        canon_enum = {
            "PERP": InstrumentType.CRYPTO_PERP,
            "CRYPTO_PERP": InstrumentType.CRYPTO_PERP,
            "SPOT": InstrumentType.CRYPTO_SPOT,
            "SINGLE_STOCK_CN": InstrumentType.SINGLE_STOCK_CN,
        }[bad_name]
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        ts = np.array([[t0], [t0 + NS_PER_HOUR]], dtype=np.int64)
        rets = np.array([[0.01], [-0.01]], dtype=np.float64)

        # ALL THREE representations MUST raise FM8IsolationViolationError on BOTH panel & records!
        for rep in (bad_name, canon_enum, foreign_val):
            with pytest.raises(FM8IsolationViolationError):
                StatisticalBarPanel(
                    bar_avail_ts_ns=ts,
                    returns=rets,
                    asset_uids=np.array([101], dtype=np.int64),
                    market_ids=[MarketId.US_EQ],  # type: ignore[arg-type]
                    instrument_types=[rep],  # type: ignore[arg-type]
                )
            with pytest.raises(FM8IsolationViolationError):
                GraphNodeState(
                    101,
                    MarketId.US_EQ,
                    rep,
                    t0,
                    t0,  # type: ignore[arg-type]
                )
            with pytest.raises(FM8IsolationViolationError):
                MacroFactorExposureRecord(
                    101,
                    MarketId.US_EQ,
                    rep,
                    "DXY",
                    1.0,
                    t0,  # type: ignore[arg-type]
                )

        # Plain signed-int NumPy arrays stay supported; unsigned arrays still raise TypeError!
        panel_ok = StatisticalBarPanel(
            bar_avail_ts_ns=ts,
            returns=rets,
            asset_uids=np.array([101], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        )
        assert int(panel_ok.instrument_types[0]) == int(InstrumentType.SINGLE_STOCK_US)
        with pytest.raises(TypeError):
            StatisticalBarPanel(
                bar_avail_ts_ns=ts,
                returns=rets,
                asset_uids=np.array([101], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.uint64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        offset_exp=st.sampled_from([30, 45, 53]),
        n_rows=st.sampled_from([16, 64]),
    )
    def test_prop_p1_b3_new2_and_p2_b3_add2_high_offset_alternating_exact_corr_and_std(
        self, offset_exp: int, n_rows: int
    ) -> None:
        # Exact Astra witness (offset_exp=53, n_rows=64): M=2^53, alternating M-1, M vs reversed y!
        m_val = float(1 << offset_exp)
        u_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "HO_CN")
        u_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "HO_US")
        base_t = _utc_ns(2023, 3, 1, 2, 0)
        ts_cn = np.array([base_t + i * NS_PER_DAY for i in range(n_rows)], dtype=np.int64)
        ts_us = ts_cn + 12 * NS_PER_HOUR

        x = np.where(np.arange(n_rows) % 2 == 0, m_val - 1.0, m_val)
        y = np.where(np.arange(n_rows) % 2 == 0, m_val, m_val - 1.0)

        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=1.0,
                layer3_weight=0.0,
                layer2_lag_weight=0.4,
            )
        )
        gr.set_statistical_panel(
            StatisticalBarPanel(
                bar_avail_ts_ns=np.column_stack([ts_cn, ts_us]),
                returns=np.column_stack([x, y]),
                asset_uids=np.array([u_cn, u_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(
                    [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=np.int64,
                ),
            )
        )
        nds = [
            GraphNodeState(
                u_cn,
                MarketId.CN_A,
                InstrumentType.SINGLE_STOCK_CN,
                int(ts_cn[-1]),
                int(ts_cn[-1]),
                2.0,
            ),
            GraphNodeState(
                u_us,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                int(ts_us[-1]),
                int(ts_us[-1]),
                0.0,
            ),
        ]
        prop, snap = gr.propagate_signals_fp64(nds)
        assert len(snap.neighbors_by_dst[u_us]) == 1
        assert snap.neighbors_by_dst[u_us][0].w_l2_signed == pytest.approx(-0.4, rel=1e-12)
        assert prop[u_us] == pytest.approx(-4.0 / 7.0, rel=1e-12)

        # P2-B3-Add2: exact sample std is 0.5 * sqrt(n_rows / (n_rows - 1)) (~0.503953 for 64 rows).
        # With min_std=0.6 BOTH RMT and rectangular lead-lag MUST mark columns inactive!
        mat_dup = np.column_stack([x, x])
        c_hi, d_hi = rmt_marchenko_pastur_denoise_corr_fp64(mat_dup, min_std=0.6)
        assert d_hi.n_assets_active == 0
        assert np.array_equal(c_hi, np.eye(2, dtype=np.float64))
        m_hi = rmt_rectangular_lead_lag_fp64(mat_dup[:-1], mat_dup[1:], min_std=0.6)
        assert np.array_equal(m_hi, np.zeros((2, 2), dtype=np.float64))

        # Positive control: min_std=0.4 (< 0.503953) keeps both columns active!
        _, d_lo = rmt_marchenko_pastur_denoise_corr_fp64(mat_dup, min_std=0.4)
        assert d_lo.n_assets_active == 2

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exp_a=st.sampled_from([200, 400, 600]),
    )
    def test_prop_p1_b3_add2_disjoint_extreme_attention_both_graph_and_fuser(
        self, exp_a: int
    ) -> None:
        # Exact Astra witness (exp_a=600): d_h=4, A=2^600, q=[A,0,1,0], k1=[0,A,2,0], k2=0 ->
        # dot = 1.0; graph attn ≈ 0.730730 (with ln2 prior), fuser attn ≈ 0.730986!
        a_val = math.ldexp(1.0, exp_a)
        cap = 30.0
        t_ok = _utc_ns(2023, 6, 15, 14, 0)

        # --- 1. Graph attention witness ---
        u_lo, u_mid, u_hi = sorted(
            [
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DA_0"),
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DA_1"),
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DA_2"),
            ]
        )
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        gr.add_fundamental_edge(FundamentalEdgeRecord(u_lo, u_hi, t_ok, base_weight=1.0))
        gr.add_fundamental_edge(FundamentalEdgeRecord(u_mid, u_hi, t_ok, base_weight=1.0))
        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(
                d_model=4, n_heads=1, max_neighbors=2, softcap=cap, init_seed=51
            )
        ).double()
        # Use unit-RMS input rows: u_hi -> [1, 0, 0, 0] (RMSNorm=[2,0,0,0] approx),
        # u_lo -> [0, 1, 0, 0], u_mid -> [0, 0, 1, 0] so w_q/w_k map cleanly to exact vectors!
        rms_one = math.sqrt(0.25 + 1e-6)
        with torch.no_grad():
            mp.pre_norm_weight.fill_(1.0)
            mp.w_q.weight.zero_()
            # For x=[1,0,0,0], h_norm = [1/rms_one, 0, 0, 0] -> w_q[:, 0] * (1/rms_one) = [A,0,1,0]
            mp.w_q.weight[0, 0] = a_val * rms_one
            mp.w_q.weight[2, 0] = 1.0 * rms_one
            mp.w_k.weight.zero_()
            # For x=[0,1,0,0], h_norm = [0, 1/rms_one, 0, 0] -> w_k[:, 1] * (1/rms_one) = [0,A,2,0]
            mp.w_k.weight[1, 1] = a_val * rms_one
            mp.w_k.weight[2, 1] = 2.0 * rms_one
            mp.w_edge_bias.weight.zero_()
            mp.w_edge_bias.bias.zero_()
            mp.w_v.weight.zero_()
            mp.w_v.weight[0, 0] = 1.0
            mp.w_edge_val.weight.zero_()
            mp.w_out.weight.zero_()
        x_g = torch.tensor(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        _, g_diag = mp(
            x_g,
            asset_uid=torch.tensor([u_lo, u_mid, u_hi], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US_EQ)] * 3, dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US)] * 3, dtype=torch.int64
            ),
            avail_ts_ns=torch.tensor([t_ok] * 3, dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok] * 3, dtype=torch.int64),
            graph=gr,
            return_diagnostics=True,
        )
        assert g_diag.attention_weights_fp64 is not None
        l0_g = cap * math.tanh((1.0 + math.log(2.0)) / cap)
        l1_g = cap * math.tanh(math.log(2.0) / cap)
        exp_g0 = math.exp(l0_g - max(l0_g, l1_g)) / (
            math.exp(l0_g - max(l0_g, l1_g)) + math.exp(l1_g - max(l0_g, l1_g))
        )
        attn_g = g_diag.attention_weights_fp64[2, 0].tolist()
        assert attn_g[0] == pytest.approx(exp_g0, abs=1e-6)
        assert attn_g[1] == pytest.approx(1.0 - exp_g0, abs=1e-6)
        assert attn_g[0] == pytest.approx(0.730730, abs=1e-5)

        # --- 2. Fuser attention witness ---
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=4,
                surprise_dim=2,
                scalar_dim=2,
                micro_dim=3,
                n_heads=1,
                softcap=cap,
                init_seed=52,
            )
        ).double()
        with torch.no_grad():
            fuser.narr_proj.weight.zero_()
            fuser.narr_proj.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
            fuser.narr_norm_weight.fill_(1.0)
            fuser.micro_proj.weight.zero_()
            fuser.micro_proj.weight[1, 0] = 1.0  # bar 0 has ofi=1 -> tok=[0,1,0,0]; bar 1 -> 0
            fuser.micro_proj.bias.zero_()
            fuser.horizon_embed.weight.zero_()
            fuser.w_q.weight.zero_()
            fuser.w_q.weight[0, 0] = a_val * rms_one
            fuser.w_q.weight[2, 0] = 1.0 * rms_one
            fuser.w_k.weight.zero_()
            fuser.w_k.weight[1, 1] = a_val
            fuser.w_k.weight[2, 1] = 2.0
            fuser.w_v.weight.zero_()
            fuser.w_v.weight[0, 0] = 1.0
            fuser.w_out.weight.zero_()
        micro_b = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64)
        _, f_diag = fuser(
            torch.ones((1, 4), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            micro_b,
            torch.tensor([[t_ok, t_ok + NS_PER_MINUTE]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok + NS_PER_MINUTE], dtype=torch.int64),
            return_diagnostics=True,
        )
        assert f_diag.attention_weights_fp64 is not None
        l0_f = cap * math.tanh(1.0 / cap)
        exp_f0 = 1.0 / (1.0 + math.exp(-l0_f))
        attn_f = f_diag.attention_weights_fp64[0, 0].tolist()
        assert attn_f[0] == pytest.approx(exp_f0, abs=1e-6)
        assert attn_f[1] == pytest.approx(1.0 - exp_f0, abs=1e-6)
        assert attn_f[0] == pytest.approx(0.730986, abs=1e-5)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_edges=st.sampled_from([2, 11, 20]),
        small_exp=st.sampled_from([-200, -100, -50]),
    )
    def test_prop_p1_b3_add3_propagate_many_dbl_max_and_unequal_scale_weights(
        self, n_edges: int, small_exp: int
    ) -> None:
        dbl_max = sys.float_info.max
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        u_dst = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_DST")

        # Witness 1: 11 (or n_edges) weight-1e308 edges carrying DBL_MAX -> finite DBL_MAX!
        gr1 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0, max_neighbors=32
            )
        )
        nodes1 = [
            GraphNodeState(u_dst, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 0.0)
        ]
        for idx in range(n_edges):
            u_src = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"P5_S{idx}")
            gr1.add_fundamental_edge(FundamentalEdgeRecord(u_src, u_dst, t_ok, base_weight=1e308))
            nodes1.append(
                GraphNodeState(
                    u_src, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, dbl_max
                )
            )
        prop1, _ = gr1.propagate_signals_fp64(nodes1)
        assert math.isfinite(prop1[u_dst])
        assert prop1[u_dst] == dbl_max

        # Witness 2: edge_eps=0, weights [2^900, 2^small_exp], signals [0, 2^900] -> 2^small_exp!
        u_a = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_UA")
        u_b = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_UB")
        w_hi = math.ldexp(1.0, 900)
        w_lo = math.ldexp(1.0, small_exp)
        gr2 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0, edge_eps=0.0
            )
        )
        gr2.add_fundamental_edge(FundamentalEdgeRecord(u_a, u_dst, t_ok, base_weight=w_hi))
        gr2.add_fundamental_edge(FundamentalEdgeRecord(u_b, u_dst, t_ok, base_weight=w_lo))
        nodes2 = [
            GraphNodeState(u_a, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 0.0),
            GraphNodeState(u_b, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, w_hi),
            GraphNodeState(u_dst, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_ok, t_ok, 0.0),
        ]
        prop2, _ = gr2.propagate_signals_fp64(nodes2)
        assert prop2[u_dst] == pytest.approx(w_lo, rel=1e-12, abs=0.0)

    def test_p1_b3_add4_convex_baseline_and_subnormal_momentum_ratio(self) -> None:
        dbl_max = sys.float_info.max
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P5_CONV")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)

        # Witness 1 (Astra): 2 history events 1ns before pub with DBL_MAX, consensus=-DBL_MAX,
        # default config (w_h ≈ 0.52), target=0.0 -> representable ~7.19e306 baseline & finite!
        hist = [
            NarrativeEventRecord(
                "h1",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - 1,
                t_pub - 1,
                np.array([1.0, 0.0], dtype=np.float64),
                dbl_max,
            ),
            NarrativeEventRecord(
                "h2",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - 1,
                t_pub - 1,
                np.array([1.0, 0.0], dtype=np.float64),
                dbl_max,
            ),
        ]
        tgt = NarrativeEventRecord(
            "t_conv",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub,
            t_pub,
            np.array([0.0, 1.0], dtype=np.float64),
            0.0,
        )
        obs = [
            PreEventMarketObservation(
                uid,
                MarketId.US_EQ,
                t_pub - NS_PER_HOUR,
                t_pub - 1,
                price_runup_5d_1d=0.0,
                macro_consensus=-dbl_max,
            )
        ]
        res = SurpriseResidualDecomposer().decompose_event(
            tgt, decision_ts_ns=t_pub, history_events=hist, pre_event_market_obs=obs
        )
        assert math.isfinite(res.expected_prior.expected_signal)
        assert res.expected_prior.expected_signal == pytest.approx(7.19e306, rel=1e-2)
        assert math.isfinite(res.raw_surprise)
        assert math.isfinite(res.standardized_surprise)
        assert math.isfinite(res.effective_surprise)

        # Witness 2 (Astra): momentum and both vol floors = 2^-1074 -> ratio = 0.5 (NOT 0.0)!
        sub = 2.0**-1074
        cfg_sub = SurpriseDecomposerConfig(
            vol_floor_annual=sub,
            vol_5d_floor=sub,
            hist_tone_weight=0.0,
            runup_prior_weight=0.0,
            sector_runup_weight=0.0,
            momentum_20d_weight=1.0,
            skew_prior_weight=0.0,
        )
        res_sub = SurpriseResidualDecomposer(cfg_sub).decompose_event(
            tgt,
            decision_ts_ns=t_pub,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t_pub - NS_PER_HOUR,
                    t_pub - 1,
                    price_runup_5d_1d=0.0,
                    momentum_20d=sub,
                )
            ],
        )
        assert res_sub.expected_prior.expected_signal == pytest.approx(math.asinh(0.5), rel=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        dxy_beta=st.sampled_from([0.0, 1e-4]),
        n_shocks=st.sampled_from([2, 5]),
    )
    def test_prop_p1_b3_new4_zero_and_small_beta_macro_shock_isolation(
        self, dxy_beta: float, n_shocks: int
    ) -> None:
        # Exact Astra witness (dxy_beta=0.0, n_shocks=2): RATES_10Y_2Y=1, DXY=0 + two 1e308 DXY
        # shocks 1ns apart -> snapshot succeeds with exact edge weight 1.0!
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "M4_A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "M4_B")
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0, layer2_weight=0.0, layer3_weight=1.0, macro_base_coupling=1.0
            )
        )
        for u in (u0, u1):
            gr.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RATES_10Y_2Y", 1.0, t0
                )
            )
            gr.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", dxy_beta, t0
                )
            )
        for k in range(n_shocks):
            gr.add_macro_shock(
                MacroShockRecord(
                    "DXY", shock_zscore=1e308, avail_ts_ns=t0 + k, half_life_hours=48.0
                )
            )
        # Test at the EXACT timestamp of the last shock (t0 + n_shocks - 1) as well as +1ns!
        for t_dec in (t0 + n_shocks - 1, t0 + n_shocks):
            nds = [
                GraphNodeState(
                    u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 1.0
                ),
                GraphNodeState(
                    u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_dec, t_dec, 0.0
                ),
            ]
            snap = gr.build_causal_snapshot(nds)
            assert len(snap.neighbors_by_dst[u1]) == 1
            w_edge = snap.neighbors_by_dst[u1][0].w_l3_signed
            assert math.isfinite(w_edge)
            if dxy_beta == 0.0:
                assert w_edge == 1.0
            else:
                b_norm = dxy_beta / math.hypot(1.0, dxy_beta)
                exp_w = 1.0 + (b_norm * b_norm) * float(n_shocks) * 1e308
                assert w_edge == pytest.approx(exp_w, rel=1e-11)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        bad_ofi=st.sampled_from([1e100, -1e100, 1e308]),
    )
    def test_prop_p2_b3_new2_pack_micro_bars_rejects_fp32_overflow(self, bad_ofi: float) -> None:
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PACK_OVF")
        t_arr = _utc_ns(2023, 6, 15, 14, 0)
        bar = PostArrivalMicroBar(
            uid,
            MarketId.US_EQ,
            t_arr + NS_PER_MINUTE,
            horizon_minutes=1,
            ofi=bad_ofi,
            jv=0.01,
            spread_expansion=0.1,
        )
        with pytest.raises(OverflowError, match="float32"):
            pack_post_arrival_micro_bars(
                [bar],
                asset_uid=uid,
                market_id=MarketId.US_EQ,
                arrival_ts_ns=t_arr,
                decision_ts_ns=t_arr + 5 * NS_PER_MINUTE,
            )


# ===========================================================================
# PASS 6B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 18 ITEMS)
# ===========================================================================


class TestPass6BAuditClosures:
    """Exact Astra Pass 6B-B3 witnesses + deterministic Hypothesis closures (12 P1 + 6 P2)."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exp_big=st.sampled_from([300, 500, 700]),
        exp_small=st.sampled_from([-500, -300, -100]),
    )
    def test_prop_p1_b3_8_and_p1_new7_new8_both_placements_clip_and_gradgradcheck(
        self, exp_big: int, exp_small: int
    ) -> None:
        big_v = math.ldexp(1.0, exp_big)
        small_v = math.ldexp(1.0, exp_small)
        eps_s = math.ldexp(1.0, -600)

        # P1-B3-8 BOTH placements in Torch AND NumPy DGKS:
        # (a) small coord in event: e=[2^700, 2^-500], p=[2^700, 0] -> exact [0, 2^-500]
        # (b) small coord in prior: e=[2^700, 0], p=[2^700, 2^-500] -> exact [0, -2^-500]
        out_ev = smooth_orthogonal_surprise_torch(
            torch.tensor([big_v, small_v], dtype=torch.float64),
            torch.tensor([big_v, 0.0], dtype=torch.float64),
            eps=eps_s,
        )
        out_pr = smooth_orthogonal_surprise_torch(
            torch.tensor([big_v, 0.0], dtype=torch.float64),
            torch.tensor([big_v, small_v], dtype=torch.float64),
            eps=eps_s,
        )
        # Exact analytical residual for e=[2^B, 0], p=[2^B, 2^S] is [2^(2S-B), -2^S]
        # (for B=700, S=-500 -> 2^-1700 rounds to exact 0.0 -> [0.0, -2^-500]!).
        exp_r0_pr = math.ldexp(1.0, 2 * exp_small - exp_big)
        assert torch.equal(out_ev, torch.tensor([0.0, small_v], dtype=torch.float64))
        assert torch.equal(out_pr, torch.tensor([exp_r0_pr, -small_v], dtype=torch.float64))

        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_DGKS")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)
        dec = SurpriseResidualDecomposer()
        res_ev = dec.decompose_event(
            NarrativeEventRecord(
                "te",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub,
                t_pub,
                np.array([big_v, small_v], dtype=np.float64),
                1.0,
            ),
            decision_ts_ns=t_pub,
            history_events=[
                NarrativeEventRecord(
                    "he",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_pub - 1,
                    t_pub - 1,
                    np.array([big_v, 0.0], dtype=np.float64),
                    1.0,
                )
            ],
        )
        res_pr = dec.decompose_event(
            NarrativeEventRecord(
                "tp",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub,
                t_pub,
                np.array([big_v, 0.0], dtype=np.float64),
                1.0,
            ),
            decision_ts_ns=t_pub,
            history_events=[
                NarrativeEventRecord(
                    "hp",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_pub - 1,
                    t_pub - 1,
                    np.array([big_v, small_v], dtype=np.float64),
                    1.0,
                )
            ],
        )
        assert np.array_equal(
            res_ev.narrative_surprise_embedding, np.array([0.0, small_v], dtype=np.float64)
        )
        assert np.array_equal(
            res_pr.narrative_surprise_embedding, np.array([exp_r0_pr, -small_v], dtype=np.float64)
        )

        # P1-New-7: A=2^1023, e=[7A/4, 7A/4], p=[1, 0.5], eps=0.25 -> exact [-A/4, +3A/4]!
        a_v = math.ldexp(1.0, 1023)
        out_n7 = smooth_orthogonal_surprise_torch(
            torch.tensor([1.75 * a_v, 1.75 * a_v], dtype=torch.float64),
            torch.tensor([1.0, 0.5], dtype=torch.float64),
            eps=0.25,
        )
        assert torch.equal(out_n7, torch.tensor([-0.25 * a_v, 0.75 * a_v], dtype=torch.float64))

        # P1-New-8: exact mixed 2nd derivative d^2 r / (de dp) = -0.5 at e=p=eps=1 + gradgradcheck!
        e1 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        p1 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        r1 = smooth_orthogonal_surprise_torch(e1, p1, eps=1.0)
        (de1,) = torch.autograd.grad(r1, e1, create_graph=True)
        assert float(de1.item()) == pytest.approx(0.5, abs=1e-14)
        (d2_ep,) = torch.autograd.grad(de1, p1)
        assert float(d2_ep.item()) == pytest.approx(-0.5, abs=1e-14)
        if exp_big == 300 and exp_small == -100:
            e_gg = torch.tensor([0.8, -0.5], dtype=torch.float64, requires_grad=True)
            p_gg = torch.tensor([0.6, 0.9], dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradgradcheck(
                lambda x, y: smooth_orthogonal_surprise_torch(x, y, eps=0.5), (e_gg, p_gg)
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_rows=st.sampled_from([16, 64]),
    )
    def test_prop_p1_b3_new2_and_p2_2_exact_corr_cutoff_and_order_independent_min_std(
        self, n_rows: int
    ) -> None:
        # P1-B3-New2: 64-row M=2^53 alternating with layer2_min_abs_corr = 1 - 2^-53 clears cutoff!
        m_val = float(1 << 53)
        u_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "P6_CN")
        u_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_US")
        base_t = _utc_ns(2023, 3, 1, 2, 0)
        ts_cn = np.array([base_t + i * NS_PER_DAY for i in range(n_rows)], dtype=np.int64)
        ts_us = ts_cn + 12 * NS_PER_HOUR
        x = np.where(np.arange(n_rows) % 2 == 0, m_val - 1.0, m_val)
        y = np.where(np.arange(n_rows) % 2 == 0, m_val, m_val - 1.0)
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=1.0,
                layer3_weight=0.0,
                layer2_lag_weight=0.4,
                layer2_min_abs_corr=1.0 - 2.0**-53,
            )
        )
        gr.set_statistical_panel(
            StatisticalBarPanel(
                bar_avail_ts_ns=np.column_stack([ts_cn, ts_us]),
                returns=np.column_stack([x, y]),
                asset_uids=np.array([u_cn, u_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(
                    [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=np.int64,
                ),
            )
        )
        nds = [
            GraphNodeState(
                u_cn,
                MarketId.CN_A,
                InstrumentType.SINGLE_STOCK_CN,
                int(ts_cn[-1]),
                int(ts_cn[-1]),
                2.0,
            ),
            GraphNodeState(
                u_us,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                int(ts_us[-1]),
                int(ts_us[-1]),
                0.0,
            ),
        ]
        prop, snap = gr.propagate_signals_fp64(nds)
        assert len(snap.neighbors_by_dst[u_us]) == 1
        assert snap.neighbors_by_dst[u_us][0].w_l2_signed == -0.4
        assert prop[u_us] == pytest.approx(-4.0 / 7.0, rel=1e-14)

        # P2-2: [0]*8 + [21] and [21] + [0]*8 have EXACT sample std == 7.0 -> BOTH inactive at 7.0!
        for vec in ([0.0] * 8 + [21.0], [21.0] + [0.0] * 8):
            mat = np.column_stack([vec, vec])
            c_eq, d_eq = rmt_marchenko_pastur_denoise_corr_fp64(mat, min_std=7.0)
            assert d_eq.n_assets_active == 0
            assert np.array_equal(c_eq, np.eye(2, dtype=np.float64))
            m_eq = rmt_rectangular_lead_lag_fp64(mat, mat, min_std=7.0)
            assert np.array_equal(m_eq, np.zeros((2, 2), dtype=np.float64))

    def test_p1_b3_add2_cancelling_large_products_attention_graph_and_fuser(self) -> None:
        # Exact Astra witness: A=2^600, q=[A,A,1,0], k1=[A,-A,2,0], k2=0 -> 0.730730 / 0.730986!
        a_val = math.ldexp(1.0, 600)
        cap = 30.0
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        rms_one = math.sqrt(0.25 + 1e-6)

        u_lo, u_mid, u_hi = sorted(
            [
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CA_0"),
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CA_1"),
                _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CA_2"),
            ]
        )
        gr = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        gr.add_fundamental_edge(FundamentalEdgeRecord(u_lo, u_hi, t_ok, base_weight=1.0))
        gr.add_fundamental_edge(FundamentalEdgeRecord(u_mid, u_hi, t_ok, base_weight=1.0))
        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(
                d_model=4, n_heads=1, max_neighbors=2, softcap=cap, init_seed=61
            )
        ).double()
        with torch.no_grad():
            mp.pre_norm_weight.fill_(1.0)
            mp.w_q.weight.zero_()
            mp.w_q.weight[0, 0] = a_val * rms_one
            mp.w_q.weight[1, 0] = a_val * rms_one
            mp.w_q.weight[2, 0] = 1.0 * rms_one
            mp.w_k.weight.zero_()
            mp.w_k.weight[0, 1] = a_val * rms_one
            mp.w_k.weight[1, 1] = -a_val * rms_one
            mp.w_k.weight[2, 1] = 2.0 * rms_one
            mp.w_edge_bias.weight.zero_()
            mp.w_edge_bias.bias.zero_()
            mp.w_v.weight.zero_()
            mp.w_v.weight[0, 0] = 1.0
            mp.w_edge_val.weight.zero_()
            mp.w_out.weight.zero_()
        x_g = torch.tensor(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        _, g_diag = mp(
            x_g,
            asset_uid=torch.tensor([u_lo, u_mid, u_hi], dtype=torch.int64),
            market_id=torch.tensor([int(MarketId.US_EQ)] * 3, dtype=torch.int64),
            instrument_type=torch.tensor(
                [int(InstrumentType.SINGLE_STOCK_US)] * 3, dtype=torch.int64
            ),
            avail_ts_ns=torch.tensor([t_ok] * 3, dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok] * 3, dtype=torch.int64),
            graph=gr,
            return_diagnostics=True,
        )
        assert g_diag.attention_weights_fp64 is not None
        assert g_diag.attention_weights_fp64[2, 0, 0].item() == pytest.approx(0.730730, abs=1e-5)

        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=4,
                surprise_dim=2,
                scalar_dim=2,
                micro_dim=3,
                n_heads=1,
                softcap=cap,
                init_seed=62,
            )
        ).double()
        with torch.no_grad():
            fuser.narr_proj.weight.zero_()
            fuser.narr_proj.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
            fuser.narr_norm_weight.fill_(1.0)
            fuser.micro_proj.weight.zero_()
            fuser.micro_proj.weight[1, 0] = 1.0
            fuser.micro_proj.bias.zero_()
            fuser.horizon_embed.weight.zero_()
            fuser.w_q.weight.zero_()
            fuser.w_q.weight[0, 0] = a_val * rms_one
            fuser.w_q.weight[1, 0] = a_val * rms_one
            fuser.w_q.weight[2, 0] = 1.0 * rms_one
            fuser.w_k.weight.zero_()
            fuser.w_k.weight[0, 1] = a_val
            fuser.w_k.weight[1, 1] = -a_val
            fuser.w_k.weight[2, 1] = 2.0
            fuser.w_v.weight.zero_()
            fuser.w_v.weight[0, 0] = 1.0
            fuser.w_out.weight.zero_()
        _, f_diag = fuser(
            torch.ones((1, 4), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64),
            torch.tensor([[t_ok, t_ok + NS_PER_MINUTE]], dtype=torch.int64),
            pub_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            arrival_ts_ns=torch.tensor([t_ok], dtype=torch.int64),
            decision_ts_ns=torch.tensor([t_ok + NS_PER_MINUTE], dtype=torch.int64),
            return_diagnostics=True,
        )
        assert f_diag.attention_weights_fp64 is not None
        assert f_diag.attention_weights_fp64[0, 0, 0].item() == pytest.approx(0.730986, abs=1e-5)

    def test_p1_b3_add3_signed_cancellation_and_three_weight_dbl_max(self) -> None:
        dbl_max = sys.float_info.max
        t_ok = _utc_ns(2023, 6, 15, 14, 0)
        u_dst = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_DST")

        # Witness A: M=2^27, w=[M+1, M], s=[M-1, -M] -> exact -1 / (2M + 2)!
        m = float(1 << 27)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_S0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_S1")
        gr1 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        gr1.add_fundamental_edge(FundamentalEdgeRecord(u0, u_dst, t_ok, base_weight=m + 1.0))
        gr1.add_fundamental_edge(FundamentalEdgeRecord(u1, u_dst, t_ok, base_weight=m))
        us_inst = InstrumentType.SINGLE_STOCK_US
        prop1, _ = gr1.propagate_signals_fp64(
            [
                GraphNodeState(u0, MarketId.US_EQ, us_inst, t_ok, t_ok, m - 1.0),
                GraphNodeState(u1, MarketId.US_EQ, us_inst, t_ok, t_ok, -m),
                GraphNodeState(u_dst, MarketId.US_EQ, us_inst, t_ok, t_ok, 0.0),
            ]
        )
        assert prop1[u_dst] == float(Fraction(-1, 2 * (1 << 27) + 2))

        # Witness B: three weights 1.4*2^100 carrying DBL_MAX -> exact == DBL_MAX!
        u2 = _uid(MarketId.US_EQ, us_inst, "P6_S2")
        w_b = 1.4 * math.ldexp(1.0, 100)
        gr2 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0)
        )
        for u in (u0, u1, u2):
            gr2.add_fundamental_edge(FundamentalEdgeRecord(u, u_dst, t_ok, base_weight=w_b))
        prop2, _ = gr2.propagate_signals_fp64(
            [
                GraphNodeState(u0, MarketId.US_EQ, us_inst, t_ok, t_ok, dbl_max),
                GraphNodeState(u1, MarketId.US_EQ, us_inst, t_ok, t_ok, dbl_max),
                GraphNodeState(u2, MarketId.US_EQ, us_inst, t_ok, t_ok, dbl_max),
                GraphNodeState(u_dst, MarketId.US_EQ, us_inst, t_ok, t_ok, 0.0),
            ]
        )
        assert prop2[u_dst] == dbl_max

    def test_p1_b3_add4_and_p1_new9_new11_new12_p2_4_narrative_exact_reductions(self) -> None:
        dbl_max = sys.float_info.max
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_NARR")
        t_pub = _utc_ns(2023, 6, 15, 14, 0)

        # P1-B3-Add4 (a): 11 equal DBL_MAX histories + consensus=-DBL_MAX + target=0 -> ~4.377e307!
        hist11 = [
            NarrativeEventRecord(
                f"h_{i}",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - 1,
                t_pub - 1,
                np.array([dbl_max, 0.0], dtype=np.float64),
                dbl_max,
            )
            for i in range(11)
        ]
        tgt0 = NarrativeEventRecord(
            "t0",
            uid,
            MarketId.US_EQ,
            "news",
            t_pub,
            t_pub,
            np.array([0.0, 1.0], dtype=np.float64),
            0.0,
        )
        res11 = SurpriseResidualDecomposer().decompose_event(
            tgt0,
            decision_ts_ns=t_pub,
            history_events=hist11,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t_pub - NS_PER_HOUR,
                    t_pub - 1,
                    price_runup_5d_1d=0.0,
                    macro_consensus=-dbl_max,
                )
            ],
        )
        assert res11.expected_prior.expected_embedding[0] == dbl_max
        assert res11.expected_prior.trailing_tone_ewma == dbl_max
        assert res11.expected_prior.expected_signal == pytest.approx(4.377e307, rel=1e-2)
        assert math.isfinite(res11.standardized_surprise)

        # P1-B3-Add4 (b): w_h = 2^-1074, cons=0, tone=2^1023 -> exact 2^-51!
        cfg_sub_w = SurpriseDecomposerConfig(
            hist_tone_weight=2.0**-1074,
            prior_shrinkage=1e-20,
            runup_prior_weight=0.0,
            sector_runup_weight=0.0,
            momentum_20d_weight=0.0,
            skew_prior_weight=0.0,
        )
        res_sub_w = SurpriseResidualDecomposer(cfg_sub_w).decompose_event(
            tgt0,
            decision_ts_ns=t_pub,
            history_events=[
                NarrativeEventRecord(
                    "h_sub",
                    uid,
                    MarketId.US_EQ,
                    "news",
                    t_pub - 1,
                    t_pub - 1,
                    np.array([1.0, 0.0], dtype=np.float64),
                    math.ldexp(1.0, 1023),
                )
            ],
        )
        assert res_sub_w.expected_prior.expected_signal == math.ldexp(1.0, -51)

        # P1-New-9: 64 alternating 2^53-1, 2^53 history signals -> std=0.503953, surprise=1.984313!
        m53 = float(1 << 53)
        hist64 = [
            NarrativeEventRecord(
                f"h64_{i}",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub - 64 + i,
                t_pub - 64 + i,
                np.array([1.0, 0.0], dtype=np.float64),
                m53 - 1.0 if i % 2 == 0 else m53,
            )
            for i in range(64)
        ]
        cfg_zero_wh = SurpriseDecomposerConfig(hist_tone_weight=0.0)
        res64 = SurpriseResidualDecomposer(cfg_zero_wh).decompose_event(
            NarrativeEventRecord(
                "t64",
                uid,
                MarketId.US_EQ,
                "news",
                t_pub,
                t_pub,
                np.array([0.0, 1.0], dtype=np.float64),
                1.0,
            ),
            decision_ts_ns=t_pub,
            history_events=hist64,
        )
        assert res64.expected_prior.trailing_signal_std == 0.5039526306789697
        assert res64.standardized_surprise == 1.0 / 0.5039526306789697

        # P1-New-11: Integrated OFI [0, 2^900] with weights [2^900, 2^-200] -> exact 2^-200!
        ofi_val = compute_integrated_ofi_fp64(
            [0.0, math.ldexp(1.0, 900)],
            pc1_weights=[math.ldexp(1.0, 900), math.ldexp(1.0, -200)],
        )
        assert ofi_val == math.ldexp(1.0, -200)

        # P1-New-12: 3 causal bars with ofi=DBL_MAX, jv=0, spread=0 -> exact DBL_MAX!
        bars3 = [
            PostArrivalMicroBar(
                uid,
                MarketId.US_EQ,
                t_pub + (i + 1) * NS_PER_MINUTE,
                horizon_minutes=1,
                ofi=dbl_max,
                jv=0.0,
                spread_expansion=0.0,
            )
            for i in range(3)
        ]
        summ3 = summarize_microstructure_confirmation(
            bars3,
            asset_uid=uid,
            market_id=MarketId.US_EQ,
            arrival_ts_ns=t_pub,
            decision_ts_ns=t_pub + 5 * NS_PER_MINUTE,
        )
        assert summ3.mean_ofi == dbl_max
        assert summ3.confirmation_score == dbl_max

        # P2-4: BNS variation on 4 returns 2^-538 -> exact (2^-1074, 2^-1074, 0.0)!
        rv, bv, jv = compute_bns_jump_variation_fp64([math.ldexp(1.0, -538)] * 4)
        assert rv == math.ldexp(1.0, -1074)
        assert bv == math.ldexp(1.0, -1074)
        assert jv == 0.0

    def test_p1_b3_new4_and_p1_new10_layer1_and_layer3_exact_scaling(self) -> None:
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_L3A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P6_L3B")
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]

        # P1-B3-New4: src=[2^700, 2^-500], dst DXY=1, shock=2^1000, base=0, eps=0 -> 2^-200!
        gr_m = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=0.0,
                layer3_weight=1.0,
                macro_base_coupling=0.0,
                edge_eps=0.0,
            )
        )
        gr_m.add_macro_exposure(
            MacroFactorExposureRecord(
                u0,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "RATES_10Y_2Y",
                math.ldexp(1.0, 700),
                t0,
            )
        )
        gr_m.add_macro_exposure(
            MacroFactorExposureRecord(
                u0,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "DXY",
                math.ldexp(1.0, -500),
                t0,
            )
        )
        gr_m.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
            )
        )
        gr_m.add_macro_shock(MacroShockRecord("DXY", math.ldexp(1.0, 1000), t0))
        snap_m = gr_m.build_causal_snapshot(nds)
        assert snap_m.neighbors_by_dst[u1][0].w_l3_signed == math.ldexp(1.0, -200)

        # P1-New-10 (Layer 1): two same-clock relations of 2^1023 with layer1_weight=0.5 -> 2^1023!
        big = math.ldexp(1.0, 1023)
        gr_l1 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(layer1_weight=0.5, layer2_weight=0.0, layer3_weight=0.0)
        )
        gr_l1.add_fundamental_edge(
            FundamentalEdgeRecord(u0, u1, t0, base_weight=big, relation_type="supplier_to_customer")
        )
        gr_l1.add_fundamental_edge(
            FundamentalEdgeRecord(u0, u1, t0, base_weight=big, relation_type="co_mention")
        )
        snap_l1 = gr_l1.build_causal_snapshot(nds)
        assert snap_l1.neighbors_by_dst[u1][0].w_l1_signed == big

        # P1-New-10 (Layer 3): unit loadings, base=2^1023, shock=2^1023, w3=0.5 -> 2^1023!
        gr_l3 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0, layer2_weight=0.0, layer3_weight=0.5, macro_base_coupling=big
            )
        )
        for u in (u0, u1):
            gr_l3.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
                )
            )
        gr_l3.add_macro_shock(MacroShockRecord("DXY", big, t0))
        snap_l3 = gr_l3.build_causal_snapshot(nds)
        assert snap_l3.neighbors_by_dst[u1][0].w_l3_signed == big

    def test_p2_1_p2_5_p2_6_byte_string_panel_int_validation_and_readonly_snapshot(self) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        ts = np.array([[t0], [t0 + NS_PER_HOUR]], dtype=np.int64)
        rets = np.array([[0.01], [-0.01]], dtype=np.float64)

        # P2-1: byte-string panel b"PERP" on US_EQ -> FM8IsolationViolationError; b"SPOT" works!
        with pytest.raises(FM8IsolationViolationError):
            StatisticalBarPanel(
                bar_avail_ts_ns=ts,
                returns=rets,
                asset_uids=np.array([101], dtype=np.int64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(["PERP"], dtype="S4"),
            )
        p_ok = StatisticalBarPanel(
            bar_avail_ts_ns=ts,
            returns=rets,
            asset_uids=np.array([102], dtype=np.int64),
            market_ids=np.array([int(MarketId.CRYPTO_24X7)], dtype=np.int64),
            instrument_types=np.array(["SPOT"], dtype="S4"),
        )
        assert int(p_ok.instrument_types[0]) == int(InstrumentType.CRYPTO_SPOT)

        # P2-5: reject fractional/bool max_neighbors and layer2_lags!
        with pytest.raises(ValueError, match="layer2_lags"):
            DynamicEconomicGraphConfig(layer2_lags=(1.9,))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="layer2_lags"):
            DynamicEconomicGraphConfig(layer2_lags=(True,))
        gr = DynamicEconomicGraphV15()
        with pytest.raises(ValueError, match="max_neighbors"):
            gr.build_causal_snapshot([], max_neighbors=1.9)  # type: ignore[arg-type]

        # P2-6: read-only neighbors_by_dst & rmt_diagnostics + read-only empty snapshot arrays!
        snap_empty = gr.build_causal_snapshot([])
        with pytest.raises(TypeError):
            snap_empty.neighbors_by_dst[999] = ()  # type: ignore[index]
        assert not snap_empty.nbr_indices.flags.writeable
        assert not snap_empty.nbr_weights.flags.writeable
        assert not snap_empty.nbr_signed_weights.flags.writeable
        assert not snap_empty.nbr_edge_features.flags.writeable
        assert not snap_empty.nbr_valid.flags.writeable

        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RO_0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "RO_1")
        gr.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t0, base_weight=1.0))
        snap_one = gr.build_causal_snapshot(
            [
                GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
                GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
            ]
        )
        with pytest.raises(TypeError):
            snap_one.neighbors_by_dst[u1] = ()  # type: ignore[index]


# ===========================================================================
# PASS 7B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 15 ITEMS)
# ===========================================================================


class TestPass7BAuditClosures:
    """Exact Astra Pass 7B-B3 counterexamples (10 P1 + 5 P2) + deterministic properties."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.sampled_from([-600, -300, -50, 0, 50, 300]),
    )
    def test_prop_p1_b3_8_p1_new_8_p2_5_eps_retention_unified_hessian_and_empty_axis(
        self, scale_exp: int
    ) -> None:
        # P1-B3-8 witness (a): scalar e=p=1, eps=2^-27 -> exact 2^-54!
        r_eps = smooth_orthogonal_surprise_torch(
            torch.tensor([1.0], dtype=torch.float64),
            torch.tensor([1.0], dtype=torch.float64),
            eps=math.ldexp(1.0, -27),
        )
        assert float(r_eps.item()) == math.ldexp(1.0, -54)

        # P1-B3-8 witness (b): continuity across 1-ULP step at e=[2^53, 2^53], p=[2^26, 2^26], eps=1
        p_a = math.ldexp(1.0, 26)
        p_b = math.nextafter(p_a, math.inf)
        e_cont = torch.tensor([math.ldexp(1.0, 53), math.ldexp(1.0, 53)], dtype=torch.float64)
        r_a = smooth_orthogonal_surprise_torch(
            e_cont, torch.tensor([p_a, p_a], dtype=torch.float64), eps=1.0
        )
        r_b = smooth_orthogonal_surprise_torch(
            e_cont, torch.tensor([p_b, p_b], dtype=torch.float64), eps=1.0
        )
        assert abs(float(r_a[0].item()) - 1.0) < 1e-14
        assert abs(float(r_b[0].item()) - 1.0) < 1e-14
        assert abs(float(r_a[0].item()) - float(r_b[0].item())) < 1e-14

        # P1-New-8 property: at e=p=eps=2^scale_exp, first derivs are (+0.5, -0.5),
        # mixed d^2/(de dp) = -2^(-scale_exp - 1), pure prior Hessian d^2/dp^2 = +2^(-scale_exp - 1)
        # AND create_graph=False == create_graph=True bit-identically!
        s_val = math.ldexp(1.0, scale_exp)
        e_s = torch.tensor([s_val], dtype=torch.float64, requires_grad=True)
        p_s = torch.tensor([s_val], dtype=torch.float64, requires_grad=True)
        r_s = smooth_orthogonal_surprise_torch(e_s, p_s, eps=s_val)
        de_no, dp_no = torch.autograd.grad(r_s, (e_s, p_s), create_graph=False, retain_graph=True)
        de_cg, dp_cg = torch.autograd.grad(r_s, (e_s, p_s), create_graph=True)
        assert torch.equal(de_no, de_cg) and torch.equal(dp_no, dp_cg)
        assert float(de_cg.item()) == 0.5
        assert float(dp_cg.item()) == -0.5
        (d2_ep,) = torch.autograd.grad(de_cg, p_s, retain_graph=True)
        d2_pe, d2_pp = torch.autograd.grad(dp_cg, (e_s, p_s))
        exp_h = math.ldexp(1.0, -scale_exp - 1)
        assert float(d2_ep.item()) == -exp_h
        assert float(d2_pe.item()) == -exp_h
        assert float(d2_pp.item()) == exp_h

        # P1-New-8 exact create_graph parity witness: e=2^1023, p=eps=1/4, g=1/4 -> -2^1022 BOTH!
        ee = torch.tensor([math.ldexp(1.0, 1023)], dtype=torch.float64, requires_grad=True)
        pe = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
        re = smooth_orthogonal_surprise_torch(ee, pe, eps=0.25)
        g_ext = torch.tensor([0.25], dtype=torch.float64)
        (gp_false,) = torch.autograd.grad(
            re, pe, grad_outputs=g_ext, create_graph=False, retain_graph=True
        )
        (gp_true,) = torch.autograd.grad(re, pe, grad_outputs=g_ext, create_graph=True)
        assert float(gp_false.item()) == -math.ldexp(1.0, 1022)
        assert float(gp_true.item()) == -math.ldexp(1.0, 1022)

        # Multi-row gradgradcheck on exact Fraction VJP
        if scale_exp == 0:
            e_gg = torch.tensor(
                [[0.8, -0.5, 0.3], [-1.1, 0.4, 0.7]], dtype=torch.float64, requires_grad=True
            )
            p_gg = torch.tensor(
                [[0.6, 0.9, -0.2], [0.5, -0.8, 0.1]], dtype=torch.float64, requires_grad=True
            )
            assert torch.autograd.gradgradcheck(
                lambda x, y: smooth_orthogonal_surprise_torch(x, y, eps=0.5), (e_gg, p_gg)
            )

        # P2-5: empty feature axis (1, 0) / (0, 0) rejected; 0-row positive dim (0, 3) works!
        with pytest.raises(ValueError, match="positive feature dimension"):
            smooth_orthogonal_surprise_torch(torch.zeros((1, 0)), torch.zeros((1, 0)))
        with pytest.raises(ValueError, match="positive feature dimension"):
            smooth_orthogonal_surprise_torch(torch.zeros((0, 0)), torch.zeros((0, 0)))
        e_empty = torch.zeros((0, 3), dtype=torch.float64, requires_grad=True)
        p_empty = torch.zeros((0, 3), dtype=torch.float64, requires_grad=True)
        out_empty = smooth_orthogonal_surprise_torch(e_empty, p_empty, eps=1.0)
        assert out_empty.shape == (0, 3)
        out_empty.sum().backward()
        assert e_empty.grad is not None and p_empty.grad is not None

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        small_exp=st.sampled_from([-600, -500, -400, -200]),
        sub_n=st.sampled_from([0, 1, 2, 3, (1 << 52) - 1]),
    )
    def test_prop_p1_new_9_p1_b3_new4_new_p1_1_new_p1_2_exact_rounded_sqrt(
        self, small_exp: int, sub_n: int
    ) -> None:
        dbl_max = sys.float_info.max
        t0 = _utc_ns(2023, 6, 15, 14, 0)

        # P1-New-9 subnormal tie-to-even property: midpoint ((sub_n + 0.5) * 2^-1074)^2!
        mid_f = Fraction(2 * sub_n + 1, 1 << 1075)
        exp_tie_n = sub_n + 1 if (sub_n & 1) else sub_n
        assert _exact_sqrt_fraction_to_fp64(mid_f * mid_f, "sub_tie") == math.ldexp(
            float(exp_tie_n), -1074
        )
        # Exact Astra subnormal boundary witness: 2^-2150 * (1 + 2^-55) -> exact 2^-1074!
        assert _exact_sqrt_fraction_to_fp64(
            Fraction(1, 1 << 2150) * (1 + Fraction(1, 1 << 55)), "sub_witness"
        ) == math.ldexp(1.0, -1074)
        # Exact Astra history dispersion witnesses: [-1, 2^-25, 1] -> 1 + 2^-52;
        # [-DBL_MAX, 5*2^996, DBL_MAX] -> OverflowError!
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_STD")
        dec = SurpriseResidualDecomposer(SurpriseDecomposerConfig(hist_tone_weight=0.0))
        tgt = NarrativeEventRecord(
            "t_std", uid, MarketId.US_EQ, "news", t0, t0, np.array([0.0, 1.0]), 0.0
        )
        hist_1p = [
            NarrativeEventRecord(
                f"h1p_{i}",
                uid,
                MarketId.US_EQ,
                "news",
                t0 - 10 + i,
                t0 - 10 + i,
                np.array([1.0, 0.0]),
                v,
            )
            for i, v in enumerate([-1.0, math.ldexp(1.0, -25), 1.0])
        ]
        res_1p = dec.decompose_event(tgt, decision_ts_ns=t0, history_events=hist_1p)
        assert res_1p.expected_prior.trailing_signal_std == 1.0 + math.ldexp(1.0, -52)

        hist_ovf = [
            NarrativeEventRecord(
                f"hovf_{i}",
                uid,
                MarketId.US_EQ,
                "news",
                t0 - 10 + i,
                t0 - 10 + i,
                np.array([1.0, 0.0]),
                v,
            )
            for i, v in enumerate([-dbl_max, 5.0 * math.ldexp(1.0, 996), dbl_max])
        ]
        with pytest.raises(OverflowError):
            dec.decompose_event(tgt, decision_ts_ns=t0, history_events=hist_ovf)

        # New-P1-1: DGKS novelty_ratio & cosine_alignment preserve exact 2^small_exp (incl. 2^-600)!
        s_v = math.ldexp(1.0, small_exp)
        h_unit = [
            NarrativeEventRecord(
                "hu", uid, MarketId.US_EQ, "news", t0 - 1, t0 - 1, np.array([1.0, 0.0]), 0.0
            )
        ]
        r_nov = dec.decompose_event(
            NarrativeEventRecord(
                "tn", uid, MarketId.US_EQ, "news", t0, t0, np.array([1.0, s_v]), 0.0
            ),
            decision_ts_ns=t0,
            history_events=h_unit,
        )
        assert r_nov.embedding_novelty_ratio == s_v
        r_cos = dec.decompose_event(
            NarrativeEventRecord(
                "tc", uid, MarketId.US_EQ, "news", t0, t0, np.array([s_v, 1.0]), 0.0
            ),
            decision_ts_ns=t0,
            history_events=h_unit,
        )
        assert r_cos.cosine_alignment_with_prior == s_v

        # P1-B3-New4: Layer 3 exact single-rounded sqrt ([1,1]·[1,0] -> 0.7071067811865476;
        # identical [1, 2^-27, 2^-27] with base=DBL_MAX -> exact DBL_MAX)!
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_L3A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_L3B")
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]
        g_r2 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0, layer2_weight=0.0, layer3_weight=1.0, macro_base_coupling=1.0
            )
        )
        g_r2.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
            )
        )
        g_r2.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "HY_OAS", 1.0, t0
            )
        )
        g_r2.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
            )
        )
        assert g_r2.build_causal_snapshot(nds).neighbors_by_dst[u1][0].w_l3_signed == (
            0.7071067811865476
        )

        g_dm = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0, layer2_weight=0.0, layer3_weight=1.0, macro_base_coupling=dbl_max
            )
        )
        e27 = math.ldexp(1.0, -27)
        for u in (u0, u1):
            g_dm.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
                )
            )
            g_dm.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "HY_OAS", e27, t0
                )
            )
            g_dm.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CNY_USD", e27, t0
                )
            )
        assert g_dm.build_causal_snapshot(nds).neighbors_by_dst[u1][0].w_l3_signed == dbl_max

        # New-P1-2: 14 staggered rows corr^2 = 3/7 -> exact 0.6546536707079772 > 0.6546536707079771!
        u_cn = _uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "P7_CM_CN")
        u_us = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_CM_US")
        base_t = t0 - 30 * NS_PER_DAY
        ts_cn = np.array([base_t + i * NS_PER_DAY for i in range(14)], dtype=np.int64)
        ts_us = ts_cn + 12 * NS_PER_HOUR
        y_vec = np.array([1.0, -1.0] * 7, dtype=np.float64)
        x_vec = np.array([1.0, -1.0] * 3 + [0.0] * 8, dtype=np.float64)
        g_cm = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=1.0,
                layer3_weight=0.0,
                layer2_lag_weight=1.0,
                edge_eps=0.6546536707079771,
            )
        )
        g_cm.set_statistical_panel(
            StatisticalBarPanel(
                bar_avail_ts_ns=np.column_stack([ts_cn, ts_us]),
                returns=np.column_stack([x_vec, y_vec]),
                asset_uids=np.array([u_cn, u_us], dtype=np.int64),
                market_ids=np.array([int(MarketId.CN_A), int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array(
                    [int(InstrumentType.SINGLE_STOCK_CN), int(InstrumentType.SINGLE_STOCK_US)],
                    dtype=np.int64,
                ),
            )
        )
        snap_cm = g_cm.build_causal_snapshot(
            [
                GraphNodeState(
                    u_cn,
                    MarketId.CN_A,
                    InstrumentType.SINGLE_STOCK_CN,
                    int(ts_cn[-1]),
                    int(ts_cn[-1]),
                    1.0,
                ),
                GraphNodeState(
                    u_us,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    int(ts_us[-1]),
                    int(ts_us[-1]),
                    0.0,
                ),
            ]
        )
        assert len(snap_cm.neighbors_by_dst[u_us]) == 1
        assert snap_cm.neighbors_by_dst[u_us][0].w_l2_signed == 0.6546536707079772

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        hl_gap=st.sampled_from([900, 1025, 1100, 1400]),
        layer_w_exp=st.sampled_from([900, 1000]),
    )
    def test_prop_p1_b3_add4_p1_new_10_continuous_exponent_decay_and_shrinkage(
        self, hl_gap: int, layer_w_exp: int
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_HL")

        # P1-B3-Add4 (a): histories hl_gap half-lives apart (older 2^1023, newer 0) -> 2^(1023-gap)!
        cfg = SurpriseDecomposerConfig(
            half_life_days=1.0,
            prior_shrinkage=1.0,
            hist_tone_weight=1.0,
            runup_prior_weight=0.0,
            sector_runup_weight=0.0,
            momentum_20d_weight=0.0,
            skew_prior_weight=0.0,
        )
        dec = SurpriseResidualDecomposer(cfg)
        val_big = math.ldexp(1.0, 1023)
        h_old = NarrativeEventRecord(
            "old",
            uid,
            MarketId.US_EQ,
            "news",
            t0 - 1 - hl_gap * NS_PER_DAY,
            t0 - 1 - hl_gap * NS_PER_DAY,
            np.array([val_big, 0.0]),
            val_big,
        )
        h_new = NarrativeEventRecord(
            "new", uid, MarketId.US_EQ, "news", t0 - 1, t0 - 1, np.array([0.0, 0.0]), 0.0
        )
        tgt = NarrativeEventRecord(
            "tgt", uid, MarketId.US_EQ, "news", t0, t0, np.array([0.0, 1.0]), 0.0
        )
        r_gap = dec.decompose_event(tgt, decision_ts_ns=t0, history_events=[h_old, h_new])
        exp_mean = math.ldexp(1.0, 1023 - hl_gap)
        assert r_gap.expected_prior.expected_embedding[0] == exp_mean
        assert r_gap.expected_prior.trailing_tone_ewma == exp_mean

        # P1-B3-Add4 (b): 1 history aged hl_gap half-lives, tone=2^1023, shrink=1, w_h=1, cons=0
        # -> exact 2^(1023 - hl_gap) (for hl_gap=1025 -> exact 0.25)!
        h_one = NarrativeEventRecord(
            "one",
            uid,
            MarketId.US_EQ,
            "news",
            t0 - hl_gap * NS_PER_DAY,
            t0 - hl_gap * NS_PER_DAY,
            np.array([1.0, 0.0]),
            val_big,
        )
        r_one = dec.decompose_event(tgt, decision_ts_ns=t0, history_events=[h_one])
        assert r_one.expected_prior.expected_signal == exp_mean

        # P1-New-10: Layer 1 filing & Layer 3 shock aged hl_gap half-lives with weight=2^layer_w_exp
        # -> exact 2^(layer_w_exp - hl_gap) (for hl_gap=1100, w=2^1000 -> exact 2^-100)!
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_D0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_D1")
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]
        w_big = math.ldexp(1.0, layer_w_exp)
        exp_edge = math.ldexp(1.0, layer_w_exp - hl_gap)

        g_l1 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=w_big, layer2_weight=0.0, layer3_weight=0.0, edge_eps=0.0
            )
        )
        g_l1.add_fundamental_edge(
            FundamentalEdgeRecord(
                u0, u1, t0 - hl_gap * NS_PER_DAY, base_weight=1.0, half_life_days=1.0
            )
        )
        assert g_l1.build_causal_snapshot(nds).neighbors_by_dst[u1][0].w_l1_signed == exp_edge

        g_l3 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=0.0,
                layer3_weight=w_big,
                macro_base_coupling=0.0,
                edge_eps=0.0,
            )
        )
        for u in (u0, u1):
            g_l3.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
                )
            )
        g_l3.add_macro_shock(
            MacroShockRecord("DXY", 1.0, t0 - hl_gap * NS_PER_HOUR, half_life_hours=1.0)
        )
        assert g_l3.build_causal_snapshot(nds).neighbors_by_dst[u1][0].w_l3_signed == exp_edge

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        ofi_x=st.sampled_from([-5.0, -2.0, 0.5, 2.0, 1e100]),
        w_sign=st.sampled_from([-3.5, -1.0, 1.0, 4.0]),
        runup_mag=st.sampled_from([0.5, 2.0, 10.0, 1e100]),
    )
    def test_prop_p1_new_11_new_p1_3_single_ofi_weights_and_cancelling_market_terms(
        self, ofi_x: float, w_sign: float, runup_mag: float
    ) -> None:
        # P1-New-11: single-level OFI MUST honor explicit pc1_weights AND validate norm/length!
        assert compute_integrated_ofi_fp64([2.0], pc1_weights=[-1.0]) == -2.0
        assert compute_integrated_ofi_fp64([ofi_x], pc1_weights=[w_sign]) == (
            ofi_x if w_sign > 0 else -ofi_x
        )
        with pytest.raises(ValueError, match="positive L1 norm"):
            compute_integrated_ofi_fp64([2.0], pc1_weights=[0.0])
        with pytest.raises(ValueError, match="shape"):
            compute_integrated_ofi_fp64([2.0], pc1_weights=[1.0, 2.0])

        # New-P1-3: cancelling DBL_MAX * asinh(+r) + DBL_MAX * asinh(-r) == 0.0 (no Inf - Inf)!
        dbl_max = sys.float_info.max
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        uid = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_CANC")
        cfg_c = SurpriseDecomposerConfig(
            vol_5d_floor=1.0,
            vol_floor_annual=0.15,
            runup_prior_weight=dbl_max,
            sector_runup_weight=dbl_max,
            hist_tone_weight=0.0,
            momentum_20d_weight=0.0,
            skew_prior_weight=0.0,
        )
        res_c = SurpriseResidualDecomposer(cfg_c).decompose_event(
            NarrativeEventRecord(
                "tc", uid, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), 0.0
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    uid,
                    MarketId.US_EQ,
                    t0 - NS_PER_HOUR,
                    t0 - 1,
                    price_runup_5d_1d=runup_mag,
                    sector_runup_5d_1d=-runup_mag,
                )
            ],
        )
        assert res_c.expected_prior.expected_signal == 0.0

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        inv_s=st.sampled_from([0.25, 0.5, 1.0, 2.0]),
        x_step=st.integers(min_value=-3, max_value=3),
    )
    def test_prop_p2_2_p2_3_attention_double_backward_and_bns_pi_interval(
        self, inv_s: float, x_step: int
    ) -> None:
        # P2-2: _scaled_attention_logits_fp64_torch preserves exact 2nd-order graph!
        q = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
        k = torch.tensor([[[[1.0]]]], dtype=torch.float64, requires_grad=True)
        logit = _scaled_attention_logits_fp64_torch(q, k, inv_s)
        (dq,) = torch.autograd.grad(logit.sum(), q, create_graph=True, retain_graph=True)
        (dk,) = torch.autograd.grad(logit.sum(), k, create_graph=True)
        (d2_qk,) = torch.autograd.grad(dq.sum(), k)
        (d2_kq,) = torch.autograd.grad(dk.sum(), q)
        assert float(d2_qk.item()) == inv_s
        assert float(d2_kq.item()) == inv_s
        if inv_s == 1.0 and x_step == 0:
            qb = torch.tensor([[[0.5, -0.3]]], dtype=torch.float64, requires_grad=True)
            kb = torch.tensor(
                [[[[0.7, 0.2], [-0.4, 0.9]]]], dtype=torch.float64, requires_grad=True
            )
            ebb = torch.tensor([[[0.1, -0.2]]], dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradgradcheck(
                lambda qx, kx, ex: _scaled_attention_logits_fp64_torch(qx, kx, 0.5, ex),
                (qb, kb, ebb),
            )

        # P2-3: BNS pi interval eliminates false positive jump on [0.4435644683524968, 1, x]!
        x0 = 0.4435644683524968
        _, _, jv_zero = compute_bns_jump_variation_fp64([x0, 1.0, x0])
        assert jv_zero == 0.0

        # Perturb x0 by x_step ULPs and cross-check sign & value against 80-digit Decimal pi!
        x = x0
        for _ in range(abs(x_step)):
            x = math.nextafter(x, math.inf if x_step > 0 else 0.0)
        rv, bv, jv = compute_bns_jump_variation_fp64([x, 1.0, x])
        with decimal.localcontext() as ctx:
            ctx.prec = 80
            half_pi_d = decimal.Decimal(
                "1.5707963267948966192313216916397514420985846996875529104874722961539082031431045"
            )
            xd = decimal.Decimal.from_float(x)
            rv_d = decimal.Decimal(1) + decimal.Decimal(2) * xd * xd
            bv_d = half_pi_d * (decimal.Decimal(2) * abs(xd))
            jv_d = max(decimal.Decimal(0), rv_d - bv_d)
            assert rv == float(rv_d)
            assert bv == float(bv_d)
            assert jv == float(jv_d)

    def test_p2_4_immutable_snapshot_and_panel_backing_storage(self) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_IMM0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P7_IMM1")
        gr = DynamicEconomicGraphV15()
        gr.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t0, base_weight=1.0))

        snap_empty = gr.build_causal_snapshot([])
        snap_one = gr.build_causal_snapshot(
            [
                GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
                GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
            ]
        )
        for snap in (snap_empty, snap_one):
            for arr in (
                snap.nbr_indices,
                snap.nbr_weights,
                snap.nbr_signed_weights,
                snap.nbr_edge_features,
                snap.nbr_valid,
            ):
                assert not arr.flags.writeable
                with pytest.raises(ValueError, match="WRITEABLE"):
                    arr.setflags(write=True)

        panel = StatisticalBarPanel(
            bar_avail_ts_ns=np.array([[t0], [t0 + NS_PER_HOUR]], dtype=np.int64),
            returns=np.array([[0.01], [-0.01]], dtype=np.float64),
            asset_uids=np.array([u0], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        )
        for arr in (
            panel.bar_avail_ts_ns,
            panel.returns,
            panel.asset_uids,
            panel.market_ids,
            panel.instrument_types,
            panel.valid_mask,
        ):
            assert arr is not None
            assert not arr.flags.writeable
            with pytest.raises(ValueError, match="WRITEABLE"):
                arr.setflags(write=True)

        res = SurpriseResidualDecomposer().decompose_event(
            NarrativeEventRecord(
                "imm_e", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 2.0]), 0.5
            ),
            decision_ts_ns=t0,
            history_events=[
                NarrativeEventRecord(
                    "imm_h", u0, MarketId.US_EQ, "news", t0 - 1, t0 - 1, np.array([1.0, 0.0]), 0.1
                )
            ],
        )
        for arr in (
            res.expected_prior.expected_embedding,
            res.projected_embedding,
            res.narrative_surprise_embedding,
        ):
            assert not arr.flags.writeable
            with pytest.raises(ValueError, match="WRITEABLE"):
                arr.setflags(write=True)


# ===========================================================================
# PASS 8B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 9 ITEMS)
# ===========================================================================


class TestPass8BAuditClosures:
    """Exact Pass 8B-B3 counterexamples (4 P1 + 5 P2) + deterministic Hypothesis properties."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        age_hl=st.sampled_from([10_001, 15_000, 25_000]),
        scale_exp=st.sampled_from([0, 300, 1000]),
    )
    def test_prop_p1_1_p1_2_sparse_exact_reduction_beyond_10k_half_lives(
        self, age_hl: int, scale_exp: int
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_SPARSE0")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_SPARSE1")
        tgt = NarrativeEventRecord(
            "t_sp", u0, MarketId.US_EQ, "news", t0, t0, np.array([0.0, 1.0]), 0.0
        )

        # P1-1(a): aged history (> 10_000 HL) with cancelling cons & skew -> exact 0.0!
        sc = math.ldexp(1.0, scale_exp)
        cfg_a = SurpriseDecomposerConfig(
            half_life_days=1.0,
            prior_shrinkage=1.0,
            hist_tone_weight=1.0,
            runup_prior_weight=0.0,
            sector_runup_weight=0.0,
            momentum_20d_weight=0.0,
            skew_prior_weight=sc,
        )
        h_old = NarrativeEventRecord(
            "h_old",
            u0,
            MarketId.US_EQ,
            "news",
            t0 - age_hl * NS_PER_DAY,
            t0 - age_hl * NS_PER_DAY,
            np.array([1.0, 0.0]),
            0.0,
        )
        obs_a = PreEventMarketObservation(
            u0,
            MarketId.US_EQ,
            t0 - NS_PER_DAY,
            t0 - 1,
            0.0,
            implied_vol=0.2,
            vol_skew=-30.0,
            macro_consensus=sc,
            options_presence=EraTag.FRESH,
        )
        r_a = SurpriseResidualDecomposer(cfg_a).decompose_event(
            tgt, decision_ts_ns=t0, history_events=[h_old], pre_event_market_obs=[obs_a]
        )
        assert r_a.expected_prior.expected_signal == 0.0

        # P1-1(b): 4-history exact weighted mean > 1 + 2^-53 -> exact 1 + 2^-52!
        s_hi = 1.0 + math.ldexp(1.0, -52)
        hs_b = [
            NarrativeEventRecord(
                "h1", u0, MarketId.US_EQ, "news", t0 - 1, t0 - 1, np.array([s_hi, 0.0]), s_hi
            ),
            NarrativeEventRecord(
                "h2", u0, MarketId.US_EQ, "news", t0 - 1, t0 - 1, np.array([1.0, 0.0]), 1.0
            ),
            NarrativeEventRecord(
                "h3",
                u0,
                MarketId.US_EQ,
                "news",
                t0 - 1 - 200 * NS_PER_DAY,
                t0 - 1 - 200 * NS_PER_DAY,
                np.array([s_hi, 0.0]),
                s_hi,
            ),
            NarrativeEventRecord(
                "h4",
                u0,
                MarketId.US_EQ,
                "news",
                t0 - 1 - age_hl * NS_PER_DAY,
                t0 - 1 - age_hl * NS_PER_DAY,
                np.array([0.0, 0.0]),
                0.0,
            ),
        ]
        r_b = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                half_life_days=1.0,
                hist_tone_weight=1.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
            )
        ).decompose_event(tgt, decision_ts_ns=t0, history_events=hs_b)
        assert r_b.expected_prior.trailing_tone_ewma == s_hi
        assert float(r_b.expected_prior.expected_embedding[0]) == s_hi

        # P1-2(a): Layer 1 exact 1 + 2^-53 - 2^-201 + 2^-age_hl < 1 + 2^-53 -> exact 1.0!
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]
        g1 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0, layer2_weight=0.0, layer3_weight=0.0, edge_eps=0.0
            )
        )
        for rel, age_d, sgn in (
            ("a", 0, 1.0),
            ("b", 53, 1.0),
            ("c", 201, -1.0),
            ("d", age_hl, 1.0),
        ):
            g1.add_fundamental_edge(
                FundamentalEdgeRecord(
                    u0,
                    u1,
                    t0 - age_d * NS_PER_DAY,
                    1.0,
                    relation_type=rel,
                    half_life_days=1.0,
                    sign=sgn,
                )
            )
        assert g1.build_causal_snapshot(nds).neighbors_by_dst[u1][0].w_l1_signed == 1.0

        # P1-2(b): Layer 3 cancelling base_coupling across DXY (+1,+1) & RATES (+1,-1) + aged
        # shock (>10_000h) -> zero ghost edge and zero false OverflowError!
        g3 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=0.0,
                layer3_weight=math.ldexp(1.0, 1000),
                macro_base_coupling=sc,
                edge_eps=0.0,
            )
        )
        for u, fname, beta in (
            (u0, "DXY", 1.0),
            (u1, "DXY", 1.0),
            (u0, "RATES_10Y_2Y", 1.0),
            (u1, "RATES_10Y_2Y", -1.0),
        ):
            g3.add_macro_exposure(
                MacroFactorExposureRecord(
                    u, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, fname, beta, t0
                )
            )
        g3.add_macro_shock(
            MacroShockRecord("DXY", 1.0, t0 - (age_hl + 300) * NS_PER_HOUR, half_life_hours=1.0)
        )
        assert len(g3.build_causal_snapshot(nds).neighbors_by_dst[u1]) == 0

        # Direct midpoint-tie checks on _sfrac_terms_to_fp64 & _exact_sfrac_terms_div_sqrt_to_fp64
        assert (
            _sfrac_terms_to_fp64(
                [(Fraction(1), 0), (Fraction(1), -53), (Fraction(1), -100_000)], "mid_hi"
            )
            == s_hi
        )
        assert (
            _sfrac_terms_to_fp64(
                [(Fraction(1), 0), (Fraction(1), -53), (Fraction(-1), -100_000)], "mid_lo"
            )
            == 1.0
        )
        assert (
            _sfrac_terms_to_fp64(
                [
                    (Fraction(1), 0),
                    (Fraction(1), -53),
                    (Fraction(1), -100_000),
                    (Fraction(-1), -100_000),
                ],
                "mid_tie",
            )
            == 1.0
        )
        assert (
            _exact_sfrac_terms_div_sqrt_to_fp64(
                [(Fraction(1), 1), (Fraction(1), -52), (Fraction(1), -100_000)],
                Fraction(4),
                "sq_hi",
            )
            == s_hi
        )
        assert (
            _exact_sfrac_terms_div_sqrt_to_fp64(
                [
                    (Fraction(1), 1),
                    (Fraction(1), -52),
                    (Fraction(-1), -201),
                    (Fraction(1), -100_000),
                ],
                Fraction(4),
                "sq_lo",
            )
            == 1.0
        )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.sampled_from([15, 20, 40]),
    )
    def test_prop_p1_3_layer2_intra_fm8_rational_post_weight_and_no_premature_eps(
        self, scale_exp: int
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        dbl_max = sys.float_info.max
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_L2A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_L2B")
        x = np.zeros(64, dtype=np.float64)
        x[0] = 1.0
        for i in range(1, 64):
            x[i] = 0.9 * x[i - 1] + (1.0 if i % 7 == 0 else -0.2 if i % 3 == 0 else 0.1)
        panel = StatisticalBarPanel(
            bar_avail_ts_ns=np.array(
                [t0 - (64 - i) * NS_PER_DAY for i in range(64)], dtype=np.int64
            ),
            returns=np.column_stack([x, x]),
            asset_uids=np.array([u0, u1], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)] * 2, dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)] * 2, dtype=np.int64),
        )
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]

        # P1-3(a): layer2_weight=10^k * contemp=10^-k -> 1.0 (never dropped by premature edge_eps!)
        ga = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=10.0**scale_exp,
                layer3_weight=0.0,
                layer2_contemp_weight=10.0 ** (-scale_exp),
                layer2_lag_weight=0.0,
                edge_eps=1e-12,
            )
        )
        ga.set_statistical_panel(panel)
        edges_a = ga.build_causal_snapshot(nds).neighbors_by_dst[u1]
        assert len(edges_a) == 1
        assert edges_a[0].w_l2_signed == pytest.approx(1.0, rel=1e-12, abs=0.0)

        # P1-3(b): layer2_weight=0.25 * (DBL_MAX * c + DBL_MAX * l) finite (no premature overflow!)
        gb = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=0.0,
                layer2_weight=0.25,
                layer3_weight=0.0,
                layer2_contemp_weight=dbl_max,
                layer2_lag_weight=dbl_max,
                layer2_use_skew_symmetric_lead_lag=False,
            )
        )
        gb.set_statistical_panel(panel)
        eb = gb.build_causal_snapshot(nds).neighbors_by_dst[u1][0]
        assert math.isfinite(eb.w_l2_signed)
        assert eb.w_l2_signed == pytest.approx(6.275573612351702e307, rel=1e-12, abs=0.0)

        # P1-3(c): multi-layer edge retains w2=5e-13 when w1=1.0 clears edge_eps=1e-12!
        gc = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0,
                layer2_weight=1.0,
                layer3_weight=0.0,
                layer2_contemp_weight=5e-13,
                layer2_lag_weight=0.0,
                edge_eps=1e-12,
            )
        )
        gc.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t0, 1.0))
        gc.set_statistical_panel(panel)
        ec = gc.build_causal_snapshot(nds).neighbors_by_dst[u1][0]
        assert ec.w_l1_signed == 1.0
        assert ec.w_l2_signed == pytest.approx(5e-13, rel=1e-12, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        tiny_exp=st.sampled_from([-1000, -900, -800]),
    )
    def test_prop_p1_4_asinh_ratio_sfrac_no_underflow_and_subnormal_cancellation(
        self, tiny_exp: int
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        dbl_max = sys.float_info.max
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_ASINH")
        tgt = NarrativeEventRecord(
            "t_as", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), 0.0
        )

        # P1-4(a): tiny ratio / 2^500 * 2^1000 preserves exact 2^(tiny_exp + 500) on BOTH
        # sector_runup AND price_runup (and 2^(tiny_exp + 499) on half-scaled 20d momentum)!
        sigma = math.ldexp(1.0, 500)
        tiny_v = math.ldexp(1.0, tiny_exp)
        w_big = math.ldexp(1.0, 1000)
        exp_val = math.ldexp(1.0, tiny_exp + 500)
        r_sec = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=sigma,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=w_big,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
            )
        ).decompose_event(
            tgt,
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, 0.0, sector_runup_5d_1d=tiny_v
                )
            ],
        )
        assert r_sec.expected_prior.expected_signal == exp_val

        r_prc = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=sigma,
                hist_tone_weight=0.0,
                runup_prior_weight=w_big,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
            )
        ).decompose_event(
            tgt,
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, tiny_v, sector_runup_5d_1d=0.0
                )
            ],
        )
        assert r_prc.expected_prior.expected_signal == exp_val

        # P1-4(b): subnormal double-rounding witness cancels opposite price/sector runup to 0.0!
        den = math.ldexp(float((1 << 52) + 1), 971)
        num = math.nextafter(float(Fraction(3, 2) * Fraction(den) / (1 << 1074)), 0.0)
        r_sub = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=den,
                hist_tone_weight=0.0,
                runup_prior_weight=dbl_max,
                sector_runup_weight=dbl_max,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
            )
        ).decompose_event(
            tgt,
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, num, sector_runup_5d_1d=-num
                )
            ],
        )
        assert r_sub.expected_prior.expected_signal == 0.0

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        bad_bool=st.sampled_from([True, False]),
        bad_grad=st.sampled_from([float("inf"), float("-inf"), float("nan")]),
    )
    def test_prop_p2_1_to_p2_5_pass8_minor_closures(self, bad_bool: bool, bad_grad: float) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        dbl_max = sys.float_info.max
        min_sub = math.ldexp(1.0, -1074)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_P2A")
        u1 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P8_P2B")
        tgt = NarrativeEventRecord(
            "t_p2", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), 0.0
        )

        # P2-1: subnormal iv_premium guard uses exact Fraction (3*min_sub / 2*min_sub == 1.5!)
        r_p21 = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_floor_annual=2.0 * min_sub,
                vol_5d_floor=min_sub,
                exhaustion_runup_coef=0.0,
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=1.0,
            )
        ).decompose_event(
            tgt,
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0,
                    MarketId.US_EQ,
                    t0 - NS_PER_DAY,
                    t0 - 1,
                    0.0,
                    implied_vol=3.0 * min_sub,
                    realized_vol_20d=0.0,
                    options_presence=EraTag.FRESH,
                )
            ],
        )
        assert r_p21.priced_in_exhaustion == math.tanh(0.375)

        # P2-2: stn_term preserves tiny*tiny*huge product -> exact -1e-300!
        r_p22 = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=1.0,
                exhaustion_runup_coef=1.0,
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=0.0,
                sell_the_news_penalty=1e-200,
                sell_the_news_runup_z_thresh=0.0,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
            )
        ).decompose_event(
            NarrativeEventRecord(
                "t_p22", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), 1e-200
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, 1e300)
            ],
        )
        assert r_p22.effective_surprise == -1e-300

        # P2-3: from_quantmind_event rejects bool actual_signal with TypeError!
        qm_ev = CausalNewsEventV15(
            source="sec_8k",
            event_id="ev_bool",
            headline="h",
            pub_ts_ns=t0,
            arrival_ts_ns=t0,
            market="US_EQ",
            asset_uid=u0,
        )
        with pytest.raises(TypeError, match="bool"):
            from_quantmind_event(
                qm_ev,
                event_embedding=[1.0],
                actual_signal=bad_bool,  # type: ignore[arg-type]
            )

        # P2-4: non-finite grad_out raises explicit ValueError in both custom autograd ops!
        e_t = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        p_t = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        r_t = smooth_orthogonal_surprise_torch(e_t, p_t, eps=1.0)
        with pytest.raises(ValueError, match="finite grad_out"):
            torch.autograd.grad(
                r_t, (e_t, p_t), grad_outputs=torch.tensor([bad_grad], dtype=torch.float64)
            )
        q_t = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
        k_t = torch.tensor([[[[1.0]]]], dtype=torch.float64, requires_grad=True)
        l_t = _scaled_attention_logits_fp64_torch(q_t, k_t, 1.0)
        with pytest.raises(ValueError, match="finite grad_out"):
            torch.autograd.grad(
                l_t, (q_t, k_t), grad_outputs=torch.tensor([[[bad_grad]]], dtype=torch.float64)
            )

        # P2-5: abs_net_signed skips w_gross overflow on cancelling +-DBL_MAX zero-net edge!
        nds = [
            GraphNodeState(u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 1.0),
            GraphNodeState(u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0, t0, 0.0),
        ]
        g_p25 = DynamicEconomicGraphV15(
            DynamicEconomicGraphConfig(
                layer1_weight=1.0,
                layer2_weight=0.0,
                layer3_weight=1.0,
                macro_base_coupling=dbl_max,
                edge_ranking_mode="abs_net_signed",
            )
        )
        g_p25.add_fundamental_edge(FundamentalEdgeRecord(u0, u1, t0, base_weight=dbl_max))
        g_p25.add_fundamental_edge(FundamentalEdgeRecord(u1, u0, t0, base_weight=dbl_max))
        g_p25.add_macro_exposure(
            MacroFactorExposureRecord(
                u0, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", 1.0, t0
            )
        )
        g_p25.add_macro_exposure(
            MacroFactorExposureRecord(
                u1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "DXY", -1.0, t0
            )
        )
        snap_p25 = g_p25.build_causal_snapshot(nds)
        assert snap_p25.n_active_edges == 0
        assert snap_p25.neighbors_by_dst[u1] == ()


# ===========================================================================
# PASS 9B-B3 AUDIT CLOSURE SUITE + #1694 HYPOTHESIS PROPERTIES (ALL 5 ITEMS)
# ===========================================================================


class TestPass9BAuditClosures:
    """Exact Pass 9B-B3 counterexamples (2 P1 + 2 P2 + ISO8 helper) + deterministic properties."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exh_exp=st.sampled_from([-60, -80, -100, -150]),
    )
    def test_prop_p1_1_unrounded_damping_preserves_cancellation_residual(
        self, exh_exp: int
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P9_DAMP")

        # P1-1(a) High scale: std=2^1000, exh=2^exh_exp, stn=2^1000 => exact -2^(1000 + exh_exp)!
        r_hi = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=1.0,
                surprise_scale_floor=1.0,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
                exhaustion_runup_coef=math.ldexp(1.0, 2 * exh_exp),
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=0.0,
                sell_the_news_penalty=math.ldexp(1.0, 1000),
                sell_the_news_runup_z_thresh=0.0,
            )
        ).decompose_event(
            NarrativeEventRecord(
                "e_hi",
                u0,
                MarketId.US_EQ,
                "news",
                t0,
                t0,
                np.array([1.0, 0.0]),
                math.ldexp(1.0, 1000),
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, math.ldexp(1.0, -exh_exp)
                )
            ],
        )
        assert r_hi.effective_surprise == -math.ldexp(1.0, 1000 + exh_exp)

        # P1-1(b) Unit scale: std=1.0, exh=2^exh_exp, stn=1.0 => exact -2^exh_exp!
        r_u = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=1.0,
                surprise_scale_floor=30.0,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
                exhaustion_runup_coef=math.ldexp(1.0, 2 * exh_exp),
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=0.0,
                sell_the_news_penalty=1.0,
                sell_the_news_runup_z_thresh=0.0,
            )
        ).decompose_event(
            NarrativeEventRecord(
                "e_u", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), 30.0
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0, MarketId.US_EQ, t0 - NS_PER_DAY, t0 - 1, math.ldexp(1.0, -exh_exp)
                )
            ],
        )
        assert r_u.effective_surprise == -math.ldexp(1.0, exh_exp)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        tiny_half_exp=st.sampled_from([-540, -550, -560]),
    )
    def test_prop_p1_2_sfrac_skew_and_iv_premium_before_vol_coef(self, tiny_half_exp: int) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        u0 = _uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P9_VOL")

        # P1-2(a): skew_pos kept in _ScaledFrac before exhaustion_vol_coef=2^1023!
        exh_sk_exp = 2 * tiny_half_exp + 1023
        sig_sk = math.ldexp(1.0, tiny_half_exp)
        run_sk = math.ldexp(1.0, 90 - tiny_half_exp)
        target_eff_exp = 500 if tiny_half_exp == -540 else 400
        stn_pen_sk = math.ldexp(1.0, target_eff_exp - 90 - tiny_half_exp - exh_sk_exp)
        r_sk = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_5d_floor=1.0,
                surprise_scale_floor=1.0,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
                exhaustion_runup_coef=0.0,
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=math.ldexp(1.0, 1023),
                sell_the_news_penalty=stn_pen_sk,
                sell_the_news_runup_z_thresh=0.0,
            )
        ).decompose_event(
            NarrativeEventRecord(
                "e_sk", u0, MarketId.US_EQ, "news", t0, t0, np.array([1.0, 0.0]), sig_sk
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0,
                    MarketId.US_EQ,
                    t0 - NS_PER_DAY,
                    t0 - 1,
                    run_sk,
                    implied_vol=0.2,
                    vol_skew=sig_sk,
                    options_presence=EraTag.FRESH,
                )
            ],
        )
        assert r_sk.priced_in_exhaustion == math.ldexp(1.0, exh_sk_exp)
        assert r_sk.effective_surprise == -math.ldexp(1.0, target_eff_exp)

        # P1-2(b): iv_premium kept in _ScaledFrac before exhaustion_vol_coef=2^1023!
        r_iv = SurpriseResidualDecomposer(
            SurpriseDecomposerConfig(
                vol_floor_annual=math.ldexp(1.0, 80),
                vol_5d_floor=math.ldexp(1.0, 100),
                surprise_scale_floor=1.0,
                hist_tone_weight=0.0,
                runup_prior_weight=0.0,
                sector_runup_weight=0.0,
                momentum_20d_weight=0.0,
                skew_prior_weight=0.0,
                exhaustion_runup_coef=0.0,
                exhaustion_repeat_coef=0.0,
                exhaustion_vol_coef=math.ldexp(1.0, 1023),
                sell_the_news_penalty=math.ldexp(1.0, 659),
                sell_the_news_runup_z_thresh=0.0,
            )
        ).decompose_event(
            NarrativeEventRecord(
                "e_iv",
                u0,
                MarketId.US_EQ,
                "news",
                t0,
                t0,
                np.array([1.0, 0.0]),
                math.ldexp(1.0, -100),
            ),
            decision_ts_ns=t0,
            pre_event_market_obs=[
                PreEventMarketObservation(
                    u0,
                    MarketId.US_EQ,
                    t0 - NS_PER_DAY,
                    t0 - 1,
                    math.ldexp(1.0, 200),
                    implied_vol=math.ldexp(1.0, -1000),
                    realized_vol_20d=0.0,
                    options_presence=EraTag.FRESH,
                )
            ],
        )
        assert r_iv.priced_in_exhaustion == math.ldexp(1.0, -59)
        assert r_iv.effective_surprise == -math.ldexp(1.0, 500)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        perm_seed=st.integers(min_value=0, max_value=50),
        age_hl=st.sampled_from([0.0, 1.0, 1200.0, 1500.0]),
    )
    def test_prop_p2_1_p2_2_iso8_sentinel_free_bar_sort_empty_seal_and_decay_helper(
        self, perm_seed: int, age_hl: float
    ) -> None:
        t0 = _utc_ns(2023, 6, 15, 14, 0)
        half_max = (1 << 62) - 1
        int64_max = (1 << 63) - 1

        # P2-1: sentinel-free 3-key stable bar sort gives 0.000e+00 drift at ts >= (1<<62)-1!
        fuser = CausalNarrativeMicrostructureFuser(
            NarrativeMicrostructureFuserConfig(
                d_model=16,
                surprise_dim=4,
                scalar_dim=4,
                micro_dim=5,
                n_heads=2,
                data_mode=DataMode.MODE_B_LIVE_T0,
                enabled=True,
                init_seed=42,
            )
        ).double()
        with torch.no_grad():
            fuser.w_out.weight.fill_(0.5)
        gen = torch.Generator().manual_seed(7)
        h = torch.randn(1, 16, generator=gen, dtype=torch.float64)
        se = torch.randn(1, 4, generator=gen, dtype=torch.float64)
        ss = torch.randn(1, 4, generator=gen, dtype=torch.float64)
        rng = np.random.default_rng(163)
        af = rng.standard_normal((32, 5))
        af[0] *= 1e14
        af[1] = -af[0] + 1e-2
        af[2] *= 1e-6
        mb = torch.tensor(np.vstack([af, np.zeros((32, 5))])[None], dtype=torch.float64)
        ts = torch.tensor([[half_max + k for k in range(32)] + [t0] * 32], dtype=torch.int64)
        hi = torch.zeros((1, 64), dtype=torch.int64)
        bm = torch.tensor([[True] * 32 + [False] * 32], dtype=torch.bool)
        pub = torch.tensor([half_max - 1000], dtype=torch.int64)
        dec = torch.tensor([int64_max], dtype=torch.int64)
        perm = np.random.default_rng(perm_seed).permutation(64).tolist()
        o0, d0 = fuser(
            h,
            se,
            ss,
            mb,
            ts,
            pub_ts_ns=pub,
            arrival_ts_ns=pub,
            decision_ts_ns=dec,
            bar_horizon_idx=hi,
            bar_mask=bm,
            return_diagnostics=True,
        )
        o1 = fuser(
            h,
            se,
            ss,
            mb[:, perm],
            ts[:, perm],
            pub_ts_ns=pub,
            arrival_ts_ns=pub,
            decision_ts_ns=dec,
            bar_horizon_idx=hi[:, perm],
            bar_mask=bm[:, perm],
        )
        assert float((o0 - o1).abs().max().item()) == 0.0
        assert d0.bar_canon_order is not None
        assert all(bm[0][d0.bar_canon_order[0][:32]].tolist())

        # P2-2: Mode A seal enforced on graph for n_total==0 and n_valid==0 regardless of diag!
        g_b = DynamicEconomicGraphV15(DynamicEconomicGraphConfig(data_mode=DataMode.MODE_B_LIVE_T0))
        g_b.add_fundamental_edge(FundamentalEdgeRecord(1001, 1002, SEAL_CUTOFF_TS_NS + 1000, 1.0))
        mp = CausalSupplyChainMessagePasser(
            SupplyChainMessagePasserConfig(d_model=8, n_heads=2, data_mode=DataMode.MODE_A_PRE2024)
        )
        for diag in (True, False):
            for n_tot in (0, 1):
                with pytest.raises(SealViolationError):
                    mp(
                        torch.zeros((n_tot, 8)),
                        asset_uid=torch.full((n_tot,), PADDING_ASSET_UID, dtype=torch.int64),
                        market_id=torch.ones((n_tot,), dtype=torch.int64),
                        instrument_type=torch.ones((n_tot,), dtype=torch.int64),
                        avail_ts_ns=torch.full((n_tot,), t0, dtype=torch.int64),
                        decision_ts_ns=torch.full((n_tot,), t0, dtype=torch.int64),
                        graph=g_b,
                        return_diagnostics=diag,
                    )

        # ISO8 cross-suite regression: _apply_exponential_decay_fp64 exact & validated!
        dec_1200 = _apply_exponential_decay_fp64(1e308, age=1200.0, half_life=1.0)
        assert dec_1200 == math.ldexp(1e308 / (2.0**600), -600)
        dec_hl = _apply_exponential_decay_fp64(math.ldexp(1.0, 1000), age=age_hl, half_life=1.0)
        assert dec_hl == math.ldexp(1.0, int(1000 - age_hl))
        with pytest.raises(ValueError, match="age"):
            _apply_exponential_decay_fp64(1.0, age=-1.0, half_life=1.0)
        with pytest.raises(ValueError, match="half_life"):
            _apply_exponential_decay_fp64(1.0, age=1.0, half_life=0.0)

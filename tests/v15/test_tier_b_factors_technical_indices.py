"""4-Pillar, Hypothesis (#1694) & Mutation-Kill Test Suite for V15 Tier B Part 8.

Covers ALL 4 deliverables of ``mars_titan.v15.tier_b.factors_technical_indices_analytics``:
1. **``IndexGenealogyReconstructor``**: provenance (``OBSERVED``/``RECONSTRUCTED``/``ESTIMATED``),
   exact ``PriceReturn`` vs ``TotalReturn`` accounting identities, split/rebalance divisor
   continuity, survivorship-free terminal ``DLRET``, strict PIT ``avail_ts_ns <= decision_ts_ns``,
   explainability trace, FM-8 isolation, and Mode A seal.
2. **``TechnicalIndicatorInventoryV15``**: all 24 recovered causal indicators across all 8
   families, exact Tier A & analytical oracle parity, honest ``NaN``/``ERA_ABSENT`` (never
   zero-filled), ``0.000e+00`` prefix-truncation invariance, ``[2^-500, 1e308]`` scale safety,
   and ``audit_indicator_value_add`` redundancy/sensitivity/stability pruner.
3. **``MarketDataAndTailAnalyticsV15``**: strict ``causal_only=True`` fail-closed blocking of
   descriptive diagnostics, explicit ``DIRECT_OBSERVATION`` vs ``BAR_PROXY`` tagging, exact
   scale-safe moments, Hill tail index & sensitivity, empirical copula tail dependence,
   autocorrelation, regime-shift diagnostics, and microstructure suite.
4. **``CausalFactorModelAndAttributionV15`` + ``FactorConditionedProjectionBridge``**:
   FM-8-isolated survivorship-free 9-factor construction (``MKT..LIQ``) with PIT fundamentals
   and honest ``ERA_ABSENT=-1``, exact return conservation ``explained + residual == total_return``
   (``<= 1e-12``), multivariate Newey-West HAC inference, causal rolling stability, nested
   factor-subset sensitivity, and pure-FP32 Single-Zero ``W_out=0`` bridge (``F1``–``F5`` ONLY,
   ``enabled=False => 0.000e+00``, isolated init RNG, FP64 gradcheck, zero ``NaN``/FM-8 bleed).
"""

from __future__ import annotations

import datetime as dt
import enum
import math
import warnings
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import mars_titan.v15.tier_b.factors_technical_indices_analytics as b8_mod
from mars_titan.v15.contracts.corporate_actions import exact_holding_return
from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.causal_derived_indices import (
    compute_abdi_ranaldo_spread,
    compute_amihud_illiquidity,
    compute_corwin_schultz_spread,
)
from mars_titan.v15.tier_b.factors_technical_indices_analytics import (
    CANONICAL_9_FACTORS,
    CANONICAL_FIVE_FAMILIES,
    PRESENCE_ERA_ABSENT,
    PRESENCE_FRESH,
    PRESENCE_STALE_PIT,
    AnalyticsPathMode,
    CausalFactorModelAndAttributionV15,
    CausalPathViolationError,
    ConstituentMembershipEvent,
    ConstituentSessionBar,
    DataProvenanceKind,
    FactorConditionedProjectionBridge,
    FactorConstructionConfig,
    FactorProjectionBridgeConfig,
    FundamentalPITRecord,
    IndexGenealogyReconstructor,
    IndexReturnType,
    IndexWeightingScheme,
    IndicatorAuditDecision,
    IndicatorFamily,
    IndicatorSpec,
    MarketDataAndTailAnalyticsV15,
    ObservationProvenanceKind,
    ObservedIndexPoint,
    TechnicalIndicatorInventoryV15,
    compute_hill_tail_index,
    compute_tail_dependence_matrix,
    multivariate_ols_ridge_hac_fp64,
    scale_safe_moments_1d,
    scale_safe_pearson_corr_1d,
    scale_safe_spearman_corr_1d,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import encode_fm8_partition_id

FAST_SETTINGS = settings(derandomize=True, max_examples=20, deadline=None, database=None)
MED_SETTINGS = settings(derandomize=True, max_examples=10, deadline=None, database=None)

_EPOCH = dt.date(1970, 1, 1)


def _iso_ts_ns(iso: str) -> int:
    d = dt.date.fromisoformat(iso)
    return (d - _EPOCH).days * NS_PER_DAY


def _make_ohlcv_1d(
    t_len: int = 120, *, seed: int = 7, scale_pow2: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.018, size=t_len)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * np.exp(rng.normal(0.0, 0.004, size=t_len))
    span = np.abs(rng.normal(0.008, 0.004, size=t_len)) + 0.002
    high = np.maximum(open_p, close) * (1.0 + span)
    low = np.minimum(open_p, close) * np.maximum(0.5, 1.0 - span)
    vol = rng.uniform(5e4, 5e5, size=t_len)
    if scale_pow2 != 0:
        for arr in (open_p, high, low, close):
            rem = scale_pow2
            while rem > 512:
                arr[:] = np.ldexp(arr, 512)
                rem -= 512
            while rem < -512:
                arr[:] = np.ldexp(arr, -512)
                rem += 512
            arr[:] = np.ldexp(arr, rem)
    return {"open": open_p, "high": high, "low": low, "close": close, "volume": vol}


def _make_ohlcv_panel(
    t_len: int = 90, n_assets: int = 10, *, seed: int = 13
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0003, 0.012, size=(t_len, 1))
    idio = rng.normal(0.0, 0.015, size=(t_len, n_assets))
    close = 50.0 * np.exp(np.cumsum(common + idio, axis=0))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=(t_len, n_assets)))
    span = np.abs(rng.normal(0.007, 0.003, size=(t_len, n_assets))) + 0.002
    high = np.maximum(open_p, close) * (1.0 + span)
    low = np.minimum(open_p, close) * np.maximum(0.5, 1.0 - span)
    vol = rng.uniform(1e5, 2e6, size=(t_len, n_assets))
    return {"open": open_p, "high": high, "low": low, "close": close, "volume": vol}


def _assert_bit_exact_prefix(a: np.ndarray, b: np.ndarray, t_cut: int, label: str) -> None:
    """Assert literal 0.000e+00 drift (and identical NaN positions) on ``[:t_cut]``."""
    pa = np.asarray(a[:t_cut], dtype=np.float64)
    pb = np.asarray(b[:t_cut], dtype=np.float64)
    assert pa.shape == pb.shape, f"{label}: shape mismatch {pa.shape} != {pb.shape}"
    nan_a = np.isnan(pa)
    nan_b = np.isnan(pb)
    assert np.array_equal(nan_a, nan_b), f"{label}: NaN mask drift on prefix"
    fin = ~nan_a
    if np.any(fin):
        max_diff = float(np.max(np.abs(pa[fin] - pb[fin])))
        assert max_diff == 0.0, f"{label}: non-zero prefix drift {max_diff:.3e}"


# ===========================================================================
# PILLAR 1: Deliverable 1 — IndexGenealogyReconstructor
# ===========================================================================


class TestIndexGenealogyReconstructor:
    """Exact accounting, divisor continuity, survivorship-free DLRET, PIT, & provenance tests."""

    def test_exact_accounting_identity_split_dividend_rebalance_and_dlret(self) -> None:
        d1 = ("2022-01-03", _iso_ts_ns("2022-01-03"))
        d2 = ("2022-01-04", _iso_ts_ns("2022-01-04"))
        d3 = ("2022-01-05", _iso_ts_ns("2022-01-05"))
        d4 = ("2022-01-06", _iso_ts_ns("2022-01-06"))
        sessions = [d1, d2, d3, d4]

        # Asset 1: admitted day 1, stays through day 4 (2-for-1 split on day 2, $10 div on day 3)
        # Asset 2: admitted day 1, delists day 3 with dlret=-0.55 (realized day 3, gone day 4!)
        # Asset 3: admitted day 4 (rebalance addition)
        events = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1] - 1000
            ),
            ConstituentMembershipEvent(
                2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1] - 1000
            ),
            ConstituentMembershipEvent(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "EXIT",
                d3[1],
                d3[1],
                reason="DELIST_NASDAQ",
                realize_terminal_return_on_exit=True,
            ),
            ConstituentMembershipEvent(
                3, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d4[1], d4[1]
            ),
        ]

        bars = [
            # Day 1: normal positive returns + small dividend on Asset 1
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=104.0,
                dividend_per_new_share=2.0,
                shares_float_lagged=6.0,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=50.0,
                close=51.0,
                dividend_per_new_share=0.0,
                shares_float_lagged=8.0,
            ),
            # Day 2: Asset 1 exact 2-for-1 split (104 -> 52) => 0% split-adjusted return!
            # Asset 2 unchanged (51 -> 51) => 0% return => index must move exactly 0.000e+00!
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=104.0,
                close=52.0,
                split_ratio=2.0,
                shares_float_lagged=6.0,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=51.0,
                close=51.0,
                shares_float_lagged=8.0,
            ),
            # Day 3: Asset 1 drops 52 -> 47 with $5 dividend (100% neutral total return = 0%!),
            # Asset 2 closes 51 -> 40 and delists with imputed dlret=-0.55 => provenance ESTIMATED!
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d3[0],
                d3[1],
                d3[1],
                prev_close=52.0,
                close=47.0,
                dividend_per_new_share=5.0,
                shares_float_lagged=12.0,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d3[0],
                d3[1],
                d3[1],
                prev_close=51.0,
                close=40.0,
                dlret=-0.55,
                dlret_is_imputed=True,
                shares_float_lagged=8.0,
            ),
            # Day 4: Asset 2 is GONE (even if a stale bar were supplied), Asset 3 enters seamlessly!
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d4[0],
                d4[1],
                d4[1],
                prev_close=47.0,
                close=47.0,
                shares_float_lagged=12.0,
            ),
            ConstituentSessionBar(
                3,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d4[0],
                d4[1],
                d4[1],
                prev_close=200.0,
                close=200.0,
                shares_float_lagged=50.0,
            ),
        ]

        rec = IndexGenealogyReconstructor(
            index_id="US_EQ_BROAD_V15",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
            weighting_scheme=IndexWeightingScheme.FLOAT_CAP_WEIGHTED,
            base_level=100.0,
        )
        series = rec.reconstruct(sessions, events, bars)
        assert len(series.points) == 4

        # Check ALL dates satisfy exact accounting & weight conservation identities!
        for pt in series.points:
            exp = series.explain_date(pt.session_date_iso)
            assert exp["weight_sum_error"] <= 1e-14
            assert exp["additive_identity_error"] <= 1e-12
            assert exp["period_return_identity_error"] <= 1e-15
            assert exp["pr_contribution_error"] <= 1e-14
            assert exp["tr_contribution_error"] <= 1e-14
            assert exp["pit_clean"] is True
            assert (
                abs(pt.total_return_level - pt.price_return_level * pt.dividend_reinvestment_factor)
                <= 1e-12
            )

        # Day 1: RECONSTRUCTED, TotalReturn strictly > PriceReturn due to $2 dividend
        p1 = series.points[0]
        assert p1.provenance == DataProvenanceKind.RECONSTRUCTED
        assert p1.total_return_level > p1.price_return_level
        # Weights: Asset 1 cap = 600, Asset 2 cap = 400 -> w1 = 0.6, w2 = 0.4
        assert abs(p1.constituents[0].weight - 0.6) <= 1e-15
        assert abs(p1.constituents[1].weight - 0.4) <= 1e-15

        # Day 2: Exact 2-for-1 split continuity -> 0.000e+00 price & total return jump!
        p2 = series.points[1]
        assert abs(p2.period_price_return) <= 1e-15
        assert abs(p2.period_total_return) <= 1e-15
        assert p2.price_return_level == pytest.approx(p1.price_return_level, rel=1e-14, abs=1e-14)
        assert p2.total_return_level == pytest.approx(p1.total_return_level, rel=1e-14, abs=1e-14)

        # Day 3: Delisted Asset 2 included with dlret=-0.55 AND provenance degraded to ESTIMATED!
        p3 = series.points[2]
        assert p3.provenance == DataProvenanceKind.ESTIMATED
        assert p3.n_delisted_terminal == 1
        assert [c.asset_uid for c in p3.constituents] == [1, 2]
        expected_a2_ret = exact_holding_return(51.0, 40.0, dlret=-0.55)
        assert abs(p3.constituents[1].total_return - expected_a2_ret) <= 1e-15

        # Day 4: Asset 2 excluded, Asset 3 added with huge cap (10,000), flat prices -> 0.0 jump!
        p4 = series.points[3]
        assert p4.provenance == DataProvenanceKind.RECONSTRUCTED
        assert [c.asset_uid for c in p4.constituents] == [1, 3]
        assert abs(p4.period_price_return) <= 1e-15
        assert p4.price_return_level == pytest.approx(p3.price_return_level, rel=1e-14, abs=1e-14)

    def test_observed_provenance_tracking_diff_and_pit_exclusion(self) -> None:
        d1 = ("1968-05-10", _iso_ts_ns("1968-05-10"))  # Pre-1970 negative signed UTC ns!
        d2 = ("1968-05-13", _iso_ts_ns("1968-05-13"))
        events = [
            ConstituentMembershipEvent(
                10, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
            # Late announcement: effective d1 but avail ONLY at d2 -> invisible on d1!
            ConstituentMembershipEvent(
                20, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d2[1]
            ),
        ]
        bars = [
            ConstituentSessionBar(
                10,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=105.0,
            ),
            ConstituentSessionBar(
                20,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=200.0,
            ),
            ConstituentSessionBar(
                10,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=105.0,
                close=110.25,
            ),
            ConstituentSessionBar(
                20,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=200.0,
                close=210.0,
            ),
        ]
        obs = [
            ObservedIndexPoint(d1[0], d1[1], d1[1], 105.0, 105.0, "USD", "XNYS"),
            ObservedIndexPoint(d2[0], d2[1], d2[1], 110.25, 110.25, "USD", "XNYS"),
        ]
        rec = IndexGenealogyReconstructor(
            index_id="US_EQ_EW_1968",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
            weighting_scheme=IndexWeightingScheme.EQUAL_WEIGHTED,
        )
        # Reconstructed mode: asset 20 MUST NOT appear on d1 (avail_ts_ns > d1)!
        s_recon = rec.reconstruct([d1, d2], events, bars, observed_points=obs)
        assert [c.asset_uid for c in s_recon.points[0].constituents] == [10]
        assert [c.asset_uid for c in s_recon.points[1].constituents] == [10, 20]
        assert abs(s_recon.points[0].tracking_diff_pr or 0.0) <= 1e-13

        # Observed mode: tags OBSERVED cleanly
        s_obs = rec.reconstruct(
            [d1, d2], events, bars, observed_points=obs, prefer_observed_when_present=True
        )
        assert all(p.provenance == DataProvenanceKind.OBSERVED for p in s_obs.points)
        ts_arr, tr_arr = s_obs.to_level_arrays(IndexReturnType.TOTAL_RETURN)
        assert ts_arr[0] == d1[1] and tr_arr[0] == 105.0

    def test_fm8_and_mode_a_seal_fail_closed(self) -> None:
        d1 = ("2022-01-03", _iso_ts_ns("2022-01-03"))
        rec = IndexGenealogyReconstructor(
            index_id="US_ONLY",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
        )
        cn_ev = ConstituentMembershipEvent(
            1, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "ADMIT", d1[1], d1[1]
        )
        with pytest.raises(ValueError, match="FM-8 isolation violation"):
            rec.reconstruct([d1], [cn_ev], [])

        # Mode A hard seal (< 2024-01-01T00:00:00Z)
        with pytest.raises(SealViolationError):
            rec.reconstruct([("2024-01-02", _iso_ts_ns("2024-01-02"))], [], [])


# ===========================================================================
# PILLAR 1: Deliverable 2 — TechnicalIndicatorInventoryV15 & Pruner
# ===========================================================================


class TestTechnicalIndicatorInventoryV15:
    """24-indicator inventory, oracle parity, causality, scale-invariance & value-add pruner."""

    def test_inventory_covers_all_8_families_and_rejects_noncausal(self) -> None:
        inv = TechnicalIndicatorInventoryV15()
        specs = inv.list_specs()
        assert len(specs) == 24
        families = {s.family for s in specs}
        assert families == set(IndicatorFamily)
        for s in specs:
            assert s.is_causal is True
            assert s.era_absent_code == ERA_ABSENT
            assert s.min_obs <= s.window
            assert s.repo_origin.startswith("src/mars_titan/")

        with pytest.raises(ValueError, match="is_causal MUST be True"):
            IndicatorSpec(
                name="bad_future_ema",
                family=IndicatorFamily.TREND,
                formula="Close_{t+1} - Close_t",
                params={},
                window=5,
                min_obs=5,
                warmup=0,
                is_causal=False,
            )

    def test_exact_parity_with_tier_a_and_honest_nan_era_absent(self) -> None:
        inv = TechnicalIndicatorInventoryV15()
        data = _make_ohlcv_1d(90, seed=42)
        c, h, lo, v = data["close"], data["high"], data["low"], data["volume"]

        # Parity with Tier A causal_derived_indices on Corwin-Schultz, Abdi-Ranaldo, & Amihud
        cs_v15 = inv.compute_indicator("corwin_schultz_spread", data).values
        cs_ref = compute_corwin_schultz_spread(h, lo, c, volume=v, window=21)["spread_rolling"]
        ok_cs = np.isfinite(cs_v15) & np.isfinite(cs_ref)
        assert int(np.sum(ok_cs)) > 50
        assert float(np.max(np.abs(cs_v15[ok_cs] - cs_ref[ok_cs]))) <= 1e-13

        ar_v15 = inv.compute_indicator("abdi_ranaldo_spread", data).values
        ar_ref = compute_abdi_ranaldo_spread(h, lo, c, volume=v, window=21)["ar_2d_mean"]
        ok_ar = np.isfinite(ar_v15) & np.isfinite(ar_ref)
        assert int(np.sum(ok_ar)) > 50
        assert float(np.max(np.abs(ar_v15[ok_ar] - ar_ref[ok_ar]))) <= 1e-13

        r_log = np.full_like(c, np.nan)
        r_log[1:] = np.log(c[1:] / c[:-1])
        am_v15 = inv.compute_indicator("amihud_illiquidity", data).values
        am_ref = compute_amihud_illiquidity(r_log, c * v, window=21)["illiq"]
        ok_am = np.isfinite(am_v15) & np.isfinite(am_ref)
        assert int(np.sum(ok_am)) > 50
        assert float(np.max(np.abs(am_v15[ok_am] - am_ref[ok_am]))) <= 1e-15

        # Honest NaN below min_obs & ERA_ABSENT=-1 (NEVER zero-filled!)
        ea_mask = np.zeros(90, dtype=bool)
        ea_mask[:15] = True
        res = inv.compute_indicator("bollinger_zscore", data, era_absent_mask=ea_mask)
        assert np.all(np.isnan(res.values[:15]))
        assert np.all(res.presence_i8[:15] == PRESENCE_ERA_ABSENT)
        assert np.all(res.absent_reason_u8[:15] == int(LabelAbsentReason.ERA_ABSENT))
        # Short series below min_obs: ALL NaN, NEVER 0.0!
        short = {k: arr[:5] for k, arr in data.items()}
        res_short = inv.compute_indicator("bollinger_zscore", short)
        assert np.all(np.isnan(res_short.values))
        assert np.all(res_short.presence_i8 == PRESENCE_STALE_PIT)

    def test_all_24_indicators_bit_exact_prefix_invariance_and_fm8_isolation(self) -> None:
        inv = TechnicalIndicatorInventoryV15()
        t_len = 280
        t_cut = 265
        d1 = _make_ohlcv_1d(t_len, seed=101)
        d1_mut = {k: v.copy() for k, v in d1.items()}
        # Extreme future shock including 1e250 after t_cut!
        d1_mut["close"][t_cut:] = 1e250
        d1_mut["high"][t_cut:] = 1.1e250
        d1_mut["low"][t_cut:] = 0.9e250
        d1_mut["open"][t_cut:] = 1e250
        d1_mut["volume"][t_cut:] = 1e200

        panel = _make_ohlcv_panel(90, 8, seed=202)
        p_cut = 70
        panel_mut = {k: v.copy() for k, v in panel.items()}
        panel_mut["close"][p_cut:] *= 1e120
        panel_mut["high"][p_cut:] *= 1e120
        panel_mut["low"][p_cut:] *= 1e120
        panel_mut["open"][p_cut:] *= 1e120

        for spec in inv.list_specs():
            if spec.requires_panel:
                r_base = inv.compute_indicator(spec.name, panel).values
                r_mut = inv.compute_indicator(spec.name, panel_mut).values
                _assert_bit_exact_prefix(r_base, r_mut, p_cut, spec.name)
            else:
                r_base = inv.compute_indicator(spec.name, d1).values
                r_mut = inv.compute_indicator(spec.name, d1_mut).values
                _assert_bit_exact_prefix(r_base, r_mut, t_cut, spec.name)

        # FM-8 zero cross-bleed on all 4 panel indicators (US vs CN)
        fm8 = np.array(
            [encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)] * 4
            + [encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)] * 4,
            dtype=np.int64,
        )
        p_a = {**panel, "fm8_partition_ids": fm8}
        p_b = {k: v.copy() for k, v in panel.items()}
        p_b["close"][:, 4:] *= 5.7  # Massively shock CN assets!
        p_b["fm8_partition_ids"] = fm8
        for spec in inv.list_specs():
            if spec.requires_panel:
                va = inv.compute_indicator(spec.name, p_a).values[:, :4]
                vb = inv.compute_indicator(spec.name, p_b).values[:, :4]
                _assert_bit_exact_prefix(va, vb, 90, f"FM8_{spec.name}")

    def test_value_add_pruner_keeps_signal_and_prunes_redundant_noise_unstable(self) -> None:
        inv = TechnicalIndicatorInventoryV15()
        rng = np.random.default_rng(77)
        t_len, n_a = 140, 25
        # True latent forward return driven by two orthogonal signals
        s_true1 = rng.normal(0.0, 1.0, size=(t_len, n_a))
        s_true2 = rng.normal(0.0, 1.0, size=(t_len, n_a))
        y_fwd = 0.015 * s_true1 + 0.012 * s_true2 + rng.normal(0.0, 0.02, size=(t_len, n_a))

        # Redundant clone of s_true1 (corr > 0.99)
        s_redundant = s_true1 + rng.normal(0.0, 0.02, size=(t_len, n_a))
        # Pure independent noise
        s_noise = rng.normal(0.0, 1.0, size=(t_len, n_a))
        # Regime-flipping unstable signal: positive in first half of OOS, negative in second half
        regimes = np.array([0] * 70 + [1] * 35 + [2] * 35, dtype=np.int64)
        s_unstable = rng.normal(0.0, 1.0, size=(t_len, n_a))
        # Make s_unstable fragile to parameter perturbation!
        perturbed = {
            "sig_true_1": [s_true1 + rng.normal(0.0, 0.08, size=(t_len, n_a))],
            "sig_true_2": [s_true2 + rng.normal(0.0, 0.08, size=(t_len, n_a))],
            "sig_unstable": [-s_unstable],  # Parameter perturbation flips sign -> stability = -1.0!
        }

        report = inv.audit_indicator_value_add(
            {
                "sig_true_1": s_true1,
                "sig_redundant": s_redundant,
                "sig_true_2": s_true2,
                "sig_noise": s_noise,
                "sig_unstable": s_unstable,
            },
            y_fwd,
            regime_labels=regimes,
            perturbed_indicators=perturbed,
            oos_split_idx=70,
            max_pairwise_corr=0.85,
            min_oos_rank_ic=0.05,
            min_param_stability=0.70,
            max_hac_pvalue=0.05,
        )
        by_name = {e.name: e for e in report.entries}
        assert by_name["sig_true_1"].decision == IndicatorAuditDecision.KEEP
        assert by_name["sig_true_2"].decision == IndicatorAuditDecision.KEEP
        assert by_name["sig_redundant"].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
        assert by_name["sig_noise"].decision == IndicatorAuditDecision.PRUNE_NO_SIGNAL
        assert by_name["sig_unstable"].decision == IndicatorAuditDecision.PRUNE_UNSTABLE
        assert 1.0 < report.effective_rank < 5.0
        assert set(report.kept_indicators) == {"sig_true_1", "sig_true_2"}

        # Perturbed variants helper runs cleanly on real OHLCV
        d1 = _make_ohlcv_1d(80, seed=19)
        variants = inv.compute_perturbed_variants("wilder_rsi", d1)
        assert len(variants) == 2
        assert variants[0].shape == (80,)


# ===========================================================================
# PILLAR 1: Deliverable 3 — MarketDataAndTailAnalyticsV15
# ===========================================================================


class TestMarketDataAndTailAnalyticsV15:
    """Strict causal_only enforcement, DIRECT vs BAR_PROXY provenance, Hill/tail/microstructure."""

    def test_causal_only_blocks_descriptive_fail_closed(self) -> None:
        eng_live = MarketDataAndTailAnalyticsV15(causal_only=True)
        data = _make_ohlcv_1d(80, seed=5)
        with pytest.raises(CausalPathViolationError):
            eng_live.compute_descriptive_diagnostics(data)

        # Reject non-bool strings like "false"
        with pytest.raises(TypeError):
            MarketDataAndTailAnalyticsV15(causal_only="false")  # type: ignore[arg-type]

        # Causal path works cleanly under causal_only=True
        res = eng_live.compute_causal_features(data, window=20, tail_window=40, min_obs=8)
        assert res.path_mode == AnalyticsPathMode.CAUSAL_PREDICTIVE
        # Bar-derived microstructure proxies MUST be tagged BAR_PROXY (never DIRECT_OBSERVATION!)
        for proxy_key in (
            "amihud_illiquidity",
            "kyle_lambda_proxy",
            "corwin_schultz_spread",
            "abdi_ranaldo_spread",
            "roll_spread_proxy",
            "order_flow_imbalance",
            "market_impact_proxy",
        ):
            assert res.provenance_map[proxy_key] == ObservationProvenanceKind.BAR_PROXY
        for direct_key in (
            "rolling_mean",
            "rolling_std",
            "rolling_skew",
            "rolling_excess_kurt",
            "volume_activity",
            "dollar_volume_activity",
        ):
            assert res.provenance_map[direct_key] == ObservationProvenanceKind.DIRECT_OBSERVATION

        # Providing direct trade-signed buy/sell volumes upgrades ONLY order_flow_imbalance!
        bv = data["volume"] * 0.62
        sv = data["volume"] * 0.38
        res_dir = eng_live.compute_causal_features(
            data, direct_buy_volume=bv, direct_sell_volume=sv
        )
        assert res_dir.provenance_map["order_flow_imbalance"] == (
            ObservationProvenanceKind.DIRECT_OBSERVATION
        )
        assert res_dir.provenance_map["amihud_illiquidity"] == ObservationProvenanceKind.BAR_PROXY
        assert float(np.nanmedian(res_dir.features["order_flow_imbalance"])) == pytest.approx(
            0.24, abs=1e-12
        )

    def test_moments_hill_tail_dep_and_regime_shift_oracles(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.standard_t(df=4.0, size=600) * 0.02
        mom = scale_safe_moments_1d(x, ddof=1, bias=True)
        assert mom.mean == pytest.approx(float(np.mean(x)), rel=1e-12)
        assert mom.std == pytest.approx(float(np.std(x, ddof=1)), rel=1e-12)
        assert mom.skewness == pytest.approx(float(stats.skew(x, bias=True)), rel=1e-11)
        assert mom.excess_kurtosis == pytest.approx(
            float(stats.kurtosis(x, fisher=True, bias=True)), rel=1e-11
        )

        # Deterministic Pareto exact Hill oracle: X_j = (n / j)^(1/alpha) -> alpha_hat ~ alpha
        alpha_true = 2.5
        u_grid = np.arange(1, 501, dtype=np.float64) / 501.0
        pareto_x = (1.0 - u_grid) ** (-1.0 / alpha_true)
        hill = compute_hill_tail_index(pareto_x, side="right", tail_fraction=0.10)
        assert abs(hill.tail_index_alpha - alpha_true) < 0.25
        assert len(hill.sensitivity_alphas) == 4
        assert math.isfinite(hill.alpha_spread)

        # Tail dependence: comonotonic pair == 1.0, countermonotonic pair == 0.0
        z = rng.normal(size=400)
        panel_td = np.column_stack([z, z * 3.0 + 1.0, -z])
        td = compute_tail_dependence_matrix(panel_td, threshold_u=0.05, min_obs=20)
        assert td.lower_tail_matrix[0, 1] == pytest.approx(1.0, abs=0.05)
        assert td.upper_tail_matrix[0, 1] == pytest.approx(1.0, abs=0.05)
        assert td.lower_tail_matrix[0, 2] == pytest.approx(0.0, abs=1e-12)
        assert td.upper_tail_matrix[0, 2] == pytest.approx(0.0, abs=1e-12)

        # Descriptive diagnostics & regime-shift detection when causal_only=False
        eng_desc = MarketDataAndTailAnalyticsV15(causal_only=False)
        d_reg = _make_ohlcv_1d(200, seed=31)
        r_reg = np.concatenate([rng.normal(0.0, 0.008, 100), rng.normal(0.0, 0.032, 100)])
        reg_lbl = np.array([0] * 100 + [1] * 100, dtype=np.int64)
        rep = eng_desc.compute_descriptive_diagnostics(d_reg, returns=r_reg, regime_labels=reg_lbl)
        assert rep.path_mode == AnalyticsPathMode.DESCRIPTIVE_DIAGNOSTIC
        assert rep.regime_stability is not None
        assert rep.regime_stability.regime_shift_detected is True
        assert rep.regime_stability.max_vol_ratio > 2.5

    def test_causal_analytics_bit_exact_prefix_invariance(self) -> None:
        eng = MarketDataAndTailAnalyticsV15(causal_only=True)
        panel = _make_ohlcv_panel(80, 4, seed=55)
        t_cut = 60
        mut = {k: v.copy() for k, v in panel.items()}
        mut["close"][t_cut:] *= 1e150
        mut["high"][t_cut:] *= 1e150
        mut["low"][t_cut:] *= 1e150
        mut["open"][t_cut:] *= 1e150
        mut["volume"][t_cut:] *= 1e100

        r_a = eng.compute_causal_features(panel, window=15, tail_window=30, min_obs=6)
        r_b = eng.compute_causal_features(mut, window=15, tail_window=30, min_obs=6)
        for name in r_a.features:
            _assert_bit_exact_prefix(r_a.features[name], r_b.features[name], t_cut, name)


# ===========================================================================
# PILLAR 1: Deliverable 4 — 9-Factor Model, Attribution & Projection Bridge
# ===========================================================================


class TestCausalFactorModelAndBridge:
    """FM-8 isolated 9-factor construction, PIT fundamentals, attribution & Single-Zero bridge."""

    def _build_multimarket_fixture(self, *, t_len: int = 120, seed: int = 99) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        d0 = dt.date(2021, 1, 4)
        ts = np.array(
            [((d0 + dt.timedelta(days=i)) - _EPOCH).days * NS_PER_DAY for i in range(t_len)],
            dtype=np.int64,
        )
        # 8 US stocks + 8 CN stocks + 8 Crypto spot = 24 total assets across 3 FM-8 partitions
        # (4 assets/sector per partition so sector_neutral=True, min_assets_per_leg=2 runs!)
        n_us, n_cn, n_cr = 8, 8, 8
        n_tot = n_us + n_cn + n_cr
        uids = np.arange(100, 100 + n_tot, dtype=np.int64)
        markets = [MarketId.US_EQ] * n_us + [MarketId.CN_A] * n_cn + [MarketId.CRYPTO_24X7] * n_cr
        insts = (
            [InstrumentType.SINGLE_STOCK_US] * n_us
            + [InstrumentType.SINGLE_STOCK_CN] * n_cn
            + [InstrumentType.CRYPTO_SPOT] * n_cr
        )
        sectors = np.array([i % 2 for i in range(n_tot)], dtype=np.int64)

        rets = rng.normal(0.0004, 0.018, size=(t_len, n_tot))
        close = 50.0 * np.exp(np.cumsum(rets, axis=0))
        shares = rng.uniform(1e6, 5e7, size=(1, n_tot))
        mcap = close * shares
        vol = rng.uniform(2e5, 3e6, size=(t_len, n_tot))
        active = np.ones((t_len, n_tot), dtype=bool)
        dlret = np.full((t_len, n_tot), np.nan, dtype=np.float64)

        # US asset idx=0 delists at t=90 with dlret=-0.65 (active <= t=89, gone >= t=90)
        if t_len > 90:
            dlret[90, 0] = -0.65
            active[90:, 0] = False
            close[90:, 0] = np.nan

        # PIT fundamentals for US & CN available starting at t=10
        records: list[FundamentalPITRecord] = []
        for col in range(n_us + n_cn):
            uid = int(uids[col])
            mkt = markets[col]
            ins = insts[col]
            for metric, val in (
                ("book_to_market", 0.3 + 0.25 * (col % 5)),
                ("profitability", 0.05 + 0.04 * ((col + 1) % 5)),
                ("asset_growth", 0.02 + 0.06 * ((col + 2) % 5)),
                ("quality_safety", 0.4 + 0.1 * ((col + 3) % 5)),
                ("quality_growth", 0.03 + 0.03 * ((col + 4) % 5)),
            ):
                records.append(
                    FundamentalPITRecord(
                        asset_uid=uid,
                        market_id=mkt,
                        instrument_type=ins,
                        metric_name=metric,
                        period_end_ts_ns=int(ts[5]),
                        avail_ts_ns=int(ts[10]),
                        value=float(val),
                    )
                )

        return {
            "ts": ts,
            "uids": uids,
            "markets": markets,
            "insts": insts,
            "sectors": sectors,
            "close": close,
            "mcap": mcap,
            "vol": vol,
            "active": active,
            "dlret": dlret,
            "records": records,
        }

    def test_9_factors_fm8_isolation_era_absent_delisting_and_sector_neutral(self) -> None:
        fx = self._build_multimarket_fixture()
        cfg = FactorConstructionConfig(
            weighting="value",
            long_short_quantile=0.35,
            rebalance_frequency=5,
            sector_neutral=True,
            min_assets_per_leg=2,
            momentum_lookback=30,
            momentum_skip=5,
            vol_window=15,
            liq_window=10,
        )
        engine = CausalFactorModelAndAttributionV15(cfg)
        panels = engine.construct_factors(
            decision_ts_ns=fx["ts"],
            asset_uids=fx["uids"],
            market_ids=fx["markets"],
            instrument_types=fx["insts"],
            close=fx["close"],
            market_cap=fx["mcap"],
            volume=fx["vol"],
            active_mask=fx["active"],
            delist_return=fx["dlret"],
            sector_ids=fx["sectors"],
            fundamental_records=fx["records"],
        )

        us_code = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        cn_code = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
        cr_code = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)
        assert set(panels.keys()) == {us_code, cn_code, cr_code}

        us_p = panels[us_code]
        assert us_p.factor_names == CANONICAL_9_FACTORS
        assert us_p.n_delisted_realized == 1

        # Strict PIT fundamental gating: fundamentals become available at ts[10], so formation
        # date t-1=10 -> first valid fundamental factor return is t=11; t<=10 MUST be NaN!
        for fname in ("HML", "QMJ", "RMW", "CMA"):
            k_i = CANONICAL_9_FACTORS.index(fname)
            assert np.all(np.isnan(us_p.factor_returns[:11, k_i]))
            assert int(np.sum(np.isfinite(us_p.factor_returns[11:, k_i]))) > 50

        # Exact dollar-neutral & sector-neutral weight conservation on all active L/S dates!
        us_sectors = fx["sectors"][:8]
        for fname in CANONICAL_9_FACTORS[1:]:
            k_i = CANONICAL_9_FACTORS.index(fname)
            w_mat = us_p.factor_weights[fname]
            for t in np.flatnonzero(us_p.presence_i8[:, k_i] == PRESENCE_FRESH):
                wt = w_mat[t]
                assert abs(math.fsum(wt.tolist())) <= 1e-13
                assert abs(math.fsum(wt[wt > 0.0].tolist()) - 1.0) <= 1e-13
                assert abs(math.fsum(wt[wt < 0.0].tolist()) + 1.0) <= 1e-13
                # Sector neutrality on rebalance days
                if (t - 11) % cfg.rebalance_frequency == 0 and fname == "HML":
                    for s_val in np.unique(us_sectors):
                        assert abs(math.fsum(wt[us_sectors == s_val].tolist())) <= 1e-13

        # Crypto partition: fundamental factors MUST be honestly ERA_ABSENT (-1) & NaN!
        cr_p = panels[cr_code]
        for fname in ("HML", "QMJ", "RMW", "CMA"):
            k_i = CANONICAL_9_FACTORS.index(fname)
            assert np.all(np.isnan(cr_p.factor_returns[:, k_i]))
            assert np.all(cr_p.presence_i8[:, k_i] == PRESENCE_ERA_ABSENT)
        for fname in ("MKT", "SMB", "WML", "BAB", "LIQ"):
            k_i = CANONICAL_9_FACTORS.index(fname)
            assert int(np.sum(np.isfinite(cr_p.factor_returns[:, k_i]))) > 40

        # FM-8 ZERO CROSS-BLEED: shock CN & Crypto -> US factors MUST have 0.000e+00 diff!
        close_mut = fx["close"].copy()
        mcap_mut = fx["mcap"].copy()
        close_mut[:, 8:] *= 9.3
        mcap_mut[:, 8:] *= 9.3
        panels_mut = engine.construct_factors(
            decision_ts_ns=fx["ts"],
            asset_uids=fx["uids"],
            market_ids=fx["markets"],
            instrument_types=fx["insts"],
            close=close_mut,
            market_cap=mcap_mut,
            volume=fx["vol"],
            active_mask=fx["active"],
            delist_return=fx["dlret"],
            sector_ids=fx["sectors"],
            fundamental_records=fx["records"],
        )
        _assert_bit_exact_prefix(
            us_p.factor_returns, panels_mut[us_code].factor_returns, 120, "FM8_US_9F"
        )

        # PREFIX-TRUNCATION INVARIANCE: shock future bars & fundamentals after t_cut=85!
        t_cut = 85
        close_fut = fx["close"].copy()
        close_fut[t_cut:] *= 3.7
        mcap_fut = fx["mcap"].copy()
        mcap_fut[t_cut:] *= 3.7
        extra_rec = FundamentalPITRecord(
            asset_uid=101,
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            metric_name="book_to_market",
            period_end_ts_ns=int(fx["ts"][t_cut]),
            avail_ts_ns=int(fx["ts"][t_cut]),
            value=999.0,
        )
        panels_fut = engine.construct_factors(
            decision_ts_ns=fx["ts"],
            asset_uids=fx["uids"],
            market_ids=fx["markets"],
            instrument_types=fx["insts"],
            close=close_fut,
            market_cap=mcap_fut,
            volume=fx["vol"],
            active_mask=fx["active"],
            delist_return=fx["dlret"],
            sector_ids=fx["sectors"],
            fundamental_records=[*fx["records"], extra_rec],
        )
        _assert_bit_exact_prefix(
            us_p.factor_returns, panels_fut[us_code].factor_returns, t_cut, "PREFIX_US_9F"
        )

    def test_factor_attribution_exact_conservation_hac_and_subset_sensitivity(self) -> None:
        rng = np.random.default_rng(2025)
        t_len = 260
        f_mat = rng.normal(0.0, 0.01, size=(t_len, 9))
        regime_conc = rng.normal(0.0, 0.008, size=t_len)
        cost_drag = np.full(t_len, 0.0002, dtype=np.float64)

        true_betas = np.array([0.8, 0.25, -0.15, 0.4, 0.1, 0.05, -0.1, 0.2, 0.15])
        true_gamma = 0.35
        true_alpha = 0.0018  # Strong positive orthogonal alpha (~45% ann)
        # Positive AR(1) autocorrelated residual to verify Newey-West HAC SE > naive OLS SE!
        eps = np.zeros(t_len, dtype=np.float64)
        for t in range(1, t_len):
            eps[t] = 0.65 * eps[t - 1] + rng.normal(0.0, 0.003)

        r_gross = true_alpha + f_mat @ true_betas + true_gamma * regime_conc + eps

        engine = CausalFactorModelAndAttributionV15()
        attr = engine.attribute_strategy_returns(
            family_id="F1",
            strategy_gross_returns=r_gross,
            factor_returns=f_mat,
            factor_names=CANONICAL_9_FACTORS,
            regime_or_sector_effects={"sector_conc": regime_conc},
            cost_drag=cost_drag,
            rolling_window=60,
            min_rolling_obs=30,
        )

        # Exact return conservation: explained + residual == total_net_returns to <= 1e-12!
        assert attr.max_conservation_error <= 1e-12
        direct_recon = (
            attr.factor_explained_returns
            + attr.regime_sector_explained_returns
            - attr.cost_drag_series
            + attr.alpha_component_series
            + attr.idiosyncratic_residuals
        )
        assert float(np.max(np.abs(direct_recon - attr.total_net_returns))) <= 1e-12

        # Recovers positive statistically significant orthogonal alpha & true betas!
        assert attr.beats_known_factors_stat_sig is True
        assert abs(attr.alpha_per_period - true_alpha) < 0.0015
        for j, fn in enumerate(CANONICAL_9_FACTORS):
            assert abs(attr.factor_betas[fn] - true_betas[j]) < 0.15
        assert abs(attr.regime_gammas["sector_conc"] - true_gamma) < 0.15

        # Newey-West HAC SE (lags>0) > naive White/OLS SE (lags=0) under positive AR(1) errors!
        reg_l0 = multivariate_ols_ridge_hac_fp64(r_gross, f_mat, hac_lags=0)
        reg_l6 = multivariate_ols_ridge_hac_fp64(r_gross, f_mat, hac_lags=6)
        assert reg_l6.std_errors[0] > reg_l0.std_errors[0]

        # Subset sensitivity covers all 6 canonical subsets (CAPM -> FULL_9F)
        sub_names = [row.subset_name for row in attr.subset_sensitivity]
        assert sub_names == ["CAPM_1F", "FF3", "CARHART_4F", "FF5", "FF6", "FULL_9F"]

        # Rolling attribution prefix invariance (0.000e+00 drift on t < 180 when t >= 180 mutated!)
        r_mut = r_gross.copy()
        r_mut[180:] = 5.0
        attr_mut = engine.attribute_strategy_returns(
            family_id="F1",
            strategy_gross_returns=r_mut,
            factor_returns=f_mat,
            factor_names=CANONICAL_9_FACTORS,
            regime_or_sector_effects={"sector_conc": regime_conc},
            cost_drag=cost_drag,
            rolling_window=60,
            min_rolling_obs=30,
        )
        _assert_bit_exact_prefix(attr.rolling_alpha, attr_mut.rolling_alpha, 180, "rolling_alpha")
        _assert_bit_exact_prefix(
            attr.loading_stability["MKT"].rolling_betas,
            attr_mut.loading_stability["MKT"].rolling_betas,
            180,
            "rolling_beta_MKT",
        )

        # Pure factor clone (zero alpha) must NOT claim significant alpha!
        r_clone = f_mat @ true_betas
        attr_clone = engine.attribute_strategy_returns(
            family_id="F5", strategy_gross_returns=r_clone, factor_returns=f_mat
        )
        assert abs(attr_clone.alpha_per_period) <= 1e-13
        assert attr_clone.beats_known_factors_stat_sig is False

        # Strict 5-family closure: F6 rejected fail-closed!
        with pytest.raises(ValueError):
            engine.attribute_strategy_returns(
                family_id="F6", strategy_gross_returns=r_gross, factor_returns=f_mat
            )

    def test_factor_projection_bridge_pure_fp32_single_zero_fm8_and_gradcheck(self) -> None:
        # 1) Isolated init RNG (global CPU RNG bit-identical before & after construction)
        torch.manual_seed(12345)
        rng_before = torch.get_rng_state().clone()
        cfg = FactorProjectionBridgeConfig(
            family_id="F3", hidden_dim=16, factor_dim=9, bottleneck_dim=12, enabled=True
        )
        bridge = FactorConditionedProjectionBridge(cfg)
        assert torch.equal(rng_before, torch.get_rng_state())

        # Pure IEEE FP32 parameters
        for p in bridge.parameters():
            assert p.dtype == torch.float32

        # Rejects 6th family & downward precision (bf16/fp16) fail-closed!
        with pytest.raises(ValueError):
            FactorProjectionBridgeConfig(family_id="F6")
        h_bf16 = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        f_bf16 = torch.randn(2, 4, 9, dtype=torch.bfloat16)
        with pytest.raises(TypeError, match="pure IEEE FP32/FP64"):
            bridge(h_bf16, f_bf16)

        # 2) enabled=False => literal 0.000e+00 pass-through
        torch.manual_seed(7)
        h = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
        fac = torch.randn(2, 5, 9, dtype=torch.float32, requires_grad=True)
        out_dis = bridge(h, fac, enabled=False)
        assert out_dis is h
        assert float((out_dis - h).abs().max().item()) == 0.0

        # 3) Single-Zero W_out=0: step-0 0.000e+00 delta, LIVE step-0 dL/dW_out, LIVE step-1!
        out0 = bridge(h, fac)
        assert out0.dtype == torch.float32
        assert float((out0 - h).abs().max().item()) == 0.0
        loss0 = (out0 * torch.arange(1, 17, dtype=torch.float32)).sum()
        loss0.backward()
        assert bridge.w_out.weight.grad is not None
        assert float(bridge.w_out.weight.grad.abs().max().item()) > 1e-4

        # Take 1 SGD step on w_out -> step-1 upstream fc1.weight & fac receive live finite grads!
        with torch.no_grad():
            bridge.w_out.weight -= 0.1 * bridge.w_out.weight.grad
        bridge.zero_grad()
        h2 = h.detach().clone().requires_grad_(True)
        fac2 = fac.detach().clone().requires_grad_(True)
        out1 = bridge(h2, fac2)
        assert float((out1 - h2).abs().max().item()) > 1e-6
        (out1.square().sum()).backward()
        assert bridge.fc1.weight.grad is not None
        assert float(bridge.fc1.weight.grad.abs().max().item()) > 1e-6
        assert fac2.grad is not None and torch.isfinite(fac2.grad).all()

        # 4) ERA_ABSENT=-1 & sentinel NaN zero-leakage (forward AND backward!)
        h_ea = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
        fac_ea = torch.randn(2, 4, 9, dtype=torch.float32)
        pres_ea = torch.ones(2, 4, 9, dtype=torch.int8)
        # Token (0, 1) has ALL factors ERA_ABSENT with sentinel NaN!
        pres_ea[0, 1, :] = ERA_ABSENT
        fac_ea[0, 1, :] = float("nan")
        # Token (1, 2) has partial ERA_ABSENT on factors 2, 4, 5, 6 with sentinel NaN!
        pres_ea[1, 2, [2, 4, 5, 6]] = ERA_ABSENT
        fac_ea[1, 2, [2, 4, 5, 6]] = float("nan")
        fac_ea.requires_grad_(True)

        out_ea = bridge(h_ea, fac_ea, factor_presence_i8=pres_ea)
        assert torch.isfinite(out_ea).all()
        assert float((out_ea[0, 1] - h_ea[0, 1]).abs().max().item()) == 0.0
        out_ea.square().sum().backward()
        assert fac_ea.grad is not None and torch.isfinite(fac_ea.grad).all()
        assert float(fac_ea.grad[0, 1].abs().max().item()) == 0.0
        assert float(fac_ea.grad[1, 2, [2, 4, 5, 6]].abs().max().item()) == 0.0

        # 5) FM-8 zero cross-partition forward & backward bleed!
        us_c = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        cn_c = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
        fm8_ids = torch.tensor([[us_c, us_c, cn_c, cn_c]], dtype=torch.int64)
        h_a = torch.randn(1, 4, 16, dtype=torch.float32, requires_grad=True)
        f_a = torch.randn(1, 4, 9, dtype=torch.float32, requires_grad=True)
        out_a = bridge(h_a, f_a, fm8_partition_ids=fm8_ids)
        out_a[:, :2].sum().backward()
        grad_us_a = f_a.grad[:, :2].clone()

        h_b = h_a.detach().clone().requires_grad_(True)
        f_b = f_a.detach().clone()
        f_b[:, 2:] = 77.0  # Shock CN tokens massively!
        f_b.requires_grad_(True)
        out_b = bridge(h_b, f_b, fm8_partition_ids=fm8_ids)
        out_b[:, :2].sum().backward()
        assert float((out_a[:, :2] - out_b[:, :2]).abs().max().item()) == 0.0
        assert float((grad_us_a - f_b.grad[:, :2]).abs().max().item()) == 0.0

        # Illegal FM-8 partition code fails closed!
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            bridge(
                h_a.detach(),
                f_a.detach(),
                fm8_partition_ids=torch.tensor([[999, us_c, cn_c, cn_c]]),
            )

        # 6) Exact FP64 torch.autograd.gradcheck & extreme 1e250 stability + reset_single_zero!
        h64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
        f64 = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda x, y: bridge(x, y), (h64, f64), eps=1e-6, atol=1e-5)

        f_huge = torch.full((1, 2, 9), 1e250, dtype=torch.float64)
        out_huge = bridge(torch.zeros(1, 2, 16, dtype=torch.float64), f_huge)
        assert torch.isfinite(out_huge).all()

        bridge.reset_single_zero()
        assert float(bridge.w_out.weight.abs().max().item()) == 0.0
        assert float((bridge(h.detach(), fac.detach()) - h.detach()).abs().max().item()) == 0.0

    def test_price_and_custom_index_weighting_and_panel_fundamentals_era_absent(self) -> None:
        # 1) Verify PRICE_WEIGHTED & CUSTOM_EXPLICIT index genealogy weighting schemes
        d1 = ("2022-05-02", _iso_ts_ns("2022-05-02"))
        ev = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
            ConstituentMembershipEvent(
                2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
        ]
        bars = [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=20.0,
                close=22.0,
                custom_weight_lagged=3.0,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=80.0,
                close=80.0,
                custom_weight_lagged=1.0,
            ),
        ]
        rec_pw = IndexGenealogyReconstructor(
            index_id="PW_IDX",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
            weighting_scheme=IndexWeightingScheme.PRICE_WEIGHTED,
        )
        p_pw = rec_pw.reconstruct([d1], ev, bars).points[0]
        assert p_pw.constituents[0].weight == pytest.approx(0.2, abs=1e-15)
        assert p_pw.constituents[1].weight == pytest.approx(0.8, abs=1e-15)
        assert p_pw.period_price_return == pytest.approx(0.02, abs=1e-15)

        rec_cw = IndexGenealogyReconstructor(
            index_id="CW_IDX",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
            weighting_scheme=IndexWeightingScheme.CUSTOM_EXPLICIT,
        )
        p_cw = rec_cw.reconstruct([d1], ev, bars).points[0]
        assert p_cw.constituents[0].weight == pytest.approx(0.75, abs=1e-15)
        assert p_cw.period_price_return == pytest.approx(0.075, abs=1e-15)

        # 2) Verify fundamental_panels + fundamental_era_absent early-era honesty in 9-factor model
        fx = self._build_multimarket_fixture(t_len=60, seed=404)
        bm_vals = np.tile(np.linspace(0.2, 1.8, fx["close"].shape[1]), (60, 1))
        bm_avail = np.broadcast_to(fx["ts"][:, None], bm_vals.shape).copy()
        # Early era t < 20 structurally ERA_ABSENT (-1)
        ea_fund = np.zeros(60, dtype=bool)
        ea_fund[:20] = True
        cfg = FactorConstructionConfig(
            min_assets_per_leg=2,
            momentum_lookback=20,
            momentum_skip=5,
            vol_window=10,
            liq_window=6,
        )
        eng = CausalFactorModelAndAttributionV15(cfg)
        panels = eng.construct_factors(
            decision_ts_ns=fx["ts"],
            asset_uids=fx["uids"],
            market_ids=fx["markets"],
            instrument_types=fx["insts"],
            close=fx["close"],
            market_cap=fx["mcap"],
            volume=fx["vol"],
            active_mask=fx["active"],
            fundamental_panels={"book_to_market": (bm_vals, bm_avail)},
            fundamental_era_absent=ea_fund,
        )
        us_c = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        hml_i = CANONICAL_9_FACTORS.index("HML")
        assert np.all(np.isnan(panels[us_c].factor_returns[:21, hml_i]))
        assert np.all(panels[us_c].presence_i8[:21, hml_i] == PRESENCE_ERA_ABSENT)
        assert int(np.sum(np.isfinite(panels[us_c].factor_returns[21:, hml_i]))) > 30


# ===========================================================================
# PILLAR 2: Extreme FP64 Scales (2^-500, 1e308) & Degenerate/Constant/Empty
# ===========================================================================


class TestExtremeScalesAndDegenerates:
    """Zero overflow/underflow on [2^-500, 1e308], constant, empty, all-NaN, and 0 warnings."""

    @pytest.mark.parametrize("scale_pow2", [-500, 0, 1000])
    def test_extreme_fp64_scales_across_all_4_engines(self, scale_pow2: int) -> None:
        # 1) ALL 24 technical indicators scale safety across 2^-500..2^1000 (~1e301) — ZERO skips!
        inv = TechnicalIndicatorInventoryV15()
        base = _make_ohlcv_1d(270, seed=11, scale_pow2=0)
        scaled = _make_ohlcv_1d(270, seed=11, scale_pow2=scale_pow2)

        # Panel OHLCV [65, 6] for all 4 panel indicators at exact power-of-2 price scale
        rng_p = np.random.default_rng(19)
        c_p0 = 100.0 * np.exp(np.cumsum(rng_p.normal(0.0, 0.015, size=(65, 6)), axis=0))
        c_ps = c_p0.copy()
        rem_p = scale_pow2
        while rem_p > 512:
            c_ps = np.ldexp(c_ps, 512)
            rem_p -= 512
        while rem_p < -512:
            c_ps = np.ldexp(c_ps, -512)
            rem_p += 512
        c_ps = np.ldexp(c_ps, rem_p)
        us_code = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        cn_code = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
        fm8_p = np.array([us_code, us_code, us_code, cn_code, cn_code, cn_code], dtype=np.int64)
        panel_base = {"close": c_p0, "fm8_partition_ids": fm8_p}
        panel_sc = {"close": c_ps, "fm8_partition_ids": fm8_p}

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tested_count = 0
            for spec in inv.list_specs():
                tested_count += 1
                if spec.requires_panel:
                    v_base = inv.compute_indicator(spec.name, panel_base).values
                    v_sc = inv.compute_indicator(spec.name, panel_sc).values
                elif spec.scale_invariant_price:
                    v_base = inv.compute_indicator(spec.name, base).values
                    v_sc = inv.compute_indicator(spec.name, scaled).values
                else:
                    # amihud_illiquidity: exact dollar-volume homogeneity (2^k*C, 2^-k*V) == (C, V)
                    k_am = max(-300, min(300, scale_pow2))
                    base_am = _make_ohlcv_1d(70, seed=11, scale_pow2=0)
                    sc_am = _make_ohlcv_1d(70, seed=11, scale_pow2=k_am)
                    sc_am["volume"] = np.ldexp(base_am["volume"], -k_am)
                    v_base = inv.compute_indicator(spec.name, base_am).values
                    v_sc = inv.compute_indicator(spec.name, sc_am).values
                ok = np.isfinite(v_base) & np.isfinite(v_sc)
                assert np.array_equal(np.isnan(v_base), np.isnan(v_sc)), spec.name
                assert bool(np.any(ok)), f"{spec.name} produced zero finite values!"
                assert float(np.max(np.abs(v_base[ok] - v_sc[ok]))) <= 1e-11, spec.name
            assert tested_count == 24

            # 2) Distribution moments, Hill, & Pearson/Spearman correlation scale invariance
            rng = np.random.default_rng(17)
            x0 = rng.normal(0.01, 0.02, size=80)
            y0 = 0.7 * x0 + rng.normal(0.0, 0.01, size=80)
            s_val = math.ldexp(1.0, scale_pow2)
            xs = x0 * s_val
            ys = y0 * s_val
            m0 = scale_safe_moments_1d(x0)
            ms = scale_safe_moments_1d(xs)
            assert abs(m0.skewness - ms.skewness) <= 1e-12
            assert abs(m0.excess_kurtosis - ms.excess_kurtosis) <= 1e-12
            assert (
                abs(scale_safe_pearson_corr_1d(x0, y0) - scale_safe_pearson_corr_1d(xs, ys))
                <= 1e-12
            )
            assert (
                abs(scale_safe_spearman_corr_1d(x0, y0) - scale_safe_spearman_corr_1d(xs, ys))
                <= 1e-12
            )
            h0 = compute_hill_tail_index(x0, side="right", tail_fraction=0.15)
            hs = compute_hill_tail_index(xs, side="right", tail_fraction=0.15)
            assert abs(h0.tail_index_alpha - hs.tail_index_alpha) <= 1e-12

            # 3) Index Genealogy at extreme constituent prices (2^-500 and ~1e301)
            d1 = ("2022-02-01", _iso_ts_ns("2022-02-01"))
            ev = [
                ConstituentMembershipEvent(
                    1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
                ),
                ConstituentMembershipEvent(
                    2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
                ),
            ]
            bars = [
                ConstituentSessionBar(
                    1,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    d1[0],
                    d1[1],
                    d1[1],
                    prev_close=1.0 * s_val,
                    close=1.05 * s_val,
                    dividend_per_new_share=0.02 * s_val,
                ),
                ConstituentSessionBar(
                    2,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    d1[0],
                    d1[1],
                    d1[1],
                    prev_close=2.0 * s_val,
                    close=2.04 * s_val,
                    dividend_per_new_share=0.0,
                ),
            ]
            rec = IndexGenealogyReconstructor(
                index_id="EXTREME_SCALE",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                currency="USD",
                calendar_id="XNYS",
            )
            ser = rec.reconstruct([d1], ev, bars)
            pt = ser.points[0]
            assert math.isfinite(pt.price_return_level) and math.isfinite(pt.total_return_level)
            assert (
                abs(pt.total_return_level - (pt.price_return_level + pt.reinvested_dividend_wealth))
                <= 1e-12
            )

            # 4) OLS + Newey-West HAC t-stat invariance at 2^-500 & 2^1000!
            reg0 = multivariate_ols_ridge_hac_fp64(y0, x0[:, None], hac_lags=3)
            regs = multivariate_ols_ridge_hac_fp64(ys, xs[:, None], hac_lags=3)
            assert float(np.max(np.abs(reg0.t_stats - regs.t_stats))) <= 1e-11

    def test_1e308_and_empty_constant_all_nan_inputs_zero_warnings(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Direct 1e308 scale moments & correlation
            arr_huge = np.array([0.8e308, 0.9e308, 1.0e308, 0.95e308, 0.85e308], dtype=np.float64)
            mh = scale_safe_moments_1d(arr_huge)
            assert math.isfinite(mh.mean) and math.isfinite(mh.std) and math.isfinite(mh.skewness)

            # Empty, length-1, constant, all-NaN
            for bad in (
                np.empty(0, dtype=np.float64),
                np.array([42.0], dtype=np.float64),
                np.full(20, 7.0, dtype=np.float64),
                np.full(20, np.nan, dtype=np.float64),
            ):
                m = scale_safe_moments_1d(bad)
                assert math.isnan(m.skewness) and math.isnan(m.excess_kurtosis)
                h = compute_hill_tail_index(bad)
                assert math.isnan(h.tail_index_alpha)

            # Empty OHLCV through Inventory & Causal Analytics
            inv = TechnicalIndicatorInventoryV15()
            empty_ohlcv = {
                k: np.empty(0, dtype=np.float64) for k in ("open", "high", "low", "close", "volume")
            }
            for spec in inv.list_specs():
                if not spec.requires_panel:
                    res = inv.compute_indicator(spec.name, empty_ohlcv)
                    assert res.values.shape == (0,)
            eng = MarketDataAndTailAnalyticsV15(causal_only=True)
            c_empty = eng.compute_causal_features(empty_ohlcv)
            assert all(arr.shape == (0,) for arr in c_empty.features.values())

            # Constant prices -> Bollinger zscore, RSI, ADX, Kaufman ER return honest NaN (NOT 0!)
            const_ohlcv = {
                k: np.full(40, 100.0, dtype=np.float64)
                for k in ("open", "high", "low", "close", "volume")
            }
            for nm in ("bollinger_zscore", "wilder_rsi", "wilder_adx", "kaufman_er"):
                res_c = inv.compute_indicator(nm, const_ohlcv)
                assert np.all(np.isnan(res_c.values)), (
                    f"{nm} must emit honest NaN on constant series"
                )

            # Constant 0.7 panel -> market_pct_above_ma MUST be exact 0.0 (zero FP64 false pos!)
            const_07_panel = {"close": np.full((60, 4), 0.7, dtype=np.float64)}
            pct_07 = inv.compute_indicator("market_pct_above_ma", const_07_panel).values
            assert np.all(pct_07[49:] == 0.0)

            # 1e308 panel through market_ad_ratio & market_pct_above_ma: ZERO overflow warnings!
            huge_panel = {"close": np.full((30, 4), 0.5e308, dtype=np.float64)}
            huge_panel["close"][15:, :2] = 0.8e308
            ad_huge = inv.compute_indicator("market_ad_ratio", huge_panel).values
            assert math.isfinite(float(ad_huge[15])) and float(ad_huge[15]) == pytest.approx(0.5)


# ===========================================================================
# PILLAR 3: #1694 Deterministic Hypothesis Bug-to-Property & Implicit Invariants
# ===========================================================================


class _ForeignModeEnum(enum.IntEnum):
    MODE_A_PRE2024 = 0


class TestHypothesisFormalInvariants:
    """Deterministic Hypothesis (derandomize=True) universal invariant & bug-to-property suites."""

    @FAST_SETTINGS
    @given(
        r1=st.floats(min_value=-0.4, max_value=0.6, allow_nan=False, allow_infinity=False),
        r2=st.floats(min_value=-0.4, max_value=0.6, allow_nan=False, allow_infinity=False),
        div1=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
        split1=st.sampled_from([0.5, 1.0, 2.0, 3.0]),
        scale_exp=st.integers(min_value=-500, max_value=500),
        future_shock=st.floats(
            min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
    )
    def test_prop_index_genealogy_accounting_and_prefix_invariance(
        self,
        r1: float,
        r2: float,
        div1: float,
        split1: float,
        scale_exp: int,
        future_shock: float,
    ) -> None:
        s = math.ldexp(1.0, scale_exp)
        d1 = ("1955-03-01", _iso_ts_ns("1955-03-01"))
        d2 = ("1955-03-02", _iso_ts_ns("1955-03-02"))
        ev = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
            ConstituentMembershipEvent(
                2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
        ]
        p1_prev, p2_prev = 1.0 * s, 1.5 * s
        p1_curr = (p1_prev * (1.0 + r1)) / split1
        p2_curr = p2_prev * (1.0 + r2)
        b_base = [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=p1_prev,
                close=p1_curr,
                split_ratio=split1,
                dividend_per_new_share=(div1 * s) / split1,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=p2_prev,
                close=p2_curr,
            ),
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=p1_curr,
                close=p1_curr * 1.01,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=p2_curr,
                close=p2_curr * 0.99,
            ),
        ]
        b_mut = list(b_base[:2]) + [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=p1_curr,
                close=p1_curr * future_shock,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d2[0],
                d2[1],
                d2[1],
                prev_close=p2_curr,
                close=p2_curr * future_shock,
            ),
        ]
        rec = IndexGenealogyReconstructor(
            index_id="PROP_IDX",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
        )
        s_base = rec.reconstruct([d1, d2], ev, b_base)
        s_mut = rec.reconstruct([d1, d2], ev, b_mut)
        p1_a, p1_b = s_base.points[0], s_mut.points[0]

        # Exact prefix invariance (0.000e+00) on d1 despite d2 future shock!
        assert p1_a.price_return_level == p1_b.price_return_level
        assert p1_a.total_return_level == p1_b.total_return_level
        assert p1_a.reinvested_dividend_wealth == p1_b.reinvested_dividend_wealth

        # Exact accounting identities on BOTH dates!
        for pt in s_base.points:
            assert abs(pt.weight_sum_fp64 - 1.0) <= 1e-14
            assert (
                abs(pt.period_total_return - (pt.period_price_return + pt.period_dividend_yield))
                <= 1e-13
            )
            assert abs(
                pt.total_return_level - (pt.price_return_level + pt.reinvested_dividend_wealth)
            ) <= 1e-11 * max(1.0, abs(pt.total_return_level))

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=10_000),
        scale_exp=st.integers(min_value=-500, max_value=500),
        ind_name=st.sampled_from(
            tuple(spec.name for spec in TechnicalIndicatorInventoryV15().list_specs())
        ),
    )
    def test_prop_indicators_scale_and_prefix_invariance(
        self, seed: int, scale_exp: int, ind_name: str
    ) -> None:
        """Sweep ALL 24/24 registered indicators for scale & 0.000e+00 prefix invariance."""
        inv = TechnicalIndicatorInventoryV15()
        spec = inv.get_spec(ind_name)
        if spec.requires_panel:
            rng_p = np.random.default_rng(seed)
            c0 = 100.0 * np.exp(np.cumsum(rng_p.normal(0.0, 0.015, size=(60, 6)), axis=0))
            cs = np.ldexp(c0, scale_exp)
            us_c = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
            fm8 = np.full(6, us_c, dtype=np.int64)
            v0 = inv.compute_indicator(ind_name, {"close": c0, "fm8_partition_ids": fm8}).values
            vs = inv.compute_indicator(ind_name, {"close": cs, "fm8_partition_ids": fm8}).values
            assert np.array_equal(np.isnan(v0), np.isnan(vs))
            ok = np.isfinite(v0)
            if np.any(ok):
                assert float(np.max(np.abs(v0[ok] - vs[ok]))) <= 1e-11
            c_mut = c0.copy()
            c_mut[52:, :] = 1e200
            vm = inv.compute_indicator(ind_name, {"close": c_mut, "fm8_partition_ids": fm8}).values
            _assert_bit_exact_prefix(v0, vm, 52, ind_name)
            return

        overrides = {"window": 24, "skip": 4} if ind_name == "momentum_12_1_skip" else None
        d0 = _make_ohlcv_1d(45, seed=seed, scale_pow2=0)
        if spec.scale_invariant_price:
            ds = _make_ohlcv_1d(45, seed=seed, scale_pow2=scale_exp)
        else:
            # amihud_illiquidity: invariant under (2^k * close, 2^-k * volume)
            k_am = max(-300, min(300, scale_exp))
            ds = _make_ohlcv_1d(45, seed=seed, scale_pow2=k_am)
            ds["volume"] = np.ldexp(d0["volume"], -k_am)
        v0 = inv.compute_indicator(ind_name, d0, param_overrides=overrides).values
        vs = inv.compute_indicator(ind_name, ds, param_overrides=overrides).values
        assert np.array_equal(np.isnan(v0), np.isnan(vs))
        ok = np.isfinite(v0)
        if np.any(ok):
            assert float(np.max(np.abs(v0[ok] - vs[ok]))) <= 1e-11

        # Bit-exact 0.000e+00 prefix truncation under extreme future mutation!
        d_mut = {k: v.copy() for k, v in d0.items()}
        d_mut["close"][35:] = 1e200
        d_mut["high"][35:] = 1.2e200
        d_mut["low"][35:] = 0.8e200
        d_mut["open"][35:] = 1e200
        vm = inv.compute_indicator(ind_name, d_mut, param_overrides=overrides).values
        _assert_bit_exact_prefix(v0, vm, 35, ind_name)

    @FAST_SETTINGS
    @given(
        vals=st.lists(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            min_size=12,
            max_size=40,
        ),
        scale_exp=st.integers(min_value=-500, max_value=500),
    )
    def test_prop_moments_and_hill_power_of_two_invariance(
        self, vals: list[float], scale_exp: int
    ) -> None:
        x = np.asarray(vals, dtype=np.float64)
        xs = np.ldexp(x, scale_exp) if abs(scale_exp) <= 500 else x * math.ldexp(1.0, scale_exp)
        m0 = scale_safe_moments_1d(x)
        ms = scale_safe_moments_1d(xs)
        if math.isfinite(m0.skewness):
            assert abs(m0.skewness - ms.skewness) <= 1e-12
        else:
            assert math.isnan(ms.skewness)
        if math.isfinite(m0.excess_kurtosis):
            assert abs(m0.excess_kurtosis - ms.excess_kurtosis) <= 1e-12
        else:
            assert math.isnan(ms.excess_kurtosis)

        h0 = compute_hill_tail_index(x, side="right", tail_fraction=0.25)
        hs = compute_hill_tail_index(xs, side="right", tail_fraction=0.25)
        if math.isfinite(h0.tail_index_alpha):
            assert abs(h0.tail_index_alpha - hs.tail_index_alpha) <= 1e-11
        else:
            assert math.isnan(hs.tail_index_alpha)

    @MED_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        ridge_lam=st.sampled_from([0.0, 1e-4, 1e-2, 0.5]),
        family_id=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    )
    def test_prop_factor_attribution_exact_conservation(
        self, seed: int, ridge_lam: float, family_id: str
    ) -> None:
        rng = np.random.default_rng(seed)
        t_len = 80
        f_mat = rng.normal(0.0, 0.015, size=(t_len, 4))
        z_eff = rng.normal(0.0, 0.01, size=t_len)
        cost = rng.uniform(0.0, 0.001, size=t_len)
        r_gross = (
            0.001
            + f_mat @ np.array([0.7, -0.2, 0.3, 0.1])
            + 0.2 * z_eff
            + rng.normal(0.0, 0.005, size=t_len)
        )
        engine = CausalFactorModelAndAttributionV15()
        res = engine.attribute_strategy_returns(
            family_id=family_id,
            strategy_gross_returns=r_gross,
            factor_returns=f_mat,
            factor_names=("MKT", "SMB", "HML", "WML"),
            regime_or_sector_effects={"regime": z_eff},
            cost_drag=cost,
            ridge_lambda=ridge_lam,
            rolling_window=30,
            min_rolling_obs=15,
        )
        assert res.max_conservation_error <= 1e-12
        assert res.family_id == family_id

    @FAST_SETTINGS
    @given(
        ts_valid=st.one_of(
            st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=-NS_PER_DAY),
            st.integers(min_value=NS_PER_DAY, max_value=SEAL_CUTOFF_TS_NS - NS_PER_DAY),
        ),
        post_seal_extra=st.integers(min_value=0, max_value=365 * NS_PER_DAY),
        u64_wrap=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
    )
    def test_prop_clock_closure_mode_a_seal_and_foreign_enum_rejection(
        self, ts_valid: int, post_seal_extra: int, u64_wrap: int
    ) -> None:
        # Valid signed pre-1970 or post-1970 Mode A timestamp accepted
        ev = ConstituentMembershipEvent(
            1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", ts_valid, ts_valid
        )
        assert ev.effective_ts_ns == ts_valid

        # Mode A >= 2024-01-01T00:00:00Z raises SealViolationError
        with pytest.raises(SealViolationError):
            ConstituentMembershipEvent(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "ADMIT",
                SEAL_CUTOFF_TS_NS + post_seal_extra,
                SEAL_CUTOFF_TS_NS + post_seal_extra,
                data_mode=DataMode.MODE_A_PRE2024,
            )

        # INT64_MIN, uint64 wrap, bool, and foreign Enum all fail closed!
        for bad_ts, exc_t in ((INT64_MIN, ValueError), (u64_wrap, ValueError), (True, TypeError)):
            with pytest.raises(exc_t):
                ConstituentMembershipEvent(
                    1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", bad_ts, ts_valid
                )
        with pytest.raises(TypeError):
            ConstituentMembershipEvent(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "ADMIT",
                ts_valid,
                ts_valid,
                data_mode=_ForeignModeEnum.MODE_A_PRE2024,  # type: ignore[arg-type]
            )

    @MED_SETTINGS
    @given(
        family_id=st.sampled_from(CANONICAL_FIVE_FAMILIES),
        batch=st.integers(min_value=1, max_value=3),
        seq_len=st.integers(min_value=2, max_value=6),
        seed=st.integers(min_value=1, max_value=5000),
    )
    def test_prop_projection_bridge_single_zero_enabled_false_and_nan_safety(
        self, family_id: str, batch: int, seq_len: int, seed: int
    ) -> None:
        bridge = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(
                family_id=family_id, hidden_dim=8, factor_dim=9, bottleneck_dim=6, init_seed=seed
            )
        )
        gen = torch.Generator().manual_seed(seed)
        h = torch.randn(batch, seq_len, 8, generator=gen, dtype=torch.float32)
        fac = torch.randn(batch, seq_len, 9, generator=gen, dtype=torch.float32)
        pres = torch.ones(batch, seq_len, 9, dtype=torch.int8)
        pres[:, 0, :] = ERA_ABSENT
        fac[:, 0, :] = float("nan")

        # enabled=False => 0.000e+00
        assert (
            float((bridge(h, fac, factor_presence_i8=pres, enabled=False) - h).abs().max()) == 0.0
        )
        # Step-0 Single-Zero W_out=0 => 0.000e+00 AND zero NaN propagation!
        out0 = bridge(h, fac, factor_presence_i8=pres, enabled=True)
        assert torch.isfinite(out0).all()
        assert float((out0 - h).abs().max().item()) == 0.0

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        collin_pow=st.integers(min_value=2, max_value=9),
        hac_lags=st.sampled_from([0, 2, 4]),
        ridge_lam=st.sampled_from([0.0, 1e-4, 1.0, 1e12]),
    )
    def test_prop_p0_1_hac_svd_consistency_on_ill_conditioned_design(
        self, seed: int, collin_pow: int, hac_lags: int, ridge_lam: float
    ) -> None:
        """#1694 Bug-to-Property (P0-1): single-SVD HAC matches exact SVD oracle at cond<=1e9."""
        rng = np.random.default_rng(seed)
        n = 120
        mkt = rng.normal(0.0, 0.01, size=n)
        eps = 10.0 ** (-collin_pow)
        reg = 1.0 + eps * rng.normal(0.0, 1.0, size=n)
        y = -(0.8 * mkt + rng.normal(0.0, 0.01, size=n))  # true alpha == 0.0

        res = multivariate_ols_ridge_hac_fp64(
            y, np.column_stack([mkt, reg]), ridge_lambda=ridge_lam, hac_lags=hac_lags
        )
        # Independent exact Newey-West oracle (thin SVD for OLS; exact FWL Schur for Ridge)
        xd = np.column_stack([np.ones(n), mkt, reg])
        if ridge_lam == 0.0:
            u_m, s_v, vt_m = np.linalg.svd(xd, full_matrices=False)
            b_ref = vt_m.T @ ((1.0 / s_v)[:, None] * u_m.T)
        else:
            # Exact FWL Schur complement (zero Householder 1+1e-15 loss at collin=1e9, lam=1e12!)
            x_raw = np.column_stack([mkt, reg])
            mu_x = np.array([float(np.mean(x_raw[:, j])) for j in range(2)], dtype=np.float64)
            xc_ref = np.column_stack(
                [
                    (x_raw[:, j] - x_raw[0, j]) - float(np.mean(x_raw[:, j] - x_raw[0, j]))
                    for j in range(2)
                ]
            )
            b_slopes_ref = np.linalg.solve(
                xc_ref.T @ xc_ref + np.diag([ridge_lam, ridge_lam]), xc_ref.T
            )
            b0_ref = np.full(n, 1.0 / float(n), dtype=np.float64) - mu_x @ b_slopes_ref
            b_ref = np.vstack([b0_ref[None, :], b_slopes_ref])
        theta_ref = b_ref @ y
        u_ref = y - xd @ theta_ref
        g_ref = b_ref * u_ref[None, :]
        c_ref = g_ref @ g_ref.T
        for lag in range(1, hac_lags + 1):
            wb = 1.0 - float(lag) / float(hac_lags + 1)
            gl = g_ref[:, lag:] @ g_ref[:, :-lag].T
            c_ref = c_ref + wb * (gl + gl.T)
        c_ref = (float(n) / float(n - 3)) * 0.5 * (c_ref + c_ref.T)
        se_ref = np.sqrt(np.maximum(np.diag(c_ref), 0.0))

        rel_se_err = float(np.max(np.abs(res.std_errors - se_ref) / np.maximum(se_ref, 1e-30)))
        assert rel_se_err < 1e-5, (
            f"HAC SE mismatch at cond~1e{collin_pow}, lam={ridge_lam}: {rel_se_err}"
        )
        if ridge_lam >= 1e12:
            assert abs(res.params[0] - float(np.mean(y))) < 1e-8
            assert abs(res.std_errors[0] - se_ref[0]) / max(se_ref[0], 1e-30) < 1e-10
        assert float(np.min(np.linalg.eigvalsh(res.cov_hac))) >= -1e-11 * float(
            np.trace(res.cov_hac)
        )

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        late_start=st.integers(min_value=45, max_value=85),
    )
    def test_prop_p0_2_rolling_attribution_strict_prefix_invariance(
        self, seed: int, late_start: int
    ) -> None:
        """#1694 Bug-to-Property (P0-2): late-starting factor/regime never leaks backward."""
        rng = np.random.default_rng(seed)
        t_len = 100
        f = rng.normal(0.0, 0.01, size=(t_len, 3))
        f[:late_start, 2] = np.nan
        reg = rng.normal(0.0, 0.01, size=t_len)
        reg[:late_start] = np.nan
        y = 0.001 + 0.7 * f[:, 0] - 0.2 * f[:, 1] + rng.normal(0.0, 0.005, size=t_len)

        f_mut = f.copy()
        f_mut[late_start:, 2] = np.nan
        reg_mut = reg.copy()
        reg_mut[late_start:] = np.nan

        eng = CausalFactorModelAndAttributionV15()
        a1 = eng.attribute_strategy_returns(
            family_id="F1",
            strategy_gross_returns=y,
            factor_returns=f,
            factor_names=("MKT", "SMB", "HML"),
            regime_or_sector_effects={"late_reg": reg},
            rolling_window=25,
            min_rolling_obs=12,
        )
        a2 = eng.attribute_strategy_returns(
            family_id="F1",
            strategy_gross_returns=y,
            factor_returns=f_mut,
            factor_names=("MKT", "SMB", "HML"),
            regime_or_sector_effects={"late_reg": reg_mut},
            rolling_window=25,
            min_rolling_obs=12,
        )
        _assert_bit_exact_prefix(a1.rolling_alpha, a2.rolling_alpha, late_start, "rolling_alpha")
        _assert_bit_exact_prefix(a1.rolling_r_squared, a2.rolling_r_squared, late_start, "roll_r2")
        for fn in ("MKT", "SMB"):
            _assert_bit_exact_prefix(
                a1.loading_stability[fn].rolling_betas,
                a2.loading_stability[fn].rolling_betas,
                late_start,
                f"rolling_beta[{fn}]",
            )

    @FAST_SETTINGS
    @given(
        u64_val=st.integers(min_value=1 << 63, max_value=(1 << 64) - 1),
        post_seal_days=st.integers(min_value=0, max_value=365),
    )
    def test_prop_p0_3_fundamental_panels_reject_bad_dtypes_and_seal_breach(
        self, u64_val: int, post_seal_days: int
    ) -> None:
        """#1694 Bug-to-Property (P0-3): raw fundamental_panels timestamps fail closed pre-cast."""
        t_f, n_f = 12, 4
        ts = np.array(
            [_iso_ts_ns("2022-01-03") + i * NS_PER_DAY for i in range(t_f)], dtype=np.int64
        )
        c = np.full((t_f, n_f), 50.0, dtype=np.float64)
        bm = np.tile(np.linspace(0.2, 1.4, n_f), (t_f, 1))
        eng = CausalFactorModelAndAttributionV15(
            FactorConstructionConfig(min_assets_per_leg=2, momentum_lookback=6, momentum_skip=1)
        )
        common = dict(
            decision_ts_ns=ts,
            asset_uids=np.arange(1, n_f + 1, dtype=np.int64),
            market_ids=[MarketId.US_EQ] * n_f,
            instrument_types=[InstrumentType.SINGLE_STOCK_US] * n_f,
            close=c,
            market_cap=c * 1e6,
            volume=np.full((t_f, n_f), 1e5),
        )
        for bad_av in (
            np.full((t_f, n_f), np.uint64(u64_val), dtype=np.uint64),
            np.broadcast_to(ts[:, None].astype(np.float64) + 0.5, (t_f, n_f)).copy(),
            np.ones((t_f, n_f), dtype=bool),
        ):
            with pytest.raises(TypeError):
                eng.construct_factors(**common, fundamental_panels={"book_to_market": (bm, bad_av)})

        # Mode A seal violation in signed int64 fundamental_panels MUST raise SealViolationError
        av_post = np.full(
            (t_f, n_f), SEAL_CUTOFF_TS_NS + post_seal_days * NS_PER_DAY, dtype=np.int64
        )
        with pytest.raises(SealViolationError):
            eng.construct_factors(**common, fundamental_panels={"book_to_market": (bm, av_post)})

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        scale_exp=st.sampled_from([-300, -40, 0, 40, 300]),
        oos_jump_exp=st.sampled_from([0, 200]),
    )
    def test_prop_p0_4_p1_1_2_3_pruner_no_oos_leak_scale_invariance_and_seq_vif(
        self, seed: int, scale_exp: int, oos_jump_exp: int
    ) -> None:
        """#1694 Bug-to-Property (P0-4, P1-1, P1-2, P1-3, P2-4): IS-only corr/VIF + dyadic orth."""
        rng = np.random.default_rng(seed)
        inv = TechnicalIndicatorInventoryV15()
        s1 = rng.normal(0.0, 1.0, size=(120, 20))
        s2 = rng.normal(0.0, 1.0, size=(120, 20))
        s2_clone = s2 + rng.normal(0.0, 0.25, size=(120, 20))
        y = 0.025 * s1 + 0.020 * s2 + rng.normal(0.0, 0.02, size=(120, 20))

        # P0-4: OOS-only mutation leaves IS correlation, effective_rank, VIF, param_stab bit-exact!
        s2_mut = s2.copy()
        s2_mut[60:] = s1[60:] * 10.0
        p_s2 = s2 + rng.normal(0.0, 0.05, size=(120, 20))
        r_clean = inv.audit_indicator_value_add(
            {"s1": s1, "s2": s2}, y, oos_split_idx=60, perturbed_indicators={"s2": [p_s2]}
        )
        r_oos_mut = inv.audit_indicator_value_add(
            {"s1": s1, "s2": s2_mut}, y, oos_split_idx=60, perturbed_indicators={"s2": [p_s2]}
        )
        assert (
            float(np.max(np.abs(r_clean.correlation_matrix - r_oos_mut.correlation_matrix))) == 0.0
        )
        assert r_clean.effective_rank == r_oos_mut.effective_rank
        assert r_clean.entries[1].vif == r_oos_mut.entries[1].vif
        assert (
            r_clean.entries[1].param_perturbation_stability
            == r_oos_mut.entries[1].param_perturbation_stability
        )

        # P1-1 + P1-3: Unselected clone NEVER kills orthogonal s2; exact duplicate emits 0 warnings!
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_cl = inv.audit_indicator_value_add(
                {"s1": s1, "s2": s2, "s2_clone": s2_clone, "s2_exact": s2.copy()},
                y,
                oos_split_idx=60,
            )
            assert "s1" in r_cl.kept_indicators
            assert len(r_cl.kept_indicators) == 2
            assert bool({"s2", "s2_clone", "s2_exact"} & set(r_cl.kept_indicators))

        # P1-2: Power-of-2 scale invariance of IS->OOS orthogonalization (incl. ~1e-12 Amihud!)
        s_dep = 0.8 * s1 + 0.6 * rng.normal(0.0, 1.0, size=(120, 20))
        y_dep = 0.03 * s1 + rng.normal(0.0, 0.02, size=(120, 20))
        r_u = inv.audit_indicator_value_add(
            {"am1": s1, "am2": s_dep}, y_dep, oos_split_idx=60, min_oos_rank_ic=0.05
        )
        s1_sc = np.ldexp(s1, scale_exp)
        s_dep_sc = np.ldexp(s_dep, scale_exp)
        r_sc = inv.audit_indicator_value_add(
            {"am1": s1_sc, "am2": s_dep_sc}, y_dep, oos_split_idx=60, min_oos_rank_ic=0.05
        )
        assert r_u.kept_indicators == r_sc.kept_indicators
        assert (
            abs(r_u.entries[1].incremental_oos_rank_ic - r_sc.entries[1].incremental_oos_rank_ic)
            <= 1e-12
        )

        # Extreme IS->OOS jump emits ZERO ldexp overflow warnings under -W error!
        if oos_jump_exp > 0:
            s1_j = s1.copy()
            s1_j[60:] = np.ldexp(s1_j[60:], oos_jump_exp)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                inv.audit_indicator_value_add({"am1": s1_j, "am2": s_dep}, y_dep, oos_split_idx=60)

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        n_obs=st.sampled_from([19, 29, 39, 50, 99]),
        u_thr=st.sampled_from([0.05, 0.10, 0.20]),
    )
    def test_prop_p1_5_tail_dependence_exact_reflection_symmetry(
        self, seed: int, n_obs: int, u_thr: float
    ) -> None:
        """#1694 Bug-to-Property (P1-5 + P2-4): lambda_U(X,Y) == lambda_L(-X,-Y) bit-exact."""
        rng = np.random.default_rng(seed)
        # Include ties (quantized column) and comonotonic pair + constant column
        x1 = rng.exponential(scale=1.0, size=n_obs)
        x2 = np.round(0.5 * x1 + rng.normal(0.0, 0.5, size=n_obs), 1)
        panel = np.column_stack([x1, x1, x2, np.ones(n_obs)])

        td_pos = compute_tail_dependence_matrix(panel, threshold_u=u_thr, min_obs=10)
        td_neg = compute_tail_dependence_matrix(-panel, threshold_u=u_thr, min_obs=10)

        # Comonotonic pair (0, 1) MUST match exact closed-form symmetric tail dependence
        # (and equals exact 1.0 whenever (N+1)*u is an integer, e.g. N in {19, 39, 99} at u=0.05!)
        expected_comon = min(1.0, math.floor((n_obs + 1) * u_thr + 1e-12) / (n_obs * u_thr))
        assert td_pos.lower_tail_matrix[0, 1] == pytest.approx(expected_comon, abs=1e-15)
        assert td_pos.upper_tail_matrix[0, 1] == pytest.approx(expected_comon, abs=1e-15)
        assert td_pos.lower_tail_matrix[0, 1] == td_pos.upper_tail_matrix[0, 1]
        # Exact reflection symmetry across ALL entries (including ties and constant NaNs!)
        assert np.array_equal(
            np.isnan(td_pos.upper_tail_matrix), np.isnan(td_neg.lower_tail_matrix)
        )
        ok = np.isfinite(td_pos.upper_tail_matrix)
        assert (
            float(np.max(np.abs(td_pos.upper_tail_matrix[ok] - td_neg.lower_tail_matrix[ok])))
            == 0.0
        )
        # Constant column (col 3) diagonal MUST be honest NaN!
        assert math.isnan(td_pos.lower_tail_matrix[3, 3])
        assert math.isnan(td_pos.upper_tail_matrix[3, 3])

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        scale_exp=st.sampled_from([-500, -100, 0, 400, 830]),
    )
    def test_prop_p1_6_bridge_mixed_fp32_hidden_fp64_extreme_factors(
        self, seed: int, scale_exp: int
    ) -> None:
        """#1694 Bug-to-Property (P1-6): mixed FP32 hidden + FP64 factors up to 2^830 (~1e250)."""
        bridge = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(
                family_id="F4", hidden_dim=8, factor_dim=9, bottleneck_dim=6, init_seed=seed
            )
        )
        with torch.no_grad():
            bridge.w_out.weight.fill_(0.05)
        gen = torch.Generator().manual_seed(seed)
        h32 = torch.randn(2, 3, 8, generator=gen, dtype=torch.float32, requires_grad=True)
        f64 = torch.ldexp(
            torch.randn(2, 3, 9, generator=gen, dtype=torch.float64),
            torch.tensor(scale_exp, dtype=torch.int64),
        )
        f64[:, 0, :] = float("nan")
        f64.requires_grad_(True)
        pres = torch.ones(2, 3, 9, dtype=torch.int8)
        pres[:, 0, :] = ERA_ABSENT

        out = bridge(h32, f64, factor_presence_i8=pres)
        assert out.dtype == torch.float32
        assert bool(torch.isfinite(out).all())
        assert float((out[:, 0, :] - h32[:, 0, :]).abs().max().item()) == 0.0
        out.sum().backward()
        assert h32.grad is not None and bool(torch.isfinite(h32.grad).all())
        assert f64.grad is not None and bool(torch.isfinite(f64.grad).all())
        assert float(f64.grad[:, 0, :].abs().max().item()) == 0.0

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        n_recs=st.integers(min_value=3, max_value=10),
    )
    def test_prop_p1_9_pit_fundamental_latest_period_end_wins(self, seed: int, n_recs: int) -> None:
        """#1694 Bug-to-Property (P1-9): older fiscal period restatement never overwrites newer."""
        rng = np.random.default_rng(seed)
        t_len = 25
        ts = np.array(
            [_iso_ts_ns("2022-01-03") + i * NS_PER_DAY for i in range(t_len)], dtype=np.int64
        )
        recs: list[FundamentalPITRecord] = []
        for idx in range(n_recs):
            p_idx = int(rng.integers(0, 15))
            a_idx = int(rng.integers(p_idx, t_len))
            val = float(idx + 1) * 0.1
            recs.append(
                FundamentalPITRecord(
                    1,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    "book_to_market",
                    int(ts[p_idx]),
                    int(ts[a_idx]),
                    val,
                )
            )
        us = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        aligned = CausalFactorModelAndAttributionV15._align_pit_fundamental_records(
            asset_uids=np.array([1], dtype=np.int64),
            decision_ts_ns=ts,
            records=recs,
            fm8_partition_id=us,
            data_mode=DataMode.MODE_A_PRE2024,
        )["book_to_market"][0][:, 0]

        for t in range(t_len):
            vis = [r for r in recs if r.avail_ts_ns <= int(ts[t])]
            if not vis:
                assert math.isnan(aligned[t])
            else:
                best_key = max((r.period_end_ts_ns, r.avail_ts_ns) for r in vis)
                # All matching best_key records; verify aligned value equals one of them!
                valid_vals = {
                    r.value for r in vis if (r.period_end_ts_ns, r.avail_ts_ns) == best_key
                }
                assert aligned[t] in valid_vals

    @FAST_SETTINGS
    @given(
        offset_pow=st.integers(min_value=2, max_value=15),
        slope=st.sampled_from([0.5, 1.0, 2.0, 4.0]),
    )
    def test_prop_p2_2_bollinger_zscore_shift_invariance_no_cancellation(
        self, offset_pow: int, slope: float
    ) -> None:
        """#1694 Bug-to-Property (P2-2): Bollinger zscore resists cancellation up to 1e15 + t."""
        inv = TechnicalIndicatorInventoryV15()
        t = np.arange(35, dtype=np.float64) * slope
        z_base = inv.compute_indicator("bollinger_zscore", {"close": 100.0 + t}).values
        z_shift = inv.compute_indicator(
            "bollinger_zscore", {"close": (10.0**offset_pow) + t}
        ).values
        ok = np.isfinite(z_base)
        assert np.array_equal(np.isnan(z_base), np.isnan(z_shift))
        assert float(np.max(np.abs(z_base[ok] - z_shift[ok]))) <= 1e-12

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        x_scale_pow=st.sampled_from([-12, -6, 0, 6]),
        ridge_lam=st.sampled_from([1e-8, 3e-8, 5e-8, 1e-6, 1e-2, 3e16, 1e30, 1e180]),
    )
    def test_prop_2b_p1_1_ridge_tstat_row_relative_across_scales_and_lambdas(
        self, seed: int, x_scale_pow: int, ridge_lam: float
    ) -> None:
        """#1694 Bug-to-Property (2B-P1-1): Ridge t_stats == params/std_errors across scales/lam."""
        rng = np.random.default_rng(seed)
        n = 200
        x_raw = rng.normal(0.0, 1.0, size=(n, 1))
        y = 1.0 * x_raw[:, 0] + rng.normal(0.0, 0.2, size=n)
        x_scaled = x_raw * (10.0**x_scale_pow)

        res = multivariate_ols_ridge_hac_fp64(y, x_scaled, ridge_lambda=ridge_lam, hac_lags=0)
        assert np.all(np.isfinite(res.t_stats))
        assert np.all(np.isfinite(res.p_values))
        for j in range(2):
            if res.std_errors[j] > 0.0:
                true_t = float(res.params[j] / res.std_errors[j])
                true_p = float(2.0 * stats.t.sf(abs(true_t), df=n - 2))
                assert abs(res.t_stats[j] - true_t) <= 1e-10 * max(1.0, abs(true_t))
                assert abs(res.p_values[j] - true_p) <= 1e-12

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        shift_b=st.sampled_from([-50.0, 0.0, 3.5, 50.0, 1e6]),
        offset_pow=st.sampled_from([0, 6, 12]),
    )
    def test_prop_2b_p1_2_pruner_centered_orth_shift_and_overlap_const_invariance(
        self, seed: int, shift_b: float, offset_pow: int
    ) -> None:
        """#1694 Bug-to-Property (2B-P1-2): centered SVD drops overlap-const & handles 1e12+x."""
        inv = TechnicalIndicatorInventoryV15()
        rng = np.random.default_rng(seed)
        t_len, n_a = 120, 20

        # Mode A: overlap-constant selected ind_a must NEVER corrupt independent shifted ind_b!
        ind_a = rng.normal(0.0, 1.0, size=(t_len, n_a))
        ind_a[30:60] = 1.0
        ind_b0 = rng.normal(0.0, 1.0, size=(t_len, n_a))
        ind_b0[:30] = np.nan
        y_a = np.zeros((t_len, n_a))
        y_a[:30] = 0.03 * ind_a[:30] + rng.normal(0.0, 0.015, size=(30, n_a))
        y_a[30:60] = 0.01 * ind_b0[30:60] + rng.normal(0.0, 0.02, size=(30, n_a))
        y_a[60:] = 0.025 * ind_a[60:] + 0.02 * ind_b0[60:] + rng.normal(0.0, 0.015, size=(60, n_a))

        e0 = inv.audit_indicator_value_add(
            {"ind_a": ind_a, "ind_b": ind_b0}, y_a, oos_split_idx=60, min_oos_rank_ic=0.05
        ).entries[1]
        es = inv.audit_indicator_value_add(
            {"ind_a": ind_a, "ind_b": ind_b0 + shift_b}, y_a, oos_split_idx=60, min_oos_rank_ic=0.05
        ).entries[1]
        assert es.decision == IndicatorAuditDecision.KEEP
        assert abs(es.incremental_oos_rank_ic - es.oos_rank_ic) == 0.0
        assert abs(es.incremental_oos_rank_ic - e0.incremental_oos_rank_ic) <= 1e-9

        # Mode B: large additive offset 10^offset_pow + x MUST still orthogonalize redundant z!
        s_u = rng.normal(0.0, 1.0, size=(t_len, n_a))
        s_dep = 0.8 * s_u + 0.6 * rng.normal(0.0, 1.0, size=(t_len, n_a))
        y_b = 0.025 * s_u + rng.normal(0.0, 0.02, size=(t_len, n_a))
        r_raw = inv.audit_indicator_value_add(
            {"x": s_u, "z": s_dep},
            y_b,
            oos_split_idx=60,
            max_pairwise_corr=0.85,
            min_oos_rank_ic=0.05,
        )
        r_off = inv.audit_indicator_value_add(
            {"x": (10.0**offset_pow) + s_u, "z": s_dep},
            y_b,
            oos_split_idx=60,
            max_pairwise_corr=0.85,
            min_oos_rank_ic=0.05,
        )
        assert r_off.kept_indicators == r_raw.kept_indicators
        assert (
            abs(r_off.entries[1].incremental_oos_rank_ic - r_raw.entries[1].incremental_oos_rank_ic)
            <= 1e-3
        )

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        ridge_lam=st.sampled_from([0.0, 1e-8, 1e-4, 1.0, 1e30]),
        const_val=st.sampled_from([-5.0, 0.0, 1.0, 1e6]),
    )
    def test_prop_3b_p1_1_fwl_ridge_zero_and_constant_columns_exact_null(
        self, seed: int, ridge_lam: float, const_val: float
    ) -> None:
        """#1694 Bug-to-Property (3B-P1-1): all-zero & constant Ridge columns get exact 0/0/0/1."""
        rng = np.random.default_rng(seed)
        n = 150
        f1 = rng.normal(0.0, 0.01, size=n)
        f2 = rng.normal(0.0, 0.01, size=n)
        y = 1.0 + 0.8 * f1 - 0.3 * f2 + rng.normal(0.0, 0.005, size=n)

        # All-zero column MUST emit exact 0.0 param/SE/t, 1.0 p-value, and 0.0 cov row/col!
        r_z = multivariate_ols_ridge_hac_fp64(
            y, np.column_stack([np.zeros(n), f1, f2]), ridge_lambda=ridge_lam, hac_lags=0
        )
        assert r_z.params[1] == 0.0 and r_z.std_errors[1] == 0.0
        assert r_z.t_stats[1] == 0.0 and r_z.p_values[1] == 1.0
        assert float(np.max(np.abs(r_z.cov_hac[1, :]))) == 0.0
        assert float(np.max(np.abs(r_z.cov_hac[:, 1]))) == 0.0

        # Under Ridge (lam > 0), ANY constant column MUST also emit exact 0.0 param/SE/t & p=1.0!
        if ridge_lam > 0.0:
            r_c = multivariate_ols_ridge_hac_fp64(
                y,
                np.column_stack([f1, np.full(n, const_val, dtype=np.float64)]),
                ridge_lambda=ridge_lam,
                hac_lags=0,
            )
            assert r_c.params[2] == 0.0 and r_c.std_errors[2] == 0.0
            assert r_c.t_stats[2] == 0.0 and r_c.p_values[2] == 1.0
            assert float(np.max(np.abs(r_c.cov_hac[2, :]))) == 0.0
            assert float(np.max(np.abs(r_c.cov_hac[:, 2]))) == 0.0

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=5000),
        is_pow=st.sampled_from([-200, 0, 8, 20, 200]),
        oos_pow=st.sampled_from([-200, -8, 0, 200]),
    )
    def test_prop_3b_p1_2_pruner_upward_and_downward_is_oos_scale_jumps(
        self, seed: int, is_pow: int, oos_pow: int
    ) -> None:
        """#1694 Bug-to-Property (3B-P1-2): upward & downward IS->OOS jumps preserve inc_ric."""
        inv = TechnicalIndicatorInventoryV15()
        rng = np.random.default_rng(seed)
        t_len, n_a = 120, 20
        x_base = rng.normal(0.0, 1.0, size=(t_len, n_a))
        z_ind = rng.normal(0.0, 1.0, size=(t_len, n_a))
        z_val = 0.5 * x_base + 0.866 * z_ind
        y_val = 0.04 * x_base + 0.025 * z_ind + rng.normal(0.0, 0.015, size=(t_len, n_a))

        e_base = inv.audit_indicator_value_add(
            {"x": x_base, "z": z_val}, y_val, oos_split_idx=60, min_oos_rank_ic=0.05
        ).entries[1]

        xj = x_base.copy()
        zj = z_val.copy()
        is_s = 10.0**is_pow
        oos_s = 10.0**oos_pow
        xj[:60] *= is_s
        xj[60:] *= oos_s
        zj[:60] *= is_s
        zj[60:] *= oos_s
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            e_jmp = inv.audit_indicator_value_add(
                {"x": xj, "z": zj}, y_val, oos_split_idx=60, min_oos_rank_ic=0.05
            ).entries[1]
        assert e_jmp.decision == e_base.decision
        assert abs(e_jmp.incremental_oos_rank_ic - e_base.incremental_oos_rank_ic) <= 1e-10

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=999),
        big_exp=st.sampled_from([0, 10, 20, 40]),
        small_exp=st.sampled_from([-40, -24, -12]),
        lam_exp=st.sampled_from([-6, -4, -2]),
    )
    def test_prop_4b_p1_1a_mixed_scale_collinear_ridge_matches_decimal_oracle(
        self, seed: int, big_exp: int, small_exp: int, lam_exp: int
    ) -> None:
        """#1694 Bug-to-Property (4B-P1-1A): mixed-scale collinear Ridge matches exact Decimal."""
        rng = np.random.default_rng(seed)
        n = 60
        x1 = rng.standard_normal(n)
        x3 = rng.standard_normal(n)
        eps = rng.standard_normal(n)
        s_big = math.ldexp(1.0, big_exp)
        s_small = math.ldexp(1.0, small_exp)
        lam = 10.0**lam_exp
        x_mat = np.column_stack([s_big * x1, s_big * x1, s_small * x3])
        y_vec = 2.0 * x1 + 0.5 * x3 + 0.2 * eps
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = multivariate_ols_ridge_hac_fp64(y_vec, x_mat, ridge_lambda=lam, hac_lags=2)
        assert np.all(np.isfinite(res.params)) and np.all(np.isfinite(res.std_errors))
        assert np.all(np.isfinite(res.t_stats)) and np.all(np.isfinite(res.p_values))
        ref_th, ref_se_raw = _exact_ridge_decimal_oracle(x_mat, y_vec, lam, lags=2, prec=110)
        ref_se = ref_se_raw * math.sqrt(float(n) / float(n - 4))
        rel_th = np.abs(res.params - ref_th) / np.maximum(np.abs(ref_th), 1e-300)
        rel_se = np.abs(res.std_errors - ref_se) / np.maximum(np.abs(ref_se), 1e-300)
        assert float(np.max(rel_th)) < 1e-8
        assert float(np.max(rel_se)) < 1e-8

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=999),
        const_val=st.sampled_from([-100.0, 0.0, 1.0, 42.5]),
        shift_exp=st.sampled_from([6, 10, 12]),
    )
    def test_prop_4b_p1_1b_default_ols_fwl_const_col_and_shift_invariance(
        self, seed: int, const_val: float, shift_exp: int
    ) -> None:
        """#1694 Bug-to-Property (4B-P1-1B): lam=0.0 FWL drops const cols & handles large shifts."""
        rng = np.random.default_rng(seed)
        n = 100
        f1 = rng.standard_normal(n)
        y_vec = 0.002 + 1.3 * f1 + 0.01 * rng.standard_normal(n)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_plain = multivariate_ols_ridge_hac_fp64(
                y_vec, f1[:, None], ridge_lambda=0.0, hac_lags=2
            )
            r_const = multivariate_ols_ridge_hac_fp64(
                y_vec,
                np.column_stack([f1, np.full(n, const_val, dtype=np.float64)]),
                ridge_lambda=0.0,
                hac_lags=2,
            )
            shift = 10.0**shift_exp
            r_shift = multivariate_ols_ridge_hac_fp64(
                y_vec, (shift + 0.01 * f1)[:, None], ridge_lambda=0.0, hac_lags=2
            )
        assert abs(r_const.params[0] - r_plain.params[0]) <= 1e-13
        assert abs(r_const.params[1] - r_plain.params[1]) <= 1e-13
        assert abs(r_const.std_errors[0] - r_plain.std_errors[0]) <= 1e-13
        assert abs(r_const.t_stats[0] - r_plain.t_stats[0]) <= 1e-11
        assert r_const.params[2] == 0.0 and r_const.std_errors[2] == 0.0
        assert r_const.t_stats[2] == 0.0 and r_const.p_values[2] == 1.0
        # Shifted slope on 0.01*f1 equals 100 * slope(f1) to < 1e-3 relative accuracy even at 1e12!
        expected_slope = 100.0 * r_plain.params[1]
        assert abs(r_shift.params[1] - expected_slope) / max(abs(expected_slope), 1e-12) < 1e-3

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=999),
        coeff=st.sampled_from([-7.0, -3.0, -0.3, 0.3, 2.0, 3.0, math.pi]),
        offset=st.sampled_from([-1e4, 0.0, 10.0, 1e4]),
    )
    def test_prop_4b_p1_2_collinear_linear_comb_pruned_under_infinite_vif(
        self, seed: int, coeff: float, offset: float
    ) -> None:
        """#1694 Bug-to-Property (4B-P1-2): exact z=c*x+d prunes with NaN inc_ric at max_vif=inf."""
        inv = TechnicalIndicatorInventoryV15()
        rng = np.random.default_rng(seed)
        t_len, n_a = 120, 20
        x_base = rng.standard_normal((t_len, n_a))
        y_fwd = 0.04 * x_base + rng.normal(0.0, 0.015, size=(t_len, n_a))
        z_col = coeff * x_base + offset
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep = inv.audit_indicator_value_add(
                {"x": x_base, "z_col": z_col},
                y_fwd,
                oos_split_idx=60,
                max_pairwise_corr=1.01,
                max_vif=math.inf,
                min_oos_rank_ic=0.05,
            )
        by_name = {e.name: e for e in rep.entries}
        assert len(rep.kept_indicators) == 1
        second = rep.entries[1]
        assert second.decision == IndicatorAuditDecision.PRUNE_REDUNDANT
        assert not math.isfinite(second.incremental_oos_rank_ic)
        assert by_name["x"].decision != by_name["z_col"].decision

    @FAST_SETTINGS
    @given(
        seed=st.integers(min_value=1, max_value=999),
        scale=st.sampled_from([0.25, 1.0, 2.5, 10.0]),
        int_dtype_name=st.sampled_from(["int8", "int16", "int32", "int64"]),
    )
    def test_prop_carbon_xseam_p0_3_tristate_presence_tags_and_quarantine(
        self, seed: int, scale: float, int_dtype_name: str
    ) -> None:
        """#1694 Bug-to-Property (CARBON-XSEAM-P0-3): STALE_PIT==0 active & distinct from FRESH."""
        int_dt = getattr(torch, int_dtype_name)
        bridge = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(
                family_id="F1", hidden_dim=8, factor_dim=4, bottleneck_dim=8, init_seed=seed
            )
        )
        with torch.no_grad():
            bridge.w_out.weight.fill_(0.25)
        gen = torch.Generator().manual_seed(seed)
        h0 = torch.randn(2, 3, 8, generator=gen, dtype=torch.float32)
        ff_base = torch.randn(2, 3, 4, generator=gen, dtype=torch.float32) * scale + 1.5 * scale
        pm_abs = torch.full((2, 3, 4), int(EraTag.ERA_ABSENT), dtype=int_dt)
        pm_stale = torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=int_dt)
        pm_fresh = torch.full((2, 3, 4), int(EraTag.FRESH), dtype=int_dt)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ff_nan = ff_base.clone()
            ff_nan[:, :, 0] = float("nan")
            ff_nan[:, :, 1] = float("inf")
            ff_nan[:, :, 2] = float("-inf")
            ff_nan.requires_grad_(True)
            out_abs = bridge(h0, ff_nan, factor_presence_i8=pm_abs)
            assert float((out_abs - h0).detach().abs().max().item()) == 0.0
            out_abs.sum().backward()
            assert ff_nan.grad is not None
            assert float(ff_nan.grad.abs().max().item()) == 0.0

            ff_s = ff_base.clone().requires_grad_(True)
            ff_f = ff_base.clone().requires_grad_(True)
            out_stale = bridge(h0, ff_s, factor_presence_i8=pm_stale)
            out_fresh = bridge(h0, ff_f, factor_presence_i8=pm_fresh)
            assert float((out_stale - h0).detach().abs().max().item()) > 1e-6
            assert float((out_fresh - h0).detach().abs().max().item()) > 1e-6
            assert float((out_stale - out_fresh).detach().abs().max().item()) > 1e-6
            out_stale.square().sum().backward()
            assert ff_s.grad is not None and bool(torch.isfinite(ff_s.grad).all().item())
            assert float(ff_s.grad.abs().max().item()) > 0.0


def _exact_ridge_decimal_oracle(
    x_mat: np.ndarray, y_vec: np.ndarray, lam: float, *, lags: int = 3, prec: int = 110
) -> tuple[np.ndarray, np.ndarray]:
    """High-precision Decimal closed-form Ridge oracle (unpenalized intercept) + raw NW SE."""
    with localcontext() as ctx:
        ctx.prec = prec
        n_obs, k = x_mat.shape
        p = k + 1
        x_d = [
            [Decimal(1)] + [Decimal.from_float(float(x_mat[i, j])) for j in range(k)]
            for i in range(n_obs)
        ]
        y_d = [Decimal.from_float(float(y_vec[i])) for i in range(n_obs)]
        a_mat = [[Decimal(0)] * p for _ in range(p)]
        b_vec = [Decimal(0)] * p
        for i in range(n_obs):
            row = x_d[i]
            yi = y_d[i]
            for r in range(p):
                b_vec[r] += row[r] * yi
                for c in range(r, p):
                    a_mat[r][c] += row[r] * row[c]
        for r in range(p):
            for c in range(r):
                a_mat[r][c] = a_mat[c][r]
        lam_d = Decimal.from_float(float(lam))
        for j in range(1, p):
            a_mat[j][j] += lam_d
        aug = [
            a_mat[r][:] + [Decimal(1) if r == c else Decimal(0) for c in range(p)] for r in range(p)
        ]
        for col in range(p):
            piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            inv_pv = Decimal(1) / aug[col][col]
            for c in range(2 * p):
                aug[col][c] *= inv_pv
            for r in range(p):
                if r == col:
                    continue
                fac = aug[r][col]
                if fac != 0:
                    for c in range(2 * p):
                        aug[r][c] -= fac * aug[col][c]
        a_inv = [aug[r][p:] for r in range(p)]
        theta = [sum(a_inv[r][c] * b_vec[c] for c in range(p)) for r in range(p)]
        res = [y_d[i] - sum(x_d[i][j] * theta[j] for j in range(p)) for i in range(n_obs)]
        scores = [[Decimal(0)] * n_obs for _ in range(p)]
        for i in range(n_obs):
            ri = res[i]
            xi = x_d[i]
            for j in range(p):
                scores[j][i] = sum(a_inv[j][c] * xi[c] for c in range(p)) * ri
        se_raw: list[float] = []
        for j in range(p):
            sj = scores[j]
            var_j = sum(sj[i] * sj[i] for i in range(n_obs))
            for ell in range(1, lags + 1):
                w = Decimal(1) - Decimal(ell) / Decimal(lags + 1)
                cov_l = sum(sj[i] * sj[i - ell] for i in range(ell, n_obs))
                var_j += Decimal(2) * w * cov_l
            se_raw.append(float(max(var_j, Decimal(0)).sqrt()))
        return (
            np.array([float(v) for v in theta], dtype=np.float64),
            np.array(se_raw, dtype=np.float64),
        )


# ===========================================================================
# PILLAR 3B: Explicit Pass 2 Closure Regressions (ALL P1/P2 Edge Cases)
# ===========================================================================


class TestPass2AuditClosureRegressions:
    """Explicit deterministic regressions for every Pass 1 P1/P2 finding under -W error."""

    def test_p1_4_p1_11_p2_4_analytics_2d_descriptive_1e308_impact_immutability_and_lags(
        self,
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rng = np.random.default_rng(7)
            c = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(60, 4)), axis=0))
            p = {
                "open": c,
                "high": c * 1.02,
                "low": c * 0.98,
                "close": c,
                "volume": np.full((60, 4), 1e5),
            }
            eng_desc = MarketDataAndTailAnalyticsV15(causal_only=False)
            rep = eng_desc.compute_descriptive_diagnostics(p)
            assert math.isfinite(rep.cross_sectional_dispersion_mean)
            assert math.isfinite(rep.cross_sectional_iqr_mean)

            # 1e308 2D panel descriptive diagnostics -> zero OverflowError/warnings
            dh = {k: np.full((30, 3), 100.0) for k in ("open", "high", "low", "close", "volume")}
            dh["high"][:] = 102.0
            dh["low"][:] = 98.0
            rh = np.full((30, 3), 1.0e308)
            rh[0, :] = np.nan
            rh[1:, 0] = 0.8e308
            reph = eng_desc.compute_descriptive_diagnostics(dh, returns=rh)
            assert math.isfinite(reph.return_moments.mean)
            assert math.isfinite(reph.cross_sectional_dispersion_mean)

            # P1-11: market_impact_proxy at ref_trade_notional=1e308 with Q_ref/ADV ~ 1.0 -> finite!
            c_mi = np.full(40, 1e154)
            c_mi[0] = 2.0e154
            c_mi[1:] *= np.exp(rng.normal(0.0, 0.01, size=39))
            d_mi = {
                "open": c_mi,
                "high": c_mi * 1.02,
                "low": c_mi * 0.98,
                "close": c_mi,
                "volume": np.full(40, 1e154),
            }
            eng_live = MarketDataAndTailAnalyticsV15(causal_only=True)
            mi = eng_live.compute_causal_features(
                d_mi, window=25, tail_window=30, min_obs=5, ref_trade_notional=1e308
            ).features["market_impact_proxy"]
            assert int(np.sum(np.isinf(mi))) == 0 and int(np.sum(np.isfinite(mi))) > 20

            # P2-4: causal_only & data_mode are immutable read-only properties
            with pytest.raises(AttributeError):
                eng_live.causal_only = False  # type: ignore[misc]
            with pytest.raises(AttributeError):
                eng_live.data_mode = DataMode.MODE_B_LIVE_T0  # type: ignore[misc]

            # P2-4: duplicate acf_lags rejected fail-closed in BOTH causal & descriptive paths
            with pytest.raises(ValueError, match="Duplicate lag"):
                eng_desc.compute_descriptive_diagnostics(p, acf_lags=(1, 1, 1))
            with pytest.raises(ValueError, match="Duplicate lag"):
                eng_live.compute_causal_features(p, acf_lags=(2, 2))

    def test_p1_7_p1_8_qmj_extreme_scale_and_wml_liq_inactive_bar_isolation(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rng = np.random.default_rng(42)
            t_f, n_f = 30, 6
            ts = np.array(
                [_iso_ts_ns("2022-01-03") + i * NS_PER_DAY for i in range(t_f)], dtype=np.int64
            )
            c = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_f, n_f)), axis=0))
            eng = CausalFactorModelAndAttributionV15(
                FactorConstructionConfig(
                    min_assets_per_leg=2,
                    momentum_lookback=10,
                    momentum_skip=2,
                    vol_window=5,
                    liq_window=4,
                )
            )
            us = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)

            # P1-7: QMJ at +-1.2e308 produces zero overflow warning and matches unit-scale QMJ
            prof_u = np.tile(np.array([-1.2, 1.2, 1.2, 1.2, 1.2, 1.2]), (t_f, 1))
            prof_big = prof_u * 1e308
            av = np.broadcast_to(ts[:, None], (t_f, n_f)).copy()
            r_u = eng.construct_factors(
                decision_ts_ns=ts,
                asset_uids=np.arange(1, n_f + 1),
                market_ids=[MarketId.US_EQ] * n_f,
                instrument_types=[InstrumentType.SINGLE_STOCK_US] * n_f,
                close=c,
                market_cap=c * 1e6,
                volume=np.full((t_f, n_f), 1e5),
                fundamental_panels={"profitability": (prof_u, av)},
            )[us]
            r_big = eng.construct_factors(
                decision_ts_ns=ts,
                asset_uids=np.arange(1, n_f + 1),
                market_ids=[MarketId.US_EQ] * n_f,
                instrument_types=[InstrumentType.SINGLE_STOCK_US] * n_f,
                close=c,
                market_cap=c * 1e6,
                volume=np.full((t_f, n_f), 1e5),
                fundamental_panels={"profitability": (prof_big, av)},
            )[us]
            qmj_i = CANONICAL_9_FACTORS.index("QMJ")
            ok_q = np.isfinite(r_u.factor_returns[:, qmj_i])
            assert np.array_equal(
                np.isnan(r_u.factor_returns[:, qmj_i]), np.isnan(r_big.factor_returns[:, qmj_i])
            )
            assert (
                float(
                    np.max(
                        np.abs(r_u.factor_returns[ok_q, qmj_i] - r_big.factor_returns[ok_q, qmj_i])
                    )
                )
                <= 1e-13
            )

            # P1-8: Mutating close/volume on inactive bars -> 0.000e+00 drift on ALL 9 factors!
            act = np.ones((t_f, n_f), dtype=bool)
            act[5:12, 0] = False
            c1, c2 = c.copy(), c.copy()
            c1[5:12, 0] = 99999.0
            c2[5:12, 0] = np.nan
            v1, v2 = np.full((t_f, n_f), 1e5), np.full((t_f, n_f), 1e5)
            v1[5:12, 0] = 1e12
            v2[5:12, 0] = np.nan
            p1 = eng.construct_factors(
                decision_ts_ns=ts,
                asset_uids=np.arange(1, n_f + 1),
                market_ids=[MarketId.US_EQ] * n_f,
                instrument_types=[InstrumentType.SINGLE_STOCK_US] * n_f,
                close=c1,
                market_cap=c * 1e6,
                volume=v1,
                active_mask=act,
            )[us]
            p2 = eng.construct_factors(
                decision_ts_ns=ts,
                asset_uids=np.arange(1, n_f + 1),
                market_ids=[MarketId.US_EQ] * n_f,
                instrument_types=[InstrumentType.SINGLE_STOCK_US] * n_f,
                close=c2,
                market_cap=c * 1e6,
                volume=v2,
                active_mask=act,
            )[us]
            for ki, fn in enumerate(CANONICAL_9_FACTORS):
                a_, b_ = p1.factor_returns[:, ki], p2.factor_returns[:, ki]
                assert np.array_equal(np.isnan(a_), np.isnan(b_)), fn
                ok_f = np.isfinite(a_)
                if np.any(ok_f):
                    assert float(np.max(np.abs(a_[ok_f] - b_[ok_f]))) == 0.0, fn

    def test_p1_10_p2_3_index_genealogy_duplicate_exit_and_observed_metadata_hardening(
        self,
    ) -> None:
        rec = IndexGenealogyReconstructor(
            index_id="HARDENED_IDX",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
        )
        # P1-10: Duplicate/spurious second EXIT never resurrects an already-exited constituent!
        evs_dup = [
            ConstituentMembershipEvent(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "ADMIT",
                _iso_ts_ns("2022-01-03"),
                _iso_ts_ns("2022-01-03"),
            ),
            ConstituentMembershipEvent(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "EXIT",
                _iso_ts_ns("2022-01-04"),
                _iso_ts_ns("2022-01-04"),
            ),
            ConstituentMembershipEvent(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                "EXIT",
                _iso_ts_ns("2022-01-07"),
                _iso_ts_ns("2022-01-07"),
            ),
        ]
        assert 1 in rec.admissible_members_at(_iso_ts_ns("2022-01-04"), evs_dup)
        assert rec.admissible_members_at(_iso_ts_ns("2022-01-05"), evs_dup) == {}
        assert rec.admissible_members_at(_iso_ts_ns("2022-01-07"), evs_dup) == {}

        # P2-3: Strict ISO date parsing rejects garbage suffixes
        for bad_iso in ("2022-01-03GARBAGE", "2022-01-03T00:00:00", "20220103"):
            with pytest.raises(ValueError, match="strict ISO"):
                ObservedIndexPoint(
                    bad_iso,
                    _iso_ts_ns("2022-01-03"),
                    _iso_ts_ns("2022-01-03"),
                    100.0,
                    100.0,
                    "USD",
                    "XNYS",
                )
            with pytest.raises(ValueError, match="strict ISO"):
                ConstituentSessionBar(
                    1,
                    MarketId.US_EQ,
                    InstrumentType.SINGLE_STOCK_US,
                    bad_iso,
                    _iso_ts_ns("2022-01-03"),
                    _iso_ts_ns("2022-01-03"),
                    prev_close=100.0,
                    close=101.0,
                )

        # P2-3: calendar_id mismatch & duplicate ObservedIndexPoint timestamps rejected
        d1 = ("2022-01-03", _iso_ts_ns("2022-01-03"))
        with pytest.raises(ValueError, match="calendar_id"):
            rec.reconstruct(
                [d1],
                [],
                [],
                observed_points=[
                    ObservedIndexPoint(d1[0], d1[1], d1[1], 100.0, 100.0, "USD", "XSHG")
                ],
            )
        with pytest.raises(ValueError, match="Duplicate ObservedIndexPoint"):
            rec.reconstruct(
                [d1],
                [],
                [],
                observed_points=[
                    ObservedIndexPoint(d1[0], d1[1], d1[1], 100.0, 100.0, "USD", "XNYS"),
                    ObservedIndexPoint(d1[0], d1[1], d1[1], 101.0, 101.0, "USD", "XNYS"),
                ],
            )

        # P2-3: OBSERVED point with bars has consistent explain_date() constituents & weight_sum
        ev1 = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            )
        ]
        bar1 = [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=105.0,
            )
        ]
        s_obs = rec.reconstruct(
            [d1],
            ev1,
            bar1,
            observed_points=[ObservedIndexPoint(d1[0], d1[1], d1[1], 105.0, 105.0, "USD", "XNYS")],
            prefer_observed_when_present=True,
        )
        ex = s_obs.explain_date(d1[0])
        assert ex["constituent_uids"] == [1]
        assert ex["weight_sum"] == pytest.approx(1.0, abs=1e-14)
        assert s_obs.points[0].n_admissible_constituents == 1

        # P2-3: Intraday same-date disambiguation in explain_date()
        t_a, t_b = d1[1] + 1000, d1[1] + 2000
        s_intra = rec.reconstruct([("2022-01-03", t_a), ("2022-01-03", t_b)], [], [])
        with pytest.raises(ValueError, match="Ambiguous explain_date"):
            s_intra.explain_date("2022-01-03")
        assert s_intra.explain_date("2022-01-03", decision_ts_ns=t_b)["decision_ts_ns"] == t_b

    def test_p1_12_p2_1_p2_4_fm8_validation_wilder_downward_recovery_and_deg_eff_rank(
        self,
    ) -> None:
        inv = TechnicalIndicatorInventoryV15()
        c_p = np.full((60, 6), 100.0) + np.arange(60)[:, None]
        # P1-12: All 4 panel indicators + causal analytics reject bad shape/dtype/illegal FM-8
        for nm in (
            "market_ad_ratio",
            "market_pct_above_ma",
            "cross_sectional_rank_mom",
            "loo_relative_strength",
        ):
            with pytest.raises(ValueError):
                inv.compute_indicator(
                    nm, {"close": c_p, "fm8_partition_ids": np.array([17, 17], dtype=np.int64)}
                )
            with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                inv.compute_indicator(
                    nm, {"close": c_p, "fm8_partition_ids": np.full(6, 999, dtype=np.int64)}
                )
            with pytest.raises(TypeError):
                inv.compute_indicator(
                    nm, {"close": c_p, "fm8_partition_ids": np.full(6, 17.0, dtype=np.float64)}
                )
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            MarketDataAndTailAnalyticsV15(causal_only=True).compute_causal_features(
                {
                    "high": c_p * 1.01,
                    "low": c_p * 0.99,
                    "close": c_p,
                    "volume": np.full((60, 6), 1e4),
                },
                fm8_partition_ids=np.full(6, 999, dtype=np.int64),
            )

        # P2-1: Wilder ADX, RSI, ATR_PCT smoothly re-anchor downward across 1e200 -> 1e-150!
        c_dr = np.empty(1300, dtype=np.float64)
        c_dr[:5] = 1e200
        c_dr[5:] = 1e-150 * (1.001 ** np.arange(1295))
        d_dr = {
            "open": c_dr,
            "high": c_dr * 1.02,
            "low": c_dr * 0.98,
            "close": c_dr,
            "volume": np.full(1300, 1e5),
        }
        atr_v = inv.compute_indicator(
            "atr_pct", d_dr, param_overrides={"window": 2, "min_obs": 2}
        ).values
        rsi_v = inv.compute_indicator(
            "wilder_rsi", d_dr, param_overrides={"window": 2, "min_obs": 2}
        ).values
        adx_v = inv.compute_indicator(
            "wilder_adx", d_dr, param_overrides={"window": 2, "min_obs": 4}
        ).values
        assert math.isfinite(float(atr_v[-1])) and abs(float(atr_v[-1]) - 0.04) < 0.005
        assert math.isfinite(float(rsi_v[-1])) and float(rsi_v[-1]) > 99.99
        assert math.isfinite(float(adx_v[-1])) and float(adx_v[-1]) > 99.99

        # P2-4: Constant & all-NaN candidates do NOT inflate effective_rank
        rng = np.random.default_rng(7)
        rep_deg = inv.audit_indicator_value_add(
            {"const": np.ones(60), "allnan": np.full(60, np.nan), "sig": rng.normal(size=60)},
            rng.normal(size=60),
            oos_split_idx=30,
        )
        assert rep_deg.effective_rank == pytest.approx(1.0, abs=1e-12)

    def test_pass3_2b_p1_1_p1_2_p2_1_exact_repros_and_hac_lag_validation(self) -> None:
        """Exact closure regressions for 2B-P1-1, 2B-P1-2 (Modes A & B), and 2B-P2-1."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # --- 2B-P1-1: Amihud 1e-12 scale Ridge + huge lam=1e30/1e308 + noiseless edges ---
            rng = np.random.default_rng(7)
            n = 400
            x = rng.normal(0.0, 1.0, size=(n, 1))
            y = 1.0 * x[:, 0] + rng.normal(0.0, 0.2, size=n)
            x_am = x * 1e-12
            for lam in (1e-8, 3e-8, 5e-8, 1e-6):
                r = multivariate_ols_ridge_hac_fp64(y, x_am, ridge_lambda=lam, hac_lags=0)
                true_t = float(r.params[1] / r.std_errors[1])
                true_p = float(2.0 * stats.t.sf(abs(true_t), df=n - 2))
                assert math.isfinite(r.t_stats[1])
                assert abs(r.t_stats[1] - true_t) <= 1e-12
                assert abs(r.p_values[1] - true_p) <= 1e-15

            for lam in (3e16, 1e30, 1e308):
                r_big = multivariate_ols_ridge_hac_fp64(y, x, ridge_lambda=lam, hac_lags=2)
                true_t = float(r_big.params[1] / r_big.std_errors[1])
                assert math.isfinite(r_big.t_stats[1])
                assert abs(r_big.t_stats[1] - true_t) <= 1e-10

            # Through attribute_strategy_returns with realistic Amihud regime effect
            attr_am = CausalFactorModelAndAttributionV15().attribute_strategy_returns(
                family_id="F1",
                strategy_gross_returns=y,
                factor_returns={"MKT": rng.normal(0.0, 0.01, size=n)},
                regime_or_sector_effects={"amihud_illiq": x_am[:, 0]},
                ridge_lambda=1e-6,
                hac_lags=0,
            )
            assert attr_am.regime_hac_tstats["amihud_illiq"] > 5.0
            assert attr_am.regime_hac_pvalues["amihud_illiq"] < 1e-6

            # Noiseless constant y=5.0 and exact fit y=2*x preserve exact 0/1 and +inf/0 limits
            r_const = multivariate_ols_ridge_hac_fp64(
                np.full(n, 5.0), x, ridge_lambda=0.0, hac_lags=0
            )
            assert math.isinf(r_const.t_stats[0]) and r_const.p_values[0] == 0.0
            assert r_const.t_stats[1] == 0.0 and r_const.p_values[1] == 1.0
            r_exact = multivariate_ols_ridge_hac_fp64(
                2.0 * x[:, 0], x, ridge_lambda=0.0, hac_lags=0
            )
            assert math.isinf(r_exact.t_stats[1]) and r_exact.t_stats[1] > 0.0
            assert r_exact.p_values[1] == 0.0

            # --- 2B-P1-2: Mode A (overlap-const) + Mode B (1e13 + x) + extreme jumps ---
            inv = TechnicalIndicatorInventoryV15()
            rng2 = np.random.default_rng(99)
            t_len, n_a = 160, 30
            ind_a = rng2.normal(0.0, 1.0, size=(t_len, n_a))
            ind_a[40:80] = 1.0
            ind_b0 = rng2.normal(0.0, 1.0, size=(t_len, n_a))
            ind_b0[:40] = np.nan
            y_m = np.zeros((t_len, n_a))
            y_m[:40] = 0.03 * ind_a[:40] + rng2.normal(0.0, 0.015, size=(40, n_a))
            y_m[40:80] = 0.01 * ind_b0[40:80] + rng2.normal(0.0, 0.02, size=(40, n_a))
            y_m[80:] = (
                0.025 * ind_a[80:] + 0.02 * ind_b0[80:] + rng2.normal(0.0, 0.015, size=(80, n_a))
            )
            mode_a_rics: list[float] = []
            for shift in (0.0, 3.5, 50.0):
                ent = inv.audit_indicator_value_add(
                    {"ind_a": ind_a, "ind_b": ind_b0 + shift},
                    y_m,
                    oos_split_idx=80,
                    min_oos_rank_ic=0.05,
                ).entries[1]
                assert ent.decision == IndicatorAuditDecision.KEEP
                assert ent.incremental_oos_rank_ic == ent.oos_rank_ic
                mode_a_rics.append(ent.incremental_oos_rank_ic)
            assert max(mode_a_rics) - min(mode_a_rics) == 0.0

            s_u = rng2.normal(0.0, 1.0, size=(t_len, n_a))
            s_dep = 0.8 * s_u + 0.6 * rng2.normal(0.0, 1.0, size=(t_len, n_a))
            y_b = 0.025 * s_u + rng2.normal(0.0, 0.02, size=(t_len, n_a))
            r_raw = inv.audit_indicator_value_add(
                {"x": s_u, "z": s_dep},
                y_b,
                oos_split_idx=80,
                max_pairwise_corr=0.85,
                min_oos_rank_ic=0.05,
            )
            r_off = inv.audit_indicator_value_add(
                {"x": 1e13 + s_u, "z": s_dep},
                y_b,
                oos_split_idx=80,
                max_pairwise_corr=0.85,
                min_oos_rank_ic=0.05,
            )
            assert r_raw.kept_indicators == ("x",) and r_off.kept_indicators == ("x",)
            assert r_off.entries[1].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
            assert (
                abs(
                    r_off.entries[1].incremental_oos_rank_ic
                    - r_raw.entries[1].incremental_oos_rank_ic
                )
                < 1e-3
            )

            # Extreme +-1.2e308 and 1e-250 -> 1e250 jumps run cleanly under -W error
            s_ext = np.where(s_u >= 0.0, 1.2e308, -1.2e308)
            s_ext_dep = np.where(s_dep >= 0.0, 1.1e308, -1.1e308)
            inv.audit_indicator_value_add({"e1": s_ext, "e2": s_ext_dep}, y_b, oos_split_idx=80)
            s_jmp = s_u.copy()
            s_jmp[:80] *= 1e-250
            s_jmp[80:] *= 1e250
            inv.audit_indicator_value_add({"j1": s_jmp, "j2": s_dep}, y_b, oos_split_idx=80)

            # --- 2B-P2-1: hac_lags & maxlags fail-closed validation ---
            for bad_lag, exc_t in (
                (-5, ValueError),
                (-1, ValueError),
                (True, TypeError),
                (False, TypeError),
                (2.7, TypeError),
            ):
                with pytest.raises(exc_t):
                    multivariate_ols_ridge_hac_fp64(y, x, hac_lags=bad_lag)  # type: ignore[arg-type]
                with pytest.raises(exc_t):
                    b8_mod._newey_west_mean_hac_fp64(y, maxlags=bad_lag)  # type: ignore[arg-type]
                with pytest.raises(exc_t):
                    CausalFactorModelAndAttributionV15().attribute_strategy_returns(
                        family_id="F1",
                        strategy_gross_returns=y,
                        factor_returns={"MKT": x[:, 0]},
                        hac_lags=bad_lag,  # type: ignore[arg-type]
                    )

    def test_pass4_3b_p1_1_p1_2_p2_1_exact_repros_and_extreme_scales(self) -> None:
        """Exact closure regressions for 3B-P1-1, 3B-P1-2, and 3B-P2-1 under -W error."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            n = 200
            eng = CausalFactorModelAndAttributionV15()

            # --- 3B-P1-1: Inactive zero & always-on regime flags + huge-lam FWL + mixed scales ---
            rng = np.random.default_rng(2)
            f = rng.normal(0.0, 0.01, size=(n, 2))
            tech = rng.normal(0.0, 0.01, size=n)
            y = 0.002 + 0.8 * f[:, 0] - 0.3 * f[:, 1] + 0.5 * tech + rng.normal(0.0, 0.005, size=n)
            attr = eng.attribute_strategy_returns(
                family_id="F1",
                strategy_gross_returns=y,
                factor_returns=f,
                factor_names=("MKT", "SMB"),
                regime_or_sector_effects={
                    "crisis_inactive": np.zeros(n),
                    "always_active": np.ones(n),
                    "tech_sector": tech,
                },
                ridge_lambda=1e-4,
                hac_lags=0,
            )
            for k in ("crisis_inactive", "always_active"):
                assert attr.regime_gammas[k] == 0.0
                assert attr.regime_hac_tstats[k] == 0.0
                assert attr.regime_hac_pvalues[k] == 1.0

            # Exact FWL accuracy on shifted regressors under lam=1e30 & lam=1e34 + mixed 1e3/1e-12
            rng_f = np.random.default_rng(7)
            x0 = rng_f.normal(0.0, 1.0, size=n)
            x2 = rng_f.normal(0.0, 1.0, size=n)
            y_m = 2.0 + 1.0 * x0 + 0.5 * x2 + rng_f.normal(0.0, 0.2, size=n)
            xc = x0 - float(np.mean(x0))
            yc = y_m - float(np.mean(y_m))
            t_lim = float((xc @ yc) / math.sqrt((n / (n - 2)) * float(np.sum((xc * yc) ** 2))))
            r_m5 = multivariate_ols_ridge_hac_fp64(
                y_m, (x0 + 5.0)[:, None], ridge_lambda=1e30, hac_lags=0
            )
            r_m1e4 = multivariate_ols_ridge_hac_fp64(
                y_m, (x0 + 1e4)[:, None], ridge_lambda=1e34, hac_lags=0
            )
            assert abs(r_m5.t_stats[1] - t_lim) / abs(t_lim) < 1e-12
            assert abs(r_m1e4.t_stats[1] - t_lim) / abs(t_lim) < 1e-12

            # Simultaneous mixed physical scales (1e3 and 1e-12) retain BOTH significant columns!
            r_mix = multivariate_ols_ridge_hac_fp64(
                y_m, np.column_stack([x0 * 1e3, x2 * 1e-12]), ridge_lambda=1e-4, hac_lags=0
            )
            assert r_mix.t_stats[1] > 10.0 and r_mix.t_stats[2] > 5.0

            # --- 3B-P1-2: Downward & upward IS->OOS scale jumps + NaN collapse pruning gate ---
            inv = TechnicalIndicatorInventoryV15()
            rng2 = np.random.default_rng(99)
            t_len, n_a = 160, 30
            x_zm = rng2.normal(0.0, 1.0, size=(t_len, n_a))
            x_zm -= float(np.mean(x_zm[:80]))
            z_ind = rng2.normal(0.0, 1.0, size=(t_len, n_a))
            z_val = 0.5 * x_zm + 0.866 * z_ind
            z_val -= float(np.mean(z_val[:80]))
            y_val = 0.04 * x_zm + 0.02 * z_ind + rng2.normal(0.0, 0.015, size=(t_len, n_a))
            base_a = inv.audit_indicator_value_add(
                {"x": x_zm, "z": z_val}, y_val, oos_split_idx=80, min_oos_rank_ic=0.05
            ).entries[1]
            for is_s, oos_s in ((1e8, 1e-8), (1e20, 1.0), (1e250, 1e-250), (1e-250, 1e250)):
                xj, zj = x_zm.copy(), z_val.copy()
                xj[:80] *= is_s
                xj[80:] *= oos_s
                zj[:80] *= is_s
                zj[80:] *= oos_s
                ent = inv.audit_indicator_value_add(
                    {"x": xj, "z": zj}, y_val, oos_split_idx=80, min_oos_rank_ic=0.05
                ).entries[1]
                assert ent.decision == IndicatorAuditDecision.KEEP
                assert abs(ent.incremental_oos_rank_ic - base_a.incremental_oos_rank_ic) < 1e-11

            rng3 = np.random.default_rng(7)
            x_n = rng3.normal(0.0, 1.0, size=(t_len, n_a))
            z_red = 0.8 * x_n + 0.6 * rng3.normal(0.0, 1.0, size=(t_len, n_a))
            y_red = 0.03 * x_n + rng3.normal(0.0, 0.02, size=(t_len, n_a))
            base_b = inv.audit_indicator_value_add(
                {"x": x_n, "z": z_red},
                y_red,
                oos_split_idx=80,
                max_pairwise_corr=0.85,
                min_oos_rank_ic=0.05,
            ).entries[1]
            for is_s, oos_s in ((1e20, 1.0), (1e250, 1e-250), (1e-250, 1e250)):
                xj, zj = x_n.copy(), z_red.copy()
                xj[:80] *= is_s
                xj[80:] *= oos_s
                zj[:80] *= is_s
                zj[80:] *= oos_s
                rep = inv.audit_indicator_value_add(
                    {"x": xj, "z": zj},
                    y_red,
                    oos_split_idx=80,
                    max_pairwise_corr=0.85,
                    min_oos_rank_ic=0.05,
                )
                assert rep.kept_indicators == ("x",)
                assert rep.entries[1].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
                assert (
                    abs(rep.entries[1].incremental_oos_rank_ic - base_b.incremental_oos_rank_ic)
                    < 1e-11
                )

            # Exact zero-variance OOS residual collapse MUST be PRUNE_REDUNDANT with NaN inc_ric
            # even when BOTH max_pairwise_corr=1.01 and max_vif=math.inf bypass the VIF gate!
            for col_name, z_col in (
                ("z_2x", 2.0 * x_n),
                ("z_3x", 3.0 * x_n),
                ("z_03x", 0.3 * x_n),
                ("z_pix", math.pi * x_n),
                ("z_aff", 2.0 * x_n + 10.0),
            ):
                rep_col = inv.audit_indicator_value_add(
                    {"x": x_n, col_name: z_col},
                    y_red,
                    oos_split_idx=80,
                    max_pairwise_corr=1.01,
                    max_vif=math.inf,
                    min_oos_rank_ic=0.05,
                )
                assert len(rep_col.kept_indicators) == 1
                assert rep_col.entries[1].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
                assert not math.isfinite(rep_col.entries[1].incremental_oos_rank_ic)

            # --- 3B-P2-1: y=±1e308 zero warning & constant _newey_west_mean_hac_fp64 exact ---
            x1 = rng_f.normal(0.0, 1.0, size=(60, 1))
            y_pm1 = np.where(x1[:, 0] > 0.0, 1e308, -1e308)
            r_pm1 = multivariate_ols_ridge_hac_fp64(y_pm1, x1, hac_lags=2)
            y_pm2 = np.full(60, 1e308, dtype=np.float64)
            y_pm2[0] = -1e308
            r_pm2 = multivariate_ols_ridge_hac_fp64(y_pm2, x1, hac_lags=2)
            assert np.all(np.isfinite(r_pm1.t_stats)) and np.all(np.isfinite(r_pm2.t_stats))

            for val in (0.1, -0.7, 1e300, -1e-300):
                mu, se, ts, pv = b8_mod._newey_west_mean_hac_fp64(np.full(3, val))
                assert mu == val and se == 0.0 and math.isinf(ts)
                assert math.copysign(1.0, ts) == math.copysign(1.0, val)
                assert pv == 0.0

    def test_pass5_4b_p1_1_p1_2_block_schur_ridge_fwl_ols_and_collinear_floor(self) -> None:
        """Exact closure regressions for 4B-P1-1 (A & B) and 4B-P1-2 under -W error."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rng = np.random.default_rng(42)
            n = 250
            x1 = rng.standard_normal(n)
            x2 = rng.standard_normal(n)
            x3 = rng.standard_normal(n)
            eps = rng.standard_normal(n)
            noise = rng.standard_normal(n)

            # --- 4B-P1-1 (A): Mixed-scale collinear Ridge vs 120-digit Decimal oracle ---
            mixed_cases = (
                (np.column_stack([x1, x1, 1e-12 * noise]), 2.0 * x1 + 0.5 * eps, 1e-6),
                (np.column_stack([x1, x1, 1e-12 * x3]), 2.0 * x1 + 1.0 * x3 + 0.2 * eps, 1e-6),
                (
                    np.column_stack([10.0 * x1, 10.0 * (x1 + 1e-4 * eps), 1e-12 * x3]),
                    0.5 * x1 + 0.3 * x3 + 0.1 * noise,
                    1e-6,
                ),
                (
                    np.column_stack([1e6 * x1, 1e6 * x1, 1e-7 * x3]),
                    2.0 * x1 + 0.5 * x3 + 0.2 * eps,
                    1e-4,
                ),
                (
                    np.column_stack([1e15 * x1, 1e15 * x1, 1.0 * x3]),
                    2.0 * x1 + 0.5 * x3 + 0.2 * eps,
                    1e-3,
                ),
                (
                    np.column_stack([1e15 * x1, 1e15 * x1, x2, x2]),
                    2.0 * x1 + 0.5 * x2 + 0.2 * eps,
                    1e-6,
                ),
                (
                    np.column_stack([1e15 * x1, 1e15 * x1, 1e5 * x2, 1e5 * x2, 1e-5 * x3]),
                    2.0 * x1 + 0.5 * x2 + 0.3 * x3 + 0.2 * eps,
                    1e-4,
                ),
            )
            for idx_c, (x_m, y_m, lam) in enumerate(mixed_cases):
                res = multivariate_ols_ridge_hac_fp64(y_m, x_m, ridge_lambda=lam, hac_lags=3)
                ref_th, ref_se_raw = _exact_ridge_decimal_oracle(x_m, y_m, lam, lags=3, prec=120)
                ref_se = ref_se_raw * math.sqrt(float(n) / float(n - (x_m.shape[1] + 1)))
                rel_th = np.abs(res.params - ref_th) / np.maximum(np.abs(ref_th), 1e-300)
                rel_se = np.abs(res.std_errors - ref_se) / np.maximum(np.abs(ref_se), 1e-300)
                assert float(np.max(rel_th)) < 1e-8
                assert float(np.max(rel_se)) < 1e-8
                if idx_c == 0:
                    # Pure-noise 1e-12 column must NEVER explode to spurious t=-34.73!
                    assert abs(res.t_stats[3]) < 3.0 and res.p_values[3] > 0.01

            # --- 4B-P1-1 (B): Default lam=0.0 FWL centering (const cols, rolling_alpha, shifts) ---
            eng = CausalFactorModelAndAttributionV15()
            n_r = 160
            f_mkt = 0.0005 + 0.01 * rng.standard_normal(n_r)
            active_win = np.zeros(n_r, dtype=np.float64)
            active_win[40:120] = 1.0
            strat = 0.001 + 1.0 * f_mkt + 0.0002 * rng.standard_normal(n_r)
            attr_no = eng.attribute_strategy_returns(
                family_id="F1",
                strategy_gross_returns=strat,
                factor_returns={"MKT": f_mkt},
                ridge_lambda=0.0,
                rolling_window=60,
            )
            attr_reg = eng.attribute_strategy_returns(
                family_id="F1",
                strategy_gross_returns=strat,
                factor_returns={"MKT": f_mkt},
                regime_or_sector_effects={"crisis": active_win},
                ridge_lambda=0.0,
                rolling_window=60,
            )
            # Rolling window ending at t=110 has crisis == 1.0 identically: ZERO alpha corruption!
            assert (
                abs(float(attr_reg.rolling_alpha[110]) - float(attr_no.rolling_alpha[110])) <= 1e-14
            )

            # Full-sample all-1 regime flag preserves alpha, HAC t-stat, and p-value bit-for-bit
            attr_ones = eng.attribute_strategy_returns(
                family_id="F1",
                strategy_gross_returns=strat,
                factor_returns={"MKT": f_mkt},
                regime_or_sector_effects={"all_on": np.ones(n_r, dtype=np.float64)},
                ridge_lambda=0.0,
            )
            assert abs(attr_ones.alpha_per_period - attr_no.alpha_per_period) <= 1e-15
            assert abs(attr_ones.alpha_hac_tstat - attr_no.alpha_hac_tstat) <= 1e-12
            assert abs(attr_ones.alpha_hac_pvalue - attr_no.alpha_hac_pvalue) <= 1e-12

            # Constant y=full(1000, 0.1) under default lam=0.0 gives exact [+inf, 0, 0]/[0, 1, 1]
            y_const = np.full(1000, 0.1, dtype=np.float64)
            r_cy = multivariate_ols_ridge_hac_fp64(
                y_const, rng.standard_normal((1000, 2)), ridge_lambda=0.0, hac_lags=3
            )
            assert abs(r_cy.params[0] - 0.1) <= 1e-15 and np.all(r_cy.std_errors == 0.0)
            assert math.isinf(r_cy.t_stats[0]) and r_cy.t_stats[0] > 0.0
            assert r_cy.t_stats[1] == 0.0 and r_cy.t_stats[2] == 0.0
            assert r_cy.p_values[0] == 0.0 and r_cy.p_values[1] == 1.0 and r_cy.p_values[2] == 1.0

            # All-constant X matches _newey_west_mean_hac_fp64 exactly
            y_ac = 0.05 + 0.01 * rng.standard_normal(100)
            r_ac = multivariate_ols_ridge_hac_fp64(
                y_ac, np.ones((100, 2), dtype=np.float64), ridge_lambda=0.0, hac_lags=3
            )
            mu_nw, se_nw, ts_nw, pv_nw = b8_mod._newey_west_mean_hac_fp64(y_ac, maxlags=3)
            assert abs(r_ac.params[0] - mu_nw) <= 1e-15 and abs(r_ac.std_errors[0] - se_nw) <= 1e-15
            assert abs(r_ac.t_stats[0] - ts_nw) <= 1e-12 and abs(r_ac.p_values[0] - pv_nw) <= 1e-12

            # --- 4B-P1-2: Multi-collinear + genuine tiny orthogonal signal at max_vif=inf ---
            inv = TechnicalIndicatorInventoryV15()
            r_c = np.random.default_rng(123)
            t_len, n_a = 140, 24
            xb1 = r_c.standard_normal((t_len, n_a))
            xb2 = r_c.standard_normal((t_len, n_a))
            indep = r_c.standard_normal((t_len, n_a))
            fwd_g = 0.03 * xb1 + 0.02 * indep + 0.02 * r_c.standard_normal((t_len, n_a))
            rep_g = inv.audit_indicator_value_add(
                {
                    "x_base": xb1,
                    "z_3x": 3.0 * xb1,
                    "z_pix": math.pi * xb1,
                    "z_aff": -7.0 * xb1 - 1e5,
                    "genuine_tiny": 0.8 * xb1 + 1e-6 * indep,
                },
                fwd_g,
                oos_split_idx=80,
                max_pairwise_corr=1.01,
                max_vif=math.inf,
                min_oos_rank_ic=0.05,
            )
            by_g = {e.name: e for e in rep_g.entries}
            for col_name in ("z_3x", "z_pix", "z_aff"):
                assert by_g[col_name].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
                assert not math.isfinite(by_g[col_name].incremental_oos_rank_ic)
            assert by_g["genuine_tiny"].decision == IndicatorAuditDecision.KEEP
            assert math.isfinite(by_g["genuine_tiny"].incremental_oos_rank_ic)

            fwd_m = 0.04 * xb1 + 0.04 * xb2 + 0.015 * r_c.standard_normal((t_len, n_a))
            rep_m = inv.audit_indicator_value_add(
                {"x1": xb1, "x2": xb2, "z_lincomb": 2.0 * xb1 - 3.0 * xb2 + 5.0},
                fwd_m,
                oos_split_idx=80,
                max_pairwise_corr=1.01,
                max_vif=math.inf,
                min_oos_rank_ic=0.05,
            )
            by_m = {e.name: e for e in rep_m.entries}
            assert by_m["x1"].decision == IndicatorAuditDecision.KEEP
            assert by_m["x2"].decision == IndicatorAuditDecision.KEEP
            assert by_m["z_lincomb"].decision == IndicatorAuditDecision.PRUNE_REDUNDANT
            assert not math.isfinite(by_m["z_lincomb"].incremental_oos_rank_ic)

    def test_pass6_carbon_xseam_p0_3_and_p1_1_tristate_and_strict_fp32_guards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exact closure regressions for CARBON-XSEAM-P0-3 & CARBON-XSEAM-P1-1 under -W error."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            br = FactorConditionedProjectionBridge(
                FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4)
            )
            # 1) All 5/5 parameters strictly pure IEEE float32 (no shape/count drift)
            named_p = list(br.named_parameters())
            assert len(named_p) == 5
            assert all(p.dtype == torch.float32 for _, p in named_p)

            # Single-Zero W_out=0 at step-0 & enabled=False => literal 0.000e+00
            h0 = torch.ones(2, 3, 8, dtype=torch.float32)
            ff_const = torch.full((2, 3, 4), 2.5, dtype=torch.float32)
            pm_stale = torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=torch.int8)
            pm_fresh = torch.full((2, 3, 4), int(EraTag.FRESH), dtype=torch.int8)
            pm_abs = torch.full((2, 3, 4), int(EraTag.ERA_ABSENT), dtype=torch.int8)
            assert br(h0, ff_const, factor_presence_i8=pm_stale, enabled=False) is h0
            assert (
                float((br(h0, ff_const, factor_presence_i8=pm_stale) - h0).detach().abs().max())
                == 0.0
            )

            with torch.no_grad():
                br.w_out.weight.fill_(0.25)

            # 2) CARBON-XSEAM-P0-3: Exact report repro — STALE_PIT==0 active & distinct from FRESH
            ff_s = ff_const.clone().requires_grad_(True)
            out_stale = br(h0, ff_s, factor_presence_i8=pm_stale)
            out_fresh = br(h0, ff_const, factor_presence_i8=pm_fresh)
            out_abs = br(h0, ff_const, factor_presence_i8=pm_abs)
            assert float((out_stale - h0).detach().abs().max().item()) > 0.1
            assert float((out_fresh - h0).detach().abs().max().item()) > 0.1
            assert float((out_stale - out_fresh).detach().abs().max().item()) > 1e-2
            assert float((out_abs - h0).detach().abs().max().item()) == 0.0
            out_stale.square().sum().backward()
            assert ff_s.grad is not None and bool(torch.isfinite(ff_s.grad).all().item())
            assert float(ff_s.grad.abs().max().item()) > 0.0

            # All-zero factor values still distinguish ERA_ABSENT (-1) / STALE_PIT (0) / FRESH (+1)
            ff_zero = torch.zeros(2, 3, 4, dtype=torch.float32)
            o0_s = br(h0, ff_zero, factor_presence_i8=pm_stale).detach()
            o0_f = br(h0, ff_zero, factor_presence_i8=pm_fresh).detach()
            o0_a = br(h0, ff_zero, factor_presence_i8=pm_abs).detach()
            assert float((o0_a - h0).abs().max().item()) == 0.0
            assert float((o0_s - h0).abs().max().item()) > 0.0
            assert float((o0_s - o0_f).abs().max().item()) > 0.0

            # Mixed token: sentinel NaN/+Inf/-Inf inside ERA_ABSENT (-1) quarantined to 0.0 grad,
            # while STALE_PIT (0) & FRESH (+1) receive live finite forward & backward flow!
            br5 = FactorConditionedProjectionBridge(
                FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=5)
            )
            with torch.no_grad():
                br5.w_out.weight.fill_(0.25)
            h_mix = torch.ones(1, 1, 8, dtype=torch.float32, requires_grad=True)
            ff_mix = torch.tensor(
                [[[float("nan"), float("inf"), float("-inf"), 2.5, 2.5]]],
                dtype=torch.float32,
                requires_grad=True,
            )
            pm_mix = torch.tensor([[[-1, -1, -1, 0, 1]]], dtype=torch.int8)
            out_mix = br5(h_mix, ff_mix, factor_presence_i8=pm_mix)
            assert bool(torch.isfinite(out_mix.detach()).all().item())
            assert float((out_mix - h_mix).detach().abs().max().item()) > 0.0
            out_mix.square().sum().backward()
            assert ff_mix.grad is not None and bool(torch.isfinite(ff_mix.grad).all().item())
            assert float(ff_mix.grad[0, 0, :3].abs().max().item()) == 0.0
            assert float(ff_mix.grad[0, 0, 3].abs().item()) > 0.0
            assert float(ff_mix.grad[0, 0, 4].abs().item()) > 0.0

            # Out-of-range presence tags fail closed with ValueError across signed int dtypes
            for bad_tag in (-128, -2, 2, 127):
                for int_dt in (torch.int8, torch.int16, torch.int32, torch.int64):
                    pm_bad = torch.full((2, 3, 4), bad_tag, dtype=int_dt)
                    with pytest.raises(ValueError, match="INVALID_FACTOR_PRESENCE_TAG"):
                        br(h0, ff_const, factor_presence_i8=pm_bad)

            # Non-signed integer dtypes fail closed with TypeError
            for bad_dt in (torch.bool, torch.uint8, torch.float32):
                pm_bad_dt = torch.ones((2, 3, 4), dtype=bad_dt)
                with pytest.raises(TypeError, match="signed integer dtype"):
                    br(h0, ff_const, factor_presence_i8=pm_bad_dt)

            # Non-finite values inside active STALE_PIT (0) or FRESH (+1) fail closed
            for tag_v in (int(EraTag.STALE_PIT), int(EraTag.FRESH)):
                pm_act = torch.full((2, 3, 4), tag_v, dtype=torch.int8)
                for bad_val in (float("nan"), float("inf"), float("-inf")):
                    ff_bad = ff_const.clone()
                    ff_bad[0, 1, 2] = bad_val
                    with pytest.raises(ValueError, match="NON-FINITE"):
                        br(h0, ff_bad, factor_presence_i8=pm_act)

            # Empty batch (0, 3, 4) passes cleanly under STALE_PIT tri-state validation
            out_empty = br(
                torch.empty(0, 3, 8, dtype=torch.float32),
                torch.empty(0, 3, 4, dtype=torch.float32),
                factor_presence_i8=torch.empty(0, 3, 4, dtype=torch.int8),
            )
            assert tuple(out_empty.shape) == (0, 3, 8)

            # FM-8 zero cross-partition forward & backward bleed under STALE_PIT == 0
            us_c = 17
            cn_c = 35
            fm8_ids = torch.tensor([[us_c, cn_c]], dtype=torch.int64)
            h_f = torch.ones(1, 2, 8, dtype=torch.float32)
            pm_2 = torch.full((1, 2, 4), int(EraTag.STALE_PIT), dtype=torch.int8)
            f_a = torch.full((1, 2, 4), 1.5, dtype=torch.float32, requires_grad=True)
            o_a = br(h_f, f_a, factor_presence_i8=pm_2, fm8_partition_ids=fm8_ids)
            o_a[:, 0].sum().backward()
            assert f_a.grad is not None
            g_us_a = f_a.grad[:, 0].clone()
            f_b = torch.tensor(
                [[[1.5, 1.5, 1.5, 1.5], [99.0, -50.0, 42.0, 12.0]]],
                dtype=torch.float32,
                requires_grad=True,
            )
            o_b = br(h_f, f_b, factor_presence_i8=pm_2, fm8_partition_ids=fm8_ids)
            o_b[:, 0].sum().backward()
            assert f_b.grad is not None
            assert float((o_a[:, 0] - o_b[:, 0]).detach().abs().max().item()) == 0.0
            assert float((g_us_a - f_b.grad[:, 0]).abs().max().item()) == 0.0

            # 3) CARBON-XSEAM-P1-1: Strict #1934 IEEE FP32/FP64 forward & backward guards
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    br(h0, ff_const, factor_presence_i8=pm_fresh)

            # Backward pass under active CPU autocast fails closed!
            ff_bw_ac = ff_const.clone().requires_grad_(True)
            out_bw_ac = br(h0, ff_bw_ac, factor_presence_i8=pm_stale)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    out_bw_ac.sum().backward()

            # Simulated CUDA autocast fails closed on CPU-only runners as well
            with monkeypatch.context() as mp:
                mp.setattr(torch, "is_autocast_enabled", lambda dev="cuda": dev == "cuda")
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    br(h0, ff_const, factor_presence_i8=pm_fresh)

            # cuda.matmul.allow_tf32=True fails closed in forward AND backward
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    br(h0, ff_const, factor_presence_i8=pm_fresh)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = False

            ff_bw_tf = ff_const.clone().requires_grad_(True)
            out_bw_tf = br(h0, ff_bw_tf, factor_presence_i8=pm_stale)
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    out_bw_tf.sum().backward()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = False

            # cudnn.allow_tf32=True fails closed in forward AND backward
            try:
                torch.backends.cudnn.allow_tf32 = True
                with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    br(h0, ff_const, factor_presence_i8=pm_fresh)
            finally:
                torch.backends.cudnn.allow_tf32 = False

            # get_float32_matmul_precision() != "highest" fails closed
            for bad_prec in ("medium", "high"):
                try:
                    torch.set_float32_matmul_precision(bad_prec)
                    with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                        br(h0, ff_const, factor_presence_i8=pm_fresh)
                finally:
                    torch.set_float32_matmul_precision("highest")

            # PyTorch 2.14+ fp32_precision sub-knob fails closed
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                try:
                    torch.backends.cuda.matmul.fp32_precision = "tf32"
                    with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                        br(h0, ff_const, factor_presence_i8=pm_fresh)
                finally:
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
                    torch.backends.cuda.matmul.allow_tf32 = False

            # Sub-FP32 default dtype fails closed
            for bad_def in (torch.float16, torch.bfloat16):
                try:
                    torch.set_default_dtype(bad_def)
                    with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                        br(h0, ff_const, factor_presence_i8=pm_fresh)
                finally:
                    torch.set_default_dtype(torch.float32)

            # Sub-FP32 / complex32 inputs & named_buffers() fail closed with TypeError
            for bad_in_dt in (
                torch.float16,
                torch.bfloat16,
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "complex32", None),
            ):
                if bad_in_dt is None:
                    continue
                if bad_in_dt == getattr(torch, "complex32", None):
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="ComplexHalf support is experimental",
                            category=UserWarning,
                        )
                        bad_t = torch.zeros(2, 3, 8, dtype=torch.complex64).to(dtype=bad_in_dt)
                        bad_buf = torch.zeros(2, dtype=torch.complex64).to(dtype=bad_in_dt)
                else:
                    bad_t = torch.zeros(2, 3, 8, dtype=torch.float32).to(dtype=bad_in_dt)
                    bad_buf = torch.zeros(2, dtype=torch.float32).to(dtype=bad_in_dt)
                with pytest.raises(TypeError):
                    br(bad_t, ff_const)
                br_buf = FactorConditionedProjectionBridge(
                    FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4)
                )
                br_buf.register_buffer("bad_low_prec_buf", bad_buf)
                with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
                    br_buf(h0, ff_const)


# ===========================================================================
# PILLAR 4: Genuine Mutation-Kill Suite (Real Injected B8 Mutants!)
# ===========================================================================


class TestMutationKillSuite:
    """Prove our invariants kill REAL injected mutations inside B8 production code."""

    def test_mutation_kill_v14_dividend_formula_error_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Classic 100 -> 90 + 10 ex-dividend neutral day: true total return == 0.0%
        d1 = ("2022-03-01", _iso_ts_ns("2022-03-01"))
        ev = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            )
        ]
        bar = [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=90.0,
                dividend_per_new_share=10.0,
            )
        ]
        rec = IndexGenealogyReconstructor(
            index_id="DIV_ORACLE",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
        )
        # Clean B8 satisfies BOTH exact TR == 100.0 AND multiplicative identity I_TR == I_PR * F_div
        pt_clean = rec.reconstruct([d1], ev, bar).points[0]
        assert pt_clean.total_return_level == pytest.approx(100.0, abs=1e-13)
        assert (
            abs(
                pt_clean.total_return_level
                - pt_clean.price_return_level * pt_clean.dividend_reinvestment_factor
            )
            <= 1e-12
        )

        # Real injected mutant inside B8: faulty V14 dividend factor (1 + div_yield) instead of
        # (1 + div_yield / gross_price_return) -> multiplicative identity MUST catch the mutant!
        def _mutated_v14_div_factor(gross_price_return: float, dividend_yield: float) -> float:
            del gross_price_return
            return 1.0 + dividend_yield

        monkeypatch.setattr(b8_mod, "exact_dividend_reinvestment_factor", _mutated_v14_div_factor)
        pt_mut = rec.reconstruct([d1], ev, bar).points[0]
        assert (
            abs(
                pt_mut.total_return_level
                - pt_mut.price_return_level * pt_mut.dividend_reinvestment_factor
            )
            > 0.99
        )

    def test_mutation_kill_survivorship_bias_omitting_dlret_caught(self) -> None:
        d1 = ("2022-04-01", _iso_ts_ns("2022-04-01"))
        ev = [
            ConstituentMembershipEvent(
                1, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
            ConstituentMembershipEvent(
                2, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "ADMIT", d1[1], d1[1]
            ),
        ]
        bars_true = [
            ConstituentSessionBar(
                1,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=100.0,
            ),
            ConstituentSessionBar(
                2,
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                d1[0],
                d1[1],
                d1[1],
                prev_close=100.0,
                close=100.0,
                dlret=-0.85,
            ),
        ]
        bars_survivor_biased = [bars_true[0]]  # Mutated: silently drops delisted bankrupt stock!
        rec = IndexGenealogyReconstructor(
            index_id="SURV_KILL",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            currency="USD",
            calendar_id="XNYS",
            weighting_scheme=IndexWeightingScheme.EQUAL_WEIGHTED,
        )
        p_true = rec.reconstruct([d1], ev, bars_true).points[0]
        p_bias = rec.reconstruct([d1], ev, bars_survivor_biased).points[0]
        # True index captures -42.5% loss; biased omission overstates by +42.5% AND flags ESTIMATED!
        assert p_true.period_total_return == pytest.approx(-0.425, abs=1e-14)
        assert abs(p_bias.period_total_return - p_true.period_total_return) > 0.40
        assert p_bias.provenance == DataProvenanceKind.ESTIMATED

    def test_mutation_kill_future_peeking_indicator_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inv = TechnicalIndicatorInventoryV15()
        d0 = _make_ohlcv_1d(50, seed=3)
        d_mut = {k: v.copy() for k, v in d0.items()}
        d_mut["close"][40:] *= 10.0

        # Clean B8 production kernel passes bit-exact prefix invariance (0.000e+00)
        _assert_bit_exact_prefix(
            inv.compute_indicator("log_return_momentum", d0).values,
            inv.compute_indicator("log_return_momentum", d_mut).values,
            40,
            "log_return_momentum",
        )

        # Real injected mutant inside TechnicalIndicatorInventoryV15._kernels: peeks 1 bar ahead!
        def _mutated_leaky_momentum(
            ohlcv: dict[str, np.ndarray], params: dict[str, Any]
        ) -> np.ndarray:
            del params
            c = np.asarray(ohlcv["close"], dtype=np.float64)
            out = np.full_like(c, np.nan)
            out[:-1] = np.log(c[1:] / c[:-1])
            return out

        monkeypatch.setitem(inv._kernels, "log_return_momentum", _mutated_leaky_momentum)
        with pytest.raises(AssertionError, match="non-zero prefix drift"):
            _assert_bit_exact_prefix(
                inv.compute_indicator("log_return_momentum", d0).values,
                inv.compute_indicator("log_return_momentum", d_mut).values,
                40,
                "log_return_momentum",
            )

    def test_mutation_kill_6th_family_and_bf16_inputs_and_params_rejected(self) -> None:
        for bad_fam in ("F6", "F0", "f1", " F1 ", "OMNI", "3MEM_M8"):
            with pytest.raises(ValueError):
                FactorProjectionBridgeConfig(family_id=bad_fam)

        bridge = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(family_id="F2", hidden_dim=8, factor_dim=9)
        )
        for bad_dtype in (torch.bfloat16, torch.float16):
            with pytest.raises(TypeError, match="pure IEEE FP32/FP64"):
                bridge(
                    torch.zeros(1, 2, 8, dtype=bad_dtype),
                    torch.zeros(1, 2, 9, dtype=bad_dtype),
                )

        # P2-4 mutation kill: casting bridge weights to bfloat16 MUST fail closed on forward!
        bridge_bf16 = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(family_id="F2", hidden_dim=8, factor_dim=9)
        )
        bridge_bf16.to(dtype=torch.bfloat16)
        with pytest.raises(TypeError, match="pure IEEE FP32/FP64"):
            bridge_bf16(
                torch.zeros(1, 2, 8, dtype=torch.float32),
                torch.zeros(1, 2, 9, dtype=torch.float32),
            )

"""Hostile fail-closed verification & kill-test suite for `wave3c_ds1_ds2_sanitizer_v15.py`."""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

import mars_titan.v15.data_pipeline.wave3c_ds1_ds2_sanitizer_v15 as san

# ---------------------------------------------------------------------------
# Helpers: Poison Sentinel (Pre-Materialization Proof) & Bitwise ULP Equality
# ---------------------------------------------------------------------------


class _PoisonArraySentinel:
    """Array-like object that records whether `__array__` was ever materialized."""

    def __init__(self, payload: np.ndarray) -> None:
        self._payload = payload
        self.accessed = False

    def __array__(self, dtype: object = None) -> np.ndarray:
        self.accessed = True
        return np.asarray(self._payload, dtype=dtype)


def _assert_bitwise_equal(a: np.ndarray, b: np.ndarray) -> None:
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    assert arr_a.dtype == arr_b.dtype, f"dtype mismatch: {arr_a.dtype} vs {arr_b.dtype}"
    assert arr_a.shape == arr_b.shape, f"shape mismatch: {arr_a.shape} vs {arr_b.shape}"
    ba = np.ascontiguousarray(arr_a).view(np.uint8)
    bb = np.ascontiguousarray(arr_b).view(np.uint8)
    assert np.array_equal(ba, bb), "Bitwise (0-ULP) mismatch detected"


# ---------------------------------------------------------------------------
# T01: Pre-Materialization Temporal Seals (Reserve, EVAL, Mode-B)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_day,expected_tag",
    [
        (san.RESERVE_START_EPOCH_DAY, "RESERVE_SEAL_BREACH"),
        (13800, "RESERVE_SEAL_BREACH"),
        (san.RESERVE_END_EPOCH_DAY, "RESERVE_SEAL_BREACH"),
        (san.DEV_END_EPOCH_DAY + 1, "DISCOVERY_SEAL_BREACH"),
        (san.MODE_B_EPOCH_DAY, "MODE_B_SEAL_BREACH"),
        (san.MODE_B_EPOCH_DAY + 50, "MODE_B_SEAL_BREACH"),
    ],
)
def test_01_pre_materialization_seals_zero_reserve_eval_modeb(
    bad_day: int, expected_tag: str
) -> None:
    """Every entry point must fail closed BEFORE reading/materializing forbidden dates."""
    n = 8
    sent_f = _PoisonArraySentinel(np.ones((n,), dtype=np.float64) * 10.0)
    sent_b = _PoisonArraySentinel(np.ones((n,), dtype=bool))
    sent_i = _PoisonArraySentinel(np.arange(n, dtype=np.int64))
    sent_2d = _PoisonArraySentinel(np.zeros((n, 7), dtype=np.float64))

    for enabled in (True, False):
        ds2 = san.DS2StreamingSanitizerV15(n, config=san.SanitizerConfig(enabled=enabled))
        with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
            ds2.step_session(
                day_int=bad_day,
                open_adj=sent_f,
                high_adj=sent_f,
                low_adj=sent_f,
                close_adj=sent_f,
                vol_raw=sent_f,
                vol_adj=sent_f,
                dollar_vol_raw=sent_f,
                active_mask=sent_b,
            )
        assert sent_f.accessed is False
        assert sent_b.accessed is False

        with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
            ds2.sanitize_target_validity(
                day_int=bad_day,
                target_valid_mask=sent_b,
                traded_t=sent_b,
            )
        assert sent_b.accessed is False

    # DS1 pre-materialization seal (blocks > 10956 as well as Reserve/EVAL/Mode-B)
    ds1 = san.DS1StreamingSanitizerV15(market="US")
    with pytest.raises(san.SanitizerSealBreachError):
        ds1.sanitize_session(day_int=bad_day, asset_ids=sent_i, prices_7=sent_2d)
    assert sent_i.accessed is False
    assert sent_2d.accessed is False

    # Tier-(a) modules pre-materialization seals
    finra = san.USFinraRegSHOCausalState(n)
    with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
        finra.step_session(
            day_int=bad_day,
            decision_ts_ns=10**18,
            short_vol=sent_f,
            short_exempt_vol=sent_f,
            total_vol=sent_f,
            avail_ts_ns=sent_i,
            obs_mask=sent_b,
        )
    assert sent_f.accessed is False

    cn_qm = san.CNStatutoryQuantMindState(n)
    with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
        cn_qm.step_session(
            day_int=bad_day,
            channel_arrays={"raw_qm_filing_8k_disclosure_intensity": sent_f},
        )
    assert sent_f.accessed is False

    with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
        san.sanitize_crypto_tier_a_session(
            day_int=bad_day,
            decision_ts_ns=10**18,
            raw_block_features=sent_2d,
            raw_block_mask=sent_2d,
        )
    assert sent_2d.accessed is False

    with pytest.raises(san.SanitizerSealBreachError, match=expected_tag):
        san.sanitize_market_intraday_checkpoint(
            session_epoch_day=bad_day,
            checkpoint_avail_ts_ns=0,
            decision_ts_ns=10**18,
            checkpoint_values={"prefix_ofi_1m": 0.1},
        )


# ---------------------------------------------------------------------------
# T02: Source Allowlist, Tier-(c) Quarantine & Scalar-String Anti-Bypass
# ---------------------------------------------------------------------------


def test_02_source_allowlist_and_scalar_str_anti_bypass() -> None:
    banned_paths = [
        ("US", "blocks/US/intraday_10tf_v2/features.npy"),
        ("US", "blocks/US/intraday_traj_v2/features.npy"),
        ("CN", "blocks/CN/intraday_10tf_v2/features.npy"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/scaler_train.json"),
        ("US", "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet"),
        ("US", "wave2_overlays/repairs/us_modeB_sp500_2024_2025_clean.parquet"),
        ("US", "gdrive2/us_2000_2023_rescued_fp32.parquet"),
        ("CN", "gdrive2/cn_2006_2023_rescued_fp32.parquet"),
        ("CRYPTO", "pack4_binance_funding/binance_um_funding_per_symbol.parquet"),
        ("US", "v15_clean_data_layer/sector_taxonomy.parquet"),
    ]
    for mkt, path in banned_paths:
        with pytest.raises(san.SanitizerSealBreachError):
            san.validate_source_path_allowlist(path, market=mkt)

    # CRYPTO raw blocks (NOT scaler_train.json) are explicitly Tier-(a) allowed
    ok_path = san.validate_source_path_allowlist(
        "blocks/CRYPTO/intraday_10tf_v2/features.npy", market="CRYPTO"
    )
    assert ok_path.endswith("features.npy")

    # Scalar string anti-bypass checks (must raise TypeError, never iterate characters!)
    with pytest.raises(TypeError):
        san.sanitize_crypto_tier_a_session(
            day_int=18000,
            decision_ts_ns=10**18,
            raw_block_features=np.zeros((4, 2)),
            raw_block_mask=np.ones((4, 2), dtype=bool),
            source_paths="scaler_train.json",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        san.sanitize_cn_pit_fundamentals_and_eastmoney(
            day_int=18000,
            decision_ts_ns=10**18,
            pit_5_baostock={},
            active_mask=np.ones((4,), dtype=bool),
            eastmoney_columns="REPURPROGRESS",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# T03: Strict <= t Causality — 0-ULP Prefix Cut-Test
# ---------------------------------------------------------------------------


def test_03_causal_prefix_cut_test_0ulp() -> None:
    rng = np.random.default_rng(12345)
    t_total, t_cut, n = 40, 20, 32
    days = [15000 + i for i in range(t_total)]
    base_px = np.cumprod(1.0 + rng.normal(0.0, 0.02, size=(t_total, n)), axis=0) * 50.0
    o = base_px * (1.0 + rng.normal(0.0, 0.005, size=(t_total, n)))
    c = base_px
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.01, size=(t_total, n))))
    lo = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.01, size=(t_total, n))))
    vr = rng.uniform(5_000.0, 500_000.0, size=(t_total, n))
    dv = c * vr
    act = np.ones((t_total, n), dtype=bool)

    # Inject a 10:1 split at t=10 and a bad tick at t=14 (both <= t_cut)
    o[10:, 3] /= 10.0
    h[10:, 3] /= 10.0
    lo[10:, 3] /= 10.0
    c[10:, 3] /= 10.0
    o[14, 5] = 0.001
    h[14, 5] = 0.001
    lo[14, 5] = 0.001
    c[14, 5] = 0.001
    dv[14, 5] = 5.0

    # Run A: strictly truncated at t_cut
    san_a = san.DS2StreamingSanitizerV15(n)
    out_a = []
    for t in range(t_cut):
        out_a.append(
            san_a.step_session(
                day_int=days[t],
                open_adj=o[t],
                high_adj=h[t],
                low_adj=lo[t],
                close_adj=c[t],
                vol_raw=vr[t],
                vol_adj=vr[t],
                dollar_vol_raw=dv[t],
                active_mask=act[t],
            )
        )

    # Run B: catastrophic 1000x mutations injected strictly after t_cut
    o_b, h_b, lo_b, c_b, dv_b = o.copy(), h.copy(), lo.copy(), c.copy(), dv.copy()
    o_b[t_cut:] *= 1000.0
    h_b[t_cut:] *= 1000.0
    lo_b[t_cut:] *= 1000.0
    c_b[t_cut:] *= 1000.0
    dv_b[t_cut:] *= 1e6
    san_b = san.DS2StreamingSanitizerV15(n)
    out_b = []
    for t in range(t_total):
        out_b.append(
            san_b.step_session(
                day_int=days[t],
                open_adj=o_b[t],
                high_adj=h_b[t],
                low_adj=lo_b[t],
                close_adj=c_b[t],
                vol_raw=vr[t],
                vol_adj=vr[t],
                dollar_vol_raw=dv_b[t],
                active_mask=act[t],
            )
        )

    keys = (
        "open_clean",
        "high_clean",
        "low_clean",
        "close_clean",
        "dv_clean",
        "adv_med_21d",
        "log_dv_clean",
        "vol_surprise_clean",
        "ret_1d_clean",
        "clv_clean",
        "parkinson_var_clean",
        "gk_var_clean",
        "stale_zero_ret_freq_21d",
        "feature_valid_asof",
        "bad_tick_masked",
        "split_rebased_mask",
    )
    for t in range(t_cut):
        for k in keys:
            _assert_bitwise_equal(out_a[t][k], out_b[t][k])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# T04: Reversible 0-ULP OFF Behavior
# ---------------------------------------------------------------------------


def test_04_reversible_off_0ulp() -> None:
    n = 16
    raw_c = np.linspace(1.0, 100.0, n, dtype=np.float32)
    raw_dv = np.linspace(1e4, 1e9, n, dtype=np.float32)
    raw_act = np.ones((n,), dtype=bool)
    raw_qf = np.full((n,), san.BANNED_QF_PROVENANCE_MASK, dtype=np.uint16)

    ds2_off = san.DS2StreamingSanitizerV15(n, config=san.SanitizerConfig(enabled=False))
    res = ds2_off.step_session(
        day_int=16000,
        open_adj=raw_c,
        high_adj=raw_c,
        low_adj=raw_c,
        close_adj=raw_c,
        vol_raw=raw_dv,
        vol_adj=raw_dv,
        dollar_vol_raw=raw_dv,
        active_mask=raw_act,
        quality_flags_u16=raw_qf,
    )
    assert res["enabled"] is False
    _assert_bitwise_equal(res["close_clean"], raw_c)  # type: ignore[arg-type]
    _assert_bitwise_equal(res["dv_clean"], raw_dv)  # type: ignore[arg-type]
    _assert_bitwise_equal(res["quality_flags_clean"], raw_qf)  # type: ignore[arg-type]

    tv_in = np.array([True, True, False, True], dtype=bool)
    tv_off = ds2_off.sanitize_target_validity(
        day_int=16000,
        target_valid_mask=tv_in,
        traded_t=np.ones((4,), dtype=bool),
        traded_next=np.zeros((4,), dtype=bool),
    )
    _assert_bitwise_equal(tv_off, tv_in)


# ---------------------------------------------------------------------------
# T05: Wave-2 Overlays (FEP $89B, BRK-B $99B, BRK-A Backfill, DMAR, CRRS, Stale-Close)
# ---------------------------------------------------------------------------


def test_05_wave2_overlays_fep_brk_dmar_crrs_and_stale_close() -> None:
    d_crrs = san.iso_date_to_epoch_day("2000-01-03")
    d_brkb = san.iso_date_to_epoch_day("2010-02-01")
    d_fep1 = san.iso_date_to_epoch_day("2011-04-26")
    d_fep2 = san.iso_date_to_epoch_day("2011-05-03")
    d_dmar = san.iso_date_to_epoch_day("2014-12-12")
    d_brka = san.iso_date_to_epoch_day("2018-03-28")

    # 5 synthetic columns mapped to real col_indices [6337, 5508, 7585, 6782, 5507]
    cols = np.array([6337, 5508, 7585, 6782, 5507], dtype=np.int64)
    ov = san.DS2ModeAOverlayStore(
        vol_repairs={
            (d_brkb, 5508): (5_000_000.0, 5_000_000.0, 377_050_000.0, "FLAG_BRKB_REPAIRED"),
            (d_fep1, 7585): (
                float("nan"),
                float("nan"),
                float("nan"),
                "FLAG_BAD_VOLUME_QUARANTINED",
            ),
            (d_fep2, 7585): (933.0, 933.0, 29_557.44, "FLAG_BAD_VOLUME_ADV20_RECOMPUTED"),
        },
        brk_backfills={
            (d_brka, 5507): (296400.0, 298145.0, 291640.0, 295041.0, 281.0, 281.0, 82_906_521.0),
        },
        untraded_vol_repairs={(d_dmar, 6782)},
        seam_2000_quarantines={(d_crrs, 6337)},
        stale_close_quarantines={(d_fep2, 7585)},
    )

    s = san.DS2StreamingSanitizerV15(5, overlays=ov)

    # 1) CRRS 2000-01-03 seam quarantined
    r0 = s.step_session(
        day_int=d_crrs,
        open_adj=[4641.3, 75.0, 30.0, 10.0, 100000.0],
        high_adj=[4641.3, 76.0, 31.0, 11.0, 101000.0],
        low_adj=[4641.3, 74.0, 29.0, 9.0, 99000.0],
        close_adj=[4641.3, 75.5, 30.5, 10.5, 100500.0],
        vol_raw=[60000.0, 1e6, 1e5, 1e4, 300.0],
        vol_adj=[300.0, 1e6, 1e5, 1e4, 300.0],
        dollar_vol_raw=[1.85e6, 7.5e7, 3e6, 1e5, 3e7],
        active_mask=[True] * 5,
        col_indices=cols,
    )
    assert bool(r0["feature_valid_asof"][0]) is False  # CRRS seam quarantined!

    # 2) BRK-B 2010-02-01 $99.02B spike repaired to $377.05M (after >30d gap reset!)
    r1 = s.step_session(
        day_int=d_brkb,
        open_adj=[10.0, 77.79, 30.0, 10.0, 110000.0],
        high_adj=[11.0, 78.00, 31.0, 11.0, 111000.0],
        low_adj=[9.0, 75.00, 29.0, 9.0, 109000.0],
        close_adj=[10.5, 75.41, 30.5, 10.5, 110500.0],
        vol_raw=[1e4, 1.31314944e9, 1e4, 1e4, 300.0],
        vol_adj=[1e4, 1.31314944e9, 1e4, 1e4, 300.0],
        dollar_vol_raw=[1e5, 99_024_601_088.0, 3e5, 1e5, 3.3e7],
        active_mask=[True] * 5,
        col_indices=cols,
    )
    assert math.isclose(float(r1["dv_clean"][1]), 377_050_000.0, rel_tol=1e-5)
    assert s.telemetry.n_gap_resets == 1

    # 3) FEP 2011-04-26 $88.99B quarantined, then 2011-05-03 ADV is exact $29,557.44 (no bleed!)
    r2 = s.step_session(
        day_int=d_fep1,
        open_adj=[10.0, 80.0, 31.11, 10.0, 120000.0],
        high_adj=[11.0, 81.0, 31.50, 11.0, 121000.0],
        low_adj=[9.0, 79.0, 31.00, 9.0, 119000.0],
        close_adj=[10.5, 80.5, 31.25, 10.5, 120500.0],
        vol_raw=[1e4, 1e6, 2_847_838_464.0, 1e4, 300.0],
        vol_adj=[1e4, 1e6, 2_847_838_464.0, 1e4, 300.0],
        dollar_vol_raw=[1e5, 8e7, 88_994_955_264.0, 1e5, 3.6e7],
        active_mask=[True] * 5,
        col_indices=cols,
    )
    assert bool(r2["feature_valid_asof"][2]) is False
    assert float(r2["dv_clean"][2]) == 0.0
    assert float(r2["adv_med_21d"][2]) == 0.0  # $89B NEVER polluted the ring!

    r3 = s.step_session(
        day_int=d_fep2,
        open_adj=[10.0, 80.0, 31.50, 10.0, 120000.0],
        high_adj=[11.0, 81.0, 31.70, 11.0, 121000.0],
        low_adj=[9.0, 79.0, 31.40, 9.0, 119000.0],
        close_adj=[10.5, 80.5, 31.68, 10.5, 120500.0],
        vol_raw=[1e4, 1e6, 933.0, 1e4, 300.0],
        vol_adj=[1e4, 1e6, 933.0, 1e4, 300.0],
        dollar_vol_raw=[1e5, 8e7, 29_557.44, 1e5, 3.6e7],
        active_mask=[True] * 5,
        col_indices=cols,
    )
    assert math.isclose(float(r3["adv_med_21d"][2]), 29_557.44, rel_tol=1e-5)

    # 4) DMAR 2014-12-12 inactive vol_adj = 39,116 -> 0.0
    r4 = s.step_session(
        day_int=d_dmar,
        open_adj=[10.0, 80.0, 31.0, float("nan"), 150000.0],
        high_adj=[11.0, 81.0, 32.0, float("nan"), 151000.0],
        low_adj=[9.0, 79.0, 30.0, float("nan"), 149000.0],
        close_adj=[10.5, 80.5, 31.5, float("nan"), 150500.0],
        vol_raw=[1e4, 1e6, 1e4, 0.0, 300.0],
        vol_adj=[1e4, 1e6, 1e4, 39_116.0, 300.0],
        dollar_vol_raw=[1e5, 8e7, 3e5, 0.0, 4.5e7],
        active_mask=[True, True, True, False, True],
        col_indices=cols,
    )
    assert float(r4["vol_adj_clean"][3]) == 0.0
    assert bool(r4["active_clean"][3]) is False

    # 5) BRK-A 2018-03-28 missing on raw panel -> backfilled active=True!
    r5 = s.step_session(
        day_int=d_brka,
        open_adj=[10.0, 200.0, 31.0, 10.0, float("nan")],
        high_adj=[11.0, 202.0, 32.0, 11.0, float("nan")],
        low_adj=[9.0, 198.0, 30.0, 9.0, float("nan")],
        close_adj=[10.5, 201.0, 31.5, 10.5, float("nan")],
        vol_raw=[1e4, 1e6, 1e4, 1e4, 0.0],
        vol_adj=[1e4, 1e6, 1e4, 1e4, 0.0],
        dollar_vol_raw=[1e5, 2e8, 3e5, 1e5, 0.0],
        active_mask=[True, True, True, True, False],
        col_indices=cols,
    )
    assert bool(r5["active_clean"][4]) is True
    assert bool(r5["feature_valid_asof"][4]) is True
    assert math.isclose(float(r5["close_clean"][4]), 295041.0, rel_tol=1e-6)
    assert math.isclose(float(r5["dv_clean"][4]), 82_906_521.0, rel_tol=1e-6)

    # 6) Stale-close quarantine (both overlay key & universal traded[t] & ~traded[t+1])
    tv_clean = s.sanitize_target_validity(
        day_int=d_fep2,
        target_valid_mask=[True, True, True, True, True],
        traded_t=[True, True, True, True, True],
        traded_next=[True, False, True, True, True],  # col 1 absent next session!
        col_indices=cols,
    )
    assert list(tv_clean) == [True, False, False, True, True]  # col 1 & col 2 scrubbed!
    assert s.telemetry.n_stale_close_targets_quarantined == 2


# ---------------------------------------------------------------------------
# T06: INV-85-R2 Symmetry — 52,878 vol_adj Split Asymmetry & Banned qf Bits
# ---------------------------------------------------------------------------


def test_06_dv_vs_cv_asymmetry_cure_and_qf_provenance_ban() -> None:
    # 10 BASE + 10 DELISTED with AWH/CEQP 31x unadjusted vol_adj & qf bits 0,5,7,8,14,15
    n = 20
    is_base = np.array([True] * 10 + [False] * 10, dtype=bool)
    c_adj = np.concatenate([np.full(10, 50.0), np.full(10, 55.7434)])  # AWH reverse-split adj
    v_raw = np.full(n, 15_343.0)
    v_adj = v_raw.copy()  # BUG on DELISTED: vol_adj == vol_raw while c_adj is 31x!
    dv_raw = np.concatenate([c_adj[:10] * v_raw[:10], np.full(10, 27_617.4)])  # True physical DV!
    qf = np.concatenate(
        [np.zeros(10, dtype=np.uint16), np.full(10, san.BANNED_QF_PROVENANCE_MASK, dtype=np.uint16)]
    )

    s = san.DS2StreamingSanitizerV15(n)
    res = s.step_session(
        day_int=17533,  # 2018-01-02
        open_adj=c_adj,
        high_adj=c_adj * 1.01,
        low_adj=c_adj * 0.99,
        close_adj=c_adj,
        vol_raw=v_raw,
        vol_adj=v_adj,
        dollar_vol_raw=dv_raw,
        active_mask=np.ones(n, dtype=bool),
        quality_flags_u16=qf,
    )
    assert s.telemetry.n_dv_vs_cv_gt5x_cured == 10
    assert s.telemetry.n_banned_qf_bits_stripped == 10
    assert int(np.sum(res["quality_flags_clean"] & np.uint16(san.BANNED_QF_PROVENANCE_MASK))) == 0
    # True physical dv_clean equals $27,617.4 (NOT $855,270.94 from c_adj*v_adj!)
    assert np.allclose(res["dv_clean"][10:], 27_617.4, rtol=1e-5)

    # CMH symmetry proof: raw qf_banned fails catastrophically; sanitized feature_valid passes 100%!
    raw_qf_obs = ((qf & np.uint16(san.BANNED_QF_PROVENANCE_MASK)) != 0)[None, :]
    bad_audit = san.compute_cmh_symmetry_audit(raw_qf_obs, is_base)
    assert bad_audit["pass_inv85_r2"] is False
    assert bad_audit["cmh_cov_ratio"] == 0.0
    assert bad_audit["asset_rate_auc"] == 1.0

    clean_obs = np.asarray(res["feature_valid_asof"], dtype=bool)[None, :]
    good_audit = san.compute_cmh_symmetry_audit(clean_obs, is_base)
    assert good_audit["pass_inv85_r2"] is True
    assert good_audit["cmh_cov_ratio"] == 1.0
    assert good_audit["asset_rate_auc"] == 0.5


# ---------------------------------------------------------------------------
# T07: Strictly Causal Forward-Only Split Rebase (TDS 40:1, 2:1, 1:10)
# ---------------------------------------------------------------------------


def test_07_causal_forward_split_rebase_tds_2to1_1to10() -> None:
    # Asset 0: TDS 2005-05-16 (0.549282 -> 22.419733/22.384567, 40:1 reverse split!)
    # Asset 1: 2:1 forward split (100 -> 50.5/51.0, true ret = +2%)
    # Asset 2: 1:10 reverse split (2.0 -> 20.2/20.4, true ret = +2%)

    # 1) Default config (Astra Turn-03): heuristic auto-rebase is OFF -> flags discontinuity ONLY!
    s_default = san.DS2StreamingSanitizerV15(3)
    s_default.step_session(
        day_int=12918,
        open_adj=[0.54, 99.0, 1.98],
        high_adj=[0.56, 101.0, 2.02],
        low_adj=[0.53, 98.0, 1.96],
        close_adj=[0.549282, 100.0, 2.00],
        vol_raw=[1e7, 1e6, 5e6],
        vol_adj=[1e7, 1e6, 5e6],
        dollar_vol_raw=[5.5e6, 1e8, 1e7],
        active_mask=[True, True, True],
    )
    r_diag = s_default.step_session(
        day_int=12919,
        open_adj=[22.419733, 50.5, 20.2],
        high_adj=[22.50, 51.2, 20.5],
        low_adj=[22.30, 50.1, 20.0],
        close_adj=[22.384567, 51.0, 20.4],
        vol_raw=[278_163.0, 2e6, 5e5],
        vol_adj=[278_163.0, 2e6, 5e5],
        dollar_vol_raw=[6_226_558.5, 1.02e8, 1.02e7],
        active_mask=[True, True, True],
    )
    assert list(r_diag["split_discontinuity_flag"]) == [True, True, True]
    assert list(r_diag["feature_price_trusted"]) == [False, False, False]
    assert list(r_diag["split_rebased_mask"]) == [False, False, False]

    # 2) Verified PIT corporate-action factors rebase cleanly with zero heuristic false positives!
    expected_lr = [
        math.log(22.384567 / (40.0 * 0.549282)),
        math.log((51.0 * 2.0) / 100.0),
        math.log((20.4 / 10.0) / 2.0),
    ]
    for mode in ("confirmed_pit", "opt_in_heuristic"):
        cfg = san.SanitizerConfig(enable_heuristic_ohlcv_split_rebase=(mode == "opt_in_heuristic"))
        s = san.DS2StreamingSanitizerV15(3, config=cfg)
        r0 = s.step_session(
            day_int=12918,
            open_adj=[0.54, 99.0, 1.98],
            high_adj=[0.56, 101.0, 2.02],
            low_adj=[0.53, 98.0, 1.96],
            close_adj=[0.549282, 100.0, 2.00],
            vol_raw=[1e7, 1e6, 5e6],
            vol_adj=[1e7, 1e6, 5e6],
            dollar_vol_raw=[5.5e6, 1e8, 1e7],
            active_mask=[True, True, True],
        )
        c0 = r0["close_clean_fp64"].copy()
        r1 = s.step_session(
            day_int=12919,
            open_adj=[22.419733, 50.5, 20.2],
            high_adj=[22.50, 51.2, 20.5],
            low_adj=[22.30, 50.1, 20.0],
            close_adj=[22.384567, 51.0, 20.4],
            vol_raw=[278_163.0, 2e6, 5e5],
            vol_adj=[278_163.0, 2e6, 5e5],
            dollar_vol_raw=[6_226_558.5, 1.02e8, 1.02e7],
            active_mask=[True, True, True],
            confirmed_split_factors={0: 40.0, 1: 0.5, 2: 10.0} if mode == "confirmed_pit" else None,
        )
        assert list(r1["split_rebased_mask"]) == [True, True, True]
        assert s.telemetry.n_split_rebases == 3
        assert np.allclose(r1["ret_1d_clean"], expected_lr, atol=1e-6)

        r2 = s.step_session(
            day_int=12920,
            open_adj=[22.40, 51.0, 20.4],
            high_adj=[22.70, 51.6, 20.7],
            low_adj=[22.35, 50.9, 20.3],
            close_adj=[22.384567 * 1.01, 51.0 * 1.01, 20.4 * 1.01],
            vol_raw=[280_000.0, 2e6, 5e5],
            vol_adj=[280_000.0, 2e6, 5e5],
            dollar_vol_raw=[6.3e6, 1.03e8, 1.03e7],
            active_mask=[True, True, True],
        )
        assert list(r2["split_rebased_mask"]) == [False, False, False]
        assert np.allclose(r2["ret_1d_clean"], math.log(1.01), atol=1e-6)
        cum_lr = np.log(r2["close_clean_fp64"] / c0)
        assert np.allclose(cum_lr, [e + math.log(1.01) for e in expected_lr], atol=1e-6)


# ---------------------------------------------------------------------------
# T08: Causal 1-Day Bad-Tick & Decimal-Shift Guard (CLAR, INVA, SPCB + Real Persistent Crash)
# ---------------------------------------------------------------------------


def test_08_bad_tick_1d_guard_clar_inva_spcb_and_persistent_crash() -> None:
    # Assets: [CLAR, INVA, SPCB, PERSISTENT_TINY_DROP]
    s = san.DS2StreamingSanitizerV15(4)

    # Day 0: clean pre-event prices
    s.step_session(
        day_int=15438,
        open_adj=[9.20, 23.00, 144.0, 10.0],
        high_adj=[9.30, 23.20, 145.0, 10.2],
        low_adj=[9.10, 22.90, 143.5, 9.8],
        close_adj=[9.23, 23.07, 144.5, 10.0],
        vol_raw=[100_000.0, 500_000.0, 10_000.0, 50_000.0],
        vol_adj=[100_000.0, 500_000.0, 10_000.0, 50_000.0],
        dollar_vol_raw=[923_000.0, 11_535_000.0, 1_445_000.0, 500_000.0],
        active_mask=[True, True, True, True],
    )

    # Day 1: CLAR 0.0015, INVA 0.0085, SPCB 1-share $8.50, Asset 3 low-vol drop to $1.00
    r1 = s.step_session(
        day_int=15439,
        open_adj=[0.0015, 0.0095, 8.50, 1.00],
        high_adj=[0.0015, 0.0095, 8.50, 1.05],
        low_adj=[0.0015, 0.0085, 8.50, 0.95],
        close_adj=[0.0015, 0.0085, 8.50, 1.00],
        vol_raw=[5333.0, 700_000.0, 1.0, 50.0],
        vol_adj=[5333.0, 700_000.0, 1.0, 50.0],
        dollar_vol_raw=[7.9995, 5950.0, 8.50, 50.0],
        active_mask=[True, True, True, True],
    )
    assert list(r1["bad_tick_masked"]) == [True, True, True, True]
    assert list(r1["feature_valid_asof"]) == [False, False, False, False]
    assert s.telemetry.n_decimal_shifts_guarded == 2  # CLAR & INVA

    # Day 2: CLAR/INVA/SPCB rebound; Asset 3 stays at $1.00 (MUST NOT suppress twice!)
    r2 = s.step_session(
        day_int=15440,
        open_adj=[9.17, 22.27, 142.0, 1.00],
        high_adj=[9.20, 22.50, 145.0, 1.05],
        low_adj=[9.05, 20.90, 141.0, 0.95],
        close_adj=[9.07, 20.99, 143.0, 1.00],
        vol_raw=[126_641.0, 501_000.0, 12_000.0, 50.0],
        vol_adj=[126_641.0, 501_000.0, 12_000.0, 50.0],
        dollar_vol_raw=[1_148_633.88, 10_515_990.0, 1_716_000.0, 50.0],
        active_mask=[True, True, True, True],
    )
    assert list(r2["bad_tick_masked"]) == [False, False, False, False]
    assert list(r2["feature_valid_asof"]) == [True, True, True, True]
    # CLAR & INVA rebound is -1.75% / -9.45% (NOT +6,045x / +2,468x!)
    assert abs(float(r2["ret_1d_clean"][0]) - math.log(9.07 / 9.23)) < 1e-6
    assert abs(float(r2["ret_1d_clean"][1]) - math.log(20.99 / 23.07)) < 1e-6
    assert abs(float(r2["ret_1d_clean"][2]) - math.log(143.0 / 144.5)) < 1e-6
    # Asset 3 persistent drop IS accepted on day 2!
    assert abs(float(r2["ret_1d_clean"][3]) - math.log(1.0 / 10.0)) < 1e-6


# ---------------------------------------------------------------------------
# T09: 100% Bankruptcy Preservation Proof (Features AND Evaluation Targets)
# ---------------------------------------------------------------------------


def test_09_bankruptcy_100pct_preservation_features_and_targets() -> None:
    s = san.DS2StreamingSanitizerV15(3)
    s.step_session(
        day_int=16000,
        open_adj=[12.0, 8.0, 5.0],
        high_adj=[12.5, 8.2, 5.1],
        low_adj=[11.8, 7.8, 4.9],
        close_adj=[12.0, 8.0, 5.0],
        vol_raw=[2e6, 1e6, 5e5],
        vol_adj=[2e6, 1e6, 5e5],
        dollar_vol_raw=[2.4e7, 8e6, 2.5e6],
        active_mask=[True, True, True],
    )
    # Genuine violent bankruptcy crashes (-90%, -96%, -85%) with real liquidity & wide drop!
    r1 = s.step_session(
        day_int=16001,
        open_adj=[2.50, 0.80, 1.20],
        high_adj=[2.60, 0.90, 1.30],
        low_adj=[1.10, 0.25, 0.70],
        close_adj=[1.20, 0.32, 0.75],
        vol_raw=[40_000_000.0, 25_000_000.0, 5_000_000.0],
        vol_adj=[40_000_000.0, 25_000_000.0, 5_000_000.0],
        dollar_vol_raw=[4.8e7, 8.0e6, 3.75e6],
        active_mask=[True, True, True],
    )
    # ZERO false-positive bad-tick suppression, ZERO false-positive split rebasing!
    assert list(r1["bad_tick_masked"]) == [False, False, False]
    assert list(r1["split_rebased_mask"]) == [False, False, False]
    assert list(r1["feature_valid_asof"]) == [True, True, True]
    assert np.allclose(
        r1["ret_1d_clean"],
        [math.log(1.2 / 12.0), math.log(0.32 / 8.0), math.log(0.75 / 5.0)],
        atol=1e-6,
    )

    # Target sanitization MUST preserve bit 12 / terminal delisting even if traded_next=False!
    qf_bankrupt = np.array(
        [
            1 << san.QF_BIT_BANKRUPTCY_DELIST_PRESERVED,
            0,
            1 << san.QF_BIT_UNADJUSTED_SPLIT_CANDIDATE,
        ],
        dtype=np.uint16,
    )
    tv = s.sanitize_target_validity(
        day_int=16001,
        target_valid_mask=[True, True, True],
        traded_t=[True, True, True],
        traded_next=[False, False, True],
        quality_flags_t=qf_bankrupt,
        is_terminal_delist_t=[False, True, False],
    )
    # Asset 0 (bit 12) & Asset 1 (terminal_delist) preserved; Asset 2 (bit 10 split) scrubbed!
    assert list(tv) == [True, True, False]
    assert s.telemetry.n_bankruptcy_targets_preserved == 2


# ---------------------------------------------------------------------------
# T10: Flat 4-Way Bars, Stale Close Runs & >30d Calendar Gap Reset
# ---------------------------------------------------------------------------


def test_10_flat_bars_stale_runs_and_gap_reset() -> None:
    s = san.DS2StreamingSanitizerV15(2)
    for t in range(6):
        res = s.step_session(
            day_int=13140 + t,  # ends 2005-12-28 (before Reserve!)
            open_adj=[10.0, 20.0 + t],
            high_adj=[10.0, 20.5 + t],
            low_adj=[10.0, 19.5 + t],
            close_adj=[10.0, 20.0 + t],
            vol_raw=[1000.0, 10000.0],
            vol_adj=[1000.0, 10000.0],
            dollar_vol_raw=[10000.0, 200000.0],
            active_mask=[True, True],
        )
    # Asset 0 had 5 consecutive zero-return flat bars
    assert bool(res["is_flat_bar"][0]) is True
    assert float(res["clv_clean"][0]) == 0.0
    assert float(res["gk_var_clean"][0]) == 0.0
    assert float(res["parkinson_var_clean"][0]) == 0.0
    assert int(res["consec_eq_close_run"][0]) == 5
    assert math.isclose(float(res["stale_zero_ret_freq_21d"][0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(res["stale_zero_ret_freq_21d"][1]), 0.0, abs_tol=1e-6)

    # Jump cleanly across 2006-2009 Reserve to 2010-01-04 (day_int=14613) -> state MUST reset!
    res_post = s.step_session(
        day_int=14613,
        open_adj=[10.0, 50.0],
        high_adj=[10.0, 51.0],
        low_adj=[10.0, 49.0],
        close_adj=[10.0, 50.5],
        vol_raw=[1000.0, 10000.0],
        vol_adj=[1000.0, 10000.0],
        dollar_vol_raw=[10000.0, 505000.0],
        active_mask=[True, True],
    )
    assert s.telemetry.n_gap_resets == 1
    assert int(res_post["consec_eq_close_run"][0]) == 0
    assert float(res_post["ret_1d_clean"][1]) == 0.0  # no phantom 2005->2010 return!


# ---------------------------------------------------------------------------
# T11: DS1 8-Layer Cure (FM-8 Split, Monotonic RV, Slot Alignment, aid==0, Lagged CRSP)
# ---------------------------------------------------------------------------


def test_11_ds1_8layer_cure_fm8_split_monotonic_rv_and_aid0() -> None:
    ds1 = san.DS1StreamingSanitizerV15(market="US")
    # Mix single stocks (including aid == 0!) with CRSP portfolios (15400..15403)
    aids = np.array([0, 1, 2, 3, 4, 15400, 15401, 15402, 15403], dtype=np.int64)
    # Monotonic z(vol_21d) from -2.5 to +2.5 across the 5 stocks
    px = np.zeros((9, 7), dtype=np.float64)
    px[:5, 0] = [-2.0, -0.5, 0.0, 0.8, 3.0]  # ret_1d
    px[:5, 1] = [1.0, 0.2, -0.1, -0.5, -1.5]  # mom_5d
    px[:5, 2] = [0.5, 0.1, -0.2, 0.3, 1.2]  # mom_21d
    px[:5, 3] = [-1.0, 0.0, 0.5, 1.0, 2.0]  # mom_63d
    px[:5, 4] = [2.0, 1.0, 0.0, -1.0, -2.0]  # mom_252d
    px[:5, 5] = [-2.5, -1.0, 0.0, 1.2, 2.5]  # vol_21d (strictly increasing!)
    px[:5, 6] = [-1.0, -0.5, 0.0, 0.5, 1.0]  # vol_63d
    px[5:, 0] = [0.1, -0.2, 0.3, -0.4]
    px[5:, 5] = [-1.5, -0.2, 0.4, 1.8]

    r0 = ds1.sanitize_session(day_int=9000, asset_ids=aids, prices_7=px)
    sp = r0["single_stock"]
    cp = r0["crsp_portfolio"]

    # Hard FM-8 split + aid == 0 rescued
    assert sp["fm8_partition_id"] == san.FM8_DS1_US_SINGLE_STOCK
    assert cp["fm8_partition_id"] == san.FM8_DS1_US_CRSP_PORTFOLIO_68
    assert sp["n_assets"] == 5 and cp["n_assets"] == 4
    assert int(sp["asset_ids"][0]) == 0
    assert bool(sp["feature_valid_asof"][0]) is True
    assert ds1.telemetry.n_ds1_aid_zero_rescued == 1

    # Zero 50x collision & zero m21->m20 conflation: slots [0..6], [9], [11..15] == 0.0!
    assert np.all(sp["prices_16"][:, :7] == 0.0)
    assert np.all(sp["prices_16"][:, 9] == 0.0)
    assert np.all(sp["prices_16"][:, 11:] == 0.0)
    assert list(np.flatnonzero(sp["era_feature_mask_16"] > 0.5)) == [7, 8, 10]
    assert sp["ds1_blom_7"].shape == (5, 7)
    assert sp["ds1_ext_4"].shape == (5, 4)

    # Strictly monotonic vol rank proxy (curing V-shaped `|z|` inversion!)
    rv = sp["vol_rank_proxy_mono"]
    assert np.all(np.diff(rv) > 0.0)

    # Fabricated SSL range targets disabled & beta-hedged market-mode guard active
    assert int(np.sum(sp["ssl_next_range_valid_mask"])) == 0
    assert r0["target_is_beta_hedged"] is True
    assert r0["allow_market_mode_fit"] is False
    # Day 0 lagged CRSP basis has zero day-0 leakage (valid is all False on first day!)
    assert not np.any(r0["crsp_lagged_factor_valid"])

    # Partition isolation proof: mutating CRSP rows by 100x causes 0-ULP change in single_stock!
    ds1_alt = san.DS1StreamingSanitizerV15(market="US")
    px_alt = px.copy()
    px_alt[5:] = 999.0
    r0_alt = ds1_alt.sanitize_session(day_int=9000, asset_ids=aids, prices_7=px_alt)
    _assert_bitwise_equal(sp["prices_16"], r0_alt["single_stock"]["prices_16"])
    _assert_bitwise_equal(sp["ds1_ext_4"], r0_alt["single_stock"]["ds1_ext_4"])

    # Day 1 lagged CRSP basis now carries strictly Day 0's CRSP returns!
    r1 = ds1.sanitize_session(day_int=9001, asset_ids=aids, prices_7=px * 2.0)
    assert bool(r1["crsp_lagged_factor_valid"][0]) is True
    assert math.isclose(float(r1["crsp_lagged_factor_basis"][0]), 0.1, abs_tol=1e-6)

    # Duplicate asset_ids rejected fail-closed
    with pytest.raises(san.SanitizerInvarianceError, match="DUPLICATE_DS1_ASSET_IDS"):
        ds1.sanitize_session(
            day_int=9002,
            asset_ids=np.array([1, 1, 2], dtype=np.int64),
            prices_7=np.zeros((3, 7)),
        )


# ---------------------------------------------------------------------------
# T12: DS1 Saturday dt_cal, 4-Era Stratification & SplitMix64 Subsampling
# ---------------------------------------------------------------------------


def test_12_ds1_saturday_dt_4era_stratification_and_subsample() -> None:
    # 1929-10-26 was a Saturday (`1929-10-26` -> epoch_day = -14677)
    sat_day = san.iso_date_to_epoch_day("1929-10-26")
    ds1 = san.DS1StreamingSanitizerV15(market="US")
    aids = np.array([15400, 15401, 15402], dtype=np.int64)
    res = ds1.sanitize_session(day_int=sat_day, asset_ids=aids, prices_7=np.zeros((3, 7)))
    assert res["is_saturday"] is True
    assert 285.0 <= res["n_yr_causal"] <= 310.0
    assert ds1.telemetry.n_ds1_saturday_sessions == 1

    # 4-era stratified selection across 1926-1999 keeps >= 20% from EVERY era!
    e0 = np.arange(-15000, -14500, dtype=np.int64)  # 1926-52
    e1 = np.arange(-5000, -4500, dtype=np.int64)  # 1953-61
    e2 = np.arange(0, 1000, dtype=np.int64)  # 1962-91
    e3 = np.arange(8500, 10500, dtype=np.int64)  # 1992-99
    all_days = np.concatenate([e0, e1, e2, e3])
    sel = san.select_ds1_era_stratified_indices(all_days, max_sessions=400)
    sel_days = all_days[sel]
    assert sel.size == 400
    assert np.count_nonzero(sel_days <= -6210) == 100
    assert np.count_nonzero((sel_days > -6210) & (sel_days <= -2923)) == 100
    assert np.count_nonzero((sel_days > -2923) & (sel_days <= 8034)) == 100
    assert np.count_nonzero(sel_days > 8034) == 100

    # Balanced 0.20 / 0.40 / 0.40 curriculum weights sum to 1.0
    w = san.compute_ds1_era_weights(all_days)
    assert math.isclose(float(np.sum(w)), 1.0, rel_tol=1e-5)
    assert math.isclose(float(np.sum(w[all_days <= -2923])), 0.20, rel_tol=1e-5)
    assert math.isclose(
        float(np.sum(w[(all_days > -2923) & (all_days <= 8034)])), 0.40, rel_tol=1e-5
    )
    assert math.isclose(float(np.sum(w[all_days > 8034])), 0.40, rel_tol=1e-5)

    # Deterministic epoch-rotating subsampling covers full universe across epochs
    big_aids = np.arange(1000, dtype=np.int64)
    s_ep0 = san.deterministic_ds1_subsample(big_aids, 100, epoch=0)
    s_ep0_repeat = san.deterministic_ds1_subsample(big_aids, 100, epoch=0)
    s_ep1 = san.deterministic_ds1_subsample(big_aids, 100, epoch=1)
    _assert_bitwise_equal(s_ep0, s_ep0_repeat)
    assert not np.array_equal(s_ep0, s_ep1)
    assert int(np.max(s_ep0)) > 500  # NOT stuck in [0..99] prefix!


# ---------------------------------------------------------------------------
# T13: Tier-(a) US 3-Bucket Exchange Repair & FINRA RegSHO Causal PIT
# ---------------------------------------------------------------------------


def test_13_tier_a_us_3bucket_exchange_and_finra_regsho_pit() -> None:
    buckets = san.map_us_exchange_3bucket(
        ["NYSE", "AMEX", "NYSE_ARCA", "NASDAQ", "NASDAQ_GS", "OTC", "UNKNOWN", None]
    )
    assert list(buckets) == [
        san.US_EXCH_NYSE_AMEX_LISTED,
        san.US_EXCH_NYSE_AMEX_LISTED,  # AMEX merged into NYSE_AMEX_LISTED!
        san.US_EXCH_NYSE_AMEX_LISTED,
        san.US_EXCH_NASDAQ_LISTED,
        san.US_EXCH_NASDAQ_LISTED,
        san.US_EXCH_UNKNOWN_OR_OTC,
        san.US_EXCH_UNKNOWN_OR_OTC,
        san.US_EXCH_UNKNOWN_OR_OTC,
    ]

    # FINRA RegSHO strict PIT + era gate + causal abnormal short ratio
    finra = san.USFinraRegSHOCausalState(3)
    # Pre-2018-08-01 -> era_has_finra_regsho == 0.0, 0 matched
    r_pre = finra.step_session(
        day_int=san.US_FINRA_REGSHO_START_EPOCH_DAY - 1,
        decision_ts_ns=2000,
        short_vol=[500.0, 300.0, 100.0],
        short_exempt_vol=[10.0, 5.0, 0.0],
        total_vol=[1000.0, 1000.0, 1000.0],
        avail_ts_ns=[1000, 1000, 1000],
        obs_mask=[True, True, True],
    )
    assert r_pre["era_has_finra_regsho"] == 0.0
    assert r_pre["n_matched"] == 0

    # Day >= 17744: Asset 2 has future avail_ts_ns > decision_ts_ns -> MUST BE MASKED!
    r1 = finra.step_session(
        day_int=san.US_FINRA_REGSHO_START_EPOCH_DAY,
        decision_ts_ns=2000,
        short_vol=[500.0, 200.0, 900.0],
        short_exempt_vol=[50.0, 10.0, 100.0],
        total_vol=[1000.0, 1000.0, 1000.0],
        avail_ts_ns=[1500, 2000, 2001],  # Asset 2 future!
        obs_mask=[True, True, True],
    )
    assert r1["era_has_finra_regsho"] == 1.0
    assert list(r1["pit_valid_mask"]) == [True, True, False]
    assert math.isclose(float(r1["short_ratio"][0]), 0.50, abs_tol=1e-6)
    assert float(r1["short_ratio"][2]) == 0.0

    # Day 2: short ratio spikes 0.50 -> 0.80 -> positive abnormal short ratio +0.30!
    r2 = finra.step_session(
        day_int=san.US_FINRA_REGSHO_START_EPOCH_DAY + 1,
        decision_ts_ns=3000,
        short_vol=[800.0, 200.0, 400.0],
        short_exempt_vol=[40.0, 10.0, 20.0],
        total_vol=[1000.0, 1000.0, 1000.0],
        avail_ts_ns=[2500, 2500, 2500],
        obs_mask=[True, True, True],
    )
    assert math.isclose(float(r2["abn_short_ratio"][0]), 0.30, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# T14: Tier-(a) CN 6-Digit Board/Limit, Statutory-Only QuantMind, BaoStock + Eastmoney PIT
# ---------------------------------------------------------------------------


def test_14_tier_a_cn_board_limit_statutory_qm_and_pit_eastmoney() -> None:
    tickers = ["600519.SS", "689009.SS", "000001.SZ", "302132.SZ"]
    # Before 2020-08-24 (18498): ChiNext (302132.SZ) is +/-10%, STAR (689009.SS) is +/-20%
    b_pre, lim_pre = san.classify_cn_board_and_limit(
        tickers, day_int=san.CN_CHINEXT_20PCT_EPOCH_DAY - 1
    )
    assert list(b_pre) == [
        san.CN_BOARD_SSE_MAIN_10PCT,
        san.CN_BOARD_SSE_STAR_20PCT,
        san.CN_BOARD_SZSE_MAIN_10PCT,
        san.CN_BOARD_SZSE_CHINEXT_20PCT,
    ]
    assert np.allclose(lim_pre, [0.10, 0.20, 0.10, 0.10], atol=1e-6)

    # On/after 2020-08-24 (18498): ChiNext switches causally to +/-20%!
    _, lim_post = san.classify_cn_board_and_limit(tickers, day_int=san.CN_CHINEXT_20PCT_EPOCH_DAY)
    assert np.allclose(lim_post, [0.10, 0.20, 0.10, 0.20], atol=1e-6)

    # Pre-1996-12-16 DS1-CN: uncapped (0.0)
    _, lim_ds1 = san.classify_cn_board_and_limit(
        ["600519.SS", "000001.SZ"], day_int=san.CN_DS1_10PCT_LIMIT_EPOCH_DAY - 1
    )
    assert np.allclose(lim_ds1, [0.0, 0.0])

    # CN Statutory-Only QuantMind: banned broker channels have ZERO effect on output!
    qm_a = san.CNStatutoryQuantMindState(4)
    qm_b = san.CNStatutoryQuantMindState(4)
    base_ch = {
        "raw_qm_filing_8k_disclosure_intensity": [1.0, 0.0, 2.0, 0.0],
        "raw_qm_earnings_surprise_intensity": [0.0, 1.0, 0.0, 0.0],
    }
    poison_ch = {
        **base_ch,
        "raw_qm_earnings_surprise_signed": [999.0, -999.0, 500.0, 100.0],
        "raw_qm_net_materiality_sentiment": [-50.0, 50.0, 10.0, -10.0],
        "raw_qm_decay_sentiment_5d": [100.0, 100.0, 100.0, 100.0],
    }
    ra = qm_a.step_session(day_int=15000, channel_arrays=base_ch)
    rb = qm_b.step_session(day_int=15000, channel_arrays=poison_ch)
    assert rb["n_banned_channels_zeroed"] == 3
    _assert_bitwise_equal(ra["statutory_raw_4"], rb["statutory_raw_4"])  # type: ignore[arg-type]
    _assert_bitwise_equal(ra["statutory_carry_5d_4"], rb["statutory_carry_5d_4"])  # type: ignore[arg-type]
    _assert_bitwise_equal(ra["statutory_carry_21d_4"], rb["statutory_carry_21d_4"])  # type: ignore[arg-type]

    # CN BaoStock PIT + Eastmoney PIT: blocks post-event columns & future avail_ts_ns
    with pytest.raises(san.SanitizerSealBreachError, match="EASTMONEY_POST_EVENT_COL_LEAK"):
        san.sanitize_cn_pit_fundamentals_and_eastmoney(
            day_int=16000,
            decision_ts_ns=5000,
            pit_5_baostock={},
            active_mask=[True, True],
            eastmoney_columns=["SECUCODE", "REPURPROGRESS"],
        )
    cn_pit = san.sanitize_cn_pit_fundamentals_and_eastmoney(
        day_int=16000,
        decision_ts_ns=5000,
        pit_5_baostock={"bp": [0.5, 1.0, 2.0, 4.0], "ep": [0.02, 0.05, 0.08, 0.12]},
        active_mask=[True, True, True, True],
        eastmoney_columns=["SECUCODE", "FREE_SHARES", "avail_ts_ns"],
        eastmoney_avail_ts_ns=[4000, 5000, 5001, 4500],  # idx 2 future -> masked!
        free_float_shares_pit=[1e8, 2e8, 3e8, 4e8],
        close_raw=[10.0, 20.0, 30.0, 40.0],
        vol_raw=[1e6, 2e6, 3e6, 4e6],
    )
    assert list(cn_pit["em_pit_valid"]) == [True, True, False, True]
    assert float(cn_pit["float_turnover"][2]) == 0.0
    assert math.isclose(float(cn_pit["float_turnover"][0]), 0.01, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# T15: Tier-(a) CRYPTO 431/431 & Market Intraday Checkpoints
# ---------------------------------------------------------------------------


def test_15_tier_a_crypto_and_market_intraday_checkpoints() -> None:
    types = san.classify_crypto_spot_vs_perp(["BTCUSDT", "ETHUSDT_PERP", "SOL-PERP", "LUNAUSDT"])
    assert list(types) == [
        san.CRYPTO_TYPE_SPOT,
        san.CRYPTO_TYPE_PERP,
        san.CRYPTO_TYPE_PERP,
        san.CRYPTO_TYPE_SPOT,
    ]
    # Raw CRYPTO blocks allowed; future funding_agg masked!
    c_res = san.sanitize_crypto_tier_a_session(
        day_int=18500,
        decision_ts_ns=10_000,
        raw_block_features=np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]),
        raw_block_mask=np.ones((4, 2), dtype=bool),
        source_paths=["blocks/CRYPTO/intraday_10tf_v2/features.npy"],
        funding_agg_avail_ts_ns=10_001,  # future!
        funding_agg_values={"mean_funding_rate": 0.0005},
    )
    assert c_res["funding_agg_valid"] is False
    assert np.all(c_res["funding_agg_vec"] == 0.0)
    assert np.all(np.diff(c_res["blom_features"][:, 0]) > 0.0)

    # Market intraday checkpoint PIT gate
    ck_future = san.sanitize_market_intraday_checkpoint(
        session_epoch_day=18000,
        checkpoint_avail_ts_ns=2001,
        decision_ts_ns=2000,
        checkpoint_values={"prefix_ofi_1m": 0.5, "prefix_dollar_vol": 1e9},
    )
    assert ck_future["pit_valid"] is False
    assert np.all(ck_future["checkpoint_vec"] == 0.0)

    ck_ok = san.sanitize_market_intraday_checkpoint(
        session_epoch_day=18000,
        checkpoint_avail_ts_ns=2000,
        decision_ts_ns=2000,
        checkpoint_values={"prefix_ofi_1m": 0.5, "prefix_dollar_vol": 1e9},
    )
    assert ck_ok["pit_valid"] is True
    assert math.isclose(float(ck_ok["checkpoint_vec"][2]), 0.5, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# T16: N = 15,300 Memory Budget (<= 25 MiB) & Strict RFC-8259 JSONL Export
# ---------------------------------------------------------------------------


def test_16_scale_memory_lte_25mib_n15300_and_jsonl_telemetry(tmp_path: Path) -> None:
    n = 15_300
    s = san.DS2StreamingSanitizerV15(n, keep_session_logs=True)
    state_mib = s.state_nbytes() / (1024.0 * 1024.0)
    assert state_mib <= 25.0, f"Streaming state {state_mib:.2f} MiB > 25 MiB cap!"

    rng = np.random.default_rng(7)
    o = rng.uniform(5.0, 200.0, size=(n,))
    c = o * rng.uniform(0.98, 1.02, size=(n,))
    h = np.maximum(o, c) * 1.01
    lo = np.minimum(o, c) * 0.99
    vr = rng.uniform(1e4, 1e6, size=(n,))
    dv = c * vr
    act = rng.random(size=(n,)) > 0.4

    t0 = time.perf_counter()
    for step in range(5):
        s.step_session(
            day_int=16500 + step,
            open_adj=o,
            high_adj=h,
            low_adj=lo,
            close_adj=c,
            vol_raw=vr,
            vol_adj=vr,
            dollar_vol_raw=dv,
            active_mask=act,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert elapsed_ms < 250.0  # comfortably O(N) on single-threaded CPU

    jsonl_path = tmp_path / "sanitizer_audit.jsonl"
    digest = s.telemetry.export_jsonl(jsonl_path)
    assert len(digest) == 64
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6  # 5 sessions + 1 summary
    parsed = [json.loads(ln) for ln in lines]
    assert parsed[-1]["summary"]["sessions_processed"] == 5


# ---------------------------------------------------------------------------
# T17: Live Sealed Mode-A Disk Overlays Read-Only Verification (WSL2)
# ---------------------------------------------------------------------------


def test_17_live_sealed_modea_overlays_readonly_witnesses() -> None:
    sealed_root = Path("/home/gonzalo/mars-titan/data/dataset_v15_purified_sealed")
    if not sealed_root.exists():
        pytest.skip("Sealed Mode-A dataset root not mounted in this environment")

    # B3: Unsplit legacy monolithic Mode-A files fail closed under default strict mode!
    with pytest.raises(san.SanitizerSealBreachError, match="UNAUTHORIZED_OVERLAY_PARTITION"):
        san.load_us_modea_overlays(sealed_root, max_allowed_epoch_day=san.DEV_END_EPOCH_DAY)

    # Explicit Arrow DNF partition filter loads authorized rows without hashing unauthorized bytes!
    ov = san.load_us_modea_overlays(
        sealed_root,
        max_allowed_epoch_day=san.DEV_END_EPOCH_DAY,
        enforce_discovery_seal=True,
        forbid_reserve=True,
        allow_mixed_horizon_partition_filter=True,
    )
    # Zero Reserve / EVAL / Mode-B keys may EVER enter memory!
    for key_set in (
        ov.vol_repairs.keys(),
        ov.brk_backfills.keys(),
        ov.untraded_vol_repairs,
        ov.seam_2000_quarantines,
        ov.stale_close_quarantines,
    ):
        for d_i, _ in key_set:
            assert d_i <= san.DEV_END_EPOCH_DAY
            assert not (san.RESERVE_START_EPOCH_DAY <= d_i <= san.RESERVE_END_EPOCH_DAY)

    # Confirm all 5 real Mode-A witness keys loaded cleanly & total memory <= 25 MiB!
    assert (san.iso_date_to_epoch_day("2011-04-26"), 7585) in ov.vol_repairs  # FEP $88.99B
    assert (san.iso_date_to_epoch_day("2010-02-01"), 5508) in ov.vol_repairs  # BRK-B $99.02B
    assert (san.iso_date_to_epoch_day("2018-03-28"), 5507) in ov.brk_backfills  # BRK-A backfill
    assert (san.iso_date_to_epoch_day("2014-12-12"), 6782) in ov.untraded_vol_repairs  # DMAR
    assert (san.iso_date_to_epoch_day("2000-01-03"), 6337) in ov.seam_2000_quarantines  # CRRS
    assert len(ov.stale_close_quarantines) >= 150_000
    assert len(ov.combined_provenance_sha256()) == 64
    ds2_live = san.DS2StreamingSanitizerV15(15_300, overlays=ov)
    assert ds2_live.state_nbytes() / (1024.0 * 1024.0) <= 25.0

    # Reconciled CRSP_PORTFOLIO_1926 registry directly from asset_uid_master_map.parquet
    crsp_ids = san.load_ds1_crsp_portfolio_ids_from_master_map(sealed_root)
    assert len(crsp_ids) == 68
    assert min(crsp_ids) == 15400 and max(crsp_ids) == 15467


# ---------------------------------------------------------------------------
# T18: AST Hygiene — Zero Bare Asserts & Zero Top-Level Torch
# ---------------------------------------------------------------------------


def test_18_ast_hygiene_zero_bare_asserts_zero_top_level_torch() -> None:
    mod_path = Path(san.__file__)
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert statements at lines: {bare_asserts}"

    top_torch = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    top_torch.append(node.lineno)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "torch" or node.module.startswith("torch."))
        ):
            top_torch.append(node.lineno)
    assert top_torch == [], f"Found top-level torch imports at lines: {top_torch}"


# ---------------------------------------------------------------------------
# T19..T24: Round-2 Triple-Gate Adversarial Kill-Tests (Neon #832 + Carbon #818 + Astra #831)
# ---------------------------------------------------------------------------


def test_19_san_n01_unconditional_source_allowlist_and_cninfo_derived_id() -> None:
    """SAN-N01: Unconditional bans run BEFORE any CRYPTO raw-block exemption."""
    adversarial_bypasses = [
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/mode_b/features.npy"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/scaler.train.json"),
        ("US", "us_sector_taxonomy_4213.parquet"),
        ("CN", "cn_sector_taxonomy_810.parquet"),
        ("US", "wave2_overlays/repairs/us_modeB2024.parquet"),
    ]
    for mkt, path in adversarial_bypasses:
        with pytest.raises(san.SanitizerSealBreachError):
            san.validate_source_path_allowlist(path, market=mkt)

    # Derived CNINFO statutory rescue registers cleanly under non-quantmind ID (#818 §2.2)
    ok = san.validate_source_path_allowlist(san.CN_STATUTORY_DERIVED_SOURCE_NAME, market="CN")
    assert ok == "cninfo_statutory_4ch_inv85_verified"
    qm = san.CNStatutoryQuantMindState(2)
    r = qm.step_session(day_int=15000, channel_arrays={})
    assert r["derived_source_id"] == san.CN_STATUTORY_DERIVED_SOURCE_NAME


def test_20_san_n02_carbon_guard_san01_bit12_bad_tick_hold_and_flat_bar_no_gap() -> None:
    """SAN-N02 + Carbon GUARD-SAN-01 + Astra flat-bar zero-gap-double-count."""
    # Assets:
    # 0: bit-12 Ch-11 -90% gap ($10 -> $1.00/$1.02, $5.1M DV) under opt-in heuristic rebase
    # 1: bit-12 bankruptcy to $0.01 ($0.50 DV)
    # 2: High-turnover $500k overnight collapse to $0.012 WITHOUT bit-12 (GUARD-SAN-01)
    # 3: Genuine decimal-shift bad tick ($10 -> $0.0015, $8 DV) -> close_clean HELD at $10!
    # 4: Flat bar with +10% overnight gap ($10 -> O=H=L=C=$11) -> PK/GK == 0.0 (no gap!)
    cfg = san.SanitizerConfig(enable_heuristic_ohlcv_split_rebase=True)
    s = san.DS2StreamingSanitizerV15(5, config=cfg)
    s.step_session(
        day_int=16000,
        open_adj=[10.0, 10.0, 10.0, 10.0, 10.0],
        high_adj=[10.2, 10.2, 10.2, 10.2, 10.2],
        low_adj=[9.8, 9.8, 9.8, 9.8, 9.8],
        close_adj=[10.0, 10.0, 10.0, 10.0, 10.0],
        vol_raw=[1e6, 1e6, 1e6, 1e6, 1e6],
        vol_adj=[1e6, 1e6, 1e6, 1e6, 1e6],
        dollar_vol_raw=[1e7, 1e7, 1e7, 1e7, 1e7],
        active_mask=[True] * 5,
    )
    b12 = np.uint16(1 << san.QF_BIT_BANKRUPTCY_DELIST_PRESERVED)
    r1 = s.step_session(
        day_int=16001,
        open_adj=[1.00, 0.01, 0.012, 0.0015, 11.0],
        high_adj=[1.05, 0.01, 0.013, 0.0015, 11.0],
        low_adj=[0.99, 0.01, 0.011, 0.0015, 11.0],
        close_adj=[1.02, 0.01, 0.012, 0.0015, 11.0],
        vol_raw=[5e6, 50.0, 4.2e7, 5333.0, 1e5],
        vol_adj=[5e6, 50.0, 4.2e7, 5333.0, 1e5],
        dollar_vol_raw=[5.1e6, 0.50, 504_000.0, 8.0, 1.1e6],
        active_mask=[True] * 5,
        quality_flags_u16=[b12, b12, 0, 0, 0],
    )
    # Asset 0 & 1 (bit 12): 100% preserved (NO rebase, NO bad-tick suppression!)
    assert bool(r1["split_rebased_mask"][0]) is False
    assert bool(r1["bad_tick_masked"][0]) is False
    assert abs(float(r1["ret_1d_clean"][0]) - math.log(1.02 / 10.0)) < 1e-6
    assert bool(r1["bad_tick_masked"][1]) is False
    assert abs(float(r1["ret_1d_clean"][1]) - math.log(0.01 / 10.0)) < 1e-6

    # Asset 2 (GUARD-SAN-01): $504k high-turnover Ch-11 collapse NOT falsely masked!
    assert bool(r1["bad_tick_masked"][2]) is False
    assert abs(float(r1["ret_1d_clean"][2]) - math.log(0.012 / 10.0)) < 1e-6

    # Asset 3 (genuine bad tick): close_clean HELD at $10.0, DV/vol_surprise ZEROED!
    assert bool(r1["bad_tick_masked"][3]) is True
    assert bool(r1["feature_valid_asof"][3]) is False
    assert float(r1["close_clean"][3]) == 10.0
    assert float(r1["open_clean"][3]) == 10.0
    assert float(r1["dv_clean"][3]) == 0.0
    assert float(r1["vol_surprise_clean"][3]) == 0.0

    # Asset 4 (flat bar with +10% overnight gap): CLV=0, PK=GK=0 (ZERO overnight-gap double-count!)
    assert bool(r1["is_flat_bar"][4]) is True
    assert bool(r1["intraday_range_valid"][4]) is False
    assert float(r1["clv_clean"][4]) == 0.0
    assert float(r1["parkinson_var_clean"][4]) == 0.0
    assert float(r1["gk_var_clean"][4]) == 0.0


def test_21_san_n03_scalar_str_and_empty_cn_codes() -> None:
    """SAN-N03: Scalar str rejected in all 3 classifiers; empty/non-CN codes rejected."""
    with pytest.raises(TypeError):
        san.map_us_exchange_3bucket("AMEX")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        san.classify_cn_board_and_limit("600519.SS", day_int=18000)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        san.classify_crypto_spot_vs_perp("ETHUSDT_PERP")  # type: ignore[arg-type]

    for bad_tk in ("", "AAPL", "1234567", ".SS"):
        with pytest.raises(san.SanitizerInvarianceError, match="UNRECOGNIZED_CN_6DIGIT_CODE"):
            san.classify_cn_board_and_limit([bad_tk], day_int=18000)


def test_22_san_n04_ds1_gap_reset_and_nan_blom_isolation() -> None:
    """SAN-N04: >30d DS1 gap resets CRSP carry; NaN in prices_7 never injects fake median 0.0."""
    ds1 = san.DS1StreamingSanitizerV15(market="US")
    aids = np.array([1, 2, 3, 4, 15400], dtype=np.int64)
    px0 = np.array(
        [
            [-2.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [2.5, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
            [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    ds1.sanitize_session(day_int=-14677, asset_ids=aids, prices_7=px0)

    # Jump 35 years to 1965 (day_int=-1800): CRSP carry MUST be reset (all False)!
    px1 = px0.copy()
    px1[1, 0] = np.nan  # NaN row must get fva=False and 0.0 without shifting finite peers!
    r_jump = ds1.sanitize_session(day_int=-1800, asset_ids=aids, prices_7=px1)
    assert not np.any(r_jump["crsp_lagged_factor_valid"])
    sp = r_jump["single_stock"]
    assert list(sp["feature_valid_asof"]) == [True, False, True, True]
    assert float(sp["prices_16"][1, 7]) == 0.0

    # Compare finite peers [0, 2, 3] against clean 3-asset call with NaN row removed -> 0-ULP!
    ds1_clean = san.DS1StreamingSanitizerV15(market="US")
    r_clean = ds1_clean.sanitize_session(
        day_int=-1800, asset_ids=np.array([1, 3, 4], dtype=np.int64), prices_7=px0[[0, 2, 3]]
    )
    _assert_bitwise_equal(sp["prices_16"][[0, 2, 3], 7], r_clean["single_stock"]["prices_16"][:, 7])


def test_23_san_n05_n06_strict_bool_int_days_and_atomic_errors() -> None:
    """SAN-N05 & SAN-N06: NaN/float bool masks & non-int days rejected; failed calls stay atomic."""
    with pytest.raises(san.SanitizerSealBreachError, match="NON_INTEGER_EPOCH_DAYS"):
        san.validate_epoch_days_array_seal(np.array([True, False]))
    with pytest.raises(san.SanitizerSealBreachError, match="NON_INTEGER_EPOCH_DAYS"):
        san.validate_epoch_days_array_seal(np.array([15000.5, 15001.5]))

    # DS2 NaN in active_mask rejected AND _last_day_int remains unmutated (retry succeeds!)
    ds2 = san.DS2StreamingSanitizerV15(2)
    with pytest.raises(ValueError, match="INVALID_BOOL_MASK"):
        ds2.step_session(
            day_int=16000,
            open_adj=[10.0, 20.0],
            high_adj=[11.0, 21.0],
            low_adj=[9.0, 19.0],
            close_adj=[10.5, 20.5],
            vol_raw=[1e4, 1e4],
            vol_adj=[1e4, 1e4],
            dollar_vol_raw=[1e5, 2e5],
            active_mask=np.array([np.nan, 1.0]),
        )
    # Retry same day_int=16000 with valid mask MUST succeed (atomic rollback!)
    ok_ds2 = ds2.step_session(
        day_int=16000,
        open_adj=[10.0, 20.0],
        high_adj=[11.0, 21.0],
        low_adj=[9.0, 19.0],
        close_adj=[10.5, 20.5],
        vol_raw=[1e4, 1e4],
        vol_adj=[1e4, 1e4],
        dollar_vol_raw=[1e5, 2e5],
        active_mask=[True, True],
    )
    assert ok_ds2["day_int"] == 16000

    # FINRA & CN-QM & DS1 atomicity on length mismatch -> retrying same day_int succeeds!
    finra = san.USFinraRegSHOCausalState(3)
    with pytest.raises(ValueError):
        finra.step_session(
            day_int=18000,
            decision_ts_ns=2000,
            short_vol=[100.0, 200.0],  # wrong len!
            short_exempt_vol=[0.0, 0.0, 0.0],
            total_vol=[1000.0, 1000.0, 1000.0],
            avail_ts_ns=[1000, 1000, 1000],
            obs_mask=[True, True, True],
        )
    ok_f = finra.step_session(
        day_int=18000,
        decision_ts_ns=2000,
        short_vol=[100.0, 200.0, 300.0],
        short_exempt_vol=[0.0, 0.0, 0.0],
        total_vol=[1000.0, 1000.0, 1000.0],
        avail_ts_ns=[1000, 1000, 1000],
        obs_mask=[True, True, True],
    )
    assert ok_f["day_int"] == 18000

    qm = san.CNStatutoryQuantMindState(3)
    with pytest.raises(ValueError):
        qm.step_session(
            day_int=18000, channel_arrays={"raw_qm_filing_8k_disclosure_intensity": [1.0, 2.0]}
        )
    ok_qm = qm.step_session(
        day_int=18000, channel_arrays={"raw_qm_filing_8k_disclosure_intensity": [1.0, 2.0, 0.0]}
    )
    assert ok_qm["day_int"] == 18000


def test_24_astra_schema_reset_inv85_and_cond_mag_eval_and_modality_receipt() -> None:
    """Astra Turn-03: 4d DS1->DS2 schema reset, INV-85a AND, |X| AUC, eval targets, receipt."""
    # 1) Explicit DS1 -> DS2 schema-boundary reset across 4-day gap (1999-12-30 -> 2000-01-03!)
    s = san.DS2StreamingSanitizerV15(2)
    s.step_session(
        day_int=san.iso_date_to_epoch_day("1999-12-30"),
        open_adj=[10.0, 20.0],
        high_adj=[10.5, 20.5],
        low_adj=[9.5, 19.5],
        close_adj=[10.0, 20.0],
        vol_raw=[1e5, 1e5],
        vol_adj=[1e5, 1e5],
        dollar_vol_raw=[1e6, 2e6],
        active_mask=[True, True],
        source_schema_tag="DS1_US",
    )
    r_seam = s.step_session(
        day_int=san.iso_date_to_epoch_day("2000-01-03"),  # only 4 days later!
        open_adj=[50.0, 40.0],
        high_adj=[51.0, 41.0],
        low_adj=[49.0, 39.0],
        close_adj=[50.0, 40.0],
        vol_raw=[1e5, 1e5],
        vol_adj=[1e5, 1e5],
        dollar_vol_raw=[5e6, 4e6],
        active_mask=[True, True],
        source_schema_tag="DS2_US",
    )
    assert r_seam["schema_reset"] is True
    assert s.telemetry.n_schema_resets == 1
    assert np.all(r_seam["ret_1d_clean"] == 0.0)  # zero cross-schema seam return!

    # 2) Canonical INV-85a enforces AND (cov_ratio=0.50 & gap=0.02 MUST FAIL!)
    is_base = np.array([True] * 50 + [False] * 50, dtype=bool)
    obs_sparse = np.zeros((1, 100), dtype=bool)
    obs_sparse[0, :2] = True  # BASE 4%
    obs_sparse[0, 50:51] = True  # DELISTED 2% -> gap=0.02 <= 0.05, cov_ratio=0.50 < 0.80!
    cmh = san.compute_cmh_symmetry_audit(obs_sparse, is_base)
    assert cmh["cmh_gap"] <= 0.05 and cmh["cmh_cov_ratio"] == 0.5
    assert cmh["pass_inv85_r2"] is False

    # 3) Conditional |X| magnitude audit catches {-2,+2} vs {-3,+3} ternary amplitude leak!
    vals = np.zeros((2, 100), dtype=np.float64)
    vals[0, :50] = 2.0
    vals[1, :50] = -2.0
    vals[0, 50:] = 3.0
    vals[1, 50:] = -3.0
    mag = san.compute_conditional_magnitude_audit(vals, np.ones((2, 100), dtype=bool), is_base)
    assert mag["cond_mag_auc"] == 1.0
    assert mag["pass_cond_mag_audit"] is False

    # 4) B10: Mandatory modality_receipt blocks dev-only FINRA & requires real PIT train obs!
    with pytest.raises(san.SanitizerInvarianceError, match="MODALITY_ZERO_TRAIN_GRADIENT_SUPPORT"):
        san.USFinraRegSHOCausalState(4, require_train_gradient_support=True)
    with pytest.raises(san.SanitizerSealBreachError, match="FINRA_TRAIN_END_EXCEEDS_TRAIN_CAP"):
        san.USFinraRegSHOCausalState(
            4, era_start_epoch_day=17744, train_end_epoch_day=san.DEV_END_EPOCH_DAY
        )
    finra_bf = san.USFinraRegSHOCausalState(
        4, era_start_epoch_day=14610, require_train_gradient_support=True
    )
    # Declaring era_start=14610 alone MUST start rejected (0 PIT train observations yet!)
    assert finra_bf.modality_receipt()["admitted_for_sft"] is False
    with pytest.raises(san.SanitizerInvarianceError, match="MODALITY_ZERO_TRAIN_GRADIENT_SUPPORT"):
        finra_bf.step_session(
            day_int=17500,
            decision_ts_ns=2000,
            short_vol=[100.0, 100.0, 100.0, 100.0],
            short_exempt_vol=[0.0, 0.0, 0.0, 0.0],
            total_vol=[1000.0, 1000.0, 1000.0, 1000.0],
            avail_ts_ns=[1000, 1000, 1000, 1000],
            obs_mask=[True, True, True, True],
        )
    # Observing real PIT-valid train data (<= 17149) flips receipt to admitted_for_sft=True!
    r_tr = finra_bf.step_session(
        day_int=15000,
        decision_ts_ns=2000,
        short_vol=[300.0, 200.0, 100.0, 400.0],
        short_exempt_vol=[10.0, 0.0, 0.0, 5.0],
        total_vol=[1000.0, 1000.0, 1000.0, 1000.0],
        avail_ts_ns=[1500, 1500, 1500, 1500],
        obs_mask=[True, True, True, True],
    )
    assert r_tr["modality_receipt"]["admitted_for_sft"] is True
    assert r_tr["modality_receipt"]["n_train_pit_sessions"] == 1
    assert r_tr["modality_receipt"]["n_train_pit_obs"] == 4

    # 5) Evaluation target validity NEVER outcome-deletes by bit 4|10|15 or bad_tick_masked_t!
    qf_split = np.array([1 << san.QF_BIT_UNADJUSTED_SPLIT_CANDIDATE, 0], dtype=np.uint16)
    tv_eval = s.sanitize_target_validity(
        day_int=18000,
        target_valid_mask=[True, True],
        traded_t=[True, True],
        traded_next=[True, False],  # idx 1 stale-close absent -> scrubbed
        quality_flags_t=qf_split,
        bad_tick_masked_t=[True, False],
        is_training_split=False,
    )
    assert list(tv_eval) == [True, False]  # idx 0 NOT deleted in eval; idx 1 stale scrubbed!


# ---------------------------------------------------------------------------
# T25..T29: Round-3 Triple-Gate Kill-Tests (Neon #869 + Carbon #871 + Astra #891 B1..B10)
# ---------------------------------------------------------------------------


def test_25_b1_b2_unconditional_seals_int64_overflow_and_normalized_provenance() -> None:
    """B1 & B2 + SAN-R2-P0-03: Unconditional Reserve/EVAL seals, uint64/bool days, traversal."""
    sent = _PoisonArraySentinel(np.ones((2,), dtype=np.float64) * 10.0)
    sent_b = _PoisonArraySentinel(np.ones((2,), dtype=bool))

    # B1: forbid_reserve=False MUST STILL reject Reserve pre-materialization!
    ds2_res = san.DS2StreamingSanitizerV15(
        2, config=san.SanitizerConfig(forbid_reserve=False, enforce_discovery_seal=False)
    )
    with pytest.raises(san.SanitizerSealBreachError, match="RESERVE_SEAL_BREACH"):
        ds2_res.step_session(
            day_int=13500,
            open_adj=sent,
            high_adj=sent,
            low_adj=sent,
            close_adj=sent,
            vol_raw=sent,
            vol_adj=sent,
            dollar_vol_raw=sent,
            active_mask=sent_b,
        )
    assert sent.accessed is False and sent_b.accessed is False

    # B1: enforce_discovery_seal=False with max_allowed=19722 MUST STILL reject EVAL!
    ds2_ev = san.DS2StreamingSanitizerV15(
        2,
        config=san.SanitizerConfig(
            max_allowed_epoch_day=19722, enforce_discovery_seal=False, forbid_reserve=False
        ),
    )
    with pytest.raises(san.SanitizerSealBreachError, match="DISCOVERY_SEAL_BREACH"):
        ds2_ev.step_session(
            day_int=18628,
            open_adj=sent,
            high_adj=sent,
            low_adj=sent,
            close_adj=sent,
            vol_raw=sent,
            vol_adj=sent,
            dollar_vol_raw=sent,
            active_mask=sent_b,
        )
    assert sent.accessed is False

    # Direct L256 guard: valid day_int=16000 with max_allowed_epoch_day=18628 fails closed!
    with pytest.raises(san.SanitizerSealBreachError, match="DISCOVERY_SEAL_BREACH"):
        san.validate_epoch_day_seal(16000, max_allowed_epoch_day=18628)

    # B1: uint64(2**64 - 1) wraparound & mixed [True, 16000] rejected pre-cast!
    with pytest.raises(san.SanitizerSealBreachError, match="INT64_OVERFLOW_EPOCH_DAYS"):
        san.validate_epoch_days_array_seal(np.array([np.uint64((1 << 64) - 1)], dtype=np.uint64))
    with pytest.raises(san.SanitizerSealBreachError, match="NON_INTEGER_EPOCH_DAYS"):
        san.validate_epoch_days_array_seal([True, 16000])

    # B2 & SAN-R2-P0-03: empty, traversal, delimiter-obfuscated, raw CN QuantMind all rejected!
    adversarial_paths = [
        ("US", ""),
        ("US", "   "),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/../../US/features.npy"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/rescued_fp32.npy"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/quantmind_csr_US.parquet"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/sector.taxonomy.parquet"),
        ("CRYPTO", "blocks/CRYPTO/intraday_10tf_v2/scaler__train.json"),
        ("CN", "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_cn.parquet"),
    ]
    for mkt, bad_p in adversarial_paths:
        with pytest.raises(san.SanitizerSealBreachError):
            san.validate_source_path_allowlist(bad_p, market=mkt)


def test_26_b3_overlay_pre_read_partition_auth_arrow_filter_and_150k_memory(
    tmp_path: Path,
) -> None:
    """B3 + Compact Memory: Footer auth before hash/read, Mode-B veto, 150k keys << 25 MiB."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rep_dir = tmp_path / "wave2_overlays" / "repairs"
    rep_dir.mkdir(parents=True, exist_ok=True)
    p_vol = rep_dir / "us_panel_fep_brka_vol_repairs_modeA.parquet"

    # 1) Pure authorized partition (<= 18627, disjoint from Reserve) passes default strict loader!
    tbl_ok = pa.table(
        {
            "session_date": ["2011-04-26"],
            "col_idx": [7585],
            "vol_raw_after": [100.0],
            "vol_adj_after": [100.0],
            "dollar_vol_raw_after": [1500.0],
            "flag_code": ["OK"],
        }
    )
    pq.write_table(tbl_ok, p_vol)
    ov_ok = san.load_us_modea_overlays(tmp_path)
    assert (san.iso_date_to_epoch_day("2011-04-26"), 7585) in ov_ok.vol_repairs

    # 2) Mixed EVAL/Reserve partition rejected by default; Arrow-filtered only with opt-in flag!
    tbl_mix = pa.table(
        {
            "session_date": ["2008-06-02", "2011-04-26", "2021-01-04"],
            "col_idx": [1, 7585, 2],
            "vol_raw_after": [1.0, 100.0, 2.0],
            "vol_adj_after": [1.0, 100.0, 2.0],
            "dollar_vol_raw_after": [10.0, 1500.0, 20.0],
            "flag_code": ["RES", "OK", "EVAL"],
        }
    )
    pq.write_table(tbl_mix, p_vol)
    with pytest.raises(san.SanitizerSealBreachError, match="UNAUTHORIZED_OVERLAY_PARTITION"):
        san.load_us_modea_overlays(tmp_path)
    ov_filt = san.load_us_modea_overlays(tmp_path, allow_mixed_horizon_partition_filter=True)
    assert list(ov_filt.vol_repairs.keys()) == [(san.iso_date_to_epoch_day("2011-04-26"), 7585)]

    # 3) Mode-B row (>= 2024-01-01) rejected UNCONDITIONALLY even with opt-in flag!
    tbl_mb = pa.table(
        {
            "session_date": ["2011-04-26", "2024-01-02"],
            "col_idx": [7585, 9],
            "vol_raw_after": [100.0, 1.0],
            "vol_adj_after": [100.0, 1.0],
            "dollar_vol_raw_after": [1500.0, 10.0],
            "flag_code": ["OK", "MODEB"],
        }
    )
    pq.write_table(tbl_mb, p_vol)
    with pytest.raises(san.SanitizerSealBreachError, match="MODE_B_OVERLAY_PARTITION_FORBIDDEN"):
        san.load_us_modea_overlays(tmp_path, allow_mixed_horizon_partition_filter=True)

    # 4) Compact overlay memory: 150,000 quarantine keys + N=15,300 streaming state << 25 MiB!
    store_150k = san.DS2ModeAOverlayStore()
    days_150k = np.repeat(np.arange(15000, 15150, dtype=np.int64), 1000)
    cols_150k = np.tile(np.arange(1000, dtype=np.int64), 150)
    store_150k.stale_close_quarantines.bulk_add_arrays(days_150k, cols_150k)
    assert len(store_150k.stale_close_quarantines) == 150_000
    assert (15050, 500) in store_150k.stale_close_quarantines
    assert (15050, 1001) not in store_150k.stale_close_quarantines
    ds2_150k = san.DS2StreamingSanitizerV15(15_300, overlays=store_150k)
    tot_mib = ds2_150k.state_nbytes() / (1024.0 * 1024.0)
    assert tot_mib <= 10.0, f"Compact 150k overlay + N=15,300 state {tot_mib:.2f} MiB > 10 MiB"


def test_27_b4_b5_identity_split_alias_halt_splits_and_inf_zero_atomicity() -> None:
    """B4, B5 & SAN-R2-P0-01: Zero split aliasing, stable col_indices, halt split, 0 Inf*0 warn."""
    s = san.DS2StreamingSanitizerV15(2)
    # Day 0: col_indices=[100, 200]
    s.step_session(
        day_int=16000,
        open_adj=[100.0, 200.0],
        high_adj=[101.0, 201.0],
        low_adj=[99.0, 199.0],
        close_adj=[100.0, 200.0],
        vol_raw=[1e5, 1e5],
        vol_adj=[1e5, 1e5],
        dollar_vol_raw=[1e7, 2e7],
        active_mask=[True, True],
        col_indices=[100, 200],
    )
    # SAN-R2-P0-01 / B4: split key `0` NOT in [100, 200] MUST NOT alias pos 0 (col 100)!
    r_no_alias = s.step_session(
        day_int=16001,
        open_adj=[100.0, 200.0],
        high_adj=[101.0, 201.0],
        low_adj=[99.0, 199.0],
        close_adj=[100.0, 200.0],
        vol_raw=[1e5, 1e5],
        vol_adj=[1e5, 1e5],
        dollar_vol_raw=[1e7, 2e7],
        active_mask=[True, True],
        col_indices=[100, 200],
        confirmed_split_factors={0: 0.5},
    )
    assert list(r_no_alias["split_rebased_mask"]) == [False, False]
    assert math.isclose(float(r_no_alias["close_clean"][0]), 100.0, abs_tol=1e-5)
    assert math.isclose(float(r_no_alias["ret_1d_clean"][0]), 0.0, abs_tol=1e-6)

    # B4: Permuting col_indices without reset rejected atomically (state intact!)
    with pytest.raises(san.SanitizerInvarianceError, match="COL_INDICES_ORDER_CHANGED"):
        s.step_session(
            day_int=16002,
            open_adj=[200.0, 100.0],
            high_adj=[201.0, 101.0],
            low_adj=[199.0, 99.0],
            close_adj=[200.0, 100.0],
            vol_raw=[1e5, 1e5],
            vol_adj=[1e5, 1e5],
            dollar_vol_raw=[2e7, 1e7],
            active_mask=[True, True],
            col_indices=[200, 100],
        )

    # B4: Confirmed 2:1 split during trading halt (`active=False` on Day 2) persists to Day 3!
    r_halt = s.step_session(
        day_int=16002,
        open_adj=[np.nan, 200.0],
        high_adj=[np.nan, 201.0],
        low_adj=[np.nan, 199.0],
        close_adj=[np.nan, 200.0],
        vol_raw=[0.0, 1e5],
        vol_adj=[0.0, 1e5],
        dollar_vol_raw=[0.0, 2e7],
        active_mask=[False, True],
        col_indices=[100, 200],
        confirmed_split_factors={100: 0.5},
    )
    assert bool(r_halt["split_rebased_mask"][0]) is True
    r_resume = s.step_session(
        day_int=16003,
        open_adj=[50.0, 200.0],
        high_adj=[50.5, 201.0],
        low_adj=[49.5, 199.0],
        close_adj=[50.0, 200.0],
        vol_raw=[2e5, 1e5],
        vol_adj=[2e5, 1e5],
        dollar_vol_raw=[1e7, 2e7],
        active_mask=[True, True],
        col_indices=[100, 200],
    )
    assert math.isclose(float(r_resume["close_clean"][0]), 100.0, abs_tol=1e-4)
    assert math.isclose(float(r_resume["ret_1d_clean"][0]), 0.0, abs_tol=1e-6)
    assert bool(r_resume["split_discontinuity_flag"][0]) is False

    # B5: Inactive `Inf * 0` produces ZERO RuntimeWarning under `-W error`!
    r_inf = s.step_session(
        day_int=16004,
        open_adj=[np.inf, 200.0],
        high_adj=[np.inf, 201.0],
        low_adj=[np.inf, 199.0],
        close_adj=[np.inf, 200.0],
        vol_raw=[0.0, 1e5],
        vol_adj=[0.0, 1e5],
        dollar_vol_raw=[0.0, 2e7],
        active_mask=[False, True],
        col_indices=[100, 200],
    )
    assert bool(r_inf["active_clean"][0]) is False

    # B5: FINRA invalid decision_ts_ns across >30d gap preserves prior EWMA & _last_day_int!
    finra = san.USFinraRegSHOCausalState(2)
    finra.step_session(
        day_int=17800,
        decision_ts_ns=2000,
        short_vol=[500.0, 200.0],
        short_exempt_vol=[0.0, 0.0],
        total_vol=[1000.0, 1000.0],
        avail_ts_ns=[1000, 1000],
        obs_mask=[True, True],
    )
    ewma_before = finra._ewma_sr.copy()
    with pytest.raises(ValueError, match="INVALID_TIMESTAMP_NS"):
        finra.step_session(
            day_int=17900,  # >30d gap!
            decision_ts_ns=float("nan"),  # type: ignore[arg-type]
            short_vol=[500.0, 200.0],
            short_exempt_vol=[0.0, 0.0],
            total_vol=[1000.0, 1000.0],
            avail_ts_ns=[1000, 1000],
            obs_mask=[True, True],
        )
    assert np.array_equal(finra._ewma_sr, ewma_before)
    assert finra._last_day_int == 17800

    # B5: sanitize_target_validity telemetry counters untouched when a later mask fails validation!
    s_t = san.DS2StreamingSanitizerV15(2)
    with pytest.raises(ValueError, match="INVALID_BOOL_MASK"):
        s_t.sanitize_target_validity(
            day_int=16000,
            target_valid_mask=[True, True],
            traded_t=[True, True],
            traded_next=[True, False],
            is_terminal_delist_t=[True, False],
            bad_tick_masked_t=np.array([np.nan, 0.0]),
        )
    assert s_t.telemetry.n_bankruptcy_targets_preserved == 0
    assert s_t.telemetry.n_stale_close_targets_quarantined == 0
    assert s_t.telemetry.n_nonexec_corrupt_targets_quarantined == 0


def test_28_b6_b7_strict_1d_shapes_nat_timestamps_ds1_targets_crsp68_and_leap_anniversary(
    tmp_path: Path,
) -> None:
    """B6, B7 & SAN-R2-P0-02: No (1,N) flatten/broadcast, no NaT/float ts, DS1 targets & 68 IDs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # B6: Reject (1, N) arrays across DS2, FINRA, CN-QM, and Eastmoney (no silent reshape!)
    s = san.DS2StreamingSanitizerV15(2)
    with pytest.raises(ValueError, match="1D"):
        s.step_session(
            day_int=16000,
            open_adj=np.array([[10.0, 20.0]]),
            high_adj=[11.0, 21.0],
            low_adj=[9.0, 19.0],
            close_adj=[10.5, 20.5],
            vol_raw=[1e4, 1e4],
            vol_adj=[1e4, 1e4],
            dollar_vol_raw=[1e5, 2e5],
            active_mask=[True, True],
        )

    finra = san.USFinraRegSHOCausalState(2)
    for bad_ts in (
        np.array([np.nan, 1000.0]),
        np.array([True, False]),
        np.array([san.INT64_MIN, 1000], dtype=np.int64),
        np.array([[1000, 1000]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            finra.step_session(
                day_int=18000,
                decision_ts_ns=2000,
                short_vol=[100.0, 100.0],
                short_exempt_vol=[0.0, 0.0],
                total_vol=[1000.0, 1000.0],
                avail_ts_ns=bad_ts,
                obs_mask=[True, True],
            )

    # SAN-R2-P0-02 / B6: Eastmoney length-1 timestamp broadcast & float/NaT timestamps rejected!
    for bad_em_ts in ([1000], np.array([np.nan, 1000.0]), np.array([san.INT64_MIN, 1000])):
        with pytest.raises(ValueError):
            san.sanitize_cn_pit_fundamentals_and_eastmoney(
                day_int=16000,
                decision_ts_ns=5000,
                pit_5_baostock={},
                active_mask=[True, True],
                eastmoney_avail_ts_ns=bad_em_ts,
                free_float_shares_pit=[1e8, 2e8],
                close_raw=[10.0, 20.0],
                vol_raw=[1e6, 2e6],
            )

    # B6: CRYPTO & market intraday checkpoints reject INT64_MIN (NaT) and bool timestamps!
    with pytest.raises(ValueError, match="INVALID_TIMESTAMP_NS"):
        san.sanitize_market_intraday_checkpoint(
            session_epoch_day=18000,
            checkpoint_avail_ts_ns=san.INT64_MIN,
            decision_ts_ns=5000,
            checkpoint_values={"prefix_ofi_1m": 0.1},
        )
    with pytest.raises(ValueError, match="INVALID_TIMESTAMP_NS"):
        san.sanitize_crypto_tier_a_session(
            day_int=18000,
            decision_ts_ns=5000,
            raw_block_features=np.zeros((2, 2)),
            raw_block_mask=np.ones((2, 2), dtype=bool),
            funding_agg_avail_ts_ns=san.INT64_MIN,
            funding_agg_values={"mean_funding_rate": 0.01},
        )

    # B7: DS1 invalidates missing AND non-finite targets!
    ds1 = san.DS1StreamingSanitizerV15(market="US")
    aids = np.array([1, 2, 3], dtype=np.int64)
    px = np.zeros((3, 7), dtype=np.float64)
    r_none = ds1.sanitize_session(day_int=9000, asset_ids=aids, prices_7=px)
    assert list(r_none["single_stock"]["target_valid_mask"]) == [False, False, False]
    r_nan = ds1.sanitize_session(
        day_int=9001,
        asset_ids=aids,
        prices_7=px,
        target_returns=[0.02, np.nan, np.inf],
        target_valid_mask=[True, True, True],
    )
    assert list(r_nan["single_stock"]["target_valid_mask"]) == [True, False, False]

    # B7: Incomplete 67-ID master map rejected fail-closed!
    mm_dir = tmp_path / "v15_clean_data_layer" / "full_dataset_overlays"
    mm_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "universe": ["US_1926_CENTURY"] * 67,
                "instrument_type_name": ["CRSP_PORTFOLIO_1926"] * 67,
                "legacy_asset_id": list(range(15400, 15467)),
            }
        ),
        mm_dir / "asset_uid_master_map.parquet",
    )
    with pytest.raises(
        san.SanitizerInvarianceError, match="INCOMPLETE_OR_DRIFTED_CRSP_PORTFOLIO_REGISTRY"
    ):
        san.load_ds1_crsp_portfolio_ids_from_master_map(tmp_path)

    # B7: Exact 365/366-day anniversary window across 1928 leap year!
    d_leap = san.iso_date_to_epoch_day("1928-06-01")
    d_nonleap = san.iso_date_to_epoch_day("1927-06-01")
    assert d_leap - san._one_year_ago_epoch_day(d_leap) == 366
    assert d_nonleap - san._one_year_ago_epoch_day(d_nonleap) == 365


def test_29_b8_b9_cmh_alternating_coverage_zero_cohorts_and_alternating_magnitude() -> None:
    """B8, B9 & SAN-R2-P0-03: Alternating CMH FAIL, zero cohorts FAIL, alternating |X| FAIL."""
    is_base = np.array([True] * 20 + [False] * 20, dtype=bool)

    # B8: Alternating 100/0 and 0/100 coverage MUST FAIL (gap=1.0, ratio=0.0)!
    obs_alt = np.zeros((2, 40), dtype=bool)
    obs_alt[0, :20] = True
    obs_alt[1, 20:] = True
    cmh_alt = san.compute_cmh_symmetry_audit(obs_alt, is_base)
    assert math.isclose(float(cmh_alt["cmh_gap"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(cmh_alt["cmh_cov_ratio"]), 0.0, abs_tol=1e-12)
    assert cmh_alt["pass_inv85_r2"] is False

    # SAN-R2-P0-03 / B8: NaN in obs_mask_tn rejected!
    obs_nan = np.ones((2, 40), dtype=np.float64)
    obs_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="INVALID_BOOL_MASK"):
        san.compute_cmh_symmetry_audit(obs_nan, is_base)

    # B8: Zero identifiable cohorts fails closed (NEVER vacuous PASS!)
    all_base = np.ones((40,), dtype=bool)
    cmh_zero = san.compute_cmh_symmetry_audit(np.ones((2, 40), dtype=bool), all_base)
    assert cmh_zero["pass_inv85_r2"] is False
    mag_zero = san.compute_conditional_magnitude_audit(
        np.ones((2, 40), dtype=np.float64), np.ones((2, 40), dtype=bool), all_base
    )
    assert mag_zero["pass_cond_mag_audit"] is False

    # B9: Alternating magnitudes [2, 3] vs [3, 2] caught by per-session CMH-weighted AUC(|X|)!
    vals_alt = np.zeros((2, 40), dtype=np.float64)
    vals_alt[0, :20] = 2.0
    vals_alt[0, 20:] = 3.0
    vals_alt[1, :20] = 3.0
    vals_alt[1, 20:] = 2.0
    mag_alt = san.compute_conditional_magnitude_audit(
        vals_alt, np.ones((2, 40), dtype=bool), is_base
    )
    assert math.isclose(float(mag_alt["pooled_cond_mag_auc"]), 0.5, abs_tol=1e-12)
    assert math.isclose(float(mag_alt["session_cond_mag_auc"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(mag_alt["cond_mag_auc"]), 1.0, abs_tol=1e-12)
    assert mag_alt["pass_cond_mag_audit"] is False


def test_30_round4_hardening_missing_stats_neg_u16_masked_ts_dnf_and_digest(
    tmp_path: Path,
) -> None:
    """#933: Missing Parquet stats fail closed, neg u16 rejected, MaskedArray banned, 18627 DNF."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rep_dir = tmp_path / "wave2_overlays" / "repairs"
    rep_dir.mkdir(parents=True, exist_ok=True)
    p_vol = rep_dir / "us_panel_fep_brka_vol_repairs_modeA.parquet"

    # 1) Missing Parquet row-group footer stats MUST fail closed even with opt-in flag!
    tbl_nostat = pa.table(
        {
            "session_date": ["2011-04-26"],
            "col_idx": [7585],
            "vol_raw_after": [100.0],
            "vol_adj_after": [100.0],
            "dollar_vol_raw_after": [1500.0],
            "flag_code": ["OK"],
        }
    )
    pq.write_table(tbl_nostat, p_vol, write_statistics=False)
    with pytest.raises(san.SanitizerSealBreachError, match="MISSING_OVERLAY_TEMPORAL_STATS"):
        san.load_us_modea_overlays(tmp_path, allow_mixed_horizon_partition_filter=True)

    # 2) DNF boundary preserves `2020-12-31T00:00:00` (day == 18627 == DEV_END_EPOCH_DAY)!
    tbl_bnd = pa.table(
        {
            "session_date": ["2009-12-31T23:59:59", "2020-12-31T00:00:00", "2021-01-01T00:00:00"],
            "col_idx": [1, 7585, 2],
            "vol_raw_after": [10.0, 100.0, 20.0],
            "vol_adj_after": [10.0, 110.0, 20.0],
            "dollar_vol_raw_after": [100.0, 1500.0, 200.0],
            "flag_code": ["RES", "OK", "EVAL"],
        }
    )
    pq.write_table(tbl_bnd, p_vol)
    ov_a = san.load_us_modea_overlays(tmp_path, allow_mixed_horizon_partition_filter=True)
    assert list(ov_a.vol_repairs.keys()) == [(san.DEV_END_EPOCH_DAY, 7585)]

    # 3) Mixed-overlay digest MUST change when ANY repair payload value changes (vol_raw_after)!
    tbl_bnd_b = pa.table(
        {
            "session_date": ["2009-12-31T23:59:59", "2020-12-31T00:00:00", "2021-01-01T00:00:00"],
            "col_idx": [1, 7585, 2],
            "vol_raw_after": [10.0, 999.0, 20.0],  # changed vol_raw_after only!
            "vol_adj_after": [10.0, 110.0, 20.0],
            "dollar_vol_raw_after": [100.0, 1500.0, 200.0],
            "flag_code": ["RES", "OK", "EVAL"],
        }
    )
    pq.write_table(tbl_bnd_b, p_vol)
    ov_b = san.load_us_modea_overlays(tmp_path, allow_mixed_horizon_partition_filter=True)
    assert (
        ov_a.overlay_sha256s["us_panel_fep_brka_vol_repairs_modeA"]
        != (ov_b.overlay_sha256s["us_panel_fep_brka_vol_repairs_modeA"])
    )
    assert ov_a.combined_provenance_sha256() != ov_b.combined_provenance_sha256()

    # 4) Negative quality flags (-1) rejected BEFORE uint16 cast (cannot spoof bit 12)!
    s = san.DS2StreamingSanitizerV15(2)
    with pytest.raises(ValueError, match="INVALID_UINT16_RANGE"):
        s.step_session(
            day_int=16000,
            open_adj=[10.0, 20.0],
            high_adj=[11.0, 21.0],
            low_adj=[9.0, 19.0],
            close_adj=[10.5, 20.5],
            vol_raw=[1e4, 1e4],
            vol_adj=[1e4, 1e4],
            dollar_vol_raw=[1e5, 2e5],
            active_mask=[True, True],
            quality_flags_u16=np.array([-1, 0], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="INVALID_UINT16_RANGE"):
        s.sanitize_target_validity(
            day_int=16000,
            target_valid_mask=[True, True],
            traded_t=[True, True],
            quality_flags_t=np.array([-1, 0], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="INVALID_UINT16_RANGE"):
        san.strip_banned_qf_provenance_bits(np.array([-1, 0], dtype=np.int64))

    # 5) np.ma.MaskedArray rejected in FINRA, Eastmoney, DS2, and epoch-day seal validators!
    masked_ts = np.ma.masked_array([1000, 9999], mask=[False, True])
    finra = san.USFinraRegSHOCausalState(2)
    with pytest.raises(ValueError, match="MASKED_ARRAY_FORBIDDEN"):
        finra.step_session(
            day_int=18000,
            decision_ts_ns=2000,
            short_vol=[100.0, 100.0],
            short_exempt_vol=[0.0, 0.0],
            total_vol=[1000.0, 1000.0],
            avail_ts_ns=masked_ts,
            obs_mask=[True, True],
        )
    with pytest.raises(ValueError, match="MASKED_ARRAY_FORBIDDEN"):
        san.sanitize_cn_pit_fundamentals_and_eastmoney(
            day_int=16000,
            decision_ts_ns=5000,
            pit_5_baostock={},
            active_mask=[True, True],
            eastmoney_avail_ts_ns=masked_ts,
            free_float_shares_pit=[1e8, 2e8],
            close_raw=[10.0, 20.0],
            vol_raw=[1e6, 2e6],
        )
    with pytest.raises(san.SanitizerSealBreachError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
        san.validate_epoch_days_array_seal(np.ma.masked_array([16000, 19723], mask=[False, True]))

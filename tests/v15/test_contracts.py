"""Unit, Property-Based (Hypothesis), Differential FP64, and Astra Witness Tests for V15 Contracts.

Covers all 4 mandatory Astra Tier A Witnesses assigned to contracts:
  - Witness #1: `15400` KF `1926-07-01` vs `COMBOUSDT` `2023` distinct 62-bit `asset_uid`s
                + golden vector `0x062692a32fc91f0e` + 331 -> 0 collision-free sweep.
  - Witness #2: `218 -> 0` exited US tickers with fabricated stale-close `traded_mask[lt+1]==False`
                terminal labels quarantined (synthetic exact mirror + real read-only disk audit).
  - Witness #3: `100 -> 90 + 10` ex-dividend long/short equity & cash conservation = `0.00e+00`
                error (verifying legacy `-1%` formula bug is eradicated in both V15 & V14!).
  - Witness #5: 3 exact shifted `H_1Y` `120/120/252` pre-2024 matured calendars for US, CN,
                and CRYPTO (`label_avail_ts_ns < 2024-01-01T00:00:00Z`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from merge_crypto_into_v14 import (  # noqa: E402
    AssetIdCollisionError,
    build_canonical_merge_registry,
    compute_canonical_asset_uids_for_merge,
    compute_collision_free_crypto_id_offset,
    detect_panel_perp_only_symbols,
    merge_crypto_into_market_v14,
    resolve_store_asset_id_to_grid_slot,
)

from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel  # noqa: E402
from mars_titan.data.us_delisted_parity_v14 import (  # noqa: E402
    adjust_dolt_ohlcv_causal,
    compute_causal_microcap_flags,
    compute_causal_residual_targets_v14,
)
from mars_titan.v15 import __version__ as V15_VERSION  # noqa: E402
from mars_titan.v15.contracts import (  # noqa: E402
    CANONICAL_10_HORIZONS,
    CANONICAL_12_HORIZON_CODES,
    CANONICAL_12_HORIZONS,
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    EARLIEST_VALID_TS_NS,
    GOLDEN_UID_A,
    GOLDEN_UID_COMBOUSDT_PERP,
    GOLDEN_UID_KF_PORT_1540,
    GOLDEN_V1_HEADER_HEX,
    GOLDEN_V1_HMAC_HEX,
    GOLDEN_V1_MSG_LEN,
    GOLDEN_V1_QUOTE_SEQ_43_SHA256_HEX,
    GOLDEN_V1_SECRET_KEY,
    GOLDEN_V1_SHA256_HEX,
    HORIZON_12_DEFINITIONS,
    HORIZON_12_TO_10_INDICES,
    HORIZON_DEFINITIONS,
    INT64_MIN_SENTINEL,
    INTRADAY_ERA_START_TS_NS,
    MT15_HEADER_BYTES,
    PADDING_ASSET_UID,
    PRE_2024_EPOCH_DAY,
    SEAL_CUTOFF_TS_NS,
    TYPED_SCALAR_ATTRIBUTE_NAMES,
    UNKNOWN_LISTING_DATE_TOKEN,
    AmbiguousToolIdError,
    AssetDescriptor,
    AssetRegistryV15,
    CapKind,
    CorporateActionLedgerV15,
    DataMode,
    DataVintage,
    DelistingEvent,
    DlretProvenance,
    DlretTier,
    DuplicateCorporateEventError,
    EraTag,
    ExecutionClock,
    ForbiddenHorizonScalingError,
    FredholmProblem,
    FredholmStatus,
    FxAndCurrencyPayload,
    FxMode,
    HedgeLegSpec,
    HorizonId,
    HorizonLabelSpec,
    HorizonSlot12,
    IndifferenceBoundsInput,
    IndifferenceWirePayload,
    InstrumentType,
    LabelAbsentReason,
    MarketDecisionTicket,
    MarketId,
    MaturityBoundaryAudit,
    MT15DecodeError,
    MT15UnknownTagError,
    PermissibilityVerdict,
    Quantiles19Payload,
    RawReturnCurrency,
    ReturnKind,
    ScalarUnit,
    SealViolationError,
    SemanticMismatchError,
    SigAlgId,
    TimestampPrecision,
    ToolProvenance,
    ToolRegistryV15,
    TradabilityBit,
    TypedScalarField,
    TypedScalarRegistry,
    TypedScalarSlotSpec,
    assert_no_sqrt_h_scaling,
    assert_tradability_bits,
    assert_utc_ns_int64,
    audit_v14_century_crypto_collisions,
    audit_v14_us_modern_stale_closes_readonly,
    build_asset_uid_preimage,
    build_box_constraints_v15,
    build_crypto_asset_descriptor,
    build_difference_operator,
    build_equity_asset_descriptor,
    build_golden_v1_ticket,
    build_intraday_horizon_label_spec,
    build_shifted_h1y_pre2024_calendar,
    combine_ret_and_dlret,
    compute_asset_uid,
    compute_asset_uid_from_descriptor,
    compute_capacity_sizes,
    compute_indifference_bounds,
    compute_safe_lipschitz,
    crc32c,
    decode_mt15_ticket,
    decode_mt15_transport_frame,
    detect_and_quarantine_stale_closes,
    encode_mt15_ticket,
    encode_mt15_transport_frame,
    evaluate_per_asset_h1y_maturity,
    exact_dividend_reinvestment_factor,
    exact_dtd_spectral_norm_sq,
    exact_holding_return,
    expected_simple_from_19q_log,
    grassmann_subspace_distance,
    infer_horizon_maturity_mask_v15,
    is_cn_a_share_holiday_date,
    is_intraday_horizon,
    is_us_nyse_early_close_date,
    is_us_nyse_holiday_date,
    mt15_payload_sha256,
    normalize_horizon_code_12,
    normalize_permanent_sec_key,
    prox_32_box,
    resolve_delisting_return,
    resolve_horizon_id,
    resolve_intraday_active_window_ns,
    resolve_v14_asset_id_collisions,
    resolve_weekly_h7d_exit_session_idx,
    rot_invariant_factor_grad,
    run_dlret_sensitivity_sweep,
    session_close_ts_ns,
    session_open_ts_ns,
    sign_mt15_hmac_sha256,
    solve_fredholm_joint_kkt,
    solve_neutral_prox_step,
    telescoping_log_returns,
    validate_farkas_certificate,
    verify_kkt_residuals,
    verify_mt15_hmac_sha256,
)

DATASET_V14_ROOT = Path("/home/gpic/.local/state/mars-titan/dataset_v14_complete")


def test_v15_package_version_lightweight() -> None:
    assert V15_VERSION == "15.0.0-tier-a"


# ===========================================================================
# 1. ASTRA TIER A WITNESS #1: Identity (`asset_uid`) & 331 Collisions Closure
# ===========================================================================


def test_witness_1_asset_uid_15400_kf_vs_combousdt_and_golden_vectors() -> None:
    """Astra Witness #1: exact BLAKE2b(digest_size=8) golden vectors + 15400 KF vs COMBOUSDT."""
    # Exact spec preimage & native 8-byte BLAKE2b golden vector (§12.2 L550)
    pre_a = build_asset_uid_preimage(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A", 1)
    assert pre_a.hex() == "01010101004101000000"
    d8 = hashlib.blake2b(pre_a, digest_size=8).digest()
    assert d8.hex() == "0e1fc92fa3922646"
    uid_a = compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A", 1)
    assert uid_a == GOLDEN_UID_A == 0x062692A32FC91F0E == 443202842921606926

    # Must NOT match truncated BLAKE2b-512 (Astra Pass #5 P0-1 closure!)
    truncated_512 = (
        struct.unpack("<Q", hashlib.blake2b(pre_a, digest_size=64).digest()[:8])[0]
        & 0x3FFFFFFFFFFFFFFF
    )
    assert truncated_512 == 0x1989B70E6A14C36A
    assert uid_a != truncated_512

    # Additional §12.2 golden vectors: KF_PORT_1540 vs COMBOUSDT perp
    uid_kf_1540 = compute_asset_uid(
        MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926, "KF_PORT_1540", 1
    )
    uid_combo_perp = compute_asset_uid(
        MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP, "COMBOUSDT", 1
    )
    assert uid_kf_1540 == GOLDEN_UID_KF_PORT_1540 == 0x21038F169B17844F
    assert uid_combo_perp == GOLDEN_UID_COMBOUSDT_PERP == 0x3F0E9D856D9BD15C
    assert uid_kf_1540 != uid_combo_perp

    # Normalized 5-tuple descriptor witness: 15400 KF 1926-07-01 vs COMBOUSDT 2023-06-02
    uid_15400_kf = compute_asset_uid_from_descriptor(
        MarketId.US, "KF", "15400", "1926-07-01", InstrumentType.CRSP_PORTFOLIO_1926
    )
    uid_15400_combo = compute_asset_uid_from_descriptor(
        MarketId.CRYPTO, "BINANCE", "COMBOUSDT", "2023-06-02", InstrumentType.CRYPTO_SPOT
    )
    assert uid_15400_kf != uid_15400_combo
    assert 0 <= uid_15400_kf <= 0x3FFFFFFFFFFFFFFF
    assert 0 <= uid_15400_combo <= 0x3FFFFFFFFFFFFFFF
    assert uid_15400_kf != PADDING_ASSET_UID and uid_15400_combo != PADDING_ASSET_UID

    # Ticker reuse by new issuer increments listing_epoch_id -> fresh distinct asset_uid!
    reg = AssetRegistryV15()
    d_old = AssetDescriptor(
        MarketId.US_EQ, "NYSE", "SUN", "1962-01-02", InstrumentType.SINGLE_STOCK_US, 1
    )
    r_old = reg.register(d_old)
    r_new = reg.register_ticker_reuse_new_issuer(d_old, new_listing_date_iso="2012-09-20")
    assert r_old.asset_uid != r_new.asset_uid
    assert r_new.descriptor.listing_epoch_id == 2

    # Synthetic 331-collision sweep + 10,000-asset collision-free sweep
    cen_assets = [
        (15_400 + k, f"KF_PORT_{15_400 + k}", "1926-07-01", InstrumentType.CRSP_PORTFOLIO_1926)
        for k in range(500)
    ]
    cry_assets = [
        (
            15_300 + k,
            "COMBOUSDT" if k == 100 else f"COIN{k:03d}USDT",
            "2023-06-02",
            InstrumentType.CRYPTO_SPOT,
        )
        for k in range(431)
    ]
    rep_syn = resolve_v14_asset_id_collisions(cen_assets, cry_assets)
    assert rep_syn.n_legacy_id_collisions == 331
    assert rep_syn.n_v15_uid_collisions == 0
    assert 15_400 in rep_syn.sample_resolutions
    u_c, u_k = rep_syn.sample_resolutions[15_400]
    assert u_c != u_k

    # Large 10,000-asset sweep has 0 collisions
    reg_big = AssetRegistryV15()
    for i in range(10_000):
        mkt = (
            MarketId.US_EQ if i < 6_000 else (MarketId.CN_A if i < 9_000 else MarketId.CRYPTO_24X7)
        )
        it = (
            InstrumentType.SINGLE_STOCK_US
            if mkt == MarketId.US_EQ
            else (
                InstrumentType.SINGLE_STOCK_CN
                if mkt == MarketId.CN_A
                else InstrumentType.CRYPTO_SPOT
            )
        )
        reg_big.register(AssetDescriptor(mkt, "EX", f"SYM{i:05d}", "2010-01-04", it))
    assert len(reg_big) == 10_000

    # Verify surgical guard in scripts/merge_crypto_into_v14.py catches & fixes 331 collisions
    cen_id_set = set(range(15_400, 26_745))
    with pytest.raises(AssetIdCollisionError, match="331"):
        compute_collision_free_crypto_id_offset(
            15_300, 431, century_asset_ids=cen_id_set, allow_auto_offset=False
        )
    safe_off, prevented = compute_collision_free_crypto_id_offset(
        15_300, 431, century_asset_ids=cen_id_set, allow_auto_offset=True
    )
    assert len(prevented) == 331
    assert 15_400 in prevented
    assert safe_off == 26_745
    assert set(range(safe_off, safe_off + 431)).isdisjoint(cen_id_set)

    eq_uids, cry_uids = compute_canonical_asset_uids_for_merge(
        "US",
        ["AAPL", "MSFT"],
        ["BTCUSDT", "COMBOUSDT"],
        crypto_listing_dates_iso=["2017-08-17", "2023-06-02"],
    )
    assert len(set(eq_uids) | set(cry_uids)) == 4
    # P0-1: Merge & Auditor produce IDENTICAL byte-for-byte preimage & UID for COMBOUSDT!
    aud_combo = build_crypto_asset_descriptor("COMBOUSDT", listing_date_iso="2023-06-02")
    assert cry_uids[1] == aud_combo.asset_uid == 0x2A79F6B41F73F69B

    # P2-4: Positional grammar rejects ':' inside components & never drops empty listing_date!
    with pytest.raises(ValueError, match="forbidden delimiter ':'"):
        normalize_permanent_sec_key("A:B", exchange_code="NYSE", listing_date_iso="2020-01-02")
    with pytest.raises(ValueError, match="forbidden delimiter ':'"):
        normalize_permanent_sec_key("AAPL", exchange_code="US:EQ", listing_date_iso="2020-01-02")
    with pytest.raises(ValueError, match="exchange_code must be non-empty"):
        normalize_permanent_sec_key("AAPL", exchange_code="", listing_date_iso="2020-01-02")
    k_unk = normalize_permanent_sec_key("AAPL", exchange_code="US_MODERN", listing_date_iso="")
    assert k_unk == "US_MODERN:AAPL:UNKNOWN"
    assert k_unk != normalize_permanent_sec_key(
        "AAPL", exchange_code="US_MODERN", listing_date_iso="2020-01-02"
    )
    # Persisted registry round-trip & cross-producer shared identity verification
    reg_m, _, _ = build_canonical_merge_registry(
        "US",
        ["AAPL"],
        ["COMBOUSDT", "1000RATSUSDT"],
        perp_only_symbols=frozenset({"1000RATSUSDT"}),
        eq_listing_dates_iso=["2000-01-03"],
        crypto_listing_dates_iso=["2023-06-02", "2023-11-17"],
    )
    reg_a = AssetRegistryV15()
    reg_a.register(build_equity_asset_descriptor("US", "AAPL", listing_date_iso="2000-01-03"))
    reg_a.register(
        build_crypto_asset_descriptor(
            "COMBOUSDT", listing_date_iso="2023-06-02", is_perp_only=False
        )
    )
    reg_a.register(
        build_crypto_asset_descriptor(
            "1000RATSUSDT", listing_date_iso="2023-11-17", is_perp_only=True
        )
    )
    assert reg_m.assert_shared_identity_match(reg_a) == 3


def test_witness_1_real_dataset_v14_complete_331_to_0_readonly() -> None:
    """Real read-only disk witness on dataset_v14_complete proving exact 331 -> 0 collisions."""
    if (
        not (DATASET_V14_ROOT / "store" / "US" / "century" / "manifest.json").is_file()
        or not (DATASET_V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file()
    ):
        pytest.skip("dataset_v14_complete legacy store/US/{century,modern} manifests not on disk")
    rep = audit_v14_century_crypto_collisions(
        DATASET_V14_ROOT, market="US", allow_uncertified_legacy_layout=True
    )
    assert rep.n_legacy_id_collisions == 331
    assert rep.n_v15_uid_collisions == 0
    assert 15_400 in rep.collided_legacy_ids
    assert rep.century_uid_map[15_400] != rep.crypto_uid_map[15_400]


# ===========================================================================
# 2. ASTRA TIER A WITNESS #2: Stale-Close `218 -> 0` Quarantine & 3-Tier DLRET
# ===========================================================================


def test_witness_2_us_exited_stale_close_218_to_0_quarantine() -> None:
    """Astra Witness #2: synthetic 218/5565 mirror + patched V14 target builder + disk audit."""
    # Part A: Mirror with T=100, 5,565 exited tickers, 218 stale close_adj[lt+1]==close_adj[lt]
    rng = np.random.default_rng(2026)
    t_len, n_exited, n_active = 100, 5_565, 200
    n_tot = n_exited + n_active
    traded = np.ones((t_len, n_tot), dtype=bool)
    tv_buggy = np.ones((t_len, n_tot), dtype=bool)
    tv_buggy[-1, :] = False

    # Exited assets stop trading at lt in [20, 79] (< T - 20 = 80)
    exit_days = rng.integers(20, t_len - 20, size=n_exited)
    for j in range(n_exited):
        lt = int(exit_days[j])
        traded[lt + 1 :, j] = False
        # First 218 exited tickers suffer the V14 stale-close bug (tv_buggy[lt] stays True!)
        if j < 218:
            tv_buggy[lt, j] = True
            tv_buggy[lt + 1 :, j] = False
        else:
            tv_buggy[lt:, j] = False

    clean_tv, absent_reason, rep_syn = detect_and_quarantine_stale_closes(
        traded, tv_buggy, exit_margin_sessions=20
    )
    assert rep_syn.n_exited_margin == 5_565
    assert rep_syn.n_stale_fabricated_before == 218
    assert rep_syn.n_stale_fabricated_after == 0
    assert int(absent_reason[int(exit_days[0]), 0]) == int(
        LabelAbsentReason.DELIST_NO_TERMINAL_PRICE
    )
    # Active assets keep all t < T - 1 targets intact
    assert bool(clean_tv[:-1, n_exited:].all())

    # Part B: Verify P0-3 fail-closed surgical fix in `compute_causal_residual_targets_v14`
    t_s, n_s = 160, 12
    rets = rng.normal(0.0002, 0.015, size=(t_s, n_s))
    c_adj = 50.0 * np.exp(np.cumsum(rets, axis=0))
    o_adj = c_adj * np.exp(rng.normal(0.0, 0.003, size=(t_s, n_s)))
    tr_s = np.ones((t_s, n_s), dtype=bool)
    # Asset 0 exits after lt=120 with stale repeated close_adj[121] and traded[121:]=False
    tr_s[121:, 0] = False
    c_adj[121, 0] = c_adj[120, 0]  # stale repeated close!
    o_adj[121, 0] = c_adj[120, 0]  # stale carried-forward flat OHLC!
    c_adj[122:, 0] = np.nan
    o_adj[122:, 0] = np.nan

    # P0-3: EVEN WITHOUT traded_mask (matching build_modern_panel_v14.py!), stale carried-forward
    # close is quarantined fail-closed from f_cc, rolling OLS, AND target_y!
    res_no_mask_close = compute_causal_residual_targets_v14(None, c_adj, history=80, minimum=40)
    assert not np.isfinite(res_no_mask_close["r_cc"][121, 0])
    assert not np.isfinite(res_no_mask_close["target_y"][120, 0])
    res_no_mask_ohlc = compute_causal_residual_targets_v14(o_adj, c_adj, history=80, minimum=40)
    assert not np.isfinite(res_no_mask_ohlc["r_cc"][121, 0])
    assert not np.isfinite(res_no_mask_ohlc["target_y"][120, 0])

    # With explicit traded_mask guard, stale close is QUARANTINED -> target_y[120] & r_cc[121] NaN!
    res_v15 = compute_causal_residual_targets_v14(
        o_adj, c_adj, history=80, minimum=40, traded_mask=tr_s
    )
    assert not np.isfinite(res_v15["r_cc"][121, 0])
    assert not np.isfinite(res_v15["target_y"][120, 0])

    # P0-3: dlret_valid_mask WITHOUT dlret_returns fails closed (ValueError), AND NaN dlret_returns
    # NEVER retains the stale 0% close return!
    dl_valid = np.zeros((t_s, n_s), dtype=bool)
    dl_valid[121, 0] = True
    with pytest.raises(ValueError, match="dlret_valid_mask requires finite evidenced"):
        compute_causal_residual_targets_v14(
            o_adj, c_adj, history=80, minimum=40, traded_mask=tr_s, dlret_valid_mask=dl_valid
        )
    dl_nan = np.full((t_s, n_s), np.nan, dtype=np.float64)
    res_dl_nan = compute_causal_residual_targets_v14(
        o_adj,
        c_adj,
        history=80,
        minimum=40,
        traded_mask=tr_s,
        dlret_valid_mask=dl_valid,
        dlret_returns=dl_nan,
    )
    assert not np.isfinite(res_dl_nan["r_cc"][121, 0])
    assert not np.isfinite(res_dl_nan["target_y"][120, 0])

    # With explicit observed DLRET (-0.45) on exit day 121, target_y[120] uses the real DLRET!
    dl_ret = np.full((t_s, n_s), np.nan, dtype=np.float64)
    dl_ret[121, 0] = -0.45
    res_dl = compute_causal_residual_targets_v14(
        o_adj,
        c_adj,
        history=80,
        minimum=40,
        traded_mask=tr_s,
        dlret_valid_mask=dl_valid,
        dlret_returns=dl_ret,
    )
    assert abs(float(res_dl["r_cc"][121, 0]) - (-0.45)) < 1e-6
    assert np.isfinite(res_dl["target_y"][120, 0])

    # Verify compute_causal_microcap_flags emits causal stale_close_mask
    p_raw = np.where(tr_s, c_adj, 0.0).astype(np.float32)
    v_raw = np.where(tr_s, 100_000.0, 0.0).astype(np.float32)
    flags = compute_causal_microcap_flags(p_raw, v_raw, c_adj.astype(np.float32), market="US")
    assert bool(flags["stale_close_mask"][121, 0])
    assert not bool(flags["stale_close_mask"][120, 0])

    # Part C: Real read-only disk witness on dataset_v14_complete (reproducing exact 218/5565 -> 0!)
    if (DATASET_V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file():
        rep_real = audit_v14_us_modern_stale_closes_readonly(
            DATASET_V14_ROOT, exit_margin_sessions=20
        )
        assert rep_real.n_sessions == 6_037
        assert rep_real.n_equity_assets == 15_300
        assert rep_real.n_ever_traded == 15_289
        assert rep_real.n_exited_margin == 5_565
        assert rep_real.n_stale_fabricated_before == 218
        assert rep_real.n_stale_fabricated_after == 0
        assert rep_real.n_exited_strict_lt_T_minus_1 == 5_834
        assert rep_real.n_stale_fabricated_strict_before == 271
        assert rep_real.n_stale_fabricated_strict_after == 0
        sample_names = {t[0] for t in rep_real.sample_quarantined_tickers}
        assert {"AABA", "ACHN", "ADSW", "QIWI", "CATC", "BOSS", "WIZ", "RESI"}.issubset(
            sample_names
        )


def test_dlret_three_tiers_non_duplication_and_four_arm_sweep() -> None:
    """Verify 3-tier DLRET hierarchy, observed vs imputed separation, near-ruin, and 4-arm sweep."""
    # Non-duplicating combine_ret_and_dlret
    assert (
        abs(combine_ret_and_dlret(0.10, -0.30, is_successive=True) - (1.10 * 0.70 - 1.0)) <= 1e-15
    )
    assert combine_ret_and_dlret(-0.23, -0.30, is_successive=False) == -0.23

    # Tier 1: Consummated SEC merger cash -> observed, maturity = max(consummation, pub)
    ev_merger = DelistingEvent(
        asset_uid=1001,
        exchange="NYSE",
        last_traded_price=50.0,
        merger_cash_per_share=55.0,
        merger_consummated=True,
        consummation_effective_ts_ns=1_600_000_000_000_000_000,
        filing_public_available_ts_ns=1_600_086_400_000_000_000,
    )
    r_m = resolve_delisting_return(ev_merger)
    assert r_m.tier == DlretTier.TIER1_OBSERVED
    assert r_m.provenance == DlretProvenance.SEC_MERGER_CASH
    assert not r_m.is_imputed
    assert abs(r_m.dlret_fp64 - 0.10) <= 1e-15
    assert r_m.matured_at_ts_ns == 1_600_086_400_000_000_000

    # Unconsummated merger MUST NOT be promoted to Tier 1 observed!
    ev_uncons = DelistingEvent(
        asset_uid=1002,
        exchange="NASDAQ",
        last_traded_price=50.0,
        merger_cash_per_share=55.0,
        merger_consummated=False,
    )
    r_u = resolve_delisting_return(ev_uncons)
    assert r_u.tier == DlretTier.TIER2_EXCHANGE_PRIOR
    assert r_u.provenance == DlretProvenance.SHUMWAY_CALIBRATED_PRIOR
    assert r_u.is_imputed
    assert r_u.dlret_fp64 == -0.55

    # Tier 1 near-ruin (0 < G <= 1e-4) MUST preserve G - 1.0 and NOT collapse to -1.0!
    ev_near_ruin = DelistingEvent(
        asset_uid=1003,
        exchange="NASDAQ",
        last_traded_price=100.0,
        observed_terminal_price=0.005,  # G = 5e-5 <= 1e-4
    )
    r_nr = resolve_delisting_return(ev_near_ruin)
    assert r_nr.is_ruin_terminal
    assert abs(r_nr.ruin_recovery_factor - 5e-5) <= 1e-15
    assert abs(r_nr.dlret_fp64 - (5e-5 - 1.0)) <= 1e-15
    assert r_nr.dlret_fp64 != -1.0

    # P1-21: Consummated merger missing consummation OR filing timestamp MUST fail closed!
    with pytest.raises(ValueError, match="requires BOTH consummation_effective_ts_ns"):
        resolve_delisting_return(
            DelistingEvent(
                asset_uid=1009,
                exchange="NYSE",
                last_traded_price=50.0,
                merger_cash_per_share=55.0,
                merger_consummated=True,
                consummation_effective_ts_ns=1_600_000_000_000_000_000,
                filing_public_available_ts_ns=None,
            )
        )
    # P1-21: Bankruptcy 8-K filed 90d after exit matures at filing availability (NEVER backdated!)
    ev_bk_late = DelistingEvent(
        asset_uid=1010,
        exchange="NASDAQ",
        last_traded_price=10.0,
        is_bankruptcy_8k_103=True,
        delist_exit_ts_ns=1_600_000_000_000_000_000,
        filing_public_available_ts_ns=1_607_776_000_000_000_000,
    )
    r_bk_late = resolve_delisting_return(ev_bk_late)
    assert r_bk_late.matured_at_ts_ns == 1_607_776_000_000_000_000

    # 4-arm sensitivity sweep over identical inventory + P1-6 transparent unknown denominators!
    ev_unobs_nyse = DelistingEvent(asset_uid=1004, exchange="NYSE", last_traded_price=20.0)
    ev_unknown_ex = DelistingEvent(asset_uid=1005, exchange="UNKNOWN", last_traded_price=15.0)
    sweep = run_dlret_sensitivity_sweep([ev_merger, ev_uncons, ev_unobs_nyse, ev_unknown_ex])
    assert set(sweep.keys()) == {
        "calibrated_prior",
        "prior_minus_30pct",
        "prior_minus_55pct",
        "wipeout_minus_100pct",
    }
    for arm in sweep.values():
        assert arm.n_total == 4 and arm.n_observed == 1 and arm.n_imputed == 3
    cal_arm = sweep["calibrated_prior"]
    assert cal_arm.n_finite == 3 and cal_arm.n_unknown == 1
    assert math.isfinite(cal_arm.conditional_mean_dlret_fp64)
    assert math.isnan(cal_arm.full_population_mean_dlret_fp64)
    assert math.isnan(cal_arm.mean_dlret_fp64)
    assert "UNKNOWN" in cal_arm.unknown_treatment_policy
    # Explicit unknown fill policy computes exact full-population mean across all 4 rows
    sweep_fill = run_dlret_sensitivity_sweep(
        [ev_merger, ev_uncons, ev_unobs_nyse, ev_unknown_ex],
        unknown_treatment="fill_value",
        unknown_fill_dlret=-0.55,
    )
    assert math.isfinite(sweep_fill["calibrated_prior"].full_population_mean_dlret_fp64)
    assert sweep["wipeout_minus_100pct"].n_ruin_terminal == 3
    assert sweep["prior_minus_30pct"].mean_dlret_fp64 > sweep["prior_minus_55pct"].mean_dlret_fp64
    assert (
        sweep["prior_minus_55pct"].mean_dlret_fp64 > sweep["wipeout_minus_100pct"].mean_dlret_fp64
    )


# ===========================================================================
# 3. ASTRA TIER A WITNESS #3: `100 -> 90 + 10` Ex-Div Long/Short = 0.00e+00
# ===========================================================================


def test_witness_3_ex_dividend_100_to_90_plus_10_long_short_zero_error() -> None:
    """Astra Witness #3: 100 -> 90 + 10 gives literal 0.00e+00 error for long/short/reinvest."""
    # 1. Exact formula: 1 + r_t = k_t * (P_t + d_t) / P_{t-1}
    assert exact_holding_return(100.0, 90.0, split_ratio=1.0, dividend_per_new_share=10.0) == 0.0
    assert exact_holding_return(100.0, 45.0, split_ratio=2.0, dividend_per_new_share=5.0) == 0.0
    f_div = exact_dividend_reinvestment_factor(90.0, 10.0)
    assert abs((90.0 * f_div) / 100.0 - 1.0) == 0.0

    # 2. Surgical fix in `adjust_dolt_ohlcv_causal` (eradicating legacy -1% bug!)
    ep = np.array([19_000, 19_001, 19_002], dtype=np.int64)
    px = np.array([100.0, 90.0, 90.0], dtype=np.float64)
    vol = np.array([1e6, 1e6, 1e6], dtype=np.float64)
    adj = adjust_dolt_ohlcv_causal(ep, px, px, px, px, vol, dividends=[(19_001, 10.0)])
    c_adj = adj["close_adj"].astype(np.float64)
    r_ex = c_adj[1] / c_adj[0] - 1.0
    assert abs(r_ex) == 0.0  # Literal 0.00e+00 (old buggy formula gave -0.01 = -1%!)
    # Verify split + dividend simultaneously: 2-for-1 split + $5 div per new share on 100 -> 45
    px_sp = np.array([100.0, 45.0, 45.0], dtype=np.float64)
    adj_sp = adjust_dolt_ohlcv_causal(
        ep, px_sp, px_sp, px_sp, px_sp, vol, splits=[(19_001, 2.0)], dividends=[(19_001, 5.0)]
    )
    c_sp = adj_sp["close_adj"].astype(np.float64)
    assert abs(c_sp[1] / c_sp[0] - 1.0) == 0.0

    # 3. Authoritative i128 ledger: LONG cash book (ex-date receivable -> pay-date cash)
    uid = GOLDEN_UID_A
    led_long = CorporateActionLedgerV15(initial_cash=100.0)
    led_long.execute_trade(uid, delta_qty=1.0, exec_price=100.0)
    eq_pre = led_long.total_equity_femto({uid: 100.0})
    rec_l = led_long.apply_ex_dividend(
        "DIV-001", uid, 10.0, 90.0, ex_date_iso="2023-05-02", pay_date_iso="2023-05-16"
    )
    assert rec_l is not None and not rec_l.is_short_pil
    assert led_long.total_equity_femto({uid: 90.0}) - eq_pre == 0  # EXACT 0 femto-units!
    assert led_long.open_receivables_femto() == 10 * 10**15
    assert led_long.cash_femto == 0
    # P1-5: Premature settlement before pay_date OR missing settlement clock rejected fail-closed!
    with pytest.raises(ValueError, match="settlement_date_iso or settlement_ts_ns is required"):
        led_long.settle_dividend_pay_date("DIV-001")
    with pytest.raises(ValueError, match="before pay_date"):
        led_long.settle_dividend_pay_date("DIV-001", settlement_date_iso="2023-05-15")
    led_long.settle_dividend_pay_date("DIV-001", settlement_date_iso="2023-05-16")
    assert led_long.open_receivables_femto() == 0
    assert led_long.cash_femto == 10 * 10**15
    assert led_long.total_equity_femto({uid: 90.0}) - eq_pre == 0  # EXACT 0 femto-units!
    with pytest.raises(DuplicateCorporateEventError):
        led_long.settle_dividend_pay_date("DIV-001", settlement_date_iso="2023-05-16")

    # 4. Authoritative i128 ledger: LONG with ex-date reinvestment advance reconciliation
    led_reinv = CorporateActionLedgerV15(initial_cash=100.0)
    led_reinv.execute_trade(uid, delta_qty=1.0, exec_price=100.0)
    eq_pre_r = led_reinv.total_equity_femto({uid: 100.0})
    led_reinv.apply_ex_dividend(
        "DIV-REINV",
        uid,
        10.0,
        90.0,
        ex_date_iso="2023-05-02",
        pay_date_iso="2023-05-16",
        reinvest_on_ex_date=True,
    )
    assert led_reinv.total_equity_femto({uid: 90.0}) - eq_pre_r == 0
    led_reinv.settle_dividend_pay_date("DIV-REINV", settlement_date_iso="2023-05-16")
    assert led_reinv.open_receivables_femto() == 0
    assert led_reinv.open_reinvest_advances_femto() == 0
    assert led_reinv.total_equity_femto({uid: 90.0}) - eq_pre_r == 0

    # 5. Authoritative i128 ledger: SHORT position with mandatory PIL payable -> pay-date cash debit
    # P1-5: Rejected short reinvestment MUST NOT consume event_id (corrected retry succeeds!)
    led_short = CorporateActionLedgerV15(initial_cash=100.0)
    led_short.execute_trade(uid, delta_qty=-1.0, exec_price=100.0)
    eq_pre_s = led_short.total_equity_femto({uid: 100.0})
    with pytest.raises(ValueError, match="cannot reinvest dividend on a short position"):
        led_short.apply_ex_dividend(
            "DIV-PIL",
            uid,
            10.0,
            90.0,
            ex_date_iso="2023-05-02",
            pay_date_iso="2023-05-16",
            reinvest_on_ex_date=True,
        )
    rec_s = led_short.apply_ex_dividend(
        "DIV-PIL", uid, 10.0, 90.0, ex_date_iso="2023-05-02", pay_date_iso="2023-05-16"
    )
    assert rec_s is not None and rec_s.is_short_pil
    assert led_short.open_receivables_femto() == -10 * 10**15
    assert led_short.total_equity_femto({uid: 90.0}) - eq_pre_s == 0  # EXACT 0 femto-units!
    led_short.settle_dividend_pay_date("DIV-PIL", settlement_date_iso="2023-05-16")
    assert led_short.open_receivables_femto() == 0
    assert led_short.cash_femto == 190 * 10**15
    assert led_short.total_equity_femto({uid: 90.0}) - eq_pre_s == 0  # EXACT 0 femto-units!


# ===========================================================================
# 4. ASTRA TIER A WITNESS #5: 3 Exact Shifted H_1Y `120/120/252` Pre-2024 Calendars
# ===========================================================================


def test_witness_5_shifted_h1y_pre2024_calendars_us_cn_crypto() -> None:
    """Astra Witness #5: exact 120/120/252 shifted H_1Y calendars across US/CN/CRYPTO (< 2024)."""
    # Part A: Exact real-disk verification matching §16.2 L1042-1044 date-for-date!
    expected_spec = {
        ("US", MarketId.US_EQ): (
            "2017-12-14",
            ("2018-12-27", "2019-06-19"),
            ("2020-06-29", "2020-12-16"),
            ("2021-12-28", "2022-12-27"),
            "2023-12-29",
        ),
        ("CN", MarketId.CN_A): (
            "2017-09-27",
            ("2018-10-25", "2019-04-22"),
            ("2020-05-18", "2020-11-11"),
            ("2021-12-03", "2022-12-15"),
            "2023-12-29",
        ),
        ("CRYPTO", MarketId.CRYPTO_24X7): (
            "2018-08-08",
            ("2019-08-15", "2019-12-12"),
            ("2020-12-18", "2021-04-16"),
            ("2022-04-23", "2022-12-30"),
            "2023-12-31",
        ),
    }

    for (mkt_dir, mkt_id), (tr_end, val_b, cal_b, ev_b, last_ex) in expected_spec.items():
        ep_path = DATASET_V14_ROOT / "grid" / mkt_dir / "session_epochs.npy"
        if ep_path.is_file():
            epochs = np.load(ep_path)
            cal = build_shifted_h1y_pre2024_calendar(
                epochs,
                mkt_id,
                n_val=120,
                n_cal=120,
                n_eval=252,
                embargo_sessions=5,
                execution_clock=ExecutionClock.NEXT_OPEN,
            )
            assert cal.val.n_decisions == 120
            assert cal.cal.n_decisions == 120
            assert cal.eval.n_decisions == 252
            assert cal.train.end_date_iso == tr_end
            assert (cal.val.start_date_iso, cal.val.end_date_iso) == val_b
            assert (cal.cal.start_date_iso, cal.cal.end_date_iso) == cal_b
            assert (cal.eval.start_date_iso, cal.eval.end_date_iso) == ev_b
            assert cal.last_theoretical_exit_date_iso == last_ex
            assert cal.max_label_avail_ts_ns < SEAL_CUTOFF_TS_NS
            # Verify exact 5-session embargo between every phase pair
            assert cal.val.start_idx - cal.train.last_exit_idx - 1 == 5
            assert cal.cal.start_idx - cal.val.last_exit_idx - 1 == 5
            assert cal.eval.start_idx - cal.cal.last_exit_idx - 1 == 5

    # Part B: Synthetic standalone verification for all 3 markets (runs even without disk mount)
    epoch0 = dt.date(1970, 1, 1)
    d_end_eq = (dt.date(2023, 12, 29) - epoch0).days
    d_end_cr = (dt.date(2023, 12, 31) - epoch0).days
    for mkt_id, d_end in (
        (MarketId.US_EQ, d_end_eq),
        (MarketId.CN_A, d_end_eq),
        (MarketId.CRYPTO_24X7, d_end_cr),
    ):
        syn_ep = np.arange(d_end - 2500, d_end + 1, dtype=np.int64)
        cal_s = build_shifted_h1y_pre2024_calendar(syn_ep, mkt_id)
        assert (cal_s.val.n_decisions, cal_s.cal.n_decisions, cal_s.eval.n_decisions) == (
            120,
            120,
            252,
        )
        assert cal_s.max_label_avail_ts_ns < SEAL_CUTOFF_TS_NS
        cal_s.verify_zero_overlap_and_seal()

    # Reject any holdout_2024 epoch >= 19723!
    with pytest.raises(SealViolationError):
        build_shifted_h1y_pre2024_calendar(
            np.arange(PRE_2024_EPOCH_DAY - 2000, PRE_2024_EPOCH_DAY + 1, dtype=np.int64),
            MarketId.US_EQ,
        )


# ===========================================================================
# 5. Unified 13-Attribute TypedScalarField, DataVintage, ToolRegistry & Types
# ===========================================================================


def test_typed_scalar_field_13_attributes_tool_collisions_and_data_vintage() -> None:
    assert len(TYPED_SCALAR_ATTRIBUTE_NAMES) == 13
    assert MarketId.US == MarketId.US_EQ == 1
    assert MarketId.CN == MarketId.CN_A == 2
    assert MarketId.CRYPTO == MarketId.CRYPTO_24X7 == 3
    assert EraTag.ERA_ABSENT == -1

    # Tradability bits reserved 12..15 must be 0
    valid_bits = int(
        TradabilityBit.TRADED
        | TradabilityBit.BUY_EXEC
        | TradabilityBit.SSR_ACTIVE
        | TradabilityBit.RECALL_PENDING
    )
    assert assert_tradability_bits(valid_bits) == valid_bits
    with pytest.raises(ValueError, match="reserved"):
        assert_tradability_bits(valid_bits | (1 << 12))

    # Reject float/bool timestamps and Mode A >= 2024 seal violation
    with pytest.raises(TypeError):
        assert_utc_ns_int64(1_700_000_000.0)
    with pytest.raises(TypeError):
        assert_utc_ns_int64(True)
    with pytest.raises(SealViolationError):
        assert_utc_ns_int64(SEAL_CUTOFF_TS_NS, data_mode=DataMode.MODE_A_PRE2024)

    # T11..T14 bare tool ID collision guard
    for bare in ("T11", "T12", "T13", "T14"):
        with pytest.raises(AmbiguousToolIdError):
            ToolProvenance(bare, "1.0.0", "deadbeef")
    reg_tools = ToolRegistryV15()
    prov = ToolProvenance("carbon_T11_woodbury_eigen_v1", "1.0.0", "0123456789abcdef")
    reg_tools.register(prov)
    assert reg_tools.resolve("carbon_T11_woodbury_eigen_v1") == prov
    with pytest.raises(AmbiguousToolIdError):
        reg_tools.resolve("T11")

    # DataVintage allows backfill retrieved_at >= 2024 while public_avail & arrival <= dec < 2024
    dec_ns = 1_700_000_000_000_000_000
    dv = DataVintage(
        period_end_ts_ns=dec_ns - 86_400_000_000_000,
        public_available_ts_ns=dec_ns - 3_600_000_000_000,
        historical_arrival_ts_ns=dec_ns - 1_800_000_000_000,
        retrieved_at_ts_ns=SEAL_CUTOFF_TS_NS
        + 86_400_000_000_000,  # Legitimate 2024 backfill download!
        decision_cutoff_ts_ns=dec_ns,
        ts_precision=TimestampPrecision.EXACT_NS,
        data_mode=DataMode.MODE_A_PRE2024,
        revision_seq=0,
        edition_sha256="a" * 64,
        source_ledger_sha256="b" * 64,
    )
    assert dv.retrieved_at_ts_ns > SEAL_CUTOFF_TS_NS
    # Arrival AFTER decision (09:59 pub, 10:05 arrival, 10:00 decision) MUST fail closed!
    with pytest.raises(ValueError, match="historical_arrival_ts_ns"):
        DataVintage(
            period_end_ts_ns=dec_ns - 7_200_000_000_000,
            public_available_ts_ns=dec_ns - 60_000_000_000,
            historical_arrival_ts_ns=dec_ns + 300_000_000_000,
            retrieved_at_ts_ns=SEAL_CUTOFF_TS_NS + 1,
            decision_cutoff_ts_ns=dec_ns,
            ts_precision=TimestampPrecision.EXACT_NS,
            data_mode=DataMode.MODE_A_PRE2024,
            revision_seq=0,
            edition_sha256="a" * 64,
            source_ledger_sha256="b" * 64,
        )

    # 13-attribute TypedScalarField + registry slot check + NaN/Inf rejection
    fld = TypedScalarField(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1D,
        scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
        return_kind=ReturnKind.RAW_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quantile_level_ppm=-1,
        decision_ts_ns=dec_ns,
        vintage_and_arrival_ts_ns=(dec_ns - 1_000, None),
        label_window_ns=(dec_ns, dec_ns + 86_400_000_000_000, dec_ns + 86_400_000_000_000),
        expires_at_ts_ns=dec_ns + 60_000_000_000,
        tool_provenance=prov,
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=0.0125,
    )
    assert len(fld.attribute_tuple()) == 13
    slot_reg = TypedScalarRegistry()
    slot_reg.register_slot(
        "us_h1d_raw_point",
        TypedScalarSlotSpec(
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1D,
            scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
            return_kind=ReturnKind.RAW_SIMPLE,
            execution_clock=ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=-1,
            require_fresh_or_stale=True,
        ),
    )
    slot_reg.validate(
        "us_h1d_raw_point", fld, expected_asset_uid=GOLDEN_UID_A, now_ts_ns=dec_ns + 10
    )
    with pytest.raises(SemanticMismatchError):
        slot_reg.validate("us_h1d_raw_point", fld, now_ts_ns=dec_ns + 60_000_000_001)
    with pytest.raises(SemanticMismatchError):
        TypedScalarField(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1D,
            scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
            return_kind=ReturnKind.RAW_SIMPLE,
            execution_clock=ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=-1,
            decision_ts_ns=dec_ns,
            vintage_and_arrival_ts_ns=(dec_ns - 1_000, None),
            label_window_ns=(dec_ns, dec_ns + 10, dec_ns + 10),
            expires_at_ts_ns=dec_ns + 10,
            tool_provenance=prov,
            presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
            value_fp64=float("nan"),
        )


# ===========================================================================
# 6. 10-Slot Horizons, Log Telescoping, 19Q Jensen Quadrature & Anti-sqrt(h)
# ===========================================================================


def test_10_slot_horizons_log_telescoping_19q_jensen_and_ban_sqrt_h() -> None:
    assert len(CANONICAL_10_HORIZONS) == 10
    assert abs(math.fsum(CANONICAL_19Q_WEIGHTS) - 1.0) <= 1e-15

    # Lognormal benchmark from §17.4 B L1171: mu_log=-0.02, sigma_log=0.40
    mu_log, sig_log = -0.02, 0.40
    exact_simple = math.exp(mu_log + 0.5 * sig_log * sig_log) - 1.0  # +6.183655%
    q19 = [mu_log + sig_log * float(norm.ppf(tau)) for tau in CANONICAL_19Q_TAUS]
    quad_simple = expected_simple_from_19q_log(q19, return_kind=ReturnKind.LOG_INCREMENT)
    err_bps = abs(exact_simple - quad_simple) * 1e4
    naive_err_bps = abs(exact_simple - math.expm1(mu_log)) * 1e4
    assert abs(quad_simple - 0.06048670) < 1e-6
    assert err_bps < 15.0  # 13.4985 bps <= 15 bps!
    assert naive_err_bps > 800.0  # Naive expm1(mu) fails by 816.4 bps!

    # TypeError if called with non-LOG_INCREMENT (§12.4 invariant #6)
    with pytest.raises(TypeError):
        expected_simple_from_19q_log(q19, return_kind=ReturnKind.RAW_SIMPLE)

    # Ruin mixture & flat atoms allowed
    flat_q = [0.0] * 19
    assert (
        abs(expected_simple_from_19q_log(flat_q, p_ruin=0.10, ruin_recovery_mean=0.0) - (-0.10))
        <= 1e-15
    )
    assert (
        abs(
            expected_simple_from_19q_log(flat_q, p_ruin=0.10, ruin_recovery_mean=5e-5)
            - (0.10 * (5e-5 - 1.0))
        )
        <= 1e-15
    )

    # Log-space telescoping exactness on survivors + bankruptcy vs near-ruin
    segs = [1.02, 0.97, 1.05, 0.99, 1.03]
    l_tot, s_tot, is_ruin, rec_g = telescoping_log_returns(segs)
    assert not is_ruin and rec_g == 0.0
    assert abs(math.exp(l_tot) - math.prod(segs)) <= 1e-15
    assert abs(s_tot - (math.prod(segs) - 1.0)) <= 1e-15

    l_bk, s_bk, is_bk, rec_bk = telescoping_log_returns([1.05, 0.0])
    assert math.isnan(l_bk) and s_bk == -1.0 and is_bk and rec_bk == 0.0

    l_nr, s_nr, is_nr, rec_nr = telescoping_log_returns([0.01, 0.005])  # G = 5e-5 <= 1e-4
    assert (
        math.isnan(l_nr)
        and is_nr
        and abs(rec_nr - 5e-5) <= 1e-15
        and abs(s_nr - (5e-5 - 1.0)) <= 1e-15
    )

    # Intraday forbids CLOSE_TO_CLOSE_LEGACY & CN H_4H vs H_1D dedup keys stay distinct
    dec_ns = 1_700_000_000_000_000_000
    with pytest.raises(ValueError, match="forbids ExecutionClock.CLOSE_TO_CLOSE_LEGACY"):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_5M,
            return_kind=ReturnKind.RAW_SIMPLE,
            execution_clock=ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
            decision_ts_ns=dec_ns,
            entry_ts_ns=dec_ns,
            exit_ts_ns=dec_ns + 300_000_000_000,
            settle_ts_ns=dec_ns + 300_000_000_000,
            label_avail_ts_ns=dec_ns + 300_000_000_000,
            as_of_cutoff_ts_ns=dec_ns + 600_000_000_000,
            is_matured=True,
            value_fp64=0.001,
        )

    # Mode A seal rejects H_1Y label maturing in 2024 if marked is_matured=True
    with pytest.raises(SealViolationError):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1Y,
            return_kind=ReturnKind.RAW_SIMPLE,
            execution_clock=ExecutionClock.NEXT_OPEN,
            decision_ts_ns=dec_ns,
            entry_ts_ns=dec_ns + 86_400_000_000_000,
            exit_ts_ns=SEAL_CUTOFF_TS_NS + 86_400_000_000_000,
            settle_ts_ns=SEAL_CUTOFF_TS_NS + 86_400_000_000_000,
            label_avail_ts_ns=SEAL_CUTOFF_TS_NS + 86_400_000_000_000,
            as_of_cutoff_ts_ns=SEAL_CUTOFF_TS_NS - 1,
            is_matured=True,
            value_fp64=0.10,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Strict ban on y1 * sqrt(h) fabrication!
    rng = np.random.default_rng(7)
    y1 = rng.normal(0.0, 0.02, size=50)
    with pytest.raises(ForbiddenHorizonScalingError):
        assert_no_sqrt_h_scaling(y1, y1 * math.sqrt(21.0), horizon_steps=21)
    assert_no_sqrt_h_scaling(y1, rng.normal(0.0, 0.08, size=50), horizon_steps=21)

    # Maturity mask 3D separates M_valid (includes ruin) from M_log (excludes ruin)
    mat_arr = np.array([[dec_ns - 10, dec_ns + 10], [dec_ns - 5, dec_ns - 5]], dtype=np.int64)
    abs_arr = np.zeros((2, 2), dtype=np.int64)
    ruin_arr = np.array([[False, False], [True, False]], dtype=bool)
    m_val, m_log = infer_horizon_maturity_mask_v15(mat_arr, abs_arr, ruin_arr, dec_ns)
    assert bool(m_val[0, 0]) and not bool(m_val[0, 1])
    assert bool(m_val[1, 0]) and not bool(
        m_log[1, 0]
    )  # Ruin stays in M_valid, masked out of M_log!


def test_12_horizon_superset_h1m_h30m_pentatemporal_and_pre1992_era_absent() -> None:
    """Verify 10-slot TradingView spec stays intact while 12-horizon superset adds H_1M & H_30M."""
    # 1. Exact 10-slot TradingView wire codes 0..9 unchanged
    assert len(CANONICAL_10_HORIZONS) == 10
    assert [int(h) for h in CANONICAL_10_HORIZONS] == list(range(10))

    # 2. Exact 12-horizon superset ordering & 12->10 lossless projection
    assert len(CANONICAL_12_HORIZONS) == 12
    assert CANONICAL_12_HORIZON_CODES == (
        "H_1M",
        "H_5M",
        "H_15M",
        "H_30M",
        "H_1H",
        "H_4H",
        "H_1D",
        "H_O2O",
        "H_1W",
        "H_1MTH",
        "H_3MTH",
        "H_1Y",
    )
    assert (
        tuple(CANONICAL_12_HORIZONS[i] for i in HORIZON_12_TO_10_INDICES) == CANONICAL_10_HORIZONS
    )

    # 3. P1-1: Strict vocabulary rejects ambiguous "H_1M"/"H_3M"; explicit vocab & aliases work!
    with pytest.raises(ValueError, match="ambiguous horizon string"):
        resolve_horizon_id("H_1M")
    with pytest.raises(ValueError, match="ambiguous horizon string"):
        resolve_horizon_id("H_3M")
    assert resolve_horizon_id("H_1MIN") == HorizonId.H_1MIN
    assert resolve_horizon_id("H_1M", vocabulary="12_slot") == HorizonId.H_1MIN
    assert resolve_horizon_id("H_1M", superset_12=True) == HorizonId.H_1MIN
    assert resolve_horizon_id(HorizonSlot12.H_1M) == HorizonId.H_1MIN
    assert resolve_horizon_id("H_30M") == HorizonId.H_30M
    assert resolve_horizon_id(HorizonSlot12.H_30M) == HorizonId.H_30M
    assert resolve_horizon_id("H_1MTH") == HorizonId.H_1MTH
    assert resolve_horizon_id("H_1M", vocabulary="10_slot") == HorizonId.H_1M
    assert resolve_horizon_id("H_1M", superset_12=False) == HorizonId.H_1M
    assert normalize_horizon_code_12("H_1MIN") == "H_1M"
    assert is_intraday_horizon("H_1MIN") is True
    assert is_intraday_horizon(HorizonSlot12.H_1M) is True
    assert is_intraday_horizon("H_1MTH") is False
    assert HORIZON_12_DEFINITIONS["H_1M"].active_minutes == 1
    assert HORIZON_12_DEFINITIONS["H_30M"].active_minutes == 30
    assert HORIZON_12_DEFINITIONS["H_1MTH"].equity_sessions == 21
    assert HORIZON_12_DEFINITIONS["H_1MTH"].crypto_days == 30
    assert HORIZON_DEFINITIONS[HorizonId.H_1MIN].slot_index_12 == 0
    assert HORIZON_DEFINITIONS[HorizonId.H_30M].slot_index_12 == 3

    # P1-1: H_7D resolves by exact 7 civil days (rolling over holidays/weekends, NOT fixed 5!)
    # 2023-11-20 Mon, 21 Tue, 22 Wed, [23 Thu Thanksgiving], 24 Fri, 27 Mon, 28 Tue
    ep_tg = np.array(
        [(dt.date(2023, 11, d) - dt.date(1970, 1, 1)).days for d in (20, 21, 22, 24, 27, 28, 29)],
        dtype=np.int64,
    )
    # Mon Nov 20 + 7 civil days = Mon Nov 27 (index 4 — only 4 trading sessions, NOT 5!)
    assert resolve_weekly_h7d_exit_session_idx(ep_tg, 0) == 4
    assert HORIZON_DEFINITIONS[HorizonId.H_7D].civil_days == 7

    # P0-6: Crypto daily close is exact next-day 00:00:00Z (NEVER 1ns early!)
    assert session_open_ts_ns(MarketId.CRYPTO_24X7, PRE_2024_EPOCH_DAY - 1) < SEAL_CUTOFF_TS_NS
    assert session_close_ts_ns(MarketId.CRYPTO_24X7, PRE_2024_EPOCH_DAY - 1) == SEAL_CUTOFF_TS_NS

    # 4. P0-11: Exchange calendar validation!
    # Saturday 2023-07-22 04:26:40 UTC MUST be REJECTED for US_EQ (closed exchange!)
    sat_2023_ns = 1_690_000_000_000_000_000  # Saturday 2023-07-22 04:26:40 UTC
    for code in ("H_1MIN", "H_5M", "H_15M", "H_30M", "H_1H", "H_4H"):
        with pytest.raises(ValueError, match="closed on weekend"):
            build_intraday_horizon_label_spec(
                asset_uid=GOLDEN_UID_A,
                market_id=MarketId.US_EQ,
                horizon=code,
                decision_ts_ns=sat_2023_ns,
                as_of_cutoff_ts_ns=sat_2023_ns + 5 * 3_600_000_000_000,
                value_fp64=0.0012,
            )

    # Valid Monday US_EQ RTH 2023-07-24 09:30:00 ET (13:30:00 UTC) succeeds for all 6 intraday slots
    mon_open_utc = dt.datetime(2023, 7, 24, 13, 30, 0, tzinfo=dt.UTC)
    dec_mon_ns = (
        int((mon_open_utc - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)).total_seconds()) * 10**9
    )
    asof_mon_ns = dec_mon_ns + 6 * 3_600_000_000_000
    for code, expected_min in (
        ("H_1M", 1),
        ("H_5M", 5),
        ("H_15M", 15),
        ("H_30M", 30),
        ("H_1H", 60),
        ("H_4H", 240),
    ):
        spec = build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon=code,
            vocabulary="12_slot",
            decision_ts_ns=dec_mon_ns,
            as_of_cutoff_ts_ns=asof_mon_ns,
            value_fp64=0.0012,
            entry_lag_ns=0,
            settle_lag_ns=500_000_000,
            avail_lag_ns=250_000_000,
            observed_active_minutes=expected_min,
            has_executable_quote=True,
        )
        assert spec.is_matured is True
        assert spec.era_tag == EraTag.FRESH
        assert spec.exit_ts_ns - spec.entry_ts_ns == expected_min * 60_000_000_000
        assert (
            spec.decision_ts_ns
            <= spec.entry_ts_ns
            < spec.exit_ts_ns
            < spec.settle_ts_ns
            < spec.label_avail_ts_ns
        )
        # Intraday H_1M & H_30M forbid CLOSE_TO_CLOSE_LEGACY
        with pytest.raises(ValueError, match="forbids ExecutionClock.CLOSE_TO_CLOSE_LEGACY"):
            build_intraday_horizon_label_spec(
                asset_uid=GOLDEN_UID_A,
                market_id=MarketId.US_EQ,
                horizon=code,
                vocabulary="12_slot",
                decision_ts_ns=dec_mon_ns,
                as_of_cutoff_ts_ns=asof_mon_ns,
                value_fp64=0.0012,
                execution_clock=ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
            )

    # US 150-min stub (13:30 ET = 17:30 UTC -> only 150 min before 16:00 ET) MUST reject H_4H!
    stub_ns = dec_mon_ns + 4 * 3_600_000_000_000  # 13:30 ET (150 min left)
    with pytest.raises(ValueError, match="only 150.0 min remain"):
        build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon="H_4H",
            decision_ts_ns=stub_ns,
            as_of_cutoff_ts_ns=asof_mon_ns,
            value_fp64=0.001,
        )
    # US NYSE early close (Black Friday 2023-11-24, 13:00 ET = 210 min) rejects H_4H!
    assert is_us_nyse_early_close_date(dt.date(2023, 11, 24))
    assert is_us_nyse_holiday_date(dt.date(2023, 11, 23))
    bf_open = dt.datetime(2023, 11, 24, 14, 30, 0, tzinfo=dt.UTC)  # 09:30 EST
    bf_ns = int((bf_open - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)).total_seconds()) * 10**9
    with pytest.raises(ValueError, match="only 210.0 min remain"):
        build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon="H_4H",
            decision_ts_ns=bf_ns,
            as_of_cutoff_ts_ns=bf_ns + 5 * 3_600_000_000_000,
            value_fp64=0.001,
        )
    # CN_A lunch break: 11:15 CST + 30m = 13:15 CST (skips 90m lunch); lunch entry rejected!
    cn_1115 = dt.datetime(2023, 7, 24, 3, 15, 0, tzinfo=dt.UTC)  # 11:15 CST
    cn_1115_ns = int((cn_1115 - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)).total_seconds()) * 10**9
    cn_exit_30m = resolve_intraday_active_window_ns(MarketId.CN_A, cn_1115_ns, 30)
    cn_1315 = dt.datetime(2023, 7, 24, 5, 15, 0, tzinfo=dt.UTC)  # 13:15 CST
    assert (
        cn_exit_30m
        == int((cn_1315 - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)).total_seconds()) * 10**9
    )
    cn_lunch = dt.datetime(2023, 7, 24, 4, 0, 0, tzinfo=dt.UTC)  # 12:00 CST (lunch!)
    cn_lunch_ns = int((cn_lunch - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)).total_seconds()) * 10**9
    with pytest.raises(ValueError, match="lunch break"):
        resolve_intraday_active_window_ns(MarketId.CN_A, cn_lunch_ns, 15)
    # Insufficient observed active minutes or missing executable quote fails closed!
    with pytest.raises(ValueError, match="observed tape/quote gate"):
        build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.CRYPTO_24X7,
            horizon="H_4H",
            decision_ts_ns=sat_2023_ns,
            as_of_cutoff_ts_ns=sat_2023_ns + 5 * 3_600_000_000_000,
            value_fp64=0.002,
            observed_active_minutes=180,
        )

    # 5. Pre-1992 intraday horizons MUST emit [ERA_ABSENT] = -1 & fail-closed if marked FRESH!
    dec_1985_ns = INTRADAY_ERA_START_TS_NS - 7 * 365 * 86_400 * 1_000_000_000  # ~1985
    asof_1985_ns = dec_1985_ns + 86_400 * 1_000_000_000
    for code in ("H_1M", "H_5M", "H_15M", "H_30M", "H_1H", "H_4H"):
        absent = build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon=code,
            vocabulary="12_slot",
            decision_ts_ns=dec_1985_ns,
            as_of_cutoff_ts_ns=asof_1985_ns,
            value_fp64=0.005,
        )
        assert int(absent.era_tag) == -1
        assert absent.era_tag == EraTag.ERA_ABSENT
        assert absent.absent_reason == LabelAbsentReason.ERA_ABSENT
        assert absent.is_matured is False
        assert math.isnan(absent.value_fp64)

    # P1-20: ShiftedH1YCalendar labeled THEORETICAL_GRID_ONLY + per-asset maturity partition!
    syn_ep = np.arange(PRE_2024_EPOCH_DAY - 1_700, PRE_2024_EPOCH_DAY, dtype=np.int64)
    cal_g = build_shifted_h1y_pre2024_calendar(syn_ep, MarketId.US_EQ)
    assert cal_g.calendar_basis == "THEORETICAL_GRID_ONLY"
    assert cal_g.is_theoretical_grid_only is True
    tr_mat = np.ones((syn_ep.size, 3), dtype=bool)
    tr_mat[cal_g.eval.start_idx + 10 :, 1] = False  # Asset 1 delists early during eval!
    tr_mat[cal_g.eval.start_idx + 10 :, 2] = False  # Asset 2 delists early with late 2024 filing!
    dl_idx = np.array([-1, cal_g.eval.start_idx + 9, cal_g.eval.start_idx + 9], dtype=np.int64)
    dl_avail = np.array(
        [
            INT64_MIN_SENTINEL,
            session_open_ts_ns(MarketId.US_EQ, int(syn_ep[-5])),
            SEAL_CUTOFF_TS_NS + 10,
        ],
        dtype=np.int64,
    )
    surv_avail_g = np.array(
        [session_open_ts_ns(MarketId.US_EQ, int(d)) for d in syn_ep], dtype=np.int64
    )
    per_asset = evaluate_per_asset_h1y_maturity(
        cal_g,
        syn_ep,
        tr_mat,
        dlret_exit_idx=dl_idx,
        dlret_avail_ts_ns=dl_avail,
        survivor_avail_ts_ns=surv_avail_g,
    )
    ev_s = per_asset["eval"]
    assert ev_s.n_eligible_survivor_matured == cal_g.eval.n_decisions  # Asset 0 survives all eval
    assert ev_s.n_dlret_resolved_matured > 0  # Asset 1 matured pre-2024 DLRET
    assert ev_s.n_immature > 0  # Asset 2 post-2024 filing stays immature!
    assert ev_s.n_untradeable_entry > 0  # Assets 1 & 2 after exit are untradeable!

    with pytest.raises(ValueError, match="before 1992-01-01Z MUST carry era_tag=EraTag.ERA_ABSENT"):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1MIN,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
            decision_ts_ns=dec_1985_ns,
            entry_ts_ns=dec_1985_ns,
            exit_ts_ns=dec_1985_ns + 60_000_000_000,
            settle_ts_ns=dec_1985_ns + 60_000_000_000,
            label_avail_ts_ns=dec_1985_ns + 60_000_000_000,
            as_of_cutoff_ts_ns=asof_1985_ns,
            is_matured=True,
            value_fp64=0.001,
            era_tag=EraTag.FRESH,
        )

    # 6. Pre-1992 daily/annual horizons remain validly FRESH (1926+ history exists!)
    daily_1985 = HorizonLabelSpec(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1D,
        return_kind=ReturnKind.LOG_INCREMENT,
        execution_clock=ExecutionClock.NEXT_OPEN,
        decision_ts_ns=dec_1985_ns,
        entry_ts_ns=dec_1985_ns,
        exit_ts_ns=dec_1985_ns + 86_400 * 1_000_000_000,
        settle_ts_ns=dec_1985_ns + 86_400 * 1_000_000_000,
        label_avail_ts_ns=dec_1985_ns + 86_400 * 1_000_000_000,
        as_of_cutoff_ts_ns=asof_1985_ns,
        is_matured=True,
        value_fp64=0.01,
        era_tag=EraTag.FRESH,
    )
    assert daily_1985.is_matured is True

    # 7. MT15 TLV round-trip works seamlessly for additive H_1MIN & H_30M wire codes
    from dataclasses import replace

    base_ticket = build_golden_v1_ticket()
    for additive_h in (HorizonId.H_1MIN, HorizonId.H_30M):
        t_add = replace(
            base_ticket,
            horizon_id=additive_h,
            execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
        )
        wire = encode_mt15_ticket(t_add)
        decoded = decode_mt15_ticket(wire)
        assert decoded.horizon_id == additive_h
        assert decoded == t_add


# ===========================================================================
# 7. Unified IndifferenceBounds (FX_out/FX_in, Hedged 112 vs 102, Q_be vs Q_marg)
# ===========================================================================


def test_indifference_bounds_fx_hedged_borrow_and_three_sizes() -> None:
    # Witness A (Pass #5 P0-2): P_mid=100, FX_in=1.0, FX_out=0.8 unhedged local -> p_long == 80.0
    res_fx = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=978,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
            fx_mode=FxMode.UNHEDGED_SEPARATE_EXIT_FX,
            p_mid_primary=100.0,
            p_ask_primary=79.5,
            p_bid_primary=79.0,
            r_hat_cons_long=0.0,
            r_hat_cons_short=0.0,
            reference_notional_base=100_000.0,
            fx_in_primary=1.0,
            fx_out_scen_primary=0.8,
            stock_borrow_rate_primary_annual=0.0,
            adv_base_primary=1e8,
        )
    )
    assert abs(res_fx.p_indiff_long - 80.0) <= 1e-12
    assert abs(res_fx.equilibrium_residual_long) <= 1e-12
    assert abs(res_fx.equilibrium_residual_short) <= 1e-12
    assert res_fx.price_tag == "RAW_ENTRY_LIMIT"

    # Witness B (§12.7 L638): beta=1, P0=100, mkt=+10%, resid=+2% -> 112 gross vs 102 hedged equiv
    hedge_leg = HedgeLegSpec(
        hedge_currency_id=840,
        instrument_type=InstrumentType.INDEX_ETF_HEDGE,
        p_mid_hedge=400.0,
        p_in_hedge=400.0,
        r_mkt_scen=0.10,
        stock_borrow_rate_annual=0.0,
        adv_base_hedge=1e9,
    )
    res_h = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.1,
            p_bid_primary=99.9,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.02,
            reference_notional_base=100_000.0,
            beta_t=1.0,
            stock_borrow_rate_primary_annual=0.0,
            adv_base_primary=1e8,
            hedge_leg=hedge_leg,
        )
    )
    assert abs(res_h.projected_gross_exit_price_long - 112.0) <= 1e-12
    assert res_h.hedged_economic_equivalent_price_long is not None
    assert abs(res_h.hedged_economic_equivalent_price_long - 102.0) <= 1e-12
    assert res_h.price_tag == "HEDGED_ECONOMIC_EQUIVALENT_PRICE"
    assert abs(res_h.equilibrium_residual_long) <= 1e-12
    assert abs(res_h.equilibrium_residual_short) <= 1e-12

    # P0-12: Missing ADV with zero impact MUST return SIZE_INDETERMINATE & q_star_rec=0!
    res_no_adv = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=0.0,
            reference_notional_base=100_000.0,
            stock_borrow_rate_primary_annual=0.0,
            adv_base_primary=None,
        )
    )
    assert (
        res_no_adv.size_indeterminate and res_no_adv.indeterminate_reason == "MISSING_PRIMARY_ADV"
    )
    assert res_no_adv.chosen_sizes.q_max == 0.0 and res_no_adv.chosen_sizes.q_star_rec == 0.0

    # P0-12: Omitted borrow defaults to UNKNOWN (None): long equity works, short blocked per side!
    res_no_borrow = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            r_hat_cons_long=0.03,
            r_hat_cons_short=-0.08,
            reference_notional_base=100_000.0,
            adv_base_primary=1e7,
        )
    )
    assert res_no_borrow.long_carry_missing is False and res_no_borrow.short_carry_missing is True
    assert res_no_borrow.long_viable is True and res_no_borrow.short_viable is False
    assert res_no_borrow.short_sizes.q_star_rec == 0.0 and res_no_borrow.side == +1
    assert res_no_borrow.chosen_sizes.q_max <= 0.10 * 1e7

    # P0-12: Omitted CRYPTO_PERP funding blocks BOTH sides -> SIZE_INDETERMINATE & q_star_rec=0!
    res_perp_no_fund = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.CRYPTO_PERP,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.05,
            reference_notional_base=100_000.0,
            adv_base_primary=1e8,
        )
    )
    assert res_perp_no_fund.size_indeterminate is True
    assert res_perp_no_fund.long_carry_missing and res_perp_no_fund.short_carry_missing
    assert res_perp_no_fund.chosen_sizes.q_star_rec == 0.0

    # Witness C: beta < 0 with SHORT primary => BOTH legs are SHORT, so BOTH pay equity borrow!
    hedge_neg = HedgeLegSpec(
        hedge_currency_id=840,
        instrument_type=InstrumentType.INDEX_ETF_HEDGE,
        p_mid_hedge=100.0,
        p_in_hedge=100.0,
        r_mkt_scen=0.0,
        stock_borrow_rate_annual=0.10,
        adv_base_hedge=1e8,
    )
    res_neg_b = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            r_hat_cons_long=0.0,
            r_hat_cons_short=-0.10,
            reference_notional_base=100_000.0,
            holding_years=1.0,
            beta_t=-0.5,
            stock_borrow_rate_primary_annual=0.04,
            adv_base_primary=1e8,
            hedge_leg=hedge_neg,
        )
    )
    # Short primary pays 0.04; hedge sign = -(-1)*(-0.5) < 0 (SHORT!), pays 0.05 -> total 0.09!
    assert abs(res_neg_b.c_lin_eff_short - 0.09) <= 1e-12
    assert abs(res_neg_b.c_lin_eff_long - 0.0) <= 1e-12  # Long primary + long hedge -> 0 borrow!
    assert abs(res_neg_b.equilibrium_residual_short) <= 1e-12

    # Missing hedge leg when beta != 0 -> SIZE_INDETERMINATE[MISSING_HEDGE_LEG]
    res_miss = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.0,
            p_bid_primary=100.0,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.02,
            reference_notional_base=100_000.0,
            beta_t=1.0,
            hedge_leg=None,
        )
    )
    assert res_miss.size_indeterminate and res_miss.indeterminate_reason == "MISSING_HEDGE_LEG"
    assert res_miss.chosen_sizes.q_star_rec == 0.0

    # Witness D (§12.7 L645): slack=1, b=1, a=0 -> Q_breakeven=1.0, Q_marg=4/9!
    sz = compute_capacity_sizes(
        slack=1.0, b_sqrt_eff=1.0, a_quad_eff=0.0, q_book_cap=10.0, q_risk_cap=10.0
    )
    assert sz.cap_kind_breakeven == CapKind.FINITE
    assert abs(sz.q_breakeven_wire - 1.0) <= 1e-15
    assert abs(sz.q_marg_wire - (4.0 / 9.0)) <= 1e-15
    assert sz.q_star_rec <= min(sz.q_marg_wire, sz.q_max) + 1e-15

    # Zero impact with positive slack -> CapKind.UNBOUNDED_ZERO_IMPACT (wire value 0.0, NEVER +Inf!)
    sz_u = compute_capacity_sizes(slack=0.05, b_sqrt_eff=0.0, a_quad_eff=0.0, q_book_cap=50_000.0)
    assert sz_u.cap_kind_breakeven == CapKind.UNBOUNDED_ZERO_IMPACT
    assert sz_u.q_breakeven_wire == 0.0 and math.isinf(sz_u.q_breakeven_math)
    assert sz_u.cap_kind_marg == CapKind.UNBOUNDED_ZERO_IMPACT
    assert sz_u.q_marg_wire == 0.0 and sz_u.q_max == 50_000.0


# ===========================================================================
# 8. MT15 Binary TLV Wire Format, 605 B Golden Vector, CRC32C & Ticket Verification
# ===========================================================================


def test_mt15_tlv_golden_605b_roundtrip_crc32c_and_fail_closed() -> None:
    tk = build_golden_v1_ticket(quote_seq_primary=42)
    raw = encode_mt15_ticket(tk)
    assert len(raw) == GOLDEN_V1_MSG_LEN == 605
    assert len(raw[:MT15_HEADER_BYTES]) == 26
    assert raw[:26].hex() == GOLDEN_V1_HEADER_HEX
    assert mt15_payload_sha256(raw) == GOLDEN_V1_SHA256_HEX
    sig = sign_mt15_hmac_sha256(raw, GOLDEN_V1_SECRET_KEY)
    assert sig.hex() == GOLDEN_V1_HMAC_HEX
    assert verify_mt15_hmac_sha256(raw, GOLDEN_V1_SECRET_KEY, sig)

    # Exact round-trip decoding
    dec = decode_mt15_ticket(raw)
    assert dec == tk
    # Mutating quote_seq_primary 42 -> 43 matches exact spec SHA-256!
    tk43 = build_golden_v1_ticket(quote_seq_primary=43)
    assert mt15_payload_sha256(encode_mt15_ticket(tk43)) == GOLDEN_V1_QUOTE_SEQ_43_SHA256_HEX

    # CRC32C transport framing detects 1-bit flip
    framed = encode_mt15_transport_frame(raw)
    assert len(framed) == 609
    body_out, dec_out = decode_mt15_transport_frame(framed)
    assert body_out == raw and dec_out == tk
    bad_framed = bytearray(framed)
    bad_framed[100] ^= 0x01
    with pytest.raises(MT15DecodeError, match="CRC32C"):
        decode_mt15_transport_frame(bytes(bad_framed))

    # Unknown tag rejected fail-closed (`UNKNOWN_TAG_REJECTED`)
    extra_tag = struct.pack("<HI", 0x00FF, 1) + b"\x00"
    hdr_17 = raw[:24] + struct.pack("<H", 17)
    with pytest.raises(MT15UnknownTagError, match="UNKNOWN_TAG_REJECTED"):
        decode_mt15_ticket(hdr_17 + raw[26:] + extra_tag)

    # P1-2 (1): Hedged ticket omitting quote_seq_hedge_opt rejected at construction & decode!
    from dataclasses import replace

    with pytest.raises(ValueError, match="MUST bind quote_seq_hedge_opt"):
        replace(tk, return_kind=ReturnKind.BETA_HEDGED_SIMPLE, quote_seq_hedge_opt=None)

    # P1-2 (2): Economic bound violation q_star_rec > q_max rejected at construction & decode!
    with pytest.raises(ValueError, match="q_star_rec.*exceeds q_max"):
        IndifferenceWirePayload(
            side=1,
            p_indiff_long=101.0,
            p_indiff_short=99.0,
            cap_kind_be=CapKind.FINITE,
            q_breakeven=100.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg=50.0,
            q_max=20.0,
            q_star_rec=25.0,
        )

    # P1-2 (3): Signed non-empty ticket with BOTH hedged quote AND absent NaN TypedScalarField!
    dec_ns = tk.decision_ts_ns
    prov = ToolProvenance("T11_CRAWL4AI_WEB", "15.0.0", "a1b2c3d4e5f60708")
    absent_scalar = TypedScalarField(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1D,
        scalar_unit=ScalarUnit.LOG_RETURN,
        return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quantile_level_ppm=-1,
        decision_ts_ns=dec_ns,
        vintage_and_arrival_ts_ns=(dec_ns - 100, dec_ns - 50),
        label_window_ns=(dec_ns, dec_ns + 86_400_000_000_000, dec_ns + 86_400_000_000_000),
        expires_at_ts_ns=tk.expires_at_ts_ns,
        tool_provenance=prov,
        presence_and_absence_state=(EraTag.ERA_ABSENT, LabelAbsentReason.ERA_ABSENT),
        value_fp64=float("nan"),
    )
    hedged_tk = replace(
        tk,
        return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
        quote_seq_hedge_opt=77,
        maturity_audit=replace(tk.maturity_audit, max_input_arr_opt_ns=dec_ns),
        fx_and_currency=FxAndCurrencyPayload(
            base_ccy=840,
            prim_ccy=840,
            hedge_ccy_opt=840,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            fx_in_prim=1.0,
            fx_out_scen_prim=1.0,
            fx_in_hedge_opt=1.0,
            fx_out_scen_hedge_opt=1.0,
            mult_prim_micro=1_000_000,
            mult_hedge_micro_opt=1_000_000,
        ),
        indifference_bounds=IndifferenceWirePayload(
            side=1,
            p_indiff_long=101.0,
            p_indiff_short=99.0,
            cap_kind_be=CapKind.FINITE,
            q_breakeven=100.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg=44.0,
            q_max=40.0,
            q_star_rec=35.0,
        ),
        typed_scalars=(absent_scalar,),
        verdict=PermissibilityVerdict.ALLOW_EXECUTE,
    )
    h_raw = encode_mt15_ticket(hedged_tk)
    h_dec = decode_mt15_ticket(h_raw)
    assert h_dec == hedged_tk
    assert h_dec.encode() == h_raw
    h_sig = sign_mt15_hmac_sha256(h_raw, GOLDEN_V1_SECRET_KEY)
    ver_ok = hedged_tk.verify_integrity_and_freshness(
        now_ts_ns=dec_ns + 1_000,
        live_primary_quote_seq_no=42,
        live_hedge_quote_seq_no=77,
        signature=h_sig,
        verifier_key_ring={hedged_tk.key_id: GOLDEN_V1_SECRET_KEY},
        raw_wire_bytes=h_raw,
    )
    assert ver_ok.ok and ver_ok.verdict == PermissibilityVerdict.ALLOW_EXECUTE
    # Stale hedge quote fails closed!
    ver_stale = hedged_tk.verify_integrity_and_freshness(
        now_ts_ns=dec_ns + 1_000,
        live_primary_quote_seq_no=42,
        live_hedge_quote_seq_no=78,
        signature=h_sig,
        verifier_key_ring={hedged_tk.key_id: GOLDEN_V1_SECRET_KEY},
        raw_wire_bytes=h_raw,
    )
    assert not ver_stale.ok and ver_stale.reason == "HEDGE_QUOTE_SEQ_STALE"

    # Non-empty typed_scalars + hedged quote_seq_no freshness + expiry verification
    prov = ToolProvenance("carbon_T12_hurst_sig_v1", "1.2.0", "abcdef0123456789")
    dec_ns = 1_700_000_000_000_000_000
    exp_ns = dec_ns + 60_000_000_000
    sc = TypedScalarField(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1D,
        scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
        return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quantile_level_ppm=500_000,
        decision_ts_ns=dec_ns,
        vintage_and_arrival_ts_ns=(dec_ns - 500, dec_ns - 100),
        label_window_ns=(dec_ns, dec_ns + 86_400_000_000_000, dec_ns + 86_400_000_000_000),
        expires_at_ts_ns=exp_ns,
        tool_provenance=prov,
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=0.015,
    )
    tk_hedged = MarketDecisionTicket(
        schema_version=1,
        sig_alg_id=SigAlgId.HMAC_SHA256,
        execution_mode=DataMode.MODE_A_PRE2024,
        key_id=bytes(range(16)),
        decision_ts_ns=dec_ns,
        expires_at_ts_ns=exp_ns,
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        horizon_id=HorizonId.H_1D,
        return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quote_seq_primary=100,
        quote_seq_hedge_opt=500,
        fx_and_currency=FxAndCurrencyPayload(
            840,
            840,
            840,
            FxMode.UNHEDGED_SEPARATE_EXIT_FX,
            1.0,
            0.8,
            1.0,
            1.0,
            1_000_000,
            1_000_000,
        ),
        indifference_bounds=IndifferenceWirePayload(
            1, 80.0, 79.0, CapKind.FINITE, 1.0, CapKind.FINITE, 4.0 / 9.0, 1.0, 0.4
        ),
        quantiles_19=Quantiles19Payload(0.0, tuple(-0.09 + 0.01 * i for i in range(19))),
        maturity_audit=MaturityBoundaryAudit(
            dec_ns, dec_ns, dec_ns, dec_ns + 86_400_000_000_000, None
        ),
        typed_scalars=(sc,),
        verdict=PermissibilityVerdict.ALLOW_EXECUTE,
    )
    raw_h = encode_mt15_ticket(tk_hedged)
    assert decode_mt15_ticket(raw_h) == tk_hedged
    sig_h = sign_mt15_hmac_sha256(raw_h, GOLDEN_V1_SECRET_KEY)
    keyring = {tk_hedged.key_id: GOLDEN_V1_SECRET_KEY}

    # Valid fresh check passes
    v_ok = tk_hedged.verify_integrity_and_freshness(
        now_ts_ns=exp_ns,
        live_primary_quote_seq_no=100,
        live_hedge_quote_seq_no=500,
        signature=sig_h,
        verifier_key_ring=keyring,
    )
    assert v_ok.ok and v_ok.verdict == PermissibilityVerdict.ALLOW_EXECUTE

    # Expired by +1 ns -> ABSTAIN_TICKET_EXPIRED
    v_exp = tk_hedged.verify_integrity_and_freshness(
        now_ts_ns=exp_ns + 1,
        live_primary_quote_seq_no=100,
        live_hedge_quote_seq_no=500,
        signature=sig_h,
        verifier_key_ring=keyring,
    )
    assert not v_exp.ok and v_exp.verdict == PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED

    # Stale primary OR hedge quote_seq_no -> ABSTAIN_TICKET_EXPIRED
    v_pq = tk_hedged.verify_integrity_and_freshness(
        now_ts_ns=dec_ns + 1,
        live_primary_quote_seq_no=101,
        live_hedge_quote_seq_no=500,
        signature=sig_h,
        verifier_key_ring=keyring,
    )
    assert not v_pq.ok and v_pq.verdict == PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED

    v_hq = tk_hedged.verify_integrity_and_freshness(
        now_ts_ns=dec_ns + 1,
        live_primary_quote_seq_no=100,
        live_hedge_quote_seq_no=501,
        signature=sig_h,
        verifier_key_ring=keyring,
    )
    assert not v_hq.ok and v_hq.verdict == PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED

    # Forged signature -> REJECT_INVARIANT_VIOLATION
    v_bad_sig = tk_hedged.verify_integrity_and_freshness(
        now_ts_ns=dec_ns + 1,
        live_primary_quote_seq_no=100,
        live_hedge_quote_seq_no=500,
        signature=bytes([sig_h[0] ^ 0xFF]) + sig_h[1:],
        verifier_key_ring=keyring,
    )
    assert (
        not v_bad_sig.ok and v_bad_sig.verdict == PermissibilityVerdict.REJECT_INVARIANT_VIOLATION
    )


# ===========================================================================
# 9. Pure FP64 Fredholm Joint KKT Solver, Differential Verification & Farkas
# ===========================================================================


def test_fredholm_spectral_norm_lipschitz_rotation_and_boxes() -> None:
    # Exact closed-form ||D^T D||_2 vs dense eigvalsh across H=1..12
    for h in range(1, 13):
        D = build_difference_operator(h)
        eig_max = float(np.linalg.eigvalsh(D.T @ D)[-1])
        closed = exact_dtd_spectral_norm_sq(h)
        assert abs(closed - eig_max) <= 1e-14
    assert abs(exact_dtd_spectral_norm_sq(2) - 0.5 * (3.0 + math.sqrt(5.0))) <= 1e-15
    assert abs(exact_dtd_spectral_norm_sq(10) - 3.911145611571758) <= 1e-12

    # Safe Lipschitz WITHOUT double ||D_I||_inf (Astra Pass #4 witness: H=1, G_sym=0.25 -> 0.25!)
    l_exact, l_ub = compute_safe_lipschitz(1, 4, lambda_risk=0.0, G_sym=0.25 * np.eye(4))
    assert abs(l_exact - 0.25) <= 1e-15 and abs(l_ub - 0.25) <= 1e-15

    # Rotation-invariant factor risk drift gradient & Grassmann distance
    rng = np.random.default_rng(42)
    B_t = rng.standard_normal((12, 3))
    B_p = rng.standard_normal((12, 3))
    A = rng.standard_normal((3, 3))
    S_t = A @ A.T + np.eye(3)
    S_p = 0.5 * (A @ A.T) + np.eye(3)
    w_p = rng.standard_normal(12)
    Q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    g1 = rot_invariant_factor_grad(B_t, S_t, B_p, S_p, w_p)
    g2 = rot_invariant_factor_grad(
        B_t @ Q_rot, Q_rot.T @ S_t @ Q_rot, B_p @ Q_rot, Q_rot.T @ S_p @ Q_rot, w_p
    )
    assert float(np.max(np.abs(g1 - g2))) <= 1e-14
    assert abs(grassmann_subspace_distance(B_t, B_t @ Q_rot)) <= 1e-14

    # Box constraints: bilateral halt, directional CN limit-down/up, CN T+1 100+10 sellable=100
    w_tot = np.array([110.0, 50.0, 50.0, 50.0])
    locked = np.array([10.0, 0.0, 0.0, 0.0])
    bits = np.array(
        [
            int(TradabilityBit.TRADED | TradabilityBit.CN_T1_LOCK),
            int(TradabilityBit.HALTED),
            int(TradabilityBit.TRADED | TradabilityBit.LIMIT_DOWN),
            int(TradabilityBit.TRADED | TradabilityBit.LIMIT_UP),
        ],
        dtype=np.uint32,
    )
    u_lo, u_hi = build_box_constraints_v15(
        w_tot, bits, base_u_min=-200.0, base_u_max=200.0, w_locked_buy_today=locked
    )
    assert u_lo[0] == -100.0 and u_hi[0] == 200.0  # Selling 100 legal, selling 101 blocked!
    assert u_lo[1] == 0.0 and u_hi[1] == 0.0  # Bilateral HALT blocks buy AND sell!
    assert u_lo[2] == 0.0 and u_hi[2] == 200.0  # LIMIT_DOWN blocks sells, allows buys
    assert u_lo[3] == -200.0 and u_hi[3] == 0.0  # LIMIT_UP blocks buys, allows sells


def test_fredholm_joint_kkt_cvar_a_plus_eta_farkas_and_differential_fp64() -> None:
    # 1. Both §12.8 scalar neutral prox fixtures
    st1, w1, _, mu1, r1 = solve_neutral_prox_step(
        np.array([4.0, 0.0]), np.zeros(2), alpha=1.0, kappa_raw=2.0 / 3.0
    )
    assert (
        st1 == FredholmStatus.OPTIMAL
        and np.allclose(w1, [1.0, -1.0], atol=1e-13)
        and abs(mu1 - 2.0) <= 1e-13
        and r1 <= 1e-13
    )

    st2, w2, _, _, r2 = solve_neutral_prox_step(
        np.array([4.0, 0.0]), np.zeros(2), alpha=1.0, kappa_raw=1.0
    )
    assert st2 == FredholmStatus.OPTIMAL and abs(abs(w2[0]) - 0.723828411) < 1e-8 and r2 <= 1e-13

    # Trapped all-halted non-zero inventory -> NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY
    st_trap, w_trap, u_trap, _, _ = solve_neutral_prox_step(
        np.array([1.0, -1.0]), np.array([0.5, 0.2]), u_min=0.0, u_max=0.0
    )
    assert st_trap == FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY
    assert np.array_equal(w_trap, np.array([0.5, 0.2])) and np.all(u_trap == 0.0)

    # 2. Joint KKT with a_cvar = 0.0 and ACTIVE CVaR cap (eta_cvar > 0, Astra Pass #5 P0-3!)
    rng = np.random.default_rng(123)
    M_s, N_s = 40, 4
    scen = rng.normal(0.0, 0.02, size=(M_s, N_s))
    sig = np.cov(scen, rowvar=False) + 1e-4 * np.eye(N_s)
    prob_a0 = FredholmProblem(
        mu_hat=np.array([[0.05, 0.02, -0.01, -0.04]]),
        w0=np.zeros(N_s),
        u_min=-1.0,
        u_max=1.0,
        sigma=sig,
        lambda_risk=0.5,
        c_l1=np.full((1, N_s), 0.001),
        gamma_l2=np.full((1, N_s), 0.01),
        kappa_raw=np.full((1, N_s), 0.005),
        scenarios=scen,
        p_tail=0.10,
        a_cvar=0.0,
        cvar_max=0.015,
    )
    sol_a0 = solve_fredholm_joint_kkt(prob_a0, tol=1e-12)
    assert sol_a0.status == FredholmStatus.OPTIMAL
    assert sol_a0.duals is not None and sol_a0.residuals is not None
    assert sol_a0.duals.eta_cvar[0] > 0.1  # Active CVaR cap even with a_cvar = 0!
    assert sol_a0.duals.nu_scen is not None
    assert abs(float(sol_a0.duals.nu_scen.sum()) - float(sol_a0.duals.eta_cvar[0])) <= 1e-12
    assert sol_a0.residuals.max_residual <= 1e-12

    # 3. Multi-period H=3 KKT with G_sym OW decay, factors, gross L1, a_cvar > 0 + active cap
    H_m = 3
    G_time = np.array([[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]]) * 0.1
    B_fac = np.array([[1.0, -0.5, 0.2, 0.8]]).T
    prob_m = FredholmProblem(
        mu_hat=np.array(
            [
                [0.04, 0.01, -0.02, -0.03],
                [0.03, 0.02, -0.01, -0.04],
                [0.05, -0.01, -0.02, -0.02],
            ]
        ),
        w0=np.array([0.1, -0.1, 0.05, -0.05]),
        u_min=-0.5,
        u_max=0.5,
        sigma=sig,
        lambda_risk=1.0,
        G_sym=G_time,
        c_l1=np.full((H_m, N_s), 0.001),
        gamma_l2=np.full((H_m, N_s), 0.02),
        kappa_raw=np.full((H_m, N_s), 0.002),
        B_factors=B_fac,
        eps_factor=0.05,
        gross_l1_max=0.8,
        scenarios=scen,
        p_tail=0.10,
        a_cvar=0.2,
        cvar_max=0.012,
    )
    sol_m = solve_fredholm_joint_kkt(prob_m, tol=1e-12)
    assert sol_m.status == FredholmStatus.OPTIMAL
    assert sol_m.residuals is not None and sol_m.residuals.max_residual <= 1e-12
    # Independent re-verification of all 4 KKT blocks
    recheck = verify_kkt_residuals(
        prob_m, sol_m.W, sol_m.U, sol_m.duals, zeta=sol_m.zeta, s=sol_m.s
    )
    assert recheck.max_residual <= 1e-12

    # 4. Differential FP64 check against scipy SLSQP on smooth convex multi-period instance
    prob_diff = FredholmProblem(
        mu_hat=np.array([[0.04, -0.01, 0.02, -0.05], [0.02, 0.03, -0.03, -0.02]]),
        w0=np.array([0.1, -0.1, 0.0, 0.0]),
        u_min=-0.4,
        u_max=0.4,
        sigma=sig,
        lambda_risk=2.0,
        G_sym=np.array([[0.2, 0.08], [0.08, 0.2]]),
        gamma_l2=np.full((2, 4), 0.05),
        kappa_raw=np.full((2, 4), 0.01),
    )
    sol_diff = solve_fredholm_joint_kkt(prob_diff, tol=1e-12)
    assert sol_diff.status == FredholmStatus.OPTIMAL and sol_diff.residuals.max_residual <= 1e-12

    def _ref_obj(w_flat: np.ndarray) -> float:
        W2 = w_flat.reshape(2, 4)
        U2 = np.vstack([W2[0] - prob_diff.w0, W2[1] - W2[0]])
        u_f = U2.reshape(-1)
        G_f = np.kron(prob_diff.G_sym, np.eye(4))
        val = -float(prob_diff.mu_hat.reshape(-1) @ w_flat)
        val += float(W2[0] @ (sig @ W2[0]) + W2[1] @ (sig @ W2[1]))
        val += 0.5 * float(u_f @ (G_f @ u_f)) + 0.025 * float(u_f @ u_f)
        val += 0.01 * float(np.sum(np.abs(u_f) ** 1.5))
        return val

    ref_res = minimize(
        _ref_obj,
        np.zeros(8),
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": lambda x: np.sum(x[:4])},
            {"type": "eq", "fun": lambda x: np.sum(x[4:])},
        ],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert ref_res.success
    assert abs(sol_diff.objective_value - float(ref_res.fun)) <= 1e-9
    assert float(np.max(np.abs(sol_diff.W.reshape(-1) - ref_res.x))) <= 1e-5

    # 5. Joint infeasibility -> verified Farkas certificate vs MAX_ITER_UNCONVERGED distinction!
    prob_inf = FredholmProblem(
        mu_hat=np.array([[0.05, -0.05]]),
        w0=np.array([0.5, -0.5]),
        u_min=np.array([[0.0, -0.1]]),
        u_max=np.array([[0.1, 0.0]]),
        gross_l1_max=0.2,
    )
    sol_inf = solve_fredholm_joint_kkt(prob_inf)
    assert sol_inf.status == FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE
    assert sol_inf.farkas is not None and sol_inf.farkas.is_valid
    assert sol_inf.farkas.dual_norm_residual <= 1e-10
    assert sol_inf.farkas.strict_negative_rhs < -1e-6

    # Feasible problem stopped at max_iter=1 MUST emit MAX_ITER_UNCONVERGED (NEVER infeasible!)
    sol_maxit = solve_fredholm_joint_kkt(prob_m, tol=1e-12, max_iter=1)
    assert sol_maxit.status == FredholmStatus.MAX_ITER_UNCONVERGED
    assert sol_maxit.farkas is None


def test_fredholm_kkt_small_l1_kink_and_large_m_ub_no_premature_exit() -> None:
    """Regression: realistic equity c_l1 (1e-5..5e-4) + M=30 scenarios must converge <= 1e-12.

    Prevents premature Mehrotra IP termination while an inactive L1 kink still has
    |u_i| ~ mu / c_l1 > 1e-11 or max_j(sig_j * lam_j) > tol.
    """
    for c_l1 in (1e-5, 5e-4):
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            H_t, N_t = 2, 12
            mu_hat = rng.normal(0.0, 0.004, size=(H_t, N_t))
            A_mat = rng.normal(0.0, 0.02, size=(N_t, N_t))
            sigma = A_mat.T @ A_mat + 1e-3 * np.eye(N_t)
            scenarios = rng.normal(0.0, 0.015, size=(30, N_t))
            prob = FredholmProblem(
                mu_hat=mu_hat,
                w0=np.zeros(N_t),
                u_min=np.full((H_t, N_t), -0.5),
                u_max=np.full((H_t, N_t), 0.5),
                sigma=sigma,
                lambda_risk=3.0,
                c_l1=c_l1,
                gamma_l2=0.05,
                enforce_neutrality=True,
                gross_l1_max=1.0,
                scenarios=scenarios,
                p_tail=0.10,
                a_cvar=0.20,
                cvar_max=0.06,
            )
            sol = solve_fredholm_joint_kkt(prob, tol=1e-12)
            assert sol.status == FredholmStatus.OPTIMAL
            assert sol.residuals is not None
            assert sol.residuals.max_residual <= 1e-12


def test_fredholm_kkt_p1_3_per_period_gross_incomplete_specs_and_p1_4_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-3 (per-period gross cap + incomplete CVaR/factor rejection) & P1-4 status."""
    from mars_titan.v15.contracts import fredholm_kkt as fk

    # P1-3 (1): Mixed [0.2, +inf] gross_l1_max MUST enforce period 0 cap while leaving period 1 free
    prob_mix = FredholmProblem(
        mu_hat=np.array([[0.05, -0.05, 0.03, -0.03], [0.05, -0.05, 0.03, -0.03]]),
        w0=np.zeros(4),
        u_min=-1.0,
        u_max=1.0,
        sigma=0.05 * np.eye(4),
        lambda_risk=1.0,
        gamma_l2=0.01,
        enforce_neutrality=True,
        gross_l1_max=np.array([0.2, math.inf]),
    )
    sol_mix = solve_fredholm_joint_kkt(prob_mix, tol=1e-12)
    assert sol_mix.status == FredholmStatus.OPTIMAL
    assert sol_mix.residuals is not None and sol_mix.residuals.max_residual <= 1e-12
    assert float(np.sum(np.abs(sol_mix.W[0]))) <= 0.2 + 1e-12
    assert float(np.sum(np.abs(sol_mix.W[1]))) > 0.35  # Period 1 unconstrained!

    # P1-3 (2): Incomplete CVaR & factor specs fail closed (ValueError!)
    with pytest.raises(ValueError, match="incomplete CVaR spec"):
        solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=np.array([[0.02, -0.02]]),
                w0=np.zeros(2),
                u_min=-1.0,
                u_max=1.0,
                cvar_max=0.05,
                scenarios=None,
            )
        )
    with pytest.raises(ValueError, match="incomplete factor constraint spec"):
        solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=np.array([[0.02, -0.02]]),
                w0=np.zeros(2),
                u_min=-1.0,
                u_max=1.0,
                B_factors=np.array([[1.0], [1.0]]),
                eps_factor=None,
            )
        )

    # P1-4: Numerical Phase-I failure MUST return NUMERICAL_INCONCLUSIVE (NEVER INFEASIBLE!)
    monkeypatch.setattr(
        fk,
        "_check_joint_feasibility_and_farkas",
        lambda _sys: ("NUMERICAL_INCONCLUSIVE", None, None),
    )
    sol_inc = solve_fredholm_joint_kkt(prob_mix)
    assert sol_inc.status == FredholmStatus.NUMERICAL_INCONCLUSIVE
    assert sol_inc.farkas is None


@pytest.mark.parametrize("csr_mode", ["overlay", "flat"])
def test_p01_p02_merge_colliding_century_and_perp_only_full_reader_roundtrip(
    tmp_path: Path, csr_mode: str
) -> None:
    """P0-1 + P0-2: Regenerated merge with colliding century & perp-only verified via readers."""
    import json

    import torch

    from mars_titan.data.crypto_unified_v14 import (
        CRYPTO_ASSET_DERIVS_BLOCK_NAME,
        UnifiedCryptoPanel,
    )
    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter

    n_eq = 4
    eq_tickers = ["AAPL", "MSFT", "GOOG", "NVDA"]
    day0 = (dt.date(2023, 5, 1) - dt.date(1970, 1, 1)).days
    all_days = np.array(
        [day0 + i for i in range(60) if (dt.date(2023, 5, 1) + dt.timedelta(days=i)).weekday() < 5],
        dtype=np.int64,
    )
    n_t = int(all_days.size)
    rng = np.random.default_rng(314)

    # Minimal grid + colliding century store (century IDs 4 & 5 collide with crypto slots 4 & 5!)
    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    (gdir / "tickers.json").write_text(json.dumps(eq_tickers), encoding="utf-8")
    np.save(gdir / "session_epochs.npy", all_days)

    cen_writer = SessionStoreWriter(tmp_path / "store" / "US" / "century", chunk_rows=1000)
    cen_day = (dt.date(1926, 7, 1) - dt.date(1970, 1, 1)).days
    cen_writer.append(
        {
            "day_int": cen_day,
            "asset_ids": torch.tensor([0, 4, 5], dtype=torch.int64),
            "prices": torch.ones((3, 5), dtype=torch.float32),
        }
    )
    cen_writer.close()

    mod_writer = SessionStoreWriter(
        tmp_path / "store" / "US" / "modern", chunk_rows=10**6, meta={"market": "US"}
    )
    for t in range(n_t):
        mod_writer.append(
            {
                "day_int": int(all_days[t]),
                "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                "prices": torch.ones((n_eq, 5), dtype=torch.float32) * 100.0,
                "fundamentals": torch.zeros((n_eq, 4), dtype=torch.float32),
                "macro": torch.ones((n_eq, 4), dtype=torch.float32) * float(t + 1),
                "news": torch.zeros((n_eq, 4), dtype=torch.float32),
                "charts": torch.zeros((n_eq, 4), dtype=torch.float32),
                "physics_v4": torch.ones((n_eq, 84), dtype=torch.float32) * 0.5,
                "exposures": torch.zeros((n_eq, 4), dtype=torch.float32),
                "rmt_loadings": torch.zeros((n_eq, 4), dtype=torch.float32),
                "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
                "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
                "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
                "price_raw": torch.full((n_eq,), 100.0, dtype=torch.float32),
                "vol_raw": torch.full((n_eq,), 1e5, dtype=torch.float32),
                "dollar_vol_raw": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
                "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
            }
        )
    mod_writer.close()

    # Build minimal quant34_v2 CSR block for equity
    bdir = tmp_path / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    indptr = np.arange(0, (n_t + 1) * n_eq, n_eq, dtype=np.int64)
    aids_b = np.tile(np.arange(n_eq, dtype=np.int32), n_t)
    feats_b = rng.normal(0.0, 1.0, size=(n_t * n_eq, 34)).astype(np.float32)
    mask_b = np.ones((n_t * n_eq, 34), dtype=np.uint8)
    np.save(bdir / "indptr.npy", indptr)
    np.save(bdir / "asset_ids.npy", aids_b)
    np.save(bdir / "features.npy", feats_b)
    np.save(bdir / "mask.npy", mask_b)
    finalize_csr_feature_block(
        bdir,
        feature_names=[f"f{i}" for i in range(34)],
        session_epochs=all_days,
        feat_shape=(34,),
        mask_shape=(34,),
        n_assets=n_eq,
        bitpack_mask=False,
        tickers=eq_tickers,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )

    # Synthetic crypto panel: 1 spot coin (COMBOUSDT) + 1 UM-perp-only (1000RATSUSDT, src=2!)
    c_syms = ("1000RATSUSDT", "COMBOUSDT")
    n_c = len(c_syms)
    c_px = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n_t, n_c)), axis=0)).astype(
        np.float32
    )
    src_code = np.ones((n_t, n_c), dtype=np.int8)
    src_code[:, 0] = 2  # 1000RATSUSDT is strictly UM-perp-only!
    src_code[:, 1] = 1  # COMBOUSDT is Binance spot!
    # Put realistic derivatives data on both so allow_dead_on_derivs=True stays clean
    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=all_days,
        symbols=c_syms,
        open_p=c_px * np.float32(0.995),
        high_p=c_px * np.float32(1.015),
        low_p=c_px * np.float32(0.985),
        close_p=c_px,
        base_vol=np.full((n_t, n_c), 5e5, dtype=np.float32),
        quote_vol=np.full((n_t, n_c), 5e6, dtype=np.float32),
        taker_buy_qv=np.full((n_t, n_c), 2.5e6, dtype=np.float32),
        rv_1h=np.full((n_t, n_c), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, n_c), 0.00035, dtype=np.float32),
        n_1h_bars=np.full((n_t, n_c), 24, dtype=np.int16),
        source_code=src_code,
        perp_close=c_px * np.float32(1.0005),
        perp_funding_24h=np.full((n_t, n_c), 0.0003, dtype=np.float32),
        prem_index_close=np.full((n_t, n_c), 0.0002, dtype=np.float32),
        oi_value=np.full((n_t, n_c), 2e7, dtype=np.float32),
        toptrader_ls_pos=np.full((n_t, n_c), 1.1, dtype=np.float32),
        taker_ls_vol_ratio=np.full((n_t, n_c), 1.05, dtype=np.float32),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={
            "n_um_perp_only_symbols": 1,  # Intentionally omits um_perp_only_symbols list!
            "canonical_crypto_listing_dates_iso": {
                "1000RATSUSDT": "2023-05-01",
                "COMBOUSDT": "2023-05-01",
            },
        },
    )
    assert detect_panel_perp_only_symbols(panel) == frozenset({"1000RATSUSDT"})

    # P0-2 fail-closed: shifted store asset_ids MUST be rejected!
    with pytest.raises(ValueError, match="Non-dense shifted store asset_ids"):
        merge_crypto_into_market_v14(
            market="US",
            data_root=tmp_path,
            panel=panel,
            csr_mode=csr_mode,  # type: ignore[arg-type]
            device="cpu",
            allow_dead_on_derivs=True,
            crypto_id_offset=n_eq + 100,
        )
    with pytest.raises(ValueError, match="Non-dense shifted store asset_ids"):
        merge_crypto_into_market_v14(
            market="US",
            data_root=tmp_path,
            panel=panel,
            csr_mode=csr_mode,  # type: ignore[arg-type]
            device="cpu",
            allow_dead_on_derivs=True,
            allow_auto_offset=True,
        )

    rep = merge_crypto_into_market_v14(
        market="US",
        data_root=tmp_path,
        panel=panel,
        csr_mode=csr_mode,  # type: ignore[arg-type]
        device="cpu",
        allow_dead_on_derivs=True,
    )
    assert rep["modern"]["dense_grid_slots_aligned"] is True
    assert rep["modern"]["n_century_legacy_id_overlaps"] == 2  # IDs 4 & 5 detected!
    assert rep["modern"]["n_um_perp_only_symbols_detected"] == 1

    # Read back through normal SessionStore + FeatureBlock + persisted AssetRegistryV15!
    st = SessionStore(tmp_path / "store" / "US" / "modern")
    assert st.verify_files() > 0
    s_last = st.get(n_t - 1)
    aids_last = s_last["asset_ids"].numpy()
    uids_last = s_last["asset_uid"].numpy()
    unified_tks = json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))
    assert unified_tks == eq_tickers + list(c_syms)
    # Dense store asset_ids align 1-to-1 with grid tickers AND FeatureBlock.rows!
    assert np.array_equal(aids_last, np.arange(n_eq + n_c, dtype=np.int64))
    fb = FeatureBlock(
        tmp_path / "blocks" / "US" / "quant34_v2",
        grid_epochs=all_days,
        n_assets=len(unified_tks),
        grid_tickers=unified_tks,
    )
    q_f, q_m = fb.rows(int(s_last["day_int"]), aids_last)
    assert q_f.shape == (n_eq + n_c, 34)
    assert bool(q_m[:n_eq].any()) and bool(q_m[n_eq:].any())
    assert (tmp_path / "blocks" / "US" / CRYPTO_ASSET_DERIVS_BLOCK_NAME / "manifest.json").is_file()

    # Persisted registry matches store asset_uid column & auditor descriptor byte-for-byte!
    reg_loaded = AssetRegistryV15.load_json(gdir / "asset_descriptor_registry.json")
    exp_rats = build_crypto_asset_descriptor(
        "1000RATSUSDT", listing_date_iso="2023-05-01", is_perp_only=True
    )
    exp_combo = build_crypto_asset_descriptor(
        "COMBOUSDT", listing_date_iso="2023-05-01", is_perp_only=False
    )
    assert int(uids_last[n_eq]) == exp_rats.asset_uid
    assert int(uids_last[n_eq + 1]) == exp_combo.asset_uid
    assert (
        reg_loaded.get(exp_rats.asset_uid).descriptor.instrument_type == InstrumentType.CRYPTO_PERP
    )
    assert (
        reg_loaded.get(exp_combo.asset_uid).descriptor.instrument_type == InstrumentType.CRYPTO_SPOT
    )
    # Verify resolve_store_asset_id_to_grid_slot helper maps shifted IDs back to dense slots cleanly
    shifted_slots = resolve_store_asset_id_to_grid_slot(
        np.array([0, 1, 26845], dtype=np.int64),
        {"n_equity_tickers": 15300, "n_crypto_tickers": 431, "crypto_id_offset": 26745},
    )
    assert np.array_equal(shifted_slots, np.array([0, 1, 15400], dtype=np.int64))


# ===========================================================================
# 9B. Astra Max Pass 2A-1 Exact Counterexample & Surgical Closure Regressions
# ===========================================================================


def test_pass2a_p24_iso_week_date_rejected_and_canonical_normalized() -> None:
    """P2-4: ISO week date '2023-W01-1' MUST fail closed; '2023-01-02' normalizes cleanly."""
    with pytest.raises(ValueError, match="strict YYYY-MM-DD"):
        normalize_permanent_sec_key(
            "AAPL", exchange_code="US_MODERN", listing_date_iso="2023-W01-1"
        )
    with pytest.raises(ValueError, match="strict YYYY-MM-DD"):
        build_crypto_asset_descriptor("BTCUSDT", listing_date_iso="2023-W01-1")
    assert (
        normalize_permanent_sec_key(
            "AAPL", exchange_code="US_MODERN", listing_date_iso="2023-01-02"
        )
        == "US_MODERN:AAPL:2023-01-02"
    )
    assert (
        normalize_permanent_sec_key("AAPL", exchange_code="US_MODERN", listing_date_iso="")
        == f"US_MODERN:AAPL:{UNKNOWN_LISTING_DATE_TOKEN}"
    )


def test_pass2a_p01_and_2ap13_cross_market_crypto_uid_and_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1 & 2A-P1-3: Thanksgiving US vs CN yields identical Binance UID + atomic rollback."""
    import json

    import merge_crypto_into_v14 as m_mod
    import torch

    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel
    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter

    # Build US (skips Thanksgiving 2023-11-23!) and CN (includes 2023-11-23!) market trees
    epoch0 = dt.date(1970, 1, 1)
    # 45 weekdays ending Dec 2023; US omits 2023-11-23, CN includes 2023-11-23
    base_dates = [
        dt.date(2023, 10, 16) + dt.timedelta(days=i)
        for i in range(65)
        if (dt.date(2023, 10, 16) + dt.timedelta(days=i)).weekday() < 5
    ]
    cn_days = np.array([(d - epoch0).days for d in base_dates], dtype=np.int64)
    us_days = np.array(
        [(d - epoch0).days for d in base_dates if d != dt.date(2023, 11, 23)], dtype=np.int64
    )
    tg_day = (dt.date(2023, 11, 23) - epoch0).days

    def _setup_mkt(root: Path, mkt: str, days: np.ndarray, eq_tks: list[str]) -> UnifiedCryptoPanel:
        n_t, n_eq = int(days.size), len(eq_tks)
        rng = np.random.default_rng(777)
        gdir = root / "grid" / mkt
        gdir.mkdir(parents=True)
        (gdir / "tickers.json").write_text(json.dumps(eq_tks), encoding="utf-8")
        np.save(gdir / "session_epochs.npy", days)
        w = SessionStoreWriter(
            root / "store" / mkt / "modern", chunk_rows=10**6, meta={"market": mkt}
        )
        for t in range(n_t):
            w.append(
                {
                    "day_int": int(days[t]),
                    "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                    "prices": torch.ones((n_eq, 5), dtype=torch.float32) * 50.0,
                    "fundamentals": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "macro": torch.ones((n_eq, 4), dtype=torch.float32),
                    "news": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "charts": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "physics_v4": torch.ones((n_eq, 84), dtype=torch.float32) * 0.1,
                    "exposures": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "rmt_loadings": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
                    "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
                    "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((n_eq,), 1e7, dtype=torch.float32),
                    "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                    "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                    "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
                    "price_raw": torch.full((n_eq,), 50.0, dtype=torch.float32),
                    "vol_raw": torch.full((n_eq,), 1e5, dtype=torch.float32),
                    "dollar_vol_raw": torch.full((n_eq,), 1e7, dtype=torch.float32),
                    "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
                    "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
                }
            )
        w.close()
        bdir = root / "blocks" / mkt / "quant34_v2"
        bdir.mkdir(parents=True)
        np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_eq, n_eq, dtype=np.int64))
        np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_eq, dtype=np.int32), n_t))
        np.save(
            bdir / "features.npy", rng.normal(0.0, 1.0, size=(n_t * n_eq, 34)).astype(np.float32)
        )
        np.save(bdir / "mask.npy", np.ones((n_t * n_eq, 34), dtype=np.uint8))
        finalize_csr_feature_block(
            bdir,
            feature_names=[f"f{i}" for i in range(34)],
            session_epochs=days,
            feat_shape=(34,),
            mask_shape=(34,),
            n_assets=n_eq,
            bitpack_mask=False,
            tickers=eq_tks,
            extra={"block": "quant34_v2", "market": mkt},
            allow_dead_columns=False,
        )
        # XUSDT starts trading strictly on Thanksgiving 2023-11-23 UTC!
        c_syms = ("XUSDT",)
        obs = days >= tg_day
        px = np.full((n_t, 1), np.nan, dtype=np.float32)
        px[obs, 0] = (
            10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=int(obs.sum()))))
        ).astype(np.float32)
        src = np.where(obs[:, None], np.int8(1), np.int8(-1))
        return UnifiedCryptoPanel(
            market=mkt,
            session_epochs=days,
            symbols=c_syms,
            open_p=px * np.float32(0.995),
            high_p=px * np.float32(1.01),
            low_p=px * np.float32(0.99),
            close_p=px,
            base_vol=np.where(obs[:, None], np.float32(5e5), np.nan),
            quote_vol=np.where(obs[:, None], np.float32(5e6), np.nan),
            taker_buy_qv=np.where(obs[:, None], np.float32(2.5e6), np.nan),
            rv_1h=np.where(obs[:, None], np.float32(0.0004), np.nan),
            bpv_1h=np.where(obs[:, None], np.float32(0.00035), np.nan),
            n_1h_bars=np.where(obs[:, None], np.int16(24), np.int16(0)),
            source_code=src,
            perp_close=px * np.float32(1.0005),
            perp_funding_24h=np.where(obs[:, None], np.float32(0.0003), np.nan),
            prem_index_close=np.where(obs[:, None], np.float32(0.0002), np.nan),
            oi_value=np.where(obs[:, None], np.float32(2e7), np.nan),
            toptrader_ls_pos=np.where(obs[:, None], np.float32(1.1), np.nan),
            taker_ls_vol_ratio=np.where(obs[:, None], np.float32(1.05), np.nan),
            hourly_bars={"si": np.zeros(0, dtype=np.int64)},
            metadata={"um_perp_only_symbols": []},
        )

    # Case A: Shared root WITH canonical 24x7 store/CRYPTO/modern (first seen 2023-11-23 UTC!)
    root_a = tmp_path / "with_24x7"
    cry_gdir = root_a / "grid" / "CRYPTO"
    cry_gdir.mkdir(parents=True)
    (cry_gdir / "tickers.json").write_text(json.dumps(["XUSDT"]), encoding="utf-8")
    cw = SessionStoreWriter(root_a / "store" / "CRYPTO" / "modern", chunk_rows=10**6)
    cw.append(
        {
            "day_int": tg_day,
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "prices": torch.ones((1, 5), dtype=torch.float32),
        }
    )
    cw.close()
    p_us_a = _setup_mkt(root_a, "US", us_days, ["AAPL", "MSFT"])
    p_cn_a = _setup_mkt(root_a, "CN", cn_days, ["000001.SZ", "600519.SH"])

    # 2A-P1-3 Fault injection: fail CSR overlay mid-merge -> ZERO half-published identity or marker!
    real_write_ov = m_mod.write_crypto_overlay_csr_blocks

    def _boom(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("injected CSR failure")

    monkeypatch.setattr(m_mod, "write_crypto_overlay_csr_blocks", _boom)
    with pytest.raises(RuntimeError, match="injected CSR failure"):
        merge_crypto_into_market_v14(
            market="US",
            data_root=root_a,
            panel=p_us_a,
            csr_mode="overlay",
            allow_dead_on_derivs=True,
        )
    assert not (root_a / "grid" / "US" / "asset_descriptor_registry.json").exists()
    assert json.loads((root_a / "grid" / "US" / "tickers.json").read_text()) == ["AAPL", "MSFT"]
    us_man = json.loads((root_a / "store" / "US" / "modern" / "manifest.json").read_text())
    assert not us_man.get("meta", {}).get("crypto_unified_merged")

    # Ordinary retry after restoring CSR writer MUST succeed 100%!
    monkeypatch.setattr(m_mod, "write_crypto_overlay_csr_blocks", real_write_ov)
    merge_crypto_into_market_v14(
        market="US", data_root=root_a, panel=p_us_a, csr_mode="overlay", allow_dead_on_derivs=True
    )
    merge_crypto_into_market_v14(
        market="CN", data_root=root_a, panel=p_cn_a, csr_mode="overlay", allow_dead_on_derivs=True
    )
    st_us = SessionStore(root_a / "store" / "US" / "modern")
    st_cn = SessionStore(root_a / "store" / "CN" / "modern")
    uid_us_a = int(st_us.get(us_days.size - 1)["asset_uid"][-1].item())
    uid_cn_a = int(st_cn.get(cn_days.size - 1)["asset_uid"][-1].item())
    exp_xusdt_nov23 = build_crypto_asset_descriptor(
        "XUSDT", listing_date_iso="2023-11-23", is_perp_only=False
    ).asset_uid
    assert exp_xusdt_nov23 == 0x202D8903C4846B97  # Exact Astra golden vector!
    assert uid_us_a == uid_cn_a == exp_xusdt_nov23

    # Case B: Even WITHOUT store/CRYPTO/modern or metadata, US & CN NEVER diverge on Thanksgiving!
    root_b = tmp_path / "without_24x7"
    p_us_b = _setup_mkt(root_b, "US", us_days, ["AAPL", "MSFT"])
    p_cn_b = _setup_mkt(root_b, "CN", cn_days, ["000001.SZ", "600519.SH"])
    merge_crypto_into_market_v14(
        market="US", data_root=root_b, panel=p_us_b, csr_mode="overlay", allow_dead_on_derivs=True
    )
    merge_crypto_into_market_v14(
        market="CN", data_root=root_b, panel=p_cn_b, csr_mode="overlay", allow_dead_on_derivs=True
    )
    uid_us_b = int(
        SessionStore(root_b / "store" / "US" / "modern")
        .get(us_days.size - 1)["asset_uid"][-1]
        .item()
    )
    uid_cn_b = int(
        SessionStore(root_b / "store" / "CN" / "modern")
        .get(cn_days.size - 1)["asset_uid"][-1]
        .item()
    )
    exp_xusdt_unk = build_crypto_asset_descriptor(
        "XUSDT", listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN, is_perp_only=False
    ).asset_uid
    assert uid_us_b == uid_cn_b == exp_xusdt_unk


def test_pass2a_p03_positive_vol_flat_bar_and_exit_tradability_in_panel_builder(
    tmp_path: Path,
) -> None:
    """P0-3: Positive-volume flat bar preserved; zero-vol carried close & untraded exit blocked."""
    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays

    rng = np.random.default_rng(2025)
    t_len, n_a = 120, 6
    c_adj = 50.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=(t_len, n_a)), axis=0))
    o_adj = c_adj * 0.999
    vol = np.full((t_len, n_a), 200_000.0, dtype=np.float64)

    # Asset 0 at day 85: GENUINE positive-volume flat bar (O == C == C_prev, vol > 0)!
    c_adj[85, 0] = c_adj[84, 0]
    o_adj[85, 0] = c_adj[84, 0]
    vol[85, 0] = 500_000.0

    # Asset 1 at day 85: ZERO-volume carried close with O != C!
    c_adj[85, 1] = c_adj[84, 1]
    o_adj[85, 1] = c_adj[84, 1] * 0.98
    vol[85, 1] = 0.0

    # With volume supplied: asset 0 flat bar MUST be preserved; asset 1 zero-vol MUST be NaN!
    res_vol = compute_causal_residual_targets_v14(
        o_adj, c_adj, volume=vol, history=60, minimum=30, device="cpu"
    )
    assert np.isfinite(res_vol["target_y"][84, 0])
    assert np.isnan(res_vol["target_y"][84, 1])

    # Without volume AND without traded_mask: asset 1 carried close (even with O != C!) MUST be NaN!
    res_novol = compute_causal_residual_targets_v14(
        o_adj, c_adj, history=60, minimum=30, device="cpu"
    )
    assert np.isnan(res_novol["target_y"][84, 1])

    # Caller-supplied target_y in build_modern_panel_v14_from_arrays MUST enforce exit tradability!
    dates = [(dt.date(2023, 1, 2) + dt.timedelta(days=i)).isoformat() for i in range(t_len)]
    tks = [f"T{j}" for j in range(n_a)]
    p_raw = c_adj.astype(np.float32)
    v_raw = vol.astype(np.float32)
    # Asset 2 delists after day 90 (vol=0 from day 91 onward)
    v_raw[91:, 2] = 0.0
    supplied_y = np.full((t_len, n_a), 0.01, dtype=np.float32)
    pdir = tmp_path / "panel_p03"
    build_modern_panel_v14_from_arrays(
        market="US",
        out_dir=pdir,
        session_dates=dates,
        tickers=tks,
        open_adj=o_adj.astype(np.float32),
        high_adj=(c_adj * 1.01).astype(np.float32),
        low_adj=(c_adj * 0.99).astype(np.float32),
        close_adj=p_raw,
        vol_adj=v_raw,
        price_raw=p_raw,
        vol_raw=v_raw,
        target_y=supplied_y,
        device="cpu",
    )
    tv = np.load(pdir / "target_valid_mask.npy")
    ty = np.load(pdir / "target_y.npy")
    # Day 84 asset 1 exits on zero-vol day 85 -> MUST be False & NaN!
    assert not bool(tv[84, 1]) and np.isnan(ty[84, 1])
    # Day 90 asset 2 exits on zero-vol day 91 -> MUST be False & NaN!
    assert not bool(tv[90, 2]) and np.isnan(ty[90, 2])
    # Final session T-1 has NO next session -> ALL False & NaN!
    assert not bool(tv[-1].any()) and bool(np.isnan(ty[-1]).all())
    # Normal traded day 84 -> traded day 85 (asset 0 flat positive vol!) -> VALID!
    assert bool(tv[84, 0]) and np.isfinite(ty[84, 0])


def test_pass2a_p011_p120_calendars_mandatory_tape_and_pre1970_dlret() -> None:
    """P0-11 & P1-20: US/CN calendars, mandatory tape/quote gate, and pre-1970 DLRET maturity."""
    # P0-11 calendars: Bush mourning 2018-12-05 closed; 2021-12-31 OPEN; 2003-12-26 early close!
    assert is_us_nyse_holiday_date(dt.date(2018, 12, 5)) is True
    assert is_us_nyse_holiday_date(dt.date(2021, 12, 31)) is False
    assert is_us_nyse_early_close_date(dt.date(2021, 12, 31)) is False
    assert is_us_nyse_early_close_date(dt.date(2003, 12, 26)) is True
    # Built-in CN A-share holiday calendar rejects 2023-10-02 National Day by default!
    assert is_cn_a_share_holiday_date(dt.date(2023, 10, 2)) is True
    assert is_cn_a_share_holiday_date(dt.date(2023, 10, 9)) is False

    def _utc_ns(y: int, mo: int, d: int, h: int, mn: int = 0) -> int:
        return (
            int(
                (
                    dt.datetime(y, mo, d, h, mn, tzinfo=dt.UTC)
                    - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
                ).total_seconds()
            )
            * 10**9
        )

    # 2018-12-05 (Bush mourning) rejected
    with pytest.raises(ValueError, match="closed on holiday"):
        resolve_intraday_active_window_ns(MarketId.US_EQ, _utc_ns(2018, 12, 5, 14, 30), 60)
    # 2021-12-31 (regular open day) accepts H_4H from 09:30 EST -> 13:30 EST!
    ex_21 = resolve_intraday_active_window_ns(MarketId.US_EQ, _utc_ns(2021, 12, 31, 14, 30), 240)
    assert ex_21 == _utc_ns(2021, 12, 31, 18, 30)
    # 2003-12-26 (13:00 EST early close = 210m) rejects H_4H (240m)!
    with pytest.raises(ValueError, match="only 210.0 min remain"):
        resolve_intraday_active_window_ns(MarketId.US_EQ, _utc_ns(2003, 12, 26, 14, 30), 240)
    # 2023-10-02 CN National Day rejected WITHOUT caller-supplied holiday_dates_iso!
    with pytest.raises(ValueError, match="closed on holiday"):
        resolve_intraday_active_window_ns(MarketId.CN_A, _utc_ns(2023, 10, 2, 1, 30), 60)

    # Mandatory observed_active_minutes & has_executable_quote (no silent default maturity!)
    mon_ns = _utc_ns(2023, 7, 24, 13, 30)  # 09:30 EDT
    asof_ns = mon_ns + 6 * 3_600_000_000_000
    with pytest.raises(ValueError, match="observed tape/quote gate"):
        build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon="H_4H",
            decision_ts_ns=mon_ns,
            as_of_cutoff_ts_ns=asof_ns,
            value_fp64=0.003,
        )
    abs_sp = build_intraday_horizon_label_spec(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon="H_4H",
        decision_ts_ns=mon_ns,
        as_of_cutoff_ts_ns=asof_ns,
        value_fp64=0.003,
        observed_active_minutes=240,
        has_executable_quote=None,
        on_incomplete_window="mark_absent",
    )
    assert abs_sp.is_matured is False and abs_sp.absent_reason == LabelAbsentReason.NO_INTRADAY_TAPE

    # P1-20: (dlret_exit_idx=-1, dlret_avail_ts_ns=0) REJECTED; pre-1970 negative Unix ts ACCEPTED!
    ep_pre70 = np.arange(-1800, -100, dtype=np.int64)  # ~1965-01 .. 1969-09 (all negative Unix!)
    cal_60s = build_shifted_h1y_pre2024_calendar(ep_pre70, MarketId.US_EQ)
    tr_60s = np.ones((ep_pre70.size, 3), dtype=bool)
    ex_i = cal_60s.eval.start_idx + 10
    tr_60s[ex_i + 1 :, 0] = False  # Asset 0: valid pre-1970 negative Unix DLRET!
    tr_60s[ex_i + 1 :, 1] = False  # Asset 1: bogus (dlret_exit_idx=-1, dlret_avail_ts_ns=0)!
    tr_60s[ex_i + 1 :, 2] = False  # Asset 2: early-avail clock BEFORE delist exit -> rejected!
    ev_ts_neg = session_open_ts_ns(MarketId.US_EQ, int(ep_pre70[ex_i]))
    assert ev_ts_neg < 0  # Genuine pre-1970 negative Unix timestamp!
    dl_idx_60 = np.array([ex_i, -1, ex_i], dtype=np.int64)
    dl_avail_60 = np.array(
        [ev_ts_neg + 86_400 * 10**9, 0, ev_ts_neg - 86_400 * 10**9], dtype=np.int64
    )
    surv_avail_60 = np.array(
        [session_open_ts_ns(MarketId.US_EQ, int(d)) for d in ep_pre70], dtype=np.int64
    )
    part_60 = evaluate_per_asset_h1y_maturity(
        cal_60s,
        ep_pre70,
        tr_60s,
        dlret_exit_idx=dl_idx_60,
        dlret_avail_ts_ns=dl_avail_60,
        survivor_avail_ts_ns=surv_avail_60,
    )
    ev_sum = part_60["eval"]
    # Asset 0 had 10 valid pre-1970 matured DLRET cells (t=start..start+9 with entry=t+1<=ex_i)
    assert ev_sum.n_dlret_resolved_matured == 10
    # Assets 1 & 2 (10 cells each) MUST be unresolved (20 total, NEVER matured!)
    assert ev_sum.n_delisted_unresolved == 20
    assert (
        ev_sum.max_realized_label_avail_ts_ns is not None
        and ev_sum.max_realized_label_avail_ts_ns < 0
    )


def test_pass2a_p012_p12_p13_p14_p15_astra_counterexamples() -> None:
    """P0-12, P1-2, P1-3, P1-4, P1-5 exact Astra Pass 2A-1 counterexample closures."""
    from dataclasses import FrozenInstanceError

    # 1. P0-12: phi_max_primary == 0.0 with omitted ADV & zero impact -> q_max=0.0, q_star_rec=0.0!
    res_p0 = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.05,
            p_bid_primary=99.95,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.05,
            reference_notional_base=10_000.0,
            delta_hurdle=0.001,
            c_entry_spread_primary=0.0005,
            c_exit_spread_primary=0.0005,
            y_impact_primary=0.0,
            eta_quad_primary=0.0,
            phi_max_primary=0.0,
            adv_base_primary=None,
            stock_borrow_rate_primary_annual=0.02,
        )
    )
    assert res_p0.long_sizes.q_max == 0.0 and res_p0.long_sizes.q_star_rec == 0.0
    assert res_p0.short_sizes.q_max == 0.0 and res_p0.short_sizes.q_star_rec == 0.0

    # 2. P1-2: Side-specific unavailable price maps NaN -> finite +0.0 on MT15 V1 wire; zero slack!
    res_lonly = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=100.0,
            p_ask_primary=100.05,
            p_bid_primary=99.95,
            r_hat_cons_long=0.04,
            r_hat_cons_short=-0.04,
            reference_notional_base=10_000.0,
            delta_hurdle=0.001,
            c_entry_spread_primary=0.0005,
            c_exit_spread_primary=0.0005,
            adv_base_primary=10_000_000.0,
            stock_borrow_rate_primary_annual=None,  # short unavailable -> p_indiff_short is NaN!
        )
    )
    assert res_lonly.long_viable is True and math.isnan(res_lonly.p_indiff_short)
    wp_lonly = IndifferenceWirePayload.from_bounds_result(res_lonly, side=+1)
    assert wp_lonly.p_indiff_short == 0.0 and math.isfinite(wp_lonly.p_indiff_short)
    base_tk = build_golden_v1_ticket()
    tk_lonly = MarketDecisionTicket(
        schema_version=base_tk.schema_version,
        sig_alg_id=base_tk.sig_alg_id,
        execution_mode=base_tk.execution_mode,
        key_id=base_tk.key_id,
        decision_ts_ns=base_tk.decision_ts_ns,
        expires_at_ts_ns=base_tk.expires_at_ts_ns,
        asset_uid=base_tk.asset_uid,
        market_id=base_tk.market_id,
        instrument_type=base_tk.instrument_type,
        horizon_id=base_tk.horizon_id,
        return_kind=base_tk.return_kind,
        execution_clock=base_tk.execution_clock,
        quote_seq_primary=base_tk.quote_seq_primary,
        quote_seq_hedge_opt=None,
        fx_and_currency=base_tk.fx_and_currency,
        indifference_bounds=wp_lonly,
        quantiles_19=base_tk.quantiles_19,
        maturity_audit=base_tk.maturity_audit,
        typed_scalars=base_tk.typed_scalars,
        verdict=base_tk.verdict,
    )
    wire_lonly = tk_lonly.encode()
    assert decode_mt15_ticket(wire_lonly) == tk_lonly
    sig_l = tk_lonly.sign_hmac(GOLDEN_V1_SECRET_KEY)
    v_l = tk_lonly.verify_integrity_and_freshness(
        now_ts_ns=tk_lonly.decision_ts_ns,
        live_primary_quote_seq_no=tk_lonly.quote_seq_primary,
        live_hedge_quote_seq_no=None,
        signature=sig_l,
        verifier_key_ring={tk_lonly.key_id: GOLDEN_V1_SECRET_KEY},
        raw_wire_bytes=wire_lonly,
    )
    assert v_l.ok is True
    # Zero positive slack above q_max == 0.0 (and finite-only wire rejects NaN)!
    with pytest.raises(ValueError, match="must be finite"):
        IndifferenceWirePayload(
            side=+1,
            p_indiff_long=100.0,
            p_indiff_short=float("nan"),
            cap_kind_be=CapKind.FINITE,
            q_breakeven=0.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg=0.0,
            q_max=0.0,
            q_star_rec=0.0,
        )
    with pytest.raises(ValueError, match="exceeds q_max"):
        IndifferenceWirePayload(
            side=+1,
            p_indiff_long=100.0,
            p_indiff_short=0.0,
            cap_kind_be=CapKind.FINITE,
            q_breakeven=0.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg=0.0,
            q_max=0.0,
            q_star_rec=5e-13,
        )

    # 3. P1-3: Reject cvar_max == -inf AND empty scenarios (0, N)!
    with pytest.raises(ValueError, match="-inf"):
        solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=np.array([[0.01, -0.01]]),
                w0=np.zeros(2),
                u_min=np.full((1, 2), -1.0),
                u_max=np.full((1, 2), 1.0),
                sigma=np.eye(2)[None, :, :],
                cvar_max=np.array([-math.inf]),
                scenarios=np.array([[0.01, -0.02], [-0.03, 0.02]]),
            )
        )
    with pytest.raises(ValueError, match="M >= 1"):
        solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=np.array([[0.01, -0.01]]),
                w0=np.zeros(2),
                u_min=np.full((1, 2), -1.0),
                u_max=np.full((1, 2), 1.0),
                sigma=np.eye(2)[None, :, :],
                a_cvar=1.0,
                scenarios=np.zeros((0, 2)),
            )
        )

    # 4. P1-4: Exact Astra (1, -2^40) counterexample (u1 >= 1, W=U, w1 + 2^-40 w2 = 0)!
    # Direct validator check on Astra's exact ray (-1/3, +1/3, +1/3) with dual_res = 3.031649e-13:
    eps_40 = 2.0**-40
    # x = [w1, w2, u1, u2]; eq: w1-u1=0, w2-u2=0; ub: -u1<=-1, +- (w1 + 2^-40 w2) <= 0
    A_eq_a = np.array([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    b_eq_a = np.zeros(2)
    A_ub_a = np.array(
        [
            [0.0, 0.0, -1.0, 0.0],
            [1.0, eps_40, 0.0, 0.0],
            [-1.0, -eps_40, 0.0, 0.0],
        ]
    )
    b_ub_a = np.array([-1.0, 0.0, 0.0])
    cert_bad = validate_farkas_certificate(
        A_eq_a,
        b_eq_a,
        A_ub_a,
        b_ub_a,
        y_eq=np.array([-1.0 / 3.0, 0.0]),
        y_ub=np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]),
    )
    assert abs(cert_bad.dual_norm_residual - eps_40 / 3.0) < 1e-18
    assert cert_bad.is_valid is False  # NEVER falsely certified infeasible!
    # Full solver on the exact feasible problem MUST NOT emit JOINT_CONSTRAINTS_INFEASIBLE!
    sol_240 = solve_fredholm_joint_kkt(
        FredholmProblem(
            mu_hat=np.array([[0.01, 0.0]]),
            w0=np.zeros(2),
            u_min=np.array([[1.0, -math.inf]]),
            u_max=np.array([[math.inf, math.inf]]),
            sigma=np.eye(2)[None, :, :] * 1e-6,
            B_factors=np.array([[[1.0], [eps_40]]]),
            eps_factor=np.array([[0.0]]),
            enforce_neutrality=False,
        )
    )
    assert sol_240.status != FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE

    # 5. P1-5: Frozen DividendReceivable snapshot + atomic apply_split retry!
    led = CorporateActionLedgerV15(initial_cash=10_000.0)
    led.execute_trade(GOLDEN_UID_A, delta_qty=10.0, exec_price=100.0)
    rec = led.apply_ex_dividend(
        "DIV_FROZEN", GOLDEN_UID_A, 2.0, 98.0, ex_date_iso="2023-06-01", pay_date_iso="2023-06-15"
    )
    assert rec is not None
    with pytest.raises(FrozenInstanceError):
        rec.pay_date_iso = "2023-06-01"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        rec.settled = True  # type: ignore[misc]
    # Failed split with invalid ex_price MUST NOT consume corp_event_id!
    with pytest.raises(ValueError):
        led.apply_split("SPL_RETRY", GOLDEN_UID_A, 3, 2, ex_price=-10.0)
    with pytest.raises(ValueError):
        led.apply_split("SPL_RETRY", GOLDEN_UID_A, 3, 2, ex_price=float("nan"))
    # Retrying with valid ex_price succeeds cleanly!
    cil = led.apply_split("SPL_RETRY", GOLDEN_UID_A, 3, 2, ex_price=65.0)
    assert cil == 0 and led.position_micro(GOLDEN_UID_A) == 15_000_000


# ===========================================================================
# 10. Property-Based Hypothesis Fuzz Tests
# ===========================================================================


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    p_prev=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    div_frac=st.floats(min_value=0.005, max_value=0.25, allow_nan=False, allow_infinity=False),
    qty=st.sampled_from([-5.0, -1.0, 1.0, 3.0, 10.0]),
)
def test_hypothesis_ex_div_equity_conservation_zero_femto(
    p_prev: float, div_frac: float, qty: float
) -> None:
    """Property: arbitrary prices/dividends/long-short qty conserve equity to 0 femto-units."""
    p0 = round(p_prev, 2)
    div = round(p0 * div_frac, 2)
    p_ex = round(p0 - div, 2)
    if div <= 0.0 or p_ex <= 0.0:
        return
    uid = GOLDEN_UID_A
    led = CorporateActionLedgerV15(initial_cash=10_000.0)
    led.execute_trade(uid, delta_qty=qty, exec_price=p0)
    eq0 = led.total_equity_femto({uid: p0})
    led.apply_ex_dividend("EV", uid, div, p_ex, ex_date_iso="2023-06-01", pay_date_iso="2023-06-15")
    assert led.total_equity_femto({uid: p_ex}) - eq0 == 0
    led.settle_dividend_pay_date("EV", settlement_date_iso="2023-06-15")
    assert led.total_equity_femto({uid: p_ex}) - eq0 == 0


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    slack=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=1e-4, max_value=10.0, allow_nan=False, allow_infinity=False),
    a=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_indifference_capacity_surplus_equations(
    slack: float, b: float, a: float
) -> None:
    """Property: S(Q_breakeven) == 0, S'(Q_marg) == 0, and 0 < Q_marg < Q_breakeven strictly."""
    sz = compute_capacity_sizes(slack=slack, b_sqrt_eff=b, a_quad_eff=a)
    q_be = sz.q_breakeven_wire
    q_mg = sz.q_marg_wire
    assert 0.0 < q_mg < q_be
    s_be = slack - b * math.sqrt(q_be) - a * q_be
    sp_mg = slack - 1.5 * b * math.sqrt(q_mg) - 2.0 * a * q_mg
    assert abs(s_be) <= 1e-12 * max(1.0, slack)
    assert abs(sp_mg) <= 1e-12 * max(1.0, slack)


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    z=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    alpha=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    c=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    kappa_raw=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_prox_32_box_first_order_optimality(
    z: float, alpha: float, c: float, gamma: float, kappa_raw: float
) -> None:
    """Property: prox_32_box satisfies exact 1D subgradient optimality for all convex parameters."""
    lo, hi = -3.0, 3.0
    u_arr, _ = prox_32_box(
        np.array([z]), alpha=alpha, c_l1=c, gamma_l2=gamma, kappa_raw=kappa_raw, u_min=lo, u_max=hi
    )
    u = float(u_arr[0])
    assert lo - 1e-15 <= u <= hi + 1e-15
    gs = u - z + alpha * (gamma * u + 1.5 * kappa_raw * math.copysign(math.sqrt(abs(u)), u))
    ac = alpha * c
    sub_lo = -ac if u == 0.0 else (ac if u > 0.0 else -ac)
    sub_hi = ac if u == 0.0 else (ac if u > 0.0 else -ac)
    if u <= lo + 1e-12:
        sub_lo = -math.inf
    if u >= hi - 1e-12:
        sub_hi = math.inf
    viol = max(0.0, gs + sub_lo, -(gs + sub_hi))
    assert viol <= 1e-12 * max(1.0, abs(z))


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    q_seq=st.integers(min_value=0, max_value=2**60),
    side=st.sampled_from([-1, 0, 1]),
    p_long=st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    p_short=st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_mt15_tlv_roundtrip_and_crc32c(
    q_seq: int, side: int, p_long: float, p_short: float
) -> None:
    """Property: arbitrary MT15 frames round-trip bit-exact and verify CRC32C."""
    base_tk = build_golden_v1_ticket(quote_seq_primary=q_seq)
    tk = MarketDecisionTicket(
        schema_version=base_tk.schema_version,
        sig_alg_id=base_tk.sig_alg_id,
        execution_mode=base_tk.execution_mode,
        key_id=base_tk.key_id,
        decision_ts_ns=base_tk.decision_ts_ns,
        expires_at_ts_ns=base_tk.expires_at_ts_ns,
        asset_uid=base_tk.asset_uid,
        market_id=base_tk.market_id,
        instrument_type=base_tk.instrument_type,
        horizon_id=base_tk.horizon_id,
        return_kind=base_tk.return_kind,
        execution_clock=base_tk.execution_clock,
        quote_seq_primary=q_seq,
        quote_seq_hedge_opt=None,
        fx_and_currency=base_tk.fx_and_currency,
        indifference_bounds=IndifferenceWirePayload(
            side=side,
            p_indiff_long=p_long,
            p_indiff_short=p_short,
            cap_kind_be=CapKind.FINITE,
            q_breakeven=100.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg=44.0,
            q_max=100.0,
            q_star_rec=40.0,
        ),
        quantiles_19=base_tk.quantiles_19,
        maturity_audit=base_tk.maturity_audit,
        typed_scalars=(),
        verdict=base_tk.verdict,
    )
    raw = encode_mt15_ticket(tk)
    assert decode_mt15_ticket(raw) == tk
    framed = encode_mt15_transport_frame(raw)
    b_out, tk_out = decode_mt15_transport_frame(framed)
    assert b_out == raw and tk_out == tk
    assert crc32c(raw) == struct.unpack("<I", framed[-4:])[0]


# ===========================================================================
# 11. Pass 3A-1 Astra Counterexample Regressions & Bug-to-Property Suites
# ===========================================================================


def test_pass3a_p01_market_independent_perp_only_uid_us_vs_cn() -> None:
    """P0-1: UM-perp-only XUSDT with CN print & ZERO US prints gets identical CRYPTO_PERP UID."""
    from mars_titan.data.crypto_unified_v14 import build_unified_crypto_panel_from_arrays
    from scripts.merge_crypto_into_v14 import build_canonical_merge_registry

    # 2023-11-23 (Thanksgiving) = epoch day 19684: CN open, US closed!
    tg_day = (dt.date(2023, 11, 23) - dt.date(1970, 1, 1)).days
    us_days = np.array([tg_day - 2, tg_day - 1, tg_day + 1], dtype=np.int64)
    cn_days = np.array([tg_day - 2, tg_day - 1, tg_day, tg_day + 1], dtype=np.int64)

    # XUSDT ONLY has UM-perp 1h bars inside 2023-11-23 UTC hours [0..6] (before CN 07:00Z close!).
    # On US (Thanksgiving closed!), 2023-11-23 bars are NOT printed because XUSDT has 0 bars before
    # US 2023-11-22 close and only trades during 2023-11-23 00:00..06:00Z... wait: US 2023-11-24
    # cutoff WOULD capture 2023-11-23 bars if US has 2023-11-24! So drop 2023-11-23 AND 2023-11-24
    # from US (e.g. US ends at 2023-11-22, CN includes 2023-11-23) OR place XUSDT bars strictly
    # between US 2023-11-22 close (21:00Z) and CN 2023-11-23 close (07:00Z) with US ending Nov 22!
    us_days = np.array([tg_day - 2, tg_day - 1], dtype=np.int64)
    cn_days = np.array([tg_day - 2, tg_day - 1, tg_day], dtype=np.int64)

    t0_ms = (
        int(
            (
                dt.datetime(2023, 11, 21, 0, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 1000
    )
    hr_ms = 3_600_000
    btc_starts = t0_ms + np.arange(72, dtype=np.int64) * hr_ms
    spot_1h = {
        "symbol": np.full(btc_starts.size, "BTCUSDT", dtype=object),
        "bar_start_ts_ms": btc_starts,
        "bar_end_ts_ms": btc_starts + hr_ms,
        "open": np.full(btc_starts.size, 37_000.0, dtype=np.float64),
        "high": np.full(btc_starts.size, 37_200.0, dtype=np.float64),
        "low": np.full(btc_starts.size, 36_800.0, dtype=np.float64),
        "close": np.full(btc_starts.size, 37_100.0, dtype=np.float64),
        "volume": np.full(btc_starts.size, 100.0, dtype=np.float64),
        "quote_volume": np.full(btc_starts.size, 3_700_000.0, dtype=np.float64),
        "taker_buy_quote_volume": np.full(btc_starts.size, 1_850_000.0, dtype=np.float64),
    }
    # XUSDT ONLY trades on 2023-11-23 00:00Z..06:00Z -> visible on CN Nov 23 (07:00Z close),
    # ZERO prints on US (which ended Nov 22 21:00Z)!
    x_starts = t0_ms + np.arange(48, 54, dtype=np.int64) * hr_ms
    perp_1h = {
        "symbol": np.full(x_starts.size, "XUSDT", dtype=object),
        "bar_start_ts_ms": x_starts,
        "bar_end_ts_ms": x_starts + hr_ms,
        "open": np.full(x_starts.size, 1.0, dtype=np.float64),
        "high": np.full(x_starts.size, 1.02, dtype=np.float64),
        "low": np.full(x_starts.size, 0.98, dtype=np.float64),
        "close": np.full(x_starts.size, 1.01, dtype=np.float64),
        "volume": np.full(x_starts.size, 1e5, dtype=np.float64),
        "quote_volume": np.full(x_starts.size, 1e5, dtype=np.float64),
        "taker_buy_quote_volume": np.full(x_starts.size, 5e4, dtype=np.float64),
    }
    p_us = build_unified_crypto_panel_from_arrays(
        market="US",
        session_epochs=us_days,
        spot_1h=spot_1h,
        perp_1h=perp_1h,
    )
    p_cn = build_unified_crypto_panel_from_arrays(
        market="CN",
        session_epochs=cn_days,
        spot_1h=spot_1h,
        perp_1h=perp_1h,
    )
    # XUSDT has ZERO prints on US grid, positive perp prints on CN grid, yet BOTH emit metadata!
    x_idx_us = p_us.symbols.index("XUSDT")
    x_idx_cn = p_cn.symbols.index("XUSDT")
    assert bool(np.all(p_us.source_code[:, x_idx_us] == -1))
    assert bool(np.any(p_cn.source_code[:, x_idx_cn] == 2))
    assert p_us.metadata["um_perp_only_symbols"] == ["XUSDT"]
    assert p_cn.metadata["um_perp_only_symbols"] == ["XUSDT"]
    assert detect_panel_perp_only_symbols(p_us) == frozenset({"XUSDT"})
    assert detect_panel_perp_only_symbols(p_cn) == frozenset({"XUSDT"})

    dates_map = {"BTCUSDT": "2017-08-17", "XUSDT": "2023-11-23"}
    _, _, uids_us = build_canonical_merge_registry(
        "US",
        ["AAPL"],
        p_us.symbols,
        perp_only_symbols=detect_panel_perp_only_symbols(p_us),
        crypto_listing_dates_iso=[dates_map[s] for s in p_us.symbols],
    )
    _, _, uids_cn = build_canonical_merge_registry(
        "CN",
        ["000001.SZ"],
        p_cn.symbols,
        perp_only_symbols=detect_panel_perp_only_symbols(p_cn),
        crypto_listing_dates_iso=[dates_map[s] for s in p_cn.symbols],
    )
    # Exact Astra Pass 3A-1 golden vector: perp UID 0x1659252a76f8d598 (NOT spot 0x202d8903c4846b97)
    assert uids_us[x_idx_us] == uids_cn[x_idx_cn] == 0x1659252A76F8D598

    # Legacy panel omitting 'um_perp_only_symbols' when count mismatches local prints FAILS CLOSED!
    p_bad_meta = UnifiedCryptoPanel(
        **{
            **p_us.__dict__,
            "metadata": {"n_um_perp_only_symbols": 1},
        }
    )
    with pytest.raises(ValueError, match="without canonical 'um_perp_only_symbols'"):
        detect_panel_perp_only_symbols(p_bad_meta)


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    us_drop_idx=st.integers(min_value=0, max_value=4),
    cn_drop_idx=st.integers(min_value=0, max_value=4),
    perp_mask=st.lists(st.booleans(), min_size=1, max_size=4),
)
def test_prop_p01_market_independent_perp_only_uid(
    us_drop_idx: int, cn_drop_idx: int, perp_mask: list[bool]
) -> None:
    """Bug-to-Property (P0-1): US vs CN holiday masks never flip CRYPTO_PERP vs CRYPTO_SPOT UID."""
    from mars_titan.data.crypto_unified_v14 import build_unified_crypto_panel_from_arrays

    base_day = (dt.date(2023, 11, 20) - dt.date(1970, 1, 1)).days
    all_days = np.arange(base_day, base_day + 5, dtype=np.int64)
    us_days = np.delete(all_days, us_drop_idx)
    cn_days = np.delete(all_days, cn_drop_idx)

    # Create 1h bars only on day 4 (truncated from US!) for perp-only symbols
    us_days = all_days[: max(1, 4 - (us_drop_idx % 2))]
    cn_days = all_days[: max(1, 5 - (cn_drop_idx % 2))]
    t0_ms = (
        int(
            (
                dt.datetime(2023, 11, 20, 0, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 1000
    )
    hr_ms = 3_600_000
    h_all = t0_ms + np.arange(5 * 24, dtype=np.int64) * hr_ms
    h_late = t0_ms + np.arange(4 * 24, 4 * 24 + 6, dtype=np.int64) * hr_ms

    def _concat_cols(items: list[tuple[str, np.ndarray]]) -> dict[str, np.ndarray] | None:
        if not items:
            return None
        syms = np.concatenate([np.full(ts.size, s, dtype=object) for s, ts in items])
        starts = np.concatenate([ts for _, ts in items])
        n = starts.size
        return {
            "symbol": syms,
            "bar_start_ts_ms": starts,
            "bar_end_ts_ms": starts + hr_ms,
            "open": np.full(n, 10.0),
            "high": np.full(n, 10.2),
            "low": np.full(n, 9.8),
            "close": np.full(n, 10.1),
            "volume": np.full(n, 1000.0),
            "quote_volume": np.full(n, 10_000.0),
            "taker_buy_quote_volume": np.full(n, 5_000.0),
        }

    spot_items: list[tuple[str, np.ndarray]] = []
    perp_items: list[tuple[str, np.ndarray]] = []
    expected_perp_only: set[str] = set()
    for i, is_p in enumerate(perp_mask):
        sym = f"C{i}USDT"
        if is_p:
            perp_items.append((sym, h_late))
            expected_perp_only.add(sym)
        else:
            spot_items.append((sym, h_all))

    p_us = build_unified_crypto_panel_from_arrays(
        market="US",
        session_epochs=us_days,
        spot_1h=_concat_cols(spot_items),
        perp_1h=_concat_cols(perp_items),
    )
    p_cn = build_unified_crypto_panel_from_arrays(
        market="CN",
        session_epochs=cn_days,
        spot_1h=_concat_cols(spot_items),
        perp_1h=_concat_cols(perp_items),
    )
    assert detect_panel_perp_only_symbols(p_us) == frozenset(expected_perp_only)
    assert detect_panel_perp_only_symbols(p_cn) == frozenset(expected_perp_only)


def test_pass3a_p02_shifted_legacy_store_block_augmenter_and_fail_closed(tmp_path: Path) -> None:
    """P0-2: Shifted legacy store (26845 -> 15400) recovers real features; unmapped fails closed."""
    import torch

    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.dataset_v13 import (
        BlockAugmenter,
        FeatureBlock,
        remap_store_asset_ids_to_grid_slots,
    )
    from mars_titan.data.session_store_v13 import SessionSequence, SessionStore, SessionStoreWriter

    # 1. Exact Astra witness numbers: n_eq=15400, n_cry=331, offset=26845 -> 26845 maps to 15400!
    mapped = remap_store_asset_ids_to_grid_slots(
        np.array([0, 15399, 15400, 26844, 26845, 26845 + 330, 26845 + 331], dtype=np.int64),
        n_equity_tickers=15400,
        n_crypto_tickers=331,
        crypto_id_offset=26845,
    )
    assert mapped.tolist() == [0, 15399, -1, -1, 15400, 15730, -1]

    # 2. End-to-end shifted legacy store + CSR block readback via BlockAugmenter & FeatureBlock!
    root = tmp_path / "shifted_legacy"
    days = np.arange(19600, 19606, dtype=np.int64)
    eq_tks = ["AAPL", "MSFT", "GOOG"]
    cry_tks = ["BTCUSDT", "ETHUSDT"]
    all_tks = eq_tks + cry_tks
    shifted_offset = 26845

    gdir = root / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", days)
    (gdir / "tickers.json").write_text(json.dumps(all_tks), encoding="utf-8")

    # Write CSR block indexed on dense unified grid [0..4] (BTCUSDT=3, ETHUSDT=4)
    bdir = root / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    n_t, n_a = days.size, len(all_tks)
    feats = np.zeros((n_t * n_a, 4), dtype=np.float32)
    for t in range(n_t):
        for a in range(n_a):
            feats[t * n_a + a] = float((t + 1) * 10 + (a + 1))
    np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_a, n_a, dtype=np.int64))
    np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_a, dtype=np.int32), n_t))
    np.save(bdir / "features.npy", feats)
    np.save(bdir / "mask.npy", np.ones((n_t * n_a, 4), dtype=np.uint8))
    finalize_csr_feature_block(
        bdir,
        feature_names=["f0", "f1", "f2", "f3"],
        session_epochs=days,
        feat_shape=(4,),
        mask_shape=(4,),
        n_assets=n_a,
        bitpack_mask=False,
        tickers=all_tks,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )

    # Write a legacy shifted SessionStore with crypto IDs [26845, 26846] + splits_meta
    sdir = root / "store" / "US" / "modern"
    w = SessionStoreWriter(
        sdir,
        chunk_rows=1000,
        meta={
            "market": "US",
            "splits_meta": {
                "n_equity_tickers": len(eq_tks),
                "n_crypto_tickers": len(cry_tks),
                "crypto_id_offset": shifted_offset,
            },
        },
    )
    for d in days.tolist():
        w.append(
            {
                "day_int": d,
                "asset_ids": torch.tensor([0, 1, 2, shifted_offset, shifted_offset + 1]),
                "is_crypto": torch.tensor([False, False, False, True, True]),
                "physics_v4": torch.zeros((5, 2), dtype=torch.float32),
            }
        )
    w.close()

    # Auto-detect shifted offset from store manifest -> non-zero real features on BOTH paths!
    aug = BlockAugmenter("US", root, ["quant34_v2"], mode="physics", scale="none")
    assert aug._asset_id_remap == (3, 2, shifted_offset)
    st = SessionStore(sdir)
    s0_call = aug(st.get(0))
    # Columns [2:6] = features, [6:10] = mask; BTCUSDT (row 3 -> 14.0), ETHUSDT (row 4 -> 15.0)
    np.testing.assert_allclose(s0_call["physics_v4"][3, 2:6].numpy(), [14.0, 14.0, 14.0, 14.0])
    np.testing.assert_allclose(s0_call["physics_v4"][3, 6:10].numpy(), [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(s0_call["physics_v4"][4, 2:6].numpy(), [15.0, 15.0, 15.0, 15.0])
    # SessionSequence fast preallocated path MUST match bit-for-bit!
    seq = SessionSequence.from_store(st, transforms=[aug])
    s0_pre = seq[0]
    assert torch.equal(s0_pre["physics_v4"], s0_call["physics_v4"])
    # FeatureBlock.rows directly with asset_id_remap MUST match!
    fb = FeatureBlock(
        bdir,
        grid_epochs=days,
        n_assets=n_a,
        grid_tickers=all_tks,
        asset_id_remap=(3, 2, shifted_offset),
    )
    f_r, m_r = fb.rows(int(days[0]), np.array([shifted_offset, shifted_offset + 1], dtype=np.int64))
    np.testing.assert_allclose(f_r[0], [14.0, 14.0, 14.0, 14.0])
    np.testing.assert_allclose(m_r, np.ones((2, 4), dtype=np.float32))

    # WITHOUT remap metadata (e.g. uncertified shifted store), shifted crypto ID MUST fail closed!
    aug_no_remap = BlockAugmenter("US", root, ["quant34_v2"], mode="physics", scale="none")
    aug_no_remap._asset_id_remap = None
    with pytest.raises(ValueError, match="without certified dense slot alignment"):
        aug_no_remap(st.get(0))


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    n_eq=st.integers(min_value=1, max_value=200),
    n_cry=st.integers(min_value=1, max_value=100),
    gap=st.integers(min_value=1, max_value=500),
)
def test_prop_p02_shifted_store_remap_bijection_and_century_isolation(
    n_eq: int, n_cry: int, gap: int
) -> None:
    """Bug-to-Property (P0-2): Shifted remap is exact bijection on eq/crypto and -1 on gap."""
    from mars_titan.data.dataset_v13 import remap_store_asset_ids_to_grid_slots

    offset = n_eq + gap
    ids = np.arange(-2, offset + n_cry + 5, dtype=np.int64)
    out = remap_store_asset_ids_to_grid_slots(
        ids, n_equity_tickers=n_eq, n_crypto_tickers=n_cry, crypto_id_offset=offset
    )
    for raw_id, slot in zip(ids.tolist(), out.tolist(), strict=True):
        if 0 <= raw_id < n_eq:
            assert slot == raw_id
        elif offset <= raw_id < offset + n_cry:
            assert slot == n_eq + (raw_id - offset)
        else:
            assert slot == -1


def test_pass3a_p03_crypto_causal_targets_zero_vol_exit_and_flat_bar() -> None:
    """P0-3: Exact Astra 2-coin V8 counterexample yields NaN/False; positive-vol flat bar kept."""
    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets

    rng = np.random.default_rng(2026)
    n_t = 120
    days = np.arange(19400, 19400 + n_t, dtype=np.int64)
    # Coin 0 = BTCUSDT (peer), Coin 1 = ALTUSDT (subject)
    btc_r = rng.normal(0.001, 0.02, size=n_t)
    alt_r = 0.8 * btc_r + rng.normal(0.0, 0.015, size=n_t)
    btc_c = 30_000.0 * np.exp(np.cumsum(btc_r))
    alt_c = 10.0 * np.exp(np.cumsum(alt_r))
    close_p = np.column_stack([btc_c, alt_c]).astype(np.float32)
    open_p = (close_p * np.float32(0.999)).astype(np.float32)
    qv = np.full((n_t, 2), 5_000_000.0, dtype=np.float32)

    # Exact Astra counterexample at t=105 -> exit t+1=106 (after >97 valid fit pairs):
    # Subject exit volume == 0.0, quoted close moves +5%, peer returns -1.4%!
    close_p[106, 0] = close_p[105, 0] * np.float32(1.0 - 0.014)
    close_p[106, 1] = close_p[105, 1] * np.float32(1.05)
    qv[106, 1] = np.float32(0.0)

    # At t=102 -> exit t+1=103: GENUINE positive-volume flat close on ALTUSDT!
    close_p[103, 1] = close_p[102, 1]
    open_p[103, 1] = close_p[102, 1]
    qv[103, 1] = np.float32(8_000_000.0)

    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("BTCUSDT", "ALTUSDT"),
        open_p=open_p,
        high_p=close_p * np.float32(1.01),
        low_p=close_p * np.float32(0.99),
        close_p=close_p,
        base_vol=qv / np.maximum(close_p, 1.0),
        quote_vol=qv,
        taker_buy_qv=qv * np.float32(0.5),
        rv_1h=np.full((n_t, 2), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, 2), 0.0003, dtype=np.float32),
        n_1h_bars=np.where(qv > 0, np.int16(24), np.int16(0)),
        source_code=np.where(qv > 0, np.int8(1), np.int8(-1)),
        perp_close=close_p,
        perp_funding_24h=np.zeros((n_t, 2), dtype=np.float32),
        prem_index_close=np.zeros((n_t, 2), dtype=np.float32),
        oi_value=np.full((n_t, 2), 1e7, dtype=np.float32),
        toptrader_ls_pos=np.ones((n_t, 2), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((n_t, 2), dtype=np.float32),
        hourly_bars={},
        metadata={},
    )
    out = compute_crypto_causal_targets(panel)
    # Zero-vol exit at t+1=106 MUST yield NaN & False for decision t=105 (NEVER +0.06684457!)
    assert np.isnan(out["target_y"][105, 1])
    assert not bool(out["target_valid_mask"][105, 1])
    # Positive-volume flat close at t+1=103 MUST remain finite & valid for decision t=102!
    assert np.isfinite(out["target_y"][102, 1])
    assert bool(out["target_valid_mask"][102, 1])
    # Final session T-1 has no next-day exit -> ALL False & NaN!
    assert not bool(out["target_valid_mask"][-1].any())
    assert bool(np.isnan(out["target_y"][-1]).all())


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    zero_vol_positions=st.lists(
        st.tuples(st.integers(min_value=50, max_value=89), st.integers(min_value=0, max_value=2)),
        min_size=1,
        max_size=12,
        unique=True,
    )
)
def test_prop_p03_crypto_targets_zero_vol_never_valid(
    zero_vol_positions: list[tuple[int, int]],
) -> None:
    """Bug-to-Property (P0-3): Zero-volume decision OR exit ALWAYS produces NaN & mask False."""
    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets

    rng = np.random.default_rng(77)
    n_t, n_c = 95, 3
    days = np.arange(19500, 19500 + n_t, dtype=np.int64)
    close_p = (50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_t, n_c)), axis=0))).astype(
        np.float32
    )
    qv = np.full((n_t, n_c), 2_000_000.0, dtype=np.float32)
    for t_z, j_z in zero_vol_positions:
        qv[t_z, j_z] = np.float32(0.0)
    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        open_p=close_p * np.float32(0.999),
        high_p=close_p * np.float32(1.01),
        low_p=close_p * np.float32(0.99),
        close_p=close_p,
        base_vol=qv / np.maximum(close_p, 1.0),
        quote_vol=qv,
        taker_buy_qv=qv * np.float32(0.5),
        rv_1h=np.full((n_t, n_c), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, n_c), 0.0003, dtype=np.float32),
        n_1h_bars=np.where(qv > 0, np.int16(24), np.int16(0)),
        source_code=np.where(qv > 0, np.int8(1), np.int8(-1)),
        perp_close=close_p,
        perp_funding_24h=np.zeros((n_t, n_c), dtype=np.float32),
        prem_index_close=np.zeros((n_t, n_c), dtype=np.float32),
        oi_value=np.full((n_t, n_c), 1e7, dtype=np.float32),
        toptrader_ls_pos=np.ones((n_t, n_c), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((n_t, n_c), dtype=np.float32),
        hourly_bars={},
        metadata={},
    )
    out = compute_crypto_causal_targets(panel)
    tv = out["target_valid_mask"]
    ty = out["target_y"]
    assert not bool(tv[-1].any()) and bool(np.isnan(ty[-1]).all())
    for t_z, j_z in zero_vol_positions:
        assert not bool(tv[t_z, j_z]) and np.isnan(ty[t_z, j_z])
        if t_z > 0:
            assert not bool(tv[t_z - 1, j_z]) and np.isnan(ty[t_z - 1, j_z])


def test_pass3a_p011_calendar_fail_closed_and_direct_horizon_spec_attestation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-11: Calendar-load failure fails closed (never admits 2023-10-04); direct spec gated."""
    import exchange_calendars as xcals

    from mars_titan.v15.contracts import horizon_labels as hl_mod

    # 1. Canonical XSHG marks Wednesday 2023-10-04 CLOSED!
    assert is_cn_a_share_holiday_date(dt.date(2023, 10, 4)) is True

    # 2. Calendar-load exception MUST fail closed with RuntimeError (NEVER 5-date CN fallback!)
    hl_mod._load_exchange_calendar.cache_clear()
    hl_mod._exchange_session_dates.cache_clear()
    hl_mod._xnys_early_close_hm_map.cache_clear()
    try:
        monkeypatch.setattr(
            xcals,
            "get_calendar",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("simulated calendar load failure")
            ),
        )
        with pytest.raises(RuntimeError, match="refusing incomplete holiday fallback"):
            is_cn_a_share_holiday_date(dt.date(2023, 10, 4))
        with pytest.raises(RuntimeError, match="refusing incomplete holiday fallback"):
            is_us_nyse_holiday_date(dt.date(2023, 7, 4))
    finally:
        monkeypatch.undo()
        hl_mod._load_exchange_calendar.cache_clear()
        hl_mod._exchange_session_dates.cache_clear()
        hl_mod._xnys_early_close_hm_map.cache_clear()

    # 3. Direct HorizonLabelSpec(..., is_matured=True) on regular open session WITHOUT tape/quote
    #    attestation MUST raise ValueError!
    def _utc_ns(y: int, mo: int, d: int, h: int, mn: int = 0) -> int:
        return (
            int(
                (
                    dt.datetime(y, mo, d, h, mn, tzinfo=dt.UTC)
                    - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
                ).total_seconds()
            )
            * 10**9
        )

    ent_ns = _utc_ns(2023, 7, 24, 13, 30)  # Monday 09:30 EDT
    ext_ns = _utc_ns(2023, 7, 24, 14, 30)  # Monday 10:30 EDT (valid 60m regular session!)
    with pytest.raises(ValueError, match="observed tape & quote attestation"):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1H,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
            decision_ts_ns=ent_ns,
            entry_ts_ns=ent_ns,
            exit_ts_ns=ext_ns,
            settle_ts_ns=ext_ns,
            label_avail_ts_ns=ext_ns,
            as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
            is_matured=True,
            value_fp64=0.004,
        )
    # Succeeds ONLY with explicit has_executable_quote=True AND observed_active_minutes >= 60!
    ok_spec = HorizonLabelSpec(
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1H,
        return_kind=ReturnKind.LOG_INCREMENT,
        execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
        decision_ts_ns=ent_ns,
        entry_ts_ns=ent_ns,
        exit_ts_ns=ext_ns,
        settle_ts_ns=ext_ns,
        label_avail_ts_ns=ext_ns,
        as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
        is_matured=True,
        value_fp64=0.004,
        observed_active_minutes=60,
        has_executable_quote=True,
    )
    assert ok_spec.is_matured is True


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    hid=st.sampled_from(
        [
            HorizonId.H_1MIN,
            HorizonId.H_5M,
            HorizonId.H_15M,
            HorizonId.H_30M,
            HorizonId.H_1H,
            HorizonId.H_4H,
        ]
    ),
    quote_flag=st.sampled_from([None, False, True]),
    deficit=st.integers(min_value=1, max_value=10),
)
def test_prop_p011_direct_intraday_spec_rejects_unattested_or_short_tape(
    hid: HorizonId, quote_flag: bool | None, deficit: int
) -> None:
    """Bug-to-Property (P0-11): Direct matured intraday HorizonLabelSpec fails without full tape."""
    hdef = HORIZON_DEFINITIONS[hid]
    assert hdef.active_minutes is not None
    ent_ns = (
        int(
            (
                dt.datetime(2023, 7, 24, 13, 30, tzinfo=dt.UTC)
                - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 10**9
    )
    ext_ns = resolve_intraday_active_window_ns(MarketId.US_EQ, ent_ns, hdef.active_minutes)
    obs_min = hdef.active_minutes if quote_flag is not True else (hdef.active_minutes - deficit)
    with pytest.raises(ValueError, match="observed tape & quote attestation"):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=hid,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
            decision_ts_ns=ent_ns,
            entry_ts_ns=ent_ns,
            exit_ts_ns=ext_ns,
            settle_ts_ns=ext_ns,
            label_avail_ts_ns=ext_ns,
            as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
            is_matured=True,
            value_fp64=0.002,
            observed_active_minutes=obs_min,
            has_executable_quote=quote_flag,
        )


def test_pass3a_p07_century_strict_pit_zeroes_revised_shiller_cape(tmp_path: Path) -> None:
    """P0-7: strict_pit=True zeroes revised Shiller CAPE (macro[:,0] & context[:,0]) on reads."""
    import torch

    from mars_titan.data.dataset_v13 import (
        iter_continuous_century_sessions,
        load_v13_splits,
        zero_ineligible_shiller_cape_session,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. iter_continuous_century_sessions strict_pit=True vs False
    n_a = 20
    x_raw = np.ones((n_a, 10), dtype=np.float32)
    x_raw[:, 7] = 3.25  # Revised Shiller CAPE slot!
    x_raw[:, 8] = 1.50  # Second macro slot MUST be preserved!
    payload = {
        "market": "US",
        "sessions": [
            {
                "date": "1950-06-15",
                "x": x_raw,
                "y": np.full(n_a, 0.01, dtype=np.float32),
                "assets": [f"HIST_{i}" for i in range(n_a)],
            }
        ],
    }
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 2,
        "macro_dim": 3,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 7,
        "context_dim": 8,
        "exposures_dim": 7,
        "rmt_dim": 2,
    }
    first_mod = {
        "day_int": torch.tensor(10957, dtype=torch.int64),
        "modality_mask": torch.ones((1, 5), dtype=torch.bool),
        "context": torch.zeros((1, 8), dtype=torch.float32),
    }
    s_leg = next(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims,
            modern_tickers=["AAPL"],
            first_modern_session=first_mod,
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            strict_pit=False,
        )
    )
    s_pit = next(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims,
            modern_tickers=["AAPL"],
            first_modern_session=first_mod,
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            strict_pit=True,
        )
    )
    assert float(s_leg["macro"][0, 0]) == pytest.approx(3.25)
    assert float(s_leg["context"][0, 0]) == pytest.approx(3.25)
    assert bool((s_pit["macro"][:, 0] == 0.0).all())
    assert bool((s_pit["context"][:, 0] == 0.0).all())
    assert float(s_pit["macro"][0, 1]) == pytest.approx(1.50)
    assert torch.equal(s_pit["prices"], s_leg["prices"])

    # 2. load_v13_splits(..., dataset_arm="v13_continuo_1926", strict_pit=True) on legacy disk store
    root = tmp_path / "pit_store"
    cw = SessionStoreWriter(
        root / "store" / "US" / "century",
        chunk_rows=1000,
        meta={"market": "US"},  # Legacy store lacks shiller_cape_strict_pit_eligible!
    )
    for d in range(-5000, -4995):
        cw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(10000, 10004, dtype=torch.int64),
                "macro": torch.tensor([[2.75, 0.5, -0.2]] * 4, dtype=torch.float32),
                "context": torch.tensor([[2.75, 0.5, -0.2, 0.1]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    cw.close()
    mw = SessionStoreWriter(
        root / "store" / "US" / "modern",
        chunk_rows=1000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 4}}},
    )
    for d in range(11000, 11600):
        mw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(4, dtype=torch.int64),
                "macro": torch.tensor([[1.1, 0.2, 0.3]] * 4, dtype=torch.float32),
                "context": torch.tensor([[1.1, 0.2, 0.3, 0.4]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    mw.close()

    sp_leg = load_v13_splits("US", "v13_continuo_1926", root, strict_pit=False)
    sp_pit = load_v13_splits("US", "v13_continuo_1926", root, strict_pit=True)
    assert sp_pit["strict_pit"] is True and sp_pit["strict_pit_shiller_cape_zeroed"] is True
    # Century session 0: legacy retains 2.75, strict_pit zeroes macro[:,0] & context[:,0]!
    assert float(sp_leg["train"][0]["macro"][0, 0]) == pytest.approx(2.75)
    assert bool((sp_pit["train"][0]["macro"][:, 0] == 0.0).all())
    assert bool((sp_pit["train"][0]["context"][:, 0] == 0.0).all())
    assert float(sp_pit["train"][0]["macro"][0, 1]) == pytest.approx(0.5)
    # Modern session (after 5 century sessions) remains untouched!
    assert float(sp_pit["train"][5]["macro"][0, 0]) == pytest.approx(1.1)
    # Direct helper preserves non-zeroed columns bit-for-bit
    clean_s = zero_ineligible_shiller_cape_session(sp_leg["train"][0])
    assert bool((clean_s["macro"][:, 0] == 0.0).all())
    assert torch.equal(clean_s["macro"][:, 1:], sp_leg["train"][0]["macro"][:, 1:])


def test_pass3a_p12_mt15_finite_only_wire_rejects_qnan_bytes() -> None:
    """P1-2: MT15 V1 wire is strictly finite-only; injected quiet-NaN bytes rejected on decode."""
    base_tk = build_golden_v1_ticket()
    # 1. Golden 605 B byte-exact SHA-256 unchanged
    raw_gold = encode_mt15_ticket(base_tk)
    assert len(raw_gold) == 605
    assert hashlib.sha256(raw_gold).hexdigest() == GOLDEN_V1_SHA256_HEX

    # 2. Tamper p_indiff_short wire slot inside Tag 0x0002 to quiet-NaN 00 00 00 00 00 00 f8 7f
    #    (Tag 0x0002 starts after 26B header + Tag 0x0001 TLV; locate p_indiff_short IEEE754 bytes!)
    p_short_le = struct.pack("<d", base_tk.indifference_bounds.p_indiff_short)
    idx = raw_gold.index(p_short_le)
    tampered = bytearray(raw_gold)
    tampered[idx : idx + 8] = bytes.fromhex("000000000000f87f")
    with pytest.raises(ValueError, match="non-finite float nan forbidden on wire"):
        decode_mt15_ticket(bytes(tampered))


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    side=st.sampled_from([-1, 0, 1]),
    p_active=st.floats(min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False),
    q_max=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p12_mt15_strict_finite_wire_invariant(
    side: int, p_active: float, q_max: float, frac: float
) -> None:
    """Bug-to-Property (P1-2): Inactive side encodes finite +0.0 and wire never contains NaN/Inf."""
    p_long = p_active if side == 1 else 0.0
    p_short = p_active if side == -1 else 0.0
    q_star = q_max * frac
    wp = IndifferenceWirePayload(
        side=side,
        p_indiff_long=p_long,
        p_indiff_short=p_short,
        cap_kind_be=CapKind.FINITE,
        q_breakeven=q_max,
        cap_kind_marg=CapKind.FINITE,
        q_marg=q_max,
        q_max=q_max,
        q_star_rec=q_star,
    )
    base_tk = build_golden_v1_ticket()
    tk = MarketDecisionTicket(
        schema_version=base_tk.schema_version,
        sig_alg_id=base_tk.sig_alg_id,
        execution_mode=base_tk.execution_mode,
        key_id=base_tk.key_id,
        decision_ts_ns=base_tk.decision_ts_ns,
        expires_at_ts_ns=base_tk.expires_at_ts_ns,
        asset_uid=base_tk.asset_uid,
        market_id=base_tk.market_id,
        instrument_type=base_tk.instrument_type,
        horizon_id=base_tk.horizon_id,
        return_kind=base_tk.return_kind,
        execution_clock=base_tk.execution_clock,
        quote_seq_primary=base_tk.quote_seq_primary,
        quote_seq_hedge_opt=None,
        fx_and_currency=base_tk.fx_and_currency,
        indifference_bounds=wp,
        quantiles_19=base_tk.quantiles_19,
        maturity_audit=base_tk.maturity_audit,
        typed_scalars=(),
        verdict=base_tk.verdict,
    )
    wire = tk.encode()
    dec = decode_mt15_ticket(wire)
    assert dec == tk
    # Inspect decoded <f8 fields directly (NEVER raw full-wire bytes, since integer
    # quote_seq_primary=0x7ff8000000000000 legitimately shares bytes 000000000000f87f!)
    ib = dec.indifference_bounds
    for fval in (
        ib.p_indiff_long,
        ib.p_indiff_short,
        ib.q_breakeven,
        ib.q_marg,
        ib.q_max,
        ib.q_star_rec,
    ):
        assert math.isfinite(fval) and not (fval == 0.0 and math.copysign(1.0, fval) < 0.0)
    assert all(math.isfinite(q) for q in dec.quantiles_19.quantiles_19)
    # Legal integer quote_seq_primary=0x7ff8000000000000 (same 8 bytes as qNaN!) MUST round-trip!
    from dataclasses import replace

    tk_qseq = replace(tk, quote_seq_primary=0x7FF8000000000000)
    assert decode_mt15_ticket(tk_qseq.encode()) == tk_qseq


def test_pass3a_p14_exact_rational_farkas_nearly_parallel_counterexample() -> None:
    """P1-4: Exact Astra Pass 3A-1 eps=2^-40 nearly-parallel feasible system NEVER certified."""
    eps = 2.0**-40
    # Equality x1 + x2 = 0, inequality x1 + (1 + eps)*x2 <= -1; feasible point x = (2^40, -2^40)!
    A_eq = np.array([[1.0, 1.0]], dtype=np.float64)
    b_eq = np.array([0.0], dtype=np.float64)
    A_ub = np.array([[1.0, 1.0 + eps]], dtype=np.float64)
    b_ub = np.array([-1.0], dtype=np.float64)
    y_eq = np.array([-0.5], dtype=np.float64)
    y_ub = np.array([0.5], dtype=np.float64)

    # 1. Unbounded system IS feasible at (2^40, -2^40) -> MUST be rejected (is_valid=False)!
    c_unb = validate_farkas_certificate(A_eq, b_eq, A_ub, b_ub, y_eq=y_eq, y_ub=y_ub)
    assert c_unb.is_valid is False
    assert abs(c_unb.dual_norm_residual - 0.5 * eps) < 1e-18

    # 2. On bounded box [-100, 100]^2 (strictly excludes (2^40, -2^40)), system IS infeasible!
    c_small_box = validate_farkas_certificate(
        A_eq, b_eq, A_ub, b_ub, y_eq=y_eq, y_ub=y_ub, primal_box_radius=100.0
    )
    assert c_small_box.is_valid is True

    # 3. On bounded box [-2^41, 2^41]^2 (CONTAINS feasible (2^40, -2^40)), MUST be False!
    c_big_box = validate_farkas_certificate(
        A_eq, b_eq, A_ub, b_ub, y_eq=y_eq, y_ub=y_ub, primal_box_radius=2.0**41
    )
    assert c_big_box.is_valid is False


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    exp_eps=st.integers(min_value=10, max_value=48),
    x1=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    x2=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    y_e=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    y_u=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p14_exact_farkas_never_certifies_any_feasible_system(
    exp_eps: int, x1: float, x2: float, y_e: float, y_u: float
) -> None:
    """Bug-to-Property (P1-4): NO feasible linear system EVER gets a valid Farkas certificate."""
    from fractions import Fraction

    eps = 2.0 ** (-exp_eps)
    # Construct exact rational feasible point to avoid even float-rounding infeasibility
    A_eq = np.array([[1.0, 1.0]], dtype=np.float64)
    A_ub = np.array([[1.0, 1.0 + eps]], dtype=np.float64)
    # Choose exact dyadic x_feas = (2^k, -2^k) + rounded (x1, x2)
    xf1 = float(round(x1))
    xf2 = float(round(x2))
    # Ensure exact representation of b_eq and b_ub >= A_ub @ x_feas
    b_eq = np.array([float(Fraction(xf1) + Fraction(xf2))], dtype=np.float64)
    ub_exact = Fraction(xf1) + (Fraction(1) + Fraction(eps)) * Fraction(xf2)
    b_ub = np.array([float(ub_exact) + 1e-6], dtype=np.float64)
    cert = validate_farkas_certificate(
        A_eq,
        b_eq,
        A_ub,
        b_ub,
        y_eq=np.array([y_e], dtype=np.float64),
        y_ub=np.array([y_u], dtype=np.float64),
    )
    assert cert.is_valid is False


def test_pass3a_p15_checked_i64_split_overflow_atomic_retry() -> None:
    """P1-5: Exact Astra 2^62 microshares + 2-for-1 split raises LedgerOverflowError atomically."""
    from mars_titan.v15.contracts.corporate_actions import (
        I64_MAX,
        I64_MIN,
        LedgerOverflowError,
        checked_qty_micro_i64,
    )

    assert checked_qty_micro_i64(I64_MAX) == I64_MAX
    assert checked_qty_micro_i64(I64_MIN) == I64_MIN
    with pytest.raises(LedgerOverflowError):
        checked_qty_micro_i64(I64_MAX + 1)
    with pytest.raises(LedgerOverflowError):
        checked_qty_micro_i64(I64_MIN - 1)

    led = CorporateActionLedgerV15(initial_cash=1_000_000.0)
    led._positions_micro[GOLDEN_UID_A] = 1 << 62  # Exact 2^62 microshares!
    cash_before = led.cash_femto

    # 2-for-1 split yields 2^63 == I64_MAX + 1 -> MUST raise LedgerOverflowError & NOT mutate!
    with pytest.raises(LedgerOverflowError):
        led.apply_split("SPL_OVF", GOLDEN_UID_A, 2, 1, ex_price=50.0)
    assert led.position_micro(GOLDEN_UID_A) == (1 << 62)
    assert led.cash_femto == cash_before
    # Event ID was NOT consumed: safe 1-for-2 reverse split with SAME corp_event_id succeeds!
    cil = led.apply_split("SPL_OVF", GOLDEN_UID_A, 1, 2, ex_price=200.0)
    assert cil == 0 and led.position_micro(GOLDEN_UID_A) == (1 << 61)


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    qty_micro=st.integers(min_value=-(1 << 63), max_value=(1 << 63) - 1),
    num=st.integers(min_value=1, max_value=10),
    den=st.integers(min_value=1, max_value=10),
)
def test_prop_p15_ledger_i64_split_overflow_or_conservation(
    qty_micro: int, num: int, den: int
) -> None:
    """Bug-to-Property (P1-5): Split either overflows atomically (no mutation) or stays in i64."""
    from mars_titan.v15.contracts.corporate_actions import I64_MAX, I64_MIN, LedgerOverflowError

    led = CorporateActionLedgerV15(initial_cash=100_000.0)
    led._positions_micro[GOLDEN_UID_A] = qty_micro
    cash0 = led.cash_femto
    raw_num = qty_micro * num
    q_new = raw_num // den if raw_num >= 0 else -((-raw_num) // den)
    if q_new < I64_MIN or q_new > I64_MAX:
        with pytest.raises(LedgerOverflowError):
            led.apply_split("EV_PROP", GOLDEN_UID_A, num, den, ex_price=10.0)
        assert led.position_micro(GOLDEN_UID_A) == qty_micro
        assert led.cash_femto == cash0
        assert "EV_PROP" not in led._applied_events
    else:
        led.apply_split("EV_PROP", GOLDEN_UID_A, num, den, ex_price=10.0)
        assert I64_MIN <= led.position_micro(GOLDEN_UID_A) <= I64_MAX
        assert led.position_micro(GOLDEN_UID_A) == q_new


def test_pass3a_p120_post_exit_dlret_missing_survivor_clock_and_int64_min_mask() -> None:
    """P1-20: Reject dlret_exit_idx > ex_idx, omitted survivor_avail_ts_ns, and INT64_MIN+OK."""
    # 1. Exact Astra counterexample: last_tr=2, scheduled ex_idx=253 (t=0), dlret_exit_idx=254!
    syn_ep = np.arange(PRE_2024_EPOCH_DAY - 1_700, PRE_2024_EPOCH_DAY, dtype=np.int64)
    cal = build_shifted_h1y_pre2024_calendar(syn_ep, MarketId.US_EQ)
    tr = np.ones((syn_ep.size, 2), dtype=bool)
    tr[3:, 0] = False  # Asset 0: last_tr == 2; for train t=0, ent_idx=1, ex_idx=253!
    dl_idx = np.array([254, -1], dtype=np.int64)  # 254 > ex_idx=253 for t=0!
    dl_avail = np.array(
        [session_open_ts_ns(MarketId.US_EQ, int(syn_ep[254])) + 1000, INT64_MIN_SENTINEL],
        dtype=np.int64,
    )
    surv_avail = np.array(
        [session_open_ts_ns(MarketId.US_EQ, int(d)) for d in syn_ep], dtype=np.int64
    )

    # Omitting survivor_avail_ts_ns MUST fail closed!
    with pytest.raises(ValueError, match="requires explicit survivor_avail_ts_ns"):
        evaluate_per_asset_h1y_maturity(
            cal, syn_ep, tr, dlret_exit_idx=dl_idx, dlret_avail_ts_ns=dl_avail
        )

    # With explicit survivor_avail_ts_ns: t=0 (ex_idx=253 < dl_idx=254) MUST NOT resolve early,
    # while t=1 (ent_idx=2, ex_idx=254 == dl_idx=254) IS within [ent_idx, ex_idx]!
    res = evaluate_per_asset_h1y_maturity(
        cal,
        syn_ep,
        tr,
        dlret_exit_idx=dl_idx,
        dlret_avail_ts_ns=dl_avail,
        survivor_avail_ts_ns=surv_avail,
    )
    tr_s = res["train"]
    # Asset 0 has only 2 traded entries in train: t=0 (ent=1, ex=253 < 254 -> unresolved!)
    # and t=1 (ent=2, ex=254 == 254 -> resolved!).
    assert tr_s.n_delisted_unresolved == 1
    assert tr_s.n_dlret_resolved_matured == 1

    # 2. infer_horizon_maturity_mask_v15 MUST return False for INT64_MIN paired with OK!
    cutoff = SEAL_CUTOFF_TS_NS - 10**9
    valid_pre1970 = session_open_ts_ns(MarketId.US_EQ, -1000)  # ~1967, negative & >= EARLIEST!
    mat = np.array([INT64_MIN_SENTINEL, EARLIEST_VALID_TS_NS - 1, valid_pre1970], dtype=np.int64)
    abs_r = np.zeros(3, dtype=np.int64)  # ALL marked OK!
    ruin = np.zeros(3, dtype=bool)
    m_val, m_log = infer_horizon_maturity_mask_v15(mat, abs_r, ruin, cutoff)
    assert m_val.tolist() == [False, False, True]
    assert m_log.tolist() == [False, False, True]


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    ts_list=st.lists(
        st.one_of(
            st.just(INT64_MIN_SENTINEL),
            st.just(EARLIEST_VALID_TS_NS - 1),
            st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS + 10**12),
        ),
        min_size=1,
        max_size=16,
    ),
    reasons=st.lists(st.sampled_from([0, 1, 2, 3, 4]), min_size=1, max_size=16),
)
def test_prop_p120_maturity_mask_never_admits_int64_min_or_pre_era(
    ts_list: list[int], reasons: list[int]
) -> None:
    """Bug-to-Property (P1-20): INT64_MIN, <EARLIEST, >=cutoff, or !=OK NEVER yields M_valid."""
    n = min(len(ts_list), len(reasons))
    mat = np.array(ts_list[:n], dtype=np.int64)
    abs_r = np.array(reasons[:n], dtype=np.int64)
    ruin = np.zeros(n, dtype=bool)
    cutoff = SEAL_CUTOFF_TS_NS - 86_400 * 10**9
    m_val, m_log = infer_horizon_maturity_mask_v15(mat, abs_r, ruin, cutoff)
    for i in range(n):
        expected = (
            abs_r[i] == int(LabelAbsentReason.OK)
            and mat[i] != INT64_MIN_SENTINEL
            and mat[i] >= EARLIEST_VALID_TS_NS
            and mat[i] < cutoff
        )
        assert bool(m_val[i]) == bool(expected)
        assert bool(m_log[i]) == bool(expected)


def test_pass3a_2a_p13_post_chunk_swap_failure_rolls_back_byte_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2A-P1-3: Fault AFTER chunk 0 & chunk 1 replacement restores chunks byte-exact & retryable."""
    import torch

    import scripts.merge_crypto_into_v14 as m_mod
    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts.merge_crypto_into_v14 import merge_crypto_into_market_v14

    def _snapshot_tree_sha256(base: Path) -> dict[str, str]:
        snap: dict[str, str] = {}
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".v15_merge.lock"):
                snap[str(p.relative_to(base))] = hashlib.sha256(p.read_bytes()).hexdigest()
        return snap

    root = tmp_path / "atomic_2chunk"
    rng = np.random.default_rng(4242)
    days = np.arange(19600, 19612, dtype=np.int64)
    n_t = days.size
    eq_tks = ["AAPL", "MSFT"]
    n_eq = len(eq_tks)

    gdir = root / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", days)
    (gdir / "tickers.json").write_text(json.dumps(eq_tks), encoding="utf-8")

    # Small chunk_rows=8 -> creates multiple physical chunks (chunk 0, chunk 1, chunk 2)!
    sdir = root / "store" / "US" / "modern"
    w = SessionStoreWriter(
        sdir,
        chunk_rows=8,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 4}}},
    )
    for d in days.tolist():
        w.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                "prices": torch.ones((n_eq, 5), dtype=torch.float32) * 50.0,
                "fundamentals": torch.zeros((n_eq, 4), dtype=torch.float32),
                "macro": torch.ones((n_eq, 4), dtype=torch.float32),
                "news": torch.zeros((n_eq, 4), dtype=torch.float32),
                "charts": torch.zeros((n_eq, 4), dtype=torch.float32),
                "physics_v4": torch.ones((n_eq, 84), dtype=torch.float32) * 0.1,
                "exposures": torch.zeros((n_eq, 4), dtype=torch.float32),
                "rmt_loadings": torch.zeros((n_eq, 4), dtype=torch.float32),
                "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
                "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
                "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
                "price_raw": torch.full((n_eq,), 50.0, dtype=torch.float32),
                "vol_raw": torch.full((n_eq,), 1e5, dtype=torch.float32),
                "dollar_vol_raw": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
                "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
            }
        )
    man_pre = w.close()
    assert len(man_pre["chunks"]) >= 2

    bdir = root / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_eq, n_eq, dtype=np.int64))
    np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_eq, dtype=np.int32), n_t))
    np.save(bdir / "features.npy", rng.normal(0.0, 1.0, size=(n_t * n_eq, 34)).astype(np.float32))
    np.save(bdir / "mask.npy", np.ones((n_t * n_eq, 34), dtype=np.uint8))
    finalize_csr_feature_block(
        bdir,
        feature_names=[f"f{i}" for i in range(34)],
        session_epochs=days,
        feat_shape=(34,),
        mask_shape=(34,),
        n_assets=n_eq,
        bitpack_mask=False,
        tickers=eq_tks,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )

    px = (100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n_t, 1)), axis=0))).astype(
        np.float32
    )
    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("BTCUSDT",),
        open_p=px * np.float32(0.995),
        high_p=px * np.float32(1.01),
        low_p=px * np.float32(0.99),
        close_p=px,
        base_vol=np.full((n_t, 1), 1e4, dtype=np.float32),
        quote_vol=np.full((n_t, 1), 1e6, dtype=np.float32),
        taker_buy_qv=np.full((n_t, 1), 5e5, dtype=np.float32),
        rv_1h=np.full((n_t, 1), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, 1), 0.0003, dtype=np.float32),
        n_1h_bars=np.full((n_t, 1), 24, dtype=np.int16),
        source_code=np.ones((n_t, 1), dtype=np.int8),
        perp_close=px,
        perp_funding_24h=np.full((n_t, 1), 0.0001, dtype=np.float32),
        prem_index_close=np.full((n_t, 1), 0.0001, dtype=np.float32),
        oi_value=np.full((n_t, 1), 2e7, dtype=np.float32),
        toptrader_ls_pos=np.ones((n_t, 1), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((n_t, 1), dtype=np.float32),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )

    pre_snap = _snapshot_tree_sha256(root)

    # Case A: Mismatched quantmind_v2 n_assets (exact Astra :944 trigger!) fails BEFORE any write!
    qm_dir = root / "blocks" / "US" / "quantmind_v2"
    qm_dir.mkdir(parents=True)
    (qm_dir / "manifest.json").write_text(json.dumps({"n_assets": n_eq + 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="n_assets="):
        merge_crypto_into_market_v14(
            market="US", data_root=root, panel=panel, csr_mode="overlay", allow_dead_on_derivs=True
        )
    (qm_dir / "manifest.json").unlink()
    qm_dir.rmdir()
    assert _snapshot_tree_sha256(root) == pre_snap

    # Case B: Inject fault AFTER ALL store chunks are swapped in merge_crypto_into_modern_store!
    real_pin = m_mod._pin_block_equity_tickers_subset

    def _boom_after_chunks(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("injected post-chunk-swap block pin failure")

    monkeypatch.setattr(m_mod, "_pin_block_equity_tickers_subset", _boom_after_chunks)
    with pytest.raises(RuntimeError, match="injected post-chunk-swap block pin failure"):
        merge_crypto_into_market_v14(
            market="US", data_root=root, panel=panel, csr_mode="overlay", allow_dead_on_derivs=True
        )

    # 1. Existing store MUST pass SessionStore.verify_files() & match PRE-MERGE bytes 100%!
    SessionStore(sdir).verify_files()
    assert _snapshot_tree_sha256(root) == pre_snap
    assert not list(sdir.glob(".old_chunk_*"))

    # 2. Retry after unpatching MUST succeed 100% cleanly!
    monkeypatch.setattr(m_mod, "_pin_block_equity_tickers_subset", real_pin)
    rep = merge_crypto_into_market_v14(
        market="US", data_root=root, panel=panel, csr_mode="overlay", allow_dead_on_derivs=True
    )
    assert rep["modern"]["n_chunks_merged"] >= 2
    SessionStore(sdir).verify_files()


# ===========================================================================
# 12. Pass 4A-1 Astra Counterexample Regressions & #1694 Property Closures
# ===========================================================================


def test_pass4a_p07_high_snr_context_strict_pit_zeroed(tmp_path: Path) -> None:
    """P0-7: Mounted century stores use `high_snr_context[:, 0]`; strict_pit zeroes it cleanly."""
    import torch

    from mars_titan.data.dataset_v13 import (
        iter_continuous_century_sessions,
        load_v13_splits,
        zero_ineligible_shiller_cape_session,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. Disk century store with ONLY `high_snr_context` (no `context`, matching all 55 chunks!)
    root = tmp_path / "pit_high_snr"
    cw = SessionStoreWriter(
        root / "store" / "US" / "century", chunk_rows=1000, meta={"market": "US"}
    )
    for d in range(-5000, -4995):
        cw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(10000, 10004, dtype=torch.int64),
                "macro": torch.tensor([[3.5, 0.7, -0.3]] * 4, dtype=torch.float32),
                "high_snr_context": torch.tensor([[3.5, 0.7, -0.3, 0.2]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    cw.close()
    mw = SessionStoreWriter(
        root / "store" / "US" / "modern",
        chunk_rows=1000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 4}}},
    )
    for d in range(11000, 11600):
        mw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(4, dtype=torch.int64),
                "macro": torch.tensor([[1.4, 0.2, 0.3]] * 4, dtype=torch.float32),
                "high_snr_context": torch.tensor([[1.4, 0.2, 0.3, 0.4]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    mw.close()

    sp_leg = load_v13_splits("US", "v13_continuo_1926", root, strict_pit=False)
    sp_pit = load_v13_splits("US", "v13_continuo_1926", root, strict_pit=True)
    # Legacy retains 3.5; strict_pit zeroes BOTH macro[:,0] AND high_snr_context[:,0]!
    assert float(sp_leg["train"][0]["high_snr_context"][0, 0]) == pytest.approx(3.5)
    assert bool((sp_pit["train"][0]["macro"][:, 0] == 0.0).all())
    assert bool((sp_pit["train"][0]["high_snr_context"][:, 0] == 0.0).all())
    assert float(sp_pit["train"][0]["high_snr_context"][0, 1]) == pytest.approx(0.7)
    # Modern session untouched
    assert float(sp_pit["train"][5]["high_snr_context"][0, 0]) == pytest.approx(1.4)

    # 2. iter_continuous_century_sessions with high_snr_context key
    x_raw = np.ones((20, 10), dtype=np.float32)
    x_raw[:, 7] = 4.25
    x_raw[:, 8] = 1.25
    first_mod = {
        "day_int": torch.tensor(10957, dtype=torch.int64),
        "modality_mask": torch.ones((1, 5), dtype=torch.bool),
        "high_snr_context": torch.zeros((1, 8), dtype=torch.float32),
    }
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 2,
        "macro_dim": 3,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 7,
        "context_dim": 8,
        "exposures_dim": 7,
        "rmt_dim": 2,
    }
    s_pit = next(
        iter_continuous_century_sessions(
            {
                "market": "US",
                "sessions": [
                    {
                        "date": "1950-06-15",
                        "x": x_raw,
                        "y": np.full(20, 0.01, dtype=np.float32),
                        "assets": [f"H{i}" for i in range(20)],
                    }
                ],
            },
            market="US",
            dims=dims,
            modern_tickers=["AAPL"],
            first_modern_session=first_mod,
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            strict_pit=True,
        )
    )
    assert bool((s_pit["high_snr_context"][:, 0] == 0.0).all())
    assert float(s_pit["high_snr_context"][0, 1]) == pytest.approx(1.25)
    # Direct helper leaves input unmutated & zeroes all 3 keys
    clean = zero_ineligible_shiller_cape_session(sp_leg["train"][0])
    assert bool((clean["high_snr_context"][:, 0] == 0.0).all())


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    cape=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    other=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_prop_p07_strict_pit_zeroes_macro_context_and_high_snr_context(
    cape: float, other: float
) -> None:
    """Bug-to-Property (P0-7): Zeroes col 0 across macro, context, & high_snr_context bit-exact."""
    import torch

    from mars_titan.data.dataset_v13 import zero_ineligible_shiller_cape_session

    sess = {
        "macro": torch.tensor([[cape, other], [cape, other]], dtype=torch.float32),
        "context": torch.tensor([[cape, other, 1.0], [cape, other, 1.0]], dtype=torch.float32),
        "high_snr_context": torch.tensor([[cape, other, 2.0]] * 2, dtype=torch.float32),
    }
    clean = zero_ineligible_shiller_cape_session(sess)
    for key in ("macro", "context", "high_snr_context"):
        assert bool((clean[key][:, 0] == 0.0).all())
        assert torch.equal(clean[key][:, 1:], sess[key][:, 1:])


def test_pass4a_p01_fail_closed_empty_meta_and_disk_v11_spot_discovery(tmp_path: Path) -> None:
    """P0-1: Empty metadata fails closed; disk loader includes V11 spot BEFORE fixing perp_only."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mars_titan.data.crypto_unified_v14 import load_unified_crypto_panel

    # 1. Panel missing BOTH um_perp_only_symbols & n_um_perp_only_symbols FAILS CLOSED!
    days = np.array([19683, 19684], dtype=np.int64)
    p_empty = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("XUSDT",),
        open_p=np.ones((2, 1), dtype=np.float32),
        high_p=np.ones((2, 1), dtype=np.float32),
        low_p=np.ones((2, 1), dtype=np.float32),
        close_p=np.ones((2, 1), dtype=np.float32),
        base_vol=np.ones((2, 1), dtype=np.float32),
        quote_vol=np.ones((2, 1), dtype=np.float32),
        taker_buy_qv=np.ones((2, 1), dtype=np.float32),
        rv_1h=np.ones((2, 1), dtype=np.float32),
        bpv_1h=np.ones((2, 1), dtype=np.float32),
        n_1h_bars=np.ones((2, 1), dtype=np.int16),
        source_code=np.full((2, 1), -1, dtype=np.int8),
        perp_close=np.ones((2, 1), dtype=np.float32),
        perp_funding_24h=np.zeros((2, 1), dtype=np.float32),
        prem_index_close=np.zeros((2, 1), dtype=np.float32),
        oi_value=np.ones((2, 1), dtype=np.float32),
        toptrader_ls_pos=np.ones((2, 1), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((2, 1), dtype=np.float32),
        hourly_bars={},
        metadata={},
    )
    with pytest.raises(ValueError, match="lacks both 'um_perp_only_symbols'"):
        detect_panel_perp_only_symbols(p_empty)

    # 2. Disk producer: symbol with V11 daily spot + UM perp 1h (no Binance spot 1h) MUST be SPOT!
    bv_dir = tmp_path / "bv" / "derived"
    bv_dir.mkdir(parents=True)
    t0_ms = (
        int(
            (
                dt.datetime(2023, 11, 22, 0, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 1000
    )
    hr_ms = 3_600_000
    # spot_1h only has BTCUSDT
    pq.write_table(
        pa.table(
            {
                "symbol": ["BTCUSDT"],
                "bar_start_ts_ms": [t0_ms],
                "bar_end_ts_ms": [t0_ms + hr_ms],
                "open": [37000.0],
                "high": [37100.0],
                "low": [36900.0],
                "close": [37050.0],
                "volume": [10.0],
                "quote_volume": [370500.0],
                "taker_buy_quote_volume": [185000.0],
            }
        ),
        bv_dir / "spot_klines_1h_pre2024.parquet",
    )
    # um_perp_1h has LEGACYUSDT (also in V11 daily spot!) AND TRUEPERPUSDT (perp-only!)
    pq.write_table(
        pa.table(
            {
                "symbol": ["LEGACYUSDT", "TRUEPERPUSDT"],
                "bar_start_ts_ms": [t0_ms, t0_ms],
                "bar_end_ts_ms": [t0_ms + hr_ms, t0_ms + hr_ms],
                "open": [10.0, 2.0],
                "high": [10.5, 2.1],
                "low": [9.5, 1.9],
                "close": [10.2, 2.05],
                "volume": [1000.0, 5000.0],
                "quote_volume": [10200.0, 10250.0],
                "taker_buy_quote_volume": [5100.0, 5125.0],
            }
        ),
        bv_dir / "um_klines_1h_pre2024.parquet",
    )
    v11_p = tmp_path / "v11_daily.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": ["LEGACYUSDT"],
                "bar_start_ts_ms": [t0_ms],
                "bar_end_ts_ms": [t0_ms + 86_400_000],
                "open": [10.0],
                "high": [10.5],
                "low": [9.5],
                "close": [10.2],
                "volume": [1000.0],
                "quote_volume": [10200.0],
                "taker_buy_quote_volume": [5100.0],
            }
        ),
        v11_p,
    )
    panel_disk = load_unified_crypto_panel(
        market="US",
        session_epochs=days,
        binance_vision_dir=tmp_path / "bv",
        v11_crypto_daily_path=v11_p,
        threads=1,
    )
    assert panel_disk.metadata["um_perp_only_symbols"] == ["TRUEPERPUSDT"]
    assert "LEGACYUSDT" not in panel_disk.metadata["um_perp_only_symbols"]


def test_pass4a_p02_in_range_alias_guard_featureblock_autoremap_and_gap_neg1(
    tmp_path: Path,
) -> None:
    """P0-2: Reject uncertified in-range offset=4 alias; FeatureBlock auto-remaps; gap -> -1."""
    import torch

    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.dataset_v13 import BlockAugmenter, FeatureBlock
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. Standalone merge_crypto_into_v14.resolve_store_asset_id_to_grid_slot maps gap -> -1!
    res_slots = resolve_store_asset_id_to_grid_slot(
        [0, 2, 3, 26844, 26845, 26846, 26847],
        {"n_equity_tickers": 3, "n_crypto_tickers": 2, "crypto_id_offset": 26845},
    )
    assert res_slots.tolist() == [0, 2, -1, -1, 3, 4, -1]

    # 2. In-range alias counterexample (3 eq, 2 coins, offset=4, missing remap metadata!):
    #    Raw crypto ID 4 < n_grid=5 MUST fail closed rather than silently reading coin 1!
    root_alias = tmp_path / "alias_offset4"
    days = np.arange(19600, 19604, dtype=np.int64)
    all_tks = ["AAPL", "MSFT", "GOOG", "BTCUSDT", "ETHUSDT"]
    gdir = root_alias / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", days)
    (gdir / "tickers.json").write_text(json.dumps(all_tks), encoding="utf-8")
    bdir = root_alias / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    n_t, n_a = days.size, len(all_tks)
    feats = np.arange(n_t * n_a * 2, dtype=np.float32).reshape(n_t * n_a, 2) + 1.0
    np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_a, n_a, dtype=np.int64))
    np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_a, dtype=np.int32), n_t))
    np.save(bdir / "features.npy", feats)
    np.save(bdir / "mask.npy", np.ones((n_t * n_a, 2), dtype=np.uint8))
    finalize_csr_feature_block(
        bdir,
        feature_names=["f0", "f1"],
        session_epochs=days,
        feat_shape=(2,),
        mask_shape=(2,),
        n_assets=n_a,
        bitpack_mask=False,
        tickers=all_tks,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )
    # NO store manifest -> uncertified dense alignment -> raw ID 4 with is_crypto=True FAILS CLOSED!
    aug_uncert = BlockAugmenter("US", root_alias, ["quant34_v2"], mode="physics", scale="none")
    with pytest.raises(ValueError, match="without certified dense slot alignment"):
        aug_uncert(
            {
                "day_int": int(days[0]),
                "asset_ids": torch.tensor([0, 4], dtype=torch.int64),
                "is_crypto": torch.tensor([False, True], dtype=torch.bool),
                "physics_v4": torch.zeros((2, 2), dtype=torch.float32),
            }
        )

    # 3. FeatureBlock auto-detects shifted remap (26845 -> slot 3) from sibling store manifest!
    w = SessionStoreWriter(
        root_alias / "store" / "US" / "modern",
        chunk_rows=100,
        meta={
            "market": "US",
            "splits_meta": {
                "n_equity_tickers": 3,
                "n_crypto_tickers": 2,
                "crypto_id_offset": 26845,
            },
        },
    )
    w.append({"day_int": int(days[0]), "asset_ids": torch.tensor([0, 26845], dtype=torch.int64)})
    w.close()
    # Caller constructs FeatureBlock WITHOUT passing asset_id_remap (matching validate_dataset_v14!)
    fb_auto = FeatureBlock(bdir, grid_epochs=days, n_assets=n_a, grid_tickers=all_tks)
    f_auto, m_auto = fb_auto.rows(int(days[0]), np.array([26845], dtype=np.int64))
    np.testing.assert_allclose(f_auto[0], feats[3])  # Exact slot 3 (BTCUSDT)!
    np.testing.assert_allclose(m_auto[0], [1.0, 1.0])


def test_pass4a_p011_numpy_bool_rejected_and_p120_uint64_rejected() -> None:
    """P0-11: np.bool_(True) rejected for active minutes; P1-20: uint64(2^64-1) rejected."""
    ent_ns = (
        int(
            (
                dt.datetime(2023, 7, 24, 13, 30, tzinfo=dt.UTC)
                - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 10**9
    )
    ext_ns = ent_ns + 60 * 10**9
    # P0-11: np.bool_(True) MUST be rejected by BOTH direct constructor AND builder!
    with pytest.raises(ValueError, match="observed tape & quote attestation"):
        HorizonLabelSpec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon_id=HorizonId.H_1MIN,
            return_kind=ReturnKind.LOG_INCREMENT,
            execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
            decision_ts_ns=ent_ns,
            entry_ts_ns=ent_ns,
            exit_ts_ns=ext_ns,
            settle_ts_ns=ext_ns,
            label_avail_ts_ns=ext_ns,
            as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
            is_matured=True,
            value_fp64=0.001,
            observed_active_minutes=np.bool_(True),  # type: ignore[arg-type]
            has_executable_quote=True,
        )
    with pytest.raises(ValueError, match="observed tape/quote gate"):
        build_intraday_horizon_label_spec(
            asset_uid=GOLDEN_UID_A,
            market_id=MarketId.US_EQ,
            horizon="H_1M",
            vocabulary="12_slot",
            decision_ts_ns=ent_ns,
            as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
            value_fp64=0.001,
            observed_active_minutes=np.bool_(True),  # type: ignore[arg-type]
            has_executable_quote=True,
        )

    # P1-20: ALL unsigned dtypes (incl. uint64(2^64-1) & representable uint64(10)) rejected!
    with pytest.raises(TypeError, match="strict signed integer dtype"):
        infer_horizon_maturity_mask_v15(
            np.array([(1 << 64) - 1], dtype=np.uint64),
            np.array([0], dtype=np.int64),
            np.array([False], dtype=bool),
            SEAL_CUTOFF_TS_NS - 10**9,
        )
    with pytest.raises(TypeError, match="strict signed integer dtype"):
        infer_horizon_maturity_mask_v15(
            np.array([10], dtype=np.uint64),
            np.array([0], dtype=np.int64),
            np.array([False], dtype=bool),
            SEAL_CUTOFF_TS_NS - 10**9,
        )


def test_pass4a_4a_p01_and_4a_p02_crypto_btc_2coin_and_quarantined_btc_glitch() -> None:
    """4A-P0-1 & 4A-P0-2: 2-coin BTC gets raw +0.25; quarantined BTC +400% never leaks -0.5."""
    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets

    n_t = 80
    days = np.arange(19400, 19400 + n_t, dtype=np.int64)
    # Exact Astra repeating pattern [100, 100, 125, 125] on BOTH BTCUSDT and ALTUSDT
    pat = np.tile(np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float32), n_t // 4)
    close_p = np.column_stack([pat, pat]).astype(np.float32)
    qv = np.full((n_t, 2), 5_000_000.0, dtype=np.float32)

    def _mk_panel(cp: np.ndarray) -> UnifiedCryptoPanel:
        return UnifiedCryptoPanel(
            market="US",
            session_epochs=days,
            symbols=("BTCUSDT", "ALTUSDT"),
            open_p=cp * np.float32(0.999),
            high_p=cp * np.float32(1.01),
            low_p=cp * np.float32(0.99),
            close_p=cp,
            base_vol=qv / np.maximum(cp, 1.0),
            quote_vol=qv,
            taker_buy_qv=qv * np.float32(0.5),
            rv_1h=np.full((n_t, 2), 0.0004, dtype=np.float32),
            bpv_1h=np.full((n_t, 2), 0.0003, dtype=np.float32),
            n_1h_bars=np.full((n_t, 2), 24, dtype=np.int16),
            source_code=np.ones((n_t, 2), dtype=np.int8),
            perp_close=cp,
            perp_funding_24h=np.zeros((n_t, 2), dtype=np.float32),
            prem_index_close=np.zeros((n_t, 2), dtype=np.float32),
            oi_value=np.full((n_t, 2), 1e7, dtype=np.float32),
            toptrader_ls_pos=np.ones((n_t, 2), dtype=np.float32),
            taker_ls_vol_ratio=np.ones((n_t, 2), dtype=np.float32),
            hourly_bars={},
            metadata={"um_perp_only_symbols": []},
        )

    # 1. 4A-P0-1: At decision 65 -> exit 66 (100 -> 125 = +0.25) in 2-coin (<5) market,
    #    BTC MUST get exact raw +0.25 (NOT residual 0.0)!
    out1 = compute_crypto_causal_targets(_mk_panel(close_p))
    assert bool(out1["target_valid_mask"][65, 0]) is True
    assert float(out1["target_y"][65, 0]) == pytest.approx(0.25, abs=1e-6)

    # 2. 4A-P0-2: At exit 66, BTC jumps 100 -> 500 (+400% > 300% quarantine!), ALT stays 100 -> 100!
    #    BTC is quarantined (NaN/False), and flat ALT MUST NOT receive -0.50 (receives 0.0)!
    cp_glitch = close_p.copy()
    cp_glitch[66, 0] = np.float32(500.0)
    cp_glitch[66, 1] = np.float32(100.0)
    out2 = compute_crypto_causal_targets(_mk_panel(cp_glitch))
    assert not bool(out2["target_valid_mask"][65, 0]) and np.isnan(out2["target_y"][65, 0])
    assert float(out2["target_y"][65, 1]) == pytest.approx(0.0, abs=1e-6)


def test_pass4a_p14_exact_fraction_primal_box_w0_1_u_2m53() -> None:
    """P1-4: Exact Astra w0=1, u=2^-53 counterexample NEVER narrows implied primal box."""
    from fractions import Fraction

    from mars_titan.v15.contracts.fredholm_kkt import (
        _compile_problem,
        _derive_implied_primal_box,
        _derive_implied_primal_box_exact,
        _fraction_validate_farkas,
    )

    eps53 = 2.0**-53
    prob = FredholmProblem(
        mu_hat=np.array([[0.01]]),
        w0=np.array([1.0]),
        u_min=np.array([[eps53]]),
        u_max=np.array([[eps53]]),
        sigma=np.array([[[1e-4]]]),
        enforce_neutrality=False,
    )
    sys_c = _compile_problem(prob)
    lo_q, hi_q = _derive_implied_primal_box_exact(sys_c)
    # Exact rational upper bound on w MUST be 1 + 2^-53, NOT rounded down to 1!
    exact_w = Fraction(1) + Fraction(eps53)
    assert lo_q[0] == exact_w and hi_q[0] == exact_w
    # Outward-rounded FP64 wrapper also NEVER rounds hi downward below 1 + 2^-53!
    lo_f, hi_f = _derive_implied_primal_box(sys_c)
    assert Fraction(float(lo_f[0])) <= exact_w <= Fraction(float(hi_f[0]))

    # Astra's exact multiplier y_eq = [-1] on w - u = 1 with exact Fraction box MUST be False!
    m_eq, n_x = sys_c.A_eq.shape
    m_ub = sys_c.A_ub.shape[0]
    A_eq_q = [[Fraction(float(sys_c.A_eq[i, j])) for j in range(n_x)] for i in range(m_eq)]
    b_eq_q = [Fraction(float(sys_c.b_eq[i])) for i in range(m_eq)]
    A_ub_q = [[Fraction(float(sys_c.A_ub[i, j])) for j in range(n_x)] for i in range(m_ub)]
    b_ub_q = [Fraction(float(sys_c.b_ub[i])) for i in range(m_ub)]
    ok, _, _ = _fraction_validate_farkas(
        A_eq_q,
        b_eq_q,
        A_ub_q,
        b_ub_q,
        [Fraction(-1)],
        [Fraction(0)] * m_ub,
        n_x,
        lo_q,
        hi_q,
    )
    assert ok is False
    sol = solve_fredholm_joint_kkt(prob)
    assert sol.status != FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE


def test_pass4a_2a_p13_preexisting_overlay_rollback_and_post_commit_cleanup_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2A-P1-3: Pre-existing overlay bytes restored on rollback; post-commit cleanup safe."""
    import shutil as _shutil

    import torch

    import scripts.merge_crypto_into_v14 as m_mod
    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts.merge_crypto_into_v14 import merge_crypto_into_market_v14

    def _mk_fixture(base: Path) -> tuple[Path, UnifiedCryptoPanel]:
        rng = np.random.default_rng(999)
        days = np.arange(19600, 19610, dtype=np.int64)
        n_t, eq_tks = days.size, ["AAPL", "MSFT"]
        n_eq = len(eq_tks)
        gdir = base / "grid" / "US"
        gdir.mkdir(parents=True)
        np.save(gdir / "session_epochs.npy", days)
        (gdir / "tickers.json").write_text(json.dumps(eq_tks), encoding="utf-8")
        sdir = base / "store" / "US" / "modern"
        w = SessionStoreWriter(
            sdir, chunk_rows=8, meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 84}}}
        )
        for d in days.tolist():
            w.append(
                {
                    "day_int": d,
                    "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                    "prices": torch.ones((n_eq, 5), dtype=torch.float32) * 50.0,
                    "fundamentals": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "macro": torch.ones((n_eq, 4), dtype=torch.float32),
                    "news": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "charts": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "physics_v4": torch.ones((n_eq, 84), dtype=torch.float32) * 0.1,
                    "exposures": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "rmt_loadings": torch.zeros((n_eq, 4), dtype=torch.float32),
                    "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
                    "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
                    "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((n_eq,), 1e7, dtype=torch.float32),
                    "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                    "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                    "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
                    "price_raw": torch.full((n_eq,), 50.0, dtype=torch.float32),
                    "vol_raw": torch.full((n_eq,), 1e5, dtype=torch.float32),
                    "dollar_vol_raw": torch.full((n_eq,), 1e7, dtype=torch.float32),
                    "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
                    "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
                }
            )
        w.close()
        bdir = base / "blocks" / "US" / "quant34_v2"
        bdir.mkdir(parents=True)
        np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_eq, n_eq, dtype=np.int64))
        np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_eq, dtype=np.int32), n_t))
        np.save(
            bdir / "features.npy", rng.normal(0.0, 1.0, size=(n_t * n_eq, 34)).astype(np.float32)
        )
        np.save(bdir / "mask.npy", np.ones((n_t * n_eq, 34), dtype=np.uint8))
        finalize_csr_feature_block(
            bdir,
            feature_names=[f"f{i}" for i in range(34)],
            session_epochs=days,
            feat_shape=(34,),
            mask_shape=(34,),
            n_assets=n_eq,
            bitpack_mask=False,
            tickers=eq_tks,
            extra={"block": "quant34_v2", "market": "US"},
            allow_dead_columns=False,
        )
        px = (100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n_t, 1)), axis=0))).astype(
            np.float32
        )
        panel = UnifiedCryptoPanel(
            market="US",
            session_epochs=days,
            symbols=("BTCUSDT",),
            open_p=px * np.float32(0.995),
            high_p=px * np.float32(1.01),
            low_p=px * np.float32(0.99),
            close_p=px,
            base_vol=np.full((n_t, 1), 1e4, dtype=np.float32),
            quote_vol=np.full((n_t, 1), 1e6, dtype=np.float32),
            taker_buy_qv=np.full((n_t, 1), 5e5, dtype=np.float32),
            rv_1h=np.full((n_t, 1), 0.0004, dtype=np.float32),
            bpv_1h=np.full((n_t, 1), 0.0003, dtype=np.float32),
            n_1h_bars=np.full((n_t, 1), 24, dtype=np.int16),
            source_code=np.ones((n_t, 1), dtype=np.int8),
            perp_close=px,
            perp_funding_24h=np.full((n_t, 1), 0.0001, dtype=np.float32),
            prem_index_close=np.full((n_t, 1), 0.0001, dtype=np.float32),
            oi_value=np.full((n_t, 1), 2e7, dtype=np.float32),
            toptrader_ls_pos=np.ones((n_t, 1), dtype=np.float32),
            taker_ls_vol_ratio=np.ones((n_t, 1), dtype=np.float32),
            hourly_bars={"si": np.zeros(0, dtype=np.int64)},
            metadata={"um_perp_only_symbols": []},
        )
        return base, panel

    # 1. Pre-existing live REAL CSR overlay (features/mask/indptr/asset_ids/manifest.json)
    #    MUST stay untouched / be restored byte-for-byte AND pass CSR FeatureBlock readback!
    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock, load_grid
    from mars_titan.data.quant34_and_10tf_v14 import QUANT34_FEATURE_NAMES, dense_panel_to_csr

    r1, p1 = _mk_fixture(tmp_path / "pre_ov")
    ov_dir = r1 / "blocks" / "US" / "quant34_v2" / "crypto_overlay"
    ep_r1, tk_r1 = load_grid(r1, "US")
    n_t_r1 = int(ep_r1.size)
    orig_ov_f = np.zeros((n_t_r1, 1, 34), dtype=np.float32)
    orig_ov_m = np.zeros((n_t_r1, 1, 34), dtype=np.uint8)
    orig_ov_f[:, 0, :] = 7.25
    orig_ov_m[:, 0, :] = 1
    ov_ip, ov_ai, ov_fc, ov_mc = dense_panel_to_csr(orig_ov_f, orig_ov_m)
    write_csr_feature_block(
        ov_dir,
        indptr=ov_ip,
        asset_ids=ov_ai,
        features=ov_fc,
        mask=ov_mc,
        feature_names=QUANT34_FEATURE_NAMES,
        session_epochs=ep_r1,
        n_assets=1,
        bitpack_mask=True,
        tickers_subset=("BTCUSDT",),
        extra={"block": "quant34_v2", "overlay_role": "orig_preexisting_v14"},
        allow_dead_columns=True,
    )
    orig_ov_files = (
        "features.npy",
        "mask.npy",
        "indptr.npy",
        "asset_ids.npy",
        "manifest.json",
    )
    orig_ov_sha = {
        fname: hashlib.sha256((ov_dir / fname).read_bytes()).hexdigest() for fname in orig_ov_files
    }

    class _InjectedPreOvPinFault(RuntimeError):
        pass

    pin_hit = False
    real_pin = m_mod._pin_block_equity_tickers_subset

    def _boom_pin(*_a: object, **_kw: object) -> dict[str, object]:
        nonlocal pin_hit
        pin_hit = True
        raise _InjectedPreOvPinFault("pin boom")

    monkeypatch.setattr(m_mod, "_pin_block_equity_tickers_subset", _boom_pin)
    with pytest.raises(_InjectedPreOvPinFault):
        merge_crypto_into_market_v14(
            market="US", data_root=r1, panel=p1, csr_mode="overlay", allow_dead_on_derivs=True
        )
    assert pin_hit is True
    for fname, want_sha in orig_ov_sha.items():
        p_f = ov_dir / fname
        assert p_f.is_file() and hashlib.sha256(p_f.read_bytes()).hexdigest() == want_sha
    # P2 #1694: Verify restored pre-existing CSR overlay actually opens & reads back 7.25!
    restored_ov = FeatureBlock(
        ov_dir,
        grid_epochs=ep_r1,
        n_assets=len(tk_r1) + 1,
        grid_tickers=list(tk_r1) + ["BTCUSDT"],
    )
    restored_ov.verify_files()
    rf_ov, rm_ov = restored_ov.rows(int(ep_r1[0]), np.array([len(tk_r1)], dtype=np.int64))
    assert np.allclose(rf_ov, 7.25) and np.all(rm_ov > 0.5)
    SessionStore(r1 / "store" / "US" / "modern").verify_files()
    monkeypatch.setattr(m_mod, "_pin_block_equity_tickers_subset", real_pin)

    # 2. Post-commit obsolete old-chunk cleanup OSError (with prune_old_generations=True)
    #    MUST NOT roll back live merged store!
    r2, p2 = _mk_fixture(tmp_path / "post_commit_cleanup")
    real_rmtree = _shutil.rmtree

    def _fail_old_chunk_rmtree(path: Path | str, *args: object, **kwargs: object) -> None:
        pname = Path(path).name
        if pname.startswith("chunk_") and "__g" not in pname:
            raise OSError("simulated post-commit cleanup EBUSY")
        real_rmtree(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(m_mod.shutil, "rmtree", _fail_old_chunk_rmtree)
    rep2 = merge_crypto_into_market_v14(
        market="US",
        data_root=r2,
        panel=p2,
        csr_mode="overlay",
        allow_dead_on_derivs=True,
        prune_old_generations=True,
    )
    monkeypatch.setattr(m_mod.shutil, "rmtree", real_rmtree)
    assert len(rep2["post_commit_cleanup_warnings"]) >= 1
    # Published store MUST remain 100% intact & pass verify_files() (NEVER rolled back!)
    SessionStore(r2 / "store" / "US" / "modern").verify_files()
    assert json.loads((r2 / "grid" / "US" / "tickers.json").read_text()) == [
        "AAPL",
        "MSFT",
        "BTCUSDT",
    ]

    # 3. 2A-P1-3 default prune_old_generations=False: lazy-opening SessionStore reader that opened
    #    the old manifest BEFORE commit & warmed chunk 0 MUST still open chunk 1 AFTER commit!
    r3, p3 = _mk_fixture(tmp_path / "lazy_reader_post_commit")
    # Build a 2-chunk modern store so chunk 1 is NOT yet opened when merge commits!
    sdir3 = r3 / "store" / "US" / "modern"
    old_st3 = SessionStore(sdir3)
    s_all3 = [old_st3.get(i) for i in range(len(old_st3))]
    old_meta3 = dict(old_st3.meta)
    _shutil.rmtree(sdir3)
    w3 = SessionStoreWriter(sdir3, chunk_rows=6, meta=old_meta3)
    for s_row in s_all3:
        w3.append(s_row)
    w3.close()
    assert len(json.loads((sdir3 / "manifest.json").read_text())["chunks"]) >= 2
    lazy_reader = SessionStore(sdir3, max_open_chunks=1)
    # Warm ONLY session 0 (chunk 0); leave last session (chunk >= 1) unopened!
    s0_before = lazy_reader.get(0)["asset_ids"].clone()
    rep3 = merge_crypto_into_market_v14(
        market="US", data_root=r3, panel=p3, csr_mode="overlay", allow_dead_on_derivs=True
    )
    assert len(rep3["retained_old_chunk_dirs"]) >= 2
    # Lazy reader MUST still read its unopened later chunk cleanly (NO FileNotFoundError!)
    s_last_after = lazy_reader.get(len(lazy_reader) - 1)
    assert s_last_after["asset_ids"].shape[0] == 2
    assert torch.equal(lazy_reader.get(0)["asset_ids"], s0_before)


@settings(max_examples=8, deadline=None, derandomize=True, database=None)
@given(
    fault_point=st.sampled_from(
        ["mid_overlay_derivs", "pin_block", "tag_century", "replace_manifest"]
    )
)
def test_prop_2a_p13_multi_point_merge_rollback(
    fault_point: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Bug-to-Property (2A-P1-3): Unique-sentinel fault at ANY point restores store byte-exact."""
    import torch

    import scripts.merge_crypto_into_v14 as m_mod
    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts.merge_crypto_into_v14 import merge_crypto_into_market_v14

    class _SentinelMidOverlayFault(Exception):
        pass

    class _SentinelPinBlockFault(Exception):
        pass

    class _SentinelTagCenturyFault(Exception):
        pass

    class _SentinelReplaceManifestFault(Exception):
        pass

    base = tmp_path_factory.mktemp(f"rb_{fault_point}")
    rng = np.random.default_rng(123)
    days = np.arange(19600, 19608, dtype=np.int64)
    n_t, eq_tks = days.size, ["AAPL", "MSFT"]
    n_eq = len(eq_tks)
    gdir = base / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", days)
    (gdir / "tickers.json").write_text(json.dumps(eq_tks), encoding="utf-8")
    sdir = base / "store" / "US" / "modern"
    w = SessionStoreWriter(
        sdir, chunk_rows=8, meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 84}}}
    )
    for d in days.tolist():
        w.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                "prices": torch.ones((n_eq, 5), dtype=torch.float32) * 50.0,
                "fundamentals": torch.zeros((n_eq, 4), dtype=torch.float32),
                "macro": torch.ones((n_eq, 4), dtype=torch.float32),
                "news": torch.zeros((n_eq, 4), dtype=torch.float32),
                "charts": torch.zeros((n_eq, 4), dtype=torch.float32),
                "physics_v4": torch.ones((n_eq, 84), dtype=torch.float32) * 0.1,
                "exposures": torch.zeros((n_eq, 4), dtype=torch.float32),
                "rmt_loadings": torch.zeros((n_eq, 4), dtype=torch.float32),
                "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
                "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
                "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
                "price_raw": torch.full((n_eq,), 50.0, dtype=torch.float32),
                "vol_raw": torch.full((n_eq,), 1e5, dtype=torch.float32),
                "dollar_vol_raw": torch.full((n_eq,), 1e7, dtype=torch.float32),
                "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
                "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
            }
        )
    w.close()
    bdir = base / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_eq, n_eq, dtype=np.int64))
    np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_eq, dtype=np.int32), n_t))
    np.save(bdir / "features.npy", rng.normal(0.0, 1.0, size=(n_t * n_eq, 34)).astype(np.float32))
    np.save(bdir / "mask.npy", np.ones((n_t * n_eq, 34), dtype=np.uint8))
    finalize_csr_feature_block(
        bdir,
        feature_names=[f"f{i}" for i in range(34)],
        session_epochs=days,
        feat_shape=(34,),
        mask_shape=(34,),
        n_assets=n_eq,
        bitpack_mask=False,
        tickers=eq_tks,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )
    px = (100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n_t, 1)), axis=0))).astype(
        np.float32
    )
    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("BTCUSDT",),
        open_p=px * np.float32(0.995),
        high_p=px * np.float32(1.01),
        low_p=px * np.float32(0.99),
        close_p=px,
        base_vol=np.full((n_t, 1), 1e4, dtype=np.float32),
        quote_vol=np.full((n_t, 1), 1e6, dtype=np.float32),
        taker_buy_qv=np.full((n_t, 1), 5e5, dtype=np.float32),
        rv_1h=np.full((n_t, 1), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, 1), 0.0003, dtype=np.float32),
        n_1h_bars=np.full((n_t, 1), 24, dtype=np.int16),
        source_code=np.ones((n_t, 1), dtype=np.int8),
        perp_close=px,
        perp_funding_24h=np.full((n_t, 1), 0.0001, dtype=np.float32),
        prem_index_close=np.full((n_t, 1), 0.0001, dtype=np.float32),
        oi_value=np.full((n_t, 1), 2e7, dtype=np.float32),
        toptrader_ls_pos=np.ones((n_t, 1), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((n_t, 1), dtype=np.float32),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )
    # Open a concurrent reader BEFORE merge starts to verify MVCC snapshot isolation!
    concurrent_reader = SessionStore(sdir)
    reader_s0_before = concurrent_reader.get(0)["asset_ids"].clone()
    pre_snap = {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(base.rglob("*"))
        if p.is_file() and not p.name.endswith(".v15_merge.lock")
    }
    fault_hit = False
    mp = pytest.MonkeyPatch()
    try:
        if fault_point == "mid_overlay_derivs":
            import os as _os

            import mars_titan.data.crypto_unified_v14 as cu_mod

            def _boom_derivs(*_a: object, **_kw: object) -> dict[str, object]:
                nonlocal fault_hit
                fault_hit = True
                # Verify quant34_v2 overlay was staged in hidden dir AND live overlay untouched!
                assert (bdir / f".crypto_overlay.stage_{_os.getpid()}" / "features.npy").is_file()
                assert not (bdir / "crypto_overlay").exists()
                raise _SentinelMidOverlayFault("mid_overlay_derivs")

            mp.setattr(cu_mod, "write_crypto_asset_derivs_csr", _boom_derivs)
            expected_exc: type[BaseException] = _SentinelMidOverlayFault
        elif fault_point == "pin_block":

            def _boom_pin(*_a: object, **_kw: object) -> dict[str, object]:
                nonlocal fault_hit
                fault_hit = True
                # Concurrent reader holding old manifest MUST still read untouched old chunk 0!
                assert torch.equal(concurrent_reader.get(0)["asset_ids"], reader_s0_before)
                assert concurrent_reader.verify_files() > 0
                raise _SentinelPinBlockFault("fp_pin")

            mp.setattr(m_mod, "_pin_block_equity_tickers_subset", _boom_pin)
            expected_exc = _SentinelPinBlockFault
        elif fault_point == "tag_century":

            def _boom_cen(*_a: object, **_kw: object) -> dict[str, object]:
                nonlocal fault_hit
                fault_hit = True
                assert torch.equal(concurrent_reader.get(0)["asset_ids"], reader_s0_before)
                raise _SentinelTagCenturyFault("fp_century")

            mp.setattr(m_mod, "tag_century_store_is_crypto", _boom_cen)
            expected_exc = _SentinelTagCenturyFault
        else:
            real_rep = m_mod.os.replace

            def _boom_man(src: object, dst: object) -> None:
                nonlocal fault_hit
                if str(dst).endswith("modern/manifest.json"):
                    fault_hit = True
                    assert torch.equal(concurrent_reader.get(0)["asset_ids"], reader_s0_before)
                    raise _SentinelReplaceManifestFault("fp_manifest")
                real_rep(src, dst)  # type: ignore[arg-type]

            mp.setattr(m_mod.os, "replace", _boom_man)
            expected_exc = _SentinelReplaceManifestFault
        with pytest.raises(expected_exc):
            merge_crypto_into_market_v14(
                market="US",
                data_root=base,
                panel=panel,
                csr_mode="overlay",
                allow_dead_on_derivs=True,
            )
    finally:
        mp.undo()
    assert fault_hit is True
    SessionStore(sdir).verify_files()
    assert torch.equal(concurrent_reader.get(0)["asset_ids"], reader_s0_before)
    post_snap = {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(base.rglob("*"))
        if p.is_file() and not p.name.endswith(".v15_merge.lock")
    }
    assert post_snap == pre_snap


# ===========================================================================
# 13. Pass 5A-1 Astra Counterexample Regressions & #1694 Property Closures
# ===========================================================================


def test_pass5a_p02_featureblock_fails_closed_on_uncertified_crypto_store(tmp_path: Path) -> None:
    """P0-2: FeatureBlock.rows() fails closed when sibling modern store has uncertified crypto."""
    import torch

    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    root = tmp_path / "uncert_fb"
    days = np.arange(19600, 19604, dtype=np.int64)
    all_tks = ["AAPL", "MSFT", "GOOG", "BTCUSDT", "ETHUSDT"]
    gdir = root / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", days)
    (gdir / "tickers.json").write_text(json.dumps(all_tks), encoding="utf-8")
    bdir = root / "blocks" / "US" / "quant34_v2"
    bdir.mkdir(parents=True)
    n_t, n_a = days.size, len(all_tks)
    feats = np.arange(n_t * n_a * 2, dtype=np.float32).reshape(n_t * n_a, 2) + 1.0
    np.save(bdir / "indptr.npy", np.arange(0, (n_t + 1) * n_a, n_a, dtype=np.int64))
    np.save(bdir / "asset_ids.npy", np.tile(np.arange(n_a, dtype=np.int32), n_t))
    np.save(bdir / "features.npy", feats)
    np.save(bdir / "mask.npy", np.ones((n_t * n_a, 2), dtype=np.uint8))
    finalize_csr_feature_block(
        bdir,
        feature_names=["f0", "f1"],
        session_epochs=days,
        feat_shape=(2,),
        mask_shape=(2,),
        n_assets=n_a,
        bitpack_mask=False,
        tickers=all_tks,
        extra={"block": "quant34_v2", "market": "US"},
        allow_dead_columns=False,
    )
    # Mounted-style modern store with crypto_unified_rows > 0, NO crypto_id_offset/dense flag!
    w = SessionStoreWriter(
        root / "store" / "US" / "modern",
        chunk_rows=100,
        meta={
            "market": "US",
            "crypto_unified_merged": True,
            "crypto_unified_rows": 280_000,
            "splits_meta": {"n_equity_tickers": 3, "n_crypto_tickers": 2},
        },
    )
    w.append(
        {
            "day_int": int(days[0]),
            "asset_ids": torch.tensor([0, 4], dtype=torch.int64),
            "is_crypto": torch.tensor([False, True], dtype=torch.bool),
        }
    )
    w.close()
    fb = FeatureBlock(bdir, grid_epochs=days, n_assets=n_a, grid_tickers=all_tks)
    # Raw ID 4 (ambiguous 1st coin shifted vs 2nd coin dense) MUST fail closed!
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
        fb.rows(int(days[0]), np.array([4], dtype=np.int64))
    # Explicit remap=(3, 2, 4) succeeds and resolves raw ID 4 -> slot 3 (BTCUSDT)!
    fb_explicit = FeatureBlock(
        bdir, grid_epochs=days, n_assets=n_a, grid_tickers=all_tks, asset_id_remap=(3, 2, 4)
    )
    f_ok, _ = fb_explicit.rows(int(days[0]), np.array([4], dtype=np.int64))
    np.testing.assert_allclose(f_ok[0], feats[3])


def test_pass5a_5a_p01_strict_pit_zeroer_runs_before_caller_transforms(tmp_path: Path) -> None:
    """5A-P0-1: Strict-PIT Shiller zeroer runs BEFORE caller transforms (col_1 -= col_0)."""
    import torch

    from mars_titan.data.dataset_v13 import load_v13_splits
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    root = tmp_path / "pit_order"
    cw = SessionStoreWriter(
        root / "store" / "US" / "century", chunk_rows=1000, meta={"market": "US"}
    )
    for d in range(-5000, -4995):
        cw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(10000, 10004, dtype=torch.int64),
                "macro": torch.tensor([[3.5, 0.7, -0.3]] * 4, dtype=torch.float32),
                "high_snr_context": torch.tensor([[3.5, 0.7, -0.3, 0.2]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    cw.close()
    mw = SessionStoreWriter(
        root / "store" / "US" / "modern",
        chunk_rows=1000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 4}}},
    )
    for d in range(11000, 11600):
        mw.append(
            {
                "day_int": d,
                "asset_ids": torch.arange(4, dtype=torch.int64),
                "macro": torch.tensor([[1.4, 0.2, 0.3]] * 4, dtype=torch.float32),
                "high_snr_context": torch.tensor([[1.4, 0.2, 0.3, 0.4]] * 4, dtype=torch.float32),
                "physics_v4": torch.ones((4, 4), dtype=torch.float32),
            }
        )
    mw.close()

    def _caller_sub_col0(sess: dict[str, object]) -> dict[str, object]:
        out = dict(sess)
        hsc = out["high_snr_context"]
        assert isinstance(hsc, torch.Tensor)
        c = hsc.clone()
        c[:, 1] = c[:, 1] - c[:, 0]
        out["high_snr_context"] = c
        return out

    sp = load_v13_splits(
        "US", "v13_continuo_1926", root, transforms=[_caller_sub_col0], strict_pit=True
    )
    # Zeroer ran FIRST: col_0 == 0.0, so col_1 stays 0.7 (NEVER 0.7 - 3.5 = -2.8!)
    s0 = sp["train"][0]
    assert float(s0["high_snr_context"][0, 0]) == pytest.approx(0.0)
    assert float(s0["high_snr_context"][0, 1]) == pytest.approx(0.7)
    # Modern session still gets normal caller transform (0.2 - 1.4 = -1.2)
    s_mod = sp["train"][5]
    assert float(s_mod["high_snr_context"][0, 1]) == pytest.approx(0.2 - 1.4, abs=1e-5)


def test_pass5a_5a_p02_shared_canonical_perp_discovery_audit_matches_merger(
    tmp_path: Path,
) -> None:
    """5A-P0-2: audit & merger share hourly+V11 discovery -> identical TRUEPERPUSDT UID."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.v15.contracts.asset_uid import discover_binance_um_perp_only_symbols

    # Only hourly Binance files + V11 daily parquet (NO daily Binance files!)
    bv_dir = tmp_path / "binance_vision_survivorship_free"
    derived = bv_dir / "derived"
    derived.mkdir(parents=True)
    t0_ms = (
        int(
            (
                dt.datetime(2023, 11, 22, 0, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 1000
    )
    pq.write_table(
        pa.table({"symbol": ["BTCUSDT"], "bar_start_ts_ms": [t0_ms]}),
        derived / "spot_klines_1h_pre2024.parquet",
    )
    pq.write_table(
        pa.table({"symbol": ["LEGACYUSDT", "TRUEPERPUSDT"], "bar_start_ts_ms": [t0_ms, t0_ms]}),
        derived / "um_klines_1h_pre2024.parquet",
    )
    v11_dir = tmp_path / "v11_meta"
    v11_dir.mkdir(parents=True)
    v11_p = v11_dir / "v11_crypto_daily_pre2024.parquet"
    pq.write_table(pa.table({"symbol": ["LEGACYUSDT"]}), v11_p)

    # Shared discovery MUST identify ONLY TRUEPERPUSDT (not LEGACYUSDT!) from hourly + V11!
    perp_set = discover_binance_um_perp_only_symbols(
        ["BTCUSDT", "LEGACYUSDT", "TRUEPERPUSDT"],
        binance_vision_dir=bv_dir,
        v11_crypto_daily_path=v11_p,
        fail_if_no_sources=True,
    )
    assert perp_set == frozenset({"TRUEPERPUSDT"})
    # Empty directory with fail_if_no_sources=True MUST fail closed!
    empty_bv = tmp_path / "empty_bv"
    empty_bv.mkdir()
    with pytest.raises(FileNotFoundError, match="Binance spot/UM kline parquets"):
        discover_binance_um_perp_only_symbols(
            ["TRUEPERPUSDT"], binance_vision_dir=empty_bv, fail_if_no_sources=True
        )

    # Full audit_v14_century_crypto_collisions on miniature root with hourly-only Binance dir
    # MUST mint exact CRYPTO_PERP UID 0x2bdb0035e7a527ef for TRUEPERPUSDT (matching merger!)
    ds = tmp_path / "ds_v14"
    gdir = ds / "grid" / "US"
    gdir.mkdir(parents=True)
    (gdir / "tickers.json").write_text(
        json.dumps(["AAPL", "BTCUSDT", "LEGACYUSDT", "TRUEPERPUSDT"]), encoding="utf-8"
    )
    cw = SessionStoreWriter(ds / "store" / "US" / "century", chunk_rows=100)
    cw.append(
        {
            "day_int": -15000,
            "asset_ids": torch.tensor([3], dtype=torch.int64),
        }
    )
    cw.close()
    mw = SessionStoreWriter(
        ds / "store" / "US" / "modern",
        chunk_rows=100,
        meta={
            "market": "US",
            "splits_meta": {
                "dense_grid_slots_aligned": True,
                "n_equity_tickers": 1,
                "n_crypto_tickers": 3,
                "crypto_id_offset": 1,
            },
        },
    )
    mw.append(
        {
            "day_int": 19683,
            "asset_ids": torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            "is_crypto": torch.tensor([False, True, True, True], dtype=torch.bool),
        }
    )
    mw.close()
    v11_man_p = v11_dir / "manifest.json"
    v11_man_p.write_text(json.dumps({"symbol_coverage": {"LEGACYUSDT": {}}}), encoding="utf-8")
    audit = audit_v14_century_crypto_collisions(
        ds,
        market="US",
        binance_vision_dir=bv_dir,
        v11_manifest_path=v11_man_p,
        v11_crypto_daily_path=v11_p,
    )
    assert audit.n_v15_uid_collisions == 0
    # Verify exact Astra Pass 5A-1 golden UID 0x2bdb0035e7a527ef for TRUEPERPUSDT (CRYPTO_PERP)!
    expected_perp_uid = build_crypto_asset_descriptor(
        "TRUEPERPUSDT", listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN, is_perp_only=True
    ).asset_uid
    assert expected_perp_uid == 0x2BDB0035E7A527EF
    assert audit.crypto_uid_map[3] == expected_perp_uid
    # Verify LEGACYUSDT (in V11 daily + UM) gets CRYPTO_SPOT UID, NOT CRYPTO_PERP!
    expected_legacy_spot_uid = build_crypto_asset_descriptor(
        "LEGACYUSDT", listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN, is_perp_only=False
    ).asset_uid
    assert audit.crypto_uid_map[2] == expected_legacy_spot_uid


def test_pass5a_5a_p03_timedelta64_rejected_and_p120_annual_unsigned_rejected() -> None:
    """5A-P0-3: np.timedelta64(1,'ns') rejected; P1-20: annual evaluator rejects uint64."""
    ent_ns = (
        int(
            (
                dt.datetime(2023, 7, 24, 13, 30, tzinfo=dt.UTC)
                - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ).total_seconds()
        )
        * 10**9
    )
    ext_ns = ent_ns + 60 * 10**9
    for bad_min in (np.timedelta64(1, "ns"), np.datetime64("1970-01-01T00:00:00")):
        with pytest.raises(ValueError, match="observed tape & quote attestation"):
            HorizonLabelSpec(
                asset_uid=GOLDEN_UID_A,
                market_id=MarketId.US_EQ,
                horizon_id=HorizonId.H_1MIN,
                return_kind=ReturnKind.LOG_INCREMENT,
                execution_clock=ExecutionClock.NEXT_BAR_ASK_BID,
                decision_ts_ns=ent_ns,
                entry_ts_ns=ent_ns,
                exit_ts_ns=ext_ns,
                settle_ts_ns=ext_ns,
                label_avail_ts_ns=ext_ns,
                as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
                is_matured=True,
                value_fp64=0.001,
                observed_active_minutes=bad_min,  # type: ignore[arg-type]
                has_executable_quote=True,
            )
        with pytest.raises(ValueError, match="observed tape/quote gate"):
            build_intraday_horizon_label_spec(
                asset_uid=GOLDEN_UID_A,
                market_id=MarketId.US_EQ,
                horizon="H_1M",
                vocabulary="12_slot",
                decision_ts_ns=ent_ns,
                as_of_cutoff_ts_ns=ext_ns + 60 * 10**9,
                value_fp64=0.001,
                observed_active_minutes=bad_min,  # type: ignore[arg-type]
                has_executable_quote=True,
            )

    # P1-20: Annual evaluator rejects uint64(2^64-1) on BOTH survivor_avail & dlret_avail!
    ep_50s = np.arange(-5500, -3800, dtype=np.int64)  # ~1954..1959
    cal_50s = build_shifted_h1y_pre2024_calendar(ep_50s, MarketId.US_EQ)
    tr_50s = np.ones((ep_50s.size, 1), dtype=bool)
    u64_wrap = np.full(ep_50s.size, (1 << 64) - 1, dtype=np.uint64)
    with pytest.raises(TypeError, match="strict signed integer dtype"):
        evaluate_per_asset_h1y_maturity(cal_50s, ep_50s, tr_50s, survivor_avail_ts_ns=u64_wrap)
    valid_surv = np.array(
        [session_open_ts_ns(MarketId.US_EQ, int(d)) for d in ep_50s], dtype=np.int64
    )
    with pytest.raises(TypeError, match="strict signed integer dtype"):
        evaluate_per_asset_h1y_maturity(
            cal_50s,
            ep_50s,
            tr_50s,
            dlret_exit_idx=np.array([10], dtype=np.int64),
            dlret_avail_ts_ns=np.array([(1 << 64) - 1], dtype=np.uint64),
            survivor_avail_ts_ns=valid_surv,
        )


def test_pass5a_5a_p04_and_5a_p05_glitch_next_entry_and_quarantined_ols_exclusion() -> None:
    """5A-P0-4: BTC 100->500->125 quarantines idx 66 too; 5A-P0-5: quarantined stitch != OLS."""
    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets

    n_t = 80
    days = np.arange(19400, 19400 + n_t, dtype=np.int64)
    pat = np.tile(np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float32), n_t // 4)
    qv = np.full((n_t, 2), 5_000_000.0, dtype=np.float32)

    def _mk_panel(cp: np.ndarray, sc: np.ndarray) -> UnifiedCryptoPanel:
        return UnifiedCryptoPanel(
            market="US",
            session_epochs=days,
            symbols=("BTCUSDT", "ALTUSDT"),
            open_p=cp * np.float32(0.999),
            high_p=cp * np.float32(1.01),
            low_p=cp * np.float32(0.99),
            close_p=cp,
            base_vol=qv / np.maximum(cp, 1.0),
            quote_vol=qv,
            taker_buy_qv=qv * np.float32(0.5),
            rv_1h=np.full((n_t, 2), 0.0004, dtype=np.float32),
            bpv_1h=np.full((n_t, 2), 0.0003, dtype=np.float32),
            n_1h_bars=np.full((n_t, 2), 24, dtype=np.int16),
            source_code=sc,
            perp_close=cp,
            perp_funding_24h=np.zeros((n_t, 2), dtype=np.float32),
            prem_index_close=np.zeros((n_t, 2), dtype=np.float32),
            oi_value=np.full((n_t, 2), 1e7, dtype=np.float32),
            toptrader_ls_pos=np.ones((n_t, 2), dtype=np.float32),
            taker_ls_vol_ratio=np.ones((n_t, 2), dtype=np.float32),
            hourly_bars={},
            metadata={"um_perp_only_symbols": []},
        )

    # 1. 5A-P0-4: BTC 100 (idx 65) -> 500 (idx 66, glitch!) -> 125 (idx 67); ALT 100->100->125!
    #    Decision 66 MUST quarantine BTC (NaN/False, NEVER -0.75) AND ALT MUST NOT get +0.75!
    cp_g = np.column_stack([pat, pat]).astype(np.float32)
    cp_g[66, 0] = np.float32(500.0)
    cp_g[66, 1] = np.float32(100.0)
    cp_g[67, 0] = np.float32(125.0)
    cp_g[67, 1] = np.float32(125.0)
    out_g = compute_crypto_causal_targets(_mk_panel(cp_g, np.ones((n_t, 2), dtype=np.int8)))
    assert not bool(out_g["target_valid_mask"][65, 0]) and np.isnan(out_g["target_y"][65, 0])
    assert not bool(out_g["target_valid_mask"][66, 0]) and np.isnan(out_g["target_y"][66, 0])
    assert abs(float(out_g["target_y"][66, 1])) < 1e-5  # Exact 0.0 (NEVER +0.75!)

    # 2. 5A-P0-5: ALT doubles from idx 62 onward + V11 (0) -> 1h (1) clock stitch at idx 62!
    #    Decision 63 has only 62 clean pairs (< 63 minimum -> NaN/False!);
    #    Decision 65 has 64 clean pairs with exact beta=1 -> target == 0.0 (NEVER -0.04556554)!
    cp_s = np.column_stack([pat, pat]).astype(np.float32)
    cp_s[62:, 1] *= np.float32(2.0)
    sc_s = np.ones((n_t, 2), dtype=np.int8)
    sc_s[:62, 1] = np.int8(0)  # V11 daily up to idx 61, hourly from idx 62 -> stitch at 61->62!
    out_s = compute_crypto_causal_targets(_mk_panel(cp_s, sc_s))
    assert not bool(out_s["target_valid_mask"][63, 1]) and np.isnan(out_s["target_y"][63, 1])
    assert bool(out_s["target_valid_mask"][65, 1]) is True
    assert float(out_s["target_y"][65, 1]) == pytest.approx(0.0, abs=1e-6)


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    glitch_idx=st.integers(min_value=66, max_value=74),
    glitch_mult=st.floats(min_value=4.5, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_prop_5a_p04_glitch_bar_never_contaminates_either_adjacent_decision(
    glitch_idx: int, glitch_mult: float
) -> None:
    """Bug-to-Property (5A-P0-4): Corrupt glitch bar t quarantines BOTH decision t-1 AND t."""
    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets

    n_t = 80
    days = np.arange(19400, 19400 + n_t, dtype=np.int64)
    pat = np.tile(np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float32), n_t // 4)
    cp = np.column_stack([pat, pat]).astype(np.float32)
    cp[glitch_idx, 0] = np.float32(cp[glitch_idx - 1, 0] * glitch_mult)
    qv = np.full((n_t, 2), 5_000_000.0, dtype=np.float32)
    panel = UnifiedCryptoPanel(
        market="US",
        session_epochs=days,
        symbols=("BTCUSDT", "ALTUSDT"),
        open_p=cp * np.float32(0.999),
        high_p=cp * np.float32(1.01),
        low_p=cp * np.float32(0.99),
        close_p=cp,
        base_vol=qv / np.maximum(cp, 1.0),
        quote_vol=qv,
        taker_buy_qv=qv * np.float32(0.5),
        rv_1h=np.full((n_t, 2), 0.0004, dtype=np.float32),
        bpv_1h=np.full((n_t, 2), 0.0003, dtype=np.float32),
        n_1h_bars=np.full((n_t, 2), 24, dtype=np.int16),
        source_code=np.ones((n_t, 2), dtype=np.int8),
        perp_close=cp,
        perp_funding_24h=np.zeros((n_t, 2), dtype=np.float32),
        prem_index_close=np.zeros((n_t, 2), dtype=np.float32),
        oi_value=np.full((n_t, 2), 1e7, dtype=np.float32),
        toptrader_ls_pos=np.ones((n_t, 2), dtype=np.float32),
        taker_ls_vol_ratio=np.ones((n_t, 2), dtype=np.float32),
        hourly_bars={},
        metadata={"um_perp_only_symbols": []},
    )
    out = compute_crypto_causal_targets(panel)
    assert not bool(out["target_valid_mask"][glitch_idx - 1, 0])
    assert not bool(out["target_valid_mask"][glitch_idx, 0])
    assert np.isnan(out["target_y"][glitch_idx - 1, 0])
    assert np.isnan(out["target_y"][glitch_idx, 0])


def test_pass5a_5a_p11_farkas_returned_fp64_certificate_always_reverifies() -> None:
    """5A-P1-1: Rational refinement scales to exact binary64 integers & ALWAYS re-verifies."""
    # Unbounded infeasible system whose rational ray is p=3/10, q=1/10 (p - 3q == 0):
    # w1 - u1 = 0 (eq), u1 >= 1 and 3*u1 <= 0 -> infeasible!
    # Raw (0.3, 0.1) has binary64 exact residual -2^-55 on unbounded coord,
    # whereas primitive integer scaling produces exact binary64 (3.0, 1.0) with residual 0!
    prob = FredholmProblem(
        mu_hat=np.array([[0.01, -0.01]]),
        w0=np.zeros(2),
        u_min=np.array([[1.0, -math.inf]]),
        u_max=np.array([[math.inf, math.inf]]),
        sigma=np.eye(2)[None, :, :] * 1e-4,
        B_factors=np.array([[[3.0], [0.0]]]),
        eps_factor=np.array([[0.0]]),
        enforce_neutrality=False,
    )
    from mars_titan.v15.contracts.fredholm_kkt import (
        _compile_problem,
        _derive_implied_primal_box_exact,
        _fraction_validate_farkas,
    )

    sol = solve_fredholm_joint_kkt(prob)
    assert sol.status == FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE
    assert sol.farkas is not None and sol.farkas.is_valid is True
    # Re-verify the EXACT stored float64 multipliers through _fraction_validate_farkas!
    from fractions import Fraction

    sys_c = _compile_problem(prob)
    lo_q, hi_q = _derive_implied_primal_box_exact(sys_c)
    m_eq, n_x = sys_c.A_eq.shape
    m_ub = sys_c.A_ub.shape[0]
    ok_recheck, _, _ = _fraction_validate_farkas(
        [[Fraction(float(sys_c.A_eq[i, j])) for j in range(n_x)] for i in range(m_eq)],
        [Fraction(float(sys_c.b_eq[i])) for i in range(m_eq)],
        [[Fraction(float(sys_c.A_ub[i, j])) for j in range(n_x)] for i in range(m_ub)],
        [Fraction(float(sys_c.b_ub[i])) for i in range(m_ub)],
        [Fraction(float(v)) for v in sol.farkas.y_eq],
        [Fraction(float(v)) for v in sol.farkas.y_ub],
        n_x,
        lo_q,
        hi_q,
    )
    assert ok_recheck is True
    # Also verify directly that unscaled FP64 (0.3, 0.1) fails exact unbounded validation
    # while scaled exact binary64 (3.0, 1.0) passes!
    c_raw = validate_farkas_certificate(
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[-3.0]]),
        np.array([-1.0]),
        y_eq=np.array([0.3]),
        y_ub=np.array([0.1]),
    )
    assert c_raw.is_valid is False
    c_scaled = validate_farkas_certificate(
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[-3.0]]),
        np.array([-1.0]),
        y_eq=np.array([3.0]),
        y_ub=np.array([1.0]),
    )
    assert c_scaled.is_valid is True

    # Directly force the refinement branch with non-binary64-exact (0.3, 0.1) marginals!
    from types import SimpleNamespace

    from mars_titan.v15.contracts import fredholm_kkt as fk

    orig_linprog = fk.linprog

    def _mock_linprog_03_01(*args: object, **kwargs: object) -> object:
        res = orig_linprog(*args, **kwargs)
        # Scale exact dual ray by 0.1 so raw FP64 residual is non-zero (-2^-55) on unbounded x
        scaled_marg = np.asarray(res.ineqlin.marginals, dtype=np.float64) * 0.1
        return SimpleNamespace(
            success=res.success,
            fun=res.fun,
            x=res.x,
            ineqlin=SimpleNamespace(marginals=scaled_marg),
        )

    old_lp = fk.linprog
    fk.linprog = _mock_linprog_03_01  # type: ignore[assignment]
    try:
        st_ref, _, cert_ref = fk._check_joint_feasibility_and_farkas(sys_c)
    finally:
        fk.linprog = old_lp
    assert st_ref == "CERTIFIED_INFEASIBLE"
    assert cert_ref is not None and cert_ref.is_valid is True
    ok_ref, _, _ = _fraction_validate_farkas(
        [[Fraction(float(sys_c.A_eq[i, j])) for j in range(n_x)] for i in range(m_eq)],
        [Fraction(float(sys_c.b_eq[i])) for i in range(m_eq)],
        [[Fraction(float(sys_c.A_ub[i, j])) for j in range(n_x)] for i in range(m_ub)],
        [Fraction(float(sys_c.b_ub[i])) for i in range(m_ub)],
        [Fraction(float(v)) for v in cert_ref.y_eq],
        [Fraction(float(v)) for v in cert_ref.y_ub],
        n_x,
        lo_q,
        hi_q,
    )
    assert ok_ref is True


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(factor_k=st.integers(min_value=3, max_value=19))
def test_prop_5a_p11_unbounded_farkas_cert_always_reverifies_exact(factor_k: int) -> None:
    """#1694 + 5A-P1-1: Every certified infeasible Fredholm Farkas ray re-verifies in Fraction."""
    from fractions import Fraction

    from mars_titan.v15.contracts.fredholm_kkt import (
        _compile_problem,
        _derive_implied_primal_box_exact,
        _fraction_validate_farkas,
    )

    prob = FredholmProblem(
        mu_hat=np.array([[0.01, -0.01]]),
        w0=np.zeros(2),
        u_min=np.array([[1.0, -math.inf]]),
        u_max=np.array([[math.inf, math.inf]]),
        sigma=np.eye(2)[None, :, :] * 1e-4,
        B_factors=np.array([[[float(factor_k)], [0.0]]]),
        eps_factor=np.array([[0.0]]),
        enforce_neutrality=False,
    )
    sol = solve_fredholm_joint_kkt(prob)
    assert sol.status == FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE
    assert sol.farkas is not None and sol.farkas.is_valid is True
    sys_c = _compile_problem(prob)
    lo_q, hi_q = _derive_implied_primal_box_exact(sys_c)
    m_eq, n_x = sys_c.A_eq.shape
    m_ub = sys_c.A_ub.shape[0]
    ok_recheck, _, _ = _fraction_validate_farkas(
        [[Fraction(float(sys_c.A_eq[i, j])) for j in range(n_x)] for i in range(m_eq)],
        [Fraction(float(sys_c.b_eq[i])) for i in range(m_eq)],
        [[Fraction(float(sys_c.A_ub[i, j])) for j in range(n_x)] for i in range(m_ub)],
        [Fraction(float(sys_c.b_ub[i])) for i in range(m_ub)],
        [Fraction(float(v)) for v in sol.farkas.y_eq],
        [Fraction(float(v)) for v in sol.farkas.y_ub],
        n_x,
        lo_q,
        hi_q,
    )
    assert ok_recheck is True


# ===========================================================================
# Section 14: Codex GPT-6.2 Astra Max Pass 6A-1 Regression & #1694 Property Suite
# ===========================================================================


def test_pass6a_p02_dedup_broadcast_and_single_coin_zero_compressed(tmp_path: Path) -> None:
    """P0-2: dedup_broadcast is_crypto__bcast.npy fails closed; pure 1-coin 0-col IDs accepted."""
    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock, load_grid
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # Case 1: Metadata-light store with dedup_broadcast=True:
    # Session 0 equities [0, 1, 2] (is_crypto=False), Session 1 crypto [4, 5] (is_crypto=True).
    # is_crypto lives in is_crypto__bcast.npy (0-col is_crypto.npy); MUST fail closed!
    root1 = tmp_path / "bcast_mixed"
    epochs1 = np.array([19600, 19601], dtype=np.int64)
    g1 = root1 / "grid" / "US"
    g1.mkdir(parents=True)
    np.save(g1 / "session_epochs.npy", epochs1)
    (g1 / "tickers.json").write_text(
        json.dumps(["AAPL", "MSFT", "NVDA", "BTCUSDT", "ETHUSDT"]), encoding="utf-8"
    )
    w1 = SessionStoreWriter(root1 / "store" / "US" / "modern", dedup_broadcast=True)
    w1.append(
        {
            "day_int": torch.tensor(19600, dtype=torch.int64),
            "asset_ids": torch.tensor([0, 1, 2], dtype=torch.int64),
            "is_crypto": torch.tensor([False, False, False], dtype=torch.bool),
        }
    )
    w1.append(
        {
            "day_int": torch.tensor(19601, dtype=torch.int64),
            "asset_ids": torch.tensor([4, 5], dtype=torch.int64),
            "is_crypto": torch.tensor([True, True], dtype=torch.bool),
        }
    )
    w1.close()
    assert (root1 / "store" / "US" / "modern" / "chunk_00000" / "is_crypto__bcast.npy").is_file()
    b1 = root1 / "blocks" / "US" / "q_test"
    write_csr_feature_block(
        b1,
        indptr=np.array([0, 0, 2], dtype=np.int64),
        asset_ids=np.array([3, 4], dtype=np.int32),
        features=np.array([[10.0], [20.0]], dtype=np.float32),
        mask=np.array([[1], [1]], dtype=np.uint8),
        feature_names=("f0",),
        session_epochs=epochs1,
        n_assets=5,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    ep1, tk1 = load_grid(root1, "US")
    blk1 = FeatureBlock(b1, grid_epochs=ep1, n_assets=len(tk1), grid_tickers=tk1)
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
        blk1.rows(19601, np.array([4], dtype=np.int64))

    # Case 2: P0-2 fail-closed — uncertified 1-coin store in equity market dir (no splits_meta)
    # with zero-compressed asset_ids.npy MUST fail closed; once certified dense, it succeeds!
    root2 = tmp_path / "pure_one_coin"
    g2 = root2 / "grid" / "US"
    g2.mkdir(parents=True)
    np.save(g2 / "session_epochs.npy", epochs1)
    (g2 / "tickers.json").write_text(json.dumps(["BTCUSDT"]), encoding="utf-8")
    w2 = SessionStoreWriter(root2 / "store" / "US" / "modern", dedup_broadcast=True)
    for d_i in (19600, 19601):
        w2.append(
            {
                "day_int": torch.tensor(d_i, dtype=torch.int64),
                "asset_ids": torch.tensor([0], dtype=torch.int64),
                "is_crypto": torch.tensor([True], dtype=torch.bool),
            }
        )
    w2.close()
    a2_raw = np.load(root2 / "store" / "US" / "modern" / "chunk_00000" / "asset_ids.npy")
    assert a2_raw.ndim == 2 and a2_raw.shape[1] == 0
    b2 = root2 / "blocks" / "US" / "q_one"
    write_csr_feature_block(
        b2,
        indptr=np.array([0, 1, 2], dtype=np.int64),
        asset_ids=np.array([0, 0], dtype=np.int32),
        features=np.array([[3.5], [4.5]], dtype=np.float32),
        mask=np.array([[1], [1]], dtype=np.uint8),
        feature_names=("f0",),
        session_epochs=epochs1,
        n_assets=1,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    ep2, tk2 = load_grid(root2, "US")
    blk2_uncert = FeatureBlock(b2, grid_epochs=ep2, n_assets=len(tk2), grid_tickers=tk2)
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
        blk2_uncert.rows(19601, np.array([0], dtype=np.int64))
    # Now certify explicit dense alignment in splits_meta -> zero-compressed asset_ids succeeds!
    man2_p = root2 / "store" / "US" / "modern" / "manifest.json"
    man2 = json.loads(man2_p.read_text(encoding="utf-8"))
    man2.setdefault("meta", {})["splits_meta"] = {
        "n_equity_tickers": 0,
        "n_crypto_tickers": 1,
        "crypto_id_offset": 0,
        "dense_grid_slots_aligned": True,
    }
    man2_p.write_text(json.dumps(man2), encoding="utf-8")
    blk2 = FeatureBlock(b2, grid_epochs=ep2, n_assets=len(tk2), grid_tickers=tk2)
    f2, m2 = blk2.rows(19601, np.array([0], dtype=np.int64))
    assert np.allclose(f2, [[4.5]]) and np.all(m2 > 0.5)


def test_pass6a_5a_p01_session_day_and_undated_century_zeroed() -> None:
    """5A-P0-1: _StrictPitCenturyShillerZeroer handles session_day AND fails closed if undated."""
    import torch

    from mars_titan.data.dataset_v13 import _StrictPitCenturyShillerZeroer

    z = _StrictPitCenturyShillerZeroer(century_max_day=10000)

    def _leak_t(sess: dict[str, object]) -> dict[str, object]:
        out = dict(sess)
        hc = out["high_snr_context"]
        assert isinstance(hc, torch.Tensor)
        hc2 = hc.clone()
        hc2[..., 1] = hc2[..., 1] - hc2[..., 0]
        out["high_snr_context"] = hc2
        return out

    # Supported `session_day` key on century session MUST zero CAPE BEFORE caller transform!
    s_sd = {
        "session_day": torch.tensor(5000, dtype=torch.int64),
        "high_snr_context": torch.tensor([[3.5, 0.7]], dtype=torch.float32),
    }
    out_sd = _leak_t(z(s_sd))
    assert float(out_sd["high_snr_context"][0, 0]) == 0.0
    assert abs(float(out_sd["high_snr_context"][0, 1]) - 0.7) < 1e-6

    # Undated session MUST ALSO fail closed (zero CAPE, never bypass!)
    s_undated = {"high_snr_context": torch.tensor([[3.5, 0.7]], dtype=torch.float32)}
    out_u = _leak_t(z(s_undated))
    assert float(out_u["high_snr_context"][0, 0]) == 0.0
    assert abs(float(out_u["high_snr_context"][0, 1]) - 0.7) < 1e-6

    # Modern `session_day > century_max_day` preserves col 0
    s_mod = {
        "session_day": torch.tensor(15000, dtype=torch.int64),
        "high_snr_context": torch.tensor([[3.5, 0.7]], dtype=torch.float32),
    }
    assert abs(float(z(s_mod)["high_snr_context"][0, 0]) - 3.5) < 1e-6


def test_pass6a_5a_p02_and_6a_p01_strict_nonexistent_spot1d_and_shifted_audit(
    tmp_path: Path,
) -> None:
    """5A-P0-2 + 6A-P0-1: strict missing dir, spot-1d+UM coverage, V11 parity, shifted bcast."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from mars_titan.data.crypto_unified_v14 import load_unified_crypto_panel
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. 5A-P0-2: Spot-1d + UM-1h symbol (absent from spot-1h & V11) MUST stay in panel as SPOT
    #    and match collision audit!
    bv_dir = tmp_path / "bv"
    derived = bv_dir / "derived"
    derived.mkdir(parents=True)
    day_int = (dt.date(2023, 11, 22) - dt.date(1970, 1, 1)).days
    t0_ms = (day_int - 1) * 86_400_000 + 3_600_000
    t1_ms = t0_ms + 3_600_000
    pq.write_table(
        pa.table(
            {
                "symbol": ["BTCUSDT"],
                "bar_start_ts_ms": [t0_ms],
                "bar_end_ts_ms": [t1_ms],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [10.0],
                "quote_volume": [1000.0],
                "taker_buy_quote_volume": [500.0],
            }
        ),
        derived / "spot_klines_1h_pre2024.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "symbol": ["DAILYONLYUSDT"],
                "bar_start_ts_ms": [day_int * 86_400_000],
                "bar_end_ts_ms": [(day_int + 1) * 86_400_000 - 1],
                "open": [50.0],
                "high": [52.0],
                "low": [49.0],
                "close": [51.0],
                "volume": [100.0],
                "quote_volume": [5100.0],
                "taker_buy_quote_volume": [2500.0],
            }
        ),
        derived / "spot_klines_1d_pre2024.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "symbol": ["DAILYONLYUSDT", "MANSPOTUSDT", "TRUEPERPUSDT"],
                "bar_start_ts_ms": [t0_ms, t0_ms, t0_ms],
                "bar_end_ts_ms": [t1_ms, t1_ms, t1_ms],
                "open": [50.0, 10.0, 20.0],
                "high": [52.0, 11.0, 21.0],
                "low": [49.0, 9.5, 19.5],
                "close": [51.0, 10.5, 20.5],
                "volume": [100.0, 50.0, 50.0],
                "quote_volume": [5100.0, 525.0, 1025.0],
                "taker_buy_quote_volume": [2500.0, 260.0, 510.0],
            }
        ),
        derived / "um_klines_1h_pre2024.parquet",
    )
    v11_man = tmp_path / "CRYPTO_MANIFEST.json"
    v11_man.write_text(json.dumps({"symbol_coverage": {"MANSPOTUSDT": {}}}), encoding="utf-8")

    panel = load_unified_crypto_panel(
        "CRYPTO",
        np.array([day_int], dtype=np.int64),
        binance_vision_dir=bv_dir,
        v11_manifest_path=v11_man,
    )
    assert "DAILYONLYUSDT" in panel.symbols
    assert "TRUEPERPUSDT" in panel.symbols
    assert "MANSPOTUSDT" in panel.symbols
    assert panel.metadata["um_perp_only_symbols"] == ["TRUEPERPUSDT"]
    # DAILYONLYUSDT must have actual loaded close price 51.0 from spot_klines_1d!
    assert abs(float(panel.close_p[0, panel.symbols.index("DAILYONLYUSDT")]) - 51.0) < 1e-6

    # 2. 6A-P0-1 + 5A-P0-2: Shifted (3, 2, 4) modern store with dedup_broadcast is_crypto__bcast!
    ds = tmp_path / "ds_shifted"
    gdir = ds / "grid" / "US"
    gdir.mkdir(parents=True)
    (gdir / "tickers.json").write_text(
        json.dumps(["AAPL", "MSFT", "NVDA", "BTCUSDT", "TRUEPERPUSDT"]), encoding="utf-8"
    )
    cw = SessionStoreWriter(ds / "store" / "US" / "century", dedup_broadcast=True)
    cw.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([4, 5])})
    cw.close()
    mw = SessionStoreWriter(
        ds / "store" / "US" / "modern",
        dedup_broadcast=True,
        meta={
            "market": "US",
            "splits_meta": {
                "n_equity_tickers": 3,
                "n_crypto_tickers": 2,
                "crypto_id_offset": 4,
            },
        },
    )
    mw.append(
        {
            "day_int": torch.tensor(day_int - 1),
            "asset_ids": torch.tensor([0, 1, 2]),
            "is_crypto": torch.tensor([False, False, False]),
        }
    )
    mw.append(
        {
            "day_int": torch.tensor(day_int),
            "asset_ids": torch.tensor([4, 5]),
            "is_crypto": torch.tensor([True, True]),
        }
    )
    mw.close()
    assert (ds / "store" / "US" / "modern" / "chunk_00000" / "is_crypto__bcast.npy").is_file()

    # Nonexistent binance_vision_dir MUST fail closed (FileNotFoundError), NEVER silent SPOT!
    with pytest.raises(FileNotFoundError, match="does not exist"):
        audit_v14_century_crypto_collisions(
            ds, market="US", binance_vision_dir=tmp_path / "no_such_bv_dir"
        )

    # With valid bv_dir, raw shifted IDs 4 -> BTCUSDT (SPOT) and 5 -> TRUEPERPUSDT (PERP)!
    rep = audit_v14_century_crypto_collisions(
        ds, market="US", binance_vision_dir=bv_dir, v11_manifest_path=v11_man
    )
    assert rep.n_legacy_id_collisions == 2
    assert rep.n_v15_uid_collisions == 0
    assert (
        rep.crypto_uid_map[4]
        == build_crypto_asset_descriptor(
            "BTCUSDT", listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN, is_perp_only=False
        ).asset_uid
    )
    assert rep.crypto_uid_map[5] == 0x2BDB0035E7A527EF


def test_pass6a_5a_p04_overflow_5a_p05_torch_parity_and_6a_p02_nan_dlret() -> None:
    """5A-P0-4: 1e-300->1e100->1.25e-300; 5A-P0-5: Torch/CUDA==CPU; 6A-P0-2: NaN DLRET."""
    from types import SimpleNamespace

    import torch

    from mars_titan.data.crypto_unified_v14 import compute_crypto_causal_targets
    from mars_titan.data.us_delisted_parity_v14 import (
        _compute_causal_residual_targets_torch,
        compute_causal_residual_targets_v14,
    )

    # 1. 5A-P0-4: Overflowing BTC ratio 1e-300 -> 1e100 -> 1.25e-300 MUST quarantine BOTH 65 & 66!
    n_t = 70
    pat = np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float64)
    c_base = np.resize(pat, n_t)
    close_ov = np.column_stack([c_base.copy(), c_base.copy()])
    close_ov[65, 0] = 1e-300
    close_ov[66, 0] = 1e100
    close_ov[67, 0] = 1.25e-300
    close_ov[65, 1] = 100.0
    close_ov[66, 1] = 100.0
    close_ov[67, 1] = 100.0
    src = np.ones((n_t, 2), dtype=np.int8)
    qv = np.full((n_t, 2), 1e6, dtype=np.float64)
    panel_ov = SimpleNamespace(
        symbols=("BTCUSDT", "ALTUSDT"),
        close_p=close_ov,
        quote_vol=qv,
        source_code=src,
    )
    out_ov = compute_crypto_causal_targets(panel_ov, history=252, minimum=63)
    assert not bool(out_ov["target_valid_mask"][65, 0])
    assert not bool(out_ov["target_valid_mask"][66, 0])
    assert np.isnan(out_ov["target_y"][65, 0])
    assert np.isnan(out_ov["target_y"][66, 0])
    # ALT at 65 MUST NOT receive -0.5 from clipped +inf BTC factor (stays 0.0)!
    assert bool(out_ov["target_valid_mask"][65, 1])
    assert abs(float(out_ov["target_y"][65, 1])) < 1e-6

    # 2. 5A-P0-5: Torch/CUDA kernel exact 1:1 parity with CPU on index-62 clock stitch!
    close_st = np.column_stack([c_base.copy(), c_base.copy()])
    close_st[62:, 1] *= 2.0
    q_m = np.zeros((n_t, 2), dtype=bool)
    q_m[61, 1] = True
    tr_m = np.ones((n_t, 2), dtype=bool)
    f_btc = np.full(n_t, np.nan, dtype=np.float64)
    f_btc[1:] = close_st[1:, 0] / close_st[:-1, 0] - 1.0
    cpu_r = compute_causal_residual_targets_v14(
        None,
        close_st,
        f_btc,
        history=252,
        minimum=63,
        quarantine_mask=q_m,
        traded_mask=tr_m,
        device="cpu",
    )
    tor_r = _compute_causal_residual_targets_torch(
        close_st,
        tr_m,
        q_m,
        None,
        None,
        f_btc,
        history=252,
        minimum=63,
        max_abs_r=2.0,
        dev=torch.device("cpu"),
    )
    assert np.isnan(cpu_r["target_y"][63, 1]) and np.isnan(tor_r["target_y"][63, 1])
    assert float(tor_r["beta"][65, 1]) == 1.0
    assert float(tor_r["target_y"][65, 1]) == 0.0
    # Pass 7A-1 + Pass 8A-1 P2: Exact 0-ULP FP32 bit equality (incl. +0.0 vs -0.0 sign bit!)
    for k_out in ("target_y", "beta", "alpha", "r_cc", "market_cc_ret"):
        a_out = np.asarray(cpu_r[k_out], dtype=np.float32)
        b_out = np.asarray(tor_r[k_out], dtype=np.float32)
        assert np.array_equal(np.isnan(a_out), np.isnan(b_out)), k_out
        fin_m = ~np.isnan(a_out)
        assert np.array_equal(a_out[fin_m].view(np.uint32), b_out[fin_m].view(np.uint32)), k_out

    # 3. 6A-P0-2: Flagged delisting with NaN DLRET when BOTH dates traded MUST emit NaN (NOT +0.25)!
    c_dl = np.array([[64.0], [80.0], [60.0], [75.0]], dtype=np.float64)
    tr_dl = np.ones((4, 1), dtype=bool)
    dl_m = np.array([[False], [False], [False], [True]], dtype=bool)
    dl_r = np.array([[np.nan], [np.nan], [np.nan], [np.nan]], dtype=np.float64)
    f_dl = np.array([np.nan, 0.25, -0.25, 0.0], dtype=np.float64)
    res_dl_cpu = compute_causal_residual_targets_v14(
        None,
        c_dl,
        f_dl,
        history=10,
        minimum=2,
        traded_mask=tr_dl,
        dlret_valid_mask=dl_m,
        dlret_returns=dl_r,
        device="cpu",
    )
    res_dl_tor = _compute_causal_residual_targets_torch(
        c_dl,
        tr_dl,
        None,
        dl_m,
        dl_r,
        f_dl,
        history=10,
        minimum=2,
        max_abs_r=2.0,
        dev=torch.device("cpu"),
    )
    assert np.isnan(res_dl_cpu["target_y"][2, 0]) and np.isnan(res_dl_cpu["r_cc"][3, 0])
    assert np.isnan(res_dl_tor["target_y"][2, 0]) and np.isnan(res_dl_tor["r_cc"][3, 0])


def test_pass6a_p120_boxed_uint64_and_annual_calendar_unsigned_rejected() -> None:
    """P1-20: object-boxed uint64 and annual calendar uint64 wrap MUST raise TypeError."""
    from mars_titan.v15.contracts.horizon_labels import (
        _as_strict_int64_array,
        resolve_weekly_h7d_exit_session_idx,
    )

    with pytest.raises(TypeError, match="signed integer"):
        _as_strict_int64_array(np.array([np.uint64(10)], dtype=object), "ts")

    wrap_ep = np.arange(2**64 - 1700, 2**64, dtype=np.uint64)
    with pytest.raises(TypeError, match="strict signed integer"):
        build_shifted_h1y_pre2024_calendar(wrap_ep, MarketId.US_EQ)
    with pytest.raises(TypeError, match="strict signed integer"):
        resolve_weekly_h7d_exit_session_idx(wrap_ep, 0)


def test_pass6a_6a_p11_and_6a_p12_farkas_length_mismatch_and_huge_rhs_overflow() -> None:
    """6A-P1-1: reject mismatched y_ub/y_eq; 6A-P1-2: huge RHS overflows diag without crash."""
    # 6A-P1-1: 1-row inequality 0*x <= -1 with 2-element y_ub=[1, -1] MUST raise ValueError!
    with pytest.raises(ValueError, match="y_ub shape"):
        validate_farkas_certificate(
            A_eq=np.zeros((0, 1)),
            b_eq=np.zeros(0),
            A_ub=np.array([[0.0]]),
            b_ub=np.array([-1.0]),
            y_eq=np.zeros(0),
            y_ub=np.array([1.0, -1.0]),
        )

    # 6A-P1-2: 0*x = -2**1023, y_eq=[2] -> exact RHS = -2**1024 overflows float; MUST stay valid!
    cert = validate_farkas_certificate(
        A_eq=np.array([[0.0]]),
        b_eq=np.array([-(2.0**1023)]),
        A_ub=np.zeros((0, 1)),
        b_ub=np.zeros(0),
        y_eq=np.array([2.0]),
        y_ub=np.zeros(0),
    )
    assert cert.is_valid is True
    assert cert.dual_norm_residual == 0.0
    assert math.isinf(cert.strict_negative_rhs) and cert.strict_negative_rhs < 0.0


def test_pass6a_2a_p13_and_6a_p21_reproducible_hash_and_helper_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6A-P2-1: identical rebuilds -> identical content_sha256; 2A-P1-3: helper rollback."""
    import torch

    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts import merge_crypto_into_v14 as m_mod
    from scripts.merge_crypto_into_v14 import (
        merge_crypto_into_market_v14,
        tag_century_store_is_crypto,
    )

    def _mk_pair(base: Path) -> tuple[Path, UnifiedCryptoPanel]:
        n_t = 8
        epochs = np.arange(19600, 19600 + n_t, dtype=np.int64)
        gdir = base / "grid" / "US"
        gdir.mkdir(parents=True)
        np.save(gdir / "session_epochs.npy", epochs)
        (gdir / "tickers.json").write_text(json.dumps(["AAPL", "MSFT"]), encoding="utf-8")
        # 2-chunk modern store: chunk 0 untouched (days 19500..19501), chunk 1 crypto-merged!
        w_m = SessionStoreWriter(
            base / "store" / "US" / "modern", chunk_rows=4, meta={"market": "US"}
        )
        for d in (19500, 19501, *epochs.tolist()):
            w_m.append(
                {
                    "day_int": torch.tensor(int(d), dtype=torch.int64),
                    "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                    "prices": torch.ones((2, 24), dtype=torch.float32),
                    "fundamentals": torch.ones((2, 19), dtype=torch.float32),
                    "macro": torch.ones((2, 18), dtype=torch.float32),
                    "news": torch.zeros((2, 8), dtype=torch.float32),
                    "charts": torch.ones((2, 16), dtype=torch.float32),
                    "physics_v4": torch.ones((2, 80), dtype=torch.float32),
                    "exposures": torch.ones((2, 4), dtype=torch.float32),
                    "rmt_loadings": torch.ones((2, 5), dtype=torch.float32),
                    "high_snr_context": torch.ones((2, 8), dtype=torch.float32),
                    "modality_mask": torch.ones((2, 5), dtype=torch.float32),
                    "modality_age": torch.zeros((2, 5), dtype=torch.float32),
                    "target_returns": torch.zeros((2, 6), dtype=torch.float32),
                    "horizon_mask": torch.ones((2, 6), dtype=torch.float32),
                    "target_valid_mask": torch.ones((2,), dtype=torch.bool),
                    "is_investable_liq": torch.ones((2,), dtype=torch.bool),
                    "realized_vol": torch.full((2,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((2,), 1e7, dtype=torch.float32),
                    "price_raw": torch.full((2,), 100.0, dtype=torch.float32),
                    "vol_raw": torch.full((2,), 1e5, dtype=torch.float32),
                    "dollar_vol_raw": torch.full((2,), 1e7, dtype=torch.float32),
                    "is_microcap_spike_flag": torch.zeros((2,), dtype=torch.bool),
                }
            )
        w_m.close()
        w_c = SessionStoreWriter(base / "store" / "US" / "century", chunk_rows=2)
        for d in (-15000, -14999):
            w_c.append(
                {
                    "day_int": torch.tensor(d, dtype=torch.int64),
                    "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                }
            )
        w_c.close()
        px = np.linspace(100.0, 110.0, n_t, dtype=np.float64)[:, None]
        panel = UnifiedCryptoPanel(
            market="US",
            session_epochs=epochs,
            symbols=("BTCUSDT",),
            open_p=px,
            high_p=px * 1.01,
            low_p=px * 0.99,
            close_p=px,
            base_vol=np.full((n_t, 1), 1e4, dtype=np.float64),
            quote_vol=np.full((n_t, 1), 1e6, dtype=np.float64),
            taker_buy_qv=np.full((n_t, 1), 5e5, dtype=np.float64),
            rv_1h=np.full((n_t, 1), 0.0004, dtype=np.float64),
            bpv_1h=np.full((n_t, 1), 0.0003, dtype=np.float64),
            n_1h_bars=np.full((n_t, 1), 24, dtype=np.int16),
            source_code=np.ones((n_t, 1), dtype=np.int8),
            perp_close=px,
            perp_funding_24h=np.full((n_t, 1), 0.0001, dtype=np.float64),
            prem_index_close=np.full((n_t, 1), 0.0001, dtype=np.float64),
            oi_value=np.full((n_t, 1), 2e7, dtype=np.float64),
            toptrader_ls_pos=np.ones((n_t, 1), dtype=np.float64),
            taker_ls_vol_ratio=np.ones((n_t, 1), dtype=np.float64),
            hourly_bars={"si": np.zeros(0, dtype=np.int64)},
            metadata={"um_perp_only_symbols": []},
        )
        return base, panel

    # 1. 6A-P2-1: Two independent merges -> BIT-IDENTICAL SessionStore.content_sha256!
    r_a, p_a = _mk_pair(tmp_path / "build_a")
    r_b, p_b = _mk_pair(tmp_path / "build_b")
    merge_crypto_into_market_v14(
        market="US", data_root=r_a, panel=p_a, csr_mode="overlay", allow_dead_on_derivs=True
    )
    merge_crypto_into_market_v14(
        market="US", data_root=r_b, panel=p_b, csr_mode="overlay", allow_dead_on_derivs=True
    )
    sha_a = SessionStore(r_a / "store" / "US" / "modern").content_sha256
    sha_b = SessionStore(r_b / "store" / "US" / "modern").content_sha256
    assert sha_a == sha_b

    # 2. 2A-P1-3: Pre-existing asset_uid.npy in untouched chunk 0 restored byte-for-byte on fault!
    r_c, p_c = _mk_pair(tmp_path / "untouched_uid_rb")
    uid_c0 = r_c / "store" / "US" / "modern" / "chunk_00000" / "asset_uid.npy"
    orig_uid_arr = np.array([111, 222, 333, 444], dtype=np.int64)
    np.save(uid_c0, orig_uid_arr)
    orig_uid_sha = hashlib.sha256(uid_c0.read_bytes()).hexdigest()

    class _InjectedCenMidFault(RuntimeError):
        pass

    orig_write_empty = m_mod._write_empty_bool_column
    cen_calls = 0

    def _boom_on_second_century_chunk(
        cdir: Path, key: str, n_rows: int
    ) -> tuple[dict[str, object], str]:
        nonlocal cen_calls
        if "century" in str(cdir):
            cen_calls += 1
            if cen_calls == 2:
                raise _InjectedCenMidFault("century chunk 1 boom")
        return orig_write_empty(cdir, key, n_rows)

    monkeypatch.setattr(m_mod, "_write_empty_bool_column", _boom_on_second_century_chunk)
    with pytest.raises(_InjectedCenMidFault):
        merge_crypto_into_market_v14(
            market="US", data_root=r_c, panel=p_c, csr_mode="overlay", allow_dead_on_derivs=True
        )
    monkeypatch.setattr(m_mod, "_write_empty_bool_column", orig_write_empty)
    # Untouched chunk 0 asset_uid.npy MUST be restored byte-for-byte!
    assert hashlib.sha256(uid_c0.read_bytes()).hexdigest() == orig_uid_sha
    # Century chunk 0 is_crypto.npy (written BEFORE chunk 1 raised!) MUST be rolled back!
    assert not (r_c / "store" / "US" / "century" / "chunk_00000" / "is_crypto.npy").exists()
    assert not (r_c / "store" / "US" / "century" / "chunk_00001" / "is_crypto.npy").exists()
    # Direct tag_century_store_is_crypto mid-loop failure also rolls back cleanly!
    cen_calls = 0
    monkeypatch.setattr(m_mod, "_write_empty_bool_column", _boom_on_second_century_chunk)
    with pytest.raises(_InjectedCenMidFault):
        tag_century_store_is_crypto(r_c / "store" / "US" / "century")
    monkeypatch.setattr(m_mod, "_write_empty_bool_column", orig_write_empty)
    assert not (r_c / "store" / "US" / "century" / "chunk_00000" / "is_crypto.npy").exists()


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    u_dtype_idx=st.integers(min_value=0, max_value=3),
    exp_k=st.integers(min_value=1020, max_value=1023),
    mult=st.integers(min_value=2, max_value=16),
)
def test_prop_6a_p120_and_6a_p12_unsigned_and_overflow_safe_farkas(
    u_dtype_idx: int,
    exp_k: int,
    mult: int,
) -> None:
    """#1694 + P1-20 + 6A-P1-2: ALL unsigned dtypes (native & object) rejected; huge RHS safe."""
    from mars_titan.v15.contracts.horizon_labels import _as_strict_int64_array

    u_dtypes = (np.uint8, np.uint16, np.uint32, np.uint64)
    udt = u_dtypes[u_dtype_idx]
    with pytest.raises(TypeError):
        _as_strict_int64_array(np.array([1, 2], dtype=udt), "u_native")
    with pytest.raises(TypeError):
        _as_strict_int64_array(np.array([udt(1)], dtype=object), "u_boxed")

    cert = validate_farkas_certificate(
        A_eq=np.array([[0.0]]),
        b_eq=np.array([-(2.0**exp_k)]),
        A_ub=np.zeros((0, 1)),
        b_ub=np.zeros(0),
        y_eq=np.array([float(mult)]),
        y_ub=np.zeros(0),
    )
    assert cert.is_valid is True
    assert cert.dual_norm_residual == 0.0
    assert cert.strict_negative_rhs < 0.0


# ===========================================================================
# Section 15: Codex GPT-6.2 Astra Max Pass 7A-1 Regression & #1694 Suite
# ===========================================================================


def test_pass7a_p02_all_false_chunk_and_short_bcast_sidecar_fail_closed(tmp_path: Path) -> None:
    """P0-2: all-false equity chunk + BTC chunk on [AAPL, BTC] fails closed; short bcast too."""
    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock, load_grid
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. Chunk 0 = all-false equity [0] (support=[]), Chunk 1 = BTC [0] (is_crypto=True)
    #    on grid [AAPL, BTC] -> MUST NOT be classified as unambiguous pure crypto!
    r1 = tmp_path / "two_chunk_mixed"
    epochs = np.array([19600, 19601], dtype=np.int64)
    g1 = r1 / "grid" / "US"
    g1.mkdir(parents=True)
    np.save(g1 / "session_epochs.npy", epochs)
    (g1 / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]), encoding="utf-8")
    w1 = SessionStoreWriter(r1 / "store" / "US" / "modern", chunk_rows=1, dedup_broadcast=True)
    w1.append(
        {
            "day_int": torch.tensor(19600, dtype=torch.int64),
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "is_crypto": torch.tensor([False], dtype=torch.bool),
        }
    )
    w1.append(
        {
            "day_int": torch.tensor(19601, dtype=torch.int64),
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "is_crypto": torch.tensor([True], dtype=torch.bool),
        }
    )
    w1.close()
    b1 = r1 / "blocks" / "US" / "q_mix"
    write_csr_feature_block(
        b1,
        indptr=np.array([0, 1, 2], dtype=np.int64),
        asset_ids=np.array([0, 1], dtype=np.int32),
        features=np.array([[10.0], [20.0]], dtype=np.float32),
        mask=np.array([[1], [1]], dtype=np.uint8),
        feature_names=("f0",),
        session_epochs=epochs,
        n_assets=2,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    ep1, tk1 = load_grid(r1, "US")
    blk1 = FeatureBlock(b1, grid_epochs=ep1, n_assets=len(tk1), grid_tickers=tk1)
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
        blk1.rows(19601, np.array([0], dtype=np.int64))

    # 2. Short is_crypto__bcast.npy sidecar (1 entry for 2 sessions) MUST fail closed!
    r2 = tmp_path / "short_bcast"
    g2 = r2 / "grid" / "US"
    g2.mkdir(parents=True)
    np.save(g2 / "session_epochs.npy", epochs)
    (g2 / "tickers.json").write_text(
        json.dumps(["AAPL", "MSFT", "NVDA", "BTCUSDT", "ETHUSDT"]), encoding="utf-8"
    )
    w2 = SessionStoreWriter(r2 / "store" / "US" / "modern", dedup_broadcast=True)
    w2.append(
        {
            "day_int": torch.tensor(19600, dtype=torch.int64),
            "asset_ids": torch.tensor([0, 1, 2], dtype=torch.int64),
            "is_crypto": torch.tensor([False, False, False], dtype=torch.bool),
        }
    )
    w2.append(
        {
            "day_int": torch.tensor(19601, dtype=torch.int64),
            "asset_ids": torch.tensor([4, 5], dtype=torch.int64),
            "is_crypto": torch.tensor([True, True], dtype=torch.bool),
        }
    )
    w2.close()
    bc_p = r2 / "store" / "US" / "modern" / "chunk_00000" / "is_crypto__bcast.npy"
    np.save(bc_p, np.array([[False]], dtype=np.bool_))  # Truncated sidecar!
    b2 = r2 / "blocks" / "US" / "q_short"
    write_csr_feature_block(
        b2,
        indptr=np.array([0, 0, 2], dtype=np.int64),
        asset_ids=np.array([3, 4], dtype=np.int32),
        features=np.array([[10.0], [20.0]], dtype=np.float32),
        mask=np.array([[1], [1]], dtype=np.uint8),
        feature_names=("f0",),
        session_epochs=epochs,
        n_assets=5,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    ep2, tk2 = load_grid(r2, "US")
    blk2 = FeatureBlock(b2, grid_epochs=ep2, n_assets=len(tk2), grid_tickers=tk2)
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
        blk2.rows(19601, np.array([4], dtype=np.int64))


def test_pass7a_5a_p01_string_false_eligibility_and_multi_element_date_tensor(
    tmp_path: Path,
) -> None:
    """5A-P0-1: JSON 'false' string cannot bypass CAPE zeroer; 2-elem uniform date tensor OK."""
    import torch

    from mars_titan.data.dataset_v13 import (
        _StrictPitCenturyShillerZeroer,
        iter_continuous_century_sessions,
        load_v13_splits,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. Payload builder with string "false" MUST still zero macro[:, 0]!
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 4,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 16,
        "context_dim": 4,
        "exposures_dim": 4,
        "rmt_dim": 4,
    }
    x_row = np.zeros((16, 10), dtype=np.float32)
    x_row[:, 7] = 3.5  # Shiller CAPE slot
    payload = {
        "market": "US",
        "shiller_cape_strict_pit_eligible": "false",
        "sessions": [
            {
                "date": "1950-01-03",
                "day_int": -7303,
                "x": x_row,
                "y": np.zeros(16, dtype=np.float32),
                "assets": [f"S{i}" for i in range(16)],
            }
        ],
    }
    gen = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims,
            modern_tickers=["AAPL"],
            first_modern_session={
                "day_int": torch.tensor(10959, dtype=torch.int64),
                "modality_mask": torch.ones((1, 5), dtype=torch.bool),
            },
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            strict_pit=True,
        )
    )
    assert len(gen) == 1
    assert float(gen[0]["macro"][0, 0]) == 0.0

    # 2. Split loader with meta["shiller_cape_strict_pit_eligible"] = "false" MUST still zero!
    root = tmp_path / "str_false_pit"
    cw = SessionStoreWriter(
        root / "store" / "US" / "century",
        meta={"market": "US", "shiller_cape_strict_pit_eligible": "false"},
    )
    cw.append(
        {
            "day_int": torch.tensor(-7303, dtype=torch.int64),
            "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
            "high_snr_context": torch.tensor([[3.5, 0.7], [3.5, 0.7]], dtype=torch.float32),
        }
    )
    cw.close()
    mw = SessionStoreWriter(
        root / "store" / "US" / "modern",
        meta={"market": "US", "splits_meta": {"dims": dims}},
    )
    for d in range(19000, 19520):
        mw.append(
            {
                "day_int": torch.tensor(d, dtype=torch.int64),
                "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                "high_snr_context": torch.tensor([[1.4, 0.2], [1.4, 0.2]], dtype=torch.float32),
            }
        )
    mw.close()
    sp = load_v13_splits("US", "v13_continuo_1926", root, strict_pit=True)
    assert sp["strict_pit_shiller_cape_zeroed"] is True
    assert float(sp["train"][0]["high_snr_context"][0, 0]) == 0.0

    # 3. Uniform 2-element date tensor MUST NOT crash `.item()`!
    z = _StrictPitCenturyShillerZeroer(century_max_day=10000)
    s_2 = {
        "day_int": torch.tensor([5000, 5000], dtype=torch.int64),
        "high_snr_context": torch.tensor([[3.5, 0.7], [3.5, 0.7]], dtype=torch.float32),
    }
    out_2 = z(s_2)
    assert float(out_2["high_snr_context"][0, 0]) == 0.0
    assert abs(float(out_2["high_snr_context"][0, 1]) - 0.7) < 1e-6


def test_pass7a_5a_p02_sibling_v11_parquet_and_6a_p01_uncertified_audit_fail_closed(
    tmp_path: Path,
) -> None:
    """5A-P0-2: loader resolves sibling V11 parquet; 6A-P0-1: uncertified/missing bcast fails."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from mars_titan.data.crypto_unified_v14 import load_unified_crypto_panel
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. 5A-P0-2: Manifest-only arg with authoritative sibling V11 parquet MUST include parquet sym!
    bv_dir = tmp_path / "bv"
    derived = bv_dir / "derived"
    derived.mkdir(parents=True)
    day_int = (dt.date(2023, 11, 22) - dt.date(1970, 1, 1)).days
    t0_ms = day_int * 86_400_000 + 3_600_000
    t1_ms = t0_ms + 3_600_000
    pq.write_table(
        pa.table(
            {
                "symbol": ["BTCUSDT"],
                "bar_start_ts_ms": [t0_ms],
                "bar_end_ts_ms": [t1_ms],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [10.0],
                "quote_volume": [1000.0],
                "taker_buy_quote_volume": [500.0],
            }
        ),
        derived / "spot_klines_1h_pre2024.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "symbol": ["PARQUETONLYUSDT", "TRUEPERPUSDT"],
                "bar_start_ts_ms": [t0_ms, t0_ms],
                "bar_end_ts_ms": [t1_ms, t1_ms],
                "open": [10.0, 20.0],
                "high": [11.0, 21.0],
                "low": [9.5, 19.5],
                "close": [10.5, 20.5],
                "volume": [50.0, 50.0],
                "quote_volume": [525.0, 1025.0],
                "taker_buy_quote_volume": [260.0, 510.0],
            }
        ),
        derived / "um_klines_1h_pre2024.parquet",
    )
    v11_dir = tmp_path / "v11"
    v11_dir.mkdir()
    v11_man = v11_dir / "CRYPTO_MANIFEST.json"
    v11_man.write_text(json.dumps({"symbol_coverage": {"BTCUSDT": {}}}), encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "symbol": ["PARQUETONLYUSDT"],
                "bar_start_ts_ms": [day_int * 86_400_000],
                "bar_end_ts_ms": [(day_int + 1) * 86_400_000 - 1],
                "open": [10.0],
                "high": [11.0],
                "low": [9.5],
                "close": [10.5],
                "volume": [50.0],
                "quote_volume": [525.0],
                "taker_buy_quote_volume": [260.0],
            }
        ),
        v11_dir / "v11_crypto_daily_pre2024.parquet",
    )
    panel = load_unified_crypto_panel(
        "CRYPTO",
        np.array([day_int], dtype=np.int64),
        binance_vision_dir=bv_dir,
        v11_manifest_path=v11_man,
    )
    assert "PARQUETONLYUSDT" in panel.symbols
    assert panel.metadata["um_perp_only_symbols"] == ["TRUEPERPUSDT"]

    # 2. 6A-P0-1: Removing crypto_id_offset from shifted fixture MUST raise ValueError!
    ds = tmp_path / "uncert_shifted"
    gdir = ds / "grid" / "US"
    gdir.mkdir(parents=True)
    (gdir / "tickers.json").write_text(
        json.dumps(["AAPL", "MSFT", "NVDA", "BTCUSDT", "TRUEPERPUSDT"]), encoding="utf-8"
    )
    cw = SessionStoreWriter(ds / "store" / "US" / "century")
    cw.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([4])})
    cw.close()
    mw = SessionStoreWriter(ds / "store" / "US" / "modern", dedup_broadcast=True)
    mw.append(
        {
            "day_int": torch.tensor(day_int - 1),
            "asset_ids": torch.tensor([0, 1, 2]),
            "is_crypto": torch.tensor([False, False, False]),
        }
    )
    mw.append(
        {
            "day_int": torch.tensor(day_int),
            "asset_ids": torch.tensor([4, 5]),
            "is_crypto": torch.tensor([True, True]),
        }
    )
    mw.close()
    with pytest.raises(ValueError, match="without certified"):
        audit_v14_century_crypto_collisions(
            ds, market="US", binance_vision_dir=bv_dir, v11_manifest_path=v11_man
        )

    # Deleting declared broadcast sidecar MUST raise FileNotFoundError (NEVER skip chunk!)
    (ds / "store" / "US" / "modern" / "chunk_00000" / "is_crypto__bcast.npy").unlink()
    with pytest.raises(FileNotFoundError, match="missing declared broadcast sidecar"):
        audit_v14_century_crypto_collisions(
            ds,
            market="US",
            binance_vision_dir=bv_dir,
            v11_manifest_path=v11_man,
            allow_uncertified_legacy_layout=True,
        )


def test_pass7a_6a_p02_build_modern_panel_supplied_target_corrupt_dlret(tmp_path: Path) -> None:
    """6A-P0-2: build_modern_panel_v14_from_arrays invalidates corrupt DLRET w/ supplied target."""
    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays

    n_t, n_a = 4, 1
    dates = ["2023-09-01", "2023-09-05", "2023-09-06", "2023-09-07"]
    c_adj = np.array([[64.0], [80.0], [60.0], [75.0]], dtype=np.float32)
    v_raw = np.full((n_t, n_a), 1e5, dtype=np.float32)
    dl_m = np.array([[False], [False], [False], [True]], dtype=bool)
    sup_y = np.array([[0.25], [-0.25], [0.25], [np.nan]], dtype=np.float32)

    for idx_case, bad_dl in enumerate((np.nan, np.inf, -np.inf, -1.01)):
        dl_r = np.array([[np.nan], [np.nan], [np.nan], [bad_dl]], dtype=np.float64)
        out_dir = tmp_path / f"panel_bad_dl_{idx_case}"
        build_modern_panel_v14_from_arrays(
            market="US",
            out_dir=out_dir,
            session_dates=dates,
            tickers=["DEAD"],
            open_adj=c_adj,
            high_adj=c_adj,
            low_adj=c_adj,
            close_adj=c_adj,
            vol_adj=v_raw,
            price_raw=c_adj,
            vol_raw=v_raw,
            target_y=sup_y,
            dlret_valid_mask=dl_m,
            dlret_returns=dl_r,
            device="cpu",
        )
        saved_y = np.load(out_dir / "target_y.npy")
        saved_vm = np.load(out_dir / "target_valid_mask.npy")
        assert np.isnan(saved_y[2, 0])
        assert not bool(saved_vm[2, 0])


def test_pass7a_7a_p03_extreme_crash_decision64_and_fp32_raw_prices() -> None:
    """7A-P0-3: 100->1e-300->1e100->1.25e-300 keeps dec-64 ALT=0.0 & FP32 price_raw finite."""
    from types import SimpleNamespace

    from mars_titan.data.crypto_unified_v14 import (
        compute_crypto_causal_flags,
        compute_crypto_causal_targets,
    )

    n_t = 70
    pat = np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float64)
    c_base = np.resize(pat, n_t)
    close_ov = np.column_stack([c_base.copy(), c_base.copy()])
    close_ov[65, 0] = 1e-300
    close_ov[66, 0] = 1e100
    close_ov[67, 0] = 1.25e-300
    close_ov[64:68, 1] = 100.0
    qv = np.full((n_t, 2), 1e6, dtype=np.float64)
    bv = np.full((n_t, 2), 1e4, dtype=np.float64)
    panel = SimpleNamespace(
        symbols=("BTCUSDT", "ALTUSDT"),
        close_p=close_ov,
        base_vol=bv,
        quote_vol=qv,
        source_code=np.ones((n_t, 2), dtype=np.int8),
    )
    out = compute_crypto_causal_targets(panel, history=252, minimum=63)
    # Decision 64 (100 -> 1e-300), 65 (1e-300 -> 1e100), 66 (1e100 -> 1.25e-300) ALL invalid!
    for dec_i in (64, 65, 66):
        assert not bool(out["target_valid_mask"][dec_i, 0])
        assert np.isnan(out["target_y"][dec_i, 0])
    # Flat ALT at decision 64 MUST stay 0.0 (NEVER +0.5 from -1.0 -> -0.5 clipped BTC factor!)
    assert bool(out["target_valid_mask"][64, 1])
    assert abs(float(out["target_y"][64, 1])) < 1e-6

    flags = compute_crypto_causal_flags(panel)
    assert not bool(flags["traded_mask"][65:68, 0].any())
    assert bool(np.all(np.isfinite(flags["price_raw"][65:68, 0])))
    assert bool(np.all(flags["price_raw"][65:68, 0] == 0.0))


def test_pass7a_7a_p01_p02_p12_p13_and_2a_p13_merge_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7A-P0-1/2 + 7A-P1-2/3 + 2A-P1-3: market/cal guard, gen collision, NaN equity, ctx-only."""
    import torch

    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel
    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts import merge_crypto_into_v14 as m_mod
    from scripts.merge_crypto_into_v14 import (
        _flat_stream_merge_csr_block,
        merge_crypto_into_market_v14,
    )

    n_t = 6
    epochs = np.arange(19600, 19600 + n_t, dtype=np.int64)

    def _mk_panel(mkt: str, ep: np.ndarray) -> UnifiedCryptoPanel:
        px = np.linspace(100.0, 105.0, int(ep.size), dtype=np.float64)[:, None]
        return UnifiedCryptoPanel(
            market=mkt,
            session_epochs=ep,
            symbols=("BTCUSDT",),
            open_p=px,
            high_p=px * 1.01,
            low_p=px * 0.99,
            close_p=px,
            base_vol=np.full((int(ep.size), 1), 1e4, dtype=np.float64),
            quote_vol=np.full((int(ep.size), 1), 1e6, dtype=np.float64),
            taker_buy_qv=np.full((int(ep.size), 1), 5e5, dtype=np.float64),
            rv_1h=np.full((int(ep.size), 1), 0.0004, dtype=np.float64),
            bpv_1h=np.full((int(ep.size), 1), 0.0003, dtype=np.float64),
            n_1h_bars=np.full((int(ep.size), 1), 24, dtype=np.int16),
            source_code=np.ones((int(ep.size), 1), dtype=np.int8),
            perp_close=px,
            perp_funding_24h=np.full((int(ep.size), 1), 0.0001, dtype=np.float64),
            prem_index_close=np.full((int(ep.size), 1), 0.0001, dtype=np.float64),
            oi_value=np.full((int(ep.size), 1), 2e7, dtype=np.float64),
            toptrader_ls_pos=np.ones((int(ep.size), 1), dtype=np.float64),
            taker_ls_vol_ratio=np.ones((int(ep.size), 1), dtype=np.float64),
            hourly_bars={"si": np.zeros(0, dtype=np.int64)},
            metadata={"um_perp_only_symbols": []},
        )

    # 1. 7A-P0-2: US-close panel merged into CN store MUST fail closed!
    with pytest.raises(ValueError, match="FM-8 market mismatch"):
        merge_crypto_into_market_v14(
            market="CN",
            data_root=tmp_path / "unused_root",
            panel=_mk_panel("US", epochs),
        )

    # 2. 7A-P0-2: Flat CSR merge with offset-by-1-day equal-length calendar MUST fail closed!
    b_flat = tmp_path / "flat_cal_blk"
    write_csr_feature_block(
        b_flat,
        indptr=np.arange(n_t + 1, dtype=np.int64),
        asset_ids=np.zeros(n_t, dtype=np.int32),
        features=np.ones((n_t, 2), dtype=np.float32),
        mask=np.ones((n_t, 2), dtype=np.uint8),
        feature_names=("f0", "f1"),
        session_epochs=epochs,
        n_assets=1,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    with pytest.raises(ValueError, match="calendar mismatch"):
        _flat_stream_merge_csr_block(
            b_flat,
            crypto_f=np.ones((n_t, 1, 2), dtype=np.float32),
            crypto_m=np.ones((n_t, 1, 2), dtype=np.uint8),
            eq_tickers=["AAPL"],
            crypto_symbols=["BTCUSDT"],
            crypto_session_epochs=epochs + 1,
        )

    # 3. 7A-P1-2 (context-only legacy session) + 7A-P1-3 (NaN-bearing equity column) +
    #    2A-P1-3 (untouched chunk copied to generation dir + late century backup restore)
    root = tmp_path / "ctx_nan_mvcc"
    gdir = root / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(["AAPL", "MSFT"]), encoding="utf-8")
    w_m = SessionStoreWriter(root / "store" / "US" / "modern", chunk_rows=4, meta={"market": "US"})
    for d in (19500, 19501, *epochs.tolist()):
        prices_t = torch.ones((2, 24), dtype=torch.float32)
        prices_t[0, 3] = float("nan")  # 7A-P1-3: intentional NaN preserved in equity column!
        w_m.append(
            {
                "day_int": torch.tensor(int(d), dtype=torch.int64),
                "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                "prices": prices_t,
                "fundamentals": torch.ones((2, 19), dtype=torch.float32),
                "macro": torch.ones((2, 18), dtype=torch.float32),
                "news": torch.zeros((2, 8), dtype=torch.float32),
                "charts": torch.ones((2, 16), dtype=torch.float32),
                "physics_v4": torch.ones((2, 80), dtype=torch.float32),
                "exposures": torch.ones((2, 4), dtype=torch.float32),
                "rmt_loadings": torch.ones((2, 5), dtype=torch.float32),
                # 7A-P1-2: context-only legacy session (NO high_snr_context key!)
                "context": torch.ones((2, 8), dtype=torch.float32),
                "modality_mask": torch.ones((2, 5), dtype=torch.float32),
                "modality_age": torch.zeros((2, 5), dtype=torch.float32),
                "target_returns": torch.zeros((2, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((2, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((2,), dtype=torch.bool),
                "is_investable_liq": torch.ones((2,), dtype=torch.bool),
                "realized_vol": torch.full((2,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((2,), 1e7, dtype=torch.float32),
                "price_raw": torch.full((2,), 100.0, dtype=torch.float32),
                "vol_raw": torch.full((2,), 1e5, dtype=torch.float32),
                "dollar_vol_raw": torch.full((2,), 1e7, dtype=torch.float32),
                "is_microcap_spike_flag": torch.zeros((2,), dtype=torch.bool),
            }
        )
    w_m.close()
    w_c = SessionStoreWriter(root / "store" / "US" / "century", chunk_rows=2)
    w_c.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0, 1])})
    w_c.close()
    # Pre-existing century is_crypto.npy (unlisted in manifest) MUST be restored on late failure!
    cen_ic = root / "store" / "US" / "century" / "chunk_00000" / "is_crypto.npy"
    cen_ic.write_bytes(b"ORIG_CENTURY_IC_SENTINEL")
    cen_ic_sha = hashlib.sha256(cen_ic.read_bytes()).hexdigest()

    class _LateManifestBoom(OSError):
        pass

    orig_replace = m_mod.os.replace

    def _boom_modern_man(src: Path | str, dst: Path | str) -> None:
        if str(dst).endswith("store/US/modern/manifest.json"):
            raise _LateManifestBoom("modern manifest boom after century tagged")
        orig_replace(src, dst)

    monkeypatch.setattr(m_mod.os, "replace", _boom_modern_man)
    with pytest.raises(_LateManifestBoom):
        merge_crypto_into_market_v14(
            market="US",
            data_root=root,
            panel=_mk_panel("US", epochs),
            csr_mode="overlay",
            allow_dead_on_derivs=True,
        )
    monkeypatch.setattr(m_mod.os, "replace", orig_replace)
    assert hashlib.sha256(cen_ic.read_bytes()).hexdigest() == cen_ic_sha
    # Original untouched chunk 0 must NEVER have received in-place is_crypto.npy/asset_uid.npy!
    assert not (root / "store" / "US" / "modern" / "chunk_00000" / "asset_uid.npy").exists()

    # Now run a clean merge: context-only + NaN equity succeeds & untouched chunk gets __g gen!
    rep_ok = merge_crypto_into_market_v14(
        market="US",
        data_root=root,
        panel=_mk_panel("US", epochs),
        csr_mode="overlay",
        allow_dead_on_derivs=True,
    )
    assert rep_ok["modern"]["n_chunks_untouched"] == 1
    man_after = json.loads((root / "store" / "US" / "modern" / "manifest.json").read_text())
    assert "__g" in man_after["chunks"][0]["dir"]
    assert not (root / "store" / "US" / "modern" / "chunk_00000" / "asset_uid.npy").exists()
    SessionStore(root / "store" / "US" / "modern").verify_files()


def test_pass7a_p120_7a_p11_and_6a_p11_mixed_seq_calendar_and_farkas_rank() -> None:
    """P1-20: mixed list [uint8, int64]; 7A-P1-1: unsorted/gapped cal; 6A-P1-1: rank checks."""
    from mars_titan.v15.contracts.horizon_labels import resolve_weekly_h7d_exit_session_idx

    # P1-20: Mixed Python sequence with unsigned scalar MUST raise TypeError BEFORE np.asarray!
    with pytest.raises(TypeError, match="signed integer"):
        resolve_weekly_h7d_exit_session_idx([np.uint8(10), np.int64(17)], 0)

    # 7A-P1-1: Unsorted epochs [0, 9, 1] rejected in weekly resolver!
    with pytest.raises(ValueError, match="strictly increasing"):
        resolve_weekly_h7d_exit_session_idx([0, 9, 1], 2)

    # 7A-P1-1: Missing civil day in CRYPTO_24X7 annual calendar rejected!
    gapped_crypto = np.array([d for d in range(17000, 19723) if d != 17090], dtype=np.int64)
    with pytest.raises(ValueError, match="contiguous daily civil days"):
        build_shifted_h1y_pre2024_calendar(gapped_crypto, MarketId.CRYPTO_24X7)

    # 6A-P1-1: Empty rank-3 matrix (0,1,1) and 2D vector b_ub=[[-1]] / y_ub=[[1]] rejected!
    with pytest.raises(ValueError, match="strictly 2D"):
        validate_farkas_certificate(
            A_eq=np.zeros((0, 1, 1)),
            b_eq=np.zeros(0),
            A_ub=np.array([[0.0]]),
            b_ub=np.array([-1.0]),
            y_eq=np.zeros(0),
            y_ub=np.array([1.0]),
        )
    with pytest.raises(ValueError, match="strictly 1D"):
        validate_farkas_certificate(
            A_eq=np.zeros((0, 1)),
            b_eq=np.zeros(0),
            A_ub=np.array([[0.0]]),
            b_ub=np.array([[-1.0]]),
            y_eq=np.zeros(0),
            y_ub=np.array([[1.0]]),
        )


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    u_idx=st.integers(min_value=0, max_value=3),
    bad_val_idx=st.integers(min_value=0, max_value=3),
)
def test_prop_7a_mixed_unsigned_seq_and_corrupt_dlret_invalidation(
    u_idx: int,
    bad_val_idx: int,
) -> None:
    """#1694 + P1-20 + 6A-P0-2: mixed unsigned seqs always TypeError; corrupt DLRET -> NaN."""
    from mars_titan.data.us_delisted_parity_v14 import compute_causal_residual_targets_v14
    from mars_titan.v15.contracts.horizon_labels import _as_strict_int64_array

    u_types = (np.uint8, np.uint16, np.uint32, np.uint64)
    with pytest.raises(TypeError):
        _as_strict_int64_array([u_types[u_idx](10), np.int64(17)], "mixed_seq")

    bad_vals = (float("nan"), float("inf"), float("-inf"), -1.01)
    c_dl = np.array([[64.0], [80.0], [60.0], [75.0]], dtype=np.float64)
    tr_dl = np.ones((4, 1), dtype=bool)
    dl_m = np.array([[False], [False], [False], [True]], dtype=bool)
    dl_r = np.array([[np.nan], [np.nan], [np.nan], [bad_vals[bad_val_idx]]], dtype=np.float64)
    f_dl = np.array([np.nan, 0.25, -0.25, 0.0], dtype=np.float64)
    res = compute_causal_residual_targets_v14(
        None,
        c_dl,
        f_dl,
        history=10,
        minimum=2,
        traded_mask=tr_dl,
        dlret_valid_mask=dl_m,
        dlret_returns=dl_r,
    )
    assert np.isnan(res["target_y"][2, 0]) and np.isnan(res["r_cc"][3, 0])


# ===========================================================================
# 16. Codex GPT-6.2 Astra Max Pass 8A-1 — ALL 26 Closures + #1694 Hypothesis
# ===========================================================================


def test_pass8a_p0_5a_p01_shiller_physics_and_p02_feature_block_guards(tmp_path: Path) -> None:
    """5A-P0-1: zero Shiller CAPE in physics_v4; P0-2: bool strict, (1,2) bcast, aid=0 fail."""
    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import (
        FeatureBlock,
        _detect_shifted_asset_id_remap,
        iter_continuous_century_sessions,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. 5A-P0-1: daily_v9_dims=(10, 0) maps x[:, 7] (Shiller CAPE) into physics_v4[:, 13]!
    n_a = 18
    x_mat = np.zeros((n_a, 10), dtype=np.float32)
    x_mat[:, 7] = 4.25  # Revised Shiller CAPE sentinel
    x_mat[:, 8] = 1.50
    x_mat[:, 9] = -0.75
    payload = {
        "market": "US",
        "shiller_cape_strict_pit_eligible": False,
        "sessions": [
            {
                "date": "1950-01-03",
                "day_int": -7303,
                "x": x_mat,
                "y": np.full(n_a, 0.01, dtype=np.float32),
                "assets": [f"T{i:03d}" for i in range(n_a)],
            }
        ],
    }
    first_mod = {
        "day_int": torch.tensor(11000, dtype=torch.int64),
        "modality_mask": torch.ones((1, 5), dtype=torch.bool),
        "context": torch.zeros((1, 8), dtype=torch.float32),
        "high_snr_context": torch.zeros((1, 8), dtype=torch.float32),
    }
    dims_cfg = {
        "prices_dim": 24,
        "fundamentals_dim": 19,
        "macro_dim": 18,
        "news_dim": 8,
        "charts_dim": 16,
        "physics_dim": 80,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    out_s = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims_cfg,
            modern_tickers=["AAPL"],
            first_modern_session=first_mod,
            daily_v9_dims=(10, 0),
            daily_v9_regime_names=None,
            strict_pit=True,
        )
    )
    assert len(out_s) == 1
    assert float(out_s[0]["macro"][:, 0].abs().max()) == 0.0
    assert float(out_s[0]["context"][:, 0].abs().max()) == 0.0
    # 9A-P2-3: With phys_dim=80 and daily_v9_dims=(10, 0), source col 7 maps to physics_v4[:, 77]!
    assert float(out_s[0]["physics_v4"][:, 77].abs().max()) == 0.0
    assert not bool(torch.isclose(out_s[0]["physics_v4"], torch.tensor(4.25)).any())

    # 2. P0-2: string "false" dense_grid_slots_aligned MUST NOT evaluate truthy,
    #    shape (1, 2) broadcast sidecar for 2 sessions MUST fail closed, and
    #    uncertified store with n_equity_tickers=1 MUST reject raw asset_id=0!
    root = tmp_path / "p02_uncert"
    (root / "grid" / "US").mkdir(parents=True)
    (root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
    mod_dir = root / "store" / "US" / "modern"
    w = SessionStoreWriter(mod_dir, chunk_rows=10, meta={"market": "US"})
    w.append(
        {
            "day_int": torch.tensor(19600, dtype=torch.int64),
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "is_crypto": torch.tensor([True], dtype=torch.bool),
        }
    )
    w.append(
        {
            "day_int": torch.tensor(19601, dtype=torch.int64),
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "is_crypto": torch.tensor([True], dtype=torch.bool),
        }
    )
    w.close()
    man_p = mod_dir / "manifest.json"
    man = json.loads(man_p.read_text())
    man["meta"]["splits_meta"] = {
        "n_equity_tickers": 1,
        "dense_grid_slots_aligned": "false",
    }
    man["meta"]["crypto_unified_merged"] = True
    man_p.write_text(json.dumps(man))
    _, dense_c, _, has_unc = _detect_shifted_asset_id_remap(root, "US", 2)
    assert dense_c is False and has_unc is True

    # Write a per-asset CSR block under root/blocks/US/quant34_v2 and verify rows([0]) raises!
    bdir = root / "blocks" / "US" / "quant34_v2"
    write_csr_feature_block(
        bdir,
        indptr=np.array([0, 1, 2], dtype=np.int64),
        asset_ids=np.array([0, 0], dtype=np.int32),
        features=np.array([[9.0, 1.0], [9.0, 1.0]], dtype=np.float32),
        mask=np.ones((2, 2), dtype=np.uint8),
        feature_names=("f0", "f1"),
        session_epochs=np.array([19600, 19601], dtype=np.int64),
        n_assets=2,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    fb = FeatureBlock(
        bdir,
        grid_epochs=np.array([19600, 19601], dtype=np.int64),
        n_assets=2,
    )
    with pytest.raises(ValueError, match="ambiguous raw asset_id"):
        fb.rows(19600, np.array([0], dtype=np.int64))

    # Shape (1, 2) broadcast sidecar for 2 sessions MUST return None (fail-closed)
    man2 = json.loads(man_p.read_text())
    man2["meta"] = {"market": "US"}
    cdir = mod_dir / man2["chunks"][0]["dir"]
    man2["chunks"][0]["keys"]["is_crypto"]["broadcast_cols"] = [0]
    np.save(cdir / "is_crypto__bcast.npy", np.array([[False, False]], dtype=np.bool_))
    man_p.write_text(json.dumps(man2))
    _, _, _, has_unc2 = _detect_shifted_asset_id_remap(root, "US", 2)
    assert has_unc2 is True


def test_pass8a_p0_6a_p01_asset_uid_auditor_guards(tmp_path: Path) -> None:
    """6A-P0-1: reject negative n_eq (-1,6,4), string flag, (1,2) bcast, missing crypto aids."""
    import torch

    from mars_titan.data.session_store_v13 import SessionStoreWriter

    root = tmp_path / "aud_6a"
    (root / "grid" / "US").mkdir(parents=True)
    (root / "grid" / "US" / "tickers.json").write_text(json.dumps(["A", "B", "C", "D", "E"]))
    wc = SessionStoreWriter(root / "store" / "US" / "century", chunk_rows=10)
    wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
    wc.close()
    wm = SessionStoreWriter(root / "store" / "US" / "modern", chunk_rows=10, meta={"market": "US"})
    wm.append(
        {
            "day_int": torch.tensor(19600),
            "asset_ids": torch.tensor([4]),
            "is_crypto": torch.tensor([True]),
        }
    )
    wm.append(
        {
            "day_int": torch.tensor(19601),
            "asset_ids": torch.tensor([4]),
            "is_crypto": torch.tensor([True]),
        }
    )
    wm.close()
    mod_man_p = root / "store" / "US" / "modern" / "manifest.json"
    man_orig = json.loads(mod_man_p.read_text())

    # 1. String "false" for allow_uncertified_legacy_layout MUST raise TypeError!
    with pytest.raises(TypeError, match="allow_uncertified_legacy_layout"):
        audit_v14_century_crypto_collisions(
            root,
            market="US",
            allow_missing_binance_sources=True,
            allow_uncertified_legacy_layout="false",  # type: ignore[arg-type]
        )

    # 2. Negative n_equity_tickers=-1 with n_crypto=6, offset=4 (n_eq+n_cry==5) MUST fail closed!
    man_neg = json.loads(json.dumps(man_orig))
    man_neg["meta"]["splits_meta"] = {
        "n_equity_tickers": -1,
        "n_crypto_tickers": 6,
        "crypto_id_offset": 4,
    }
    mod_man_p.write_text(json.dumps(man_neg))
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id"):
        audit_v14_century_crypto_collisions(root, market="US", allow_missing_binance_sources=True)

    # 3. Missing asset_ids key on chunk with confirmed crypto rows MUST raise ValueError!
    man_no_aids = json.loads(json.dumps(man_orig))
    man_no_aids["meta"]["splits_meta"] = {"dense_grid_slots_aligned": True}
    del man_no_aids["chunks"][0]["keys"]["asset_ids"]
    mod_man_p.write_text(json.dumps(man_no_aids))
    with pytest.raises(ValueError, match="asset_ids is missing"):
        audit_v14_century_crypto_collisions(root, market="US", allow_missing_binance_sources=True)

    # 4. Shape (1, 2) broadcast sidecar for 2 sessions MUST raise ValueError!
    man_bad_bc = json.loads(json.dumps(man_orig))
    man_bad_bc["meta"]["splits_meta"] = {"dense_grid_slots_aligned": True}
    cdir = root / "store" / "US" / "modern" / man_bad_bc["chunks"][0]["dir"]
    man_bad_bc["chunks"][0]["keys"]["is_crypto"]["broadcast_cols"] = [0]
    np.save(cdir / "is_crypto__bcast.npy", np.array([[True, True]], dtype=np.bool_))
    mod_man_p.write_text(json.dumps(man_bad_bc))
    with pytest.raises(ValueError, match="must be \\(n_sessions,\\)"):
        audit_v14_century_crypto_collisions(root, market="US", allow_missing_binance_sources=True)


def test_pass8a_p0_crypto_qv_bv_quarantine_and_equity_inf_vol(tmp_path: Path) -> None:
    """8A-P0-1 + 7A-P0-3 + 8A-P1-2 + 8A-P0-2: qv>1e30 parity, bv=1e40 finite, +inf vol_raw."""
    from types import SimpleNamespace

    from mars_titan.data.crypto_unified_v14 import (
        compute_crypto_causal_flags,
        compute_crypto_causal_targets,
    )
    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays

    # 1. 8A-P0-1 (qv=1e31 warmed-up >63 obs, 9A-P2-1!) + 8A-P1-2 (bv=1e40) + 7A-P0-3 (quarantine!)
    n_t = 80
    pat = np.array([100.0, 100.0, 125.0, 125.0], dtype=np.float64)
    c_base = np.resize(pat, n_t)
    close_m = np.column_stack([c_base.copy(), c_base.copy(), c_base.copy()])
    close_m[65, 0] = 1e-300
    close_m[66, 0] = 1e100
    close_m[67, 0] = 1.25e-300
    close_m[10, 2] = 1e-20
    qv_ok = np.full((n_t, 3), 1e6, dtype=np.float64)
    qv_ok[10, 2] = 1e20
    qv_bad = qv_ok.copy()
    qv_bad[72, 1] = 1e31  # 8A-P0-1 + 9A-P2-1: warmed-up session 72 (>63 obs)!
    bv_m = np.full((n_t, 3), 1e4, dtype=np.float64)
    bv_m[10, 2] = 1e40  # 8A-P1-2: overflows FP32 vol_raw if unguarded!
    ep_c = np.arange(19500, 19500 + n_t, dtype=np.int64)
    panel_ok = SimpleNamespace(
        market="CRYPTO",
        session_epochs=ep_c,
        symbols=("BTCUSDT", "ALT1USDT", "ALT2USDT"),
        close_p=close_m,
        base_vol=bv_m,
        quote_vol=qv_ok,
        source_code=np.ones((n_t, 3), dtype=np.int8),
    )
    panel_bad = SimpleNamespace(
        market="CRYPTO",
        session_epochs=ep_c,
        symbols=("BTCUSDT", "ALT1USDT", "ALT2USDT"),
        close_p=close_m,
        base_vol=bv_m,
        quote_vol=qv_bad,
        source_code=np.ones((n_t, 3), dtype=np.int8),
    )
    tg_ok = compute_crypto_causal_targets(panel_ok, history=252, minimum=63)
    assert bool(tg_ok["target_valid_mask"][71, 1]) and bool(tg_ok["target_valid_mask"][72, 1])
    fl = compute_crypto_causal_flags(panel_bad)
    tg = compute_crypto_causal_targets(panel_bad, history=252, minimum=63)
    # 8A-P0-1: qv=1e31 flips warmed-up targets [71, 1] & [72, 1] from True -> False!
    assert not bool(fl["traded_mask"][72, 1])
    assert not bool(tg["target_valid_mask"][71, 1])
    assert not bool(tg["target_valid_mask"][72, 1])
    # 7A-P0-3: quarantine_mask[64:67, 0] == [True, True, True]
    assert bool(np.all(tg["quarantine_mask"][64:67, 0]))
    # 8A-P1-2: vol_raw finite everywhere (NO +inf from bv=1e40 or qv/c=1e40!)
    assert not bool(fl["traded_mask"][10, 2])
    assert bool(np.all(np.isfinite(fl["vol_raw"])))
    assert float(fl["vol_raw"][10, 2]) == 0.0

    # 2. 8A-P0-2 + 9A-P2-1: warmed-up 140-session equity panel (>126 obs) proves +inf vol_raw
    #    flips warmed-up target_valid_mask[131, 0] & [132, 0] from True -> False!
    n_eq_t = 140
    eq_dates = [
        (dt.date(2023, 1, 2) + dt.timedelta(days=k)).isoformat()
        for k in range(220)
        if (dt.date(2023, 1, 2) + dt.timedelta(days=k)).weekday() < 5
    ][:n_eq_t]
    c_eq = np.resize(np.array([100.0, 102.0, 99.0, 103.0], dtype=np.float32), n_eq_t)[:, None]
    v_eq_ok = np.full((n_eq_t, 1), 1e5, dtype=np.float32)
    v_eq_inf = v_eq_ok.copy()
    v_eq_inf[132, 0] = np.inf
    out_ok = tmp_path / "panel_ok_vol"
    build_modern_panel_v14_from_arrays(
        market="US",
        out_dir=out_ok,
        session_dates=eq_dates,
        tickers=["INFV"],
        open_adj=c_eq,
        high_adj=c_eq,
        low_adj=c_eq,
        close_adj=c_eq,
        vol_adj=v_eq_ok,
        price_raw=c_eq,
        vol_raw=v_eq_ok,
        device="cpu",
    )
    tv_ok = np.load(out_ok / "target_valid_mask.npy")
    assert bool(tv_ok[131, 0]) and bool(tv_ok[132, 0])

    out_p = tmp_path / "panel_inf_vol"
    build_modern_panel_v14_from_arrays(
        market="US",
        out_dir=out_p,
        session_dates=eq_dates,
        tickers=["INFV"],
        open_adj=c_eq,
        high_adj=c_eq,
        low_adj=c_eq,
        close_adj=c_eq,
        vol_adj=v_eq_inf,
        price_raw=c_eq,
        vol_raw=v_eq_inf,
        device="cpu",
    )
    tr_s = np.load(out_p / "traded_mask.npy")
    tv_s = np.load(out_p / "target_valid_mask.npy")
    inv_s = np.load(out_p / "is_investable_liq.npy")
    vr_s = np.load(out_p / "vol_raw.npy")
    assert not bool(tr_s[132, 0])
    assert not bool(inv_s[132, 0])
    assert not bool(tv_s[131, 0]) and not bool(tv_s[132, 0])
    assert bool(np.all(np.isfinite(vr_s))) and float(vr_s[132, 0]) == 0.0


def test_pass8a_p0_merge_lock_market_horizon_sha_context_rollback_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7A-P0-1/2 + 8A-P0-3/4 + 2A-P1-3 + 8A-P1-1/10 + 5A-P0-2 CLI forwarding."""
    import contextlib
    import shutil
    from typing import Any

    import torch

    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel
    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from scripts import merge_crypto_into_v14 as m_mod
    from scripts.merge_crypto_into_v14 import (
        _flat_stream_merge_csr_block,
        _pin_block_equity_tickers_subset,
        _tickers_sha256,
        _validate_block_equity_tickers_subset,
        merge_crypto_into_market_v14,
        merge_crypto_into_modern_store,
    )

    def _mk_panel(mkt: str, ep: np.ndarray) -> UnifiedCryptoPanel:
        px = np.linspace(100.0, 120.0, int(ep.size), dtype=np.float64)[:, None]
        return UnifiedCryptoPanel(
            market=mkt,
            session_epochs=ep,
            symbols=("BTCUSDT",),
            open_p=px,
            high_p=px * 1.01,
            low_p=px * 0.99,
            close_p=px,
            base_vol=np.full((int(ep.size), 1), 1e4, dtype=np.float64),
            quote_vol=np.full((int(ep.size), 1), 1e6, dtype=np.float64),
            taker_buy_qv=np.full((int(ep.size), 1), 5e5, dtype=np.float64),
            rv_1h=np.full((int(ep.size), 1), 0.0004, dtype=np.float64),
            bpv_1h=np.full((int(ep.size), 1), 0.0003, dtype=np.float64),
            n_1h_bars=np.full((int(ep.size), 1), 24, dtype=np.int16),
            source_code=np.ones((int(ep.size), 1), dtype=np.int8),
            perp_close=px,
            perp_funding_24h=np.full((int(ep.size), 1), 0.0001, dtype=np.float64),
            prem_index_close=np.full((int(ep.size), 1), 0.0001, dtype=np.float64),
            oi_value=np.full((int(ep.size), 1), 2e7, dtype=np.float64),
            toptrader_ls_pos=np.ones((int(ep.size), 1), dtype=np.float64),
            taker_ls_vol_ratio=np.ones((int(ep.size), 1), dtype=np.float64),
            hourly_bars={"si": np.zeros(0, dtype=np.int64)},
            metadata={"um_perp_only_symbols": []},
        )

    # 1. 7A-P0-2: Missing store.meta["market"] MUST raise ValueError in both entrypoints!
    nomkt_root = tmp_path / "nomkt"
    (nomkt_root / "grid" / "US").mkdir(parents=True)
    (nomkt_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL"]))
    w0 = SessionStoreWriter(nomkt_root / "store" / "US" / "modern", chunk_rows=4, meta={})
    w0.append({"day_int": torch.tensor(19600), "asset_ids": torch.tensor([0])})
    w0.close()
    p_short = _mk_panel("US", np.array([19600, 19601], dtype=np.int64))
    with pytest.raises(ValueError, match="FM-8 market mismatch"):
        merge_crypto_into_market_v14(market="US", data_root=nomkt_root, panel=p_short)
    with pytest.raises(ValueError, match="FM-8 market mismatch"):
        merge_crypto_into_modern_store(
            nomkt_root / "store" / "US" / "modern",
            panel=p_short,
            base_tensors={"traded_mask": np.ones((2, 1), dtype=bool)},
            eq_tickers=["AAPL"],
            market="US",
        )

    # 2. 8A-P0-4: Block tickers_sha256 mismatch (reversed ["MSFT", "AAPL"] vs ["AAPL", "MSFT"])!
    b_rev = tmp_path / "rev_blk"
    ep2 = np.array([19600, 19601], dtype=np.int64)
    write_csr_feature_block(
        b_rev,
        indptr=np.array([0, 2, 4], dtype=np.int64),
        asset_ids=np.array([0, 1, 0, 1], dtype=np.int32),
        features=np.ones((4, 2), dtype=np.float32),
        mask=np.ones((4, 2), dtype=np.uint8),
        feature_names=("f0", "f1"),
        session_epochs=ep2,
        n_assets=2,
        bitpack_mask=False,
        allow_dead_columns=True,
        extra={"tickers_sha256": _tickers_sha256(["MSFT", "AAPL"])},
    )
    with pytest.raises(ValueError, match="tickers_sha256"):
        _validate_block_equity_tickers_subset(b_rev, ["AAPL", "MSFT"])
    with pytest.raises(ValueError, match="tickers_sha256"):
        _pin_block_equity_tickers_subset(b_rev, ["AAPL", "MSFT"])
    with pytest.raises(ValueError, match="tickers_sha256"):
        _flat_stream_merge_csr_block(
            b_rev,
            crypto_f=np.ones((2, 1, 2), dtype=np.float32),
            crypto_m=np.ones((2, 1, 2), dtype=np.uint8),
            eq_tickers=["AAPL", "MSFT"],
            crypto_symbols=["BTCUSDT"],
            crypto_session_epochs=ep2,
        )

    # 3. 8A-P0-3 (Mon->Wed label mismatch) + 8A-P1-1 (distinct context vs high_snr_context) +
    #    2A-P1-3 (undeclared tickers_subset.json restored on rollback) +
    #    7A-P0-1 (unified lock key) + 8A-P1-10 (orphan chunk dir reclaimed on retry!)
    root = tmp_path / "full_8a"
    gdir = root / "grid" / "US"
    gdir.mkdir(parents=True)
    store_ep = np.array([19600, 19601, 19602], dtype=np.int64)  # Mon, Tue, Wed
    panel_ep = np.array([19600, 19602], dtype=np.int64)  # Mon, Wed (skips Tue!)
    np.save(gdir / "session_epochs.npy", store_ep)
    (gdir / "tickers.json").write_text(json.dumps(["AAPL", "MSFT"]))
    w_m = SessionStoreWriter(
        root / "store" / "US" / "modern",
        chunk_rows=100,
        dedup_broadcast=True,
        meta={"market": "US"},
    )
    for d in store_ep.tolist():
        w_m.append(
            {
                "day_int": torch.tensor(int(d), dtype=torch.int64),
                "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                "prices": torch.ones((2, 24), dtype=torch.float32),
                "fundamentals": torch.ones((2, 19), dtype=torch.float32),
                "macro": torch.ones((2, 18), dtype=torch.float32),
                "news": torch.zeros((2, 8), dtype=torch.float32),
                "charts": torch.ones((2, 16), dtype=torch.float32),
                "physics_v4": torch.ones((2, 80), dtype=torch.float32),
                "exposures": torch.ones((2, 4), dtype=torch.float32),
                "rmt_loadings": torch.ones((2, 5), dtype=torch.float32),
                # 8A-P1-1: Distinct broadcast values in context (7.0) vs high_snr_context (3.0)!
                "context": torch.full((2, 8), 7.0, dtype=torch.float32),
                "high_snr_context": torch.full((2, 8), 3.0, dtype=torch.float32),
                "modality_mask": torch.ones((2, 5), dtype=torch.float32),
                "modality_age": torch.zeros((2, 5), dtype=torch.float32),
                "target_returns": torch.zeros((2, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((2, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((2,), dtype=torch.bool),
                "is_investable_liq": torch.ones((2,), dtype=torch.bool),
                "realized_vol": torch.full((2,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((2,), 1e7, dtype=torch.float32),
                "price_raw": torch.full((2,), 100.0, dtype=torch.float32),
                "vol_raw": torch.full((2,), 1e5, dtype=torch.float32),
                "dollar_vol_raw": torch.full((2,), 1e7, dtype=torch.float32),
                "is_microcap_spike_flag": torch.zeros((2,), dtype=torch.bool),
            }
        )
    w_m.close()
    w_c = SessionStoreWriter(root / "store" / "US" / "century", chunk_rows=2)
    w_c.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0, 1])})
    w_c.close()
    qm_dir = root / "blocks" / "US" / "quantmind_v2"
    write_csr_feature_block(
        qm_dir,
        indptr=np.array([0, 2, 4, 6], dtype=np.int64),
        asset_ids=np.array([0, 1, 0, 1, 0, 1], dtype=np.int32),
        features=np.ones((6, 2), dtype=np.float32),
        mask=np.ones((6, 2), dtype=np.uint8),
        feature_names=("f0", "f1"),
        session_epochs=store_ep,
        n_assets=2,
        bitpack_mask=False,
        allow_dead_columns=True,
        extra={"tickers_sha256": _tickers_sha256(["AAPL", "MSFT"])},
    )
    # 2A-P1-3: Undeclared pre-existing tickers_subset.json sentinel MUST survive late rollback!
    undecl_sub = qm_dir / "tickers_subset.json"
    undecl_bytes = b'["PREEXISTING_SENTINEL"]'
    undecl_sub.write_bytes(undecl_bytes)

    panel_gap = _mk_panel("US", panel_ep)
    orig_replace = m_mod.os.replace

    def _fail_modern_man(src: Path | str, dst: Path | str) -> None:
        if str(dst).endswith("store/US/modern/manifest.json"):
            raise OSError("boom after pinning block")
        orig_replace(src, dst)

    monkeypatch.setattr(m_mod.os, "replace", _fail_modern_man)
    with pytest.raises(OSError, match="boom after pinning block"):
        merge_crypto_into_market_v14(
            market="US",
            data_root=root,
            panel=panel_gap,
            csr_mode="overlay",
            allow_dead_on_derivs=True,
        )
    monkeypatch.setattr(m_mod.os, "replace", orig_replace)
    assert undecl_sub.read_bytes() == undecl_bytes

    # 7A-P0-1: Verify BOTH market & direct-store entrypoints lock the exact same lockfile!
    locks_seen: list[tuple[Path, str]] = []
    orig_lock = m_mod._exclusive_merge_lock

    @contextlib.contextmanager
    def _spy_lock(tdir: Path, scope: str):
        locks_seen.append((tdir.resolve(), scope))
        with orig_lock(tdir, scope):
            yield

    monkeypatch.setattr(m_mod, "_exclusive_merge_lock", _spy_lock)
    # Run clean merge + verify 8A-P0-3 (Mon->Wed return quarantined!) + 8A-P1-1 (context != hsnr)
    orig_compute = m_mod.compute_crypto_base_tensors

    def _compute_with_valid_mon(panel: UnifiedCryptoPanel, **kw: Any) -> dict[str, np.ndarray]:
        b = orig_compute(panel, **kw)
        b["target_y"][0, 0] = 0.20  # 2-session Mon->Wed return
        b["target_valid_mask"][0, 0] = True
        return b

    pre_merge_man_bytes = (root / "store" / "US" / "modern" / "manifest.json").read_bytes()
    monkeypatch.setattr(m_mod, "compute_crypto_base_tensors", _compute_with_valid_mon)
    merge_crypto_into_market_v14(
        market="US", data_root=root, panel=panel_gap, csr_mode="overlay", allow_dead_on_derivs=True
    )
    monkeypatch.setattr(m_mod, "compute_crypto_base_tensors", orig_compute)
    # Also call direct store entrypoint (fails idempotency AFTER acquiring lock!) to capture its key
    with pytest.raises(RuntimeError, match="already crypto-merged"):
        merge_crypto_into_modern_store(
            root / "store" / "US" / "modern",
            panel=panel_gap,
            base_tensors={"traded_mask": np.ones((2, 1), dtype=bool)},
            eq_tickers=["AAPL", "MSFT"],
            market="US",
        )
    monkeypatch.setattr(m_mod, "_exclusive_merge_lock", orig_lock)
    assert len(locks_seen) == 2 and locks_seen[0] == locks_seen[1]

    st_after = SessionStore(root / "store" / "US" / "modern")
    s0 = st_after.get(0)
    # 8A-P0-3: Crypto row on Mon (idx 2) MUST have target_valid_mask=False & target_returns=0!
    assert bool(s0["is_crypto"][2])
    assert not bool(s0["target_valid_mask"][2])
    assert float(s0["target_returns"][2, 0]) == 0.0
    assert float(s0["horizon_mask"][2, 0]) == 0.0
    # 8A-P1-1: Crypto row preserves ALL 8 broadcast cols of context (7.0) & high_snr_context (3.0)!
    assert bool(torch.all(s0["context"][2, :] == 7.0))
    assert bool(torch.all(s0["high_snr_context"][2, :] == 3.0))

    # 8A-P1-10: Interrupted market merge AFTER unified tickers.json publication (BTC already in
    # grid/US/tickers.json while modern/manifest.json is still unmerged!) recovers cleanly via
    # ordinary `merge_crypto_into_market_v14(...)` retry without manual grid reset!
    mod_man = json.loads((root / "store" / "US" / "modern" / "manifest.json").read_text())
    gen_name = mod_man["chunks"][0]["dir"]
    orphan_root = tmp_path / "orphan_retry"
    shutil.copytree(root, orphan_root)
    or_mod = orphan_root / "store" / "US" / "modern"
    # Restore ONLY pre-merge modern manifest, leaving BOTH orphan chunk AND unified tickers.json!
    (or_mod / "manifest.json").write_bytes(pre_merge_man_bytes)
    assert (or_mod / gen_name).is_dir()
    assert json.loads((orphan_root / "grid" / "US" / "tickers.json").read_text()) == [
        "AAPL",
        "MSFT",
        "BTCUSDT",
    ]
    merge_crypto_into_market_v14(
        market="US",
        data_root=orphan_root,
        panel=panel_gap,
        csr_mode="overlay",
        allow_dead_on_derivs=True,
    )
    assert (or_mod / gen_name).is_dir()
    assert json.loads((or_mod / "manifest.json").read_text())["meta"]["crypto_unified_merged"]


def test_pass8a_p0_5a_p02_cli_forwards_missing_v11_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5A-P0-2: merge_crypto_into_v14 CLI forwards absent v11_manifest path for sibling parquet."""
    from typing import Any

    from scripts import merge_crypto_into_v14 as m_mod

    root = tmp_path / "cli_root"
    (root / "grid" / "US").mkdir(parents=True)
    np.save(root / "grid" / "US" / "session_epochs.npy", np.array([19600], dtype=np.int64))
    (root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL"]))
    absent_man = tmp_path / "v11_dir" / "CRYPTO_MANIFEST.json"
    seen_kwargs: dict[str, Any] = {}

    def _fake_load(*args: Any, **kwargs: Any) -> Any:
        seen_kwargs.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(m_mod, "load_unified_crypto_panel", _fake_load)
    with pytest.raises(SystemExit):
        m_mod.main(
            [
                "--market",
                "US",
                "--data-root",
                str(root),
                "--v11-manifest",
                str(absent_man),
                "--dry-run",
            ]
        )
    assert seen_kwargs["v11_manifest_path"] == absent_man


def test_pass8a_mt15_types_indiff_corp_horizon_fredholm_closures(tmp_path: Path) -> None:
    """8A-P0-5 + 8A-P1-3/4/5/6/7/8/9 + 7A-P1-1: all contract-layer closures verified."""
    import decimal
    import struct
    from dataclasses import replace

    import torch

    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.v15.contracts.horizon_labels import resolve_weekly_h7d_exit_session_idx
    from mars_titan.v15.contracts.types import (
        INT64_MAX,
        INT64_MIN,
        LiquidityOrigin,
    )

    # 1. 8A-P0-5: Embedded scalar avail > ticket decision raises ValueError;
    #    verify_integrity_and_freshness rejects now_ts_ns < decision_ts_ns!
    t_gold = build_golden_v1_ticket()
    dec = t_gold.decision_ts_ns
    future_sc = TypedScalarField(
        asset_uid=t_gold.asset_uid,
        market_id=t_gold.market_id,
        horizon_id=t_gold.horizon_id,
        scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
        return_kind=t_gold.return_kind,
        execution_clock=t_gold.execution_clock,
        quantile_level_ppm=-1,
        decision_ts_ns=dec + 1_000_000_000,
        vintage_and_arrival_ts_ns=(dec + 1_000_000_000, dec + 1_000_000_000),
        label_window_ns=(
            dec + 2_000_000_000,
            dec + 3_000_000_000,
            dec + 4_000_000_000,
        ),
        expires_at_ts_ns=dec + 5_000_000_000,
        tool_provenance=ToolProvenance(
            tool_impl_id="carbon_T11_woodbury_eigen_v1",
            tool_version="1.0.0",
            code_sha256_prefix="deadbeef",
        ),
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=0.01,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    with pytest.raises(ValueError, match="8A-P0-5"):
        replace(t_gold, typed_scalars=(future_sc,))

    key = bytes(range(32))
    sig = t_gold.sign_hmac(key)
    v_early = t_gold.verify_integrity_and_freshness(
        now_ts_ns=dec - 1,
        live_primary_quote_seq_no=t_gold.quote_seq_primary,
        live_hedge_quote_seq_no=t_gold.quote_seq_hedge_opt,
        signature=sig,
        verifier_key_ring={t_gold.key_id: key},
    )
    assert not v_early.ok and v_early.reason == "VERIFICATION_PRECEDES_DECISION"

    # 2. 8A-P1-8: Crafted 0x000F with n_scalars=0xFFFFFFFF rejected fast without OOM!
    raw_gold = bytearray(t_gold.encode())
    # Locate tag 0x000F (top-level scalar array) and patch count to 0xFFFFFFFF
    pos = MT15_HEADER_BYTES
    while pos < len(raw_gold):
        tag_id, blen = struct.unpack_from("<HI", raw_gold, pos)
        if tag_id == 0x000F:
            struct.pack_into("<I", raw_gold, pos + 6 + 6, 0xFFFFFFFF)
            break
        pos += 6 + blen
    with pytest.raises(MT15DecodeError, match="exceeds wire capacity"):
        decode_mt15_ticket(bytes(raw_gold))

    # 3. 8A-P1-9: DataVintage rejects non-enum data_mode="0" with TypeError!
    with pytest.raises(TypeError, match="data_mode"):
        DataVintage(
            period_end_ts_ns=dec - 10,
            public_available_ts_ns=dec - 5,
            historical_arrival_ts_ns=dec - 2,
            retrieved_at_ts_ns=dec,
            decision_cutoff_ts_ns=dec,
            ts_precision=next(iter(TimestampPrecision)),
            data_mode="0",  # type: ignore[arg-type]
            revision_seq=0,
            edition_sha256="a" * 64,
            source_ledger_sha256="b" * 64,
        )

    # 4. 8A-P1-5: r_hat_cons_long=-1.0 (total loss -> p_indiff_long=0.0) does NOT ZeroDivisionError!
    ib_inp = IndifferenceBoundsInput(
        base_currency_id=840,
        primary_currency_id=840,
        primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
        return_kind=ReturnKind.RAW_SIMPLE,
        p_mid_primary=100.0,
        p_ask_primary=100.05,
        p_bid_primary=99.95,
        r_hat_cons_long=-1.0,
        r_hat_cons_short=-1.0,
        fx_mode=FxMode.FX_HEDGED_FROZEN,
        raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
        fx_in_primary=1.0,
        fx_out_scen_primary=1.0,
        contract_mult_primary=1.0,
        c_entry_spread_primary=0.0005,
        c_exit_spread_primary=0.0005,
        c_exit_impact_primary=0.0,
        c_fixed_fee_primary=0.0001,
        fx_hedge_cost_primary=0.0,
        stock_borrow_rate_primary_annual=0.01,
        holding_years=1.0 / 252.0,
        delta_hurdle=0.001,
        reference_notional_base=10_000.0,
        liquidity_origin_primary=LiquidityOrigin.REAL_DOLLAR_VOL,
        adv_base_primary=1e7,
        sigma_daily_primary=0.02,
        y_impact_primary=0.5,
        eta_quad_primary=0.0,
        phi_max_primary=0.05,
        q_book_cap=1e6,
        q_risk_cap=1e6,
    )
    ib_res = compute_indifference_bounds(ib_inp)
    assert ib_res.p_indiff_long == 0.0 and not ib_res.long_viable
    assert ib_res.p_indiff_short == 0.0 and not ib_res.short_viable
    assert ib_res.side == 0
    assert ib_res.equilibrium_residual_long == 0.0
    assert ib_res.equilibrium_residual_short == 0.0
    # 8A-P1-5: Selected side cleanly converts to IndifferenceWirePayload without ValueError!
    wire_ib = IndifferenceWirePayload.from_bounds_result(ib_res, side=ib_res.side)
    assert wire_ib.side == 0 and wire_ib.p_indiff_long == 0.0 and wire_ib.p_indiff_short == 0.0

    # 5. 8A-P1-6: Large cash preserves exact 1 femto-unit under default ambient prec=28!
    with decimal.localcontext() as ctx:
        ctx.prec = 28
        led = CorporateActionLedgerV15(initial_cash="1000000000000000.000000000000001")
        assert led.cash_femto == 10**30 + 1

    # 6. 8A-P1-7: audit_v14_us_modern_stale_closes_readonly supports __bcast.npy & computes after!
    st_root = tmp_path / "stale_bcast"
    (st_root / "grid" / "US").mkdir(parents=True)
    (st_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["DELISTED", "ALIVE"]))
    ws = SessionStoreWriter(
        st_root / "store" / "US" / "modern",
        chunk_rows=100,
        dedup_broadcast=True,
        meta={"market": "US", "splits_meta": {"n_equity_tickers": 2}},
    )
    for si_d in range(25):
        aids_t = torch.tensor([0, 1] if si_d == 0 else [1], dtype=torch.int64)
        n_r = int(aids_t.numel())
        ws.append(
            {
                "day_int": torch.tensor(19500 + si_d, dtype=torch.int64),
                "asset_ids": aids_t,
                "target_valid_mask": torch.ones((n_r,), dtype=torch.bool),
                "target_returns": torch.full((n_r, 6), 0.05, dtype=torch.float32),
            }
        )
    ws.close()
    rep_sc = audit_v14_us_modern_stale_closes_readonly(st_root, exit_margin_sessions=20)
    assert rep_sc.n_stale_fabricated_before == 1 and rep_sc.n_stale_fabricated_after == 0
    assert rep_sc.n_stale_fabricated_strict_before == 1
    assert rep_sc.n_stale_fabricated_strict_after == 0

    # 7. 7A-P1-1: Overflow-free INT64_MIN..INT64_MAX monotonicity + calendar epoch SHA validation!
    assert resolve_weekly_h7d_exit_session_idx([INT64_MIN, INT64_MAX], 0) == 1
    ep_us = np.arange(15000, 19723, dtype=np.int64)
    cal_us = build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ)
    tr_ok = np.ones((ep_us.size, 1), dtype=bool)
    with pytest.raises(ValueError, match="session_epochs_sha256"):
        evaluate_per_asset_h1y_maturity(
            cal_us, ep_us - 1, tr_ok, allow_theoretical_survivor_clock=True
        )

    # 8. 8A-P1-3: Non-zero duals on absent (±inf) bounds register in complementarity residual!
    prob_unc = FredholmProblem(
        mu_hat=np.array([[0.02, -0.02]]),
        sigma=np.eye(2)[None, :, :],
        lambda_risk=1.0,
        w0=np.zeros(2),
        u_min=np.array([[-np.inf, -np.inf]]),
        u_max=np.array([[np.inf, np.inf]]),
        enforce_neutrality=True,
    )
    sol_unc = solve_fredholm_joint_kkt(prob_unc)
    assert sol_unc.duals is not None
    bad_duals = replace(sol_unc.duals, lam_u_lo=np.array([[0.5, 0.0]]), eta_cvar=np.array([0.25]))
    res_bad = verify_kkt_residuals(prob_unc, sol_unc.W, sol_unc.U, bad_duals)
    assert res_bad.complementarity >= 0.5

    # 9. 8A-P1-4: Exact Fraction trapped-inventory precheck avoids FP64 catastrophic cancellation!
    prob_cancel = FredholmProblem(
        mu_hat=np.array([[0.0, 0.0, 0.0]]),
        sigma=np.eye(3)[None, :, :],
        lambda_risk=1.0,
        w0=np.array([2.0**53, 1.0, -(2.0**53)]),
        u_min=np.array([[0.0, -1.0, 0.0]]),
        u_max=np.array([[0.0, -1.0, 0.0]]),
        enforce_neutrality=True,
    )
    sol_cancel = solve_fredholm_joint_kkt(prob_cancel)
    assert sol_cancel.status != FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    whole_exp=st.integers(min_value=10, max_value=18),
    femto_lsb=st.integers(min_value=1, max_value=999),
    fake_dual=st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_8a_femto_precision_and_absent_bound_duals(
    whole_exp: int,
    femto_lsb: int,
    fake_dual: float,
) -> None:
    """#1694 + 8A-P1-6 + 8A-P1-3: exact femto-LSB preservation & absent-bound dual detection."""
    import decimal
    from dataclasses import replace

    from mars_titan.v15.contracts.types import CASH_FEMTO_SCALE

    s_val = f"{10**whole_exp}.{femto_lsb:015d}"
    with decimal.localcontext() as ctx:
        ctx.prec = 28
        led = CorporateActionLedgerV15(initial_cash=s_val)
        assert led.cash_femto == (10**whole_exp) * CASH_FEMTO_SCALE + femto_lsb

    prob = FredholmProblem(
        mu_hat=np.array([[0.01, -0.01]]),
        sigma=np.eye(2)[None, :, :],
        lambda_risk=1.0,
        w0=np.zeros(2),
        u_min=np.array([[-np.inf, -np.inf]]),
        u_max=np.array([[np.inf, np.inf]]),
        enforce_neutrality=True,
    )
    sol = solve_fredholm_joint_kkt(prob)
    assert sol.duals is not None
    bad_d = replace(sol.duals, lam_u_hi=np.array([[fake_dual, 0.0]]))
    res = verify_kkt_residuals(prob, sol.W, sol.U, bad_d)
    assert res.complementarity >= fake_dual - 1e-12


# ===========================================================================
# 17. Codex GPT-6.2 Astra Max Pass 9A-1 — ALL 35 Closures + #1694 Hypothesis
# ===========================================================================


def test_pass9a_p0_persisted_cape_p02_auditor_and_market_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5A-P0-1 persisted CAPE, P0-2 unreadable/pure-BTC, 5A-P0-2 sibling, 6A-P0-1, 7A-P0-1/2."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from mars_titan.data.dataset_v13 import (
        _detect_shifted_asset_id_remap,
        _StrictPitCenturyShillerZeroer,
        iter_continuous_century_sessions,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from scripts import merge_crypto_into_v14 as m_mod
    from scripts.merge_crypto_into_v14 import _arrays_bit_equal, _exclusive_merge_lock

    # 1. 5A-P0-1: Persisted strict_pit=False century session (phys_dim=16, CAPE in col 13) ->
    #    _StrictPitCenturyShillerZeroer MUST zero macro[:,0], context[:,0], AND physics_v4[:,13]!
    n_a = 18
    x_mat = np.zeros((n_a, 10), dtype=np.float32)
    x_mat[:, 7] = 4.25
    payload = {
        "market": "US",
        "shiller_cape_strict_pit_eligible": False,
        "sessions": [
            {
                "date": "1950-01-03",
                "day_int": -7303,
                "x": x_mat,
                "y": np.full(n_a, 0.01, dtype=np.float32),
                "assets": [f"T{i:03d}" for i in range(n_a)],
            }
        ],
    }
    first_mod = {
        "day_int": torch.tensor(11000, dtype=torch.int64),
        "modality_mask": torch.ones((1, 5), dtype=torch.bool),
        "context": torch.zeros((1, 8), dtype=torch.float32),
        "high_snr_context": torch.zeros((1, 8), dtype=torch.float32),
    }
    dims16 = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 4,
        "news_dim": 4,
        "charts_dim": 4,
        "physics_dim": 16,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 4,
    }
    persisted = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims16,
            modern_tickers=["AAPL"],
            first_modern_session=first_mod,
            daily_v9_dims=(10, 0),
            daily_v9_regime_names=None,
            strict_pit=False,
        )
    )[0]
    assert float(persisted["physics_v4"][0, 13]) == 4.25
    zeroed = _StrictPitCenturyShillerZeroer(century_max_day=0)(persisted)
    assert float(zeroed["macro"][:, 0].abs().max()) == 0.0
    assert float(zeroed["context"][:, 0].abs().max()) == 0.0
    assert float(zeroed["physics_v4"][:, 13].abs().max()) == 0.0

    # 2. P0-2: Unreadable manifest AND pure-BTC observed rows on mixed [AAPL, BTC] grid fail closed!
    p02_root = tmp_path / "p02_9a"
    (p02_root / "grid" / "US").mkdir(parents=True)
    (p02_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
    mod_p = p02_root / "store" / "US" / "modern"
    w = SessionStoreWriter(mod_p, chunk_rows=10, meta={"market": "US"})
    w.append(
        {
            "day_int": torch.tensor(19600, dtype=torch.int64),
            "asset_ids": torch.tensor([0], dtype=torch.int64),
            "is_crypto": torch.tensor([True], dtype=torch.bool),
        }
    )
    w.close()
    _, _, _, has_unc_btc = _detect_shifted_asset_id_remap(p02_root, "US", 2)
    assert has_unc_btc is True
    (mod_p / "manifest.json").write_text("{corrupt_json", encoding="utf-8")
    _, _, _, has_unc_corrupt = _detect_shifted_asset_id_remap(p02_root, "US", 2)
    assert has_unc_corrupt is True

    # 3. 5A-P0-2: Auditor discovers sibling v11_crypto_daily_pre2024.parquet even when BOTH
    #    explicit daily parquet AND manifest JSON are absent!
    aud_root = tmp_path / "aud_5a_p02"
    (aud_root / "grid" / "US").mkdir(parents=True)
    (aud_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "MANSPOTUSDT"]))
    wc = SessionStoreWriter(aud_root / "store" / "US" / "century", chunk_rows=10)
    wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
    wc.close()
    wm = SessionStoreWriter(
        aud_root / "store" / "US" / "modern",
        chunk_rows=10,
        meta={
            "market": "US",
            "splits_meta": {
                "n_equity_tickers": 1,
                "n_crypto_tickers": 1,
                "crypto_id_offset": 1,
                "dense_grid_slots_aligned": True,
            },
        },
    )
    wm.append(
        {
            "day_int": torch.tensor(19600),
            "asset_ids": torch.tensor([0, 1]),
            "is_crypto": torch.tensor([False, True]),
        }
    )
    wm.close()
    bv_d = tmp_path / "bv_5a"
    bv_d.mkdir()
    pq.write_table(pa.table({"symbol": ["OTHERUSDT"]}), bv_d / "spot_klines_1h_pre2024.parquet")
    pq.write_table(pa.table({"symbol": ["MANSPOTUSDT"]}), bv_d / "um_klines_1h_pre2024.parquet")
    v11_dir = tmp_path / "v11_sib"
    v11_dir.mkdir()
    pq.write_table(
        pa.table({"symbol": ["MANSPOTUSDT"]}), v11_dir / "v11_crypto_daily_pre2024.parquet"
    )
    rep_sib = audit_v14_century_crypto_collisions(
        aud_root,
        market="US",
        binance_vision_dir=bv_d,
        v11_manifest_path=v11_dir / "MISSING_MANIFEST.json",
        v11_crypto_daily_path=v11_dir / "MISSING_EXPLICIT.parquet",
    )
    # Independent V8/spec golden check: MANSPOTUSDT classified as CRYPTO_SPOT (0x0febb195ba53404a)!
    assert 0x0FEBB195BA53404A in set(rep_sib.crypto_uid_map.values())

    # 4. 6A-P0-1: Dense (1,1,1) rejects is_crypto=True with asset_id=0; missing century asset_ids!
    wm_bad = SessionStoreWriter(
        aud_root / "store" / "US" / "modern_bad",
        chunk_rows=10,
        meta={
            "market": "US",
            "splits_meta": {
                "n_equity_tickers": 1,
                "n_crypto_tickers": 1,
                "crypto_id_offset": 1,
                "dense_grid_slots_aligned": True,
            },
        },
    )
    wm_bad.append(
        {
            "day_int": torch.tensor(19600),
            "asset_ids": torch.tensor([0]),
            "is_crypto": torch.tensor([True]),
        }
    )
    wm_bad.close()
    bad_root = tmp_path / "bad_dense_root"
    (bad_root / "grid" / "US").mkdir(parents=True)
    (bad_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
    import shutil

    shutil.copytree(aud_root / "store" / "US" / "century", bad_root / "store" / "US" / "century")
    shutil.copytree(aud_root / "store" / "US" / "modern_bad", bad_root / "store" / "US" / "modern")
    with pytest.raises(ValueError, match="equity prefix"):
        audit_v14_century_crypto_collisions(
            bad_root, market="US", allow_missing_binance_sources=True
        )
    # Non-empty century chunk missing asset_ids key raises ValueError!
    cen_man_p = bad_root / "store" / "US" / "century" / "manifest.json"
    cman = json.loads(cen_man_p.read_text())
    del cman["chunks"][0]["keys"]["asset_ids"]
    cen_man_p.write_text(json.dumps(cman))
    with pytest.raises(ValueError, match="non-empty century chunk"):
        audit_v14_century_crypto_collisions(
            bad_root, market="US", allow_missing_binance_sources=True
        )

    # 5. 7A-P0-1 (TMPDIR-independent lock) + 7A-P0-2 (whitespace market rejected) + 9A-P2-2 (-0.0)
    t_store = tmp_path / "lock_store" / "modern"
    t_store.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp_a"))
    with _exclusive_merge_lock(t_store, "modern_store"):
        lock_a = t_store.parent / ".modern.modern_store.v15_merge.lock"
        assert lock_a.is_file()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp_b"))
    with _exclusive_merge_lock(t_store, "modern_store"):
        assert lock_a.is_file()
    assert not _arrays_bit_equal(
        np.array([0.0], dtype=np.float32), np.array([-0.0], dtype=np.float32)
    )
    with pytest.raises(ValueError, match="FM-8 invalid"):
        m_mod._validate_exact_fm8_market(" US ", "target market")


def test_pass9a_p0_equity_disk_stitch_parity_crypto_vol_and_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8A-P0-2 + 9A-P0-2 + 9A-P0-3 + 9A-P1-5 + 8A-P0-3 + 9A-P0-4 + 9A-P1-6."""
    from types import SimpleNamespace
    from typing import Any

    import pyarrow as pa
    import pyarrow.parquet as pq

    from mars_titan.data.crypto_unified_v14 import (
        UnifiedCryptoPanel,
        compute_crypto_base_tensors,
        compute_crypto_causal_flags,
        compute_crypto_causal_targets,
    )
    from mars_titan.data.us_delisted_parity_v14 import stitch_us_delisted_panel
    from scripts import build_modern_panel_v14 as bmp_mod

    # 1. 8A-P0-2 (+inf vol) + 9A-P0-2 (causal WIKI/Dolt stitch) + 9A-P1-5 (0% pass fails parity!)
    dates_d = [f"2018-01-{d:02d}" for d in range(2, 12)]
    ext_dir = tmp_path / "ext_v13"
    (ext_dir / "derived").mkdir(parents=True)
    # WIKI has ONLY days 5..9 (future overlap relative to days 0..4!), plus one +inf volume cell!
    wiki_rows = {
        "symbol": ["ZABC"] * 5,
        "date": dates_d[5:],
        "split_ratio": [1.0] * 5,
        "adj_open": [100.0] * 5,
        "adj_high": [100.0] * 5,
        "adj_low": [100.0] * 5,
        "adj_close": [100.0] * 5,
        "adj_volume": [1000.0] * 5,
        "close": [0.75] * 5,
        "volume": [np.inf, 1000.0, 1000.0, 1000.0, 1000.0],
        "ex_dividend": [0.0] * 5,
    }
    dolt_rows = {
        "symbol": ["ZABC"] * 10,
        "date": dates_d,
        "open": [100.0] * 10,
        "high": [100.0] * 10,
        "low": [100.0] * 10,
        "close": [100.0] * 10,
        "volume": [1000.0] * 10,
    }
    pq.write_table(pa.table(wiki_rows), ext_dir / "derived" / "wiki_prices.parquet")
    pq.write_table(pa.table(dolt_rows), ext_dir / "derived" / "dolt_ohlcv_pre2024.parquet")
    r_a = stitch_us_delisted_panel(
        ext_dir, session_dates=dates_d, existing_tickers=[], min_obs_days=3
    )
    # 8A-P0-2: +inf volume on day 5 clamped to 0.0 (NEVER 3.4e38!)
    assert float(r_a["vol_raw"][5, 0]) == 0.0
    early_close_a = float(r_a["close_adj"][0, 0])

    # Mutate FUTURE WIKI overlap from 100 -> 120: earlier Dolt fill at day 0 MUST stay 100.0!
    wiki_rows["adj_close"] = [120.0] * 5
    pq.write_table(pa.table(wiki_rows), ext_dir / "derived" / "wiki_prices.parquet")
    r_b = stitch_us_delisted_panel(
        ext_dir, session_dates=dates_d, existing_tickers=[], min_obs_days=3
    )
    assert float(r_b["close_adj"][0, 0]) == early_close_a == 100.0

    # 9A-P1-5: 100% failing overlap (corr < 0.90) MUST raise ValueError (never skip gate!)
    n_ov = 110
    ov_dates = [(dt.date(2019, 1, 2) + dt.timedelta(days=k)).isoformat() for k in range(n_ov)]
    rng = np.random.default_rng(99)
    dolt_ov_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n_ov)))
    ref_ov_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n_ov)))  # uncorrelated!
    ext_fail = tmp_path / "ext_fail"
    (ext_fail / "derived").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "symbol": ["AAPL"] * n_ov,
                "date": ov_dates,
                "open": dolt_ov_c,
                "high": dolt_ov_c,
                "low": dolt_ov_c,
                "close": dolt_ov_c,
                "volume": np.full(n_ov, 1e5),
            }
        ),
        ext_fail / "derived" / "dolt_ohlcv_pre2024.parquet",
    )
    with pytest.raises(ValueError, match="parity gate FAILED"):
        stitch_us_delisted_panel(
            ext_fail,
            session_dates=ov_dates,
            existing_tickers=["AAPL"],
            existing_close_adj=ref_ov_c[:, None].astype(np.float32),
            min_obs_days=50,
        )

    # 1b. 9A-P0-3 (full 128-ticker calendar union includes Tue traded only by odd tickers)
    #     + 8A-P0-2 (base parquet +inf volume clamped to 0.0, never FLT_MAX!)
    mat_r = tmp_path / "mat_9a_p03"
    prep_us = mat_r / "prepared-v3.1" / "prepared" / "US"
    (mat_r / "encoded-history-v3.1" / "samples" / "US").mkdir(parents=True)
    for j in range(128):
        tdir = prep_us / f"T{j:03d}"
        tdir.mkdir(parents=True)
        sess_j = (
            ["2023-05-01", "2023-05-03"]
            if (j % 2 == 0)
            else [
                "2023-05-01",
                "2023-05-02",
                "2023-05-03",
            ]
        )
        vols_j = [np.inf if (j == 0 and k == 0) else 1000.0 for k in range(len(sess_j))]
        pq.write_table(
            pa.table(
                {
                    "session": sess_j,
                    "open": [10.0] * len(sess_j),
                    "high": [10.5] * len(sess_j),
                    "low": [9.5] * len(sess_j),
                    "close": [10.0] * len(sess_j),
                    "volume": vols_j,
                }
            ),
            tdir / "prices.parquet",
        )
    captured: dict[str, Any] = {}

    def _capture_arrays(**kw: Any) -> dict[str, Any]:
        captured["session_dates"] = list(kw["session_dates"])
        captured["vol_adj_00"] = float(kw["vol_adj"][0, 0])
        return {"ok": True}

    monkeypatch.setattr(bmp_mod, "build_modern_panel_v14_from_arrays", _capture_arrays)
    bmp_mod.build_modern_panel_v14_from_disk(
        "US", mat_root=mat_r, out_dir=tmp_path / "out_p03", max_workers=4
    )
    assert captured["session_dates"] == ["2023-05-01", "2023-05-02", "2023-05-03"]
    assert captured["vol_adj_00"] == 0.0

    # 2. 8A-P0-3 (62 genuine returns + Mon->Wed gap must NOT certify Wed->Thu!)
    #    + 9A-P0-4 (base_vol=0 rejected) + 9A-P1-6 (1e-15..2e-15 coins get real vol > 0.005!)
    ep_gap = np.concatenate(
        [
            np.arange(19000, 19063, dtype=np.int64),  # 62 consecutive 1-day intervals (0..62)
            np.array([19065, 19066], dtype=np.int64),  # Gap 19062->19065 (63) then 19065->19066
        ]
    )
    n_g = ep_gap.size
    c_btc = np.linspace(100.0, 140.0, n_g, dtype=np.float64)[:, None]
    panel_g = SimpleNamespace(
        market="CRYPTO",
        session_epochs=ep_gap,
        symbols=("BTCUSDT",),
        close_p=c_btc,
        base_vol=np.full((n_g, 1), 1e4, dtype=np.float64),
        quote_vol=np.full((n_g, 1), 1e6, dtype=np.float64),
        source_code=np.ones((n_g, 1), dtype=np.int8),
    )
    tg_g = compute_crypto_causal_targets(panel_g, history=252, minimum=63)
    assert bool(tg_g["quarantine_mask"][62, 0])
    assert not bool(tg_g["target_valid_mask"][63, 0])  # Only 62 valid prior obs, NOT 63!

    # 9A-P0-4: base_vol == 0.0 MUST be rejected as NOT traded (matching fredholm_kkt vol_raw > 0)
    panel_zv = SimpleNamespace(
        market="CRYPTO",
        session_epochs=np.arange(19000, 19003, dtype=np.int64),
        symbols=("BTCUSDT",),
        close_p=np.array([[100.0], [125.0], [130.0]]),
        base_vol=np.array([[10.0], [0.0], [10.0]]),
        quote_vol=np.full((3, 1), 1e6),
        source_code=np.ones((3, 1), dtype=np.int8),
    )
    assert not bool(compute_crypto_causal_flags(panel_zv)["traded_mask"][1, 0])

    # 9A-P1-6: Low-priced coin alternating 1e-15 <-> 2e-15 gets real volatility > 0.005!
    n_lp = 30
    c_lp = np.resize(np.array([1e-15, 2e-15], dtype=np.float64), n_lp)[:, None]
    panel_lp = UnifiedCryptoPanel(
        market="CRYPTO",
        session_epochs=np.arange(19500, 19500 + n_lp, dtype=np.int64),
        symbols=("MICROUSDT",),
        open_p=c_lp,
        high_p=c_lp * 1.05,
        low_p=c_lp * 0.95,
        close_p=c_lp,
        base_vol=np.full((n_lp, 1), 1e20, dtype=np.float64),
        quote_vol=np.full((n_lp, 1), 1e6, dtype=np.float64),
        taker_buy_qv=np.full((n_lp, 1), 5e5, dtype=np.float64),
        rv_1h=np.full((n_lp, 1), 0.001, dtype=np.float64),
        bpv_1h=np.full((n_lp, 1), 0.001, dtype=np.float64),
        n_1h_bars=np.full((n_lp, 1), 24, dtype=np.int16),
        source_code=np.ones((n_lp, 1), dtype=np.int8),
        perp_close=c_lp,
        perp_funding_24h=np.zeros((n_lp, 1)),
        prem_index_close=np.zeros((n_lp, 1)),
        oi_value=np.full((n_lp, 1), 1e7),
        toptrader_ls_pos=np.ones((n_lp, 1)),
        taker_ls_vol_ratio=np.ones((n_lp, 1)),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )
    bt_lp = compute_crypto_base_tensors(panel_lp, device="cpu")
    assert float(bt_lp["realized_vol"][-1, 0]) > 0.05  # Genuine vol, NOT flat 0.005 floor!


def test_pass9a_p0_contracts_mt15_corp_horizon_fredholm_registry(tmp_path: Path) -> None:
    """9A-P0-1/5/6/7 + 8A-P0-4/5 + 7A-P1-1 + 8A-P1-3/6/7 + 9A-P1-1/2/3/4/7."""
    from dataclasses import replace

    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.v15.contracts.asset_uid import (
        AssetDescriptor,
        AssetRegistryV15,
        AssetUidCollisionError,
    )
    from mars_titan.v15.contracts.corporate_actions import (
        DelistingEvent,
        detect_and_quarantine_stale_closes,
    )
    from mars_titan.v15.contracts.fredholm_kkt import FredholmDualVariables
    from mars_titan.v15.contracts.horizon_labels import infer_horizon_maturity_mask_v15
    from scripts.merge_crypto_into_v14 import (
        _flat_stream_merge_csr_block,
        _tickers_sha256,
        merge_crypto_into_modern_store,
    )

    # 1. 9A-P0-1 (strict data_mode & bool opt-in) + 7A-P1-1 (empty sha256 rejected) + 9A-P1-1 (u8)
    ep_us = np.arange(15000, 19723, dtype=np.int64)
    cal_us = build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ)
    tr_ok = np.ones((ep_us.size, 1), dtype=bool)
    with pytest.raises(TypeError, match="data_mode"):
        evaluate_per_asset_h1y_maturity(
            cal_us,
            ep_us,
            tr_ok,
            allow_theoretical_survivor_clock=True,
            data_mode="0",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="allow_theoretical_survivor_clock"):
        evaluate_per_asset_h1y_maturity(
            cal_us,
            ep_us,
            tr_ok,
            allow_theoretical_survivor_clock="false",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="session_epochs_sha256"):
        evaluate_per_asset_h1y_maturity(
            replace(cal_us, session_epochs_sha256=""),
            ep_us,
            tr_ok,
            allow_theoretical_survivor_clock=True,
        )
    _, q_reasons, _ = detect_and_quarantine_stale_closes(
        np.array([[True], [False]]), np.array([[True], [False]])
    )
    assert q_reasons.dtype == np.uint8
    mv, ml = infer_horizon_maturity_mask_v15(
        np.array([[1_700_000_000_000_000_000], [1_700_000_000_000_000_000]], dtype=np.int64),
        q_reasons,
        np.zeros((2, 1), dtype=bool),
        1_701_000_000_000_000_000,
    )
    assert not bool(mv[0, 0]) and not bool(ml[0, 0])

    # 2. 9A-P0-6 (fx=0/mult=0 rejected) + 8A-P0-5 (max_input_pub + scalar TTL) + 9A-P1-4 (mode eq)
    t_gold = build_golden_v1_ticket()
    with pytest.raises(ValueError, match="fx_in_prim"):
        replace(t_gold.fx_and_currency, fx_in_prim=0.0)
    with pytest.raises(ValueError, match="mult_prim_micro"):
        replace(t_gold.fx_and_currency, mult_prim_micro=0)
    dec = t_gold.decision_ts_ns
    t_audit = replace(
        t_gold,
        maturity_audit=replace(t_gold.maturity_audit, max_input_pub_ns=dec - 10),
    )
    sc_base = TypedScalarField(
        asset_uid=t_gold.asset_uid,
        market_id=t_gold.market_id,
        horizon_id=t_gold.horizon_id,
        scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
        return_kind=t_gold.return_kind,
        execution_clock=t_gold.execution_clock,
        quantile_level_ppm=-1,
        decision_ts_ns=dec,
        vintage_and_arrival_ts_ns=(dec - 5, None),
        label_window_ns=(dec, dec + 100, dec + 200),
        expires_at_ts_ns=dec + 500,
        tool_provenance=ToolProvenance("carbon_T11_woodbury_eigen_v1", "1.0.0", "deadbeef"),
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=0.01,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    with pytest.raises(ValueError, match="max_input_pub_ns"):
        replace(t_audit, typed_scalars=(sc_base,))
    # Active scalar already expired at now_ts_ns=dec -> SCALAR_TTL_EXPIRED!
    sc_exp = replace(
        sc_base,
        decision_ts_ns=dec - 20,
        vintage_and_arrival_ts_ns=(dec - 25, None),
        label_window_ns=(dec - 20, dec + 100, dec + 200),
        expires_at_ts_ns=dec - 1,
    )
    t_exp = replace(t_audit, typed_scalars=(sc_exp,))
    key = bytes(range(32))
    v_exp = t_exp.verify_integrity_and_freshness(
        now_ts_ns=dec,
        live_primary_quote_seq_no=t_exp.quote_seq_primary,
        live_hedge_quote_seq_no=t_exp.quote_seq_hedge_opt,
        signature=t_exp.sign_hmac(key),
        verifier_key_ring={t_exp.key_id: key},
    )
    assert not v_exp.ok and v_exp.reason.startswith("SCALAR_TTL_EXPIRED")
    # 9A-P1-4: Mode A scalar inside Mode B ticket rejected!
    with pytest.raises(ValueError, match="9A-P1-4"):
        replace(t_audit, execution_mode=DataMode.MODE_B_LIVE_T0, typed_scalars=(sc_exp,))

    # 3. 9A-P0-7 (DelistingEvent bool) + 8A-P1-6 (zero double rounding) + 8A-P1-7 (DLRET exit kept)
    with pytest.raises(TypeError, match="merger_consummated"):
        DelistingEvent(
            asset_uid=1,
            exchange="NYSE",
            last_traded_price=10.0,
            merger_cash_per_share=12.0,
            merger_consummated="false",  # type: ignore[arg-type]
        )
    # 5e-16 + 1e-80 = 0.5 + 1e-65 femto -> single-rounded exact 1 (NOT 0!)
    s_edge = "0.0000000000000005" + "0" * 63 + "1"
    assert CorporateActionLedgerV15(initial_cash=s_edge).cash_femto == 1

    dl_root = tmp_path / "dlret_backed"
    (dl_root / "grid" / "US").mkdir(parents=True)
    (dl_root / "grid" / "US" / "tickers.json").write_text(json.dumps(["DLOK", "STALE", "ALIVE"]))
    ws = SessionStoreWriter(
        dl_root / "store" / "US" / "modern",
        chunk_rows=100,
        meta={"market": "US", "splits_meta": {"n_equity_tickers": 3}},
    )
    for d_i in range(25):
        if d_i == 0:
            ws.append(
                {
                    "day_int": torch.tensor(19500),
                    "asset_ids": torch.tensor([0, 1, 2]),
                    "target_valid_mask": torch.tensor([True, True, True]),
                    "target_returns": torch.full((3, 6), 0.05),
                    "dlret_valid_mask": torch.tensor([True, False, False]),
                }
            )
        else:
            ws.append(
                {
                    "day_int": torch.tensor(19500 + d_i),
                    "asset_ids": torch.tensor([2]),
                    "target_valid_mask": torch.tensor([True]),
                    "target_returns": torch.full((1, 6), 0.05),
                    "dlret_valid_mask": torch.tensor([False]),
                }
            )
    ws.close()
    rep_dl = audit_v14_us_modern_stale_closes_readonly(dl_root, exit_margin_sessions=20)
    # Only STALE (1) is fabricated; DLOK (backed by dlret_valid_mask=True) is NOT fabricated!
    assert rep_dl.n_stale_fabricated_before == 1 and rep_dl.n_stale_fabricated_after == 0

    # 4. 8A-P1-3 (factor duals + NaN) + 9A-P1-2 (exact neutrality) + 9A-P1-7 (non-PSD G_sym)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=np.array([[0.0]]),
                w0=np.array([0.0]),
                u_min=np.array([[-np.inf]]),
                u_max=np.array([[np.inf]]),
                G_sym=np.array(-1.0),
                enforce_neutrality=False,
            )
        )
    prob_n = FredholmProblem(
        mu_hat=np.zeros((1, 3)),
        w0=np.array([2.0**53, 1.0, -(2.0**53)]),
        u_min=np.zeros((1, 3)),
        u_max=np.zeros((1, 3)),
        enforce_neutrality=True,
    )
    sol_0 = solve_fredholm_joint_kkt(
        FredholmProblem(
            mu_hat=np.array([[0.01, -0.01]]),
            sigma=np.eye(2)[None, :, :],
            lambda_risk=1.0,
            w0=np.zeros(2),
            u_min=np.array([[-np.inf, -np.inf]]),
            u_max=np.array([[np.inf, np.inf]]),
            enforce_neutrality=True,
        )
    )
    assert sol_0.duals is not None
    # 8A-P1-3: Non-zero lam_fac_hi on factor-free problem AND NaN Y_dyn both fail!
    res_fac = verify_kkt_residuals(
        FredholmProblem(
            mu_hat=np.array([[0.01, -0.01]]),
            sigma=np.eye(2)[None, :, :],
            lambda_risk=1.0,
            w0=np.zeros(2),
            u_min=np.array([[-np.inf, -np.inf]]),
            u_max=np.array([[np.inf, np.inf]]),
            enforce_neutrality=True,
        ),
        sol_0.W,
        sol_0.U,
        replace(sol_0.duals, lam_fac_hi=np.array([[0.4]])),
    )
    assert res_fac.complementarity >= 0.4
    res_nan = verify_kkt_residuals(
        FredholmProblem(
            mu_hat=np.array([[0.01, -0.01]]),
            sigma=np.eye(2)[None, :, :],
            lambda_risk=1.0,
            w0=np.zeros(2),
            u_min=np.array([[-np.inf, -np.inf]]),
            u_max=np.array([[np.inf, np.inf]]),
            enforce_neutrality=True,
        ),
        sol_0.W,
        sol_0.U,
        replace(sol_0.duals, Y_dyn=np.array([[np.nan, 0.0]])),
    )
    assert math.isinf(res_nan.max_residual)
    # 9A-P1-2: Independent verifier catches exact neutrality violation 1.0 on [2^53, 1, -2^53]!
    z_duals = FredholmDualVariables(
        Y_dyn=np.zeros((1, 3)),
        mu_neutral=np.zeros(1),
        lam_u_lo=np.zeros((1, 3)),
        lam_u_hi=np.zeros((1, 3)),
        lam_fac_lo=None,
        lam_fac_hi=None,
        lam_gross=None,
        lam_w_abs_pos=None,
        lam_w_abs_neg=None,
        eta_cvar=np.zeros(1),
        nu_scen=None,
        q_slack=None,
    )
    res_neut = verify_kkt_residuals(
        prob_n, np.array([[2.0**53, 1.0, -(2.0**53)]]), np.zeros((1, 3)), z_duals
    )
    assert res_neut.primal_feasibility >= 1.0

    # 5. 9A-P1-3: Multi-epoch registry comparison checks earlier epochs & is order-independent!
    d_ep1_a = AssetDescriptor(
        MarketId.US_EQ, "NYSE", "REUSE", "1990-01-01", InstrumentType.SINGLE_STOCK_US, 1
    )
    d_ep1_b = AssetDescriptor(
        MarketId.US_EQ, "NASDAQ", "REUSE", "1991-01-01", InstrumentType.SINGLE_STOCK_US, 1
    )
    d_ep2 = AssetDescriptor(
        MarketId.US_EQ, "NYSE", "REUSE", "2020-01-01", InstrumentType.SINGLE_STOCK_US, 2
    )
    r1, r2, r_rev = AssetRegistryV15(), AssetRegistryV15(), AssetRegistryV15()
    r1.register(d_ep1_a)
    r1.register(d_ep2)
    r2.register(d_ep1_b)
    r2.register(d_ep2)
    r_rev.register(d_ep2)
    r_rev.register(d_ep1_a)
    assert r1.assert_shared_identity_match(r_rev) == 2
    with pytest.raises(AssetUidCollisionError):
        r1.assert_shared_identity_match(r2)

    # 6. 8A-P0-4 (tampered subset JSON + missing full-grid sha256) + 9A-P0-5 (negative equity ID)
    b_sub = tmp_path / "tampered_sub"
    ep2 = np.array([19600, 19601], dtype=np.int64)
    write_csr_feature_block(
        b_sub,
        indptr=np.array([0, 2, 4], dtype=np.int64),
        asset_ids=np.array([0, 1, 0, 1], dtype=np.int32),
        features=np.ones((4, 2), dtype=np.float32),
        mask=np.ones((4, 2), dtype=np.uint8),
        feature_names=("f0", "f1"),
        session_epochs=ep2,
        n_assets=2,
        bitpack_mask=False,
        allow_dead_columns=True,
    )
    # Missing tickers_sha256 rejected fail-closed!
    with pytest.raises(ValueError, match="tickers_sha256"):
        _flat_stream_merge_csr_block(
            b_sub,
            crypto_f=np.ones((2, 1, 2), dtype=np.float32),
            crypto_m=np.ones((2, 1, 2), dtype=np.uint8),
            eq_tickers=["AAPL", "MSFT"],
            crypto_symbols=["BTCUSDT"],
            crypto_session_epochs=ep2,
        )
    # Tampered tickers_subset.json rejected fail-closed!
    (b_sub / "tickers_subset.json").write_text(json.dumps(["MSFT", "AAPL"]))
    bm = json.loads((b_sub / "manifest.json").read_text())
    bm["tickers_subset_file"] = "tickers_subset.json"
    bm["tickers_subset_sha256"] = _tickers_sha256(["AAPL", "MSFT"])
    (b_sub / "manifest.json").write_text(json.dumps(bm))
    with pytest.raises(ValueError, match="tickers_subset_sha256"):
        _flat_stream_merge_csr_block(
            b_sub,
            crypto_f=np.ones((2, 1, 2), dtype=np.float32),
            crypto_m=np.ones((2, 1, 2), dtype=np.uint8),
            eq_tickers=["AAPL", "MSFT"],
            crypto_symbols=["BTCUSDT"],
            crypto_session_epochs=ep2,
        )

    # 9A-P0-5: Negative equity asset_id=-1 MUST raise ValueError (never acquire MSFT UID!)
    neg_mod = tmp_path / "neg_eq" / "modern"
    wn = SessionStoreWriter(neg_mod, chunk_rows=10, meta={"market": "US"})
    wn.append({"day_int": torch.tensor(19500), "asset_ids": torch.tensor([-1])})
    wn.close()
    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel

    px1 = np.array([[100.0]], dtype=np.float64)
    p1 = UnifiedCryptoPanel(
        market="US",
        session_epochs=np.array([19600], dtype=np.int64),
        symbols=("BTCUSDT",),
        open_p=px1,
        high_p=px1,
        low_p=px1,
        close_p=px1,
        base_vol=np.array([[10.0]]),
        quote_vol=np.array([[1e6]]),
        taker_buy_qv=np.array([[5e5]]),
        rv_1h=np.array([[0.001]]),
        bpv_1h=np.array([[0.001]]),
        n_1h_bars=np.array([[24]], dtype=np.int16),
        source_code=np.array([[1]], dtype=np.int8),
        perp_close=px1,
        perp_funding_24h=np.zeros((1, 1)),
        prem_index_close=np.zeros((1, 1)),
        oi_value=np.array([[1e7]]),
        toptrader_ls_pos=np.ones((1, 1)),
        taker_ls_vol_ratio=np.ones((1, 1)),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )
    with pytest.raises(ValueError, match="out-of-range equity asset_id"):
        merge_crypto_into_modern_store(
            neg_mod,
            panel=p1,
            base_tensors={"traded_mask": np.ones((1, 1), dtype=bool)},
            eq_tickers=["AAPL", "MSFT"],
            market="US",
        )


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    pad_zeros=st.integers(min_value=10, max_value=80),
    neut_delta=st.integers(min_value=1, max_value=100),
)
def test_prop_9a_single_round_femto_and_exact_kkt_neutrality(
    pad_zeros: int,
    neut_delta: int,
) -> None:
    """#1694 + 8A-P1-6 + 9A-P1-2: zero double-rounding on half+eps AND exact Fraction neutrality."""
    from mars_titan.v15.contracts.fredholm_kkt import FredholmDualVariables

    s_half_plus = "0.0000000000000005" + ("0" * pad_zeros) + "1"
    assert CorporateActionLedgerV15(initial_cash=s_half_plus).cash_femto == 1

    prob = FredholmProblem(
        mu_hat=np.zeros((1, 3)),
        w0=np.array([2.0**53, float(neut_delta), -(2.0**53)]),
        u_min=np.zeros((1, 3)),
        u_max=np.zeros((1, 3)),
        enforce_neutrality=True,
    )
    z_duals = FredholmDualVariables(
        Y_dyn=np.zeros((1, 3)),
        mu_neutral=np.zeros(1),
        lam_u_lo=np.zeros((1, 3)),
        lam_u_hi=np.zeros((1, 3)),
        lam_fac_lo=None,
        lam_fac_hi=None,
        lam_gross=None,
        lam_w_abs_pos=None,
        lam_w_abs_neg=None,
        eta_cvar=np.zeros(1),
        nu_scen=None,
        q_slack=None,
    )
    res = verify_kkt_residuals(
        prob, np.array([[2.0**53, float(neut_delta), -(2.0**53)]]), np.zeros((1, 3)), z_duals
    )
    assert res.primal_feasibility == float(neut_delta)


# ===========================================================================
# 18. Pass 10A-1 Closures (5 P0 + 14 P1 + 3 P2 + deterministic Hypothesis)
# ===========================================================================


def test_pass10a_p0_p02_6ap01_fredholm_and_wiki_zero_overlap(tmp_path: Path) -> None:
    """Pass 10A-1 P0-1..5 + P1-2/6/8/13/14 + 10A-P2-3."""
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import (
        FeatureBlock,
        _detect_shifted_asset_id_remap,
        zero_ineligible_shiller_cape_session,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.data.us_delisted_parity_v14 import stitch_us_delisted_panel
    from mars_titan.v15.contracts.asset_uid import (
        AssetDescriptor,
        AssetRegistryV15,
        AssetUidCollisionError,
    )

    # 1. P0-1 (P0-2): Equity-only ["AAPL","MSFT"], mixed ["AAPL","BTC-USD"], & missing tickers.json
    #    with crypto-only rows [0, 1] MUST fail closed (has_uncertified_crypto=True)!
    ep1 = np.array([19500], dtype=np.int64)
    for tag, tks_opt in (
        ("eq_only", ["AAPL", "MSFT"]),
        ("mixed_dash", ["AAPL", "BTC-USD"]),
        ("missing_tks", None),
    ):
        r_p = tmp_path / f"p02_{tag}"
        g_p = r_p / "grid" / "US"
        g_p.mkdir(parents=True)
        np.save(g_p / "session_epochs.npy", ep1)
        if tks_opt is not None:
            (g_p / "tickers.json").write_text(json.dumps(tks_opt), encoding="utf-8")
        w_p = SessionStoreWriter(r_p / "store" / "US" / "modern", chunk_rows=10)
        w_p.append(
            {
                "day_int": torch.tensor(19500, dtype=torch.int64),
                "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                "is_crypto": torch.tensor([True, True], dtype=torch.bool),
            }
        )
        w_p.close()
        _, _, _, uncert = _detect_shifted_asset_id_remap(r_p, "US", 2)
        assert uncert is True, f"P0-2 bypass on {tag}!"
        b_p = r_p / "blocks" / "US" / "q_blk"
        write_csr_feature_block(
            b_p,
            indptr=np.array([0, 2], dtype=np.int64),
            asset_ids=np.array([0, 1], dtype=np.int32),
            features=np.array([[111.0, 112.0], [222.0, 223.0]], dtype=np.float32),
            mask=np.ones((2, 2), dtype=np.uint8),
            feature_names=("f0", "f1"),
            session_epochs=ep1,
            n_assets=2,
            bitpack_mask=False,
            allow_dead_columns=True,
        )
        blk = FeatureBlock(b_p, grid_epochs=ep1, n_assets=2)
        with pytest.raises(ValueError, match="refusing ambiguous raw asset_id lookup"):
            blk.rows(19500, np.array([0, 1], dtype=np.int64))

    # 2. P0-2 (6A-P0-1) + P1-13 (10A-P1-5) + P1-6 (9A-P1-3)
    a_r = tmp_path / "aud_6a"
    (a_r / "grid" / "US").mkdir(parents=True)
    (a_r / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
    wc = SessionStoreWriter(a_r / "store" / "US" / "century", chunk_rows=10)
    wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
    wc.close()
    wm1 = SessionStoreWriter(
        a_r / "store" / "US" / "modern",
        chunk_rows=10,
        meta={"market": "US", "splits_meta": {"dense_grid_slots_aligned": True}},
    )
    wm1.append(
        {
            "day_int": torch.tensor(19600),
            "asset_ids": torch.tensor([0]),
            "is_crypto": torch.tensor([True]),
        }
    )
    wm1.close()
    with pytest.raises(TypeError, match="allow_missing_binance_sources"):
        audit_v14_century_crypto_collisions(
            a_r,
            market="US",
            allow_missing_binance_sources="false",  # type: ignore[arg-type]
        )
    # dense_grid_slots_aligned=True WITHOUT counts MUST fail closed (never map aid=0 -> AAPL)!
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id"):
        audit_v14_century_crypto_collisions(a_r, market="US", allow_missing_binance_sources=True)
    # Explicit dense_grid_slots_aligned=False with (1,1,1) counts MUST NOT certify!
    mod_man_p = a_r / "store" / "US" / "modern" / "manifest.json"
    mm_d = json.loads(mod_man_p.read_text(encoding="utf-8"))
    mm_d["meta"]["splits_meta"] = {
        "dense_grid_slots_aligned": False,
        "n_equity_tickers": 1,
        "n_crypto_tickers": 1,
        "crypto_id_offset": 1,
    }
    mod_man_p.write_text(json.dumps(mm_d), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing ambiguous raw asset_id"):
        audit_v14_century_crypto_collisions(a_r, market="US", allow_missing_binance_sources=True)

    # P1-6 (9A-P1-3): CRYPTO_SPOT + CRYPTO_PERP same symbol/epoch compare independently & order-free
    d_sp = AssetDescriptor(
        MarketId.CRYPTO_24X7, "BINANCE", "BTCUSDT", "2017-08-17", InstrumentType.CRYPTO_SPOT, 1
    )
    d_sp_bad = AssetDescriptor(
        MarketId.CRYPTO_24X7, "BINANCE", "BTCUSDT", "2020-01-01", InstrumentType.CRYPTO_SPOT, 1
    )
    d_pp = AssetDescriptor(
        MarketId.CRYPTO_24X7, "BINANCE", "BTCUSDT", "2019-09-10", InstrumentType.CRYPTO_PERP, 1
    )
    reg_a, reg_b, reg_bad = AssetRegistryV15(), AssetRegistryV15(), AssetRegistryV15()
    reg_a.register(d_sp)
    reg_a.register(d_pp)
    reg_b.register(d_pp)
    reg_b.register(d_sp)
    reg_bad.register(d_sp_bad)
    reg_bad.register(d_pp)
    assert reg_a.assert_shared_identity_match(reg_b) == 2
    with pytest.raises(AssetUidCollisionError):
        reg_a.assert_shared_identity_match(reg_bad)

    # 3. P0-3 (10A-P0-1) + P0-4 (10A-P0-2) + P1-2 (8A-P1-3) + P1-8 (9A-P1-7) + P1-14 (10A-P1-6)
    with pytest.raises(ValueError, match="u_min"):
        FredholmProblem(
            mu_hat=np.array([[0.1]]),
            w0=np.array([0.0]),
            u_min=np.array([[np.nan]]),
            u_max=np.array([[1.0]]),
            enforce_neutrality=False,
        )
    with pytest.raises(ValueError, match="c_l1"):
        FredholmProblem(
            mu_hat=np.array([[0.1]]),
            w0=np.array([0.0]),
            c_l1=np.array([[np.nan]]),
            u_min=np.array([[-1.0]]),
            u_max=np.array([[1.0]]),
            enforce_neutrality=False,
        )
    with pytest.raises(ValueError, match="lambda_risk"):
        FredholmProblem(
            mu_hat=np.array([[0.1]]),
            w0=np.array([0.0]),
            sigma=np.array([[1.0]]),
            lambda_risk=-1.0,
            u_min=np.array([[-1.0]]),
            u_max=np.array([[1.0]]),
            enforce_neutrality=False,
        )
    # P1-8: Ill-conditioned non-PSD G_sym = diag(1e14, -50.0) & block_diag(1e14, [[1,10],[10,1]])!
    for bad_g in (
        np.diag([1e14, -50.0]),
        np.array([[1e14, 0.0, 0.0], [0.0, 1.0, 10.0], [0.0, 10.0, 1.0]]),
    ):
        n_g = bad_g.shape[0]
        with pytest.raises(ValueError, match="positive semidefinite"):
            solve_fredholm_joint_kkt(
                FredholmProblem(
                    mu_hat=np.zeros((1, n_g)),
                    w0=np.zeros(n_g),
                    G_sym=bad_g,
                    u_min=np.full((1, n_g), -1.0),
                    u_max=np.full((1, n_g), 1.0),
                    enforce_neutrality=False,
                )
            )
    # P0-4 (10A-P0-2): solve_neutral_prox_step catches trapped [2^53, 1.0, -2^53] via exact Fraction
    st_np, _, _, _, kkt_np = solve_neutral_prox_step(
        v=np.zeros(3),
        w0=np.array([float(2**53), 1.0, -float(2**53)]),
        c_l1=np.zeros(3),
        gamma_l2=np.ones(3),
        u_min=np.zeros(3),
        u_max=np.zeros(3),
    )
    assert st_np == FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY
    assert kkt_np >= 1.0
    # P1-2 (8A-P1-3): Ghost nu_scen/q_slack/lam_w_abs_pos/neg when has_cvar=False & has_gross=False
    p_plain = FredholmProblem(
        mu_hat=np.array([[0.01, -0.01]]),
        sigma=np.eye(2)[None, :, :],
        lambda_risk=1.0,
        w0=np.zeros(2),
        u_min=np.array([[-1.0, -1.0]]),
        u_max=np.array([[1.0, 1.0]]),
        enforce_neutrality=True,
    )
    sol_p = solve_fredholm_joint_kkt(p_plain)
    assert sol_p.duals is not None
    for ghost_kw in (
        {"nu_scen": np.array([[5.0, 5.0]])},
        {"q_slack": np.array([[5.0, 5.0]])},
        {"lam_w_abs_pos": np.array([[5.0, 0.0]])},
        {"lam_w_abs_neg": np.array([[0.0, 5.0]])},
    ):
        g_res = verify_kkt_residuals(p_plain, sol_p.W, sol_p.U, replace(sol_p.duals, **ghost_kw))
        assert g_res.complementarity >= 5.0 and g_res.max_residual >= 5.0

    # 4. P0-5 (10A-P0-3): WIKI adj_close==0.0 on overlap day 9 MUST NOT zero Dolt fills days 10..24!
    dates_k = [(dt.date(2018, 1, 2) + dt.timedelta(days=k)).isoformat() for k in range(25)]
    ext_z = tmp_path / "ext_zero_ov"
    (ext_z / "derived").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "symbol": ["ZABC"] * 10,
                "date": dates_k[:10],
                "split_ratio": [1.0] * 10,
                "adj_open": [100.0] * 10,
                "adj_high": [100.0] * 10,
                "adj_low": [100.0] * 10,
                "adj_close": [100.0] * 9 + [0.0],
                "adj_volume": [1000.0] * 10,
                "close": [100.0] * 9 + [0.0],
                "volume": [1000.0] * 10,
                "ex_dividend": [0.0] * 10,
            }
        ),
        ext_z / "derived" / "wiki_prices.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "symbol": ["ZABC"] * 25,
                "date": dates_k,
                "open": [100.0] * 25,
                "high": [100.0] * 25,
                "low": [100.0] * 25,
                "close": [100.0] * 25,
                "volume": [1000.0] * 25,
            }
        ),
        ext_z / "derived" / "dolt_ohlcv_pre2024.parquet",
    )
    st_z = stitch_us_delisted_panel(
        ext_z, session_dates=dates_k, existing_tickers=[], min_obs_days=5
    )
    assert np.allclose(st_z["close_adj"][10:15, 0], 100.0)

    # 5. 10A-P2-3: float16 physics_v4 non-dyadic CAPE 4.123456 -> 4.125 still zeroed!
    sess_f16 = {
        "macro": torch.full((2, 4), 4.123456, dtype=torch.float32),
        "context": torch.full((2, 4), 4.123456, dtype=torch.float32),
        "physics_v4": torch.zeros((2, 16), dtype=torch.float16),
    }
    sess_f16["physics_v4"][:, 13] = torch.tensor(4.123456, dtype=torch.float16)
    z_f16 = zero_ineligible_shiller_cape_session(sess_f16)
    assert float(z_f16["physics_v4"][:, 13].abs().max()) == 0.0


def test_pass10a_p1_mt15_indiff_corp_horizon_crypto_and_merge_retries(tmp_path: Path) -> None:
    """Pass 10A-1 P1-1/3/4/5/7/9/10/11/12 + 10A-P2-2."""
    from dataclasses import replace

    import torch

    from mars_titan.data.crypto_unified_v14 import (
        UnifiedCryptoPanel,
        _pivot_ohlcv_arrays_to_sessions,
        compute_crypto_per_asset_blocks,
    )
    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from mars_titan.v15.contracts.corporate_actions import (
        DelistingEvent,
        resolve_delisting_return,
    )
    from mars_titan.v15.contracts.indifference import HedgeLegSpec
    from mars_titan.v15.contracts.types import LiquidityOrigin
    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays
    from scripts.merge_crypto_into_v14 import _tickers_sha256, merge_crypto_into_market_v14

    # 1. P1-3 (8A-P1-5): Hedged stress & unhedged r_hat=-1.5 negative p_indiff -> wire OK!
    base_ib = IndifferenceBoundsInput(
        base_currency_id=840,
        primary_currency_id=840,
        primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
        return_kind=ReturnKind.RAW_SIMPLE,
        p_mid_primary=100.0,
        p_ask_primary=100.05,
        p_bid_primary=99.95,
        r_hat_cons_long=-1.5,
        r_hat_cons_short=-1.5,
        fx_mode=FxMode.FX_HEDGED_FROZEN,
        raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
        fx_in_primary=1.0,
        fx_out_scen_primary=1.0,
        contract_mult_primary=1.0,
        c_entry_spread_primary=0.0005,
        c_exit_spread_primary=0.0005,
        c_exit_impact_primary=0.0,
        c_fixed_fee_primary=0.0001,
        fx_hedge_cost_primary=0.0,
        stock_borrow_rate_primary_annual=0.01,
        holding_years=1.0 / 252.0,
        delta_hurdle=0.001,
        reference_notional_base=10_000.0,
        liquidity_origin_primary=LiquidityOrigin.REAL_DOLLAR_VOL,
        adv_base_primary=1e7,
        sigma_daily_primary=0.02,
        y_impact_primary=0.5,
        eta_quad_primary=0.0,
        phi_max_primary=0.05,
        q_book_cap=1e6,
        q_risk_cap=1e6,
    )
    res_unh = compute_indifference_bounds(base_ib)
    assert res_unh.side == 0
    w_unh = IndifferenceWirePayload.from_bounds_result(res_unh, side=res_unh.side)
    assert w_unh.side == 0 and w_unh.p_indiff_long == 0.0 and w_unh.p_indiff_short == 0.0
    hedged_ib = replace(
        base_ib,
        return_kind=ReturnKind.BETA_HEDGED_SIMPLE,
        r_hat_cons_long=-0.2,
        r_hat_cons_short=-0.2,
        beta_t=2.0,
        hedge_leg=HedgeLegSpec(
            hedge_currency_id=840,
            instrument_type=InstrumentType.INDEX_ETF_HEDGE,
            p_mid_hedge=400.0,
            p_in_hedge=400.0,
            r_mkt_scen=-0.45,
            fx_in_hedge=1.0,
            fx_out_scen_hedge=1.0,
            contract_mult_hedge=1.0,
            c_entry_spread_hedge=0.0002,
            c_exit_spread_hedge=0.0002,
            c_exit_impact_hedge=0.0,
            c_fixed_fee_hedge=0.0001,
            fx_hedge_cost_hedge=0.0,
            stock_borrow_rate_annual=0.005,
            liquidity_origin=LiquidityOrigin.REAL_DOLLAR_VOL,
            adv_base_hedge=1e9,
            sigma_daily_hedge=0.01,
            y_impact_hedge=0.3,
            eta_quad_hedge=0.0,
            phi_max_hedge=0.05,
        ),
    )
    res_h = compute_indifference_bounds(hedged_ib)
    assert res_h.side == 0
    w_h = IndifferenceWirePayload.from_bounds_result(res_h, side=res_h.side)
    assert w_h.side == 0 and w_h.p_indiff_long == 0.0 and w_h.p_indiff_short == 0.0

    # 2. P1-9 (10A-P1-1: zero leaked non-MT15DecodeError) + 10A-P2-2 (bool int wire fields)
    tk = build_golden_v1_ticket()
    dec = tk.decision_ts_ns
    sc_ok = TypedScalarField(
        asset_uid=tk.asset_uid,
        market_id=tk.market_id,
        horizon_id=tk.horizon_id,
        scalar_unit=ScalarUnit.LOG_RETURN,
        return_kind=tk.return_kind,
        execution_clock=tk.execution_clock,
        quantile_level_ppm=-1,
        decision_ts_ns=dec,
        vintage_and_arrival_ts_ns=(dec - 10, None),
        label_window_ns=(dec, dec + 100, dec + 200),
        expires_at_ts_ns=dec + 500,
        tool_provenance=ToolProvenance("T11_CRAWL4AI_WEB", "15.0.0", "a1b2c3d4"),
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=0.02,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    tk_sc = replace(tk, typed_scalars=(sc_ok,))
    raw_sc = encode_mt15_ticket(tk_sc)
    for pos_b in range(MT15_HEADER_BYTES, len(raw_sc)):
        mut = bytearray(raw_sc)
        mut[pos_b] = 0xFE if mut[pos_b] != 0xFE else 0xFD
        try:
            decode_mt15_ticket(bytes(mut))
        except MT15DecodeError:
            pass
    for bad_kw in (
        {"schema_version": True},
        {"asset_uid": True},
        {"quote_seq_primary": False},
        {"quote_seq_hedge_opt": True},
    ):
        with pytest.raises(TypeError):
            replace(tk, **bad_kw)

    # 3. P1-11 (10A-P1-3) + P1-12 (10A-P1-4)
    ep_us = np.arange(15000, 19723, dtype=np.int64)
    with pytest.raises(TypeError, match="execution_clock"):
        build_shifted_h1y_pre2024_calendar(
            ep_us,
            MarketId.US_EQ,
            execution_clock="NEXT_OPEN",  # type: ignore[arg-type]
        )
    ev_un = DelistingEvent(asset_uid=1, exchange="NYSE", last_traded_price=10.0)
    with pytest.raises(TypeError, match="fallback_unobserved_to_ruin"):
        resolve_delisting_return(ev_un, fallback_unobserved_to_ruin="false")  # type: ignore[arg-type]

    # 4. P1-4 (8A-P1-7): has_observed_dlret.npy persisted + exit-day dlret_valid_mask[lt+1] OK!
    t_b, n_b = 10, 2
    dates_b = [(dt.date(2023, 1, 2) + dt.timedelta(days=k)).isoformat() for k in range(t_b)]
    px_b = np.full((t_b, n_b), 20.0, dtype=np.float32)
    vl_b = np.full((t_b, n_b), 1e5, dtype=np.float32)
    px_b[2:, 0] = np.nan
    vl_b[2:, 0] = 0.0
    dl_m_b = np.zeros((t_b, n_b), dtype=bool)
    dl_m_b[2, 0] = True
    dl_r_b = np.full((t_b, n_b), np.nan, dtype=np.float64)
    dl_r_b[2, 0] = -0.5
    out_pan = tmp_path / "pan_8ap17"
    build_modern_panel_v14_from_arrays(
        market="US",
        out_dir=out_pan,
        session_dates=dates_b,
        tickers=["DELISTED", "ALIVE"],
        open_adj=px_b,
        high_adj=px_b,
        low_adj=px_b,
        close_adj=px_b,
        vol_adj=vl_b,
        price_raw=px_b,
        vol_raw=vl_b,
        dlret_valid_mask=dl_m_b,
        dlret_returns=dl_r_b,
    )
    obs_dl_disk = np.load(out_pan / "has_observed_dlret.npy")
    assert bool(obs_dl_disk[1, 0]) and not bool(obs_dl_disk[2, 0])
    # SessionStore with exit-day dlret_valid_mask[lt+1=2]=True, dlret_valid_mask[lt=1]=False!
    dl_s = tmp_path / "dl_lt_plus_1"
    (dl_s / "grid" / "US").mkdir(parents=True)
    (dl_s / "grid" / "US" / "tickers.json").write_text(json.dumps(["DELISTED", "ALIVE"]))
    ws_d = SessionStoreWriter(
        dl_s / "store" / "US" / "modern",
        chunk_rows=100,
        meta={"market": "US", "splits_meta": {"n_equity_tickers": 2}},
    )
    for d_i in range(25):
        if d_i <= 1:
            ws_d.append(
                {
                    "day_int": torch.tensor(19500 + d_i),
                    "asset_ids": torch.tensor([0, 1]),
                    "target_valid_mask": torch.tensor([True, True]),
                    "target_returns": torch.tensor([[-0.5] * 6, [0.01] * 6], dtype=torch.float32),
                    "dlret_valid_mask": torch.tensor([False, False]),
                }
            )
        elif d_i == 2:
            ws_d.append(
                {
                    "day_int": torch.tensor(19500 + d_i),
                    "asset_ids": torch.tensor([0, 1]),
                    "target_valid_mask": torch.tensor([False, True]),
                    "target_returns": torch.tensor([[0.0] * 6, [0.01] * 6], dtype=torch.float32),
                    "dlret_valid_mask": torch.tensor([True, False]),
                }
            )
        else:
            ws_d.append(
                {
                    "day_int": torch.tensor(19500 + d_i),
                    "asset_ids": torch.tensor([1]),
                    "target_valid_mask": torch.tensor([True]),
                    "target_returns": torch.tensor([[0.01] * 6], dtype=torch.float32),
                    "dlret_valid_mask": torch.tensor([False]),
                }
            )
    ws_d.close()
    rep_dl = audit_v14_us_modern_stale_closes_readonly(dl_s, exit_margin_sessions=20)
    assert rep_dl.n_stale_fabricated_before == 0 and rep_dl.quarantined_cell_count == 0

    # 5. P1-7 (9A-P1-6 scale invariance across pivot/10tf/traj) + P1-10 (10A-P1-2 traded mask)
    n_h = 24
    base_ms = 19500 * 86_400_000
    ts_s = base_ms + np.arange(n_h, dtype=np.int64) * 3_600_000
    ts_e = ts_s + 3_599_999
    cut_1 = np.array([base_ms + 86_400_000], dtype=np.int64)
    syms_h = np.array(["TINYUSDT"] * n_h, dtype=object)
    alt_lo = np.array([1e-15 if k % 2 == 0 else 2e-15 for k in range(n_h)], dtype=np.float64)
    alt_hi = alt_lo * 1e17  # 100 <-> 200
    piv_lo, _ = _pivot_ohlcv_arrays_to_sessions(
        symbols_arr=syms_h,
        bar_start_ms=ts_s,
        bar_end_ms=ts_e,
        open_p=alt_lo,
        high_p=alt_lo * 1.1,
        low_p=alt_lo * 0.9,
        close_p=alt_lo,
        base_vol=np.full(n_h, 1e18),
        quote_vol=np.full(n_h, 1e3),
        taker_buy_qv=np.full(n_h, 5e2),
        sym_to_col={"TINYUSDT": 0},
        cutoffs_ms=cut_1,
        is_hourly=True,
    )
    piv_hi, _ = _pivot_ohlcv_arrays_to_sessions(
        symbols_arr=syms_h,
        bar_start_ms=ts_s,
        bar_end_ms=ts_e,
        open_p=alt_hi,
        high_p=alt_hi * 1.1,
        low_p=alt_hi * 0.9,
        close_p=alt_hi,
        base_vol=np.full(n_h, 10.0),
        quote_vol=np.full(n_h, 1e3),
        taker_buy_qv=np.full(n_h, 5e2),
        sym_to_col={"TINYUSDT": 0},
        cutoffs_ms=cut_1,
        is_hourly=True,
    )
    assert abs(float(piv_lo["rv_1h"][0, 0]) - float(piv_hi["rv_1h"][0, 0])) < 1e-12

    def _mk_scale_panel(scale_px: float) -> UnifiedCryptoPanel:
        t_p = 15
        ep_p = np.arange(19500, 19500 + t_p, dtype=np.int64)
        c_p = np.array(
            [[scale_px * (1.0 if k % 2 == 0 else 2.0)] for k in range(t_p)], dtype=np.float64
        )
        hb_si = np.repeat(np.arange(t_p, dtype=np.int32), 24)
        hb_ti = np.zeros(t_p * 24, dtype=np.int32)
        hb_ts = np.concatenate(
            [ep_p[s] * 86_400_000 + np.arange(24, dtype=np.int64) * 3_600_000 for s in range(t_p)]
        )
        hb_px = np.array(
            [scale_px * (1.0 if k % 2 == 0 else 2.0) for k in range(t_p * 24)], dtype=np.float64
        )
        return UnifiedCryptoPanel(
            market="CRYPTO",
            session_epochs=ep_p,
            symbols=("TINYUSDT",),
            open_p=c_p * 0.98,
            high_p=c_p * 1.05,
            low_p=c_p * 0.95,
            close_p=c_p,
            base_vol=np.full((t_p, 1), 1e6 / scale_px),
            quote_vol=np.full((t_p, 1), 1e6),
            taker_buy_qv=np.full((t_p, 1), 5e5),
            rv_1h=np.full((t_p, 1), 0.1),
            bpv_1h=np.full((t_p, 1), 0.08),
            n_1h_bars=np.full((t_p, 1), 24, dtype=np.int16),
            source_code=np.ones((t_p, 1), dtype=np.int8),
            perp_close=c_p,
            perp_funding_24h=np.full((t_p, 1), 0.0001),
            prem_index_close=np.zeros((t_p, 1)),
            oi_value=np.full((t_p, 1), 1e7),
            toptrader_ls_pos=np.ones((t_p, 1)),
            taker_ls_vol_ratio=np.ones((t_p, 1)),
            hourly_bars={
                "si": hb_si,
                "ti": hb_ti,
                "ts_ms": hb_ts,
                "o": hb_px * 0.98,
                "h": hb_px * 1.05,
                "l": hb_px * 0.95,
                "c": hb_px,
                "v": np.full(t_p * 24, 1e4 / scale_px),
                "qv": np.full(t_p * 24, 1e4),
            },
            metadata={"um_perp_only_symbols": []},
        )

    blks_lo = compute_crypto_per_asset_blocks(_mk_scale_panel(1e-15))
    blks_hi = compute_crypto_per_asset_blocks(_mk_scale_panel(100.0))
    d_10tf = float(np.max(np.abs(blks_lo["intraday_10tf_v2"][0] - blks_hi["intraday_10tf_v2"][0])))
    d_traj = float(np.max(np.abs(blks_lo["intraday_traj_v2"][0] - blks_hi["intraday_traj_v2"][0])))
    assert d_10tf < 1e-4
    assert d_traj < 1e-4

    # P1-10 (10A-P1-2): base_vol=0 and quote_vol=1e31 rows masked out across ALL 5 blocks!
    p_un = _mk_scale_panel(100.0)
    p_un.base_vol[5, 0] = 0.0
    p_un.quote_vol[6, 0] = 1e31
    blks_un = compute_crypto_per_asset_blocks(p_un)
    for bname, (_, bm) in blks_un.items():
        assert int(bm[5, 0].sum()) == 0, f"{bname} leaked base_vol=0 mask!"
        assert int(bm[6, 0].sum()) == 0, f"{bname} leaked qv=1e31 mask!"

    # 6. P1-5 (8A-P1-10): Flat-mode SIGKILL retry, Overlay double-SIGKILL retry #3, & 1-eq retry!
    def _mk_store_for_retry(r_dir: Path, eq_tks: list[str], *, with_q34: bool = True) -> None:
        g_d = r_dir / "grid" / "US"
        g_d.mkdir(parents=True)
        ep_r = np.array([19600, 19601], dtype=np.int64)
        np.save(g_d / "session_epochs.npy", ep_r)
        (g_d / "tickers.json").write_text(json.dumps(eq_tks))
        n_e = len(eq_tks)
        wm = SessionStoreWriter(
            r_dir / "store" / "US" / "modern",
            chunk_rows=100,
            dedup_broadcast=True,
            meta={"market": "US"},
        )
        for d_i in ep_r.tolist():
            wm.append(
                {
                    "day_int": torch.tensor(int(d_i), dtype=torch.int64),
                    "asset_ids": torch.arange(n_e, dtype=torch.int64),
                    "prices": torch.ones((n_e, 24), dtype=torch.float32),
                    "fundamentals": torch.ones((n_e, 19), dtype=torch.float32),
                    "macro": torch.ones((n_e, 18), dtype=torch.float32),
                    "news": torch.zeros((n_e, 8), dtype=torch.float32),
                    "charts": torch.ones((n_e, 16), dtype=torch.float32),
                    "physics_v4": torch.ones((n_e, 80), dtype=torch.float32),
                    "exposures": torch.ones((n_e, 4), dtype=torch.float32),
                    "rmt_loadings": torch.ones((n_e, 5), dtype=torch.float32),
                    "context": torch.ones((n_e, 8), dtype=torch.float32),
                    "high_snr_context": torch.ones((n_e, 8), dtype=torch.float32),
                    "modality_mask": torch.ones((n_e, 5), dtype=torch.float32),
                    "modality_age": torch.zeros((n_e, 5), dtype=torch.float32),
                    "target_returns": torch.zeros((n_e, 6), dtype=torch.float32),
                    "horizon_mask": torch.ones((n_e, 6), dtype=torch.float32),
                    "target_valid_mask": torch.ones((n_e,), dtype=torch.bool),
                    "is_investable_liq": torch.ones((n_e,), dtype=torch.bool),
                    "realized_vol": torch.full((n_e,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((n_e,), 1e7, dtype=torch.float32),
                    "price_raw": torch.full((n_e,), 100.0, dtype=torch.float32),
                    "vol_raw": torch.full((n_e,), 1e5, dtype=torch.float32),
                    "dollar_vol_raw": torch.full((n_e,), 1e7, dtype=torch.float32),
                    "is_microcap_spike_flag": torch.zeros((n_e,), dtype=torch.bool),
                }
            )
        wm.close()
        wc = SessionStoreWriter(r_dir / "store" / "US" / "century", chunk_rows=10)
        wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.arange(n_e)})
        wc.close()
        if with_q34:
            write_csr_feature_block(
                r_dir / "blocks" / "US" / "quant34_v2",
                indptr=np.array([0, n_e, 2 * n_e], dtype=np.int64),
                asset_ids=np.tile(np.arange(n_e, dtype=np.int32), 2),
                features=(
                    np.arange(2 * n_e * 34, dtype=np.float32).reshape(2 * n_e, 34) * 0.01 + 0.1
                ),
                mask=np.ones((2 * n_e, 34), dtype=np.uint8),
                feature_names=tuple(f"q{i}" for i in range(34)),
                session_epochs=ep_r,
                n_assets=n_e,
                bitpack_mask=False,
                allow_dead_columns=True,
                extra={"tickers_sha256": _tickers_sha256(eq_tks)},
            )

    p_r = UnifiedCryptoPanel(
        market="US",
        session_epochs=np.array([19600, 19601], dtype=np.int64),
        symbols=("BTCUSDT",),
        open_p=np.array([[100.0], [105.0]]),
        high_p=np.array([[102.0], [107.0]]),
        low_p=np.array([[99.0], [104.0]]),
        close_p=np.array([[100.0], [105.0]]),
        base_vol=np.full((2, 1), 1e4),
        quote_vol=np.full((2, 1), 1e6),
        taker_buy_qv=np.full((2, 1), 5e5),
        rv_1h=np.full((2, 1), 0.01),
        bpv_1h=np.full((2, 1), 0.01),
        n_1h_bars=np.full((2, 1), 24, dtype=np.int16),
        source_code=np.ones((2, 1), dtype=np.int8),
        perp_close=np.array([[100.0], [105.0]]),
        perp_funding_24h=np.full((2, 1), 0.0001),
        prem_index_close=np.zeros((2, 1)),
        oi_value=np.full((2, 1), 1e7),
        toptrader_ls_pos=np.ones((2, 1)),
        taker_ls_vol_ratio=np.ones((2, 1)),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )
    # 6a. Flat-mode SIGKILL retry (tickers.json + quant34_v2 already unified, modern unmerged)
    r_flat = tmp_path / "retry_flat"
    _mk_store_for_retry(r_flat, ["AAPL", "MSFT"])
    pre_flat_mod = (r_flat / "store" / "US" / "modern" / "manifest.json").read_bytes()
    merge_crypto_into_market_v14(
        market="US", data_root=r_flat, panel=p_r, csr_mode="flat", allow_dead_on_derivs=True
    )
    (r_flat / "store" / "US" / "modern" / "manifest.json").write_bytes(pre_flat_mod)
    rep_flat2 = merge_crypto_into_market_v14(
        market="US", data_root=r_flat, panel=p_r, csr_mode="flat", allow_dead_on_derivs=True
    )
    assert rep_flat2["n_equity_tickers"] == 2
    assert rep_flat2["n_crypto_tickers"] == 1

    # 6b. Overlay double-SIGKILL retry #3 (2 crashes after overlay_dir pinned -> 3rd attempt OK!)
    r_ov = tmp_path / "retry_ov2"
    _mk_store_for_retry(r_ov, ["AAPL", "MSFT"])
    pre_ov_mod = (r_ov / "store" / "US" / "modern" / "manifest.json").read_bytes()
    for _ in range(3):
        merge_crypto_into_market_v14(
            market="US", data_root=r_ov, panel=p_r, csr_mode="overlay", allow_dead_on_derivs=True
        )
        (r_ov / "store" / "US" / "modern" / "manifest.json").write_bytes(pre_ov_mod)
    rep_ov3 = merge_crypto_into_market_v14(
        market="US", data_root=r_ov, panel=p_r, csr_mode="overlay", allow_dead_on_derivs=True
    )
    assert rep_ov3["n_equity_tickers"] == 2
    assert SessionStore(r_ov / "store" / "US" / "modern").get(0)["asset_ids"].shape[0] == 3

    # 6c. 1-equity-ticker interrupted retry (zero-compressed asset_ids.npy + unified tickers.json!)
    r_one = tmp_path / "retry_one_eq"
    _mk_store_for_retry(r_one, ["AAPL"], with_q34=False)
    (r_one / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
    rep_one = merge_crypto_into_market_v14(
        market="US", data_root=r_one, panel=p_r, csr_mode="overlay", allow_dead_on_derivs=True
    )
    assert rep_one["n_equity_tickers"] == 1 and rep_one["n_crypto_tickers"] == 1


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    delta_int=st.integers(min_value=1, max_value=500),
    neg_exp=st.integers(min_value=12, max_value=22),
)
def test_prop_10a_prox_trapped_neutrality_and_crypto_scale_invariance(
    delta_int: int, neg_exp: int
) -> None:
    """#1694 + 10A-P0-2 + 9A-P1-6: exact Fraction neutrality & power-of-2 crypto scale parity."""
    from mars_titan.data.crypto_unified_v14 import _pivot_ohlcv_arrays_to_sessions

    st_p, _, _, _, kkt_p = solve_neutral_prox_step(
        v=np.zeros(3),
        w0=np.array([float(2**53), float(delta_int), -float(2**53)]),
        u_min=np.zeros(3),
        u_max=np.zeros(3),
    )
    assert st_p == FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY
    assert kkt_p == float(delta_int)

    sc = 10.0 ** (-neg_exp)
    base_ms = 19500 * 86_400_000
    ts_s = base_ms + np.arange(8, dtype=np.int64) * 3_600_000
    ts_e = ts_s + 3_599_999
    cut_1 = np.array([base_ms + 86_400_000], dtype=np.int64)
    syms_8 = np.array(["TINYUSDT"] * 8, dtype=object)
    lo_px = np.array([sc * (1.0 if k % 2 == 0 else 1.5) for k in range(8)], dtype=np.float64)
    hi_px = lo_px * (100.0 / sc)
    p_lo, _ = _pivot_ohlcv_arrays_to_sessions(
        symbols_arr=syms_8,
        bar_start_ms=ts_s,
        bar_end_ms=ts_e,
        open_p=lo_px,
        high_p=lo_px * 1.1,
        low_p=lo_px * 0.9,
        close_p=lo_px,
        base_vol=np.full(8, 1e3 / sc),
        quote_vol=np.full(8, 1e3),
        taker_buy_qv=np.full(8, 5e2),
        sym_to_col={"TINYUSDT": 0},
        cutoffs_ms=cut_1,
        is_hourly=True,
    )
    p_hi, _ = _pivot_ohlcv_arrays_to_sessions(
        symbols_arr=syms_8,
        bar_start_ms=ts_s,
        bar_end_ms=ts_e,
        open_p=hi_px,
        high_p=hi_px * 1.1,
        low_p=hi_px * 0.9,
        close_p=hi_px,
        base_vol=np.full(8, 10.0),
        quote_vol=np.full(8, 1e3),
        taker_buy_qv=np.full(8, 5e2),
        sym_to_col={"TINYUSDT": 0},
        cutoffs_ms=cut_1,
        is_hourly=True,
    )
    assert abs(float(p_lo["rv_1h"][0, 0]) - float(p_hi["rv_1h"][0, 0])) < 1e-12


# ===========================================================================
# 19. Pass 11A-1 Independent Adversarial Audit Regressions & Properties
# ===========================================================================


def test_pass11a_p0_1_and_p1_1_dense_cert_and_corrupt_counts_fail_closed(
    tmp_path: Path,
) -> None:
    """11A P0-1 + P1-1: dense_grid_slots_aligned without counts, non-bool 'false'/0, corrupt str."""
    import torch

    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.dataset_v13 import FeatureBlock, _detect_shifted_asset_id_remap
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    def _mk_us_case(
        name: str,
        splits_meta: dict[str, object],
        extra_meta: dict[str, object] | None = None,
    ) -> tuple[Path, Path]:
        r = tmp_path / name
        (r / "grid" / "US").mkdir(parents=True)
        (r / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
        wc = SessionStoreWriter(r / "store" / "US" / "century", chunk_rows=10)
        wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
        wc.close()
        m_dict: dict[str, object] = {"market": "US", "splits_meta": splits_meta}
        if extra_meta:
            m_dict.update(extra_meta)
        wm = SessionStoreWriter(r / "store" / "US" / "modern", chunk_rows=10, meta=m_dict)
        wm.append(
            {
                "day_int": torch.tensor(19500),
                "asset_ids": torch.tensor([0, 1]),
                "is_crypto": torch.tensor([True, True]),
            }
        )
        wm.close()
        bdir = r / "blocks" / "US" / "quant34_v2"
        write_csr_feature_block(
            bdir,
            indptr=np.array([0, 2], dtype=np.int64),
            asset_ids=np.array([0, 1], dtype=np.int32),
            features=np.array([[111.0, 112.0], [222.0, 223.0]], dtype=np.float32),
            mask=np.ones((2, 2), dtype=np.uint8),
            feature_names=("f0", "f1"),
            session_epochs=np.array([19500], dtype=np.int64),
            n_assets=2,
            bitpack_mask=False,
            allow_dead_columns=True,
        )
        return r, bdir

    # Case A: dense_grid_slots_aligned=True WITHOUT counts MUST fail closed!
    r_a, b_a = _mk_us_case("p11_case_a", {"dense_grid_slots_aligned": True})
    assert _detect_shifted_asset_id_remap(r_a, "US", 2) == (None, False, None, True)
    fb_a = FeatureBlock(b_a, grid_epochs=np.array([19500]), n_assets=2)
    with pytest.raises(ValueError, match="ambiguous raw asset_id"):
        fb_a.rows(19500, np.array([0, 1], dtype=np.int64))

    # Case B: dense_grid_slots_aligned="false" or 0 WITH (1, 1, 1) counts MUST fail closed!
    for bad_flag in ("false", 0, None):
        r_b, b_b = _mk_us_case(
            f"p11_case_b_{bad_flag}",
            {
                "dense_grid_slots_aligned": bad_flag,
                "n_equity_tickers": 1,
                "n_crypto_tickers": 1,
                "crypto_id_offset": 1,
            },
        )
        assert _detect_shifted_asset_id_remap(r_b, "US", 2) == (None, False, None, True)
        fb_b = FeatureBlock(b_b, grid_epochs=np.array([19500]), n_assets=2)
        with pytest.raises(ValueError, match="ambiguous raw asset_id"):
            fb_b.rows(19500, np.array([0, 1], dtype=np.int64))

        # P1-1 parity in audit_v14_century_crypto_collisions (even on aid=1!)
        r_p1 = tmp_path / f"p11_p1_1_{bad_flag}"
        (r_p1 / "grid" / "US").mkdir(parents=True)
        (r_p1 / "grid" / "US" / "tickers.json").write_text(json.dumps(["AAPL", "BTCUSDT"]))
        wc1 = SessionStoreWriter(r_p1 / "store" / "US" / "century", chunk_rows=10)
        wc1.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
        wc1.close()
        wm1 = SessionStoreWriter(
            r_p1 / "store" / "US" / "modern",
            chunk_rows=10,
            meta={
                "market": "US",
                "splits_meta": {
                    "dense_grid_slots_aligned": bad_flag,
                    "n_equity_tickers": 1,
                    "n_crypto_tickers": 1,
                    "crypto_id_offset": 1,
                },
            },
        )
        wm1.append(
            {
                "day_int": torch.tensor(19500),
                "asset_ids": torch.tensor([1]),
                "is_crypto": torch.tensor([True]),
            }
        )
        wm1.close()
        with pytest.raises(ValueError, match="refusing ambiguous raw asset_id"):
            audit_v14_century_crypto_collisions(
                r_p1, market="US", allow_missing_binance_sources=True
            )

    # Case C: corrupt non-int string counts MUST NOT crash FeatureBlock.__init__, must fail closed!
    for idx_c, (sm_c, ex_c) in enumerate(
        [
            ({"n_equity_tickers": "bad", "n_crypto_tickers": 1, "crypto_id_offset": 1}, None),
            ({"n_equity_tickers": 1, "n_crypto_tickers": "bad", "crypto_id_offset": 1}, None),
            ({"n_equity_tickers": True, "n_crypto_tickers": 1, "crypto_id_offset": 1}, None),
            ({}, {"crypto_unified_rows": "bad"}),
        ]
    ):
        r_c, b_c = _mk_us_case(f"p11_case_c_{idx_c}", sm_c, ex_c)
        assert _detect_shifted_asset_id_remap(r_c, "US", 2) == (None, False, None, True)
        fb_c = FeatureBlock(b_c, grid_epochs=np.array([19500]), n_assets=2)
        with pytest.raises(ValueError, match="ambiguous raw asset_id"):
            fb_c.rows(19500, np.array([0, 1], dtype=np.int64))


def test_pass11a_p0_2_p1_2_p1_5_fredholm_prox_ghost_mu_and_zero_diag_psd() -> None:
    """11A P0-2 + P1-2 + P1-5: prox FP64 neutrality cert, dynamic mu, ghost mu_neutral, PSD."""
    from dataclasses import replace

    # 1. P0-2: FP64 2^54 + (-1.0) == 2^54 absorption MUST NEVER certify OPTIMAL (both paths!)
    w0_54 = np.array([float(2**54), 1.0, -float(2**54)], dtype=np.float64)
    st_early, w_early, _, _, kkt_early = solve_neutral_prox_step(
        v=np.zeros(3),
        w0=w0_54,
        u_min=np.array([-1.0, 0.0, 0.0]),
        u_max=np.zeros(3),
    )
    assert st_early == FredholmStatus.NUMERICAL_INCONCLUSIVE
    assert kkt_early >= 1.0 and float(w_early[0]) == float(2**54)

    st_loop, _, _, _, kkt_loop = solve_neutral_prox_step(
        v=w0_54,
        w0=w0_54,
        u_min=np.array([-1.0, 0.0, 0.0]),
        u_max=np.zeros(3),
    )
    assert st_loop == FredholmStatus.NUMERICAL_INCONCLUSIVE and kkt_loop >= 1.0

    # 2. P0-2: Feasible extreme-scale w0=[1e19, 1e19], gamma=[10, 10] brackets -> OPTIMAL!
    st_big, w_big, u_big, mu_big, kkt_big = solve_neutral_prox_step(
        v=np.zeros(2),
        w0=np.array([1e19, 1e19]),
        gamma_l2=np.array([10.0, 10.0]),
    )
    assert st_big == FredholmStatus.OPTIMAL
    assert kkt_big <= 1e-14 and np.allclose(w_big, [0.0, 0.0]) and abs(mu_big - 1e20) < 1e6
    assert np.allclose(u_big, [-1e19, -1e19])

    # 3. P0-2: Strictly infeasible w0=[5e-13], u in [0, 1], tol=1e-14 -> TRAPPED!
    st_inf, w_inf, u_inf, _, kkt_inf = solve_neutral_prox_step(
        v=np.zeros(1),
        w0=np.array([5e-13]),
        u_min=0.0,
        u_max=1.0,
        tol=1e-14,
    )
    assert st_inf == FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY
    assert np.allclose(w_inf, [5e-13]) and np.allclose(u_inf, [0.0]) and kkt_inf >= 4.99e-13

    # 4. P0-2: Unconverged max_iter=1 MUST return MAX_ITER_UNCONVERGED (never OPTIMAL!)
    st_mi, _, _, _, kkt_mi = solve_neutral_prox_step(
        v=np.array([10.0, -2.0]),
        w0=np.ones(2),
        c_l1=0.1,
        kappa_raw=np.array([2.0, 0.5]),
        u_min=-5.0,
        u_max=5.0,
        max_iter=1,
    )
    assert st_mi == FredholmStatus.MAX_ITER_UNCONVERGED and kkt_mi > 1e-2

    # 5. P0-2: Invalid alpha/tol/max_iter/negative convex costs/mismatched shapes fail closed!
    for bad_kw in (
        {"alpha": float("nan")},
        {"alpha": float("inf")},
        {"alpha": -1.0},
        {"alpha": 0.0},
        {"alpha": True},
        {"tol": float("nan")},
        {"tol": -1e-6},
        {"tol": True},
        {"max_iter": 0},
        {"max_iter": True},
        {"c_l1": -0.1},
        {"gamma_l2": -2.0},
        {"kappa_raw": -0.5},
    ):
        with pytest.raises((ValueError, TypeError)):
            solve_neutral_prox_step(v=np.array([1.0, -1.0]), w0=np.zeros(2), **bad_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty with equal size"):
        solve_neutral_prox_step(v=np.zeros(3), w0=np.zeros(2))

    # 6. P1-2: verify_kkt_residuals flags non-zero AND NaN ghost mu_neutral when neutrality disabled
    prob_nn = FredholmProblem(
        mu_hat=np.array([[0.1, -0.1]]),
        w0=np.zeros(2),
        u_min=-1.0,
        u_max=1.0,
        enforce_neutrality=False,
    )
    sol_nn = solve_fredholm_joint_kkt(prob_nn)
    assert sol_nn.status == FredholmStatus.OPTIMAL
    res_g5 = verify_kkt_residuals(
        prob_nn,
        sol_nn.W,
        sol_nn.U,
        replace(sol_nn.duals, mu_neutral=np.array([5.0])),
        zeta=sol_nn.zeta,
        s=sol_nn.s,
    )
    assert res_g5.complementarity >= 5.0 and res_g5.max_residual >= 5.0
    res_gnan = verify_kkt_residuals(
        prob_nn,
        sol_nn.W,
        sol_nn.U,
        replace(sol_nn.duals, mu_neutral=np.array([float("nan")])),
        zeta=sol_nn.zeta,
        s=sol_nn.s,
    )
    assert res_gnan.max_residual == math.inf

    # 7. P1-5: Indefinite zero-diag coupling block_diag(1e14, [[0, 5e-10], [5e-10, 0]]) fails!
    for bad_g in (
        np.array([[1e14, 0.0, 0.0], [0.0, 0.0, 5e-10], [0.0, 5e-10, 0.0]]),
        np.array([[1e14, 1e-10], [1e-10, 0.0]]),
    ):
        n_g = bad_g.shape[0]
        with pytest.raises(ValueError, match="positive semidefinite"):
            solve_fredholm_joint_kkt(
                FredholmProblem(
                    mu_hat=np.zeros((1, n_g)),
                    w0=np.zeros(n_g),
                    u_min=-np.inf,
                    u_max=np.inf,
                    G_sym=bad_g,
                    enforce_neutrality=False,
                )
            )


def test_pass11a_p1_3_and_p2_2_overlay_5_retry_and_pure_step5d_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """11A P1-3 + 11A-P2-2: 5 overlay retries never delete prior gen; Step 5d pure os.replace."""
    import hashlib
    import os
    import shutil

    import torch

    from mars_titan.data.crypto_unified_v14 import UnifiedCryptoPanel
    from mars_titan.data.csr_block_v14 import write_csr_feature_block
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from scripts.merge_crypto_into_v14 import merge_crypto_into_market_v14

    ep2 = np.array([19600, 19601], dtype=np.int64)

    def _mk_r(root_d: Path) -> None:
        eq_tks = ["AAPL", "MSFT"]
        eq_sha = hashlib.sha256(json.dumps(eq_tks).encode("utf-8")).hexdigest()
        (root_d / "grid" / "US").mkdir(parents=True)
        np.save(root_d / "grid" / "US" / "session_epochs.npy", ep2)
        (root_d / "grid" / "US" / "tickers.json").write_text(json.dumps(eq_tks))
        wc = SessionStoreWriter(root_d / "store" / "US" / "century", chunk_rows=10)
        wc.append({"day_int": torch.tensor(-15000), "asset_ids": torch.tensor([0])})
        wc.close()
        wm = SessionStoreWriter(
            root_d / "store" / "US" / "modern", chunk_rows=10, meta={"market": "US"}
        )
        for d in ep2:
            wm.append(
                {
                    "day_int": torch.tensor(int(d), dtype=torch.int64),
                    "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
                    "prices": torch.ones((2, 24), dtype=torch.float32),
                    "fundamentals": torch.ones((2, 19), dtype=torch.float32),
                    "macro": torch.ones((2, 18), dtype=torch.float32),
                    "news": torch.zeros((2, 8), dtype=torch.float32),
                    "charts": torch.ones((2, 16), dtype=torch.float32),
                    "physics_v4": torch.ones((2, 80), dtype=torch.float32),
                    "exposures": torch.ones((2, 4), dtype=torch.float32),
                    "rmt_loadings": torch.ones((2, 5), dtype=torch.float32),
                    "context": torch.ones((2, 8), dtype=torch.float32),
                    "high_snr_context": torch.ones((2, 8), dtype=torch.float32),
                    "modality_mask": torch.ones((2, 5), dtype=torch.float32),
                    "modality_age": torch.zeros((2, 5), dtype=torch.float32),
                    "target_returns": torch.zeros((2, 6), dtype=torch.float32),
                    "horizon_mask": torch.ones((2, 6), dtype=torch.float32),
                    "target_valid_mask": torch.ones((2,), dtype=torch.bool),
                    "is_investable_liq": torch.ones((2,), dtype=torch.bool),
                    "realized_vol": torch.full((2,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((2,), 1e7, dtype=torch.float32),
                    "price_raw": torch.full((2,), 100.0, dtype=torch.float32),
                    "vol_raw": torch.full((2,), 1e5, dtype=torch.float32),
                    "dollar_vol_raw": torch.full((2,), 1e7, dtype=torch.float32),
                    "is_microcap_spike_flag": torch.zeros((2,), dtype=torch.bool),
                }
            )
        wm.close()
        write_csr_feature_block(
            root_d / "blocks" / "US" / "quant34_v2",
            indptr=np.array([0, 2, 4], dtype=np.int64),
            asset_ids=np.array([0, 1, 0, 1], dtype=np.int32),
            features=np.arange(4 * 34, dtype=np.float32).reshape(4, 34) * 0.01 + 0.1,
            mask=np.ones((4, 34), dtype=np.uint8),
            feature_names=tuple(f"f{i}" for i in range(34)),
            session_epochs=ep2,
            n_assets=2,
            extra={"tickers_sha256": eq_sha},
            bitpack_mask=False,
            allow_dead_columns=True,
        )

    p_c = UnifiedCryptoPanel(
        market="US",
        session_epochs=ep2,
        symbols=["BTCUSDT"],
        open_p=np.array([[100.0], [105.0]]),
        high_p=np.array([[110.0], [115.0]]),
        low_p=np.array([[95.0], [100.0]]),
        close_p=np.array([[100.0], [105.0]]),
        base_vol=np.full((2, 1), 1e4),
        quote_vol=np.full((2, 1), 1e6),
        taker_buy_qv=np.full((2, 1), 5e5),
        rv_1h=np.full((2, 1), 0.01),
        bpv_1h=np.full((2, 1), 0.01),
        n_1h_bars=np.full((2, 1), 24, dtype=np.int16),
        source_code=np.ones((2, 1), dtype=np.int8),
        perp_close=np.array([[100.0], [105.0]]),
        perp_funding_24h=np.full((2, 1), 0.0001),
        prem_index_close=np.zeros((2, 1)),
        oi_value=np.full((2, 1), 1e7),
        toptrader_ls_pos=np.ones((2, 1)),
        taker_ls_vol_ratio=np.ones((2, 1)),
        hourly_bars={"si": np.zeros(0, dtype=np.int64)},
        metadata={"um_perp_only_symbols": []},
    )

    # 1. P1-3: 5 consecutive interrupted overlay merges with prune_old_generations=False
    r5 = tmp_path / "ov5"
    _mk_r(r5)
    pre_mod = (r5 / "store" / "US" / "modern" / "manifest.json").read_bytes()
    seen_ovs: list[str] = []
    gen2_sentinel: Path | None = None
    for attempt in range(5):
        merge_crypto_into_market_v14(
            market="US",
            data_root=r5,
            panel=p_c,
            csr_mode="overlay",
            allow_dead_on_derivs=True,
            prune_old_generations=False,
        )
        ov_cur = json.loads((r5 / "blocks" / "US" / "quant34_v2" / "manifest.json").read_text())[
            "overlay_dir"
        ]
        seen_ovs.append(ov_cur)
        if attempt == 1:
            gen2_sentinel = r5 / "blocks" / "US" / "quant34_v2" / ov_cur / ".sentinel"
            gen2_sentinel.write_text("preserved")
        if attempt < 4:
            (r5 / "store" / "US" / "modern" / "manifest.json").write_bytes(pre_mod)
    assert len(set(seen_ovs)) == 5, f"expected 5 distinct overlay dirs, got {seen_ovs}"
    assert gen2_sentinel is not None and gen2_sentinel.read_text() == "preserved"

    # 2. 11A-P2-2: Step 5d executes ZERO shutil.rmtree and ZERO read_bytes between first & last swap
    for mode in ("overlay", "flat"):
        rm = tmp_path / f"barrier_{mode}"
        _mk_r(rm)
        # Seed pre-existing registry + pre-existing derivs + stale .old_{pid} dir to trigger paths
        (rm / "grid" / "US" / "asset_descriptor_registry.json").write_text("{}")
        (rm / "blocks" / "US" / "crypto_asset_derivs_v14").mkdir(parents=True)
        (rm / "blocks" / "US" / f".crypto_asset_derivs_v14.old_{os.getpid()}").mkdir(parents=True)
        (rm / "blocks" / "US" / f".quant34_v2.old_{os.getpid()}").mkdir(parents=True)

        events: list[tuple[str, str]] = []
        orig_replace = os.replace
        orig_rmtree = shutil.rmtree
        orig_read_bytes = Path.read_bytes

        def _rec_replace(src: object, dst: object, _o=orig_replace, _ev=events) -> None:
            _ev.append(("replace", str(dst)))
            _o(src, dst)

        def _rec_rmtree(path: object, *a: object, _o=orig_rmtree, _ev=events, **kw: object) -> None:
            _ev.append(("rmtree", str(path)))
            _o(path, *a, **kw)

        def _rec_read_bytes(self_p: Path, _o=orig_read_bytes, _ev=events) -> bytes:
            _ev.append(("read_bytes", str(self_p)))
            return _o(self_p)

        monkeypatch.setattr(os, "replace", _rec_replace)
        monkeypatch.setattr(shutil, "rmtree", _rec_rmtree)
        monkeypatch.setattr(Path, "read_bytes", _rec_read_bytes)
        merge_crypto_into_market_v14(
            market="US",
            data_root=rm,
            panel=p_c,
            csr_mode=mode,
            allow_dead_on_derivs=True,
            prune_old_generations=False,
        )
        monkeypatch.undo()
        t_idx = next(
            i for i, (k, d) in enumerate(events) if k == "replace" and d.endswith("tickers.json")
        )
        m_idx = next(
            i
            for i, (k, d) in enumerate(events)
            if k == "replace" and d.endswith("modern/manifest.json")
        )
        mid_ops = [k for k, _ in events[t_idx : m_idx + 1] if k != "replace"]
        assert mid_ops == [], f"mode={mode}: non-replace ops inside Step 5d barrier: {mid_ops}"


def test_pass11a_p1_4_crypto_exact_1e30_boundary_and_quant34_scale_invariance() -> None:
    """11A P1-4: exact 1e-30 boundary + quant34_v2 scale invariance across 1e-30..100."""
    from mars_titan.data.crypto_unified_v14 import (
        UnifiedCryptoPanel,
        compute_crypto_per_asset_blocks,
    )

    t_len = 40
    ep = np.arange(19000, 19000 + t_len, dtype=np.int64)
    z = np.zeros((t_len, 1), dtype=np.float64)
    empty_hb = {
        k: np.zeros(0, dtype=np.int64 if k in ("si", "ai", "ts_ms") else np.float64)
        for k in ("si", "ai", "ts_ms", "o", "h", "l", "c", "bv", "qv", "tbqv")
    }

    def _mk_p(
        o: np.ndarray,
        h: np.ndarray,
        lo: np.ndarray,
        c: np.ndarray,
        bv: np.ndarray,
        qv: np.ndarray,
    ) -> UnifiedCryptoPanel:
        return UnifiedCryptoPanel(
            market="US",
            session_epochs=ep,
            symbols=["SHIBUSDT"],
            open_p=o,
            high_p=h,
            low_p=lo,
            close_p=c,
            base_vol=bv,
            quote_vol=qv,
            taker_buy_qv=0.5 * qv,
            rv_1h=z,
            bpv_1h=z,
            n_1h_bars=z.astype(np.int16),
            source_code=np.ones((t_len, 1), dtype=np.int8),
            perp_close=z,
            perp_funding_24h=z,
            prem_index_close=z,
            oi_value=z,
            toptrader_ls_pos=z,
            taker_ls_vol_ratio=z,
            hourly_bars=empty_hb,
            metadata={},
        )

    # 1. Exact traded boundary o=c=l=1e-30, h=2e-30, qv=1e-2, bv=1e28 vs 100..200
    o0 = np.full((t_len, 1), 1.0)
    h0 = np.full((t_len, 1), 2.0)
    qv_sm = np.full((t_len, 1), 1e-2)
    b_ref = compute_crypto_per_asset_blocks(
        _mk_p(o0 * 100.0, h0 * 100.0, o0 * 100.0, o0 * 100.0, np.full((t_len, 1), 1e-4), qv_sm)
    )
    b_30 = compute_crypto_per_asset_blocks(
        _mk_p(o0 * 1e-30, h0 * 1e-30, o0 * 1e-30, o0 * 1e-30, np.full((t_len, 1), 1e28), qv_sm)
    )
    for blk in ("quant34_v2", "intraday_10tf_v2", "intraday_traj_v2"):
        assert float(np.abs(b_ref[blk][0] - b_30[blk][0]).max()) < 1e-5
        assert np.array_equal(b_ref[blk][1], b_30[blk][1])

    # 2. quant34_v2 scale invariance across 1e-10..1e-30 with moderate base_vol=1e3
    ti = np.arange(t_len)[:, None]
    oa = np.where(ti % 2 == 0, 1.0, 1.5)
    ca = np.where(ti % 2 == 0, 1.8, 1.2)
    qv_p = np.full((t_len, 1), 1e5)
    bv_3 = np.full((t_len, 1), 1e3)
    q_ref = compute_crypto_per_asset_blocks(
        _mk_p(oa * 100.0, h0 * 100.0, o0 * 100.0, ca * 100.0, bv_3, qv_p)
    )["quant34_v2"][0]
    for sc in (1e-10, 1e-15, 1e-25, 1e-30):
        q_sc = compute_crypto_per_asset_blocks(
            _mk_p(oa * sc, h0 * sc, o0 * sc, ca * sc, bv_3, qv_p)
        )["quant34_v2"][0]
        assert float(np.abs(q_ref - q_sc).max()) < 1e-5


def test_pass11a_p1_6_to_p1_9_and_p2_1_indifference_calendar_dlret_bool_guards() -> None:
    """11A P1-6..P1-9 + 11A-P2-1: bool/enum/bounds guards across indifference/cal/DLRET/TLV."""
    from dataclasses import replace

    # 1. P1-6: IndifferenceBoundsInput rejects non-bool intraday/book flags & bool currencies
    base_ib = IndifferenceBoundsInput(
        base_currency_id=840,
        primary_currency_id=840,
        primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
        return_kind=ReturnKind.RAW_SIMPLE,
        raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
        fx_mode=FxMode.FX_HEDGED_FROZEN,
        p_mid_primary=100.0,
        p_ask_primary=100.05,
        p_bid_primary=99.95,
        r_hat_cons_long=0.05,
        r_hat_cons_short=-0.05,
        reference_notional_base=10_000.0,
    )
    for bad_ib in (
        {"is_intraday_order": "false"},
        {"has_l1_l2_book": "false"},
        {"base_currency_id": True},
        {"primary_currency_id": False},
    ):
        with pytest.raises(TypeError):
            replace(base_ib, **bad_ib)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HedgeLegSpec(
            hedge_currency_id=True,  # type: ignore[arg-type]
            instrument_type=InstrumentType.INDEX_ETF_HEDGE,
            p_mid_hedge=100.0,
            p_in_hedge=100.0,
            r_mkt_scen=0.01,
        )

    # 2. P1-7: Tiny positive b_eff=1e-200 emits UNBOUNDED_ZERO_IMPACT + finite 0.0 on MT15 wire
    tiny_ib = replace(
        base_ib,
        adv_base_primary=1e100,
        sigma_daily_primary=1e-50,
        y_impact_primary=1e-100,
        phi_max_primary=1e-90,
    )
    res_tiny = compute_indifference_bounds(tiny_ib)
    assert res_tiny.long_sizes.cap_kind_breakeven == CapKind.UNBOUNDED_ZERO_IMPACT
    assert res_tiny.long_sizes.q_breakeven_wire == 0.0
    assert res_tiny.long_sizes.cap_kind_marg == CapKind.UNBOUNDED_ZERO_IMPACT
    assert res_tiny.long_sizes.q_marg_wire == 0.0
    wire_tiny = IndifferenceWirePayload.from_bounds_result(res_tiny, side=res_tiny.side)
    assert wire_tiny.q_breakeven == 0.0 and wire_tiny.q_marg == 0.0
    assert math.isfinite(wire_tiny.q_max) and math.isfinite(wire_tiny.q_star_rec)

    # 3. P1-8: build_shifted_h1y_pre2024_calendar & verify_zero_overlap_and_seal reject bad bounds
    ep_us = np.arange(15000, 19720, dtype=np.int64)
    for bad_cal_fn in (
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ, n_val=-5),
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ, n_cal=0),
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ, n_eval=-1),
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ, n_val=True),  # type: ignore[arg-type]
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, True),  # type: ignore[arg-type]
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, "1"),  # type: ignore[arg-type]
        lambda: build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ, embargo_sessions=True),  # type: ignore[arg-type]
    ):
        with pytest.raises((ValueError, TypeError)):
            bad_cal_fn()
    good_cal = build_shifted_h1y_pre2024_calendar(ep_us, MarketId.US_EQ)
    bad_val_pw = replace(good_cal.val, start_idx=good_cal.val.end_idx + 2, n_decisions=-1)
    with pytest.raises(ValueError, match="invalid phase window"):
        replace(good_cal, val=bad_val_pw).verify_zero_overlap_and_seal()

    # 4. P1-9: resolve_delisting_return validates eps_ruin in [0.0, 1.0)
    ev_bk = DelistingEvent(1, "NYSE", 10.0, observed_dlret=-1.0)
    for bad_eps in (float("nan"), float("inf"), -0.1, 1.0, 2.0, True):
        with pytest.raises((ValueError, TypeError)):
            resolve_delisting_return(ev_bk, eps_ruin=bad_eps)  # type: ignore[arg-type]
    res_bk = resolve_delisting_return(ev_bk, eps_ruin=0.0)
    assert res_bk.is_ruin_terminal is True and res_bk.wealth_factor_fp64 == 0.0

    # 5. 11A-P2-1: bool rejected on DelistingEvent.asset_uid & FxAndCurrencyPayload ISO currencies
    with pytest.raises(TypeError, match="asset_uid"):
        DelistingEvent(True, "NYSE", 10.0)  # type: ignore[arg-type]
    for bad_fx in ({"base_ccy": True}, {"prim_ccy": False}, {"hedge_ccy_opt": True}):
        fx_kw: dict[str, object] = {
            "base_ccy": 840,
            "prim_ccy": 840,
            "hedge_ccy_opt": None,
            "fx_mode": FxMode.FX_HEDGED_FROZEN,
            "fx_in_prim": 1.0,
            "fx_out_scen_prim": 1.0,
            "fx_in_hedge_opt": None,
            "fx_out_scen_hedge_opt": None,
            "mult_prim_micro": 1_000_000,
            "mult_hedge_micro_opt": None,
        }
        fx_kw.update(bad_fx)
        with pytest.raises(TypeError):
            FxAndCurrencyPayload(**fx_kw)  # type: ignore[arg-type]


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    scale_exp=st.integers(min_value=-6, max_value=20),
    gam_val=st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    b_exp=st.integers(min_value=-250, max_value=-1),
    slack_val=st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_11a_prox_certification_and_capacity_wire_finiteness(
    scale_exp: int, gam_val: float, b_exp: int, slack_val: float
) -> None:
    """#1694 + 11A P0-2 + P1-7: OPTIMAL implies exact Fraction KKT <= tol; wire always finite."""
    from fractions import Fraction

    # 1. Whenever solve_neutral_prox_step certifies OPTIMAL, exact Fraction sum(w) <= tol!
    sc = 10.0**scale_exp
    st_p, w_p, _, _, kkt_p = solve_neutral_prox_step(
        v=np.zeros(2),
        w0=np.array([sc, sc]),
        gamma_l2=np.array([gam_val, gam_val]),
        tol=1e-12,
    )
    if st_p == FredholmStatus.OPTIMAL:
        exact_sum = abs(float(sum((Fraction(float(x)) for x in w_p.tolist()), Fraction(0))))
        assert exact_sum <= 1e-12 and kkt_p <= 1e-12

    # 2. compute_capacity_sizes ALWAYS produces strictly finite wire quantities even for tiny b
    cap = compute_capacity_sizes(
        slack=slack_val,
        b_sqrt_eff=10.0**b_exp,
        a_quad_eff=0.0,
        q_risk_cap=1e9,
    )
    assert math.isfinite(cap.q_breakeven_wire) and math.isfinite(cap.q_marg_wire)
    if cap.cap_kind_breakeven == CapKind.UNBOUNDED_ZERO_IMPACT:
        assert cap.q_breakeven_wire == 0.0
    if cap.cap_kind_marg == CapKind.UNBOUNDED_ZERO_IMPACT:
        assert cap.q_marg_wire == 0.0

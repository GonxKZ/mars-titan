"""Unit & integration tests for Unified Full-Crypto V14 (US, CN, and 24/7 CRYPTO)."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_crypto_24x7_v14 import build_crypto_24x7_store_and_blocks_v14  # noqa: E402
from merge_crypto_into_v14 import merge_crypto_into_market_v14  # noqa: E402

from mars_titan.data.crypto_context_v2_v14 import (  # noqa: E402
    MS_PER_DAY,
    MS_PER_HOUR,
    WEEKEND_GAP_CONTEXT_CHANNELS,
    build_aligned_panel_from_arrays,
    compute_crypto_context_v2,
)
from mars_titan.data.crypto_context_v13 import PRE_2024_EPOCH_DAY, SealViolationError  # noqa: E402
from mars_titan.data.crypto_unified_v14 import (  # noqa: E402
    CRYPTO_ASSET_DERIVS_BLOCK_NAME,
    CRYPTO_ASSET_DERIVS_NUM_FEATURES,
    CRYPTO_INTRADAY_6TF_FLAT_NAMES,
    CRYPTO_QUANT34_EQUITY_ONLY_COLS,
    CRYPTO_TA_STAT_EQUITY_ONLY_COLS,
    CRYPTO_TRAJ_SLICES_BY_MARKET,
    build_unified_crypto_panel_from_arrays,
    compute_crypto_asset_derivs_v14,
    compute_crypto_causal_flags,
    compute_crypto_causal_targets,
    compute_crypto_per_asset_blocks,
    is_tradable_crypto_symbol,
    resolve_perp_to_spot_alias,
    session_close_cutoff_utc_ms_unified,
    summarize_three_way_slices,
    write_crypto_asset_derivs_csr,
)
from mars_titan.data.csr_block_v14 import write_csr_feature_block  # noqa: E402
from mars_titan.data.multires_10tf_vectorized_v13 import TRAJ_FEATURES_6  # noqa: E402
from mars_titan.data.quant34_and_10tf_v14 import (  # noqa: E402
    INTRADAY_10TF_V2_FLAT_NAMES,
    QUANT34_FEATURE_NAMES,
    dense_panel_to_csr,
)
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter  # noqa: E402
from mars_titan.data.ta_stat_factor_v14 import TA_STAT_FACTOR_NAMES  # noqa: E402

_EPOCH_ORIGIN = dt.date(1970, 1, 1)


def _iso_day(iso: str) -> int:
    return (dt.date.fromisoformat(iso) - _EPOCH_ORIGIN).days


def _weekday_epochs(start_day: int, n_weekdays: int) -> np.ndarray:
    """Return ``n_weekdays`` strictly increasing Mon-Fri epoch days starting >= ``start_day``."""
    out: list[int] = []
    cur = int(start_day)
    while len(out) < int(n_weekdays):
        if ((cur + 3) % 7) <= 4:
            out.append(cur)
        cur += 1
    return np.asarray(out, dtype=np.int64)


def _make_synthetic_crypto_streams(
    start_day: int,
    n_cal_days: int,
    *,
    seed: int = 123,
    include_bad_symbols: bool = False,
    include_v11_stitch: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate deterministic pre-2024 synthetic 1h spot, perp, funding & derivs streams."""
    rng = np.random.default_rng(seed)
    # 6 diverse real-style spot coins (including sub-$1 XRP/DOGE/SHIB, high-price YFI, USTC)
    spot_specs = [
        ("BTCUSDT", 30_000.0, 8e8),
        ("ETHUSDT", 2_000.0, 5e8),
        ("XRPUSDT", 0.50, 2e8),
        ("DOGEUSDT", 0.08, 1.5e8),
        ("SHIBUSDT", 0.000012, 1.2e8),
        ("YFIUSDT", 30_000.0, 3e6),  # only ~100 coins/day, $3M quote volume!
        ("USTCUSDT", 0.03, 5e6),  # kept depegged history!
        ("TINYUSDT", 0.25, 1e4),  # illiquid coin (< $50k dvol)
    ]
    if include_bad_symbols:
        spot_specs.extend(
            [
                ("BTCUPUSDT", 50.0, 1e7),  # leveraged token -> must be dropped
                ("USDCUSDT", 1.0, 9e7),  # USD-pegged stable -> must be dropped
                ("BUSDUSDT", 1.0, 2e8),  # USD-pegged stable -> must be dropped
            ]
        )

    s_sym, s_b0, s_b1, s_o, s_h, s_l, s_c, s_v, s_qv, s_tb = ([] for _ in range(10))
    v11_sym, v11_b0, v11_b1, v11_o, v11_h, v11_l, v11_c, v11_v, v11_qv = ([] for _ in range(9))

    stitch_split_day = start_day + 20 if include_v11_stitch else start_day - 1

    # Generate hourly spot bars across [start_day, start_day + n_cal_days)
    for sym, px0, qv_day in spot_specs:
        px = px0
        for d in range(start_day, start_day + n_cal_days):
            if include_v11_stitch and sym in ("BTCUSDT", "ETHUSDT") and d < stitch_split_day:
                ret_d = float(rng.normal(0.0005, 0.02))
                o_d = px
                c_d = max(px * np.exp(ret_d), 1e-8)
                h_d = max(o_d, c_d) * 1.015
                l_d = min(o_d, c_d) * 0.985
                qv_d = qv_day * float(rng.uniform(0.7, 1.3))
                v11_sym.append(sym)
                v11_b0.append(d * MS_PER_DAY)
                v11_b1.append((d + 1) * MS_PER_DAY - 1)
                v11_o.append(o_d)
                v11_h.append(h_d)
                v11_l.append(l_d)
                v11_c.append(c_d)
                v11_v.append(qv_d / c_d)
                v11_qv.append(qv_d)
                px = c_d
                continue
            for hr in range(24):
                b0 = d * MS_PER_DAY + hr * MS_PER_HOUR
                b1 = b0 + MS_PER_HOUR - 1
                step = float(rng.normal(0.0, 0.004))
                o_h = px
                c_h = max(px * np.exp(step), 1e-9)
                h_h = max(o_h, c_h) * float(rng.uniform(1.001, 1.012))
                l_h = min(o_h, c_h) * float(rng.uniform(0.988, 0.999))
                qv_h = (qv_day / 24.0) * float(rng.uniform(0.6, 1.5))
                s_sym.append(sym)
                s_b0.append(b0)
                s_b1.append(b1)
                s_o.append(o_h)
                s_h.append(h_h)
                s_l.append(l_h)
                s_c.append(c_h)
                s_v.append(qv_h / c_h)
                s_qv.append(qv_h)
                s_tb.append(qv_h * float(rng.uniform(0.35, 0.65)))
                px = c_h

    # Perp 1h: BTCUSDT, ETHUSDT, 1000SHIBUSDT (alias -> SHIBUSDT!), and BSVUSDT (UM-perp-only!)
    perp_specs = [
        ("BTCUSDT", 30_010.0, 9e8),
        ("ETHUSDT", 2_002.0, 6e8),
        ("1000SHIBUSDT", 0.01205, 1.5e8),  # 1000x price of SHIBUSDT -> maps to SHIBUSDT
        ("BSVUSDT", 45.0, 3e7),  # distinct UM-perp-only asset!
    ]
    p_sym, p_b0, p_b1, p_o, p_h, p_l, p_c, p_v, p_qv = ([] for _ in range(9))
    f_sym, f_ts, f_rate = [], [], []
    pr_sym, pr_ts, pr_cls = [], [], []
    m_sym, m_ts, m_oi, m_tt, m_tk = [], [], [], [], []

    for sym, px0, qv_day in perp_specs:
        px = px0
        oi = qv_day * 0.4
        for d in range(start_day, start_day + n_cal_days):
            for hr in range(24):
                b0 = d * MS_PER_DAY + hr * MS_PER_HOUR
                b1 = b0 + MS_PER_HOUR - 1
                step = float(rng.normal(0.0, 0.0042))
                o_h = px
                c_h = max(px * np.exp(step), 1e-9)
                h_h = max(o_h, c_h) * 1.005
                l_h = min(o_h, c_h) * 0.995
                qv_h = (qv_day / 24.0) * float(rng.uniform(0.7, 1.3))
                p_sym.append(sym)
                p_b0.append(b0)
                p_b1.append(b1)
                p_o.append(o_h)
                p_h.append(h_h)
                p_l.append(l_h)
                p_c.append(c_h)
                p_v.append(qv_h / c_h)
                p_qv.append(qv_h)
                px = c_h

                pr_sym.append(sym)
                pr_ts.append(b1)
                pr_cls.append(float(rng.normal(0.0004, 0.0008)))

                oi = max(oi * np.exp(float(rng.normal(0.0002, 0.005))), 1e5)
                m_sym.append(sym)
                m_ts.append(b1)
                m_oi.append(oi)
                m_tt.append(float(rng.uniform(0.7, 1.8)))
                m_tk.append(float(rng.uniform(0.6, 1.6)))

                if hr in (0, 8, 16):
                    f_sym.append(sym)
                    f_ts.append(b0)
                    f_rate.append(float(rng.normal(0.00015, 0.00025)))

    out: dict[str, dict[str, np.ndarray]] = {
        "spot_1h": {
            "symbol": np.asarray(s_sym),
            "bar_start_ts_ms": np.asarray(s_b0, dtype=np.int64),
            "bar_end_ts_ms": np.asarray(s_b1, dtype=np.int64),
            "open": np.asarray(s_o, dtype=np.float64),
            "high": np.asarray(s_h, dtype=np.float64),
            "low": np.asarray(s_l, dtype=np.float64),
            "close": np.asarray(s_c, dtype=np.float64),
            "volume": np.asarray(s_v, dtype=np.float64),
            "quote_volume": np.asarray(s_qv, dtype=np.float64),
            "taker_buy_quote_volume": np.asarray(s_tb, dtype=np.float64),
        },
        "perp_1h": {
            "symbol": np.asarray(p_sym),
            "bar_start_ts_ms": np.asarray(p_b0, dtype=np.int64),
            "bar_end_ts_ms": np.asarray(p_b1, dtype=np.int64),
            "open": np.asarray(p_o, dtype=np.float64),
            "high": np.asarray(p_h, dtype=np.float64),
            "low": np.asarray(p_l, dtype=np.float64),
            "close": np.asarray(p_c, dtype=np.float64),
            "volume": np.asarray(p_v, dtype=np.float64),
            "quote_volume": np.asarray(p_qv, dtype=np.float64),
        },
        "funding": {
            "symbol": np.asarray(f_sym),
            "funding_ts_ms": np.asarray(f_ts, dtype=np.int64),
            "funding_rate": np.asarray(f_rate, dtype=np.float64),
        },
        "derivs_prem": {
            "symbol": np.asarray(pr_sym),
            "close_time_ms": np.asarray(pr_ts, dtype=np.int64),
            "close": np.asarray(pr_cls, dtype=np.float64),
        },
        "derivs_metrics": {
            "symbol": np.asarray(m_sym),
            "ts_end_ms": np.asarray(m_ts, dtype=np.int64),
            "open_interest_value": np.asarray(m_oi, dtype=np.float64),
            "toptrader_ls_pos": np.asarray(m_tt, dtype=np.float64),
            "taker_ls_vol_ratio": np.asarray(m_tk, dtype=np.float64),
        },
    }
    if v11_sym:
        out["spot_v11_1d"] = {
            "symbol": np.asarray(v11_sym),
            "bar_start_ts_ms": np.asarray(v11_b0, dtype=np.int64),
            "bar_end_ts_ms": np.asarray(v11_b1, dtype=np.int64),
            "open": np.asarray(v11_o, dtype=np.float64),
            "high": np.asarray(v11_h, dtype=np.float64),
            "low": np.asarray(v11_l, dtype=np.float64),
            "close": np.asarray(v11_c, dtype=np.float64),
            "volume": np.asarray(v11_v, dtype=np.float64),
            "quote_volume": np.asarray(v11_qv, dtype=np.float64),
        }
    return out


# ---------------------------------------------------------------------------
# 1. Seal & Universe Hygiene Tests
# ---------------------------------------------------------------------------


def test_seal_rejects_2024_and_holdout_paths(tmp_path: Path) -> None:
    d0 = _iso_day("2023-12-28")
    bad_epochs = np.array([d0, PRE_2024_EPOCH_DAY], dtype=np.int64)
    with pytest.raises((SealViolationError, ValueError, RuntimeError)):
        session_close_cutoff_utc_ms_unified("US", bad_epochs)
    with pytest.raises((SealViolationError, ValueError, RuntimeError)):
        session_close_cutoff_utc_ms_unified("CRYPTO", bad_epochs)

    # Post-2023 bar timestamp rejected even on pre-2024 session_epochs
    ok_epochs = np.array([_iso_day("2023-12-28"), _iso_day("2023-12-29")], dtype=np.int64)
    bad_spot = {
        "symbol": np.array(["BTCUSDT"]),
        "bar_start_ts_ms": np.array([PRE_2024_EPOCH_DAY * MS_PER_DAY], dtype=np.int64),
        "bar_end_ts_ms": np.array([PRE_2024_EPOCH_DAY * MS_PER_DAY + 3599_999], dtype=np.int64),
        "open": np.array([42_000.0]),
        "high": np.array([42_500.0]),
        "low": np.array([41_900.0]),
        "close": np.array([42_200.0]),
        "volume": np.array([100.0]),
        "quote_volume": np.array([4.2e6]),
    }
    with pytest.raises(SealViolationError):
        build_unified_crypto_panel_from_arrays(
            market="US", session_epochs=ok_epochs, spot_1h=bad_spot
        )

    # Sealed holdout_2024 output path refused
    sealed_out = tmp_path / "holdout_2024" / "crypto"
    with pytest.raises((SealViolationError, ValueError, RuntimeError)):
        write_crypto_asset_derivs_csr(
            sealed_out,
            features=np.zeros((2, 1, CRYPTO_ASSET_DERIVS_NUM_FEATURES), dtype=np.float32),
            mask=np.zeros((2, 1, CRYPTO_ASSET_DERIVS_NUM_FEATURES), dtype=np.uint8),
            session_epochs=ok_epochs,
            crypto_symbols=["BTCUSDT"],
            allow_dead_columns=True,
        )


def test_universe_hygiene_aliases_and_collision_guard() -> None:
    assert not is_tradable_crypto_symbol("BTCUPUSDT")
    assert not is_tradable_crypto_symbol("ETHDOWNUSDT")
    assert not is_tradable_crypto_symbol("USDCUSDT", exclude_usd_stables=True)
    assert is_tradable_crypto_symbol("USDCUSDT", exclude_usd_stables=False)
    assert is_tradable_crypto_symbol("USTUSDT", exclude_usd_stables=True)
    assert is_tradable_crypto_symbol("USTCUSDT", exclude_usd_stables=True)
    assert resolve_perp_to_spot_alias("1000SHIBUSDT", {"SHIBUSDT", "BTCUSDT"}) == "SHIBUSDT"
    assert resolve_perp_to_spot_alias("1000RATSUSDT", {"SHIBUSDT", "BTCUSDT"}) == "1000RATSUSDT"

    d0 = _iso_day("2023-06-01")
    se = np.arange(d0, d0 + 10, dtype=np.int64)
    streams = _make_synthetic_crypto_streams(d0 - 1, 12, include_bad_symbols=True)
    panel = build_unified_crypto_panel_from_arrays(
        market="US",
        session_epochs=se,
        spot_1h=streams["spot_1h"],
        perp_1h=streams["perp_1h"],
        funding=streams["funding"],
        derivs_prem=streams["derivs_prem"],
        derivs_metrics=streams["derivs_metrics"],
        exclude_usd_stables=True,
        include_um_perp_only=True,
    )
    sym_set = set(panel.symbols)
    assert "BTCUPUSDT" not in sym_set
    assert "USDCUSDT" not in sym_set
    assert "BUSDUSDT" not in sym_set
    assert "1000SHIBUSDT" not in sym_set  # aliased onto SHIBUSDT!
    assert {"BTCUSDT", "ETHUSDT", "SHIBUSDT", "USTCUSDT", "BSVUSDT"}.issubset(sym_set)
    # 1000SHIBUSDT funding/OI/perp_close attached directly onto SHIBUSDT!
    shib_j = panel.symbols.index("SHIBUSDT")
    assert np.isfinite(panel.perp_close[:, shib_j]).all()
    assert np.isfinite(panel.oi_value[:, shib_j]).all()
    # Scaled 1000* perp close matches spot price order of magnitude (~1e-5, NOT 0.012!)
    assert float(np.nanmedian(panel.perp_close[:, shib_j])) < 1e-3

    # Equity ticker collision fails closed
    with pytest.raises(ValueError, match="collision"):
        build_unified_crypto_panel_from_arrays(
            market="US",
            session_epochs=se,
            spot_1h=streams["spot_1h"],
            existing_equity_tickers=["AAPL", "BTCUSDT"],
        )


# ---------------------------------------------------------------------------
# 2. Exact 0.0 Future-Mutation Causality Test (US 16:00 ET, CN 07:00 UTC, CRYPTO 00:00 UTC)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "market,start_iso",
    [
        ("US", "2023-03-06"),  # spans US DST switch (EST 21:00 UTC -> EDT 20:00 UTC)!
        ("US", "2023-11-20"),  # spans Thanksgiving early close 2023-11-24 (13:00 ET = 18:00 UTC)!
        ("CN", "2023-05-01"),  # exact 07:00 UTC Shanghai close!
        ("CRYPTO", "2023-06-01"),  # exact 00:00 UTC next-day cutoff!
    ],
)
def test_strict_causality_zero_future_mutation_diff(market: str, start_iso: str) -> None:
    d0 = _iso_day(start_iso)
    # 30 consecutive trading days (Mon-Fri for US/CN; full 7-day Sat-Sun for CRYPTO)
    se = np.arange(d0, d0 + 30, dtype=np.int64) if market == "CRYPTO" else _weekday_epochs(d0, 30)
    span_days = int(se[-1] - d0) + 5
    streams_a = _make_synthetic_crypto_streams(d0 - 2, span_days, seed=77)
    streams_b = {k: {fk: fv.copy() for fk, fv in v.items()} for k, v in streams_a.items()}

    cutoffs = session_close_cutoff_utc_ms_unified(market, se)
    probe_idx = 20
    probe_cutoff = int(cutoffs[probe_idx])

    # Violently mutate EVERY bar/funding/metric strictly AFTER probe_cutoff (1ms+ into future!)
    for fam in ("spot_1h", "perp_1h"):
        after = streams_b[fam]["bar_end_ts_ms"] >= probe_cutoff
        assert bool(after.any())
        for col in ("open", "high", "low", "close", "volume", "quote_volume"):
            streams_b[fam][col][after] *= 7.5
    f_after = streams_b["funding"]["funding_ts_ms"] > probe_cutoff
    streams_b["funding"]["funding_rate"][f_after] = 0.09
    pr_after = streams_b["derivs_prem"]["close_time_ms"] >= probe_cutoff
    streams_b["derivs_prem"]["close"][pr_after] = -0.25
    m_after = streams_b["derivs_metrics"]["ts_end_ms"] >= probe_cutoff
    streams_b["derivs_metrics"]["open_interest_value"][m_after] *= 9.0
    streams_b["derivs_metrics"]["toptrader_ls_pos"][m_after] = 9.9
    streams_b["derivs_metrics"]["taker_ls_vol_ratio"][m_after] = 8.8

    pa = build_unified_crypto_panel_from_arrays(market=market, session_epochs=se, **streams_a)
    pb = build_unified_crypto_panel_from_arrays(market=market, session_epochs=se, **streams_b)

    sl = slice(0, probe_idx + 1)
    for attr in ("open_p", "high_p", "low_p", "close_p", "quote_vol", "perp_close", "oi_value"):
        va, vb = getattr(pa, attr)[sl], getattr(pb, attr)[sl]
        np.testing.assert_array_equal(np.isnan(va), np.isnan(vb))
        np.testing.assert_allclose(
            np.nan_to_num(va), np.nan_to_num(vb), rtol=0.0, atol=0.0, err_msg=f"leak in {attr}"
        )

    # Check per-coin derivatives block & all 4 per-asset CSR blocks have EXACT 0.0 diff <= probe_idx
    da_f, da_m = compute_crypto_asset_derivs_v14(pa)
    db_f, db_m = compute_crypto_asset_derivs_v14(pb)
    np.testing.assert_array_equal(da_f[sl], db_f[sl])
    np.testing.assert_array_equal(da_m[sl], db_m[sl])

    ba = compute_crypto_per_asset_blocks(pa, device="cpu")
    bb = compute_crypto_per_asset_blocks(pb, device="cpu")
    for bname in ba:
        fa, ma = ba[bname]
        fb, mb = bb[bname]
        np.testing.assert_array_equal(fa[sl], fb[sl], err_msg=f"feature leak in {bname}")
        np.testing.assert_array_equal(ma[sl], mb[sl], err_msg=f"mask leak in {bname}")


# ---------------------------------------------------------------------------
# 3. Sub-$1 Investability, v11->1h Quarantine, OLS Targets & Zero-Dead Derivs
# ---------------------------------------------------------------------------


def test_sub_dollar_investability_quarantine_ols_and_zero_dead_derivs(tmp_path: Path) -> None:
    d0 = _iso_day("2023-01-01")
    se = np.arange(d0, d0 + 110, dtype=np.int64)
    streams = _make_synthetic_crypto_streams(d0 - 2, 114, seed=42, include_v11_stitch=True)
    panel = build_unified_crypto_panel_from_arrays(market="US", session_epochs=se, **streams)

    # Sub-$1 liquid coins & high-price low-unit YFI MUST pass is_investable_liq; TINYUSDT must fail!
    flags = compute_crypto_causal_flags(panel, min_adv_usd=100_000.0)
    for sym in ("XRPUSDT", "DOGEUSDT", "SHIBUSDT", "YFIUSDT", "BTCUSDT"):
        j = panel.symbols.index(sym)
        assert bool(flags["is_investable_liq"][-1, j]), f"{sym} wrongly dropped from investable!"
        assert not bool(flags["is_microcap_spike_flag"][-1, j])
    tiny_j = panel.symbols.index("TINYUSDT")
    assert not bool(flags["is_investable_liq"][-1, tiny_j])
    assert bool(flags["is_microcap_spike_flag"][-1, tiny_j])

    # Pre-Binance v11 -> binance_1h transition day quarantined cleanly!
    targets = compute_crypto_causal_targets(panel, history=252, minimum=63)
    btc_j = panel.symbols.index("BTCUSDT")
    trans_idx = np.flatnonzero(
        (panel.source_code[:-1, btc_j] == 0) & (panel.source_code[1:, btc_j] > 0)
    )
    assert trans_idx.size == 1
    assert bool(targets["quarantine_mask"][trans_idx[0], btc_j])
    assert not bool(targets["target_valid_mask"][trans_idx[0], btc_j])

    # BTCUSDT residual target uses leave-one-out EW -> non-degenerate variance!
    btc_tv = targets["target_valid_mask"][:, btc_j]
    assert int(btc_tv.sum()) >= 30
    assert float(np.std(targets["target_y"][btc_tv, btc_j])) > 1e-4

    # crypto_asset_derivs_v14: 0 dead/constant cols, strict mask contract, valid CSR manifest!
    df, dm = compute_crypto_asset_derivs_v14(panel)
    assert df.dtype == np.float32 and dm.dtype == np.uint8
    assert bool(np.isfinite(df).all())
    assert not bool(np.any(df[dm == 0] != 0.0))
    man = write_crypto_asset_derivs_csr(
        tmp_path / CRYPTO_ASSET_DERIVS_BLOCK_NAME,
        features=df,
        mask=dm,
        session_epochs=se,
        crypto_symbols=panel.symbols,
        allow_dead_columns=False,
    )
    assert man["dead_columns"] == []
    assert man["constant_columns"] == []
    assert man["n_assets"] == len(panel.symbols)
    assert man["tickers_subset_file"] == "tickers_subset.json"


# ---------------------------------------------------------------------------
# 4. End-to-End Atomic Merge (Overlay + Flat) & Zero Equity Mutation Proof
# ---------------------------------------------------------------------------


def _build_synthetic_equity_v14_root(
    root: Path,
    *,
    market: str = "US",
    pre_days: np.ndarray,
    post_days: np.ndarray,
    eq_tickers: list[str],
) -> dict[int, dict[str, np.ndarray]]:
    """Build a realistic mini V14 equity store (2 chunks + century + 5 CSR blocks)."""
    all_days = np.concatenate([pre_days, post_days])
    n_t, n_eq = int(all_days.size), len(eq_tickers)
    rng = np.random.default_rng(99)

    gdir = root / "grid" / market
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / "session_epochs.npy", all_days)
    (gdir / "tickers.json").write_text(json.dumps(eq_tickers), encoding="utf-8")

    # Build modern store with 2 explicit chunks: chunk 0 = pre_days, chunk 1 = post_days
    # Set chunk_rows so chunk 0 flushes cleanly right after pre_days!
    pre_rows_tot = int(pre_days.size) * n_eq
    sw = SessionStoreWriter(
        root / "store" / market / "modern", chunk_rows=pre_rows_tot, dedup_broadcast=True
    )
    orig_snapshots: dict[int, dict[str, np.ndarray]] = {}
    phys_dim = 100  # 80 core + 20 session-broadcast cols (simulating EXT40/MASTER_V10!)

    for ti, d in enumerate(all_days.tolist()):
        mc_1d = rng.normal(0.0, 1.0, size=(18,)).astype(np.float32)
        phys_bcast = rng.normal(0.0, 1.0, size=(20,)).astype(np.float32)
        phys = np.zeros((n_eq, phys_dim), dtype=np.float32)
        phys[:, :80] = rng.normal(0.0, 1.0, size=(n_eq, 80)).astype(np.float32)
        phys[:, 80:] = phys_bcast[None, :]
        exp_s = rng.normal(0.0, 1.0, size=(n_eq, 4)).astype(np.float32)
        ctx = np.concatenate([np.repeat(mc_1d[:4][None, :], n_eq, axis=0), exp_s], axis=-1)
        y6 = np.zeros((n_eq, 6), dtype=np.float32)
        y6[:, 0] = rng.normal(0.0, 0.01, size=(n_eq,)).astype(np.float32)
        h6 = np.zeros((n_eq, 6), dtype=np.float32)
        h6[:, 0] = 1.0
        sess: dict[str, Any] = {
            "day_int": torch.tensor(d, dtype=torch.int64),
            "asset_ids": torch.arange(n_eq, dtype=torch.int64),
            "prices": torch.from_numpy(rng.normal(0.0, 1.0, size=(n_eq, 24)).astype(np.float32)),
            "fundamentals": torch.from_numpy(
                rng.normal(0.0, 1.0, size=(n_eq, 19)).astype(np.float32)
            ),
            "macro": torch.from_numpy(np.repeat(mc_1d[None, :], n_eq, axis=0)),
            "news": torch.zeros((n_eq, 8), dtype=torch.float32),
            "charts": torch.zeros((n_eq, 16), dtype=torch.float32),
            "physics_v4": torch.from_numpy(phys),
            "high_snr_context": torch.from_numpy(ctx.astype(np.float32)),
            "exposures": torch.from_numpy(exp_s),
            "rmt_loadings": torch.from_numpy(
                rng.normal(0.0, 1.0, size=(n_eq, 5)).astype(np.float32)
            ),
            "modality_mask": torch.ones((n_eq, 5), dtype=torch.bool),
            "modality_age": torch.ones((n_eq, 5), dtype=torch.float32),
            "realized_vol": torch.full((n_eq,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((n_eq,), 5e7, dtype=torch.float32),
            "target_returns": torch.from_numpy(y6),
            "horizon_mask": torch.from_numpy(h6),
            "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
            "price_raw": torch.full((n_eq,), 100.0, dtype=torch.float32),
            "vol_raw": torch.full((n_eq,), 5e5, dtype=torch.float32),
            "dollar_vol_raw": torch.full((n_eq,), 5e7, dtype=torch.float32),
            "is_investable_liq": torch.ones((n_eq,), dtype=torch.bool),
            "is_microcap_spike_flag": torch.zeros((n_eq,), dtype=torch.bool),
        }
        orig_snapshots[ti] = {
            k: v.numpy().copy() for k, v in sess.items() if isinstance(v, torch.Tensor)
        }
        sw.append(sess)
    sw._meta.update(  # noqa: SLF001
        {
            "market": market,
            "schema": "dataset_v14_complete",
            "splits_meta": {"market": market, "tickers": eq_tickers, "dims": {"physics_dim": 100}},
        }
    )
    sw.close()

    # Build minimal century store (3 historical days before pre_days[0])
    cw = SessionStoreWriter(
        root / "store" / market / "century", chunk_rows=100, dedup_broadcast=True
    )
    for k in range(3):
        cd = int(pre_days[0]) - 10 + k
        cw.append(
            {
                "day_int": torch.tensor(cd, dtype=torch.int64),
                "asset_ids": torch.arange(n_eq, dtype=torch.int64),
                "prices": torch.zeros((n_eq, 24), dtype=torch.float32),
                "physics_v4": torch.zeros((n_eq, phys_dim), dtype=torch.float32),
                "target_returns": torch.zeros((n_eq, 6), dtype=torch.float32),
                "horizon_mask": torch.ones((n_eq, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((n_eq,), dtype=torch.bool),
            }
        )
    cw.close()

    # Build 5 equity CSR blocks matching real V14 US layout
    b_root = root / "blocks" / market
    s_cnt = CRYPTO_TRAJ_SLICES_BY_MARKET[market]
    traj_names = tuple(f"s{s:02d}:{ch}" for s in range(s_cnt) for ch in TRAJ_FEATURES_6)
    block_defs = [
        ("quant34_v2", (34,), (34,), QUANT34_FEATURE_NAMES, True),
        ("ta_stat_factor_v14", (74,), (74,), TA_STAT_FACTOR_NAMES, True),
        ("intraday_10tf_v2", (10, 16), (10,), INTRADAY_10TF_V2_FLAT_NAMES, True),
        ("intraday_traj_v2", (s_cnt, 6), (s_cnt,), traj_names, True),
        ("quantmind_v2", (24,), (1,), tuple(f"qm_{i}" for i in range(24)), False),
    ]
    for bname, fsh, msh, fnames, bp in block_defs:
        fa = rng.normal(0.0, 1.0, size=(n_t, n_eq, *fsh)).astype(np.float32)
        ma = np.ones((n_t, n_eq, *msh), dtype=np.uint8)
        indptr, aids, fc, mc = dense_panel_to_csr(fa, ma)
        write_csr_feature_block(
            b_root / bname,
            indptr=indptr,
            asset_ids=aids,
            features=fc,
            mask=mc,
            feature_names=fnames,
            session_epochs=all_days,
            n_assets=n_eq,
            bitpack_mask=bp,
            tickers=eq_tickers,
            extra={"block": bname, "market": market},
            allow_dead_columns=False,
        )
    return orig_snapshots


@pytest.mark.parametrize("csr_mode", ["overlay", "flat"])
def test_atomic_merge_preserves_equity_bit_exact_and_adds_crypto(
    tmp_path: Path, csr_mode: str
) -> None:
    pre_days = _weekday_epochs(_iso_day("2013-01-02"), 10)
    post_start = _iso_day("2023-01-02")
    post_days = _weekday_epochs(post_start, 85)
    all_days = np.concatenate([pre_days, post_days])
    eq_tickers = ["AAPL", "MSFT", "GOOG", "NVDA"]

    orig_snaps = _build_synthetic_equity_v14_root(
        tmp_path, market="US", pre_days=pre_days, post_days=post_days, eq_tickers=eq_tickers
    )
    span_days = int(post_days[-1] - post_start) + 5
    streams = _make_synthetic_crypto_streams(post_start - 2, span_days, seed=55)
    panel = build_unified_crypto_panel_from_arrays(
        market="US",
        session_epochs=all_days,
        existing_equity_tickers=eq_tickers,
        **streams,
    )

    rep = merge_crypto_into_market_v14(
        market="US",
        data_root=tmp_path,
        panel=panel,
        csr_mode=csr_mode,  # type: ignore[arg-type]
        device="cpu",
        allow_dead_on_derivs=False,
    )
    assert rep["modern"]["n_chunks_untouched"] == 1
    assert rep["modern"]["n_chunks_merged"] >= 1
    assert rep["modern"]["crypto_rows"] > 0
    assert rep["century"]["chunks_updated"] == 1

    # Verify modern store integrity, bit-exact equity preservation, broadcast & is_crypto
    st = SessionStore(tmp_path / "store" / "US" / "modern")
    assert st.verify_files() > 0
    assert len(st) == len(all_days)
    # Chunk 0 (pre-2014): 0-col empty is_crypto.npy, 0 crypto rows!
    s_pre = st.get(0)
    assert int(s_pre["asset_ids"].shape[0]) == len(eq_tickers)
    assert not bool(s_pre["is_crypto"].any())
    # Chunk 1 (crypto-active): equity rows bit-exact, crypto rows appended & tagged!
    s_post = st.get(len(all_days) - 1)
    n_eq = len(eq_tickers)
    assert int(s_post["asset_ids"].shape[0]) == n_eq + len(panel.symbols)
    assert not bool(s_post["is_crypto"][:n_eq].any())
    assert bool(s_post["is_crypto"][n_eq:].all())
    assert int(s_post["asset_ids"][n_eq].item()) == n_eq
    for k, orig_arr in orig_snaps[len(all_days) - 1].items():
        if k == "day_int":
            continue
        np.testing.assert_array_equal(orig_arr, s_post[k][:n_eq].numpy())
    # Broadcast columns copied verbatim onto crypto rows!
    np.testing.assert_array_equal(s_post["macro"][0].numpy(), s_post["macro"][n_eq].numpy())
    np.testing.assert_array_equal(
        s_post["physics_v4"][0, 80:].numpy(), s_post["physics_v4"][n_eq, 80:].numpy()
    )

    # Century store tagged with is_crypto == False
    cst = SessionStore(tmp_path / "store" / "US" / "century")
    assert cst.verify_files() > 0
    assert not bool(cst.get(0)["is_crypto"].any())

    # Blocks & grid tickers updated properly
    unified_tks = json.loads((tmp_path / "grid" / "US" / "tickers.json").read_text())
    assert unified_tks == eq_tickers + list(panel.symbols)
    assert (tmp_path / "blocks" / "US" / CRYPTO_ASSET_DERIVS_BLOCK_NAME / "manifest.json").is_file()
    qm_man = json.loads((tmp_path / "blocks" / "US" / "quantmind_v2" / "manifest.json").read_text())
    assert qm_man["tickers_subset_file"] == "tickers_subset.json"

    q34_man = json.loads((tmp_path / "blocks" / "US" / "quant34_v2" / "manifest.json").read_text())
    if csr_mode == "overlay":
        assert q34_man["overlay_dir"] == "crypto_overlay"
        ov_man = tmp_path / "blocks" / "US" / "quant34_v2" / "crypto_overlay" / "manifest.json"
        assert ov_man.is_file()
    else:
        assert q34_man["n_assets"] == len(unified_tks)

    # Verify live Wave-B FeatureBlock reader loads BOTH equity + crypto rows seamlessly!
    from mars_titan.data.dataset_v13 import FeatureBlock

    fb_q34 = FeatureBlock(
        tmp_path / "blocks" / "US" / "quant34_v2",
        grid_epochs=all_days,
        n_assets=len(unified_tks),
        grid_tickers=unified_tks,
    )
    assert fb_q34.verify_files() > 0
    post_day = int(s_post["day_int"].item())
    post_aids = s_post["asset_ids"].numpy()
    q34_f_s, q34_m_s = fb_q34.rows(post_day, post_aids)
    assert q34_f_s.shape[0] == len(post_aids)
    assert bool(q34_m_s[:n_eq].any()) and bool(q34_m_s[n_eq:].any())

    fb_der = FeatureBlock(
        tmp_path / "blocks" / "US" / CRYPTO_ASSET_DERIVS_BLOCK_NAME,
        grid_epochs=all_days,
        n_assets=len(unified_tks),
        grid_tickers=unified_tks,
    )
    assert fb_der.verify_files() > 0
    der_f_s, der_m_s = fb_der.rows(post_day, post_aids)
    assert not bool(der_m_s[:n_eq].any())
    assert bool(der_m_s[n_eq:].any())
    assert np.isfinite(der_f_s).all()

    fb_qm = FeatureBlock(
        tmp_path / "blocks" / "US" / "quantmind_v2",
        grid_epochs=all_days,
        n_assets=len(unified_tks),
        grid_tickers=unified_tks,
    )
    qm_f_s, qm_m_s = fb_qm.rows(post_day, post_aids)
    assert bool(qm_m_s[:n_eq].any())
    assert not bool(qm_m_s[n_eq:].any())
    assert float(np.abs(qm_f_s[n_eq:]).max()) == 0.0

    # Idempotency guard refuses accidental double-merge!
    with pytest.raises(RuntimeError, match="already crypto-merged"):
        merge_crypto_into_market_v14(
            market="US", data_root=tmp_path, panel=panel, csr_mode="overlay"
        )


# ---------------------------------------------------------------------------
# 5. End-to-End Dedicated CRYPTO 24/7 Builder + 3-Way Slice Verification
# ---------------------------------------------------------------------------


def test_build_crypto_24x7_store_and_blocks(tmp_path: Path) -> None:
    import fit_block_scalers_v13 as fbs
    import mark_block_verified_v13 as mbv
    import validate_dataset_v14 as vd14

    from mars_titan.data.dataset_v13 import (
        SCALER_FILE,
        VERIFIED_MARKER,
        FeatureBlock,
        build_block_transforms,
        grid_tickers_sha256,
        load_grid,
    )

    # 860 consecutive 24/7 calendar days (2021-08-01..2023-12-08) so after split_bounds
    # (N_VAL+N_CAL+N_EVAL=504) there are >350 train sessions and ALL 252d & 1y horizons warm up!
    d0 = _iso_day("2021-08-01")
    cal_days = np.arange(d0, d0 + 860, dtype=np.int64)
    rng = np.random.default_rng(314)
    n_t = int(cal_days.size)
    # Vectorized synthetic 1h streams (12 spot coins so top10_vol_conc varies, 4 perps + derivs)
    spot_specs = [
        ("BTCUSDT", 25_000.0, 9e8),
        ("ETHUSDT", 1_600.0, 5e8),
        ("SOLUSDT", 35.0, 2e8),
        ("BNBUSDT", 280.0, 2e8),
        ("XRPUSDT", 0.45, 1.5e8),
        ("ADAUSDT", 0.40, 1.2e8),
        ("DOGEUSDT", 0.07, 1.1e8),
        ("DOTUSDT", 6.5, 9e7),
        ("AVAXUSDT", 18.0, 8e7),
        ("MATICUSDT", 0.85, 7e7),
        ("LINKUSDT", 7.0, 6e7),
        ("SHIBUSDT", 0.000011, 5e7),
    ]
    n_hr = (n_t + 4) * 24
    base_ms = (d0 - 2) * MS_PER_DAY
    hr_starts = base_ms + np.arange(n_hr, dtype=np.int64) * MS_PER_HOUR
    hr_ends = hr_starts + MS_PER_HOUR - 1
    day_idx = np.arange(n_hr) // 24

    s_parts: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "symbol",
            "bar_start_ts_ms",
            "bar_end_ts_ms",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "taker_buy_quote_volume",
        )
    }
    spot_close_map: dict[str, np.ndarray] = {}
    for s_i, (sym, px0, qv_d) in enumerate(spot_specs):
        steps = rng.normal(0.00005, 0.0045, size=n_hr)
        # Inject occasional sharp selloffs so tail_crash_frac_1d is non-constant
        if s_i in (2, 4, 5):
            steps[(day_idx % 29 == 0) & ((np.arange(n_hr) % 24) == 6)] -= 0.14
        c = px0 * np.exp(np.cumsum(steps))
        o = np.empty_like(c)
        o[0] = px0
        o[1:] = c[:-1]
        h = np.maximum(o, c) * rng.uniform(1.001, 1.012, size=n_hr)
        lo = np.minimum(o, c) * rng.uniform(0.988, 0.999, size=n_hr)
        qv = (qv_d / 24.0) * rng.uniform(0.6, 1.5, size=n_hr)
        tb = qv * rng.uniform(0.35, 0.65, size=n_hr)
        spot_close_map[sym] = c
        # Delist last coin inside train so spot_active_count_log_chg_21d varies in train!
        sl_keep = slice(0, 200 * 24) if s_i == len(spot_specs) - 1 else slice(None)
        s_parts["symbol"].append(np.full(hr_starts[sl_keep].size, sym))
        s_parts["bar_start_ts_ms"].append(hr_starts[sl_keep])
        s_parts["bar_end_ts_ms"].append(hr_ends[sl_keep])
        s_parts["open"].append(o[sl_keep])
        s_parts["high"].append(h[sl_keep])
        s_parts["low"].append(lo[sl_keep])
        s_parts["close"].append(c[sl_keep])
        s_parts["volume"].append((qv / c)[sl_keep])
        s_parts["quote_volume"].append(qv[sl_keep])
        s_parts["taker_buy_quote_volume"].append(tb[sl_keep])

    perp_syms = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
    p_parts: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "symbol",
            "bar_start_ts_ms",
            "bar_end_ts_ms",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
        )
    }
    f_sym, f_ts, f_rate = [], [], []
    pr_sym, pr_ts, pr_cls = [], [], []
    m_sym, m_ts, m_oi, m_tt, m_tk = [], [], [], [], []
    f_mask = (np.arange(n_hr) % 8) == 0
    f_starts = hr_starts[f_mask]
    f_days = day_idx[f_mask]
    for sym in perp_syms:
        sc_arr = spot_close_map[sym]
        basis = rng.normal(0.0004, 0.003, size=n_hr)
        pc = sc_arr * np.exp(basis)
        po = np.empty_like(pc)
        po[0] = pc[0]
        po[1:] = pc[:-1]
        ph = np.maximum(po, pc) * 1.005
        pl = np.minimum(po, pc) * 0.995
        pqv = (3e8 / 24.0) * rng.uniform(0.7, 1.3, size=n_hr)
        p_parts["symbol"].append(np.full(n_hr, sym))
        p_parts["bar_start_ts_ms"].append(hr_starts)
        p_parts["bar_end_ts_ms"].append(hr_ends)
        p_parts["open"].append(po)
        p_parts["high"].append(ph)
        p_parts["low"].append(pl)
        p_parts["close"].append(pc)
        p_parts["volume"].append(pqv / pc)
        p_parts["quote_volume"].append(pqv)

        pr_sym.append(np.full(n_hr, sym))
        pr_ts.append(hr_ends)
        pr_cls.append(basis + rng.normal(0.0, 0.0005, size=n_hr))

        oi = 2e8 * np.exp(np.cumsum(rng.normal(0.0001, 0.004, size=n_hr)))
        m_sym.append(np.full(n_hr, sym))
        m_ts.append(hr_ends)
        m_oi.append(oi)
        m_tt.append(rng.uniform(0.7, 1.8, size=n_hr))
        m_tk.append(rng.uniform(0.6, 1.6, size=n_hr))

        fr = rng.normal(0.0001, 0.00015, size=f_starts.size)
        fr[(f_days % 13) == 0] = 0.00045
        fr[(f_days % 17) == 0] = -0.00025
        f_sym.append(np.full(f_starts.size, sym))
        f_ts.append(f_starts)
        f_rate.append(fr)

    panel = build_unified_crypto_panel_from_arrays(
        market="CRYPTO",
        session_epochs=cal_days,
        spot_1h={k: np.concatenate(v) for k, v in s_parts.items()},
        perp_1h={k: np.concatenate(v) for k, v in p_parts.items()},
        funding={
            "symbol": np.concatenate(f_sym),
            "funding_ts_ms": np.concatenate(f_ts),
            "funding_rate": np.concatenate(f_rate),
        },
        derivs_prem={
            "symbol": np.concatenate(pr_sym),
            "close_time_ms": np.concatenate(pr_ts),
            "close": np.concatenate(pr_cls),
        },
        derivs_metrics={
            "symbol": np.concatenate(m_sym),
            "ts_end_ms": np.concatenate(m_ts),
            "open_interest_value": np.concatenate(m_oi),
            "toptrader_ls_pos": np.concatenate(m_tt),
            "taker_ls_vol_ratio": np.concatenate(m_tk),
        },
    )

    # Strict default: allow_dead_on_per_asset=False, allow_dead_on_context=False, derivs=False!
    rep = build_crypto_24x7_store_and_blocks_v14(
        panel=panel,
        out_root=tmp_path,
        min_traded_assets=2,
        device="cpu",
    )
    assert rep["periods_per_year"] == 365
    assert rep["modern"]["sessions"] == n_t
    assert rep["modern"]["last_day"] < PRE_2024_EPOCH_DAY

    # Exact clean zero-dead channel schemas across ALL 6/6 CRYPTO blocks!
    expected_blocks = {
        "crypto_context_v2": [n_t, 48],
        "quant34_v2": [n_t, len(spot_specs), 32],
        "ta_stat_factor_v14": [n_t, len(spot_specs), 67],
        "intraday_10tf_v2": [n_t, len(spot_specs), 6, 16],
        "intraday_traj_v2": [n_t, len(spot_specs), 12, 6],
        CRYPTO_ASSET_DERIVS_BLOCK_NAME: [n_t, len(spot_specs), 8],
    }
    for bname, exp_shape in expected_blocks.items():
        bdir = tmp_path / "blocks" / "CRYPTO" / bname
        man = json.loads((bdir / "manifest.json").read_text())
        assert man["shape"] == exp_shape, f"{bname} shape {man['shape']} != {exp_shape}"
        assert man.get("dead_columns", []) == [], f"{bname} has dead cols"
        assert man.get("constant_columns", []) == [], f"{bname} has const cols"

    ctx_man = json.loads(
        (tmp_path / "blocks" / "CRYPTO" / "crypto_context_v2" / "manifest.json").read_text()
    )
    for wg in WEEKEND_GAP_CONTEXT_CHANNELS:
        assert wg not in ctx_man["feature_names"]
    q34_man = json.loads(
        (tmp_path / "blocks" / "CRYPTO" / "quant34_v2" / "manifest.json").read_text()
    )
    for col in CRYPTO_QUANT34_EQUITY_ONLY_COLS:
        assert col not in q34_man["feature_names"]
    ta_man = json.loads(
        (tmp_path / "blocks" / "CRYPTO" / "ta_stat_factor_v14" / "manifest.json").read_text()
    )
    for col in CRYPTO_TA_STAT_EQUITY_ONLY_COLS:
        assert col not in ta_man["feature_names"]
    tf_man = json.loads(
        (tmp_path / "blocks" / "CRYPTO" / "intraday_10tf_v2" / "manifest.json").read_text()
    )
    assert tuple(tf_man["feature_names"]) == CRYPTO_INTRADAY_6TF_FLAT_NAMES
    assert tf_man["mask_shape"] == [6]

    st = SessionStore(tmp_path / "store" / "CRYPTO" / "modern")
    assert st.verify_files() > 0
    s_last = st.get(-1)
    assert bool(s_last["is_crypto"].all())
    assert int(s_last["day_int"].item()) < PRE_2024_EPOCH_DAY

    # P0-7: ALL 3 data CLIs accept `--market CRYPTO` cleanly end-to-end!
    # 1. fit_block_scalers_v13 --market CRYPTO
    assert fbs.main(["--market", "CRYPTO", "--data-root", str(tmp_path), "--blocks", "all"]) == 0
    for bname in expected_blocks:
        assert (tmp_path / "blocks" / "CRYPTO" / bname / SCALER_FILE).is_file()

    # BlockAugmenter loads all 6/6 CRYPTO blocks cleanly -> exact 576 physics_dim!
    aug = build_block_transforms("CRYPTO", tmp_path, list(expected_blocks.keys()))[0]
    s_aug = aug(st.get(n_t - 1))
    assert int(s_aug["physics_v4"].shape[1]) == 80 + (48 * 2) + (32 * 2) + (96 + 6) + (72 + 12) + (
        67 * 2
    ) + (8 * 2)
    assert int(s_aug["physics_v4"].shape[1]) == 576
    assert bool(torch.isfinite(s_aug["physics_v4"]).all())

    # 2. validate_dataset_v14 --market CRYPTO --write-verified (strict 0-dead blocks & is_crypto!)
    assert (
        vd14.main(
            [
                "--market",
                "CRYPTO",
                "--data-root",
                str(tmp_path),
                "--max-abs-corr",
                "0.35",
                "--write-verified",
            ]
        )
        == 0
    )
    for bname in expected_blocks:
        v_p = tmp_path / "blocks" / "CRYPTO" / bname / VERIFIED_MARKER
        assert v_p.is_file()
        v_obj = json.loads(v_p.read_text())
        assert v_obj["dead_cols"] == [] and v_obj["const_cols"] == []

    # 3. mark_block_verified_v13 --market CRYPTO (with tickers_subset CSR block!)
    epochs_g, tickers_g = load_grid(tmp_path, "CRYPTO")
    der_dir = tmp_path / "blocks" / "CRYPTO" / CRYPTO_ASSET_DERIVS_BLOCK_NAME
    der_blk = FeatureBlock(
        der_dir,
        grid_epochs=epochs_g,
        n_assets=len(tickers_g),
        grid_tickers_sha=grid_tickers_sha256(tmp_path, "CRYPTO"),
        grid_tickers=tickers_g,
    )
    der_blk.load_scaler()
    screen_p = tmp_path / "screen_crypto_derivs.json"
    screen_payload = {
        "market": "CRYPTO",
        "blocks": [CRYPTO_ASSET_DERIVS_BLOCK_NAME],
        "part": "train",
        "sessions_used": 100,
        "rows_used": 1000,
        "leak_threshold": 0.10,
        "dataset_sha256": "abc123",
        "block_files": {
            CRYPTO_ASSET_DERIVS_BLOCK_NAME: {
                "features_sha256": der_blk.sha256["features.npy"],
                "mask_sha256": der_blk.sha256["mask.npy"],
                "scaler_sha256": der_blk.scaler_sha256,
            }
        },
        "modalities": {
            "physics_v4": [
                {
                    "name": f"{CRYPTO_ASSET_DERIVS_BLOCK_NAME}:ch_{k}",
                    "leakage_flag": False,
                    "ts_leakage_flag": False,
                    "nonfinite_cells": 0,
                    "ic_days": 80,
                    "ic_mean": 0.01,
                    "ts_sessions": 0,
                    "ts_corr_next_mean_label": 0.0,
                }
                for k in range(CRYPTO_ASSET_DERIVS_NUM_FEATURES)
            ]
        },
    }
    screen_p.write_text(json.dumps(screen_payload), encoding="utf-8")
    assert (
        mbv.main(
            [
                "--market",
                "CRYPTO",
                "--block",
                CRYPTO_ASSET_DERIVS_BLOCK_NAME,
                "--data-root",
                str(tmp_path),
                "--screen-json",
                str(screen_p),
            ]
        )
        == 0
    )
    v_mbv = json.loads((der_dir / VERIFIED_MARKER).read_text())
    assert v_mbv["schema"] == "block_verified_v13" and v_mbv["market"] == "CRYPTO"


def test_p0_1_pre2017_btc_fallback_has_zero_phantom_alpha_subtraction() -> None:
    """P0-1: Pre-2017 <5-coin BTC fallback emits raw tradable r_b[t+1] (ZERO -mu_b subtraction!)."""
    d0 = _iso_day("2015-01-01")
    n_t = 90
    cal_days = np.arange(d0, d0 + n_t, dtype=np.int64)
    # 2-coin panel (BTCUSDT + ETHUSDT -> cnt < 5 on every session!) with constant +2%/day drift
    drift = 0.02
    s_sym, s_b0, s_b1, s_o, s_h, s_l, s_c, s_v, s_qv = ([] for _ in range(9))
    for sym, p0 in (("BTCUSDT", 300.0), ("ETHUSDT", 5.0)):
        px = p0
        for d in range(d0 - 2, d0 + n_t + 2):
            c_day = px * (1.0 + drift) if sym == "BTCUSDT" else px * 1.005
            s_sym.append(sym)
            s_b0.append(d * MS_PER_DAY)
            s_b1.append((d + 1) * MS_PER_DAY - 1)
            s_o.append(px)
            s_h.append(max(px, c_day) * 1.002)
            s_l.append(min(px, c_day) * 0.998)
            s_c.append(c_day)
            s_v.append(1e4)
            s_qv.append(1e7)
            px = c_day
    # Pass only BTCUSDT + single alt via spot_v11_1d (2 coins -> < 5 coins, cnt == 2!)
    panel = build_unified_crypto_panel_from_arrays(
        market="CRYPTO",
        session_epochs=cal_days,
        spot_v11_1d={
            "symbol": np.asarray(s_sym),
            "bar_start_ts_ms": np.asarray(s_b0, dtype=np.int64),
            "bar_end_ts_ms": np.asarray(s_b1, dtype=np.int64),
            "open": np.asarray(s_o, dtype=np.float64),
            "high": np.asarray(s_h, dtype=np.float64),
            "low": np.asarray(s_l, dtype=np.float64),
            "close": np.asarray(s_c, dtype=np.float64),
            "volume": np.asarray(s_v, dtype=np.float64),
            "quote_volume": np.asarray(s_qv, dtype=np.float64),
        },
    )
    # Remove ETHUSDT so BTCUSDT has 0 peers (ew_ex_btc is all-NaN -> forces early <5-coin fallback!)
    btc_only_panel = build_unified_crypto_panel_from_arrays(
        market="CRYPTO",
        session_epochs=cal_days,
        spot_v11_1d={
            k: v[np.asarray(s_sym) == "BTCUSDT"]
            for k, v in {
                "symbol": np.asarray(s_sym),
                "bar_start_ts_ms": np.asarray(s_b0, dtype=np.int64),
                "bar_end_ts_ms": np.asarray(s_b1, dtype=np.int64),
                "open": np.asarray(s_o, dtype=np.float64),
                "high": np.asarray(s_h, dtype=np.float64),
                "low": np.asarray(s_l, dtype=np.float64),
                "close": np.asarray(s_c, dtype=np.float64),
                "volume": np.asarray(s_v, dtype=np.float64),
                "quote_volume": np.asarray(s_qv, dtype=np.float64),
            }.items()
        },
    )
    assert len(btc_only_panel.symbols) == 1 and len(panel.symbols) == 2
    res = compute_crypto_causal_targets(btc_only_panel, history=252, minimum=20)
    tv = res["target_valid_mask"][:, 0]
    assert int(tv.sum()) == n_t - 21  # sessions [20 .. n_t-2] valid; last session has no t+1
    # Previously `r_b - mu_b` collapsed constant +2% drift to 0.0! Now it preserves exact +0.02!
    np.testing.assert_allclose(res["target_y"][tv, 0], np.float32(drift), rtol=0.0, atol=1e-6)


def test_p0_5_crypto_context_v2_24x7_pruning_asinh_and_iqr_floor() -> None:
    """P0-5/P1-4: 24/7 weekend-gap pruning, 1940s NYSE Sat safety, asinh & point-mass IQR floor."""
    import fit_block_scalers_v13 as fbs

    # 1. Direct unit check of point-mass MAD collapse -> IQR promotion
    rng = np.random.default_rng(19)
    point_mass = np.concatenate([np.full(520, 0.30), rng.uniform(0.35, 1.50, size=480)])
    med_pm, sc_pm, how_pm = fbs.robust_center_scale(point_mass)
    assert how_pm == "iqr" and sc_pm > 0.2 and abs(med_pm - 0.30) < 1e-6
    _, _, how_norm = fbs.robust_center_scale(rng.normal(0.0, 2.0, size=2000))
    assert how_norm == "mad"

    # 2. Build synthetic crypto streams with realistic Binance 0.03%/24h funding floor,
    # zero-inflated crash days, and 6x bull->bear OI/vol regime shift
    d0 = _iso_day("2022-09-01")
    n_days = 260
    last_day = d0 + n_days - 1
    spot_syms = [
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "ADAUSDT",
        "DOGEUSDT",
        "DOTUSDT",
        "AVAXUSDT",
        "MATICUSDT",
        "LINKUSDT",
    ]
    perp_syms = spot_syms[:4]
    hrs = np.array([0, 6, 12, 18], dtype=np.int64)
    day_grid = np.repeat(np.arange(d0, d0 + n_days, dtype=np.int64), hrs.size)
    hr_grid = np.tile(hrs, n_days)
    t_s = day_grid * MS_PER_DAY + hr_grid * MS_PER_HOUR
    t_e = t_s + MS_PER_HOUR - 1
    n_rows = int(t_s.size)

    s_sym, s_st, s_en, s_o, s_h, s_l, s_c, s_qv, s_tb = ([] for _ in range(9))
    spot_c_map: dict[str, np.ndarray] = {}
    for j, sym in enumerate(spot_syms):
        r = rng.normal(0.0, 0.015, size=n_rows)
        # Crash days on ~15% of days (zero-inflated tail_crash_frac!)
        if j >= 2:
            r[((day_grid - d0) % 7 == 0) & (hr_grid == 6)] -= 0.18
        c = (20_000.0 if j == 0 else 100.0) * np.exp(np.cumsum(r))
        o = np.concatenate([[c[0]], c[:-1]])
        qv = rng.uniform(1e7, 4e7, size=n_rows) * (8.0 if j == 0 else 1.0)
        spot_c_map[sym] = c
        # Simulate realistic delisting on the last coin so spot_active_count_log_chg_21d varies!
        keep = (day_grid < d0 + n_days - 50) if j == len(spot_syms) - 1 else np.ones(n_rows, bool)
        s_sym.append(np.full(int(keep.sum()), sym))
        s_st.append(t_s[keep])
        s_en.append(t_e[keep])
        s_o.append(o[keep])
        s_h.append((np.maximum(o, c) * 1.01)[keep])
        s_l.append((np.minimum(o, c) * 0.99)[keep])
        s_c.append(c[keep])
        s_qv.append(qv[keep])
        s_tb.append((qv * rng.uniform(0.35, 0.65, size=n_rows))[keep])

    p_sym, p_st, p_en, p_o, p_h, p_l, p_c, p_qv = ([] for _ in range(8))
    f_sym, f_ts, f_rate = [], [], []
    pr_sym, pr_ts, pr_cls = [], [], []
    m_sym, m_ts, m_oi, m_tt, m_tk = [], [], [], [], []
    f_days = np.repeat(np.arange(d0, d0 + n_days, dtype=np.int64), 3)
    f_hrs = np.tile(np.array([0, 8, 16], dtype=np.int64), n_days)
    f_t = f_days * MS_PER_DAY + f_hrs * MS_PER_HOUR
    # Shared market-wide lognormal daily volume factor + 6x bear contraction in second half
    mkt_vol_noise = np.repeat(np.exp(rng.normal(0.0, 0.55, size=n_days)), hrs.size)
    for sym in perp_syms:
        pc = spot_c_map[sym] * np.exp(rng.normal(0.0003, 0.003, size=n_rows))
        po = np.concatenate([[pc[0]], pc[:-1]])
        vol_mult = np.where((day_grid - d0) < n_days // 2, 1.0, 0.16)
        pqv = 3.5e7 * mkt_vol_noise * vol_mult * rng.uniform(0.85, 1.15, size=n_rows)
        oi = rng.uniform(4e6, 7e6, size=n_rows)
        p_sym.append(np.full(n_rows, sym))
        p_st.append(t_s)
        p_en.append(t_e)
        p_o.append(po)
        p_h.append(np.maximum(po, pc) * 1.005)
        p_l.append(np.minimum(po, pc) * 0.995)
        p_c.append(pc)
        p_qv.append(pqv)
        pr_sym.append(np.full(n_rows, sym))
        pr_ts.append(t_e)
        pr_cls.append(rng.normal(0.0003, 0.002, size=n_rows))
        m_sym.append(np.full(n_rows, sym))
        m_ts.append(t_e)
        m_oi.append(oi)
        m_tt.append(rng.uniform(0.7, 1.8, size=n_rows))
        m_tk.append(rng.uniform(0.6, 1.6, size=n_rows))
        # Mechanical 0.01%/8h floor on 55% of days + bull spikes + negative dips!
        fr = np.full(f_t.size, 0.0001, dtype=np.float64)
        bull = ((f_days - d0) % 5) == 0
        bear = ((f_days - d0) % 11) == 0
        fr[bull] = rng.uniform(0.0004, 0.0025, size=int(bull.sum()))
        fr[bear] = rng.uniform(-0.0008, -0.00015, size=int(bear.sum()))
        f_sym.append(np.full(f_t.size, sym))
        f_ts.append(f_t)
        f_rate.append(fr)

    kw = {
        "spot_1h": {
            "symbol": np.concatenate(s_sym),
            "bar_start_ts_ms": np.concatenate(s_st),
            "bar_end_ts_ms": np.concatenate(s_en),
            "open": np.concatenate(s_o),
            "high": np.concatenate(s_h),
            "low": np.concatenate(s_l),
            "close": np.concatenate(s_c),
            "quote_volume": np.concatenate(s_qv),
            "taker_buy_quote_volume": np.concatenate(s_tb),
        },
        "perp_1h": {
            "symbol": np.concatenate(p_sym),
            "bar_start_ts_ms": np.concatenate(p_st),
            "bar_end_ts_ms": np.concatenate(p_en),
            "open": np.concatenate(p_o),
            "high": np.concatenate(p_h),
            "low": np.concatenate(p_l),
            "close": np.concatenate(p_c),
            "quote_volume": np.concatenate(p_qv),
        },
        "funding": {
            "symbol": np.concatenate(f_sym),
            "funding_ts_ms": np.concatenate(f_ts),
            "funding_rate": np.concatenate(f_rate),
        },
        "derivs_prem": {
            "symbol": np.concatenate(pr_sym),
            "close_time_ms": np.concatenate(pr_ts),
            "close": np.concatenate(pr_cls),
        },
        "derivs_metrics": {
            "symbol": np.concatenate(m_sym),
            "ts_end_ms": np.concatenate(m_ts),
            "open_interest_value": np.concatenate(m_oi),
            "toptrader_ls_pos": np.concatenate(m_tt),
            "taker_ls_vol_ratio": np.concatenate(m_tk),
        },
    }

    # US continuo calendar WITH 1940s NYSE Saturday sessions pre-2014 -> MUST keep all 50 channels!
    sat_1945 = _iso_day("1945-01-06")  # Saturday!
    assert ((sat_1945 + 3) % 7) == 5
    us_sessions = np.concatenate(
        [np.array([sat_1945, sat_1945 + 7], dtype=np.int64), _weekday_epochs(d0 + 2, 160)]
    )
    p_us = build_aligned_panel_from_arrays(market="US", first_day=d0, last_day=last_day, **kw)
    f_us, m_us, n_us, meta_us = compute_crypto_context_v2(
        us_sessions, p_us, include_optional_derivs=True, allow_dead_columns=False
    )
    assert len(n_us) == 50 and meta_us["pruned_weekend_gap_channels"] == []
    for wg in WEEKEND_GAP_CONTEXT_CHANNELS:
        assert wg in n_us

    # CRYPTO 24/7 calendar -> drops 2 weekend-gap duplicates -> exact 48 live channels!
    cr_sessions = np.arange(d0 + 2, last_day, dtype=np.int64)
    p_cr = build_aligned_panel_from_arrays(market="US", first_day=d0, last_day=last_day, **kw)
    f_cr, m_cr, n_cr, meta_cr = compute_crypto_context_v2(
        cr_sessions, p_cr, include_optional_derivs=True, allow_dead_columns=False
    )
    assert len(n_cr) == 48
    assert meta_cr["pruned_weekend_gap_channels"] == list(WEEKEND_GAP_CONTEXT_CHANNELS)
    for wg in WEEKEND_GAP_CONTEXT_CHANNELS:
        assert wg not in n_cr

    # Verify <5% +-8 sigma clipping on all 4 heavy-tailed/regime channels under train-only scaling!
    split = len(cr_sessions) // 2
    for ch in (
        "mkt_funding_median_24h",
        "mkt_funding_extreme_pos_frac",
        "spot_cs_tail_crash_frac_1d",
        "derivs_oi_to_vol_ratio",
    ):
        j = n_cr.index(ch)
        v_tr = f_cr[:split, j][m_cr[:split, j] > 0].astype(np.float64)
        v_all = f_cr[:, j][m_cr[:, j] > 0].astype(np.float64)
        med, sc, _ = fbs.robust_center_scale(v_tr)
        clip_frac = float((np.abs((v_all - med) / sc) > 8.0).mean())
        assert clip_frac < 0.05, f"{ch} clipped {clip_frac:.2%} > 5%!"


def test_three_way_is_crypto_slice_verification() -> None:
    # 2 sessions: each has 3 equities + 2 crypto rows (total 10 rows)
    arr = {
        "pred": np.linspace(-0.02, 0.02, 10, dtype=np.float32),
        "y": np.linspace(-0.01, 0.03, 10, dtype=np.float32),
        "day": np.array([19500] * 5 + [19501] * 5, dtype=np.int64),
        "aid": np.array([0, 1, 2, 100, 101, 0, 1, 2, 100, 101], dtype=np.int64),
        "bounds": np.array([[0, 5], [5, 10]], dtype=np.int64),
        "target_valid": np.ones(10, dtype=bool),
        "is_crypto": np.array([False, False, False, True, True] * 2, dtype=bool),
    }
    res = summarize_three_way_slices(arr)
    assert res["unified"]["n_rows"] == 10 and res["unified"]["n_sessions"] == 2
    assert res["equities_only"]["n_rows"] == 6 and res["equities_only"]["n_crypto_rows"] == 0
    assert res["crypto_only"]["n_rows"] == 4 and res["crypto_only"]["n_crypto_rows"] == 4
    np.testing.assert_array_equal(
        res["equities_only"]["slice"]["bounds"], np.array([[0, 3], [3, 6]], dtype=np.int64)
    )
    np.testing.assert_array_equal(
        res["crypto_only"]["slice"]["bounds"], np.array([[0, 2], [2, 4]], dtype=np.int64)
    )

    # Backward compatibility: legacy equity-only NPZ without is_crypto key
    legacy = {k: v for k, v in arr.items() if k != "is_crypto"}
    res_leg = summarize_three_way_slices(legacy)
    assert res_leg["equities_only"]["n_rows"] == 10
    assert res_leg["crypto_only"]["n_rows"] == 0


# ---------------------------------------------------------------------------
# 6. Milestone 2a: All 6 NPZ Emitters (`cal_is_crypto`/`ev_is_crypto`) +
#    3-Way Asset-Class Breakdown in Master Evaluator
# ---------------------------------------------------------------------------


def _make_mock_sessions_for_emitters(
    *,
    n_sessions: int = 3,
    n_eq: int = 4,
    n_cr: int = 2,
    include_is_crypto: bool = True,
    day0: int = 19500,
) -> list[dict[str, torch.Tensor]]:
    rng = np.random.default_rng(77)
    n_a = n_eq + n_cr
    ic_vec = np.array([False] * n_eq + [True] * n_cr, dtype=bool)
    sessions: list[dict[str, torch.Tensor]] = []
    for i in range(n_sessions):
        sess: dict[str, torch.Tensor] = {
            "day_int": torch.tensor(day0 + i, dtype=torch.int64),
            "asset_ids": torch.arange(n_a, dtype=torch.int64),
            "prices": torch.from_numpy(rng.normal(0.0, 1.0, (n_a, 24)).astype(np.float32)),
            "fundamentals": torch.zeros((n_a, 19), dtype=torch.float32),
            "macro": torch.from_numpy(rng.normal(0.0, 1.0, (n_a, 18)).astype(np.float32)),
            "news": torch.zeros((n_a, 8), dtype=torch.float32),
            "charts": torch.zeros((n_a, 16), dtype=torch.float32),
            "physics_v4": torch.from_numpy(rng.normal(0.0, 1.0, (n_a, 80)).astype(np.float32)),
            "high_snr_context": torch.zeros((n_a, 8), dtype=torch.float32),
            "exposures": torch.from_numpy(rng.normal(0.0, 1.0, (n_a, 4)).astype(np.float32)),
            "rmt_loadings": torch.zeros((n_a, 5), dtype=torch.float32),
            "modality_mask": torch.ones((n_a, 5), dtype=torch.bool),
            "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
            "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((n_a,), 1e7, dtype=torch.float32),
            "target_returns": torch.from_numpy(rng.normal(0.0, 0.02, (n_a, 6)).astype(np.float32)),
            "horizon_mask": torch.ones((n_a, 6), dtype=torch.float32),
            "target_valid_mask": torch.ones((n_a,), dtype=torch.bool),
            "is_investable_liq": torch.ones((n_a,), dtype=torch.bool),
        }
        if include_is_crypto:
            sess["is_crypto"] = torch.from_numpy(ic_vec.copy())
        sessions.append(sess)
    return sessions


def test_all_6_npz_emitters_emit_is_crypto_and_legacy_false_default(tmp_path: Path) -> None:
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p
    import train_and_certify_5families_fp32 as s6

    from mars_titan.models.rivals_v13 import data as rdata
    from mars_titan.models.rivals_v13 import engine as reng
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    assert v127._eval_v12_split is v12p._eval_v12_split

    mixed_sess = _make_mock_sessions_for_emitters(include_is_crypto=True)
    legacy_sess = _make_mock_sessions_for_emitters(include_is_crypto=False)
    expected_mixed = np.tile(np.array([False, False, False, False, True, True], dtype=bool), 3)
    expected_legacy = np.zeros(18, dtype=bool)
    dev = torch.device("cpu")

    class _DummyV12Model(torch.nn.Module):
        def init_memory_bank(self) -> dict[str, Any]:
            return {}

        def forward(
            self,
            x: torch.Tensor,
            macro: torch.Tensor | None = None,
            asset_ids: torch.Tensor | None = None,
            mem_bank: Any = None,
        ) -> dict[str, torch.Tensor]:
            n = int(x.shape[0])
            z9 = torch.linspace(-0.04, 0.04, 9, dtype=torch.float32).unsqueeze(0).expand(n, 9)
            return {
                "y_hat": torch.linspace(-0.01, 0.01, n, dtype=torch.float32),
                "quantiles": z9.clone(),
                "dir_logit": torch.zeros(n, dtype=torch.float32),
                "p_noise": torch.full((n,), 0.2, dtype=torch.float32),
            }

    class _DummyS6Model(torch.nn.Module):
        def forward(
            self, batch: dict[str, torch.Tensor], state: Any = None
        ) -> dict[str, torch.Tensor]:
            n = int(batch["prices"].shape[0])
            return {"alpha": torch.zeros((n, 6), dtype=torch.float32)}

    m_v12 = _DummyV12Model()
    m_s6 = _DummyS6Model()
    bw = build_blackwell_profile("cpu")

    for tag_case, sess_list, exp_ic in (
        ("mixed", mixed_sess, expected_mixed),
        ("legacy", legacy_sess, expected_legacy),
    ):
        # 1. run_v12_pareto_arena_and_gpu_train_fp32 (also backs run_v12_7_dfl_sharpe_symplectic!)
        r_p = v12p._eval_v12_split(m_v12, sess_list, device=dev)["arr"]
        np.testing.assert_array_equal(r_p["is_crypto"], exp_ic)

        # 2. run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32
        r_5 = v125._eval_moe_split(m_v12, sess_list, device=dev)["arr"]
        np.testing.assert_array_equal(r_5["is_crypto"], exp_ic)

        # 3. run_v12_6_dualpath_gpu_cn_us_crypto_fp32
        r_6 = v126._eval_dualpath_split(m_v12, sess_list, device=dev)["arr"]
        np.testing.assert_array_equal(r_6["is_crypto"], exp_ic)

        # 4. train_and_certify_5families_fp32 (_eval_split_and_collect_arrays + save_canonical)
        r_s6 = s6._eval_split_and_collect_arrays(
            m_s6,
            sess_list,
            dev,
            bw,
            market="US",
            n_trials=1,
            featurizer=None,
            full_six_dim=False,
            collect_arrays=True,
        )["split_arrays"]
        np.testing.assert_array_equal(r_s6["is_crypto"], exp_ic)

        npz_p = tmp_path / f"emitter_{tag_case}.npz"
        s6.save_canonical_20key_npz(
            npz_p,
            cal_arr=r_s6,
            ev_arr=r_p,
            market="US",
            regime="US_2013",
            champion_id="TEST",
            record_id=f"test_{tag_case}",
            precision="fp32_strict",
        )
        with np.load(npz_p, allow_pickle=False) as z:
            assert z["cal_is_crypto"].dtype == np.bool_
            assert z["ev_is_crypto"].dtype == np.bool_
            np.testing.assert_array_equal(z["cal_is_crypto"], exp_ic)
            np.testing.assert_array_equal(z["ev_is_crypto"], exp_ic)

        # 5. rivals_v13 (data.extract_features -> SplitPredictions -> canonical_arrays -> NPZ)
        feats_l = [rdata.extract_features(s, i) for i, s in enumerate(sess_list)]
        sp = reng.SplitPredictions(
            name="eval",
            preds={"pred": np.zeros(18, dtype=np.float32)},
            q=None,
            conf=None,
            covered=np.ones(18, dtype=bool),
            y=np.concatenate([f.y for f in feats_l]),
            valid=np.concatenate([f.valid for f in feats_l]),
            vol=np.concatenate([f.vol for f in feats_l]),
            adv=np.concatenate([f.adv for f in feats_l]),
            exp=np.concatenate([f.exp for f in feats_l], axis=0),
            aid=np.concatenate([f.ids for f in feats_l]),
            day=np.concatenate([np.full(f.n_assets, f.day, dtype=np.int64) for f in feats_l]),
            bounds=np.array([[0, 6], [6, 12], [12, 18]], dtype=np.int64),
            nonfinite_pred=0,
            nonfinite_y=0,
            investable=np.concatenate([f.investable for f in feats_l]),  # type: ignore[arg-type]
            is_crypto=np.concatenate([f.is_crypto for f in feats_l]),  # type: ignore[arg-type]
        )
        can = reng.canonical_arrays(sp, candidate="pred", scale=1.0, native_q=False)
        np.testing.assert_array_equal(can["is_crypto"], exp_ic)
        r_npz = tmp_path / f"rival_{tag_case}.npz"
        reng.save_canonical_npz(
            r_npz,
            cal=can,
            ev=can,
            market="US",
            regime="US_2013",
            champion_id="RIVAL_TEST",
            record_id=f"rival_{tag_case}",
        )
        with np.load(r_npz, allow_pickle=False) as zr:
            np.testing.assert_array_equal(zr["cal_is_crypto"], exp_ic)
            np.testing.assert_array_equal(zr["ev_is_crypto"], exp_ic)

    # Multi-seed ensemble propagates is_crypto & rejects cross-seed is_crypto mismatch
    ms_out = tmp_path / "multiseed.npz"
    p_s1 = tmp_path / "emitter_mixed.npz"
    p_s2 = tmp_path / "emitter_mixed_copy.npz"
    p_s2.write_bytes(p_s1.read_bytes())
    s6.build_multiseed_champion_npz(
        [p_s1, p_s2],
        ms_out,
        market="US",
        regime="US_2013",
        champion_id="TEST",
        precision="fp32_strict",
    )
    with np.load(ms_out, allow_pickle=False) as zm:
        np.testing.assert_array_equal(zm["cal_is_crypto"], expected_mixed)
        np.testing.assert_array_equal(zm["ev_is_crypto"], expected_mixed)

    with pytest.raises(ValueError, match="is_crypto mismatch"):
        s6.build_multiseed_champion_npz(
            [p_s1, tmp_path / "emitter_legacy.npz"],
            tmp_path / "multiseed_bad.npz",
            market="US",
            regime="US_2013",
            champion_id="TEST",
            precision="fp32_strict",
        )


def test_master_evaluator_3way_asset_class_breakdown_and_legacy_compat(tmp_path: Path) -> None:
    import gzip

    import run_master_38metrics_9robustness_v13_fp32 as v13_runner

    from mars_titan.models.baselines.master_cross_stock_sota import QUANTILE_LEVELS_9

    def _write_npz(
        path: Path,
        *,
        seed: int,
        base_day: int,
        n_eq: int,
        n_cr: int,
        signal_eq: float,
        signal_cr: float,
        emit_is_crypto: bool = True,
    ) -> None:
        n_cal, n_ev = 28, 28
        n_a = n_eq + n_cr
        z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
        ic_row = np.array([False] * n_eq + [True] * n_cr, dtype=bool)
        rng_panel = np.random.default_rng(base_day)
        rng_m = np.random.default_rng(seed)

        def _make_split(n_s: int, d0: int) -> dict[str, np.ndarray]:
            n = n_s * n_a
            ic = np.tile(ic_row, n_s)
            y = rng_panel.normal(0.0005, 0.02, size=n).astype(np.float32)
            sig = np.where(ic, signal_cr, signal_eq).astype(np.float32)
            pred = (sig * y + rng_m.normal(0.0, 0.015, size=n)).astype(np.float32)
            vol = np.where(ic, 0.04, 0.02).astype(np.float32)
            q = (pred[:, None] + vol[:, None] * z_q[None, :]).astype(np.float32)
            out: dict[str, np.ndarray] = {
                "pred": pred,
                "y": y,
                "q": q,
                "vol": vol,
                "adv": np.full(n, 5e7, dtype=np.float32),
                "exp": rng_panel.normal(0.0, 1.0, size=(n, 4)).astype(np.float32),
                "aid": np.tile(np.arange(n_a, dtype=np.int64), n_s),
                "day": np.repeat(np.arange(d0, d0 + n_s, dtype=np.int64), n_a),
                "bounds": np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64),
                "prob_up": (1.0 / (1.0 + np.exp(-np.clip(pred / 0.01, -8.0, 8.0)))).astype(
                    np.float32
                ),
            }
            if emit_is_crypto:
                out["is_crypto"] = ic
            return out

        cal = _make_split(n_cal, base_day)
        ev = _make_split(n_ev, base_day + n_cal + 2)
        payload = {f"cal_{k}": v for k, v in cal.items()}
        payload.update({f"ev_{k}": v for k, v in ev.items()})
        payload["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(path), **payload)

    camp = tmp_path / "campaign_v13"
    rivals = tmp_path / "rivals_v13" / "runs" / "npz"
    out_dir = tmp_path / "audit_out"

    # 1. US moderno: MIXED Equities (14) + Crypto (6) per session (2 ours + 2 rivals)
    _write_npz(
        camp / "runs" / "t1" / "f1" / "npz" / "US" / "v12_6__DUALPATH__US__moderno__s42.npz",
        seed=10,
        base_day=19100,
        n_eq=14,
        n_cr=6,
        signal_eq=0.50,
        signal_cr=0.55,
        emit_is_crypto=True,
    )
    _write_npz(
        camp / "runs" / "t1" / "f2" / "npz" / "US" / "v12_7__DFL_APEX__US__moderno__s42.npz",
        seed=11,
        base_day=19100,
        n_eq=14,
        n_cr=6,
        signal_eq=0.45,
        signal_cr=0.50,
        emit_is_crypto=True,
    )
    _write_npz(
        rivals / "US" / "RIVAL__Ridge__v13_moderno_2000__s42.npz",
        seed=20,
        base_day=19100,
        n_eq=14,
        n_cr=6,
        signal_eq=0.20,
        signal_cr=0.15,
        emit_is_crypto=False,  # legacy rival without is_crypto on exact same panel -> inherits tag!
    )
    _write_npz(
        rivals / "US" / "RIVAL__LightGBM__v13_moderno_2000__s42.npz",
        seed=21,
        base_day=19100,
        n_eq=14,
        n_cr=6,
        signal_eq=0.22,
        signal_cr=0.18,
        emit_is_crypto=True,
    )

    # 2. CN moderno: LEGACY equity-only (NO is_crypto key -> must skip redundant sub-slices!)
    _write_npz(
        camp / "runs" / "t1" / "f1" / "npz" / "CN" / "v12_6__DUALPATH__CN__moderno__s42.npz",
        seed=30,
        base_day=19200,
        n_eq=16,
        n_cr=0,
        signal_eq=0.48,
        signal_cr=0.0,
        emit_is_crypto=False,
    )
    _write_npz(
        rivals / "CN" / "RIVAL__Ridge__v13_moderno_2000__s42.npz",
        seed=31,
        base_day=19200,
        n_eq=16,
        n_cr=0,
        signal_eq=0.18,
        signal_cr=0.0,
        emit_is_crypto=False,
    )

    # 3. CRYPTO moderno: PURE 24/7 crypto (all-True is_crypto -> must skip redundant sub-slices!)
    _write_npz(
        camp
        / "runs"
        / "t1"
        / "f1"
        / "npz"
        / "CRYPTO"
        / "v12_6__DUALPATH__CRYPTO__moderno__s42.npz",
        seed=40,
        base_day=19300,
        n_eq=0,
        n_cr=12,
        signal_eq=0.0,
        signal_cr=0.52,
        emit_is_crypto=True,
    )
    _write_npz(
        rivals / "CRYPTO" / "RIVAL__Ridge__v13_moderno_2000__s42.npz",
        seed=41,
        base_day=19300,
        n_eq=0,
        n_cr=12,
        signal_eq=0.0,
        signal_cr=0.18,
        emit_is_crypto=True,
    )

    rc = v13_runner.main(
        [
            "--campaign-root",
            str(camp),
            "--rivals-root",
            str(rivals),
            "--out-dir",
            str(out_dir),
            "--markets",
            "US,CN,CRYPTO",
            "--arms",
            "moderno",
            "--workers",
            "1",
        ]
    )
    assert rc == 0

    with gzip.open(out_dir / "master_38metrics_9robustness_v13_fp32.json.gz", "rt") as fh:
        payload = json.load(fh)
    summary = json.loads((out_dir / "summary_report_v13.json").read_text())
    md_text = (out_dir / "summary_table_v13.md").read_text()

    # Mixed US moderno has full 3-way breakdown (Unified + Equities-Only + Crypto-Only)
    us_arm = payload["market_arms"]["US__moderno"]
    acb = us_arm["asset_class_breakdown"]
    assert acb["has_mixed_equity_crypto"] is True
    assert acb["n_unified_obs"] == 28 * 20
    assert acb["n_equity_obs"] == 28 * 14
    assert acb["n_crypto_obs"] == 28 * 6
    for sk in ("unified", "equities_only", "crypto_only"):
        assert sk in acb["slices"]
        sb_sk = acb["slices"][sk]["dominance_scoreboard_clean_pre2024"]
        assert sb_sk["total_metrics_compared"] >= 44
    # Even the Grand Ensemble and legacy rival received both sub-slices!
    grand_m = next(
        m for m in us_arm["our_models"] if m["model_id"] == "MARS_TITAN_GRAND_V13_ENSEMBLE"
    )
    assert set(grand_m["asset_class_breakdown"]["slices"].keys()) == {
        "equities_only",
        "crypto_only",
    }
    ridge_m = next(r for r in us_arm["external_rivals"] if r["model_id"] == "Ridge")
    assert set(ridge_m["asset_class_breakdown"]["slices"].keys()) == {
        "equities_only",
        "crypto_only",
    }
    assert "asset_class_breakdown" in summary["market_arm_scoreboards"]["US__moderno"]
    assert (
        "asset_class_breakdown" in payload["protocol_3_cross_market_generalization"]["US__moderno"]
    )
    assert "Equities-Only" in md_text and "Crypto-Only" in md_text

    # Legacy equity-only CN moderno & pure 24/7 CRYPTO moderno skip redundant sub-slices cleanly!
    assert "asset_class_breakdown" not in payload["market_arms"]["CN__moderno"]
    assert "asset_class_breakdown" not in payload["market_arms"]["CRYPTO__moderno"]
    assert "CRYPTO__moderno" in payload["protocol_3_cross_market_generalization"]


def test_validate_block_v14_exhaustive_rescreen_and_honors_max_sessions_scan(
    tmp_path: Path,
) -> None:
    """Late-onset sparse noise triggers full-train re-screen; true leakage still fails closed."""
    import hashlib

    import validate_dataset_v14 as vd14

    from mars_titan.data.dataset_v13 import (
        FeatureBlock,
        epochs_sha256,
        grid_tickers_sha256,
        load_grid,
    )
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter

    n_sessions = 180
    n_assets = 80
    rng = np.random.default_rng(77)
    epochs = np.arange(18000, 18000 + n_sessions, dtype=np.int64)
    tickers = [f"COIN{i:03d}" for i in range(n_assets)]

    gdir = tmp_path / "grid" / "CN"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")

    # Build minimal modern SessionStore with independent targets
    y_mat = rng.normal(0.0, 0.03, size=(n_sessions, n_assets)).astype(np.float32)
    sdir = tmp_path / "store" / "CN" / "modern"
    w = SessionStoreWriter(sdir)
    for t in range(n_sessions):
        y_full = np.zeros((n_assets, 6), dtype=np.float32)
        y_full[:, 0] = y_mat[t]
        w.append(
            {
                "day_int": torch.tensor(int(epochs[t]), dtype=torch.int64),
                "asset_ids": torch.arange(n_assets, dtype=torch.int64),
                "prices": torch.ones((n_assets, 24), dtype=torch.float32),
                "fundamentals": torch.ones((n_assets, 19), dtype=torch.float32),
                "macro": torch.ones((n_assets, 18), dtype=torch.float32),
                "news": torch.zeros((n_assets, 8), dtype=torch.float32),
                "charts": torch.ones((n_assets, 16), dtype=torch.float32),
                "physics_v4": torch.ones((n_assets, 258), dtype=torch.float32),
                "exposures": torch.ones((n_assets, 4), dtype=torch.float32),
                "rmt_loadings": torch.ones((n_assets, 5), dtype=torch.float32),
                "high_snr_context": torch.ones((n_assets, 8), dtype=torch.float32),
                "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
                "modality_age": torch.zeros((n_assets, 5), dtype=torch.float32),
                "target_returns": torch.from_numpy(y_full),
                "horizon_mask": torch.ones((n_assets, 6), dtype=torch.float32),
                "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
                "is_investable_liq": torch.ones((n_assets,), dtype=torch.bool),
                "is_crypto": torch.ones((n_assets,), dtype=torch.bool),
                "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
                "price_raw": torch.full((n_assets,), 10.0, dtype=torch.float32),
                "vol_raw": torch.full((n_assets,), 1e6, dtype=torch.float32),
                "dollar_vol_raw": torch.full((n_assets,), 1e7, dtype=torch.float32),
                "is_microcap_spike_flag": torch.zeros((n_assets,), dtype=torch.bool),
            }
        )
    w.close()

    def _write_dense_block(name: str, feats: np.ndarray, mask: np.ndarray) -> Path:
        bdir = tmp_path / "blocks" / "CN" / name
        bdir.mkdir(parents=True, exist_ok=True)
        np.save(bdir / "features.npy", feats.astype(np.float32))
        np.save(bdir / "mask.npy", mask.astype(np.uint8))
        np.save(bdir / "session_epochs.npy", epochs)
        files = {}
        for fn in ("features.npy", "mask.npy", "session_epochs.npy"):
            raw_b = (bdir / fn).read_bytes()
            files[fn] = {"sha256": hashlib.sha256(raw_b).hexdigest(), "bytes": len(raw_b)}
        man = {
            "schema_version": 2,
            "block": name,
            "market": "CN",
            "per_asset": True,
            "storage_format": "dense",
            "bitpack_mask": False,
            "shape": list(feats.shape),
            "feat_shape": list(feats.shape),
            "mask_shape": list(mask.shape),
            "feature_names": ["ch_clean", "ch_late_or_leak"],
            "session_epochs_sha256": epochs_sha256(epochs),
            "tickers_sha256": grid_tickers_sha256(tmp_path, "CN"),
            "files": files,
        }
        (bdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return bdir

    # Fit before last 10 sessions -> 170 train sessions [0..169]
    fit_before = int(epochs[170])
    # Block A: late-onset channel active ONLY in [158..169] (12 days); last day 169 has single-day
    # noise r ≈ +0.45 so stride-18 sample (10 picks, hitting ONLY day 169!) flags >= 0.10,
    # whereas exact full-train across all 12 days has |r| < 0.05 -> must PASS after rescreen!
    f_a = np.zeros((n_sessions, n_assets, 2), dtype=np.float32)
    m_a = np.zeros((n_sessions, n_assets, 2), dtype=np.float32)
    f_a[:, :, 0] = rng.normal(0.0, 1.0, size=(n_sessions, n_assets))
    m_a[:, :, 0] = 1.0
    for t in range(158, 170):
        m_a[t, :, 1] = 1.0
        if t == 169:
            f_a[t, :, 1] = (18.0 * y_mat[t] + rng.normal(0.0, 0.8, size=n_assets)).astype(
                np.float32
            )
        elif t == 168:
            # Opposite sign on un-sampled day 168 cancels single-day noise across full train
            f_a[t, :, 1] = (-18.0 * y_mat[t] + rng.normal(0.0, 0.8, size=n_assets)).astype(
                np.float32
            )
        else:
            f_a[t, :, 1] = rng.normal(0.0, 1.0, size=n_assets).astype(np.float32)

    bdir_a = _write_dense_block("late_onset_clean", f_a, m_a)
    ep_g, tk_g = load_grid(tmp_path, "CN")
    tk_sha = grid_tickers_sha256(tmp_path, "CN")
    st = SessionStore(sdir)
    blk_a = FeatureBlock(
        bdir_a, grid_epochs=ep_g, n_assets=len(tk_g), grid_tickers_sha=tk_sha, grid_tickers=tk_g
    )
    rep_a = vd14.validate_block_v14(
        blk_a, st, fit_before_day=fit_before, max_abs_corr=0.10, max_train_sessions=10
    )
    assert rep_a["leakage_screen_passed"] is True
    assert rep_a["train_sessions_checked"] == 170
    assert rep_a["exhaustive_rescreen_channels"] == [1]
    assert rep_a["max_train_abs_corr"] < 0.10

    # validate_dataset_v14 honors explicit max_sessions_scan > 128 without clamping at 128
    rep_ds = vd14.validate_dataset_v14(
        tmp_path,
        "CN",
        blocks=["late_onset_clean"],
        max_sessions_scan=160,
        check_zero_dead_base=False,
        fit_before_day=fit_before,
    )
    assert rep_ds["blocks"]["late_onset_clean"]["train_sessions_checked"] >= 160

    # Block B: genuine target leakage across train -> exhaustive re-screen MUST STILL FAIL CLOSED!
    f_b = f_a.copy()
    m_b = m_a.copy()
    f_b[:170, :, 1] = (20.0 * y_mat[:170] + rng.normal(0.0, 0.5, size=(170, n_assets))).astype(
        np.float32
    )
    m_b[:170, :, 1] = 1.0
    bdir_b = _write_dense_block("true_leak", f_b, m_b)
    blk_b = FeatureBlock(
        bdir_b, grid_epochs=ep_g, n_assets=len(tk_g), grid_tickers_sha=tk_sha, grid_tickers=tk_g
    )
    with pytest.raises(ValueError, match="FAILED train-only leakage screen"):
        vd14.validate_block_v14(
            blk_b, st, fit_before_day=fit_before, max_abs_corr=0.10, max_train_sessions=10
        )

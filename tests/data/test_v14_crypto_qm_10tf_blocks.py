"""Unit, causality, invariance, blocklist & CSR round-trip tests for Dataset V14 Track 3.

Covers:
  1. ``crypto_context_v2_v14`` (survivorship-free delisted inclusion, leveraged-token exclusion,
     strict US 16:00 ET / 21:00 UTC vs CN 07:00 UTC close cutoff, exact 0.0 future-mutation diff,
     v11 + Binance stitch, century calendar alignment, optional derivs, zero dead/constant cols).
  2. ``quant34_and_10tf_v14`` (34 live channels / 0 dead, retrospective dividend back-adjustment
     invariance with exact 0.0 diff on raw Amihud, fixed non-zero vr_q4 & non-constant
     bar_completeness_entropy on 1d/4h/CN-1h/1w/1mo/1y, v13 stream-copy upgrade, CSR
     ``tickers_subset`` round-trip through ``FeatureBlock`` & ``BlockAugmenter``).
  3. ``quantmind_v2_v14`` (fail-closed blocklist on ``jevm_cls_jinshi_all``, ``finrpt_cn``,
     ``holdout_2024``, FinMultiTime US headline-only trap fix, CN ``"nan"``->``summary[:200]``
     fallback, exact after-hours ``>= 16:00 ET`` / ``>= 15:00 CST`` shift to ``d+1`` with exact
     0.0 future leakage, 24-channel CSR round-trip through ``FeatureBlock`` + ``BlockAugmenter``).
"""

from __future__ import annotations

import datetime as dt
import json
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mars_titan.data.crypto_context_v2_v14 import (
    CORE_CRYPTO_V2_FEATURE_NAMES,
    MS_PER_DAY,
    MS_PER_HOUR,
    OPTIONAL_DERIVS_FEATURE_NAMES,
    build_aligned_panel_from_arrays,
    compute_crypto_context_v2,
    is_leveraged_token,
    session_close_cutoff_utc_ms,
    write_crypto_context_v2_block,
)
from mars_titan.data.crypto_context_v13 import SealViolationError
from mars_titan.data.dataset_v13 import (
    VERIFIED_MARKER,
    BlockAugmenter,
    FeatureBlock,
    build_block_transforms,
)
from mars_titan.data.multires_10tf_direct_fusion_v11 import (
    MultiScale10TFConfig,
    MultiScale10TFFusionAdapter,
)
from mars_titan.data.multires_10tf_vectorized_v13 import (
    IDX_1D,
    IDX_VR_HURST,
    TIMEFRAMES_10,
    TRAJ_FEATURES_6,
    TRAJ_SLICES,
)
from mars_titan.data.quant34_and_10tf_v14 import (
    IDX_AMIHUD,
    IDX_COMP_ENTROPY,
    QUANT34_AMIHUD_IDX,
    QUANT34_FEATURE_NAMES,
    QUANT34_NUM_FEATURES,
    compute_intraday_10tf_v2_from_daily_and_intraday,
    compute_intraday_traj_v2_csr,
    compute_quant34_v2,
    stream_upgrade_v13_intraday_10tf_to_csr,
    stream_upgrade_v13_traj_to_csr,
    write_intraday_10tf_v2_csr,
    write_intraday_traj_v2_csr,
    write_quant34_v2_csr,
)
from mars_titan.data.quantmind_v2_v14 import (
    QUANTMIND_V2_FEATURE_NAMES,
    QUANTMIND_V2_NUM_FEATURES,
    NewsEventV2,
    assert_path_allowed,
    assign_causal_session_index,
    compute_quantmind_v2_csr,
    load_cn_finmultitime_events,
    load_us_finmultitime_headline_only,
    resolve_cn_finmultitime_headline,
    score_bilingual_financial_sentiment,
    write_quantmind_v2_csr,
)
from scripts.fit_block_scalers_v13 import fit_block_scaler


def _write_grid(root: Path, market: str, epochs: np.ndarray, tickers: list[str]) -> None:
    gdir = root / "grid" / market
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / "session_epochs.npy", epochs.astype(np.int64))
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")


def _weekday_epochs(start_iso: str, n_sessions: int) -> np.ndarray:
    d = dt.date.fromisoformat(start_iso)
    epoch = dt.date(1970, 1, 1)
    out: list[int] = []
    while len(out) < n_sessions:
        if d.weekday() < 5:
            out.append((d - epoch).days)
        d += dt.timedelta(days=1)
    return np.asarray(out, dtype=np.int64)


# ===========================================================================
# 1. crypto_context_v2_v14 tests
# ===========================================================================


def _make_synthetic_crypto_inputs(
    first_day: int,
    n_days: int,
    *,
    include_delisted: bool = True,
    include_leveraged: bool = True,
    include_optional_derivs: bool = True,
    mutate_after_ms: int | None = None,
    seed: int = 11,
) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    # 12 base real spot coins + 2 delisted -> > 10 active so top-10 vol conc varies.
    base_spot = [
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
        "ATOMUSDT",
    ]
    delisted_spot = ["FTTUSDT", "LUNAUSDT"] if include_delisted else []
    lev_spot = ["BTCUPUSDT", "BTCDOWNUSDT", "ETHBULLUSDT", "BEARUSDT"] if include_leveraged else []
    all_spot = base_spot + delisted_spot + lev_spot
    perp_syms = (
        ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "FTTUSDT"]
        if include_delisted
        else [
            "BTCUSDT",
            "ETHUSDT",
            "SOLUSDT",
            "BNBUSDT",
        ]
    )

    # Pre-Binance v11 daily baseline for first 20 calendar days (BTCUSDT & ETHUSDT)
    v11_end = first_day + 20
    v11_sym, v11_s, v11_e, v11_o, v11_h, v11_l, v11_c, v11_qv = ([] for _ in range(8))
    for sym, p0 in (("BTCUSDT", 2500.0), ("ETHUSDT", 220.0)):
        px = p0
        for d in range(first_day, v11_end):
            ret = float(rng.normal(0.002, 0.03))
            o = px
            c = max(1.0, o * float(np.exp(ret)))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.015))))
            lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.015))))
            qv = float(rng.uniform(5e7, 3e8))
            v11_sym.append(sym)
            v11_s.append(d * MS_PER_DAY)
            v11_e.append((d + 1) * MS_PER_DAY - 1)
            v11_o.append(o)
            v11_h.append(h)
            v11_l.append(lo)
            v11_c.append(c)
            v11_qv.append(qv)
            px = c

    # Binance 1h spot bars starting at day first_day + 20 through first_day + n_days - 1
    rng_lev = np.random.default_rng(seed + 777)
    s_sym, s_st, s_en, s_o, s_h, s_l, s_c, s_qv, s_tb = ([] for _ in range(9))
    spot_last_close: dict[tuple[str, int], float] = {}
    for s_idx, sym in enumerate(all_spot):
        r_cur = rng_lev if sym in lev_spot else rng
        px = 3000.0 if sym == "BTCUSDT" else (250.0 if sym == "ETHUSDT" else 10.0 + 3.0 * s_idx)
        end_day = first_day + n_days
        if sym in delisted_spot:
            end_day = first_day + n_days - 30  # delisted 30 days before end
        for d in range(v11_end, end_day):
            for hr in (0, 5, 6, 7, 12, 19, 20, 21, 23):
                t_start = d * MS_PER_DAY + hr * MS_PER_HOUR
                t_end = t_start + MS_PER_HOUR - 1
                # Inject realistic crash days so tail_crash_frac is non-constant
                shock = (
                    -0.14
                    if (
                        sym in ("SOLUSDT", "ADAUSDT", "FTTUSDT")
                        and (d - first_day) % 19 == 0
                        and hr == 5
                    )
                    else 0.0
                )
                ret = float(r_cur.normal(0.0005, 0.012)) + shock
                if sym in lev_spot:
                    ret = 0.45 if (d + hr) % 2 == 0 else -0.35
                o = px
                c = max(0.01, o * float(np.exp(ret)))
                h = max(o, c) * (1.0 + abs(float(r_cur.normal(0.0, 0.006))))
                lo = min(o, c) * (1.0 - abs(float(r_cur.normal(0.0, 0.006))))
                qv = float(r_cur.uniform(1e6, 5e7)) * (10.0 if sym == "BTCUSDT" else 1.0)
                if sym in lev_spot:
                    qv *= 1e4  # extreme volume so any leak into cross-section is blatantly obvious
                tb = qv * float(r_cur.uniform(0.35, 0.65))
                px = c
                c_out, h_out, lo_out, qv_out, tb_out = c, h, lo, qv, tb
                if mutate_after_ms is not None and t_end >= mutate_after_ms:
                    c_out = c * 1.45
                    h_out = max(h, c_out) * 1.05
                    lo_out = lo * 0.85
                    qv_out = qv * 8.0
                    tb_out = qv_out * 0.95
                s_sym.append(sym)
                s_st.append(t_start)
                s_en.append(t_end)
                s_o.append(o)
                s_h.append(h_out)
                s_l.append(lo_out)
                s_c.append(c_out)
                s_qv.append(qv_out)
                s_tb.append(tb_out)
                spot_last_close[(sym, t_start)] = c_out

    # Binance UM perp 1h & 8h funding prints
    p_sym, p_st, p_en, p_o, p_h, p_l, p_c, p_qv = ([] for _ in range(8))
    f_sym, f_ts, f_rate = [], [], []
    prem_sym, prem_ts, prem_c = [], [], []
    m_sym, m_ts, m_oi, m_tt, m_tk = [], [], [], [], []
    for sym in perp_syms:
        end_day = first_day + n_days - (30 if sym == "FTTUSDT" else 0)
        for d in range(v11_end + 10, end_day):
            for hr in (0, 5, 6, 7, 12, 19, 20, 21, 23):
                t_start = d * MS_PER_DAY + hr * MS_PER_HOUR
                t_end = t_start + MS_PER_HOUR - 1
                base_c = spot_last_close.get((sym, t_start), 100.0)
                basis = float(rng.normal(0.0005, 0.004))
                c = base_c * float(np.exp(basis))
                o = c * float(np.exp(float(rng.normal(0.0, 0.003))))
                h = max(o, c) * 1.005
                lo = min(o, c) * 0.995
                qv = float(rng.uniform(2e6, 8e7)) * (8.0 if sym == "BTCUSDT" else 1.0)
                if mutate_after_ms is not None and t_end >= mutate_after_ms:
                    c *= 9.0
                    qv *= 100.0
                p_sym.append(sym)
                p_st.append(t_start)
                p_en.append(t_end)
                p_o.append(o)
                p_h.append(h)
                p_l.append(lo)
                p_c.append(c)
                p_qv.append(qv)
                if include_optional_derivs:
                    pb = basis + float(rng.normal(0.0, 0.001))
                    oi_v = float(rng.uniform(1e8, 5e8)) * (5.0 if sym == "BTCUSDT" else 1.0)
                    tt_v = float(rng.uniform(0.7, 1.8))
                    tk_v = float(rng.uniform(0.6, 1.6))
                    if mutate_after_ms is not None and t_end >= mutate_after_ms:
                        pb += 0.09
                        oi_v *= 20.0
                        tt_v *= 5.0
                        tk_v *= 5.0
                    prem_sym.append(sym)
                    prem_ts.append(t_end)
                    prem_c.append(pb)
                    m_sym.append(sym)
                    m_ts.append(t_end)
                    m_oi.append(oi_v)
                    m_tt.append(tt_v)
                    m_tk.append(tk_v)
            for f_hr in (0, 8, 16):
                fts = d * MS_PER_DAY + f_hr * MS_PER_HOUR
                # Vary sign & extremes so both extreme_pos and extreme_neg are non-constant
                if (d - first_day) % 11 == 0:
                    fr = 0.00045
                elif (d - first_day) % 13 == 0:
                    fr = -0.00025
                else:
                    fr = float(rng.normal(0.0001, 0.00015))
                if mutate_after_ms is not None and fts > mutate_after_ms:
                    fr = 0.05
                f_sym.append(sym)
                f_ts.append(fts)
                f_rate.append(fr)

    out: dict[str, dict[str, np.ndarray]] = {
        "spot_v11_1d": {
            "symbol": np.array(v11_sym),
            "bar_start_ts_ms": np.array(v11_s, dtype=np.int64),
            "bar_end_ts_ms": np.array(v11_e, dtype=np.int64),
            "open": np.array(v11_o, dtype=np.float64),
            "high": np.array(v11_h, dtype=np.float64),
            "low": np.array(v11_l, dtype=np.float64),
            "close": np.array(v11_c, dtype=np.float64),
            "quote_volume": np.array(v11_qv, dtype=np.float64),
        },
        "spot_1h": {
            "symbol": np.array(s_sym),
            "bar_start_ts_ms": np.array(s_st, dtype=np.int64),
            "bar_end_ts_ms": np.array(s_en, dtype=np.int64),
            "open": np.array(s_o, dtype=np.float64),
            "high": np.array(s_h, dtype=np.float64),
            "low": np.array(s_l, dtype=np.float64),
            "close": np.array(s_c, dtype=np.float64),
            "quote_volume": np.array(s_qv, dtype=np.float64),
            "taker_buy_quote_volume": np.array(s_tb, dtype=np.float64),
        },
        "perp_1h": {
            "symbol": np.array(p_sym),
            "bar_start_ts_ms": np.array(p_st, dtype=np.int64),
            "bar_end_ts_ms": np.array(p_en, dtype=np.int64),
            "open": np.array(p_o, dtype=np.float64),
            "high": np.array(p_h, dtype=np.float64),
            "low": np.array(p_l, dtype=np.float64),
            "close": np.array(p_c, dtype=np.float64),
            "quote_volume": np.array(p_qv, dtype=np.float64),
        },
        "funding": {
            "symbol": np.array(f_sym),
            "funding_ts_ms": np.array(f_ts, dtype=np.int64),
            "funding_rate": np.array(f_rate, dtype=np.float64),
        },
    }
    if include_optional_derivs:
        out["derivs_prem"] = {
            "symbol": np.array(prem_sym),
            "close_time_ms": np.array(prem_ts, dtype=np.int64),
            "close": np.array(prem_c, dtype=np.float64),
        }
        out["derivs_metrics"] = {
            "symbol": np.array(m_sym),
            "ts_end_ms": np.array(m_ts, dtype=np.int64),
            "open_interest_value": np.array(m_oi, dtype=np.float64),
            "toptrader_ls_pos": np.array(m_tt, dtype=np.float64),
            "taker_ls_vol_ratio": np.array(m_tk, dtype=np.float64),
        }
    return out


def test_crypto_context_v2_survivorship_leveraged_stitch_and_zero_dead_cols(tmp_path: Path) -> None:
    """Delisted coins included, leveraged tokens excluded, v11+Binance stitch clean, 0 dead cols."""
    assert is_leveraged_token("BTCUPUSDT")
    assert is_leveraged_token("1INCHDOWNUSDT")
    assert is_leveraged_token("ETHBULLUSDT")
    assert is_leveraged_token("BEARUSDT")
    assert not is_leveraged_token("BTCUSDT")
    assert not is_leveraged_token("FTTUSDT")

    # 2021-12-01..2022-04-30 (~150 calendar days); prepend 20 pre-crypto century days!
    first_day = (dt.date(2021, 12, 1) - dt.date(1970, 1, 1)).days
    n_days = 150
    last_day = first_day + n_days - 1
    century_pre = _weekday_epochs("1995-01-03", 15)
    modern_sess = _weekday_epochs("2021-12-02", 100)
    sessions = np.concatenate([century_pre, modern_sess])

    data_with_lev = _make_synthetic_crypto_inputs(
        first_day, n_days, include_delisted=True, include_leveraged=True
    )
    data_no_lev = _make_synthetic_crypto_inputs(
        first_day, n_days, include_delisted=True, include_leveraged=False
    )
    data_no_delist = _make_synthetic_crypto_inputs(
        first_day, n_days, include_delisted=False, include_leveraged=False
    )

    panel_lev = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=last_day, **data_with_lev
    )
    panel_nolev = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=last_day, **data_no_lev
    )
    panel_nodel = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=last_day, **data_no_delist
    )

    # Leveraged tokens strictly excluded; delisted FTTUSDT & LUNAUSDT strictly included!
    assert "FTTUSDT" in panel_lev.spot_symbols
    assert "LUNAUSDT" in panel_lev.spot_symbols
    assert "FTTUSDT" in panel_lev.perp_symbols
    assert not any(is_leveraged_token(s) for s in panel_lev.spot_symbols)
    assert len(panel_lev.metadata["leveraged_tokens_excluded_spot"]) == 4

    f_lev, m_lev, names, meta = compute_crypto_context_v2(
        sessions, panel_lev, include_optional_derivs=True, allow_dead_columns=False
    )
    f_nolev, m_nolev, _, _ = compute_crypto_context_v2(
        sessions, panel_nolev, include_optional_derivs=True, allow_dead_columns=False
    )
    f_nodel, _, _, _ = compute_crypto_context_v2(
        sessions, panel_nodel, include_optional_derivs=True, allow_dead_columns=False
    )

    assert (
        len(names) == len(CORE_CRYPTO_V2_FEATURE_NAMES) + len(OPTIONAL_DERIVS_FEATURE_NAMES) == 50
    )
    assert f_lev.dtype == np.float32 and m_lev.dtype == np.uint8
    assert bool(np.isfinite(f_lev).all())
    assert not bool(np.any(f_lev[m_lev == 0] != 0.0))
    # Pre-2014 century sessions cleanly masked 0!
    assert int(m_lev[: len(century_pre)].sum()) == 0
    assert float(np.abs(f_lev[: len(century_pre)]).max()) == 0.0
    # v11 pre-Binance stitch produces live BTC/ETH returns before Binance 1h starts
    assert bool(m_lev[len(century_pre) + 5, 0] == 1)
    # Leveraged tokens had ZERO impact (exact 0.0 diff vs non-leveraged input)
    assert np.array_equal(f_lev, f_nolev)
    assert np.array_equal(m_lev, m_nolev)
    # Delisted coins genuinely change cross-sectional features while active
    idx_cs_ew = names.index("spot_cs_ret_ew_1d")
    assert float(np.abs(f_nolev[:, idx_cs_ew] - f_nodel[:, idx_cs_ew]).max()) > 1e-4

    # Write & round-trip through FeatureBlock + BlockAugmenter
    tickers = ["AAPL", "MSFT", "NVDA"]
    _write_grid(tmp_path, "US", sessions, tickers)
    bdir = tmp_path / "blocks" / "US" / "crypto_context_v2"
    man = write_crypto_context_v2_block(
        bdir, features=f_lev, mask=m_lev, feature_names=names, session_epochs=sessions
    )
    assert man["shape"] == [len(sessions), 50]
    (bdir / VERIFIED_MARKER).write_text("{}", encoding="utf-8")
    blk = FeatureBlock(bdir, grid_epochs=sessions, n_assets=len(tickers), grid_tickers=tickers)
    f_row, m_row = blk.rows(int(sessions[-1]), np.array([0, 2], dtype=np.int64))
    assert np.array_equal(f_row[0], f_lev[-1]) and np.array_equal(
        m_row[0], m_lev[-1].astype(np.float32)
    )
    assert meta["n_core_channels"] == 44


@pytest.mark.parametrize("market,dst_aware", [("US", True), ("US", False), ("CN", True)])
def test_crypto_context_v2_strict_market_close_cutoff_zero_future_diff(
    market: str, dst_aware: bool
) -> None:
    """Mutating ANY crypto bar/funding AFTER session d's market close yields EXACT 0.0 diff <= d."""
    # Winter EST period (2022-01-03..2022-05-01): US close = 21:00 UTC, CN close = 07:00 UTC
    first_day = (dt.date(2021, 12, 1) - dt.date(1970, 1, 1)).days
    n_days = 150
    last_day = first_day + n_days - 1
    sessions = _weekday_epochs("2021-12-02", 95)

    cut_pos = 60
    cut_day = int(sessions[cut_pos])
    cutoff_ms = int(session_close_cutoff_utc_ms(market, [cut_day], dst_aware=dst_aware)[0])
    if market == "CN":
        assert cutoff_ms == cut_day * MS_PER_DAY + 7 * MS_PER_HOUR
    elif not dst_aware:
        assert cutoff_ms == cut_day * MS_PER_DAY + 21 * MS_PER_HOUR

    base_data = _make_synthetic_crypto_inputs(first_day, n_days, mutate_after_ms=None, seed=7)
    mut_data = _make_synthetic_crypto_inputs(first_day, n_days, mutate_after_ms=cutoff_ms, seed=7)

    p_base = build_aligned_panel_from_arrays(
        market=market, first_day=first_day, last_day=last_day, dst_aware=dst_aware, **base_data
    )
    p_mut = build_aligned_panel_from_arrays(
        market=market, first_day=first_day, last_day=last_day, dst_aware=dst_aware, **mut_data
    )

    f_base, m_base, _, _ = compute_crypto_context_v2(sessions, p_base, include_optional_derivs=True)
    f_mut, m_mut, _, _ = compute_crypto_context_v2(sessions, p_mut, include_optional_derivs=True)

    # EXACT 0.0 diff on ALL sessions <= cut_pos (including cut_day itself!)
    assert float(np.abs(f_base[: cut_pos + 1] - f_mut[: cut_pos + 1]).max()) == 0.0
    assert np.array_equal(m_base[: cut_pos + 1], m_mut[: cut_pos + 1])
    # And future sessions > cut_pos MUST reflect the mutation (proving mutation was active!)
    assert float(np.abs(f_base[cut_pos + 1 :] - f_mut[cut_pos + 1 :]).max()) > 1e-2


def test_crypto_context_v2_us_vs_cn_intraday_cutoff_separation() -> None:
    """12:00 UTC bar on date d enters US session d (21:00 UTC) but NOT CN session d (07:00 UTC)."""
    first_day = (dt.date(2022, 1, 1) - dt.date(1970, 1, 1)).days
    n_days = 100
    last_day = first_day + n_days - 1
    sessions = _weekday_epochs("2022-01-03", 65)
    target_idx = 45
    target_day = int(sessions[target_idx])
    noon_utc_ms = target_day * MS_PER_DAY + 12 * MS_PER_HOUR

    base_data = _make_synthetic_crypto_inputs(first_day, n_days, mutate_after_ms=None, seed=9)
    mut_data = _make_synthetic_crypto_inputs(first_day, n_days, mutate_after_ms=noon_utc_ms, seed=9)

    p_cn_b = build_aligned_panel_from_arrays(
        market="CN", first_day=first_day, last_day=last_day, **base_data
    )
    p_cn_m = build_aligned_panel_from_arrays(
        market="CN", first_day=first_day, last_day=last_day, **mut_data
    )
    f_cn_b, _, _, _ = compute_crypto_context_v2(sessions, p_cn_b, include_optional_derivs=False)
    f_cn_m, _, _, _ = compute_crypto_context_v2(sessions, p_cn_m, include_optional_derivs=False)
    # 12:00 UTC is AFTER CN 07:00 UTC close -> EXACT 0.0 diff for CN on target_day!
    assert float(np.abs(f_cn_b[: target_idx + 1] - f_cn_m[: target_idx + 1]).max()) == 0.0

    p_us_b = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=last_day, **base_data
    )
    p_us_m = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=last_day, **mut_data
    )
    f_us_b, _, _, _ = compute_crypto_context_v2(sessions, p_us_b, include_optional_derivs=False)
    f_us_m, _, _, _ = compute_crypto_context_v2(sessions, p_us_m, include_optional_derivs=False)
    # 12:00 UTC < US 21:00 UTC close -> US observes it on target_day (0.0 diff < target_day).
    assert float(np.abs(f_us_b[:target_idx] - f_us_m[:target_idx]).max()) == 0.0
    assert float(np.abs(f_us_b[target_idx] - f_us_m[target_idx]).max()) > 1e-2


# ===========================================================================
# 2. quant34_and_10tf_v14 tests
# ===========================================================================


def _make_synthetic_equity_panel(
    n_t: int = 300,
    n_a: int = 10,
    *,
    div_day: int | None = None,
    div_factor: float = 0.80,
    seed: int = 31,
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    epochs = _weekday_epochs("2021-01-04", n_t)
    tickers = [f"EQ{i:03d}" for i in range(n_a)]

    rets = rng.normal(0.0004, 0.022, size=(n_t, n_a))
    # Inject realistic 3% fat-tail shocks so BNS RV > BV on macro bars.
    jump_mask = rng.random(size=(n_t, n_a)) < 0.03
    rets = rets + jump_mask * rng.choice([-1.0, 1.0], size=(n_t, n_a)) * rng.uniform(
        0.07, 0.14, size=(n_t, n_a)
    )
    raw_close = 40.0 * np.exp(np.cumsum(rets, axis=0))
    raw_open = raw_close * np.exp(rng.normal(0.0, 0.008, size=(n_t, n_a)))
    raw_high = np.maximum(raw_open, raw_close) * (
        1.0 + np.abs(rng.normal(0.0, 0.012, size=(n_t, n_a)))
    )
    raw_low = np.minimum(raw_open, raw_close) * (
        1.0 - np.abs(rng.normal(0.0, 0.012, size=(n_t, n_a)))
    )
    raw_vol = rng.uniform(5e4, 2e6, size=(n_t, n_a))
    raw_dvol = raw_close * raw_vol

    adj_open = raw_open.copy()
    adj_high = raw_high.copy()
    adj_low = raw_low.copy()
    adj_close = raw_close.copy()
    if div_day is not None:
        # Simulate retrospective dividend back-adjustment: pre-div adj OHLC * div_factor
        # while raw tape (raw_close * raw_vol) is UNCHANGED!
        adj_open[:div_day] *= div_factor
        adj_high[:div_day] *= div_factor
        adj_low[:div_day] *= div_factor
        adj_close[:div_day] *= div_factor

    panel = {
        "open": adj_open,
        "high": adj_high,
        "low": adj_low,
        "close": adj_close,
        "volume": raw_vol.copy(),
    }
    macro = {
        "yield_curve_10y2y": np.cumsum(rng.normal(0.0, 0.05, size=n_t)),
        "hy_credit_spread": 4.0 + np.cumsum(rng.normal(0.0, 0.08, size=n_t)),
        "m2_yoy": 8.0 + np.cumsum(rng.normal(0.0, 0.2, size=n_t)),
        "vix": 20.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_t)),
        "dxy_ret": rng.normal(0.0, 0.005, size=n_t),
    }
    return epochs, tickers, panel, raw_dvol, macro


def test_quant34_v2_34_live_cols_dividend_invariance_and_csr_roundtrip(tmp_path: Path) -> None:
    """34 live cols (0 dead), exact 0.0 raw-Amihud diff under dividend back-adj, CSR roundtrip."""
    div_day = 180
    epochs, tickers, p_nodiv, rdv, macro = _make_synthetic_equity_panel(
        260, 8, div_day=None, seed=41
    )
    _, _, p_withdiv, rdv2, _ = _make_synthetic_equity_panel(
        260, 8, div_day=div_day, div_factor=0.75, seed=41
    )
    assert np.array_equal(rdv, rdv2)

    # Confirm adjusted close DID change before div_day while raw tape did not
    assert float(np.abs(p_nodiv["close"][:div_day] - p_withdiv["close"][:div_day]).max()) > 1.0

    f_nodiv, m_nodiv = compute_quant34_v2(p_nodiv, market="US", raw_dollar_vol=rdv, macro=macro)
    f_div, m_div = compute_quant34_v2(p_withdiv, market="US", raw_dollar_vol=rdv2, macro=macro)

    assert f_nodiv.shape == (260, 8, QUANT34_NUM_FEATURES)
    assert QUANT34_NUM_FEATURES == 34 and len(QUANT34_FEATURE_NAMES) == 34
    assert not any(n.startswith("crypto_") for n in QUANT34_FEATURE_NAMES)
    assert bool(np.isfinite(f_nodiv).all())
    assert not bool(np.any(f_nodiv[m_nodiv == 0] != 0.0))

    # Exact 0.0 diff on raw unadjusted Amihud (col 8) for days < div_day under 25% dividend.
    ami_diff = float(
        np.abs(
            f_nodiv[:div_day, :, QUANT34_AMIHUD_IDX] - f_div[:div_day, :, QUANT34_AMIHUD_IDX]
        ).max()
    )
    assert ami_diff == 0.0, f"Raw Amihud leaked future dividend back-adjustment: diff={ami_diff}"

    # Write CSR with allow_dead_columns=False -> proves ALL 34/34 channels live & non-constant!
    _write_grid(tmp_path, "US", epochs, tickers)
    bdir = tmp_path / "blocks" / "US" / "quant34_v2"
    man = write_quant34_v2_csr(
        bdir,
        features=f_nodiv,
        mask=m_nodiv,
        session_epochs=epochs,
        tickers=tickers,
        allow_dead_columns=False,
    )
    assert man["dead_columns"] == [] and man["constant_columns"] == []
    assert man["bitpack_mask"] is True
    (bdir / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    # Roundtrip via FeatureBlock + fit_block_scaler + BlockAugmenter
    blk = FeatureBlock(bdir, grid_epochs=epochs, n_assets=len(tickers), grid_tickers=tickers)
    sc = fit_block_scaler(blk, epochs, fit_before_day=int(epochs[200]), min_observed=10)
    (bdir / "scaler_train.json").write_text(json.dumps(sc), encoding="utf-8")
    aug = build_block_transforms("US", tmp_path, blocks=["quant34_v2"])[0]
    sess = {
        "day_int": torch.tensor(int(epochs[210]), dtype=torch.int64),
        "asset_ids": torch.arange(len(tickers), dtype=torch.int64),
        "physics_v4": torch.zeros((len(tickers), 4), dtype=torch.float32),
    }
    out = aug(sess)
    assert out["physics_v4"].shape == (len(tickers), 4 + 68)
    assert torch.isfinite(out["physics_v4"]).all()


def _make_synthetic_intraday_bars(
    n_t: int, n_a: int, market: str, seed: int = 55
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    bars_per_tf = {
        "1m": 20,
        "5m": 12,
        "15m": 8,
        "30m": TRAJ_SLICES[market],
        "1h": 4 if market == "CN" else 7,
        "4h": 1 if market == "CN" else 2,
    }
    by_tf: dict[str, dict[str, np.ndarray]] = {}
    traj_30m: dict[str, np.ndarray] = {}
    for tf, nb in bars_per_tf.items():
        si_l, ti_l, o_l, h_l, l_l, c_l, v_l, vw_l, idx_l = ([] for _ in range(9))
        for a in range(n_a):
            px = 25.0 + 5.0 * a
            for t in range(n_t):
                for b in range(nb):
                    ret = float(rng.normal(0.0, 0.008))
                    o = px
                    c = max(0.5, o * float(np.exp(ret)))
                    h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.004))))
                    lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.004))))
                    v = float(rng.uniform(1e3, 2e5))
                    vw = (h + lo + c) / 3.0
                    si_l.append(t)
                    ti_l.append(a)
                    o_l.append(o)
                    h_l.append(h)
                    l_l.append(lo)
                    c_l.append(c)
                    v_l.append(v)
                    vw_l.append(vw)
                    idx_l.append(b)
                    px = c
        rec = {
            "si": np.array(si_l, dtype=np.int64),
            "ti": np.array(ti_l, dtype=np.int64),
            "bar_idx": np.array(idx_l, dtype=np.int64),
            "o": np.array(o_l, dtype=np.float64),
            "h": np.array(h_l, dtype=np.float64),
            "l": np.array(l_l, dtype=np.float64),
            "c": np.array(c_l, dtype=np.float64),
            "v": np.array(v_l, dtype=np.float64),
            "vw": np.array(vw_l, dtype=np.float64),
        }
        by_tf[tf] = rec
        if tf == "30m":
            traj_30m = rec
    return by_tf, traj_30m


@pytest.mark.parametrize("market", ["US", "CN"])
def test_intraday_10tf_v2_and_traj_v2_zero_dead_cols_dividend_invariant_and_subset_csr(
    tmp_path: Path, market: str
) -> None:
    """All 10x16=160 cols live (0 dead/const), raw Amihud dividend-invariant, CSR subset works."""
    n_t = 300  # > 1 year so 1y closed bar is observed too!
    n_sub = 4
    div_day = 200
    epochs, sub_tickers, p_nodiv, rdv, _ = _make_synthetic_equity_panel(
        n_t, n_sub, div_day=None, seed=61
    )
    _, _, p_div, rdv_div, _ = _make_synthetic_equity_panel(
        n_t, n_sub, div_day=div_day, div_factor=0.70, seed=61
    )
    intraday_bars, bars_30m = _make_synthetic_intraday_bars(n_t, n_sub, market, seed=62)

    f_nodiv, m_nodiv = compute_intraday_10tf_v2_from_daily_and_intraday(
        market=market,
        session_epochs=epochs,
        daily_panel=p_nodiv,
        raw_dollar_vol=rdv,
        intraday_bar_series=intraday_bars,
    )
    f_div, _ = compute_intraday_10tf_v2_from_daily_and_intraday(
        market=market,
        session_epochs=epochs,
        daily_panel=p_div,
        raw_dollar_vol=rdv_div,
        intraday_bar_series=intraday_bars,
    )

    assert f_nodiv.shape == (n_t, n_sub, 10, 16)
    assert m_nodiv.shape == (n_t, n_sub, 10)
    assert bool(np.isfinite(f_nodiv).all())

    # 1. Fixed non-zero lo_mackinlay_vr_hurst on 1d, 4h, and CN 1h!
    for tf_name in ("1h", "4h", "1d"):
        tf_i = TIMEFRAMES_10.index(tf_name)
        vr = f_nodiv[:, :, tf_i, IDX_VR_HURST][m_nodiv[:, :, tf_i] > 0]
        assert float(np.std(vr)) > 1e-4, f"{market} {tf_name} vr_q4 is dead/constant!"
        ce = f_nodiv[:, :, tf_i, IDX_COMP_ENTROPY][m_nodiv[:, :, tf_i] > 0]
        assert float(np.std(ce)) > 1e-4, f"{market} {tf_name} bar_completeness_entropy is constant!"

    # 2. Raw unadjusted Amihud (col 5) on 1d, 1w, 1mo has 0.0 diff under 30% future dividend.
    for tf_name in ("1d", "1w", "1mo"):
        tf_i = TIMEFRAMES_10.index(tf_name)
        diff = float(
            np.abs(
                f_nodiv[:div_day, :, tf_i, IDX_AMIHUD] - f_div[:div_day, :, tf_i, IDX_AMIHUD]
            ).max()
        )
        assert diff == 0.0, f"{market} {tf_name} amihud leaked future dividend: diff={diff}"

    # 3. Write CSR with tickers_subset in an 8-ticker panel with allow_dead_columns=False.
    full_tickers = [
        "EXTRA0",
        sub_tickers[0],
        "EXTRA1",
        sub_tickers[1],
        sub_tickers[2],
        "EXTRA2",
        sub_tickers[3],
        "EXTRA3",
    ]
    _write_grid(tmp_path, market, epochs, full_tickers)
    b10 = tmp_path / "blocks" / market / "intraday_10tf_v2"
    man10 = write_intraday_10tf_v2_csr(
        b10,
        features=f_nodiv,
        mask=m_nodiv,
        session_epochs=epochs,
        tickers=sub_tickers,
        allow_dead_columns=False,
    )
    assert man10["dead_columns"] == [] and man10["constant_columns"] == []
    assert man10["n_assets"] == n_sub
    assert (b10 / "tickers_subset.json").is_file()
    (b10 / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    # Trajectory CSR
    ip_t, ai_t, f_t, m_t, sub_t, _ = compute_intraday_traj_v2_csr(
        market=market, session_epochs=epochs, tickers=sub_tickers, bars_30m=bars_30m
    )
    btr = tmp_path / "blocks" / market / "intraday_traj_v2"
    mantr = write_intraday_traj_v2_csr(
        btr,
        indptr=ip_t,
        asset_ids=ai_t,
        features=f_t,
        mask=m_t,
        session_epochs=epochs,
        tickers_subset=sub_t,
        market=market,
        allow_dead_columns=False,
    )
    assert mantr["dead_columns"] == [] and mantr["constant_columns"] == []
    (btr / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    # Roundtrip via FeatureBlock + BlockAugmenter(mode="keys") + MultiScale10TFFusionAdapter!
    aug_k = BlockAugmenter(
        market, tmp_path, ["intraday_10tf_v2", "intraday_traj_v2"], mode="keys", scale="none"
    )
    aids = np.arange(len(full_tickers), dtype=np.int64)
    sess = {
        "day_int": torch.tensor(int(epochs[-1]), dtype=torch.int64),
        "asset_ids": torch.from_numpy(aids),
        "physics_v4": torch.zeros((len(full_tickers), 4), dtype=torch.float32),
    }
    out_s = aug_k(sess)
    tf_feat = out_s["multires_10tf_features"]
    tf_mask = out_s["multires_10tf_observed_mask"]
    tr_feat = out_s["traj_features"]
    tr_mask = out_s["traj_mask"]
    assert tf_feat.shape == (len(full_tickers), 10, 16)
    assert tr_feat.shape == (len(full_tickers), TRAJ_SLICES[market], 6)
    # Non-subset tickers (EXTRA0 at index 0) get exact 0.0 and mask 0!
    assert float(tf_feat[0].abs().max()) == 0.0 and float(tf_mask[0].abs().max()) == 0.0
    # Subset ticker EQ000 at panel index 1 matches exact dense reference!
    assert np.array_equal(tf_feat[1].numpy(), f_nodiv[-1, 0])

    adapter = MultiScale10TFFusionAdapter(MultiScale10TFConfig(hidden_dim=32, n_heads=4))
    lat, info = adapter(tf_feat, tf_mask, traj_features=tr_feat, traj_mask=tr_mask)
    assert lat.shape == (len(full_tickers), 32) and torch.isfinite(lat).all()
    assert float(info["observed_scale_frac"].item()) > 0.0


def test_stream_upgrade_from_v13_dense_intraday_blocks(tmp_path: Path) -> None:
    """--reuse-v13-intraday-dir stream-copies 1m..30m + traj and repairs dead 4h/1d VR & Amihud."""
    n_t, n_a = 280, 3
    epochs, tickers, panel, rdv, _ = _make_synthetic_equity_panel(n_t, n_a, seed=71)
    intraday_bars, bars_30m = _make_synthetic_intraday_bars(n_t, n_a, "CN", seed=72)
    f_ref, m_ref = compute_intraday_10tf_v2_from_daily_and_intraday(
        market="CN",
        session_epochs=epochs,
        daily_panel=panel,
        raw_dollar_vol=rdv,
        intraday_bar_series=intraday_bars,
    )
    # Simulate v13 dense block with CN 1h/4h/1d defects (zero VR, constant comp=0.5655/1.0).
    f_v13 = f_ref.copy()
    f_v13[:, :, TIMEFRAMES_10.index("1h"), IDX_VR_HURST] = 0.0
    f_v13[:, :, TIMEFRAMES_10.index("4h"), IDX_VR_HURST] = 0.0
    f_v13[:, :, TIMEFRAMES_10.index("4h"), IDX_COMP_ENTROPY] = np.float32(0.5655)
    f_v13[:, :, IDX_1D, IDX_VR_HURST] = 0.0
    f_v13[:, :, IDX_1D, IDX_COMP_ENTROPY] = np.float32(1.0)

    v13_10 = tmp_path / "v13" / "intraday_10tf"
    v13_10.mkdir(parents=True)
    np.save(v13_10 / "features.npy", f_v13)
    np.save(v13_10 / "mask.npy", m_ref)
    np.savez(v13_10 / "axes.npz", session_epochs=epochs, tickers=np.array(tickers))

    # Stream-upgrade v13 -> v14 CSR (allow_dead_columns=False MUST pass after repair!)
    out_10 = tmp_path / "v14" / "intraday_10tf_v2"
    man = stream_upgrade_v13_intraday_10tf_to_csr(
        market="CN",
        v13_10tf_dir=v13_10,
        target_session_epochs=epochs,
        target_tickers=tickers,
        daily_panel=panel,
        raw_dollar_vol=rdv,
        out_dir=out_10,
        allow_dead_columns=False,
    )
    assert man["dead_columns"] == [] and man["constant_columns"] == []

    # Also test v13 dense traj -> v14 CSR stream copy
    ip_t, ai_t, f_t, m_t, _, _ = compute_intraday_traj_v2_csr(
        market="CN", session_epochs=epochs, tickers=tickers, bars_30m=bars_30m
    )
    dense_tf = np.zeros((n_t, n_a, TRAJ_SLICES["CN"], len(TRAJ_FEATURES_6)), dtype=np.float32)
    dense_tm = np.zeros((n_t, n_a, TRAJ_SLICES["CN"]), dtype=np.uint8)
    for t in range(n_t):
        for r in range(int(ip_t[t]), int(ip_t[t + 1])):
            a = int(ai_t[r])
            dense_tf[t, a] = f_t[r]
            dense_tm[t, a] = m_t[r]
    v13_tr = tmp_path / "v13" / "intraday_traj"
    v13_tr.mkdir(parents=True)
    np.save(v13_tr / "features.npy", dense_tf)
    np.save(v13_tr / "mask.npy", dense_tm)
    np.savez(v13_tr / "axes.npz", session_epochs=epochs, tickers=np.array(tickers))

    out_tr = tmp_path / "v14" / "intraday_traj_v2"
    man_tr = stream_upgrade_v13_traj_to_csr(
        market="CN",
        v13_traj_dir=v13_tr,
        target_session_epochs=epochs,
        target_tickers=tickers,
        out_dir=out_tr,
        allow_dead_columns=False,
    )
    assert man_tr["dead_columns"] == [] and man_tr["constant_columns"] == []


# ===========================================================================
# 3. quantmind_v2_v14 tests
# ===========================================================================


@pytest.mark.parametrize(
    "bad_path",
    [
        "/data/CN/cn_wire_news/jevm_cls_jinshi_all.parquet",
        "/data/CN/cn_finrpt/finrpt_cn.parquet",
        "/data/dataset_v11_holdout_2024_moderno/news.parquet",
        "/data/US/institutional_wires/financial_news_2024.parquet",
        "/data/US/fnspid_news/2024.parquet",
    ],
)
def test_quantmind_v2_fail_closed_post2024_blocklist(bad_path: str) -> None:
    """TRAP #1 blocklist rejects jevm_cls_jinshi_all, finrpt_cn, holdout_2024, and >=2024 files."""
    with pytest.raises(SealViolationError):
        assert_path_allowed(bad_path)


def test_quantmind_v2_finmultitime_us_headline_only_and_cn_nan_fallback(tmp_path: Path) -> None:
    """FinMultiTime US ignores body; CN falls back from 'nan'/NaN title to summary[:200]."""
    # 1. FinMultiTime US JSONL: positive headline vs poisoned body (A..AFG misalignment trap).
    us_jsonl = tmp_path / "A.jsonl"
    us_rows = [
        {
            "Date": "2023-06-15",
            "title": "Agilent beats earnings and raises strong growth guidance",
            "Article": "bankruptcy fraud crash lawsuit delist recall warning loss miss plunge",
        },
        {
            "Date": "2024-02-01",  # post-2024 MUST be dropped!
            "title": "Future 2024 headline must never enter",
            "Article": "Future body",
        },
    ]
    us_jsonl.write_text("\n".join(json.dumps(r) for r in us_rows) + "\n", encoding="utf-8")
    us_evs, us_st = load_us_finmultitime_headline_only(us_jsonl, tickers=["A"])
    assert len(us_evs) == 1
    assert us_st["dropped_post2024"] == 1
    assert us_evs[0].headline == "Agilent beats earnings and raises strong growth guidance"
    assert "bankruptcy" not in us_evs[0].headline.lower()
    assert score_bilingual_financial_sentiment(us_evs[0].headline) > 0.5

    # Also verify parquet path ignores any body column completely
    us_pq = tmp_path / "us_news_index.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": ["A", "A"],
                "symbol_ok": [True, True],
                "date": ["2023-06-15", "2024-01-02"],
                "title": ["Strong profit surge upgrade", "Post 2024 leak"],
                "url_hash": [1, 2],
            }
        ),
        us_pq,
    )
    pq_evs, pq_st = load_us_finmultitime_headline_only(us_pq, tickers=["A"])
    assert len(pq_evs) == 1 and pq_st["dropped_post2024"] == 1

    # 2. FinMultiTime CN ZIP with NaN / "nan" / "" titles -> clean summary[:200] fallback!
    long_summary = "平安银行发布超预期业绩预增公告，净利润大幅增长，" + ("业务扩张" * 80)
    assert len(long_summary) > 250
    assert resolve_cn_finmultitime_headline(float("nan"), long_summary) == long_summary[:200]
    assert resolve_cn_finmultitime_headline("nan", long_summary) == long_summary[:200]
    assert resolve_cn_finmultitime_headline("", long_summary) == long_summary[:200]

    cn_zip = tmp_path / "hs300news_summary.zip"
    cn_lines = [
        '{"datetime": "2023-05-10 10:15:00", "title": NaN, "summary": "' + long_summary + '"}',
        '{"datetime": "2023-05-10 10:15:00", "title": NaN, "summary": "'
        + long_summary
        + '"}',  # dup
        (
            '{"datetime": "2023-05-10 15:05:00", "title": "nan", '
            '"summary": "公司收到监管立案风险警示"}'
        ),
        '{"datetime": "2024-01-01 00:05:00", "title": "2024 leak", "summary": "post 2024"}',
    ]
    with zipfile.ZipFile(cn_zip, "w") as zf:
        zf.writestr("hs300news_summary/000001.SZ_test.jsonl", "\n".join(cn_lines) + "\n")

    cn_evs, cn_st = load_cn_finmultitime_events(cn_zip, tickers=["000001.SZ"])
    assert len(cn_evs) == 2
    assert cn_st["fallback_summary_used"] == 2
    assert cn_st["dropped_post2024"] == 1
    assert cn_st["dropped_duplicates"] == 1
    assert len(cn_evs[0].headline) == 200
    assert score_bilingual_financial_sentiment(cn_evs[0].headline) > 0.0
    assert score_bilingual_financial_sentiment(cn_evs[1].headline) < 0.0


def test_quantmind_v2_after_hours_shift_and_zero_future_leakage() -> None:
    """Exact < 16:00 ET / < 15:00 CST -> d, >= close -> d+1, and EXACT 0.0 future leakage."""
    sessions = _weekday_epochs("2023-05-08", 10)  # Mon 2023-05-08 .. Fri 2023-05-19
    us_tz = ZoneInfo("America/New_York")
    cn_tz = ZoneInfo("Asia/Shanghai")

    def _to_us(d_obj: dt.datetime) -> int:
        return int(
            (d_obj.astimezone(dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC))
            // dt.timedelta(microseconds=1)
        )

    # US: Tue 2023-05-09 (index 1) 15:59 ET -> index 1; 16:00 ET -> index 2 (Wed 2023-05-10)
    t_us_pre = _to_us(dt.datetime(2023, 5, 9, 15, 59, 0, tzinfo=us_tz))
    t_us_post = _to_us(dt.datetime(2023, 5, 9, 16, 0, 0, tzinfo=us_tz))
    assert (
        assign_causal_session_index(
            t_us_pre, has_exact_time=True, market="US", session_epochs=sessions
        )
        == 1
    )
    assert (
        assign_causal_session_index(
            t_us_post, has_exact_time=True, market="US", session_epochs=sessions
        )
        == 2
    )

    # CN: Tue 2023-05-09 (index 1) 14:59 CST -> index 1; 15:00 CST -> index 2 (Wed 2023-05-10)
    t_cn_pre = _to_us(dt.datetime(2023, 5, 9, 14, 59, 0, tzinfo=cn_tz))
    t_cn_post = _to_us(dt.datetime(2023, 5, 9, 15, 0, 0, tzinfo=cn_tz))
    assert (
        assign_causal_session_index(
            t_cn_pre, has_exact_time=True, market="CN", session_epochs=sessions
        )
        == 1
    )
    assert (
        assign_causal_session_index(
            t_cn_post, has_exact_time=True, market="CN", session_epochs=sessions
        )
        == 2
    )

    # Causality mutation: adding after-hours event at 16:00 ET on day 1 causes 0.0 diff <= day 1.
    ev_base = [
        NewsEventV2(
            "us_news",
            "k1",
            t_us_pre,
            "AAPL beats earnings strong profit surge",
            ticker="AAPL",
            has_exact_time=True,
        )
    ]
    ev_mut = ev_base + [
        NewsEventV2(
            "us_news",
            "k2",
            t_us_post,
            "AAPL fraud bankruptcy crash lawsuit probe",
            ticker="AAPL",
            has_exact_time=True,
        )
    ]
    csr_b = compute_quantmind_v2_csr(
        ev_base, session_epochs=sessions, tickers=["AAPL", "MSFT"], market="US"
    )
    csr_m = compute_quantmind_v2_csr(
        ev_mut, session_epochs=sessions, tickers=["AAPL", "MSFT"], market="US"
    )

    # Rows for sessions 0 and 1 must be BIT-IDENTICAL!
    assert int(csr_b.indptr[2]) == int(csr_m.indptr[2])
    lo, hi = int(csr_b.indptr[0]), int(csr_b.indptr[2])
    assert np.array_equal(csr_b.asset_ids[lo:hi], csr_m.asset_ids[lo:hi])
    assert float(np.abs(csr_b.features[lo:hi] - csr_m.features[lo:hi]).max()) == 0.0
    # Session 2 MUST differ (reflecting the 16:00 ET event)
    assert (
        float(
            np.abs(
                csr_b.features[int(csr_b.indptr[2])] - csr_m.features[int(csr_m.indptr[2])]
            ).max()
        )
        > 0.1
    )


def test_quantmind_v2_24ch_csr_roundtrip_featureblock_and_augmenter(tmp_path: Path) -> None:
    """24-ch QuantMind v2 passes zero-dead-col gate and FeatureBlock + BlockAugmenter roundtrip."""
    sessions = _weekday_epochs("2023-03-01", 40)
    tickers = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
    us_tz = ZoneInfo("America/New_York")

    def _ts(day_idx: int, hr: int) -> int:
        d = dt.date(1970, 1, 1) + dt.timedelta(days=int(sessions[day_idx]))
        return int(
            (
                dt.datetime(d.year, d.month, d.day, hr, 15, tzinfo=us_tz).astimezone(dt.UTC)
                - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            )
            // dt.timedelta(microseconds=1)
        )

    # Rich pre-2024 events exercising all 6 taxonomy categories, filings, macro, novelty.
    events = [
        NewsEventV2(
            "us_sec_8k",
            "e1",
            _ts(1, 10),
            "AAPL beats quarterly earnings revenue surge upgrade",
            "AAPL",
            is_filing=True,
        ),
        NewsEventV2(
            "us_news", "e2", _ts(1, 11), "AAPL faces minor lawsuit risk warning probe", "AAPL"
        ),
        NewsEventV2(
            "us_news",
            "e3",
            _ts(3, 9),
            "Fed rate cut stimulus boosts MSFT treasury yield macro",
            "MSFT",
        ),
        NewsEventV2(
            "us_news",
            "e4",
            _ts(4, 14),
            "SEC antitrust regulator fine penalty crackdown on NVDA",
            "NVDA",
        ),
        NewsEventV2(
            "us_sec_8k",
            "e5",
            _ts(5, 10),
            "JPM merger acquisition buyout deal approved growth",
            "JPM",
            is_filing=True,
        ),
        NewsEventV2(
            "us_news",
            "e6",
            _ts(6, 11),
            "Semiconductor supply chain peer sector-wide rival surge",
            "NVDA",
        ),
        NewsEventV2(
            "us_news",
            "e7",
            _ts(7, 13),
            "War geopolitical conflict outage disruption warning XOM",
            "XOM",
        ),
        NewsEventV2(
            "us_news", "e8", _ts(8, 10), "MSFT misses earnings guidance slashed loss plunge", "MSFT"
        ),
        NewsEventV2(
            "us_news", "e9", _ts(9, 10), "Fed rate hike tightening inflation macro shock JPM", "JPM"
        ),
        NewsEventV2(
            "us_news",
            "e10",
            _ts(10, 10),
            "Regulator tariff approval eases export control NVDA",
            "NVDA",
        ),
        NewsEventV2(
            "us_news",
            "e11",
            _ts(12, 10),
            "Restructuring default bankruptcy distress crash XOM",
            "XOM",
        ),
        NewsEventV2(
            "us_news",
            "e12",
            _ts(13, 10),
            "Industry-wide banking crisis systemic contagion drop JPM",
            "JPM",
        ),
        NewsEventV2(
            "us_news",
            "e13",
            _ts(14, 10),
            "AAPL beats quarterly earnings revenue surge upgrade",
            "AAPL",
        ),  # low novelty repeat!
        NewsEventV2(
            "us_fomc",
            "m1",
            _ts(3, 14),
            "FOMC federal reserve policy rate statement",
            None,
            is_macro=True,
        ),
        NewsEventV2(
            "us_fomc",
            "m2",
            _ts(12, 14),
            "FOMC federal reserve inflation minutes",
            None,
            is_macro=True,
        ),
    ]

    csr = compute_quantmind_v2_csr(
        events, session_epochs=sessions, tickers=tickers, market="US", decay_carry_sessions=10
    )
    assert QUANTMIND_V2_NUM_FEATURES == 24 and len(QUANTMIND_V2_FEATURE_NAMES) == 24
    assert csr.features.dtype == np.float32 and csr.features.shape[1] == 24
    assert csr.mask.shape == (csr.features.shape[0], 1)
    # Compact CSR: much smaller than dense T * N = 200
    assert 0 < csr.features.shape[0] < len(sessions) * len(tickers)

    _write_grid(tmp_path, "US", sessions, tickers)
    bdir = tmp_path / "blocks" / "US" / "quantmind_v2"
    man = write_quantmind_v2_csr(
        bdir, csr=csr, session_epochs=sessions, tickers=tickers, allow_dead_columns=False
    )
    assert man["dead_columns"] == [] and man["constant_columns"] == []
    assert man["feat_shape"] == [24] and man["mask_shape"] == [1]
    (bdir / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    # Verify FeatureBlock + fit_block_scaler + BlockAugmenter in BOTH physics & keys modes!
    blk = FeatureBlock(bdir, grid_epochs=sessions, n_assets=len(tickers), grid_tickers=tickers)
    assert blk.is_csr and blk.feat_width == 24 and blk.mask_width == 1
    sc = fit_block_scaler(blk, sessions, fit_before_day=int(sessions[25]), min_observed=5)
    (bdir / "scaler_train.json").write_text(json.dumps(sc), encoding="utf-8")

    # Physics mode: appends 24 scaled features + 1 mask = 25 dims
    aug_phys = build_block_transforms("US", tmp_path, blocks=["quantmind_v2"], mode="physics")[0]
    sess_p = {
        "day_int": torch.tensor(int(sessions[1]), dtype=torch.int64),
        "asset_ids": torch.arange(len(tickers), dtype=torch.int64),
        "physics_v4": torch.zeros((len(tickers), 4), dtype=torch.float32),
    }
    out_p = aug_phys(sess_p)
    assert out_p["physics_v4"].shape == (len(tickers), 4 + 25)
    assert torch.isfinite(out_p["physics_v4"]).all()
    # Unobserved asset MSFT (id=1) on session 1 has exact 0.0 features and mask 0!
    assert float(out_p["physics_v4"][1, 4:].abs().max()) == 0.0
    # Observed asset AAPL (id=0) on session 1 has mask == 1.0!
    assert float(out_p["physics_v4"][0, -1].item()) == 1.0

    # Keys mode: emits quantmind_features [N, 24] & quantmind_mask [N, 1]
    aug_keys = BlockAugmenter("US", tmp_path, ["quantmind_v2"], mode="keys", scale="none")
    sess_k = {
        "day_int": torch.tensor(int(sessions[1]), dtype=torch.int64),
        "asset_ids": torch.arange(len(tickers), dtype=torch.int64),
        "physics_v4": torch.zeros((len(tickers), 4), dtype=torch.float32),
    }
    out_k = aug_keys(sess_k)
    assert out_k["quantmind_features"].shape == (len(tickers), 24)
    assert out_k["quantmind_mask"].shape == (len(tickers), 1)
    assert float(out_k["quantmind_mask"][0, 0].item()) == 1.0
    assert float(out_k["quantmind_mask"][1, 0].item()) == 0.0


def test_quant34_and_10tf_v2_strict_future_mutation_causality() -> None:
    """Mutating daily + intraday bars AFTER t_cut gives EXACT 0.0 diff for sessions <= t_cut."""
    n_t, n_a = 180, 4
    t_cut = 120
    epochs, _, p_base, rdv_base, macro_base = _make_synthetic_equity_panel(n_t, n_a, seed=91)
    bars_base, _ = _make_synthetic_intraday_bars(n_t, n_a, "US", seed=92)

    p_mut = {k: v.copy() for k, v in p_base.items()}
    for k in ("open", "high", "low", "close"):
        p_mut[k][t_cut + 1 :] *= 6.5
    p_mut["volume"][t_cut + 1 :] *= 25.0
    rdv_mut = rdv_base.copy()
    rdv_mut[t_cut + 1 :] *= 150.0
    macro_mut = {k: v.copy() for k, v in macro_base.items()}
    for k in macro_mut:
        macro_mut[k][t_cut + 1 :] += 50.0

    # quant34_v2 exact 0.0 diff <= t_cut
    q_b, qm_b = compute_quant34_v2(p_base, market="US", raw_dollar_vol=rdv_base, macro=macro_base)
    q_m, qm_m = compute_quant34_v2(p_mut, market="US", raw_dollar_vol=rdv_mut, macro=macro_mut)
    assert float(np.abs(q_b[: t_cut + 1] - q_m[: t_cut + 1]).max()) == 0.0
    assert np.array_equal(qm_b[: t_cut + 1], qm_m[: t_cut + 1])
    assert float(np.abs(q_b[t_cut + 1 :] - q_m[t_cut + 1 :]).max()) > 0.0

    # intraday_10tf_v2 exact 0.0 diff <= t_cut (1d coherence, 4h VR, 1w/1mo/1y included).
    bars_mut: dict[str, dict[str, np.ndarray]] = {}
    for tf, d in bars_base.items():
        dm = {k: v.copy() for k, v in d.items()}
        fut = dm["si"] > t_cut
        for k in ("o", "h", "l", "c", "vw"):
            dm[k][fut] *= 6.5
        dm["v"][fut] *= 25.0
        bars_mut[tf] = dm

    f_b, m_b = compute_intraday_10tf_v2_from_daily_and_intraday(
        market="US",
        session_epochs=epochs,
        daily_panel=p_base,
        raw_dollar_vol=rdv_base,
        intraday_bar_series=bars_base,
    )
    f_m, m_m = compute_intraday_10tf_v2_from_daily_and_intraday(
        market="US",
        session_epochs=epochs,
        daily_panel=p_mut,
        raw_dollar_vol=rdv_mut,
        intraday_bar_series=bars_mut,
    )
    assert float(np.abs(f_b[: t_cut + 1] - f_m[: t_cut + 1]).max()) == 0.0
    assert np.array_equal(m_b[: t_cut + 1], m_m[: t_cut + 1])
    assert float(np.abs(f_b[t_cut + 1 :] - f_m[t_cut + 1 :]).max()) > 0.0


def test_all_three_tracks_refuse_post2024_sessions(tmp_path: Path) -> None:
    """Strict < 2024-01-01 seal raises SealViolationError on crypto_v2, 10tf_v2, quantmind_v2."""
    post_2024_day = (dt.date(2024, 1, 2) - dt.date(1970, 1, 1)).days
    bad_epochs = np.array([post_2024_day - 5, post_2024_day - 4, post_2024_day], dtype=np.int64)

    first_day = (dt.date(2023, 12, 1) - dt.date(1970, 1, 1)).days
    data = _make_synthetic_crypto_inputs(first_day, 25, include_optional_derivs=False, seed=99)
    panel = build_aligned_panel_from_arrays(
        market="US", first_day=first_day, last_day=first_day + 24, **data
    )
    with pytest.raises(SealViolationError):
        compute_crypto_context_v2(bad_epochs, panel, allow_dead_columns=True)

    _, _, p_eq, rdv, _ = _make_synthetic_equity_panel(3, 2, seed=99)
    with pytest.raises(SealViolationError):
        compute_intraday_10tf_v2_from_daily_and_intraday(
            market="US", session_epochs=bad_epochs, daily_panel=p_eq, raw_dollar_vol=rdv
        )

    with pytest.raises(SealViolationError):
        compute_quantmind_v2_csr([], session_epochs=bad_epochs, tickers=["AAPL"], market="US")


def test_p0_2_quantmind_date_only_us_utc_and_cninfo_cst_midnight(tmp_path: Path) -> None:
    """P0-2 regression: US UTC-midnight & CNINFO CST-midnight date-only rows map strictly > date."""
    from mars_titan.data.quantmind_v2_v14 import _load_parquet_generic_events

    # Mon 2023-05-08 (0), Tue 2023-05-09 (1), Wed 2023-05-10 (2), Thu 2023-05-11 (3), ...
    sessions = _weekday_epochs("2023-05-08", 6)

    # 1. US date-only strings ('2023-05-10' AND '2023-05-10 00:00:00+00:00') MUST map to 2023-05-11!
    us_pq = tmp_path / "us_date_only.parquet"
    pq.write_table(
        pa.table(
            {
                "date": ["2023-05-10", "2023-05-10 00:00:00+00:00", "2023-05-10 10:30:00-04:00"],
                "title": ["Date only A", "UTC midnight B", "Intraday exact C"],
                "ticker": ["AAPL", "AAPL", "AAPL"],
            }
        ),
        us_pq,
    )
    us_evs, _ = _load_parquet_generic_events(
        us_pq,
        source="us_test",
        market="US",
        tickers=["AAPL"],
        ts_col="date",
        headline_col="title",
        ticker_col="ticker",
    )
    assert len(us_evs) == 3
    assert us_evs[0].has_exact_time is False
    assert us_evs[1].has_exact_time is False
    assert us_evs[2].has_exact_time is True
    assert (
        assign_causal_session_index(
            us_evs[0].timestamp_us, has_exact_time=False, market="US", session_epochs=sessions
        )
        == 3  # Thu 2023-05-11 (strictly > Wed 2023-05-10!)
    )
    assert (
        assign_causal_session_index(
            us_evs[1].timestamp_us, has_exact_time=False, market="US", session_epochs=sessions
        )
        == 3  # Thu 2023-05-11 (NO UTC->ET -1d leak!)
    )
    assert (
        assign_causal_session_index(
            us_evs[2].timestamp_us, has_exact_time=True, market="US", session_epochs=sessions
        )
        == 2  # Wed 2023-05-10 (exact intraday 10:30 EDT < 16:00 EDT)
    )

    # 2. CNINFO epoch-ms: 2023-05-10 00:00:00 CST (May 9 16:00Z) is date-only -> May 11!
    cn_tz = ZoneInfo("Asia/Shanghai")

    def _ms(d_obj: dt.datetime) -> int:
        return int(
            (d_obj.astimezone(dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC))
            // dt.timedelta(milliseconds=1)
        )

    cn_pq = tmp_path / "cninfo_test.parquet"
    pq.write_table(
        pa.table(
            {
                "announcement_time_ms": [
                    _ms(dt.datetime(2023, 5, 10, 0, 0, 0, tzinfo=cn_tz)),  # date-only CST midnight
                    _ms(dt.datetime(2023, 5, 10, 10, 30, 0, tzinfo=cn_tz)),  # intraday < 15:00 CST
                    _ms(dt.datetime(2023, 5, 10, 15, 1, 0, tzinfo=cn_tz)),  # after close >= 15:00
                ],
                "title": ["CN date-only filing", "CN intraday filing", "CN after-hours filing"],
                "ticker": ["000001.SZ", "000001.SZ", "000001.SZ"],
            }
        ),
        cn_pq,
    )
    cn_evs, _ = _load_parquet_generic_events(
        cn_pq,
        source="cn_cninfo_disclosures",
        market="CN",
        tickers=["000001.SZ"],
        ts_col="announcement_time_ms",
        headline_col="title",
        ticker_col="ticker",
        default_tz=cn_tz,
        is_filing=True,
    )
    assert len(cn_evs) == 3
    assert cn_evs[0].has_exact_time is False
    assert cn_evs[1].has_exact_time is True
    assert cn_evs[2].has_exact_time is True
    assert (
        assign_causal_session_index(
            cn_evs[0].timestamp_us, has_exact_time=False, market="CN", session_epochs=sessions
        )
        == 3  # Thu 2023-05-11 (strictly > Wed 2023-05-10!)
    )
    assert (
        assign_causal_session_index(
            cn_evs[1].timestamp_us, has_exact_time=True, market="CN", session_epochs=sessions
        )
        == 2  # Wed 2023-05-10
    )
    assert (
        assign_causal_session_index(
            cn_evs[2].timestamp_us, has_exact_time=True, market="CN", session_epochs=sessions
        )
        == 3  # Thu 2023-05-11
    )


def test_p1_8d_10tf_precomputed_repair_has_zero_global_future_branch() -> None:
    """P1-8d: precomputed 4h/CN-1h repair has EXACT 0.0 diff when future sessions flip."""
    n_t, n_a = 80, 3
    t_cut = 40
    epochs, _, panel, rdv, _ = _make_synthetic_equity_panel(n_t, n_a, seed=188)

    # Precomputed 4h tensor with zeros in VR/signed_jump and constant 1.0 in completeness
    f_pre_a = np.zeros((n_t, n_a, 16), dtype=np.float32)
    f_pre_a[:, :, 0] = np.diff(
        np.log(np.maximum(panel["close"], 1e-6)), axis=0, prepend=np.log(panel["close"][:1])
    ).astype(np.float32)
    f_pre_a[:, :, 2] = 0.02  # Parkinson vol > 0
    f_pre_a[:, :, IDX_COMP_ENTROPY] = 1.0
    m_pre = np.ones((n_t, n_a), dtype=np.uint8)

    # Mutate ONLY future sessions (> t_cut) so VR/comp/signed_jump become non-zero in the future
    f_pre_b = f_pre_a.copy()
    f_pre_b[t_cut + 1 :, :, IDX_VR_HURST] = 0.35
    f_pre_b[t_cut + 1 :, :, IDX_COMP_ENTROPY] = 0.40
    f_pre_b[t_cut + 1 :, :, 7] = 0.25  # IDX_SIGNED_JUMP

    out_a, m_a = compute_intraday_10tf_v2_from_daily_and_intraday(
        market="CN",
        session_epochs=epochs,
        daily_panel=panel,
        raw_dollar_vol=rdv,
        intraday_tf_features={"4h": (f_pre_a, m_pre)},
    )
    out_b, m_b = compute_intraday_10tf_v2_from_daily_and_intraday(
        market="CN",
        session_epochs=epochs,
        daily_panel=panel,
        raw_dollar_vol=rdv,
        intraday_tf_features={"4h": (f_pre_b, m_pre)},
    )
    assert float(np.abs(out_a[: t_cut + 1] - out_b[: t_cut + 1]).max()) == 0.0
    assert np.array_equal(m_a[: t_cut + 1], m_b[: t_cut + 1])

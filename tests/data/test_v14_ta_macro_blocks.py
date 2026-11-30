"""Unit, causality, split-invariance, PIT release-lag, seal & round-trip tests for V14 Track 2.

Covers:
  * ``ta_stat_factor_v14`` (74-channel GPU/CPU-vectorized CSR block)
  * ``macro_global_v14`` (8 systemic risk channels + PIT external macro/factor registry)
  * End-to-end ``write_csr_feature_block`` / ``write_feature_block`` -> ``FeatureBlock`` ->
    ``fit_block_scaler`` -> ``BlockAugmenter`` integration and strict ``< 2024-01-01`` seal.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    epoch_day_to_iso,
    write_feature_block,
)
from mars_titan.data.csr_block_v14 import CSR_BLOCK_SCHEMA_VERSION, write_csr_feature_block
from mars_titan.data.dataset_v13 import (
    BLOCK_ORDER,
    SCALER_FILE,
    VERIFIED_MARKER,
    BlockAugmenter,
    FeatureBlock,
    available_blocks,
    build_block_transforms,
)
from mars_titan.data.macro_global_v14 import (
    SYSTEMIC_RISK_FEATURE_NAMES,
    ExternalSeriesRecord,
    align_pit_vintages_to_sessions,
    align_series_with_lag,
    compute_macro_global_v14,
    materialize_macro_global_v14,
)
from mars_titan.data.ta_stat_factor_v14 import (
    CARRY_VALUATION_KEYS,
    TA_STAT_FACTOR_DIM,
    TA_STAT_FACTOR_NAMES,
    compute_ta_stat_factor_v14,
    materialize_ta_stat_factor_csr_v14,
)
from scripts.fit_block_scalers_v13 import fit_block_scaler
from scripts.materialize_macro_global_v14 import materialize_macro_global_block
from scripts.materialize_ta_stat_factor_v14 import (
    load_pit_carry_v14,
    materialize_ta_stat_factor_block,
)


def _make_weekdays_pre2024(
    n_sessions: int, start: datetime.date = datetime.date(2022, 1, 3)
) -> np.ndarray:
    """Strictly increasing weekday epoch days strictly < 2024-01-01."""
    epoch_ref = datetime.date(1970, 1, 1)
    days: list[int] = []
    cur = start
    while len(days) < n_sessions:
        if cur.weekday() < 5:
            d_int = (cur - epoch_ref).days
            assert d_int < PRE_2024_EPOCH_DAY
            days.append(d_int)
        cur += datetime.timedelta(days=1)
    return np.asarray(days, dtype=np.int64)


def _make_synthetic_ohlcv(
    n_t: int = 340,
    n_a: int = 24,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate realistic multi-asset fat-tailed OHLCV + PIT fundamentals & factor returns."""
    rng = np.random.default_rng(seed)
    epochs = _make_weekdays_pre2024(n_t)

    # Common market factor + idiosyncratic Student-t(df=4) shocks + occasional crash sessions
    mkt_r = rng.normal(0.0003, 0.011, size=(n_t, 1))
    crash_days = [90, 145, 210, 275, 315]
    for cd in crash_days:
        if cd < n_t:
            mkt_r[cd, 0] = -0.055
    betas_true = rng.uniform(0.5, 1.5, size=(1, n_a))
    idio = rng.standard_t(df=4, size=(n_t, n_a)) * 0.012
    ret = np.clip(mkt_r * betas_true + idio, -0.25, 0.25)

    close = 50.0 * np.exp(np.cumsum(ret, axis=0))
    open_p = close * np.exp(rng.normal(0.0, 0.004, size=(n_t, n_a)))
    spread_hi = np.abs(rng.normal(0.009, 0.005, size=(n_t, n_a))) + 0.002
    spread_lo = np.abs(rng.normal(0.009, 0.005, size=(n_t, n_a))) + 0.002
    high_p = np.maximum(open_p, close) * (1.0 + spread_hi)
    low_p = np.minimum(open_p, close) * np.maximum(1.0 - spread_lo, 0.5)
    volume = np.exp(rng.normal(12.5, 0.6, size=(n_t, n_a)))
    dollar_vol = close * volume

    # Inject a realistic late-IPO asset and brief mid-series trading halts
    for arr in (open_p, high_p, low_p, close, volume, dollar_vol):
        arr[:40, -1] = np.nan
        arr[150:153, 2] = np.nan

    # Synthetic PIT carry & quality fundamentals (with intentional missing cells)
    carry: dict[str, np.ndarray] = {}
    for j, key in enumerate(CARRY_VALUATION_KEYS):
        base = rng.normal(0.03 + 0.01 * j, 0.015, size=(n_t, n_a))
        # Step-wise quarterly updates to mimic real PIT filings
        q_idx = np.arange(n_t) // 63
        q_vals = rng.normal(0.04 + 0.02 * j, 0.02, size=(int(q_idx.max()) + 1, n_a))
        arr_c = q_vals[q_idx] + 0.002 * base
        if key == "sales_to_price_sp":
            arr_c = np.abs(arr_c) + 0.2
        arr_c[:15, :] = np.nan
        arr_c[:, 0] = np.where(np.arange(n_t) % 5 == 0, np.nan, arr_c[:, 0])
        carry[key] = arr_c

    quality = {
        "roe": rng.normal(0.12, 0.06, size=(n_t, n_a)),
        "asset_growth": rng.normal(0.08, 0.05, size=(n_t, n_a)),
        "leverage": np.abs(rng.normal(0.5, 0.25, size=(n_t, n_a))),
    }
    sector_ids = np.arange(n_a, dtype=np.int64) % 4  # 4 sectors of 6 assets each
    tickers = [f"SYN{i:03d}" for i in range(n_a)]

    # Compute exact log returns matching close
    valid_c = np.isfinite(close) & (close > 0.0)
    log_rets = np.full((n_t, n_a), np.nan, dtype=np.float64)
    pair = valid_c[1:] & valid_c[:-1]
    safe_c = np.where(valid_c, close, 1.0)
    log_rets[1:] = np.where(pair, np.log(safe_c[1:] / safe_c[:-1]), np.nan)

    return {
        "epochs": epochs,
        "tickers": tickers,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close,
        "volume": volume,
        "dollar_vol": dollar_vol,
        "returns": log_rets,
        "carry": carry,
        "quality": quality,
        "sector_ids": sector_ids,
    }


def _populate_synthetic_external_v14(
    ext_dir: Path,
    epochs: np.ndarray,
    *,
    mutate_after_epoch: int | None = None,
    scale_factor: float = 5.0,
) -> None:
    """Write synthetic CSV & Parquet files across external_v14 subdirs (strictly < 2024)."""
    rng = np.random.default_rng(99)
    dates_iso = [epoch_day_to_iso(int(d)) for d in epochs]
    n_t = len(epochs)

    def _maybe_scale(vals: np.ndarray, ep_arr: np.ndarray) -> np.ndarray:
        out = vals.copy()
        if mutate_after_epoch is not None:
            post = ep_arr > int(mutate_after_epoch)
            out[post] = out[post] * float(scale_factor) + 1.2345
        return out

    # 1. macros_cboe: daily Parquet
    (ext_dir / "macros_cboe").mkdir(parents=True, exist_ok=True)
    vix9d = _maybe_scale(18.0 + np.cumsum(rng.normal(0.0, 0.4, size=n_t)), epochs)
    vix9d = np.maximum(vix9d, 5.0)
    pd.DataFrame({"date": dates_iso, "close": vix9d}).to_parquet(
        ext_dir / "macros_cboe" / "VIX9D.parquet", index=False
    )

    # 2. macros_fred: daily CSV + monthly US CPI CSV
    (ext_dir / "macros_fred").mkdir(parents=True, exist_ok=True)
    dgs5 = _maybe_scale(3.5 + np.cumsum(rng.normal(0.0, 0.03, size=n_t)), epochs)
    pd.DataFrame({"date": dates_iso, "value": dgs5}).to_csv(
        ext_dir / "macros_fred" / "DGS5.csv", index=False
    )
    # Monthly US CPI stamped on 1st of month (2021-10-01 .. 2023-06-01)
    m_dates = pd.date_range("2021-10-01", "2023-06-01", freq="MS")
    m_ep = np.asarray(
        [(d.date() - datetime.date(1970, 1, 1)).days for d in m_dates], dtype=np.int64
    )
    cpi_vals = _maybe_scale(
        280.0 + np.arange(len(m_dates)) * 0.9 + rng.normal(0, 0.1, len(m_dates)), m_ep
    )
    pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in m_dates], "value": cpi_vals}).to_csv(
        ext_dir / "macros_fred" / "CPIAUCSL.csv", index=False
    )

    # 3. macros_eastmoney: daily CN index Parquet
    (ext_dir / "macros_eastmoney").mkdir(parents=True, exist_ok=True)
    csi = _maybe_scale(4000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n_t))), epochs)
    pd.DataFrame({"date": dates_iso, "close": csi}).to_parquet(
        ext_dir / "macros_eastmoney" / "CN_CSI300.parquet", index=False
    )

    # 4. macros_alfred_pit: PIT vintage table with initial releases + later revisions!
    (ext_dir / "macros_alfred_pit").mkdir(parents=True, exist_ok=True)
    pit_rows: list[dict[str, Any]] = []
    epoch_ref = datetime.date(1970, 1, 1)
    for k, dt_m in enumerate(m_dates):
        obs_d = (dt_m + pd.offsets.MonthEnd(0)).date()
        v1_d = obs_d + datetime.timedelta(days=15)
        v2_d = obs_d + datetime.timedelta(days=45)
        val1 = 100.0 + 1.5 * k
        val2 = val1 + 0.75  # revision published 30 days later
        v1_ep = (v1_d - epoch_ref).days
        v2_ep = (v2_d - epoch_ref).days
        if mutate_after_epoch is not None:
            if v1_ep > mutate_after_epoch:
                val1 = val1 * scale_factor + 9.0
            if v2_ep > mutate_after_epoch:
                val2 = val2 * scale_factor + 9.0
        if v1_d < datetime.date(2024, 1, 1):
            pit_rows.append(
                {"obs_date": obs_d.isoformat(), "realtime_start": v1_d.isoformat(), "value": val1}
            )
        if v2_d < datetime.date(2024, 1, 1):
            pit_rows.append(
                {"obs_date": obs_d.isoformat(), "realtime_start": v2_d.isoformat(), "value": val2}
            )
    pd.DataFrame(pit_rows).to_parquet(
        ext_dir / "macros_alfred_pit" / "INDPRO_pit_vintages.parquet", index=False
    )

    # 5. macros_cn: monthly CN series without explicit pub_date (enforces +20d lag!)
    (ext_dir / "macros_cn").mkdir(parents=True, exist_ok=True)
    cn_vals = _maybe_scale(50.0 + np.sin(np.arange(len(m_dates)) * 0.5) * 2.0, m_ep)
    pd.DataFrame(
        {
            "date": [(d + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d") for d in m_dates],
            "value": cn_vals,
        }
    ).to_csv(ext_dir / "macros_cn" / "cn_nbs_pmi.csv", index=False)

    # 6. factors_jkp: daily themes parquet (usa_all_themes_daily_vw_cap.parquet)
    (ext_dir / "factors_jkp").mkdir(parents=True, exist_ok=True)
    jkp_rows: list[dict[str, Any]] = []
    for tname in ("size", "value", "profitability", "investment", "momentum"):
        r_f = _maybe_scale(rng.normal(0.0002, 0.006, size=n_t), epochs)
        for d_s, rv in zip(dates_iso, r_f.tolist(), strict=True):
            jkp_rows.append({"name": tname, "date": d_s, "ret": rv})
    pd.DataFrame(jkp_rows).to_parquet(
        ext_dir / "factors_jkp" / "usa_all_themes_daily_vw_cap.parquet", index=False
    )


def _assert_no_dead_or_constant(
    feats: np.ndarray, mask: np.ndarray, names: tuple[str, ...]
) -> None:
    assert feats.dtype == np.float32
    assert mask.dtype == np.uint8
    assert feats.shape == mask.shape
    assert bool(np.isfinite(feats).all()), "non-finite values detected"
    assert int(mask.max(initial=0)) <= 1
    assert not bool(np.any(feats[mask == 0] != 0.0)), "non-zero feature where mask == 0"
    n_c = len(names)
    f_flat = feats.reshape(-1, n_c)
    m_flat = mask.reshape(-1, n_c) > 0
    for j, cname in enumerate(names):
        obs = m_flat[:, j]
        assert int(obs.sum()) > 0, f"dead channel (0 observed cells): {cname}"
        vals = f_flat[obs, j]
        assert float(vals.max() - vals.min()) > 1e-12, f"constant channel: {cname}"


# ---------------------------------------------------------------------------
# 1. ta_stat_factor_v14 core integrity, chunk-invariance & fallback tests
# ---------------------------------------------------------------------------


def test_ta_stat_factor_74_channels_integrity_and_chunk_invariance() -> None:
    assert TA_STAT_FACTOR_DIM == 74
    assert len(set(TA_STAT_FACTOR_NAMES)) == 74
    syn = _make_synthetic_ohlcv(n_t=340, n_a=24, seed=42)

    f1, m1 = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        dollar_vol=syn["dollar_vol"],
        session_epochs=syn["epochs"],
        carry_fundamentals=syn["carry"],
        quality_fundamentals=syn["quality"],
        sector_ids=syn["sector_ids"],
        device="cpu",
        asset_chunk_size=7,
        allow_causal_proxy_fallback=False,
    )
    assert f1.shape == (340, 24, 74)
    _assert_no_dead_or_constant(f1, m1, TA_STAT_FACTOR_NAMES)

    # Verify explicit PIT carry masking: where carry input was NaN, mask must be 0 & feature 0.0
    idx_div = TA_STAT_FACTOR_NAMES.index("fac_div_yield_12m")
    assert int(m1[:15, :, idx_div].sum()) == 0
    assert float(np.abs(f1[:15, :, idx_div]).max()) == 0.0

    # Verify CVaR(95%) >= VaR(95%) on observed cells & non-zero VR(q=5, 63d)
    idx_v95 = TA_STAT_FACTOR_NAMES.index("stat_var95_63d")
    idx_cv95 = TA_STAT_FACTOR_NAMES.index("stat_cvar95_63d")
    both = (m1[:, :, idx_v95] > 0) & (m1[:, :, idx_cv95] > 0)
    assert bool(both.any())
    assert bool(np.all(f1[:, :, idx_cv95][both] >= f1[:, :, idx_v95][both] - 1e-4))
    idx_vr = TA_STAT_FACTOR_NAMES.index("stat_vr_q5_63d")
    vr_obs = f1[:, :, idx_vr][m1[:, :, idx_vr] > 0]
    assert float(np.abs(vr_obs).mean()) > 1e-3

    # Chunk-size invariance: chunk=7 must be bit-identical to chunk=64
    f2, m2 = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        dollar_vol=syn["dollar_vol"],
        session_epochs=syn["epochs"],
        carry_fundamentals=syn["carry"],
        quality_fundamentals=syn["quality"],
        sector_ids=syn["sector_ids"],
        device="cpu",
        asset_chunk_size=64,
        allow_causal_proxy_fallback=False,
    )
    assert np.array_equal(f1, f2)
    assert np.array_equal(m1, m2)

    # P0-4: when PIT fundamentals are absent, even allow_causal_proxy_fallback=True MUST emit
    # exact 0.0 with mask=0 on the 4 GAAP valuation channels (no silent price/volume proxies!),
    # while all remaining 70 non-GAAP channels remain 0-dead / 0-constant!
    f_fb, m_fb = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        dollar_vol=syn["dollar_vol"],
        session_epochs=syn["epochs"],
        device="cpu",
        asset_chunk_size=16,
        allow_causal_proxy_fallback=True,
    )
    gaap_missing = {
        "fac_earnings_yield_ep",
        "fac_book_to_market_bp",
        "fac_sales_to_price_sp",
        "fac_cashflow_yield_cfp",
    }
    for cname in gaap_missing:
        idx_g = TA_STAT_FACTOR_NAMES.index(cname)
        assert int(m_fb[:, :, idx_g].sum()) == 0
        assert float(np.abs(f_fb[:, :, idx_g]).max()) == 0.0
    keep_idx = [j for j, nm in enumerate(TA_STAT_FACTOR_NAMES) if nm not in gaap_missing]
    keep_names = tuple(TA_STAT_FACTOR_NAMES[j] for j in keep_idx)
    _assert_no_dead_or_constant(f_fb[:, :, keep_idx], m_fb[:, :, keep_idx], keep_names)


# ---------------------------------------------------------------------------
# 2. Strict exact-0.0 future-mutation causality proof on EVERY channel of BOTH blocks
# ---------------------------------------------------------------------------


def test_strict_zero_future_leakage_both_blocks(tmp_path: Path) -> None:
    syn = _make_synthetic_ohlcv(n_t=320, n_a=24, seed=7)
    t_cut = 250
    cut_epoch = int(syn["epochs"][t_cut])

    # Build mutated inputs: multiply ALL fields strictly after t_cut by 5x (+ offset)
    mut_open = syn["open"].copy()
    mut_high = syn["high"].copy()
    mut_low = syn["low"].copy()
    mut_close = syn["close"].copy()
    mut_vol = syn["volume"].copy()
    mut_dv = syn["dollar_vol"].copy()
    for arr in (mut_open, mut_high, mut_low, mut_close, mut_vol, mut_dv):
        arr[t_cut + 1 :] = arr[t_cut + 1 :] * 5.0
    mut_carry = {k: v.copy() for k, v in syn["carry"].items()}
    for arr in mut_carry.values():
        arr[t_cut + 1 :] = arr[t_cut + 1 :] * 5.0 + 0.3
    mut_qual = {k: v.copy() for k, v in syn["quality"].items()}
    for arr in mut_qual.values():
        arr[t_cut + 1 :] = arr[t_cut + 1 :] * 5.0 - 0.2

    f_base, m_base = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        dollar_vol=syn["dollar_vol"],
        session_epochs=syn["epochs"],
        carry_fundamentals=syn["carry"],
        quality_fundamentals=syn["quality"],
        sector_ids=syn["sector_ids"],
        device="cpu",
    )
    f_mut, m_mut = compute_ta_stat_factor_v14(
        mut_open,
        mut_high,
        mut_low,
        mut_close,
        mut_vol,
        dollar_vol=mut_dv,
        session_epochs=syn["epochs"],
        carry_fundamentals=mut_carry,
        quality_fundamentals=mut_qual,
        sector_ids=syn["sector_ids"],
        device="cpu",
    )
    # Exact 0.0 diff on EVERY SINGLE one of the 74 channels for [:t_cut + 1]
    for j, cname in enumerate(TA_STAT_FACTOR_NAMES):
        diff = float(np.max(np.abs(f_base[: t_cut + 1, :, j] - f_mut[: t_cut + 1, :, j])))
        assert diff == 0.0, f"future leakage in ta_stat_factor_v14[{cname}]: max_abs_diff={diff}"
        assert np.array_equal(m_base[: t_cut + 1, :, j], m_mut[: t_cut + 1, :, j]), (
            f"mask future leakage in ta_stat_factor_v14[{cname}]"
        )

    # Now prove exact 0.0 future-mutation diff on EVERY channel of macro_global_v14!
    ext_base = tmp_path / "ext_base"
    ext_mut = tmp_path / "ext_mut"
    _populate_synthetic_external_v14(ext_base, syn["epochs"])
    _populate_synthetic_external_v14(
        ext_mut, syn["epochs"], mutate_after_epoch=cut_epoch, scale_factor=5.0
    )

    mut_rets = syn["returns"].copy()
    mut_rets[t_cut + 1 :] = mut_rets[t_cut + 1 :] * 5.0

    mb_base = compute_macro_global_v14(
        syn["epochs"],
        syn["returns"],
        market="US",
        external_v14_dir=ext_base,
    )
    mb_mut = compute_macro_global_v14(
        syn["epochs"],
        mut_rets,
        market="US",
        external_v14_dir=ext_mut,
    )
    assert mb_base.feature_names == mb_mut.feature_names
    assert len(mb_base.feature_names) > len(SYSTEMIC_RISK_FEATURE_NAMES)
    _assert_no_dead_or_constant(mb_base.features, mb_base.mask, mb_base.feature_names)
    for j, cname in enumerate(mb_base.feature_names):
        diff = float(
            np.max(np.abs(mb_base.features[: t_cut + 1, j] - mb_mut.features[: t_cut + 1, j]))
        )
        assert diff == 0.0, f"future leakage in macro_global_v14[{cname}]: max_abs_diff={diff}"
        assert np.array_equal(mb_base.mask[: t_cut + 1, j], mb_mut.mask[: t_cut + 1, j]), (
            f"mask future leakage in macro_global_v14[{cname}]"
        )


# ---------------------------------------------------------------------------
# 3. Split-invariance (OBV/MFI/CMF + all price/vol indicators) & Ichimoku t-26 lag
# ---------------------------------------------------------------------------


def test_split_invariance_and_causal_ichimoku_lag26() -> None:
    syn = _make_synthetic_ohlcv(n_t=300, n_a=16, seed=11)

    # Apply split rescaling (O,H,L,C /= s, V *= s) on half the assets
    s = np.ones((1, 16), dtype=np.float64)
    s[0, :8] = 4.0
    s[0, 8:12] = 0.25
    f_orig, m_orig = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        session_epochs=syn["epochs"],
        device="cpu",
    )
    f_split, m_split = compute_ta_stat_factor_v14(
        syn["open"] / s,
        syn["high"] / s,
        syn["low"] / s,
        syn["close"] / s,
        syn["volume"] * s,
        session_epochs=syn["epochs"],
        device="cpu",
    )
    assert np.array_equal(m_orig, m_split)
    for cname in (
        "ta_obv_slope_21",
        "ta_obv_zscore_63",
        "ta_mfi_14",
        "ta_mfi_28",
        "ta_cmf_20",
        "ta_adx_14",
        "ta_plus_di_14",
        "ta_minus_di_14",
        "ta_stoch_k_14",
        "ta_williams_r_14",
        "ta_cci_20",
        "ta_ichi_cloud_thickness_signed",
        "ta_aroon_osc_25",
        "ta_trix_15",
        "stat_var95_63d",
        "stat_vol_yang_zhang_63d",
    ):
        j = TA_STAT_FACTOR_NAMES.index(cname)
        diff = float(np.max(np.abs(f_orig[:, :, j] - f_split[:, :, j])))
        assert diff < 1e-5, f"split invariance failed on {cname}: diff={diff}"

    # Pure volume-unit rescaling (V *= 100 on asset 0) must ALSO leave OBV/MFI/CMF invariant
    vol_100 = syn["volume"].copy()
    vol_100[:, 0] *= 100.0
    f_v100, _ = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        vol_100,
        session_epochs=syn["epochs"],
        device="cpu",
    )
    for cname in ("ta_obv_slope_21", "ta_obv_zscore_63", "ta_mfi_14", "ta_mfi_28", "ta_cmf_20"):
        j = TA_STAT_FACTOR_NAMES.index(cname)
        diff = float(np.max(np.abs(f_orig[:, 0, j] - f_v100[:, 0, j])))
        assert diff < 1e-5, f"volume-unit invariance failed on {cname}: diff={diff}"

    # Causal Ichimoku t-26 proof: mutate bars strictly inside [t0 - 25 .. t0 - 1]
    # while leaving bars <= t0 - 26 and bar t0 untouched!
    t0 = 140
    o_m, h_m, l_m, c_m = (
        syn["open"].copy(),
        syn["high"].copy(),
        syn["low"].copy(),
        syn["close"].copy(),
    )
    for arr in (o_m, h_m, l_m, c_m):
        arr[t0 - 25 : t0, :] *= 3.0
    f_ich, _ = compute_ta_stat_factor_v14(
        o_m, h_m, l_m, c_m, syn["volume"], session_epochs=syn["epochs"], device="cpu"
    )
    idx_cloud_mid = TA_STAT_FACTOR_NAMES.index("ta_ichi_price_vs_cloud_mid")
    idx_cloud_thk = TA_STAT_FACTOR_NAMES.index("ta_ichi_cloud_thickness_signed")
    idx_tenkan = TA_STAT_FACTOR_NAMES.index("ta_ichi_price_vs_tenkan")
    assert float(np.max(np.abs(f_orig[t0, :, idx_cloud_mid] - f_ich[t0, :, idx_cloud_mid]))) == 0.0
    assert float(np.max(np.abs(f_orig[t0, :, idx_cloud_thk] - f_ich[t0, :, idx_cloud_thk]))) == 0.0
    # Tenkan uses [t0-8..t0], so it MUST change when [t0-25..t0-1] is tripled!
    assert float(np.max(np.abs(f_orig[t0, :, idx_tenkan] - f_ich[t0, :, idx_tenkan]))) > 0.1


# ---------------------------------------------------------------------------
# 4. PIT release-lag, ALFRED vintage revision isolation & dead-col pruning
# ---------------------------------------------------------------------------


def test_macro_pit_release_lag_alfred_revision_and_pruning(tmp_path: Path) -> None:
    epoch_ref = datetime.date(1970, 1, 1)

    def _ep(y: int, m: int, d: int) -> int:
        return (datetime.date(y, m, d) - epoch_ref).days

    # Daily session grid spanning 2023-06-01 .. 2023-07-31 (all calendar days for exact d-1 vs d)
    sessions = np.arange(_ep(2023, 6, 1), _ep(2023, 8, 1), dtype=np.int64)

    # A. US monthly macro (no explicit pub_date -> +15d after month-end):
    # May 2023 (2023-05-01 -> month-end 2023-05-31) becomes available on 2023-06-15!
    obs_m = np.array([_ep(2023, 4, 1), _ep(2023, 5, 1)], dtype=np.int64)
    rec_us_a = ExternalSeriesRecord(
        name="us_cpi",
        source_path="mem",
        group="macros_fred",
        kind="level",
        freq="monthly",
        region="US",
        obs_epochs=obs_m,
        values=np.array([300.0, 305.0]),
    )
    rec_us_b = ExternalSeriesRecord(
        name="us_cpi",
        source_path="mem",
        group="macros_fred",
        kind="level",
        freq="monthly",
        region="US",
        obs_epochs=obs_m,
        values=np.array([300.0, 999.0]),  # mutate May print!
    )
    al_a, _ = align_series_with_lag(rec_us_a, sessions, market="US")
    al_b, _ = align_series_with_lag(rec_us_b, sessions, market="US")
    idx_jun14 = int(np.nonzero(sessions == _ep(2023, 6, 14))[0][0])
    idx_jun15 = int(np.nonzero(sessions == _ep(2023, 6, 15))[0][0])
    assert float(np.max(np.abs(al_a[: idx_jun14 + 1] - al_b[: idx_jun14 + 1]))) == 0.0
    assert al_a[idx_jun14] == 300.0 and al_a[idx_jun15] == 305.0 and al_b[idx_jun15] == 999.0

    # B. CN monthly macro (no explicit pub_date -> +20d after month-end):
    # May 2023 (2023-05-31) becomes available on 2023-06-20, NOT 2023-06-19!
    rec_cn = ExternalSeriesRecord(
        name="cn_tsf",
        source_path="mem",
        group="macros_cn",
        kind="level",
        freq="monthly",
        region="CN",
        obs_epochs=np.array([_ep(2023, 4, 30), _ep(2023, 5, 31)], dtype=np.int64),
        values=np.array([10.0, 25.0]),
    )
    al_cn, _ = align_series_with_lag(rec_cn, sessions, market="CN")
    idx_jun19 = int(np.nonzero(sessions == _ep(2023, 6, 19))[0][0])
    idx_jun20 = int(np.nonzero(sessions == _ep(2023, 6, 20))[0][0])
    assert al_cn[idx_jun19] == 10.0 and al_cn[idx_jun20] == 25.0

    # C. ALFRED PIT revision test: revision published on 2023-07-15 must NEVER leak to <= 2023-07-14
    oe_p = np.array([_ep(2023, 5, 31), _ep(2023, 5, 31)], dtype=np.int64)
    ve_p = np.array([_ep(2023, 6, 15), _ep(2023, 7, 15)], dtype=np.int64)
    v_init = align_pit_vintages_to_sessions(oe_p[:1], ve_p[:1], np.array([100.0]), sessions)
    v_rev = align_pit_vintages_to_sessions(oe_p, ve_p, np.array([100.0, 142.0]), sessions)
    idx_jul14 = int(np.nonzero(sessions == _ep(2023, 7, 14))[0][0])
    idx_jul15 = int(np.nonzero(sessions == _ep(2023, 7, 15))[0][0])
    # Before initial publication (2023-06-14): unobserved (NaN)
    assert np.isnan(v_rev[idx_jun14])
    # Between initial pub and revision (2023-06-15 .. 2023-07-14): exact 0.0 diff vs no-revision
    assert float(np.nanmax(np.abs(v_init[: idx_jul14 + 1] - v_rev[: idx_jul14 + 1]))) == 0.0
    assert v_rev[idx_jul14] == 100.0
    # On revision publication day (2023-07-15): revised value is now visible
    assert v_rev[idx_jul15] == 142.0

    # D. Cross-timezone daily lag: US daily series aligned to CN sessions gets +1d lag
    rec_us_daily = ExternalSeriesRecord(
        name="us_vix",
        source_path="mem",
        group="macros_cboe",
        kind="level",
        freq="daily",
        region="US",
        obs_epochs=np.array([_ep(2023, 6, 1), _ep(2023, 6, 2)], dtype=np.int64),
        values=np.array([15.0, 22.0]),
    )
    al_us_on_us, _ = align_series_with_lag(rec_us_daily, sessions[:3], market="US")
    al_us_on_cn, _ = align_series_with_lag(rec_us_daily, sessions[:3], market="CN")
    assert al_us_on_us[0] == 15.0 and al_us_on_us[1] == 22.0
    assert np.isnan(al_us_on_cn[0]) and al_us_on_cn[1] == 15.0 and al_us_on_cn[2] == 22.0

    # E. Automatic pruning of constant & too-sparse external series (0 dead/constant emitted)
    syn = _make_synthetic_ohlcv(n_t=300, n_a=20, seed=5)
    ext_dir = tmp_path / "ext_prune"
    _populate_synthetic_external_v14(ext_dir, syn["epochs"])
    # Add constant series & 5-day sparse series
    pd.DataFrame(
        {"date": [epoch_day_to_iso(int(d)) for d in syn["epochs"]], "value": np.ones(300) * 7.5}
    ).to_csv(ext_dir / "macros_fred" / "CONST_SERIES.csv", index=False)
    pd.DataFrame(
        {"date": [epoch_day_to_iso(int(d)) for d in syn["epochs"][:5]], "value": [1, 2, 3, 4, 5]}
    ).to_csv(ext_dir / "macros_fred" / "SPARSE_SERIES.csv", index=False)

    res = compute_macro_global_v14(
        syn["epochs"], syn["returns"], market="US", external_v14_dir=ext_dir
    )
    _assert_no_dead_or_constant(res.features, res.mask, res.feature_names)
    assert not any("const_series" in nm for nm in res.feature_names)
    assert not any("sparse_series" in nm for nm in res.feature_names)
    assert res.provenance["n_pruned"] >= 2


# ---------------------------------------------------------------------------
# 5. End-to-end CSR + Dense round-trip via FeatureBlock, fit_block_scaler,
#    BlockAugmenter, CLI drivers & < 2024 seal rejection
# ---------------------------------------------------------------------------


def test_end_to_end_roundtrip_featureblock_scaler_augmenter_and_seal(tmp_path: Path) -> None:
    syn = _make_synthetic_ohlcv(n_t=320, n_a=24, seed=21)
    epochs = syn["epochs"]
    tickers = syn["tickers"]

    # Create canonical grid + panel dir for CLI materializers
    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")

    pdir = tmp_path / "panels" / "US"
    pdir.mkdir(parents=True)
    for k in ("open", "high", "low", "close", "volume"):
        np.save(pdir / f"{k}.npy", syn[k])
    np.save(pdir / "dollar_vol_raw.npy", syn["dollar_vol"])
    np.save(pdir / "sector_ids.npy", syn["sector_ids"])
    for ckey, arr in syn["carry"].items():
        np.save(pdir / f"pit_{ckey}.npy", arr)
    for qkey, arr in syn["quality"].items():
        np.save(pdir / f"pit_{qkey}.npy", arr)

    ext_dir = tmp_path / "external_v14"
    _populate_synthetic_external_v14(ext_dir, epochs)

    # 1. Materialize BOTH blocks via their CLI driver functions
    man_ta = materialize_ta_stat_factor_block(
        market="US",
        data_root=tmp_path,
        panel_dir=pdir,
        external_v14_dir=ext_dir,
        device="cpu",
        asset_chunk_size=12,
        strict_zero_dead=True,
    )
    assert man_ta["schema_version"] == CSR_BLOCK_SCHEMA_VERSION
    assert man_ta["bitpack_mask"] is True
    assert len(man_ta["feature_names"]) == 74
    assert man_ta["dead_columns"] == [] and man_ta["constant_columns"] == []

    man_mc = materialize_macro_global_block(
        market="US",
        data_root=tmp_path,
        panel_dir=pdir,
        external_v14_dir=ext_dir,
    )
    assert len(man_mc["feature_names"]) > 8
    assert man_mc["dead_columns"] == [] and man_mc["constant_columns"] == []

    # 2. Also verify write_csr_feature_block & write_feature_block direct round-trip parity
    f_dense, m_dense = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        dollar_vol=syn["dollar_vol"],
        session_epochs=epochs,
        carry_fundamentals=syn["carry"],
        quality_fundamentals=syn["quality"],
        sector_ids=syn["sector_ids"],
        device="cpu",
    )
    active = np.isfinite(syn["close"]) & (syn["close"] > 0.0)
    indptr = np.zeros(len(epochs) + 1, dtype=np.int64)
    np.cumsum(active.sum(axis=1), out=indptr[1:])
    nz_t, nz_a = np.nonzero(active)
    direct_csr_dir = tmp_path / "direct_csr"
    write_csr_feature_block(
        direct_csr_dir,
        indptr=indptr,
        asset_ids=nz_a.astype(np.int32),
        features=f_dense[nz_t, nz_a],
        mask=m_dense[nz_t, nz_a],
        feature_names=TA_STAT_FACTOR_NAMES,
        session_epochs=epochs,
        n_assets=len(tickers),
        bitpack_mask=True,
        tickers=tickers,
    )
    direct_macro = compute_macro_global_v14(
        epochs, syn["returns"], market="US", sector_ids=syn["sector_ids"], external_v14_dir=ext_dir
    )
    direct_mc_dir = tmp_path / "direct_macro"
    write_feature_block(
        direct_mc_dir,
        features=direct_macro.features,
        mask=direct_macro.mask,
        feature_names=direct_macro.feature_names,
        session_epochs=epochs,
    )

    # 3. Load BOTH materialized blocks via FeatureBlock, verify hashes, fit train-only scalers,
    #    and join via BlockAugmenter!
    assert "ta_stat_factor_v14" in BLOCK_ORDER
    assert "macro_global_v14" in BLOCK_ORDER
    tk_sha = json.loads(
        (tmp_path / "blocks" / "US" / "ta_stat_factor_v14" / "manifest.json").read_text()
    )["tickers_sha256"]

    for bname in ("ta_stat_factor_v14", "macro_global_v14"):
        bdir = tmp_path / "blocks" / "US" / bname
        blk = FeatureBlock(
            bdir,
            grid_epochs=epochs,
            n_assets=len(tickers),
            grid_tickers_sha=tk_sha,
            grid_tickers=tickers,
        )
        assert blk.verify_files() >= 2
        sc = fit_block_scaler(blk, epochs, fit_before_day=int(epochs[260]), min_observed=10)
        (bdir / SCALER_FILE).write_text(json.dumps(sc), encoding="utf-8")
        (bdir / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    assert available_blocks(tmp_path, "US") == ["ta_stat_factor_v14", "macro_global_v14"]
    augs = build_block_transforms("US", tmp_path, blocks=["ta_stat_factor_v14", "macro_global_v14"])
    assert len(augs) == 1 and isinstance(augs[0], BlockAugmenter)

    # Verify CSR FeatureBlock rows match dense reference on direct_csr_dir
    blk_direct = FeatureBlock(
        direct_csr_dir,
        grid_epochs=epochs,
        n_assets=len(tickers),
        grid_tickers_sha=tk_sha,
        grid_tickers=tickers,
    )
    q_aids = np.array([23, 0, 5, 10_009, 12], dtype=np.int64)
    f_row, m_row = blk_direct.rows(int(epochs[290]), q_aids)
    for qi, aid in enumerate(q_aids.tolist()):
        if aid < len(tickers):
            assert np.array_equal(f_row[qi], f_dense[290, aid])
            assert np.array_equal(m_row[qi], m_dense[290, aid].astype(np.float32))
        else:
            assert float(np.abs(f_row[qi]).max()) == 0.0
            assert float(np.abs(m_row[qi]).max()) == 0.0

    # Run BlockAugmenter on an in-grid session
    sess = {
        "day_int": torch.tensor(int(epochs[290]), dtype=torch.int64),
        "asset_ids": torch.from_numpy(q_aids),
        "physics_v4": torch.zeros((len(q_aids), 8), dtype=torch.float32),
    }
    out_sess = augs[0](sess)
    expected_extra = 2 * (74 + len(man_mc["feature_names"]))
    assert out_sess["physics_v4"].shape == (len(q_aids), 8 + expected_extra)
    assert out_sess["physics_v4"].dtype == torch.float32
    assert bool(torch.isfinite(out_sess["physics_v4"]).all())

    # 4. Strict < 2024-01-01 (day_int < 19723) & holdout_2024 seal rejection on BOTH blocks!
    bad_epochs = epochs.copy()
    bad_epochs[-1] = PRE_2024_EPOCH_DAY
    with pytest.raises(SealViolationError):
        compute_ta_stat_factor_v14(
            syn["open"],
            syn["high"],
            syn["low"],
            syn["close"],
            syn["volume"],
            session_epochs=bad_epochs,
        )
    with pytest.raises(SealViolationError):
        materialize_ta_stat_factor_csr_v14(
            tmp_path / "holdout_2024_ta",
            open_p=syn["open"],
            high_p=syn["high"],
            low_p=syn["low"],
            close_p=syn["close"],
            volume=syn["volume"],
            session_epochs=epochs,
        )
    with pytest.raises(SealViolationError):
        compute_macro_global_v14(bad_epochs, syn["returns"], market="US")
    with pytest.raises(SealViolationError):
        materialize_macro_global_v14(
            tmp_path / "holdout_2024_macro",
            session_epochs=epochs,
            panel_returns=syn["returns"],
            market="US",
        )
    # Post-2024 row inside an external macro CSV must ALSO be rejected fail-closed!
    bad_ext = tmp_path / "bad_ext_2024"
    (bad_ext / "macros_fred").mkdir(parents=True)
    pd.DataFrame({"date": ["2023-12-29", "2024-01-02"], "value": [4.0, 4.1]}).to_csv(
        bad_ext / "macros_fred" / "LEAK_TEST.csv", index=False
    )
    with pytest.raises(SealViolationError):
        compute_macro_global_v14(epochs, syn["returns"], market="US", external_v14_dir=bad_ext)


def test_edge_cases_v13_raw_cache_and_pit_carry_loaders(tmp_path: Path) -> None:
    """Verify T=0/1, N=0/1 safety, small-N systemic basis, v13 _raw_cache, and PIT carry loaders."""
    # 1. Empty and single-step shapes never crash or emit NaN
    for t_sz, n_sz in ((0, 0), (1, 1), (5, 2)):
        arr = np.ones((t_sz, n_sz), dtype=np.float64) * 10.0
        f_e, m_e = compute_ta_stat_factor_v14(arr, arr, arr, arr, arr, device="cpu")
        assert f_e.shape == (t_sz, n_sz, TA_STAT_FACTOR_DIM) and f_e.dtype == np.float32
        assert m_e.shape == (t_sz, n_sz, TA_STAT_FACTOR_DIM) and m_e.dtype == np.uint8
        assert bool(np.isfinite(f_e).all())

    # 2. Small-N (N=10 <= 20) systemic risk basis + v13 _raw_cache FRED ingestion
    syn_sm = _make_synthetic_ohlcv(n_t=300, n_a=10, seed=31)
    rc_dir = tmp_path / "v13_raw_cache"
    rc_dir.mkdir()
    (rc_dir / "abc123.meta.json").write_text(
        json.dumps({"source_id": "fred_t10y2y"}), encoding="utf-8"
    )
    lines = ["DATE,T10Y2Y"] + [
        f"{epoch_day_to_iso(int(d))},{0.5 + 0.002 * i:.4f}"
        for i, d in enumerate(syn_sm["epochs"].tolist())
    ]
    (rc_dir / "abc123.raw").write_text("\n".join(lines) + "\n", encoding="utf-8")
    res_sm = compute_macro_global_v14(
        syn_sm["epochs"], syn_sm["returns"], market="US", extra_macro_dirs=[rc_dir]
    )
    _assert_no_dead_or_constant(res_sm.features, res_sm.mask, res_sm.feature_names)
    assert any("fred_t10y2y" in nm for nm in res_sm.feature_names)

    # 3. EDGAR & CN PIT carry loaders obey strict filed <= session_date causality
    epochs = syn_sm["epochs"]
    tickers = ["AAPL", "MSFT"]
    close_2 = np.full((len(epochs), 2), 100.0, dtype=np.float64)
    ext_dir = tmp_path / "ext_carry"
    (ext_dir / "edgar_xbrl_carry").mkdir(parents=True)
    pd.DataFrame({"cik": [320193, 789019], "tickers": ["['AAPL']", "['MSFT']"]}).to_parquet(
        ext_dir / "edgar_xbrl_carry" / "cik_ticker_map.parquet", index=False
    )
    d_file = epoch_day_to_iso(int(epochs[50]))
    pd.DataFrame(
        [
            {"cik": 320193, "concept_group": "shares_outstanding", "filed": d_file, "val": 1e7},
            {"cik": 320193, "concept_group": "net_income", "filed": d_file, "val": 5e7},
            {"cik": 320193, "concept_group": "dividends_per_share", "filed": d_file, "val": 2.0},
        ]
    ).to_parquet(ext_dir / "edgar_xbrl_carry" / "us_pit_carry_facts.parquet", index=False)

    carry_us, _, _ = load_pit_carry_v14("US", epochs, tickers, close_2, close_2, ext_dir, None)
    assert "div_yield_12m" in carry_us and "earnings_yield_ep" in carry_us
    # Strictly NaN before filing date (index 49), exact observed value on filing date (index 50)
    assert np.isnan(carry_us["div_yield_12m"][49, 0])
    assert abs(carry_us["div_yield_12m"][50, 0] - 0.02) < 1e-9
    assert np.isnan(carry_us["earnings_yield_ep"][49, 0])
    assert abs(carry_us["earnings_yield_ep"][50, 0] - 0.05) < 1e-9

    # CN PIT dividends loader (PLAN_NOTICE_DATE <= session_date)
    (ext_dir / "cn_pit_carry").mkdir(parents=True)
    pd.DataFrame(
        [{"SECUCODE": "600519.SH", "PLAN_NOTICE_DATE": d_file, "PRETAX_BONUS_RMB": 20.0}]
    ).to_parquet(ext_dir / "cn_pit_carry" / "em_cn_dividends.parquet", index=False)
    carry_cn, _, _ = load_pit_carry_v14(
        "CN", epochs, ["600519.SH", "000001.SZ"], close_2, close_2, ext_dir, None
    )
    assert np.isnan(carry_cn["div_yield_12m"][49, 0])
    assert abs(carry_cn["div_yield_12m"][50, 0] - 0.02) < 1e-9


def test_p0_3_cn_cross_timezone_daily_lag_dexchus_futures_global(tmp_path: Path) -> None:
    """P0-3 regression: DEXCHUS, CME futures, SX5E & BDI all receive +1d lag on CN sessions."""
    from mars_titan.data.macro_global_v14 import discover_external_macro_series

    epoch_ref = datetime.date(1970, 1, 1)

    def _ep(y: int, m: int, d: int) -> int:
        return (datetime.date(y, m, d) - epoch_ref).days

    sessions = np.arange(_ep(2023, 6, 1), _ep(2023, 6, 15), dtype=np.int64)
    dates_iso = [epoch_day_to_iso(int(d)) for d in sessions]
    vals = np.linspace(10.0, 23.0, len(sessions))

    ext_dir = tmp_path / "ext_p03"
    (ext_dir / "macros_fred").mkdir(parents=True)
    (ext_dir / "macros_eastmoney").mkdir(parents=True)
    (ext_dir / "macros_cn").mkdir(parents=True)

    pd.DataFrame({"date": dates_iso, "value": vals}).to_parquet(
        ext_dir / "macros_fred" / "DEXCHUS.parquet", index=False
    )
    for stem in ("FUT_CL00Y", "GLOBAL_SX5E", "GLOBAL_BDI"):
        pd.DataFrame({"date": dates_iso, "close": vals}).to_parquet(
            ext_dir / "macros_eastmoney" / f"{stem}.parquet", index=False
        )
    pd.DataFrame({"date": dates_iso, "value": vals}).to_parquet(
        ext_dir / "macros_cn" / "CN_SHIBOR_ON.parquet", index=False
    )

    recs = {r.name: r for r in discover_external_macro_series(ext_dir)}
    for nm in ("fred_dexchus", "em_fut_cl00y", "em_global_sx5e", "em_global_bdi"):
        assert nm in recs, f"missing series {nm}"
        assert recs[nm].region != "CN", f"{nm} must NOT be tagged CN region!"
        al_cn, lag_cn = align_series_with_lag(recs[nm], sessions, market="CN")
        assert lag_cn["lag_days"] == 1, f"{nm} must receive +1d lag on CN, got {lag_cn}"
        assert np.isnan(al_cn[0]) and al_cn[1] == vals[0] and al_cn[2] == vals[1]

    # Domestic CN daily series still receives lag_days == 0 on CN!
    al_dom, lag_dom = align_series_with_lag(recs["cn_cn_shibor_on"], sessions, market="CN")
    assert lag_dom["lag_days"] == 0 and al_dom[0] == vals[0]


def test_p0_6_edgar_pit_duration_and_latest_end_selection(tmp_path: Path) -> None:
    """P0-6 regression: EDGAR PIT filters flow metrics to 330..400d annual & keeps latest end."""
    from scripts.materialize_ta_stat_factor_v14 import select_edgar_pit_facts

    # Mirror real CIK 1750 10-K filing on 2012-07-19 containing FY2010, Q1/Q2/Q3, FY2011, all fp=FY
    fdf = pd.DataFrame(
        [
            {
                "cik": 1750,
                "concept_group": "net_income",
                "start": "2009-06-01",
                "end": "2010-05-31",
                "filed": "2012-07-19",
                "val": 44_628_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "net_income",
                "start": "2010-06-01",
                "end": "2011-05-31",
                "filed": "2012-07-19",
                "val": 69_826_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "net_income",
                "start": "2011-06-01",
                "end": "2011-08-31",
                "filed": "2012-07-19",
                "val": 16_960_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "net_income",
                "start": "2011-09-01",
                "end": "2011-11-30",
                "filed": "2012-07-19",
                "val": 18_100_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "net_income",
                "start": "2012-06-01",
                "end": "2013-05-31",  # end > filed: impossible future fact -> MUST drop!
                "filed": "2012-07-19",
                "val": 999_000_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "assets",
                "start": None,
                "end": "2010-05-31",
                "filed": "2012-07-19",
                "val": 1_500_000_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "assets",
                "start": None,
                "end": "2012-05-31",
                "filed": "2012-07-19",
                "val": 2_195_653_000.0,
                "fp": "FY",
                "form": "10-K",
            },
            {
                "cik": 1750,
                "concept_group": "shares_outstanding",
                "start": None,
                "end": "2012-05-31",
                "filed": "2012-07-19",
                "val": 40_000_000.0,
                "fp": "FY",
                "form": "10-K",
            },
        ]
    )
    ni_sel = select_edgar_pit_facts(fdf, "net_income")
    assert len(ni_sel) == 1
    assert abs(float(ni_sel["val"].iloc[0]) - 69_826_000.0) < 1e-3  # exact FY2011, NOT Q2 or 2010!

    as_sel = select_edgar_pit_facts(fdf, "assets")
    assert len(as_sel) == 1
    assert abs(float(as_sel["val"].iloc[0]) - 2_195_653_000.0) < 1e-3  # latest end <= filed!

    # End-to-end via load_pit_carry_v14 verifies earnings_yield_ep == 69.826M / (40M * 100)
    epochs = _make_weekdays_pre2024(15, start=datetime.date(2012, 7, 10))
    ext_dir = tmp_path / "ext_edgar"
    (ext_dir / "edgar_xbrl_carry").mkdir(parents=True)
    pd.DataFrame({"cik": [1750], "tickers": ["['AIR']"]}).to_parquet(
        ext_dir / "edgar_xbrl_carry" / "cik_ticker_map.parquet", index=False
    )
    fdf.to_parquet(ext_dir / "edgar_xbrl_carry" / "us_pit_carry_facts.parquet", index=False)
    close_1 = np.full((len(epochs), 1), 100.0, dtype=np.float64)
    carry, _, _ = load_pit_carry_v14("US", epochs, ["AIR"], close_1, close_1, ext_dir, None)
    idx_jul18 = int(
        np.nonzero(epochs == (datetime.date(2012, 7, 18) - datetime.date(1970, 1, 1)).days)[0][0]
    )
    idx_jul19 = int(
        np.nonzero(epochs == (datetime.date(2012, 7, 19) - datetime.date(1970, 1, 1)).days)[0][0]
    )
    assert np.isnan(carry["earnings_yield_ep"][idx_jul18, 0])
    expected_ep = 69_826_000.0 / (40_000_000.0 * 100.0)
    assert abs(float(carry["earnings_yield_ep"][idx_jul19, 0]) - expected_ep) < 1e-7


def test_p1_8b_no_split_confounded_dividend_yield_fallback() -> None:
    """P1-8b regression: 2:1 split between close & raw_close must NOT fabricate dividend yield."""
    syn = _make_synthetic_ohlcv(n_t=120, n_a=4, seed=88)
    raw_c = syn["close"].copy()
    raw_c[60:] *= 0.5  # 2:1 split in unadjusted price, zero actual dividend!
    f, m = compute_ta_stat_factor_v14(
        syn["open"],
        syn["high"],
        syn["low"],
        syn["close"],
        syn["volume"],
        raw_close=raw_c,
        session_epochs=syn["epochs"],
        carry_fundamentals=None,
        device="cpu",
        allow_causal_proxy_fallback=False,
    )
    idx_div = TA_STAT_FACTOR_NAMES.index("fac_div_yield_12m")
    assert int(m[:, :, idx_div].sum()) == 0
    assert float(np.abs(f[:, :, idx_div]).max()) == 0.0


def test_macro_global_v14_require_train_before_day_prunes_post_train_series() -> None:
    """External series launching after train split cutoff (e.g. VIX1D) are pruned cleanly."""
    from mars_titan.data.macro_global_v14 import ExternalSeriesRecord

    syn = _make_synthetic_ohlcv(n_t=360, n_a=20, seed=91)
    ep = syn["epochs"]
    train_cut = int(ep[280])

    # Series 1: observed across full history (kept)
    rec_live = ExternalSeriesRecord(
        name="fred_live_series",
        source_path="mem://live",
        group="macros_fred",
        kind="rate",
        freq="daily",
        region="US",
        obs_epochs=ep.copy(),
        values=np.linspace(1.0, 5.0, ep.size, dtype=np.float64)
        + 0.1 * np.sin(np.arange(ep.size, dtype=np.float64)),
    )
    # Series 2: launches strictly AFTER train_cut (like CBOE VIX1D in May 2022 -> pruned!)
    post_ep = ep[285:]
    rec_post = ExternalSeriesRecord(
        name="cboe_vix1d_post_train",
        source_path="mem://post",
        group="macros_cboe",
        kind="vol_index",
        freq="daily",
        region="US",
        obs_epochs=post_ep.copy(),
        values=15.0 + np.linspace(0.0, 4.0, post_ep.size, dtype=np.float64),
    )

    res = compute_macro_global_v14(
        ep,
        syn["returns"],
        market="US",
        external_records=[rec_live, rec_post],
        min_observed_sessions=20,
        require_train_before_day=train_cut,
    )
    assert any(n.startswith("fred_live_series") for n in res.feature_names)
    assert not any(n.startswith("cboe_vix1d_post_train") for n in res.feature_names)
    pruned_reasons = {
        p["channel"]: p["reason"] for p in res.provenance["pruned_channels"] if "channel" in p
    }
    assert any(
        ch.startswith("cboe_vix1d_post_train") and r == "unobserved_or_constant_in_train"
        for ch, r in pruned_reasons.items()
    )


def test_edgar_pit_shares_out_and_shares_basic_unlocks_all_gaap_ratios(tmp_path: Path) -> None:
    """EDGAR `shares_out` (with `shares_basic` fallback) unlocks all 6 PIT carry + 2 quality."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.materialize_ta_stat_factor_v14 import load_pit_carry_v14

    edgar = tmp_path / "edgar_xbrl_carry"
    edgar.mkdir(parents=True)
    # Asset 0 (CIK 1001) has `shares_out`; Asset 1 (CIK 1002) only has `shares_basic`
    cmap = pd.DataFrame({"cik": [1001, 1002], "tickers": ['["AAA"]', '["BBB"]']})
    pq.write_table(
        pa.Table.from_pandas(cmap, preserve_index=False), edgar / "cik_ticker_map.parquet"
    )

    rows = []
    for cik, sh_grp in ((1001, "shares_out"), (1002, "shares_basic")):
        rows.extend(
            [
                # Prior-year assets for 252d asset growth
                dict(
                    cik=cik,
                    concept_group="assets",
                    start="2020-01-01",
                    end="2020-12-31",
                    filed="2021-02-15",
                    fp="FY",
                    val=5.0e8,
                ),
                dict(
                    cik=cik,
                    concept_group=sh_grp,
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=1.0e7,
                ),
                dict(
                    cik=cik,
                    concept_group="dividends_per_share",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=1.50,
                ),
                dict(
                    cik=cik,
                    concept_group="net_income",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=4.0e7,
                ),
                dict(
                    cik=cik,
                    concept_group="book_equity",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=2.5e8,
                ),
                dict(
                    cik=cik,
                    concept_group="revenue",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=3.0e8,
                ),
                dict(
                    cik=cik,
                    concept_group="ocf",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=5.0e7,
                ),
                dict(
                    cik=cik,
                    concept_group="dividends_paid",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=1.5e7,
                ),
                dict(
                    cik=cik,
                    concept_group="assets",
                    start="2021-01-01",
                    end="2021-12-31",
                    filed="2022-02-15",
                    fp="FY",
                    val=6.0e8,
                ),
            ]
        )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),
        edgar / "us_pit_carry_facts.parquet",
    )

    dates = pd.bdate_range("2021-02-01", periods=320)
    epochs = np.asarray([(d - pd.Timestamp("1970-01-01")).days for d in dates], dtype=np.int64)
    px = np.full((len(epochs), 2), 50.0, dtype=np.float32)  # mktcap = 50 * 1e7 = 5e8
    carry, quality, prov = load_pit_carry_v14("US", epochs, ["AAA", "BBB"], px, px, tmp_path, None)
    for k in (
        "div_yield_12m",
        "shareholder_yield_12m",
        "earnings_yield_ep",
        "book_to_market_bp",
        "sales_to_price_sp",
        "cashflow_yield_cfp",
    ):
        assert k in carry, f"missing PIT carry channel {k}"
        # Observed strictly after 2022-02-15 for both AAA (shares_out) & BBB (shares_basic)
        assert bool(np.isfinite(carry[k][-1, 0])) and bool(np.isfinite(carry[k][-1, 1]))
    # Exact PIT ratio spot-checks: EP = 4e7 / 5e8 = 0.08, BP = 2.5e8 / 5e8 = 0.50
    assert abs(float(carry["earnings_yield_ep"][-1, 0]) - 0.08) < 1e-6
    assert abs(float(carry["book_to_market_bp"][-1, 1]) - 0.50) < 1e-6
    assert "roe" in quality and abs(float(quality["roe"][-1, 0]) - (4.0e7 / 2.5e8)) < 1e-6
    assert "asset_growth" in quality and abs(float(quality["asset_growth"][-1, 0]) - 0.20) < 1e-6
    assert len(prov["pit_carry_sources"]) == 6

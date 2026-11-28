"""Differential Oracle Tests: Vectorized v10 Code vs Independent Pure-Python FP64 Oracles."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import torch

from mars_titan.data.dual_complete_datasets_v10 import (
    ChainedContinuousSessionSequence,
    prepend_continuous_century_to_splits,
)
from mars_titan.data.financial_news_lake_v10 import assign_causal_effective_session
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    compute_leave_one_out_sector_spillover,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import (
    causal_cross_sectional_zscore_2d,
    causal_expanding_zscore_1d,
    compute_causal_sector_policy_betas,
)
from mars_titan.data.multiframe_market_harvester_v10 import (
    aggregate_intraday_timeframes,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    sanitize_and_dedupe_1m,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import load_master_multimodal_v8_bundle


def _oracle_expanding_zscore(x: np.ndarray, min_obs: int = 20, limit: float = 8.0) -> np.ndarray:
    """Independent naive O(T^2) FP64 reference oracle for causal expanding z-score."""
    out = np.zeros(len(x), dtype=np.float32)
    for t in range(len(x)):
        hist = [float(v) for v in x[: t + 1] if math.isfinite(float(v))]
        if len(hist) >= min_obs and math.isfinite(float(x[t])):
            mu = sum(hist) / len(hist)
            var = sum((v - mu) ** 2 for v in hist) / len(hist)
            sd = math.sqrt(var)
            if sd > 1e-8:
                z = (float(x[t]) - mu) / sd
                out[t] = np.float32(limit * math.tanh(z / limit))
    return out


def _oracle_cross_sectional_zscore(
    mat: np.ndarray, mask: np.ndarray, limit: float = 8.0
) -> np.ndarray:
    t_len, n_a = mat.shape
    out = np.zeros((t_len, n_a), dtype=np.float32)
    for t in range(t_len):
        obs = [j for j in range(n_a) if bool(mask[t, j]) and math.isfinite(float(mat[t, j]))]
        if len(obs) < 3:
            continue
        vals = [float(mat[t, j]) for j in obs]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        if sd > 1e-8:
            for j in obs:
                z = (float(mat[t, j]) - mu) / sd
                out[t, j] = np.float32(limit * math.tanh(z / limit))
    return out


def _oracle_sector_policy_betas(
    ret: np.ndarray, pol: np.ndarray, window: int = 30, min_obs: int = 10
) -> np.ndarray:
    """Independent naive nested-loop FP64 oracle for strictly 1d-lagged rolling OLS betas."""
    t_len, n_sec = ret.shape
    n_pol = pol.shape[1]
    out = np.zeros((t_len, n_sec, n_pol), dtype=np.float32)
    for p in range(n_pol):
        for s in range(n_sec):
            impacts = np.zeros(t_len, dtype=np.float64)
            for t in range(1, t_len):
                lo = max(0, t - window)
                r_win = ret[lo:t, s]
                p_win = pol[lo:t, p]
                if len(r_win) < min_obs:
                    continue
                p_mu = float(np.mean(p_win))
                r_mu = float(np.mean(r_win))
                p_var = float(np.mean((p_win - p_mu) ** 2))
                # Match pandas Series.rolling().cov() ddof=1 vs var ddof=0 ratio cleanly
                cov = float(np.sum((r_win - r_mu) * (p_win - p_mu)) / (len(r_win) - 1))
                if p_var > 1e-6:
                    beta = max(-3.0, min(3.0, cov / p_var))
                    impacts[t] = beta * float(pol[t, p])
            out[:, s, p] = _oracle_expanding_zscore(impacts, min_obs=min_obs, limit=8.0)
    return out


def test_diff_causal_zscores_match_fp64_oracle() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(3.0, 5.0, size=65)
    x[[5, 19, 44]] = np.nan
    got_1d = causal_expanding_zscore_1d(x, min_obs=12, limit=8.0)
    ref_1d = _oracle_expanding_zscore(x, min_obs=12, limit=8.0)
    np.testing.assert_allclose(got_1d, ref_1d, rtol=1e-5, atol=1e-5)

    mat = rng.normal(-2.0, 4.0, size=(20, 14)).astype(np.float32)
    mask = rng.random((20, 14)) > 0.3
    got_2d = causal_cross_sectional_zscore_2d(mat, mask, limit=8.0)
    ref_2d = _oracle_cross_sectional_zscore(mat, mask, limit=8.0)
    np.testing.assert_allclose(got_2d, ref_2d, rtol=1e-5, atol=1e-5)


def test_diff_causal_sector_policy_betas_match_fp64_oracle() -> None:
    rng = np.random.default_rng(777)
    ret = rng.normal(0.0, 0.015, size=(85, 3))
    pol = rng.normal(0.0, 1.2, size=(85, 2))
    got = compute_causal_sector_policy_betas(ret, pol, window=30, min_obs=10)
    ref = _oracle_sector_policy_betas(ret, pol, window=30, min_obs=10)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("market", ["US", "CN"])
def test_diff_intraday_aggregation_and_microstructure_vs_python_oracle(market: str) -> None:
    rng = np.random.default_rng(101 if market == "US" else 202)
    rows: list[dict[str, object]] = []
    # Mix pre-market, RTH, and after-hours across 2 stocks, intentionally SHUFFLED!
    if market == "US":
        base = pd.Timestamp("2023-03-13 12:30:00", tz="UTC")  # 08:30 EDT (DST active!)
        mins_list = [0, 30, 60, 61, 64, 65, 70, 89, 90, 180, 420, 445, 449, 460]
    else:
        base = pd.Timestamp("2023-03-13 01:15:00", tz="UTC")  # 09:15 CST
        mins_list = [0, 16, 20, 21, 30, 45, 134, 150, 226, 230, 285, 344, 355]

    for sym in ("AAA", "BBB"):
        px = 50.0
        for m in mins_list:
            px = px * float(np.exp(rng.normal(0.0, 0.005)))
            op = px * float(np.exp(rng.normal(0.0, 0.002)))
            hi = max(op, px) * 1.003
            lo = min(op, px) * 0.997
            rows.append(
                {
                    "ticker": sym,
                    "timestamp_utc": base + pd.Timedelta(minutes=m),
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": px,
                    "volume": float(rng.uniform(100.0, 5000.0)),
                }
            )
    rng.shuffle(rows)
    df_raw = pd.DataFrame(rows)
    san = sanitize_and_dedupe_1m(df_raw)
    cls = classify_sessions_and_buckets(san, market=market)
    tfs = aggregate_intraday_timeframes(cls, market=market)

    # Pure-Python dict-bucket oracle for 5m bars
    rth_sorted = cls.loc[cls["session_type"] == 0].sort_values(
        ["ticker", "session_date", "timestamp_utc"]
    )
    buckets: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for rec in rth_sorted.to_dict("records"):
        key = (str(rec["ticker"]), str(rec["session_date"]), int(rec["rth_minute_idx"]) // 5)
        buckets.setdefault(key, []).append(rec)

    df5 = tfs["5m"]
    assert len(df5) == len(buckets)
    for rec5 in df5.to_dict("records"):
        key = (str(rec5["ticker"]), str(rec5["session_date"]), int(rec5["bar_idx"]))
        grp = buckets[key]
        assert math.isclose(float(rec5["open"]), float(grp[0]["open"]), rel_tol=1e-9)
        assert math.isclose(float(rec5["close"]), float(grp[-1]["close"]), rel_tol=1e-9)
        assert math.isclose(float(rec5["high"]), max(float(r["high"]) for r in grp), rel_tol=1e-9)
        assert math.isclose(float(rec5["low"]), min(float(r["low"]) for r in grp), rel_tol=1e-9)
        vol_sum = sum(float(r["volume"]) for r in grp)
        pv_sum = sum(
            ((float(r["high"]) + float(r["low"]) + float(r["close"])) / 3.0) * float(r["volume"])
            for r in grp
        )
        assert math.isclose(float(rec5["volume"]), vol_sum, rel_tol=1e-9)
        assert math.isclose(float(rec5["vwap"]), pv_sum / vol_sum, rel_tol=1e-9)
        assert int(rec5["n_bars_1m"]) == len(grp)

    # Pure-Python daily microstructure oracle check
    mic = compute_daily_intraday_microstructure(cls, df5)
    assert len(mic) == 2
    for mrow in mic.to_dict("records"):
        sym = str(mrow["ticker"])
        s_rth = rth_sorted.loc[rth_sorted["ticker"] == sym]
        s_ext = cls.loc[(cls["ticker"] == sym) & (cls["session_type"] != 0)]
        rth_v = float(s_rth["volume"].sum())
        ext_v = float(s_ext["volume"].sum())
        exp_ext_share = ext_v / (rth_v + ext_v) if (rth_v + ext_v) > 0 else 0.0
        assert math.isclose(
            float(mrow["ext_volume_share"]), exp_ext_share, rel_tol=1e-6, abs_tol=1e-6
        )
        exp_hl = math.log(float(s_rth["high"].max()) / float(s_rth["low"].min()))
        assert math.isclose(
            float(mrow["intraday_hl_log_range"]), exp_hl, rel_tol=1e-6, abs_tol=1e-6
        )


def test_diff_leave_one_out_spillover_vs_nested_loop_oracle() -> None:
    rng = np.random.default_rng(4242)
    tickers = [f"T{i}" for i in range(12)]
    sec_map = {
        t: ["technology_semis", "financials", "energy"][i % 3] for i, t in enumerate(tickers)
    }
    rows = []
    for dt in ("2023-01-03", "2023-01-04"):
        for t in tickers:
            rows.append(
                {
                    "ticker": t,
                    "effective_session_date": dt,
                    "sentiment": float(rng.uniform(-1.0, 1.0)),
                    "n_articles": int(rng.integers(1, 10)),
                    "n_reg_alerts": int(rng.integers(0, 3)),
                }
            )
    df = pd.DataFrame(rows)
    got = compute_leave_one_out_sector_spillover(df, sec_map)

    # Independent O(N^2) pure-Python oracle
    for idx, row in df.iterrows():
        s_i = sec_map[str(row["ticker"])]
        dt_i = str(row["effective_session_date"])
        peers = [
            r
            for j, r in df.iterrows()
            if j != idx
            and sec_map[str(r["ticker"])] == s_i
            and str(r["effective_session_date"]) == dt_i
        ]
        tot_n = sum(int(p["n_articles"]) for p in peers)
        tot_sw = sum(float(p["sentiment"]) * int(p["n_articles"]) for p in peers)
        tot_rg = sum(int(p["n_reg_alerts"]) for p in peers)
        exp_sent = (tot_sw / tot_n) if tot_n > 0 else 0.0
        assert int(got.loc[idx, "peer_news_count_1d"]) == tot_n
        assert int(got.loc[idx, "peer_reg_alert_1d"]) == tot_rg
        assert math.isclose(
            float(got.loc[idx, "peer_sent_1d"]), exp_sent, rel_tol=1e-5, abs_tol=1e-5
        )


@pytest.mark.parametrize("market", ["US", "CN"])
def test_diff_causal_session_calendar_vs_zoneinfo_oracle(market: str) -> None:
    # Edge dates: leap day, DST spring forward, DST fall back, Friday 15:59/16:00, Sat, Sun
    iso_cases = [
        "2020-02-28T21:00:00Z",  # Friday 16:00 EST -> leap weekend -> Monday 2020-03-02!
        "2020-02-29T12:00:00Z",  # Leap Saturday -> Monday 2020-03-02!
        "2023-03-10T20:59:00Z",  # Friday 15:59 EST (RTH)
        "2023-03-10T21:00:00Z",  # Friday 16:00 EST (Post -> Monday!)
        "2023-03-13T19:59:00Z",  # Monday 15:59 EDT (after spring forward)
        "2023-03-13T20:00:00Z",  # Monday 16:00 EDT (Post -> Tuesday!)
        "2023-11-06T20:59:00Z",  # Monday 15:59 EST (after fall back)
        "2023-11-06T21:00:00Z",  # Monday 16:00 EST (Post -> Tuesday!)
        "2023-06-16T06:59:00Z",  # Friday 14:59 CST (CN RTH)
        "2023-06-16T07:00:00Z",  # Friday 15:00 CST (CN Post -> Monday!)
    ]
    eff_s, bkt_s = assign_causal_effective_session(pd.Series(iso_cases), market=market)
    tz = ZoneInfo("America/New_York" if market == "US" else "Asia/Shanghai")
    close_m = 960 if market == "US" else 900

    for i, iso in enumerate(iso_cases):
        dt_loc = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(tz)
        wd = dt_loc.weekday()
        mins = dt_loc.hour * 60 + dt_loc.minute
        if wd >= 5:
            exp_bkt = "weekend"
            exp_d = dt_loc.date() + datetime.timedelta(days=(7 - wd))
        elif mins < 570:
            exp_bkt = "pre"
            exp_d = dt_loc.date()
        elif mins < close_m:
            exp_bkt = "rth"
            exp_d = dt_loc.date()
        else:
            exp_bkt = "post"
            exp_d = dt_loc.date() + datetime.timedelta(days=(3 if wd == 4 else 1))
        assert str(bkt_s.iloc[i]) == exp_bkt
        assert str(eff_s.iloc[i]) == exp_d.isoformat()


def test_diff_eager_vs_lazy_continuous_splits_and_three_bundle_layouts(tmp_path: Path) -> None:
    # Verify bit-exact equivalence across all 3 directory layouts supported by bundle loader
    t_len, n_a = 6, 16
    for layout_idx, sub in enumerate(
        ("flat/US", "nested/US/matriz_entrenamiento", "direct/matriz_entrenamiento")
    ):
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(123)
        np.save(d / "charts_v8_features.npy", rng.normal(size=(t_len, n_a, 16)).astype(np.float32))
        np.save(
            d / "fundamentals_v8_features.npy", rng.normal(size=(t_len, n_a, 12)).astype(np.float32)
        )
        np.save(d / "news_v8_features.npy", rng.normal(size=(t_len, n_a, 8)).astype(np.float32))
        np.save(d / "macro_v8_regime_features.npy", rng.normal(size=(t_len, 44)).astype(np.float32))
        np.save(d / "modality_observed_masks_v8.npy", np.ones((t_len, n_a, 5), dtype=np.uint8))
        np.save(d / "fundamental_staleness_days_v8.npy", np.zeros((t_len, n_a), dtype=np.float32))
        np.savez(
            d / "universe_index_US.npz",
            session_epochs=np.arange(10959, 10959 + t_len, dtype=np.int32),
            session_dates=np.array([f"2000-01-{3 + i:02d}" for i in range(t_len)]),
            tickers=np.array([f"S{i:02d}" for i in range(n_a)]),
        )
        man = {
            "schema_version": "master_multimodal_v10_sota_v1",
            "market": "US",
            "dataset_sha256": "deadbeef",
            "max_epoch_day": 10959 + t_len - 1,
            "max_date": f"2000-01-{3 + t_len - 1:02d}",
            "t_sessions": t_len,
            "n_assets": n_a,
            "gates_passed": True,
            "duplicate_column_name_count": 0,
            "chart_feature_names": [f"c{i}" for i in range(16)],
            "fundamental_feature_names": [f"f{i}" for i in range(12)],
            "news_feature_names": [f"n{i}" for i in range(8)],
            "macro_regime_feature_names": [f"m{i}" for i in range(44)],
            "files": {
                "charts_v8": "charts_v8_features.npy",
                "fundamentals_v8": "fundamentals_v8_features.npy",
                "news_v8": "news_v8_features.npy",
                "macro_v8_regime": "macro_v8_regime_features.npy",
                "modality_observed_masks": "modality_observed_masks_v8.npy",
                "fundamental_staleness_days": "fundamental_staleness_days_v8.npy",
                "universe_index": "universe_index_US.npz",
            },
        }
        (d / "master_v8_manifest_US.json").write_text(json.dumps(man), encoding="utf-8")
        root_arg = tmp_path / (
            "flat" if layout_idx == 0 else ("nested" if layout_idx == 1 else "direct")
        )
        b = load_master_multimodal_v8_bundle(root_arg, market="US")
        if layout_idx == 0:
            ref_charts = np.array(b["charts_v8"])
        else:
            np.testing.assert_array_equal(np.array(b["charts_v8"]), ref_charts)

    # Differential eager list vs lazy ChainedContinuousSessionSequence
    class _LazyBox:
        def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
            return self._items[i]

    def _mk_sess(day_i: int) -> dict[str, torch.Tensor]:
        return {
            "day_int": torch.tensor(day_i, dtype=torch.int64),
            "asset_ids": torch.arange(20, dtype=torch.int64),
            "prices": torch.zeros((20, 7)),
            "fundamentals": torch.zeros((20, 4)),
            "macro": torch.zeros((20, 4)),
            "news": torch.zeros((20, 2)),
            "charts": torch.zeros((20, 2)),
            "physics_v4": torch.zeros((20, 32)),
            "high_snr_context": torch.zeros((20, 8)),
            "context": torch.zeros((20, 8)),
            "exposures": torch.zeros((20, 4)),
            "rmt_loadings": torch.zeros((20, 5)),
            "modality_mask": torch.ones((20, 5), dtype=torch.bool),
            "modality_age": torch.ones((20, 5)),
            "realized_vol": torch.full((20,), 0.02),
            "adv_usd": torch.full((20,), 1e7),
            "target_returns": torch.zeros((20, 6)),
        }

    mod_items = [_mk_sess(10959 + i) for i in range(4)]
    pre_pt = tmp_path / "pre.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {
                    "date": f"1999-12-{25 + i:02d}",
                    "day_int": 10950 + i,
                    "assets": [f"T{j}" for j in range(20)],
                    "x": torch.randn(20, 19),
                    "y": torch.randn(20) * 0.01,
                }
                for i in range(4)
            ],
        },
        pre_pt,
    )
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 4,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 32,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    sp_eager = prepend_continuous_century_to_splits(
        {"train": list(mod_items), "dims": dims, "tickers": [f"T{j}" for j in range(20)]},
        pre_pt,
        market="US",
    )
    sp_lazy = prepend_continuous_century_to_splits(
        {"train": _LazyBox(mod_items), "dims": dims, "tickers": [f"T{j}" for j in range(20)]},
        pre_pt,
        market="US",
    )
    assert isinstance(sp_lazy["train"], ChainedContinuousSessionSequence)
    assert len(sp_eager["train"]) == len(sp_lazy["train"]) == 8
    for i in range(8):
        for k in sp_eager["train"][i]:
            assert torch.equal(sp_eager["train"][i][k], sp_lazy["train"][i][k])

"""Adversarial Fuzz & Hostile Boundary Torture Suite for Master v10 Stack."""

from __future__ import annotations

import json
import random
import string
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mars_titan.data.century_multimodal_harvester_v10 import parse_kenneth_french_csv_text
from mars_titan.data.dual_complete_datasets_v10 import (
    ChainedContinuousSessionSequence,
    prepend_continuous_century_to_splits,
)
from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    score_financial_headline_cn,
    score_financial_headline_en,
)
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    CANONICAL_SECTORS,
    classify_headline_multilevel,
    compute_leave_one_out_sector_spillover,
    map_cn_industry_to_sector,
    map_us_sic_to_sector,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import (
    causal_cross_sectional_zscore_2d,
    causal_expanding_zscore_1d,
    compute_causal_sector_policy_betas,
    smooth_bound_fp32,
)
from mars_titan.data.multiframe_market_harvester_v10 import (
    aggregate_intraday_timeframes,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    sanitize_and_dedupe_1m,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    SealedHoldoutViolationError,
    load_master_multimodal_v8_bundle,
)


def test_fuzz_unicode_redos_and_hostile_strings_never_crash() -> None:
    rng = random.Random(20261127)
    hostile_samples = [
        "",
        "   \t\n\r\x00\x01\x1f  ",
        "a" * 50_000,  # ReDoS stress
        "earnings " * 4000 + "sec " * 2000,
        "🚀📈💥 央行降准降息 半导体芯片 业绩预增 立案调查 退市风险",
        "\u202e\u200b\ufeffnull\x00byte' OR 1=1;--",
        "None",
        "NaN",
        "0000",
        "999999999",
    ]
    alphabet = string.printable + "中文测试股票银行医药科技能源军工\x00\u200b🔥"
    for _ in range(300):
        ln = rng.randint(0, 120)
        hostile_samples.append("".join(rng.choice(alphabet) for _ in range(ln)))

    valid_sec = set(CANONICAL_SECTORS)
    for s in hostile_samples:
        cls = classify_headline_multilevel(s)
        assert isinstance(cls["events"], list)
        assert -1.0 <= score_financial_headline_en(s) <= 1.0
        assert -1.0 <= score_financial_headline_cn(s) <= 1.0
        sec_us, _ = map_us_sic_to_sector(s[:6], sic_desc=s[:30], entity_class=s[:10], name=s[:30])
        sec_cn, _ = map_cn_industry_to_sector(em2016=s[:20], csrc=s[:20])
        assert sec_us in valid_sec
        assert sec_cn in valid_sec


def test_fuzz_numeric_pathologies_and_empty_inputs() -> None:
    pathological = [
        np.array([], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([np.nan, np.inf, -np.inf, 1e38, -1e38, 1e-40, -1e-40], dtype=np.float64),
        np.full(50, 42.0, dtype=np.float64),  # zero variance
        np.full(50, np.nan, dtype=np.float64),
    ]
    for arr in pathological:
        sb = smooth_bound_fp32(arr, limit=8.0)
        assert np.all(np.isfinite(sb))
        z = causal_expanding_zscore_1d(arr, min_obs=5, limit=8.0)
        assert np.all(np.isfinite(z))
        assert len(z) == len(arr)

    # Constant / NaN 2D matrices & <3 observed assets
    for n_obs in (0, 1, 2, 3):
        mat = np.full((5, 5), 10.0, dtype=np.float32)
        mat[:, 0] = np.nan
        mat[:, 1] = np.inf
        mask = np.zeros((5, 5), dtype=bool)
        mask[:, :n_obs] = True
        out = causal_cross_sectional_zscore_2d(mat, mask, limit=8.0)
        assert np.all(np.isfinite(out))
        if n_obs < 3:
            assert np.all(out == 0.0)

    # Zero-variance policy shocks -> zero NaN betas
    ret = np.zeros((40, 3), dtype=np.float64)
    pol = np.zeros((40, 2), dtype=np.float64)
    betas = compute_causal_sector_policy_betas(ret, pol, window=20, min_obs=5)
    assert np.all(betas == 0.0)

    # Malformed timestamps & empty DataFrames
    eff, bkt = assign_causal_effective_session(
        pd.Series(["not-a-date", None, "", "2023-05-01T21:00:00Z"]), "US"
    )
    assert eff.iloc[0] == "" and bkt.iloc[0] == "unknown"
    assert eff.iloc[1] == "" and bkt.iloc[1] == "unknown"
    assert eff.iloc[3] == "2023-05-02" and bkt.iloc[3] == "post"

    # Empty LOO + missing columns guard
    empty_loo = compute_leave_one_out_sector_spillover(
        pd.DataFrame(columns=["ticker", "effective_session_date", "sentiment", "n_articles"]),
        {},
    )
    assert empty_loo.empty
    with pytest.raises(ValueError, match="Missing columns"):
        compute_leave_one_out_sector_spillover(pd.DataFrame({"ticker": ["A"]}), {})

    # Corrupt OHLC bars (negative prices, zero prices, high < low, duplicates) sanitized cleanly!
    bad_1m = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "A", "A"],
            "timestamp_utc": [
                "2023-06-01T13:30:00Z",
                "2023-06-01T13:30:00Z",  # duplicate!
                "2023-06-01T13:31:00Z",
                "2023-06-01T13:32:00Z",
                "2023-06-01T13:33:00Z",
            ],
            "open": [10.0, 10.0, -5.0, 0.0, 12.0],
            "high": [11.0, 11.0, 2.0, 1.0, 9.0],  # row 4 has high < low!
            "low": [9.5, 9.5, -6.0, 0.0, 11.0],
            "close": [10.5, 10.5, -4.0, 0.0, 10.0],
            "volume": [100.0, 100.0, 50.0, 50.0, -20.0],
        }
    )
    san = sanitize_and_dedupe_1m(bad_1m)
    # Zero-synthetic strictness: <=0 prices, high<low, negative vol & duplicates ALL rejected!
    assert len(san) == 1
    assert (san["high"] >= np.maximum(san["open"], san["close"])).all()
    assert (san["low"] <= np.minimum(san["open"], san["close"])).all()
    assert (san["volume"] >= 0.0).all()

    cls = classify_sessions_and_buckets(san, market="US")
    tfs = aggregate_intraday_timeframes(cls, market="US")
    mic = compute_daily_intraday_microstructure(cls, tfs["5m"])
    assert len(mic) == 1
    with pytest.raises(ValueError, match="Unsupported market"):
        classify_sessions_and_buckets(san, market="EU")

    # Malformed Kenneth French CSV text must not crash
    assert parse_kenneth_french_csv_text("").empty
    assert parse_kenneth_french_csv_text("garbage\n1,2,3\nfoo,bar").empty


def test_adversarial_seal_fm8_dtype_and_boundary_poison_fail_closed(tmp_path: Path) -> None:
    def _build_bundle(
        name: str,
        *,
        market: str = "US",
        max_epoch_day: int = 19722,
        max_date: str = "2023-12-31",
        gates_passed: bool = True,
        dup_cnt: int = 0,
        dtype: object = np.float32,
        cont_ext: str | None = None,
    ) -> Path:
        root = tmp_path / name
        d = root / market / "matriz_entrenamiento"
        d.mkdir(parents=True, exist_ok=True)
        t_len, n_a = 4, 8
        np.save(d / "charts_v8_features.npy", np.zeros((t_len, n_a, 16), dtype=dtype))
        np.save(d / "fundamentals_v8_features.npy", np.zeros((t_len, n_a, 12), dtype=np.float32))
        np.save(d / "news_v8_features.npy", np.zeros((t_len, n_a, 8), dtype=np.float32))
        np.save(d / "macro_v8_regime_features.npy", np.zeros((t_len, 44), dtype=np.float32))
        np.save(d / "modality_observed_masks_v8.npy", np.ones((t_len, n_a, 5), dtype=np.uint8))
        np.save(d / "fundamental_staleness_days_v8.npy", np.zeros((t_len, n_a), dtype=np.float32))
        np.savez(
            d / f"universe_index_{market}.npz",
            session_epochs=np.arange(max_epoch_day - t_len + 1, max_epoch_day + 1, dtype=np.int32),
            session_dates=np.array([max_date] * t_len),
            tickers=np.array([f"S{i}" for i in range(n_a)]),
        )
        man = {
            "schema_version": "master_multimodal_v10_sota_v1",
            "market": market,
            "dataset_sha256": "abc123",
            "max_epoch_day": max_epoch_day,
            "max_date": max_date,
            "t_sessions": t_len,
            "n_assets": n_a,
            "gates_passed": gates_passed,
            "duplicate_column_name_count": dup_cnt,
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
                "universe_index": f"universe_index_{market}.npz",
            },
        }
        if cont_ext is not None:
            man["continuous_century_extension"] = cont_ext
        (d / f"master_v8_manifest_{market}.json").write_text(json.dumps(man), encoding="utf-8")
        return root

    # Exact valid boundary: 2023-12-31 (epoch day 19722) MUST PASS!
    ok_root = _build_bundle("ok_2023", max_epoch_day=19722, max_date="2023-12-31")
    assert load_master_multimodal_v8_bundle(ok_root, market="US")["dataset_sha256"] == "abc123"

    # Exact forbidden boundary: 2024-01-01 (epoch day 19723) MUST FAIL CLOSED!
    bad_2024 = _build_bundle("bad_2024", max_epoch_day=19723, max_date="2024-01-01")
    with pytest.raises(SealedHoldoutViolationError):
        load_master_multimodal_v8_bundle(bad_2024, market="US")

    # FM-8 market swap MUST FAIL CLOSED!
    with pytest.raises((ValueError, FileNotFoundError)):
        load_master_multimodal_v8_bundle(ok_root, market="CN")

    # gates_passed=False MUST FAIL CLOSED!
    bad_gate = _build_bundle("bad_gate", gates_passed=False)
    with pytest.raises(RuntimeError, match="failed prefit gates"):
        load_master_multimodal_v8_bundle(bad_gate, market="US")

    # duplicate_column_name_count=1 MUST FAIL CLOSED!
    bad_dup = _build_bundle("bad_dup", dup_cnt=1)
    with pytest.raises(ValueError, match="anti-duplication"):
        load_master_multimodal_v8_bundle(bad_dup, market="US")

    # Wrong dtype (float64 instead of float32) MUST FAIL CLOSED!
    bad_dt = _build_bundle("bad_dt", dtype=np.float64)
    with pytest.raises(ValueError, match="dtype must be"):
        load_master_multimodal_v8_bundle(bad_dt, market="US")

    # Missing declared continuous_century_extension MUST FAIL CLOSED!
    bad_ext = _build_bundle("bad_ext", cont_ext="missing_file.pt")
    with pytest.raises(FileNotFoundError, match="Continuous century extension missing"):
        load_master_multimodal_v8_bundle(bad_ext, market="US")

    # Out-of-bounds indexing on ChainedContinuousSessionSequence
    ch = ChainedContinuousSessionSequence(
        [{"day_int": torch.tensor(1)}], [{"day_int": torch.tensor(2)}]
    )
    with pytest.raises(IndexError):
        _ = ch[2]
    with pytest.raises(IndexError):
        _ = ch[-3]

    # Exact asset-count boundary in prepend_continuous_century_to_splits (<16 skipped, >=16 kept)
    # and exact CN cut boundary (2006-01-01 rejected!)
    cn_leak = tmp_path / "cn_leak.pt"
    torch.save(
        {
            "market": "CN",
            "sessions": [{"date": "2006-01-01", "x": torch.randn(20, 19), "y": torch.randn(20)}],
        },
        cn_leak,
    )
    dummy_sp = {
        "train": [
            {"day_int": torch.tensor(13150), "modality_mask": torch.ones((20, 5), dtype=torch.bool)}
        ],
        "dims": {
            "prices_dim": 7,
            "fundamentals_dim": 4,
            "macro_dim": 4,
            "news_dim": 2,
            "charts_dim": 2,
            "physics_dim": 32,
            "context_dim": 8,
            "exposures_dim": 4,
            "rmt_dim": 5,
        },
    }
    with pytest.raises(ValueError, match="Century temporal leak"):
        prepend_continuous_century_to_splits(dummy_sp, cn_leak, market="CN")

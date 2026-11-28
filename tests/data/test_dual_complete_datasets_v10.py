"""Offline unit tests for Dual Complete Datasets v10 & Unbroken Continuous 1926-2023 Training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.dual_complete_datasets_v10 import (
    build_two_complete_datasets_v10,
    prepend_continuous_century_to_splits,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import load_master_multimodal_v8_bundle


def _make_tiny_v10_dir(root: Path, mkt: str) -> None:
    d = root / mkt
    d.mkdir(parents=True, exist_ok=True)
    t_len, n_a = 8, 20
    np.save(d / "charts_v8_features.npy", np.zeros((t_len, n_a, 16), dtype=np.float32))
    np.save(d / "fundamentals_v8_features.npy", np.zeros((t_len, n_a, 12), dtype=np.float32))
    np.save(d / "news_v8_features.npy", np.zeros((t_len, n_a, 8), dtype=np.float32))
    np.save(d / "macro_v8_regime_features.npy", np.zeros((t_len, 44), dtype=np.float32))
    np.save(d / "modality_observed_masks_v8.npy", np.ones((t_len, n_a, 5), dtype=np.uint8))
    np.save(d / "fundamental_staleness_days_v8.npy", np.zeros((t_len, n_a), dtype=np.float32))
    np.save(d / "daily_v9_regime_features.npy", np.zeros((t_len, 12), dtype=np.float32))
    np.save(d / "daily_v9_asset_features.npy", np.zeros((t_len, n_a, 10), dtype=np.float32))
    np.savez(
        d / f"universe_index_{mkt}.npz",
        session_epochs=np.arange(10959, 10959 + t_len, dtype=np.int32),
        session_dates=np.array([f"2000-01-{3 + i:02d}" for i in range(t_len)]),
        tickers=np.array([f"T{i:03d}" for i in range(n_a)]),
    )
    (d / f"feature_taxonomy_v10_{mkt}.json").write_text("[]", encoding="utf-8")
    man = {
        "schema_version": "master_multimodal_v10_sota_v1",
        "market": mkt,
        "dataset_sha256": f"sha_{mkt}_v10",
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
        "daily_v9_regime_feature_names": [f"r{i}" for i in range(12)],
        "daily_v9_asset_feature_names": [f"a{i}" for i in range(10)],
        "daily_v9_regime_n_features": 12,
        "daily_v9_asset_n_features": 10,
        "files": {
            "charts_v8": "charts_v8_features.npy",
            "fundamentals_v8": "fundamentals_v8_features.npy",
            "news_v8": "news_v8_features.npy",
            "macro_v8_regime": "macro_v8_regime_features.npy",
            "modality_observed_masks": "modality_observed_masks_v8.npy",
            "fundamental_staleness_days": "fundamental_staleness_days_v8.npy",
            "universe_index": f"universe_index_{mkt}.npz",
            "daily_v9_regime": "daily_v9_regime_features.npy",
            "daily_v9_asset": "daily_v9_asset_features.npy",
        },
    }
    (d / f"master_v8_manifest_{mkt}.json").write_text(json.dumps(man), encoding="utf-8")


def test_dual_datasets_packaging_and_unbroken_continuous_loader(tmp_path: Path) -> None:
    v10_dir = tmp_path / "v10"
    cent_dir = tmp_path / "century"
    lake_dir = tmp_path / "lake"
    out_mod = tmp_path / "dataset_v10_moderno_2000_2023"
    out_cont = tmp_path / "dataset_v10_continuo_1926_2023"
    cent_dir.mkdir(parents=True)
    (lake_dir / "hierarchical_news_sector" / "sector_taxonomy").mkdir(parents=True)
    _make_tiny_v10_dir(v10_dir, "US")

    # Pre-2000 continuous sessions including shared ticker T000..T019 crossing 1999 -> 2000!
    pre_sessions = [
        {
            "date": f"1999-12-{20 + i:02d}",
            "day_int": 10945 + i,
            "assets": [f"T{j:03d}" for j in range(20)],
            "x": torch.randn(20, 19),
            "y": torch.randn(20) * 0.01,
        }
        for i in range(6)
    ]
    torch.save(
        {"market": "US", "cut_date": "2000-01-01", "sessions": pre_sessions},
        cent_dir / "century_pre2000_sessions_US.pt",
    )

    rep = build_two_complete_datasets_v10(
        v10_dir=v10_dir,
        century_dir=cent_dir,
        lake_dir=lake_dir,
        out_modern_dir=out_mod,
        out_continuous_dir=out_cont,
        markets=("US",),
    )
    assert (out_mod / "US" / "precios_multiresolucion").is_dir()
    assert (out_mod / "US" / "fundamentales").is_dir()
    assert (out_mod / "US" / "noticias_y_politica").is_dir()
    assert (out_mod / "US" / "graficos_velas").is_dir()
    assert (out_mod / "US" / "macro_y_sectores").is_dir()
    assert (out_mod / "US" / "datos_extras").is_dir()
    assert (out_mod / "US" / "matriz_entrenamiento").is_dir()
    assert "US" in rep["dataset_2_continuo_1926_2023"]["markets"]

    # Both datasets auto-load directly via load_master_multimodal_v8_bundle!
    b_mod = load_master_multimodal_v8_bundle(out_mod, market="US")
    b_cont = load_master_multimodal_v8_bundle(out_cont, market="US")
    assert b_mod["continuous_century_extension_path"] is None
    assert b_cont["continuous_century_extension_path"] is not None

    # Verify unbroken continuous splicing & canonical asset_id preservation across 1999 -> 2000
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=6, n_val=3, n_cal=3, n_eval=4, n_assets=20, seed=42
    )
    sp["tickers"] = [f"T{j:03d}" for j in range(20)]
    sp = s6.attach_master_v8_to_splits(sp, out_cont, market="US")
    assert sp["continuous_century_prepended"] == 6
    assert len(sp["train"]) == 12
    # Monotonic strictly increasing day_int with ZERO cut & exact matching asset_ids!
    days = [int(s["day_int"].item()) for s in sp["train"]]
    assert days == sorted(days)
    assert torch.equal(sp["train"][5]["asset_ids"], torch.arange(20, dtype=torch.int64))
    assert not bool(
        sp["train"][0]["modality_mask"][:, 1].any()
    )  # fundamentals honestly False pre-2000

    # Fail-closed guard against >= 2000-01-01 leak in pre-2000 extension
    leak_pt = tmp_path / "leak.pt"
    torch.save(
        {
            "market": "US",
            "sessions": pre_sessions
            + [{"date": "2000-01-03", "x": torch.randn(20, 19), "y": torch.randn(20)}],
        },
        leak_pt,
    )
    with pytest.raises(ValueError, match="Century temporal leak"):
        prepend_continuous_century_to_splits(sp, leak_pt, market="US")


def test_max_assets_per_session_retains_all_modern_and_deterministic_delisted(
    tmp_path: Path,
) -> None:
    """VRAM cap keeps 100% of continuing modern tickers + deterministic delisted set."""
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=10, seed=7
    )
    sp["tickers"] = [f"MOD{j:02d}" for j in range(10)]
    all_assets = [f"DEL{k:03d}" for k in range(30)] + sp["tickers"]
    pt_p = tmp_path / "cent_big.pt"
    torch.save(
        {
            "market": "US",
            "cut_date": "2000-01-01",
            "sessions": [
                {
                    "date": f"1999-12-{20 + i:02d}",
                    "day_int": 10945 + i,
                    "assets": all_assets,
                    "x": torch.randn(len(all_assets), 19),
                    "y": torch.randn(len(all_assets)) * 0.01,
                }
                for i in range(3)
            ],
        },
        pt_p,
    )
    out = prepend_continuous_century_to_splits(
        sp, pt_p, market="US", max_pre_sessions=10, max_assets_per_session=20
    )
    assert out["continuous_century_prepended"] == 3
    for i in range(3):
        aids = out["train"][i]["asset_ids"]
        assert aids.shape == (20,)
        # All 10 modern canonical IDs (0..9) MUST be retained across 1999 -> 2000!
        aid_set = set(aids.tolist())
        assert set(range(10)).issubset(aid_set)
    # Exact same deterministic delisted IDs retained across consecutive days
    assert torch.equal(out["train"][0]["asset_ids"], out["train"][1]["asset_ids"])

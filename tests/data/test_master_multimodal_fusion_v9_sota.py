"""Hermetic offline unit & integration tests for Wave-9D Master v9 Complete Equitable + Daily.

Tests verify without network or disk dependencies:
  1. Backward compatibility: frozen Master v8.0 bundles still load & attach cleanly via
     `load_master_multimodal_v8_bundle`, `attach_master_v8_to_splits`,
     `LazyMemmapSessionSequence`, and `verify_master_v8_dir`.
  2. Seamless Master v9 loading: optional `daily_v9_regime_features.npy` and
     `daily_v9_asset_features.npy` load, fuse into `physics_v4`, increment `physics_dim`,
     and hash into `compute_shared_dataset_fingerprint` (distinct from v8.0!).
  3. Fail-closed safety gates: missing declared `daily_v9_*` tensor, invalid `schema_version`,
     `>= 2024` (`epoch_day >= 19723`), FM-8 cross-market mismatch, and `--innovations-off`
     stripping all fail closed or strip cleanly.
  4. Split-invariant daily dynamic PIT valuation: injecting a retroactive 10:1 stock split
     (dividing historical `close` by 10 and multiplying `volume` by 10) yields identical
     split-invariant dynamic valuation signals (0.0 split-adjustment lookahead!).
  5. Global train-only anti-duplication & pruning: synthetic duplicate names, exact tensor
     clones, collinear `|r| >= 0.85` candidates, non-finite candidates, and non-stationary
     random-walk ADF failures are automatically pruned while orthogonal stationary daily
     candidates are kept (`max_global_abs_corr < 0.85`, `0` duplicates).
  6. Bit-exact `0.0` causality & `0.0` online==batch parity across ALL 5 modalities +
     `daily_v9` via end-to-end `--synthetic` CLI execution for both US and CN!
  7. Colab orchestrator `build_master_v9_command_for_node` FM-8 isolation + zero hardcoded
     user/scratch paths in committed Wave-9D code & notebooks.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.data.master_multimodal_fusion_v9_sota import (
    CHART_V9_DIM,
    CHART_V9_NAMES,
    FUNDAMENTAL_V9_DIM,
    FUNDAMENTAL_V9_NAMES,
    MACRO_V9_REGIME_DIM,
    MACRO_V9_REGIME_NAMES,
    MASTER_V9_SCHEMA_VERSION,
    NEWS_V9_DIM,
    NEWS_V9_NAMES,
    compute_split_invariant_dynamic_pit_valuation,
    run_master_v9_global_dedup_and_prefit_gate,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    MASTER_V8_SCHEMA_VERSION,
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    load_master_multimodal_v8_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_d3_fixture(
    root: Path,
    *,
    market: str,
    session_dates: list[str],
    session_epochs: np.ndarray,
    tickers: list[str],
) -> Path:
    """Create a minimal pre-2024 D3+NoisePurity memmap fixture aligned to a Master bundle."""
    d3_dir = root / "d3" / market
    d3_dir.mkdir(parents=True, exist_ok=True)
    t_len, n_a = len(session_dates), len(tickers)
    rng = np.random.default_rng(77 if market == "US" else 88)

    d3_names = [
        "ret_overnight_1d",
        "ret_intraday_1d",
        "downside_semivol_ratio_63",
        "dvol_cv_21",
        "rmt_idio_rev_1d",
        "fund_val_vs_mom_spread",
        "news_vs_overnight_div",
        "chart_vs_ret21_div",
    ] + [f"d3_extra_{i}" for i in range(25)]
    assert len(d3_names) == 33
    d3_arr = rng.normal(0.0, 0.01, size=(t_len, n_a, 33)).astype(np.float32)
    np_arr = rng.normal(0.0, 0.5, size=(t_len, n_a, 16)).astype(np.float32)
    tgt_arr = rng.normal(0.0, 0.01, size=(t_len, n_a)).astype(np.float32)

    d3_file = f"enriched_v2_full_{market}_fp32.npy"
    np_file = f"noise_purity_v2_{market}_fp32.npy"
    tgt_file = f"targets_1d_{market}_fp32.npy"
    idx_file = f"universe_index_{market}.npz"

    np.save(d3_dir / d3_file, d3_arr)
    np.save(d3_dir / np_file, np_arr)
    np.save(d3_dir / tgt_file, tgt_arr)
    np.savez(
        d3_dir / idx_file,
        session_dates=np.asarray(session_dates, dtype="U10"),
        session_epochs=np.asarray(session_epochs, dtype=np.int32),
        tickers=np.asarray(tickers, dtype="U32"),
        market=np.asarray(market, dtype="U4"),
    )
    manifest = {
        "schema_version": "d3_noise_purity_v2",
        "market": market,
        "n_sessions": t_len,
        "n_assets": n_a,
        "max_epoch_day": int(np.max(session_epochs)),
        "max_date": session_dates[-1],
        "memmap_file": d3_file,
        "noise_purity_enabled": True,
        "noise_purity_memmap_file": np_file,
        "targets_memmap_file": tgt_file,
        "universe_index_file": idx_file,
        "feature_names": d3_names,
        "noise_purity_feature_names": [f"np_{i}" for i in range(16)],
        "dataset_sha256": ("a" if market == "US" else "b") * 64,
        "gates_passed": True,
    }
    man_path = d3_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return man_path


def test_split_invariant_dynamic_pit_valuation_zero_split_lookahead() -> None:
    """Retroactive 10:1 backward stock split MUST produce bit-identical dynamic PIT valuation."""
    rng = np.random.default_rng(123)
    t_len, n_a = 180, 12
    log_c = np.cumsum(rng.normal(0.0005, 0.015, size=(t_len, n_a)), axis=0) + np.log(100.0)
    close = np.exp(log_c).astype(np.float32)
    volume = np.exp(rng.normal(14.0, 0.4, size=(t_len, n_a))).astype(np.float32)
    real_obs = np.zeros((t_len, n_a), dtype=bool)
    real_obs[30:, :] = True
    is_filing = np.zeros((t_len, n_a), dtype=bool)
    is_filing[30::63, :] = True
    staleness = np.full((t_len, n_a), -1.0, dtype=np.float32)
    for t_i in range(30, t_len):
        staleness[t_i, :] = float((t_i - 30) % 63)

    assets = np.full((t_len, n_a), 5e9, dtype=np.float64)
    equity = np.full((t_len, n_a), 2e9, dtype=np.float64)
    net_inc = np.full((t_len, n_a), 2.5e8, dtype=np.float64)

    base = compute_split_invariant_dynamic_pit_valuation(
        close=close,
        volume=volume,
        real_obs=real_obs,
        staleness_days=staleness,
        is_filing_day=is_filing,
        assets=assets,
        equity=equity,
        net_income=net_inc,
    )

    # Apply a retroactive 10:1 split on asset 0 & 25:1 split on asset 1 across all history
    close_sp = close.copy()
    vol_sp = volume.copy()
    close_sp[:, 0] = (close[:, 0].astype(np.float64) / 10.0).astype(np.float32)
    vol_sp[:, 0] = (volume[:, 0].astype(np.float64) * 10.0).astype(np.float32)
    close_sp[:, 1] = (close[:, 1].astype(np.float64) / 25.0).astype(np.float32)
    vol_sp[:, 1] = (volume[:, 1].astype(np.float64) * 25.0).astype(np.float32)

    split_res = compute_split_invariant_dynamic_pit_valuation(
        close=close_sp,
        volume=vol_sp,
        real_obs=real_obs,
        staleness_days=staleness,
        is_filing_day=is_filing,
        assets=assets,
        equity=equity,
        net_income=net_inc,
    )

    for k in (
        "dyn_log_mktcap",
        "dyn_book_to_price",
        "dyn_earnings_to_price",
        "price_drift_since_filing",
    ):
        assert np.array_equal(np.isfinite(base[k]), np.isfinite(split_res[k]))
        fin = np.isfinite(base[k]) & real_obs
        assert bool(fin.any()), f"No finite observed cells in {k}"
        diff = float(np.max(np.abs(base[k][fin] - split_res[k][fin])))
        assert diff < 1e-4, f"Split lookahead detected in {k}: max_abs_diff={diff}"

    # Verify daily dynamism between filings (day 45 != day 35 when price moved)
    assert not np.allclose(base["dyn_book_to_price"][35], base["dyn_book_to_price"][45])


def test_global_dedup_prunes_duplicates_collinear_and_nonstationary() -> None:
    """Global train-only gate auto-prunes duplicates, |r|>=0.85, non-finite & random walks."""
    rng = np.random.default_rng(2026)
    t_len, n_a = 320, 24
    charts = rng.normal(0.0, 0.8, size=(t_len, n_a, CHART_V9_DIM)).astype(np.float32)
    funds = rng.normal(0.0, 0.8, size=(t_len, n_a, FUNDAMENTAL_V9_DIM)).astype(np.float32)
    news = rng.normal(0.0, 0.8, size=(t_len, n_a, NEWS_V9_DIM)).astype(np.float32)
    macro = rng.normal(0.0, 0.8, size=(t_len, MACRO_V9_REGIME_DIM)).astype(np.float32)
    close = np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_len, n_a)), axis=0) + 4.0).astype(
        np.float32
    )
    targets = rng.normal(0.0, 0.01, size=(t_len, n_a)).astype(np.float32)

    # Candidate daily regime signals: 1 clean orthogonal + 4 bad ones to auto-prune!
    good_reg = rng.normal(0.0, 1.0, size=(t_len,)).astype(np.float32)
    collinear_reg = (macro[:, 0] * 0.99 + rng.normal(0.0, 0.05, size=(t_len,))).astype(np.float32)
    dup_hash_reg = macro[:, 1].copy()
    nonstat_reg = np.cumsum(rng.normal(0.05, 0.5, size=(t_len,))).astype(np.float32)
    nonfin_reg = rng.normal(0.0, 1.0, size=(t_len,)).astype(np.float32)
    nonfin_reg[10] = np.nan

    daily_reg_cands = {
        "us_d9_clean_ortho_reg": good_reg,
        MACRO_V9_REGIME_NAMES[0]: rng.normal(0.0, 1.0, size=(t_len,)).astype(np.float32),
        "us_d9_collinear_reg": collinear_reg,
        "us_d9_dup_hash_reg": dup_hash_reg,
        "us_d9_nonstat_rw_reg": nonstat_reg,
        "us_d9_nonfin_reg": nonfin_reg,
    }

    # Candidate daily asset signals: 1 clean orthogonal + collinear peer + duplicate core name
    good_ass = rng.normal(0.0, 1.0, size=(t_len, n_a)).astype(np.float32)
    collinear_ass = (
        charts[:, :, 0] * 0.98 + rng.normal(0.0, 0.05, size=(t_len, n_a))
    ).astype(np.float32)
    peer_clone_ass = (
        good_ass * 0.97 + rng.normal(0.0, 0.05, size=(t_len, n_a))
    ).astype(np.float32)

    daily_ass_cands = {
        "us_d9_clean_ortho_ass": good_ass,
        "us_d9_collinear_vs_core": collinear_ass,
        "us_d9_peer_clone_ass": peer_clone_ass,
        CHART_V9_NAMES[0]: rng.normal(0.0, 1.0, size=(t_len, n_a)).astype(np.float32),
    }

    res = run_master_v9_global_dedup_and_prefit_gate(
        market="US",
        charts_v9=charts,
        fundamentals_v9=funds,
        news_v9=news,
        macro_v9_regime=macro,
        daily_regime_candidates=daily_reg_cands,
        daily_asset_candidates=daily_ass_cands,
        close=close,
        targets=targets,
        causality_max_abs_diff=0.0,
        online_vs_batch_max_abs_diff=0.0,
    )
    rep = res["gate_report"]
    assert rep["gates_passed"] is True
    assert rep["duplicate_column_name_count"] == 0
    assert rep["duplicate_tensor_hash_count"] == 0
    assert rep["max_global_abs_corr"] < 0.85
    assert res["daily_v9_regime_names"] == ("us_d9_clean_ortho_reg",)
    assert res["daily_v9_asset_names"] == ("us_d9_clean_ortho_ass",)
    assert rep["daily_v9_regime_dedup_ledger"]["us_d9_collinear_reg"]["status"] == "DROPPED"
    assert rep["daily_v9_regime_dedup_ledger"]["us_d9_dup_hash_reg"]["status"] == "DROPPED"
    assert rep["daily_v9_regime_dedup_ledger"]["us_d9_nonfin_reg"]["status"] == "DROPPED"
    assert rep["daily_v9_asset_dedup_ledger"]["us_d9_collinear_vs_core"]["status"] == "DROPPED"
    assert rep["daily_v9_asset_dedup_ledger"]["us_d9_peer_clone_ass"]["status"] == "DROPPED"


def test_end_to_end_synthetic_v9_cli_loader_autosizer_trainer_and_compat(tmp_path: Path) -> None:
    """Full offline CLI build -> loader -> v8.0 backward compat -> trainer/autosizer/Colab."""
    builder_v9 = _load_script_module(
        "scripts/build_master_multimodal_dataset_v9.py", "build_master_v9_test_mod"
    )
    v9_out = tmp_path / "master_multimodal_dataset_v9"
    rc = builder_v9.main(["--synthetic", "--markets", "US", "CN", "--output-dir", str(v9_out)])
    assert rc == 0

    # 1. Verify BOTH US and CN Master v9 bundles load via canonical loader
    for mkt in ("US", "CN"):
        bundle = load_master_multimodal_v8_bundle(v9_out, market=mkt)
        assert bundle["schema_version"] == MASTER_V9_SCHEMA_VERSION
        assert bundle["charts_v8"].shape[-1] == CHART_V9_DIM
        assert bundle["fundamentals_v8"].shape[-1] == FUNDAMENTAL_V9_DIM
        assert bundle["news_v8"].shape[-1] == NEWS_V9_DIM
        assert bundle["macro_v8_regime"].shape[-1] == MACRO_V9_REGIME_DIM
        assert bundle["daily_v9_regime"] is not None
        assert bundle["daily_v9_asset"] is not None
        assert bundle["daily_v9_regime"].dtype == np.float32
        assert bundle["daily_v9_asset"].dtype == np.float32
        assert int(bundle["manifest"]["max_epoch_day"]) < PRE_2024_EPOCH_DAY_LIMIT
        assert bundle["manifest"]["gates_passed"] is True
        assert bundle["manifest"]["duplicate_column_name_count"] == 0
        probe = bundle["manifest"]["causality_and_online_probe"]
        assert probe["bit_exact_causal"] is True and probe["causality_max_abs_diff"] == 0.0
        assert probe["bit_exact_online_parity"] is True
        assert probe["online_vs_batch_max_abs_diff"] == 0.0

    # 2. Fail-closed cross-market FM-8 check
    with pytest.raises(ValueError, match="FM-8"):
        load_master_multimodal_v8_bundle(v9_out / "US", market="CN")

    # 3. Fail-closed missing declared daily_v9_asset tensor check
    broken_dir = tmp_path / "broken_v9"
    (broken_dir / "US").mkdir(parents=True)
    for fn in (v9_out / "US").iterdir():
        if fn.name != "daily_v9_asset_features.npy":
            (broken_dir / "US" / fn.name).symlink_to(fn)
    with pytest.raises(FileNotFoundError, match="daily_v9_asset"):
        load_master_multimodal_v8_bundle(broken_dir, market="US")

    # 4. Fail-closed >= 2024 seal check
    leak_dir = tmp_path / "leak_2024_v9"
    (leak_dir / "US").mkdir(parents=True)
    for fn in (v9_out / "US").iterdir():
        if fn.name != "master_v8_manifest_US.json":
            (leak_dir / "US" / fn.name).symlink_to(fn)
    bad_man = json.loads((v9_out / "US" / "master_v8_manifest_US.json").read_text(encoding="utf-8"))
    bad_man["max_epoch_day"] = PRE_2024_EPOCH_DAY_LIMIT
    (leak_dir / "US" / "master_v8_manifest_US.json").write_text(
        json.dumps(bad_man), encoding="utf-8"
    )
    with pytest.raises(SealedHoldoutViolationError):
        load_master_multimodal_v8_bundle(leak_dir, market="US")

    # 5. Backward compatibility with frozen Master v8.0 (no daily_v9 files!)
    v8_compat_dir = tmp_path / "compat_v8"
    (v8_compat_dir / "US").mkdir(parents=True)
    for fn in (v9_out / "US").iterdir():
        if fn.name not in (
            "daily_v9_regime_features.npy",
            "daily_v9_asset_features.npy",
            "master_v8_manifest_US.json",
        ):
            (v8_compat_dir / "US" / fn.name).symlink_to(fn)
    v8_man = json.loads((v9_out / "US" / "master_v8_manifest_US.json").read_text(encoding="utf-8"))
    v8_man["schema_version"] = MASTER_V8_SCHEMA_VERSION
    v8_man["files"].pop("daily_v9_regime", None)
    v8_man["files"].pop("daily_v9_asset", None)
    v8_man.pop("daily_v9_regime_feature_names", None)
    v8_man.pop("daily_v9_asset_feature_names", None)
    v8_man.pop("daily_v9_regime_n_features", None)
    v8_man.pop("daily_v9_asset_n_features", None)
    (v8_compat_dir / "US" / "master_v8_manifest_US.json").write_text(
        json.dumps(v8_man), encoding="utf-8"
    )
    b_v8 = load_master_multimodal_v8_bundle(v8_compat_dir, market="US")
    assert b_v8["schema_version"] == MASTER_V8_SCHEMA_VERSION
    assert b_v8["daily_v9_regime"] is None and b_v8["daily_v9_asset"] is None

    # 6. Full integration with `full_dataset_autosize_hpo_fp32.py` (v8 vs v9 vs --innovations-off!)
    hpo = _load_script_module("scripts/full_dataset_autosize_hpo_fp32.py", "hpo_v9_test_mod")
    b_us = load_master_multimodal_v8_bundle(v9_out, market="US")
    d3_man = _write_synthetic_d3_fixture(
        tmp_path,
        market="US",
        session_dates=list(b_us["session_dates"]),
        session_epochs=b_us["session_epochs"],
        tickers=list(b_us["tickers"]),
    )

    sp_off, _, _ = hpo.load_full_history_splits_from_d3_manifest(
        d3_man, market="US", master_v8_dir=v9_out, innovations_off=True
    )
    sp_v8, _, _ = hpo.load_full_history_splits_from_d3_manifest(
        d3_man, market="US", master_v8_dir=v8_compat_dir, innovations_off=False
    )
    sp_v9, _, _ = hpo.load_full_history_splits_from_d3_manifest(
        d3_man, market="US", master_v8_dir=v9_out, innovations_off=False
    )

    r9_d = int(b_us["daily_v9_regime"].shape[-1])
    a9_d = int(b_us["daily_v9_asset"].shape[-1])
    assert sp_off["dims"]["physics_dim"] == 33
    assert sp_off["master_v8_dims"] is None and sp_off["daily_v9_dims"] is None
    assert sp_v8["dims"]["physics_dim"] == 33 + 16 + 80
    assert sp_v8["master_v8_dims"] == (16, 12, 8, 44)
    assert sp_v8["daily_v9_dims"] is None
    assert sp_v9["dims"]["physics_dim"] == 33 + 16 + 80 + r9_d + a9_d
    assert sp_v9["master_v8_dims"] == (16, 12, 8, 44)
    assert sp_v9["daily_v9_dims"] == (r9_d, a9_d)
    assert sp_v9["train"][0]["physics_v4"].shape[-1] == sp_v9["dims"]["physics_dim"]
    assert sp_v9["train"][:4][0]["physics_v4"].shape[-1] == sp_v9["dims"]["physics_dim"]

    fp_v8 = hpo.compute_shared_dataset_fingerprint(sp_v8, market="US", regime="US_SYN")
    fp_v9 = hpo.compute_shared_dataset_fingerprint(sp_v9, market="US", regime="US_SYN")
    assert fp_v8.dataset_sha256 != fp_v9.dataset_sha256

    # 7. Integration with `train_and_certify_5families_fp32.attach_master_v8_to_splits`
    trainer = _load_script_module("scripts/train_and_certify_5families_fp32.py", "tr_v9_test_mod")
    n_a = len(b_us["tickers"])
    day0 = int(b_us["session_epochs"][50])
    dummy_splits: dict[str, Any] = {
        "tickers": list(b_us["tickers"]),
        "dims": {"physics_dim": 49},
        "train": [
            {
                "day_int": torch.tensor(day0, dtype=torch.int64),
                "asset_ids": torch.arange(n_a, dtype=torch.int64),
                "physics_v4": torch.zeros((n_a, 49), dtype=torch.float32),
                "modality_mask": torch.zeros((n_a, 5), dtype=torch.bool),
            }
        ],
        "val": [],
        "cal": [],
        "eval": [],
    }
    attached = trainer.attach_master_v8_to_splits(dummy_splits, v9_out, market="US")
    assert attached["dims"]["physics_dim"] == 49 + 80 + r9_d + a9_d
    assert attached["train"][0]["physics_v4"].shape == (n_a, 49 + 80 + r9_d + a9_d)
    assert attached["master_v8_dims"] == (16, 12, 8, 44)
    assert attached["daily_v9_dims"] == (r9_d, a9_d)

    # 8. Colab orchestrator `verify_master_v8_dir` + `build_master_v9_command_for_node` FM-8 check
    orch = _load_script_module(
        "scripts/colab_rtx_pro_6000_relay_orchestrator.py", "orch_v9_test_mod"
    )
    ver = orch.verify_master_v8_dir(v9_out, markets=["US", "CN"])
    assert ver["US"]["schema_version"] == MASTER_V9_SCHEMA_VERSION
    assert ver["US"]["daily_v9_regime_n_features"] == r9_d
    assert ver["US"]["daily_v9_asset_n_features"] == a9_d
    assert ver["US"]["total_master_features"] == 80 + r9_d + a9_d

    cmd_a = orch.build_master_v9_command_for_node(
        python_bin="python3",
        node="node_a_us",
        markets=["US"],
        output_dir=tmp_path / "node_a_us" / "master_v9",
        cache_dir=tmp_path / "node_a_us" / "cache",
        v9_pit_cache_dir=tmp_path / "pit_cache",
    )
    assert "build_master_multimodal_dataset_v9.py" in cmd_a[1]
    assert "--v9-pit-cache-dir" in cmd_a
    with pytest.raises(ValueError, match="FM-8"):
        orch.build_master_v9_command_for_node(
            python_bin="python3",
            node="node_a_us",
            markets=["CN"],
            output_dir=tmp_path / "bad",
            cache_dir=tmp_path / "c",
        )


def test_guard_forbids_overwriting_frozen_v8_and_zero_hardcoded_paths() -> None:
    """Protect frozen Master v8.0 directory and verify 0 hardcoded user/scratch paths in code."""
    builder_v9 = _load_script_module(
        "scripts/build_master_multimodal_dataset_v9.py", "build_master_v9_guard_mod"
    )
    with pytest.raises(ValueError, match="master_multimodal_dataset_v8"):
        builder_v9._guard_output_not_inside_sources(
            Path("/tmp/somewhere/master_multimodal_dataset_v8/US"), []
        )
    with pytest.raises(ValueError, match="state tree"):
        builder_v9._guard_output_not_inside_sources(
            Path("/tmp/.local/state/mars-titan/out"), []
        )

    for rel in (
        "src/mars_titan/data/master_multimodal_fusion_v9_sota.py",
        "scripts/build_master_multimodal_dataset_v9.py",
        "notebooks/colab_rtx_pro_6000_node_a_us.ipynb",
        "notebooks/colab_rtx_pro_6000_node_b_cn.ipynb",
        "notebooks/colab_mcp_rtx_pro_6000_master_train.ipynb",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/gpic" not in txt, f"Hardcoded /home/gpic in {rel}"
        assert "scratch/phase2_lab" not in txt, f"Hardcoded scratch path in {rel}"

    # Verify all 80 core v9 names are 100% unique
    all_core = list(CHART_V9_NAMES) + list(FUNDAMENTAL_V9_NAMES) + list(NEWS_V9_NAMES) + list(
        MACRO_V9_REGIME_NAMES
    )
    assert len(all_core) == 80 and len(set(all_core)) == 80


def _write_minimal_v9_bundle(
    root: Path,
    *,
    market: str = "US",
    t_len: int = 12,
    n_a: int = 4,
    r9_dim: int = 2,
    a9_dim: int = 3,
) -> tuple[Path, Path]:
    """Create a tiny self-contained valid Master v9 bundle for adversarial loader testing."""
    mdir = root / market
    mdir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(19700, 19700 + t_len, dtype=np.int32)
    dates = [f"2023-12-{10 + i:02d}" for i in range(t_len)]
    tickers = [f"T{i:03d}" for i in range(n_a)]

    np.save(mdir / "charts_v8_features.npy", np.zeros((t_len, n_a, 16), dtype=np.float32))
    np.save(mdir / "fundamentals_v8_features.npy", np.zeros((t_len, n_a, 12), dtype=np.float32))
    np.save(mdir / "news_v8_features.npy", np.zeros((t_len, n_a, 8), dtype=np.float32))
    np.save(mdir / "macro_v8_regime_features.npy", np.zeros((t_len, 44), dtype=np.float32))
    np.save(mdir / "modality_observed_masks_v8.npy", np.ones((t_len, n_a, 5), dtype=np.uint8))
    np.save(mdir / "fundamental_staleness_days_v8.npy", np.zeros((t_len, n_a), dtype=np.float32))
    np.save(mdir / "daily_v9_regime_features.npy", np.zeros((t_len, r9_dim), dtype=np.float32))
    np.save(mdir / "daily_v9_asset_features.npy", np.zeros((t_len, n_a, a9_dim), dtype=np.float32))
    np.savez(
        mdir / f"universe_index_{market}.npz",
        session_dates=np.asarray(dates, dtype="U10"),
        session_epochs=epochs,
        tickers=np.asarray(tickers, dtype="U16"),
    )
    manifest: dict[str, Any] = {
        "schema_version": MASTER_V9_SCHEMA_VERSION,
        "market": market,
        "n_sessions": t_len,
        "n_assets": n_a,
        "max_epoch_day": int(epochs[-1]),
        "max_date": dates[-1],
        "gates_passed": True,
        "duplicate_column_name_count": 0,
        "dataset_sha256": "c" * 64,
        "chart_feature_names": list(CHART_V9_NAMES),
        "fundamental_feature_names": list(FUNDAMENTAL_V9_NAMES),
        "news_feature_names": list(NEWS_V9_NAMES),
        "macro_regime_feature_names": list(MACRO_V9_REGIME_NAMES),
        "daily_v9_regime_n_features": r9_dim,
        "daily_v9_regime_feature_names": [f"d9_reg_{i}" for i in range(r9_dim)],
        "daily_v9_asset_n_features": a9_dim,
        "daily_v9_asset_feature_names": [f"d9_ass_{i}" for i in range(a9_dim)],
        "files": {
            "charts_v8": "charts_v8_features.npy",
            "fundamentals_v8": "fundamentals_v8_features.npy",
            "news_v8": "news_v8_features.npy",
            "macro_v8_regime": "macro_v8_regime_features.npy",
            "modality_observed_masks": "modality_observed_masks_v8.npy",
            "fundamental_staleness_days": "fundamental_staleness_days_v8.npy",
            "daily_v9_regime": "daily_v9_regime_features.npy",
            "daily_v9_asset": "daily_v9_asset_features.npy",
            "universe_index": f"universe_index_{market}.npz",
        },
    }
    man_path = mdir / f"master_v8_manifest_{market}.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root, man_path


def test_w9f_loader_and_autosizer_fail_closed_regressions(tmp_path: Path) -> None:
    """Regressions for Wave-9F P1-1, P1-2, P1-3 and P2 strict gates_passed fixes."""
    hpo = _load_script_module("scripts/full_dataset_autosize_hpo_fp32.py", "hpo_w9f_reg_mod")

    root, man_path = _write_minimal_v9_bundle(tmp_path / "base_v9", market="US")
    orig_man = json.loads(man_path.read_text(encoding="utf-8"))
    # Baseline valid bundle loads cleanly
    loaded = load_master_multimodal_v8_bundle(root, market="US")
    assert loaded["schema_version"] == MASTER_V9_SCHEMA_VERSION
    assert hpo._load_and_verify_master_v8_meta(root, market="US") is not None

    # --- P1-1: Strict `gates_passed is True` (rejects "false", "0", "true", 1, 0, None, False) ---
    for bad_gate in ("false", "0", "true", 1, 0, None, False):
        m = dict(orig_man)
        m["gates_passed"] = bad_gate
        man_path.write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(RuntimeError, match="prefit gates"):
            load_master_multimodal_v8_bundle(root, market="US")
    man_path.write_text(json.dumps(orig_man), encoding="utf-8")

    # --- P1-2(a): Reject None / bool / invalid / >=19723 max_epoch_day & >=2024 max_date ---
    for bad_max in (None, False, True, "bad", PRE_2024_EPOCH_DAY_LIMIT):
        m = dict(orig_man)
        m["max_epoch_day"] = bad_max
        man_path.write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(SealedHoldoutViolationError):
            load_master_multimodal_v8_bundle(root, market="US")
    for bad_date in ("2024-01-01", "2024-06-15", "not-a-date", 20240101):
        m = dict(orig_man)
        m["max_date"] = bad_date
        man_path.write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(SealedHoldoutViolationError):
            load_master_multimodal_v8_bundle(root, market="US")
    man_path.write_text(json.dumps(orig_man), encoding="utf-8")

    # --- P1-2(b): Forged universe_index session_epochs[-1] = 19723 (with clean manifest!) ---
    idx_path = root / "US" / "universe_index_US.npz"
    with np.load(idx_path, allow_pickle=False) as iz:
        orig_ep = iz["session_epochs"].copy()
        orig_dates = iz["session_dates"].copy()
        orig_tickers = iz["tickers"].copy()
    forged_ep = orig_ep.copy()
    forged_ep[-1] = PRE_2024_EPOCH_DAY_LIMIT  # 19723 == 2024-01-01!
    np.savez(idx_path, session_dates=orig_dates, session_epochs=forged_ep, tickers=orig_tickers)
    with pytest.raises(SealedHoldoutViolationError):
        load_master_multimodal_v8_bundle(root, market="US")
    with pytest.raises(SealedHoldoutViolationError):
        hpo._load_and_verify_master_v8_meta(root, market="US")

    # Meta-only directory with forged universe_index_US.npz MUST ALSO fail closed!
    meta_only = tmp_path / "meta_only_forged" / "US"
    meta_only.mkdir(parents=True)
    meta_man = {k: v for k, v in orig_man.items() if k != "files"}
    (meta_only / "master_v8_manifest_US.json").write_text(json.dumps(meta_man), encoding="utf-8")
    np.savez(
        meta_only / "universe_index_US.npz",
        session_dates=orig_dates,
        session_epochs=forged_ep,
        tickers=orig_tickers,
    )
    with pytest.raises(SealedHoldoutViolationError):
        hpo._load_and_verify_master_v8_meta(meta_only.parent, market="US")

    # Wrong session_epochs length (!= T) MUST fail closed
    np.savez(idx_path, session_dates=orig_dates, session_epochs=orig_ep[:-1], tickers=orig_tickers)
    with pytest.raises(ValueError, match="session_epochs"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.savez(idx_path, session_dates=orig_dates, session_epochs=orig_ep, tickers=orig_tickers)

    # --- P1-3(a): Core memmap shape & dtype validation ---
    # Float64 charts_v8 -> ValueError
    charts_p = root / "US" / "charts_v8_features.npy"
    orig_charts = np.load(charts_p).copy()
    np.save(charts_p, orig_charts.astype(np.float64))
    with pytest.raises(ValueError, match="charts_v8 dtype"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.save(charts_p, orig_charts)

    # Wrong-shape fundamentals_v8 -> ValueError
    fund_p = root / "US" / "fundamentals_v8_features.npy"
    orig_fund = np.load(fund_p).copy()
    np.save(fund_p, orig_fund[:-1])
    with pytest.raises(ValueError, match="fundamentals_v8 shape"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.save(fund_p, orig_fund)

    # Wrong-dtype modality_observed_masks -> ValueError
    obs_p = root / "US" / "modality_observed_masks_v8.npy"
    orig_obs = np.load(obs_p).copy()
    np.save(obs_p, orig_obs.astype(np.int32))
    with pytest.raises(ValueError, match="modality_observed_masks dtype"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.save(obs_p, orig_obs)

    # Wrong-shape macro_v8_regime -> ValueError
    macro_p = root / "US" / "macro_v8_regime_features.npy"
    orig_macro = np.load(macro_p).copy()
    np.save(macro_p, orig_macro[:, :43])
    with pytest.raises(ValueError, match="macro_v8_regime shape"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.save(macro_p, orig_macro)

    # Wrong-shape fundamental_staleness_days -> ValueError
    stale_p = root / "US" / "fundamental_staleness_days_v8.npy"
    orig_stale = np.load(stale_p).copy()
    np.save(stale_p, orig_stale[..., None])
    with pytest.raises(ValueError, match="fundamental_staleness_days shape"):
        load_master_multimodal_v8_bundle(root, market="US")
    np.save(stale_p, orig_stale)

    # --- P1-3(b): v9 duplicate_column_name_count required, non-bool int, == 0 ---
    m_no_dup = {k: v for k, v in orig_man.items() if k != "duplicate_column_name_count"}
    man_path.write_text(json.dumps(m_no_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate_column_name_count"):
        load_master_multimodal_v8_bundle(root, market="US")
    for bad_dup in (None, False, True, "0", 1):
        m = dict(orig_man)
        m["duplicate_column_name_count"] = bad_dup
        man_path.write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate_column_name_count"):
            load_master_multimodal_v8_bundle(root, market="US")
    man_path.write_text(json.dumps(orig_man), encoding="utf-8")

    # --- P1-3(c): Declared daily_v9_*_feature_names with omitted/empty file -> ValueError ---
    for fk in ("daily_v9_regime", "daily_v9_asset"):
        for omitted_val in (None, ""):
            m = json.loads(json.dumps(orig_man))
            if omitted_val is None:
                m["files"].pop(fk, None)
            else:
                m["files"][fk] = omitted_val
            man_path.write_text(json.dumps(m), encoding="utf-8")
            with pytest.raises(ValueError, match=fk):
                load_master_multimodal_v8_bundle(root, market="US")
    man_path.write_text(json.dumps(orig_man), encoding="utf-8")

    # --- P2 Polish: strict gates_passed in external_multimodal & D3 loaders ---
    ext_dir = tmp_path / "ext_strict" / "US"
    ext_dir.mkdir(parents=True)
    ext_man = ext_dir / "external_multimodal_manifest_US.json"
    for bad_g in ("false", 1, False):
        ext_man.write_text(
            json.dumps({"market": "US", "max_epoch_day": 19720, "gates_passed": bad_g}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="prefit gates"):
            hpo._load_and_verify_external_multimodal_meta(ext_dir.parent, market="US")

    d3_man = _write_synthetic_d3_fixture(
        tmp_path / "d3_strict",
        market="US",
        session_dates=[str(x) for x in orig_dates.tolist()],
        session_epochs=orig_ep,
        tickers=[str(x) for x in orig_tickers.tolist()],
    )
    d3_payload = json.loads(d3_man.read_text(encoding="utf-8"))
    d3_payload["gates_passed"] = "false"
    d3_man.write_text(json.dumps(d3_payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="prefit gates"):
        hpo.load_full_history_splits_from_d3_manifest(d3_man, market="US")


def test_charts_v9_zero_mean_streaming_and_ext40_v9_macro_dedup(tmp_path: Path) -> None:
    """Verify P1-3 chart zero-mean/no-clip-wall + streaming parity & P1-2 EXT40+v9 28-col dedup."""
    import torch

    from mars_titan.data.master_multimodal_fusion_v9_sota import (
        CausalCandlestickChartStateV9,
        build_multiscale_candlestick_charts_v9,
    )

    rng = np.random.default_rng(77)
    t_len, n_a = 80, 24
    close = np.cumprod(1.0 + rng.normal(0.0, 0.025, size=(t_len, n_a)), axis=0).astype(np.float32)
    open_p = (close * (1.0 + rng.normal(0.0, 0.01, size=(t_len, n_a)))).astype(np.float32)
    high = (
        np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.02, size=(t_len, n_a))))
    ).astype(np.float32)
    low = (
        np.minimum(open_p, close)
        * np.maximum(0.5, 1.0 - np.abs(rng.normal(0.0, 0.02, size=(t_len, n_a))))
    ).astype(np.float32)
    vol = np.exp(rng.normal(12.0, 1.5, size=(t_len, n_a))).astype(np.float32)
    # Inject extreme outlier bar to test clip-wall & zero-mean behavior
    high[40, 0] = close[40, 0] * 12.0
    vol[40, 0] = 1e11

    ch_batch, _ = build_multiscale_candlestick_charts_v9(
        open_p, high, low, close, vol, asset_chunk_size=12
    )
    assert np.isfinite(ch_batch).all()
    assert float(np.max(np.abs(ch_batch))) <= 6.0 + 1e-6
    assert int(np.sum(np.abs(ch_batch) >= 7.99)) == 0
    for j in range(ch_batch.shape[-1]):
        cs_means = np.abs(ch_batch[25:, :, j].mean(axis=1))
        assert float(np.max(cs_means)) < 1e-3

    st = CausalCandlestickChartStateV9(n_assets=n_a, max_history=128, asset_chunk_size=12)
    ch_stream = np.stack(
        [st.step(open_p[t], high[t], low[t], close[t], vol[t]) for t in range(t_len)], axis=0
    )
    assert float(np.max(np.abs(ch_batch - ch_stream))) == 0.0

    # P1-2: EXT40 (28 reg + 12 ass) + Master v9 replaces ext_reg[0..27] in-place (0 duplicate cols!)
    builder_v9 = _load_script_module(
        "scripts/build_master_multimodal_dataset_v9.py", "build_v9_p12_mod"
    )
    v9_out = tmp_path / "v9_p12"
    assert builder_v9.main(["--synthetic", "--markets", "US", "--output-dir", str(v9_out)]) == 0
    v9_bundle = load_master_multimodal_v8_bundle(v9_out, market="US")
    r9_d = int(v9_bundle["daily_v9_regime"].shape[-1])
    a9_d = int(v9_bundle["daily_v9_asset"].shape[-1])

    trainer = _load_script_module("scripts/train_and_certify_5families_fp32.py", "tr_p12_mod")
    n_t = len(v9_bundle["tickers"])
    ep0 = int(v9_bundle["session_epochs"][10])
    base_phys = torch.full((n_t, 49 + 28 + 12), -9.0, dtype=torch.float32)
    dummy_splits = {
        "market": "US",
        "tickers": list(v9_bundle["tickers"]),
        "dims": {"physics_dim": 49 + 28 + 12},
        "external_multimodal_dims": (28, 12),
        "train": [
            {
                "day_int": torch.tensor(ep0, dtype=torch.int64),
                "asset_ids": torch.arange(n_t, dtype=torch.int64),
                "physics_v4": base_phys.clone(),
            }
        ],
        "val": [],
        "cal": [],
        "eval": [],
    }
    attached = trainer.attach_master_v8_to_splits(dummy_splits, v9_out, market="US")
    expected_dim = 49 + 28 + 12 + (16 + 12 + 8 + 16) + r9_d + a9_d
    assert attached["dims"]["physics_dim"] == expected_dim
    got_phys = attached["train"][0]["physics_v4"]
    assert int(got_phys.shape[-1]) == expected_dim
    # ext_regime[0..27] slots [49:77] were replaced in-place by warmed macro_v9[0..27]
    expected_m28 = torch.from_numpy(np.asarray(v9_bundle["macro_v8_regime"][10, :28]))
    assert torch.allclose(got_phys[0, 49:77], expected_m28, atol=1e-6)
    # ext_asset[0..11] slots [77:89] remain untouched (-9.0)
    assert torch.allclose(got_phys[0, 77:89], torch.full((12,), -9.0))

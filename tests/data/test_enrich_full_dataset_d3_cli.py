"""Tests for fail-closed full-history pre-2024 D3 streaming enrichment CLI."""

from __future__ import annotations

import datetime
import gzip
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data.dataset_enrichment_v2_full import (
    ENRICHED_V2_FULL_DIM,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
)
from mars_titan.data.noise_purity_features_sota import (
    NOISE_PURITY_DIM,
    NOISE_PURITY_NAMES,
    NOISE_PURITY_SCHEMA_VERSION,
)

_CLI_PATH = Path(__file__).resolve().parents[2] / "scripts" / "enrich_full_dataset_d3.py"


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location("enrich_full_dataset_d3", _CLI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_mini_materialization(
    root: Path,
    *,
    market: str = "US",
    n_tickers: int = 12,
    n_pre2024_days: int = 160,
    include_2024_poison: bool = True,
) -> Path:
    """Create a realistic miniature prepared/encoded/targets v3.1 Parquet tree."""
    rng = np.random.default_rng(77 if market == "US" else 88)
    end_pre = datetime.date(2023, 12, 29)
    pre_dates = [
        (end_pre - datetime.timedelta(days=n_pre2024_days - 1 - i)).isoformat()
        for i in range(n_pre2024_days)
    ]
    all_dates = pre_dates + (["2024-01-02", "2024-01-03"] if include_2024_poison else [])
    t_tot = len(all_dates)

    prep_dir = root / "prepared-v3.1" / "prepared" / market
    enc_dir = root / "encoded-history-v3.1" / "samples" / market
    tgt_dir = root / "targets-v3.1" / "labels" / market

    for j in range(n_tickers):
        tkr = f"{market}T{j:03d}"
        (prep_dir / tkr).mkdir(parents=True, exist_ok=True)
        (enc_dir / tkr).mkdir(parents=True, exist_ok=True)
        (tgt_dir / tkr).mkdir(parents=True, exist_ok=True)

        log_o = np.log(40.0) + np.cumsum(rng.normal(0.0, 0.01, size=t_tot))
        log_c = log_o + rng.normal(0.0, 0.008, size=t_tot)
        open_v = np.exp(log_o).astype(np.float32)
        close_v = np.exp(log_c).astype(np.float32)
        high_v = (np.maximum(open_v, close_v) * 1.01).astype(np.float32)
        low_v = (np.minimum(open_v, close_v) * 0.99).astype(np.float32)
        vol_v = np.exp(rng.normal(12.5, 0.4, size=t_tot)).astype(np.float32)

        pq.write_table(
            pa.table(
                {
                    "session": pa.array(all_dates, type=pa.string()),
                    "open": pa.array(open_v, type=pa.float32()),
                    "high": pa.array(high_v, type=pa.float32()),
                    "low": pa.array(low_v, type=pa.float32()),
                    "close": pa.array(close_v, type=pa.float32()),
                    "volume": pa.array(vol_v, type=pa.float32()),
                }
            ),
            prep_dir / tkr / "prices.parquet",
        )

        pres_flat = pa.array(
            np.tile(np.array([True, True, True, True, True], dtype=bool), t_tot), type=pa.bool_()
        )
        fund_flat = pa.array(
            rng.normal(0.0, 1.0, size=(t_tot * 78,)).astype(np.float32), type=pa.float32()
        )
        news_flat = pa.array(
            rng.normal(0.0, 1.0, size=(t_tot * 384,)).astype(np.float32), type=pa.float32()
        )
        chart_flat = pa.array(
            rng.normal(0.0, 1.0, size=(t_tot * 512,)).astype(np.float32), type=pa.float32()
        )
        pq.write_table(
            pa.table(
                {
                    "session": pa.array(all_dates, type=pa.string()),
                    "presence": pa.FixedSizeListArray.from_arrays(pres_flat, 5),
                    "news_count": pa.array(
                        rng.poisson(2.0, size=t_tot).astype(np.float32), type=pa.float32()
                    ),
                    "fundamentals": pa.FixedSizeListArray.from_arrays(fund_flat, 78),
                    "news": pa.FixedSizeListArray.from_arrays(news_flat, 384),
                    "charts": pa.FixedSizeListArray.from_arrays(chart_flat, 512),
                }
            ),
            enc_dir / tkr / "samples.parquet",
        )

        # Last pre-2024 session's target matures on 2024-01-02 -> MUST be dropped by seal!
        avail = [all_dates[min(i + 1, t_tot - 1)] for i in range(t_tot)]
        if not include_2024_poison:
            avail[-1] = PRE_2024_DATE_LIMIT
        pq.write_table(
            pa.table(
                {
                    "sample_row": pa.array(np.arange(t_tot, dtype=np.int64), type=pa.int64()),
                    "target": pa.array(
                        rng.normal(0.0, 0.015, size=t_tot).astype(np.float32), type=pa.float32()
                    ),
                    "target_available_at": pa.array(avail, type=pa.string()),
                }
            ),
            tgt_dir / tkr / "labels.parquet",
        )

    return root


def test_cli_defaults_strict_fp32_and_fm8_market_validation() -> None:
    cli = _load_cli_module()
    parser = cli.build_arg_parser()
    ns = parser.parse_args(["--market", "US"])
    assert ns.precision == "fp32_strict"
    assert ns.max_assets == 0
    assert ns.max_ram_gb == 4.0
    assert ns.dtype == "fp32"

    with pytest.raises(SystemExit):
        parser.parse_args(["--market", "ALL"])
    with pytest.raises(ValueError, match="FM-8"):
        cli.run_d3_enrichment_pipeline(market="US_CN", mode="synthetic", device="cpu")
    with pytest.raises(ValueError, match="FM-8"):
        cli._validate_tickers_fm8(["US/AAPL", "CN/600519"], "US")


@pytest.mark.parametrize("market", ["US", "CN"])
def test_cli_smoke_synthetic_end_to_end_us_and_cn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], market: str
) -> None:
    cli = _load_cli_module()
    out_dir = tmp_path / f"d3_out_{market}"
    rc = cli.main(
        [
            "--market",
            market,
            "--smoke-synthetic",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
            "--synthetic-sessions",
            "180",
            "--synthetic-assets",
            "16",
            "--export-npz",
        ]
    )
    assert rc == 0
    stdout_json = json.loads(capsys.readouterr().out)
    assert stdout_json["market"] == market
    assert stdout_json["precision"] == "fp32_strict"
    assert stdout_json["allow_tf32"] is False
    assert stdout_json["autocast_enabled"] is False
    assert stdout_json["strictly_pre_2024"] is True
    assert stdout_json["max_epoch_day"] < PRE_2024_EPOCH_DAY_LIMIT
    assert stdout_json["n_features"] == ENRICHED_V2_FULL_DIM
    assert stdout_json["all_finite"] is True
    assert stdout_json["bit_exact_causal"] is True
    assert stdout_json["missingness_stress_passed"] is True
    assert stdout_json["gates_passed"] is True
    assert stdout_json["est_slab_ram_gb"] <= 4.0

    mm = np.load(out_dir / "enriched_v2_full.npy", mmap_mode="r")
    assert mm.shape == (180, 16, ENRICHED_V2_FULL_DIM)
    assert mm.dtype == np.float32
    assert np.isfinite(mm).all()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / f"enriched_v2_full_{market}_fp32.npz").is_file()
    rep_gz = out_dir / f"d3_enrichment_report_{market}.json.gz"
    assert rep_gz.is_file()
    rep = json.loads(gzip.decompress(rep_gz.read_bytes()).decode("utf-8"))
    assert rep["gates_passed"] is True
    assert rep["fm8_market_isolated"] is True


def test_full_history_parquet_pipeline_enforces_2024_and_target_available_at_seal(
    tmp_path: Path,
) -> None:
    cli = _load_cli_module()
    mat_root = _write_mini_materialization(
        tmp_path / "mat_src",
        market="CN",
        n_tickers=10,
        n_pre2024_days=150,
        include_2024_poison=True,
    )
    out_dir = tmp_path / "d3_cn_out"
    summary = cli.run_d3_enrichment_pipeline(
        market="CN",
        mode="full_history",
        materialization_root=mat_root,
        output_dir=out_dir,
        device="cpu",
        precision="fp32_strict",
        asset_chunk_size=4,
        fund_slab_mb=0.001,  # forces bounded FP32 disk memmap path!
        slab_sessions=64,
        overlap_sessions=140,
        max_ram_gb=4.0,
    )
    assert summary["gates_passed"] is True
    assert summary["strictly_pre_2024"] is True
    assert summary["max_session_date"] < PRE_2024_DATE_LIMIT
    assert summary["max_epoch_day"] < PRE_2024_EPOCH_DAY_LIMIT
    assert summary["n_sessions"] == 150
    assert summary["n_assets"] == 10
    assert summary["n_sealed_2024_rows_dropped"] > 0
    assert summary["n_sealed_2024_targets_dropped"] >= 10  # every ticker's 2023-12-29 label!
    assert summary["fund_uses_memmap"] is True
    assert summary["finite_audit"]["all_finite"] is True

    # Strict mode MUST fail closed when 2024+ rows exist and write NO sidecar!
    out_strict = tmp_path / "d3_cn_strict_fail"
    rc_fail = cli.main(
        [
            "--market",
            "CN",
            "--mode",
            "full_history",
            "--materialization-root",
            str(mat_root),
            "--output-dir",
            str(out_strict),
            "--device",
            "cpu",
            "--strict-fail-on-2024",
        ]
    )
    assert rc_fail == 1
    assert not (out_strict / "enriched_v2_full.npy").exists()


def test_readonly_source_guard_and_fail_closed_leakage_cleanup(tmp_path: Path) -> None:
    cli = _load_cli_module()
    mat_root = _write_mini_materialization(
        tmp_path / "ro_src", market="US", n_tickers=8, n_pre2024_days=140, include_2024_poison=False
    )
    with pytest.raises(ValueError, match="Read-only source directory protected"):
        cli.run_d3_enrichment_pipeline(
            market="US",
            mode="full_history",
            materialization_root=mat_root,
            output_dir=mat_root / "nested_illegal",
            device="cpu",
        )

    # Inject a deterministic leaky target correlated >0.8 with overnight return -> MUST fail closed!
    _, _, synth = cli._build_synthetic_pre2024_panel(
        market="US", n_sessions=180, n_assets=16, seed=99
    )
    log_o = np.log(synth["open"])
    log_c = np.log(synth["close"])
    leaky_y = np.zeros_like(log_o)
    leaky_y[1:] = log_o[1:] - log_c[:-1]  # exact 1d overnight return -> |IC| >> 0.10!

    out_leak = tmp_path / "leak_fail_out"
    with pytest.raises(RuntimeError, match="fail-closed gate FAILED"):
        cli.run_d3_enrichment_pipeline(
            market="US",
            mode="synthetic",
            output_dir=out_leak,
            device="cpu",
            synthetic_sessions=180,
            synthetic_assets=16,
            seed=99,
            export_npz=True,
            target_override=leaky_y,
        )
    # Diagnostic report written, while leaky .npy/.npz artifacts MUST have been removed!
    assert (out_leak / "d3_enrichment_report_US.json.gz").is_file()
    assert (out_leak / "d3_prefit_validation_gate_US.json").is_file()
    assert not (out_leak / "enriched_v2_full.npy").exists()
    assert not (out_leak / "enriched_v2_full_US_fp32.npz").exists()


def test_prefit_feature_validation_gate_strict_train_only_invariance() -> None:
    cli = _load_cli_module()
    rng = np.random.default_rng(123)
    t_tot, n_a, n_f = 240, 32, 6
    train_end = 160
    names = [f"f_{i}" for i in range(n_f)]

    feats = rng.normal(0.0, 1.0, size=(t_tot, n_a, n_f)).astype(np.float32)
    close = np.exp(np.cumsum(rng.normal(0.0, 0.012, size=(t_tot, n_a)), axis=0) + 3.5).astype(
        np.float32
    )
    targets = np.full((t_tot, n_a), np.nan, dtype=np.float32)
    targets[:-1] = (close[1:] / close[:-1] - 1.0).astype(np.float32)

    rep_a = cli.run_prefit_feature_validation_gate(
        feats,
        targets,
        close=close,
        feature_names=names,
        train_end_idx=train_end,
        warmup_sessions=10,
    )

    # Aggressively poison EVERYTHING at sessions >= train_end (val/eval/test):
    # NaNs, 1e6 outliers, perfectly collinear copies, and future-leaking targets!
    feats_mut = feats.copy()
    targets_mut = targets.copy()
    close_mut = close.copy()
    feats_mut[train_end:, :, 0] = np.nan
    feats_mut[train_end:, :, 1] = 1e6
    feats_mut[train_end:, :, 2] = feats_mut[train_end:, :, 3]
    targets_mut[train_end:] = feats_mut[train_end:, :, 4]
    # Even session `train_end - 1`'s h=1 target matures at `train_end` and MUST be embargoed!
    targets_mut[train_end - 1] = feats_mut[train_end - 1, :, 5] * 100.0
    close_mut[train_end:] = 999999.0

    rep_b = cli.run_prefit_feature_validation_gate(
        feats_mut,
        targets_mut,
        close=close_mut,
        feature_names=names,
        train_end_idx=train_end,
        warmup_sessions=10,
    )
    assert rep_a == rep_b, "Pre-fit feature validation gate leaked post-train_end data!"
    assert rep_a["train_only_strict"] is True
    assert rep_a["summary"]["all_gates_passed"] is True


def test_prefit_feature_validation_gate_catches_all_five_failure_modes() -> None:
    cli = _load_cli_module()
    rng = np.random.default_rng(456)
    t_tot, n_a = 220, 36
    train_end = 180
    names = [
        "clean_a",
        "high_null",
        "outlier_spike",
        "redundant_copy",
        "random_walk",
        "leaky_future",
    ]
    feats = rng.normal(0.0, 1.0, size=(t_tot, n_a, len(names))).astype(np.float32)
    close = np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_tot, n_a)), axis=0) + 4.0).astype(
        np.float32
    )
    targets = np.full((t_tot, n_a), np.nan, dtype=np.float32)
    targets[:-1] = (close[1:] / close[:-1] - 1.0).astype(np.float32)

    # 1. >5% null rate
    feats[:50, :, 1] = np.nan
    # 2. >5sigma pre-clip outliers (>1% rate)
    feats[10:25, :5, 2] = 25.0
    # 3. Pairwise redundancy |corr| >= 0.70 with clean_a
    feats[:, :, 3] = 0.92 * feats[:, :, 0] + 0.1 * rng.normal(0.0, 1.0, size=(t_tot, n_a)).astype(
        np.float32
    )
    # 4. Non-stationary random walk cross-sectional mean
    rw = np.cumsum(rng.normal(0.08, 0.2, size=(t_tot, 1)), axis=0).astype(np.float32)
    feats[:, :, 4] = rw + rng.normal(0.0, 0.05, size=(t_tot, n_a)).astype(np.float32)
    # 5. Leakage alarm (|IC| >> 0.10 against h=1 target)
    feats[:-1, :, 5] = targets[:-1] * 10.0 + rng.normal(0.0, 0.01, size=(t_tot - 1, n_a)).astype(
        np.float32
    )

    rep = cli.run_prefit_feature_validation_gate(
        feats,
        targets,
        close=close,
        feature_names=names,
        train_end_idx=train_end,
        warmup_sessions=5,
    )
    s = rep["summary"]
    by_name = {f["name"]: f for f in rep["per_feature"]}

    assert s["null_gate_passed"] is False
    assert by_name["high_null"]["null_passed"] is False
    assert by_name["high_null"]["null_rate"] > 0.05

    assert s["outlier_gate_passed"] is False
    assert by_name["outlier_spike"]["outlier_passed"] is False
    assert by_name["outlier_spike"]["outlier_5sigma_rate"] > 0.01

    assert s["redundancy_gate_passed"] is False
    assert s["n_redundant_pairs"] >= 1
    top_pair = rep["redundant_pairs_top25"][0]
    assert {top_pair["feature_a"], top_pair["feature_b"]} == {"clean_a", "redundant_copy"}
    assert top_pair["abs_corr"] >= 0.70

    assert by_name["random_walk"]["stationarity"]["stationary_passed"] is False

    assert s["leakage_gate_passed"] is False
    assert "leaky_future" in s["leakage_flagged_features"]
    assert abs(by_name["leaky_future"]["train_ic_h1"]) > 0.80
    # Verify multi-horizon IC decay keys [1, 5, 10, 21] populated and decaying from h1 -> h21
    dec = by_name["leaky_future"]["ic_decay"]
    assert set(dec.keys()) == {"h1", "h5", "h10", "h21"}
    assert abs(dec["h1"]) > abs(dec["h21"])
    assert s["hard_gates_passed"] is False
    assert s["all_gates_passed"] is False


def test_cli_emits_standalone_prefit_json_and_dry_run_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_cli_module()
    out_dir = tmp_path / "d3_prefit_out"
    custom_pf = tmp_path / "custom_audit" / "prefit_gate.json"
    rc = cli.main(
        [
            "--market",
            "US",
            "--smoke-synthetic",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
            "--prefit-report-json",
            str(custom_pf),
            "--synthetic-sessions",
            "180",
            "--synthetic-assets",
            "16",
        ]
    )
    assert rc == 0
    stdout_j = json.loads(capsys.readouterr().out)
    assert stdout_j["prefit_hard_gates_passed"] is True
    assert stdout_j["prefit_gate_report_path"] == str(custom_pf)
    assert custom_pf.is_file()
    pf_disk = json.loads(custom_pf.read_text(encoding="utf-8"))
    assert pf_disk["schema_version"] == "prefit_feature_validation_gate_v1"
    assert pf_disk["train_only_strict"] is True
    assert pf_disk["summary"]["hard_gates_passed"] is True
    assert len(pf_disk["per_feature"]) == ENRICHED_V2_FULL_DIM

    rep_gz = out_dir / "d3_enrichment_report_US.json.gz"
    rep = json.loads(gzip.decompress(rep_gz.read_bytes()).decode("utf-8"))
    assert rep["prefit_feature_validation_gate"] == pf_disk

    # Dry-run MUST exit 0 and emit zero files!
    dry_dir = tmp_path / "d3_dry"
    rc_dry = cli.main(
        [
            "--market",
            "US",
            "--smoke-synthetic",
            "--device",
            "cpu",
            "--output-dir",
            str(dry_dir),
            "--dry-run",
            "--synthetic-sessions",
            "180",
            "--synthetic-assets",
            "16",
        ]
    )
    assert rc_dry == 0
    assert not dry_dir.exists()


def test_cli_noise_purity_default_on_manifest_sha256_and_toggle_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_cli_module()
    parser = cli.build_arg_parser()
    ns_default = parser.parse_args(["--market", "US"])
    assert ns_default.enable_noise_purity is True
    ns_off = parser.parse_args(["--market", "US", "--no-enable-noise-purity"])
    assert ns_off.enable_noise_purity is False

    # 1. Default (--enable-noise-purity=True) emits noise_purity_features.npy + locked manifest
    out_on_a = tmp_path / "np_on_a"
    out_on_b = tmp_path / "np_on_b"
    for out_dir in (out_on_a, out_on_b):
        rc = cli.main(
            [
                "--market",
                "CN",
                "--smoke-synthetic",
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
                "--synthetic-sessions",
                "180",
                "--synthetic-assets",
                "18",
                "--seed",
                "77",
                "--export-npz",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["noise_purity_enabled"] is True
        assert payload["noise_purity_schema_version"] == NOISE_PURITY_SCHEMA_VERSION
        assert payload["noise_purity_n_features"] == NOISE_PURITY_DIM
        assert payload["total_features"] == ENRICHED_V2_FULL_DIM + NOISE_PURITY_DIM
        assert payload["noise_purity_all_finite"] is True
        assert payload["noise_purity_bit_exact_causal"] is True
        assert payload["noise_purity_d3_max_abs_corr"] < 0.85
        assert len(payload["dataset_sha256"]) == 64

    m_a = json.loads((out_on_a / "manifest.json").read_text(encoding="utf-8"))
    m_b = json.loads((out_on_b / "manifest.json").read_text(encoding="utf-8"))
    assert m_a["dataset_sha256"] == m_b["dataset_sha256"]
    assert m_a["noise_purity_schema_version"] == NOISE_PURITY_SCHEMA_VERSION
    assert m_a["noise_purity_feature_names"] == list(NOISE_PURITY_NAMES)
    assert m_a["noise_purity_memmap_file"] == "noise_purity_features.npy"
    assert m_a["noise_purity_causality_max_abs_diff"] == 0.0
    assert m_a["noise_purity_online_vs_batch_max_diff"] == 0.0
    assert m_a["max_epoch_day"] < PRE_2024_EPOCH_DAY_LIMIT
    assert (out_on_a / "noise_purity_features.npy").is_file()
    assert (out_on_a / "noise_purity_features_CN_fp32.npz").is_file()
    assert (out_on_a / "noise_purity_prefit_validation_gate_CN.json").is_file()
    assert (out_on_a / "universe_index_CN.npz").is_file()

    np_mm = np.load(out_on_a / "noise_purity_features.npy", mmap_mode="r")
    assert np_mm.shape == (180, 18, NOISE_PURITY_DIM)
    assert np_mm.dtype == np.float32
    assert np.isfinite(np_mm).all()

    # 2. --no-enable-noise-purity cleanly skips noise_purity_features.npy & records disabled state
    out_off = tmp_path / "np_off"
    rc_off = cli.main(
        [
            "--market",
            "CN",
            "--smoke-synthetic",
            "--device",
            "cpu",
            "--output-dir",
            str(out_off),
            "--synthetic-sessions",
            "180",
            "--synthetic-assets",
            "18",
            "--seed",
            "77",
            "--no-enable-noise-purity",
        ]
    )
    assert rc_off == 0
    payload_off = json.loads(capsys.readouterr().out)
    assert payload_off["noise_purity_enabled"] is False
    assert payload_off["noise_purity_schema_version"] is None
    assert payload_off["noise_purity_n_features"] == 0
    assert payload_off["total_features"] == ENRICHED_V2_FULL_DIM
    assert payload_off["dataset_sha256"] != m_a["dataset_sha256"]
    assert not (out_off / "noise_purity_features.npy").exists()
    m_off = json.loads((out_off / "manifest.json").read_text(encoding="utf-8"))
    assert m_off["noise_purity_enabled"] is False
    assert m_off["noise_purity_schema_version"] is None
    assert m_off["dataset_sha256"] == payload_off["dataset_sha256"]

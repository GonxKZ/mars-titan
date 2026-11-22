"""Pruebas exhaustivas para scripts/dgx_interval_calibration.py (Spec 4.1)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/dgx_interval_calibration.py"
SPEC = importlib.util.spec_from_file_location("dgx_interval_calibration", SCRIPT)
ic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ic)


def _make_exchangeable_dataset(
    rng: np.random.Generator,
    n_sessions: int,
    rows_per_session: int,
    *,
    session_std: float = 0.35,
    row_std: float = 1.0,
    signal_scale: float = 0.5,
    prediction_multiplier: float = 1.0,
    q10_offset: float = 0.5,
    q025_offset: float = 0.9,
) -> dict[str, np.ndarray]:
    """Genera un conjunto sintético con componente común por sesión."""
    n_rows = n_sessions * rows_per_session
    sessions = np.repeat(np.arange(n_sessions, dtype=np.int64), rows_per_session)
    signal = rng.normal(0.0, 1.0, size=n_rows)
    session_shock = np.repeat(
        rng.normal(0.0, session_std, size=n_sessions),
        rows_per_session,
    )
    row_noise = rng.normal(0.0, row_std, size=n_rows)

    true_center = signal_scale * signal
    target = true_center + session_shock + row_noise
    prediction = prediction_multiplier * true_center

    quantiles = np.column_stack(
        [
            prediction - q025_offset,
            prediction - q10_offset,
            prediction,
            prediction + q10_offset,
            prediction + q025_offset,
        ]
    )
    return {
        "target": target,
        "prediction": prediction,
        "sessions": sessions,
        "quantiles": quantiles,
    }


def test_lad_scale_exact_and_ties() -> None:
    """Verifica lad_scale en relaciones proporcionales, empates, ceros y signo opuesto."""
    prediction = np.array([1.0, 2.0, -3.0, 4.0])
    assert ic.lad_scale(prediction, 2.5 * prediction) == pytest.approx(2.5)
    assert ic.lad_scale([1.0, 4.0, 1.0], [1.0, 12.0, 100.0]) == pytest.approx(3.0)
    assert ic.lad_scale([2.0, 1.0, 1.0], [4.0, 6.0, 8.0]) == pytest.approx(2.0)
    assert ic.lad_scale([0.0, 0.0], [1.0, -1.0]) == 0.0
    assert ic.lad_scale([1.0, 2.0], [-1.0, -2.0]) == 0.0


def test_conformal_margin_hand_calculation_and_session_cdf_eliminates_overconservatism() -> None:
    """Verifica conformal_margin manual y que session_cdf_margin corrige el exceso de cobertura."""
    desired_scores = np.array(
        [
            4.0,
            -2.0,
            0.5,
            -1.0,
            1.5,
            -3.0,
            2.0,
            0.0,
            0.2,
            5.0,
            -1.0,
            0.8,
            3.0,
            0.0,
            2.5,
            1.0,
        ]
    )
    lower = np.full(16, -5.0, dtype=np.float64)
    upper = np.full(16, 5.0, dtype=np.float64)
    target = 5.0 + desired_scores
    sessions = np.repeat(np.array([10, 20, 30, 40], dtype=np.int64), 4)
    assert ic.conformal_margin(lower, upper, target, sessions, coverage=0.5) == pytest.approx(2.5)

    # En 300 sesiones intercambiables al 95 %, el doble cuantil da ~97.6 % mientras que la CDF
    # ponderada por sesión (rho=0.985) queda ajustada cerca de 95 %.
    rng = np.random.default_rng(2026)
    cal = _make_exchangeable_dataset(rng, n_sessions=300, rows_per_session=150)
    ev = _make_exchangeable_dataset(rng, n_sessions=300, rows_per_session=150)
    m_double = ic.conformal_margin(
        cal["quantiles"][:, 0], cal["quantiles"][:, 4], cal["target"], cal["sessions"], 0.95
    )
    m_cdf = ic.session_cdf_margin(
        cal["quantiles"][:, 0],
        cal["quantiles"][:, 4],
        cal["target"],
        cal["sessions"],
        0.95,
        rho=0.985,
    )
    assert m_cdf < m_double
    cov_cdf = float(
        np.mean(
            (ev["target"] >= ev["quantiles"][:, 0] - m_cdf)
            & (ev["target"] <= ev["quantiles"][:, 4] + m_cdf)
        )
    )
    assert 0.93 <= cov_cdf <= 0.968


def test_mondrian_asymmetric_cqr_r_strata_and_diagnostics() -> None:
    """Verifica estratos de Mondrian (3x3 para 80 %, 3 para 95 %) y CQR-r asimétrico."""
    rng = np.random.default_rng(42)
    n_sessions, rows_per_session = 60, 45
    n_rows = n_sessions * rows_per_session
    sessions = np.repeat(np.arange(n_sessions, dtype=np.int64), rows_per_session)

    # Volatilidad heterocedástica y asimetría positiva en el objetivo.
    vol = rng.uniform(0.5, 2.5, size=n_rows)
    liq = rng.uniform(10.0, 1000.0, size=n_rows)
    pred = rng.normal(0.0, 0.3, size=n_rows)
    skew_noise = (rng.exponential(scale=1.0, size=n_rows) - 1.0) * vol * 0.4
    target = 0.5 * pred + skew_noise
    q_base = np.column_stack([pred - 0.4, pred - 0.2, pred, pred + 0.2, pred + 0.4])

    mid = n_rows // 2
    cal = {
        "target": target[:mid],
        "prediction": pred[:mid],
        "sessions": sessions[:mid],
        "quantiles": q_base[:mid],
        "volatility": vol[:mid],
        "liquidity": liq[:mid],
    }
    ev = {
        "target": target[mid:],
        "prediction": pred[mid:],
        "sessions": sessions[mid:],
        "quantiles": q_base[mid:],
        "volatility": vol[mid:],
        "liquidity": liq[mid:],
    }

    strata_80, n_80 = ic.assign_mondrian_strata(
        cal["sessions"], 0.80, volatility=cal["volatility"], liquidity=cal["liquidity"]
    )
    strata_95, n_95 = ic.assign_mondrian_strata(
        cal["sessions"], 0.95, volatility=cal["volatility"], liquidity=cal["liquidity"]
    )
    assert n_80 == 9 and set(np.unique(strata_80)) == set(range(9))
    assert n_95 == 3 and set(np.unique(strata_95)) == set(range(3))

    calibrated = ic.recalibrate_mondrian_cqr_r(cal)
    assert calibrated["method"] == "mondrian_asymmetric_cqr_r"
    assert calibrated["intervals"][0]["n_strata"] == 9
    assert calibrated["intervals"][1]["n_strata"] == 3
    # La cola superior asimétrica (exponencial positiva) requiere mayor margen que la inferior.
    assert calibrated["intervals"][0]["q_hi"] > calibrated["intervals"][0]["q_lo"]

    evaluation = ic.evaluate(calibrated, ev)
    assert evaluation["raw_quantile_crossings"] == 0
    for iv in evaluation["intervals"]:
        assert iv["zero_crossings"] == 0
        assert iv["winkler"] < iv["winkler_raw"]
        assert 0.0 <= iv["worst_stratum_coverage"] <= iv["coverage"] <= 1.0
        assert "lower_miss_rate" in iv["tail_balance"]
        assert "lr_ind" in iv["christoffersen"] and 0.0 <= iv["christoffersen"]["p_value"] <= 1.0
        assert iv["session_coverage"]["se_nw"] >= 0.0

    # Verificar que los intervalos aplicados al 80 % están contenidos en los del 95 % sin cruces.
    applied = ic.apply(calibrated, ev)
    low80, hi80 = applied["intervals"][0]["lower"], applied["intervals"][0]["upper"]
    low95, hi95 = applied["intervals"][1]["lower"], applied["intervals"][1]["upper"]
    assert np.all(low95 <= low80 + 1e-12)
    assert np.all(low80 <= applied["prediction"] + 1e-12)
    assert np.all(applied["prediction"] <= hi80 + 1e-12)
    assert np.all(hi80 <= hi95 + 1e-12)


def test_causal_online_aci_respects_maturity_barrier_and_adapts_to_shock() -> None:
    """ACI causal respeta matures_at <= prediction_at y recupera cobertura tras choque."""
    rng = np.random.default_rng(99)
    cal = _make_exchangeable_dataset(rng, n_sessions=40, rows_per_session=30, row_std=0.3)
    ev = _make_exchangeable_dataset(rng, n_sessions=50, rows_per_session=30, row_std=1.2)
    n_ev = ev["target"].size
    day_us = 86_400_000_000
    ev["prediction_at"] = ev["sessions"] * day_us
    # Madurez con retraso de 2 días: en la sesión t solo han madurado sesiones u <= t - 2.
    ev["matures_at"] = (ev["sessions"] + 2) * day_us

    calibrated = ic.recalibrate_mondrian_cqr_r(cal, aci_gamma=0.015)
    static_eval = ic.evaluate(calibrated, ev, online_aci=False)
    aci_eval = ic.evaluate(calibrated, ev, online_aci=True)
    # Bajo un choque de volatilidad 4x, ACI causal amplía intervalos y mejora cobertura.
    assert aci_eval["intervals"][0]["coverage"] > static_eval["intervals"][0]["coverage"]

    # Si ninguna etiqueta ha madurado aún, ACI coincide bit a bit con la evaluación estática.
    ev_unmatured = dict(ev, matures_at=np.full(n_ev, 999 * day_us, dtype=np.int64))
    app_static = ic.apply(calibrated, ev_unmatured, online_aci=False)
    app_blocked = ic.apply(calibrated, ev_unmatured, online_aci=True)
    assert app_blocked["intervals"][0]["aci"]["matured_sessions_used"] == 0
    np.testing.assert_allclose(
        app_static["intervals"][0]["lower"], app_blocked["intervals"][0]["lower"]
    )
    np.testing.assert_allclose(
        app_static["intervals"][0]["upper"], app_blocked["intervals"][0]["upper"]
    )


def test_christoffersen_independence_detects_clustering() -> None:
    """El contraste de Christoffersen distingue rachas agrupadas frente a fallos alternados."""
    clustered = np.array([0] * 40 + [1] * 20 + [0] * 40, dtype=np.int64)
    dispersed = np.array([1 if i % 5 == 0 else 0 for i in range(100)], dtype=np.int64)
    res_clust = ic.christoffersen_test(clustered)
    res_disp = ic.christoffersen_test(dispersed)
    assert res_clust["lr_ind"] > 20.0 and res_clust["p_value"] < 1e-4
    assert res_disp["p_value"] > 0.05


def test_markdown_cli_and_screening_report_integration(tmp_path: Path) -> None:
    """Prueba formato Markdown en español, CLI directa e integración --calibration-report."""
    rng = np.random.default_rng(7)
    cal = _make_exchangeable_dataset(
        rng, n_sessions=20, rows_per_session=35, prediction_multiplier=4.0
    )
    ev = _make_exchangeable_dataset(
        rng, n_sessions=20, rows_per_session=35, prediction_multiplier=4.0
    )

    calibrated = ic.recalibrate_mondrian_cqr_r(cal)
    evaluation = ic.evaluate(calibrated, ev)
    md = ic.markdown(evaluation, "Titans-MAC")
    assert "Titans-MAC" in md and "80,0 %" in md and "95,0 %" in md
    assert re.search(r"\d\.\d", md) is None

    # Escribir parquets de campaña con 5 cuantiles y probar tanto la CLI como dgx_screening_report.
    state = tmp_path / "estado_q"
    run = state / "runs/titans_mac/2013/seed-42"
    run.mkdir(parents=True)
    stamp = pa.timestamp("us", tz="UTC")
    q_names = (
        "quantile_0025",
        "quantile_0100",
        "quantile_0500",
        "quantile_0900",
        "quantile_0975",
    )
    for split, ds in (("validation", cal), ("calibration", cal), ("evaluation", ev)):
        n = ds["target"].size
        ts = (1_357_000_000_000_000 + ds["sessions"] * 86_400_000_000).astype(np.int64)
        cols = {
            "sample_id": [f"US/A{i % 35:02d}/{ts[i]}" for i in range(n)],
            "market": ["US"] * n,
            "prediction_at": pa.array(ts, type=pa.int64()).cast(stamp),
            "target": ds["target"],
            "prediction": ds["prediction"],
        }
        for q_idx, q_col in enumerate(q_names):
            cols[q_col] = ds["quantiles"][:, q_idx]
        pq.write_table(pa.table(cols), run / f"{split}-predictions.parquet")

    queue = state / "queue"
    queue.mkdir()
    (queue / "titans_mac--2013--seed-42.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "model": "titans_mac",
                "tier": "core",
                "year": 2013,
                "seed": 42,
                "attempts": [{"seconds": 120.0}],
                "result": {"best_epoch": 4, "best_score": 0.44},
            }
        )
    )

    out_json = tmp_path / "cal_cli.json"
    rc = ic.main(
        [
            "--calibration",
            str(run / "calibration-predictions.parquet"),
            "--evaluation",
            str(run / "evaluation-predictions.parquet"),
            "--name",
            "titans_mac",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0 and out_json.is_file()

    # Integración con dgx_screening_report.py --calibration-report.
    sr_spec = importlib.util.spec_from_file_location(
        "dgx_screening_report", ROOT / "scripts/dgx_screening_report.py"
    )
    sr = importlib.util.module_from_spec(sr_spec)
    sr_spec.loader.exec_module(sr)
    out_sr = tmp_path / "informe_sr"
    assert (
        sr.main(
            [
                "--state",
                str(state),
                "--year",
                "2013",
                "--output",
                str(out_sr),
                "--calibration-report",
            ]
        )
        == 0
    )
    rep_doc = json.loads((out_sr / "report.json").read_text())
    origin = rep_doc["origins"][0]
    model_info = origin["models"]["titans_mac"]
    assert model_info["cov80_cqr"] is not None and model_info["cov95_cqr"] is not None
    assert "titans_mac" in origin["interval_calibration"]
    assert (
        origin["interval_calibration"]["titans_mac"]["mae_scaled"]
        < (origin["interval_calibration"]["titans_mac"]["mae_raw"])
    )

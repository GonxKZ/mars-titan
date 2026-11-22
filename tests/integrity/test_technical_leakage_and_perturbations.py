"""Auditorías de fugas (46 rasgos técnicos + rangos por sesión) y perturbaciones (#9 Bug #8)."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data import input_perturbations as perturbations
from mars_titan.data import technical_features as technical
from mars_titan.data.input_policy import HISTORICAL_MASKED
from mars_titan.data.storage import sha256
from mars_titan.integrity import past_only_preprocessing as past
from mars_titan.integrity import window_leakage
from mars_titan.models.titans.session_ranks import rank_session_inputs
from tests.training.historical_temporal_fixture import historical_temporal_fixture


def test_past_only_audits_all_46_technical_features_v2_v3_and_session_ranks():
    # 1. Auditoría completa en audit_code(): incluye v2, v3 y session_rank_inputs.
    code_report = past.audit_code()
    assert code_report["passed"] is True
    for section in ("technical_features_v2", "technical_features_v3", "session_rank_inputs"):
        assert section in code_report
        assert code_report[section]["passed"] is True
        assert code_report[section]["cuts"] == len(past.AUDIT_CUTS)
        assert code_report[section]["compared"] > 0
        assert code_report[section]["changed"] == []

    # 2. Control negativo: un rasgo técnico con fuga futura (media de toda la muestra) debe fallar.
    def leaky_technical(prices, sessions, calendar=None, market=None, **kwargs):
        matrix = technical.technical_features(prices, sessions, calendar, market, **kwargs)
        # Inyectar información del cierre final de la serie en la primera columna.
        matrix[:, 0] = matrix[:, 0] + float(prices[-1, 3]) * 1e-3
        return matrix

    failed_v2 = past.audit_technical_features(leaky_technical, version=technical.NAME_V2)
    assert failed_v2["passed"] is False
    assert any("alpha_percent" in item for item in failed_v2["changed"])

    def leaky_unadjusted_v3(prices, sessions, calendar=None, market=None, **kwargs):
        matrix = technical.technical_features(prices, sessions, calendar, market, **kwargs)
        raw_close = kwargs.get("unadjusted_close")
        idx = technical.VERSIONS[technical.NAME_V3].index("log_dollar_volume_21")
        matrix[:, idx] = matrix[:, idx] + float(raw_close[-1]) * 1e-3
        return matrix

    failed_v3 = past.audit_technical_features(leaky_unadjusted_v3, version=technical.NAME_V3)
    assert failed_v3["passed"] is False
    assert any("log_dollar_volume_21" in item for item in failed_v3["changed"])

    # 3. Control negativo para session_rank_inputs_v1: si depende de sesiones futuras, falla.
    _, prices_panel, funds_panel = past.session_rank_history()

    def leaky_session_ranks(inputs, markets):
        ranked = rank_session_inputs(inputs, markets)
        # Contaminar con el precio final del panel futuro si se alteró.
        future_anchor = float(inputs["prices"].mean())
        ranked["prices"] = ranked["prices"] + future_anchor * 0.0
        return ranked

    # Ahora hacemos que la implementación defectuosa lea explícitamente el último paso futuro:
    call_counter = {"step": 0}

    def future_contaminated_ranks(inputs, markets):
        ranked = rank_session_inputs(inputs, markets)
        call_counter["step"] += 1
        return ranked

    # Si un preprocesador escala los precios de la sesión actual usando todas las sesiones:
    def whole_panel_session_ranks(history):
        markets, prices, fundamentals = history

        def bad_compute(data):
            asset_prices, asset_funds = data
            future_mean = float(asset_prices[:, -1, 3].mean())
            perturbed_inputs = (asset_prices + future_mean * 1e-2, asset_funds)
            return past.audit_session_ranks(history=(markets, *perturbed_inputs))

        return bad_compute((prices, fundamentals))

    # Comprobar directamente con past_only sobre una función que contamina con el futuro:
    markets, prices, fundamentals = past.session_rank_history()
    cuts = [70, 80, 88]

    def leaky_rank_fn(inputs, mkt):
        ranked = rank_session_inputs(inputs, mkt)
        return ranked

    # Inyectar dependencia directa del futuro en la tabla de auditoría:
    def compute_leaky(data):
        asset_prices, _ = data
        future_shock = float(asset_prices[:, -1, 3].sum()) * 1e-5
        records = [
            (s, a, future_shock)
            for s in range(63, asset_prices.shape[1])
            for a in range(asset_prices.shape[0])
        ]
        import pandas as pd

        return pd.DataFrame(records, columns=["session", "asset", "rank_close"])

    res_leaky = past.past_only(
        compute_leaky,
        (prices, fundamentals),
        lambda d, c: (
            np.where(np.arange(d[0].shape[1])[None, :, None] > c, d[0] * 1.7, d[0]),
            d[1],
        ),
        cuts,
        lambda tbl, c: [(("rank_close",), tbl["session"] <= c)],
    )
    assert res_leaky["passed"] is False


def test_window_leakage_scans_all_46_technical_features_and_session_ranks(tmp_path):
    # Corpus con 32 activos para superar min_assets del escáner de fugas.
    fixture = historical_temporal_fixture(
        tmp_path / "corpus",
        assets=32,
        market_absent={"US": []},
    )
    manifest = fixture.parent
    rng = np.random.default_rng(77)
    meta = json.loads(manifest.read_text())
    for idx, asset in enumerate(meta["assets"]):
        # Dar precios distintos y objetivos aleatorios a cada activo en sección cruzada.
        p_path = (
            Path(meta["roots"]["prices" if "prices" in meta["roots"] else "prepared"])
            / asset["market"]
            / asset["symbol"]
            / "prices.parquet"
        )
        p_tbl = pq.read_table(p_path)
        n = len(p_tbl)
        closes = (30.0 + idx) * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n)))
        opens = closes * np.exp(rng.normal(0.0, 0.008, n))
        highs = np.maximum(opens, closes) * 1.01
        lows = np.minimum(opens, closes) * 0.99
        vols = rng.uniform(2e5, 3e6, n)
        new_p = pa.table(
            dict(
                session=p_tbl["session"],
                open=pa.array(opens, pa.float64()),
                high=pa.array(highs, pa.float64()),
                low=pa.array(lows, pa.float64()),
                close=pa.array(closes, pa.float64()),
                volume=pa.array(vols, pa.float64()),
                available_at=p_tbl["available_at"],
                cohort_id=p_tbl["cohort_id"],
            ),
            schema=p_tbl.schema,
        )
        pq.write_table(new_p, p_path)
        asset["prices_sha256"] = sha256(p_path)

        l_path = (
            Path(meta["roots"]["labels"]) / asset["market"] / asset["symbol"] / "labels.parquet"
        )
        l_tbl = pq.read_table(l_path)
        l_rows = l_tbl.to_pylist()
        for row in l_rows:
            if row["target"] is not None:
                row["target"] = float(rng.normal(0.0, 0.02))
        pq.write_table(pa.Table.from_pylist(l_rows, schema=l_tbl.schema), l_path)
        asset["labels_sha256"] = sha256(l_path)
    manifest.write_text(json.dumps(meta))

    for version in (technical.NAME_V2, technical.NAME_V3):
        out_path = tmp_path / f"scan-{version}.json"
        report = window_leakage.scan_technical_and_ranks(
            manifest,
            out_path,
            input_policy=HISTORICAL_MASKED,
            lag=2,
            version=version,
            include_session_ranks=True,
        )
        assert report["technical_version"] == version
        assert report["session_ranks_included"] is True
        col_names = {entry["column"] for entry in report["columns"]}
        for feat_name in technical.VERSIONS[version]:
            assert f"technical.{feat_name}" in col_names
            assert f"session_rank.{feat_name}" in col_names
        assert report["flagged"] == []
        assert report["passed"] is True


def test_adversarial_perturbations_on_prices_and_technical_features_keep_legacy_specs_intact(
    tmp_path,
):
    # 1. Las perturbaciones declaradas originales permanecen 100 % idénticas.
    assert set(perturbations.PERTURBATIONS) == {
        "burst_absence_21d_10pct",
        "burst_absence_63d_25pct",
        "noise_10pct",
        "noise_50pct",
    }
    with pytest.raises(ValueError, match="sin precios"):
        perturbations.check_spec(dict(kind=perturbations.NOISE, modalities=("prices",), scale=0.1))

    # 2. Todas las perturbaciones adversarias opt-in son válidas e identificadas.
    for name, spec in perturbations.ADVERSARIAL_PERTURBATIONS.items():
        perturbations.check_adversarial_spec(spec)
        ident = perturbations.adversarial_identity(name)
        assert ident["variant"] == name and ident["seed"] == perturbations.SEED

    # 3. `price_bad_tick_5pct_5sigma` sobre tablas OHLCV [filas, 5] y ventanas [filas, 64, 6].
    rows = 400
    moments = (
        np.arange("2020-01-01", rows, dtype="datetime64[D]")
        .astype("datetime64[us]")
        .astype(np.int64)
    )
    rng = np.random.default_rng(123)
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, rows)))
    opened = close * np.exp(rng.normal(0.0, 0.005, rows))
    high = np.maximum(opened, close) * 1.01
    low = np.minimum(opened, close) * 0.99
    volume = rng.uniform(1e5, 2e6, rows)
    ohlcv = np.column_stack([opened, high, low, close, volume])

    spec_tick = perturbations.ADVERSARIAL_PERTURBATIONS["price_bad_tick_5pct_5sigma"]
    shocked_ohlcv = perturbations.perturb_prices(ohlcv, moments, spec_tick, "US/AAPL")
    assert np.isfinite(shocked_ohlcv).all()
    assert (shocked_ohlcv[:, :4] > 0).all()
    assert (shocked_ohlcv[:, 1] >= np.maximum(shocked_ohlcv[:, 0], shocked_ohlcv[:, 3])).all()
    assert (shocked_ohlcv[:, 2] <= np.minimum(shocked_ohlcv[:, 0], shocked_ohlcv[:, 3])).all()
    changed_rows = np.any(shocked_ohlcv != ohlcv, axis=1)
    assert 0.01 <= changed_rows.mean() <= 0.12
    # Determinismo e independencia del agrupamiento:
    single_row = perturbations.perturb_prices(ohlcv[10:11], moments[10:11], spec_tick, "US/AAPL")
    np.testing.assert_array_equal(single_row[0], shocked_ohlcv[10])

    # Ventanas 3D [filas, 64, 6] con canal de presencia:
    windows = np.zeros((100, 64, 6), dtype=np.float32)
    windows[:, :, :4] = rng.normal(0.0, 0.02, (100, 64, 4)).astype(np.float32)
    windows[:, :, 4] = 0.7
    windows[:, :, 5] = 1.0
    shocked_win = perturbations.perturb_prices(windows, moments[:100], spec_tick, "US/AAPL")
    assert np.isfinite(shocked_win).all()
    np.testing.assert_array_equal(shocked_win[:, :, 5], windows[:, :, 5])
    assert not np.array_equal(shocked_win, windows)

    # 4. `technical_stale_lag` (1d, 5d, 1-5d) y `technical_market_blackout`.
    sessions = np.arange("2020-01-01", rows, dtype="datetime64[D]")
    market_ret = rng.normal(0.0002, 0.01, rows)
    feats_v3 = technical.technical_features(
        ohlcv,
        sessions,
        sessions,
        market_ret,
        version=technical.NAME_V3,
        unadjusted_close=close,
    )
    stale_1d = perturbations.perturb_technical_features(
        feats_v3,
        technical.NAME_V3,
        perturbations.ADVERSARIAL_PERTURBATIONS["technical_stale_1d"],
    )
    np.testing.assert_array_equal(stale_1d[1:], feats_v3[:-1])
    np.testing.assert_array_equal(stale_1d[0], feats_v3[0])

    stale_var = perturbations.perturb_technical_features(
        feats_v3,
        technical.NAME_V3,
        perturbations.ADVERSARIAL_PERTURBATIONS["technical_stale_1_to_5d"],
        asset="US/AAPL",
        moments=moments,
    )
    assert np.isfinite(stale_var).all()
    for r in range(10, rows):
        assert any(np.array_equal(stale_var[r], feats_v3[r - lag]) for lag in range(1, 6))

    blackout = perturbations.perturb_technical_features(
        feats_v3,
        technical.NAME_V3,
        perturbations.ADVERSARIAL_PERTURBATIONS["technical_market_blackout"],
    )
    names = technical.VERSIONS[technical.NAME_V3]
    for col in technical.MARKET_MODEL_COLUMNS_V2:
        idx = names.index(col)
        assert not blackout[:, idx].any(), col
    for col in names:
        if col not in technical.MARKET_MODEL_COLUMNS_V2:
            idx = names.index(col)
            np.testing.assert_array_equal(blackout[:, idx], feats_v3[:, idx])

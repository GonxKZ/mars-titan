"""Abstención neutral `neutral_abstention_v1` (A2 del estudio de variantes, #742 y #748).

La fase 0 (#743) indica que las predicciones de los pilotos son demasiado amplias para lo
que ordenan. Esta etapa no cambia el modelo ni sus pesos. Emite la mediana solo cuando el
intervalo central calibrado excluye el cero y emite cero en otro caso:

    l_i = q_bajo,i − Q_g,   u_i = q_alto,i + Q_g,
    ŷ_i = m_i si l_i > 0 o u_i < 0,   ŷ_i = 0 en otro caso.

Q_g es la corrección CQR del mercado g (`calibration.conformal_quantiles`), ajustada solo con
la partición de calibración (G) y congelada antes de abrir la evaluación. El intervalo
declarado por defecto es [q0,1, q0,9], de cobertura nominal 0,8. Es la misma afirmación de
signo que `forecast_scores` cuenta como `commitments`. La regla de orden de la CQR mantiene la
mediana dentro del intervalo calibrado, así que la predicción emitida tiene su mismo signo.

Los controles se abstienen en el mismo número de filas de cada sesión que la variante. La
cobertura coincide así sesión a sesión y solo cambia qué filas quedan en cero:

- `random`: filas al azar, con un generador propio por semilla del modelo.
- `small_prediction`: las de menor |mediana|.
- `past_volatility`: las de mayor volatilidad pasada del residuo del activo, la raíz de la
  media de los cuadrados de sus últimas etiquetas ya maduras al emitir.
- `seed_disagreement`: las de mayor desviación típica de la mediana entre semillas, que
  emiten todas en el mismo instante.

Los empates y las puntuaciones no definidas se resuelven por la posición canónica del panel,
con las no definidas al final. Si la variante no supera a estos controles, el intervalo
calibrado no decide mejor que una regla trivial dónde abstenerse y la variante se descarta.
"""

import hashlib
import json
import math

import numpy as np

from mars_titan.calibration import conformal_quantiles as cqr
from mars_titan.environments.cohorts import FINAL_TEST_START_US
from mars_titan.evaluation import abstention_coverage, forecast_scores
from mars_titan.evaluation.forecast_panel import ForecastPanel, central_intervals

IDENTITY = "neutral_abstention_v1"
SCHEMA_VERSION = 1
CONTROLS = ("random", "small_prediction", "past_volatility", "seed_disagreement")
POLICIES = ("interval_zero_v1", "crc_dual_sign_v1")
DEFAULT_RISK_LEVELS = (0.15, 0.20, 0.25)
# Configuración declarada por defecto. El mínimo de filas es el de las comparaciones
# walk-forward y la ventana de volatilidad la de la mediana pasada de la fase 0.
DEFAULT = dict(
    nominal=0.8,
    min_rows=1000,
    random_seed=20261023,
    volatility_window=60,
    volatility_min_labels=20,
)
_OPTIONAL_CRC_KEYS = {
    "policy",
    "risk_levels",
    "active_risk",
    "epistemic_lambda",
    "require_dual_sign",
}
_RECORD = {
    "schema_version",
    "identity",
    "config",
    "fitted_until",
    "calibrator",
    "calibrator_sha256",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checked_config(config):
    """Validar la configuración declarada de la etapa y devolver una copia."""
    _require(isinstance(config, dict), "La configuración debe ser un diccionario")
    _require(
        set(DEFAULT).issubset(config) and set(config).issubset(set(DEFAULT) | _OPTIONAL_CRC_KEYS),
        f"La abstención neutral declara exactamente {sorted(DEFAULT)}",
    )
    if "policy" in config:
        _require(config["policy"] in POLICIES, f"policy debe ser una de {POLICIES}")
    if "risk_levels" in config:
        levels = config["risk_levels"]
        _require(
            isinstance(levels, (list, tuple))
            and len(levels) >= 1
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1
                for v in levels
            ),
            "risk_levels debe ser una secuencia no vacía de niveles en (0, 1)",
        )
    if "active_risk" in config:
        _require(
            isinstance(config["active_risk"], (int, float))
            and not isinstance(config["active_risk"], bool)
            and 0 < float(config["active_risk"]) < 1,
            "active_risk debe estar en (0, 1)",
        )
    if "epistemic_lambda" in config:
        _require(
            isinstance(config["epistemic_lambda"], (int, float))
            and not isinstance(config["epistemic_lambda"], bool)
            and float(config["epistemic_lambda"]) >= 0.0,
            "epistemic_lambda debe ser >= 0",
        )
    if "require_dual_sign" in config:
        _require(type(config["require_dual_sign"]) is bool, "require_dual_sign debe ser booleano")
    window = config["volatility_window"]
    _require(
        type(config["nominal"]) is float and 0 < config["nominal"] < 1,
        "La cobertura nominal debe ser un decimal en (0, 1)",
    )
    _require(
        type(config["min_rows"]) is int and 1 <= config["min_rows"] <= 10_000_000,
        "El mínimo de filas de la CQR debe ser un entero positivo",
    )
    _require(
        type(config["random_seed"]) is int and 0 <= config["random_seed"] < 2**32,
        "La semilla del control aleatorio debe ser un entero de 32 bits",
    )
    _require(
        type(window) is int
        and 1 <= window <= 10_000
        and type(config["volatility_min_labels"]) is int
        and 1 <= config["volatility_min_labels"] <= window,
        "La ventana de volatilidad y su mínimo de etiquetas no son válidos",
    )
    out = dict(config)
    if "risk_levels" in out:
        out["risk_levels"] = [float(v) for v in out["risk_levels"]]
    return out


def _instants(values, rows, name):
    values = np.asarray(values)
    _require(
        values.shape == (rows,) and values.dtype.kind in "iu",
        f"{name} debe tener una fila por predicción en microsegundos UTC",
    )
    _require(
        values.dtype.kind != "u" or np.all(values <= np.iinfo(np.int64).max),
        f"{name} supera el rango de microsegundos UTC con signo",
    )
    values = values.astype(np.int64)
    _require(np.all(values < FINAL_TEST_START_US), f"{name} entra en el test reservado de 2024")
    return values


def _median(panel):
    """Mediana emitida, que debe ser la predicción puntual del modelo."""
    _require(
        isinstance(panel, ForecastPanel) and panel.levels is not None and 0.5 in panel.levels,
        "La abstención neutral necesita un panel con cuantiles y mediana",
    )
    median = panel.quantiles[:, panel.levels.index(0.5)]
    _require(
        np.array_equal(panel.prediction, median),
        "La predicción puntual del panel no es su mediana",
    )
    return median


def _groups(panel):
    return np.asarray(panel.markets)[panel.market]


def fit(panel, matures_at, config=None):
    """Ajustar la CQR por mercado con la partición de calibración y congelar la etapa.

    `matures_at` es la madurez de cada etiqueta en el orden canónico del panel. Su máximo
    queda en el registro y ninguna emisión anterior podrá usar esta calibración.
    """
    config = checked_config(DEFAULT if config is None else config)
    _median(panel)
    matures_at = _instants(matures_at, panel.rows, "La madurez de calibración")
    _require(
        np.all(matures_at > panel.prediction_at),
        "Cada etiqueta debe madurar después de su predicción",
    )
    panel.interval(config["nominal"])
    nominals = [
        round(panel.levels[upper] - panel.levels[lower], 12)
        for lower, upper in central_intervals(panel.levels)
    ]
    calibrator = cqr.fit_conformal_quantiles(
        panel.target,
        panel.quantiles,
        _groups(panel),
        levels=panel.levels,
        nominals=nominals,
        min_rows=config["min_rows"],
    )
    return dict(
        schema_version=SCHEMA_VERSION,
        identity=IDENTITY,
        config=config,
        fitted_until=int(matures_at.max()),
        calibrator=calibrator,
        calibrator_sha256=cqr.calibrator_sha256(calibrator),
    )


def checked_record(record):
    """Comprobar un registro congelado, también tras leerlo de JSON."""
    _require(
        isinstance(record, dict)
        and set(record) == _RECORD
        and record["schema_version"] == SCHEMA_VERSION
        and record["identity"] == IDENTITY
        and type(record["fitted_until"]) is int
        and record["fitted_until"] < FINAL_TEST_START_US,
        "El registro de la abstención neutral no conserva su contrato",
    )
    checked_config(record["config"])
    _require(
        cqr.calibrator_sha256(record["calibrator"]) == record["calibrator_sha256"],
        "La calibración del registro no coincide con su huella",
    )
    return record


def stage_sha256(record):
    """Huella de la etapa congelada: configuración, calibración y madurez del ajuste."""
    return hashlib.sha256(_canonical(checked_record(record)).encode()).hexdigest()


def apply(record, panel):
    """Predicción emitida y filas abstenidas de un tramo posterior, sin leer sus objetivos."""
    record = checked_record(record)
    _median(panel)
    _require(
        tuple(record["calibrator"]["levels"]) == panel.levels,
        "El panel no emite los niveles calibrados",
    )
    _require(
        int(panel.prediction_at.min()) >= record["fitted_until"],
        "La calibración usa etiquetas que maduran después de una emisión evaluada",
    )
    calibrated, _ = cqr.apply_conformal_quantiles(
        record["calibrator"], panel.quantiles, _groups(panel)
    )
    return emit_calibrated(panel, calibrated, record["config"]["nominal"])


def emit_calibrated(panel, calibrated, nominal):
    """Emitir la mediana donde el intervalo calibrado excluye el cero y cero en el resto.

    `nominal` es la cobertura del intervalo que decide. `calibrated` son los cuantiles ya
    calibrados en el orden canónico del panel, por la CQR de esta etapa o por otra
    calibración posterior como la de A3. Devuelve la predicción emitida y las filas
    abstenidas.
    """
    median = _median(panel)
    calibrated = np.asarray(calibrated)
    _require(
        calibrated.shape == panel.quantiles.shape,
        "Los cuantiles calibrados no tienen la forma de los del panel",
    )
    lower, upper = panel.interval(nominal)
    claim = (calibrated[:, lower] > 0) | (calibrated[:, upper] < 0)
    return np.where(claim, median, 0.0), ~claim


def matched_abstention(panel, abstained, score, *, eligible=None):
    """Abstenerse en tantas filas de cada sesión como `abstained`, las de mayor `score`.

    Una puntuación NaN no está definida y queda detrás de todas las definidas. Los empates
    siguen el orden canónico de las filas. La ordenación por sesión es la de
    `forecast_scores`, medida un 30 % más rápida que `np.lexsort` con un millón de filas.
    Si se declara `eligible`, las demás filas siempre se abstienen y no consumen el
    presupuesto de las elegibles. Así una mediana nula no reduce las llamadas de un control.
    """
    abstained = np.asarray(abstained)
    score = np.asarray(score, dtype=np.float64)
    _require(
        abstained.shape == score.shape == (panel.rows,) and abstained.dtype == bool,
        "La abstención y la puntuación deben tener una fila por predicción",
    )
    _require(not np.isinf(score).any(), "La puntuación de un control no puede ser infinita")
    if eligible is not None:
        eligible = np.asarray(eligible)
        _require(
            eligible.shape == (panel.rows,) and eligible.dtype == bool,
            "La elegibilidad del control debe ser una máscara por fila",
        )
        abstained = abstained & eligible
    counts = np.bincount(panel.session[abstained], minlength=panel.sessions)
    key = np.where(np.isnan(score), np.inf, -score)
    order, position = forecast_scores._within_session_order(panel, key)
    if eligible is not None and not eligible.all():
        active = eligible[order]
        prefix = np.cumsum(active)
        before = prefix[panel.session_starts] - active[panel.session_starts]
        position = prefix - np.repeat(before, panel.session_samples) - 1
    rank = np.empty(panel.rows, dtype=np.int64)
    rank[order] = position
    chosen = rank < counts[panel.session]
    return chosen if eligible is None else chosen | ~eligible


def _rolling_rms(values, window):
    """RMS móvil en O(n), sin restar acumulaciones dominadas por datos ya descartados.

    Una ventana ocupa como mucho dos bloques de anchura `window`. Se unen las normas de
    su sufijo izquierdo y su prefijo derecho con `hypot`. Los prefijos iniciales solo
    usan su propio bloque. Escalar antes de acumular evita elevar retornos grandes al cuadrado.
    """
    if not len(values):
        return np.empty(0, dtype=np.float64)
    scaled = np.pad(np.abs(values) / np.sqrt(window), (0, -len(values) % window)).reshape(
        -1, window
    )
    prefix = np.hypot.accumulate(scaled, axis=1).ravel()
    suffix = np.hypot.accumulate(scaled[:, ::-1], axis=1)[:, ::-1].ravel()
    last = np.arange(len(values))
    first = np.maximum(last + 1 - window, 0)
    count = last + 1 - first
    crossing = first // window != last // window
    norms = prefix[: len(values)].copy()
    norms[crossing] = np.hypot(suffix[first[crossing]], prefix[last[crossing]])
    result = norms / np.sqrt(count / window)
    _require(np.isfinite(result).all(), "La volatilidad calculada no es finita")
    return result


def past_volatility(assets, prediction_at, history, *, window, min_labels):
    """Raíz de la media de los cuadrados de las últimas etiquetas maduras de cada activo.

    `history` es un diccionario con `asset_id`, `target` y `matures_at` de las etiquetas que
    puede leer la ventana: sus particiones anteriores y la propia evaluación. Para una fila
    emitida en t solo cuentan las del mismo activo con madurez <= t, las `window` más
    recientes por madurez. Con menos de `min_labels` el valor es NaN.
    """
    _require(
        type(window) is int
        and 1 <= window <= 10_000
        and type(min_labels) is int
        and 1 <= min_labels <= window,
        "La ventana de volatilidad y su mínimo de etiquetas no son válidos",
    )
    assets = np.asarray(assets, dtype=str)
    rows = len(assets)
    prediction_at = _instants(prediction_at, rows, "Los instantes de emisión")
    labels = np.asarray(history["asset_id"], dtype=str)
    target = np.asarray(history["target"], dtype=np.float64)
    matures_at = _instants(history["matures_at"], len(labels), "La madurez del historial")
    _require(
        assets.ndim == labels.ndim == 1 and target.shape == labels.shape,
        "El historial necesita activo, objetivo y madurez alineados",
    )
    _require(np.isfinite(target).all(), "El historial contiene objetivos no finitos")
    result = np.full(rows, np.nan)
    if not rows:
        return result
    order = np.lexsort((matures_at, labels))
    labels, target, matures_at = labels[order], target[order], matures_at[order]
    _require(
        not np.any((labels[1:] == labels[:-1]) & (matures_at[1:] == matures_at[:-1])),
        "Un activo tiene dos etiquetas que maduran en el mismo instante",
    )
    queries = np.argsort(assets, kind="stable")
    names = assets[queries]
    starts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
    for begin, end in zip(starts, np.r_[starts[1:], rows], strict=True):
        selected = queries[begin:end]
        low = np.searchsorted(labels, names[begin], side="left")
        high = np.searchsorted(labels, names[begin], side="right")
        seen = np.searchsorted(matures_at[low:high], prediction_at[selected], side="right")
        defined = np.minimum(seen, window) >= min_labels
        rms = _rolling_rms(target[low:high], window)
        result[selected[defined]] = rms[seen[defined] - 1]
    return result


def seed_disagreement(panels):
    """Desviación típica de la mediana entre semillas, fila a fila, sobre la misma población."""
    _require(
        isinstance(panels, (list, tuple)) and len(panels) >= 2,
        "El desacuerdo entre semillas necesita al menos dos semillas",
    )
    first = panels[0].cohort_sha256
    _require(
        all(panel.cohort_sha256 == first for panel in panels),
        "Las semillas no evalúan las mismas filas",
    )
    return np.column_stack([_median(panel) for panel in panels]).std(axis=1)


def control_scores(record, panel, *, stream, volatility, disagreement):
    """Puntuación de cada control. Una fila con mayor puntuación se abstiene antes."""
    config = checked_record(record)["config"]
    _require(type(stream) is int and stream >= 0, "El flujo aleatorio es la semilla del modelo")
    generator = np.random.default_rng(np.random.SeedSequence([config["random_seed"], stream]))
    return dict(
        random=generator.random(panel.rows),
        small_prediction=-np.abs(_median(panel)),
        past_volatility=np.asarray(volatility, dtype=np.float64),
        seed_disagreement=np.asarray(disagreement, dtype=np.float64),
    )


def emit(record, panel, *, stream, volatility, disagreement):
    """Predicciones de la variante y de sus controles, con su cobertura de llamadas.

    `volatility` y `disagreement` son las puntuaciones de `past_volatility` y
    `seed_disagreement` en el orden canónico del panel, y `stream` la semilla del modelo.
    Las predicciones no leen objetivos. La cobertura de llamadas del registro sí los usa,
    con la definición de `abstention_coverage`.
    """
    prediction, abstained = apply(record, panel)
    median = _median(panel)
    scores = control_scores(
        record, panel, stream=stream, volatility=volatility, disagreement=disagreement
    )
    outputs = {IDENTITY: prediction}
    eligible = median != 0
    for name in CONTROLS:
        chosen = matched_abstention(panel, abstained, scores[name], eligible=eligible)
        outputs[name] = np.where(chosen, 0.0, median)
    eligible = int(np.count_nonzero(panel.target != 0))
    coverage = {
        name: abstention_coverage.call_coverage(
            np.count_nonzero((values != 0) & (panel.target != 0)), eligible
        )
        for name, values in outputs.items()
    }
    summary = dict(
        identity=IDENTITY,
        stage_sha256=stage_sha256(record),
        rows=panel.rows,
        sessions=panel.sessions,
        abstained_rows=int(np.count_nonzero(abstained)),
        undefined_volatility_rows=int(np.count_nonzero(np.isnan(scores["past_volatility"]))),
        call_coverage=coverage,
    )
    return outputs, summary


def shift_to_tradable_z(
    prediction_y,
    lower_y,
    upper_y,
    alpha,
    *,
    has_market_model=None,
):
    """Desplaza causalmente predicciones e intervalos de ``y`` al espacio operable ``z = y + alpha``.

    Como ``alpha_i`` pertenece a ``F_t`` en ``prediction_at``, la cobertura conformal en muestra
    finita de ``[L^y_i, U^y_i]`` para ``y_i`` se transfiere exactamente a
    ``[L^z_i, U^z_i] = [L^y_i + alpha_i, U^y_i + alpha_i]`` para ``z_i = y_i + alpha_i``.
    Las filas con ``has_market_model == 0`` o ``alpha`` no finito quedan marcadas como no válidas.
    """
    pred_y = np.asarray(prediction_y, dtype=np.float64)
    low_y = np.asarray(lower_y, dtype=np.float64)
    high_y = np.asarray(upper_y, dtype=np.float64)
    alp = np.asarray(alpha, dtype=np.float64)
    _require(
        pred_y.ndim == 1 and pred_y.shape == low_y.shape == high_y.shape == alp.shape,
        "prediction_y, lower_y, upper_y y alpha deben ser vectores 1D de igual longitud",
    )
    valid = np.isfinite(pred_y) & np.isfinite(low_y) & np.isfinite(high_y) & np.isfinite(alp)
    if has_market_model is not None:
        mm = np.asarray(has_market_model)
        _require(mm.shape == pred_y.shape, "has_market_model debe tener la misma longitud")
        valid = valid & (mm > 0)
    safe_alpha = np.where(valid, alp, 0.0)
    pred_z = np.where(valid, pred_y + safe_alpha, 0.0)
    low_z = np.where(valid, low_y + safe_alpha, 0.0)
    high_z = np.where(valid, high_y + safe_alpha, 0.0)
    return dict(
        prediction_z=pred_z,
        lower_z=low_z,
        upper_z=high_z,
        valid_market_model=valid,
    )


def crc_confidence_score(
    prediction_z,
    lower_z,
    upper_z,
    *,
    epistemic_std=None,
    epistemic_lambda=1.0,
    eps=1e-6,
):
    """Puntuación de confianza combinando incertidumbre aleatórica (anchura) y epistémica.

    ``m^z_i = (|z_hat_i| / max(U^z_i - L^z_i, eps)) * (1 + lambda_ep * sigma_ep_i / d_i)**(-1)``.
    """
    pred_z = np.asarray(prediction_z, dtype=np.float64)
    low_z = np.asarray(lower_z, dtype=np.float64)
    high_z = np.asarray(upper_z, dtype=np.float64)
    _require(
        pred_z.ndim == 1 and pred_z.shape == low_z.shape == high_z.shape,
        "prediction_z, lower_z y upper_z deben tener la misma forma 1D",
    )
    width = np.maximum(high_z - low_z, float(eps))
    aleatoric_ratio = np.abs(pred_z) / width
    if epistemic_std is None:
        penalty = np.ones_like(pred_z)
    else:
        ep = np.asarray(epistemic_std, dtype=np.float64)
        _require(ep.shape == pred_z.shape, "epistemic_std debe coincidir con prediction_z")
        ep_clean = np.where(np.isfinite(ep), np.maximum(ep, 0.0), np.inf)
        penalty = 1.0 / (1.0 + float(epistemic_lambda) * (ep_clean / width))
    score = np.where(
        np.isfinite(aleatoric_ratio) & np.isfinite(penalty), aleatoric_ratio * penalty, 0.0
    )
    return score


def _hard_abstention_gate(
    prediction_y,
    lower_y,
    upper_y,
    prediction_z,
    lower_z,
    upper_z,
    *,
    valid_market_model,
    family_predictions=None,
    require_dual_sign=True,
):
    """Máscara fail-closed: exige exclusión de cero, acuerdo de familias y modelo de mercado."""
    z_excludes_zero = (lower_z > 0.0) | (upper_z < 0.0)
    z_nonzero = prediction_z != 0.0
    eligible = valid_market_model & z_excludes_zero & z_nonzero
    if require_dual_sign:
        y_excludes_zero = (lower_y > 0.0) | (upper_y < 0.0)
        same_sign_yz = np.sign(prediction_y) == np.sign(prediction_z)
        eligible = eligible & y_excludes_zero & same_sign_yz
    if family_predictions is not None:
        fam = np.asarray(family_predictions, dtype=np.float64)
        _require(
            fam.ndim == 2 and fam.shape[0] == prediction_z.shape[0],
            "family_predictions debe tener forma [filas, familias]",
        )
        finite_fam = np.isfinite(fam).all(axis=1)
        signs = np.sign(fam)
        all_pos = np.all(signs > 0, axis=1)
        all_neg = np.all(signs < 0, axis=1)
        family_agrees = finite_fam & (all_pos | all_neg) & (signs[:, 0] == np.sign(prediction_z))
        eligible = eligible & family_agrees
    return eligible


def calibrate_crc_threshold(
    confidence,
    prediction_z,
    target_z,
    eligible,
    alpha_risk,
):
    """Selecciona el menor umbral ``tau*`` en calibración con control de riesgo conformal.

    Garantiza ``(sum_{m_i >= tau} 1{sign(z_hat_i) != sign(z_i)} + 1) / (N_tau + 1) <= alpha_risk``.
    Si ningún umbral lo cumple, devuelve ``inf`` (abstención fail-closed total).
    """
    conf = np.asarray(confidence, dtype=np.float64)
    pred_z = np.asarray(prediction_z, dtype=np.float64)
    targ_z = np.asarray(target_z, dtype=np.float64)
    elig = np.asarray(eligible, dtype=bool)
    risk = float(alpha_risk)
    _require(0.0 < risk < 1.0, "alpha_risk debe estar en (0, 1)")

    active_idx = np.flatnonzero(elig & np.isfinite(conf))
    if active_idx.size == 0:
        return float("inf")

    c_act = conf[active_idx]
    err_act = (np.sign(pred_z[active_idx]) != np.sign(targ_z[active_idx])).astype(np.float64)

    # Ordenar de mayor a menor confianza para evaluar todos los umbrales candidatos en O(N log N).
    desc_order = np.argsort(-c_act, kind="mergesort")
    c_desc = c_act[desc_order]
    err_desc = err_act[desc_order]
    cum_errors = np.cumsum(err_desc)
    counts = np.arange(1, c_desc.size + 1, dtype=np.float64)
    crc_risks = (cum_errors + 1.0) / (counts + 1.0)

    # Localizar los puntos donde cambia el valor de umbral (empates se incluyen juntos).
    is_last_of_tie = np.r_[c_desc[:-1] != c_desc[1:], True]
    valid_positions = np.flatnonzero(is_last_of_tie & (crc_risks <= risk))
    if valid_positions.size == 0:
        return float("inf")
    # El mayor índice en orden decreciente corresponde al menor umbral tau* que cumple la cota.
    best_pos = int(valid_positions[-1])
    return float(c_desc[best_pos])


def fit_crc_dual_sign(
    calibration_panel,
    matures_at,
    alpha_cal,
    *,
    has_market_model_cal=None,
    epistemic_std_cal=None,
    family_predictions_cal=None,
    risk_levels=DEFAULT_RISK_LEVELS,
    active_risk=0.20,
    epistemic_lambda=1.0,
    require_dual_sign=True,
    config=None,
):
    """Ajusta CQR + Conformal Risk Control (CRC) dual `y`/`z` estrictamente en `calibration`."""
    base_cfg = dict(DEFAULT if config is None else config)
    base_cfg.update(
        policy="crc_dual_sign_v1",
        risk_levels=list(risk_levels),
        active_risk=float(active_risk),
        epistemic_lambda=float(epistemic_lambda),
        require_dual_sign=bool(require_dual_sign),
    )
    record = fit(calibration_panel, matures_at, base_cfg)
    calibrated_q, _ = cqr.apply_conformal_quantiles(
        record["calibrator"], calibration_panel.quantiles, _groups(calibration_panel)
    )
    lo_idx, hi_idx = calibration_panel.interval(record["config"]["nominal"])
    pred_y = _median(calibration_panel)
    low_y = calibrated_q[:, lo_idx]
    high_y = calibrated_q[:, hi_idx]

    shifted = shift_to_tradable_z(
        pred_y,
        low_y,
        high_y,
        alpha_cal,
        has_market_model=has_market_model_cal,
    )
    target_z = calibration_panel.target + np.where(shifted["valid_market_model"], alpha_cal, 0.0)
    conf = crc_confidence_score(
        shifted["prediction_z"],
        shifted["lower_z"],
        shifted["upper_z"],
        epistemic_std=epistemic_std_cal,
        epistemic_lambda=epistemic_lambda,
    )
    eligible = _hard_abstention_gate(
        pred_y,
        low_y,
        high_y,
        shifted["prediction_z"],
        shifted["lower_z"],
        shifted["upper_z"],
        valid_market_model=shifted["valid_market_model"],
        family_predictions=family_predictions_cal,
        require_dual_sign=require_dual_sign,
    )
    thresholds = {}
    for level in record["config"]["risk_levels"]:
        tau = calibrate_crc_threshold(conf, shifted["prediction_z"], target_z, eligible, level)
        thresholds[f"{level:.4f}"] = None if math.isinf(tau) else tau
    record["crc_thresholds"] = thresholds
    return record


def apply_crc_dual_sign(
    record,
    panel,
    alpha,
    *,
    has_market_model=None,
    epistemic_std=None,
    family_predictions=None,
    risk_level=None,
):
    """Aplica abstención CRC dual `y`/`z` fail-closed en evaluación sin leer objetivos."""
    _median(panel)
    _require(
        int(panel.prediction_at.min()) >= record["fitted_until"],
        "La calibración usa etiquetas que maduran después de una emisión evaluada",
    )
    calibrated_q, _ = cqr.apply_conformal_quantiles(
        record["calibrator"], panel.quantiles, _groups(panel)
    )
    cfg = record["config"]
    lo_idx, hi_idx = panel.interval(cfg["nominal"])
    pred_y = _median(panel)
    low_y = calibrated_q[:, lo_idx]
    high_y = calibrated_q[:, hi_idx]

    shifted = shift_to_tradable_z(
        pred_y,
        low_y,
        high_y,
        alpha,
        has_market_model=has_market_model,
    )
    conf = crc_confidence_score(
        shifted["prediction_z"],
        shifted["lower_z"],
        shifted["upper_z"],
        epistemic_std=epistemic_std,
        epistemic_lambda=cfg.get("epistemic_lambda", 1.0),
    )
    eligible = _hard_abstention_gate(
        pred_y,
        low_y,
        high_y,
        shifted["prediction_z"],
        shifted["lower_z"],
        shifted["upper_z"],
        valid_market_model=shifted["valid_market_model"],
        family_predictions=family_predictions,
        require_dual_sign=cfg.get("require_dual_sign", True),
    )
    target_risk = float(cfg.get("active_risk", 0.20) if risk_level is None else risk_level)
    thresholds = record.get("crc_thresholds") or {}
    tau = thresholds.get(f"{target_risk:.4f}")
    if tau is None:
        committed = np.zeros(panel.rows, dtype=bool)
    else:
        committed = eligible & (conf >= float(tau))

    emitted_y = np.where(committed, pred_y, 0.0)
    emitted_z = np.where(committed, shifted["prediction_z"], 0.0)
    abstained = ~committed
    return dict(
        prediction_y=emitted_y,
        prediction_z=emitted_z,
        abstained=abstained,
        confidence=conf,
        eligible=eligible,
        lower_z=shifted["lower_z"],
        upper_z=shifted["upper_z"],
        threshold=tau,
    )

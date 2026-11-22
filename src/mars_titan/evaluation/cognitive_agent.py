"""Agente cognitivo con herramientas sobre las emisiones de la campaña DGX.

Lleva a la evaluación la cadena de Karpathy (núcleo cognitivo pequeño, herramientas, bucle de
realimentación y agente que funciona) sin entrenar nada nuevo ni abrir el test final:

- Núcleo: la emisión del Titans-MAC padre (`core`), cuya memoria ya aprende en tiempo de prueba
  y cuyos parámetros no necesitan memorizar el mercado.
- Herramientas: emisiones de otros modelos de la misma campaña agrupadas por la capacidad que
  aportan (recuperación episódica, bucle de refinamiento, puerta metacognitiva, pares entre
  activos, áreas holográficas...). Cada herramienta declara uno o varios modelos.
- Bucle de realimentación: AdaNormalHedge.TV por mercado (`online_arbiters.online_mixture`)
  reparte la confianza con la pérdida (1 − IC)/2 de las sesiones cuyas etiquetas ya maduraron,
  con la madurez real de cada etiqueta de la vista. El estado recorre la calibración y después
  S del mismo origen, así que cada sesión de S decide solo con resultados ya conocidos. Con
  `margin`, la sesión se abstiene (predicción cero) si ninguna opción tiene fiabilidad madura
  por encima del margen.
- Agente: la mezcla emitida en S.

Variantes por origen y semilla, todas sobre las mismas filas:

- `core`: el núcleo solo.
- `agent`: núcleo y todas las herramientas con realimentación y abstención.
- `agent_without_<h>`: el agente sin la herramienta h (contribución marginal con las demás).
- `core_with_<h>`: el núcleo con la herramienta h sola (contribución aislada).
- `agent_uniform`: media uniforme de las mismas opciones tipificadas, el control obligado por el
  enigma de la combinación de previsiones.
- `agent_shuffled_feedback`: el agente con los resultados maduros desordenados en el tiempo; mide
  si el bucle aprende del orden real de los resultados.
- `agent_with_placebo`: el agente con una herramienta sin información, la predicción del núcleo
  permutada entre activos dentro de cada sesión. No debería mejorar al agente.
- `agent_without_abstention`: el mismo agente sin margen, si se declara margen.
- `agent_contextual`: el agente con enrutado por régimen, si se declara `context`. Cada opción
  tiene un generalista siempre despierto y un especialista por régimen que solo despierta en su
  régimen (los expertos especialistas de Freund, Schapire, Singer y Warmuth, 1997, con la
  extensión de AdaNormalHedge para opciones que duermen). El régimen de una sesión se calcula
  solo con sesiones ya maduras: dispersión transversal reciente alta o baja frente a la mediana
  de las maduras, y mercado reciente al alza o a la baja. La mezcla compite así con la mejor
  política que elige herramienta según el régimen, con la misma garantía de arrepentimiento.
- `shapley/<subconjunto>`: el núcleo con cada subconjunto de herramientas, sin abstención, si se
  declara `shapley`. El valor de Shapley de cada herramienta (Shapley, 1953) reparte
  exactamente la ganancia del agente sin abstención sobre el núcleo entre las herramientas,
  con sus redundancias y complementos. Es lineal en las métricas por sesión, así que su serie
  por sesión admite el mismo bootstrap por bloques, y la suma de las de todas las herramientas
  es, sesión a sesión, la ganancia del agente completo.

La métrica por sesión es una correlación del protocolo (la mezcla emite predicciones
tipificadas, que solo ordenan activos). Una sesión abstenida que puntúa vale IC 0, de modo que
el agente no se mide solo donde elige actuar. Las semillas se promedian sesión a sesión y los
orígenes forman una única serie de días UTC. `evaluate_family` da, por familia, intervalos por
bootstrap circular por bloques de días, intervalos simultáneos y valores p de Romano y Wolf y
de Holm. El informe guarda además, para investigar después, la serie por sesión de cada
variante, la cobertura de cada mezcla y el peso medio de cada herramienta por mes.
"""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from mars_titan.data.input_policy import HISTORICAL_MASKED
from mars_titan.data.modality_ablation import VARIANTS as ABLATIONS
from mars_titan.environments.cohorts import FINAL_TEST_START_US
from mars_titan.evaluation import online_arbiters as arbiters
from mars_titan.evaluation import variant_screening_analysis as analysis
from mars_titan.evaluation.arbiter_analysis import IC_METRICS, joined, stage_metric
from mars_titan.evaluation.forecast_panel import DAY_MICROSECONDS, ForecastPanel

KIND = "cognitive_agent_v1"
ARBITERS = ("ada_normal_hedge_v1", "epistemic_stack_v2")
PARTITIONS = ("calibration", "evaluation")
CORE = "core"
AGENT = "agent"
UNIFORM = "agent_uniform"
SHUFFLED = "agent_shuffled_feedback"
PLACEBO = "agent_with_placebo"
NO_ABSTENTION = "agent_without_abstention"
WITHOUT = "agent_without_"
WITH = "core_with_"
PLACEBO_OPTION = "placebo"
CONTEXTUAL = "agent_contextual"
SUBSET = "shapley/"
# Juego de modalidades de cada modelo declarado: S completa del trabajo y S con cada ablación
# de `data.modality_ablation`, leída como una ausencia real sin reentrenar.
MODALITY = "modality/"
FULL = "full"
MAX_MODALITY_MODELS = 8
# Regímenes: dispersión transversal reciente alta o baja y mercado reciente al alza o a la baja.
REGIMES = ("low_dispersion_down", "low_dispersion_up", "high_dispersion_down", "high_dispersion_up")
UNKNOWN_REGIME = -1
# Shapley exacto enumera 2^T subconjuntos por origen y semilla: con 8 herramientas son 256
# mezclas, el límite de un cálculo exacto razonable en CPU.
MAX_SHAPLEY_TOOLS = 8
# Herramientas por agente: con el núcleo y el placebo, la mezcla queda por debajo del máximo
# de opciones de AdaNormalHedge (128) aunque cada herramienta declare varios modelos.
MAX_TOOLS = 16
MAX_TOOL_MODELS = 6
# Mínimo de réplicas del bootstrap para que los valores p de Romano y Wolf, que usan
# (1 + n)/(1 + R), puedan bajar de 0,01.
MIN_REPLICATES = 100
FIRST_YEAR = 2005


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum, maximum=None):
    return type(value) is int and value >= minimum and (maximum is None or value <= maximum)


def checked_declaration(document):
    """Validar la declaración del agente antes de leer ninguna predicción."""
    _require(isinstance(document, dict), "La declaración del agente es un objeto JSON")
    _require(
        document.get("kind") == KIND and document.get("schema_version") == 1,
        f"La declaración debe ser {KIND} con schema_version 1",
    )
    _require(document.get("final_test_access") is False, "El agente no abre el test final")
    core, tools = document.get("core"), document.get("tools")
    _require(isinstance(core, str) and core, "El núcleo es un modelo de la campaña")
    _require(
        isinstance(tools, dict) and 1 <= len(tools) <= MAX_TOOLS,
        f"Se declaran entre 1 y {MAX_TOOLS} herramientas",
    )
    seen = {core}
    for name, models in tools.items():
        _require(
            isinstance(name, str) and name.isidentifier() and name != PLACEBO_OPTION,
            f"Nombre de herramienta no válido: {name!r}",
        )
        _require(
            isinstance(models, list)
            and 1 <= len(models) <= MAX_TOOL_MODELS
            and all(isinstance(model, str) and model for model in models),
            f"La herramienta {name} declara entre 1 y {MAX_TOOL_MODELS} modelos",
        )
        _require(
            not seen & set(models) and len(set(models)) == len(models),
            f"Un modelo solo pertenece al núcleo o a una herramienta ({name})",
        )
        seen |= set(models)
    feedback = document.get("feedback")
    _require(
        isinstance(feedback, dict)
        and set(feedback) == {"window", "min_assets", "margin", "shuffled_seed"}
        and _integer(feedback["window"], 1, arbiters.MAX_WINDOW)
        and _integer(feedback["min_assets"], 2)
        and (
            feedback["margin"] is None
            or (
                isinstance(feedback["margin"], (int, float))
                and not isinstance(feedback["margin"], bool)
                and math.isfinite(feedback["margin"])
            )
        )
        and _integer(feedback["shuffled_seed"], 0),
        "La realimentación declara ventana, mínimo de activos, margen y semilla del desorden",
    )
    placebo = document.get("placebo")
    _require(
        placebo is None
        or (
            isinstance(placebo, dict) and set(placebo) == {"seed"} and _integer(placebo["seed"], 0)
        ),
        "El placebo declara solo su semilla, o no se declara",
    )
    context = document.get("context")
    _require(
        context is None
        or (
            isinstance(context, dict)
            and set(context) == {"window"}
            and _integer(context["window"], 2, arbiters.MAX_WINDOW)
        ),
        "El contexto declara solo la ventana de sesiones maduras del régimen, o no se declara",
    )
    _require(
        type(document.get("shapley")) is bool
        and (not document["shapley"] or len(tools) <= MAX_SHAPLEY_TOOLS),
        f"shapley es booleano y exacto con hasta {MAX_SHAPLEY_TOOLS} herramientas",
    )
    _require(document.get("metric") in IC_METRICS, f"La métrica es una de {IC_METRICS}")
    inference = document.get("inference")
    _require(
        isinstance(inference, dict)
        and set(inference) == {"block_days", "replicates", "seed", "confidence"}
        and _integer(inference["block_days"], 1)
        and _integer(inference["replicates"], MIN_REPLICATES)
        and _integer(inference["seed"], 0)
        and type(inference["confidence"]) is float
        and 0.5 < inference["confidence"] < 1,
        "La inferencia declara bloque en días, réplicas, semilla y confianza",
    )
    origins, seeds = document.get("origins"), document.get("seeds")
    _require(
        isinstance(origins, list)
        and origins
        and all(_integer(year, FIRST_YEAR, 2023) for year in origins)
        and origins == sorted(set(origins)),
        "Los orígenes son años crecientes sin repetir, anteriores al test final",
    )
    _require(
        isinstance(seeds, list)
        and seeds
        and all(_integer(seed, 0) for seed in seeds)
        and len(set(seeds)) == len(seeds),
        "Las semillas son enteros sin repetir",
    )
    modalities = document.get("modalities")
    _require(
        modalities is None
        or (
            isinstance(modalities, dict)
            and set(modalities) == {"models"}
            and isinstance(modalities["models"], list)
            and 1 <= len(modalities["models"]) <= MAX_MODALITY_MODELS
            and all(isinstance(model, str) and model for model in modalities["models"])
            and len(set(modalities["models"])) == len(modalities["models"])
        ),
        f"modalities declara entre 1 y {MAX_MODALITY_MODELS} modelos distintos, o no se declara",
    )
    document = dict(document, modalities=modalities)
    if "arbiter" in document:
        _require(
            document["arbiter"] in ARBITERS,
            f"El árbitro debe ser uno de {ARBITERS}",
        )
    if feedback["margin"] is not None:
        document = dict(document, feedback=dict(feedback, margin=float(feedback["margin"])))
    return document


def modality_game():
    """Jugadores del juego de modalidades y emisión de cada coalición de modalidades leídas.

    Los jugadores son las modalidades que la edición con máscaras puede ablacionar. La
    coalición completa es S del trabajo y cada ablación deja leídas las demás. El juego
    necesita todas las coaliciones para que Shapley y la interacción sean exactos.
    """
    players = tuple(sorted({name for names in ABLATIONS.values() for name in names}))
    coalitions = {players: FULL}
    for variant, removed in ABLATIONS.items():
        coalitions[tuple(p for p in players if p not in removed)] = variant
    every = {subset for size in range(len(players) + 1) for subset in combinations(players, size)}
    _require(set(coalitions) == every, "Las ablaciones declaradas no cubren todas las coaliciones")
    return players, coalitions


def modality_effects(series, model):
    """Efectos de las modalidades de un modelo sobre su métrica por sesión de S.

    Shapley exacto de cada modalidad, efecto total (S completa menos S sin ninguna, que es la
    suma de los Shapley) e interacción de Möbius de la coalición completa
    (Σ_S (−1)^(|T|−|S|) v(S)): positiva si las modalidades se complementan y negativa si son
    redundantes. Una sesión cuenta si todas las coaliciones la definen.
    """
    players, coalitions = modality_game()
    prefix = f"{MODALITY}{model}/"
    game = {subset_name(kept): series[prefix + name] for kept, name in coalitions.items()}
    result = {
        f"{prefix}shapley({player})": value
        for player, value in shapley_values(players, game).items()
    }
    defined = np.logical_and.reduce([defined for _, defined in game.values()])
    full, empty = series[prefix + FULL][0], series[prefix + coalitions[()]][0]
    result[f"{prefix}total"] = (np.where(defined, full - empty, 0.0), defined)
    # La suma de Möbius como diferencias finitas sucesivas en cada jugador: el mismo valor,
    # con cancelación exacta cuando dos contribuciones marginales coinciden.
    values = {kept: series[prefix + name][0] for kept, name in coalitions.items()}
    for player in players:
        values = {
            kept: values[tuple(sorted((*kept, player)))] - values[kept]
            for kept in values
            if player not in kept
        }
    result[f"{prefix}interaction"] = (np.where(defined, values[()], 0.0), defined)
    return result


def load_ablation(state, variant, model, year, seed, markets, full):
    """S de un trabajo con una ablación de modalidades, comprobada contra el trabajo y su S.

    Devuelve la emisión, la ruta de sus predicciones y su huella comprobada. La ablación tiene
    que predecir las
    mismas filas y objetivos que la S completa del trabajo.
    """
    from mars_titan.training import campaign_ablation

    key = f"{model}/{year}/seed-{seed}"
    folder = Path(state) / campaign_ablation.FOLDER / variant / key
    receipt = campaign_ablation.checked_receipt(
        folder, Path(state) / "runs" / key / "run.json", variant
    )
    _require(receipt is not None, f"Falta la ablación {folder}")
    entry = receipt["predictions"][campaign_ablation.PARTITION]
    path = folder / entry["path"]
    panel = ForecastPanel.from_arrow(pq.read_table(path), markets=markets)
    _require(
        panel.row_id.equals(full.panel.row_id) and np.array_equal(panel.target, full.panel.target),
        f"La ablación {folder} no predice las filas de S de su trabajo",
    )
    return analysis.Emission(panel, panel.prediction, None), path, entry["sha256"]


def load_emission(runs, model, year, seed, markets):
    """Calibración y S de un trabajo terminado de la campaña, con su predicción puntual."""
    folder = Path(runs) / model / str(year) / f"seed-{seed}"
    panels = {}
    for name in PARTITIONS:
        path = folder / f"{name}-predictions.parquet"
        _require(path.is_file(), f"Falta la emisión {path}")
        panel = ForecastPanel.from_arrow(pq.read_table(path), markets=markets)
        _require(
            int(panel.prediction_at.max()) < FINAL_TEST_START_US,
            f"{path} llega al test final",
        )
        panels[name] = panel
    evaluation = panels["evaluation"]
    return analysis.Emission(evaluation, evaluation.prediction, panels["calibration"])


def _sample_keys(table):
    moments = pc.cast(pc.cast(table["prediction_at"], pa.int64()), pa.string())
    return pc.binary_join_element_wise(table["asset_id"], moments, "/").to_pylist()


def aligned_maturity(tables, emission):
    """Madurez de cada fila de la calibración y de S en el orden canónico de sus paneles.

    `tables` son las de `online_calibration.view_maturity`. El objetivo de cada fila debe
    coincidir con el de la vista: si no, la emisión no predice las etiquetas de esa vista.
    """
    result = {}
    for name, panel in (("calibration", emission.calibration), ("evaluation", emission.panel)):
        table = tables[name]
        keys = _sample_keys(table)
        position = dict(zip(keys, range(len(keys)), strict=True))
        rows = panel.row_id.to_pylist()
        _require(
            len(rows) == len(keys) and all(row in position for row in rows),
            f"Las filas de {name} no son las de la vista",
        )
        order = np.fromiter((position[row] for row in rows), dtype=np.int64, count=len(rows))
        _require(
            np.array_equal(table["target"].to_numpy()[order], panel.target),
            f"Los objetivos de {name} no son los de la vista",
        )
        result[name] = table["matures_at"].to_numpy()[order].astype(np.int64)
    return result


def permuted(emission, seed):
    """Placebo: la predicción permutada entre activos dentro de cada sesión, en las dos
    particiones. Conserva la distribución de cada sesión y destruye su información."""
    rng = np.random.default_rng(seed)

    def shuffle(panel, prediction):
        values = np.array(prediction, dtype=np.float64)
        for start, count in zip(panel.session_starts, panel.session_samples, strict=True):
            values[start : start + count] = values[start : start + count][rng.permutation(count)]
        return values

    calibration = emission.calibration
    calibration = replace(calibration, prediction=shuffle(calibration, calibration.prediction))
    evaluation = shuffle(emission.panel, emission.prediction)
    return analysis.Emission(
        replace(emission.panel, prediction=evaluation), evaluation, calibration
    )


def _checked_options(options):
    calibration, evaluation = options[0].calibration, options[0].panel
    _require(
        all(
            option.calibration.cohort_sha256 == calibration.cohort_sha256
            and option.panel.cohort_sha256 == evaluation.cohort_sha256
            for option in options
        ),
        "Las opciones de una mezcla predicen las mismas filas de calibración y de S",
    )
    return calibration, evaluation


def _emitted(panel, positions, output, calibration, evaluation):
    """Emisión de S de una salida del panel conjunto y la sesión conjunta de cada sesión de S."""
    source = np.empty(panel.rows)
    source[positions] = output
    joint = {
        key: index
        for index, key in enumerate(
            zip(panel.session_market.tolist(), panel.session_time.tolist(), strict=True)
        )
    }
    own = np.array(
        [
            joint[key]
            for key in zip(
                evaluation.session_market.tolist(), evaluation.session_time.tolist(), strict=True
            )
        ],
        dtype=np.int64,
    )
    emission = analysis.Emission(
        evaluation,
        source[calibration.rows :],
        replace(calibration, prediction=source[: calibration.rows]),
    )
    return emission, own


class Options:
    """Columnas del panel conjunto (calibración y después S) de cada opción, calculadas una vez.

    Tipificar cada predicción por sesión y medir su IC en cada sesión es lo caro de una mezcla,
    y todas las mezclas de un origen y una semilla comparten opciones. Aquí se hace una sola vez
    por opción; cada mezcla solo recorre AdaNormalHedge sobre sus columnas, con las mismas
    operaciones que `online_arbiters.online_mixture`.
    """

    def __init__(self, named, maturity, min_assets):
        names = [name for name, _ in named]
        _require(len(set(names)) == len(names), "Cada opción tiene un nombre distinto")
        emissions = [emission for _, emission in named]
        self.calibration, self.evaluation = _checked_options(emissions)
        self.panel, self.positions = joined(self.calibration, self.evaluation)
        predictions = np.column_stack(
            [
                np.concatenate([option.calibration.prediction, option.prediction])[self.positions]
                for option in emissions
            ]
        )
        _require(np.isfinite(predictions).all(), "Cada fila necesita predicciones finitas")
        matures_at = np.concatenate([maturity["calibration"], maturity["evaluation"]])
        matures_at = matures_at[self.positions]
        _require(
            matures_at.dtype.kind == "i" and (matures_at > self.panel.prediction_at).all(),
            "Cada etiqueta madura después de su decisión",
        )
        self.names, self.emissions = names, dict(named)
        self.index = {name: column for column, name in enumerate(names)}
        self.tipified = np.column_stack(
            [
                arbiters.standardized(self.panel, predictions[:, column])
                for column in range(len(names))
            ]
        )
        self.losses, self.scored = arbiters.session_losses(
            self.panel, predictions, min_assets=min_assets
        )
        self.ic = 1.0 - 2.0 * self.losses
        self.session_matures = np.maximum.reduceat(matures_at, self.panel.session_starts)
        self.markets = [
            np.flatnonzero(self.panel.session_market == market)
            for market in np.unique(self.panel.session_market)
        ]
        self._regimes = {}

    def regime(self, window):
        """Régimen de cada sesión del panel conjunto con esa ventana, calculado una vez."""
        if window not in self._regimes:
            self._regimes[window] = regimes(self.panel, self.session_matures, window)
        return self._regimes[window]


def _combined(panel, tipified, weights, abstained):
    output = np.zeros(panel.rows)
    for session in np.flatnonzero(~abstained):
        start, count = panel.session_starts[session], panel.session_samples[session]
        output[start : start + count] = tipified[start : start + count] @ weights[session]
    return output


def mixture(options, names, feedback, mode):
    """Emisión de S de la mezcla de las opciones `names`, sus abstenciones y sus pesos en S.

    `mode` es `online` (el bucle con los resultados maduros en orden), `shuffled` (los mismos
    resultados desordenados en el tiempo) o `uniform` (media de las opciones tipificadas).
    Pesos y abstenciones son bit a bit los de `online_mixture` con las columnas de `options`; la
    predicción combinada solo puede diferir en el redondeo del producto por sesión (del orden de
    1e-16), que BLAS fija según la alineación de memoria de cada array.
    Con una sola opción la emisión es esa opción, sin abstención: tipificar no cambia su IC.
    """
    _require(mode in ("online", "shuffled", "uniform"), f"Modo de mezcla desconocido: {mode}")
    columns = [options.index[name] for name in names]
    _require(1 <= len(columns) <= arbiters.MAX_OPTIONS, "Entre una y 128 opciones por mezcla")
    calibration, evaluation, panel = options.calibration, options.evaluation, options.panel
    if len(columns) == 1:
        own = options.emissions[names[0]]
        return (
            analysis.Emission(evaluation, own.prediction, calibration),
            np.zeros(evaluation.sessions, dtype=bool),
            np.ones((evaluation.sessions, 1)),
        )
    tipified = options.tipified[:, columns]
    if mode == "uniform":
        output = np.mean([tipified[:, column] for column in range(len(columns))], axis=0)
        abstained = np.zeros(panel.sessions, dtype=bool)
        weights = np.full((panel.sessions, len(columns)), 1.0 / len(columns))
    else:
        losses, ic = options.losses[:, columns], options.ic[:, columns]
        weights = np.full((panel.sessions, len(columns)), np.nan)
        reliability = np.full((panel.sessions, len(columns)), np.nan)
        keys = (
            None
            if mode == "online"
            else np.random.default_rng(feedback["shuffled_seed"]).random(panel.sessions)
        )
        for sessions in options.markets:
            market = (
                losses[sessions],
                options.scored[sessions],
                ic[sessions],
                panel.session_time[sessions],
                options.session_matures[sessions],
                feedback["window"],
            )
            if keys is None:
                weights[sessions], reliability[sessions] = arbiters._ordered(*market)
            else:
                weights[sessions], reliability[sessions] = arbiters._shuffled(
                    *market, keys[sessions]
                )
        abstained = (
            np.zeros(panel.sessions, dtype=bool)
            if feedback["margin"] is None
            else ~np.any(reliability > feedback["margin"], axis=1)
        )
        output = _combined(panel, tipified, weights, abstained)
    emission, own = _emitted(panel, options.positions, output, calibration, evaluation)
    return emission, abstained[own], weights[own]


def regimes(panel, session_matures, window):
    """Régimen causal de cada sesión del panel, con solo sesiones ya maduras al decidirla.

    Con las últimas `window` sesiones maduras del mismo mercado (por instante de decisión), la
    sesión es de dispersión alta si su dispersión transversal media supera la mediana de las
    dispersiones de todas las sesiones maduras, y al alza si su rendimiento medio es positivo.
    Mientras no haya `window` sesiones maduras el régimen es desconocido y solo despiertan los
    generalistas. Devuelve el índice de `REGIMES` o `UNKNOWN_REGIME` de cada sesión.
    """
    starts, counts = panel.session_starts, panel.session_samples
    dispersion = np.array(
        [
            panel.target[start : start + count].std()
            for start, count in zip(starts, counts, strict=True)
        ]
    )
    level = np.add.reduceat(panel.target, starts) / counts
    result = np.full(panel.sessions, UNKNOWN_REGIME, dtype=np.int64)
    for market in np.unique(panel.session_market):
        sessions = np.flatnonzero(panel.session_market == market)
        by_maturity = sessions[np.argsort(session_matures[sessions], kind="stable")]
        matured = session_matures[by_maturity]
        for session in sessions:
            known = by_maturity[
                : np.searchsorted(matured, panel.session_time[session], side="right")
            ]
            if known.size < window:
                continue
            recent = known[np.argsort(panel.session_time[known], kind="stable")][-window:]
            high = dispersion[recent].mean() > np.median(dispersion[known])
            up = level[recent].mean() > 0
            result[session] = 2 * int(high) + int(up)
    return result


def contextual_mixture(options, names, feedback, window):
    """Mezcla con generalistas y especialistas por régimen: emisión de S, abstenciones, pesos de
    las opciones base y régimen de cada sesión de S.

    Cada opción b aporta 1 + len(REGIMES) copias a AdaNormalHedge.TV: un generalista siempre
    despierto y un especialista por régimen, despierto solo en el suyo. Todas las copias de b
    sufren la pérdida de b, pero solo las despiertas acumulan arrepentimiento. El peso de b en
    una sesión es la suma de los de sus copias despiertas. La fiabilidad y la abstención son
    las de `online_mixture` sobre las opciones base.
    """
    columns = [options.index[name] for name in names]
    groups = 1 + len(REGIMES)
    _require(
        2 <= len(columns) and len(columns) * groups <= arbiters.MAX_OPTIONS,
        "El enrutado por régimen necesita entre dos opciones y el máximo de copias",
    )
    panel, base = options.panel, len(columns)
    tipified = options.tipified[:, columns]
    losses, ic, scored = options.losses[:, columns], options.ic[:, columns], options.scored
    regime = options.regime(window)
    weights = np.full((panel.sessions, base), np.nan)
    reliability = np.full((panel.sessions, base), np.nan)
    for sessions in options.markets:
        awake = np.zeros((sessions.size, base * groups), dtype=bool)
        awake[:, :base] = True
        for index in range(len(REGIMES)):
            awake[regime[sessions] == index, base * (1 + index) : base * (2 + index)] = True
        mixtures, _ = arbiters.mature_mixture(
            panel.session_time[sessions],
            options.session_matures[sessions],
            np.tile(losses[sessions], (1, groups)),
            awake,
            np.ones(base * groups),
            scored=awake & scored[sessions, None],
            hedge=arbiters.AdaNormalHedgeTV,
        )
        weights[sessions] = mixtures.reshape(sessions.size, groups, base).sum(
            axis=1, where=awake.reshape(sessions.size, groups, base), initial=0.0
        )
        reliability[sessions] = arbiters._reliability(
            ic[sessions],
            scored[sessions],
            panel.session_time[sessions],
            options.session_matures[sessions],
            feedback["window"],
        )
    abstained = (
        np.zeros(panel.sessions, dtype=bool)
        if feedback["margin"] is None
        else ~np.any(reliability > feedback["margin"], axis=1)
    )
    output = _combined(panel, tipified, weights, abstained)
    emission, own = _emitted(
        panel, options.positions, output, options.calibration, options.evaluation
    )
    return emission, abstained[own], weights[own], regime[own]


def subset_name(tools):
    """Nombre de la variante del núcleo con un subconjunto de herramientas, en orden alfabético."""
    return SUBSET + "+".join(sorted(tools))


def project_simplex(v):
    """Proyección euclídea exacta sobre el símplex de probabilidad {w >= 0, sum(w) == 1}."""
    arr = np.asarray(v, dtype=np.float64)
    n = arr.size
    if n == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full(n, 1.0 / n, dtype=np.float64)
    rho = int(np.flatnonzero(cond)[-1])
    theta = float(cssv[rho] / (rho + 1.0))
    w = np.maximum(arr - theta, 0.0)
    total = float(np.sum(w))
    return w / total if total > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)


def _lad_scale_1d(prediction, target):
    """Factor de escala L1 por el origen (k >= 0) ajustado estrictamente en calibración."""
    pred = np.asarray(prediction, dtype=np.float64)
    targ = np.asarray(target, dtype=np.float64)
    nz = pred != 0.0
    if not np.any(nz):
        return 0.0
    ratios = targ[nz] / pred[nz]
    weights = np.abs(pred[nz])
    order = np.argsort(ratios, kind="mergesort")
    cum_w = np.cumsum(weights[order])
    idx = min(int(np.searchsorted(cum_w, 0.5 * cum_w[-1], side="left")), ratios.size - 1)
    val = float(ratios[order[idx]])
    return max(0.0, val) if math.isfinite(val) else 0.0


def mature_ic_stacking_weights(
    ic_matrix,
    scored,
    session_time,
    session_matures,
    window,
    *,
    ridge_lambda=0.15,
):
    """Pesos en línea conscientes de la correlación que maximizan el IC en sesiones maduras.

    En cada sesión ``t``, toma únicamente las sesiones ``u`` ya puntuadas cuyas etiquetas
    maduraron (``session_matures[u] <= session_time[t]``), hasta las ``window`` más recientes.
    Estima la media ``mu_t`` y la matriz de covarianza ``Sigma_t`` de los IC realizados entre
    modelos y proyecta la solución Ridge ``(Sigma_t + lambda * I)^(-1) max(mu_t, 0)`` sobre el
    símplex. Así dos variantes colineales reparten su peso en lugar de duplicarse frente a una
    familia ortogonal.
    """
    ic_arr = np.asarray(ic_matrix, dtype=np.float64)
    scored_arr = np.asarray(scored, dtype=bool)
    times = np.asarray(session_time, dtype=np.int64)
    matures = np.asarray(session_matures, dtype=np.int64)
    n_sessions, n_models = ic_arr.shape
    weights = np.full((n_sessions, n_models), 1.0 / n_models, dtype=np.float64)
    reliability = np.zeros((n_sessions, n_models), dtype=np.float64)

    scored_indices = np.flatnonzero(scored_arr)
    if scored_indices.size == 0:
        return weights, reliability
    by_maturity = scored_indices[np.argsort(matures[scored_indices], kind="stable")]
    matured_times = matures[by_maturity]

    reg_eye = float(ridge_lambda) * np.eye(n_models, dtype=np.float64)
    for s_idx in range(n_sessions):
        cutoff = int(np.searchsorted(matured_times, times[s_idx], side="right"))
        if cutoff == 0:
            continue
        known = by_maturity[:cutoff]
        recent = known[np.argsort(times[known], kind="stable")][-window:]
        hist_ic = ic_arr[recent]
        mu = np.mean(hist_ic, axis=0)
        reliability[s_idx] = mu
        pos_mu = np.maximum(mu, 0.0)
        if not np.any(pos_mu > 0.0):
            continue
        if recent.size >= 3 and n_models > 1:
            centered = hist_ic - mu[None, :]
            cov = (centered.T @ centered) / float(recent.size - 1)
            scale_trace = float(np.trace(cov)) / n_models
            eff_reg = max(scale_trace, 1e-4) * reg_eye
            raw_w = np.linalg.solve(cov + eff_reg, pos_mu)
            weights[s_idx] = project_simplex(raw_w)
        else:
            weights[s_idx] = project_simplex(pos_mu / max(float(np.sum(pos_mu)), 1e-12))
    return weights, reliability


def epistemic_stack_mixture(
    options,
    names,
    feedback,
    *,
    ridge_lambda=0.15,
    crc_risk_level=0.25,
):
    """Mezcla `epistemic_stack_v2`: stacking correlacionado, escala LAD y abstención CRC.

    1. Calcula pesos en línea conscientes de la correlación entre modelos sobre sesiones maduras.
    2. Ajusta `lad_scale` por opción estrictamente en calibración para preservar la escala real
       de retorno, combinando predicciones y cuantiles calibrados sin explosión de varianza.
    3. Calcula la desviación epistémica entre modelos por fila ``sigma_ep_i`` y aplica abstención
       selectiva por activo mediante Conformal Risk Control (CRC) calibrado en `calibration`,
       más cortacircuitos por régimen de sesión cuando ninguna herramienta supera `margin`.
    """
    columns = [options.index[name] for name in names]
    _require(1 <= len(columns) <= arbiters.MAX_OPTIONS, "Entre una y 128 opciones por mezcla")
    calibration, evaluation, panel = options.calibration, options.evaluation, options.panel
    if len(columns) == 1:
        own = options.emissions[names[0]]
        return (
            analysis.Emission(evaluation, own.prediction, calibration),
            np.zeros(evaluation.sessions, dtype=bool),
            np.ones((evaluation.sessions, 1)),
        )

    n_models = len(columns)
    ic_sub = options.ic[:, columns]
    weights = np.full((panel.sessions, n_models), 1.0 / n_models, dtype=np.float64)
    reliability = np.zeros((panel.sessions, n_models), dtype=np.float64)
    for sessions in options.markets:
        w_mkt, rel_mkt = mature_ic_stacking_weights(
            ic_sub[sessions],
            options.scored[sessions],
            panel.session_time[sessions],
            options.session_matures[sessions],
            feedback["window"],
            ridge_lambda=ridge_lambda,
        )
        weights[sessions] = w_mkt
        reliability[sessions] = rel_mkt

    abstained_sessions = (
        np.zeros(panel.sessions, dtype=bool)
        if feedback["margin"] is None
        else ~np.any(reliability > feedback["margin"], axis=1)
    )

    # Escala LAD de cada opción ajustada exclusivamente en calibración.
    scaled_cols = []
    for name in names:
        em = options.emissions[name]
        k_lad = _lad_scale_1d(em.calibration.prediction, em.calibration.target)
        if k_lad <= 0.0:
            k_lad = 1.0
        joint_pred = np.concatenate([em.calibration.prediction, em.prediction])[options.positions]
        scaled_cols.append(k_lad * joint_pred)
    scaled_matrix = np.column_stack(scaled_cols)

    # Combinación por sesión preservando escala y cálculo de incertidumbre epistémica fila a fila.
    row_weights = weights[panel.session]
    combined_scaled = np.sum(scaled_matrix * row_weights, axis=1)
    diff_sq = np.square(scaled_matrix - combined_scaled[:, None])
    epistemic_std = np.sqrt(np.maximum(np.sum(row_weights * diff_sq, axis=1), 0.0))

    # Calibración CRC en el tramo de calibración (primeras calibration.rows en orden de emisión).
    is_cal_row = np.zeros(panel.rows, dtype=bool)
    is_cal_row[options.positions[: calibration.rows]] = True
    cal_pred = combined_scaled[is_cal_row]
    cal_targ = panel.target[is_cal_row]
    cal_ep = epistemic_std[is_cal_row]
    cal_disp = max(float(np.std(cal_targ)), 1e-4)
    conf_all = np.abs(combined_scaled) / (cal_disp + epistemic_std + 1e-6)
    conf_cal = np.abs(cal_pred) / (cal_disp + cal_ep + 1e-6)

    # Umbral CRC de riesgo direccional sobre el cuartil de menor confianza si margin está activo.
    if feedback["margin"] is not None and cal_pred.size >= 10:
        err_cal = (np.sign(cal_pred) != np.sign(cal_targ)).astype(np.float64)
        order_c = np.argsort(-conf_cal, kind="mergesort")
        c_sorted = conf_cal[order_c]
        cum_err = np.cumsum(err_cal[order_c])
        counts = np.arange(1, c_sorted.size + 1, dtype=np.float64)
        risks = (cum_err + 1.0) / (counts + 1.0)
        valid_pos = np.flatnonzero(risks <= float(crc_risk_level))
        tau_crc = (
            float(c_sorted[valid_pos[-1]])
            if valid_pos.size > 0
            else float(np.quantile(conf_cal, 0.25))
        )
        asset_commit = conf_all >= tau_crc
    else:
        asset_commit = np.ones(panel.rows, dtype=bool)

    output = np.where(asset_commit & (~abstained_sessions[panel.session]), combined_scaled, 0.0)
    emission, own = _emitted(panel, options.positions, output, calibration, evaluation)
    return emission, abstained_sessions[own], weights[own]


def variants(declaration, emissions, maturity):
    """Todas las variantes del agente en un origen y una semilla.

    Devuelve, por variante, la emisión de S, sus sesiones abstenidas, los pesos por sesión, el
    nombre de cada opción en el orden de esos pesos y, con enrutado, el régimen de cada sesión.
    Las columnas de cada opción se calculan una vez (`Options`) y dos variantes con las mismas
    opciones, modo y margen comparten un único cálculo.
    """
    core, tools, feedback = declaration["core"], declaration["tools"], declaration["feedback"]
    named = [(core, emissions[core])]
    named += [(model, emissions[model]) for models in tools.values() for model in models]
    if declaration["placebo"] is not None:
        named.append((PLACEBO_OPTION, permuted(emissions[core], declaration["placebo"]["seed"])))
    options = Options(named, maturity, feedback["min_assets"])
    cache = {}

    def chosen(selected, extra=()):
        return [core] + [m for tool in tools if tool in selected for m in tools[tool]] + list(extra)

    def run(names, mode="online", margin=feedback["margin"]):
        arbiter_kind = declaration.get("arbiter", "ada_normal_hedge_v1")
        key = (tuple(names), mode, margin, arbiter_kind)
        if key not in cache:
            settings, regime = dict(feedback, margin=margin), None
            if mode == "contextual":
                emission, abstained, weights, regime = contextual_mixture(
                    options, names, settings, declaration["context"]["window"]
                )
            elif arbiter_kind == "epistemic_stack_v2" and mode == "online":
                emission, abstained, weights = epistemic_stack_mixture(options, names, settings)
            else:
                emission, abstained, weights = mixture(options, names, settings, mode)
            cache[key] = dict(
                emission=emission,
                abstained=abstained,
                weights=weights,
                options=list(names),
                regime=regime,
            )
        return cache[key]

    every = set(tools)
    result = {
        CORE: run(chosen(set())),
        AGENT: run(chosen(every)),
        UNIFORM: run(chosen(every), "uniform"),
        SHUFFLED: run(chosen(every), "shuffled"),
    }
    for tool in tools:
        result[WITHOUT + tool] = run(chosen(every - {tool}))
        result[WITH + tool] = run(chosen({tool}))
    if declaration["placebo"] is not None:
        result[PLACEBO] = run(chosen(every, [PLACEBO_OPTION]))
    if feedback["margin"] is not None:
        result[NO_ABSTENTION] = run(chosen(every), margin=None)
    if declaration["context"] is not None:
        result[CONTEXTUAL] = run(chosen(every), "contextual")
    if declaration["shapley"]:
        for size in range(len(tools) + 1):
            for subset in combinations(tools, size):
                result[subset_name(subset)] = run(chosen(set(subset)), margin=None)
    return result


def shapley_values(tools, series):
    """Serie por sesión del valor de Shapley de cada herramienta.

    El juego es v(S) = métrica por sesión del núcleo con las herramientas S, sin abstención.
    φ_i = Σ_{S ⊆ T∖{i}} |S|! (|T| − |S| − 1)! / |T|! · (v(S ∪ {i}) − v(S)). Una sesión cuenta si
    todos los subconjuntos la definen. En cada sesión, Σ_i φ_i = v(T) − v(∅).
    """
    tools, count = list(tools), len(tools)
    every = [subset for size in range(count + 1) for subset in combinations(tools, size)]
    defined = np.logical_and.reduce([series[subset_name(subset)][1] for subset in every])
    result = {}
    for tool in tools:
        others = [other for other in tools if other != tool]
        total = np.zeros(defined.shape)
        for size in range(count):
            weight = math.factorial(size) * math.factorial(count - size - 1) / math.factorial(count)
            for subset in combinations(others, size):
                total += weight * (
                    series[subset_name((*subset, tool))][0] - series[subset_name(subset)][0]
                )
        result[tool] = (np.where(defined, total, 0.0), defined)
    return result


def tool_weights(declaration, outcome):
    """Peso medio de cada herramienta (suma de sus modelos) y del núcleo en las sesiones de S que
    emiten, en total, por mes UTC y, con enrutado, por régimen. Telemetría para investigar cómo
    reparte el bucle su confianza."""
    owner = {declaration["core"]: CORE, PLACEBO_OPTION: PLACEBO_OPTION}
    for tool, models in declaration["tools"].items():
        owner.update({model: tool for model in models})
    panel, weights = outcome["emission"].panel, outcome["weights"]
    acting = ~outcome["abstained"] & np.isfinite(weights).all(axis=1)
    months = np.datetime_as_string(panel.session_time.astype("datetime64[us]"), unit="M")
    groups = sorted({owner[name] for name in outcome["options"]})
    shares = {group: np.zeros(panel.sessions) for group in groups}
    for column, name in enumerate(outcome["options"]):
        shares[owner[name]] += np.nan_to_num(weights[:, column])

    def mean_shares(rows):
        return (
            {group: float(shares[group][rows].mean()) for group in groups} if rows.any() else None
        )

    result = dict(
        overall=mean_shares(acting),
        monthly={
            str(month): mean_shares(acting & (months == month))
            for month in np.unique(months[acting])
        },
    )
    if outcome["regime"] is not None:
        result["by_regime"] = {
            name: dict(
                sessions=int((acting & (outcome["regime"] == index)).sum()),
                shares=mean_shares(acting & (outcome["regime"] == index)),
            )
            for index, name in enumerate(REGIMES)
        }
    return result


def origin_series(declaration, campaign, state, views, year, input_policy=HISTORICAL_MASKED):
    """Serie por sesión de S de cada variante en un origen, promediada sobre las semillas."""
    from mars_titan.evaluation.online_calibration import view_maturity
    from mars_titan.training.corpus_inputs import CorpusDataset

    fold = next(o["fold"] for o in campaign["origins"] if o["year"] == year)
    view = Path(views) / fold / "manifest.json"
    dataset = CorpusDataset(view, cache_bytes=0, input_policy=input_policy)
    tables = view_maturity(
        view, input_policy, dataset.identity, partitions=PARTITIONS, dataset=dataset
    )
    markets = (campaign["market"],)
    models = [declaration["core"]] + [m for ms in declaration["tools"].values() for m in ms]
    declared = declaration["modalities"]
    modality_models = [] if declared is None else declared["models"]
    metric, min_assets = declaration["metric"], declaration["feedback"]["min_assets"]
    per_seed, telemetry, inputs, reference = {}, {}, {}, None
    modalities = {}
    for seed in declaration["seeds"]:
        emissions = {
            model: load_emission(Path(state) / "runs", model, year, seed, markets)
            for model in models
        }
        for model in models:
            folder = Path(state) / "runs" / model / str(year) / f"seed-{seed}"
            for name in PARTITIONS:
                path = folder / f"{name}-predictions.parquet"
                inputs[str(path.relative_to(state))] = hashlib.sha256(path.read_bytes()).hexdigest()
        maturity = aligned_maturity(tables, emissions[declaration["core"]])
        outcomes = variants(declaration, emissions, maturity)
        reference = outcomes[CORE]["emission"].panel
        per_seed[seed] = {
            name: stage_metric(o["emission"], o["abstained"], metric, min_assets=min_assets)
            for name, o in outcomes.items()
        }
        telemetry[str(seed)] = {
            name: dict(
                coverage=float(1.0 - o["abstained"].mean()),
                weights=tool_weights(declaration, o) if len(o["options"]) > 1 else None,
            )
            for name, o in outcomes.items()
            if not name.startswith(SUBSET)
        }
        modalities[str(seed)] = {}
        for model in modality_models:
            if model in emissions:
                full = emissions[model]
            else:
                full = load_emission(Path(state) / "runs", model, year, seed, markets)
                path = Path(state) / "runs" / model / str(year) / f"seed-{seed}"
                path = path / "evaluation-predictions.parquet"
                inputs[str(path.relative_to(state))] = hashlib.sha256(path.read_bytes()).hexdigest()
            unabstained = np.zeros(full.panel.sessions, dtype=bool)
            prefix = f"{MODALITY}{model}/"
            per_seed[seed][prefix + FULL] = stage_metric(
                full, unabstained, metric, min_assets=min_assets
            )
            changes = {}
            for variant in ABLATIONS:
                ablated, path, digest = load_ablation(
                    state, variant, model, year, seed, markets, full
                )
                inputs[str(path.relative_to(state))] = digest
                per_seed[seed][prefix + variant] = stage_metric(
                    ablated, unabstained, metric, min_assets=min_assets
                )
                delta = np.abs(ablated.prediction - full.prediction)
                changes[variant] = dict(
                    changed_rows=float(np.mean(delta > 0)),
                    mean_absolute_change=float(delta.mean()),
                )
            modalities[str(seed)][model] = changes
    names = list(per_seed[declaration["seeds"][0]])
    averaged = {
        name: analysis.seed_average([per_seed[seed][name] for seed in declaration["seeds"]])
        for name in names
    }
    return dict(
        year=year,
        session_time=reference.session_time.copy(),
        day=np.floor_divide(reference.session_time, DAY_MICROSECONDS),
        series=averaged,
        telemetry=telemetry,
        modalities=modalities,
        inputs=inputs,
    )


def tool_costs(declaration, state, means=None):
    """Cómputo registrado del núcleo y de cada herramienta en los orígenes y semillas declarados.

    Suma los segundos de pared de todos los intentos de cada trabajo en el registro de la cola
    de la campaña. Un lector cuenta solo su propio ajuste: el de su padre ya es el del núcleo.
    Con `means` (medias por sesión del informe) y Shapley declarado, añade la mejora de IC de
    cada herramienta por hora de cómputo propia.
    """
    from mars_titan.training.comparison_campaign import DONE

    def seconds(model):
        total = 0.0
        for year in declaration["origins"]:
            for seed in declaration["seeds"]:
                path = Path(state) / "queue" / f"{model}--{year}--seed-{seed}.json"
                _require(path.is_file(), f"Falta el registro del trabajo {path.name}")
                record = json.loads(path.read_text(encoding="utf-8"))
                _require(record.get("status") == DONE, f"El trabajo {path.name} no ha terminado")
                values = [attempt.get("seconds") for attempt in record.get("attempts", [])]
                _require(
                    values and all(isinstance(v, (int, float)) and v >= 0 for v in values),
                    f"El registro {path.name} no declara la duración de cada intento",
                )
                total += math.fsum(values)
        return total

    core = declaration["core"]
    result = {CORE: dict(models={core: seconds(core)})}
    for tool, models in declaration["tools"].items():
        result[tool] = dict(models={model: seconds(model) for model in models})
    for entry in result.values():
        entry["seconds"] = math.fsum(entry["models"].values())
        entry["hours"] = entry["seconds"] / 3600
    if means is not None and declaration["shapley"]:
        for tool in declaration["tools"]:
            value = means[f"shapley({tool})"]["mean"]
            hours = result[tool]["hours"]
            result[tool]["shapley_per_hour"] = (
                None if value is None or hours == 0 else value / hours
            )
    return result


def families(declaration, series, day):
    """Familias de contrastes declaradas por diseño, cada una con su propia corrección."""
    inference = declaration["inference"]

    def member(name, values, defined, direction="greater"):
        return dict(
            name=name, values=np.where(defined, values, 0.0), defined=defined, direction=direction
        )

    def contrast(variant, control):
        values_v, defined_v = series[variant]
        values_c, defined_c = series[control]
        return member(f"{variant} − {control}", values_v - values_c, defined_v & defined_c)

    tools = list(declaration["tools"])
    declared = {
        "marginal_tools": [contrast(AGENT, WITHOUT + tool) for tool in tools],
        "isolated_tools": [contrast(WITH + tool, CORE) for tool in tools],
        "system": [contrast(AGENT, CORE), contrast(AGENT, UNIFORM), contrast(AGENT, SHUFFLED)],
    }
    if CONTEXTUAL in series:
        declared["system"] += [contrast(CONTEXTUAL, CORE), contrast(CONTEXTUAL, AGENT)]
    if PLACEBO in series:
        declared["placebo"] = [contrast(PLACEBO, AGENT)]
    if NO_ABSTENTION in series:
        declared["abstention"] = [contrast(AGENT, NO_ABSTENTION)]
    if declaration["shapley"]:
        values = shapley_values(tools, series)
        declared["shapley"] = [member(f"shapley({tool})", *values[tool]) for tool in tools]
    if declaration["modalities"] is not None:
        players, _ = modality_game()
        effects = (*(f"shapley({player})" for player in players), "total", "interaction")
        declared["modalities"] = [
            member(f"{MODALITY}{model}/{effect}", *series[f"{MODALITY}{model}/{effect}"])
            for model in declaration["modalities"]["models"]
            for effect in effects
        ]
    return {
        name: analysis.evaluate_family(
            members, day, block_length=inference["block_days"], inference=inference
        )
        for name, members in declared.items()
    }


def analyze(declaration, campaign, state, views, *, processes=1):
    """Informe completo del agente con las emisiones de la campaña y su serie por sesión."""
    declaration = checked_declaration(declaration)
    _require(campaign.get("final_test_access") is False, "La campaña no abre el test final")
    if declaration["modalities"] is not None:
        _require(
            all(
                campaign["models"].get(model, {}).get("runner") in ("fit", "reader")
                for model in declaration["modalities"]["models"]
            ),
            "Las modalidades se miden en ajustes o lectores de la campaña",
        )
    arguments = [
        (declaration, campaign, str(state), str(views), year) for year in declaration["origins"]
    ]
    if processes == 1:
        origins = [origin_series(*item) for item in arguments]
    else:
        with ProcessPoolExecutor(processes) as pool:
            origins = list(pool.map(origin_series, *zip(*arguments, strict=True)))
    origins.sort(key=lambda item: item["year"])
    session_time = np.concatenate([item["session_time"] for item in origins])
    _require(
        np.all(np.diff(session_time) > 0),
        "Las evaluaciones de los orígenes no se solapan y siguen el calendario",
    )
    days = np.concatenate([item["day"] for item in origins])
    series = {
        name: (
            np.concatenate([item["series"][name][0] for item in origins]),
            np.concatenate([item["series"][name][1] for item in origins]),
        )
        for name in origins[0]["series"]
    }
    if declaration["shapley"]:
        tools = list(declaration["tools"])
        for tool, value in shapley_values(tools, series).items():
            series[f"shapley({tool})"] = value
    if declaration["modalities"] is not None:
        for model in declaration["modalities"]["models"]:
            series.update(modality_effects(series, model))
    means = {
        name: dict(
            mean=float(values[defined].mean()) if defined.any() else None,
            sessions=int(defined.sum()),
        )
        for name, (values, defined) in series.items()
    }
    document = json.dumps(declaration, sort_keys=True, ensure_ascii=False)
    report = dict(
        kind=f"{KIND}_report",
        declaration_sha256=hashlib.sha256(document.encode()).hexdigest(),
        final_test_opened=False,
        metric=declaration["metric"],
        means=means,
        families=families(declaration, series, days),
        costs=tool_costs(declaration, state, means),
        origins={
            str(item["year"]): dict(
                telemetry=item["telemetry"], modalities=item["modalities"], inputs=item["inputs"]
            )
            for item in origins
        },
    )
    return report, dict(session_time=session_time, series=series)


def write_series(path, sessions):
    """Serie por sesión de cada variante, promediada sobre semillas, para analizar después."""
    columns = {
        "session_time": pa.array(sessions["session_time"], type=pa.int64()).cast(
            pa.timestamp("us", tz="UTC")
        )
    }
    for name, (values, defined) in sessions["series"].items():
        columns[name] = pa.array(np.where(defined, values, np.nan), type=pa.float64())
    pq.write_table(pa.table(columns), path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="Estado de la campaña")
    parser.add_argument("--views", type=Path, required=True, help="Vistas por ventana")
    parser.add_argument("--output", type=Path, required=True, help="Carpeta nueva del informe")
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    declaration = json.loads(args.declaration.read_text(encoding="utf-8"))
    campaign_path = Path(declaration["campaign"])
    if not campaign_path.is_absolute():
        campaign_path = Path(__file__).resolve().parents[3] / campaign_path
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    _require(_integer(args.processes, 1, os.cpu_count() or 1), "Procesos entre 1 y las CPU")
    from mars_titan.training.corpus_inputs import DIGEST_CACHE_ENV

    # Como la campaña: las huellas de los archivos de las vistas se leen de la caché del estado
    # y solo se vuelven a calcular si la firma de un archivo cambió.
    os.environ.setdefault(DIGEST_CACHE_ENV, str(args.state / "file-digests.json"))
    args.output.mkdir(parents=True)
    report, sessions = analyze(
        declaration, campaign, args.state, args.views, processes=args.processes
    )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_series(args.output / "sessions.parquet", sessions)
    print(json.dumps(report["means"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

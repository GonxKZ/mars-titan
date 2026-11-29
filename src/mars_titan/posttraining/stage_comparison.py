"""Comparar los modelos postentrenados de cada padre con su padre congelado y su continuación.

La declaración (``posttraining_stage_comparison``) se fija antes de evaluar y enlaza la
etapa de postentrenamiento. La comparación se deriva del plan de la etapa, sin listar
modelos a mano. Por cada modelo base y ámbito hay una comparación walk-forward con el padre
congelado, la continuación completa (control ``full_continuation`` de la matriz) y los
modelos adaptados de la matriz para la familia del padre. Si la etapa ejecuta la
continuación con el decaimiento anclado al padre (``anchored_continuation``, #444), entra
con su propio papel, y lo mismo ocurre con cada control de repaso de #55
(``replay_uniform``, ``replay_regime_balanced`` y ``repeat_new_rows``) y con cada objetivo
de la corrección lineal de #128 (``objective_reinforce`` y los demás). Los objetivos solo
emiten la mediana, así que entran con salida puntual y sin calibración. Una familia cuya
base no existe para un padre no se deriva para él y un papel ausente no aporta variantes.

En el walk-forward por etapas de la variante A, el padre congelado es el trabajo
``frozen`` de la etapa, que aplica a la ventana k el estado elegido por la base en k-1. El
modelo base, reentrenado por la campaña en k, sigue en la comparación como contraste de
nivel y solo entra en una familia si la declaración usa su papel ``base_retrain``. Con el
papel ``chain``, la comparación añade el predictor de la cadena (``<modelo>__chain``), cuyas
predicciones son las del trabajo que eligió `chain_validation_score_v1` en cada ventana y
semilla, leído de su ``selection.json``. Es el contraste que el diseño por etapas informa
aparte: el reentreno completo de k frente a la cadena, con las mismas filas de test. Como
la primera ventana de cada ámbito no tiene postentrenamiento, la comparación solo cubre las
ventanas con trabajos de la etapa.
En un plan sin padre congelado, como el anclado de B, el padre congelado es el propio
modelo base con las predicciones de la campaña.

Así una familia nueva de la matriz entra sin reescribir la declaración. Cada comparación
hereda de la comparación de la campaña la política, los protocolos, las métricas, la
calibración común, el remuestreo y las secciones secundarias. Solo cambian los modelos y
las familias de contrastes, que salen de los papeles declarados. La corrección por
máximo estudentizado se aplica dentro de cada familia, como en la comparación principal.
No hay corrección entre padres: cada padre es un análisis secundario propio.

El manifiesto de fuentes de un padre y un ámbito une las predicciones del padre elegido,
leídas del manifiesto de fuentes ya validado de la campaña, con los recibos confirmados de
la etapa. Antes de escribirlo se comprueba que la etapa corresponde a esta declaración y
usó las mismas vistas. La comparación exige después las mismas filas y objetivos en todos
los modelos. Nada de este módulo ajusta, carga modelos ni abre la reserva de 2024.

Con la retención v2, las filas de calibración y evaluación del modelo base se liberan al
terminar cada ventana. Por eso la fase de agregados del recorrido ventana a ventana guarda,
para cada padre y ventana con trabajos de la etapa, los agregados por sesión de su
comparación (``write_window_aggregates``) antes de liberar nada. El informe final los lee con
``aggregates``, igual que la comparación walk-forward de la campaña, sin abrir filas.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq

from mars_titan.data.cohort_files import read_manifest, safe_destination
from mars_titan.data.storage import atomic_json, outside_source, sha256
from mars_titan.evaluation import long_short_comparison
from mars_titan.evaluation import walk_forward_comparison as walk
from mars_titan.hardware import hardware_profiles
from mars_titan.integrity import comparison_integrity
from mars_titan.training import campaign_chain

from . import predictive_objectives as predictive
from . import replay_continuation as replay
from .campaign_stage import FROZEN as FROZEN_JOB
from .campaign_stage import (
    FROZEN_ONLY,
    RECEIPT_KIND,
    RUN_KIND,
    STAGED,
    _digest,
    load_stage,
    plan_stage,
    stage_arms,
)

KIND = "posttraining_stage_comparison"
DECLARED = "declared_before_evaluation"
USE = "secondary_contrasts_not_for_selecting_the_base_architecture"
FROZEN, CONTINUATION, ADAPTED = "frozen_parent", "full_continuation", "adapted"
ANCHORED = "anchored_continuation"
CHAIN, BASE = "chain", "base_retrain"
# Papeles que puede tener un control de la matriz. El padre congelado sale del plan.
CONTROLS = (CONTINUATION, ANCHORED, *replay.CONTROLS, *predictive.CONTROLS)
ROLES = (FROZEN, *CONTROLS, ADAPTED, CHAIN, BASE)
# Papeles que pueden hacer de base de una familia: el padre congelado, los controles y el
# reentreno.
BASE_ROLES = (FROZEN, *CONTROLS, BASE)
_FIELDS = {"schema_version", "kind", "status", "name", "stage", "use", "families"}
# Familia de cada modelo derivado en la configuración de la comparación.
ARM_FAMILIES = {
    FROZEN: "posttraining_frozen_parent",
    CONTINUATION: "posttraining_control",
    ANCHORED: "posttraining_control",
    **{control: "posttraining_control" for control in replay.CONTROLS},
    **{control: "posttraining_objective" for control in predictive.CONTROLS},
    ADAPTED: "posttraining_adapter",
    CHAIN: "posttraining_chain",
}
# Solo calibración y evaluación entran en la comparación. La validación de los recibos
# por etapas sirve para elegir el predictor de la cadena, no para compararlo.
COMPARED = ("calibration", "evaluation")
# Secciones derivadas de la etapa. El resto se hereda de la comparación de la campaña.
DERIVED = {"name", "arms", "scopes"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _families(families):
    """Validar las familias declaradas por papel: base y variantes distintas."""
    _require(isinstance(families, dict) and families, "Faltan familias de contrastes")
    for name, family in families.items():
        _require(
            walk._name(name)
            and name != "levels"
            and isinstance(family, dict)
            and set(family) == {"base", "variants"}
            and family["base"] in BASE_ROLES
            and isinstance(family["variants"], list)
            and family["variants"]
            and len(set(family["variants"])) == len(family["variants"])
            and family["base"] not in family["variants"]
            and all(role in ROLES for role in family["variants"]),
            f"La familia {name} debe contrastar papeles declarados con una base congelada, "
            "de continuación o reentrenada",
        )
    return families


def _used(families):
    """Papeles que intervienen en alguna familia, como base o como variante."""
    return {role for family in families.values() for role in (family["base"], *family["variants"])}


def _groups(stage):
    """Modelos de cada padre por papel, en el orden del plan, y sus trabajos por ámbito.

    Un trabajo ``frozen`` del plan por etapas fija el modelo del padre congelado. Sin él,
    el padre congelado es el propio modelo base. Ridge, XGBoost y B6 quedan fuera: su cadena
    solo tiene el padre congelado y no hay continuación ni adaptadores que contrastar. El
    predictor de la cadena solo existe en el plan por etapas.
    """
    trivial = {arm for arm, spec in stage_arms(stage)[0].items() if spec["design"] == FROZEN_ONLY}
    staged = stage["design"] == STAGED
    groups = {}
    for job in plan_stage(stage):
        if job["base_arm"] in trivial:
            continue
        group = groups.setdefault(
            job["base_arm"],
            {
                FROZEN: job["base_arm"],
                **{control: None for control in CONTROLS},
                ADAPTED: [],
                CHAIN: campaign_chain.chain_arm(job["base_arm"]) if staged else None,
                BASE: job["base_arm"],
                "jobs": {},
            },
        )
        control = job["control"]
        _require(
            control in (None, *CONTROLS) or job.get("kind") == FROZEN_JOB,
            f"El control {control} de {job['arm']} no tiene papel en la comparación",
        )
        if job.get("kind") == FROZEN_JOB:
            _require(
                group[FROZEN] in (job["base_arm"], job["arm"]),
                f"{job['base_arm']} declara dos padres congelados",
            )
            group[FROZEN] = job["arm"]
        elif control in CONTROLS:
            _require(
                group[control] in (None, job["arm"]),
                f"{job['base_arm']} declara dos modelos del control {control}",
            )
            group[control] = job["arm"]
        elif job["arm"] not in group[ADAPTED]:
            group[ADAPTED].append(job["arm"])
        group["jobs"].setdefault(job["scope"], []).append(job)
    for base_arm, group in groups.items():
        _require(group[CONTINUATION] is not None, f"{base_arm} no tiene continuación completa")
        _require(group[ADAPTED], f"{base_arm} no tiene modelos adaptados")
    return groups


def load_declaration(path):
    """Validar la declaración, cargar su etapa y derivar las comparaciones sin leer datos."""
    path = Path(path)
    declaration, digest = read_manifest(path, 1024**2)
    _require(
        isinstance(declaration, dict)
        and set(declaration) == _FIELDS
        and declaration["schema_version"] == 1
        and declaration["kind"] == KIND
        and declaration["status"] == DECLARED
        and declaration["use"] == USE
        and isinstance(declaration["name"], str)
        and walk._name(declaration["name"].replace("-", "_")),
        "La declaración de la comparación postentrenada no cumple su contrato",
    )
    _families(declaration["families"])
    stage = load_stage((path.parent / declaration["stage"]).resolve())
    design = stage["campaign"].get("walk_forward_stages")
    # El diseño por etapas informa aparte del reentreno completo y da a la RL el predictor
    # de la cadena: la comparación de su etapa debe contrastar los dos.
    _require(
        not design
        or {CHAIN, *design["posttraining"]["reported_apart"]} <= _used(declaration["families"]),
        "La comparación del walk-forward por etapas debe contrastar la cadena y el reentreno "
        "completo que el diseño informa aparte",
    )
    groups = _groups(stage)
    configs = {base_arm: derive_config(declaration, stage, base_arm, groups) for base_arm in groups}
    return dict(declaration, sha256=digest, stage=stage, groups=groups, configs=configs)


def derive_config(declaration, stage, base_arm, groups):
    """Configuración walk-forward validada de un padre, derivada de la de la campaña."""
    campaign = stage["campaign"]
    inherited = campaign["comparison_config"]
    group = groups[base_arm]
    parent = inherited["arms"][base_arm]
    used = _used(declaration["families"])
    _require(
        CHAIN not in used or group[CHAIN] is not None,
        "Solo el walk-forward por etapas tiene predictor de la cadena que comparar",
    )
    roles = {
        FROZEN: [group[FROZEN]],
        **{control: [group[control]] if group[control] else [] for control in CONTROLS},
        ADAPTED: group[ADAPTED],
        # La cadena solo entra si alguna familia la contrasta, porque exige sus selecciones.
        CHAIN: [group[CHAIN]] if CHAIN in used else [],
        BASE: [base_arm],
    }
    arms = {base_arm: dict(parent)}
    for role in ROLES:
        for arm in roles[role]:
            if arm == base_arm:
                continue
            # Los objetivos de #128 corrigen la mediana y no emiten cuantiles.
            output = walk.POINT if role in predictive.CONTROLS else parent["output"]
            arms[arm] = dict(family=ARM_FAMILIES[role], output=output, seeds=parent["seeds"])
    # Las familias de la continuación anclada solo existen en los padres que la tienen.
    families = {
        name: dict(
            kind="delta",
            base=roles[family["base"]][0],
            variants=[arm for role in family["variants"] for arm in roles[role]],
        )
        for name, family in declaration["families"].items()
        if roles[family["base"]] and any(roles[role] for role in family["variants"])
    }
    families["levels"] = dict(kind="level", arms=list(arms))
    raw = {
        key: value
        for key, value in inherited.items()
        if key not in {"sha256", "resolved_scopes", "resolved_families", *DERIVED}
    }
    # Los pares de retención e interferencia nombran memorias y controles de la comparación
    # principal. La etapa no los tiene y su pregunta no es la del postentrenamiento.
    raw.pop(walk.RETENTION_FIELD, None)
    # Los diagnósticos de kalman son de los modelos B6 de la comparación principal, que no son
    # padres de la etapa.
    raw.pop(walk.KALMAN_FIELD, None)
    if walk.JOINT_FIELD in raw:
        # La etapa del modelo conjunto solo evalúa su ámbito. Se conserva la elegibilidad por
        # mercado (China en las métricas desde su primera ventana elegible) y se retiran los
        # controles separados, que contrastan los ámbitos de un mercado.
        raw[walk.JOINT_FIELD] = dict(raw[walk.JOINT_FIELD], separate_controls=[])
    config = dict(
        raw,
        name=f"{declaration['name']}-{base_arm}",
        scopes={scope: _stage_windows(inherited, scope, group) for scope in stage["scopes"]},
        arms=arms,
        comparison=dict(inherited["comparison"], families=families),
    )
    folder = Path(campaign["comparison_path"]).parent
    return walk.validate_config(config, _digest(config), folder)


def _stage_windows(inherited, scope, group):
    """Ámbito heredado con solo las ventanas que tienen trabajos de la etapa.

    En el plan por etapas la primera ventana no tiene postentrenamiento y queda fuera. Si la
    etapa cubre todas las ventanas, la declaración del ámbito no cambia.
    """
    present = {job["window"] for job in group["jobs"].get(scope, [])}
    windows = [
        window for window in inherited["resolved_scopes"][scope]["windows"] if window in present
    ]
    _require(windows, f"La etapa no tiene trabajos de {scope}")
    declared = inherited["scopes"][scope]
    if len(windows) == len(inherited["resolved_scopes"][scope]["windows"]):
        return declared
    return dict(declared, windows=windows)


def check_declaration(path):
    """Resumen de los padres, modelos y familias derivados, sin leer predicciones."""
    loaded = load_declaration(path)
    return dict(
        status="checked",
        name=loaded["name"],
        declaration_sha256=loaded["sha256"],
        stage_sha256=loaded["stage"]["sha256"],
        scopes=loaded["stage"]["scopes"],
        parents={
            base_arm: dict(
                configuration_sha256=config["sha256"],
                arms=len(config["arms"]),
                continuation=loaded["groups"][base_arm][CONTINUATION],
                anchored_continuation=loaded["groups"][base_arm][ANCHORED],
                replay={
                    control: loaded["groups"][base_arm][control] for control in replay.CONTROLS
                },
                objectives={
                    control: loaded["groups"][base_arm][control] for control in predictive.CONTROLS
                },
                adapted=loaded["groups"][base_arm][ADAPTED],
                chain=loaded["groups"][base_arm][CHAIN]
                if loaded["groups"][base_arm][CHAIN] in config["arms"]
                else None,
                families={
                    name: list(contrasts) for name, contrasts in config["resolved_families"].items()
                },
            )
            for base_arm, config in loaded["configs"].items()
        },
        final_test_opened=False,
    )


def _base_sources(path, inherited, scope, base_arm):
    """Fuentes ya publicadas de la campaña, validadas con los modelos que contienen."""
    manifest, _ = read_manifest(path, 16 * 1024**2)
    present = set(manifest.get("arms", {})) if isinstance(manifest, dict) else set()
    _require(base_arm in present, f"Las fuentes de la campaña no contienen {base_arm}")
    arms = {
        name: arm
        for name, arm in inherited["arms"].items()
        if name in present or arm["output"] == walk.ZERO_CONTROL
    }
    return walk.load_sources(path, dict(inherited, arms=arms), scope)


def _stage_marker(stage_output, stage, views, scope, *, window=None):
    """Identidad de la ejecución de la etapa: esta etapa, la reserva cerrada y las vistas.

    Sin ``window`` la etapa debe haber usado exactamente las vistas de las fuentes de la
    campaña. Con ella, las fuentes solo traen la vista de esa ventana y se exige esa.
    """
    marker, _ = read_manifest(stage_output / "stage.json", 8 * 1024**2)
    _require(
        isinstance(marker, dict)
        and marker.get("kind") == RUN_KIND
        and marker.get("stage_sha256") == stage["sha256"]
        and marker.get("final_test_opened") is False,
        "La salida no pertenece a la etapa declarada",
    )
    used = marker.get("views", {}).get(scope)
    if window is not None and isinstance(used, dict):
        used = {window: used[window]} if window in used else None
    _require(used == views, "La etapa usó otras vistas que las fuentes de la campaña")
    return _digest(marker)


def _stage_receipt(stage_output, job, identity, view_sha256):
    """Recibo confirmado de un trabajo de la etapa, con su identidad y su vista."""
    receipt, _ = read_manifest(stage_output / "jobs" / job["id"] / "receipt.json", 8 * 1024**2)
    expected = receipt.get("identity") if isinstance(receipt, dict) else None
    _require(
        isinstance(expected, dict)
        and receipt.get("kind") == RECEIPT_KIND
        and receipt.get("status") == "completed"
        and receipt.get("final_test_opened") is False
        and expected.get("id") == job["id"]
        and expected.get("stage_identity_sha256") == identity
        and expected.get("view_sha256") == view_sha256,
        f"El recibo de {job['id']} no corresponde a la etapa ni a su vista",
    )
    return receipt


def _chain_entry(stage_output, stage, scope, window, base_arm, seed, entries):
    """Fuentes del predictor de la cadena: las del trabajo que eligió su selección.

    La selección se lee con `campaign_chain.read_selection`, que exige su regla y sus
    recibos. Debe ser de esta etapa y elegir un trabajo confirmado de la misma ventana y
    semilla, con la huella del recibo que declara. Las predicciones son las de ese trabajo,
    sin copias. `entries` asocia cada trabajo de la etapa con su ventana, su semilla y sus
    fuentes ya comprobadas.
    """
    label = f"{scope}/{window}/{campaign_chain.chain_arm(base_arm)}/seed-{seed}"
    selection = campaign_chain.read_selection(stage_output, scope, window, base_arm, seed)
    _require(
        selection is not None
        and selection["stage_sha256"] == stage["sha256"]
        and selection["campaign_sha256"] == stage["campaign"]["sha256"],
        f"Falta la selección de la cadena {label} de esta etapa",
    )
    chosen = selection["selected"]["job"]
    receipt = stage_output / "jobs" / chosen / "receipt.json"
    _require(
        entries.get(chosen, (None,))[0] == (window, seed)
        and sha256(receipt) == selection["selected"]["receipt_sha256"],
        f"La selección {label} no elige un trabajo confirmado de la etapa en su ventana",
    )
    return entries[chosen][1]


def compared_windows(loaded, scope, base_arm):
    """Ventanas de la comparación de un padre en un ámbito: las que tienen trabajos de la etapa."""
    return list(loaded["configs"][base_arm]["resolved_scopes"][scope]["windows"])


def write_sources(
    declaration_path,
    scope,
    base_arm,
    *,
    base_sources,
    stage_output,
    window=None,
    loaded=None,
    unrecorded_platform=None,
):
    """Publicar el manifiesto de fuentes de un padre y un ámbito y validarlo.

    Con ``window`` el manifiesto solo cubre esa ventana y se valida con las configuraciones
    de la campaña y del padre limitadas a ella. ``base_sources`` es entonces el manifiesto de
    la campaña de esa misma ventana, y el resultado queda en
    ``sources/windows/<ventana>/<ámbito>/`` de la salida de la etapa. ``loaded`` evita volver
    a cargar una declaración ya validada.

    La comparación junta predicciones de la base y de la etapa, así que los recibos de la
    etapa deben venir de una sola plataforma y coincidir con la de las fuentes de la base
    (`hardware_profiles.inherited_platform`). Los recibos o las fuentes anteriores a ese
    registro solo se admiten si `unrecorded_platform` nombra el perfil al que se atribuyen.
    """
    loaded = load_declaration(declaration_path) if loaded is None else loaded
    stage = loaded["stage"]
    _require(scope in stage["scopes"], "El ámbito no pertenece a la etapa")
    _require(base_arm in loaded["groups"], "El modelo no es un padre de la etapa")
    inherited = stage["campaign"]["comparison_config"]
    config = loaded["configs"][base_arm]
    stage_output = Path(stage_output)
    folder = stage_output / "sources" / scope
    if window is not None:
        _require(
            window in compared_windows(loaded, scope, base_arm),
            f"La comparación de {base_arm} no tiene la ventana {window} en {scope}",
        )
        inherited = walk.restrict_windows(inherited, scope, [window])
        config = walk.restrict_windows(config, scope, [window])
        folder = stage_output / "sources" / "windows" / window / scope
    base = _base_sources(Path(base_sources), inherited, scope, base_arm)
    identity = _stage_marker(stage_output, stage, base["views"], scope, window=window)
    destination = folder / f"{base_arm}.json"

    def relative(path):
        return os.path.relpath(Path(path).resolve(), folder.resolve())

    arms = {name: {} for name in config["arms"]}
    policy = config["input_policy"]
    # La comparación cubre las ventanas de la configuración derivada, que pueden ser menos
    # que las de la campaña. La etapa, en cambio, debe haber usado todas sus vistas.
    views = {
        window: base["views"][window] for window in config["resolved_scopes"][scope]["windows"]
    }
    for seed in config["arms"][base_arm]["seeds"]:
        entries = arms[base_arm][str(seed)] = {}
        for window, view_sha256 in views.items():
            files = base["files"][base_arm, seed, window]
            entries[window] = dict(input_policy=policy, view_sha256=view_sha256)
            for part, record in files.items():
                entries[window][part] = dict(path=relative(record["path"]), sha256=record["sha256"])
    entries, platforms = {}, {}
    for job in loaded["groups"][base_arm]["jobs"][scope]:
        if job["window"] not in views:
            continue
        view_sha256 = base["views"][job["window"]]
        receipt = _stage_receipt(stage_output, job, identity, view_sha256)
        platforms[job["id"]] = receipt.get("platform")
        entry = dict(input_policy=policy, view_sha256=view_sha256)
        # Una salida puntual no tiene calibración que comparar.
        point = job["control"] in predictive.CONTROLS
        for part in ("evaluation",) if point else COMPARED:
            record = receipt["predictions"][part]
            entry[part] = dict(
                path=relative(stage_output / record["path"]), sha256=record["sha256"]
            )
        entries[job["id"]] = (job["window"], job["seed"]), entry
        if job["arm"] in arms:
            arms[job["arm"]].setdefault(str(job["seed"]), {})[job["window"]] = entry
    chain = loaded["groups"][base_arm][CHAIN]
    if chain in arms:
        for seed in config["arms"][chain]["seeds"]:
            for window in views:
                arms[chain].setdefault(str(seed), {})[window] = _chain_entry(
                    stage_output, stage, scope, window, base_arm, seed, entries
                )
    platform = hardware_profiles.inherited_platform(
        platforms,
        base["platform"],
        unrecorded=hardware_profiles.attributed_profile(unrecorded_platform),
    )
    manifest = dict(
        schema_version=2,
        kind=walk.SOURCES_KIND,
        scope=scope,
        input_policy=policy,
        windows={
            window: dict(view=dict(path=relative(base["view_paths"][window]), sha256=digest))
            for window, digest in views.items()
        },
        arms=arms,
        platform=platform,
    )
    safe_destination(destination)
    candidate = folder / f".{base_arm}.candidate.json"
    atomic_json(candidate, manifest)
    try:
        walk.load_sources(candidate, config, scope)
    except BaseException:
        candidate.unlink()
        raise
    os.replace(candidate, destination)
    return destination


def aggregates_folder(root, base_arm):
    """Carpeta de los agregados por ventana de la comparación de un padre."""
    return Path(root) / "posttraining" / base_arm


def write_window_aggregates(
    declaration_path,
    scope,
    base_arm,
    window,
    *,
    base_sources,
    stage_output,
    root,
    loaded=None,
    liquidity=None,
    unrecorded_platform=None,
):
    """Publicar las fuentes de una ventana y guardar los agregados de su comparación.

    ``base_sources`` es el manifiesto de la campaña limitado a esa ventana. Los agregados se
    puntúan con la configuración del padre limitada a la ventana, que conserva su huella, y
    quedan en ``aggregates_folder(root, base_arm)`` con su registro de integridad
    (``integrity.comparison_integrity``), comprobado antes de que se libere ninguna fila.
    ``liquidity`` es el asignador de estratos de liquidez de la edición
    (``liquidity_strata.EditionLiquidity``) si la comparación los declara.
    ``unrecorded_platform`` se pasa a ``write_sources``. Devuelve el registro de
    ``window_aggregates.write``, el de la integridad en ``integrity`` y la ruta de las fuentes
    de la ventana.
    """
    loaded = load_declaration(declaration_path) if loaded is None else loaded
    path = write_sources(
        declaration_path,
        scope,
        base_arm,
        base_sources=base_sources,
        stage_output=stage_output,
        window=window,
        loaded=loaded,
        unrecorded_platform=unrecorded_platform,
    )
    config = walk.restrict_windows(loaded["configs"][base_arm], scope, [window])
    sources = walk.load_sources(path, config, scope)
    record, checked = comparison_integrity.write_checked(
        aggregates_folder(root, base_arm),
        walk.scope_config(config, scope),
        sources,
        window,
        liquidity=liquidity,
    )
    return dict(record, sources=path, integrity=checked)


def evaluate(
    declaration_path, sources_path, scope, base_arm, *, edition=None, aggregates=None, loaded=None
):
    """Informe walk-forward del padre y, con ``edition``, su cartera y sus estratos de liquidez.

    Con ``aggregates`` (la raíz de ``aggregates_folder``) cada ventana se lee de sus agregados
    y no se abre ninguna fila. La edición asigna entonces solo los estratos de liquidez, que
    también guardan los agregados. La cartera necesita las filas, así que con agregados no se
    calcula.
    """
    loaded = load_declaration(declaration_path) if loaded is None else loaded
    _require(base_arm in loaded["configs"], "El modelo no es un padre de la etapa")
    config = loaded["configs"][base_arm]
    report, sessions = walk.evaluate_walk_forward(
        config,
        sources_path,
        scope,
        aggregates=None if aggregates is None else aggregates_folder(aggregates, base_arm),
        edition=edition,
    )
    report["posttraining"] = dict(
        declaration=dict(name=loaded["name"], sha256=loaded["sha256"]),
        stage_sha256=loaded["stage"]["sha256"],
        base_arm=base_arm,
        windows=list(config["resolved_scopes"][scope]["windows"]),
        roles={
            FROZEN: loaded["groups"][base_arm][FROZEN],
            CONTINUATION: loaded["groups"][base_arm][CONTINUATION],
            ANCHORED: loaded["groups"][base_arm][ANCHORED],
            **{
                control: loaded["groups"][base_arm][control]
                for control in predictive.CONTROLS
                if loaded["groups"][base_arm][control] is not None
            },
            ADAPTED: loaded["groups"][base_arm][ADAPTED],
            **(
                {CHAIN: loaded["groups"][base_arm][CHAIN]}
                if loaded["groups"][base_arm][CHAIN] in config["arms"]
                else {}
            ),
        },
        families=loaded["families"],
        use=USE,
    )
    portfolio = None
    if edition is not None and aggregates is None:
        portfolio = long_short_comparison.evaluate_long_short(config, sources_path, scope, edition)
    return config, report, sessions, portfolio


def write(
    declaration_path,
    sources_path,
    scope,
    base_arm,
    output,
    *,
    edition=None,
    aggregates=None,
    loaded=None,
):
    """Publicar configuración derivada, informe y sesiones en un directorio nuevo."""
    output = Path(output)
    safe_destination(output)
    _require(not output.exists(), "La salida debe ser nueva")
    sources = [Path(declaration_path).parent, Path(sources_path).parent]
    sources += [Path(path) for path in (edition, aggregates) if path is not None]
    for source in sources:
        outside_source(source, output)
        outside_source(output, source)
    config, report, sessions, portfolio = evaluate(
        declaration_path,
        sources_path,
        scope,
        base_arm,
        edition=edition,
        aggregates=aggregates,
        loaded=loaded,
    )
    json.dumps(report, allow_nan=False)
    if portfolio is not None:
        json.dumps(portfolio[0], allow_nan=False)
    # H03 fix: stage artifacts in a sibling temp dir, then atomically swap into `output`.
    tmp_output = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    if tmp_output.exists():
        shutil.rmtree(tmp_output)
    tmp_output.mkdir(parents=True)
    try:
        derived = {key: value for key, value in config.items() if not key.startswith("resolved_")}
        atomic_json(tmp_output / "configuration.json", derived)
        pq.write_table(sessions, tmp_output / "sessions.parquet", compression="zstd")
        report["artifacts"] = {
            name: sha256(tmp_output / name) for name in ("configuration.json", "sessions.parquet")
        }
        if portfolio is not None:
            book, rows = portfolio
            pq.write_table(rows, tmp_output / "long_short_sessions.parquet", compression="zstd")
            book["artifacts"] = {
                "long_short_sessions.parquet": sha256(tmp_output / "long_short_sessions.parquet")
            }
            atomic_json(tmp_output / "long_short.json", book)
        atomic_json(tmp_output / "comparison.json", report)
        os.replace(tmp_output, output)
    except BaseException:
        if tmp_output.exists():
            shutil.rmtree(tmp_output, ignore_errors=True)
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Derivar padres, modelos y familias sin datos")
    sources = commands.add_parser("sources", help="Publicar las fuentes de un padre")
    run = commands.add_parser("evaluate", help="Comparar un padre con sus modelos postentrenados")
    for command in (check, sources, run):
        command.add_argument("--declaration", type=Path, required=True)
    for command in (sources, run):
        command.add_argument("--scope", choices=tuple(walk.SCOPES), required=True)
        command.add_argument("--base-arm", required=True)
    sources.add_argument("--base-sources", type=Path, required=True)
    sources.add_argument("--stage-output", type=Path, required=True)
    sources.add_argument(
        "--unrecorded-platform",
        help="Perfil de hardware al que se atribuyen los recibos o fuentes sin plataforma",
    )
    run.add_argument("--sources", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--edition", type=Path)
    run.add_argument("--aggregates", type=Path, help="Agregados por ventana de la retención v2")
    args = parser.parse_args(argv)
    if args.command == "check":
        result = check_declaration(args.declaration)
    elif args.command == "sources":
        destination = write_sources(
            args.declaration,
            args.scope,
            args.base_arm,
            base_sources=args.base_sources,
            stage_output=args.stage_output,
            unrecorded_platform=args.unrecorded_platform,
        )
        result = dict(sources=str(destination), sha256=sha256(destination))
    else:
        report = write(
            args.declaration,
            args.sources,
            args.scope,
            args.base_arm,
            args.output,
            edition=args.edition,
            aggregates=args.aggregates,
        )
        result = dict(arms=len(report["arms"]), windows=len(report["windows"]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

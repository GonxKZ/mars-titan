"""Pruebas que rebajan la protección del aprendizaje, con su motivo (#546).

Mientras rige el bloqueo de aprendizaje ninguna prueba puede rebajarlo fuera de lo declarado
aquí. `tests/test_learning_hold_guard.py` recorre las pruebas, las medidas y los scripts y
falla ante cualquier rebaja nueva.

`INVENTORY` reúne las pruebas que necesitan la protección abierta de verdad: ajustes nativos
que crean un entrenador y su Adam, el binario de entrenamiento que pasa una protección
permitida o comprobaciones de que la protección se vuelve a leer entre trabajos, que exigen
empezar con ella abierta. Se marcan con `lowers_learning_hold` y
se omiten mientras la protección real bloquee, así que no la rebajan durante el bloqueo.
Las que solo leen cintas o evalúan sin aprender usan los modos `--check-sources` e
`--initial-evaluation` de los binarios, que la protección admite sin rebajarse.

`allowed_hold` es el único punto de las pruebas que escribe una protección permitida. Lo usan
el fixture `learning_doubles` de `tests/conftest.py` y los fixtures de módulo que recorren
campañas con el aprendizaje sustituido por dobles.
"""

import json
from pathlib import Path

import pytest

from mars_titan.training.learning_hold import learning_blocked

INVENTORY: dict[str, str] = {}


def lowers_learning_hold(key):
    """Marca que omite la prueba o el módulo `key` del inventario mientras rige el bloqueo.

    La protección se lee al importar el módulo de pruebas, antes de que ningún fixture la
    sustituya, así que decide la protección real de la sesión.
    """
    if key not in INVENTORY:
        raise KeyError(f"{key} no figura en el inventario de pruebas que rebajan la protección")
    return pytest.mark.skipif(
        learning_blocked(),
        reason=f"Bloqueo de aprendizaje vigente: {INVENTORY[key]} (inventario de #546)",
    )


def allowed_hold(path):
    """Escribir en `path` una protección temporal permitida y devolver su ruta.

    Solo procede en recorridos cuyo aprendizaje está sustituido por dobles que no modifican
    pesos. El gancho de `torch.optim` que instala `tests/conftest.py` con la protección real
    sigue omitiendo cualquier paso de optimizador.
    """
    path = Path(path)
    path.write_text(json.dumps({"training_allowed": True}), encoding="utf-8")
    return path


# Pruebas que escriben una protección con un valor que solo se conoce al ejecutar, o el texto
# de una permitida en C++. Prueban el lector de la protección o el fixture `learning_hold`.
READERS = {
    "tests/conftest.py": (
        "el fixture learning_hold escribe la protección que pide cada prueba: False bloquea y "
        "True solo lo piden las pruebas de INVENTORY"
    ),
    "tests/training/test_learning_hold.py": "prueba el lector de la protección en Python",
}

# Motivos de los archivos que piden una protección temporal permitida o redirigen la variable.
# Ninguno ajusta parámetros: el aprendizaje es un doble y el gancho de `torch.optim` que
# `tests/conftest.py` instala con la protección real sigue omitiendo cualquier paso.
_DEFINES = "define learning_doubles con allowed_hold"
_FIXTURES = (
    "learning_hold y learning_doubles apuntan la variable a su protección temporal, y el motivo "
    "de la omisión de `unguarded_fit` la nombra"
)
_ESTIMATOR = (
    "sustituye el estimador, xgb.train o el solver de Ridge por un doble antes de ajustar, así "
    "que no estima ningún parámetro"
)
_READER = "prueba el lector de la protección con protecciones temporales y ausentes"

# Número de referencias de cada archivo a los dobles (`learning_doubles`,
# `learning_doubles_module`, `allowed_hold`) y a la variable o la ruta de la protección. La
# guarda exige que coincidan, así que un uso nuevo necesita declararse aquí con su motivo.
DOUBLES = {
    "tests/conftest.py": (2, _DEFINES),
    "tests/models/test_external_cache_cuda.py": (1, _ESTIMATOR),
}
REDIRECTIONS = {
    "tests/conftest.py": (3, _FIXTURES),
    "tests/training/test_learning_hold.py": (4, _READER),
}

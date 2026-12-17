"""Configuración común de pytest."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from hypothesis import HealthCheck
from hypothesis import settings as _hypothesis_settings

from mars_titan.training.learning_hold import (
    HOLD_ENV,
    LearningHoldError,
    install_optimizer_guard,
    learning_blocked,
)
from tests.learning_hold_lowering import allowed_hold
from tests.suite_support import (
    NATIVE_MARKER,
    NATIVE_SELECTION,
    SLOW_MARKER,
    UNGUARDED_FIT_MARKER,
    function_id,
    read_slow_tests,
    selection_skip,
    strict_problems,
    strict_skip,
)
from tests.suite_support import python_shebang as _python_shebang

# Avoid spurious Hypothesis 200 ms per-example deadline/too_slow flakes under pytest-xdist
# CPU contention and first-call PyTorch CPU dispatcher warmup without reducing max_examples.
_hypothesis_settings.register_profile(
    "mars_titan",
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_hypothesis_settings.load_profile("mars_titan")

UNGUARDED_FIT_REASON = (
    f"Ajusta parámetros sin pasar por un punto de entrada protegido y rige el bloqueo de "
    f"aprendizaje ({HOLD_ENV}). Solo se ejecuta cuando la protección lo permite"
)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Completar las marcas de selección y omitir lo que no se puede ejecutar aquí.

    Va antes que la selección de `-m`, así que `-m "not slow"` ve también las marcas que se
    añaden aquí. `native_binding` implica `native`. Las pruebas lentas salen de
    `tests/slow_tests.txt`, medido por función con sus parámetros juntos.
    """
    slow = read_slow_tests()
    blocked = None
    for item in items:
        if function_id(item.nodeid) in slow:
            item.add_marker(SLOW_MARKER)
        if item.get_closest_marker(NATIVE_MARKER) and not item.get_closest_marker(NATIVE_SELECTION):
            item.add_marker(NATIVE_SELECTION)
        markers = {}
        for mark in item.iter_markers():
            markers.setdefault(mark.name, []).append(mark.args)
        reason = selection_skip(markers, os.environ)
        if reason is None and UNGUARDED_FIT_MARKER in markers:
            if blocked is None:
                blocked = learning_blocked()
            reason = UNGUARDED_FIT_REASON if blocked else None
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """En modo estricto, una prueba nativa o de referencia externa omitida cuenta como fallo.

    La comprobación del inicio ya exige que el enlace cargue y que el grupo `reference` esté
    instalado, así que una omisión posterior indica que la prueba no llegó a usarlos y no
    debe pasar desapercibida.
    """
    report = yield
    failure = report.skipped and strict_skip(
        {mark.name for mark in item.iter_markers()}, os.environ
    )
    if failure:
        reason = report.longrepr[-1] if isinstance(report.longrepr, tuple) else report.longrepr
        reason = str(reason).removeprefix("Skipped: ")
        report.outcome = "failed"
        report.longrepr = f"{failure}: {reason}"
    return report


def _skip(reason: str) -> None:
    pytest.skip(reason)


# Mientras la protección local esté vigente, una prueba que intente un paso de optimizador
# de PyTorch se omite antes de modificar pesos. Sin protección, el gancho no se instala.
_GUARD = install_optimizer_guard(_skip)


def pytest_sessionstart(session):
    # La comprobación local completa declara MARS_TITAN_REQUIRE_NATIVE, MARS_TITAN_REQUIRE_CUDA
    # o MARS_TITAN_REQUIRE_REFERENCE para que un binario ausente, un enlace episódico que no
    # carga, la falta de CUDA o una biblioteca de referencia ausente o con otra versión
    # detengan la sesión antes de recoger pruebas, en vez de omitirlas.
    problems = strict_problems(os.environ)
    if problems:
        pytest.exit(
            "Comprobación estricta incumplida: " + "; ".join(problems),
            returncode=pytest.ExitCode.USAGE_ERROR,
        )


@contextmanager
def _hold_as_skip():
    # Los puntos de entrada que ajustan modelos se detienen con LearningHoldError antes de
    # abrir fuentes o crear salidas. Bajo la protección, la prueba se omite con su motivo.
    try:
        yield
    except LearningHoldError as error:
        pytest.skip(str(error))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    with _hold_as_skip():
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    with _hold_as_skip():
        return (yield)


@pytest.fixture
def learning_hold(tmp_path_factory, monkeypatch):
    """Seleccionar una protección temporal: False bloquea, True permite y None la deja ausente."""

    def select(allowed):
        path = tmp_path_factory.mktemp("learning-hold") / "training-hold.json"
        if allowed is not None:
            path.write_text(json.dumps({"training_allowed": allowed}), encoding="utf-8")
        monkeypatch.setenv(HOLD_ENV, str(path))
        return path

    return select


@pytest.fixture
def learning_doubles(tmp_path_factory, monkeypatch):
    """Permitir un lanzador cuyo aprendizaje está sustituido por binarios o ejecutores simulados.

    Solo procede cuando la prueba no puede ejecutar ningún ajuste real. El gancho de PyTorch
    instalado al inicio de la sesión sigue omitiendo cualquier paso de optimizador. Cada
    archivo que lo pide figura en el inventario de `tests/learning_hold_lowering.py`.
    """
    path = allowed_hold(tmp_path_factory.mktemp("learning-hold") / "training-hold.json")
    monkeypatch.setenv(HOLD_ENV, str(path))
    return path


@pytest.fixture(scope="session")
def python_shebang(tmp_path_factory):
    """Primera línea de los ejecutables falsos escritos en Python, válida con rutas con espacios."""
    return _python_shebang(tmp_path_factory.mktemp("interpreter"))


@pytest.fixture
def source_environment():
    """Entorno de un subproceso que importa el paquete de este árbol y no otro instalado.

    Las rutas de `pythonpath` de pytest solo valen para su propio intérprete.
    """
    source = str(Path(__file__).resolve().parents[1] / "src")
    current = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=source + os.pathsep + current if current else source)

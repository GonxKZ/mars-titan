# Guía de Contribución — MARS-TITAN V15

Este repositorio sigue contratos estrictos de integridad causal punto-en-el-tiempo (`PIT`), precisión numérica **`IEEE-754 FP32` (`#1934`)**, aislamiento transversal entre mercados (`FM-8 = 0.000e+00`) y verificación reproducible. Antes de abrir un cambio, revisa las reglas innegociables y ejecuta las puertas locales del [`Makefile`](Makefile).

---

## 1. Requisitos del Entorno

- **Python 3.12+** gestionado exclusivamente mediante [`uv`](https://docs.astral.sh/uv/) y bloqueado con [`uv.lock`](uv.lock) (`pyproject.toml`).
- **CMake 3.25+** y compilador **C++20 / C17** con soporte OpenMP (`g++` o `clang++`) para los motores nativos de [`native/`](native/README.md).
- **Node.js 20+** para ejecutar la suite de pruebas sin dependencias externas de la aplicación estática [`site/`](site/README.md) (`make docs`).
- **GPU CUDA opcional** (`NVIDIA Blackwell sm_120 / sm_121` o `Hopper sm_90`) únicamente cuando se modifiquen kernels Triton en [`src/mars_titan/v15/kernels/`](src/mars_titan/v15/kernels/__init__.py) o `CUDA Graphs`.

Instalación limpia:

```bash
make setup
```

---

## 2. Invariantes Científicos y de Ingeniería Innegociables

1. **Sello temporal `Mode A` / `Mode B` (`INV-D01`, `INV-D02`):** Todo desarrollo, ajuste de hiperparámetros, selección arquitectónica y test unitario debe operar estrictamente en `Mode A` (`< 2024-01-01T00:00:00Z`) o sobre datos sintéticos deterministas. Queda terminantemente prohibido inspeccionar o ajustar decisiones usando el tramo sellado `Mode B` (`2024+`).
2. **Precisión estricta `IEEE-754 FP32` (`#1934`, `INV-P01`, `INV-P02`, `INV-P09`):** No se admiten `TF32`, `bfloat16`, `float16`, `float8` ni dtypes complejos (`complex64` / `complex128`) en rutas V15. En C++20/17 es obligatorio conservar `-fno-fast-math -ffp-contract=off` para mantener paridad `0-ULP` entre `x86-64` (`AMD EPYC`) y `ARM64` (`NVIDIA Grace`).
3. **Frontera cerrada de `5` familias (`F1–F5`, `INV-P05`) y aislamiento `FM-8` (`INV-S01`, `INV-S02`):** El registro canónico [`src/mars_titan/v15/families/adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py) contiene exclusivamente `F1..F5` (solo `F5` accede a `Stage 4` RL) y ninguna operación transversal puede mezclar estadísticas ni gradientes entre las `9` cohortes legales `FM-8` ni con ranuras de padding (`fm8 == -1`).
4. **Geometría `Single-Zero` (`INV-P04`) y modo desactivado (`INV-P03`):** Todo órgano residual opcional debe preservar identidad exacta en `step 0` (`W_out = 0`, `W_in != 0` para evitar puntos de silla doble-cero) y devolver identidad exacta (`0.000e+00`) cuando `enabled=False`.
5. **Seguridad y CSP estricta:** Los cosechadores de red deben validar hosts ASCII (`host.isascii()`) salto a salto sin seguir redirecciones ciegas (defensa anti-SSRF RFC 3490), escribir ficheros de forma atómica con verificación SHA-256, y [`site/index.html`](site/index.html) debe respetar `Content-Security-Policy: default-src 'self'` (cero CDNs externas y cero atributos `style` en línea).

---

## 3. Puertas de Calidad del `Makefile`

| Orden | Qué verifica | Cuándo ejecutarla |
|---|---|---|
| `make setup` | Sincroniza el entorno virtual exacto desde `uv.lock` (`--locked --all-extras`). | Al clonar o tras cambios en dependencias. |
| `make lint` | Ejecuta `ruff check` y `ruff format --check` sobre `src/`, `tests/` y `scripts/`. | Antes de cualquier commit (*fail-fast*). |
| `make check` | Ejecuta `make lint` + `uv run python scripts/check_repository.py`. | Al añadir, mover o eliminar ficheros. |
| `make test-v15` | Ejecuta la suite canónica `tests/v15` (`46` suites, `700` propiedades Hypothesis `@given`). | En cualquier cambio a `src/mars_titan/v15/`. |
| `make test-fast` | Ejecuta las pruebas rápidas excluyendo tests marcados `slow` o `cuda`. | Iteración rápida en CPU (`CUDA_VISIBLE_DEVICES=""`). |
| `make native-build` | Compila los objetivos C++20/17 en `build/native/v15-release`. | Al tocar [`native/`](native/README.md). |
| `make test-native` | Compila C++20/17, pasa `ctest` (`3/3`) y valida los puentes Python `SoA`. | Al tocar motores C++20 o puentes `rl_worlds`. |
| `make test-cuda` | Ejecuta pruebas de kernels Triton Blackwell y guardias IEEE `FP32` en GPU. | Al tocar [`src/mars_titan/v15/kernels/`](src/mars_titan/v15/kernels/__init__.py) o CUDA Graphs. |
| `make docs` | Ejecuta `node --test site/tests/*.test.mjs` sobre la web estática [`site/`](site/README.md). | Al tocar cualquier fichero de `site/`. |
| `make test` | Puerta completa en CPU/entorno activo (`make check` + `pytest`). | Antes de cerrar una rama o abrir *pull request*. |

---

## 4. Organización de Directorios y Documentación de Referencia

- **Código fuente principal:** [`src/mars_titan/v15/`](src/mars_titan/v15/__init__.py) (núcleo V15) y [`src/mars_titan/`](src/mars_titan/__init__.py) (módulos compartidos de datos, modelos, calibración y evaluación).
- **Motores nativos C++20/17:** [`native/README.md`](native/README.md).
- **Scripts operativos y constructores de datasets:** [`scripts/README.md`](scripts/README.md).
- **Configuraciones hardware y catálogos:** [`configs/README.md`](configs/README.md), [`data/README.md`](data/README.md) y [`thesis/README.md`](thesis/README.md).
- **Observatorio y Atlas Arquitectónico Web (GitHub Pages):** [`site/README.md`](site/README.md).
- **Libro mayor de auditoría e invariantes formales:** [`docs/research/v15_master_scientific_defense_and_audit_ledger.md`](docs/research/v15_master_scientific_defense_and_audit_ledger.md) y [`docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md).

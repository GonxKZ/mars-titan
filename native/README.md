# Núcleo nativo de simulación

`mars_titan_simulation` es una biblioteca compartida con una interfaz C. `mars_titan_financial` contiene la sesión financiera pura y `mars-titan-sim` permite ejecutarla desde un programa C++ autónomo. CMake mantiene C17 para los consumidores de la interfaz C y C++20 para la implementación. Los perfiles usan Ninja y dos trabajos de compilación. CUDA continúa desactivada por defecto.

La configuración requiere CMake 3.24 o posterior, Ninja y compiladores de C y C++. Desde `native/`:

```bash
cmake --preset native-debug
cmake --build --preset native-debug
ctest --preset native-debug
```

Los binarios y `compile_commands.json` se guardan en `build/native/`, fuera de este directorio. En Linux, la biblioteca de Release se genera en `build/native/native-release/libmars_titan_simulation.so`, respecto a la raíz del repositorio.

```bash
cmake --preset native-release -DMARS_TITAN_BUILD_RUNNER=ON
cmake --build --preset native-release
ctest --preset native-release
../build/native/native-release/mars-titan-sim --help
```

Las pruebas de CTest que aplican pasos de optimizador sobre datos sintéticos (PPO y los controles de adaptadores) llevan la etiqueta `optimizer-steps` y no se ejecutan mientras dure el bloqueo de aprendizaje. Hay dos barreras independientes:

1. Se registran con `mars_titan_add_optimizer_step_test` (`cmake/OptimizerStepTests.cmake`), que las lanza a través de `mars-titan-learning-gate`. El lanzador lee la misma protección que los binarios con `mars_titan_learning_hold` y, si bloquea, termina con el código 77 antes de ejecutar la prueba. CTest lo recibe como `SKIP_RETURN_CODE` y la marca como saltada, también en una llamada sin perfil como `ctest --test-dir <build>`. Una protección ilegible la detiene como fallo, sin lanzarla. Al final de `CMakeLists.txt`, `mars_titan_require_gated_optimizer_step_tests()` detiene la configuración si una prueba con la etiqueta no pasa por el lanzador o si una que pasa por él pierde la etiqueta o el código de salto.
2. Los presets de pruebas heredan de `native-test`, que excluye la etiqueta. Así esas pruebas ni siquiera aparecen en `ctest --preset`.

La prueba `learning_gate` comprueba el lanzador sin lanzar ninguna prueba real. Con la protección bloqueada de la configuración y con una ilegible, el lanzador no ejecuta una orden propia que solo deja una marca. El camino que permite aprender se comprueba llamando a la función del lanzador con la decisión ya tomada, sin escribir una protección permitida.

Los perfiles habituales de Clang y GCC activan `MARS_TITAN_BUILD_RUNNER` para construir la sesión y el ejecutable. `MARS_TITAN_BUILD_RUNNER=OFF` con `MARS_TITAN_BUILD_FINANCIAL=ON` permite compilar solo la sesión y sus pruebas. El ejecutable requiere UNIX por sus bloqueos y escrituras confirmadas. Las bibliotecas pueden configurarse por separado en MSVC. Una fuente requerida que falta produce un error de configuración.

El programa utiliza Arrow y Parquet C++, OpenSSL Crypto y [nlohmann_json 3.12.0](https://github.com/nlohmann/json/releases/tag/v3.12.0). La descarga de JSON se verifica con el SHA-256 publicado. CMake busca primero los paquetes del SDK Arrow/Parquet. En Linux puede localizar las cabeceras y bibliotecas C++ de PyArrow mediante `uv` durante la configuración. El ejecutable enlaza `libarrow` y `libparquet`, sin `arrow_python` ni `libpython`. JSON y las dependencias de archivos quedan fuera de la sesión pura.

La identidad compilada separa la huella de fuentes y cabeceras de la huella de compilación. Esta última incorpora compiladores y versiones, sistema y arquitectura, C++20, configuración, flags, opciones de los objetivos, endurecimiento STL, sanitizadores, cobertura, LTO y PGO. Cuando se usa PGO, incluye también el contenido de sus perfiles. Debug, Release y GCC tienen identidades distintas. `native-build-identity-Release.txt`, o el archivo equivalente de cada configuración, permite consultar los valores utilizados. Es una identidad de configuración y fuentes, no un hash del binario.

La huella de fuentes incluye `accurate_sum.hpp` y los módulos de CMake que preparan la compilación. Los cambios en esos archivos hacen que CMake vuelva a calcular ambas huellas antes de compilar. El ejecutable registra también el identificador y la versión del compilador y el tipo de build.

## Perfiles y diagnósticos

| Perfil | Finalidad |
| --- | --- |
| `native-debug` | Clang, símbolos, avisos como errores y análisis de lifetime disponible. |
| `native-release` | Release con paridad de coma flotante y endurecimiento STL. |
| `native-asan-ubsan` | AddressSanitizer, UndefinedBehaviorSanitizer y detección de fugas cuando la plataforma la admite. |
| `native-tsan` | ThreadSanitizer en una compilación independiente. |
| `native-msan` | MemorySanitizer con libc++ y libc++abi instrumentadas. |
| `native-static-analysis` | clang-tidy y analizador de rutas de Clang. |
| `native-fuzz` | libFuzzer con ASan y UBSan, entradas y tiempo acotados. |
| `native-coverage` | Cobertura LLVM de líneas y ramas, separada de Release y los sanitizadores. |
| `native-gcc-debug`, `native-gcc-release` | Compilación alternativa con GCC (`-fno-fast-math -ffp-contract=off`). |
| `native-gcc-asan-ubsan` | AddressSanitizer + UndefinedBehaviorSanitizer con GCC (`MARS_TITAN_SANITIZER=address-undefined`, `-fno-sanitize-recover=all`, `-ffp-contract=off`). |
| `native-gcc-analysis` | Analizador de rutas de GCC mediante `-fanalyzer`. |
| `native-profile` | RelWithDebInfo con símbolos y punteros de pila. |

`native-asan` conserva el nombre del perfil anterior y equivale a `native-asan-ubsan`. Los perfiles `native-msvc-debug`, `native-msvc-release`, `native-msvc-asan` y `native-msvc-analysis` están disponibles en Windows, desde un entorno de desarrollo de MSVC con Ninja. Incluyen las opciones compatibles `/W4`, `/permissive-`, `/sdl`, `/fp:strict` y `/analyze` cuando se solicita. Estos perfiles de Windows no se han probado en este equipo.

La sesión pura incluye `FinancialBatch`, observaciones contiguas y contexto externo fechado, y `MarkovFilter`, un filtro causal con parámetros congelados. Las pruebas `financial_batch` y `markov_filter` utilizan los mismos perfiles de diagnóstico. `mars-titan-batch-benchmark` compara hasta 4096 entornos con la ejecución secuencial, sin Python ni GPU. La [guía de entornos por lotes](../docs/engineering/batched-rl-environments.md) describe reinicio, recuperación, límites y el alcance técnico de sus medidas.

`mars_titan_episodic_projection` contiene la proyección del codec episódico, sin LibTorch, y se compila con el núcleo de simulación. El enlace `_episodic_native` la expone como `project_codec_block`, que multiplica y después suma como el einsum de la línea base x86-64, y como `project_codec_block_fused`, que hace cada paso con una FMA como el einsum de NumPy en aarch64. La prueba `episodic_projection` compara las dos bit a bit con una referencia escalar escrita con el orden de sumas de `numpy.einsum`, con anchuras, filas y salidas que recorren cada mosaico y cada resto. En x86-64, GCC y Clang compilan además versiones AVX2 y AVX-512 del mismo cálculo, y `project_block` elige en la primera llamada la más ancha que admite el procesador. No se usan clones con `ifunc` porque su resolutor se ejecuta antes que ThreadSanitizer y lo hace fallar. La prueba recorre todas las versiones disponibles y `mars-titan-projection-benchmark` mide cada una con las formas del codec. Un procesador sin AVX2 usa la versión portable. El [codec episódico](../docs/engineering/episodic-codec.md) explica cuándo la usa.

CMake comprueba el soporte de los avisos antes de activarlos. Incluye conversiones, cambios de signo, ocultación de nombres, formatos, desreferencias nulas y otros diagnósticos de C++. En Clang intenta primero Lifetime Safety y después la combinación experimental `-Xclang -fexperimental-lifetime-safety -Wexperimental-lifetime-safety`. GCC utiliza los avisos de referencias y punteros colgantes que admita.

libstdc++ utiliza `_GLIBCXX_ASSERTIONS`. Cuando se detecta libc++ con modos de endurecimiento, Release utiliza el modo rápido y los perfiles de verificación el extensivo. Las opciones se aplican a los objetivos propios mediante `mars_titan_configure_target`.

## Análisis estático

El perfil de análisis exige una instalación ejecutable de clang-tidy. Con Clang 21, la herramienta utilizada se puede instalar en el entorno del usuario:

```bash
uv tool install clang-tidy==21.1.6
cmake --preset native-static-analysis
cmake --build --preset native-static-analysis
ctest --preset native-static-analysis
```

También puede indicarse su ruta mediante la variable CMake `MARS_TITAN_CLANG_TIDY`. Se comprueba que clang-tidy comparte la versión principal del compilador Clang. `.clang-tidy` selecciona análisis de rutas, errores, rendimiento, portabilidad y comprobaciones de las C++ Core Guidelines compatibles con el estándar del proyecto.

El objetivo `static-analysis` utiliza `clang-check` y la base de comandos de compilación para analizar las fuentes propias activadas, incluidas la sesión y el ejecutable. Devuelve un error cuando detecta un problema. En GCC y MSVC, el análisis forma parte de la compilación del perfil correspondiente. Una herramienta solicitada que falta o no acepta las opciones produce un error de configuración.

## Sanitizadores y pruebas

```bash
cmake --preset native-asan-ubsan -DMARS_TITAN_BUILD_RUNNER=ON
cmake --build --preset native-asan-ubsan
ctest --preset native-asan-ubsan
```

Los tests `simulation`, `concurrency` y `c_abi` comprueban la contabilidad, las llamadas concurrentes y un consumidor C17 real. La sesión añade `financial_session`. El perfil de fuzzing añade `fuzz_smoke` y, cuando la sesión está activada, `fuzz_session_smoke`. Si también está activado el ejecutable, `fuzz_serialization_smoke` comprueba la lectura JSON acotada y la conservación de snapshots al serializarlos y recuperarlos. Su semilla se copia a `fuzz-json-corpus` en el directorio de build y las entradas generadas se guardan allí. Cada ejecución utiliza 1000 entradas, semilla 42, un máximo de 4096 bytes por entrada y un límite de 2048 MiB. Cada test tiene un tiempo máximo.

Los perfiles instrumentados conservan símbolos y punteros de pila. CTest solicita trazas simbolizadas y utiliza `llvm-symbolizer` cuando está disponible. Las búsquedas de símbolos por red quedan desactivadas. ASan y UBSan se combinan entre sí. TSan y MSan requieren sus propios directorios y runtimes.

Las referencias numéricas exhaustivas de `simulation` y `episodic_projection` tienen límites de 240 y 480 segundos con sanitizadores. Sin instrumentación conservan 60 y 120 segundos. Los casos, las tolerancias y las aserciones son los mismos. En la comprobación del 17 de octubre con TSan necesitaron 64,69 y 132,44 segundos, respectivamente, por lo que los límites anteriores detenían ambas antes de terminar.

MSan no se configura con una biblioteca estándar sin instrumentar. `MARS_TITAN_MSAN_STDLIB_ROOT` debe señalar una instalación de libc++ y libc++abi compiladas con MSan, con cabeceras en `include/c++/v1` y bibliotecas en `lib`. CMake comprueba esas rutas y las referencias a la instrumentación. La presencia del runtime de Clang por sí sola no basta. En ausencia de estas dependencias, el perfil termina con un error explícito.

El preset `native-msan` utiliza `-O1 -g` en la compilación Debug, como recomienda la [guía de MemorySanitizer de LLVM](https://clang.llvm.org/docs/MemorySanitizer.html#usage). Conserva la instrumentación, los símbolos y las comprobaciones de Debug. Esta opción afecta solo a ese preset.

La [preparación de LLVM para MSan](cmake/msan-runtime.md) fija la versión, el commit y las opciones de la instalación local.

El target `mars-titan-torch-allocation-check`, disponible con `native-candidate-cuda`, enlaza únicamente LibTorch. Repite 30 veces un producto de matrices y su backward en FP32 y FP64, destruye los tensores y consulta los bytes asignados y reservados. No crea optimizadores ni vacía las cachés. Sirve como control para separar las asignaciones del runtime de las de los modelos. Desde `native/`, después de configurar ese preset:

```bash
cmake --build --preset native-candidate-cuda --target mars-titan-torch-allocation-check
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.0625 \
  compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 \
  ../build/native/native-candidate-cuda/mars-titan-torch-allocation-check
```

El 17 de octubre, con PyTorch 2.14.0+cu130, los bytes asignados se mantuvieron en 67.108.864 y los reservados en 69.206.016 en las 30 repeticiones. Compute Sanitizer terminó con código 99 y señaló 136.316.928 bytes en siete asignaciones al salir. Este resultado reproduce una parte de la [incidencia #202](https://github.com/GonxKZ/mars-titan/issues/202) sin enlazar MARS-TITAN. No acredita que toda la incidencia sea del runtime ni que el cierre esté libre de fugas.

`mars-titan-cuda-lifetimes` añade snapshots por dirección, controles `empty`, `gemm`, `gru` y `candidate`, y entre 1 y 300 repeticiones. Necesita cabeceras completas de CUDA de la misma versión mayor que el runtime de Torch. Enlaza las bibliotecas del entorno fijado, sin sustituirlas por las del Toolkit. Desde `native/`:

```bash
cmake --build --preset native-candidate-cuda --target mars-titan-cuda-lifetimes
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.0625 \
  compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 \
  ../build/native/native-candidate-cuda/mars-titan-cuda-lifetimes candidate 30 keep \
  > cuda-lifetimes.log 2>&1
uv run --no-sync python ../scripts/analyze_cuda_lifetimes.py \
  --log cuda-lifetimes.log --output cuda-lifetimes-analysis.json
```

El modo `release-workspaces` solo sirve para atribuir reservas tras sincronizar y destruir los tensores. No vacía la caché ni destruye handles. El analizador no sobrescribe informes. La [comprobación del 18 de octubre](../reports/engineering/cuda-lifetimes-20261018/README.md) conserva el código 99, separa dispositivo y host, registra 300 ciclos sin crecimiento observado y documenta el intento ASan/UBSan que no pudo inicializar CUDA.

```bash
cmake --preset native-msan -DMARS_TITAN_BUILD_FINANCIAL=ON \
  -DMARS_TITAN_MSAN_STDLIB_ROOT="${MSAN_STDLIB_ROOT:?Define la instalación instrumentada}"
```

El núcleo y la sesión pura se comprueban con MSan. Ese perfil excluye explícitamente `mars-titan-sim` porque Arrow y OpenSSL son bibliotecas precompiladas sin instrumentación MSan. El ejecutable sigue disponible para ASan, UBSan, TSan y análisis del código propio.

La ejecución de los sanitizadores depende también del sistema operativo y de su espacio de direcciones. Un fallo de inicialización del runtime no equivale a una prueba superada. No se cambian permisos, ASLR ni opciones del sistema para ocultarlo. MSVC dispone de ASan en un perfil separado de las comprobaciones `/RTC` de Debug.

Las pruebas locales de `tests/native/test_diagnostics.py` usan programas temporales para comprobar avisos, accesos inválidos y herramientas ausentes. Se ejecutan desde la raíz:

```bash
uv run --locked pytest tests/native/test_diagnostics.py
```

## Release y medición

Release utiliza `-fno-fast-math` y `-ffp-contract=off` en GCC y Clang. MSVC utiliza `/fp:strict` cuando lo admite. LTO y PGO están desactivados. La instrumentación de sanitizadores, el perfil de rendimiento y CUDA se configuran por separado.

`MARS_TITAN_ENABLE_IPO=ON` solicita LTO para Release y comprueba su disponibilidad. `MARS_TITAN_PGO=generate` y `MARS_TITAN_PGO=use` son opciones explícitas. GCC utiliza un directorio de perfiles. Clang genera archivos `.profraw` y consume un archivo `.profdata` combinado con `llvm-profdata`. La ruta se indica mediante `MARS_TITAN_PGO_DATA`. Estos modos necesitan una carga representativa y una comparación de paridad y tiempo total antes de adoptar sus resultados.

LTO y PGO se midieron el 10 de octubre de 2026 en la etapa RL nativa con un perfil de `mars-titan-policy-benchmark` sobre cintas reales. Dieron las mismas huellas de contenido que Release, pero ninguna variante ganó de forma reproducible en los cuatro escenarios de las dos tandas, así que Release los mantiene desactivados ([informe](../reports/engineering/native-build-variants-20261010/README.md)). El 15 de octubre se midió además el tamaño de las salidas: LTO lo reduce un 40 %, sobre todo en los ejecutables de pruebas, y PGO un 1 %. La decisión no cambia ([informe](../reports/engineering/native-build-cache-20261015/README.md#tamaños-486)).

`native-ppo-dev` y `native-candidate-cuda-dev` son los presets de Release de PPO y de la referencia GRU en CUDA con ccache y mold, solo para desarrollo. ccache no cambia los objetos y mold reduce el enlazado a un tercio, pero cambia la disposición de los ejecutables. No deben usarse en la campaña. La identidad compilada registra el lanzador y el enlazador, pero todavía nada rechaza una identidad compilada con ccache o mold en `rl check`, `rl run` ni en los lanzadores. Necesitan `ccache`, `mold` y CMake 3.29 o posterior para `CMAKE_LINKER_TYPE`.

Los presets de desarrollo fijan la caché de ccache en `~/.cache/mars-titan/ccache`, con sus temporales dentro y un límite de 4 GiB (`CCACHE_DIR`, `CCACHE_TEMPDIR` y `CCACHE_MAXSIZE`). Así no ocupa `/tmp`, que es memoria en este equipo, ni entra en el repositorio. `CCACHE_BASEDIR` apunta a la raíz del worktree, de modo que ccache escribe como relativas las rutas de dentro y dos worktrees con las mismas fuentes comparten la caché. La identidad compilada solo entra en la orden de `src/build_identity.cpp`, así que un worktree nuevo con la caché llena compila en unos diez segundos en vez de unos dos minutos ([informe](../reports/engineering/native-build-cache-20261015/README.md)). Las variables viajan con el preset de configuración y su preset de compilación las hereda, así que se aplican con `cmake --build --preset`. Llamar a `ninja` directamente sobre la carpeta de compilación usa la configuración global de ccache. `ccache --show-stats` con el mismo `CCACHE_DIR` muestra los aciertos y el espacio ocupado.

```bash
cmake --preset native-ppo-dev
cmake --build --preset native-ppo-dev
```

La medición del núcleo debe incluir la preparación de entradas y el enlace con Python, además del tiempo interno. Deben registrarse las versiones, la configuración, las formas de los datos, las repeticiones, la memoria y el error frente a la referencia. Los tiempos de los perfiles instrumentados describen esas comprobaciones, no el rendimiento de Release.

## Cobertura de líneas y ramas

```bash
cmake --preset native-coverage -DMARS_TITAN_BUILD_RUNNER=ON
cmake --build --preset native-coverage
ctest --preset native-coverage
cmake --build --preset native-coverage --target coverage-report
```

El perfil utiliza contadores atómicos para las pruebas concurrentes. `llvm-profdata` combina los perfiles y `llvm-cov` genera un resumen y `build/native/native-coverage/coverage/native-coverage.json`, respecto a la raíz del repositorio. El informe excluye pruebas, cabeceras del sistema y dependencias externas. Los nombres de fuentes del proyecto quedan relativos al repositorio. El informe rechaza perfiles anteriores a los binarios para evitar mezclar ejecuciones de versiones distintas.

Las pruebas externas del ejecutable pueden escribir en el mismo directorio mediante `LLVM_PROFILE_FILE`. La cobertura registra líneas y ramas observadas. Las pruebas de comportamiento y de mutación deben comprobar qué errores detectan esos recorridos.

Referencias: [AddressSanitizer](https://clang.llvm.org/docs/AddressSanitizer.html), [UndefinedBehaviorSanitizer](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html), [MemorySanitizer](https://clang.llvm.org/docs/MemorySanitizer.html), [ThreadSanitizer](https://clang.llvm.org/docs/ThreadSanitizer.html) y [clang-tidy](https://clang.llvm.org/extra/clang-tidy/).

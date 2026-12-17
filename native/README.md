# `native/` — Motores Bare-Metal C++20 / C17 con Paridad Exacta `0-ULP` Multi-Arquitectura

Este árbol independiente de CMake ([`CMakeLists.txt`](CMakeLists.txt) y [`CMakePresets.json`](CMakePresets.json)) implementa los simuladores financieros deterministas en diseño *Structure-of-Arrays* (`SoA`), la contabilidad exacta de capital en enteros de `128` bits (`i128` femto-unidades, $10^{-15}$) y las reducciones compensadas libres de error (`TwoProd` / `TwoSum` `DD64` de `106` bits) de **MARS-TITAN V15**.

## Garantías de Exactitud IEEE-754 y Portabilidad Multi-Arquitectura (`INV-P08`, `INV-P09`)

1. **Inhibición estricta de contracción FMA y reasociación:** Todos los objetivos V15 se compilan obligatoriamente con `-fno-fast-math -ffp-contract=off` (o `/fp:strict` en MSVC), impidiendo que `ARM64` (`NVIDIA Grace`) fusione `a * b + c` en instrucciones `fmadd`/`fmsub` con redondeo distinto al de `x86-64` (`AMD EPYC Zen4/Zen5` en nodos `G4`).
2. **Paridad `0-ULP` entre `x86-64` (`AVX-512`) y `ARM64` (`NEON`) e invarianza al número de hilos:** Los árboles de reducción anclados a índice (`SIMD8-EFT` y `K-REPRO-EFT`) evalúan exactamente el mismo grafo algebraico con `1`, `8`, `20` o `64` hilos OpenMP, produciendo **huellas SHA-256 bit a bit idénticas (`0.000e+00` deriva)** entre Python de referencia, `AMD EPYC` y `ARM64 Grace`.
3. **Optimización nativa segura (`MARS_TITAN_NATIVE_ARCH`):** Permite habilitar generación de código específica del procesador anfitrión (`-march=native` / `-mcpu=native`) manteniendo intactas las barreras IEEE-754 `-fno-fast-math -ffp-contract=off`.

---

## Inventario de Cabeceras, Fuentes y Tests CTest

- **Cabeceras públicas (`include/`):**
  - [`include/v15_exact_math.hpp`](include/v15_exact_math.hpp) — Primitivas `DD64` (`TwoSum`, `TwoProd`), contabilidad `i128` femto-NAV y utilidades IEEE-754 sin llamadas a `libm` en bucle crítico.
  - [`include/v15_rollout_soa.hpp`](include/v15_rollout_soa.hpp) — Interfaz C/C++20 `SoA` alineada (`alignas(128)`) para *rollouts* paralelos aislados por partición `FM-8` (`LUT` de `64` ranuras en $O(N)$).
  - [`include/v15_multiagent_sim.hpp`](include/v15_multiagent_sim.hpp) — Simulador multi-agente con impacto de mercado de Obizhaeva–Wang y leyes de ejecución verificables.
  - [`include/mars_titan/simulation.h`](include/mars_titan/simulation.h) — ABI C estable (`mars_titan_simulation`) para simulación de órdenes con comisiones, deslizamiento y préstamo.
  - [`include/wave4_v15_sim_upgrade.hpp`](include/wave4_v15_sim_upgrade.hpp) — Extensión opcional Wave 4 (`V3Ex`, `OW2 Q32` sin arbitraje, `SInt256` $O(N)$ y `FillResult` exacto, paridad `0-bit` con `V3`).
- **Implementaciones (`src/`):**
  - [`src/v15_world_sim_core.cpp`](src/v15_world_sim_core.cpp) — Motor `WorldStepperV3SoA` (`994×–2,551×` frente a bucle Python con `0` bits de deriva; incluye modo libre de arbitraje Gatheral `ow_impact_mode = 1`).
  - [`src/v15_multiagent_sim.cpp`](src/v15_multiagent_sim.cpp) — Motor `MultiAgent` `SoA` (`384×–441×` speedup verificado).
  - [`src/v15_rollout_soa.cpp`](src/v15_rollout_soa.cpp) — Motor de *rollout* multi-episodio con árbol `DD64` de `8` carriles y planificación OpenMP dinámica (`6.21×–7.83×` adicional en `20` núcleos).
  - [`src/wave4_v15_sim_upgrade.cpp`](src/wave4_v15_sim_upgrade.cpp) — Biblioteca `libv15_wave4_sim_upgrade.so` (`1.457×–3.272×` en `SInt256`, `0` arbitraje en `1,6M` barras `OW2 Q32`).
  - [`src/wave4c_native_cpp20_accel.cpp`](src/wave4c_native_cpp20_accel.cpp) — Biblioteca `libv15_wave4c_accel.so` (aceleración de microestructura `OW3 + Bucci` con paridad exacta `0`-femto en `188 × 1.001` pasos OOS reales, integración directa con la arena multiagente `Wave 4F R3` y `ASan/UBSan` limpio en `N = 15.000`).
  - [`src/accurate_sum.hpp`](src/accurate_sum.hpp) y [`src/simulation.cpp`](src/simulation.cpp) — Acumulador exacto de referencia y simulador base C++17.
  - *(Complementario en calibración Python/C++):* [`../src/mars_titan/calibration/native/pareto_aligner_omp.cpp`](../src/mars_titan/calibration/native/pareto_aligner_omp.cpp) implementa el alineador Pareto `Native-SoA9`, `K-REPRO-EFT` (`55.6×` frente a `AccurateSum`) y `DM-OCO-Q`.
- **Suite nativa CTest (`tests/`, `6/6 PASS` en Commit `#5` `23443003`, limpio bajo `GCC-12` AVX-512 `-Werror` y `ASan/UBSan`):**
  - [`tests/test_v15_world_sim_core.cpp`](tests/test_v15_world_sim_core.cpp) (`v15_world_sim_core`)
  - [`tests/test_v15_multiagent_sim.cpp`](tests/test_v15_multiagent_sim.cpp) (`v15_multiagent_sim`)
  - [`tests/test_v15_rollout_soa.cpp`](tests/test_v15_rollout_soa.cpp) (`v15_rollout_soa`)
  - [`tests/test_v15_baremetal_w3b.cpp`](tests/test_v15_baremetal_w3b.cpp) (`v15_baremetal_w3b`)
  - [`tests/test_wave4_cpp20_sim_upgrade.cpp`](tests/test_wave4_cpp20_sim_upgrade.cpp) (`v15_wave4_cpp20_sim_upgrade`)
  - [`tests/test_wave4c_cpp20_accel.cpp`](tests/test_wave4c_cpp20_accel.cpp) (`v15_wave4c_cpp20_accel`)

---

## Compilación y Verificación (`Release` y `ASan + UBSan`)

Desde la raíz del repositorio mediante el [`../Makefile`](../Makefile):

```bash
# Compila todos los objetivos C++20/17 en build/native/v15-release
make native-build

# Ejecuta las 6 suites CTest nativas + las pruebas Python de enlace SoA/paridad
CUDA_VISIBLE_DEVICES="" make test-native
```

Por defecto [`CMakeLists.txt`](CMakeLists.txt) mantiene `MARS_TITAN_BUILD_NANOBIND=OFF` para compilar únicamente los objetivos C/C++20 puros sin exigir *bindings* Python opcionales (habilitable bajo demanda con `-DMARS_TITAN_BUILD_NANOBIND=ON` cuando el grupo opcional `dev-native` está instalado).

O directamente con CMake y CTest (incluyendo el preset con sanitizadores `AddressSanitizer` + `UndefinedBehaviorSanitizer` definidos en [`CMakePresets.json`](CMakePresets.json)):

```bash
cmake -S native -B build/native/v15-release -DCMAKE_BUILD_TYPE=Release
cmake --build build/native/v15-release -j
ctest --test-dir build/native/v15-release --output-on-failure

# Verificación con ASan + UBSan (requiere compilador compatible con sanitizadores)
cmake --preset asan-ubsan -S native
cmake --build --preset asan-ubsan
ctest --preset asan-ubsan
```

Documentación científica completa de las optimizaciones nativas y sus pruebas de invariantes: [`../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md) y [`../docs/research/v15_master_scientific_defense_and_audit_ledger.md`](../docs/research/v15_master_scientific_defense_and_audit_ledger.md) (§9 y §10).

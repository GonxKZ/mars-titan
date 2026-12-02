# MARS-TITAN V14 — Documentación Técnica y Científica para el TFM (Entregable 3)

> **Resumen ejecutivo:** Este árbol documental consolida la trazabilidad histórica, arquitectónica, matemática, numérica, de rendimiento *bare-metal* y operativa de la campaña **MARS-TITAN V14**, conectando directamente la **Segunda Entrega del TFM** (*MARS-TITAN: memoria causal adaptativa para predicción bursátil multimodal*, UNIR, 9 de noviembre de 2026) con el **Entregable 3**. A fecha **2 de diciembre de 2026 (`06:30 CET`)**, el proyecto dispone de **`30/30` modelos históricos completos archivados y verificados con `SHA-256`** sobre los cuatro universos oficiales (`dataset_v14_complete`), el **Parche Integral de Ola 1 (`aba58f7b`)** auditado en 8 pases adversariales, la **Ola 2** en implementación (optimizaciones *bare-metal*, `6` P0 transversales y brazo `v14_window_2020_2023`), y el protocolo cerrado del **estudio controlado `2020–2023`** (`US` y `CN`, 100 % activos reales) listo para su evaluación estricta de `45` métricas y `9` protocolos de robustez.

---

## 1. Índice maestro navegable (`8` bloques temáticos)

### `00_` — Línea temporal cronológica paso a paso (*qué se probó, qué falló, por qué y cómo se resolvió*)
| Documento | Contenido |
|---|---|
| [`00_linea_temporal_investigacion_paso_a_paso/01_fase_inicial_entrega1_entrega2_v3_1.md`](00_linea_temporal_investigacion_paso_a_paso/01_fase_inicial_entrega1_entrega2_v3_1.md) | Orígenes del proyecto (Entrega 1 → Entrega 2), edición `v3.1` *point-in-time*, primeras referencias, rondas de octubre, diagnóstico de escala y políticas `M0..M3`. |
| [`00_linea_temporal_investigacion_paso_a_paso/02_evolucion_olas_1_a_11_y_nacimiento_V12.md`](00_linea_temporal_investigacion_paso_a_paso/02_evolucion_olas_1_a_11_y_nacimiento_V12.md) | Evolución paso a paso de las Olas 1 a 11: hipótesis descartadas, rechazo de `FP16`/`BF16`/`TF32`, nacimiento de `F1`–`F5`, `3MEM`, `OMNI_5FAM` y `V12.5`/`V12.6`/`V12.7`. |
| [`00_linea_temporal_investigacion_paso_a_paso/03_campana_v13_v14_diagnosticos_parches_y_hoja_de_ruta.md`](00_linea_temporal_investigacion_paso_a_paso/03_campana_v13_v14_diagnosticos_parches_y_hoja_de_ruta.md) | Historia completa V13 → V14 (`30/30` modelos), hallazgo de `erank_collapse_guard`, 4 fallos P0 de producción, auditoría de 8 pases (`aba58f7b`), incidentes operativos, Ola 2 y estudio `2020–2023`. |

### `01_` — Arquitecturas detalladas y diagramas (`archify` + Mermaid)
| Documento | Contenido |
|---|---|
| [`01_arquitectura_familias_y_rivales/01_arquitectura_global_y_pipeline_datos.md`](01_arquitectura_familias_y_rivales/01_arquitectura_global_y_pipeline_datos.md) | Arquitectura global extremo a extremo (`5` modalidades + cripto → sello `< 2024` → `SessionStore` → `PRE` → `POST` → Pack C `45` métricas → Drive `SHA-256`), secuencia causal y máquina de estados del entrenamiento. |
| [`01_arquitectura_familias_y_rivales/02_arquitecturas_familias_F1_a_F5_OMNI_3MEM.md`](01_arquitectura_familias_y_rivales/02_arquitecturas_familias_F1_a_F5_OMNI_3MEM.md) | Diagramas y diseño de `Titans-MAC` (`M0..M3`), `F1_apex_synthesis`, `F2_holonic_apex`, `F3_apex_synthesis`, `F4_apex_synthesis`, `F5_apex_synthesis`, `MARS_TITAN_OMNI_5FAM_APEX` y `3MEM_M8_apex_synthesis`. |
| [`01_arquitectura_familias_y_rivales/03_arquitecturas_V12_5_V12_6_V12_7_y_16_rivales.md`](01_arquitectura_familias_y_rivales/03_arquitecturas_V12_5_V12_6_V12_7_y_16_rivales.md) | Diagramas y arquitectura de `V12.5` (MC-JEPA + MoE + Simpléctico), `V12.6` (DualPath Ortogonal), `V12.7` (DFL Sharpe Neto) y taxonomía completa de los **`16` competidores oficiales** (con cautela obligatoria sobre Kronos `<= 2024-06`). |

### `02_` — Auditorías adversariales, parches y pruebas
| Documento | Contenido | Estado |
|---|---|---|
| [`02_auditorias_parches_y_testing/ola1_parche_integral_erank_y_estabilidad.md`](02_auditorias_parches_y_testing/ola1_parche_integral_erank_y_estabilidad.md) | Informe forense de la **Ola 1 (`aba58f7b`)**: paradas falsas `erank_collapse_guard`, `4` fallos P0 vivos, proyección PSD polar `FP64` (96 iter.), sello `< 2024`, checkpoints `0 B` VRAM, 8 pases Codex Astra + `APPROVE`, `311/311` + `438/438` CPU, `28/28` CUDA `sm_121`, `Hypothesis` (`10/10`) y `30/30` mutantes AST. | Cerrado (`aba58f7b`) |
| [`02_auditorias_parches_y_testing/ola2_baremetal_y_p0_transversales.md`](02_auditorias_parches_y_testing/ola2_baremetal_y_p0_transversales.md) | Plan y seguimiento de la **Ola 2**: Rangos 1–5 de optimización *bare-metal* (`/tmp/codex_v14_baremetal_perf_audit.md`), `6` P0 transversales (`#1399`) y cableado sin duplicación del brazo `v14_window_2020_2023`. | En implementación |

### `03_` — Rendimiento *bare-metal* e infraestructura GPU
| Documento | Contenido | Estado |
|---|---|---|
| [`03_rendimiento_baremetal_dgx_g4/infraestructura_dgx_gb10_y_colab_g4.md`](03_rendimiento_baremetal_dgx_g4/infraestructura_dgx_gb10_y_colab_g4.md) | Perfiles exactos `DGX Spark GB10 (sm_121)` y `Colab G4 RTX PRO 6000 (sm_120)`, contrato `FP32 IEEE`, cero *host-syncs*, tabla medida de kernels Triton (`sm_120` y `sm_121`), salvaguardas `XL_4B` y presupuesto `<= 2.900 CCU`. | Verificado |

### `04_` — Campaña histórica completa (`30` modelos archivados)
| Documento | Contenido | Estado |
|---|---|---|
| [`04_campana_historica_30_modelos/inventario_y_resultados_30_modelos.md`](04_campana_historica_30_modelos/inventario_y_resultados_30_modelos.md) | Matriz íntegra 100 % real de los **`30` modelos** de `INDEX.json` (`CN mod`, `US mod`, `CN cont`, `US cont`), análisis `Rank IC` vs `Net Sharpe`, eficiencia `CN` vs `US`, efecto `PRE → POST` y diagnóstico pre-parche de `F2`/`F4`. | Verificado (`30/30`) |

### `05_` — Estudio controlado `2020–2023` (Entregable 3) y alineación con Entrega 2
| Documento | Contenido | Estado |
|---|---|---|
| [`05_estudio_controlado_2020_2023_entregable3/protocolo_entregable3_y_mapeo_entrega2.md`](05_estudio_controlado_2020_2023_entregable3/protocolo_entregable3_y_mapeo_entrega2.md) | Mapeo directo con `Entrega_2.pdf` (§3.3, §4.1.4, §4.2), cortes exactos `2020–2023` (`v14_window_2020_2023`, `gap = 6`), catálogo de `45` métricas + `9` protocolos de robustez + *bootstrap* por bloques, y hoja de ruta Fase 4 (`1926–2023`, intradía y apertura única de `2024`). | Protocolo cerrado |
| [`05_estudio_controlado_2020_2023_entregable3/resultados_2020_2023_pendiente_evaluacion.md`](05_estudio_controlado_2020_2023_entregable3/resultados_2020_2023_pendiente_evaluacion.md) | Tablas maestras listas para rellenar con `--strict-all-models --run-all-robustness` (`12:30–15:15 CET`), estrictamente etiquetadas como `PENDIENTE` (cero cifras fabricadas). | Pendiente de evaluación |

### `06_` — Operaciones, Google Drive y reproducibilidad
| Documento | Contenido | Estado |
|---|---|---|
| [`06_operaciones_y_reproducibilidad/reproducibilidad_drive_y_bitacora_operativa.md`](06_operaciones_y_reproducibilidad/reproducibilidad_drive_y_bitacora_operativa.md) | Mapa de `gdrive2:mars-titan-v14/`, respaldo DGX (`2,674 GiB` verificado), comandos `SHA-256` y bitácora completa de incidentes y soluciones (DNS IPv6, *swap* DGX `--workers 3 → 2`, módulos mezclados en `worktree_prod`, sidecar `repo.tar.gz.sha256` y prioridad `100 % G4`). | Verificado |

### `07_` — Innovaciones e impacto cuantitativo por subsistema *(más allá del Sharpe)*
| Documento | Contenido | Estado |
|---|---|---|
| [`07_innovaciones_e_impacto_por_subsistema/01_innovaciones_arquitectura_y_memoria.md`](07_innovaciones_e_impacto_por_subsistema/01_innovaciones_arquitectura_y_memoria.md) | Impacto `ANTES → DESPUÉS` de `Titans-MAC` (`M0..M3`), `CausalThreeMemoryBank`, `HRRModernHopfieldMemory`, `MC-JEPA`, `CausalFisherMetricTransport` (`FP64` 96 iter.), `F5` TTC verificado, `V12.5`, `V12.6`, `V12.7` DFL auto-adjunto + apéndice demarcado de la pista exploratoria aislada `Familia 6`. | Verificado |
| [`07_innovaciones_e_impacto_por_subsistema/02_innovaciones_optimizacion_calibracion_y_estabilidad.md`](07_innovaciones_e_impacto_por_subsistema/02_innovaciones_optimizacion_calibracion_y_estabilidad.md) | Impacto de `CautiousOrthoGrad`/`Foreach`/`ScheduleFreeMuon` (`46,6×`/`67,3×`), `PeriodicASAM`, `FisherWeightedModelSoup`, `CausalWeightEMA` (`0 B` VRAM), `HiddenRankFloor` ULP + `AdaptiveLearningConvergenceController`, Pack A (`ECE -75 %..-96 %`, `C++17 4,30×`), Pack C `45` métricas y sellos `< 2024` / `FP32`. | Verificado |
| [`07_innovaciones_e_impacto_por_subsistema/03_innovaciones_baremetal_sistemas_y_testing.md`](07_innovaciones_e_impacto_por_subsistema/03_innovaciones_baremetal_sistemas_y_testing.md) | Impacto de kernels Triton Blackwell (`hasta 41,66×`), `0` *host-syncs* + anillo DMA `0,000e+00`, Ola 2 (`XL_4B` 0-OOM), `SessionStore` CSR (`7,5–15×`), relevos `22,5 h` sin pérdida de datos y pila de verificación en 5 capas (diferencial, `Hypothesis`, `30/30` mutación AST, CUDA real y 8 pases Codex Astra). | Verificado |

---

## 2. Encaje académico (`Entrega 2 → Entregable 3`)

- **Institución y titulación:** Universidad Internacional de La Rioja (UNIR), Escuela Superior de Ingeniería y Tecnología — Máster Universitario en Inteligencia Artificial.
- **Título:** *MARS-TITAN: memoria causal adaptativa para predicción bursátil multimodal*.
- **Autor y dirección:** Gonzalo García Lama (Tipo 3: Comparativa de soluciones) · Directora: Almudena Ruiz Iniesta.
- **Continuidad verificable con `Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf` (9 de noviembre de 2026):**
  1. Supera las dos limitaciones de datos señaladas en §4.3 y §5.2 de la Entrega 2 mediante **`dataset_v14_complete`** (`18/18` bloques certificados, sin sesgo de supervivencia ni *phantom-alpha*; fundamentales reales PIT en China al `99–100 %` frente al `0,7 %` previo).
  2. Resuelve de raíz el **diagnóstico de escala (§4.2.4)** separando aprendizaje discriminativo (`PRE`) de calibración conformal causal (`POST`, Pack A `311f66b7`), contrastado frente a optimización directa de cartera (`V12.7` DFL) y elevando la potencia estadística desde `64` activos hasta el **100 % del universo real** (`4.300–9.900` activos/sesión).
  3. Mantiene exactamente el mismo año de desarrollo OOS (**`2023`**) y preserva el periodo **`holdout_2024` estrictamente sellado (`0` accesos)** para la apertura única definitiva en Fase 4.

---

## 3. Invariantes duros de calidad y validez científica

| Invariante | Contrato estricto | Estado verificado |
|---|---|---|
| **Precisión `FP32 IEEE`** | `allow_tf32=False`, `NVIDIA_TF32_OVERRIDE=0`, `MARS_TITAN_ALLOW_TF32=0`, `autocast=False`, `SDPBackend.MATH`, `input_precision="ieee"` *(reducciones críticas en `FP64`, jamás `FP16`/`BF16`/`TF32`)*. | `0` fugas en todo el código activo (`#1399`). |
| **Sello `< 2024-01-01`** | `epoch_day < 19723` verificado fila a fila en `SessionStore`, `SessionSequence`, `receipts`, NPZ (incluido `datetime64`) y evaluador maestro; `holdout_2024` inaccesible. | `max_day = 19720 < 19723` en `US`/`CN`; `0` filas de `2024`. |
| **Aislamiento FM-8** | Mercados `US` (`5 bps`, `252d`), `CN` (`5+10 bps` timbre + `T+1`, `252d`) y filas `is_crypto` (`8 bps`, `365d`, exentas de timbre) estrictamente separados con `gap = 6` (`purge 1 + embargo 5`). | `0,00e+00` divergencia de costes entre los 4 evaluadores. |
| **Integridad `SHA-256`** | `SHA256SUMS.txt` obligatorio por modelo en disco local y en `gdrive2:mars-titan-v14/final_classified_models/`. | **`30/30` modelos `sha256_verified = True`** (`0` discrepancias). |
| **Cero cifras fabricadas** | Toda tabla muestra únicamente valores reales leídos de `INDEX.json`, manifiestos y reportes verificados; lo pendiente se etiqueta explícitamente como `PENDIENTE`. | Verificado en los `8` bloques documentales. |

# Ola 2 — Optimización *Bare-Metal* (`DGX sm_121` + `G4 sm_120`) y Cierre de los `6` P0 Transversales

> **Estado del documento:** **CERRADO Y DESPLEGADO EN PRODUCCIÓN (`2 de diciembre de 2026, 15:50 CET`)** — Commit verificado de Ola 2 **`1221c2de`** (`35` ficheros, `+7.458 / -992` líneas, sobre base Ola 1 `aba58f7b`), acompañado del cierre documental `ca894317`, del vigilante Colab G4 `23,5h` con ventana diaria `00:30–11:00 Europe/Madrid` (`78 passed, 1 skipped`, `ruff` limpio) y del traspaso continuo **`72,0h`** en `DGX GB10`. En cumplimiento estricto de nuestra regla de **cero cifras fabricadas**, todas las mediciones de núcleos `sm_121` (`48/48` formas), pruebas y estados de servicio provienen de salidas reales ejecutadas en el nodo `gx10-f17a`.

---

## 1. Parte A — Hoja de ruta *bare-metal* de rendimiento (Rangos 1–5 prioritarios)

La auditoría forense de rendimiento *bare-metal* realizada por **Codex GPT-6.2 Astra Max** (`/tmp/codex_v14_baremetal_perf_audit.md`, sobre los recibos reales de DGX `sm_121` y Colab `G4 sm_120`, manifiestos de `dataset_v14_complete` y código fuente) identificó diez palancas de aceleración sin sacrificar precisión `FP32 IEEE` ni semántica matemática. Los **Rangos 1 a 5** forman el núcleo de ejecución de la Ola 2 antes del estudio controlado `2020–2023`:

### Tabla de prioridades de Ola 2 (Rangos 1–5 en implementación)

| Rango | Cuello de botella verificado en línea base | Diseño quirúrgico en Ola 2 | Rango estimado de mejora *(planificación, NO medido aún)* | Criterio obligatorio de paridad y aceptación |
|---:|---|---|---|---|
| **1** | **Banco de memoria de activos de `V12.6` en Python/CPU** (`dual_path_orthogonal_symplectic_v12_6.py:67-97`): en `US moderno` (`5.413` sesiones aceptadas), ejecuta **`26,01–26,89 millones` de iteraciones Python por época** y transfiere **`12,60–13,02 GiB`** de tráfico lógico CPU↔GPU por época (explicando `27,7 min/época` en `V12.6 US moderno`). | Sustituir el diccionario Python por una tabla ordenada en GPU **`[U, 3, D]` en `FP32`** + vector de presencia `seen[U]` (**`~5,78 MiB`** para los `15.731` activos de `US moderno`), gestionando tanto IDs únicos como duplicados intra-sesión en orden exacto sin tocar `state_dict()`. | `1,3–2,5×` en época completa en DGX (`1,2–2,0×` en G4) | Paridad bit a bit / `< 1e-6` en `FP32` frente al banco Python de referencia con IDs únicos, duplicados, re-entradas, bajas, `N = 1`, valores no finitos y las 25 sesiones de calentamiento; `0` copias D2H en el rango del banco. |
| **2** | **Matriz de Gram descartada en `HiddenRankFloorRegularizer` y repetición ASAM** (`dl_lifecycle_masterpiece_sota.py:707-712`, `train_and_certify_5families_fp32.py:5086,5416`): cuando solo se consulta `participation_rank` (`w_cov == 0`), se calcula y descarta `h_cov.T @ h_cov` (**`~40.000 millones` de FLOPs desperdiciados por invocación** a `N = 4.803, D = 2.048`); el segundo pase ASAM calcula además 4 acumuladores de métricas que luego descarta. | Vía rápida *solo-rango* compartiendo la normalización y máscara ULP exactas cuando `w_cov == 0` (conservando el regularizador completo cuando entra en la pérdida), más `collect_metrics=False` en la repetición ASAM cuyas métricas no se consumen. | `1,01–1,15×` en DGX (`1,01–1,12×` en G4) en pasos afectados | Igualdad bit a bit de `participation_rank` y `active_rows` en ambas GPUs, decisiones de parada idénticas bajo repetición de trayectorias y una GEMM `D × D` menos por llamada. |
| **3** | **Pico de VRAM en EMA de `MC-JEPA` para `XL_4B` y muestreo inexacto de `N_max`** (`scalable_moe_loop_mcjepa_v12.py:554,593`, `sessions.py:143,177`): `XL_4B` suma **`4.047,753M` parámetros totales** (`15,08 GiB` por copia `FP32`; pesos + gradientes + primeros momentos ocupan `45,24 GiB`), y `update_ema` materializa una lista temporal de todos los tensores filtrados (**`+15,08 GiB`** de pico). Además, el muestreo de 3 puntos (`primero/medio/último`) subestima `N_max` de `US moderno` en **`9.830` frente al máximo real `9.908`**. | Ejecutar `where` + `_foreach_lerp_` sobre **grupos acotados en bytes** liberando cada bloque temporal antes del siguiente (manteniendo manejo por elemento de fuentes no finitas), y exponer conteos exactos indexados de filas en `SessionSequence` para dimensionado `0-OOM` real. | `1,00–1,20×` en fase JEPA; **beneficio principal: eliminación de pico `+15 GiB` y criterio `0-OOM` en `XL_4B`** | Igualdad bit a bit de cada parámetro del maestro tras múltiples actualizaciones (incluyendo fuentes `NaN`/`Inf`), y prueba de capacidad sobre el `N_max` real (`9.908`) sin ningún reintento tras OOM. |
| **4** | **Reconstrucción repetida del *streamer* H2D de `V12.7` cada `12` sesiones** (`run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py:1165`, `session_store_v13.py:724`, `sessions.py:80`): cada ventana crea un nuevo corte `np.arange`, arranca un hilo lector, reserva `stream`, eventos y bloques fijados y los drena al salir, repitiéndose cientos/miles de veces por época. | Dar tiempo de vida de época completa al lector y a los recursos de copia H2D, adjuntando índice y longitud de ventana crudos antes del filtro de invertibilidad, preservando la regla `< 4` de cola, `< 3` aceptadas y terminación segura ante cancelación. | `1,03–1,20×` en época completa de `V12.7` en DGX (`1,02–1,15×` en G4) | Pertenencia exacta de ventanas, arrastres cronológicos, pérdidas y gradientes idénticos; reducción drástica en conteo de hilos, streams y drenajes por época. |
| **5** | **Doble decodificación perezosa en evaluación de familias y transferencias D2H redundantes en `V12.5`/`V12.6`** (`train_and_certify_5families_fp32.py:3168`, `run_v12_5:378,1140`, `run_v12_6:103`): `zip(sessions, iter(sessions))` reconstruye y enriquece cada sesión **dos veces** en almacenes perezosos; `V12.5`/`V12.6` copian `5` tensores por separado y construyen arrays completos de archivo durante validación ordinaria de época. | Lectura única en evaluación de familias (emitiendo metadatos CPU y lote GPU desde la misma lectura) + modo explícito *solo-métricas* en validación de `V12.5`/`V12.6` con transferencia acotada (manteniendo orden `FP64` de CRPS y exportación completa intacta en `cal`/`eval`). | `1,10–1,60×` en fase de validación en DGX (`1,10–1,50×` en G4) | Exactamente `1` lectura de origen por sesión evaluada, igualdad bit a bit de arrays enteros/booleanos e identidad completa de todas las métricas de validación. |

### Nota sobre los Rangos 6–10 de la auditoría de rendimiento (trabajo posterior fuera del camino crítico de Entregable 3)

La auditoría también documentó oportunidades secundarias que se dejan deliberadamente fuera del camino crítico inmediato por su mayor relación riesgo/esfuerzo frente a la fecha de entrega:
- **Rango 6:** fusión de decisiones de finitud por lote y resolución agrupada *ridge* en `V12.7`.
- **Rango 7:** optimización de los 12 rivales neuronales (lectura solo del último paso temporal tras el tronco y ensamblado fusionado de retardos en `rivals_v13`).
- **Rango 8:** presupuestado fino de memoria unificada en DGX frente a cachés de `rivals_v13` y lectura rápida de metadatos en el arranque.
- **Rango 9 (Despacho MoE disperso agrupado sin *host-sync* para `V12.5`):** la auditoría corrigió el conteo de sincronizaciones en `XL_4B` (`8` capas × `3` bucles = `24` lecturas `counts.tolist()` por *forward*, `~48` con *checkpoint replay* y `~72` en `MC-JEPA`, frente a la estimación preliminar `64`), pero concluyó explícitamente que reescribir el *backward* agrupado en Triton conlleva alto riesgo de regresión frente a cuBLAS en formas grandes y **no debe entrar en el camino crítico de la entrega**.
- **Rango 10:** micro-optimizaciones en núcleos `F1`–`F5`, *backward* de `K7` con `gamma` entrenable y tablas de mosaicos del optimizador fusionado.

---

## 2. Parte B — Los `6` fallos P0 transversales reproducidos en vivo (`#1399`) + endurecimientos P1

En paralelo a la auditoría de rendimiento, la inspección exhaustiva de toda la base de código fuera de los 8 campeones principales (`#1399`, ejecutada en modo solo-lectura en CPU bajo `torch.autograd.detect_anomaly(check_nan=True)` con entradas extremas `{0, const, 1e10, 1e20, NaN}` y `N ∈ {1, 2, 4}`) confirmó que los **8 campeones principales pasaron al 100 %**, pero reprodujo en vivo **`6` bugs P0 adicionales** y **`3` endurecimientos P1 clave** incorporados en el alcance de la Ola 2:

### 2.1 Los `6` P0 transversales en corrección

| # | Archivo y líneas (`#1399`) | Testigo reproducido en vivo | Corrección especificada en Ola 2 |
|---:|---|---|---|
| **P0-1** | [`src/mars_titan/evaluation/sota_certification_harness.py:106`](../../../src/mars_titan/evaluation/sota_certification_harness.py), [`pareto_v12_sota.py:1028-1029`](../../../src/mars_titan/models/mmarrs/pareto_v12_sota.py), [`campaign_v13/receipts.py:96-110`](../../../src/mars_titan/training/campaign_v13/receipts.py) | Brecha en el sello `< 2024-01-01`: `validate_seal_and_market(np.array([float("nan")]))` convertía `NaN -> INT64_MIN < 19723` y devolvía **PASS**; `assert_splits_strictly_pre_2024` aceptaba `day_int=True` y `19722,9`. *(Nota: la parte de `receipts.py` ya quedó cerrada en Ola 1; Ola 2 cierra `sota_certification_harness.py` y `pareto_v12_sota.py`.)* | Validación estricta de enteros finitos `< 19723` en todos los elementos (rechazando `bool`, flotantes no enteros, `NaN`/`Inf` y tensores vacíos), equiparando ambos puntos al rigor de `master_38metrics_robustness_audit_v12.py`. |
| **P0-2** | [`src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py:78-94,166`](../../../src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py) | **Fallo `N = 1` + envenenamiento permanente en `V12.6`:** `x_c.std(dim=0)` usaba corrección de Bessel (`unbiased=True`, dividiendo por `N - 1 = 0`), produciendo `sd = NaN`, escribiendo `NaN` de forma irreversible en `mem_bank._state[aid]` y rompiendo `MulBackward0`. | Usar `unbiased=False` con `torch.sqrt(var + 1e-8)` y proteger las escrituras del nuevo banco GPU (Rango 1) con `torch.isfinite(...)` + tope RMS. |
| **P0-3** | [`src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py:395,760-764`](../../../src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py) | **Envenenamiento permanente de buffer en `F4_arsenal32` / `F5_apex_ultimate_sota` a `h ~ 1e20`:** `hc * hc` sin escalar desbordaba a `Inf/NaN` y contaminaba permanentemente `domain_logit_ema_traces`, provocando fallos `PowBackward0 returned nan` en todas las llamadas limpias posteriores. | Factorizar `s_max` antes de `rsqrt((hc * hc).sum())` y condicionar las actualizaciones de `domain_logit_ema_traces` a `torch.isfinite(...)`. |
| **P0-4** | [`src/mars_titan/models/mmarrs/wave6_rl_innovations_sota.py:1199-1225`](../../../src/mars_titan/models/mmarrs/wave6_rl_innovations_sota.py) (y `:843-848`) | **Envenenamiento permanente de `_mu`/`_cov` en `TurbulenceVolDrawdownTool` (`F5 t3_turbulence`) a `1e20`:** `update_causal_history` dejaba `_cov = NaN/Inf` sin tope RMS/PSD, haciendo que toda llamada limpia posterior emitiera `log_turbulence = NaN`. Adicionalmente, `:843` contenía un `part.sqrt()` sin épsilon en `w_safe == _w_prev`. | Tope RMS sobre `rf_pad`, tope de traza PSD sobre `_cov`, escritura condicionada a finitud, y `+ 1e-10` dentro del radical en `:843`. |
| **P0-5** | [`src/mars_titan/models/mmarrs/pareto_v12_sota.py:603-607,667`](../../../src/mars_titan/models/mmarrs/pareto_v12_sota.py) + [`granular_heads.py:344-346`](../../../src/mars_titan/models/mmarrs/granular_heads.py) | **`DivBackward0 NaN` a `1e20` en `student_t_beta_nll` + picos de gradiente `88.765×` / `122.941×` en predicciones constantes:** `(y - mu).square()` desbordaba en `FP32` y las normas con `clamp_min(1e-6)` / `1e-12` amplificaban enormemente el gradiente ante predicciones constantes o nulas. | Formulación a prueba de desbordamiento con `logaddexp` / `log1p` acotado para `student_t_beta_nll`, y suelo aditivo dentro de `sqrt` con escala estable tanto en `soft_and_lambda_rankic_loss` como en `_neutralized_ic_loss`. |
| **P0-6** | [`src/mars_titan/models/mmarrs/extreme_noise_rejection_sota.py:880-898`](../../../src/mars_titan/models/mmarrs/extreme_noise_rejection_sota.py) | **`BinaryCrossEntropyWithLogitsBackward0 NaN` en `CausalSignalNoiseVIB` (`F5_apex_noise_disentangled` / `F5_apex_ultimate_sota`) a `h ~ 1e20`:** incluso con pérdida lineal `.abs().mean()`, la rama de ruido generaba `NaN` en *backward*. | Normalizar por escala `h_safe` antes de calcular `z_sig`/`z_noise`/`noise_tgts` y sanear estrictamente `noise_tgts` en `[0, 1]`. |

### 2.2 Endurecimientos P1 transversales incluidos en Ola 2

1. **Sello `< 2024` y `SHA-256` en caché de `rivals_v13` (`rivals_v13/engine.py:757`):** impedir que una corrida en caché sea reutilizada por mera existencia del archivo `.npz` sin verificar primero su `SHA-256`, fechas `< 19723` e identidad del almacén de datos.
2. **Comprobación completa de `dtype FP32` en `campaign_v13/receipts.py:129-134`:** extender la comprobación de precisión `FP32` más allá de `sessions[0]` y `sessions[-1]` hacia todas las sesiones/fragmentos del split.
3. **Defensa en profundidad de entrada en `V12.5` (`scalable_moe_loop_mcjepa_v12.py:429,662`):** añadir saneamiento `nan_to_num` a nivel de módulo en `encode_trunk` y `MCJEPAPretrainerV12` para equipararlo con `V12.6`.

---

## 2.3 Parte C — Cableado sin duplicación del brazo `v14_window_2020_2023` (`#1459`, `#1461`)

Incorporado en la misma Ola 2 para que **Codex GPT-6.2 Astra Max** audite en un único pase limpio tanto las optimizaciones *bare-metal* como la infraestructura del estudio controlado `2020–2023` (`0 GiB` de disco adicional mediante vistas perezosas `SessionSequence.from_store`, `gap = 6` = `purge 1 + embargo 5`, sello duro `< 19723` y aislamiento total en `<MKT>__window_2020_2023/seed_42/` sin colisionar con los 30 modelos históricos de `moderno`/`continuo`):
1. `src/mars_titan/data/dataset_v13.py`: registro de `v14_window_2020_2023` y corte *zero-copy* en `[18262, 18993, 19174, 19358, 19723]`.
2. `src/mars_titan/training/campaign_v13/jobs.py`: alta de `ARM_WINDOW_2020 = "window_2020_2023"` en `ALL_ARMS` y `DEFAULT_ARM_DATASETS`.
3. `scripts/run_rivals_v13_fp32.py`: alta de `"v14_window_2020_2023"` en `DATASET_ARMS`.
4. `scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py`: pase directo de `"v14_window_2020_2023"` en `_V13_ARM`.
5. `scripts/run_master_38metrics_9robustness_v13_fp32.py`: detección `_ARM_WIN2020_RE` (`window_2020_2023`) y enrutado limpio en el evaluador maestro.

---

## 3. Cierre verificado de Ola 2, núcleos `sm_121` (`48/48`), vigilante Colab `23,5h` y relevo `72,0h` en DGX

### 3.1 Estado de cierre de los ítems de Ola 2 (`1221c2de` + operativo `2026-12-02`)

| Ítem / Métrica de cierre de Ola 2 | Línea base (`aba58f7b`) | Resultado verificado en producción (`1221c2de` + `2026-12-02`) | Estado |
|---|---|---|---|
| Commit verificado de Ola 2 en `mmarrs-titan` | `aba58f7b` | **`1221c2de`** (`35` ficheros, `+7.458 / -992` líneas; desplegado en `worktree_prod` y `repo.tar.gz` Drive `SHA-256 edcb7ac8af8b…`) | **CERRADO** |
| Rango 1 (`V12.6` banco GPU `sm_121` + `CompactAssetSlotMapper`) | Diccionario Python CPU (`26M` iters/época) | Implementado en `dual_path_orthogonal_symplectic_v12_6.py` (`+1.033` líneas) y `run_v12_6_*` (`+307` líneas) con paridad `FP32` verificada en `test_v14_wave2_baremetal_and_p0.py` + `test_v14_wave2_blackwell_cuda.py` | **CERRADO** |
| Rango 2 (`HiddenRankFloorRegularizer` solo-rango + ASAM `collect_metrics=False`) | `~40B FLOPs` descartados (`N=4803, D=2048`) | Implementado en `dl_lifecycle_masterpiece_sota.py` (`+117` líneas) y `train_and_certify_5families_fp32.py` (`+139` líneas) con igualdad bit a bit verificada | **CERRADO** |
| Rango 3 (`XL_4B` EMA acotado en bytes + `N_max=9.908` exacto) | Pico `+15,08 GiB` EMA; `N_max` muestreado `9.830` | Implementado en `scalable_moe_loop_mcjepa_v12.py` (`+148` líneas) y `sessions.py` (`+106` líneas) | **CERRADO** |
| Rango 4 (`V12.7` *streamer* H2D persistente por época) | Reconstrucción cada `12` sesiones | Implementado en `run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py` (`±618` líneas) y `session_store_v13.py` (`+27` líneas) | **CERRADO** |
| Rango 5 (Evaluación de lectura única + modo solo-métricas `V12.5`/`V12.6`) | `2×` lectura perezosa en `zip(sessions, iter(sessions))` | Implementado en `train_and_certify_5families_fp32.py`, `run_v12_5_*` (`+244` líneas) y `run_v12_6_*` | **CERRADO** |
| Cierre de los `6` P0 + `3` P1 de `#1399` + brazo `v14_window_2020_2023` | Reproducidos en vivo (`#1399`) | Cerrados en `1221c2de` (`sota_certification_harness.py`, `pareto_v12_sota.py`, `dual_path_*`, `massive_tool_arsenal_32_sota.py`, `wave6_rl_innovations_sota.py`, `extreme_noise_rejection_sota.py`, `rivals_v13/engine.py`, `receipts.py`, `dataset_v13.py`) + suites dedicadas `test_v14_wave2_baremetal_and_p0.py` (`3.113` líneas) y `test_v14_wave2_blackwell_cuda.py` (`522` líneas) | **CERRADO** |
| Vigilante Colab G4 `23,5h` + ventana diaria `00:30–11:00 Europe/Madrid` | Relevo corto sin ventana ni tope simultáneo | `scripts/colab_g4_relay_watcher_v13.py` (`+77` líneas) + `tests/ops/test_colab_g4_relay_watcher_v13.py` (`+49` líneas): `ruff check` limpio, **`pytest`: `78 passed, 1 skipped`**; servicio `v14-colab-watcher.service` activo (`PID 4052171`, `acquire_window_parked 00:30-11:00`, `max_active=4`, `relay=23,5h`, saldo intacto `2.601,27 CCU`, `0,00 CCU/h`) | **CERRADO Y EN PRODUCCIÓN** |
| Traspaso continuo DGX `3,0h → 72,0h` (`v14-dgx-window2020.service`) | Sesión inicial `3,0h` (`PID 2908605`) | Cierre limpio `exit 0` (`relay_complete`, `elapsed_h=3,176`) a las `15:11:48 CET` → arranque inmediato `72,0h` a las **`15:12:26 CET`** (`PID 959373`, `--relay-hours 72.0 --workers 3 --max-width 256`), verificado en vivo a las `15:21 CET`: **`0` errores, GPU `96 %` (`37,01 W`, `71 °C`)**, `3/3` trabajadores en GPU (`F1 US`, `F3 CN`, `F1 CN`), `73 GiB` libres en `/` | **ACTIVO (`72,0h`)** |

### 3.2 Medición real en vivo de los núcleos Blackwell `sm_121` (`DGX GB10`, `48/48` formas `FP32 IEEE`)

Extraído directamente del registro de producción (`v14-dgx-window2020/dgx/kernels/decision.json`, medido `2026-12-02T09:11:17Z`, `NVIDIA_TF32_OVERRIDE=0`, `MARS_TITAN_ALLOW_TF32=0`) sobre las **`48` formas `N × D`** (`N ∈ {2218, 5170, 5301, 5454, 9709, 9908}` × `D ∈ {256, 384, 512, 640, 768, 1024, 1280, 1536}`):

| Núcleo Blackwell `FP32` | Formas activas | Tolerancia verificada | Aceleración `min / med / max` | Observación |
|---|---:|---:|---:|---|
| `k1_assoc_delta_scan` | `48/48` | `0,00` | `23,78 / 23,78 / 23,78×` | Activo en el 100 % de formas |
| `k2_unitary_rotor` | `48/48` | `0,13` | `16,46 / 31,54 / 39,87×` | Máxima aceleración medida (`39,87×`) |
| `k3_xsec_robust_loss` | `48/48` | `0,06` | `1,74 / 1,80 / 1,93×` | Pérdida robusta cross-sectional |
| `k4_rmsnorm_silu_gate` | `48/48` | `0,30` | `0,76 / 3,01 / 3,44×` | Activo en el 100 % de formas |
| `k5_birkhoff_attnres_mix` | `48/48` | `0,09` | `4,37 / 6,57 / 7,69×` | Mezcla doblemente estocástica |
| `k6_rmsnorm_fp32` | `48/48` | `0,01` | `1,39 / 3,52 / 4,42×` | Normalización RMS estricta `FP32` |
| `k7_residual_add_rmsnorm` | `48/48` | `0,01` | `1,13 / 1,37 / 1,43×` | Suma residual + RMSNorm fusionada |
| `bk_zscore_clip` | `48/48` | `0,03` | `0,96 / 2,02 / 2,38×` | Recorte robusto cross-sectional |
| `bk_soft_moe_combine` | `48/48` | `0,04` | `0,87 / 0,92 / 1,01×` | Combinador MoE suave |
| `bk_pinball_crps` | `48/48` | `0,00` | `1,11 / 1,28 / 1,53×` | Paridad `0,00` en pérdida CRPS/Pinball |
| `bk_neuromod_update` | `48/48` | `0,02` | `1,20 / 1,62 / 4,24×` | Actualización neuromodulada |
| `hw_pt1_huber_update` | `48/48` | `0,02` | `1,29 / 1,72 / 4,79×` | Actualización Huber rápida |
| `k8_cautious_adamw` / `titans_fused_memory_write` | `0/48` *(runtime)* | `—` | `—` | Sin *harness* sintético aislado; vigilados dinámicamente en tiempo de ejecución |

**Resumen `sm_121`:** **`12/12` núcleos con banco independiente activos en `48/48` formas (`576/576` combinaciones `FP32` verificadas sin fallo)**, con aceleraciones medianas hasta **`31,54×`** (`k2_unitary_rotor`, máximo `39,87×`) y **`23,78×`** (`k1_assoc_delta_scan`).

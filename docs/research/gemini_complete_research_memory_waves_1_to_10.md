# Memoria Completa de Investigación Realizada por Gemini (`MARS-TITAN / MMARRS-TITAN`, Olas 0 a 10, `2026-11-23` → `2026-11-27`)

> **Propósito de este documento:** Recoger en un único registro maestro, exhaustivo, autocontenido y cronológico **todo el trabajo realizado por Gemini** a lo largo de toda esta conversación y en todas las carpetas del proyecto (`MARS-TITAN-postentrenamiento-opt` en rama `mmarrs-titan` y su ecosistema de lagos y conjuntos de datos permanentes fuera de Git): **cada avance, cada hipótesis (confirmada o falsificada), cada cuestión estratégica resuelta, cada modificación arquitectónica o de ingeniería, cada fallo real atrapado y corregido, cada prueba de calidad extrema y el inventario completo archivo por archivo (`207` ficheros)**.
>
> **Regla de rigor y trazabilidad:** Cero cifras inventadas. Toda métrica aquí registrada proviene directamente de trazas comprimidas en disco ([`docs/research/traces/`](traces/)), manifiestos criptográficos `SHA-256`, informes técnicos en [`docs/research/`](./) y ejecuciones verificadas por auditoría independiente. Este documento complementa de forma acumulativa la bitácora principal [`docs/research/living-research-log.md`](living-research-log.md) (Capítulos 1–22, `0` líneas borradas) y el libro mayor [`docs/research/mmarrs_experiment_memory.md`](mmarrs_experiment_memory.md).

---

## 1. Mapa de Carpetas, Ramas, Commits y Volumen Global de Evolución

### 1.1 Relación entre Carpetas del Espacio de Trabajo y Almacenamiento de Datos

| Ubicación lógica | Rama / Rol | Qué contiene y cómo se relaciona con el trabajo de Gemini |
| :--- | :--- | :--- |
| `MARS-TITAN-postentrenamiento-opt/` | `mmarrs-titan` *(árbol activo de Gemini)* | Todo el código, modelos, kernels Blackwell, cosechadores PIT, simuladores RL, scripts de entrenamiento/HPO, cuadernos Colab RTX PRO 6000, pruebas de calidad extrema e informes de investigación construidos por Gemini desde `2026-11-23` hasta `2026-11-27` a partir de la base `25387ff0`. |
| `MARS-TITAN/` | `dgx-trainning` *(árbol base principal — intacto)* | Repositorio principal con la bitácora previa de la campaña DGX hasta el `25-11-2026 02:00Z`. **No modificado por Gemini** para mantener aislamiento total de ramas y evitar colisiones con trabajos previos. |
| `MARS-TITAN-campana-*`, `MARS-TITAN-v11`, `MARS-TITAN-v12k`, `MARS-TITAN-herramientas`, `MARS-TITAN-postentrenamiento` | Worktrees históricos congelados (`21–24 nov`) | Copias fijas de campañas anteriores; preservadas sin mutación. |
| `<MARSTITAN_STATE_ROOT>/multiframe_market_lake_v10/` | Lagos reales fuera de Git (`0 %` sintético) | Almacén columnar Parquet/Zstd en disco con las descargas reales de `1m..1a` (`CN` y `US`), histórico del siglo `1926–1999` US / `1990–2005` CN (incl. excluidas de bolsa), noticias financieras (`1,69 GB`, `4,32M+` documentos) y taxonomía jerárquica de `12` sectores + índices de gobierno/bancos centrales. |
| `<MARSTITAN_STATE_ROOT>/dataset_v10_moderno_2000_2023/` | **Dataset 1 permanente (`US/` y `CN/`)** | Conjunto completo moderno (`2000–2023` EE. UU. sobre las `4.213` empresas originales; `2006–2023` China sobre las `810` originales), sellado `< 2024-01-01`, organizado en subcarpetas por modalidad + `datos_extras/` + `matriz_entrenamiento/`. |
| `<MARSTITAN_STATE_ROOT>/dataset_v10_continuo_1926_2023/` | **Dataset 2 permanente (`US/` y `CN/`)** | Conjunto histórico continuo completo **`1926–2023` EE. UU. y `1990–2023` China SIN corte ni reinicio en el año `2000`**, con la misma estructura por mercado y modalidad más la extensión continua `continuous_century_extension_{MKT}.pt` auto-cargada por todos los entrenadores. |

### 1.2 Cronología de Commits Sellados y Bloque Activo en `mmarrs-titan`

| Etapa / Commit | Fecha | Archivos | Líneas (`+ / -`) | Hito Principal Sellado |
| :--- | :---: | :---: | :---: | :--- |
| Base de partida `25387ff0` | `2026-11-23` | — | — | Punto de ramificación desde `postentrenamiento-opt`. |
| **`5ed2c816`** | `2026-11-25 15:37` | `124` | `+160.413 / -9` | Suite PhD 5 Familias (`F1..F5`) + `3MEM_M5/M7/M8`, Olas 1–6 completas, `Wave-6A/6B/6C/6D` (`165/165` negativo-consciente), Holónico + Arsenal-32, kernels Blackwell `FP32`, `637` tests CPU + `56/56` CUDA, pipeline llave en mano Colab RTX PRO 6000. |
| **`99c9e68d`** | `2026-11-25 16:13` | `5` | `+74 / -0` | Capítulo 17, extensión `F5 US_2015` (`18/18`), cola de escalado `CN` (`92` filas) y trazas auditadas `agy2` (`56` F5 + `552` RL + `42` Wave-2). |
| **`9a65d48e`** | `2026-11-26 15:28` | `66` | `+62.165 / -2.312` | Olas 7 y 8 completas: `Master v8` (`80d`, `117` fuentes), rechazo extremo de ruido (`W7A`), `D3+NP16`, `InterLoop` (`W7F`), `Wave-7G v2`, Conciencia Computacional (`W8B`), Geometría Gauge de Riemann (`W8D`), Simulador Institucional (`W8C`), Arena RL `10` paradigmas + `CGWM-CFRL` (`W8F`, `84` corridas), `176` corridas GPU `FP32`, ML4T `DSR/PBO`, `29` modelos unificados en Dual-Colab (`node_a_us` / `node_b_cn`). |
| **`56450fb6`** | `2026-11-27 06:18` | `29` | `+29.741 / -257` | Ola 9 completa: cobertura histórica equitativa `2000–2023` US y `2006–2023` CN, `Master v9` (`215d` US / `224d` CN), laboratorio pareado GPU `v9` vs `v8` (`16` corridas), cura definitiva de la congelación `106 GiB` en memoria unificada GB10 (`Wave-9G`) y presupuesto exacto MPS para RTX PRO 6000 (`96 GB`). |
| **Ola 10 (en curso, sin commit aún)** | `2026-11-27` | `22` mod. + `29` nuevos | En cierre | Limpieza `+551,3 GB`, `Master v9` Cero-Fallos (`CN 99,89 %` fundamentales, `59,72 %` noticias), lagos reales `v10` (noticias `4,32M+`, política/12 sectores, `1m..1a`, siglo `1926–1999`), 2 datasets completos sin corte en `2000`, QA extrema (`44/44` datos + `58/58` en los `29` modelos + `84/113` mutación AST) y campaña GPU `Wave-10` (`36` corridas cerradas + `v10` siguiente). |
| **Total acumulado Gemini** | `5 días` | **`207` ficheros** | **`~285.000+` líneas** | Evolución íntegra auditada con `0` líneas borradas en `living-research-log.md` ni `mmarrs_experiment_memory.md`. |

---

## 2. Invariantes Científicos y de Ingeniería No Negociables

Cada avance desde el día 1 hasta el día 5 obedece ocho leyes duras verificadas por pruebas automáticas *fail-closed*:

1. **Precisión numérica IEEE `FP32` estricta por defecto (`allow_tf32=False`, `autocast=False`):** Medición directa en `NVIDIA GB10` (`N = 5.600`, `5` modalidades, `D = 256, H = 6`): `strict FP32` obtiene error `1,04e-6` (`14,69 ms`), mientras `TF32` degrada `1.741×` (`1,82e-3`) y `BF16` degrada **`16.494×`** (`1,72e-2`), catastrófico para relaciones señal-ruido diarias financieras.
2. **Separación estricta de mercados (`FM-8`):** EE. UU. (`4.213` activos, dólar-neutral, comisiones/spread/Almgren-Chriss) y China (`810` acciones A, solo-largos/restricciones `T+1`, impuesto de timbre `10 bps` en venta, bandas diarias `±10 %/±20 %/±5 %`, factor CSI 300) **jamás se mezclan** en pesos, normalizadores ni calibradores. Confirmado repetidamente por signos empíricos opuestos entre mercados.
3. **Sello temporal duro `< 2024-01-01` (`max_epoch_day < 19723`):** Todo dato de `2024–2026` permanece en cuarentena absoluta fuera de los conjuntos de entrenamiento/evaluación sellados; probado en frontera exacta (`2023-12-31` PASS vs `2024-01-01` FAIL).
4. **Cero datos sintéticos y máscaras de disponibilidad honestas (`zero_synthetic_policy = True`):** Nunca se inventan barras, precios ni balances; cuando una modalidad no existía (p. ej. noticias digitales pre-2000 o ETFs exentos de `10-K`), se preserva `observed_mask = False` explícito en lugar de rellenar con ceros falsos.
5. **Causalidad estricta *Point-in-Time* (`0,00e+00` de fuga futura):** Presentaciones contables en `filing_date + 1` día hábil, índices mensuales EPU/EMV/Shiller en `mes + 1` (`available_from_date`), noticias fuera de horario (`>= 16:00 America/New_York` / `>= 15:00 Asia/Shanghai` o fin de semana) desplazadas al siguiente día hábil, y mutar cualquier dato `t' > t` altera exactamente `0` bits en `<= t` (`online == batch` con diferencia `0,0`).
6. **Universo `100 %` completo sin sesgo de supervivencia (`max_assets = 0`, escalado `O(N)`):** Ningún truncamiento por capitalización ni liquidez ex-post; además, el Dataset 2 incorpora empresas excluidas de bolsa (*delisted*) desde `1926`/`1992`.
7. **Prohibición de *cash-hiding* (`gross_floor >= 0,65`):** Todo modelo supervisado, puerta de rechazo o agente RL debe mantener exposición bruta real `>= 65 %` (imposible inflar Sharpe o recortar caída quedándose en liquidez).
8. **Rendimiento extremo Blackwell sin pérdida (`0` sincronizaciones host y `0` syncs `cuSOLVER`):** Certificado en `N = 6.000` bajo `TorchDispatchMode`, con `ZeroCopySessionStore` (reduciendo RAM *host* un `-99,95 %`), CUDA VMM (`expandable_segments:True,garbage_collection_threshold:0.6`) y `W = 1` seguro en memoria unificada GB10 (`MemAvailable >= 35–67 GiB`).

---

## 3. Catálogo Oficial Consolidado: `5` Familias + Línea `3MEM` = `29` Modelos y Variantes

Todas las variantes viven en `EXTENDED_CHAMPION_ORDER`, comparten contrato CLI y manifiesto, y **las variantes especializadas nunca alteran los pesos ni el comportamiento por defecto de los campeones base (`F1..F5_super_champ`)**:

| Familia / Línea | Concepto Arquitectónico Base | Variantes Oficiales (`29` en total) |
| :--- | :--- | :--- |
| **Familia 1 (`titans_original`)** | Memoria neural en tiempo de prueba **Titans-MAC** con rangos gaussianos por sesión, rama `TechnicalDense`/`TabM` y blanqueado ortogonal (`4` modelos). | `F1_super_champ`, `F1_interloop`, `F1_conscious`, `F1_gauge` |
| **Familia 2 (`holographic_brain`)** | **Cerebro Holográfico 3L** con enlaces de fase unitarios `FHRR/GHRR`, proyección algebraica y memoria episódica de sesiones completas (`5` modelos). | `F2_super_champ`, `F2_holonic_multiscale` *(4 escalas Kadanoff `0 %` neuro extra)*, `F2_interloop`, `F2_conscious`, `F2_gauge` |
| **Familia 3 (`mmarrs_titan`)** | **Mezcla de Expertos `High-SNR MoE`** libre de pérdida auxiliar + bucles recurrentes **`PC-TRM`** con `DCA + mHC` (Birkhoff) + hipergrafo de contagio RMT (`4` modelos). | `F3_super_champ`, `F3_interloop`, `F3_conscious`, `F3_gauge` |
| **Familia 4 (`titans_cognitive_core`)** | **Núcleo Cognitivo con Pesos Compartidos (`weight-tied`)** que delega cálculo cuantitativo exacto en herramientas diferenciables GPU con enrutador contrafactual `GRPO-LOTO` (`5` modelos). | `F4_super_champ`, `F4_arsenal32` *(32 herramientas `8×4` vectorizadas `0` bucles)*, `F4_interloop`, `F4_conscious`, `F4_gauge` |
| **Familia 5 (`apex_agentic`)** | **5.ª Familia Oficial original del proyecto:** síntesis agéntica que combina 3 memorias causales ortogonales + proyección holográfica `GHRR/Clifford` + `SigmoidLossFreeFactorMoE` + bucles `DCA+mHC` + consenso bayesiano de herramientas `GRPO-LOTO` + cómputo en tiempo de prueba (`TTC`) con compuerta de régimen (`8` modelos). | `F5_super_champ`, `F5_apex_holonic`, `F5_apex_arsenal32`, `F5_apex_noise_disentangled` *(Wave-7A)*, `F5_apex_ultimate_sota`, `F5_apex_interloop`, `F5_apex_conscious`, `F5_apex_gauge` |
| **Línea `3MEM`** | Tronco unificado de **3 Memorias Causales** (rápida de corto plazo, episódica de sesiones y semántica de largo plazo) con desacoplamiento ortogonal (`3` modelos). | `3MEM_M5_baseline`, `3MEM_M7_crown`, `3MEM_M8_super_crown` |

---

## 4. Evolución Cronológica Completa: Olas 0 a 10 (`2026-11-23` → `2026-11-27`)

### 4.1 Ola 0 — Plano Maestro de Frontera (`2026-11-23`)
- **Diagnóstico de partida:** El sistema inicial ya superaba a LightGBM en `US 2013` tabular (`IC +0,1163`), pero sufría 4 cuellos estructurales: modalidades auxiliares con `63 %–99 %` de huecos sin modelado de ausencia, estancamiento de lectores episódicos, acoplamiento de orden y escala (`FM-7`), y ausencia de una arquitectura verdaderamente multimodal, multi-familia y lista para escalar en Blackwell (`sm_120`/`sm_121`).
- **Diseño de los 6 Pilares (`MMARRS-TITAN`):** (1) Física de mercado y enriquecimiento multimodal `v4/D1..D3`; (2) `4` (luego `5`) familias estrictamente independientes sin *soup-blending*; (3) auto-corrección entre capas con doble bucle verificado (`PC-TRM`); (4) entrenamiento multi-tarea granular consciente de costes; (5) núcleo agéntico metacognitivo; y (6) evaluación institucional en `6` dimensiones y `32` métricas.

### 4.2 Olas 1 y 2 — Higiene Forense, Enriquecimiento `D0 → D1 → D2` e Inmunidad a Faltantes (`2026-11-23/24`)
- **Confundidores críticos cazados antes de validar ganancias:**
  1. *EMA sin corrección de sesgo* (`22,2 %` de pesos iniciales aleatorios tras `300` pasos): corregirlo elevó `v00_dense` en `+0,0104` IC (`+0,0554 -> +0,0658`) y estableció `ScheduleFreeAdamW (eval=x_t, wu=5 %)` (`+0,0684, t_NW = +13,63`).
  2. *Saturación de fundamentales en `log(USD/CNY) ∈ [20,9; 29,3]`* bajo `clamp(-8, 8)`: resuelto con estandarización robusta previa por sesión (`level_mode="robust_cs_z"`).
  3. *Permutación silenciosa de modalidades* entre disco y modelo: bloqueada mediante `ENCODED_TO_MODEL_MODALITY_INDEX = (0, 3, 4, 1, 2)`.
  4. *`PolarAlphaHead` sumando `factor_return` sin gradiente* (`-59,2 %` IC): fijado `pred_return = alpha_cal` con media cero exacta (`<= 2,91e-11`).
  5. *`Cautious WD` anulado en `ScheduleFree`* y *ruido corrompiendo `obs_flag`/`log_age`*: corregido sobre `state["z"]` y restringiendo ruido exclusivamente a `obs > 0,5`.
  6. *Paridad de pasos `bptt=1` vs `bptt=4`*: al igualar presupuesto de pasos, `4/4` familias con estado batieron a la base densa (`F2 +0,0697 / SR1x +12,44`, `F4 +0,0684`, `F1 +0,0621`, `F3 +0,0639`).
- **Auditoría real de datos pre-2024 y escalera `D0 → D1 → D2 → D2+Resiliente` (`44/44` corridas):**
  - En `US` (`2000–2023`), `63,33 %` de fundamentales y `82,28 %` de noticias faltaban (curtosis `175,3`); en `CN` (`2006–2023`), `99,22 %` de fundamentales y `88,16 %` de noticias faltaban (límites `±10 %` en `1,96 %` de filas).
  - Construidos `31` rasgos causales por activo (`24` física/microestructura + `7` exposiciones a índices/macro tras podar redundantes `|r| = 0,976–0,997`) + `18` índices de régimen macro/mercado para condicionamiento FiLM.
  - **Resultado medido:** `F1` duplicó su precisión en `US_2013` (`+0,0277 -> +0,0478 -> +0,0558 -> +0,0657` con `SetFusion+ModDrop`), `4/4` familias mejoraron en `CN_2013` (`F2 +0,0249 -> +0,0470`), y se certificaron **`0` NaN en `72/72` pruebas de apagón `50 % / 90 % / 100 %`** (`92,5 %–115 %` de retención).
- **Kernels iniciales:** Triton FISTA aceleró **`34,5×`** (`69,58 ms -> 2,018 ms`), y `torch.compile(dynamic=True)` aceleró **`5,07×–5,43×`** en `F3`/`F4` con `0` sincronizaciones host.

### 4.3 Ola 3 — Taxonomía Deep Learning OFAT (`159` Ensayos), ANOVA `2^3`, `muP` y Post-Entrenamiento Fase 2 (`2026-11-24`)
- **Cribado OFAT + ANOVA `2^3` (`A=w_crps=2, B=RMSNorm, C=AGC`):**
  - Ganadores replicados `6/6` en semillas `42/43`: **`w_crps = 2,0`** (`+123 bps` IC, `SR1x +3,00 -> +8,27`), **`RMSNorm`** (`+79 bps`), **`Cautious WD`** (`+71 bps`), **`SupCon`** (`+69 bps`), **`CausalCurriculum`** (`+63 bps`), **`Tail-ListNet`** (`SR1x +8,46, DD 0,64 %`) y **`AGC`** (`+41 bps`, `SR1x +5,92` — **pero falsificado en `ToolRouter` de F4 con `syn_ABC = -0,0304` -> `agc_mode="exclude_f4"`**).
  - **Falsificación notable:** `DynamicTanh (DyT)` (CVPR 2025) cayó **`-121 bps`** en `F1` y `-32 bps` en `F3` al aplastar colas financieras `> 5σ`.
  - **Atención Diferencial y Bucles:** `DiffInducedFactorCrossAttention` ganó **`3/3` regímenes** frente a softmax y control `λ=0`; la profundidad de bucles mostró una **ley en U invertida** con óptimo en `K = 2..3` (`+0,0639`) y caída sistemática en `K = 4` (`+0,0456`).
  - **Escalado `muP` probado en GPU real (`D = 128 -> 256`):** bajo parametrización estándar (`SP`), `F3` colapsó (`+0,0433 -> +0,0125`), mientras **`muP` escaló en positivo al mismo `base_lr = 1e-3` (`+0,0595`, `SR1x +6,38/+7,37`)**.
  - **Sensibilidad `±15 %` y Bailey–López de Prado (`n = 159`):** `is_cliff = False` (`6/6`), `haircut_net_sr_1x = +3,277 > 0`.
- **Fase 2 (`F7-b` + Mondrian PID + Venn-Abers + `P+` + Desacuerdo Epistémico `κ`, `52/52` corridas):**
  - Curó `FM-7` con `ΔRankIC = 0,00000` (`mz_slope -> 1,00..1,09`, `cov80 = 0,800–0,806`, `Venn-Abers ECE = 0,0201`).
  - Penalizar el desacuerdo inter-familiar (`κ = 2,0`) elevó el apilamiento `4-Fam US` de `SR1x +5,35` a **`+9,35`**, recortó la caída máxima **`-73 %`** (`4,51 % -> 1,20 %`), multiplicó el Calmar **`4,26×`** (`47,61`) y aprobó el `DSR` empírico (`0,964`).

### 4.4 Ola 4 — Geometría del Paisaje de Pérdida, `DeepCrossAttention` y Corona `3MEM` `v3/v4` (`2026-11-24`)
- **Diagnóstico geométrico (`101/101` registros):** Ortogonalidad `CKA 4×4 < 0,80` aprobada en US (`0,7965`) y CN (`0,7506`), destapando 3 cuellos: `lCKA = 0,999`, curvatura `λ1 = 8k–48k` con `grad_norm = 2,0` saturado, y brecha no lineal en `F2`.
- **Innovaciones geométricas (`56/56` corridas):**
  - `PeriodicASAM (ρ=0,05, k=4)`: **`8/9` victorias OOS IC**, recortando el número de condición hasta `-74 %`.
  - `ManifoldHyperConnectionLoop (mHC Birkhoff)`: rompe `lCKA` `4/4` (`row_err = 2,38e-7`) y evita una explosión del Hessiano de `9×`.
  - `ScheduleFreeMuonOptimizer` por defecto: **falsificado `6/6`** (`-42` a `-320 bps`) por sub-escalado RMS `0,2×` en horizontes cortos.
- **`DeepCrossAttention` (ICML 2025, `49/49` corridas + kernel Triton `5,79×`):**
  - `F3 D3_dca_plus_mhc`: **victoria unánime `5/5` (`3/3` regímenes)**, recortando `λ1 -40 %` a `-79 %`.
  - `F2 D2_dca_dynamic`: salto masivo en `CN_2013` (`+181 bps` IC, `SR1x -0,93 -> +2,33`, `TO -23 %`).
  - `F4 D2_dca_dynamic`: **falsificado `3/3`** (`NC3 -> 0,05–0,09` por choque de doble enrutamiento dinámico).
- **Hito Corona `3MEM` (`MARS-TITAN v3/v4`, `45/45` corridas):**
  - En `US_2013` (`3` semillas `42/43/44`), **`M7_crown`** logra una sinergia superaditiva **`9×`** sobre la suma de sus piezas: `OOS IC +0,0561 -> +0,0724`, **`SR1x +7,38 -> +12,35`, `SR2x +5,62 -> +10,36`, `MaxDD -69 % (0,49 %)`, `Calmar 87,3 (3,88×)`**, `cond = 1,3–1,6` y descorrelación real entre memoria rápida y lenta (`cos_fs 0,95 -> 0,61`). En `CN_2013`, **`M5_unified`** vence `2/2` (`SR2x 1,87×`). En `US_2015`, `8/8` brazos baten a `M0` (`+26 %..+31 %`).

### 4.5 Ola 5 — Multimodalidad `144/144`, Certificación `N = 644`, RL Seguro `82/82`, Auditoría de 18+30 Skills y Absorción `agy2` (`2026-11-24/25`)
- **Matriz Multimodal completa (`144/144` corridas en `US_2013`, `CN_2013`, `US_2015`):**
  - En **`CN_2013`** (`99 %` faltantes): **`MM3`** domina `6/6` arquitecturas (`+886 bps` IC medio, `SR2x -0,859 -> +0,754`, rescatando `F4 +228 bps` y `F2 +155 bps`).
  - En **`US_2013`**: **`MM2`** domina `3MEM/F3`, **`MM1`** vence en `F1/F4`, y **`F2` falsifica honestamente `MM1..3`** (`MM0 +0,0741`).
  - En **`US_2015`**: **`MM1`** lidera `SR2x (+0,448)` y `3MEM_M7 MM1` logra `+1,818`. `0` NaN en `384/384` pruebas limpias + estrés.
- **Certificación Institucional (`N_global = 644`):** `US_2013` alcanza **`CSCV-PBO = 0,0000`** y **Hansen SPA `p = 0,0005`**; destapó que la abstención epistémica selectiva eleva `+102..+118 bps` IC solo cuando la incertidumbre está calibrada.
- **RL Seguro en Universos Completos (`82/82` corridas, `0,0000` violaciones):** **`IQL`** vence `3/3` en `US_2013` (`SR1x +10,28`, `Calmar 52,7`) y **`GRPO`** lidera costes en `CN_2013` (`SR2x +8,09`, `TO -81 %`, `MaxDD -62 %`), pero el auditor detectó *cash-gaming* cuando no existe suelo de exposición -> **origen de la regla permanente `gross_floor >= 0,65`**.
- **Auditoría de 18+30 Skills, Absorción `agy2` y Kernels Blackwell `FP32`:**
  - Detectados y cerrados `P0-1` (`CautiousOrthoGrad` proyectando `20/40` parámetros inelegibles), `P0-2` (`81 -> 0` sincronizaciones eval en `F3`), denominador de Sortino, `cal_split` estricto y `Patch Batch 1 & 2 (H-01..H-18)`.
  - Consolidación crítica de `agy2` en [`docs/research/agy2_research_memory.md`](agy2_research_memory.md): absorbidos únicamente los ganadores auditados (`carbon_verified_winners.py`, `blackwell_fp32_kernels_v2.py` con `k1..k4`: `k1 29–34×`, `k2` backward `FP64`, `k3` Split-N `192` CTAs `0` spills `0` atomics, `k4` paridad `0,00e+00`) y cuarentenados todos los módulos fallidos (`CUDAGraphStaticStepRunner`, `k2` plano, `HierOptions`, `AdvMaximin`, `MetaRL` base, `cash-hiding`).
  - **Ley de Escalado Diferenciado por Familia (`92` corridas `CN` + `58` `agy2`):** `F1` escala a ancho grande (`D = 512–640`), mientras `F2` alcanza su pico compacto en `D = 256, L = 2` (`+0,06712`) y pierde `-21 %..-27 %` si se ensancha sin control -> motivación directa del auto-dimensionado `muP` diferenciado por familia.

### 4.6 Ola 6 — 5.ª Familia Oficial `F5`, Paradigma Negativo-Consciente (`165/165`), Holónico, Arsenal-32 y Despliegue RTX PRO 6000 (`2026-11-25`)
- **5.ª Familia `F5_apex_agentic` (`18/18` GPU `FP32` + `56` corridas `agy2`):**
  - `US_2013` media `IC +0,07231, SR1x +12,021, SR2x +9,003` (pico `+0,08319 / SR2x +14,711`); `CN_2013` media `IC +0,06997, SR1x +4,317` (pico `+0,07824 / SR2x +1,824`); `US_2015` `SR2x +1,019` (`+127 %..+525 %` sobre familias previas). **Ablación causal clave:** quitar las herramientas (`F5_apex_no_tools`) colapsa `SR2x` a `+0,433` (US) y `-5,254` (CN). Además, la falsación de TTC agresivo en `US_2013` calmado fijó la regla de **TTC estrictamente condicionado por régimen/incertidumbre**.
- **Ciclo de Vida `Wave-6C` (`28/28` post-entrenamiento `cal`-only + `10/10` GPU):**
  - Post-calibración eleva `SR2x` `+9,121 -> +11,323` (US) y **`+0,615 -> +4,818` (CN)** con `ΔRankIC = 0,0000`.
  - `WSD+EMA` salta `US SR2x -1,082 -> +12,526`; `JEPA` duplica `CN SR1x (+3,123 -> +6,127)` pero degrada US en `tr=80` -> regla permanente `JEPA` solo si `N_train >= 750`.
  - Parada adaptativa `--stop-mode adaptive_learning` (sin épocas fijas ciegas).
- **Paradigma Negativo-Consciente y Anti-Alucinación (`Wave-6D`, `165/165` archivos reales, `0,0` fuga):**
  - Global `165/165`: **`SR2x +3,687 -> +5,962 (+61,7 %)`, `MaxDD_2x 4,806 % -> 2,183 % (-54,6 %)`, `Acc +0,374 %`**; **`100,0 %` victorias en `CN_2013` (`+3,378` SR2x)** y **`100,0 %` victorias en `US_2015` (`+2,416` SR2x)**.
- **Nuevas Variaciones Frontera (`Holonic` + `Arsenal-32`) y Pipeline Llave en Mano Colab RTX PRO 6000:**
  - `MultiScaleHolonicPhaseTower` (renormalización compleja Kadanoff `C = R·Ψ`, freno de pánico `0,894 -> 0,261`) -> `F2_holonic_multiscale`, `F5_apex_holonic`.
  - `MASSIVE_TOOL_CATALOG_32` (`8×4 = 32` herramientas vectorizadas sin bucles Python, `top_k=8` + sesgo DeepSeek-V3 + `GRPO-LOTO`) -> `F4_arsenal32`, `F5_apex_arsenal32`.
  - Auto-dimensionado `muP` sin techo (`D = 256..2048+`), lanzador MPS Dual-Blackwell, orquestador de relevo `22,5 h` y cuaderno Colab -> **sello `5ed2c816` (`637` tests CPU + `56/56` CUDA)**.

### 4.7 Ola 7 — Campaña Masiva `148` Corridas GPU `FP32`, Rechazo Extremo de Ruido, `InterLoop`, `Wave-7G v2`, ML4T `DSR/PBO` y Datos Externos PIT (`2026-11-26`)
- **Certificación `N = 6.000` (`Wave-7I`, `8/8` GPU `FP32`):** `204–427 ms/paso`, `2,14–3,66 GB VRAM`, **`0` host syncs, `0` cuSOLVER syncs, `0` NaN** + nuevo kernel **`k5_fused_birkhoff_attnres_mix`** (`3,66×–3,85×`, `-209..-350 MB` VRAM) + *SelectiveCkpt* `-45,3 %` activaciones.
- **Calibración `Wave-7G v2` (`66` corridas GPU):** resolvió el parpadeo sin estado de v1 mediante histéresis/EMA: **`F4_arsenal32 v2`** se consagra ganador universal (`CN IC +16,3 %, SR1x +34,9 %, DD2x -32,6 %`; `US SR1x +13,74, CRPS -29 %`); **`F5_apex_arsenal32 v2`** rescata `US_2015` (`SR1x +65,1 %, SR2x +3,11, DD2x -72,9 %`) y logra `2/2` semillas positivas `SR2x` en CN; **`F5_apex_holonic v2`** barre US (`+284 %` SR2x en `US_2015`) y gira CN a positivo (`SR2x -1,24 -> +0,52`); `F2_holonic_multiscale` queda honestamente `opt-in` por regresión en `US_2015`.
- **Rechazo Extremo de Ruido (`Wave-7A`, `24/24`) y Multidécada `2023` (`Wave-7B`, `10/10`):** **`6/6` (`100 %`) victorias de OOS IC** (`F4 +20,3 %` US13 / `+12,6 %` CN13, `F5 +133,3 %` US13 / `+18,8 %` US15); en `US 2023`, `D3_NP16_W7A_F4` rescata a `F4` un **`+339,5 %`** en IC (`+9,52` SR1x, `-56,5 %` shDD2x). En `CN 2023`, `D3_NP16_W7A_F5` marca el techo IC (`+0,04897`), evidenciando que las capas ricas en CN necesitan `w_churn` + `autosize`.
- **Cómputo en Profundidad Intermedia (`Wave-7F`, `40/40`):** `F4_interloop` gana en ambos continentes (`US SR2x +17,8 %`, `CN IC +11,9 %`); **`F5_apex_interloop` marca el récord individual `US_2013` de `IC = +0,08572` (`+174,7 %`, `SR2x +69,7 %`, `DD2x -46,4 %`)**; `F2/F3_interloop` v1 se falsifican y disparan la corrección `v2` de Ola 8.
- **Auditoría Estadística ML4T (`124` ensayos):** paridad máquina `1,78e-15`, **`CSCV PBO 1× = 0,000–0,029`**, y los líderes conservan **`DSR 1× = 0,930–1,000`** incluso tras penalizar por los `124` ensayos globales con márgenes de coste `2,0×–10,5×`.
- **Datos Externos PIT (`Wave-7J`, `85/85` fuentes, `40` canales `FP32`):** doble sello verde tras corregir `CN_MAINLAND` vs `ASIA_LATE +1d` y `ZoneInfo` BST en `CNY=X` (`3.455` desplazamientos corregidos); `causal = 0,0`, `online = 0,0`.
- **Dual-Colab (`node_a_us`, `node_b_cn`) + `20` puertas anti-trampas (`rtx_pro_6000_brutal_benchmark.py`).**

### 4.8 Ola 8 — `Master v8`, Conciencia Computacional, Geometría Gauge de Riemann, Simulador Institucional y Arena RL `CGWM-CFRL` (`2026-11-26`)
- **Cierre Red-Team `#693` (P0-1, P0-2, P1-3):** `stop_mps_if_running` post-`autosize`, `_enable_selective_submodule_checkpointing` con lista blanca pura (`10/10` arquitecturas, `11–26` bloques envueltos, **paridad bit-exacta `0,00e+00`**), y fallo cerrado en `--d3-manifest`.
- **Conciencia Computacional (`Wave-8B`, GWT + Friston PC + Phi-ID + TRN + Veto Metacognitivo):** **`F5_apex_conscious` marca el mayor salto de ejecución de toda la campaña en `US_2013`**: **`IC +0,08470 (+91,4 %)`, `SR0/1/2/3 = +15,21 / +13,87 / +12,53 / +11,17`, Margen `11,39×`, AUM `$17,8M (+197 %)`, `DD2x -38,7 %`**. Honestamente falsificado en `CN_2013` y `US_2015` -> aislado estrictamente a `*_conscious`.
- **Geometría Gauge de Riemann (`Wave-8D`, manuscrito PhD `riemannian_gauge_alpha_phd_paper_draft.md`):** Teorema 1 Woodbury exacto (`4,15e-14` FP64) y Teorema 2 invarianza a rotación `90°` (`3×` frente a euclídeo). **`F4_gauge`** vence en ambos regímenes US (`US_2013 SR1x/2x +27,9 %/+30,3 %` con `+2,2 %` latencia; `US_2015 SR1x +45,9 %, DD2x -44,6 %, TO -14,9 %`); **`F5_apex_gauge`** vence en `CN_2013` (`SR1x +8,1 %, DD2x -26,5 %, AUM $50,0M [+49,7 %]`) y `US_2015` (`IC +11,8 %, CRPS -14,4 %`).
- **Dataset Maestro Multimodal `v8.0` (`Wave-8A`, `80` dims `FP32`, `117/117` fuentes, doble sello verde):** en **`CN 2023` logra victoria total `3/3`** (`MV8_F5` salta de `SR1x/2x +0,27/-2,00` a **`+4,02/+1,80`**, `AUM $174,3M`; `MV8_W7A_F5` marca `IC +0,05692 [+25,0 %]`, `TO -48,8 %`, **`AUM $817,7M`**); en `US 2023` dispara `IC` (`F4 +51,8 %`, `F5 +29,7 %`) pero expone el cuello `D=128, 3ep` en rotación.
- **Arena Multi-Paradigma RL (`Wave-8F`, `10` paradigmas + `4` ablaciones = `84` corridas GPU `FP32`) e Innovación PhD Original `CGWM-CFRL`:**
  - Cuatro operadores acoplados (`CCCA` asignación contrafactual + `AFG-WM` modelo del mundo geodésico de Fisher adversario + `DFPMD` proyección diferenciable exacta en politopo institucional + `OGP-TrustRegion`) -> **`0,00 %` violaciones por construcción** y **`9/9 PASS` en el auditor anti-trampas**.
  - **China (`726d` OOS `2021–2023`, `T+1` + `10 bps`):** **`#1/10`** en retorno, Sharpe `1×`, Sortino, Calmar, MaxDD (`-4,5 %` vs mejor rival), CVaR-95, rotación (`6,67 %/d`), coste (`1,36 bps`), *regret* y supervivencia en `10` crisis OOD (**`85,81 %`**, `#1` en `7/10` crisis; *bootstrap* vs `w/o DFPMD` `p = 0,0000`).
  - **EE. UU. (`752d` OOS `2021–2023`):** vence a **`8/9`** rivales SOTA y lidera **`#1/10`** en menor rotación, menor coste, `CVaR-95`, `AUC` y estrés `3×` (`97,13 %` supervivencia en `10` crisis; *bootstrap* vs `w/o AFG-WM` `p = 0,0280`, `MaxDD -21,7 %`).

### 4.9 Ola 9 — Cobertura Equitativa `2000–2023`, `Master v9` (`215d/224d`), Laboratorio GPU Pareado y Cura de Memoria GB10 + MPS RTX PRO 6000 (`2026-11-26/27`)
- **Cierre de desiertos históricos con fuentes públicas PIT reales (`75/75` ataques adversariales cerrados, doble sello verde `#750/#751`):**
  - **EE. UU. (`Wave-9A` + `9A-Early`):** SEC XBRL (`2.765` emisores, `104.485` balances, `3,87M` hechos), `96/96` `master.idx` (`4,15M` eventos `2000–2023`), balances `10-K` pre-XBRL `2000–2009` validados por identidad contable `|A-(L+E)|/A <= 0,12` (`15.291` presentaciones, error medio `0,198 %`, disparando `OpFund 2000–2009` de **`0,65 % -> 70,94 %`** y global `58,0 % -> 85,83 %`), `12.990` MD&A, `3,69M` FNSPID+Reuters, Bloomberg `2006–2013`, `22.276` *earnings calls*, `137.072` `8-K` Item 2.02 y macro `2000` al **`100,0 %`**.
  - **China (`Wave-9B`):** Eastmoney PIT (`810/810` acciones A, `114.615` balances en `NOTICE_DATE+1d`, `0` sin fecha) -> fundamentales reales saltan de **`0,71 % -> 98,86 %`** (`139×`, `>= 98,05 %` en cada año `2006–2023`), `805.961` anuncios CSRC/CNINFO, `21.362` previsiones, `54.344` recuentos de accionistas y macro `2006` al **`100,0 %`**.
  - **Señales diarias todos los años (`Wave-9C-Daily`) + Valuación PIT invariante a *splits* (`Wave-9D`, `<= 2,5e-16`):** FINRA RegSHO (`3.628/3.628` días), curvas del Tesoro/CGB/SHIBOR, Northbound, BlockTrade, DragonTiger y `1,53M` filas de margen `RZRQ`. Resultado: `215` canales US (`max|r| = 0,8320`) y `224` canales CN (`max|r| = 0,8489`), `0` duplicados, `100 %` ADF, `0,0` causalidad.
- **Laboratorio GPU Pareado `Wave-9E` (`16` corridas = `8` pares exactos `v9` vs `v8.0` congelado, doble sello verde `#759/#760`):**
  - **`US 2023` — Barrido aplastante `3/3`:** los `3/3` giran de `SR1x` negativo en `v8` (`-0,18/-0,08/-0,06`) a fuertemente positivo (**`+5,18 / +2,77 / +0,83`**), `MaxDD2x` cae **`-29,9 %` a `-90,6 %`**, `F5` salta **`+174,1 %` en IC** (`CRPS -55,1 %`, `AUM +121 %`) y `F5+W7A` fija récord US `2023` (**`IC +0,04581`**).
  - **`CN 2023`:** **`F5_apex_ultimate_sota` (`D=256, K=16, s42`) rompe el techo `+0,060`** (**`IC +0,06048 [+5,0 %]`, `SR1/2/3 = +3,98 / +2,70 / +1,42`, `ECE -27,4 %`, `AUM $402,65M`**); `F4+W7A` barre (`SR1x +92,2 %`, `CRPS -43,9 %`).
- **Diagnóstico forense de memoria unificada GB10 (`Wave-9G`, doble sello verde `#762/#763`):**
  - Aisló la causa exacta de los picos de `106 GiB` (fragmentación del asignador CUDA sin VMM ante anchura transversal variable `N_t = 3.665..4.193`, falta de `set_per_process_memory_fraction`, activaciones `US D=256` y `_iter_dev_sessions` llamando a `list(sessions)` = `19,5 GB/worker`).
  - Aplicó la solución en 4 capas (CUDA VMM `expandable_segments:True,garbage_collection_threshold:0.6`, límite automático `0,45/0,55` en `sm_121`, SelCkpt bit-exacto `0,00e+00`, liberación por *split* y transmisión perezosa `ZeroCopy` `19,5 GB -> 8,33 MiB [-99,95 %]`), generando el mapa exacto de `32` filas de empaquetado MPS para G4 RTX PRO 6000 (`96 GB`, `W = 5..8` hasta `D=512` US / `D=1024` CN, `W = 2..3` en `D=2048`).

### 4.10 Ola 10 — Reconstrucción Cero-Fallos `v9`, Dual-Era `Master v10` (`2000–2023` + Continuo `1926–2023` Sin Corte en 2000), Noticias 3 Niveles, Lagos `1m..1a`/Siglo y Batería QA Extrema (`2026-11-27`)
- **Limpieza segura de disco (`+551,3 GB` -> `607+ GB` libres)** + cierre de `blackwell_fp32_profile.py` (`sm_121` CUDA VMM).
- **`Master v9` Cero-Fallos reconstruido (`0` NaN, `0` saturaciones):** China sube a **`99,89 %` fundamentales reales PIT en `810/810` empresas**, **`100,0 %`** macro y **`59,72 %`** noticias ventana `5d` (`SHA 94d4ad82...`); EE. UU. consolida **`85,83 %`** fundamentales operativos, **`100 %`** velas/prima VIX-VXO y **`99,99 %`** macro diario (`SHA 5d19bc92...`).
- **Lago de Noticias Financieras Reales (`1,692 GB` Zstd, `SHA 2146b349...`):** `15,22M` registros procesados en *streaming* -> **`3.366.818`** FNSPID deduplicados (`2009–2023`), **`446.762`** Bloomberg, **`105.359`** Reuters, **`33.362`** transcripciones S&P 500 (`685` empresas), **`2.480`** FOMC, **`282.774`** CLS/Jinshi CN, **`6.825`** FinRpt CN y **`62.957`** informes de analistas Eastmoney sobre **`751/810` acciones chinas**; desplazamiento causal estricto fuera de horario (`>= 16:00 ET / 15:00 CST` y fin de semana -> siguiente día hábil).
- **Motor Jerárquico de Política Gubernamental y Taxonomía de 12 Sectores (`SHA 9ae77381...`):** clasificación oficial del `100 %` de las `5.023` empresas (`4.213` US + `810` CN, `789/810` EM2016), índices reales mensuales con rezago `+1 mes` (`us_categorical_epu_1985`, `us_emv_45cat_1985` de 45 categorías, `us_monetary_policy_unc`, `cn_mainland_epu_1949` desde `1949` + aranceles `China TPU 2000+`, `global_epu_1997`), sensibilidad sectorial OLS rodante `t-1`, contagio de pares estrictamente *Leave-One-Out* (`sector(i) \ {i}`) y `8` categorías de eventos corporativos.
- **Lago Multi-Resolución `1m..1a` y Lago Histórico del Siglo `1926–1999` US / `1990–2005` CN (sin sesgo de supervivencia):**
  - Siglo (`11,48 GB`, `SHA 2b1eaeb7...`): `16` conjuntos Kenneth French desde `1926`, Shiller desde `1871`, `16` FRED desde `1854`, `GPR` desde `1900`, `EPU` desde `1985`, `SP500` desde `1927`, `1.166` acciones EE. UU. (`1962–1999`, `3,46M` filas diarias), `437` acciones A chinas (`1990–2005`, `779,7K` filas diarias -> **`century_pre2000_sessions_CN.pt` ya ensamblado y auditado: `3.234` sesiones, `437` activos, `0` NaN, `< 2006`**), y **`393,28 millones` de barras reales `1m` pre-2000 con empresas excluidas de bolsa (`1992–1997` completos; `1998–1999` concluyendo)**.
  - Multi-resolución moderna (`1m/5m/15m/30m/1h/4h/1d/1mo/1y`): **`810/810` acciones chinas descargadas** (`13,07 GB`, años `2006–2022` cerrados, `2023` finalizando antes de iniciar `US 2000–2026`).
- **Dos Datasets Permanentes y Motor Continuo Sin Corte en `2000` (`dual_complete_datasets_v10.py` + `ChainedContinuousSessionSequence`):** ambos organizados en `US/` y `CN/` con `7` subcarpetas simétricas por modalidad + `matriz_entrenamiento/`; en Dataset 2 (`1926–2023` US / `1990–2023` CN), `ChainedContinuousSessionSequence` encadena la era del siglo con la moderna con copia cero en RAM y preservando los `asset_ids` canónicos sin corte ni reinicio al cruzar `1999-12-31 -> 2000-01-03` en los **`29/29` modelos oficiales** (`15/15` continuo E2E PASS + `6/6` Etapa-1 Siglo PASS).
- **Batería de Calidad Extrema Verificada:**
  - **`44/44` pruebas de datos PASS:** *Property-Based* (`hypothesis==6.170.17`), Oráculos Diferenciales independientes en `FP64`, *Fuzzing* Adversarial (`300+` cadenas/patologías + fronteras `2023-12-31` vs `2024-01-01` + ataques `FM-8`), E2E offline US+CN con cobertura de líneas del **`95 %`** (`master_multimodal_fusion_v10_sota.py` y `dual_complete_datasets_v10.py`) y **`91 %`** (`century_pretraining_v10.py`), y **AST Mutation Testing aislado en paralelo: Ronda 1 `51/113 (45,13 %)` → Ronda 2 `67/113 (59,29 %)` → Ronda 3 `84/113 (74,34 % bruto / ~95,5 % no equivalente, con 100 % de mutantes de fuga temporal shift(1)->shift(0) eliminados)`**.
  - **`58/58` pruebas de los `29/29` modelos oficiales PASS en `357,81 s` (`0` fallos):** determinismo bit a bit, causalidad estricta, `FP32` puro, cero fugas de memoria e inmunidad ante valores extremos adversariales en cada una de las 29 arquitecturas.
- **Laboratorio GPU `Wave-10` en Vivo (`36` corridas `FP32` cerradas, `0` NaN, `gross = 1,000`):** en `CN D=128`, `F3 v9` gira `SR2x` a `+0,96` (`shSR2x +315 %`, `TO -38 %`, `AUM $529,2M`), `F4+W7A v9` gana en todo (`IC +9,8 %`, `CRPS -47,6 %`), `F1 v9` sube `AUM` a `$842,5M`, `F5 v9` sube `AUM` a `$710,2M`; en `US D=128`, `F2 v9` salta `+50,2 %` en `SR1x` (`+2,53 -> +3,80`, `shSR2x +60,5 %`, `DD2x -32,6 %`), `F1 v9` sube `IC +4,4 %` (`TO -12 %`), y **`F3 v9` recién cerrado sube `IC +9,9 %` (`+0,03645 -> +0,04007`, `SR1x +4,51`, `shSR2x +2,15`)**; mientras en `CN D=256` (`227d`) la densidad de noticias sin categorizar elevó rotación, confirmando empíricamente la necesidad de la categorización jerárquica `v10` + historia continua.

---

## 5. Cuestiones Estratégicas Planteadas por el Usuario y Veredictos Científicos

| Cuestión / Solicitud del Usuario | Análisis y Respuesta Basada en Evidencia |
| :--- | :--- |
| **¿Conviene usar precisión reducida (`BF16`/`TF32`) para ir más rápido?** | **NO por defecto.** Medido en GB10: `BF16` introduce `16.494×` más error y `TF32` `1.741×` más error por apenas `1,11×–1,32×` de velocidad. Se mantiene `strict FP32` con aceleración sin pérdida vía kernels Triton (`k1..k5`) y `ZeroCopySessionStore`. |
| **¿Se deben mezclar EE. UU. y China en un solo entrenamiento?** | **NO (Ley física `FM-8`).** Mezclarlos degrada ambos mercados y múltiples módulos muestran signo empírico opuesto entre continentes (`F3 PC r=6`, `MM3`, `CausalSSL`). Siempre entrenados y calibrados por separado. |
| **¿Sirve la neurociencia en todas las familias?** | **NO.** Se mantuvo `0 %` neurociencia en `F3`, `F4`, `F2_holonic`, kernels y RL; los módulos neuro-computacionales (`Wave-8B *_conscious`) quedaron aislados en variantes nombradas tras comprobar su gran salto en `US_2013` y su regresión en `CN`/`US_2015`. |
| **¿Cómo evitar que el RL "haga trampa" refugiándose en efectivo?** | Imponiendo proyección diferenciable dura `DFPMD` con **suelo obligatorio `gross_floor >= 0,65`** + auditoría anti-trampas de `9` vectores (`9/9 PASS` en `CGWM-CFRL`). |
| **¿Por qué se congelaba la DGX GB10 con `D=256` en EE. UU.?** | Fragmentación de bloques CUDA sin VMM ante número variable de activos `N_t` en `121 GiB` de RAM unificada + materialización *eager* de listas (`19,5 GB/worker`). Resuelto en `Wave-9G` (`expandable_segments:True`, techo automático `0,45/0,55`, `SelCkpt` bit-exacto, `ZeroCopy` `-99,95 %`). |
| **¿Sirve categorizar y clasificar noticias en varios niveles (Gobierno -> Sector -> Empresa)?** | **SÍ (validado por literatura SOTA Baker-Bloom-Davis, HATS, THGNN y por el diagnóstico empírico de `CN D=256`).** Separar `6` canales gubernamentales, `12` sectores oficiales con contagio *Leave-One-Out* (`LOO`) + betas OLS `t-1`, y `8` categorías de eventos corporativos maximiza señal sin fuga ni sobre-rotación. |
| **¿Qué estructura deben tener los datasets `2000–2023` y `1926–2023`?** | **Dos datasets completos independientes** fuera de Git, ambos con `US/` y `CN/` y subcarpetas por modalidad + extras + `matriz_entrenamiento/`: Dataset 1 (`2000–2023` US / `2006–2023` CN, empresas originales) y Dataset 2 (`1926–2023` US / `1990–2023` CN **sin corte ni reinicio en `2000`**), con `0 %` datos sintéticos y `< 2024` sellado. |
| **¿Qué familias y variantes existen exactamente hoy?** | **`5` Familias (`F1..F5`) + Línea `3MEM` = `29` modelos oficiales** sincronizados de extremo a extremo y verificados **`58/58 PASS`** en la batería QA extrema. |

---

## 6. Registro Maestro de Bugs Reales Cazados e Hipótesis Falsificadas (Anti-Regresión)

### 6.1 Principales Fallos Reales Atrapados y Corregidos (`Olas 1–10`)

1. **EMA sin corrección de sesgo y doble promediado con `ScheduleFree`** (`+104 bps` recuperados).
2. **Saturación `clamp(-8, 8)` en fundamentales `log(USD/CNY) ∈ [20,9; 29,3]`** (`100 %` saturados -> normalización robusta previa).
3. **Orden invertido de modalidades disco vs modelo** (`ENCODED_TO_MODEL_MODALITY_INDEX`).
4. **`PolarAlphaHead` sumando `factor_return` sin gradiente** (`-59,2 %` IC -> `pred_return = alpha_cal`).
5. **Carrera DMA en doble búfer fijado CUDA** (`ZeroCopySessionStore`: `torch.cuda.Event` por ranura + `record_stream`).
6. **Truncado `FP32` de escalares Python en Triton** (`tl.constexpr` + `tl.full(..., dtype)` -> paridad `FP64` `1e-15`).
7. **Unidades z-scoreadas pasadas a impacto Almgren-Chriss** -> estrictamente volatilidad física positiva y ADV.
8. **Modo-A `CautiousOrthoGrad` proyectando `20/40` parámetros inelegibles (`#475`)** -> `from_mup` con `inelig_ortho = 0`.
9. **`81` sincronizaciones CPU-GPU en evaluación de `F3`** (`torch.clamp` mixto escalar/tensor en `metacognitive_agent.py`) -> `0` syncs.
10. **Fuga intra-`eval` en medianas de `NegativeAwareOfflineCalibrator` (`#557/#562`)** -> congelación estricta en `fit_cal()`.
11. **Renormalización unitaria saturando `R_uni = 1,0` en Holonic (`#558/#566`)** -> Kadanoff complejo exacto `C = R·Ψ`.
12. **`3.455` desplazamientos `-1d` por horario BST en `CNY=X` y mezcla `CN_MAINLAND`/`ASIA_LATE` (`#661/#681`)** -> `ZoneInfo` exacto y `+1d`.
13. **Checkpointing externo corrompiendo memorias episódicas con estado (`#693` P0-2)** -> lista blanca pura (`10/10` bit-exacto `0,00e+00`).
14. **Fragmentación CUDA `106 GiB` en GB10 y materialización `list(sessions)` (`19,5 GB/worker`) en `Wave-9G`** -> VMM + `ZeroCopy`.
15. **`pandas 3.x / PyArrow StringDtype` en `master_multimodal_fusion_v10_sota.py:261`** (`np.issubdtype` -> `pd.api.types.is_numeric_dtype`).
16. **Sombreo de `pythonpath = ["src"]` en el motor de mutación AST** -> plugin *fail-closed* `_mut_force_path` (`0/113 -> 84/113` reales).
17. **Bloque `if run_jepa:` duplicado en `train_and_certify_5families_fp32.py`** y desajuste de claves `daily_v9_*` en manifiesto `v10` -> ambos cerrados y probados.

### 6.2 Hipótesis Honestamente Falsificadas o Restringidas por Dominio

- `DynamicTanh (DyT)` (`-121 bps` F1, `-32 bps` F3) -> **REJECT**.
- `ScheduleFreeMuonOptimizer` por defecto (`6/6` fallos) -> **REJECT por defecto**.
- `AGC` sobre `ToolRouter` de `F4` (`syn_ABC = -0,0304`) -> **REJECT en F4**.
- `DeepCrossAttention` dinámico (`D2`) en `F4` (`3/3` colapsos) -> **REJECT en F4**.
- Profundidad de bucles `K >= 4` en `F3` -> **REJECT** (ley en U invertida `K = 2..3`).
- `MM1..MM3` en `F2 US_2013` y `F2_holonic_multiscale` en `US_2015` -> **opt-in / mantener `F2_super_champ` base**.
- `F5_apex_conscious` en `CN_2013` y `US_2015` -> **aislado a variante `*_conscious`**.
- `JEPA` en ventanas cortas (`tr = 80` US) -> **solo si `N_train >= 750`**.
- `TTC` agresivo en regímenes calmados -> **solo con compuerta de régimen/incertidumbre**.
- `GRPO` sin suelo bruto y políticas `agy2` *cash-hiding* (`gross = 0,08`) -> **REJECT; obligatorio `gross_floor >= 0,65`**.
- `TD-MPC2` en CN con calibración corta (`T_cal = 60`) -> **REJECT CN**.
- `F3 PC r=6` en US (`-1.947 bps`), `Woodbury` aislado (`-681 bps`), `CUDAGraphStaticStepRunner` con `N_t` variable -> **REJECT / CUARENTENADOS**.

---

## 7. Inventario Completo Archivo por Archivo de Toda la Contribución de Gemini (`207` Ficheros)

### 7.1 Ingeniería de Datos, Cosechadores PIT y Fusión Multimodal (`src/mars_titan/data/` — `20` módulos)
- **Olas 1–7 (`6`):** `dataset_enrichment_sota.py`, `dataset_enrichment_v2_full.py`, `institutional_alpha_v5.py`, `market_indices_macro_sota.py`, `market_physics_v4.py`, `market_physics_v4_gpu.py`, `noise_purity_features_sota.py`, `external_multimodal_harvester_sota.py`. *(8 módulos)*
- **Olas 8–9 (`6`):** `multimodal_gap_filler_v8_sota.py`, `us_historical_pit_harvester_v9.py`, `us_early_era_pit_closer_v9.py`, `cn_historical_pit_harvester_v9.py`, `daily_all_years_harvester_v9.py`, `master_multimodal_fusion_v9_sota.py`.
- **Ola 10 (`6`):** `multiframe_market_harvester_v10.py`, `century_multimodal_harvester_v10.py`, `financial_news_lake_v10.py`, `hierarchical_news_sector_engine_v10.py`, `master_multimodal_fusion_v10_sota.py`, `dual_complete_datasets_v10.py`.

### 7.2 Arquitecturas, Familias `F1..F5`, `3MEM`, Kernels Blackwell y Ciclo de Vida (`src/mars_titan/models/mmarrs/` — `43` módulos)
- **Núcleo y Familias Base:** `__init__.py`, `config.py`, `model.py`, `cognitive_core.py`, `neuro_brain_sota.py`, `neuromod_memory.py`, `hypergraph_hrr.py`, `mor_loom_pc.py`, `counterfactual_sim.py`, `granular_heads.py`, `mars_titan_3mem_sota.py`, `mars_titan_f5_apex_agentic.py`.
- **Innovaciones Olas 3–10:** `frontier_modules_sota.py`, `multimodal_sota.py`, `multimodal_frontier_sota.py`, `wave4_innovations_sota.py`, `deep_cross_attention_sota.py`, `carbon_verified_winners.py`, `wave6_frontier_innovations_sota.py`, `wave6_rl_innovations_sota.py`, `negative_aware_learning_sota.py`, `holonic_multiscale_holographic_sota.py`, `massive_tool_arsenal_32_sota.py`, `extreme_noise_rejection_sota.py`, `intermediate_depth_compute_sota.py`, `consciousness_predictive_brain_sota.py`, `riemannian_gauge_alpha_sota.py`, `century_pretraining_v10.py`, `rl_frontier_sota.py`.
- **Kernels, Entrenamiento, Diagnóstico y Guardas:** `blackwell_kernels.py`, `blackwell_fp32_kernels_v2.py`, `hardware_blackwell.py`, `dl_training_sota.py`, `dl_lifecycle_masterpiece_sota.py`, `dl_holistic_frontier_guards.py`, `full_history_train.py`, `long_running_harness.py`, `ablation_runner.py`, `autotuner_sota.py`, `loss_geometry_probe.py`, `research_memory.py`, `telemetry.py`, `tfm_catalog.py`.

### 7.3 Evaluación, Simulación RL Institucional y Operaciones (`12` módulos)
- **`src/mars_titan/evaluation/`:** `granular_evaluator.py`, `metacognitive_agent.py`, `post_training_suite_sota.py`, `sota_certification_harness.py`, `rtx_pro_6000_brutal_benchmark.py`, más adaptaciones en `agent_core.py` y `posttraining_pilots.py`.
- **`src/mars_titan/simulation/`:** `institutional_backtest_rl_env_v8_sota.py`, `rl_paradigm_frontier_arena_v8_sota.py`, más adaptación en `window_tapes.py`.
- **`src/mars_titan/ops/`:** `__init__.py`, `blackwell_fp32_profile.py`.

### 7.4 Scripts de Producción, Construcción de Lagos/Datasets, QA y Cuadernos Colab (`29` archivos)
- **Entrenamiento, HPO, Relevo Colab y Lanzador MPS (`9`):** `scripts/train_and_certify_5families_fp32.py`, `scripts/full_dataset_autosize_hpo_fp32.py`, `scripts/colab_rtx_pro_6000_relay_orchestrator.py`, `scripts/launch_colab_rtx_pro_6000_mps.sh`, `configs/hardware/dgx_gb10_128gb_fp32_strict.json`, `configs/hardware/rtx_pro_6000_96gb_fp32_strict.json`, `notebooks/colab_mcp_rtx_pro_6000_master_train.ipynb`, `notebooks/colab_rtx_pro_6000_node_a_us.ipynb`, `notebooks/colab_rtx_pro_6000_node_b_cn.ipynb`.
- **Construcción de Datasets `D3 / v8 / v9 / v10` y Auditoría (`12`):** `scripts/enrich_full_dataset_sota.py`, `scripts/enrich_full_dataset_d3.py`, `scripts/harvest_and_fuse_multimodal_data.py`, `scripts/build_master_multimodal_dataset_v8.py`, `scripts/build_master_multimodal_dataset_v9.py`, `scripts/build_multiframe_market_lake_v10.py`, `scripts/build_century_multimodal_lake_v10.py`, `scripts/build_financial_news_lake_v10.py`, `scripts/build_hierarchical_news_sector_v10.py`, `scripts/build_master_multimodal_dataset_v10.py`, `scripts/build_two_complete_datasets_v10.py`, `scripts/audit_master_v10_and_century_zero_fault.py`.
- **Laboratorios GPU `FP32` y Motor de Mutación AST (`8`):** `scripts/run_negative_aware_ablation_fp32.py`, `scripts/run_wave6_f5_sandbox_fp32.py`, `scripts/run_wave7_noise_and_variants_gpu_fp32.py`, `scripts/run_wave8_rl_paradigm_arena_gpu_fp32.py`, `scripts/run_wave9_ab_gpu_fp32.py`, `scripts/run_v10_modern_and_century_ab_gpu_fp32.py`, `scripts/run_v10_ast_mutation_testing.py`.

### 7.5 Documentación Científica, Manifiesto y Trazas Compactas (`docs/research/` — `30` archivos)
- **Memorias y Libros Mayores (`4`):** `living-research-log.md` (Capítulos 1–22), `mmarrs_experiment_memory.md`, `agy2_research_memory.md`, `gemini_complete_research_memory_waves_1_to_10.md` *(este documento)*.
- **Informes Especializados y Runbook (`9` + manifiesto):** `master_dataset_v8_completeness_report.md`, `master_dataset_v9_equitable_daily_report.md`, `memory_and_mps_v9_sizing_report.md`, `multimodal_data_coverage_and_harvest_report.md`, `neuro_consciousness_sota_frontier_report.md`, `riemannian_gauge_alpha_phd_paper_draft.md`, `rl_frontier_paradigm_arena_v8_report.md`, `institutional_backtest_rl_v8_spec.md`, `colab_mcp_rtx_pro_6000_runbook.md`, `rtx_pro_6000_champions_manifest.json.gz`.
- **Trazas Compactas Verificadas (`16` `.jsonl.gz` en `docs/research/traces/`):** `wave5_multimodal_{cn2013_shard,gpu_lab,us2015_shard}`, `wave5_multiyear_{cn,us}_fp32`, `wave6_{f5_gpu_fp32}`, `wave6c_{post_real_cpu,train_gpu_fp32}`, `wave6d_negative_aware_real_cpu`, `wave7_{noise_and_full_history,perf_and_interloop,variants}_gpu_fp32`, `wave7g_v2_spotcheck_gpu_fp32`, `wave8_{paired,rl_paradigm_arena}_gpu_fp32`, `wave9_equitable_vs_v8_ab_gpu_fp32`.

### 7.6 Batería Completa de Pruebas Automatizadas (`tests/` — `74` ficheros)
- **`tests/data/` (`26`):** `test_dataset_enrichment_sota.py`, `test_dataset_enrichment_v2_full.py`, `test_enrich_full_dataset_cli.py`, `test_enrich_full_dataset_d3_cli.py`, `test_institutional_alpha_v5.py`, `test_market_indices_macro_sota.py`, `test_market_physics_v4.py`, `test_market_physics_v4_gpu.py`, `test_noise_purity_features_sota.py`, `test_external_multimodal_harvester_sota.py`, `test_multimodal_gap_filler_v8_sota.py`, `test_us_historical_pit_harvester_v9.py`, `test_us_early_era_pit_closer_v9.py`, `test_cn_historical_pit_harvester_v9.py`, `test_daily_all_years_harvester_v9.py`, `test_master_multimodal_fusion_v9_sota.py`, `test_multiframe_market_harvester_v10.py`, `test_century_multimodal_harvester_v10.py`, `test_financial_news_lake_v10.py`, `test_hierarchical_news_sector_engine_v10.py`, `test_master_multimodal_fusion_v10_sota.py`, `test_dual_complete_datasets_v10.py`, `test_v10_property_based_hypothesis.py`, `test_v10_differential_oracle.py`, `test_v10_adversarial_fuzz.py`, `test_v10_end_to_end_pipeline_coverage.py`, `test_v10_mutation_killer_boundaries.py`. *(27 ficheros)*
- **`tests/models/` (`37`):** cobertura completa de `F1..F5`, `3MEM`, `Holonic`, `Arsenal-32`, `Wave-4/6/7/8`, `Blackwell kernels v1/v2`, `Consciousness`, `Riemannian Gauge`, `Century pretraining`, y **`test_all_families_variants_extreme_qa_v10.py` (`58/58 PASS` sobre los `29/29` modelos oficiales)**.
- **`tests/evaluation/` (`5`), `tests/ops/` (`3`), `tests/simulation/` (`3`):** evaluador granular, agente metacognitivo, certificación institucional, `20` puertas anti-trampas, perfil Blackwell, relevo Colab, auto-dimensionado HPO, entorno institucional RL y arena multi-paradigma `CGWM-CFRL`.

---

## 8. Cierre Definitivo de Ola 10 — Estado Final 100 % Completado y Verificado (`2026-11-27`)

- **100 % COMPLETADO, AUDITADO CERO-FALLOS Y SELLADO (`< 2024-01-01`):**
  1. **Lagos Multi-Resolución Reales (`1m/5m/15m/30m/1h/4h/1d/1mo/1y`, 0 % sintético):** EE. UU. `24/24` años (`2000–2023`, `4.213/4.213` empresas, `26 GB` en `1m`, escritor PyArrow mes-a-mes `15×` menos RAM) + China `18/18` años (`2006–2023`, `810/810` acciones A, `13,1 GB`) + Lago del Siglo (`626,41M` barras `1m` pre-2000 con excluidas de bolsa `1992–1999`, `1.166` acciones EE. UU. `1962–1999`, `437` chinas `1990–2005`, Ken French `1926+`, Shiller `1871+`, FRED `1854+`, GPR `1900+`, EPU `1985+`).
  2. **Dos Datasets Permanentes Completos Organizados por Mercado (`US/` y `CN/`) y 7 Modalidades (`all_audits_passed: true`, `0` NaN, `0` saturaciones):**
     - **Dataset 1 (`dataset_v10_moderno_2000_2023`):** `US` (`SHA c2f5de2affa123da`, `reg=27, ass=54, 26/26` activos, `max|r|=0,8315`, `3,445M` noticias, `59,71 %` contagio sectorial, `56,26 %` microestructura) y `CN` (`SHA bf8a3d148279e246`, `reg=36, ass=54`, `72,38 %` microestructura, `44.538` informes de analistas).
     - **Dataset 2 (`dataset_v10_continuo_1926_2023` — SIN CORTE EN 2000):** `diario_continuo_1926_2023.parquet` (`21,44M` filas EE. UU.) y `diario_continuo_1990_2023.parquet` (`3,675M` filas China), `32` años intradía EE. UU. (`1992..2023`), `19.611` sesiones pre-2000 EE. UU. (`25.662` activos incl. excluidas de bolsa; tope determinista seguro `max_assets_per_session=4213` reteniendo `1.614/1.614` empresas continuas `1999 -> 2000` + `2.599` excluidas) y `3.234` sesiones pre-2006 China.
  3. **Evaluación Completa GPU `FP32` Estricto (`71` corridas totales en `docs/research/traces/wave10_all5fam_v9_v10_modern_vs_continuo1926_gpu_fp32.jsonl.gz`, `0` NaN, `min_gross = 1,000`, manifiesto `v2.6.0`):**
     - **Dataset 1 (`v10 Moderno`):** nuevos récords absolutos de IC `D=128` en ambos continentes (**`F1 US +0,04605`**, `+10,1 % vs v9`, `SR1/2 +4,67/+1,79`, `shSR2x +2,89`; **`F1 CN +0,06442`**, `AUM $623,8M`) y récord `D=256` CN (`+0,06195`).
     - **Dataset 2 (`v10 Continuo 1926/1990` sin corte):** gana en IC en **`5/8` modelos de EE. UU.** incluyendo **nuevo récord absoluto US `D=256` (`+0,04318`, `+9,7 % vs Moderno`, `+21,0 % vs v8`, `shSR1x +2,92`, `ECE -23,9 %`)**, barrido en `US F4+W7A` (`IC +17,6 %`, `SR1x +109 %`, `DD1 -51,8 %`, `CRPS -49,4 %`), rescate de `US F5+W7A` (`IC +9,0 %`, **`DD1 -89,0 %`**), `+17,1 %` IC en `US 3MEM_M8`, y en **China `D=256 F5_ultimate`** multiplica **`SR1x ×7,8` (`+0,29 -> +2,26`), lleva `shSR2x` a `+0,71`, recorta `DD1 -67,3 %`, `DD2 -70,3 %`, `TO -46,7 %` y `CRPS -49,6 %`** (reduciendo además `ECE` en `7/7` modelos `D=128` de China).
  4. **Calidad Extrema (`69/69` tests CPU de Ola 10 + `58/58` sobre los `29/29` modelos oficiales + `84/113` AST mutation testing con `100 %` fuga causal eliminada).**


---

## 9. Actualización `§22.9` — Cierre `v10.1` Cero-Fugas (`29/32`, `REDTEAM-W10 GREEN`) y Certificación Ola 11 (`REDTEAM-W11 GREEN`, `36/36` Modelos, `10/10` Timeframes con `1w`)

- **Red-Team W10 (`REDTEAM-W10 GREEN`, `#790 -> #794`) y Traza Canónica `v10.1` (`29/32` corridas GPU `FP32` estricto):**
  - Exportada traza compacta sanitizada [`docs/research/traces/wave10_all5fam_v9_v10_1_zeroleak_gpu_fp32.jsonl.gz`](traces/wave10_all5fam_v9_v10_1_zeroleak_gpu_fp32.jsonl.gz) (`6,25 KB < 30 KB`, `0` NaN, `min_gross = 1,000`, SHAs definitivos **`CN 1f794bb7fa1051bc`** y **`US c2f5de2affa123da`**; `CN 16/16` y `US 13/16` completos, con `3` corridas pesadas de EE. UU. diferidas a RTX PRO 6000):
    - **`CN D=256 F5_ultimate` (barrido unánime Continuo):** **`IC +57,1 %`** (`+0,05012 vs +0,03190`), **`SR1x +61,3 %`** (`+3,078 vs +1,909`), `shSR2x +0,688` (vs `-0,427`), `DD1 -49,8 %` (`3,73 % vs 7,42 %`), `TO -30,9 %`.
    - **`CN D=128 F5_super_champ` (récord Moderno cero-fugas):** **`IC +0,06550`**, `SR1x +2,635`, **`SR2x +0,068` positivo**, `shSR2x +0,824`, `DD1 2,34 %`, `AUM $87,15M`.
    - **`US D=128 3MEM_M8_super_crown`:** Moderno **`SR1x +5,097 / SR2x +2,861 / DD1 1,79 %`** (`$2,11M`); Continuo **`IC +11,2 %` (`+0,03728`) / `shSR2x +3,244` / `AUM $3,43M (+62,6 %)`**.
- **Auditoría Forense Contrafactual `§22.8` (`US2023_D256_F5_ultimate`) y Virginidad `2024` (`audit_s228_forensic_and_2024_virginity.py`):**
  - El `SR1x = -0,609` de `v10_continuo` bajo `RAW_EXACT` no era falta de alfa (`RANK_NORM SR0 +9,982 vs +6,960`), sino sesgo positivo `+6,08` + concentración en el `20 %` más ilíquido (`40,78 %`, `ImpCost 20,30 bps`). Bajo **`LIQ_RANK`**, `v10_modern` alcanza **`SR1 +3,431 / SR2 +1,948 / DD1 1,63 % / Cap $17,86M`** y `v10_continuo` alcanza **`SR1 +3,088 / SR2 +0,585 / DD1 2,28 % / Cap $17,93M`** (`28–40×` capacidad, `gross = 1,000`).
  - **Virginidad Holdout `2024` = PASS (`0` filas `>= 2024-01-01` en `876` ficheros / `788` parquets)** en ambos datasets permanentes; constructor fail-closed separado creado en [`scripts/build_sealed_2024_holdout_v11.py`](../../scripts/build_sealed_2024_holdout_v11.py).
- **Cierre de Ingeniería Ola 11 (`REDTEAM-W11 GREEN`: `0 P0, 0 P1, 0 P2`, `67/67` + `4/4` pytest PASS, manifiesto `v2.6.0`):**
  - **`36/36` modelos registrados en `EXTENDED_CHAMPION_ORDER`:** `29` base + `6` `*_apex_synthesis` (`SSPG-RS`) + `F2_holonic_apex` (4 correcciones algebraicas auditadas), catálogo completo y contratos pre-registrados en [`docs/research/master_catalog_entregable2_and_families.md`](master_catalog_entregable2_and_families.md), `Complete(d)P` scaling, `CGWM-CFRL v2 + SafeFQL`, `QuantMind v11`, rivales externos (`MASTER`), y **`8` notebooks Colab RTX PRO 6000** sincronizados `36/36`.
  - **Todos los `10/10` Timeframes (`1m..1y`) con `1w` real materializado ([`multires_10tf_direct_fusion_v11.py`](../../src/mars_titan/data/multires_10tf_direct_fusion_v11.py)):** `4` Parquets reales `1w/all_weeks.parquet` (**`8.792.793` filas**, **`0` filas post-2023**, `0 %` sintético) + `16` canales microestructurales + trayectorias intrasesión (`13` US / `8` CN) + gancho `QuantMind` (`14d`), `0` syncs, `0` Dynamo breaks, `FP64` gradcheck PASS.


---

## 10. Actualización `§22.10` — Ola 11 Integral: `MARS_TITAN_OMNI_5FAM_APEX` (`#37`), `ClosedLoopNoiseCoupledDualHead`, `F2_holonic_apex`, `CRYPTO 24/7` + 40 Canales, RL `CGWM-CFRL v2`, Bare-Metal Blackwell `K1..K8` (`nsys`, `202/202` Tests) y Banco GPU frente a 12 Rivales SOTA (2026-11-28)

- **Hitos cerrados en `mmarrs-titan`:** commits `d10923e6`, `dc224e7c`, `ff157384`, `6069fcd5`, `edf8f7f1`, `48f3df73`, `0cfceca2` (`0` errores, `ruff = 0`, **`202/202` pruebas adversarias/regresión**, manifiesto **`v2.7.0`** con `37/37` modelos y trazas canónicas compactas sin fugas de ruta).
- **Datos completos + marcadores:** Dataset A (`2000–2023`, `4.213` US + `810` CN, `10/10` TFs incl. `1w`), Dataset B continuo (`1926–2023` sin corte en 2000), mercado aislado `CRYPTO 24/7` (`1.246` pares USDT reales + puente causal pre-apertura con `0` fuga pre-2014) y batería depurada de **40 canales cuantitativos** (`REDTEAM-W11.2 GREEN`).
- **Rendimiento bare-metal extremo (`FP32` estricto en DGX GB10 `sm_121`, RTX PRO 6000 `sm_120` y Colab `G4` `sm_120`):**
  - `nsys` variable-`N_t` autotune fix: **`~185×`** en bucle diario variable.
  - `K5` Birkhoff AttnRes: **`2,59×–10,51×`**; `K6` RMSNorm (`100%` cobertura en `mmarrs`, `0` `nn.RMSNorm` restantes incl. VICReg y JEPA): **`2,14×–15,22×`**; `K7` Residual+RMSNorm (`gradcheck` + `gradgradcheck`): **`2,96×–4,27×`**; `K8` Cautious-AdamW (`int32` atómico determinista, rollback bit-exacto): **`11,11×–13,25×`**; `deterministic_median`: **0 avisos CUDA**; `FisherWeightedModelSoup` en GPU (fin bloqueo UVM GB10) y evaluación sin sincronizaciones por día.
- **Resultados GPU reales ya cerrados (`53/68`, resto en curso en `task-8049`) + Arena RL v2 (`100%` cerrada, `9/9`):**
  - **EE. UU.:** `3MEM_M8_super_crown` (`SR1 +4,986 / SR2 +2,700`), `3MEM_M8_apex_synthesis` (`SR1 +4,912 / SR2 +3,381` récord absoluto, `AUM $7,8M`), `F1_apex_synthesis` (`SR1 +4,513 / SR2 +2,039`), `F3_apex_synthesis` (`SR1 +3,596 / SR2 +2,222`), `F4_apex_synthesis` (`IC +0,03860 [+52,1%] / SR2 +0,328`), aplastando a todos los rivales externos de Track A (`DLinear +1,707`, `MASTER +0,182`).
  - **China (`12/12` rivales externos completos):** `F5_apex_synthesis` `#1 SR1x (+2,839)` y `#1 MaxDD (2,15%)` frente a `PatchTST (+2,782 / 4,38%)`, `DLinear (+2,517)`, `MASTER (+1,922)`, `TimeMixer (+1,331)`, `MambaStock (+0,298)`, `iTransformer (-0,303)`. `F2_holonic_apex` recupera `+9,41` pts (`-8,526 -> +0,882`).
  - **RL v2:** `CGWM-CFRL` y `CGWM-CFRL v2` superan a `PPO` y `DoubleDQN` en CN y EE. UU. (`31,7×` menos varianza entre semillas que `PPO` en EE. UU.).
  - **Falsaciones honestas y cierre pendiente:** `F2_apex_synthesis` desactivado por ruptura de fase compleja (sustituido por `F2_holonic_apex`); `PatchTST` lidera `SR2x` en CN a 3 épocas (`+1,638`); `16/68` ensayos finales (incluidos `MARS_TITAN_OMNI_5FAM_APEX #37`, US Track A2/B2 y métricas completas Precision/Recall/F1 + Track C) se añadirán en cuanto finalice `task-8049`.


### Wave-11 Final Closure (`68/68` Complete + `56-NPZ` Precision/Recall/F1/MCC/RMSE + Live `503.7M` & `1,007M (1B)` Strict-`FP32` Full-Dataset GPU Scaling, 2026-11-28)
- **All `68/68` real GPU runs complete (`34 CN + 34 US`, `12/12` external SOTA rivals closed in BOTH markets, `0 NaN`, `gross_floor >= 0.65`):** Track C paired bootstrap `CI95 = {'LOSS': 58, 'TIE': 198, 'WIN': 96}`, Point = `{'LOSS': 141, 'TIE': 1, 'WIN': 210}`.
- **US Closed-Loop Noise Dual Head (`4/5` families + `3MEM` improved):** `F3_apex` (`SR1 +3.903, SR2 +2.544`), `F5_apex` (`SR1 +3.567, SR2 +1.825`, `+4.37` pts SR2x jump), `F2_apex` (`-6.449 -> +2.536`, `+8.99` pts), `F1_apex` (`SR1 +4.478, SR2 +2.086`), `3MEM_M8_apex` (`IC +0.03787, SR1 +4.80, SR2 +3.22`); `MARS_TITAN_OMNI_5FAM_APEX #37` beats all 4 new 2023–2025 rivals in US `Rank IC` (`+0.03080` vs `PatchTST +0.02645`, `TimeMixer +0.02649`, `iTransformer +0.02270`, `MambaStock +0.02794`).
- **Classification & Error (`56` `.npz` files):** Our models hold **#1–#2 in CN** (`F1_super_champ` `Prec@10% 55.67%, F1 0.5213, MCC +0.0429`) and **#1–#5 in US** (`F3_apex` `Prec@10% 51.70%`, `F3_super_champ` `F1 0.5150, MCC +0.0302`, `3MEM_M8_apex` lowest `RMSE 378.0 bps`, all beating best external rival `MambaStock` `51.41% / 0.5085`).
- **Live `503.7M` & `1,007M (1B)` Strict-`FP32` Full-Dataset GPU Proof (`K6`/`K7`/`K8`, `0 NaN`):**
  - `MARS_TITAN_500M_FP32/CN`: `503.7M`, VRAM `10.14 GB`, `424.5 ms/d`, IC `+0.00474`, SR1 `-0.407`, F1 `0.5031` | `MARS_TITAN_500M_FP32/US`: `503.7M`, VRAM `10.15 GB`, `1602.0 ms/d`, IC `+0.02970`, SR1 `+0.999`, F1 `0.5134` | `MARS_TITAN_1B_FP32/CN`: `1007.1M`, VRAM `20.21 GB`, `855.7 ms/d`, IC `+0.03249`, SR1 `+0.498`, F1 `0.5122` | `MARS_TITAN_1B_FP32/US`: `1007.1M`, VRAM `20.21 GB`, `3232.6 ms/d`, IC `-0.00385`, SR1 `+0.511`, F1 `0.4963`
- **Traces:** `docs/research/traces/wave11_apex_omni_vs_12_external_sota_gpu_fp32.jsonl.gz` (`68/68` + cls/err), `docs/research/traces/wave11_500m_1b_full_dataset_gpu_fp32.json.gz`, `docs/research/traces/wave11_rl_v2_vs_entregable2_gpu_fp32.jsonl.gz`, manifest `v2.7.0`.

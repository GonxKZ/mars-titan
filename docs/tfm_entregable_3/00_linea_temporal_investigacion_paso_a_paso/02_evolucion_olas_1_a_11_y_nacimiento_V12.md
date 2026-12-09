# Evolución de la Investigación: Olas 1 a 11, las 5 Familias (`F1..F5`, `3MEM`, `OMNI`) y el Nacimiento de `V12.5 / V12.6 / V12.7`

> **Resumen ejecutivo:** Entre el `23` y el `29 de noviembre de 2026`, la rama `mmarrs-titan` escaló desde un único núcleo `Titans-MAC` hasta un ecosistema de `5` familias arquitectónicas independientes (`F1..F5`), la línea de triple memoria causal (`3MEM`), el gran sintetizador `#37 MARS_TITAN_OMNI_5FAM_APEX` y la familia generacional `V12.5 / V12.6 / V12.7` (commits `25387ff0` → `5ed2c816` → `9a65d48e` → `56450fb6` → `d10923e6..0cfceca2` → `6021e376..8ef9d9e3`). Cada avance nació de medir y falsar rigurosamente callejones sin salida —incluyendo el rechazo empírico de `BF16` (`16.494×` más error) y `TF32` (`1.741×`) en favor de `IEEE FP32` estricto, el cierre de desiertos de datos PIT (`CN 0,71 % → 99,89 %`), la erradicación del *cash-hiding* en RL (`gross_floor >= 0,65`), el rechazo de ruido `W7A` y la aceleración *bare-metal* Blackwell `K1..K8` sin pérdida numérica.

---

## 1. Mapa cronológico completo: Olas 0 a 11 y nacimiento de `V12` (`23 → 29 noviembre 2026`)

```mermaid
flowchart TD
    W0["23 nov: Ola 0 Plano Maestro MMARRS-TITAN (6 Pilares, FP32 estricto, FM-8, <2024)"]
    W12["23-24 nov: Olas 1-2 Higiene forense (6 bugs), D0->D1->D2 (44/44), 0 NaN en 72 apagones"]
    W3["24 nov: Ola 3 Taxonomia OFAT (159 ensayos), ANOVA 2^3, muP vs SP, Fase 2 kappa=2,0"]
    W4["24 nov: Ola 4 Geometria (lCKA, ASAM, mHC Birkhoff), DCA y corona 3MEM M5/M7 (9x sinergia)"]
    W5["24-25 nov: Ola 5 Multimodalidad 144/144, N=644 PBO=0,000, RL seguro 82/82, kernels k1..k4"]
    W6["25 nov: Ola 6 Nace F5_apex_agentic (5a familia), Neg-Aware 165/165, Holonic, Arsenal-32 (5ed2c816)"]
    W7["26 nov: Ola 7 148 GPU FP32, W7A rechazo ruido (6/6), InterLoop, W7G v2, ML4T DSR/PBO, W7J PIT"]
    W8["26 nov: Ola 8 Master v8 (80d), Conciencia W8B, Gauge Riemann W8D, Arena RL CGWM-CFRL (84 runs)"]
    W910["26-27 nov: Olas 9-10 Master v9 (CN 99,89%), cura RAM GB10 (-99,95%), Dual-Era 1926-2023, QA 84/113 AST"]
    W11["28 nov: Ola 11 SSPG-RS (36->37 modelos OMNI), F2_holonic_apex, K1..K8 nsys, 68/68 vs 12 rivales, 1B FP32"]
    V12["29 nov: Campana DGX 10,17h (550M/1,1B) y nacimiento V12.5 (MoE+Simp), V12.6 (DualPath), V12.7 (DFL Sharpe)"]

    W0 --> W12
    W12 --> W3
    W3 --> W4
    W4 --> W5
    W5 --> W6
    W6 --> W7
    W7 --> W8
    W8 --> W910
    W910 --> W11
    W11 --> V12
```

---

## 2. Por qué se prohibieron `FP16`, `BF16` y `TF32`: la política obligatoria `IEEE FP32`

Uno de los descubrimientos de ingeniería más determinantes del proyecto fue falsar la intuición habitual del *deep learning* de lenguaje («usar `BF16` o `TF32` para acelerar»). En finanzas cuantitativas diarias, donde la señal transversal (`IC ~ 0,03–0,08`) vive enterrada en retornos con curtosis `175,3`, los errores de redondeo de baja precisión destruyen el ordenamiento transversal y provocan `NaN` en álgebra lineal:

1. **Medición directa en `NVIDIA GB10` (`N = 5.600`, `5` modalidades, `D = 256, H = 6`):** frente a la referencia en doble precisión (`FP64`), **`strict FP32` (`allow_tf32=False, autocast=False`)** logró error numérico **`1,04e-6`** (`14,69 ms`), mientras **`TF32` degradó el error `1.741×` (`1,82e-3`)** y **`BF16` degradó el error `16.494×` (`1,72e-2`)** a cambio de apenas `1,11×–1,32×` de velocidad ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L40,L187)).
2. **Fallos catastróficos reales bajo `BF16`/`FP16` (`bug_05` y `bug_03`):**
   - `bug_05_bf16_linalg_solve_and_fp16_mask_nan`: `torch.linalg.solve` inestable en `bfloat16`/`float16` y desbordamiento de máscara `-1e6` en `FP16` (`-inf * 0 = NaN`) en lecturas vacías de `HRR-Hopfield` ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L58,L74)).
   - `bug_03_triton_constexpr_fp64_truncation`: pasar constantes flotantes Python como argumentos en tiempo de ejecución a Triton las truncaba silenciosamente a `FP32`, rompiendo la paridad `FP64` de `1e-15` a `1e-7`; resuelto declarando cada constante como `tl.constexpr` + `tl.full(..., dtype)` ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L49,L72)).
3. **Decisión permanente:** **IEEE `FP32` estricto por defecto (`allow_tf32=False, autocast=False`)** en entrenamiento y evaluación, obteniendo la aceleración sin pérdida mediante kernels Triton fusionados (`K1..K8`), cero sincronizaciones CPU-GPU y `ZeroCopySessionStore`.

---

## 3. Evolución cronológica paso a paso: Olas 1 a 11 (`23 → 28 noviembre 2026`)

### Olas 0, 1 y 2 (`23–24 nov.`): Higiene forense, enriquecimiento `D0 → D2` e inmunidad a faltantes

Al ramificar desde `25387ff0` ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L68-L85)), antes de validar nuevas arquitecturas se cazaron **seis confundidores forenses** que distorsionaban las mediciones:
- **EMA sin corrección de sesgo:** retenía `22,2 %` de pesos iniciales aleatorios tras `300` pasos; corregirlo levantó `v00_dense` en **`+0,0104` IC** (`+0,0554 → +0,0658`) y validó `ScheduleFreeAdamW` (`+0,0684, t_NW = +13,63`).
- **Saturación `clamp(-8, 8)` en fundamentales `log(USD/CNY) ∈ [20,9; 29,3]`:** saturaba el `100 %` de los valores; resuelto con estandarización robusta por sesión (`level_mode="robust_cs_z"`).
- **Permutación silenciosa de modalidades disco ↔ modelo:** bloqueada con el mapa explícito `ENCODED_TO_MODEL_MODALITY_INDEX = (0, 3, 4, 1, 2)`.
- **`PolarAlphaHead` sumando `factor_return` sin gradiente (`-59,2 %` IC):** corregido fijando `pred_return = alpha_cal` con media cero exacta (`<= 2,91e-11`).
- **`Cautious WD` anulado en `ScheduleFree` y ruido corrompiendo `obs_flag`/`log_age`:** reparado sobre `state["z"]` y restringiendo perturbaciones a `obs > 0,5`.
- **Paridad de pasos `bptt=1` vs `bptt=4`:** al igualar presupuesto de pasos, las `4/4` familias iniciales con estado superaron a la base densa (`F2 +0,0697 / SR1x +12,44`, `F4 +0,0684`, `F3 +0,0639`, `F1 +0,0621`).

La auditoría real de datos pre-2024 confirmó que en `US` faltaba el `63,33 %` de fundamentales y el `82,28 %` de noticias, y en `CN` faltaba el `99,22 %` de fundamentales y el `88,16 %` de noticias. Construir `31` rasgos causales de física/microestructura + `18` índices de régimen FiLM (`D0 → D1 → D2 → D2+Resiliente`, `44/44` corridas) duplicó la precisión de `F1` en `US_2013` (`+0,0277 → +0,0657` con `SetFusion + ModDrop`), mejoró a `4/4` familias en `CN_2013` y certificó **`0` NaN en `72/72` pruebas de apagón `50 % / 90 % / 100 %`** (`92,5 %–115 %` de retención). Paralelamente, el primer kernel Triton (`FISTA`) aceleró **`34,5×`** (`69,58 ms → 2,018 ms`).

### Ola 3 (`24 nov.`): Taxonomía OFAT (`159` ensayos), ANOVA `2^3`, `muP` y Fase 2 con desacuerdo `κ`

Para no apilar técnicas a ciegas, se ejecutó un cribado factorial sistemático (`159` ensayos GPU, [gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L86-L96)):
- **Ganadores replicados `6/6`:** `w_crps = 2,0` (`+123 bps` IC, `SR1x +3,00 → +8,27`), `RMSNorm` (`+79 bps`), `Cautious WD` (`+71 bps`), `SupCon` (`+69 bps`), `CausalCurriculum` (`+63 bps`) y `Tail-ListNet` (`SR1x +8,46, DD 0,64 %`).
- **Tres hallazgos negativos cruciales:**
  1. **`DynamicTanh (DyT)` (CVPR 2025) falsado (`-121 bps` F1, `-32 bps` F3):** aplasta las colas financieras `> 5σ` donde reside parte de la señal.
  2. **`AGC` sobre el enrutador de herramientas (`ToolRouter`) de `F4` falsado (`syn_ABC = -0,0304`):** aunque `AGC` ganó `+41 bps` en `F1/F3`, desestabilizó el enrutamiento de `F4` -> regla permanente `agc_mode="exclude_f4"`.
  3. **Ley en U invertida en profundidad de bucles:** óptimo en `K = 2..3` (`+0,0639`) con caída sistemática en `K = 4` (`+0,0456`), mientras `DiffInducedFactorCrossAttention` venció `3/3` regímenes frente a softmax.
- **Prueba real de `muP` frente a parametrización estándar (`SP`) al escalar `D = 128 → 256`:** bajo `SP`, `F3` colapsó (`+0,0433 → +0,0125`), mientras **`muP` escaló en positivo al mismo `base_lr = 1e-3` (`+0,0595`, `SR1x +6,38/+7,37`)**. Sensibilidad `±15 %` superada (`is_cliff = False` en `6/6`) y `haircut_net_sr_1x = +3,277 > 0` tras penalizar `n = 159`.
- **Post-Entrenamiento Fase 2 (`52/52` corridas):** `F7-b` + Conformal Mondrian PID + Venn-Abers curaron `FM-7` con `ΔRankIC = 0,00000` (`cov80 = 0,800–0,806`, `Venn-Abers ECE = 0,0201`); penalizar el desacuerdo inter-familiar (`κ = 2,0`) disparó el apilamiento `4-Fam US` de `SR1x +5,35 → +9,35`, recortó `MaxDD -73 %` (`4,51 % → 1,20 %`) y aprobó `DSR = 0,964`.

### Ola 4 (`24 nov.`): Geometría del paisaje de pérdida, `DeepCrossAttention` y nacimiento de `3MEM`

La auditoría geométrica (`101/101` registros) verificó ortogonalidad inter-familiar `CKA 4×4 < 0,80` (`0,7965` US / `0,7506` CN), pero destapó **colapso entre capas (`lCKA = 0,999`)** y curvatura extrema del Hessiano (`λ1 = 8k–48k` con `grad_norm = 2,0` saturado) ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L97-L109)):
- **`PeriodicASAM (ρ=0,05, k=4)`:** `8/9` victorias OOS IC, recortando el número de condición hasta **`-74 %`**.
- **`ManifoldHyperConnectionLoop (mHC Birkhoff)`:** proyección Sinkhorn-Knopp sobre el politopo doblemente estocástico (`row_err = 2,38e-7`), rompiendo `lCKA` en `4/4` y evitando explosiones `9×` del Hessiano.
- **`ScheduleFreeMuonOptimizer` por defecto falsado `6/6`** (`-42` a `-320 bps`) por sub-escalado RMS `0,2×` en horizontes cortos.
- **`DeepCrossAttention` (ICML 2025, `49/49` corridas + kernel Triton `5,79×`):** victoria unánime `5/5` en `F3` (`D3_dca_plus_mhc`, `λ1 -40 %..-79 %`) y salto masivo en `F2 CN_2013` (`+181 bps`, `SR1x -0,93 → +2,33`), pero **falsado `3/3` en `F4`** por choque de doble enrutamiento dinámico (`NC3 → 0,05–0,09`).
- **Corona de 3 Memorias Causales (`3MEM`: `M5_unified`, `M7_crown`, luego `M8_super_crown`, `45/45` corridas):** unió memoria rápida de trabajo, memoria episódica de sesiones y memoria semántica lenta con penalización de ortogonalidad (`w_mem_ortho`). En `US_2013` (`3` semillas), `M7_crown` generó una **sinergia superaditiva `9×`**: `OOS IC +0,0561 → +0,0724`, `SR1x +7,38 → +12,35`, `SR2x +5,62 → +10,36`, `MaxDD -69 % (0,49 %)` y descorrelación real entre memoria rápida y lenta (`cos_fs 0,95 → 0,61`).

### Ola 5 (`24–25 nov.`): Multimodalidad `144/144`, certificación `N = 644`, RL seguro y kernels Blackwell `k1..k4`

- **Matriz multimodal (`144/144`, `0` NaN en `384/384` pruebas):** demostró efectos específicos por continente y familia (`FM-8`): en `CN_2013` (`99 %` faltantes) `MM3` dominó `6/6` arquitecturas (`+886 bps` IC medio, `SR2x -0,859 → +0,754`), mientras en `US_2013` `F2` falsó honestamente `MM1..3` (`MM0 +0,0741` ganador) ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L110-L121)).
- **Certificación institucional (`N_global = 644`):** `US_2013` alcanzó **`CSCV-PBO = 0,0000`** y **Hansen SPA `p = 0,0005`**.
- **RL seguro (`82/82` corridas, `0` violaciones) y descubrimiento del *cash-gaming*:** `IQL` lideró US (`SR1x +10,28`) y `GRPO` recortó rotación `-81 %` en CN (`SR2x +8,09`), pero la auditoría descubrió que políticas sin suelo de inversión inflaban Sharpe refugiándose en efectivo (`gross = 0,08`) -> **nació la invariante innegociable `gross_floor >= 0,65`** ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L119)).
- **Auditoría de 18+30 skills, absorción `agy2` y kernels `k1..k4`:** se cerró `P0-1` (`CautiousOrthoGrad` proyectando `20/40` parámetros inelegibles -> `inelig_ortho = 0`), `P0-2` (`81 → 0` sincronizaciones eval en `F3`), y se absorbieron solo los ganadores verificados (`WhitenedOrthoAlphaHead`, `CautiousOrthoGrad`, `FisherWeightedModelSoup`, `blackwell_fp32_kernels_v2.py` con `k1 29–34×`, `k2` backward `FP64`, `k3` Split-N `0` spills/`0` atomics, `k4` paridad `0,00e+00`), cuarentenando `CUDAGraphStaticStepRunner` (incompatible con `N_t` variable). También emergió la **ley de escalado diferenciada**: `F1` escala en ancho (`D = 512–640`), mientras `F2` tiene un pico compacto (`D = 256, L = 2`, `+0,06712`) y pierde `-21 %..-27 %` si se ensancha sin control.

### Ola 6 (`25 nov.`): Nacimiento de la 5.ª familia (`F5_apex_agentic`), negativo-consciente (`165/165`), `Holonic` y `Arsenal-32`

Sellada en el commit **`5ed2c816`** (`124` ficheros, `+160.413/-9`, `637` tests CPU + `56/56` CUDA, [gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L27,L122-L135)):
- **5.ª Familia Oficial `F5_apex_agentic` (`18/18` GPU `FP32`):** síntesis agéntica que integra 3 memorias causales ortogonales + proyección holográfica `GHRR/Clifford` + `SigmoidLossFreeFactorMoE` + bucles `DCA + mHC` + consenso bayesiano de herramientas `GRPO-LOTO` + cómputo en tiempo de prueba (`TTC`) condicionado por régimen. Logró en `US_2013` media `IC +0,07231 / SR1x +12,021 / SR2x +9,003` y en `US_2015` `+127 %..+525 %` sobre familias previas. **Ablación causal decisiva:** retirar las herramientas (`F5_apex_no_tools`) colapsó `SR2x` a `+0,433` (US) y `-5,254` (CN). A la vez, el `TTC` agresivo en `US_2013` calmado se falsó honestamente -> regla de `TTC` estrictamente con compuerta de régimen/incertidumbre.
- **Ciclo de vida `Wave-6C`:** `WSD+EMA` saltó `US SR2x` de `-1,082 → +12,526`; `JEPA` duplicó `CN SR1x` (`+3,123 → +6,127`) pero degradó US con `tr=80` -> regla permanente `JEPA` solo si `N_train >= 750`; se introdujo `--stop-mode adaptive_learning` (eliminando épocas fijas ciegas).
- **Paradigma Negativo-Consciente (`Wave-6D`, `165/165` archivos reales, tras cerrar fuga intra-eval `#557/#562`):** elevó `SR2x` global de **`+3,687 → +5,962 (+61,7 %)`** y redujo **`MaxDD_2x` `-54,6 %` (`4,806 % → 2,183 %`)**, con **`100 %` de victorias** en `CN_2013` y `US_2015`.
- **Variaciones frontera:** `MultiScaleHolonicPhaseTower` (renormalización compleja Kadanoff `C = R·Ψ`, freno de pánico `0,894 → 0,261`, tras cazar el bug `#558/#566` donde la renormalización unitaria saturaba `R_uni = 1,0`) y `MASSIVE_TOOL_CATALOG_32` (`32` herramientas vectorizadas `8×4` con `0` bucles Python y sesgo DeepSeek-V3).

### Ola 7 (`26 nov.`): Campaña `148` GPU `FP32`, rechazo extremo de ruido (`W7A`), `InterLoop` y auditoría ML4T (`124` ensayos)

([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L136-L144), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L126-L140)):
- **Certificación `N = 6.000` (`Wave-7I`):** `204–427 ms/paso`, `2,14–3,66 GB VRAM`, **`0` host syncs, `0` `cuSOLVER` syncs, `0` NaN**, más kernel `k5_fused_birkhoff_attnres_mix` (`3,66×–3,85×`) y *SelectiveCkpt* (`-45,3 %` activaciones).
- **Rechazo Extremo de Ruido (`Wave-7A`: `CausalOptimalSVShrinkage` + `DualPolarityNoiseDeadzoneLoss`, `24/24` + `10/10` en `2023`):** **`6/6` (`100 %`) victorias de OOS IC** (`F4 +20,3 %` US13 / `+12,6 %` CN13; `F5 +133,3 %` US13 / `+18,8 %` US15); en historia completa `US 2023`, `D3_NP16_W7A_F4` rescató a `F4` **`+339,5 %`** en IC (`+0,00539 → +0,02369`, `SR1x +9,52`, `shDD2x -56,5 %`). En `CN 2023`, la falsación honesta con `D=128, 3ep` fijos mostró que concatenar canales sin `w_churn` subía la rotación (`0,293 → 0,462`) y erosionaba el Sharpe neto bajo el impuesto de timbre chino de `10 bps`.
- **Calibración `Wave-7G v2` (`66` corridas GPU):** curó el parpadeo sin estado del enrutador de v1 con histéresis/EMA -> `F4_arsenal32 v2` ganador universal (`CN IC +16,3 %, SR1x +34,9 %, DD2x -32,6 %`; `US SR1x +13,74, CRPS -29 %`); `F5_apex_arsenal32 v2` recortó `DD2x -72,9 %` en `US_2015`; `F2_holonic_multiscale` quedó `opt-in` por regresión honesta en `US_2015`.
- **Profundidad latente intermedia (`Wave-7F InterLoop`, `40/40`):** `F4_interloop` venció en ambos continentes y **`F5_apex_interloop` fijó récord `US_2013` de `IC = +0,08572` (`+174,7 %`, `SR2x +69,7 %`, `DD2x -46,4 %`)**; `F2/F3_interloop` v1 se falsaron y dispararon la corrección `v2` (`preserve_phase_norm` + `max_loops=1`).
- **Auditoría estadística ML4T (`124` ensayos):** paridad máquina `1,78e-15`, **`CSCV PBO 1× = 0,000–0,029`** y **`DSR 1× = 0,930–1,000`** incluso tras penalizar por los `124` ensayos globales. En datos externos (`Wave-7J`, `40` canales PIT) se cazaron y corrigieron **`3.455` desplazamientos `-1d`** por horario de verano británico (`BST`) en `CNY=X` y mezcla `CN_MAINLAND`/`ASIA_LATE`.

### Ola 8 (`26 nov.`): `Master v8`, Conciencia Computacional (`W8B`), Geometría Gauge (`W8D`) y Frontera RL (`CGWM-CFRL`)

Sellada en **`9a65d48e`** (`66` ficheros, `+62.165/-2.312`, [gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L29,L145-L154)):
- **Cierre Red-Team `#693`:** *SelectiveCkpt* por lista blanca pura (`10/10` arquitecturas, **paridad bit-exacta `0,00e+00`** sin corromper estados episódicos) y freno `stop_mps_if_running`.
- **Conciencia Computacional (`Wave-8B`):** `F5_apex_conscious` logró en `US_2013` **`IC +0,08470`, `SR1x +13,87`, `SR2x +12,53`, `AUM $17,8M (+197 %)`, margen `11,39×`**, pero **se falsó honestamente en `CN_2013` y `US_2015`** por sobre-rotación -> aislado estrictamente a `*_conscious` (rescatando en Ola 11 únicamente su pieza ganadora `PrecisionWeightedPredictiveCoding`).
- **Geometría Gauge de Riemann (`Wave-8D`):** transporte paralelo causal `CausalFisherMetricTransport` (Woodbury exacto `4,15e-14` en `FP64`, invarianza a rotación `90°`): `F4_gauge` venció en `US_2013` (`SR1x/2x +27,9 %/+30,3 %`) y `US_2015` (`SR1x +45,9 %, DD2x -44,6 %`); `F5_apex_gauge` venció en `CN_2013` (`DD2x -26,5 %, AUM $50,0M`) y `US_2015` (`IC +11,8 %, CRPS -14,4 %`).
- **Frontera RL Multi-Paradigma (`Wave-8F`, `84` corridas GPU `FP32`, `10` paradigmas + `4` ablaciones, `10` crisis OOD) e innovación `CGWM-CFRL`:**
  - Combinó `CCCA` (crédito contrafactual) + `AFG-WM` (modelo del mundo geodésico de Fisher adversario) + `DFPMD` (proyección diferenciable exacta en politopo institucional con `gross_floor >= 0,65`) + `OGP-TrustRegion` -> **`0,00 %` violaciones** y **`9/9 PASS` en auditoría anti-trampas**.
  - **Resultados:** en China (`726d` OOS `2021–2023`, `T+1` + `10 bps`) quedó **`#1/10`** en retorno, Sharpe `1×` (`-0,310`), `MaxDD` (`24,27 %`), `CVaR-95`, rotación (`6,67 %/d`), coste (`1,36 bps`) y supervivencia en `10` crisis (`85,81 %`, `p = 0,0000` vs sin `DFPMD`). En EE. UU. (`752d` OOS) batió a `8/9` rivales (`#1/10` coste/CVaR/`3×`, `97,13 %` crisis, `p = 0,0280` vs sin `AFG-WM`), quedando `PPO_SafeLagrange` ligeramente arriba en `Sh1x` (`-0,201` vs `-0,293`, `p = 0,636` no significativo). **Falsación clave:** `Generative_DROFlowPolicy` (BPTT multi-paso a través de ODE RK2) colapsó (`Sh1x -3,733` US, `-2,002` CN, rotación `48,4 %/d`).

### Olas 9 y 10 (`26–27 nov.`): Cobertura equitativa `Master v9`, cura de RAM GB10, Dual-Era `1926–2023` sin corte y QA extrema

Commit **`56450fb6`** y cierre Ola 10 ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L155-L180,L271-L299)):
- **Fin de los desiertos históricos (`Master v9`, `75/75` ataques cerrados):** en EE. UU., balances `10-K` pre-XBRL validados por identidad contable `|A-(L+E)|/A <= 0,12` (error medio `0,198 %`) dispararon `OpFund 2000–2009` de **`0,65 % → 70,94 %`** (global `85,83 %`); en China, `Eastmoney PIT` (`NOTICE_DATE + 1d`) disparó los fundamentales reales **`139×`** de **`0,71 % → 98,86 % → 99,89 %`** en las `810/810` acciones A. En laboratorio pareado GPU (`Wave-9E`, `16` corridas), `US 2023` barrió **`3/3`** girando `SR1x` de negativo a **`+5,18 / +2,77 / +0,83`** (`DD2x -90,6 %`, `F5 IC +174,1 %`).
- **Cura forense del bloqueo de `106 GiB` en GB10 (`Wave-9G`):** aisló la causa exacta (fragmentación CUDA ante `N_t` variable sin VMM + `_iter_dev_sessions` llamando `list(sessions)` = `19,5 GB/worker`). Aplicar CUDA VMM (`expandable_segments:True,garbage_collection_threshold:0.6`), techo `0,45/0,55`, `SelCkpt` bit-exacto y `ZeroCopySessionStore` recortó la RAM de host **`-99,95 %`** (`19,5 GB → 8,33 MiB`).
- **Dual-Era `Master v10` (`2000–2023` Moderno vs `1926–2023` Continuo sin corte en 2000):** `4,32M+` noticias reales en 3 niveles (Gobierno `EPU/EMV/TPU` -> `12` sectores con contagio *Leave-One-Out* -> `8` eventos corporativos), lago multi-resolución `1m..1y` (`10/10` timeframes incl. `1w` `8,79M` filas) y lago del siglo `1926–1999` con empresas excluidas de bolsa (`626,41M` barras `1m` pre-2000).
- **Batería QA extrema:** `44/44` pruebas de datos (`Hypothesis`, oráculos `FP64`, fuzzing, cobertura `91–95 %`), `58/58` sobre los `29/29` modelos oficiales y **AST Mutation Testing (`51/113 → 67/113 → 84/113`, `~95,5 %` no equivalentes, `100 %` de mutantes de fuga temporal `shift(1)->shift(0)` eliminados)**.
- **Auditoría forense contrafactual `§22.8` (`audit_s228_forensic_and_2024_virginity.py`) y virginidad `2024`:** reveló por qué `US2023_D256_F5_ultimate` continuo tenía `RAW_EXACT SR1 = -0,609` pese a marcar récord `RankIC (+0,04318)`: no era falta de señal (`RANK_NORM SR0 +9,982`), sino asimetría derecha (`+6,08`) + concentración del `40,78 %` del peso en el quintil más ilíquido (`ImpCost 20,30 bps`); bajo `LIQ_RANK`, el mismo modelo saltó sin reentrenar a **`SR1 = +3,088 / SR2 = +0,585 / Cap $17,93M`**. Confirmó **`0` filas `>= 2024-01-01`** en `876` ficheros / `788` parquets (`max_epoch_day = 19720`) ([master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L3,L142-L234)).

### Ola 11 (`28 nov.`): Síntesis `SSPG-RS`, `OMNI_5FAM_APEX (#37)`, `K1..K8`, `68/68` vs `12` rivales y prueba `1B` `FP32`

Sustentada en `20` artículos primarios 2024–2026 ([wave11_deep_research_sota_synthesis.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/wave11_deep_research_sota_synthesis.md#L1-L194)) y sellada en los commits `d10923e6..0cfceca2` ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L303-L323)):
- **Módulo Beyond-SOTA `SSPG-RS` (`*_apex_synthesis` en `F1..F5` + `3MEM_M8`):** fusionó únicamente los cinco ganadores probados (`W7A` filtrado espectral -> `W8D` blanqueado Gauge -> `muPC` + memoria rápida *chunked* `LaCT / MIRAS-Yaad` con pérdida Huber que impide memorizar colas extremas -> `InterLoop v2+` estilo Huginn/CompleteP/Ouro con `6` iteraciones Sinkhorn y TBPTT -> puerta conformal `SCRC/CA-OCRC` con `gross_floor >= 0,65`).
- **`F2_holonic_apex`:** corrigió `4` defectos matemáticos exactos detectados al auditar `holonic_multiscale_holographic_sota.py` (desajuste de marco de coordenadas fase-galaxia -> transporte inverso unitario `idio_eff * Psi_galaxy`; deriva de norma -> `preserve_phase_norm` acotado `[0,70; 1,42]`; truncamiento de cuadratura imaginaria `Im(<z, Psi>)`; y parámetro muerto `cell_amp_raw` previo a `_unit_phasor`), logrando recuperar **`+9,41` puntos de Sharpe** en CN (`-8,526 → +0,882`) cuando `F2_apex_synthesis` (SSPG-RS real) rompió la fase compleja ([master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L235-L263)).
- **Modelo `#37 MARS_TITAN_OMNI_5FAM_APEX` + `ClosedLoopNoiseCoupledDualHead` + `Complete(d)P` + `CGWM-CFRL v2 (SafeFQL + Q-Chunking)`:** cerró **`68/68`** corridas reales GPU frente a **`12` rivales SOTA externos** (`Zero`, `Ridge`, `Boosting`, `DLinear`, `LSTM`, `GRU`, `CompactTransformer`, `MASTER`, `iTransformer`, `PatchTST`, `TimeMixer`, `MambaStock`; `0` NaN; Track C bootstrap `CI95: 96 WIN / 198 TIE / 58 LOSS`, punto `210 WIN / 141 LOSS`), superando a los 4 nuevos rivales 2023–2025 en `Rank IC` US (`OMNI +0,03080` vs `MambaStock +0,02794`, `TimeMixer +0,02649`, `PatchTST +0,02645`, `iTransformer +0,02270`) y liderando clasificación (`56` NPZ: `F1` CN `Prec@10% 55,67 %, F1 0,5213`; `F3` US `Prec@10% 51,70 %, F1 0,5150`).
- **Kernels bare-metal `K1..K8` (`nsys 2025.3.2`, `202/202` tests):** corrección `nsys` de *autotune* ante `N_t` variable (**`~185×`** en bucle diario), `K5` (`2,59×–10,51×`), `K6` RMSNorm (`2,14×–15,22×`, `100 %` cobertura en `mmarrs`, luego `26,74×` en GB10), `K7` Residual+RMSNorm (`2,96×–4,27×`), `K8` Cautious-AdamW (`11,11×–13,25×`, rollback bit-exacto) y prueba viva en GPU de **`503,7M` (`10,15 GB` VRAM)** y **`1.007,1M (1B)` (`20,21 GB` VRAM)** en `FP32` estricto con `0` NaN.

---

## 4. Consolidación de las 5 Familias, `3MEM`, `OMNI` y nacimiento de `V12.5 / V12.6 / V12.7` (`29 noviembre 2026`)

Tras cerrar los `73` IDs de la auditoría Astra (`astra_audit_closure_matrix_v11.md`) y completar la campaña DGX de **`10,17 h`** (`§22.12`, `550M / 1,10B` + `F3/F5/OMNI` en `100 %` sesiones donde el post-entrenamiento alineado disparó `F5 CN SR1x +1,068 → +3,753`, `OMNI CN -0,467 → +2,950` y `US 550M -1,784 → +2,932` bajando `SessMAE` a `0,013615`, `-7,46 %` vs `Zero` E2, [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L190-L214)), el **29 de noviembre de 2026** nacieron las arquitecturas **`V12.5`**, **`V12.6`** y **`V12.7`** (commits `6021e376` → `8ef9d9e3`) para atacar tres preguntas científicas que las familias `F1..F5` dejaban abiertas:

1. **Base Pareto `V12` (`6021e376`, `13:50 CET`):** introdujo la cascada `FactorGCL/FinMamba`, `DecomposedFactorAlphaHead`, pérdidas multi-objetivo (`Soft-MCC`, `Macro-F1`, `LambdaRankIC`, `FAMO`) y el alineador conformal causal de Pareto (`pareto_conformal_alignment_v12.py`, refinado en `f305a4b6` con rodilla asimétrica de Mehler `[-0,30s, +0,55s]`).
2. **Nacimiento de `V12.5` (`970eefd6`, `20b4ff86`, `2fccee3f`, `14:16–15:43 CET`):** diseñada para escalado masivo `17M → 135M → 1,1B → 4B` en `FP32` estricto mediante **Sparse MoE con enrutamiento libre de pérdida auxiliar estilo DeepSeek**, **bucles simplécticos Störmer–Verlet** (que preservan exactamente el volumen en fase `det J = 1` sin disipación ni explosión geométrica), **contracción Bayesiana Empírica `Student-t` de Fisher**, pre-entrenamiento autosupervisado **`MC-JEPA + FactorGCL`** y optimizador **`FactoredCautiousAdamWFP32`** con `CompleteP` (`scalable_moe_loop_mcjepa_v12.py`). *(En `2fccee3f` se cazó un bug crucial: el sesgo aux-free del MoE no debe mutar durante la recomputación de `grad_ckpt`.)*
3. **Nacimiento de `V12.6` (`db084030`, `15:34 CET`):** **`OrthogonalDualPathSymplecticNet`** (`dual_path_orthogonal_symplectic_v12_6.py`), arquitectura de doble vía ortogonal simpléctica con memoria multiescala por activo, nacida junto al **auditor maestro de `42` métricas y `9` pruebas de robustez** (`master_38metrics_robustness_audit_v12.py`) y la arena real `FM-8 Crypto 24/7`.
4. **Nacimiento de `V12.7` (`8ef9d9e3`, `16:21 CET`):** **`Decision-Focused Learning (DFL)` de Sharpe neto y rotación diferenciables** (`dfl_net_sharpe_loss_v12_7.py` + `run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py`), creada específicamente como **Brazo B falsable** para contrastar si entrenar *end-to-end* el Sharpe neto con costes en ventanas cronológicas supera al paradigma desacoplado `PRE + POST` causal.

```mermaid
flowchart LR
    BASE["Titans-MAC + MARS-TITAN (Fase Inicial)"]
    F1["F1 titans_original (F1_apex_synthesis: SSPG-RS + CautiousOrtho + FisherSoup)"]
    F2["F2 holographic_brain (F2_holonic_apex: 4 escalas Kadanoff + transporte unitario)"]
    F3["F3 mmarrs_titan (F3_apex_synthesis: DiffFactorAttn + mHC Birkhoff + MoE + PC-TRM)"]
    F4["F4 titans_cognitive_core (F4_apex_synthesis: Arsenal-32 + GRPO-LOTO + Gauge, AGC=excl)"]
    F5["F5 apex_agentic (F5_apex_synthesis: 3MEM + Holonic + MoE + Arsenal + W7A + TTC)"]
    M3["3MEM (M5/M7/M8_apex_synthesis: Fast/Episodic/Slow ortogonal + Yaad Huber)"]
    OMNI["#37 MARS_TITAN_OMNI_5FAM_APEX (Gran sintesis unificada 5 familias)"]
    V12B["Base V12 Pareto (FactorGCL + DecomposedHead + FAMO + Pareto Conformal)"]
    V125["V12.5 (Sparse MoE DeepSeek + Bucles Simplecticos det J=1 + Fisher EB + MC-JEPA)"]
    V126["V12.6 (DualPath Ortogonal Simplectico + memoria multiescala por activo)"]
    V127["V12.7 (DFL Sharpe Neto y Rotacion diferenciables end-to-end)"]

    BASE --> F1
    BASE --> F2
    BASE --> F3
    BASE --> F4
    BASE --> M3
    F1 --> F5
    F2 --> F5
    F3 --> F5
    F4 --> F5
    M3 --> F5
    F1 --> OMNI
    F2 --> OMNI
    F3 --> OMNI
    F4 --> OMNI
    F5 --> OMNI
    M3 --> OMNI
    M3 --> V12B
    F3 --> V12B
    V12B --> V125
    V12B --> V126
    V125 --> V127
```

---

## 5. Innovaciones por subsistema y su impacto medible más allá del Sharpe/IC (`Olas 1–11 + V12`)

```mermaid
flowchart LR
    S1["IEEE FP32 estricto + tl.constexpr + Störmer-Verlet det J=1"] --> R1["Estabilidad numerica: error 1,04e-6 vs 16.494x BF16; 0 NaN en 68/68 + 1B params"]
    S2["PeriodicASAM + mHC Birkhoff + CautiousOrthoGrad + Complete(d)P"] --> R2["Salud gradiente/rango: cond -74%, rompe lCKA 0,999, corrige 16x sub-WD en D=2048"]
    S3["Wave-6D Neg-Aware + Wave-7A SV Shrinkage + Pareto Conformal"] --> R3["Calibracion y riesgo: ECE -27%..-55%, MaxDD2x -54,6% a -89,0%, cov90 ~0,90"]
    S4["3MEM ortogonal + MIRAS-Yaad Huber + F2_holonic_apex unitario"] --> R4["Fidelidad memoria: cos_fs 0,95->0,61, 9x sinergia, +9,41 pts SR en F2 CN"]
    S5["Master v9/v10 PIT + AST Mutation 84/113 + sello <2024"] --> R5["Inmunidad fugas: 100% mutantes shift(1)->shift(0) muertos, 0 filas 2024 en 876 ficheros"]
    S6["Blackwell Triton K1..K8 + CUDA VMM + ZeroCopySessionStore"] --> R6["Eficiencia GPU/VRAM: nsys ~185x, K6 26,7x, K8 13,2x, RAM host -99,95% (19,5GB->8,3MB)"]
```

| Subsistema | Innovaciones principales (`Olas 1–11 + V12`) | Mejora del sistema (más allá del Sharpe/IC) | Evidencia cuantitativa primaria |
| :--- | :--- | :--- | :--- |
| **Precisión y geometría numérica** | `IEEE FP32` (`allow_tf32=False`), `tl.constexpr`, transporte unitario `F2_holonic_apex`, bucles simplécticos Störmer–Verlet (`det J=1`) | Estabilidad numérica y conservación de norma | Error `1,04e-6` (evita `16.494×` BF16 y `1.741×` TF32); `0` NaN en `68/68` Wave-11 y modelos `503,7M/1,007B`; paridad `FP64` `1e-15` en kernels ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L40,L321)). |
| **Optimización y escalado** | `PeriodicASAM`, `mHC Birkhoff` (`6` iters Sinkhorn), `CautiousOrthoGrad`, `Complete(d)P`, `FactoredCautiousAdamWFP32` | Salud de gradientes, curvatura del Hessiano y transferencia en anchura | `cond -74 %`, `λ1 -40 %..-79 %`, `row_err = 2,38e-7`, `muP` evita colapso `SP` en `D=256`, `Complete(d)P` corrige `16×` sub-regularización en `D=2048` ([wave11_deep_research_sota_synthesis.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/wave11_deep_research_sota_synthesis.md#L144-L150)). |
| **Calibración y control de riesgo** | `F7-b`, `Wave-6D` Negativo-Consciente, `W7A` filtrado espectral, `SCRC/CA-OCRC`, `DFPMD` con `gross_floor >= 0,65`, `LIQ_RANK` | Calibración (`ECE`, `CRPS`, `cov_90`), control de cola y `0 %` violaciones | `MaxDD2x -54,6 %` en `165/165`; `CRPS -47 %..-55 %`; `ECE -27 %..-55 %`; **`0,00 %` violaciones** y `9/9 PASS` anti-hacking en `CGWM-CFRL`; `LIQ_RANK` sube capacidad `28–40×` (`$17,9M`) ([master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L3,L294)). |
| **Memoria causal multiescala** | `3MEM` (`Fast/Med/Slow` + `w_mem_ortho`), `LaCT / MIRAS-Yaad` Huber acoplado a precisión `muPC`, `F2_holonic_apex` | Fidelidad de memoria y prevención de envenenamiento por colas | `cos_fs 0,95 → 0,61`, sinergia `9×`, `0,0` diff causal ante mutación futura y `0,0` paridad `online == batch`; `F2_holonic_apex` recupera `+9,41` pts en CN ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L108,L312)). |
| **Datos PIT y QA adversaria** | `Master v9/v10` Dual-Era (`1926–2023`), noticias 3 niveles, `Hypothesis` + oráculos `FP64` + AST Mutation Testing | Inmunidad a fugas `< 2024` y ausencia de sesgo de supervivencia | `CN` fundamentales `0,71 % → 99,89 %`; `US 2000–09` `0,65 % → 70,94 %`; `100 %` mutantes `shift(1)->shift(0)` eliminados (`84/113`); `0` filas `>= 2024` en `876` ficheros ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L169-L178,L295)). |
| **Sistemas *bare-metal* GPU** | Kernels Triton `K1..K8`, arreglo `nsys` `N_t` variable, CUDA VMM `expandable_segments`, `SelCkpt` lista blanca, `ZeroCopySessionStore` | Throughput GPU y eficiencia de VRAM/RAM unificada | `~185×` bucle diario `N_t` variable; `K6 26,74×` (`-36,4 %` VRAM); `K8 6,43×–13,25×` (`-62,9 %` VRAM); `ZeroCopy` `-99,95 %` host RAM (`19,5 GB → 8,33 MiB`); `0` syncs en `N=6.000` ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L148,L194)). |

---

## 6. Cementerio maestro de hipótesis falsadas y bugs reales (`Olas 1–11`)

| Hipótesis / Intento | Qué falló | Causa raíz verificada | Solución / Evidencia primaria |
| :--- | :--- | :--- | :--- |
| **Precisión reducida `BF16` / `TF32` / `FP16`** | Error numérico `16.494×` (`BF16`) y `1.741×` (`TF32`); `NaN` en `linalg.solve` y máscaras `-1e6` en `FP16`. | Señal financiera diaria minúscula con curtosis `175,3` y operaciones lineales sensibles al rango de mantisa. | Política obligatoria **`IEEE FP32` estricto (`allow_tf32=False`)** + `tl.constexpr` en Triton ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L40), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L74)). |
| **`DynamicTanh` (CVPR 2025), `ScheduleFreeMuon` por defecto y `K >= 4` bucles** | `DyT` cayó `-121 bps` (`F1`) / `-32 bps` (`F3`); `Muon` falló `6/6` (`-42..-320 bps`); `K=4` cayó a `+0,0456` vs `+0,0639` (`K=2..3`). | `DyT` aplasta colas `> 5σ`; `Muon` sub-escala RMS `0,2×`; `K >= 4` acumula sobre-iteración (ley en U invertida). | Descartados por defecto; usar `RMSNorm`, `AdamW` + `CautiousOrthoGrad` y tope `total_loops <= 3` ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L89-L102,L222-L226)). |
| **`AGC` y `DeepCrossAttention (D2)` en `F4`** | `AGC` rompió sinergia (`syn_ABC = -0,0304`); `D2_dca` colapsó `3/3` (`NC3 → 0,05–0,09`). | Doble enrutamiento dinámico e interferencia de recorte adaptativo sobre `ToolRouter` de `F4`. | Permanentemente desactivados en `F4` (`agc_mode="exclude_f4"`, `DCA=OFF` en `F4`) ([master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L68,L102)). |
| **Neurociencia completa (`Wave-8B *_conscious`) en CN/US15 y `F2_apex_synthesis`** | `F5_apex_conscious` regresó en `CN_2013` y `US_2015` (`TO 0,449 vs 0,290`); `F2_apex_synthesis` cayó a `-6,45` SR. | Módulos `GWT/Phi-ID/TRN` sobreajustaron ventanas cortas ruidosas; `SSPG-RS` real rompió la geometría de fase compleja de `F2`. | `*_conscious` aislado como variante `opt-in`; en `F2` sustituido por **`F2_holonic_apex`** con transporte unitario (`+9,41` pts en CN) ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L142,L175)). |
| **RL sin suelo bruto (`cash-hiding`) y `Generative_DROFlowPolicy` (ODE BPTT)** | Políticas `agy2` se escondieron en liquidez (`gross = 0,08`); `DROFlow` colapsó (`Sh1x -3,733` US, `-2,002` CN, `TO 48,4 %/d`). | Sin restricción dura de exposición, no operar minimiza riesgo; retropropagar por RK2 multi-paso sin `DFPMD` es inestable. | Bloqueo duro `gross_floor >= 0,65` + `DFPMD` + actor `SafeFQL` en un solo paso (`CGWM-CFRL v2`, `0 %` violaciones) ([wave11_deep_research_sota_synthesis.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/wave11_deep_research_sota_synthesis.md#L164,L173)). |
| **Bugs críticos de datos/sistemas (`DMA race`, `Almgren z-score`, `BST CNY=X`, `106 GiB GB10`, `grad_ckpt` en MoE)** | Corrupción silenciosa de búfer fijado, impacto negativo en Almgren–Chriss, `3.455` fechas `-1d` en `CNY=X`, congelación `106 GiB` en GB10, mutación doble de sesgo MoE. | `wait_stream` no frena CPU; volatilidad z-scoreada; zona horaria BST; fragmentación CUDA sin VMM + `list(sessions)`; recomputación de `grad_ckpt`. | `torch.cuda.Event` por ranura + `record_stream`, unidades físicas estrictas, `ZoneInfo`, VMM + `ZeroCopy`, y guarda de pureza en `2fccee3f` ([gemini_complete_research_memory_waves_1_to_10.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/gemini_complete_research_memory_waves_1_to_10.md#L200-L218), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L70-L75)). |

---

## 7. No resuelto / Incertidumbre (al cierre de la Ola 11 y nacimiento de `V12`)

- **Sesgo de ventana corta en parte de las Olas 1–10 y falta de ejecución inicial en `V12.7`:** muchas comparaciones de Olas 1–8 se realizaron en ventanas `2013/2015` o cortes parciales de `2.100` sesiones antes de descubrirse ese recorte en `§22.13` (29 nov. noche); además, `V12.7` (`8ef9d9e3`) nació al cierre del 29 nov. sin haber entrenado aún sobre el panel histórico completo (resuelto inmediatamente en `v13`/`v14`, detallado en [03_campana_v13_v14_diagnosticos_parches_y_hoja_de_ruta.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/tfm_entregable_3/00_linea_temporal_investigacion_paso_a_paso/03_campana_v13_v14_diagnosticos_parches_y_hoja_de_ruta.md)).
- **Cuestiones empíricas abiertas en Ola 11 ([wave11_deep_research_sota_synthesis.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/wave11_deep_research_sota_synthesis.md#L189-L194)):** (1) si en profundidades bajas (`L = 2..6`, `K <= 3`) domina `CompleteP (alpha = 1,0)` o `Complete(d)P (alpha = 0,5 + QK-Norm)`; (2) calibración óptima por continente del parámetro Huber `delta` en `Yaad` frente a `Moneta`; (3) escalado óptimo `D*` en la historia secular no estacionaria `1926–2023`; y (4) umbral epistémico `u_epi` para abortar *chunks* `Q-Chunking` en *flash crashes*.
- **Rendimiento de `500M`/`1B` a pocas épocas y `PatchTST` en CN:** en `68/68` de Ola 11, los modelos `500M`/`1B` demostraron viabilidad `FP32` sin `NaN` pero aún con `IC` inferior a modelos compactos en corridas cortas, y `PatchTST` lideró `SR2x` en CN a `3` épocas fijas (`+1,638`), confirmando la necesidad de entrenamiento adaptativo completo sobre el dataset canónico `v14`.

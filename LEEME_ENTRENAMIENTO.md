# LÉEME DE ENTRENAMIENTO — MARS-TITAN V15 (Guía Maestra Completa)

Guía práctica, paso a paso y **sin jergas oscuras**, para lanzar entrenamientos de máxima calidad y cero errores de las **5 familias de modelos (`F1`, `F2`, `F3`, `F4`, `F5`)** de **MARS-TITAN V15** en precisión exacta **`IEEE-754 FP32/FP64`** (cero `BF16`/`FP16`/`FP8`/`TF32`, cero `.ftz`, cero atajos y sello estricto `Mode A < 2024-01-01` manteniendo `2024+` `100 %` sellado).

Soporta de forma nativa **exclusivamente arquitectura NVIDIA Blackwell** en flujo de dos etapas (toda generación anterior queda retirada del repositorio):
- **Etapa 1 — Laboratorio Local: NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB` GDDR7 / techo empírico WDDM2 `C_alloc = 5.400 MiB`, `K <= 4` `CUDAGraph`)** para depuración, pruebas de regresión GPU, certificación `17/17` Triton cero-`.ftz`, validación de campañas `US + CN` con perfil `rtx5050_8g` y empaquetado *Local-to-Definitive*.
- **Etapa 2 — Producción Google Cloud G4: `g4-standard-48` (`1× 96 GiB`, perfil `g4_pro6000_96g`) y `g4-standard-96` (`2× 192 GiB`, perfil `g4_2x_pro6000_192g`) con NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, `188` SMs/GPU, `84 GiB` útiles/GPU, `120 TFLOPS`)** para campañas completas `5/5`, `shard_workers` o `DDP/ZeRO-2` real multi-GPU, relevo atómico `_SYNC_OK.json` post-sync y escala `500M / 1B / 4B`.
- **Contingencia opcional de gran escala: Google Cloud A4 con NVIDIA HGX B200 (`sm_100`, `180 GiB` HBM3e / `160 GiB` útiles)** para `4B` residente en `1× GPU` sin *offload* a host.
- **Referencia histórica Olas 1–5: Estación local NVIDIA DGX Spark (`GB10`, `sm_121`, memoria unificada `<= 117,0 GiB`, *offload* a CPU bloqueado *fail-closed*)**.

---

## 1. Regla de Oro Antes de Entrenar

1. **Precisión exacta siempre (`--precision fp32_strict`):** todos los pesos, gradientes y estados se entrenan en `FP32` puro con acumulaciones internas críticas en `FP64` (`allow_tf32=False`, `PTX .ftz.f32=0`).
2. **Tamaño automático por dataset (`--v15-auto-hpo-sizing`):** en producción **no fijes a mano** `500M`, `1B` o `4B`; deja que el dimensionador calcule la anchura (`D`), profundidad (`L`), ritmo de aprendizaje (`muP/Complete(d)P`) y regularización exactos a partir del tamaño real de **`DS1` (`1926–2023`)** o **`DS2` (`2000–2023`)**.
3. **Frontera causal intocable (`Mode B 2024+` SELLADO):** ningún entrenamiento, preentrenamiento `JEPA`, búsqueda HPO ni post-entrenamiento `SFT/RL` puede leer datos `>= 2024-01-01`; el código falla de forma cerrada (*fail-closed*) si falta `day_int` o si detecta fechas `>= 2024`.

---

## 2. Las 5 Familias Canónicas (`F1..F5`) y Qué Variante Activar en Cada Una

| Familia | ID de campeón | Especialidad arquitectónica | Opciones recomendadas en producción |
|---|---|---|---|
| **F1** | `F1_super_champ` | **Titans MAC + Memoria 3-Niveles** (memoria rápida/media/lenta para régimen prolongado) | `--v15-native-mode --v15-frontier-all --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5` |
| **F2** | `F2_super_champ` | **Holonic SSM + Hipergrafo en `SO(2)` real** (ciclos, fase y ondas de mercado sin `complex*`) | Igual que `F1` (**sin** `--v15-expert-tied-loop`, para preservar su geometría simpléctica `SO(2)`) |
| **F3** | `F3_super_champ` | **Looped Transformer + `CKS-MoE` + `KM-FPR` + `SAC-DCA`** (razonamiento iterativo multi-vuelta contra el muro de datos) | Igual que `F1` **+ `--v15-expert-tied-loop --v15-etblom-passes 2`** (defecto canónico del paper `2` pasadas sobre la mitad de autocodificación `L//2`, `-48,3 %` pesos VRAM, `+0,14 %` parámetros extra; añade `--v15-etblom-passes 3` para probar `3` pasadas con `-65,1 %` pesos VRAM y **`-18,0 %` menos `val_mse` / `+16,8 %` más `RankIC`** a 30 épocas) |
| **F4** | `F4_super_champ` | **Liquid Neural ODE + Arsenal de 32 Herramientas** (`ISO-mHC` + `OPTI-LOTO`) | Igual que `F1` (**sin** `--v15-expert-tied-loop`; protege su dinámica ODE continua y routers) |
| **F5** | `F5_super_champ` | **Tabular & Agentic Apex (`CAT-TabM` + `Trust-TTC`)** — única familia autorizada para `RL` de ejecución completo | Igual que `F1` **+ `--v15-expert-tied-loop`** **+ `--v15-posttrain-sft-rl --v15-posttrain-mode sft_rl`** (activable o desactivable a voluntad) |

---

## 3. Mapa Completo de Todas las Opciones Entrenables (Activables y Desactivables)

Todas las mejoras de frontera tienen valor por defecto `False` / `off` (garantizando **`0.000e+00`** de diferencia cuando están apagadas) y se pueden encender o apagar de forma independiente:

### A. Núcleo V15 y Aprendizaje Exacto
- `--precision fp32_strict` — Fuerza `IEEE FP32/FP64` exacto (obligatorio).
- `--v15-native-mode` / `--no-v15-native-mode` — Activa neutralización de factores, `FE-2` causal, `CQ-TWC` (calibración coherente de cuantiles sin sobreconfianza), `GP-STF` (cartera Riccati con recorte de rotación `-77 %`), `SN-TeleLoss` y regularización dividida `AdamC`/`Muon-SW`.
- `--v15-denoise-v2` — Purificación causal de ruido en 6 etapas por cohorte `FM-8` (`Tukey -> MODWT -> Joseph Kalman -> RMT-RIE -> JS -> KKT`).
- `--v15-wave3-arch` — Órganos matemáticos propios de Ola 3 por familia (`PHDM-TTT`, `SO(2)`, `KM-FPR`/`SAC-DCA`, `ISO-mHC`, `CAT-TabM`).
- `--optimizer-mode muon_fp32_cwd` — Optimizador `Muon` puro en `FP32` (Polar Express Triton + `CWD`), más `--use-wsd-bema-tail` (calentamiento-meseta-enfriamiento `1-sqrt` + media exponencial `BEMA` con `+0 B` extra en evaluación).
- `--loss-balancer-mode famo --dfl-pcgrad-kappa 0.5` — Equilibrio convexo seguro por escala (`FinanceFAMO`, elimina inanición `75:1` de `RankIC`) unido analíticamente con proyección anti-conflicto `PCGrad` (`-33 %` pasadas `autograd`).

### B. Los 4 Pilares de Frontera + Variante `ET-BLoM`
- **Pilar 1 (Inteligencia `Tier-B` + Preentrenamiento `JEPA`):**
  - `--v15-tierb-intelligence` / `--no-v15-tierb-intelligence` — Enchufa el órgano unificado `V15TierBIntelligenceOrgan` (purificador causal, grafo económico dinámico transversal por cohorte `FM-8`, árboles diferenciables `Entmax-1.5`, `OrthogonalRegimeMoERouter` y cabeza ortogonal de deriva `OrthogonalFM8DriftHead` con invarianza `0-ULP` en `RankIC`).
  - `--v15-jepa-world-warmstart` / `--no-v15-jepa-world-warmstart` + `--v15-jepa-warmstart-epochs 2` — Preentrenamiento auto-supervisado de física del mercado (`Mode A < 2024` estricto) antes de la época 0.
- **Pilar 2 (Post-entrenamiento `SFT + RL` multi-semana en `WorldStepperV3` — 100 % activable o desactivable):**
  - `--v15-posttrain-sft-rl` / `--no-v15-posttrain-sft-rl` — Enciende o apaga completamente el post-entrenamiento (`False` = `0.000e+00` de efecto).
  - `--v15-posttrain-mode {off,sft,rl,sft_rl}` — Permite elegir solo `SFT` (`DifferentiableKKT + CAGrad`), solo `RL` multi-semana en `WorldStepperV3` (`DrGRPO` leyendo el NAV real de `WorldStepReceipt`), o ambos (`sft_rl`) con compuerta independiente *fail-closed* sobre cola de entrenamiento (si no mejora, revierte automáticamente). Por política canónica de Etapa 4, cuando se lanza sobre `--champions ALL` en modo `sft_rl`, el entrenador aplica automáticamente `SFT` a `F1..F4` y `SFT + RL` completo exclusivamente a `F5`.
  - `--v15-posttrain-rl-episodes 8` — Número de episodios multi-semana de refuerzo.
- **Pilar 3 (Ruta Rápida Blackwell `IEEE FP32/FP64`):**
  - `--v15-blackwell-fastpath` / `--no-v15-blackwell-fastpath` — Activa precarga asíncrona en doble búfer (`AsyncDoubleBufferedSessionPrefetcher`, con *pinning* automático en GPUs discretas Blackwell `sm_120`/`sm_100` y desactivado en memoria unificada `sm_121`), `StrictIEEEFP32CUDAGraphRunner` en evaluación estática y núcleos Triton `FP64` (`CS-ZScore+Kurtosis 2,04×`, `Schulz 62,93×`, `KM-RMSNorm 4,61×`, todos con `PTX .ftz.f32=0`).
- **Pilar 5 (Auto-dimensionado por Dataset `DS1`/`DS2` + HPO):**
  - `--v15-auto-hpo-sizing` / `--no-v15-auto-hpo-sizing` — Calcula automáticamente capacidad óptima, `base_lr`, `weight_decay`, `readout_lr_floor`, `readout_weight_decay` y candidatos `HEBO` antes de construir el modelo.
  - `--v15-dataset-world {ds1,ds2,dual}` — Selecciona si el dimensionado se ajusta a `DS1` (`1926+`), `DS2` (`2000+`) o `dual` (`DS1+DS2`).
- **Atajo combinado:** `--v15-frontier-all` activa Pilares `1 + 3 + 5` de golpe dejando el **Pilar 2 (`--v15-posttrain-sft-rl`)** y **`ET-BLoM` (`--v15-expert-tied-loop`)** independientemente activables o desactivables.
- **Variante `ET-BLoM` (Bucle de Mitad de Autocodificación Dinámica `L//2` con Expertos y `QKV` Compartidos para `F3` y `F5`):**
  - `--v15-expert-tied-loop` / `--no-v15-expert-tied-loop` — Activa `ExpertTiedBlockLoopOrgan` tomando automáticamente la **primera mitad de autocodificación** del modelo (`resolve_etblom_intermediate_layers(L) = max(2, L // 2)` desde `auto_hpo_plan.recommended_depth` o `--backbone-layers`, válido para cualquier profundidad de `0` a `128+` sin errores) + desacoplamiento por vuelta en `LoopedCrossAssetTransformer` y `_F3LoopedDCAAdapter`. Comparte los bancos pesados de expertos enrutados (`SGEMM` fusionado) y proyecciones `Q/K/V/Out` mientras mantiene independientes por vuelta los *landmarks* de atención `FM-8` (`0-sync`, capturable en `CUDAGraph`, aislado contra `NaN`), routers `Aux-Loss-Free`, normas `RMSNorm`, anclajes de entrada (`pass_input_anchor_gates`), lectura adaptativa multi-pasada (`pass_agg_logits`), contracción de Banach por fila ($q = 0,85$) y transición Triton `KM-RMSNorm` `4,61×` en `FP64`.
  - `--v15-etblom-passes {2,3}` — Elige el número de pasadas sobre la mitad de autocodificación: **`2` (defecto canónico fiel al paper: `-48,3 %` pesos VRAM, `+0,14 %` parámetros extra a `D=512`, `390,8 MiB` pico VRAM)** o **`3` (modo extendido de prueba: `-65,1 %` pesos VRAM, `+0,28 %` parámetros extra a `D=512`, `-18,0 %` menos `val_mse` y `+16,8 %` más `RankIC` a 30 épocas frente a duplicar capas)**.

### C. Observabilidad Extrema, Perfilado de `3` Modos y Control de Épocas
- `--v15-trace-observability --v15-trace-flush-every 16` — Activa `V15ZeroSyncTraceHub` (máscara de fallos 16-bit sin sincronizaciones, auditoría de `NaN`/cruces de cuantiles y trazas de dominancia de gradiente).
- `--profiler-mode {off,lightweight,extreme}` (en el lanzador unificado `scripts/launch_v15_blackwell_gcp_dgx_autosize.sh` y en `scripts/profile_extreme_blackwell.py`) — Perfilador por función `ExtremeFunctionProfiler` (`src/mars_titan/profiling/extreme_function_profiler.py`): **`off`** (`0-ULP` exacto), **`lightweight`** (rangos NVTX + eventos CUDA diferidos capturables en `CUDAGraph`) y **`extreme`** (métricas por función/submódulo en los `9` subsistemas, `HiddenSyncGuard` + escáner AST, detección del primer origen de `NaN`/`Inf`, guardia `PrecisionViolationError` y sello `ModeBSealViolationError`). El lanzador valida por AST los argumentos del entrenador objetivo y falla cerrado (`UnsupportedTrainerFlagError`) si el script no declara `--profiler-mode`.
- `--stop-mode adaptive_learning --min-epochs 30 --max-epochs 60 --patience 6 --warmdown-epochs 5` — Para entrenamientos largos de producción (`>30` / `>50` épocas con parada inteligente anti-sobreajuste y enfriamiento `WSD`).
- `--stop-mode fixed --epochs 55` — Para campañas fijas exactas de `55` épocas en todas las familias.

### D. Interruptores Arquitectónicos Verificados por Familia (`F1..F5`), Horizontes `O20 != O2O` y Simulador `ow_impact_mode = 1`
Todas las mejoras recientes se activan de forma independiente manteniendo paridad **`0-ULP`** y compatibilidad `strict=True` de *checkpoints* cuando permanecen en su valor por defecto:
- **`F1` (`src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py`):** `use_f1_semigroup_clock=False` (reloj continuo en semigrupo $\alpha = -\operatorname{expm1}(-\lambda A_t)$ + proyección en bola euclídea sobre `B_fast/B_med/B_slow`) y ortogonalidad espectral cuadrática (`P0-8`).
- **`F2` (`src/mars_titan/models/mmarrs/neuro_brain_sota.py`):** `use_f2_damped_so2_chord=False` (`DampedSO2ChordCell` en `FP64` con `||h_t||_2 <= 1`, `0` parámetros extra, inmunidad `0*NaN` y aislamiento `FM-8` `0-ULP` + `0` syncs en `t=0` y `step_matured`).
- **`F3` (`src/mars_titan/models/mmarrs/mor_loom_pc.py`):** `use_f3_stress_abstention=False` (cabeza de abstención de `129` parámetros sin alterar `alpha`/`quantiles`), `eval_graph_1` `0`-sync (`28,13×`/`32,90×` en `RTX 5050`) y `--v15-expert-tied-loop` (`ET-BLoM`, preservado también en `OMNI_5FAM`).
- **`F4` (`src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py` + `cognitive_core.py`):** `use_causal_mad_tool_norm=False` (auditoría forense `T01..T32`), contrato explícito `NamedMarketFeatureBundle` (`T05/T08/T10/T12/T24/T29/T31` con normalización temporal causal de macro `T29`) y `use_f4_continuous_liquid_ode=False` (`LiquidNeuralODECore`, integrador A-estable Cox-Matthews ETD4RK de `4` etapas con norma logarítmica euclídea $\mu_2(J_f) \le -\gamma_{\min} < 0$).
- **`F5` (`src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py`):** `use_f5_tabm_mini_head=False` (`_F5TabMMiniHead` `< 8K` parámetros con `tabm_epistemic_std` gratuita en `FP64` y ancla DDP `0-NaN`).
- **Multi-horizonte y simulación libre de arbitraje:** escalado único $\sqrt{h}$ (`legacy_double_sqrt_vol_env=False` en `carbon_verified_winners.py` y `granular_heads.py`, `0-ULP` en `h=1`), registro canónico `CANONICAL_HORIZON_REGISTRY` (`src/mars_titan/v15/canonical_horizons_and_first_passage.py`, `18` horizontes con rechazo *fail-closed* de `O20 <-> O2O` + `FirstPassageHazardHead` $u_j + d_j + s_j = 1$), adaptador `PerStockInstantForecastAdapter` (`src/mars_titan/v15/per_stock_instant_forecast.py`, `enabled=False` `0-ULP`) y simulador `C++20` `WorldStepperV3SoA` con **`ow_impact_mode = 1`** (`V15_OW_IMPACT_LINEAR_GATHERAL` en `native/src/v15_world_sim_core.cpp`, manteniendo `ow_impact_mode = 0` `0`-bit solo para reproducción histórica congelada).

---

## 4. Flujos Operativos de 1 Comando por Nivel de Hardware (100 % NVIDIA Blackwell)

> **Estado verificado (Commit `#5` `23443003` · Consolidación Completa Ola 5):** **`56` módulos V15 promovidos con doble certificación `2/2` (`Olas 3J–5E`)**, **`6.506` pruebas pasadas con `0` fallos y `0` errores** (`make check`), **`381/381` módulos importables**, **`18/18` módulos Triton cero-`.ftz`** (`Wave 3K-Triton` validado en silicio `sm_120`: `SIGReg 1,63e-11`, `0 B` derrames), **`6/6` suites CTest C++20**, **`3/3` pruebas Z3**, **`17/17` comprobaciones matemáticas externas**, **`0` CVEs abiertos** (`240` paquetes), cargador real multi-mercado **`US + CN + CRYPTO`** + purificador `.v15b` Active-CSR (`0,0081 s` en `N = 15.300`), y cosecha completa **`20/20` `Wave 3J` (`D = 128 Top-512`) + `10/10` `Wave 3G + 3H + VolStd` (`L//2 = 2` vs. `3`)** en `RTX PRO 6000`. Siguen **`[PENDIENTE]`** las corridas completas de las `4` fases sobre `.v15b` universo entero (`DS1 + DS2`), y **`Mode B (2024+)` sigue `100 %` SELLADO**. Configura siempre `REPO_DIR` hacia la raíz del clon y usa el entorno bloqueado `uv` (`.venv/bin/python`).

### Nivel 1 — Laboratorio Local WSL2: NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB`, Dual-MPS `<= 3,6 GiB/trabajador` o `C_alloc = 5.400 MiB`, modelos compactos `45M–140M`)
```bash
cd "${REPO_DIR:-$PWD}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
PY="${MARS_TITAN_PYTHON:-.venv/bin/python}"

# 1. Puertas obligatorias en CPU + C++20 (6/6) + Web (95+) + Z3/referencias/deps antes de tocar GPU:
CUDA_VISIBLE_DEVICES="" make check
CUDA_VISIBLE_DEVICES="" make test-native
CUDA_VISIBLE_DEVICES="" make docs
CUDA_VISIBLE_DEVICES="" make audit-z3
CUDA_VISIBLE_DEVICES="" make audit-oracles
CUDA_VISIBLE_DEVICES="" make audit-deps

# 2. Compuerta 18/18 Triton Zero-FTZ y regresión GPU en RTX 5050 (C_alloc <= 5400 MiB):
"$PY" -m pytest -q -W error \
  tests/v15/test_strict_fp32_ptx_gate.py \
  tests/models/titans/test_fused_memory_write.py

# 3. Receta 1-comando local (RTX 5050 8 GiB, US / CN / CRYPTO reales en Mode A):
"$PY" scripts/run_wave3f_5family_predictive_breakthrough_campaign.py \
  --hardware-profile rtx5050_8g --market US --families F1,F2,F3,F4,F5 \
  --seeds 42 --breadth 64 --epochs 8 --mps-workers 1 --out-dir ./artifacts/local_rtx5050_w3f

# 4. Receta 1-comando multi-mercado CN o bloque .v15b Active-CSR y entrenador canónico smoke:
"$PY" scripts/run_wave3d_5family_mastery_campaign.py \
  --market CN --families F1,F2,F3,F4,F5 --seeds 42 --breadth 64 --epochs 8 --mps-workers 1 --dry-run

"$PY" scripts/train_and_certify_5families_fp32.py \
  --hardware-target sm_120_rtx5050 --precision fp32_strict \
  --champions F1_super_champ,F3_super_champ --seeds 42 --stop-mode fixed --epochs 5 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --no-v15-posttrain-sft-rl \
  --artifact-dir ./artifacts/local_rtx5050_smoke
```

---

### Nivel 2 — Producción `1× NVIDIA RTX PRO 6000` (`96 GiB`, `sm_120`, `1,0B–3,2B` / techo `4,0B`, `P_active 0,22B–0,65B`) y Nivel 3 — Arquitectura `2× NVIDIA RTX PRO 6000` (`192 GiB`, `FSDP2` estricto `FP32` `4,0B–7,0B` con guarda dura `<= 91 EUR`)
Los lanzadores promovidos y el módulo **`Wave 5C`** (física de memoria `FSDP2` + guarda de presupuesto en aritmética racional exacta `fractions.Fraction`, `<= 91 EUR` -> tope duro **`77,35 EUR`** con `15 %` de margen: **`18,76 h`** en `SPOT` / **`8,21 h`** en `STANDARD`, corte automático en `4` capas sin sobrecoste posible) exigen silicio Blackwell verificado (`7,0B` encaja en **`59,01–87,69 GiB/GPU <= 90 GiB/GPU`** con `NorMuon FP32` `12,06 B/p`; `9,0B+` queda rechazado con fallo cerrado):
```bash
# 1. Compuerta pre-paso-0 Zero-FTZ (18/18) + verificación Wave 5C/5D/5E + monitor TUI (en otra terminal):
.venv/bin/python -m pytest -q -W error \
  tests/v15/test_strict_fp32_ptx_gate.py \
  tests/ops/test_wave5c_gcp_credit_guard_and_fsdp2_sizer.py \
  tests/ops/test_wave5d_blackwell_baremetal_zerocopy_and_profiler.py \
  tests/v15/test_wave5e_ds1_ds2_purifier_and_v15b_builder.py
make monitor

# 2. Receta 1-comando Nivel 2 (1× RTX PRO 6000 96 GiB, US / CN / CRYPTO, 5 trabajadores MPS):
.venv/bin/python scripts/run_wave3f_5family_predictive_breakthrough_campaign.py \
  --hardware-profile g4_pro6000_96g --market US --families F1,F2,F3,F4,F5 \
  --seeds 42 --breadth 1024 --epochs 12 --mps-workers 5 --out-dir ./artifacts/g4_1x_w3f_1024

# 3. Receta 1-comando Nivel 3 (2× RTX PRO 6000 192 GiB, FSDP2 <= 90 GiB/GPU + evaluación C++20 0-femto):
.venv/bin/python scripts/run_wave3f_5family_predictive_breakthrough_campaign.py \
  --hardware-profile g4_2x_pro6000_192g --market US --families F1,F2,F3,F4,F5 \
  --seeds 42 --breadth 1024 --epochs 12 --mps-workers 5 --out-dir ./artifacts/g4_2x_w3f_1024

CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_wave3e_wave4_wave4b_real_oos_eval.py \
  --require-native-cpp20 --enabled

# 4. Dry-run del lanzador autosized DS1/DS2 en 1× / 2× RTX PRO 6000 (shard_workers o DDP/ZeRO-2):
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh \
  --hardware g4-standard-48 --dataset ds1 --stage full \
  --market ALL_WITH_CRYPTO --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42 \
  --gcs-uri gs://<tu-bucket>/mars-titan-v15/runs --resume --dry-run

bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh \
  --hardware g4-standard-96 --distributed-mode shard_workers \
  --dataset dual --stage train_certify \
  --market ALL_WITH_CRYPTO --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42,43,44 \
  --gcs-uri gs://<tu-bucket>/mars-titan-v15/runs --resume
```
*(En contingencia **A4 `HGX B200` (`180 GiB` HBM3e)**, cambia `--hardware g4-standard-48` por `--hardware a4-highgpu`; `4B` cabe íntegro en `1× GPU` a `28 B/p` sin offload a host.)*

- **Protocolo atómico de staging local y relevo (`_SYNC_OK.json` post-sync):** trabaja siempre sobre disco NVMe local con bloques `.v15b` Active-CSR (`0,0081 s` en US `15.300`, copia cero `mmap`), valida `ModeAAllowlist` (`< 2024-01-01Z`), genera `resume_manifest.json` + `.sha256` (64 hex), ejecuta volcado cifrado excluyendo `Mode B` (`*2024*`, `*2025*`, `*2026*`, `*holdout*`, `*mode_b*`) y secretos (`.env*`, `*.key`, `*.pem`, `*.p8`, `*service-account*`, `*api_key*`, `rclone.conf`), y emite `_SYNC_OK.json` **solo tras confirmar el volcado remoto**. En la arquitectura de `2× RTX PRO 6000 <= 91 EUR`, el interruptor de hombre muerto (`systemd` + `at`) sincroniza y apaga el nodo `15` minutos antes del límite duro de borrado automático.

---

### Entorno 3 — Referencia Histórica Olas 1–5: Estación NVIDIA DGX Spark (`GB10`, Blackwell `sm_121`, Memoria Unificada `<= 117 GiB`)
```bash
cd "${REPO_DIR:-$PWD}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
PY="${MARS_TITAN_PYTHON:-.venv/bin/python}"

# En memoria unificada GB10 el offload a CPU está bloqueado fail-closed y el techo duro es <= 117,0 GiB:
"$PY" scripts/train_and_certify_5families_fp32.py \
  --hardware-target sm_121 --precision fp32_strict --max-unified-mem-gib 117.0 \
  --champions F1_super_champ,F2_super_champ,F3_super_champ,F4_super_champ,F5_super_champ \
  --seeds 42,43,44 --stop-mode fixed --epochs 55 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --v15-frontier-all --v15-dataset-world ds2 \
  --no-v15-posttrain-sft-rl
```

---

## 5. Perfilador Extremo de `3` Modos (`nsys`/`ncu`) y Compuertas Previas al Paso 0

### 5.1 Referencia CLI del Perfilador Extremo por Función (`scripts/profile_extreme_blackwell.py`)
El perfilador `ExtremeFunctionProfiler` cubre los `9` subsistemas (`data_fe`, `ssl`, `sft`, `model_f1_f5`, `calibration`, `rl`, `cpp20_sim`, `checkpoint`, `reporting`) con `0-ULP` en modo `off`:
```bash
PY="${MARS_TITAN_PYTHON:-.venv/bin/python}"

# 1. Auditoría estática AST de sincronizaciones GPU->CPU ocultas (.item, nonzero, to("cpu")):
CUDA_VISIBLE_DEVICES="" "$PY" scripts/profile_extreme_blackwell.py \
  --mode off --device cpu \
  --static-sync-scan src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py \
                     src/mars_titan/models/mmarrs/cognitive_core.py \
  --fail-on-inconsistency

# 2. Banco sintético extremo multi-subsistema (CPU o GPU Blackwell):
CUDA_VISIBLE_DEVICES="" "$PY" scripts/profile_extreme_blackwell.py \
  --mode extreme --device cpu --steps 4 \
  --output-dir /tmp/mars_titan_extreme_profile_cpu \
  --synthetic-e2e-bench --fail-on-inconsistency

# 3. Captura Nsight Systems (nsys) con rangos NVTX del perfilador lightweight/extreme en GPU Blackwell:
nsys profile --trace=cuda,nvtx,osrt --sample=none -o /tmp/mars_titan_bw_nsys \
  "$PY" scripts/profile_extreme_blackwell.py \
  --mode lightweight --device cuda --steps 8 --synthetic-e2e-bench

# 4. Inspección de núcleos con Nsight Compute (ncu — requiere permisos de contadores hardware):
#    Si el host restringe contadores (ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1), ncu fallará de forma explícita y nunca se evade.
ncu --set basic --target-processes all -o /tmp/mars_titan_bw_ncu \
  "$PY" scripts/profile_extreme_blackwell.py \
  --mode lightweight --device cuda --steps 2 --synthetic-e2e-bench
```

### 5.2 Compuerta Completa de Verificación Antes de Lanzar (Zero-FTZ, Gatheral `ow_impact_mode=1`, `O20 != O2O` y Dual-Stage)
```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src .venv/bin/python -m pytest -q -W error \
  tests/v15/test_strict_fp32_ptx_gate.py \
  tests/v15/test_p0_1_gatheral_no_arbitrage.py \
  tests/v15/test_canonical_horizons_and_first_passage.py \
  tests/v15/test_extreme_function_profiler.py \
  tests/v15/test_blackwell_pro6000_dual_stage.py \
  tests/v15/test_f1_f5_fm8_and_scientific_invariants.py \
  tests/v15/test_f4_32tools_and_ode_invariants.py
```
Si estas compuertas —junto a `make test-native` (`6/6` C++20), `make docs` (`95+` pruebas), `make check` (`6.506` pruebas `0` fallos), `make audit-z3` (`3/3`), `make audit-oracles` (`17/17`) y `make audit-deps` (`0` CVEs)— pasan con `0` avisos (`-W error`), quedan garantizados:
- **`18/18` módulos Triton cero-`.ftz` (cubins Blackwell `sm_120`/`sm_100`)**: `0` PTX `.ftz`, `0` `.approx`, `0` SASS `.FTZ` prohibido, `0` Tensor-Core MMA, `Wave 3K-Triton` (`SIGReg 1,63e-11`, `0 B` derrames en `sm_120`), `AUDIT-13/14/15` en `FP64` y `5/5` sondas subnormales vivas.
- **`5/5` familias `F1–F5` `0-ULP` en `CUDAGraph` (`train + eval`) y `0`-sync** con aislamiento `FM-8` estricto (`0-ULP`) en `t=0` y `step_matured`.
- **Simuladores `C++20` `WorldStepperV3SoA` (`ow_impact_mode = 1`, Gatheral 2010) y `wave4c_native_cpp20_accel` (`OW3 + Bucci`) + arena `Wave 4F R3`**, `DoubleEntryAccountingVerifier` `0`-femto (`188 × 1.001` pasos OOS reales) y paridad `0`-bit Py/C++20.
- **Registro canónico de `18` horizontes (`O20 != O2O`)**, cargador real `US / CN / CRYPTO` + purificador `.v15b` Active-CSR (`Wave 5E`), primer paso conjunto $u_j + d_j + s_j = 1$ y sello *fail-closed* `ModeAAllowlist` (`< 2024-01-01Z`, rechazo automático ante `2024+`, `2025`, `2026`, `holdout` y secretos).
- **`ET-BLoM` (`L//2`, `F3`, `F5` y `OMNI_5FAM`)**, carga diferida PEP 562 en `ops`/`rl_worlds`/`stats` y paridad exacta `0,000e+00` cuando los interruptores opcionales permanecen apagados.

---

## 6. Mapa Completo de Google Drive (`gdrive2:mars-titan-v15/`) — Qué Hay y Dónde Está Todo para Descargar a tu Portátil

| Ruta en Google Drive (`gdrive2:mars-titan-v15/...`) | Contenido exacto | Cómo usarlo desde tu portátil / nube |
|---|---|---|
| `full_local_repo/` | **Repositorio maestro V15 limpio y actualizado** (todas las familias `F1..F5`, núcleos Triton `FP64`, `tests/v15/`, web `site/`, documentación y `LEEME_ENTRENAMIENTO.md`) | **Carpeta principal recomendada para Google Cloud G4 (`1×/2× RTX PRO 6000`), laboratorio local `RTX 5050` o contingencia A4 (`HGX B200`)**: `rclone copy gdrive2:mars-titan-v15/full_local_repo ./mars-titan --transfers 8` |
| `TITANS-IA_complete/` | **Respaldo completo histórico de la estación de Olas 1–5** (incluye artefactos, ramas y campañas previas archivadas) | Respaldo histórico de seguridad en solo lectura |
| `LEEME_ENTRENAMIENTO.md` | Copia directa en raíz de esta misma guía maestra | Acceso rápido de consulta sin descargar el repositorio entero |
| `git_bundle/mars-titan-v15.bundle` | *Bundle* Git completo con todo el historial de commits y ramas sincronizadas | Permite clonar sin conexión: `git clone mars-titan-v15.bundle mars-titan-v15` |
| `datasets/` | Datasets canónicos `DS1` (`1926–2023`) y `DS2` (`2000–2023`) con manifiestos y comprobación `SHA-256` (`Mode B 2024+` sellado) | Descargar a `$MARS_TITAN_STATE_DIR/dataset_v15_purified_sealed` antes de ejecutar el lanzador `--dataset ds1` o `--dataset ds2` |
| `blackwell_gcp_dgx/` | Lanzadores de producción y scripts de aprovisionamiento para Google Cloud G4 (`RTX PRO 6000` Blackwell `sm_120`), contingencia A4 (`B200`) y referencia `DGX Spark GB10` | Ejecutar `bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1 --dry-run` |
| `audit_reports/` | Informes completos de auditoría, trazas de perfilado y verificación científica | Referencia de resultados y trazabilidad completa |

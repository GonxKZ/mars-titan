# LÉEME DE ENTRENAMIENTO — MARS-TITAN V15 (Guía Maestra Completa)

Guía práctica, paso a paso y **sin jergas oscuras**, para lanzar entrenamientos de máxima calidad y cero errores de las **5 familias de modelos (`F1`, `F2`, `F3`, `F4`, `F5`)** de **MARS-TITAN V15** en precisión exacta **`IEEE-754 FP32/FP64`** (cero `BF16`/`FP16`/`FP8`/`TF32`, cero `.ftz`, cero atajos y sello estricto `Mode A < 2024-01-01` manteniendo `2024+` `100 %` sellado).

Soporta de forma nativa **exclusivamente arquitectura NVIDIA Blackwell** en flujo de dos etapas (los objetivos anteriores de generación Hopper quedan retirados del repositorio):
- **Etapa 1 — Laboratorio Local: NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB` GDDR7 / techo empírico WDDM2 `C_alloc = 5.400 MiB`, `K <= 4` `CUDAGraph`)** para depuración, pruebas de regresión GPU, certificación `16/16` Triton cero-`.ftz`, Olas 1–4 controladas y empaquetado *Local-to-Definitive*.
- **Etapa 2A — Producción Google Cloud G4: `g4-standard-48` (`1× 96 GiB`) y `g4-standard-96` (`2× 192 GiB`) con NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, `188` SMs/GPU, `84 GiB` útiles/GPU, `120 TFLOPS`)** para entrenamientos completos `DS1`/`DS2`, `shard_workers` o `DDP/ZeRO-2` real multi-GPU y escala `500M / 1B / 4B`.
- **Etapa 2B — Google Colab G4: `1× NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `96 GiB` / `84 GiB` útiles)** con relevo atómico inmune a desconexiones (`_SYNC_OK.json` + `.sha256` emitidos estrictamente tras sincronización verificada a Drive/GCS) vía `notebooks/mars_titan_v15_colab_and_gcp_master.ipynb`.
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
- `--profiler-mode {off,lightweight,extreme}` (en el lanzador unificado `scripts/launch_v15_cloud_and_colab_autosize.sh` y en `scripts/profile_extreme_blackwell.py`) — Perfilador por función `ExtremeFunctionProfiler` (`src/mars_titan/profiling/extreme_function_profiler.py`): **`off`** (`0-ULP` exacto), **`lightweight`** (rangos NVTX + eventos CUDA diferidos capturables en `CUDAGraph`) y **`extreme`** (métricas por función/submódulo en los `9` subsistemas, `HiddenSyncGuard` + escáner AST, detección del primer origen de `NaN`/`Inf`, guardia `PrecisionViolationError` y sello `ModeBSealViolationError`). El lanzador valida por AST los argumentos del entrenador objetivo y falla cerrado (`UnsupportedTrainerFlagError`) si el script no declara `--profiler-mode`.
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

## 4. Flujos Operativos Separados por Entorno GPU (100 % NVIDIA Blackwell)

> **Estado verificado (`f4508c0f` + cierre en silicio `RTX 5050`):** el cierre global **`16/16` Triton cero-`.ftz` (`96/96` cubins Blackwell, `203/203` GPU PASS + `AUDIT-13/14/15` `18/18` PASS)** y **`5/5` familias `0-ULP` en `CUDAGraph` (`train + eval`, `F3 350,06× / 28,13×`)** están certificados en silicio local; las Olas 1–4 de mejora científica están en ejecución sobre `RTX 5050`, con **`0` campañas completas `DS1`/`DS2` lanzadas aún en Google Cloud / Colab G4 `RTX PRO 6000`** y **`Mode B (2024+)` `100 %` SELLADO**. Configura siempre `REPO_DIR` hacia la raíz del clon y usa el entorno bloqueado `uv` (`.venv/bin/python`).

### Entorno 1 — Laboratorio Local WSL2: NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB`, `C_alloc = 5.400 MiB`, `K <= 4` `CUDAGraph`)
```bash
cd "${REPO_DIR:-$PWD}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
PY="${MARS_TITAN_PYTHON:-.venv/bin/python}"

# 1. Puertas obligatorias en CPU + C++20 + Web + Repositorio antes de tocar GPU:
CUDA_VISIBLE_DEVICES="" make test-native
CUDA_VISIBLE_DEVICES="" make docs
CUDA_VISIBLE_DEVICES="" "$PY" scripts/check_repository.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q -W error \
  tests/v15/test_blackwell_pro6000_dual_stage.py \
  tests/v15/test_p0_1_gatheral_no_arbitrage.py \
  tests/v15/test_canonical_horizons_and_first_passage.py

# 2. Compuerta 16/16 Triton Zero-FTZ (96/96 cubins Blackwell) y regresión GPU en RTX 5050 (C_alloc <= 5400 MiB):
"$PY" -m pytest -q -W error \
  tests/v15/test_strict_fp32_ptx_gate.py \
  tests/models/titans/test_fused_memory_write.py

# 3. Validación dry-run del lanzador unificado para Etapa 1 (rtx_5050) y smoke Mode A (D=128..512; 500M/1B/4B -> G4):
bash scripts/launch_v15_cloud_and_colab_autosize.sh \
  --hardware rtx_5050 --dataset ds2 --stage train_certify \
  --market US --families F1,F2,F3,F4,F5 --seeds 42 --dry-run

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

### Entorno 2A — Producción Google Cloud G4 (`g4-standard-48` `1× 96 GiB` / `g4-standard-96` `2× 192 GiB` NVIDIA RTX PRO 6000 Blackwell `sm_120`) y Contingencia A4 (`HGX B200`, `sm_100`, `180 GiB`)
El lanzador unificado [`scripts/launch_v15_cloud_and_colab_autosize.sh`](scripts/launch_v15_cloud_and_colab_autosize.sh) (y su envoltorio [`scripts/launch_v15_blackwell_gcp_dgx_autosize.sh`](scripts/launch_v15_blackwell_gcp_dgx_autosize.sh)) exige hardware Blackwell verificado (`PROHIBIDO` para generaciones no-Blackwell o CPU), ejecuta la **compuerta pre-paso-0 cero-FTZ PTX** antes de entrenar, valida por AST que el entrenador soporte cualquier bandera de escalado/perfilado solicitada (`UnsupportedTrainerFlagError`) y sincroniza los artefactos con exclusión *case-insensitive* (`--ignore-case` + `<pat>/**`) de `Mode B` (`2024/2025/2026/holdout`) y secretos hacia Drive/GCS:
```bash
# 1. Sincronizar repositorio limpio y datasets Mode A sellados en SSD NVMe local:
rclone copy gdrive2:mars-titan-v15/full_local_repo ./mars-titan --transfers 8 --checkers 16 --ignore-case
cd mars-titan
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src

# 2. Compuerta pre-paso-0 Zero-FTZ (96/96 cubins) + calibración dry-run en 1x G4 (g4-standard-48):
.venv/bin/python -m pytest -q -W error tests/v15/test_strict_fp32_ptx_gate.py
bash scripts/launch_v15_cloud_and_colab_autosize.sh \
  --hardware g4-standard-48 --dataset ds1 --stage full \
  --market ALL_WITH_CRYPTO --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42 \
  --gcs-uri gs://<tu-bucket>/mars-titan-v15/runs --resume --dry-run

# 3. Producción 2x RTX PRO 6000 (g4-standard-96):
#    (a) Paralelismo disjunto de trabajos (0-ULP vs 1 GPU, defecto compatible con train_and_certify_5families_fp32.py):
bash scripts/launch_v15_cloud_and_colab_autosize.sh \
  --hardware g4-standard-96 --distributed-mode shard_workers \
  --dataset dual --stage train_certify \
  --market ALL_WITH_CRYPTO --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42,43,44 \
  --gcs-uri gs://<tu-bucket>/mars-titan-v15/runs --resume

#    (b) DDP / ZeRO-2 compartido sobre el mismo trabajo en ambas GPUs (0 GPU inactiva; requiere --trainer-script DDP):
bash scripts/launch_v15_cloud_and_colab_autosize.sh \
  --hardware g4-standard-96 --distributed-mode ddp --sharding zero2 \
  --micro-batch 2 --grad-accum 4 --profiler-mode lightweight \
  --trainer-script <ruta_entrenador_ddp_validado.py> \
  --dataset ds2 --stage train_certify --market US --families F1 --seeds 42 \
  --gcs-uri gs://<tu-bucket>/mars-titan-v15/runs --resume
```
*(En contingencia **Google Cloud A4 `HGX B200` (`180 GiB` HBM3e)**, cambia `--hardware g4-standard-48` por `--hardware a4-highgpu`; `4B` cabe íntegro en `1× GPU` a `28 B/p` sin offload a host.)*

---

### Entorno 2B — Google Colab G4 (`1× NVIDIA RTX PRO 6000 Blackwell`, `sm_120`, `96 GiB`) con Relevo Inmune a Desconexiones
Para ejecuciones largas en Google Colab G4, usa el cuaderno maestro verificado [`notebooks/mars_titan_v15_colab_and_gcp_master.ipynb`](notebooks/mars_titan_v15_colab_and_gcp_master.ipynb) (o su línea equivalente en terminal Colab G4):
- **Staging local obligatorio en NVMe (`/content/mars_titan_v15_work`):** jamás escribir checkpoints directamente sobre FUSE de Google Drive; descarga estrictamente los ficheros `MODE_A_PRE2024` autorizados por `ModeAAllowlist` (`--files-from`).
- **Compuerta pre-paso-0 + Transfer Package opcional:** compila `make native-build && make test-native`, ejecuta `test_strict_fp32_ptx_gate.py` y verifica opcionalmente el paquete *Local-to-Definitive* (`scripts/blackwell_transfer_package.py verify`) sobre `cuda:0`.
- **Protocolo atómico anti-desconexión (`_SYNC_OK.json` post-sync):** cada `5 min` y en el cierre tras `RELAY_HOURS` (`22 h`), el cuaderno elimina cualquier marcador antiguo, construye y verifica `resume_manifest.json` + `.sha256` (64 hex), ejecuta **`rclone copy --ignore-case`** (y/o `gcloud storage rsync`) con `check=True` excluyendo `Mode B` (`*2024*`, `*2025*`, `*2026*`, `*holdout*`, `*mode_b*` y sus directorios `<pat>/**`) y secretos (`.env*`, `*.key`, `*.pem`, `*.p8`, `*service-account*`, `*api_key*`, `rclone.conf`), y **únicamente tras confirmar el volcado remoto** llama a `write_sync_ok_marker(...)`. La liberación automática `runtime.unassign()` queda bloqueada *fail-closed* por `can_safely_unassign_runtime(run_dir)` si falla cualquier verificación.
```bash
# Equivalente directo desde terminal de Colab G4 (1x RTX PRO 6000 96 GiB):
bash scripts/launch_v15_cloud_and_colab_autosize.sh \
  --hardware colab_g4 --dataset ds2 --stage train_certify \
  --market US --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42 \
  --data-root /content/mars_titan_v15_work/data/dataset_v15_purified_sealed \
  --out-dir /content/mars_titan_v15_work/runs/v15_ds2_us \
  --drive-remote gdrive2:mars-titan-v15 --resume --dry-run
```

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
Si estas compuertas —junto a `make test-native` (`4/4` C++20), `make docs` (`85/85`) y `scripts/check_repository.py` (`exit 0`)— pasan con `0` avisos (`-W error`), quedan garantizados:
- **`16/16` módulos Triton cero-`.ftz` (`96/96` cubins Blackwell `sm_120`/`sm_100`)**: `0` PTX `.ftz`, `0` `.approx`, `0` SASS `.FTZ` prohibido, `0` Tensor-Core MMA, `AUDIT-13/14/15` en `FP64` (`18/18` PASS en `RTX 5050`) y `5/5` sondas subnormales vivas.
- **`5/5` familias `F1–F5` `0-ULP` en `CUDAGraph` (`train + eval`) y `0`-sync** con aislamiento `FM-8` estricto (`0-ULP`) en `t=0` y `step_matured`.
- **Simulador `C++20` `WorldStepperV3SoA` sin arbitraje dinámico (`ow_impact_mode = 1`, Gatheral 2010)**, `DoubleEntryAccountingVerifier` `0`-femto y paridad `0`-bit Py/C++20.
- **Registro canónico de `18` horizontes (`O20 != O2O`)**, primer paso conjunto $u_j + d_j + s_j = 1$ y sello *fail-closed* `ModeAAllowlist` (`< 2024-01-01Z`, rechazo automático ante `2024+`, `2025`, `2026`, `holdout` y secretos).
- **`ET-BLoM` (`L//2`, `F3`, `F5` y `OMNI_5FAM`)** y paridad exacta `0,000e+00` cuando los interruptores opcionales permanecen apagados.

---

## 6. Mapa Completo de Google Drive (`gdrive2:mars-titan-v15/`) — Qué Hay y Dónde Está Todo para Descargar a tu Portátil

| Ruta en Google Drive (`gdrive2:mars-titan-v15/...`) | Contenido exacto | Cómo usarlo desde tu portátil / nube |
|---|---|---|
| `full_local_repo/` | **Repositorio maestro V15 limpio y actualizado** (todas las familias `F1..F5`, núcleos Triton `FP64`, `tests/v15/`, web `site/`, documentación y `LEEME_ENTRENAMIENTO.md`) | **Carpeta principal recomendada para Google Cloud G4 (`RTX PRO 6000`), Google Colab G4 (`RTX PRO 6000`) o contingencia A4 (`HGX B200`)**: `rclone copy gdrive2:mars-titan-v15/full_local_repo ./mars-titan --transfers 8` |
| `TITANS-IA_complete/` | **Respaldo completo histórico de la estación de Olas 1–5** (incluye artefactos, ramas y campañas previas archivadas) | Respaldo histórico de seguridad en solo lectura |
| `LEEME_ENTRENAMIENTO.md` | Copia directa en raíz de esta misma guía maestra | Acceso rápido de consulta sin descargar el repositorio entero |
| `git_bundle/mars-titan-v15.bundle` | *Bundle* Git completo con todo el historial de commits y ramas sincronizadas | Permite clonar sin conexión: `git clone mars-titan-v15.bundle mars-titan-v15` |
| `datasets/` | Datasets canónicos `DS1` (`1926–2023`) y `DS2` (`2000–2023`) con manifiestos y comprobación `SHA-256` (`Mode B 2024+` sellado) | Descargar a `$MARS_TITAN_STATE_DIR/dataset_v15_purified_sealed` antes de ejecutar el lanzador `--dataset ds1` o `--dataset ds2` |
| `blackwell_gcp_dgx/` y `colab_and_gcp/` | Lanzadores de producción y scripts de aprovisionamiento para Google Cloud G4 (`RTX PRO 6000` Blackwell `sm_120`), Google Colab G4, contingencia A4 (`B200`) y referencia `DGX Spark GB10` | Ejecutar `bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1 --dry-run` |
| `audit_reports/` | Informes completos de auditoría, trazas de perfilado y verificación científica | Referencia de resultados y trazabilidad completa |

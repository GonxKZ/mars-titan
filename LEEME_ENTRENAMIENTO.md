# LÉEME DE ENTRENAMIENTO — MARS-TITAN V15 (Guía Maestra Completa)

Guía práctica, paso a paso y **sin jergas oscuras**, para lanzar entrenamientos de máxima calidad y cero errores de las **5 familias de modelos (`F1`, `F2`, `F3`, `F4`, `F5`)** de **MARS-TITAN V15** en precisión exacta **`IEEE-754 FP32/FP64`** (cero `BF16`/`FP16`/`FP8`/`TF32`, cero `.ftz`, cero atajos y sello estricto `Mode A < 2024-01-01` manteniendo `2024+` `100 %` sellado).

Soporta de forma nativa **exclusivamente arquitectura NVIDIA Blackwell** en flujo de dos etapas (los objetivos anteriores de generación Hopper quedan retirados del repositorio):
- **Etapa 1 — Laboratorio Local: NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB` GDDR7 / `6,37 GiB` útiles reales en WSL2)** para depuración, pruebas de regresión GPU, auditoría PTX/SASS y Experimentos A y B.
- **Etapa 2 — Producción: Google Cloud G4 y Google Colab G4 con GPU NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `1× 96 GiB` o `2× 192 GiB` GDDR7 ECC, `120 TFLOPS`)** para entrenamientos completos `DS1`/`DS2`, multi-semilla y HPO.
- **Contingencia opcional de gran escala: Google Cloud A4 con NVIDIA HGX B200 (`sm_100`, `180 GiB` HBM3e)** si `DS1` completo exige máxima VRAM sin *sharding* agresivo.
- **Referencia histórica Olas 1–5: Estación local NVIDIA DGX Spark (`GB10`, `sm_121`, memoria unificada `<= 117,0 GiB`)**.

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

### C. Observabilidad Extrema, Perfilado y Control de Épocas
- `--v15-trace-observability --v15-trace-flush-every 16` — Activa `V15ZeroSyncTraceHub` (máscara de fallos 16-bit sin sincronizaciones, auditoría de `NaN`/cruces de cuantiles y trazas de dominancia de gradiente).
- `--stop-mode adaptive_learning --min-epochs 30 --max-epochs 60 --patience 6 --warmdown-epochs 5` — Para entrenamientos largos de producción (`>30` / `>50` épocas con parada inteligente anti-sobreajuste y enfriamiento `WSD`).
- `--stop-mode fixed --epochs 55` — Para campañas fijas exactas de `55` épocas en todas las familias.

---

## 4. Comandos Listos para Copiar y Ejecutar por Entorno GPU (100 % NVIDIA Blackwell)

> **Estado verificado (Cierre Formal Fase 1 `CLEAR` por `GPT-6.3 Astra Max Review #3` · Fase 2A Run 1 Auditado · Run 2 `EN CURSO`):** **`Astra Review #3`** (`thread_id=01a26fff-aeec-7b23-8716-1c1b53658067`, `10m 11s`, `12.684` tokens de razonamiento) aprobó formalmente **`Cierre Fase 1 = CLEAR` (`8/8 C1–C8 ACCEPTED`)** sobre `1d7483dc` / `66c706f2` (`155/155` GPU PASS, `0`-sync `F1–F5`, Transfer Package `0-ULP`). Sobre **Run 1 (`F1 + F3`, `3h 56m 41s`, `194,3 MiB`, `PBO 0,2266`)**, dictaminó **`Ingeniería = GO` / `Valor económico = FAIL TO ESTABLISH` / `Promoción = BLOCK`** y **`Run 2 = CONDITIONAL-GO` restringido** tras aplicar `4` reparaciones obligatorias al evaluador (*bootstrap* unilateral de media diaria, `5` sesiones bursátiles US reales de purga, libro canónico único + tope causal `10 %` vol ex-ante, y calibradores `cal_stage2` `a>=0, b=0, λ=2` + `T>0`). **Run 2 (`P0` F1/F3 → `F2 TA` → `F5 TA`)** está **`EN CURSO` (`IN_PROGRESS`)** en **Entorno 1 (`RTX 5050`)**, manteniendo `0` campañas completas `DS1`/`DS2` en **Entorno 2 (`Google Cloud / Colab G4 RTX PRO 6000`)** y **`Mode B (2024+)` `100 %` sellado**. En todos los entornos, configura `REPO_DIR` hacia la raíz del clon y usa el entorno bloqueado `uv` (`.venv/bin/python`, nunca rutas fijas de usuario).

### Entorno 1 — Laboratorio Local WSL2 con NVIDIA GeForce RTX 5050 Laptop (`sm_120`, `8 GiB` / `6,37 GiB` útiles)
```bash
cd "${REPO_DIR:-$PWD}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
PY="${MARS_TITAN_PYTHON:-.venv/bin/python}"

# 1. Puerta rápida CPU + C++20 + Web antes de tocar GPU:
CUDA_VISIBLE_DEVICES="" make test-native
CUDA_VISIBLE_DEVICES="" make docs
CUDA_VISIBLE_DEVICES="" "$PY" scripts/check_repository.py

# 2. Pruebas GPU Blackwell FP32 estricto (1 único trabajo GPU a la vez, <= 5 GiB VRAM):
"$PY" -m pytest -q -W error \
  tests/models/test_blackwell_fp32_kernels_v2.py \
  tests/v15/test_w5_baremetal_learning_and_invariants_properties.py

# 3. Validación controlada Mode A en local (D=128..256; 500M/1B/4B exceden 8 GiB y van a Cloud G4):
"$PY" scripts/train_and_certify_5families_fp32.py \
  --hardware-target sm_120 --precision fp32_strict \
  --champions F1_super_champ,F3_super_champ --seeds 42 --stop-mode fixed --epochs 5 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --no-v15-posttrain-sft-rl \
  --artifact-dir ./artifacts/local_rtx5050_smoke
```

---

### Entorno 2 — Producción: Google Cloud G4 y Google Colab G4 con NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `1× 96 GiB` o `2× 192 GiB` GDDR7) y Contingencia A4 (`HGX B200`, `sm_100`, `180 GiB`)
```bash
# 1. Clonar o sincronizar el repositorio y los datasets sellados (máquina GCP G4 o terminal de Colab G4):
rclone copy gdrive2:mars-titan-v15/full_local_repo ./mars-titan --transfers 8 --checkers 16
cd mars-titan
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
export HW_TARGET="sm_120"   # Usa "sm_100" únicamente en nodos de contingencia Google Cloud A4 (HGX B200 180 GiB)

# 2. Verificar integridad y puertas Blackwell IEEE FP32 antes de arrancar:
python3 -m pytest -q -W error \
  tests/v15/test_w6_frontier_pillars_1235_properties.py \
  tests/v15/test_w5_baremetal_learning_and_invariants_properties.py

# 3. Lanzador dinámico oficial (calcula anchura/profundidad óptimas desde DS1 o DS2; sin tamaños manuales):
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1 --dry-run
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds2 --dry-run

# 4. Entrenamiento 5 familias en Google Cloud / Colab G4 RTX PRO 6000 (pinning PCIe automático):
python3 scripts/train_and_certify_5families_fp32.py \
  --hardware-target "$HW_TARGET" --precision fp32_strict --gpu-preload-sessions \
  --champions ALL --seeds 42,43,44 \
  --stop-mode adaptive_learning --min-epochs 35 --max-epochs 65 --patience 6 --warmdown-epochs 5 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --v15-frontier-all --v15-dataset-world ds1 \
  --no-v15-posttrain-sft-rl \
  --artifact-dir ./artifacts/gcp_rtx_pro_6000_ds1
```
*(En nodos `2× RTX PRO 6000` usar `scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1`, que selecciona automáticamente `ZeRO-2` / `FSDP` según familia manteniendo `FP32` puro. Para campañas de post-entrenamiento RL en Fase 2+, activar solo tras superar `P0.5–P0.7` y los Experimentos A y B. Los notebooks de Colab G4 dedicados viven en `notebooks/`.)*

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

## 5. Cómo Verificar que No Hay Ningún Error ni Degradación Numérica Antes de Lanzar

Ejecuta siempre esta puerta rápida de comprobación (tarda `~30 s` en GPU):
```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python3 -m pytest -q -W error \
  tests/v15/test_w6_frontier_pillars_1235_properties.py \
  tests/v15/test_w5_baremetal_learning_and_invariants_properties.py \
  tests/v15/test_v15_observability_traces.py
```
Si las suites pasan con `0` avisos (`-W error`) —junto a **`155/155` GPU V15 + Ola 2**, `blackwell_transfer_package.py` `0-ULP`, `make test-cuda` (`221/221`), `make test-native` (`4/4`) y `make docs` (`85/85`) certificados en `1d7483dc`/`66c706f2` (`Cierre Fase 1 CLEAR` en `Astra Review #3`)—, están garantizados:
- `IEEE FP32/FP64` exacto (`0` PTX `.ftz`, `0` `.approx`, `0` SASS `.FTZ` prohibido, `0` Tensor-Core MMA en `131` cubins Fase 1 y `44` cubins Ola 2 `sm_120a`, `0` literales Triton recortados y `5/5` sondas subnormales vivas),
- **`0`-sync en las `5` familias `F1–F5`** en GPU (`F5 8→0` vía Jacobi cíclico, `PostTrainSFT 274→7` `-97,4 %`, `F4` opcional `-24,1 %` / `-22,0 %` VRAM) y aislamiento `0-ULP` `FM-8`,
- Sello *fail-closed* `ModeAAllowlist` (`< 2024-01-01Z`, rechazo automático ante datos `2024+`, rutas sin listar o enlaces simbólicos),
- Contabilidad C++20 `WorldStepperV3SoA` (`0-bit` paridad Py/C++, `DoubleEntryAccountingVerifier` `0`-femto, `453,7×` vs Python Fase 0),
- `ET-BLoM` (`L//2`, QKV compartido real en `F3`, `1,30–1,62×` más rápido y `-25,0 %` VRAM) y paridad exacta `0.000e+00` cuando los módulos opcionales están desactivados.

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

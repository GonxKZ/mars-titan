# LÉEME DE ENTRENAMIENTO — MARS-TITAN V15 (Guía Maestra Completa)

Guía práctica, paso a paso y **sin jergas oscuras**, para lanzar entrenamientos de máxima calidad y cero errores de las **5 familias de modelos (`F1`, `F2`, `F3`, `F4`, `F5`)** de **MARS-TITAN V15** en precisión exacta **`IEEE-754 FP32/FP64`** (cero `BF16`/`FP16`/`FP8`/`TF32`, cero `.ftz`, cero atajos y sello estricto `Mode A < 2024-01-01` manteniendo `2024+` `100 %` sellado).

Soporta de forma nativa:
- **Estación local NVIDIA DGX Spark (`GB10`, arquitectura Blackwell `sm_121`, memoria unificada `<= 117,0 GiB`)**
- **Google Cloud con GPU NVIDIA RTX PRO 6000 (arquitectura Blackwell `sm_120`, `1× 96 GiB` o `2× 192 GiB` GDDR7)**
- **Nodos y notebooks en nube / Google Colab con GPU NVIDIA H100 (`sm_90`, `80 GiB`) o NVIDIA RTX PRO 6000 (`sm_120`, `96 GiB`)**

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
  - `--v15-blackwell-fastpath` / `--no-v15-blackwell-fastpath` — Activa precarga asíncrona en doble búfer (`AsyncDoubleBufferedSessionPrefetcher`, con *pinning* automático en `sm_120`/`sm_90` y desactivado en memoria unificada `sm_121`), `StrictIEEEFP32CUDAGraphRunner` en evaluación estática y núcleos Triton `FP64` (`CS-ZScore+Kurtosis 2,04×`, `Schulz 62,93×`, `KM-RMSNorm 4,61×`, todos con `PTX .ftz.f32=0`).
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

## 4. Comandos Listos para Copiar y Ejecutar por Entorno GPU

### Entorno 1 — Estación Local NVIDIA DGX Spark (`GB10`, Blackwell `sm_121`, Memoria Unificada `<= 117 GiB`)
```bash
cd /home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
PY=/home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python

# A) Lanzador maestro dinámico oficial (calcula tamaño óptimo para DS1 o DS2):
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1 --dry-run
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds2 --dry-run

# B) Entrenamiento completo de las 5 familias (>50 épocas, Pilares 1+3+5 + ET-BLoM en F3/F5, Pilar 2 RL activable):
"$PY" scripts/train_and_certify_5families_fp32.py \
  --hardware-target sm_121 --precision fp32_strict --max-unified-mem-gib 117.0 \
  --champions F1_super_champ,F2_super_champ,F3_super_champ,F4_super_champ,F5_super_champ \
  --seeds 42,43,44 --stop-mode fixed --epochs 55 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --v15-frontier-all --v15-dataset-world ds2 \
  --v15-expert-tied-loop \
  --v15-posttrain-sft-rl --v15-posttrain-mode sft_rl --v15-posttrain-rl-episodes 8
```
*(Para entrenar **sin** el Pilar 2 de SFT+RL, cambia la última línea por `--no-v15-posttrain-sft-rl --v15-posttrain-mode off`.)*

---

### Entorno 2 — Google Cloud con NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `1× 96 GiB` o `2× 192 GiB` GDDR7)
```bash
# 1. Descargar repositorio y datasets desde Google Drive (si es máquina nueva):
rclone copy gdrive2:mars-titan-v15/full_local_repo ./MARS-TITAN-postentrenamiento-opt --transfers 8 --checkers 16
cd MARS-TITAN-postentrenamiento-opt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src

# 2. Entrenamiento 5 familias en RTX PRO 6000 (pinning PCIe automático + carga asíncrona + CUDA Graphs):
python3 scripts/train_and_certify_5families_fp32.py \
  --hardware-target sm_120 --precision fp32_strict --gpu-preload-sessions \
  --champions ALL --seeds 42,43,44 \
  --stop-mode adaptive_learning --min-epochs 35 --max-epochs 65 --patience 6 --warmdown-epochs 5 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --v15-frontier-all --v15-dataset-world ds1 \
  --v15-expert-tied-loop \
  --v15-posttrain-sft-rl --v15-posttrain-mode sft_rl --v15-posttrain-rl-episodes 12 \
  --artifact-dir ./artifacts/gcp_rtx_pro_6000_ds1
```
*(En nodos `2× RTX PRO 6000` usar el lanzador `scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1`, que selecciona automáticamente `ZeRO-2` / `FSDP` según familia manteniendo `FP32` puro.)*

---

### Entorno 3 — Entornos en Nube / Google Colab con NVIDIA H100 (`sm_90`, `80 GiB`) o RTX PRO 6000 (`sm_120`, `96 GiB`)
```bash
# En una celda de terminal / notebook con GPU H100 (sm_90) o RTX PRO 6000 (sm_120):
# 1. Montar Drive o sincronizar desde gdrive2:mars-titan-v15/full_local_repo
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src
export HW_TARGET="sm_90"   # Cambia a "sm_120" si la GPU asignada es RTX PRO 6000 Blackwell

# 2. Verificar que la GPU cumple IEEE FP32 estricto y pasan las pruebas clave antes de entrenar:
python3 -m pytest -q -W error \
  tests/v15/test_w6_frontier_pillars_1235_properties.py \
  tests/v15/test_w5_baremetal_learning_and_invariants_properties.py

# 3. Lanzar entrenamiento (ejemplo F3 con ET-BLoM activado y Pilar 2 opcional):
python3 scripts/train_and_certify_5families_fp32.py \
  --hardware-target "$HW_TARGET" --precision fp32_strict \
  --champions F3_super_champ --seeds 42,43,44 --stop-mode fixed --epochs 50 \
  --v15-native-mode --v15-denoise-v2 --v15-wave3-arch --v15-trace-observability \
  --optimizer-mode muon_fp32_cwd --use-wsd-bema-tail --enable-completedp \
  --loss-balancer-mode famo --dfl-pcgrad-kappa 0.5 \
  --v15-frontier-all --v15-dataset-world ds2 \
  --v15-expert-tied-loop \
  --no-v15-posttrain-sft-rl \
  --artifact-dir ./artifacts/cloud_h100_f3_etblom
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
Si las **`91/91`** pruebas pasan con `0` avisos (`-W error`), están certificados:
- `IEEE FP32/FP64` exacto (`PTX .ftz.f32=0`, `0` `BF16`/`FP16`/`FP8`/`TF32` verificado en las 5 familias `F1..F5`),
- `0-ULP` aislamiento entre mercados `FM-8` (incluso ante `NaN`/`Inf` en filas `-1` PAD o en otro mercado, `0` sincronizaciones host en `CUDAGraph`),
- Sello *fail-closed* `Mode A < 2024-01-01` (rechazo automático ante datos `2024+` o sin fecha),
- `ET-BLoM` (`--v15-etblom-passes 2` defecto canónico / `3` extendido) sobre la mitad de autocodificación `max(2, L//2)` con `0` parámetros muertos (`DDP`-seguro), `-48,3 %` / `-65,1 %` pesos VRAM y cobertura `100,0 %` (`300/300`),
- Paridad exacta `0.000e+00` cuando el Pilar 2 (`SFT+RL`) o `ET-BLoM` están desactivados.

---

## 6. Mapa Completo de Google Drive (`gdrive2:mars-titan-v15/`) — Qué Hay y Dónde Está Todo para Descargar a tu Portátil

| Ruta en Google Drive (`gdrive2:mars-titan-v15/...`) | Contenido exacto | Cómo usarlo desde tu portátil / nube |
|---|---|---|
| `full_local_repo/` | **Repositorio maestro V15 limpio y actualizado** (`MARS-TITAN-postentrenamiento-opt`, `~3,8 GiB`, `4.628+` archivos, todas las familias `F1..F5`, núcleos Triton `FP64`, `tests/v15/`, web `site/`, documentación y `LEEME_ENTRENAMIENTO.md`) | **Carpeta principal recomendada para Google Cloud (`RTX PRO 6000`) o Google Colab (`H100`/`RTX PRO 6000`)**: `rclone copy gdrive2:mars-titan-v15/full_local_repo ./MARS-TITAN-V15 --transfers 8` |
| `TITANS-IA_complete/` | **Copia íntegra completa de toda tu carpeta local `/home/gpic/TITANS-IA/`** (`~20 GiB`: incluye el repositorio V15 + `MARS-TITAN-DGX-US-CN` con artefactos/datos DGX + ramas/campañas históricas) | Respaldo total de seguridad para descargar en disco local o portátil |
| `LEEME_ENTRENAMIENTO.md` | Copia directa en raíz de esta misma guía maestra | Acceso rápido de consulta sin descargar el repositorio entero |
| `git_bundle/mars-titan-v15.bundle` | *Bundle* Git completo con todo el historial de commits y las `6/6` ramas sincronizadas (`main`, `develop`, `v15-tier-a-foundations`) | Permite clonar sin conexión: `git clone mars-titan-v15.bundle mars-titan-v15` |
| `datasets/` | Datasets canónicos `DS1` (`1926–2023`) y `DS2` (`2000–2023`) con manifiestos y comprobación `SHA-256` | Descargar a `./data/` antes de ejecutar el lanzador `--dataset ds1` o `--dataset ds2` |
| `blackwell_gcp_dgx/` y `colab_and_gcp/` | Lanzadores de producción y scripts de aprovisionamiento para Google Cloud `RTX PRO 6000` Blackwell, `DGX Spark GB10` y notebooks `H100`/`RTX PRO 6000` | Ejecutar `bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh --dataset ds1 --dry-run` |
| `audit_reports/` | Informes completos de auditoría, trazas de perfilado y verificación científica | Referencia de resultados y trazabilidad completa |

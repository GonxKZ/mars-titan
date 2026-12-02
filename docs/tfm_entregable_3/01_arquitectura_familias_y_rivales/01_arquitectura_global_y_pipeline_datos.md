# 01. Arquitectura Global de MARS-TITAN V14, Pipeline de Datos, Causalidad y Ciclo de Vida

> **Identidad de repositorio (`archify` — evidencia primaria fijada):**
> - **Rama y commit fijado (`HEAD`):** `mmarrs-titan` @ `aba58f7b88879f18e7ffb14fb738a5639c453a19` (*fix(training): harden v14 lifecycle erank guard, fp32 numerical stability, and pre-2024 seals*).
> - **Nota sobre el árbol de trabajo:** En el momento de la inspección existen parches de rendimiento *bare-metal* Wave 2 y P0 en curso sin confirmar en `src/mars_titan/data/session_store_v13.py` (`_SlabPool`), `scripts/run_v12_6_*` (`CompactAssetSlotMapper`), `scripts/run_v12_7_*` (streamer H2D de ciclo de época) y módulos de `mmarrs/`; todas las citas de línea reflejan los ficheros reales inspeccionados en disco y distinguen los invariantes confirmados en `aba58f7b` de las aceleraciones Wave 2.

**Resumen ejecutivo.** MARS-TITAN V14 es una plataforma institucional estrictamente causal en precisión **IEEE FP32** (`allow_tf32=False`, `autocast=False`) que integra cinco modalidades de mercado más un panel cripto 24/7 bajo un sello *fail-closed* anterior a `2024-01-01` (`day_int < 19723`), sirve sesiones sin copias redundantes mediante `SessionStore` mapeado en memoria, entrena 10 familias neuronales y 16 rivales externos bajo un controlador adaptativo sin épocas fijas ni sincronizaciones CPU-GPU, y separa de forma inmutable la inferencia cruda (**PRE**) de la calibración conformal multiobjetivo (**POST**), la auditoría institucional de 45 métricas y 9 protocolos de robustez (**Pack C**) y el archivado clasificado verificado con `SHA-256`. Cada subsistema contribuye de forma independiente no solo al desempeño financiero (`Rank IC` y `Net Sharpe`), sino también a la estabilidad numérica (`0` NaNs), la salud espectral (`eRank`), la calibración probabilística (`ECE` de `0.10–0.16` a `0.003–0.012`), la fidelidad de memoria causal (`0.00e+00` *lookahead*) y el aprovechamiento *bare-metal* en Blackwell (`sm_121` DGX GB10 y `sm_120` RTX PRO 6000).

---

## 1. Arquitectura Global Extremo a Extremo (Vista de Sistema)

La arquitectura separa en siete planos desacoplados la ingestión multimodal, el almacenamiento inmutable *point-in-time*, la ejecución de modelos, la captura de artefactos PRE, el post-entrenamiento conformal Stage-3 POST, la certificación estadística severa Pack C y el archivado criptográfico en remoto (`gdrive2`). Ningún componente descendente puede retroalimentar información futura (`>= 2024-01-01` ni etiquetas `eval`) a fases anteriores.

```mermaid
flowchart LR
    subgraph IN["1. Ingestión Multimodal y Cripto 24/7"]
        M1["OHLCV y Técnicos (base_prices, physics_v4, 10tf)"]
        M2["Fundamentales PIT (19 cols, fecha de publicación)"]
        M3["Noticias y QuantMind v2 (news_compact, CSR)"]
        M4["Gráficos y Velas (charts_compact 16d)"]
        M5["Macro Global y Régimen (d2_regime_18, macro_global_v14)"]
        M6["Cripto 24/7 (431 activos, crypto_context_v2, derivs)"]
    end

    subgraph SEAL["2. Sello Point-in-Time y Almacén"]
        V14["Sello Fail-Closed pre-2024 (day_int lt 19723, validate_dataset_v14.py)"]
        SS["SessionStore v13/v14 (chunks .npy mmap + dedup broadcast + _SlabPool)"]
        FB["15 FeatureBlocks (BLOCK_ORDER: CSR v14 y densos v13)"]
    end

    subgraph ZOO["3. Model Zoo (IEEE FP32 Estricto, 0 Host-Sync)"]
        FAM["Familias F1 a F5 + OMNI_5FAM_APEX + 3MEM_M8"]
        V12["Familia V12: V12.5 MC-JEPA MoE + V12.6 DualPath + V12.7 DFL Sharpe"]
        RIV["16 Rivales SOTA Externos (rivals_v13: Tabulares, Secuenciales, MASTER, Kronos)"]
    end

    subgraph PRE["4. Artefactos PRE Inmutables"]
        NPZ_PRE["NPZ PRE (cal + eval crudos, quantile_levels canonicos, SHA-256)"]
        CKPT["Checkpoints Atómicos (.pt + telemetry .jsonl.gz + train.log)"]
    end

    subgraph POST["5. Calibración Stage-3 POST (Solo cal)"]
        CAL["ParetoConformalPostTrainingAligner (A1 WNS-Geo a A5 E-Shift + C++17 OpenMP)"]
        STACK["GPAlphaDecayEnsembleStacker (A6 O-GP-Stack, solo modelos MARS-TITAN)"]
        NPZ_POST["NPZ POST Calibrado (pred, q9 sin cruces, p_up IVAP+Platt)"]
    end

    subgraph EVAL["6. Evaluador Severo Pack C"]
        M45["45 Métricas Institucionales (Grupos A-E, fail-closed REQUIRED_44_METRICS)"]
        R9["9 Protocolos de Robustez (WF, OOS+DM HAC, Regímenes, Estrés, Costes, Ablación, Seeds, Perturbación X)"]
        CERT["Certificación Estadística (CPCV PBO, DSR acumulado, Bootstrap Estacionario, SPA)"]
    end

    subgraph ARCH["7. Archivo Clasificado y Drive"]
        STAGE["Staging Local Verificado (v14_classified_archive + INDEX.json/INDEX.md)"]
        DRIVE["Google Drive Remoto (gdrive2:mars-titan-v14/final_classified_models, SHA256SUMS)"]
    end

    M1 --> V14
    M2 --> V14
    M3 --> V14
    M4 --> V14
    M5 --> V14
    M6 --> V14
    V14 -->|"Validado SHA-256 + 0 cols muertas + leakage train-only"| SS
    V14 -->|"VERIFIED.json + scaler_train.json"| FB
    SS -->|"SessionSequence lazy"| FAM
    SS -->|"SessionSequence lazy"| V12
    SS -->|"Timeline cronológico"| RIV
    FB -->|"BlockAugmenter (keys / physics)"| FAM
    FB -->|"BlockAugmenter"| V12
    FAM -->|"Inferencia congelada"| NPZ_PRE
    V12 -->|"Inferencia congelada"| NPZ_PRE
    RIV -->|"Inferencia congelada"| NPZ_PRE
    FAM --> CKPT
    V12 --> CKPT
    NPZ_PRE -->|"Ajuste estrictamente en cal"| CAL
    CAL --> NPZ_POST
    CAL -->|"Solo familias MARS-TITAN"| STACK
    STACK --> NPZ_POST
    NPZ_PRE -->|"Auditoría PRE vs POST"| M45
    NPZ_POST --> M45
    M45 --> R9
    R9 --> CERT
    CKPT -->|"sync_and_classify_v14_drive.py"| STAGE
    NPZ_PRE --> STAGE
    NPZ_POST --> STAGE
    CERT --> STAGE
    STAGE -->|"rclone + verificación SHA256SUMS"| DRIVE
```

### Mapa de propiedad de componentes y evidencia en código

| Plano | Componente principal | Ruta de código (evidencia primaria) | Líneas inspeccionadas | Responsabilidad exacta y garantía verificada |
|---|---|---|---|---|
| **1. Ingestión** | Panel moderno V14 (`US`, `CN`, `CRYPTO`) | [`scripts/build_modern_panel_v14.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/build_modern_panel_v14.py#L290-L460) | `L290-L460` | Ensambla `base_prices`, `fund_compact`, `news_compact` (`8d`), `charts_compact` (`16d`), `d2_asset_31`, `d2_regime_18`, `v2_full_33`, `noise_purity_16` vía memmaps sin desbordar RAM. |
| **1. Ingestión** | Panel Cripto 24/7 unificado | [`src/mars_titan/data/crypto_unified_v14.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/data/crypto_unified_v14.py#L293) | `L293+` | `UnifiedCryptoPanel` con 431 activos, métricas de derivados y costes propios (`$10M / 8 bps / eta=0.18 / 0 lock`). |
| **2. Sello PIT** | Validador *fail-closed* V14 | [`scripts/validate_dataset_v14.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/validate_dataset_v14.py#L48-L171) | `L48-L171` | Comprueba `day_int < 19723`, SHA-256 de chunks, 17 claves obligatorias, `horizon_mask[:, 0] == target_valid_mask`, cero columnas muertas en `fundamentals`/`physics_v4` y cribado de fuga estrictamente `< first_val_day`. |
| **2. Almacén** | `SessionStore` + `_SlabPool` | [`src/mars_titan/data/session_store_v13.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/data/session_store_v13.py#L29-L120) | `L29-L120`, `L329-L954` | Almacenamiento binario por bloques de columnas con soporte no nulo + deduplicación de columnas constantes por sesión (`30–45%` menos disco) + pool `_SlabPool` sin *aliasing* (`_SlabView.__del__`). |
| **2. Bloques** | `FeatureBlock` y `BlockAugmenter` | [`src/mars_titan/data/dataset_v13.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/data/dataset_v13.py#L305-L370) | `L305-L370`, `L1111-L1354` | Orden canónico `BLOCK_ORDER` (15 bloques), soporte denso v13 y disperso `v14_csr_block_1`, validación de `grid_tickers_sha256` y sello `PRE_2024_EPOCH_DAY`. |
| **3. Modelos** | Orquestador 5 Familias + OMNI + 3MEM | [`scripts/train_and_certify_5families_fp32.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L515-L830) | `L515-L830`, `L4655-L4785` | Construye `F1..F5`, `OMNI_5FAM_APEX` y `3MEM_M8` bajo perfil Blackwell FP32 (`allow_tf32=False, autocast=False`), con reanudación atómica de checkpoints sin clones GPU. |
| **3. Rivales** | Registro y motor unificado V13 | [`src/mars_titan/models/rivals_v13/registry.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/registry.py#L42-L183) | `L42-L183` | Catálogo de 16 competidores SOTA (17 entradas con `Boosting` de scikit-learn) sobre la misma línea temporal `Timeline` sellada (`data.py:40-105`). |
| **5. POST** | `ParetoConformalPostTrainingAligner` | [`src/mars_titan/calibration/pareto_conformal_alignment_v12.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/calibration/pareto_conformal_alignment_v12.py#L1-L160) | `L1-L160`, `L2823-L6152` | Pilares A1 (`WNS-Geo`), A2 (`HEB-MCP + DR-GP`), A3 (`WC-DSCRC + HT-GPD-CP`), A4 (`IVAP + Platt`), A5 (`E-Shift`), A6 (`O-GP-Stack`) + kernels nativos C++17 OpenMP FP64 (`_pareto_native.py` / `pareto_aligner_omp.cpp`). |
| **6. Pack C** | Auditor 45 métricas y 9 protocolos | [`scripts/run_master_38metrics_9robustness_v13_fp32.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/run_master_38metrics_9robustness_v13_fp32.py#L89-L140) | `L1-L180` | Evalúa los 5 grupos (45 métricas `>= 44` obligatorias) y 9 protocolos severos incluyendo perturbación real de entrada `X` sobre checkpoints FP32. |
| **6. Certificación** | Harness estadístico institucional | [`src/mars_titan/evaluation/sota_certification_harness.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/evaluation/sota_certification_harness.py#L85-L247) | `L85-L247` | PBO CPCV con purga/embargo, DSR acumulado, Bootstrap Estacionario, DM HAC + SPA/Romano-Wolf, y 14 puertas simultáneas (`ScorecardThresholds`). |
| **7. Archivo** | Clasificador y archivador Drive `SHA-256` | [`scripts/sync_and_classify_v14_drive.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/sync_and_classify_v14_drive.py#L192-L768) | `L192-L768`, `L1242-L2394` | Bloquea rutas `2024` y credenciales (`_assert_no_holdout_2024`, `_assert_not_credential_path`), construye `SHA256SUMS` y `INDEX.json`/`INDEX.md` para 30/30 ejecuciones verificadas. |

---

## 2. Arquitectura del Pipeline de Datos, 15 Bloques y Sello `< 2024-01-01`

Uno de los principales riesgos históricos en finanzas cuantitativas es la fuga temporal (*lookahead*), el sesgo de supervivencia y la degradación silenciosa por columnas muertas o ausencias sin máscara. El pipeline de datos V14 impone cuatro barreras independientes en construcción, validación, carga y evaluación.

```mermaid
flowchart TD
    subgraph RAW["Fuentes Externas y Paneles Base"]
        P_US["Panel US (delisted-safe + precios + fundamentales PIT + noticias + velas)"]
        P_CN["Panel CN (BaoStock ex-rights causal 1990-1999 + moderno 2000-2023 + CNINFO)"]
        P_CR["Panel CRYPTO 24/7 (Binance Vision + 431 monedas + derivados)"]
    end

    subgraph BUILD["Materialización Streaming (build_session_store_v14.py)"]
        WIN["Ventana Streaming (window=256 sesiones, memmaps float16/float32, 0 GiB pad RAM)"]
        ACT["Máscara Causal active_mask = traded_mask (conserva activos sin etiqueta siguiente)"]
        KEYS["17 Claves Obligatorias V14 (target_valid_mask, horizon_mask, price_raw, adv_usd, is_investable_liq)"]
        WRITER["SessionStoreWriter (dedup_broadcast=True, recorte 30-45% en disco, 0 deriva de bit)"]
    end

    subgraph GATE["Validador Fail-Closed (validate_dataset_v14.py)"]
        G1["Puerta 1: day_int lt 19723 en grid, stores y bloques"]
        G2["Puerta 2: SHA-256 de cada chunk .npy y tickers.json"]
        G3["Puerta 3: horizon_mask[:,0] == target_valid_mask y y[~tv] == 0"]
        G4["Puerta 4: 0 NaN/Inf y 0 columnas muertas en fundamentals (19/19) y physics_v4"]
        G5["Puerta 5: Cribado de fuga |corr(ch, y)| lt 0.10 SOLO en train (lt first_val_day)"]
    end

    subgraph RUNTIME["Acceso Lazy en Entrenamiento (dataset_v13.py + session_store_v13.py)"]
        STORE["SessionStore (OS page cache compartido entre workers)"]
        SLAB["_SlabPool y _SlabView (reciclado refcount-verified, 0 mmap/munmap cliffs, 0 aliasing)"]
        AUG["BlockAugmenter (15 BLOCK_ORDER: quant34_v2, intraday_10tf_v2, quantmind_v2, ta_stat_factor_v14, macro_global_v14, crypto_asset_derivs_v14)"]
    end

    P_US --> WIN
    P_CN --> WIN
    P_CR --> WIN
    WIN --> ACT --> KEYS --> WRITER
    WRITER --> G1 --> G2 --> G3 --> G4 --> G5
    G5 -->|"Escribe VERIFIED.json"| STORE
    STORE --> SLAB
    SLAB --> AUG
```

### Detalle del contrato de canales y bloques V14

1. **Modalidades base en cada sesión (`build_session_store_v14.py:144-205`):**
   - `prices`: características de precios/retornos OHLCV diarios (`24d` en configuración estándar `Omni5FamilyConfig:101`).
   - `fundamentals`: `19` factores fundamentales estrictamente *point-in-time* (fecha de publicación, nunca `period_end`), verificados `19/19` sin columnas muertas (`validate_dataset_v14.py:10, 149-157`).
   - `news`: `news_compact` (`8d`) + bloque disperso CSR `quantmind_v2` (`QuantMindV2CSR`, `quantmind_v2_v14.py:336`).
   - `charts`: `charts_compact` (`16d`, geometría de velas y patrones visuales causales).
   - `macro` + `physics_v4`: `d2_regime_18` (`18d`, replicado por sesión y deduplicado bit-a-bit por `dedup_broadcast=True`) + concatenación `physics_v4 = [d2_asset_31, v2_full_33, noise_purity_16]` (`80d` brutos antes de proyecciones).
   - `modality_mask` y `modality_age`: indicadores binarios y antigüedad por modalidad para tolerar `50–100%` de ausencias sin imputación sintética.
2. **Los 15 bloques acoplables en `BLOCK_ORDER` (`dataset_v13.py:305-321`):**
   `crypto_context`, `crypto_context_v2`, `quant40`, `quant34_v2`, `intraday_10tf`, `intraday_10tf_v2`, `intraday_traj`, `intraday_traj_v2`, `quantmind`, `quantmind_v2`, `century_regime`, `century_regime_v2`, `ta_stat_factor_v14`, `macro_global_v14` y `crypto_asset_derivs_v14`. Los bloques por activo admiten formato denso `[T, N, *shape]` (v13) o formato disperso CSR `v14_csr_block_1` (`indptr.npy`, `asset_ids.npy`, `features.npy`, `mask.npy`), cargados perezosamente como `mmap` de solo lectura seguros para `pickle` en procesos *worker* (`dataset_v13.py:361-369`).
3. **Separación estricta de mercados (`FM-8`) y sellado temporal multicapa:**
   - `PRE_2024_EPOCH_DAY = 19723` (`2024-01-01` UTC) se valida de forma independiente en `load_grid` (`dataset_v13.py:347`), `validate_store_v14` (`validate_dataset_v14.py:91`), `Timeline` (`rivals_v13/data.py:54`), `assert_splits_strictly_pre_2024` (`pareto_v12_sota.py`), `validate_seal_and_market` (`sota_certification_harness.py:93-162`, que rechaza además booleanos, `NaT`, flotantes no enteros y `NaN/Inf`) y `_assert_no_holdout_2024` (`sync_and_classify_v14_drive.py:211`).
   - Los universos `US`, `CN` y `CRYPTO` jamás se mezclan en evaluación (`FM-8`): `CN` incorpora el impuesto de timbre de `10 bps` en venta (`15 bps` por lado efectivo frente a `5 bps` en `US`) y restricción `T+1`, mientras `CRYPTO` aplica física de costes `$10M / 8 bps / eta=0.18 / 0 lock`.

---

## 3. Secuencia Estrictamente Causal por Sesión (Cero Lookahead)

Tanto el motor canónico de sesiones episódicas (`FinancialSession`, `src/mars_titan/memory/financial_session.py:756-1230`, con ejecutor nativo) como los bancos de memoria continua en GPU (`CausalThreeMemoryBank`, `MuPCPrecisionYaadMemory`, `CausalFisherMetricTransport`, `CausalMultiScaleAssetMemoryBank`) obedecen una única regla de oro: **lectura antes de escritura y escritura supervisada exclusivamente tras la maduración de la etiqueta en `t + h`**.

```mermaid
sequenceDiagram
    autonumber
    participant Feed as Flujo de Mercado (Corte t)
    participant Guard as Validador Causal (FinancialSession.step)
    participant State as Estado Confirmado (Generación g - 1)
    participant Model as Núcleo Predictivo (Titans-MAC / 3MEM / F1-F5)
    participant Queue as Cola de Pendientes (pending, max 32768)
    participant Resolve as Resolutor Maduro (_resolve)
    participant Mem as Memoria Episódica M0-M3 / Asociativa / Fast-Weights

    Feed->>Guard: Observaciones del corte t (solo inputs hasta t) + feedback maduro en t
    Guard->>Guard: Verifica cursor, corte t, pruebas de prefijo y sello pre-2024
    Guard->>State: Carga instantánea inmutable g - 1 (banco, matriz A, trazas anteriores a t)
    State-->>Model: Instantánea fija compartida por todos los activos y pasos K
    Model->>Model: Lee M_{t-1}(q), ejecuta atención MAC / bucles K / herramientas sin ver y_t
    Model-->>Guard: Emite predicción y_hat_{i,t}, cuantiles q9 e incertidumbre
    Guard->>Queue: Encola (asset_id, decision_at=t, y_hat_{i,t}, key_inputs) en pending
    Note over Queue,Resolve: La etiqueta y_{i,t} NO existe en t y espera hasta maturity_at = t + h
    Feed->>Resolve: Entrega outcomes maduros (decision_at = t - h, maturity_at hasta t)
    Resolve->>Queue: Empareja cada outcome con su predicción pendiente (rechaza huérfanos)
    Resolve->>Resolve: Calcula error maduro = y_madura - y_hat_emitida y excluye prefijos inválidos
    alt Política de escritura activa (M1/M2/M3 o step_matured GPU)
        Resolve->>Mem: Propone escritura sobre copia (episodio maduro / Huber / actualización asociativa)
    else Política M0 (no_bank) o sin maduros
        Resolve->>Mem: Sin escritura en memoria (mantiene banco vacío o intacto)
    end
    Guard->>Guard: Boundary.before_commit verifica integridad del bundle y conteo observado
    Mem->>State: Publicación ATÓMICA de generación g (visible SOLO a partir de t + 1)
```

### Garantías causales verificadas en ambos motores

- **En `FinancialSession` (`financial_session.py:756-864, 1134-1230`):**
  1. En `step()`, se validan el tipo de evento (`warmup`, `decision`, `settlement`), el reloj `cutoff` y las evidencias de prefijo (`prefixes.evidence`).
  2. La emisión lee únicamente la generación confirmada `g - 1`. Cada predicción emitida entra en la cola `pending` (límite operativo `32768`, transitorio `40960`, líneas `337-338, 1140`).
  3. En `_resolve()`, únicamente las tuplas `(asset, decision_at)` presentes en `pending` cuyas etiquetas han madurado (`maturity_at`) se admiten para calcular `error = item.label.value - prediction.value` (línea `1162`) y proponer actualizaciones al banco episódico (`M1`, `M2`, `M3`) y a la memoria asociativa (`associative`, líneas `1209-1230`).
  4. En el gancho `Boundary.before_commit` (líneas `840-847`), el bundle propuesto se verifica antes de publicar atómicamente la generación `g`, que solo afectará a decisiones futuras (`t + 1`). Si surge cualquier excepción, la sesión se cierra limpiamente sin publicar estado corrupto (`lines 862-864`).
- **En el entrenamiento GPU por sesiones (`ApexSynthesisOperator`, `MarsTitanThreeMemoryV3`, `CausalFisherMetricTransport`, `OrthogonalDualPathSymplecticNet`):**
  - `forward_session(t)` consulta exclusivamente los buffers `*_traces` de sesiones `< t`.
  - `step_matured(...)` actualiza las trazas supervisadas (`MuPCPrecisionYaadMemory`, `CausalThreeMemoryBank`, `CausalNaturalTangentAdaptation`, `GRPO-LOTO`) **después** de emitir las predicciones de `t`, usando solo filas con `target_valid_mask == True`.
  - Se audita sistemáticamente con pruebas de prefijo de 4 pasos e inyección de choques de `±1e12` en `t + 1` verificando diferencia exacta `0.00e+00` en `<= t`.

---

## 4. Máquina de Estados del Ciclo de Vida de Entrenamiento

MARS-TITAN V14 elimina el entrenamiento con número arbitrario de épocas fijas y sustituye la parada heurística por `AdaptiveLearningConvergenceController` (`src/mars_titan/models/mmarrs/dl_lifecycle_masterpiece_sota.py:2097-2760`), endurecido en el commit `aba58f7b` tras detectar que la antigua guarda `erank_collapse_guard` detenía prematuramente modelos en mejora (`ep=3..6`).

```mermaid
stateDiagram-v2
    [*] --> CheckResume : Inicio de trabajo (train_and_certify / V12)
    CheckResume --> ResumeRestore : Existe checkpoint compatible y política coincide
    CheckResume --> JEPAPretrain : Sin checkpoint o política cambiada (fingerprint SHA-256)
    ResumeRestore --> Warmup : Valida model_sd, opt_sd, soup, ema, ctrl (0 clones GPU) y reanuda ep
    JEPAPretrain --> Warmup : Preentrenamiento JEPA / MC-JEPA completado (solo train)

    state "Fase 1 - Warmup (ep menor que effective_min_epochs)" as Warmup {
        [*] --> LinearWarmup : LR lineal [1/W .. 1.0], WD base intacto
        LinearWarmup --> AntiUnderfit : Bloquea erank_collapse_guard y overfit_gap_strikes
    }

    Warmup --> Stable : ep >= effective_min_epochs (default 4)

    state "Fase 2 - Estable (Aprendizaje Activo y Guardas)" as Stable {
        [*] --> TrainEpoch : Bucle de sesiones FP32 + PeriodicASAM (k=4, 0-sync rollback)
        TrainEpoch --> UpdateEMA : Actualiza CausalWeightEMA + FisherWeightedModelSoup (CPU offload)
        UpdateEMA --> ValEval : Evalúa SOLO en val (RankIC + 0.15*ICIR - 0.50*CRPS)
        ValEval --> SaveAtomic : Guarda checkpoint atómico (temp + os.replace) + telemetría
        SaveAtomic --> TrainEpoch : Mejora > min_delta o en ventana grokking_grace
    }

    Stable --> Warmdown : Meseta val (no_improve >= patience, underfit_cleared, accepted_step)
    Stable --> Warmdown : Brecha sobreajuste (overfit_gap_strikes >= patience, sin mejora)
    Stable --> Stopped : Colapso real eRank (erank <= 1.005, estancado, strikes >= erank_patience)
    Stable --> Stopped : Tope de seguridad (ep >= max_epochs)

    state "Fase 3 - Warmdown WSD (warmdown_epochs=3)" as Warmdown {
        [*] --> WSDDecay : Decae LR -> min_lr_ratio y WD -> 0 SOLO en grupos base_wd > 0
        WSDDecay --> AcceptedStepOnly : step_warmdown_optimizer_zero_sync (pasos rechazados NO avanzan decay)
        AcceptedStepOnly --> AccumSWA : Acumula SWA / EMA + mantiene polyak_lr = b_lr
    }

    Warmdown --> Stopped : warmdown_epochs_completed >= warmdown_epochs (converged / overfit_gap)
    Warmdown --> Stopped : ep >= max_epochs (max_epochs_safety_cap)

    state "Fase 4 - Selección Final y Emisión PRE" as Stopped {
        [*] --> CompareWeights : Compara en val (best_val vs CausalWeightEMA vs SWA vs FisherSoup)
        CompareWeights --> EmitPRE : Restaura ganador en val y genera NPZ PRE inmutable (cal + eval)
    }

    Stopped --> [*]
```

### Anatomía de las 6 piezas críticas del ciclo de vida

1. **`AdaptiveLearningConvergenceController` v2 (`dl_lifecycle_masterpiece_sota.py:2098-2758`):**
   - **Puntuación estrictamente en `val`:** `compute_val_composite_score(val_rank_ic, val_icir, val_crps)` con pesos por defecto `icir_weight=0.15`, `crps_weight=0.50`. Nunca observa `cal` ni `eval`.
   - **Protección anti-subajuste:** impide parar antes de `effective_min_epochs` (`default=4`), respeta la ventana `grokking_grace_epochs=2` mientras `loss_rel_drop > 0.05` sin divergencia `train - val`, y no consume paciencia ni marca `is_best` en épocas donde todos los pasos fueron rechazados (`steps_in_epoch == 0`, línea `2516-2545`).
   - **Guarda `erank_collapse_guard` corregida (política v2, líneas `2571-2648`):** sustituyó el antiguo umbral relativo dependiente de dimensión (`min_erank_ratio=0.04`) por un suelo absoluto independiente de `D` (`min_abs_erank=1.005`, `min_erank_ratio=0.0`), y exige conjuntamente que: (a) `ep >= effective_min_epochs`, (b) `not improved and not is_best`, (c) `no_improve_epochs >= 1`, (d) haya ocurrido al menos un paso aceptado, y (e) `erank_collapse_strikes >= erank_patience`. Así, el *Neural Collapse* transversal sano (`eRank in [1.02, 4.5]` para `D=256..4096`) nunca aborta una corrida en mejora.
   - **Warmdown WSD sin sincronización de host (`lines 2289-2390`):** cuando los optimizadores soportan multiplicadores en dispositivo (`_supports_tensor_wd_mult=True`), `step_warmdown_optimizer_zero_sync` impulsa `_wd_lr_mult_t` y `_wd_wd_mult_t` con un tensor escalar 0-D de pasos aceptados; preserva `polyak_lr = b_lr` para que `ScheduleFree` no congele la media de Polyak y mantiene estrictamente `weight_decay = 0.0` en grupos exentos (normas, sesgos, parámetros 1-D).
2. **`PeriodicASAMController` (`wave4_innovations_sota.py:1299-1355`):**
   - Aplica ascenso adaptativo invariante a escala (`T_w = |w| + eta`, `eps = rho * T_w^2 * g / ||T_w * g||_2`) cada `period_k=4` pasos (`+25%` coste frente a `+100%` de SAM completo), 100% vectorizado mediante `torch._foreach_*` sin sincronizaciones CPU-GPU y con *rollback* nativo de cero clones (`found_inf`) para `ScheduleFreeMuonOptimizer`.
3. **`CausalWeightEMA` (`dl_lifecycle_masterpiece_sota.py:224+`) y SWA (`pareto_v12_sota.py`):**
   - Promediado exponencial causal de pesos actualizado sin contaminar métricas de validación y sin sincronizaciones; en `V12.5` el método EMA opera acotado en bytes para evitar picos temporales de `+15 GiB` en `XL_4B` (`scalable_moe_loop_mcjepa_v12.py:588`).
4. **`FisherWeightedModelSoup` (`carbon_verified_winners.py:1976-2030`):**
   - Baricentro riemanniano ponderado por curvatura diagonal de Fisher de validación: `theta_soup = sum_k alpha_k (F_k + eps) theta_k / sum_k alpha_k (F_k + eps)` con `alpha_k = softmax(val_score_k / 0.02)`, `max_snapshots=4`, descarga automática a CPU (`offload_to_cpu=True`) y caída segura a Fisher unitaria cuando falta curvatura.
5. **Reanudación atómica de checkpoints y huella de política (`train_and_certify_5families_fp32.py:4296-4325, 4655-4785`):**
   - `_stopping_policy_fingerprint` calcula un `SHA-256` determinista de 12 hex sobre la política v2 de parada para evitar reutilizar cachés contaminados por la antigua política v1 (`erank_collapse_guard`).
   - `_try_resume_five_family_checkpoint` valida `model_state_dict`, `optimizer_state_dict` (incluidos escalares 0-D `_step_t` re-alojados en el dispositivo correcto tras el parche `7eb9b1df`), `best_sd`, `soup_state`, `conv_ctrl_state` y `weight_ema_state` con **cero copias de respaldo en GPU** y *rollback* atómico ante corrupción; toda escritura en disco usa fichero temporal hermano + `os.replace`.

---

## 5. Calibración Stage-3 POST (Pilares A1–A7) y Evaluador Severo Pack C

La separación **PRE vs POST** constituye un pilar científico central de MARS-TITAN: la red neuronal (PRE) aprende la geometría transversal y temporal de los activos, mientras que la capa de post-entrenamiento (`ParetoConformalPostTrainingAligner`, `pareto_conformal_alignment_v12.py:1-160, 2823-6152`) se ajusta **exclusivamente sobre el split `cal`** y corrige sesgos de amplitud, asimetría de colas, calibración probabilística y rotación de cartera antes de la auditoría final en `eval`.

```mermaid
flowchart TD
    subgraph IN_POST["Entrada Inmutable PRE (cal + eval)"]
        PRE_CAL["Split cal PRE (pred, q9, y, vol, adv, exp, bounds, is_crypto)"]
        PRE_EV["Split eval PRE (congelado, nunca visto en fit)"]
    end

    subgraph PILLARS["ParetoConformalPostTrainingAligner (Pilares A1 a A7)"]
        A1["A1 WNS-Geo: Geometría acotada tanh-MAD + scores normales Blom FP64 si curtosis cal gt 15"]
        A2["A2 HEB-MCP + DR-GP: Estratificación Mondrian Equities vs Crypto + subgrid 24-cfg + EB Newey-West"]
        A3["A3 WC-DSCRC + HT-GPD-CP: Pendiente IRLS Huber + kappa online (s lt t) + q50 isotónica fija + cola PWM-GPD (0 cruces)"]
        A4["A4 IVAP + Platt: Venn-Abers Inductivo O(N log N) mezclado con Platt amortiguado por CV purgada 3-fold en cal"]
        A5["A5 E-Shift: Supermartingala conformal secuencial de Vovk + Shiryaev-Roberts modulando ganancia PID (s lt t)"]
        A7["A7 Capa Nativa: Kernels C++17 + OpenMP IEEE FP64 (pareto_aligner_omp.cpp, paridad lt 1e-12 vs NumPy)"]
        A6["A6 O-GP-Stack: Ensamblado convexo QP con OAS + netting de turnover M x M (solo modelos MARS-TITAN)"]
    end

    subgraph PACKC["Evaluador Severo Pack C (run_master_38metrics_9robustness_v13_fp32.py)"]
        GA["Grupo A: Error Puntual (6: session_mae, pooled_mae, rmse, mse, oos_r2, mase)"]
        GB["Grupo B: Clasificación y Calibración (11: acc, prec, rec, F1, macro_F1, bal_acc, MCC, AUC, LogLoss, Brier, ECE)"]
        GC["Grupo C: Alfa Transversal (4: rank_ic, icir, neutralized_ic, top_quintile_spread_bps)"]
        GD["Grupo D: Economía y Riesgo (14: SR 1x/2x/3x, MaxDD, CAGR, Sortino, WinRate, Exp, Calmar, PF, TO, NetRet, Alpha, CVaR95)"]
        GE["Grupo E: Incertidumbre y Colas (10: CRPS, Pinball, PINAW 80/90, PICP 80/90, VaR05 rate/Kupiec/Christoffersen/CC)"]
        PR9["9 Protocolos de Robustez (P1 WF Q1-Q4, P2 OOS+DM HAC, P3 4-Universos, P4 Regímenes, P5 Estrés 5%, P6 Costes 0.5x-5x, P7 Ablación, P8 Seeds, P9 Perturbación X FP32)"]
    end

    PRE_CAL -->|"fit(cal) únicamente"| A1
    A1 --> A2 --> A3 --> A4 --> A5
    A7 -.->|"Acelera búsqueda de rejilla y métricas FP64"| A2
    A7 -.->|"Acelera calibración conformal"| A3
    PRE_EV -->|"transform(eval) causal"| A5
    A5 -->|"Modelos individuales POST"| A6
    A5 --> GA
    A6 --> GA
    GA --> GB --> GC --> GD --> GE --> PR9
```

### Impacto cuantitativo observado de Stage-3 POST en el archivo verificado de 30 modelos (`INDEX.md`)

En las **30 ejecuciones archivadas y verificadas con `SHA-256`** (`/home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md:27-58`):
- **Calibración probabilística (`ECE`):** reduce sistemáticamente el error de calibración esperado en más de un orden de magnitud en todas las familias `F1..F5`, `3MEM` y `OMNI`: por ejemplo, `F1_apex_synthesis` en `US__moderno` pasa de `ECE = 0.12403` (PRE) a `0.01008` (POST) y en `US__continuo` de `0.12121` a `0.00577`; `F5_apex_synthesis` en `CN__moderno` pasa de `0.13457` a `0.00701`; `F3_apex_synthesis` en `US__moderno` pasa de `0.13311` a `0.00449`.
- **Traducción económica neta (`SR1x`):** `F5_apex_synthesis` escala de `SR1x = +9.53` (PRE) a `+12.60` (POST) en `CN__moderno` y de `+4.45` a `+10.52` en `US__moderno`; `F1_apex_synthesis` sube de `+9.25` a `+11.33` en `US__moderno` y de `+7.77` a `+10.13` en `CN__moderno`; `F3_apex_synthesis` alcanza `+11.46` en `CN__continuo`.
- **Rescate de umbrales direccionales en `V12.5`:** en `CN__continuo`, `V12_5_SYMPLECTIC_FISHER_MCJEPA` tenía `Rank IC = 0.09547` pero `F1 = 0.0000 / MCC = 0.0000` en crudo PRE por sesgo de nivel en la cabeza direccional; tras POST (`A4 IVAP+Platt`), pasa a `F1 = 0.3869`, `MCC = 0.0512`, `ECE = 0.01055`, reteniendo `Rank IC = 0.09270` y mejorando `SR1x` de `+2.68` a `+3.18`.

---

## 6. Mapa de Innovaciones por Subsistema y su Impacto Medible

Siguiendo la directriz de trazabilidad integral, el siguiente diagrama conecta cada innovación de ingeniería, matemática y sistemas con su efecto medible más allá del rendimiento bursátil.

```mermaid
flowchart LR
    subgraph INNOV["Innovaciones de Subsistema (Código Verificado)"]
        I1["IEEE FP32 Estricto (allow_tf32=False, autocast=False, polar-sign FP64 96-iter)"]
        I2["AdaptiveConvergence v2 (min_abs_erank=1.005 + gating estancamiento + WSD 0-sync)"]
        I3["Optimizadores Fused Triton (CautiousOrthoGrad + FactoredCautiousAdamW + PeriodicASAM 0-clone)"]
        I4["Memoria Causal (FinancialSession pending->mature + CausalThreeMemoryBank + HRR atómica)"]
        I5["Calibración Stage-3 POST (A1-A6 ParetoConformal + C++17 OpenMP A7)"]
        I6["Sello Multicapa pre-2024 (validate_dataset_v14 + validate_seal_and_market + _assert_no_holdout_2024)"]
        I7["Sistemas Bare-Metal (SessionStore dedup + _SlabPool + CompactAssetSlotMapper + H2D Streamer + SHA256 Drive)"]
    end

    subgraph EFFECT["Impacto Verificable en el Sistema"]
        E1["Estabilidad Numérica: 0 NaNs/Infs en 30/30 modelos archivados y proyecciones PSD exactas en 53 bits"]
        E2["Salud de Rango y Gradientes: Fin de paradas falsas ep=3..6, pasos rechazados no consumen paciencia ni warmdown"]
        E3["Eficiencia de Memoria y Convergencia: ~8.5 B/param vs 16 B/param AdamW, viable hasta XL_4B y 7.27B en 96-121 GB"]
        E4["Fidelidad Causal: 0.00e+00 sensibilidad a choques +-1e12 futuros y 0.00e+00 paridad online==batch"]
        E5["Calibración Probabilística y Económica: ECE 0.12-0.16 -> 0.003-0.012, 0 cruces de cuantiles, SR1x hasta +12.60"]
        E6["Inmunidad de Holdout: 0 filas >= 2024-01-01 en train/val/cal/eval, separación estricta FM-8 US/CN/CRYPTO"]
        E7["Throughput y Fiabilidad Operativa: -30 a -45% disco, 0 syncs GPU en forward, 30/30 artefactos SHA-256 OK"]
    end

    I1 --> E1
    I2 --> E2
    I3 --> E3
    I3 --> E2
    I4 --> E4
    I5 --> E5
    I6 --> E6
    I7 --> E7
```

---

## 7. Verificación del Lector (*Archify Reader Check*) y No Resuelto / Incertidumbre

- **Comprobación de flujos (Reader Check):**
  - *¿De dónde proviene un `NPZ POST`?* Del `NPZ PRE` congelado de inferencia del modelo, procesado por `ParetoConformalPostTrainingAligner` ajustado solo en `cal` (y opcionalmente agregado por `GPAlphaDecayEnsembleStacker` solo con modelos MARS-TITAN), nunca desde `eval`.
  - *¿Cuándo escribe la memoria episódica o fast-weight supervisada?* Exclusivamente tras madurar la etiqueta en `t + h` (`_resolve` en `FinancialSession` o `step_matured` en las familias GPU), nunca durante `forward_session(t)`.
  - *¿Qué decide el fin del entrenamiento?* Exclusivamente `AdaptiveLearningConvergenceController.step_epoch` alimentado por métricas de `val`, que transita por `warmup -> stable -> warmdown -> stopped` (o parada directa por `erank_collapse_guard` solo si hay colapso absoluto `<= 1.005` con estancamiento validado).
- **No resuelto / Incertidumbre:**
  - En el momento de congelar esta documentación (`HEAD = aba58f7b`), el conjunto de 30 modelos archivados en `INDEX.md` corresponde mayoritariamente a ejecuciones completadas *antes* del despliegue del parche de parada v2 (`aba58f7b`) y de los parches Wave 2 *bare-metal* en el árbol de trabajo; los nuevos reentrenamientos con parada v2 y el estudio controlado 2020–2023 se documentan en la carpeta `05_estudio_controlado_2020_2023_entregable3/` y la línea temporal `00_linea_temporal_investigacion_paso_a_paso/03_campana_v13_v14_diagnosticos_parches_y_hoja_de_ruta.md`.
  - El holdout final de `2024` permanece estrictamente sellado y sin evaluar (`0` accesos confirmados).

# 03. Arquitecturas `V12.5`, `V12.6`, `V12.7` y Taxonomía Completa de los 16 Rivales SOTA

> **Identidad de repositorio (`archify` — evidencia primaria fijada):**
> - **Rama y commit fijado (`HEAD`):** `mmarrs-titan` @ `aba58f7b88879f18e7ffb14fb738a5639c453a19` (incluyendo los componentes *bare-metal* Wave 2 observados en disco en `run_v12_6_*` y `run_v12_7_*`: `CompactAssetSlotMapper` y streamer H2D de ciclo de época).
> - **Alcance:** Arquitectura código-respaldada, diagramas Mermaid y análisis comparativo de las tres generaciones `V12.5`, `V12.6` y `V12.7` junto con la taxonomía íntegra de los **16 competidores SOTA externos** de `src/mars_titan/models/rivals_v13/`.

**Resumen ejecutivo.** La línea `V12` introduce tres innovaciones matemáticas diseñadas para escalar en **IEEE FP32 estricto** desde `16.7M` hasta `7.27B` de parámetros en GPUs Blackwell (`96–121 GB`): `V12.5` combina `MC-JEPA`, `DeepSeek` MoE disperso sin pérdida auxiliar, bucles simplécticos conservadores de volumen (`det(J) === +1`) y contracción bayesiana Fisher Student-t para lograr el mayor `Rank IC` puro de toda la plataforma (`0.09547` PRE / `0.09270` POST en `CN__continuo`); `V12.6` fuerza ortogonalidad exacta de Gram-Schmidt entre un camino lineal de microestructura y el tronco simpléctico respaldado por una tabla GPU compacta de memoria causal por activo (`~5.78 MiB` en US); y `V12.7` cierra la brecha pérdida-métrica optimizando directamente `Net Sharpe` y *turnover* diferenciable (`DecisionFocusedNetSharpeLoss`) mediante neutralización factorial autoadjunta y streaming H2D persistente. Todas ellas se comparan bajo un contrato temporal idéntico (`day_int < 19723`) frente a **16 competidores SOTA** (tabulares, secuenciales, atención inter-acciones, SSM y fundacionales de velas), con nota explícita de cota superior contaminada para `Kronos` (preentrenado hasta `2024-06`).

---

## 1. Arquitectura `V12.5` (`V12_5_SYMPLECTIC_FISHER_MCJEPA`)

**Evidencia primaria en código:** [`src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py:1-170, 199-770`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py#L1-L170) + [`src/mars_titan/models/mmarrs/pareto_v12_sota.py:1-120`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/pareto_v12_sota.py#L1-L120) + [`scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py:236`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py#L236).

`MarsTitanScalableMoELoopNet` se construye sobre cuatro pilares matemáticos co-diseñados para evitar el colapso de rango y el coste cuadrático de memoria a gran escala:
1. **`CompletePScalingLawConfig` (`L98-L132`):** escalado de ganancia residual invariante a profundidad efectiva `1 / sqrt(2 * n_layers * n_loops)`, escalado `muP` por anchura (`lr_hidden = lr_base * d_ref / d_model`) y regularización adaptativa según la razón `sqrt(active_params / n_train_obs)`.
2. **`DeepSeekAuxFreeSparseMoELayer` (`L213-L328`):** expertos compartidos siempre activos (`n_shared`) + expertos enrutados dispersos (`top_k=2`) con balanceo dinámico de sesgos **sin pérdida auxiliar** (`expert_bias += bias_update_speed * sign(target - load_frac)` tras `opt.step()`), evitando interferir con `Rank IC`, `F1` o `MCC`.
3. **`SymplecticLeapfrogLoopCoupler` (`L330-L369`):** divide el estado latente en dos subespacios conjugados `h = [q, p]` (valoración y momento de choque en `R^(D/2) x R^(D/2)`) e integra un paso reversible Stormer-Verlet (`p_{1/2} = p - (dt/2) F(q)`, `q' = q + dt G(p_{1/2})`, `p' = p_{1/2} - (dt/2) F(q')`). Cada subpaso es una transformación de cizalladura con **`det(J_step) === +1.0`**, impidiendo tanto la explosión/desvanecimiento de gradientes como el colapso de rango efectivo (`eRank`) al apilar bucles recursivos.
4. **`MCJEPAPretrainerV12` (`L531+`) + `CausalMarketAwareFactorCascade` + `DecomposedFactorAlphaHead` (`pareto_v12_sota.py:55-120`):** preentrenamiento en `train` con proxy de mercado *leave-one-out* `c_{-i,t}` (descartado en inferencia para `0` fuga), cascada ortogonal de 3 etapas (`FactorGCL` + poda suave `FinMamba` + inyección exógena `CrossLinear`) y cabeza descompuesta `y_hat = mu_m + <B_i, f_m> + alpha_cs` con contracción Fisher Empirical-Bayes Student-t y 9 cuantiles monótonos de Chernozhukov.
5. **`FactoredCautiousAdamWFP32` (`L62-L95, L770+`):** kernel Triton FP32 fusionado con segundo momento factorizado fila/columna y actualización cautelosa solo cuando `m * g > 0` (`~8.5 B/param` frente a `16 B/param` de AdamW), haciendo caber hasta `7.27B` FP32 en `96–121 GB`.

```mermaid
flowchart TD
    subgraph PRETRAIN["Preentrenamiento MC-JEPA (Solo train, c_{-i,t} descartado en inferencia)"]
        MC_IN["Features enmascaradas x_i + proxy de mercado leave-one-out c_{-i,t}"]
        MC_OBJ["u_i = a_phi(z_i) + B_psi(z_i) * g(c_{-i,t}) + VICReg var/cov + InfoNCE residual"]
    end

    subgraph TRUNK["MarsTitanScalableMoELoopNet (IEEE FP32, CompleteP)"]
        IN["x_t [N, d_in] -> in_proj -> FusedRMSNormFP32V2 -> h [N, d_model]"]
        LOOP["Bucle Recursivo l = 1..n_loops: h = h + loop_embeds[l]"]
        MOE["n_layers x DeepSeekAuxFreeSparseMoELayer (Shared SwiGLU + Top-2 Routed + Dynamic Bias sin aux-loss)"]
        SYMP["SymplecticLeapfrogLoopCoupler: split h=[q, p] -> Stormer-Verlet reversible (det(J) === +1.0)"]
    end

    subgraph CASCADE["CausalMarketAwareFactorCascade (O(N*M*D))"]
        C1["Etapa 1 (FactorGCL): Hipergrafo de 12 factores previos + poda suave FinMamba kappa_t"]
        C2["Etapa 2: Hipergrafo latente residual de 32 hiperaristas + GIB bottleneck"]
        C3["Etapa 3 (CrossLinear): Inyección exógena macro ponderada por escalar aprendible -> h_out, e_alpha"]
    end

    subgraph HEAD["DecomposedFactorAlphaHead + Optimizador Triton"]
        DEC["Descomposición Ortogonal: y_hat = mu_m + dot(B_i, f_m) + omega_Fisher * alpha_cs (media 0)"]
        OUT["Salidas: pred, q9 (Chernozhukov monótono), Student-t (sigma, nu), dir_logit"]
        OPT["FactoredCautiousAdamWFP32 (Triton FP32, m*g > 0, ~8.5 B/param)"]
    end

    MC_IN --> MC_OBJ
    MC_OBJ -.->|"Inicializa trunk"| IN
    IN --> LOOP --> MOE --> SYMP
    SYMP -->|"Siguiente iteración l+1 (pesos atados)"| LOOP
    SYMP -->|"h final"| C1 --> C2 --> C3 --> DEC --> OUT
    OPT -.->|"Actualización cautelosa + step_moe_load_biases()"| MOE
```

### Por qué `V12.5` consigue el récord absoluto de `Rank IC` puro (`0.09547` PRE / `0.09270` POST)

- **Evidencia primaria (`INDEX.md:46-49`):**

| Universo (`V12_5_SYMPLECTIC_FISHER_MCJEPA`, `S_17M`) | Épocas (`best`) | `Rank IC` (PRE -> POST) | `F1` (PRE -> POST) | `MCC` (PRE -> POST) | `ECE` (PRE -> POST) | `SR1x` (PRE -> POST) |
|---|---:|---:|---:|---:|---:|---:|
| **`CN__continuo`** | `11` (`7`) | **`0.09547 -> 0.09270`** | `0.0000 -> 0.3869` | `0.0000 -> 0.0512` | `0.00000 -> 0.01055` | `2.68 -> 3.18` |
| **`CN__moderno`** | `11` (`7`) | **`0.08822 -> 0.08299`** | `0.0000 -> 0.4418` | `0.0000 -> 0.0558` | `0.02154 -> 0.01192` | `1.47 -> 2.52` |
| **`US__moderno`** | `9` (`5`) | `0.03445 -> 0.03736` | `0.0000 -> 0.5600` | `0.0000 -> 0.0164` | `0.09703 -> 0.00318` | `-5.79 -> 0.57` |
| **`US__continuo`** | `5` (`1`) | `0.00732 -> 0.00258` | `0.1078 -> 0.5795` | `0.0068 -> 0.0009` | `0.06627 -> 0.01141` | `-7.91 -> -2.95` |

- **Explicación mecánica:**
  1. `MC-JEPA` enseña al tronco a separar choques comunes de mercado (`g(c_{-i,t})`) de las cargas factoriales específicas (`B_psi(z_i)`) antes de ver las etiquetas supervisadas.
  2. La conservación exacta de volumen del integrador simpléctico (`det(J) = +1`) mantiene intacta la geometría transversal durante `11` épocas sin perder rango efectivo ni requerir regularización destructiva.
  3. El balanceo MoE sin pérdida auxiliar (`DeepSeek`) elimina la competencia de gradientes entre el equilibrio de expertos y el ranking transversal (`SoftRankIC` / `LambdaRankIC`).
  4. En el lado no financiero, la tabla demuestra también por qué Stage-3 POST es imprescindible: en crudo PRE, la cabeza direccional de `V12.5` colapsó su umbral (`F1 = 0.0000`, `MCC = 0.0000`) pese a un `Rank IC` extraordinario; el calibrador `A4 (IVAP + Platt)` restauró `F1` a `0.3869–0.5795`, `MCC` a `+0.0512 / +0.0558` en CN y `ECE` hasta `0.00318` en US moderno.

---

## 2. Arquitectura `V12.6` (`V12_6_DUALPATH`: Dual-Path Ortogonal Simpléctico + Tabla Tensorial GPU)

**Evidencia primaria en código:** [`src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py:1-170, 258-680`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py#L1-L170) + [`scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py:92-185`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py#L92-L185).

`OrthogonalDualPathSymplecticNet` resuelve la co-adaptación clásica entre modelos lineales de microestructura diaria y redes profundas mediante **dos innovaciones acopladas**:
1. **Tabla Tensorial GPU Compacta (`CompactAssetSlotMapper` + `CausalMultiScaleAssetMemoryBank`):**
   - En CPU, `CompactAssetSlotMapper` (`run_v12_6_...:92-156`) mapea cronológicamente `asset_ids` dispersos `int64` (incluso negativos o extremos `INT64_MIN/MAX`, sin bucles Python) a índices densos `[0..U-1]` dimensionados estrictamente al catálogo observado `U` (**`~5.78 MiB` en US**).
   - En GPU, el kernel Triton `_causal_ema_bank_group_kernel` (`dual_path_...:51-155`, con *fallback* de prefijo afín segmentado `_segmented_ema_scan_fp32` sin sincronizaciones de host, `L157-170`) mantiene tres EMAs multiescala por activo (`tau` de horizonte corto/medio/largo, exponiendo deltas estrictamente causales `[cur - e1, cur - e2, e1 - e3]` de dimensión `3 * d_mem_proj = 96`) manejando filas duplicadas y filas no finitas en orden cronológico exacto con `O(N * D)` VRAM.
2. **Proyección Ortogonal de Gram-Schmidt (`GramSchmidtOrthogonalDualPathHead`):**
   - Calcula un camino lineal-temporal regularizado `y_lin` (`Path 1`) y un camino profundo simpléctico (`Path 2`: `MarsTitanScalableMoELoopNet`) que emite `alpha_nl`.
   - Proyecta `alpha_nl` ortogonalmente contra `stop_grad(y_lin)` cada día `t`:
     `alpha_perp = alpha_nl - (<alpha_nl, sg(y_lin)> / (||sg(y_lin)||^2 + eps)) * sg(y_lin)`
   - Garantiza exactamente `<y_lin, alpha_perp> == 0` y, por el teorema de Pitágoras, `SNR_total^2 = SNR_lin^2 + SNR_perp^2`, obligando a la red profunda a capturar exclusivamente alfa no lineal complementaria.

```mermaid
flowchart TD
    subgraph CPU_MAP["Mapeo Causal en CPU (CompactAssetSlotMapper, 0 Bucles Python)"]
        RAW_ID["asset_ids int64 dispersos -> searchsorted + mergesort -> slot_ids compactos [0..U-1] + has_dups"]
    end

    subgraph GPU_MEM["CausalMultiScaleAssetMemoryBank (Tabla Tensorial GPU ~5.78 MiB US)"]
        ZSCORE["_cross_sectional_zscore_safe (midpoint shift overflow-proof hasta +-FLT_MAX, clamp [-5, 5])"]
        MPROJ["mem_proj ortogonal [d_in -> d_mem_proj=32]"]
        TRITON["Triton _causal_ema_bank_group_kernel (o _segmented_ema_scan_fp32): 1 programa por slot, 0 host-sync"]
        TABLE["Tabla GPU [U, 3, 32] + seen [U] -> emite deltas [cur-e1, cur-e2, e1-e3] (96d)"]
        CONCAT["Vector Aumentado x_aug = [x_cs ; delta_m] de dimensión d_in + 3 * d_mem_proj"]
    end

    subgraph DUAL["Arquitectura Dual-Path Ortogonal (OrthogonalDualPathSymplecticNet)"]
        P1["Camino 1 (Microestructura Lineal): lin_norm -> lin_head -> y_lin = lin_scale * h_lin"]
        P2["Camino 2 (Profundo Simpléctico): MarsTitanScalableMoELoopNet (MoE + Symplectic Leapfrog + Cascade + Fisher EB) -> alpha_nl, mu_m"]
        GS["Gram-Schmidt Transversal Diario: alpha_perp = alpha_nl - proj_{sg(y_lin)}(alpha_nl) -> dot(y_lin, alpha_perp) == 0"]
        FUSE["Fusión Pitagórica: y_hat = mu_m + lin_weight * y_lin + nl_weight * omega_Fisher * alpha_perp"]
    end

    RAW_ID -->|"slot_ids H2D non_blocking"| TRITON
    ZSCORE --> MPROJ --> TRITON
    TRITON <-->|"Lee < t y actualiza EMA FP32"| TABLE
    ZSCORE --> CONCAT
    TABLE --> CONCAT
    CONCAT --> P1
    CONCAT --> P2
    P1 -->|"sg(y_lin)"| GS
    P2 -->|"alpha_nl"| GS
    P1 --> FUSE
    GS --> FUSE
```

- **Evidencia primaria y diagnóstico honesto (`INDEX.md:50-53`):**
  - En el archivo histórico pre-parche, `V12_6_DUALPATH` (`D=256`) logró `Rank IC = 0.08078` (PRE) / `0.06755` (POST) y `SR1x = +3.26` en `CN__continuo` (`ep=4`), y `+3.77` POST en `CN__moderno` (`ep=3`, saltando desde `-0.48` PRE).
  - En `US__continuo` y `US__moderno`, fue interrumpido prematuramente en `ep=3` por la antigua política de parada y presentó un `val_score` explosivo en `US__continuo` (`-593540069.27909`, fruto de un valor extremo en el escalado antes del parche `_cross_sectional_zscore_safe` con *midpoint shift* y la limpieza de `aba58f7b`). Esto justifica su re-evaluación limpia en la ventana controlada Wave 2.

---

## 3. Arquitectura `V12.7` (`V12_7_DFL_PARETO_APEX` y `V12_7_DFL_SYMP_MOE`)

**Evidencia primaria en código:** [`src/mars_titan/models/mmarrs/dfl_net_sharpe_loss_v12_7.py:1-170, 205-482`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dfl_net_sharpe_loss_v12_7.py#L1-L170) + [`scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py:1-160, 770-837, 1312-1464`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py#L770-L837) + [`scripts/run_v12_pareto_arena_and_gpu_train_fp32.py:86-99`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/run_v12_pareto_arena_and_gpu_train_fp32.py#L86-L99).

`V12.7` ataca directamente el desajuste clásico entre la función de pérdida supervisada (`Huber`/`RankIC`) y la métrica económica real (`Net Sharpe`, `Sortino`, `Turnover`). Entrena dos variantes arquitectónicas —`V12_7_DFL_PARETO_APEX` (`MarsTitanV12ParetoApexNet`, bloques `_V12SwiGLUBlock` + cascada + cabeza descompuesta) y `V12_7_DFL_SYMP_MOE` (`MarsTitanScalableMoELoopNet` con bucles simplécticos + MoE)— sobre ventanas cronológicas contiguas de `W=12` sesiones.

```mermaid
flowchart TD
    subgraph H2D["Streamer H2D Persistente de Ciclo de Época (run_v12_7_...:770-837)"]
        TAG["Etiquetado Crudo _v127_win_id ANTES del filtro min_investable=16 + regla tail lt 4"]
        PIPE["1 hilo lector + 1 CUDA copy stream + 1 par de eventos + slabs pineados (_iter_v12_sessions_h2d)"]
        KEYS["Claves H2D non_blocking: x, macro, y, horizon_mask, asset_ids, exposures, realized_vol, is_investable_liq"]
    end

    subgraph ARCHS["Dos Troncos V12.7 (Strict IEEE FP32)"]
        A1["Variante 1: V12_7_DFL_PARETO_APEX (MarsTitanV12ParetoApexNet: _V12SwiGLUBlock + Cascade + DecomposedHead)"]
        A2["Variante 2: V12_7_DFL_SYMP_MOE (MarsTitanScalableMoELoopNet: DeepSeek MoE + Symplectic Leapfrog + Fisher EB)"]
    end

    subgraph DFL["DecisionFocusedNetSharpeLoss (Ventana Cronológica t = 1..W, W=12)"]
        NEUT["_SelfAdjointNeutralizeFn (VJP Autoadjunto Exacto): Neutralize_t(y_hat_t, exp_t) libre de overflow hasta 0.95*FLT_MAX"]
        WEIGHTS["Cartera Dollar-Neutral Unit-L1: w_t = (a_t - mean(a_t)) / (sum |a_t - mean(a_t)| + eps)"]
        TO["Turnover Diferenciable Alineado por asset_ids: TO_t = sum |w_{i,t} - w_{i,t-1}| (incluye entradas y salidas)"]
        NET["Retorno Neto Diferenciable: r_t = dot(w_t, y_t) - c_eff * TO_t"]
        LOSS["L_DFL = -Sharpe(r) - sortino_w * Sortino(r) - ret_w * mean(r)"]
        RAMP["Rampa Retrasada (_compute_dfl_epoch_schedule): ep1 0.0x -> ep2 0.5x -> ep3+ 1.0x SOLO sobre w_dfl + Anti-Freeze TO >= 0.15"]
    end

    subgraph MULTI["Pérdida Compuesta + Balanceo"]
        MT["StrictFP32MultiTaskLosses (Huber + SoftRankIC + SoftMCC + SoftF1 + 9Q Pinball + Student-t) + FinanceFAMO"]
    end

    TAG --> PIPE --> KEYS
    KEYS --> A1 & A2
    A1 & A2 --> NEUT --> WEIGHTS --> TO --> NET --> LOSS
    RAMP -.->|"Controla peso sin congelar cartera"| LOSS
    LOSS --> MT
    A1 & A2 --> MT
```

### Hallazgo empírico clave de `V12.7`: interacción PRE vs POST (`INDEX.md:54-58`)

| Modelo (`V12.7`) | Universo | Épocas (`best`) | `Rank IC` (PRE -> POST) | `ECE` (PRE -> POST) | `SR1x` (PRE -> POST) | Lectura técnica |
|---|---|---:|---:|---:|---:|---|
| **`V12_7_DFL_PARETO_APEX`** | `CN__continuo` | `4` (`2`) | `0.05834 -> 0.04731` | `0.00027 -> 0.00721` | **`14.55 -> 1.98`** | DFL ya optimiza directamente `w_t` y costes en PRE; re-escalar con `GP` POST sobre-amortigua la señal. |
| **`V12_7_DFL_PARETO_APEX`** | `CN__moderno` | `4` (`3`) | `0.03750 -> 0.03268` | `0.00228 -> 0.01158` | **`14.59 -> 3.65`** | Misma firma: `SR1x` PRE excepcional con `ECE` nativo `0.00228`. |
| **`V12_7_DFL_PARETO_APEX`** | `US__moderno` | `4` (`4`) | `0.03891 -> 0.03527` | `0.02885 -> 0.00722` | **`7.00 -> 6.79`** | En US retiene casi intacto el Sharpe (`7.00 -> 6.79`) mientras mejora `MCC` (`0.0181 -> 0.0426`) y `ECE`. |
| **`V12_7_DFL_SYMP_MOE`** | `CN__continuo` | `4` (`3`) | `0.02042 -> 0.04531` | `0.00112 -> 0.00487` | **`14.96 -> 1.63`** | POST duplica `Rank IC` (`+0.02489`) y eleva `MCC` (`0.0048 -> 0.0291`), reduciendo agresividad de cartera. |
| **`V12_7_DFL_SYMP_MOE`** | `CN__moderno` | `4` (`4`) | `0.04140 -> 0.04545` | `0.00104 -> 0.00664` | **`13.96 -> 2.68`** | Muestra el mayor `val_score` del archivo (`0.54260`), detenido en `ep=4(best=4)` antes del parche v2. |

---

## 4. Taxonomía Completa y Arquitectura de los 16 Rivales SOTA Externos (`rivals_v13`)

**Evidencia primaria en código:** [`src/mars_titan/models/rivals_v13/registry.py:42-183`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/registry.py#L42-L183), [`data.py:24-105`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/data.py#L24-L105), [`torch_rivals.py:30-140`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/torch_rivals.py#L30-L140), [`tabular.py:44-480`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/tabular.py#L44-L480), [`master_official.py:30-120`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/master_official.py#L30-L120), [`kronos.py:1-160`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/rivals_v13/kronos.py#L1-L160) y [`master_cross_stock_sota.py:125-2048`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/baselines/master_cross_stock_sota.py#L125-L2048).

### 4.1 Diagrama Taxonómico de los 16 Competidores SOTA

```mermaid
flowchart TD
    ROOT["16 Competidores SOTA Oficiales (src/mars_titan/models/rivals_v13/registry.py)"]

    subgraph G1["Grupo 1: Control Nulo y Tabulares (4 + 1 extra)"]
        R1["1. Zero (ZeroRival): predicción constante 0.0"]
        R2["2. Ridge (RidgeRival): regresión Ridge transversal"]
        R3["3. LightGBM (LightGBMRival): oficial + hiperparámetros Qlib Alpha158"]
        R4["4. XGBoost (XGBoostRival): oficial + hiperparámetros Qlib Alpha158"]
        R_EX["(Extra en registro: Boosting / HistGradientBoosting de scikit-learn)"]
    end

    subgraph G2["Grupo 2: Series Temporales y Secuenciales Causales (6)"]
        R5["5. DLinear (DLinearCrossSectionBaseline, AAAI 2023): descomposición tendencia + estacional"]
        R6["6. GRU (RecurrentSeqBaseline gru): recurrencia causal por activo"]
        R7["7. LSTM (RecurrentSeqBaseline lstm): recurrencia con celda de memoria"]
        R8["8. CompactTransformer (CompactTransformerBaseline): atención temporal causal"]
        R9["9. PatchTST (PatchTSTSOTA, ICLR 2023): parches temporales independientes por canal"]
        R10["10. TimeMixer (TimeMixerSOTA, ICLR 2024): bloques _PastDecomposableMixingBlock multiescala"]
    end

    subgraph G3["Grupo 3: Atención Inter-Acciones y SSM Financiero (4)"]
        R11["11. iTransformer (iTransformerSOTA, ICLR 2024): atención invertida entre variables (_VariateAttnBlock)"]
        R12["12. MambaStock (MambaStockSOTA, Shi 2024): espacio de estados selectivo (_SelectiveSSMBlock)"]
        R13["13. MASTER_CrossStock (MasterCrossStockSOTA): reimplementación con MarketStatusGate + InterStockCrossAttention"]
        R14["14. MASTER_Official (MasterOfficialRival): SJTU-DMTai/MASTER commit de8f5855, master.py sin modificar (SHA-256)"]
    end

    subgraph G4["Grupo 4: Fundacionales de Velas OHLCV (2 — Cota Superior Contaminada)"]
        R15["15. Kronos_ZeroShot (KronosZeroShotRival): shiyu-coder/Kronos AAAI 2026, pesos NeoQuasar congelados"]
        R16["16. Kronos_FineTuned (KronosFineTuneRival): Kronos ajuste fino oficial sobre velas OHLCV"]
    end

    ROOT --> G1
    ROOT --> G2
    ROOT --> G3
    ROOT --> G4
```

### 4.2 Arquitectura del Motor Común de Ejecución Justa (`rivals_v13`)

Para que toda comparación frente a MARS-TITAN sea científicamente honesta, los 16 rivales comparten el mismo motor cronológico sellado (`Timeline`), precisión **IEEE FP32** comprobada (`assert_fp32_module`), misma pérdida base en los rivales PyTorch propios (`Huber 0.02 + 0.35 Rank + 0.25 Pinball 9Q`, `torch_rivals.py:38-40`), misma regla de parada temprana sobre IC de validación (`EarlyStopper`, `engine.py:107`) y exactamente el mismo post-entrenamiento `ParetoConformalPostTrainingAligner` y auditoría Pack C de 45 métricas.

```mermaid
flowchart LR
    STORE["SessionStore V14 (pre-2024, day_int lt 19723)"]
    TL["Timeline Cronológico (train -> val -> cal -> eval, assert_days_sealed)"]
    WIN["CausalWindowBuilder: ventana [T, N, F+1] alineada por asset_ids (ausente -> 0 + flag 0) + prefetch ThreadPool"]
    OHLCV["Velas OHLCV Crudas pre-2024 (open, high, low, close, volume, amount) SOLO para Kronos"]

    subgraph EXEC["Ejecución Unificada (rivals_v13/engine.py)"]
        TAB["Tabulares CPU: Zero / Ridge / LightGBM / XGBoost"]
        WT["WindowTorchRival FP32: DLinear / GRU / LSTM / CompactTransformer / PatchTST / iTransformer / TimeMixer / MambaStock / MASTER_CrossStock"]
        MO["MasterOfficialRival: RobustZScoreNorm train + DropExtreme 5% + CSZScoreNorm + Adam 1e-5"]
        KR["KronosZeroShot / KronosFineTune: Tokenizer + Predictor NeoQuasar (HF_HUB_OFFLINE=1, SHA-256)"]
    end

    NPZ["SplitPredictions NPZ PRE inmutable (cal + eval)"]
    POST["Idéntico ParetoConformalPostTrainingAligner (solo cal) -> Evaluador Pack C (45 métricas + 9 protocolos)"]

    STORE --> TL
    TL -->|"Features de sesión"| TAB
    TL --> WIN --> WT
    WIN -->|"Concatena contexto mercado [N, T, d_feat + d_ctx]"| MO
    OHLCV --> KR
    TAB --> NPZ
    WT --> NPZ
    MO --> NPZ
    KR --> NPZ
    NPZ --> POST
```

### 4.3 Catálogo Detallado de Especificaciones de los 16 Competidores SOTA

| # | `rival_id` | Familia (`registry.py`) | Clase / Módulo exacto | Origen | Entradas y preprocesado | Notas arquitectónicas y verificación |
|---:|---|---|---|---|---|---|
| 1 | **`Zero`** | `zero` | `ZeroRival` (`tabular.py:44`) | Propio | Ninguna | Control nulo (`y_hat = 0.0`) para verificar `OOS R2`, `MASE` y costes base. |
| 2 | **`Ridge`** | `ridge` | `RidgeRival` (`tabular.py:56`) | Propio | `prices+fundamentals+news+charts+physics_v4+modality_mask` + macro | Regresión Ridge transversal lineal; salida escalada en `val`. |
| 3 | **`LightGBM`** | `lightgbm` | `LightGBMRival` (`tabular.py:428`) | Oficial | Mismas entradas V14 | Biblioteca oficial LightGBM con receta del benchmark **Qlib Alpha158**. |
| 4 | **`XGBoost`** | `xgboost` | `XGBoostRival` (`tabular.py:480`) | Oficial | Mismas entradas V14 | Biblioteca oficial XGBoost con receta del benchmark **Qlib Alpha158**. |
| 5 | **`DLinear`** | `window_torch` | `DLinearCrossSectionBaseline` (`master_cross_stock_sota.py:852`) | Propio | Ventana causal `[T, N, F+1]` | Descomposición lineal tendencia + residuo (Zeng et al., AAAI 2023). |
| 6 | **`GRU`** | `window_torch` | `RecurrentSeqBaseline("gru")` (`L740`) | Propio | Ventana causal `[T, N, F+1]` | Referencia secuencial recurrente del Entregable 2 en FP32. |
| 7 | **`LSTM`** | `window_torch` | `RecurrentSeqBaseline("lstm")` (`L740`) | Propio | Ventana causal `[T, N, F+1]` | Referencia recurrente con puertas de memoria del Entregable 2. |
| 8 | **`CompactTransformer`** | `window_torch` | `CompactTransformerBaseline` (`L627`) | Propio | Ventana causal `[T, N, F+1]` | Transformer temporal causal compacto (`_CausalTemporalBlock`). |
| 9 | **`PatchTST`** | `window_torch` | `PatchTSTSOTA` (`L1169`) | Propio | Ventana causal `[T, N, F+1]` | Tokenización por parches temporales independientes (Nie et al., ICLR 2023). |
| 10 | **`iTransformer`** | `window_torch` | `iTransformerSOTA` (`L1038`) | Propio | Ventana causal `[T, N, F+1]` | Atención invertida sobre la dimensión de variables (`_VariateAttnBlock`, Liu et al., ICLR 2024). |
| 11 | **`TimeMixer`** | `window_torch` | `TimeMixerSOTA` (`L1355`) | Propio | Ventana causal `[T, N, F+1]` | Mezcla multiescala descomponible (`_PastDecomposableMixingBlock`, Wang et al., ICLR 2024). |
| 12 | **`MambaStock`** | `window_torch` | `MambaStockSOTA` (`L1539`) | Propio | Ventana causal `[T, N, F+1]` | Modelo selectivo de espacio de estados en PyTorch (`_SelectiveSSMBlock`, Shi 2024). |
| 13 | **`MASTER_CrossStock`** | `window_torch` | `MasterCrossStockSOTA` (`L439`) | Propio | Ventana `[T, N, F+1]` + contexto mercado | Reimplementación con `MarketStatusGate` y `InterStockCrossAttention` por hitos (`O(N*R)`). |
| 14 | **`MASTER_Official`** | `master_official` | `MasterOfficialRival` (`master_official.py:50`) | **Oficial** | Ventana `[N, T, d_feat+d_ctx]` + `RobustZScoreNorm` train (mediana/MAD, recorte `3`) | Código oficial `SJTU-DMTai/MASTER` (`de8f5855`), `master.py` + `base_model.py` verificados por `SHA-256`; `d_model=256`, `t_nhead=4`, `s_nhead=2`, `dropout=0.5`, `beta=2.0`, Adam `1e-5`, `DropExtreme 5% + CSZScoreNorm`. |
| 15 | **`Kronos_ZeroShot`** | `kronos_zeroshot` | `KronosZeroShotRival` (`kronos.py`) | **Oficial** | Velas diarias crudas `OHLCV + amount` (`< 2024-01-01`) | Código oficial `shiyu-coder/Kronos` (`67b630e6`, AAAI 2026) + pesos `NeoQuasar` (`mini`/`small`/`base`, `HF_HUB_OFFLINE=1`, verificados por `SHA-256`), inferencia autorregresiva sin ajuste fino. **Ver advertencia de cota superior abajo.** |
| 16 | **`Kronos_FineTuned`** | `kronos_finetune` | `KronosFineTuneRival` (`kronos.py`) | **Oficial** | Velas diarias crudas `OHLCV + amount` (`< 2024-01-01`) | Ajuste fino oficial del predictor `Kronos` sobre `train` pre-2024. **Ver advertencia de cota superior abajo.** |

*(Nota de inventario: `registry.py:60-66` incluye adicionalmente la entrada `boosting` —`BoostingRival`, `HistGradientBoosting` de scikit-learn— elevando `RIVAL_NAMES` a 17 entradas totales cuando se añade a los 16 competidores SOTA canónicos anteriores.)*

> [!WARNING]
> **Nota Obligatoria de Cota Superior Contaminada para `Kronos_ZeroShot` y `Kronos_FineTuned` (`src/mars_titan/models/rivals_v13/kronos.py:7-10, 45-50`):**
> El artículo original de Kronos (`arXiv:2508.02739`, sección *forecasting task setup*) declara explícitamente que **"the pre-training data for Kronos extends up to June 2024"** (`PRETRAIN_DATA_END = "2024-06"`) e incluye bolsas de **Shanghái y NASDAQ** entre los mercados vistos durante el preentrenamiento. En consecuencia, aunque nuestro adaptador filtra las velas de entrada estrictamente a `< 2024-01-01`, **los pesos oficiales `NeoQuasar` ya han visto las velas históricas de nuestros splits `val`, `cal` y `eval` (todos anteriores a 2024)**. Por rigor metodológico, cualquier métrica de `Kronos_ZeroShot` y `Kronos_FineTuned` en evaluaciones pre-2024 **NO constituye una comparación fuera de muestra limpia**, sino una **cota superior optimista que favorece a Kronos**; el contraste estrictamente limpio frente a Kronos solo existirá sobre datos posteriores a junio de 2024 (fuera de la evaluación sellada de este entregable).

---

## 5. Verificación del Lector y No Resuelto / Incertidumbre

- **Comprobación de flujos (Reader Check):**
  - *¿Por qué `V12.5` y `V12.7` exhiben comportamientos tan distintos entre `Rank IC` y `SR1x` PRE?* `V12.5` maximiza representación transversal limpia (`MC-JEPA` + `Symplectic` + `MoE` sin pérdida auxiliar -> `Rank IC = 0.09547`), mientras `V12.7` retropropaga directamente el `Net Sharpe` tras costes y *turnover* (`DecisionFocusedNetSharpeLoss` -> `SR1x` PRE hasta `+14.96` en `CN__continuo`).
  - *¿Comparten los 16 rivales las mismas reglas de integridad temporal que MARS-TITAN?* Sí: todos los rivales propios y `MASTER_Official` consumen `Timeline` con `assert_days_sealed` (`day_int < 19723`), `assert_fp32_module` y el mismo alineador `ParetoConformalPostTrainingAligner` ajustado solo en `cal`. La única asimetría externa documentada es el preentrenamiento hasta `2024-06` de los pesos oficiales de `Kronos`.
- **No resuelto / Incertidumbre:**
  - En `/home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md:23`, el contador de la fila `RIVALS_SOTA` es `0` en la instantánea archivada de los 30 modelos propios; la ejecución completa de los 16 rivales sobre la ventana controlada `2020–2023` (`v14_window_2020_2023`) se planifica tras el despliegue de Wave 2 (`board #1459`, `#1461`) y sus resultados se recogerán en la carpeta `05_estudio_controlado_2020_2023_entregable3/`.

# MARS-TITAN V15 (Wave-4) — Dossier Científico, Matemático y Bare-Metal para Tribunal: Geometría de Pérdida, Caza Formal de Defectos, Trazabilidad Cero-Sync, Escala Blackwell `500M / 1B / 4B` y Verificación GPU Post-Fix (`35` Épocas · `45` Métricas · `nsys`)

> **Resumen Ejecutivo (2 frases):** Este dossier de defensa académica documenta, demuestra matemáticamente y verifica en vivo sobre `NVIDIA GB10` (`sm_121`, `121,69 GiB` de memoria unificada con techo duro `<= 117,0 GiB`, `PyTorch 2.14.0+cu130`) y compilación *bare-metal* triple arquitectura (`sm_90` H100 · `sm_120` RTX PRO 6000 · `sm_121` DGX GB10) la **Ola 4 (Wave-4)** de **MARS-TITAN V15**: `4` innovaciones matemáticas ortogonales de geometría y observabilidad (`IG-DLR-Head`, `SpecLip-Comp`, `HED-ProperLoss` y `ZeroSync-TraceBreaker` junto a `V15ZeroSyncTraceHub`), la caza y cierre formal de **`18` bugs de núcleo (`W4-BUG-01..18`)**, **`6` bugs de campañas de 20 épocas (`EXP-20EP-BUG-01..06`)**, **`15/15` contraejemplos formales de invariantes implícitos (`CE-01..CE-15`)**, **`6` bugs de 35 épocas y escala `1B` (`EXP-35EP-BUG-01..06`)** y **`7` bugs de memoria Blackwell `4B` (`MEM-BUG-01..07`)**, culminando en kernels Triton de optimizador `IEEE FP32` puro (`24/24` *cubins* con `PTX .ftz = 0` y `0 B` de pila) y en la **recertificación GPU post-fix completa (`#3240`)**. Todas las pruebas se ejecutaron bajo precisión estricta `#1934` (`9/9` banderas `fp32_precision == "ieee"`, cero `TF32`/`BF16`/`FP16`/`FP8`/`complex*`/`cuSOLVER`) y con la cámara **`Mode B` (`>= 2024-01-01T00:00:00Z`) 100 % sellada**, logrando eliminar el choque `10×` de la época 29 (`+74 %..+321 % -> 0,931×..1,192×`), acelerar `F5` **`3,61×`** con **`5,01×` menos VRAM** (`628,1 -> 125,4 MiB`), ejecutar en vivo los modelos **`500M` (`F5`) y `~1,0B` (`F1 930,5M` y `F5 942,8M`) por defecto sin atajos** (`17,81..19,78 B/p` pre-enfriamiento, `24,31..26,86 B/p` con `WSD+BEMA` activo, `+0 B/p` en `opt.eval()`, **`0` OOM**) y certificar el despliegue `4,0B` en `FP32` puro sobre `1×/2× RTX PRO 6000` (`96/192 GiB`) y `H100` (`80 GiB`) frente al bloqueo *fail-closed* de `bema_cpu_offload` en memoria unificada `DGX GB10`.

> [!IMPORTANT]
> **Declaración de Honestidad Científica Brutal y Frontera Epistemológica (Wave-4 · `2026-12-09`):**
> 1. **`Mode B` (`>= 2024-01-01T00:00:00Z`) permanece `100 %` SELLADO y virgen:** Ningún entrenamiento, búsqueda de hiperparámetros (HPO), calibración ni evaluación de Wave-4 ha accedido a una sola sesión de `2024–2026`. Todos los recibos verifican sellado bitemporal estricto (`DS2_US_2008_GFC` `max_epoch_day = 14,162 < 19,723`, SHA-256 `dce5578f47ed716e807dcc1058c9494460d60b68cacf48b0b960c936e481ed0f`; `DS1_US_1987_BLACK_MONDAY` `max_epoch_day = 6,517 < 10,957`; HPO `2018–2019` `max_epoch_day = 18,222 < 19,723`), con sonda activa de inyección `2024-01-01` bloqueada de forma determinista (`HPOSealViolationError`).
> 2. **Qué demuestran —y qué NO reclaman— las campañas de `20` y `35` épocas de Wave-4:** Las corridas completas de `35` épocas (`420` pasos por familia sobre `DS2_US_2008_GFC` y `DS1_US_1987_BLACK_MONDAY` a `D=64, L=2`) y los barridos en vivo `500M` / `~1,0B` / micro-banco `D=5120` son **certificaciones controladas de ingeniería numérica, convergencia de pérdidas propias, estabilidad de gradientes por órgano, trazabilidad cero-sync, perfilado GPU (`nsys`/`torch.profiler`/`cuobjdump`) y contrato de memoria en `Mode A`**. **NO constituyen todavía una campaña predictiva completa sobre el 100 % de los corpus `DS1` (`36,787` sesiones) y `DS2` (`15,246` sesiones) ni reclaman alfa productivo definitivo.**
> 3. **Transparencia total sobre dos compromisos técnicos reales medidos en `#3240`:**
>    - **Compromiso de lanzamientos en anchura pequeña (`D=64`) vs. ganancia en escala `1B`:** El particionado puntual de `12` bandas `frexp` en [`ssa_temporal.py`](../../src/mars_titan/v15/kernels/ssa_temporal.py) que cerró al `100 %` la fuga causal de claves enmascaradas (`P0-2`) añade `~11,900` micro-kernels elementales por paso a `D=64`, elevando el tiempo de `35` épocas en `F1..F4` a `D=64` (`F1: 237,7 s -> 446,1 s`, lanzamientos `23,279 -> 44,002`). En cambio, en escala productiva **`~1,0B` (`1B_F1`, `930,5M`, `52,16 TFLOP/paso`)**, el cómputo matricial domina por completo y el paso completo corre **`13,0 %` MÁS RÁPIDO** (`7,133,9 ms -> 6,203,9 ms/paso`, lanzamientos `57,415 -> 48,035`)!
>    - **Restricción de contadores de hardware en `ncu`:** Al invocar NVIDIA Nsight Compute (`/usr/local/cuda/bin/ncu --set basic --kernel-name regex:_sf_muon_bema_commit --launch-count 1`), el núcleo Linux del host devolvió código `1` con **`ERR_NVGPUCTRPERM = True`** (`RmProfilingAdminOnly=1`, acceso a contadores de rendimiento reservado a administrador). Se informa con honestidad absoluta sin intentar ningún tipo de evasión; la certificación completa de registros, pila, SMEM e instrucciones ISA se realizó por el canal oficial no privilegiado **`cuobjdump --dump-resource-usage --dump-sass`** sobre **`144/144` *cubins* Wave-3/4** y **`24/24` *cubins* de optimizador Triton** (`sm_90`/`sm_120`/`sm_121`).

---

## 0. Glosario Pedagógico Sin Jerga Oscura y Mapa Global de MARS-TITAN V15 (Waves 1–4)

Para que cualquier miembro de un tribunal multidisciplinar (matemática aplicada, ingeniería de sistemas, aprendizaje automático o finanzas cuantitativas) pueda auditar cada ecuación y cada tabla sin tropezar con siglas opacas, definimos en español llano todos los términos técnicos estructurales de Wave-4:

| Término técnico | Significado en palabras sencillas (sin jerga oscura) | Fórmula matemática o contrato exacto en V15 |
| :--- | :--- | :--- |
| **`CRPS`** (*Continuous Ranked Probability Score*) | Métrica que mide la calidad completa de una predicción probabilística (no solo la media, sino toda la forma de la distribución y sus colas). Es una **regla estrictamente propia**: solo se minimiza diciendo la verdad exacta sobre la distribución real. | $\operatorname{CRPS}(F, y) = \int_{-\infty}^{\infty} (F(u) - \mathbb{1}[y \le u])^2\,\mathrm{d}u = \mathbb{E}_F|X - y| - \frac{1}{2}\mathbb{E}_{F\otimes F}|X - X'| \ge 0$ sobre los `19` cuantiles + átomo de ruina (`20` átomos). |
| **`Newton–Schulz` (`NS-5` / *Polar Express*)** | Método iterativo puramente matricial (solo multiplicaciones `bmm`/`baddbmm`, cero `cuSOLVER`) que convierte una matriz de gradientes en la matriz ortogonal más cercana (todos sus valores singulares iguales a `1`), evitando que unas direcciones dominen sobre otras. | $X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$ con $(a, b, c) = (3.4445, -4.7750, 2.0315)$ (`arXiv:2505.16932`). |
| **`WSD (1-sqrt)`** (*Warmup–Stable–Decay*) | Calendario de tasa de aprendizaje en tres fases: calentamiento breve (`5 %`), meseta estable larga (`75 %`) y enfriamiento final (`20 %`) con forma $1 - \sqrt{s}$ (`arXiv:2405.18392`) que permite detener o continuar entrenamientos largos sin reiniciar desde cero. | $\eta(t) = \eta_{\max} \cdot \left(r_{\min} + (1 - r_{\min})(1 - \sqrt{s_t})\right)$ para $s_t \in [0, 1]$ en el último `20 %` de pasos (`ep 29..35`). |
| **`BEMA`** (*Bias-Corrected Exponential Moving Average*) | Promedio móvil exponencial de pesos corregido de sesgo (`arXiv:2508.00180`) que se activa **perezosamente solo en el enfriamiento** (ahorrando `8 B/parámetro` durante el `80 %` del entrenamiento) para estabilizar la solución final sin el retraso clásico del EMA. | $m_k = (1 - w_k) m_{k-1} + w_k x_k$, $\quad \hat{\theta}_k^{\text{BEMA}} = m_k + \alpha_k (x_k - \theta_{t_0})$, asignando memoria solo al entrar en `cooldown`. |
| **`FM-8`** (Aislamiento Duro por Mercado e Instrumento) | Candado estructural que impide mezclar datos, estadísticas, gradientes o pesos de normalización entre mercados distintos (EE. UU., China acciones-A y Cripto) o tipos de instrumento. Mantiene `9` cohortes legales y reserva el código `-1` para relleno (`PAD`). | $p = 16 \cdot \text{market\_id} + \text{instrument\_type} \in \{17, 18, 22, 23, 35, 38, 39, 52, 53\}$, con fuga cruzada verificada **`0.000e+00`** y `PAD = -1` en cuarentena. |
| **`μP` y `Complete(d)P`** (*Maximal Update Parameterization*) | Leyes matemáticas de escalado (`arXiv:2203.03466`, `2505.01618`, `2512.22382`) que ajustan inicializaciones y tasas de aprendizaje cuando crecemos el modelo de ancho `D=64` a `D=2560` o `D=5120`, logrando que los hiperparámetros óptimos se transfieran sin rebuscar. | $\eta_{\text{AdamW,hid}} \propto D_0/D$, $\eta_{\text{Muon}} = \text{cte}$ con dualidad modular $\sqrt{d_{\text{out}}/d_{\text{in}}}$, residuo $\propto L^{-\alpha}$ (`CoordinateCheck |slope| <= 0.0727 << 0.15`). |
| **`TwoSum` y `EFDD`** (*Error-Free Double-Double*) | Truco exacto de coma flotante (Knuth) que captura en una segunda variable `lo` los bits perdidos al sumar un número grande con uno pequeño, obteniendo `~106 bits` de precisión exacta sin desbordar ni cancelar dígitos. | $(s, e) = \operatorname{TwoSum}(a, b)$ en `6` operaciones IEEE tales que $s = \operatorname{fl}(a + b)$ y $s + e = a + b$ exactamente en $\mathbb{R}$. |
| **`PTX .ftz`** (*Flush-To-Zero* en ensamblador GPU) | Bandera de compilación GPU que convierte a cero los números subnormales muy pequeños (`< 1.18e-38`) para ganar velocidad a costa de romper el estándar IEEE-754. En V15 está **prohibida (`PTX .ftz = 0`)** para garantizar paridad bit a bit `0-ULP` con PyTorch `FP32`. | `enable_reflect_ftz=False` + `libdevice.fmul_rn/fadd_rn/fsub_rn` $\implies$ `0` instrucciones `.ftz.f32` verificadas en `24/24` *cubins* con `cuobjdump`. |
| **`IG-DLR-Head`** (*Information-Geometric Dual Low-Rank Head*) | Precondicionador de gradiente natural en el cabezal final que corrige la distorsión entre características muy correlacionadas (número de condición $\kappa = 6{,}400 \to 1.0000$) usando inversas exactas de Sherman–Morrison sin invocar `cuSOLVER`. | $\Delta W_{\text{nat}} = F_L^{-1} G F_R^{-1}$ actualizado mediante recursión de rango 1 libre de `eigh`/`svd` (`gradcheck = PASS`). |
| **`SpecLip-Comp`** (*Compositional Spectral Lipschitz Governor*) | Regulador global que reparte un presupuesto acotado de «pendiente máxima» (constante de Lipschitz) entre todos los órganos encadenados de la red mediante certificados superiores de Schatten-$2^{K+1}$, impidiendo explosiones multiplicativas del Jacobiano. | $\|W\|_2 \le \left(\operatorname{Tr}((W^\top W)^{2^K})\right)^{1/2^{K+1}}$, con $\prod_m (1 + c_m) \le L_{\text{target}}$ (`880.86 / 3.3e93 -> 1.22 <= 3.00`). |
| **`HED-ProperLoss`** (*Heavy-Tail Energy Distance*) | Pérdida probabilística multivariante que evalúa simultáneamente la dependencia conjunta entre horizontes temporales y entre activos de la misma cohorte `FM-8` bajo colas pesadas Student-$t$, evitando que el modelo ignore desplomes sincronizados. | $\operatorname{ES}_\beta(P, y) = \frac{1}{M}\sum_m \|Y^{(m)} - y\|_2^\beta - \frac{1}{2M^2}\sum_{m,m'} \|Y^{(m)} - Y^{(m')}\|_2^\beta \ge 0$, en bloques de `512` filas (`0.34 GiB` a `N=15,030`). |
| **`ZeroSync-TraceBreaker` y `V15ZeroSyncTraceHub`** | Disyuntor y registrador criptográfico encadenado por `SHA-256` que detecta corrupción silenciosa de datos (`SDC`) y picos de curtosis espacial en GPU mediante máscaras de bits `uint64` **sin frenar nunca la GPU con sincronizaciones hacia la CPU**. | Curtosis espacial de Pébay (`673.8×` más sensible que la norma L2) + máscara de fallos en GPU (`0x0000` en `175/175` épocas) + reversión atómica `0-sync`. |
| **`Venn–Abers`, `Split-CQR`, `ACI` y `CAOCRC`** | Cuatro capas de calibración estadística post-entrenamiento (`SFT`) que convierten salidas crudas de la red en probabilidades fieles (`ECE` bajo) e intervalos adaptativos (`PICP` cercano al nominal) con control riguroso de abstención bajo retraso de madurez. | `Venn–Abers` (regresión isotónica multicalibrada $O(N\log^2 N)$), `Split-CQR` (cuantiles conformales partidos), `ACI` (actualización online del nivel $\alpha_t$) y `CAOCRC` (cola de madurez + propensión IPW $1/\pi_t$). |

### Diagrama 1 — Arquitectura End-to-End Completa de MARS-TITAN V15 (Waves 1–4 Integradas)

```mermaid
flowchart TD
    subgraph L0["Capa 0: Corpus Bitemporales Sellados (Mode A < 2024-01-01Z | Mode B 2024+ Sellado)"]
        DS1["DS1 Siglo Continuo (1926-2023 Mode A: 48,791 inst, 36,787 ses, 67.85M filas, 15,030 pico)"]
        DS2["DS2 Moderno Multimodal (2000-2023 Mode A: 21,049 inst, 15,246 ses, 46.38M filas, 15,030 pico)"]
        DEN["Denoising Causal v2 (6 etapas, 78.08x supresion) + DatasetEraAdapter (EraTag {-1,0,+1})"]
        DS1 --> DEN
        DS2 --> DEN
    end

    subgraph L1["Capa 1: Tronco Canonico 5 Familias (Registro Cerrado F1..F5, FM-8 = 0.000e+00)"]
        FAM["5 Familias Canonicas (F1 Titans, F2 Holonic SO2, F3 Looped MoE, F4 ODE+32Tools, F5 Apex)"]
        SSA["DualSSABridge + ssa_temporal (12-bandas frexp + K1 2-limbs, 0 host syncs)"]
        W3["Wave-3 Suite (35 innovaciones, KMFPR -93.75% hoist FP64, Triton EFDD RMSNorm)"]
        DEN --> FAM --> SSA --> W3
    end

    subgraph L2["Capa 2: Wave-4 Geometria, Perdida Multivariante y Trazabilidad Cero-Sync"]
        W4["V15Wave4LossAndTraceSuite (IG-DLR-Head + SpecLip-Comp + ZeroSyncTraceBreaker)"]
        UHH["UnifiedHorizonHead (12H x 19Q + Atomo Ruina, 0-sync default) + CRPS_mix FP64"]
        HED["HEDProperLoss (Energia Multivariante chunk=512, 0.34 GiB a N=15,030)"]
        HUB["V15ZeroSyncTraceHub (Bitmask uint64 en GPU + Ledger JSONL SHA-256 encadenado)"]
        W3 --> W4 --> UHH
        W4 --> HED
        W4 --> HUB
        UHH --> HUB
    end

    subgraph L3["Capa 3: Optimizacion Pure-IEEE FP32 Triton y Escala Blackwell 500M / 1B / 4B"]
        OPT["ScheduleFreeMuonOptimizer (WSD 1-sqrt + Lazy BEMA + Techo Ep-29 + 0 B/p eval)"]
        TRI["Kernels Triton Commit (24/24 cubins sm_90/120/121, PTX .ftz=0, 0 B stack)"]
        MEM["Politica Memoria (DGX GB10 <= 117 GiB Unificada vs RTX PRO 6000 96/192G + BEMA Offload)"]
        UHH --> OPT --> TRI --> MEM
        HED --> OPT
    end

    subgraph L4["Capa 4: Post-Entrenamiento Calibrado SFT, Entornos RL C++20 y Auditoria 45 Metricas"]
        SFT["SFT Calibracion (VennAbers -73..-87% ECE + Split-CQR + Online ACI + CAOCRC)"]
        RL["RL Verificable (WorldStepperV3SoA C++20 56.42x + MinimaxCVaR + TC-LOO-GRPO + CI-KNE)"]
        M45["Motor 45 Metricas + Certificacion Estadistica (DSR_BLP + CSCV-PBO + nsys + cuobjdump)"]
        MEM --> SFT --> RL --> M45
    end
```

---

## Parte I — Las 5 Familias Canónicas (`F1–F5`), Pipeline `DS1`/`DS2` Sin Topes y Auto-Dimensionado Efectivo

### 1.1 Contrato Cerrado de `5` Familias (`0` Sexta Familia) y Realidad Empírica de `DS1` y `DS2`

El registro canónico en [`src/mars_titan/v15/families/adapter_registry.py`](../../src/mars_titan/v15/families/adapter_registry.py) mantiene de forma inmutable (`MappingProxyType`) exactamente **`5` familias arquitectónicas** (`F1_super_champ`, `F2_holonic_apex`, `F3_super_champ`, `F4_super_champ`, `F5_apex_ultimate_sota`), rechazando cualquier sexta familia `"F6"` en tiempo de construcción. Cada familia comparte los `10` órganos activos auditados en vivo en Wave-4 (`Backbone`, `V15Coupling_Era`, `DualSSA`, `UnifiedHorizonHead`, `Wave3`, `Wave4_IGDLR`, `Wave4_SpecLip`, `Wave4_head_proj`, `Wave4_TraceBridge` y `HEDProperLoss`).

Sobre el inventario sin recortes (*uncapped*) auditado en Wave-4 (`w4_35ep_45metrics_1b_profiled_experiment.md` §4.2):
- **`DS1` (Edición Siglo Continuo `1926-07-01..2023-12-31`, Mode A):** **`48,791`** instrumentos únicos (`US: 42,045`, `CN: 6,241`, `CRYPTO: 431`), **`36,787`** sesiones, **`67,847,230`** filas totales, pico simultáneo de **`15,030`** activos en una misma sesión, volumen bruto `1,658,725,830` celdas horizonte-activo, tamaño muestral efectivo deduplicado **`N_eff = 15,757,430.27`** y rango efectivo transversal **`cs_erank = 607.17`**.
- **`DS2` (Edición Moderna Multimodal `2000-01-03..2023-12-31`, Mode A):** **`21,049`** instrumentos únicos (`US: 15,300`, `CN: 5,318`, `CRYPTO: 431`), **`15,246`** sesiones, **`46,384,738`** filas totales, pico simultáneo de **`15,030`** activos, volumen bruto `687,442,140`, **`N_eff = 12,650,966.03`** y **`cs_erank = 972.70`**.

### Diagrama 2 — Flujo de Datos `DS1`/`DS2` Sin Topes hacia las `5` Familias Canónicas (`F1..F5`) y Auto-Dimensionado `μP`

```mermaid
flowchart LR
    subgraph CORPUS["Corpus Bitemporales Uncapped (Mode A < 2024-01-01Z)"]
        C1["DS1 Siglo 1926-2023 (48,791 inst, 36,787 ses, N_eff 15.76M, cs_erank 607.2)"]
        C2["DS2 Moderno 2000-2023 (21,049 inst, 15,246 ses, N_eff 12.65M, cs_erank 972.7)"]
        SEAL["Sello Bitemporal (day + horizon < 19,723, sin NaT, int64 previo a estrechar)"]
        C1 --> SEAL
        C2 --> SEAL
    end

    subgraph ADAPT["Adaptacion de Era, Cuarentena PAD y Particionado FM-8"]
        ERA["ObservedSlotEncoder (EraTag -1 Ausente, 0 Stale PIT, +1 Fresco)"]
        FM8["9 Cohortes Legales FM-8 (US 17/18/22/23, CN 35/38/39, Crypto 52/53 | PAD=-1 aislado)"]
        SEAL --> ERA --> FM8
    end

    subgraph FAM5["5 Familias Canonicas (10 Organos Activos, Single-Zero W_out=0)"]
        F1["F1_super_champ (Titans MAC + PHDM-TTT + 3MEM)"]
        F2["F2_holonic_apex (Torre Holonica SO2 Real + Kuramoto + FHRR)"]
        F3["F3_super_champ (Looped Transformer + KM-FPR + CKS-MoE + SAC-DCA)"]
        F4["F4_super_champ (Liquid ODE + ISO-mHC + OPTI-LOTO 32 Tools)"]
        F5["F5_apex_ultimate_sota (Tabular CAT-TabM + Trust-TTC + Unica RL Etapa 4)"]
        FM8 --> F1
        FM8 --> F2
        FM8 --> F3
        FM8 --> F4
        FM8 --> F5
    end

    subgraph AUTO["Auto-Dimensionado Dual y Leyes muP / Complete(d)P"]
        SZ["V15EffectiveInfoAutoSizer + full_dataset_autosize_hpo_fp32 (Escalera D=64..6144)"]
        MUP["CoordinateCheck PASS 5/5 (|slope_h| <= 0.0727, |slope_o| <= 0.0477 << 0.15)"]
        F1 & F2 & F3 & F4 & F5 --> SZ --> MUP
    end
```

---

## Parte II — Innovaciones Matemáticas de Geometría, Pérdida Multivariante y Trazabilidad Cero-Sync (`Wave-4`)

La investigación profunda de Ronda 3 (`w4_dr_loss_geometry_carb.md`, basada en `18` artículos primarios de `arXiv 2024–2026` y auditada con `0 %` solapamiento respecto a las `35` innovaciones de Wave-3) implementó en [`src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py`](../../src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py) (`4,526` LOC) y [`src/mars_titan/v15/tier_b/v15_observability_traces.py`](../../src/mars_titan/v15/tier_b/v15_observability_traces.py) cinco mecanismos integrados:

1. **`IG-DLR-Head` (*Information-Geometric Dual Low-Rank Head Preconditioner*):**
   - **Problema real medido:** Sobre la salida hacia `UnifiedHorizonHead`, las características presentan un número de condición de Fisher de **`κ = 6,400.0`**, que `AdamW` diagonal **empeora `3.09×` hasta `19,760.35`** y que la ortogonalización polar de `Muon` descalibra `3.1×` entre horizontes heterogéneos.
   - **Solución exacta sin `cuSOLVER`:** Mantiene factores inversos de Kronecker $(F_L^{-1}, F_R^{-1})$ actualizados mediante identidades exactas de Sherman–Morrison–Woodbury (inspirado en `iEF` `arXiv:2406.05779`, `SOAP` `arXiv:2409.11321` y `ENGD` `arXiv:2505.12149`), devolviendo el número de condición a **`1.0000`** y reduciendo el arrepentimiento *pinball* fuera de muestra `14.0×` frente a `AdamW` y `29.7×` frente a `Muon` polar en `10` horizontes × `19` cuantiles (`FP64 gradcheck = PASS`).
2. **`SpecLip-Comp` (*Compositional Spectral Lipschitz Governor*):**
   - **Problema real medido:** Al apilar `6` órganos residuales en serie sin presupuesto conjunto, la norma del Jacobiano compuesto explotaba a **`880.86`** bajo activaciones acotadas `tanh` y a **`3.30 × 10^93`** ante un choque de `20σ` en `SwiGLU`.
   - **Solución exacta:** Asigna un presupuesto log-Lipschitz dinámico $\sum_m \log(1 + c_m(\theta)) = \log L_{\text{trunk}}$ mediante certificados superiores diferenciables de norma de Schatten-$2^{K+1}$ (`_SchattenCertBatchFP32Fn`, `3` GEMMs en el retroceso en `FP32` IEEE compensado — sustituyendo el cuello de botella `5,331.6 ms` de `FP64 d884gemm` del paso `#3035` por **`72.2 ms`** a `D=2464`, una reducción de **`73.8×`**!). Resultado verificado: $\|J_{\text{total}}\|_2 = \mathbf{1.3359}$ en calma y **`1.2177`** bajo choque `20σ` (estrictamente `<= 3.0000`).
3. **`HED-ProperLoss` (*Heavy-Tail Energy Distance Multivariate Proper Scoring Rule*):**
   - **Problema real medido:** `CRPS_mix` marginal evalúa cada `(activo, horizonte)` por separado, ignorando el contagio simultáneo de colas entre horizontes y dentro de una cohorte `FM-8`. Además, una matriz de distancias $O(N \cdot H \cdot M^2)$ sin particionar consumía `~2.97 GiB` a `N = 15,030`.
   - **Solución exacta:** Acopla los `20` átomos marginales con una cópula Student-$t_\nu$ $C^\infty$ y distancia de energía multicuádrica inversa estrictamente propia (demostrada vía Bernstein–Schoenberg, `arXiv:2410.09133`, `2504.01781`, `2506.13687`), ejecutada en bloques de filas (`row_chunk_size = 512`). Resultado verificado: reduce el Energy Score conjunto de cartera `FM-8` en **`-50.5 %`** (`2.5173 -> 1.2472`), el error de calibración de crac simultáneo en 3 horizontes **`9.7×`** (`0.0058 -> 0.0006`) y el pico VRAM a **`N = 15,030`** en **`8.7×`** (`~2.97 GiB -> 0.3399 GiB`, paridad `d_loss = 1.51e-11`).
4. **`ZeroSync-TraceBreaker` y `V15ZeroSyncTraceHub`:**
   - **Problema real medido:** Una corrupción silenciosa de datos (`SDC`, `arXiv:2502.12340`, `2604.10390`) de `95σ` en una sola línea de `16,384` parámetros solo cambia la norma L2 del gradiente en `+24.2 %` (invisible al recorte clásico `clip_grad_norm_`), mientras que el módulo de telemetría previa tenía `0` llamadas desde producción.
   - **Solución exacta:** Estadístico de curtosis espacial de Pébay de 4.º orden en $O(P)$ (salta **`673.8×`**: `3.01 -> 2,028.6` ante el mismo `SDC` de `95σ`) integrado en `V15ZeroSyncTraceHub`, con máscara de fallos `uint64` en GPU (cero `.item()`, cero sincronizaciones CPU↔GPU), reversión atómica y libro mayor `JSONL` encadenado por `SHA-256`. En `#3240`, los `5/5` libros mayores de `35` épocas (`420` entradas cada uno = `2,100` pasos) cerraron con `ok=True`, `first_bad_line=None` y **`0x0000`** en `175/175` épocas.

### Diagrama 3 — Cadena Wave-4 (`IGDLR` + `SpecLip` + `HEDProperLoss` + `ZeroSyncTraceBreaker` + `V15ZeroSyncTraceHub`)

```mermaid
flowchart LR
    H["Activacion h_in (N <= 15,030, D <= 5120, FM-8 Aislado)"] --> IGDLR["IG-DLR-Head (Kronecker Sherman-Morrison sin cuSOLVER: kappa 6,400 -> 1.0000)"]
    IGDLR --> SPECLIP["SpecLip-Comp (Schatten 2^(K+1) FP32: 73.8x menos FP64 d884, ||J|| <= L_target)"]
    SPECLIP --> UHH["UnifiedHorizonHead (12H x 19Q + Ruina, 0-sync default, Single-Zero W_out=0)"]
    UHH --> CRPS["CRPS_mix FP64 (O(Q) discrete_oq, 3.43x menos VRAM, 0 NaN PAD)"]
    UHH --> HED["HEDProperLoss (Copula Student-t + Energia IMQ chunk=512: 0.3399 GiB a N=15,030)"]
    SPECLIP --> TB["ZeroSyncTraceBreaker (Curtosis Pebay 673.8x vs L2 + Bitmask uint64 en GPU)"]
    CRPS --> HUB["V15ZeroSyncTraceHub (0 host syncs + JSONL encadenado SHA-256 + 10 organos)"]
    HED --> HUB
    TB --> HUB
```

---

## Parte III — Optimizador `WSD (1-sqrt)` + `BEMA` Perezoso, Cierre del Choque Época-29 y Kernels Triton Pure-IEEE `FP32`

### 3.1 Raíz Matemática Exacta y Cierre del Choque `10×` de la Época 29 (`EXP-35EP-BUG-01`)

En la campaña inicial de `35` épocas (`#3160`, `420` pasos/familia, `wsd_warmup_frac = 0.05` = `21` pasos, `wsd_cooldown_frac = 0.20` = `84` pasos, entrada exacta en enfriamiento en el paso `337` = **Época 29**), la pérdida de entrenamiento saltó bruscamente **`+74 %` a `+560 %`** en **`7/7` corridas** (`DS2` `F1..F5` + `DS1` `F1, F2`). La disección exacta sobre [`wave4_innovations_sota.py`](../../src/mars_titan/models/mmarrs/wave4_innovations_sota.py) aisló la causa algebraica:

En `ScheduleFreeMuonOptimizer` (Defazio et al. `arXiv:2405.15682`), los iterados primales $(x_t, z_t, y_t)$ cumplen $y_t = (1-\beta_1) z_t + \beta_1 x_t$ y $x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}$, por lo que el desplazamiento real del punto de evaluación $y_t$ tras un paso de gradiente $u_t$ con tasa efectiva $\eta_t$ es:
$$\Delta y_t = -\big((1 - \beta_1) + \beta_1 c_{t+1}\big)\,\eta_t\,u_t.$$
- En régimen estacionario (época 28, $t = 336$), el peso acumulado da $c_{t+1} \approx 0.003$; con $\beta_1 = 0.9$, el multiplicador efectivo es $(1 - 0.9) + 0.9 \cdot 0.003 \approx \mathbf{0.103}$.
- Al entrar en el enfriamiento `WSD+BEMA` (época 29, `enter_vec = True`), el código anterior reiniciaba $z_{\text{base}} = x_{\text{base}} = y_t$ y ponía `weight_sum = 0`, forzando **$c_{t+1} = 1.0$**! El multiplicador saltaba instantáneamente a $(1 - 0.9) + 0.9 \cdot 1.0 = \mathbf{1.000}$ — un **impulso exacto de `10×` sobre los pesos** justo en el mínimo de la cuenca de entrenamiento!

**Solución analítica cerrada (cero sincronizaciones host, `#3172`):** En el reinicio de enfriamiento se impone un **techo de estabilidad en forma cerrada** preservando un suelo virtual en `weight_sum` de modo que $c_{k+1} \le 1 - \beta_1$ (con guarda `cool_active = in_cool_vec & (ckp1_vec > 0.0)` para pasos saltados de tasa nula).

**Verificación en vivo BEFORE (`#3160`) $\to$ AFTER (`#3240`) sobre `DS2_US_2008_GFC`:**
- `F1`: `ep29/ep28 = 2.47×` (`0.0269 -> 0.0666`) $\longrightarrow$ **`0.931×`** (`0.0275 -> 0.0256`, descenso monótono!)
- `F2`: `ep29/ep28 = 4.21×` (`0.0101 -> 0.0423`) $\longrightarrow$ **`1.192×`** (`0.0087 -> 0.0104`, micro-ajuste `+0.00167` en cuenca ultra-aguda que cierra en `0.00676` < `#3160` `0.00763`)
- `F3`: `ep29/ep28 = 2.42×` (`0.0324 -> 0.0783`) $\longrightarrow$ **`0.956×`** (`0.0336 -> 0.0321`, descenso monótono!)
- `F4`: `ep29/ep28 = 1.74×` (`0.0357 -> 0.0622`) $\longrightarrow$ **`0.999×`** (`0.0334 -> 0.0334`, plano/monótono!)
- `F5`: `ep29/ep28 = 2.49×` (`0.0262 -> 0.0653`) $\longrightarrow$ **`1.002×`** (`0.0269 -> 0.0270`, choque `2.49×` eliminado!)

### Diagrama 4 — Máquina de Estados `WSD (1-sqrt)` + `BEMA` Perezoso + Techo de Estabilidad en Época 29

```mermaid
stateDiagram-v2
    [*] --> Warmup: "Pasos 1..21 (5% total, LR lineal 0 -> 1.0, 20 B/p)"
    Warmup --> MesetaEstable: "Paso 22 (Ep 2..28, 75% total)"
    state MesetaEstable {
        [*] --> SinBEMA: "bema_entered=False (0 B/p BEMA, 16-20 B/p VRAM)"
        SinBEMA --> PasoRegular: "c_(t+1) ~ 0.003, Delta y ~ -0.10 * lr * u"
    }
    MesetaEstable --> EntradaCooldown: "Paso 337 (Ep 29, 80% completado)"
    state EntradaCooldown {
        [*] --> AllocPerezosa: "Asigna bema_anchor + bema_ema (+8 B/p GPU o Host discreto)"
        AllocPerezosa --> TechoEstabilidad: "Techo cerrado c_(k+1) <= (1 - beta1) (Cura impulso 10x)"
    }
    EntradaCooldown --> EnfriamientoBEMA: "Pasos 337..420 (Ep 29..35, 20% total)"
    state EnfriamientoBEMA {
        [*] --> DecaimientoSqrt: "LR = r_min + (1 - r_min) * (1 - sqrt(s_t)) (0.641 -> 0.050)"
        DecaimientoSqrt --> PromedioBEMA: "m_k = (1-w_k) m_(k-1) + w_k x_k (0.00 MiB deriva Ep 29..35)"
    }
    EnfriamientoBEMA --> EvalSinCopias: "opt.eval(): reconstruye y_t en train() desde (x,z) (+0.00 B/p)"
    EvalSinCopias --> [*]
```

### 3.2 Kernels Triton `Pure-IEEE FP32` de Commit de Optimizador (`PTX .ftz = 0`, `0 B` Pila) y Descarga `bema_cpu_offload` Solo en GPU Discreta

El perfilado `1B` de `#3160` demostró que el commit secuencial en Python (`_commit_primal_and_bema_bucket`) consumía **`84.9 %–91.1 %`** del paso (`5.77–6.50 s/paso`) y generaba **`79.56 GiB/paso`** de asignaciones temporales (`35.20 GiB` `aten::mul` + `44.36 GiB` `empty*`), además de un **estallido VRAM `79.9 B/p`** (`EXP-35EP-BUG-05`) y una fuga oculta de **`+4 B/p`** en `opt.eval()` (`MEM-BUG-01`: `bema_live_y.clone()`).

La solución aterrizada en [`src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py`](../../src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py) (`3,623` LOC) y [`src/mars_titan/models/mmarrs/wave4_innovations_sota.py`](../../src/mars_titan/models/mmarrs/wave4_innovations_sota.py) (`5,865` LOC) —auditada Dual `GO` (`9.8/10` Neon `#3216` + `9.6/10` Carbon `#3217`)— introduce:
1. **Arquitectura de 2 Kernels por Grupo (`preflight` + `commit`) con Reversión Atómica `0`-Sync:**
   - **Kernel 1 (`*_preflight_*`):** Solo lectura (`16 B/p`), evalúa en registros las fórmulas exactas **no-FMA** (`libdevice.fmul_rn`, `libdevice.fadd_rn`, `libdevice.fsub_rn`, `enable_reflect_ftz=False`) para paridad **`0.000e+00` (`torch.equal`)** con PyTorch *eager* incluyendo subnormales (`g = 1e-21`, `g = 1e-40`) y emite un único `tl.atomic_and(ok_flags + t, 0)` si detecta cualquier `NaN`/`Inf` o desbordamiento intermedio (`g = 1e25`). Garantiza `0` escrituras parciales sobre tensores de `600–792 MiB`.
   - **Kernel 2 (`*_commit_*`):** Sale inmediatamente si `ok_flags[t] == 0`; si pasa, actualiza `(z, x, p, mom/v, bema_anchor, bema_ema)` en **1 sola pasada RMW**, colapsando `~14` pasadas en memoria y eliminando las asignaciones temporales.
   - **Certificación `cuobjdump` Triple Arquitectura (`24/24` *cubins* en `sm_90`, `sm_120`, `sm_121`):** **`PTX .ftz = 0`**, **`STACK = 0 B`**, **`0` *spills* `STL/LDL`**, **`0` MMA sub-FP32**, **`SMEM <= 32 B`**, registros máximos `54` (`sm_90`) / `60` (`sm_120`) / `101` (`sm_121`).
2. **Eliminación de `bema_live_y` (`MEM-BUG-01` -> `+0.0000 B/p` en `opt.eval()`):** Al entrar en `opt.train()`, reconstruye $y_t = (1 - \beta_1) z_t + \beta_1 x_t$ *in-place* en GPU desde `(x, z)` residentes con **`+0 B` persistentes** (`+0.0000 B/p` verificado en `5/5` familias `35`-ep, `500M`, `1B_F1` y `1B_F5`).
3. **Asimetría Estructural de `bema_cpu_offload=True` (Solo GPUs Discretas `is_unified_memory=False`):**
   - Durante cada paso de enfriamiento, la GPU **nunca lee** `bema_anchor` ni `bema_ema`; el flujo es estrictamente unidireccional **GPU $\to$ Host (D2H)** sobre un anillo fijado (*pinned*) de `4 × 16 MiB = 64 MiB` con flujo CUDA dedicado y `torch.cuda.Event` por ranura (`0.276 s` sobre PCIe Gen5 x16 a `58 GB/s`, solapado al `100 %` detrás de los `18–26 s` de cómputo `4B`).
   - En memoria unificada (`DGX GB10 sm_121`, `is_unified_memory=True`), CPU y GPU comparten el mismo pool físico `LPDDR5X` (`121.69 GiB`): descargar `29.80 GiB` a CPU ahorra **`0.00 GiB` físicos** (`+0.0625 GiB` de pérdida neta por el anillo) y esquiva `set_per_process_memory_fraction`, poniendo en riesgo el techo de `117.0 GiB`. Por ello `bema_cpu_offload=True` lanza **`ValueError("BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY")`** *fail-closed* tanto en construcción como en tiempo de ejecución.

### Diagrama 5 — Flujo del Optimizador Triton Pure-IEEE `FP32` (2 Kernels Atómicos + Descarga `BEMA` Solo en GPU Discreta)

```mermaid
flowchart TD
    G["Gradientes FP32 + NS-5 Polar Express (ns_batch_max_bytes desacoplado de chunk)"] --> K1["Kernel 1 Triton Preflight (Solo Lectura, .rn.f32 sin FMA, PTX .ftz=0, 0 B stack)"]
    K1 -->|"Si cualquier elemento NaN/Inf/Overflow (p.ej. g=1e25)"| ABORT["atomic_and(ok_flags[t], 0) -> Rollback 0.000e+00 (0 escrituras parciales, 0 host syncs)"]
    K1 -->|"ok_flags[t] == 1"| K2["Kernel 2 Triton Commit (1 Pasada RMW: actualiza z, x, p, mom/v en FP32 IEEE)"]
    K2 --> DEC{"Arquitectura de Memoria y Estado Cooldown"}
    DEC -->|"Pre-Cooldown (Ep 1..28)"| PRE["VRAM Fija <= 20.0 B/p (0 B BEMA asignados)"]
    DEC -->|"Cooldown GPU Unificada (DGX GB10 sm_121)"| UNI["BEMA en GPU (28.0 B/p <= 117 GiB) | bema_cpu_offload=True RECHAZADO Fail-Closed"]
    DEC -->|"Cooldown GPU Discreta (RTX PRO 6000 / H100)"| DIS["Anillo Pinned 4x16 MiB D2H Async (0.276s oculto) -> Host DDR5 (29.8 GiB) | GPU queda en 20.0 B/p"]
    UNI --> EVAL["opt.eval() / opt.train() Reconstruccion In-Place y_t=(1-b1)z+b1*x (+0.0000 B/p)"]
    DIS --> EVAL
```

---

## Parte IV — Escala Blackwell `500M / 1B / 4B` en `FP32` Puro: Memoria Unificada (`DGX GB10`) vs. Memoria Discreta (`1×/2× RTX PRO 6000` y `H100`)

Todos los planos exactos de parámetros entrenables (`meta` device con **`0 B` de RAM CPU**, tras cerrar `MEM-BUG-07` en [`wave4_geometry_loss_and_traces.py`](../../src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py)) y la matriz de factibilidad física (`w4_4b_blackwell_unified_vs_discrete_blueprint.md` y `#3240` §4) quedan unificados en las dos tablas siguientes:

### 4.1 Planos Exactos `500M`, `1B` y `4B` (`F1..F5`, `US_2013 DS2` y `US_2015 DS1_MM3`, `0` Bytes CPU en `meta`)

| Familia | Banda `500M` `(D, L)` · Params | Banda `1B` `(D, L)` · Params | Banda `4B` (`DS2`) `(D, L)` · Params `meta` | Banda `4B` (`DS1_MM3`) `(D, L)` · Params | Tensor Individual Máx. (`4B`, `FP32`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`F1`** | `(1856, 5)` · `511.32M` | `(2560, 5)` · `971.44M` *(vivo `2464,5`: `930.47M`)* | `(5120, 6)` · `3.979B` entr. (`4.163B` tot., `0 B` CPU) | `(4992, 6)` · `4.072B` entr. | `600.00 MiB` (`cks_moe.expert_up [6,5120,5120]`) |
| **`F2`** | `(1792, 5)` · `513.42M` | `(2496, 5)` · `992.56M` | `(4992, 6)` · `4.058B` entr. (`4.108B` tot., `0 B` CPU) | `(4736, 6)` · `3.957B` entr. | `570.38 MiB` (`cks_moe.expert_up [6,4992,4992]`) |
| **`F3`** | `(1536, 6)` · `491.05M` | `(2176, 8)` · `1.021B` | `(4352, 8)` · `4.070B` entr. (`4.183B` tot., `0 B` CPU) | `(4352, 8)` · `4.102B` entr. | `650.25 MiB` (`shared_moe.routed_w_gate [6,4352,6528]`) |
| **`F4`** | `(1664, 5)` · `495.70M` | `(2368, 5)` · `1.000B` | `(4736, 6)` · `4.079B` entr. (`4.181B` tot., `0 B` CPU) | `(4608, 6)` · `4.109B` entr. | `684.50 MiB` (`opti_loto.tool_weights [8,4736,4736]`) |
| **`F5`** | `(1472, 5)` · `487.85M` *(vivo)* | `(2048, 5)` · `942.77M` *(vivo)* / `(2112, 5)` `1.002B` | `(4160, 6)` · `3.946B` entr. (`4.015B` tot., `0 B` CPU) | `(4160, 6)` · `3.949B` entr. | `792.19 MiB` (`trunk_ffn.routed_w_gate [8,4160,6240]`) |

### 4.2 Matriz Oficial de Factibilidad Hardware (`500M / 1B / 4B`, `FP32` Estricto `#1934`, Recibo `#3240` §4.3)

| Escenario Hardware (`sm_121` / `sm_120` / `sm_90`) | Modelo `(D, L)` | Modo Optimizador / Sharding | `bema_cpu_offload` | Factible | Pico / Techo VRAM (por GPU) | Host RAM BEMA |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`DGX GB10`** (`121.69 GiB` Unificada, `<= 117.0 GiB` techo) | `1B F1 (2464, 5)` | `sf_muon_wsd_bema_28b` / `ddp` | `False` | **GO (`True`)** | `27.05 / 48.44 GiB` *(vivo: `21.07 GiB`)* | `0.00 GiB` |
| **`DGX GB10`** (`121.69 GiB` Unificada, `<= 117.0 GiB` techo) | `4B F1 (5120, 6)` | `sf_muon_wsd_bema_28b` / `ddp` | `False` (`True` **BLOQ.**) | **NO-GO (`False`)** | `110.14 / 48.44 GiB` *(+10G OS > 117G!)* | `0.00 GiB` |
| **`1× RTX PRO 6000`** (`96 GiB` GDDR7 + `176 GiB` DDR5) | `4B F1 (5120, 6)` | `sf_muon_bema_cpu_offload` / `ddp` | **`True`** | **GO (`True`)** | **`80.55 / 84.00 GiB`** | `29.72 GiB` |
| **`1× RTX PRO 6000`** (`96 GiB` GDDR7 + `176 GiB` DDR5) | `4B F5 (4160, 6)` | `sf_muon_bema_cpu_offload` / `ddp` | **`True`** | **GO (`True`)** | **`79.43 / 84.00 GiB`** | `29.46 GiB` |
| **`2× RTX PRO 6000`** (`192 GiB` GDDR7, `sm_120`) | `4B F1 (5120, 6)` | `sf_muon_wsd_bema_28b` / **`zero2`** | `False` | **GO (`True`)** | **`65.66 / 84.00 GiB`** | `0.00 GiB` |
| **`2× RTX PRO 6000`** (`192 GiB` GDDR7, `sm_120`) | `4B F5 (4160, 6)` | `sf_muon_wsd_bema_28b` / **`fsdp`** | `False` | **GO (`True`)** | **`57.19 / 84.00 GiB`** | `0.00 GiB` |
| **`1× H100 SXM5`** (`80 GiB` HBM3, `sm_90`) | `4B F1 (5120, 6)` | `sf_muon_mom0_bema_cpu_offload` / `ddp` | **`True`** | **GO (`True`)** | **`65.72 / 72.00 GiB`** | `29.72 GiB` |
| **`1× H100 SXM5`** (`80 GiB` HBM3, `sm_90`) | `4B F5 (4160, 6)` | `sf_muon_mom0_bema_cpu_offload` / `ddp` | **`True`** | **GO (`True`)** | **`64.73 / 72.00 GiB`** | `29.46 GiB` |

- **Micro-banco GPU real a anchura `4.0B` (`D=5120`) sobre `NVIDIA GB10` (`#3240` §4.3):** Bloque compacto `D=5120 + Wave4 + UHH + Triton SF-Muon` (`525,680,875` parámetros en vivo en `FP32` IEEE puro), latencia medida `[11,268.4, 10,668.1, 11,742.2, 10,908.2] ms/paso`, pico VRAM `13.76 GiB` pre-cool $\to$ `17.67 GiB` (`36.09 B/p`) cool, RAM sistema **`68.75 GiB << 117.0 GiB`**, `0` NaN, `0` `cuSOLVER`, `strict_zero_sync_pass = True`. **Extrapolación exacta del paso completo `4.0B` en `FP32` IEEE puro:** `DGX GB10`: **`83.00 s/paso`** | `1× RTX PRO 6000 (96G)`: **`20.44 s/paso`** | `2× RTX PRO 6000 (192G)`: **`10.92 s/paso`** | `H100 (80G)`: **`38.43 s/paso`**.

### Diagrama 6 — Topología de Memoria Unificada (`DGX GB10 <= 117 GiB`) vs. Discreta (`1×/2× RTX PRO 6000`, `H100`) para `500M / 1B / 4B`

```mermaid
flowchart TD
    subgraph UNI["Memoria Unificada: DGX Spark GB10 (sm_121, 121.69 GiB LPDDR5X, Techo <= 117.0 GiB)"]
        U500["500M F5 (487.9M): 8.99 -> 12.20 GiB (19.78 -> 26.86 B/p) [GO]"]
        U1B["1B F1 (930.5M) y F5 (942.8M): 15.43..17.30 -> 21.07..23.51 GiB (<= 26.77 B/p) [GO]"]
        U4B["4B (4.0B): 110.14 GiB + 10G OS > 117.0 GiB [NO-GO] | bema_cpu_offload BLOQUEADO (0 B ahorrados)"]
    end

    subgraph DIS1["Memoria Discreta 1x GPU: RTX PRO 6000 (96 GiB GDDR7 + 176 GiB DDR5, sm_120)"]
        D1_NO["4B sin Offload (28 B/p): 104.31 GiB estatico > 96.0 GiB GDDR7 [OOM]"]
        D1_OFF["4B con bema_cpu_offload=True (20 B/p GPU + 8 B/p Host): 79.43..80.55 <= 84.0 GiB [GO DESBLOQUEADO]"]
        D1_DMA["PCIe 5.0 x16 DMA Async (0.276s D2H) solapado detras de 20.44 s/paso computo"]
        D1_OFF --> D1_DMA
    end

    subgraph DIS2["Multi-GPU y Hopper: 2x RTX PRO 6000 (192 GiB) y 1x H100 (80 GiB, sm_90)"]
        D2_Z["2x RTX PRO 6000 (ZeRO-2 / FSDP): F1 65.66 GiB/GPU | F5 57.19 GiB/GPU <= 84.0 GiB (10.92 s/paso) [GO]"]
        H100["1x H100 80G (mom=0 + bema_cpu_offload): F1 65.72 GiB | F5 64.73 GiB <= 72.0 GiB (38.43 s/paso) [GO]"]
    end

    MEMBUG["Cierre MEM-BUG-01..07: +0 B/p eval, DDP vs FSDP explicito, escalera D<=6144, 0 B meta init"]
    MEMBUG --> UNI
    MEMBUG --> DIS1
    MEMBUG --> DIS2
```

---

## Parte V — Ingeniería Bare-Metal de Velocidad y Aislamiento Causal: `F5` (`8.77×` / `121×`), `KMFPR` (`-93.75 %` `FP64`) y `ssa_temporal`

### 5.1 Recorte de `8.77×` en Lanzamientos y `121×` en Activaciones de `F5` (`EXP-35EP-BUG-03` y `EXP-35EP-BUG-06`)

En `#3160`, `F5_apex_ultimate_sota` requería **`2,917.5 s`** para `35` épocas (`281,692` lanzamientos CUDA/paso y `628.1 MiB` VRAM a `D=64`) y provocaba `+7.4 GiB` de pico de activación independiente de `N` a `D=2048` (`1B_F5` OOM a `60.91 GiB`). El cierre conjunto de `EXP-35EP-BUG-02/03/06` (`#3181`) en [`mars_titan_f5_apex_agentic.py`](../../src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py), [`carbon_verified_winners.py`](../../src/mars_titan/models/mmarrs/carbon_verified_winners.py), [`deep_cross_attention_sota.py`](../../src/mars_titan/models/mmarrs/deep_cross_attention_sota.py), [`unified_horizon_head.py`](../../src/mars_titan/v15/families/unified_horizon_head.py) y [`train_and_certify_5families_fp32.py`](../../scripts/train_and_certify_5families_fp32.py) logró:
- **Vectorización por bloques de las ramas de `F5` y contexto `f5_known_active_fm8_codes_context` validado *fail-closed*:** reduce despachos ATen en `F5` independiente (`D=32, N=12`) de **`274,863 -> 31,348` (`8.77×`)** y los lanzamientos CUDA en `35` épocas de **`281,692 -> 79,545` (`3.54×`)**, recortando el tiempo real de `35` épocas en **`3.61×`** (`2,917.5 s -> 808.6 s`).
- **Checkpointing selectivo ampliado (`ckpt: 23 -> 29/30` módulos):** añade los sub-bloques internos de `carbon_verified_winners` y `deep_cross_attention_sota` a `_PURE_CHECKPOINTABLE_CLASS_NAMES`, recortando las activaciones guardadas en `forward` (`D=64, L=2, N=48`) de **`649.63 MiB -> 5.40 MiB` (`120.3×`, ~`121×`)**, el pico VRAM de `35` épocas en **`5.01×`** (`628.1 -> 125.4 MiB`) y rescatando **`1B_F5` (`942.8M`) de OOM a `60.91 GiB` $\to$ `23.51 GiB` (`26.77 B/p`, `0` OOM!)**.
- **Eliminación del último sync por defecto en `UnifiedHorizonHead` (`EXP-35EP-BUG-02`):** `uhh(h)` pasa `set_sync_debug_mode("error")` en **`5/5` familias** y los syncs ATen de sesión completa caen de **`264 -> 0`**!

### Diagrama 7 — Transformación Bare-Metal de `F5_apex_ultimate_sota` (`EXP-35EP-BUG-03` y `EXP-35EP-BUG-06`)

```mermaid
flowchart LR
    subgraph BEFORE["ANTES (#3160): Cuello de Botella F5"]
        B1["Bucles eager 32-Tools / 24-Galaxy / 16-TabM: 281,692 lanzamientos CUDA/paso"]
        B2["Sub-bloques carbon/DCA sin checkpoint: 649.63 MiB activaciones (D=64), +7.4 GiB a D=2048"]
        B3["Resultado: 2,917.5 s (35 ep), 628.1 MiB VRAM (D=64), 1B_F5 OOM @ 60.91 GiB"]
        B1 --> B3
        B2 --> B3
    end

    subgraph FIX["CIERRES WAVE-4 (#3181 + #3172)"]
        F1["Despacho vectorizado _SparseTopKSwiGLU + contexto FM-8 pure_single_unmasked"]
        F2["Allowlist _PURE_CHECKPOINTABLE_CLASS_NAMES ampliada (23 -> 30 modulos)"]
        F3["Optimizador con block-slicing nativo (4.19M elems) + Triton Commit"]
    end

    subgraph AFTER["DESPUES (#3240): Recibos GPU en Vivo"]
        A1["ATen F5: 274,863 -> 31,348 (8.77x) | Lanzamientos CUDA: 281,692 -> 79,545 (3.54x)"]
        A2["Activaciones F5: 649.63 -> 5.40 MiB (120.3x) | VRAM 35 ep: 628.1 -> 125.4 MiB (5.01x)"]
        A3["35 ep Wall: 2,917.5 -> 808.6 s (3.61x) | 1B_F5 (942.8M): 23.51 GiB (26.77 B/p, 0 OOM)"]
        A1 --> A3
        A2 --> A3
    end

    BEFORE --> FIX --> AFTER
```

### 5.2 Hoist `FP64` del `-93.75 %` en `KMFPR` y Aislamiento Causal Cero-Sync de `ssa_temporal` (`#3224` / `#3230` / Dual `GO` `#3233–#3234`)

1. **Extracción fuera de bucle (*Hoist*) de `Cayley-Schulz` (`wave3_mathematical_innovations.py`):** En `KMFPRContractiveLoop.iterate_with_certificate`, la matriz ortogonal $Q = \operatorname{Cayley}(S)$ (calculada en `24` iteraciones de Schulz en `FP64`, que disparaba `2,914` `d884gemm`/paso en `F2`) dependía exclusivamente de parámetros invariantes al bucle `for _ in range(self.n_steps):`. Precalcular `(q_blk, q_tail)` una sola vez antes del bucle preserva identidad exacta **`0.000e+00` (`0`-ULP)** y elimina **`15/16 = 93.75 %`** de las inversiones `FP64` de `csc_loop` y **`75 %`** de `km_fpr` (en `F2` `ep14`, `FP64 d884gemm` cayó a la mitad `14.57 -> 6.88 ms/paso`, y en `F5` `8.83 -> 4.71 ms/paso`!).
2. **Hoist de límites `_seg_median` (`intra_family_deep_coupling.py`):** Reutiliza los índices de cubeta `(p_offsets, n_v, has_v)` calculados una vez para mediana y `MAD` (`-40 %` lanzamientos, `0.000e+00` paridad).
3. **`ssa_temporal.py` Cero-Sync + `12`-Bandas `frexp` + `K1` Puntual en `2` Limbs (`#3230`):**
   - Elimina el `100 %` de los `.item()`/`.tolist()` en caliente (`audit_zero_host_syncs == 0`) que provocaban `1,282` `cudaStreamSynchronize` (`170.9 ms/paso`) en `#3160`.
   - Reemplaza el máximo global `amax` de claves/valores (que filtraba valores futuros o claves enmascaradas) por **`_split_v_fixed_frexp_bands`** (`12` bandas fijas de `24` bits de exponente `frexp` en `[-120, +120)` + colas, conservando `>= 29` bits exactos `FP64` con **`0.000e+00`** de fuga desde claves enmascaradas).
   - En la ruta fusionada `K1` (`_DyadicFusedK1Fn` y `_dyadic_decompose_f64_qkv_pointwise_for_fp32_k1`), separa `Q`/`K` estrictamente por token (`dim=-1`), divide `V` puntualmente en `2` *limbs* en `2^80` y parte `grad_out` en `backward` en `3` *limbs* `FP32` disjuntos (`[2^-170, 2^-30)`, `[2^-30, 2^50)`, `[2^50, 2^170)`) + `2` colas `FP64`, logrando **`0/32` `NaN`** a `x = FLT_MAX` y **`0.000e+00` (`torch.equal`)** de aislamiento causal de gradientes pasados frente a gradientes futuros `1e35`!

### Diagrama 8 — Hoist `KMFPR` (`-93.75 %` `FP64`) y Aislamiento Causal Cero-Sync en `ssa_temporal.py`

```mermaid
flowchart TD
    subgraph KM["Hoist Loop-Invariante KMFPR (wave3_mathematical_innovations.py)"]
        P["Parametros csc_skew_u / skew_1,2"] --> PRE["Precalculo 1 sola vez: Q = Cayley_Schulz_FP64(S) (0.000e+00 ULP)"]
        PRE --> LP["Bucle n_steps (reutiliza Q: -93.75% GEMMs FP64 en csc_loop, -75% en km_fpr)"]
    end

    subgraph SSA["Aislamiento Causal Cero-Sync en ssa_temporal.py (Pass-4 Dual GO 9.8/10)"]
        IN["Entrada (Q, K, V) FP32/FP64 (0 llamadas .item()/.tolist())"] --> B12["Ruta Tiled: _split_v_fixed_frexp_bands (12 bandas fijas 24-bit, 0.000e+00 fuga clave enmascarada)"]
        IN --> K1F["Ruta Fused K1 Fwd: Escala Q/K por token (dim=-1) + 2-Limb V en 2^80 (0 NaN hasta FLT_MAX)"]
        K1F --> K1B["Ruta Fused K1 Bwd (_DyadicFusedK1Fn): 3 limbs FP32 disjuntos + 2 colas FP64"]
        K1B --> OUT["Gradientes (dQ, dK, dV) 0.000e+00 aislamiento pasado vs futuro 1e35 (0 host syncs)"]
    end
```

---

## Parte VI — Caza Formal de `15/15` Contraejemplos (`CE-01..CE-15`), `27` Invariantes `[PROVED]` y Ciclo Bug-a-Propiedad

La auditoría formal de Wave-4 sobre **`130` módulos Python y puentes C++20 (`419,676+` LOC)** (`w4_implicit_invariants_formal_proofs.md`) demostró **`27` invariantes transversales `[PROVED]` (`INV-P01..INV-P27`)** y aisló **`15` contraejemplos ejecutables nuevos (`CE-01..CE-15`: `5 P0`, `6 P1`, `4 P2`)**, **TODOS CERRADOS** en código y bloqueados con pruebas deterministas `@given` de Hypothesis (`tests/v15/test_w4_ce_core_scale_properties.py` + `test_w4_ce_rl_cal_properties.py` + `test_w4_bughunt_part1_properties.py`), llevando la batería `tests/v15/` a **`63` suites**, **`2,878` funciones `def test_*`** y **`999` propiedades `@given`** (incluyendo las **`12` suites Wave-4** con **`333` tests** y **`145` `@given`**)!

| ID | Sev. | Subsistemas Afectados | Invariante Implícito Roto (Recibo en Vivo) | Cierre Verificado & Cobertura `@given` |
| :--- | :---: | :--- | :--- | :--- |
| **`CE-01`** | **P0** | `posttrain_sft_rl_engine.py` | Tope global de apalancamiento KillSwitch (`0.20`) otorgado a cada una de las `9` particiones `FM-8` $\to$ **`\|\|w\|\|_1 = 1.80` (`9.0×` brecha!)**. | Reparto explícito del presupuesto global entre particiones activas (`\|\|w\|\|_1 <= eff_gross_cap + 1e-12`); `@given` en `test_w4_ce_rl_cal_properties.py`. |
| **`CE-02`** | **P0** | `unified_horizon_head.py` | Filas `PAD` (`mask_valid=False`) con `NaN` en `quantiles_log` propagaban `0.0 * NaN = NaN` en `CRPS`, `Pinball` y `Telescoping`. | Doble `torch.where` previo a toda aritmética + validación `huber_delta > 0, vr_min <= vr_max`; `0.000e+00` fuga en `@given`. |
| **`CE-03`** | **P0** | `full_dataset_autosize_hpo_fp32.py`, `train_and_certify_5families_fp32.py` | Fuga de madurez `day=19720 + H=21 = 19741 >= 19723`, aceptación de `NaT` (`INT64_MIN`) y truncado `int64 -> int32` antes del sello Mode-B. | Exige `hi_d + eff_horizon < 19723`, rechaza `NaT`/`<= PADDING_TS_NS`, valida `int64` antes de estrechar; `@given` en `test_w4_ce_core_scale_properties.py`. |
| **`CE-04`** | **P0** | `selective_conformal.py` | `np.asarray(correct, bool)` convertía `[NaN, -1.0]` en `True` $\to$ certificaba **`100 %` precisión / `0.0` riesgo** sobre `NaN`! | Validación *fail-closed* de finitud y dominio binario estricto `{0, 1}`/`bool`; `@given` en `test_w4_ce_rl_cal_properties.py`. |
| **`CE-05`** | **P0** | `tournament_rung123_runner.py`, `blackwell_fp32_kernels_v2.py`, `fused_opt_triton_fp32.py` | Desbordamiento de índices `int32` cuando `N*T >= 2^31` o `row*D >= 2^31` (`-2,147,483,648` negativo silencioso). | Índices `np.int64` y promoción `tl.program_id(0).to(tl.int64)` en kernels Triton (`shl.b64`/`add.s64`); AST + `@given` cerrado. |
| **`CE-06`** | **P1** | `candle_image_denoised_signals.py`, `pretrain_world_model_curriculum.py`, `triton_v15_decision_kernels.py` | Cachés globales pobladas bajo `torch.inference_mode()` rompían `.backward()` posterior (`Inference tensors cannot be saved`). | Alocación de caché envuelta en `with torch.inference_mode(False), torch.no_grad():` + guarda `.is_inference()`; `@given` cerrado. |
| **`CE-07`** | **P1** | `dual_ssa_bridge.py`, `dataset_era_adapter.py`, `pretrain_world_model_curriculum.py` | Contadores mutables con `persistent=False` reiniciaban a `0` tras `load_state_dict()` (`diff = 2.873` en `DualSSABridge`). | `persistent=True` + compatibilidad hacia atrás `_load_from_state_dict` (`max_diff = 0.000e+00`); `@given` cerrado. |
| **`CE-08`** | **P1** | `dual_ssa_bridge.py`, `pretrain_world_model_curriculum.py`, `causal_denoising_innovations_v2.py`, `posttrain_sft_rl_engine.py` | Asimetría CPU vs GPU en `FM-8 = -1` `PAD` con `NaN` y rechazo del código `-1` emitido por `DatasetEraAdapter`. | Pre-aislamiento `torch.where` idéntico CPU/GPU y aceptación de `FM-8 = -1` como partición inerte `0.000e+00`; `@given` cerrado. |
| **`CE-09`** | **P1** | `rl_frontier_sota.py` (`DistributionalSafeIQL`/`SAC`) | Dual CVaR actualizado con acciones históricas `a_data` (no política $\pi$) y `softplus(clamp(-4, 3))` atrapado en `[0.018, 3.049]`. | Evaluación bajo política actual $\pi(s)$ + ascenso proyectado exacto en `[0.0, 20.0]` (holgura complementaria KKT); `@given` cerrado. |
| **`CE-10`** | **P1** | `venn_abers_ltt.py`, `adaptive_conformal_pid.py`, `pareto_conformal_alignment_v12.py` | `SessionLTTGate(block_size=256)` certificaba `90 %` sobre señal del `58.6 %` por CLT; mediana `0.50` sobrescrita en rejillas asimétricas; purga fija `1` sesión. | Indicadores binarios por sesión con cota Hoeffding/EB, pivote exacto en `0.50`, `q_min <= q_max` y `purge_sessions >= H`; `@given` cerrado. |
| **`CE-11`** | **P1** | `dual_ssa_bridge.py`, `wave3_mathematical_innovations.py`, `dfl_net_sharpe_loss_v12_7.py` | Caídas en lote vacío `B=0` y pérdida desconectada del grafo autograd en ventana `T=1`. | Retornos conectados a autograd en `B=0` y `T=1` con gradientes finitos exactos `0.0`; `@given` cerrado. |
| **`CE-12`** | **P2** | `adapter_registry.py` | `build_reference_backbone("F2", hidden_dim=1)` creaba `nn.Linear(1, 0)` lanzando `UserWarning` bajo `-W error`. | Guarda `hidden_dim >= 2` con paso identidad para `D=1`; `0` avisos bajo `-W error`. |
| **`CE-13`** | **P2** | `intra_family_deep_coupling.py`, `dual_ssa_bridge.py`, `adapter_registry.py` | Rechazo de anchos primos (`D=17, 127`) y `D in {1, 2, 3}`. | Resolución automática de divisores de cabezales y soporte `D >= 1` uniforme en las `5` familias; `@given` cerrado. |
| **`CE-14`** | **P2** | `venn_abers_ltt.py` | `expected_calibration_error` aceptaba `p not in [0, 1]` (`-0.5`, `1.8`) y devolvía `NaN` con `RuntimeWarning`. | Validación *fail-closed* de finitud, `p in [0, 1]` y `y in {0, 1}` en `brier_score` y `ECE`; `@given` cerrado. |
| **`CE-15`** | **P2** | `full_dataset_autosize_hpo_fp32.py` y `8` módulos `models/mmarrs/` | `26` sentencias `assert` desnudas eliminables bajo `python -O` (incluyendo sellos `PRE_2024_EPOCH_DAY_LIMIT`). | Reemplazo total por `if not cond: raise ...Error(...)` + guardia AST `0` `ast.Assert`; cerrado junto a cobertura `@given` de `INV-P22..P25`. |

### Diagrama 9 — Ciclo Formal de Verificación de Invariantes (`130` Módulos $\to$ `27` `[PROVED]` + `15/15` `CE-01..CE-15` $\to$ `999` `@given`)

```mermaid
flowchart TD
    SCAN["Auditoria Formal 1:1 (130 modulos, 419,676+ LOC, CPU-Only Read-Only)"] --> SPLIT{"Clasificacion Matematica"}
    SPLIT -->|"27 Superficies Probadas"| PRV["INV-P01..INV-P27 [PROVED] (Numerica, CRPS/HED, FM-8, PIT, KKT, C++20, muP)"]
    SPLIT -->|"15 Violaciones Reproducidas"| CES["CE-01..CE-15 [COUNTEREXAMPLE] (5 P0 + 6 P1 + 4 P2)"]
    CES --> FIX["Parches Fail-Closed en 1 Pasada (0 bare assert, 0 sync, #1934 IEEE FP32)"]
    PRV --> GAP["4 Invariantes sin @given (INV-P22..P25: VennAbers, ConformalPID, SafeProjector, DFL)"]
    FIX --> PROP["Suites Deterministas Hypothesis @given (derandomize=True, database=None, -W error)"]
    GAP --> PROP
    PROP --> GATE["Auditoria Hostil Dual (Neon XHigh + Carbon High -> GO) | 63 suites, 2,878 tests, 999 @given"]
```

---

## Parte VII — Calibración SFT (`Venn–Abers` + `Split-CQR` + `ACI` + `CAOCRC`) y Entornos RL Verificables (`WorldStepperV3SoA` C++20 `56.42×`)

El diagnóstico de descomposición propia **Bröcker–Gneiting–Ziegel** sobre las `35` épocas de `DS2_US_2008_GFC` (`w4_35ep_45metrics_1b_profiled_experiment.md` §3.3) demostró una ley financiera fundamental: durante un choque extremo como la crisis de octubre–noviembre de 2008 ($\sigma_{\text{ret}} = 5.31\,\%/\text{día}$, `2.5–3.5×` la volatilidad previa a Lehman), el `23 %–39 %` del `Brier` crudo procede del **hueco de calibración (*reliability gap*)** por estrechamiento de intervalos (`PICP_80` crudo `21 %–47 %`), **NO de colapso de señal** (`F1 RankIC = +0.0704`, `F4 RankIC = +0.0569`). Al aplicar el apilamiento SFT calibrado en vivo (`#3240` §3.1) sin tocar los pesos del modelo ni violar el sello `Mode A`:

| Familia (`DS2_US_2008_GFC` OOS) | `ECE` Crudo $\to$ `Venn–Abers` (`Δ%`) | `PICP_80` Crudo $\to$ `Split-CQR` $\to$ `Online ACI` | `PICP_90` Crudo $\to$ `Split-CQR` $\to$ `Online ACI` | `CAOCRC` Selectivo | `opt.eval()` Δ VRAM | Latencia / Pico RAM / `NaN` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`F1`** | `0.30029` $\to$ **`0.05849` (`-80.5 %`)** | `37.0 %` $\to$ `61.9 %` $\to$ **`75.6 %`** | `46.3 %` $\to$ `74.8 %` $\to$ **`86.9 %`** | `sel=5.0 %` | **`+0 B (+0.0000 B/p)`** | `162.2 ms` / `0.48 MiB` / `0` |
| **`F2`** | `0.32738` $\to$ **`0.04236` (`-87.1 %`)** | `21.2 %` $\to$ `62.5 %` $\to$ **`75.0 %`** | `27.6 %` $\to$ `75.3 %` $\to$ **`86.6 %`** | `sel=5.0 %` | **`+0 B (+0.0000 B/p)`** | `156.8 ms` / `0.34 MiB` / `0` |
| **`F3`** | `0.26715` $\to$ **`0.04783` (`-82.1 %`)** | `41.9 %` $\to$ `63.1 %` $\to$ **`75.6 %`** | `51.4 %` $\to$ `74.4 %` $\to$ **`86.9 %`** | `sel=5.0 %` | **`+0 B (+0.0000 B/p)`** | `157.4 ms` / `0.34 MiB` / `0` |
| **`F4`** | `0.22406` $\to$ **`0.06116` (`-72.7 %`)** | `46.5 %` $\to$ `57.1 %` $\to$ **`75.0 %`** | `55.9 %` $\to$ `74.1 %` $\to$ **`86.8 %`** | `sel=5.0 %` | **`+0 B (+0.0000 B/p)`** | `156.7 ms` / `0.34 MiB` / `0` |
| **`F5`** | `0.26601` $\to$ **`0.05049` (`-81.0 %`)** | `39.6 %` $\to$ `64.1 %` $\to$ **`75.2 %`** | `50.6 %` $\to$ `74.6 %` $\to$ **`86.7 %`** | `sel=5.0 %` | **`+0 B (+0.0000 B/p)`** | `156.8 ms` / `0.34 MiB` / `0` |

En el **pilar de entornos RL (`#3240` §3.2)**:
- **C++20 `WorldStepperV3SoA` (`B=16, T=16, A=16`) vs. Referencia Python:** **`24.54 ms`** frente a `1,384.31 ms` (**`56.42×` de aceleración**), `168.7 KiB` frente a `1,149.2 KiB` RAM; **paridad exacta `0`-bit SHA-256 en Mundo 0** (`ac197aadfa2fc72b == ac197aadfa2fc72b`); *rollout* de política `B=16, T=64` en `55.37 ms`. *(Nota honesta en §IX: el harness directo multi-mundo marcó `all_16_worlds_match=False` en mundos `1..15`, trazado para verificación de defaults `bar_tradability_bits` en CI.)*
- **`MinimaxCVaRVerifiedLookahead` (`T=8, A=8`, Mode A):** `1,216.04 ms`, `1,839.0 KiB`, **`0` NaN**.
- **`TCLOOGRPOAdvantage` (`N=48, D=64`, GPU fwd+bwd):** `520.37 ms`, `64.36 MiB` VRAM, **`strict_zero_sync_pass = True`**, `0` `cuSOLVER`, `0` NaN.
- **`CIKNEKernelNashLeague` (`N=48, D=64, 4` agentes, `64` iters, GPU fwd+bwd):** `26.96 ms`, `64.31 MiB` VRAM, **`strict_zero_sync_pass = True`**, `0` `cuSOLVER`, `0` NaN.

### Diagrama 10 — Pipeline Post-Entrenamiento: Calibración SFT (`Venn–Abers` + `Split-CQR` + `ACI` + `CAOCRC`) y RL Verificable C++20/GPU

```mermaid
flowchart LR
    subgraph SFT["Calibracion SFT Causal sobre Split cal (0 B/p opt.eval())"]
        RAW["Salidas Crudas 19Q + Prob (ECE 0.22-0.33, PICP_80 21-47%)"] --> VA["VennAbersCalibrator (ECE -72.7%..-87.1% -> 0.042-0.061)"]
        RAW --> CQR["Split-CQR + Online ACI (PICP_80 -> 75.0-75.6%, PICP_90 -> 86.6-86.9%)"]
        VA --> CA["CAOCRCController (Cola Madurez + Propension IPW 1/pi_t, Riesgo Lexicografico)"]
        CQR --> CA
    end

    subgraph RL["Entornos RL Verificables (Exclusivo F5 en Etapa 4, 0 NaN, 0 cuSOLVER)"]
        SIM["WorldStepperV3SoA C++20 i128 (56.42x vs Python: 24.54 vs 1,384.31 ms, 0-bit World-0)"]
        MCV["MinimaxCVaRVerifiedLookahead (T=8, A=8, 0 NaN)"]
        GRPO["TCLOOGRPOAdvantage (GPU fwd+bwd: strict_zero_sync=True, 64.36 MiB)"]
        KNE["CIKNEKernelNashLeague (4 agentes, 64 iters: 26.96 ms, strict_zero_sync=True)"]
        CA --> SIM --> MCV --> GRPO --> KNE
    end
```

---

## Parte VIII — Recibos GPU Post-Fix Completos (`#3240`): `35` Épocas (`45` Métricas), Perfilado `nsys` / `cuobjdump` y `500M` / `~1.0B` en Vivo

### 8.1 Tabla Maestra BEFORE (`#3160`) $\to$ AFTER (`#3240`) de `35` Épocas (`F1..F5` en `DS2_US_2008_GFC`) y `~1.0B` por Defecto

| Experimento GPU (`NVIDIA GB10`, `#1934` IEEE `FP32`) | Tiempo / Paso o `35` Épocas (`BEFORE -> AFTER`) | Choque `Ep29/Ep28` (`B -> A`) | Pico VRAM (`B -> A`) | `opt.eval()` Δ | `CRPS` / `RankIC` / `Sharpe1x` (Ep35 Post-Fix) | Integridad (`Sync` / `cuSOLVER` / `Ledger`) |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`35`-ep `F1`** (`D=64, L=2`, `420` st) | `237.7 s` $\to$ `446.1 s` *(tradeoff 12-band `D=64`)* | `2.47×` $\to$ **`0.931×`** | `115.8` $\to$ **`110.0 MiB`** | **`+0 B`** | `0.03115` / **`+0.0704`** / **`+3.435`** | ATen sync `264->0`, `UHH 0-sync`, `0` cuSOLVER, `ok=True` |
| **`35`-ep `F2`** (`D=64, L=2`, `420` st) | `416.7 s` $\to$ `565.5 s` *(tradeoff 12-band `D=64`)* | `4.21×` $\to$ **`1.192×`** | `124.6` $\to$ **`121.7 MiB`** | **`+0 B`** | `0.03204` / `+0.0438` / `+2.332` | ATen sync `288->0`, `UHH 0-sync`, `0` cuSOLVER, `ok=True` |
| **`35`-ep `F3`** (`D=64, L=2`, `420` st) | `433.2 s` $\to$ `572.4 s` *(tradeoff 12-band `D=64`)* | `2.42×` $\to$ **`0.956×`** | `157.3` $\to$ **`126.0 MiB`** | **`+0 B`** | `0.03042` / `+0.0391` / `+2.222` | ATen sync `276->0`, `UHH 0-sync`, `0` cuSOLVER, `ok=True` |
| **`35`-ep `F4`** (`D=64, L=2`, `420` st) | `451.1 s` $\to$ `601.2 s` *(tradeoff 12-band `D=64`)* | `1.74×` $\to$ **`0.999×`** | `129.7` $\to$ **`123.5 MiB`** | **`+0 B`** | **`0.02893`** / `+0.0569` / **`+7.061`** | ATen sync `276->0`, `UHH 0-sync`, `0` cuSOLVER, `ok=True` |
| **`35`-ep `F5`** (`D=64, L=2`, `420` st) | **`2,917.5 s` $\to$ `808.6 s` (`3.61×` más rápido!)** | `2.49×` $\to$ **`1.002×`** | **`628.1` $\to$ `125.4 MiB` (`5.01×`!)** | **`+0 B`** | `0.03100` / `-0.0125` / `-3.730` | ATen sync `580->0`, `UHH 0-sync`, `0` cuSOLVER, `ok=True` |
| **`500M F5`** (`487.85M`, DEFAULT opt) | `2,853.8 ms` pre / `2,925.8 ms` cool | `6/6` pasos finitos | `27.68/39.55` $\to$ **`8.99/12.20 GiB` (`19.78/26.86 B/p`)** | **`+0 B`** | `RAM = 57.5 GiB << 117.0 GiB` | `sync_pass=True`, `0` cuSOLVER, `0` OOM, `0` NaN |
| **`1B F1`** (`930.47M`, DEFAULT opt!) | **`7,133.9` $\to$ `6,203.9 ms/paso` (`-13.0 %` más rápido!)** | `6/6` pasos finitos | `16.34/22.65` *(manual)* $\to$ **`15.43/21.07 GiB` (`17.81/24.32 B/p`)** | **`+0 B`** | `52.16 TFLOP/st`, `d884=79.0 ms`, `RAM = 61.9 GiB` | `sync_pass=True`, `10/10` órganos finitos, `nsys PASS` |
| **`1B F5`** (`942.77M`, DEFAULT opt!) | **`6,029.2 ms` pre / `5,984.7 ms` cool (`0` OOM!)** | `6/6` pasos finitos | **`49.11 GiB / OOM@60.91` $\to$ `17.30/23.51 GiB` (`19.70/26.77 B/p`, `-64.8 %`!)** | **`+0 B`** | `47.71 TFLOP/st`, `d884=39.3 ms`, `RAM = 65.7 GiB` | `sync_pass=True`, `10/10` órganos finitos, `nsys PASS` |

- **Taxonomía completa de `45` métricas (`225/225` ranuras finitas en `#3240` + `1,890/1,890` en `#3160`):** `0` `NaN`, `0` `Inf`, `0` ranuras `NA` en las `5` familias. En los `10/10` órganos (`Backbone`, `V15Coupling_Era`, `DualSSA`, `UnifiedHorizonHead`, `Wave3`, `Wave4_IGDLR`, `Wave4_SpecLip`, `Wave4_head_proj`, `Wave4_TraceBridge`, `HEDProperLoss`), las normas de gradiente son estrictamente finitas y vivas tanto a `D=64` como a `~1.0B` (`0` órganos muertos, `EXP-20EP-BUG-05` cerrado).
- **Auditoría de HPO sin fugas (`#3160` §4.1, `291` ensayos con libro mayor criptográfico `SHA-256`):** `5/5` `CoordinateCheck` (`D=64 -> 1024`) `PASS` (`|h| <= 0.0667`, `|o| <= 0.0477`), `grace_min_rung = 7` (`EXP-20EP-BUG-06` cerrado) y `5/5` rechazos honestos `REJECTED_SENSITIVITY_CLIFF` por la puerta anti-sobreajuste `DSR_BLP + CSCV-PBO + Cliff`, demostrando que el sistema jamás aprueba ruido de ventana corta.
- **Perfilado `nsys` + `cuobjdump` (`#3240` §2.2–2.3 y `#3099`):** `nsys` capturó trazas NVTX/kernel/API/memcpy limpias en `F1` (`527/545 ms`), `F5` (`1,016/1,014 ms`), `1B_F1` (`5,838–5,963 ms`, top kernel `cutlass_80_simt_sgemm_128x128` `36.2 %`) y `1B_F5` (`5,363–5,539 ms`, top kernel `cutlass_80_simt_sgemm_256x128` `31.1 %`); **`144/144` *cubins* Wave-3/4** (`#3099`) y **`24/24` *cubins* del optimizador Triton** (`#3240`) certificados con `STACK = 0 B`, `0` *spills*, `0` MMA sub-FP32 y `0` `PTX .ftz` (`(2048, 2048)` redujo VRAM reservada **`4.53×`**: `13.520 -> 2.982 GiB`).

### Diagrama 11 — Bucle de Perfilado Micro-Paso (`nsys` + `torch.profiler` + `cuobjdump`) y Verificación `35`-Épocas / `45`-Métricas

```mermaid
sequenceDiagram
    participant Runner as "Harness Read-Only (MemoryMax=85G, <=117 GiB)"
    participant NVTX as "NVIDIA nsys (NVTX + CUDA API + Memcpy)"
    participant Stack as "V15 Full-Stack (Era + DualSSA + F1..F5 + W3 + W4 + UHH + HED)"
    participant Opt as "Triton SF-Muon+BEMA (PTX .ftz=0, 0 B stack)"
    participant Gate as "Auditoria 45 Metricas + SHA-256 Ledger + cuobjdump"

    Runner->>NVTX: "Inicia traza (cuda, nvtx, osrt) + verifica 9/9 knobs IEEE"
    loop "Epocas 1..28 (Pre-Cooldown 20 B/p) y Epocas 29..35 (WSD+BEMA 28 B/p)"
        Runner->>Stack: "forward + loss (0 cuSOLVER, 0 ATen host syncs)"
        Stack->>Opt: "backward + clip + step (0 choque Ep-29, 0 B temp churn)"
        Opt-->>NVTX: "Registra kernels cutlass_80_simt_sgemm y Triton commit"
    end
    Runner->>Opt: "opt.eval() (+0.0000 B/p) sobre split OOS Mode A (< 2024)"
    Opt->>Gate: "Evalua 45/45 metricas finitas + 10/10 gradientes + TraceMask 0x0000"
    Gate-->>Runner: "Emite recibo SHA-256 + 24/24 y 144/144 cubins PASS (ncu ERR_NVGPUCTRPERM documentado)"
```

---

## Parte IX — Hoja de Ruta de Campaña Productiva `DS1`/`DS2` (`Mode A < 2024` vs. `Mode B 2024+` Sellado) y Sección de Incertidumbre

### Diagrama 12 — Hoja de Ruta Oficial de Entrenamiento Productivo Completo `DS1`/`DS2` y Apertura Única de `Mode B`

```mermaid
flowchart LR
    M0["Estado Certificado Hoy (Wave-4 #3240: 35-ep, 500M/1B en vivo, 4B verificado, 63 suites / 999 @given)"]
    M1["Fase 1 Mode A (< 2024): Pretrain SSL + SFT Multi-Horizonte 5 Familias en DS1 (36,787 ses) y DS2 (15,246 ses)"]
    M2["Fase 2 Mode A (< 2024): Calibracion VennAbers + Split-CQR + Online ACI + CAOCRC sobre split cal disjunto"]
    M3["Fase 3 Mode A (< 2024): DFL KKT + RL Etapa 4 Exclusivo F5 (WorldStepperV3SoA C++20 + TC-LOO-GRPO + CI-KNE)"]
    M4["Fase 4 Puerta Pre-Apertura: Congelar pesos SHA-256 + Torneo Rung 1-2-3 + 45 Metricas + DSR/PBO/SPA"]
    M5["Mode B Sellado (>= 2024-01-01Z): Unica Apertura Irreversible tras Firma Criptografica Final"]
    M0 --> M1 --> M2 --> M3 --> M4 --> M5
```

### Incertidumbre Abierta y Observaciones de Ingeniería No Resueltas (Transparencia Total)

1. **Permisos de Contadores de Hardware en `ncu` (`ERR_NVGPUCTRPERM`):** En este host DGX Spark no privilegiado (`RmProfilingAdminOnly=1`), `ncu` no puede leer contadores PMU; la auditoría de bajo nivel está respaldada por `nsys`, `torch.profiler`, `cProfile` y `cuobjdump` sobre `168` *cubins* (`144` Wave-3/4 + `24` optimizador Triton).
2. **Fusión Triton Pendiente de las `12` Bandas `frexp` en `ssa_temporal.py`:** Aunque en escala productiva `1B` el modelo corre **`-13.0 %` más rápido**, fusionar `_split_v_fixed_frexp_bands` en un único kernel Triton eliminaría las `~11.9k` llamadas elementales extra que hoy ralentizan las pruebas de micro-escala `D=64` en `F1..F4`.
3. **Verificación Multi-Mundo `1..15` en el Harness Directo de `WorldStepperV3SoA`:** El Mundo 0 igualó a Python bit a bit (`ac197aadfa2fc72b`), mientras el harness directo multi-mundo (`B=16`) marcó `all_16_worlds_match=False` en los mundos `1..15` (probable diferencia en valores por defecto `bar_tradability_bits` / `initial_mark_prices` del script de prueba frente a `BarInputV3Py`), pendiente de una prueba dedicada de 5 líneas en CI.
4. **Último Sync Runtime no-ATen en `checkpoint(preserve_rng_state=True)`:** Los syncs ATen en sesión completa bajaron de `264 -> 0` y el núcleo `500M`/`1B` pasó `strict_sync_pass = True`, pero en la sonda `D=64` `torch.cuda.get_rng_state()` dentro del `checkpoint` del `Backbone` dispara un sync de runtime CUDA; ofrecer `preserve_rng_state=False` en órganos deterministas cerrará el último sync runtime.
5. **Validación Empírica Multi-Semilla sobre el `100 %` de `DS1` y `DS2`:** Queda pendiente ejecutar las campañas completas multi-semilla (`>= 3–5` semillas) en `1×/2× RTX PRO 6000` (`sm_120`) y `DGX GB10` (`sm_121`) para contrastar estadísticamente (`DM`, `Hansen SPA`, `DSR`, `CSCV-PBO`) el alfa neto de `F1..F5` frente a rivales tabulares purgados en `Mode A`, antes de desprecintar jamás `Mode B` (`2024+`).

---

### Documentos Relacionados Verificados en Este Repositorio
- **Dossier Wave-3 (35 Innovaciones y 32 Invariantes):** [`v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](v15_wave3_architectural_innovations_and_invariants_dossier_es.md)
- **Dossier Wave-2 (6 Pilares, Enciclopedia `DS1`/`DS2` y `212` Cubins):** [`v15_wave2_innovations_and_architecture_dossier_es.md`](v15_wave2_innovations_and_architecture_dossier_es.md)
- **Libro Mayor Maestro de Defensa Científica V15 (§1–§11):** [`v15_master_scientific_defense_and_audit_ledger.md`](v15_master_scientific_defense_and_audit_ledger.md)
- **Memoria Día a Día (`living-research-log.md`):** [`living-research-log.md`](living-research-log.md)
- **Memoria de Investigación 1 (`mmarrs_experiment_memory.md`):** [`mmarrs_experiment_memory.md`](mmarrs_experiment_memory.md)
- **Memoria de Investigación 2 (`memoria_investigacion_2_v15_beyond_sota.md`):** [`memoria_investigacion_2_v15_beyond_sota.md`](memoria_investigacion_2_v15_beyond_sota.md)
- **Pruebas Basadas en Propiedades Wave-4 (`tests/v15/`):** [`test_w4_bema_wsd_properties.py`](../../tests/v15/test_w4_bema_wsd_properties.py), [`test_w4_4b_blackwell_memory_properties.py`](../../tests/v15/test_w4_4b_blackwell_memory_properties.py), [`test_w4_baremetal_f1f4_4b_properties.py`](../../tests/v15/test_w4_baremetal_f1f4_4b_properties.py), [`test_w4_exp35_bugfixes_properties.py`](../../tests/v15/test_w4_exp35_bugfixes_properties.py), [`test_w4_ce_core_scale_properties.py`](../../tests/v15/test_w4_ce_core_scale_properties.py) y [`test_w4_ce_rl_cal_properties.py`](../../tests/v15/test_w4_ce_rl_cal_properties.py)

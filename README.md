# MARS-TITAN V15

**Sistema Multimodal de Investigación Financiera en Precisión Exacta de 32 y 64 bits (`IEEE-754`) — `5` Familias de Modelos (`F1–F5`), `2` Conjuntos de Datos con Doble Fecha (`DS1` desde 1926 y `DS2` desde 2000), Núcleos GPU Triton Sin Truncado (`.ftz=0`), Escalado Dinámico para `DGX Spark`, `Google Cloud` y `Google Colab`, y Motor C++20 Idéntico Bit a Bit entre `x86-64` y `ARM64`**

Proyecto de investigación y desarrollo de **Gonzalo García Lama** sobre memoria neuronal adaptativa, limpieza causal de ruido financiero, exactitud numérica en 32/64 bits sin atajos, calibración probabilística y aprendizaje por refuerzo verificable.

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)

[Observatorio y Atlas Web (GitHub Pages)](https://gonxkz.github.io/mars-titan/) · [**Memoria Unificada de Investigación (Sin Jergas, Foco DGX Spark)**](docs/research/memoria_investigacion_unificada_mars_titan.md) · [Lanzador Google Cloud / Colab (DS1/DS2 Dinámico)](scripts/launch_v15_cloud_and_colab_autosize.sh) · [Cuaderno Maestro Colab](notebooks/mars_titan_v15_colab_and_gcp_master.ipynb) · [Contribuir](CONTRIBUTING.md)

---

> [!IMPORTANT]
> **Declaración de Honestidad Científica (Estado Verificado en DGX Spark · V15 Ola 5):**
> 1. **El periodo de prueba final (`desde el 1 de enero de 2024 en adelante`) sigue `100 %` SELLADO** mediante un candado unidireccional en el código para impedir cualquier mirada al futuro.
> 2. **Qué está demostrado en vivo en nuestra estación NVIDIA DGX Spark (`GB10`, tope estricto `<= 117,0 GiB`) y qué queda para producción:** Todas las pruebas ejecutadas en GPU (campañas de `35` y `55` épocas en las `5` familias, pruebas de resistencia a `500M`, `1.000M` y anchura `4.000M`, calibración post-entrenamiento SFT y simulador RL C++20) se han corrido estrictamente sobre **ventanas anteriores a 2024** para certificar velocidad real, exactitud matemática, estabilidad de memoria y ausencia de fallos. Los entrenamientos definitivos sobre los archivos completos **`DS1` (1926–2023)** y **`DS2` (2000–2023)** —donde el tamaño óptimo del modelo y sus hiperparámetros se calculan automáticamente a partir de cada dataset, nunca fijados a mano en `500M`/`1B`/`4B`— son el siguiente paso ya preparado para DGX, Google Cloud y Colab.
> 3. **Realismo financiero y transparencia:** Los mercados financieros reales tienen mucho ruido de fondo (la predictibilidad diaria teórica ronda el `0,1 %–0,5 %` de varianza explicada). Las aceleraciones y mejoras elevadas que documentamos (`35×–42×` en el núcleo GPU de atención exacta, `106,48×` en el simulador C++20, `-64,8 %` de memoria en `1B_F5`, `-73 %` a `-94 %` de error de calibración) son mediciones directas de ingeniería, precisión numérica, velocidad y calibración.

---

## Protagonista: Todo lo Verificado en Directo en nuestra NVIDIA DGX Spark (`GB10`)

```mermaid
flowchart LR
    subgraph DGX["Estación Local NVIDIA DGX Spark (GB10 · sm_121 · 121,69 GiB Unificada)"]
        SAFE["Seguridad <= 117,0 GiB\nLectura real /proc/meminfo\n0 reinicios y 0 fallos de memoria"]
        PREC["Exactitud Pura 32/64 bits\n30/30 binarios GPU sin .ftz\n0 B de pila · 0 derrames"]
        TWOSUM["Núcleo Triton Suma Exacta 3-Partes\n35-42x más rápido en D=64\n18-19x en D=2048 · -94,4% lanzamientos"]
        MEM1B["Ahorro Memoria 1.000M y 4.000M\n1B_F5: 49,1 -> 17,3 GiB (-64,8%)\n+0 B al evaluar promedios BEMA"]
        RLCPP["Simulador RL C++20\n106,48x más rápido que Python\n16/16 mundos idénticos bit a bit"]
        DYN["Producción Dinámica DS1 / DS2\nAutosizer automático según dataset\nListo para DGX, Cloud y Colab"]
    end

    SAFE --> PREC --> TWOSUM --> MEM1B --> RLCPP --> DYN
```

---

## English Executive Summary

**MARS-TITAN V15** is a bitemporal, strict **`IEEE-754 FP32/FP64`** multimodal quantitative research platform uniting **`5` canonical model families (`F1–F5`)** over **`2` uncapped point-in-time purified datasets (`DS1` Century `1926–2026` and `DS2` Modern Multimodal `2000–2026`)** across `9` strictly isolated market cohorts (`0.000e+00` cross-market bleed). Across **Waves 1–5** on our local **NVIDIA DGX Spark (`GB10`, `sm_121`, hard cap `<= 117.0 GiB`)**, we certified pure IEEE arithmetic (`9/9` knobs `'ieee'`, `0` `BF16`/`FP16`/`FP8`/`TF32`/`complex*`/`cuSOLVER`), **`30/30` custom Triton GPU binaries** (`24` fused optimizer + `6` Wave-5 register-resident `FP64` 3-limb Knuth `TwoSum` attention cubins across `sm_90`/`sm_120`/`sm_121` with **`PTX .ftz=0`, `STACK=0 B`, `0` spills**, delivering **`35–42×` speedup at `D=64`** and **`18–19×` at `D=2048`**, **`-94.4%` launches**, `0.000e+00` cancellation/leakage error), **`55`-epoch (`> 50` ep)** all-family stability (`0` NaN, smooth `0.93–1.14×` cooldown transition, `+0 B` `opt.eval()`), **C++20 RL simulation** (`106.48×` faster than Python with **`16/16` `0`-bit SHA-256 parity** across `x86-64` and `ARM64`), **`64` test suites (`2,889+` tests, `1,004+` Hypothesis properties)**, and **dynamic `DS1`/`DS2` autosizing launchers** for DGX Spark, Google Cloud (`1×/2× RTX PRO 6000`, `H100`), and Google Colab (`500M`/`1B`/`4B` are stress-test envelopes only; production width/depth and hyperparameters are always computed dynamically from `DS1` or `DS2`). **Scientific boundary:** post-2024 evaluation data (`Mode B`) remains **100% SEALED**.

---

## 1. Arquitectura Global de Extremo a Extremo (Waves 1–4)

```mermaid
flowchart TD
    subgraph DataLayer["Capa de Datos Bitemporales (Mode A < 2024-01-01Z | Mode B 2024+ SELLADO)"]
        DS1["DS1 Century Continuous (1926-2026: 2,163 ficheros, 10.54 GiB, EraTag {-1, 0, +1})"]
        DS2["DS2 Modern Multimodal (2000-2026: 446 ficheros, 8.24 GiB, 1m + SEC/CNINFO + macro PIT)"]
        ENC["Enciclopedia Wave-2 + Dual-TRIE Wave-3 (43,892 reparaciones binary64, 1,257 features FP64, Woodbury 433.5x)"]
    end

    subgraph Ingress["Purificación Causal y Aislamiento Transversal FM-8 (0.000e+00 Fuga)"]
        DEN["V15CausalDenoisingPipeline (6 etapas: Tukey 50%-breakdown -> MODWT -> Joseph Kalman -> RMT-RIE -> JS -> KKT)"]
        ERA["DatasetEraAdapter + NIPE-Era (Alineación 1930 <-> 2023: coseno 0.415 -> 0.991)"]
        ADP["V15FamilyAdapterWrapper (9 particiones legales FM-8, Single-Zero W_out=0, Guardia IEEE #1934)"]
    end

    subgraph Backbone["5 Familias Canónicas Cerradas (Registro MappingProxyType F1..F5)"]
        F1["F1: Titans MAC + Memoria 3-Niveles (PHDM-TTT, SD-Huber-MAC, PS-DiffMAC, FM8-Lyap3Mem)"]
        F2["F2: Holonic SSM + Hipergrafo FHRR en SO2 Real (CH-Holonic, Kuramoto R=1.0, PS-FHRR-HG)"]
        F3["F3: Looped Transformer + DCA + MoE (KM-FPR -93.75% FP64, CSC-Loop, CKS-MoE, SAC-DCA)"]
        F4["F4: Liquid Neural ODE + Arsenal 32 Herramientas (ISO-mHC Cayley, OPTI-LOTO + NATC)"]
        F5["F5: Tabular & Agentic Apex (CAT-TabM, Trust-TTC, Vectorizado 8.77x ops / 120.3x act., Único RL)"]
    end

    subgraph Wave4Core["Puente Espectral, Geometría Wave-4, Optimizador Triton y Trazabilidad"]
        SSA["DualSSABridge + ssa_temporal (HW-tSSA, 12-bandas frexp zero-sync, K1 2-ramas, BM-DC-RoPE)"]
        GEO["Wave-4 Geometry & Loss (IG-DLR Fisher k=1.0, SpecLip ||J||<=1.34, HED-ProperLoss -50.5% ES)"]
        OPT["Pure-IEEE Triton Optimizer + WSD(1-sqrt) + BEMA (c_{k+1}<=1-beta1, +0 B/p eval, 24/24 cubins)"]
        TRB["ZeroSync-TraceBreaker (Pébay 673.8x SDC) + V15ZeroSyncTraceHub (SHA-256 JSONL, 0 ATen syncs)"]
    end

    DS1 --> ENC
    DS2 --> ENC
    ENC --> DEN
    DEN --> ERA
    ERA --> ADP
    ADP --> F1
    ADP --> F2
    ADP --> F3
    ADP --> F4
    ADP --> F5
    F1 --> SSA
    F2 --> SSA
    F3 --> SSA
    F4 --> SSA
    F5 --> SSA
    SSA --> GEO
    GEO --> OPT
    OPT --> TRB
```

---

## 2. Flujo de Datos Bitemporales `DS1` / `DS2` y las `5` Familias Canónicas (`F1–F5`)

```mermaid
flowchart LR
    subgraph Sources["Dos Corpus Autónomos Sin Tope (0 Symlinks)"]
        D1["DS1: 1926 -> HOY (10.5435 GiB, SHA 54105045...)"]
        D2["DS2: 2000 -> HOY (8.2351 GiB, SHA 1e3b42cc...)"]
    end

    subgraph Seal["Frontera Causal y Tri-Estado"]
        MA["Mode A (< 2024-01-01T00:00:00Z): Entrenamiento, HPO y Validación"]
        MB["Mode B (>= 2024-01-01T00:00:00Z): 100% SELLADO (_v15_mode_b_tainted)"]
        TAG["EraTag int8 {-1 ERA_ABSENT, 0 STALE_PIT, +1 FRESH} (0 NaN activos)"]
    end

    subgraph FM8Wall["Muro de 9 Cohortes FM-8 (128 Cubetas Zero-Sync)"]
        US["US: EQ(17), ETF(18), FUT(22), OPT(23)"]
        CN["CN: EQ(35), FUT(38), OPT(39)"]
        CR["CRYPTO: SPOT(52), PERP(53)"]
    end

    subgraph Models["5 Familias + Cabezal Común"]
        FAM["F1..F5 (Rechazo fail-closed de F6)"]
        UHH["UnifiedHorizonHead (12 Horizontes x 19 Cuantiles > 8 ULP32 + Ruina)"]
    end

    D1 --> MA
    D2 --> MA
    D1 -. "Bloqueado" .-> MB
    D2 -. "Bloqueado" .-> MB
    MA --> TAG
    TAG --> US
    TAG --> CN
    TAG --> CR
    US --> FAM
    CN --> FAM
    CR --> FAM
    FAM --> UHH
```

### Tabla de las `5` Familias Canónicas (`F1–F5`, Waves 2–4)

El registro [`src/mars_titan/v15/families/adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py) impone un conjunto cerrado e inmutable de exactamente **`5` familias** (`"F6"` rechazado bajo `INV-P05`), todas con aislamiento `FM-8 = 0.000e+00`, `Single-Zero W_out=0`, `DualSSABridge` y `UnifiedHorizonHead`:

| Familia | Paradigma Matemático Central | Innovaciones Clave (Waves 2–4) | Recibo Verificado en Vivo (`FP64` / IEEE `FP32` / `#3240`) |
|---|---|---|---|
| **`F1`** | **Titans MAC & Memoria Asociativa 3-Niveles** | `PHDM-TTT`, `SD-Huber-MAC`, `PS-DiffMAC`, `FM8-Lyap3Mem` + `ssa_temporal` 12-bandas `frexp` | Choque `10^6σ` contenido `1,000,000×`; Lyapunov `0.950000`; **`#3240` `35`-ep `DS2_2008_GFC`**: `Ep29 2.47×→0.931×`, `CRPS 0.03240→0.03115`, `RankIC +0.0505→+0.0704`; **`1B_F1` DEFAULT**: `21.07 GiB`, **`6,203.9 ms/st` (`-13.0 %`)** |
| **`F2`** | **Holonic Behavioral SSM & Hipergrafo FHRR en `SO(2)` Real** | `CH-Holonic` (Gram–Schmidt Hermítico sin `complex*`, Kuramoto rotante), `PS-FHRR-HG`, Triton `K6-SO2` | Parseval `1.96e-11`; Kuramoto `R: 0.1057→1.0000`; `27.5×` Hopfield; **`#3240` `35`-ep**: `Ep29 4.21×→1.192×`, `ep35 tr 0.00763→0.00676`, `Sharpe1x +2.332` |
| **`F3`** | **Looped Transformer, `DCA`, `MoR` & `MoE`** | `KM-FPR` (`-93.75 %` `FP64` Cayley hoist), `CSC-Loop`, `CKS-MoE`, `SAC-DCA`, `Eq-Verifier-SGNA` | Estabilización Jacobiana `56,725×`; `7.4×` CPU / `20.3×` menos RAM `SGNA`; **`#3240` `35`-ep**: `Ep29 2.42×→0.956×`, `Sharpe1x +2.222` |
| **`F4`** | **Liquid Neural ODE & Arsenal Cognitivo `32` Herramientas** | `ISO-mHC` (Cayley $\|Q\|_2=1$), `OPTI-LOTO + NATC`, `SpecLip-Comp` (`73.8×` menos `FP64 d884`) | $\mathbb{E}[\Delta q]=0$ sobre ruido (`5.10×` brecha alfa); **`#3240` `35`-ep**: `Ep29 1.74×→0.999×`, `CRPS 0.02893`, `RankIC +0.0569`, `Sharpe1x +7.061` |
| **`F5`** | **Tabular & Agentic Apex (Única Familia en RL Etapa 4)** | `CAT-TabM`, `Trust-TTC` (*Coupled-Schulz* sin `cuSOLVER`), vectorización `EXP-35EP-BUG-03/06`, `TC-LOO-GRPO`, `CI-KNE-League` | Vectorizado **`8.77×`** ATen ops y **`120.3×` (`~121×`)** menos activaciones; **`#3240` `35`-ep**: **`3.61×` wall (`2,917.5→808.6 s`)**, **`5.01×` VRAM (`628.1→125.4 MiB`)**, `Ep29 2.49×→1.002×`; **`1B_F5` DEFAULT**: **`-64.8 %` VRAM (`49.11→17.30 GiB` pre / `23.51 GiB` cool, `0` OOM)** |

### Tabla de los `2` Datasets Autónomos Purificados (`DS1` y `DS2`)

| Propiedad | `DS1` — *Century Continuous Edition* (`1926 → HOY`) | `DS2` — *Modern Multimodal Edition* (`2000 → HOY`) |
|---|---|---|
| **Cobertura y Sello Causal** | `1926-01-02` a `2026` (`Mode A < 2024`, `Mode B` sellado) | `2000-01-03` a `2026` (`Mode A < 2024`, `Mode B` sellado) |
| **Volumen Materializado** | `2,163` ficheros (`10.5435 GiB`, `0` symlinks, SHA `54105045…`) | `446` ficheros (`8.2351 GiB`, `0` symlinks, SHA `1e3b42cc…`) |
| **Purificación & Enciclopedia** | `95,756 → 0` inv. OHLC; `758,354 → 0` `NaN` activos; `489` quiebras preservadas; `NDS-Hurst` (`18.5×` menos sesgo 1926) | `655/656 (99.85 %)` bajas Y2K pre-2024; `3.93B` barras 1m `DIFF=0`; `43,892` reparaciones `binary64`; **`1,257` features `FP64`** (`0` pares `|r|>0.999`); `Dual-TRIE` `433.5×` |

---

## 3. Despliegue Blackwell `500M / 1B / 4B`: Memoria Unificada (`DGX GB10`) vs. Discreta (`RTX PRO 6000` / `H100`)

```mermaid
flowchart TD
    OPT["Optimizador Pure-IEEE FP32 (fused_opt_triton_fp32.py: 24/24 cubins sm_90/120/121, PTX .ftz=0, STACK=0 B, +0 B/p opt.eval())"]

    subgraph Unified["Topología Unificada: NVIDIA DGX GB10 (sm_121, 121.69 GiB LPDDR5X compartidos, tope <= 117 GiB)"]
        U_GUARD["Guarda Fail-Closed: bema_cpu_offload=True BLOQUEADO (ValueError: BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY)"]
        U_500["500M_F5 vivo (487.85M): 8.99 -> 12.20 GiB, 2,854 ms/st, RAM 57.5 GiB"]
        U_1B["1B_F1 (21.07 GiB, 6,204 ms/st -13.0%) & 1B_F5 (23.51 GiB, -64.8% pre, 0 OOM)"]
        U_4B["4.0B Extrap. desde D=5120 vivo (17.67 GiB, RAM 68.75G): ~83.00 s/paso"]
    end

    subgraph Discrete["Topología Discreta: VRAM Dedicada + RAM Host Independiente (bema_cpu_offload=True PERMITIDO)"]
        D_1X["1x RTX PRO 6000 96G (sm_120): 4.0B DDP + offload -> F1 80.55 / F5 79.43 GiB (Host ~29.7G, ~20.44 s/paso)"]
        D_2X["2x RTX PRO 6000 192G (sm_120): 4.0B zero2/fsdp -> F1 65.66 / F5 57.19 GiB/GPU (~10.92 s/paso)"]
        D_H100["1x NVIDIA H100 80G (sm_90): 4.0B mom0 + offload -> F1 65.72 / F5 64.73 GiB (~38.43 s/paso)"]
    end

    OPT --> U_GUARD
    U_GUARD --> U_500
    U_GUARD --> U_1B
    U_GUARD --> U_4B
    OPT --> D_1X
    OPT --> D_2X
    OPT --> D_H100
```

### Matriz Verificada de Escala `500M / 1B / 4B` en `FP32` IEEE Estricto (`#3240`)

| Hardware / Topología | Escala y Familia | Política de Optimizador / Sharding | Huella de Memoria (Medida en Vivo o Certificado `meta` `0 B` CPU) | Latencia por Paso (`FP32` IEEE) |
|---|---|---|---|---|
| **`DGX GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`500M_F5`** (`487.85M`) | DEFAULT (`step_chunk=4M`, `+0 B/p` `eval`, `offload=False`) | **Vivo:** `8.99 GiB` (`19.78 B/p`) pre → `12.20 GiB` (`26.86 B/p`) cool (`RAM=57.5G`) | **`2,854 / 2,926 ms/st`** (`0` sync) |
| **`DGX GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`1B_F1`** (`930.47M`) | DEFAULT (sin *workaround*) | **Vivo:** `15.43 GiB` (`17.81 B/p`) pre → `21.07 GiB` (`24.32 B/p`) cool (`RAM=61.9G`) | **`6,203.9 ms/st` (`-13.0 %` vs `#3160`)**, `52.16 TFLOP/st` |
| **`DGX GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`1B_F5`** (`942.77M`) | DEFAULT (sin *workaround*) | **Vivo:** **`17.30 GiB` (`-64.8 %` vs `49.11 GiB`)** pre → **`23.51 GiB` (`0` OOM)** (`RAM=65.7G`) | **`5,985–6,029 ms/st`**, `47.71 TFLOP/st` |
| **`1× RTX PRO 6000` (`sm_120`, Discreta `96 GiB`)** | **`4.0B`** (`4.015–4.183B`) | `ddp` + `bema_cpu_offload=True` (`D <= 6144`) | **Cert. `meta` (`0 B` CPU):** `F1 80.55 / 84.00 GiB`, `F5 79.43 / 84.00 GiB` (Host `29.46–29.72 GiB`) | **`20.44 s/st`** *(extrap. `D=5120` vivo)* |
| **`2× RTX PRO 6000` (`sm_120`, Discreta `192 GiB`)** | **`4.0B`** (`4.015–4.183B`) | `zero2` (`F1`) / `fsdp` (`F5`) | **Cert. `meta` (`0 B` CPU):** `F1 65.66 GiB/GPU`, `F5 57.19 GiB/GPU` | **`10.92 s/st`** *(extrap. `D=5120` vivo)* |
| **`1× NVIDIA H100` (`sm_90`, Discreta `80 GiB`)** | **`4.0B`** (`4.015–4.183B`) | `mom0` + `bema_cpu_offload=True` | **Cert. `meta` (`0 B` CPU):** `F1 65.72 / 72.00 GiB`, `F5 64.73 / 72.00 GiB` | **`38.43 s/st`** *(extrap. `D=5120` vivo; `GB10 83.00 s`)* |

---

## 4. Ciclo de Vida Completo: Pretrain $\to$ SFT Calibración $\to$ RL C++20 $\to$ Auditoría `45`-Métricas

```mermaid
sequenceDiagram
    participant Data as DS1 / DS2 (Mode A < 2024)
    participant Pre as Pretrain SSL + Supervisado (F1..F5)
    participant SFT as Post-Entrenamiento SFT (VennAbers + Split-CQR + ACI)
    participant RL as RL Verificable F5-Only (C++20 SoA + GRPO + KNE)
    participant Aud as Auditoría 45-Métricas + TraceHub SHA-256

    Data->>Pre: Lotes purificados FM-8 (0.000e+00 fuga) + EraTag {-1,0,+1}
    Pre->>Pre: PretrainCUDAGraph (71.5-103.6x) + WSD(1-sqrt) + BEMA (c_{k+1}<=1-beta1)
    Pre->>SFT: Checkpoints + 19 Cuantiles (> 8 ULP32) + opt.eval() (+0 B/p)
    SFT->>SFT: VennAbers (-72.7%..-87.1% ECE) + Split-CQR & Online ACI (PICP80 -> 75.0-75.6%)
    SFT->>RL: Políticas calibradas F5 + restricciones CVaR / CAOCRC
    RL->>RL: WorldStepperV3SoA C++20 (56.42x, i128 femto-NAV) + TC-LOO-GRPO + CI-KNE (0-sync)
    RL->>Aud: Predicciones OOS + Ledgers JSONL SHA-256 (0x0000 TraceMask)
    Aud->>Aud: Puerta Fail-Closed 45/45 métricas + Mode-B Seal (2024+ bloqueado)
```

### Recibos Cuantitativos Verificados de la Verificación Post-Fix (`#3240`, SHA `104b3326…`) y Verificación Formal

| Área Certificada | Métrica / Artefacto | Resultado Verificado (`#3240` / Wave-4) | Notas de Rigor y Transparencia |
|---|---|---|---|
| **Pilar A (`35`-ep `F1..F5`)** | Choque `Ep29/Ep28` & `225/225` métricas | `1.74×–4.21× → 0.931×–1.192×`; `F5 3.61×` wall / `5.01×` VRAM / `3.54×` ops; **`0` ATen syncs (`264→0`)**; `5/5` ledgers (`2,100` pasos) `ok=True` | Ventana controlada Mode-A `DS2_US_2008_GFC`; compromiso `D=64` `frexp` amortizado en `1B_F1` (`-13.0 %`) |
| **Pilar B (`nsys` / `cuobjdump`)** | Trazas GPU y auditoría SASS | `nsys` limpio en `F1`/`F5`/`1B_F1`/`1B_F5`; **`24/24` cubins** opt + **`144/144` cubins** W4 + **`212` cubins** W2 (`0 B` stack, `0` `.ftz`, `0` sub-FP32) | `ncu` bloqueado por host (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`) |
| **Pilar C (SFT + RL)** | Calibración y Simulador C++20 | `VennAbers` ECE **`-72.7 %..-87.1 %`** (`0.224–0.327 → 0.042–0.061`); `Split-CQR+ACI` `PICP_80 -> 75.0–75.6 %`; `WorldStepperV3SoA` **`56.42×`** (`1,384.31 → 24.54 ms`); `GRPO` & `KNE` `0`-sync | World-0 SHA `ac197aadfa2fc72b` `0`-bit (`all_16_worlds_match=False` en arnés *direct-qty* anotado) |
| **Geometría Wave-4** | `IG-DLR`, `SpecLip`, `HED`, `TraceBreaker` | Fisher $\kappa: 6,400 \to 1.0000$ (`14.0×`/`29.7×` menos *regret*); $\|J\|_2 \le 1.3359$ (`73.8×` menos `FP64 d884`); `HED` `-50.5 %` ES (`0.3399 GiB` @ `N=15,030`); Pébay **`673.8×`** en `95σ` SDC | `FP64 gradcheck=PASS`, `0` `cuSOLVER`, `4/4` rollbacks `0`-sync |
| **Pruebas Formales y Suites** | `tests/v15/` + `130` módulos | **`63` suites**, **`2,878` `def test_*`**, **`999` `@given`** (`12` suites W4 = `333` tests / `145` `@given`); `22+27 [PROVED]`, `10/10 CX`, **`15/15 CE-01..CE-15` CLOSED**, `W4-BUG-01..18`, `EXP-20/35EP-BUG-01..06`, `MEM-BUG-01..07` | Auditoría dual `Neon XHigh + Carbon High` (`GO`) |

---

## 5. Inicio Rápido y Puertas de Verificación (`Makefile`)

Requisitos: **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), **CMake 3.25+** con compilador C++20 (`g++`/`clang++` con OpenMP) y **Node.js 20+** para la suite del observatorio web estático.

```bash
# 1. Sincronizar entorno bloqueado (Python + dependencias exactas uv.lock)
make setup

# 2. Linter rápido, formato y auditoría estructural del repositorio
make lint
uv run python scripts/check_repository.py

# 3. Suite canónica V15 en CPU (63 suites, 2,878 tests, 999 propiedades Hypothesis @given)
CUDA_VISIBLE_DEVICES="" make test-v15

# 4. Compilar motores nativos C++20/17 (-fno-fast-math -ffp-contract=off) y pasar CTest
make native-build
make test-native

# 5. Validar aplicación estática GitHub Pages (site/: estado URL, módulos, accesibilidad y CSP)
make docs

# 6. Suite en GPU Blackwell / CUDA (requiere GPU compatible con IEEE FP32 estricto)
make test-cuda
```

Para servir localmente el **Observatorio y Atlas Arquitectónico V15** ([`site/`](site/README.md)):

```bash
uv run python scripts/serve_observatory.py --port 8765
```

---

## 6. Memoria Unificada de Investigación, Lanzadores de Producción y Observatorio Web

Toda la trayectoria científica —desde las hipótesis iniciales hasta las `55` épocas y el núcleo Triton `35–42×` de la Ola 5 en nuestra DGX Spark— está unificada en un único relato claro sin jergas:

### Memoria Maestra Unificada (Actualizada a `2026-12-09`, Mostrada en GitHub Pages)
1. **[`docs/research/memoria_investigacion_unificada_mars_titan.md`](docs/research/memoria_investigacion_unificada_mars_titan.md)** — **Memoria Unificada de Investigación (Noviembre – Diciembre 2026)** en español llano con glosario, capítulo protagonista sobre nuestra **NVIDIA DGX Spark (`GB10`)**, crónica completa de exploraciones, hipótesis `H1–H5`, descartes honestos y resultados verificados Olas 1–5.
2. **[Observatorio Interactivo en GitHub Pages (`https://gonxkz.github.io/mars-titan/`)](https://gonxkz.github.io/mars-titan/)** — Pestaña **`Memoria I+D`** unificada + Atlas interactivo, telemetría y explorador Blackwell servidos estáticamente desde [`site/`](site/README.md).
3. **Lanzadores de Producción con Dimensionado Dinámico `DS1` / `DS2` (DGX Spark, Google Cloud y Google Colab):**
   - [`scripts/launch_v15_cloud_and_colab_autosize.sh`](scripts/launch_v15_cloud_and_colab_autosize.sh) — Lanzador unificado (`--dataset ds1|ds2`, `--hardware dgx_gb10|1x_rtx_pro_6000|2x_rtx_pro_6000_192g|h100_80g`) que calcula automáticamente el tamaño e hiperparámetros óptimos a partir del conjunto de datos completo elegido.
   - [`notebooks/mars_titan_v15_colab_and_gcp_master.ipynb`](notebooks/mars_titan_v15_colab_and_gcp_master.ipynb) — Cuaderno maestro para Google Colab / Workbench que restaura el paquete verificado con `SHA-256` desde Google Drive (`gdrive2:mars-titan-v15/`) y ejecuta la puerta de verificación y el entrenamiento dinámico.

### Archivo Histórico y Dossiers Técnicos Detallados
- Archivo histórico original conservado íntegro: [`docs/research/living-research-log.md`](docs/research/living-research-log.md) · [`docs/research/mmarrs_experiment_memory.md`](docs/research/mmarrs_experiment_memory.md) · [`docs/research/memoria_investigacion_2_v15_beyond_sota.md`](docs/research/memoria_investigacion_2_v15_beyond_sota.md)
- Dossiers técnicos por ola: [`v15_wave4_baremetal_geometry_bughunt_and_tracing_dossier_es.md`](docs/research/v15_wave4_baremetal_geometry_bughunt_and_tracing_dossier_es.md) · [`v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md) · [`v15_wave2_innovations_and_architecture_dossier_es.md`](docs/research/v15_wave2_innovations_and_architecture_dossier_es.md) · [`v15_master_scientific_defense_and_audit_ledger.md`](docs/research/v15_master_scientific_defense_and_audit_ledger.md)

### Informes Técnicos y Pruebas Formales de Soporte
- [`docs/research/v15_formal_invariants_and_property_proofs.md`](docs/research/v15_formal_invariants_and_property_proofs.md) · [`reports/v15_commit3_formal_invariants_and_counterexamples.md`](reports/v15_commit3_formal_invariants_and_counterexamples.md)
- [`reports/v15_2datasets_encyclopedic_bible.md`](reports/v15_2datasets_encyclopedic_bible.md) · [`reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md`](reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md) · [`reports/v15_purified_dataset_repair_ledger.md`](reports/v15_purified_dataset_repair_ledger.md)
- [`reports/v15_blackwell_fp32_kernels_report.md`](reports/v15_blackwell_fp32_kernels_report.md) · [`reports/v15_wave2_causal_denoising_innovations_v2.md`](reports/v15_wave2_causal_denoising_innovations_v2.md)

---

## 7. Mapa Verificado del Repositorio

- **[`src/mars_titan/v15/`](src/mars_titan/v15/__init__.py)** — Núcleo canónico V15:
  - [`contracts/`](src/mars_titan/v15/contracts/__init__.py): Leyes temporales `PIT`, UIDs de 62 bits ([`asset_uid.py`](src/mars_titan/v15/contracts/asset_uid.py)), etiquetas multi-horizonte ([`horizon_labels.py`](src/mars_titan/v15/contracts/horizon_labels.py)), KKT de Fredholm y formato binario `MT15`.
  - [`data_pipeline/`](src/mars_titan/v15/data_pipeline/__init__.py): Pipeline causal de `6` etapas ([`causal_denoising_innovations_v2.py`](src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py)), purificador cero-ruido, rescate intradía `1m` y cosechadores blindados contra SSRF RFC 3490.
  - [`families/`](src/mars_titan/v15/families/__init__.py): Registro cerrado `F1..F5` ([`adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py)), [`dataset_era_adapter.py`](src/mars_titan/v15/families/dataset_era_adapter.py), [`dual_ssa_bridge.py`](src/mars_titan/v15/families/dual_ssa_bridge.py) y [`unified_horizon_head.py`](src/mars_titan/v15/families/unified_horizon_head.py).
  - [`kernels/`](src/mars_titan/v15/kernels/__init__.py): Aritmética exacta `EFDD` de `106` bits ([`exact_numerics.py`](src/mars_titan/v15/kernels/exact_numerics.py)), [`ssa_temporal.py`](src/mars_titan/v15/kernels/ssa_temporal.py) y módulos Triton Blackwell IEEE `FP32` (`fe_and_targets`, `ssa`, `geometry`, `decision`, `wave3`).
  - [`rl_worlds/`](src/mars_titan/v15/rl_worlds/__init__.py) y [`stats/`](src/mars_titan/v15/stats/__init__.py): Leyes de mercado `i128` femto-NAV, puente C++20 `SoA`, control conformal selectivo ([`selective_conformal.py`](src/mars_titan/v15/stats/selective_conformal.py)) y certificación estadística.
  - [`tier_b/`](src/mars_titan/v15/tier_b/__init__.py): Geometría, pérdidas y trazas Wave-4 ([`wave4_geometry_loss_and_traces.py`](src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py)), verificador HPO/anchura ([`v15_hpo_and_scaling_verifier.py`](src/mars_titan/v15/tier_b/v15_hpo_and_scaling_verifier.py)), auditoría `45`-métricas/autosize ([`metrics_45_autosize_audit.py`](src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py)), acoplamiento `F1..F5` ([`intra_family_deep_coupling.py`](src/mars_titan/v15/tier_b/intra_family_deep_coupling.py)), currículo `SSL` ([`pretrain_world_model_curriculum.py`](src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py)), motor `SFT/RL` ([`posttrain_sft_rl_engine.py`](src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py)) y liga multi-agente ([`multiagent_selfplay_env.py`](src/mars_titan/v15/tier_b/multiagent_selfplay_env.py)).
- **[`src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py`](src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py)** y **[`src/mars_titan/ops/blackwell_async_concurrency.py`](src/mars_titan/ops/blackwell_async_concurrency.py)** — Optimizador fusionado Triton pure-IEEE (`24/24` cubins, `+0 B/p` `opt.eval()`) y contratos de memoria unificada vs. discreta (`500M / 1B / 4B`).
- **[`native/`](native/README.md)** — Motores C++20/C17 bare-metal (`v15_world_sim_core`, `v15_multiagent_sim`, `v15_rollout_soa`, `v15_exact_math.hpp`, `accurate_sum.hpp`) con paridad `0-ULP` entre `AMD EPYC` y `ARM64 Grace`.
- **[`scripts/`](scripts/README.md)** — Entrenador canónico de `5` familias ([`train_and_certify_5families_fp32.py`](scripts/train_and_certify_5families_fp32.py)), autosizer sin tope ([`full_dataset_autosize_hpo_fp32.py`](scripts/full_dataset_autosize_hpo_fp32.py)), constructores `DS1`/`DS2` y servidor local del observatorio.
- **[`site/`](site/README.md)**, **[`configs/`](configs/README.md)**, **[`data/`](data/README.md)** y **[`thesis/`](thesis/README.md)** — Observatorio web estático sin CDN externa (CSP `'self'`), perfiles de hardware `FP32` estricto ([`rtx_pro_6000_96gb_fp32_strict.json`](configs/hardware/rtx_pro_6000_96gb_fp32_strict.json), [`dgx_gb10_128gb_fp32_strict.json`](configs/hardware/dgx_gb10_128gb_fp32_strict.json)), catálogos y fuentes académicas.

---

## 8. Citación y Licencia

Distribuido bajo licencia **[MIT](LICENSE)** (avisos de terceros en [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); metadatos académicos en [`CITATION.cff`](CITATION.cff)).

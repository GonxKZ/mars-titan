# MARS-TITAN V15

**Sistema Multimodal de Investigación Financiera en Precisión Exacta de 32 y 64 bits (`IEEE-754`) — `5` Familias de Modelos (`F1–F5`), `2` Conjuntos de Datos con Doble Fecha (`DS1` desde 1926 y `DS2` desde 2000), Arquitectura Estrictamente NVIDIA Blackwell (`Google Cloud RTX PRO 6000 sm_120` + Laboratorio Local `RTX 5050 sm_120` + Contingencia `A4 B200 sm_100` + Histórico `DGX Spark GB10 sm_121`) y Motor C++20 Idéntico Bit a Bit entre `x86-64` y `ARM64`**

Proyecto de investigación y desarrollo de **Gonzalo García Lama** sobre memoria neuronal adaptativa, limpieza causal de ruido financiero, exactitud numérica en 32/64 bits sin atajos, calibración probabilística y aprendizaje por refuerzo verificable.

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)

[Observatorio y Atlas Web (GitHub Pages)](https://gonxkz.github.io/mars-titan/) · [**LÉEME de Entrenamiento Completo (RTX 5050 · 1×/2× RTX PRO 6000 · B200)**](LEEME_ENTRENAMIENTO.md) · [**Memoria Unificada e Hiperexhaustiva de Investigación (Capítulos 1–14 · Ola 6 + Certificación `113/113` `RTX PRO 6000 sm_120`)**](docs/research/memoria_investigacion_unificada_mars_titan.md) · [Lanzador Producción Blackwell (`DS1`/`DS2` Dinámico)](scripts/launch_v15_blackwell_gcp_dgx_autosize.sh) · [Contribuir](CONTRIBUTING.md)

---

> [!IMPORTANT]
> **Declaración de Honestidad Científica (Estado Verificado Ola 6 · `19/19` Mejoras · `DS1`/`DS2` `P=114` `0` Defectos · Certificación `113/113` `9/9` Ejes en `RTX PRO 6000 sm_120` · `compute-sanitizer 4/4` `0` Errores):**
> 1. **El periodo de prueba final (`desde el 1 de enero de 2024 en adelante`, `Mode B`) sigue `100 %` SELLADO** mediante candado unidireccional y lista blanca *fail-closed* `ModeAAllowlist` (`2.040` entradas `Mode A` verificadas `SHA-256`; `2.035` con `exclude_low_coverage=True`; `mode_b_rows_read == 0` certificado en la auditoría de `67,30M` filas diarias).
> 2. **Consolidación Completa Ola 5 (Commit `#5` `23443003` sobre `#1A..#4`):** promovidos **`56` módulos V15 con certificación doble `2/2 NEON_GO + CARBON_GO`** —incorporando **`Olas 3J, 3K, 3K-Triton, 3L (360°-JEPA), 3M, 3N, 4D, 4E, 4F R3, 5A, 5B, 5C, 5D y 5E`**—, **`6.506` pruebas pasadas con `0` fallos y `0` errores** (`make check`, saneamiento `101 -> 0` sin relajar aserciones, incl. neutralización de la corrupción de huso horario de `pandera` al escribir parquet), **`381/381` módulos importables**, **`18/18` módulos Triton cero-`.ftz`** (`Wave 3K-Triton` validado en vivo `sm_120`: `SIGReg 1,63e-11`, `0 B` derrames), **`6/6` suites CTest C++20**, **`3/3` pruebas formales Z3**, **`17/17` comprobaciones matemáticas externas**, **`0` CVEs abiertos** en `240` paquetes (`make audit-deps`), cargador real multi-mercado **`US / CN / CRYPTO`** + purificador `.v15b` Active-CSR (`0,0081 s` en `N = 15.300`) y arquitectura **`2× RTX PRO 6000` (`192 GiB`) `FSDP2` para `7B` con guarda dura `<= 91 EUR`** (`77,35 EUR` tope, `18,76 h` Spot / `8,21 h` Standard).
> 3. **Cosecha en silicio `RTX PRO 6000` y pendientes honestos (`Capítulo 13`):** cerradas **`20/20` corridas `Wave 3J` (`D = 128 Top-512`)** (`CN F1 R² +0,00411 / RankIC +0,07542`; `CN F4 +4,0× / RankIC +0,07761 / SR2x +0,028`; `US F3 t = +2,38`) y **ambas campañas `5/5` `Wave 3G + 3H + Wave 3E VolStd`** (`L//2 = 3` supera a `L//2 = 2` en `4/5` familias en `MSE` y `CRPS`, con la advertencia honesta de `PICP90` conservadora `0,985..0,991` y `RankIC` negativo sin preentrenamiento). Siguen **`[PENDIENTE]`** las corridas completas de las `4` fases sobre el universo entero `.v15b` (`N = 3.110..15.300`, `US + CN + CRYPTO`, `DS1 + DS2`), y **`Mode B` sigue `100 %` sellado**. Detalle íntegro en [`docs/research/memoria_investigacion_unificada_mars_titan.md`](docs/research/memoria_investigacion_unificada_mars_titan.md) (`Capítulos 12–15`).
> 4. **Ola 6 (`19/19` Innovaciones) y Certificación Real `113/113` (`9/9` Ejes) en Silicio `NVIDIA RTX PRO 6000 sm_120` (`Capítulo 14`):** unificados y certificados ambos corpus multimodales `P = 114` (`ds1_unified_v2_mode_a.v15b`: `29,47 GB`, `56.677.386` filas activas `1926–2020`; `ds2_unified_v2_mode_a.v15b`: `18,31 GB`, `35.214.894` filas activas `2000–2020`; `43.733` activos únicos; **`ALL_DATA_GATES_PASS: true` con `0` defectos**). En silicio real `NVIDIA RTX PRO 6000 Blackwell 96 GiB` (`PyTorch 2.14.1+cu130`, `Triton 3.8.0`), el gauntlet completo de `3` épocas × `9` ejes cerró **`113/113` compuertas PASS (`9/9` ejes, `0` violaciones, `120/120` celdas fase×época, `10/10` SOTA-54, `0` anomalías TUI)**, **`compute-sanitizer 4/4` = `0` errores / `0` data races**, **`ncu` + `nsys` PASS** (`_flash32_strict_fp32_fwd` `4,49 µs`, `_mhc_sinkhorn_1cta` `38,59 µs`, `_fused_sigreg_l2_proj` `5,15 µs`, `0` `.ftz`, `0` `.approx`, `0` spills, `0` host syncs en `F1..F5`, `0,0 B/paso` fuga RAM/VRAM, `0` OOM, `0` ECC, `D=5128/N=15300` PASS).
> 5. **Arranque de Producción Real en Flota Dual-Blackwell (`2× RTX PRO 6000 96 GiB` + `RTX 5050 8 GiB`) y Parada por Meseta 3-Fases (`Capítulo 15`):** implementada parada temprana real por meseta sobre `CAL` (con *rollback* al mejor checkpoint de `CAL`, `0` fugas a `DEV`/`EVAL`, techo `100` épocas) en **las `3` fases** (`Fase 1 JEPA`, `Fase 2 SFT/C-MTL` y `Fase 3 Spec-CRC`, tolerancia EMA calibrada `5e-3`). En `DS1` (`1926–2020`), **`F1` (`RTX 5050`, `100`-ep techo)** convergió limpiamente (`17` ép P1 JEPA / `12` ép P2 SFT / `8` ép P3 Spec-CRC) elevando `OOS R²` de `-0,4081` a **`+0,000315`**, recortando `CRPS` **`-22,8 %`** (`0,01531 → 0,01182`) y llevando `PICP90` a **`0,9115`** (`jepa_drift = 0,00492`, `54/54` métricas finitas); en `RTX PRO 6000` (`B=64`), **`F5 DS1`** (`CRPS -21,6 %`, `CRPSS +3,42 %`, `OOS R² +0,000103`, `PICP90 0,9109`, `54/54`) y **`F1 DS2`** (`CRPS -21,7 %`, `CRPSS +3,52 %`, `RankIC +0,00591`, `PICP90 0,9049`, `54/54`) pasaron limpios, y a escala **`D=512, L=6, N=192`** se registraron `7.464` muestras hardware con **`0` ECC / `0` OOM** (`g4-1 F1` `sRank 37,97`, `g4-2 F3` `cal_r2 +5,46e-5`, `0,0 %` neuronas dormidas). **`[PENDIENTE]`**: barrido multi-hora completo de `F2..F5` a `D=512, 100`-ep en `DS1 + DS2` y matriz completa de ablaciones; ambas máquinas Spot cerradas y borradas (`0` instancias activas) y **`Mode B` sigue `100 %` sellado**.

---

## Certificación Completa Ola 6 en Silicio `NVIDIA RTX PRO 6000 sm_120` (`113/113` Compuertas · `9/9` Ejes)

```mermaid
flowchart LR
    subgraph DATA["Corpus Multimodal P=114 (0 Defectos)"]
        D1["DS1 1926-2020
29,47 GB · 56,68M filas"]
        D2["DS2 2000-2020
18,31 GB · 35,21M filas"]
    end
    subgraph FAM5["5 Familias Independientes: JEPA + Tronco Especializado (Ola 6 19/19)"]
        F1["F1: JEPA + HOPE + Atlas + Bi-MAC + MemRL"]
        F2["F2: JEPA + Holo + EFDD + SO(4) + SympMuon"]
        F3["F3: JEPA + Ouroboros Looped Transformer L//2 + MoE"]
        F4["F4: JEPA + Liquid ODE (CfC) + Lie-PSGD LRA-Kron O(D)"]
        F5["F5: JEPA + RSM + PBLD + CAT-TabM K=8 + RL C++20"]
    end
    subgraph PIPELINE4["Ciclo Continuo 4 Fases sin Olvido Catastrofico (Techo 100 ep + Meseta CAL)"]
        P1["Fase 1: Preentrenamiento LeWM-JEPA + 360-JEPA + SIGReg"]
        P2["Puente OPLoRA -> Fase 2: SFT / C-MTL Multi-Horizonte"]
        P3["Fase 3: Especializacion EWC + Calibracion Spec-CRC"]
        P4["Fase 4 (F5): Politica RL CVaR-Dr.GRPO sobre C++20"]
        P1 --> P2 --> P3 --> P4
    end
    subgraph SILICON["RTX PRO 6000 Blackwell sm_120 (FP32 Estricto)"]
        SAN["compute-sanitizer 4/4
0 errores · 0 data races"]
        PROF["ncu + nsys + Proton + memray
Flash32 4,49 us · 0 .ftz · 0 .approx"]
        GATES["113/113 Compuertas · 9/9 Ejes
120/120 celdas · 10/10 SOTA-54
0,0 B/paso fuga · 0 OOM · 0 ECC"]
    end
    DATA --> FAM5 --> PIPELINE4 --> SILICON
```

| Métrica de Certificación Bare-Metal (`RTX PRO 6000 96 GiB`) | Resultado Medido |
|---|---|
| Compuertas totales y localización en 9 ejes | **`113/113 PASS`** · **`9/9` ejes** · **`0` violaciones** · **`0` anomalías TUI** |
| Matriz `DS1 + DS2` × `F1..F5` × `4` fases × `3` épocas | **`120/120` celdas PASS** (`60/60 DS1` + `60/60 DS2`) + **`10/10` SOTA-54 PASS** |
| Analizadores NVIDIA (`memcheck`, `racecheck`, `initcheck`, `synccheck`) | **`4/4 PASS`** (`0` errores, `0` peligros de concurrencia, `0` warnings) |
| Kernels Triton `sm_120` + CUDA Graphs (`BucketedCUDAGraphRunner6`) | **`0-ULP` exacto**, **`0` host syncs (`F1..F5 = 0`)**, `0` `.ftz`, `0` `.approx`, `0` spills |
| Rendimiento por tamaño de lote en `FP32` puro (`RTX PRO 6000`) | `B=1 -> B=64`: **`37,0×`** más sesiones/s en `D=64` (`236,8` ses/s) y **`8,4×`** en `D=512` (`45,1` ses/s, `41,9 GB` VRAM) |

---

## Protagonista: Todo lo Verificado en Directo en nuestra NVIDIA DGX Spark (`GB10` Blackwell)

```mermaid
flowchart LR
    subgraph DGX["Estación Local NVIDIA DGX Spark (GB10 · Blackwell sm_121 · 121,69 GiB Unificada)"]
        SAFE["Seguridad <= 117,0 GiB\nLectura real /proc/meminfo\n0 reinicios y 0 fallos de memoria"]
        PREC["Exactitud Pura 32/64 bits\n30/30 cubins + SO2 con .ftz=0\n0 B de pila · 0 derrames"]
        TWOSUM["Núcleo Triton Suma Exacta 3-Partes\n35,9-42,1x más rápido en D=64\n18,1-19,6x en D=2048 · -94,4% lanz."]
        MEM1B["Ahorro Memoria 1.000M y 4.000M\n1B_F5: 49,1 -> 17,3 GiB (-64,8%)\n+0 B opt.eval · fill=False 0-ULP"]
        RLCPP["Simulador RL C++20\n106,48x más rápido que Python\n16/16 mundos idénticos bit a bit"]
        DYN["Producción Dinámica DS1 / DS2\nAutosizer automático según dataset\nDGX Spark y Google Cloud RTX PRO 6000"]
    end

    SAFE --> PREC --> TWOSUM --> MEM1B --> RLCPP --> DYN
```

---

## English Executive Summary

**MARS-TITAN V15** is a bitemporal, strict **`IEEE-754 FP32/FP64`** multimodal quantitative research platform uniting **`5` canonical standalone model families (`F1–F5`)** over **`2` uncapped point-in-time purified datasets (`DS1` Century `1926–2026` and `DS2` Modern Multimodal `2000–2026`)** across `9` strictly isolated market cohorts (`0.000e+00` cross-market bleed). Targeting **NVIDIA Blackwell exclusively** (`1× NVIDIA RTX PRO 6000 96 GiB sm_120`, budget-guarded `2× NVIDIA RTX PRO 6000 192 GiB <= 91 EUR` `FSDP2`, Stage-1 local `NVIDIA GeForce RTX 5050 Laptop 8 GiB sm_120`, `HGX B200 sm_100` contingency, and archived `DGX Spark GB10 sm_121` receipts), **Commit `#5` (`23443003`)** completes Wave 5 Master Integration with **`56` dual-certified V15 modules** (Waves `3J–3N`, `4D–4F R3`, `5A–5E`), **`6,506` passed / `0` failed / `0` errors** on `make check` (`101 -> 0` zero-weakening hardening incl. neutralizing `pandera`'s write-time `PYARROW_IGNORE_TIMEZONE` bug), **`381/381` importable modules**, **`18/18` zero-`.ftz` Triton modules** (`Wave 3K-Triton` live `sm_120` `1.63e-11` vs FP64, `0 B` spills), **`6/6` C++20 CTest suites**, **`3/3` Z3 proofs**, **`17/17` external math checks**, **`0` CVEs across `240` packages**, true **`US / CN / CRYPTO`** multi-market loading + `.v15b` Active-CSR (`0.0081 s` open at `N = 15,300`), **`20/20` `Wave 3J` (`D = 128 Top-512`)** (`CN F1 R² +0.00411 / RankIC +0.07542`; `CN F4 +4.0× / SR2x +0.028`), and both `5/5` **`Wave 3G + 3H + VolStd`** runs (`L//2 = 3` beating `L//2 = 2` on `4/5` families for MSE & CRPS, with honest `PICP90`/`RankIC` caveats). Full-universe 4-phase `.v15b` training (`DS1 + DS2`) remains explicitly marked pending, and **`Mode B` (`>= 2024-01-01Z`) remains 100% SEALED**.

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
        SSA["DualSSABridge + ssa_temporal (HW-tSSA, núcleo Triton FP64 TwoSum 3-partes 35,9-42,1x, K2-CSSSA, BM-DC-RoPE)"]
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
| **`F1`** | **Titans MAC & Memoria Asociativa 3-Niveles** | `PHDM-TTT`, `SD-Huber-MAC`, `PS-DiffMAC`, `FM8-Lyap3Mem` + `ssa_temporal` Triton `FP64` `TwoSum` 3-partes (`35,9–42,1×`) | Choque `10^6σ` contenido `1,000,000×`; Lyapunov `0.950000`; **`55`-ep post-fix**: `3,94×` más rápida (`180,4 s`), `CRPS 0.03115`, `RankIC +0.0704`; **`1B_F1` Ola 5**: `21.12 GiB`, **`5,602.7 ms/st`**; **`RTX 5050` T=8**: `284,72 ms` (`0` syncs) |
| **`F2`** | **Holonic Behavioral SSM & Hipergrafo FHRR en `SO(2)` Real** | `CH-Holonic` (Gram–Schmidt Hermítico sin `complex*`, Kuramoto rotante), `PS-FHRR-HG`, Triton `K6-SO2` | Parseval `1.96e-11`; Kuramoto `R: 0.1057→1.0000`; `27.5×` Hopfield; **`#3240` `35`-ep**: `Ep29 4.21×→1.192×`, `ep35 tr 0.00763→0.00676`, `Sharpe1x +2.332` |
| **`F3`** | **Looped Transformer, `DCA`, `MoR` & `MoE`** | `KM-FPR` (`-93.75 %` `FP64` Cayley hoist), `CSC-Loop`, `CKS-MoE`, `SAC-DCA`, `Eq-Verifier-SGNA` | Estabilización Jacobiana `56,725×`; `7.4×` CPU / `20.3×` menos RAM `SGNA`; **`#3240` `35`-ep**: `Ep29 2.42×→0.956×`, `Sharpe1x +2.222` |
| **`F4`** | **Liquid Neural ODE & Arsenal Cognitivo `32` Herramientas** | `ISO-mHC` (Cayley $\|Q\|_2=1$), `OPTI-LOTO + NATC`, `SpecLip-Comp` (`73.8×` menos `FP64 d884`) | $\mathbb{E}[\Delta q]=0$ sobre ruido (`5.10×` brecha alfa); **`#3240` `35`-ep**: `Ep29 1.74×→0.999×`, `CRPS 0.02893`, `RankIC +0.0569`, `Sharpe1x +7.061` |
| **`F5`** | **Tabular & Agentic Apex (Única Familia en RL Etapa 4)** | `CAT-TabM`, `Trust-TTC` (*Coupled-Schulz* sin `cuSOLVER`), vectorización `EXP-35EP-BUG-03/06`, `TC-LOO-GRPO`, `CI-KNE-League` | Vectorizado **`8.77×`** ATen ops y **`120.3×` (`~121×`)** menos activaciones; **`#3240` `35`-ep**: **`3.61×` wall (`2,917.5→808.6 s`)**, **`5.01×` VRAM (`628.1→125.4 MiB`)**, `Ep29 2.49×→1.002×`; **`1B_F5` DEFAULT**: **`-64.8 %` VRAM (`49.11→17.30 GiB` pre / `23.51 GiB` cool, `0` OOM)** |

#### Anatomía detallada familia por familia (`F1–F5`): qué tiene dentro, innovaciones, qué probamos y por qué nos quedamos con ello

> **Por qué exactamente `5` familias cerradas (`F1..F5`, `"F6"` prohibida) y un armazón común:** Las 5 familias cubren paradigmas matemáticos independientes (memoria rápida, fases `SO(2)`, profundidad recurrente + expertos, ODE continua + 32 herramientas, y síntesis tabular + control RL), de modo que sus errores no se replican entre sí. Todas heredan el mismo armazón común [`V15FamilyAdapterWrapper`](src/mars_titan/v15/families/adapter_registry.py) (`DatasetEraAdapter` + `NIPE-Era`, muro `FM-8 = 0.000e+00`, `Single-Zero W_out=0`, `HSR-Norm` `50 %` breakdown, `ST-PeriNorm`, `ConicGLU`, `DualSSABridge` con núcleo Triton `FP64` 3-extremidades `35,9–42,1×`, `IG-DLR-Head`, `SpecLip-Comp`, `UnifiedHorizonHead` `12H × 19Q + Ruina`, optimizador Triton `MP-Muon`/`AGC-Muon` + `WSD(1-sqrt)` + `BEMA` a `+0 B/p` y `ZeroSync-TraceBreaker`).

1. **`F1` — Titans MAC & Memoria Asociativa 3-Niveles** (`F1_apex_synthesis`; troncos `TitansMAC`, `MMARRSTitan`, `MarsTitan3Mem`; `requires_maturity_memory_queue=True`, `agc_mode="all"`):
   - **Qué tiene dentro e innovaciones:** `PHDM-TTT` (memoria rápida Householder proximal-Huber en forma cerrada con decaimiento continuo $\Delta t$ para fines de semana/festivos), `SD-Huber-MAC` (umbral causal $\hat{\rho}_{t-1}$ + lectura impar `Single-Zero`), `PS-DiffMAC` (resta diferencial antes de `GroupRMSNorm` con $\lambda = \tanh\theta$) y `FM8-Lyap3Mem` (contracción exacta `0,950000` + claves angulares $\frac{\pi}{4}\tanh$).
   - **Qué probamos, qué descartamos y por qué se queda:** descartamos el umbral Huber dependiente del propio choque (nulo ante `10^6σ`), la lectura cuadrática `o * M(o)` (confundía `-100σ` con `+100σ`, `cos +0,9998`), la normalización solo en la 2.ª rama diferencial (`487,2×` ruido fantasma en calma) y la memoria compartida entre bolsas (`6,41e-2` fuga). Tras cerrar estos 4 defectos + núcleo Triton 3-extremidades (`3,94×` más rápida en `55` ép) y `readout_lr_floor` en `D=1024` (`RankIC 6,8×` hasta `+0,0738`, `Sharpe +4,88`; `1B_F1` vivo `21,12 GiB`, `5.603 ms/st`), se queda como la especialista insustituible en adaptación rápida en tiempo de test ante cambios de régimen.
2. **`F2` — Holonic Behavioral SSM & Hipergrafo FHRR en `SO(2)` Real** (`F2_holonic_apex`; troncos `StandaloneHolographicBrainModel`, `PatchTSTSOTA`, `MambaStockSOTA`; `preserve_phase_norm=True`, `0` dtypes `complex*`):
   - **Qué tiene dentro e innovaciones:** `CH-Holonic` (Gram–Schmidt Hermítico 3-vías `macro + sector + idio` en pares reales `(re, im)` `FP64` + Kuramoto en marco rotante con transporte paralelo), `PS-FHRR-HG` (puerta radial en silencio + Hopfield $\beta\sqrt{D/64}$ + Laplaciano dual pasa-baja/pasa-alta) y núcleo Triton `K6-SO2` (`tl.sqrt_rn`/`tl.div_rn`, `.ftz.f32=0`).
   - **Qué probamos, qué descartamos y por qué se queda:** descartamos `F2_apex_synthesis` con `SSPG-RS` (`-8,5` puntos de Sharpe por romper fases), `complex64`/`DyT` (`0,1475` deformación de fase), la proyección real 1D (mataba `50 %` de canales), Kuramoto estático (`R=0,1057`, `54°` retraso) y el hipergrafo solo pasa-baja (borraba el `100 %` del *spread* intra-sector). **`F2_holonic_apex`** recuperó **`+9,41` Sharpe**, Parseval `1,96e-11`, Kuramoto `R = 1,0000` (`0,00°`), Hopfield `27,5×` (`2,75 % → 75,54 %`) y `67/67` pruebas GPU `SO(2)`+DeltaNet en verde; se queda como la única especialista en geometría cíclica y rotaciones sectoriales.
3. **`F3` — Looped Transformer, `DCA`, `MoR` & `MoE`** (`F3_apex_synthesis`; troncos `MMARRSTitan`, `MarsTitanScalableMoELoopNet`; linaje `V12.5–V12.7`, `agc_mode="all"`):
   - **Qué tiene dentro e innovaciones:** `KM-FPR` (normalización Schur 1-paso + operador Cayley $32\times 32$ + relajación Krasnoselskii–Mann $\kappa \le 0,92$ + parada certificada de Banach), `CSC-Loop` (integrador simpléctico Störmer–Verlet bi-Lipschitz `[0,622, 0,896]`), `CKS-MoE` (enrutador continuo exacto-$K$ que envía `100 %` del ruido OOD al experto compartido), `SAC-DCA` (atención convexa en profundidad anclada a $h^{(0)}$) y `Eq-Verifier-SGNA` (lectura Boltzmann idéntica `train/eval` + grafo disperso $O(N K_e)$ `0`-sync).
   - **Qué probamos, qué descartamos y por qué se queda:** descartamos `symplectic_peri` (Jacobiano **`38,70`**), `tanh^3` (`4 %` gradiente), `DCA` sin ancla (`7,89e4`), `MoR` `argmax` (`28,7 %` salto `train/eval`), `TopK-Sigmoid` (salto `0,669` en empates) y `SGNA` denso (`6,97 GB`). Con `F3` V15 logramos **`56.725×`** más estabilidad Jacobiana, `0,00 %` salto `train/eval`, `7,4×` velocidad / `20,3×` menos RAM en `SGNA` y la mayor caída de `CRPS` OOS en `40` HPO de `55` ép (**`-28,6 bps`**, `0,03445 → 0,03159`).
4. **`F4` — Liquid Neural ODE & Arsenal Cognitivo `32` Herramientas** (`F4_apex_synthesis`; tronco `TitansCognitiveCore`, variante `F4_arsenal32`; `agc_mode="exclude_f4"`):
   - **Qué tiene dentro e innovaciones:** `ISO-mHC` (hiper-conexiones isométricas en el monoide de Helmert $SO(3)$ con Rodrigues–Cayley analítico sin Sinkhorn, `-95 %` FLOPs), `OPTI-LOTO + NATC` (atribución marginal ortogonal *Leave-One-Tool-Out* con $\mathbb{E}[\Delta q]=0$ en ruido + consenso consciente de norma), registro `ToolRegistryV15` de `32` herramientas sin colisiones y `SpecLip-Comp` (`73,8×` menos `FP64 d884`).
   - **Qué probamos, qué descartamos y por qué se queda:** descartamos `mHC` Sinkhorn (aplastaba la diversidad al `2,34 %` en 32 capas e impedía restar flujos), el `LOTO` ingenuo (premiaba `15,6×` más al ruido blanco cuando `IC < 0`) y el *clipping* `AGC` global sobre sus constantes de tiempo ODE. Se queda por su isometría exacta `1,000000`, su **`5,10×`** mayor separación alfa-vs-ruido y su liderazgo en `35` ép `DS2_2008_GFC` (`Ep29 0,999×`, `CRPS 0,02893`, `Sharpe1x +7,061`).
5. **`F5` — Tabular & Agentic Apex *(Única familia en RL Etapa 4)*** (`F5_apex_synthesis`; troncos `MarsTitanF5ApexAgentic`, `MarsTitanOmni5FamilyApex`; `requires_maturity_memory_queue=True`, `agc_mode="exclude_f4"`):
   - **Qué tiene dentro e innovaciones:** `CAT-TabM` (compactificación biyectiva $\frac{2}{\pi}\arctan(\operatorname{asinh}(x/\sigma))$ sin *aliasing* + `TabM` no lineal `GELU` consciente de `EraTag`), `Trust-TTC` (*Coupled-Schulz* sin `cuSOLVER`, `162,1×` más suave), vectorización `EXP-35EP-BUG-03/06`, `W5-LEARN-01` (MoE sigmoide corregido) y, en Etapa 4, **tronco predictivo congelado** + política residual `F5ExecutionOverlayPolicy` entrenada con `CVaR-Dr.GRPO`/`TC-LOO-GRPO`, `IQL/Cal-QL`, `FS-ReST`, `MC-ReSTEM`, `CI-KNE-League` y simulador C++20 `WorldStepperV3SoA` (`106,48×`, **`16/16` mundos idénticos `0`-bit**).
   - **Qué probamos, qué descartamos y por qué se queda:** descartamos `cos(2πkx)` (*aliasing* en `50,2 == 0,2` y confusión `0,0`/ausente), SVD `cuSOLVER` en `TTC` (Jacobiano `527,34`), los bucles Python que provocaban OOM en `1B_F5` (`60,91 GiB`), la penalización *softmax* sobre MoE sigmoide (`W5-LEARN-01`) y **descartamos aplicar RL sobre pesos predictivos o extenderlo a `F1..F4`** (evidencia `Catch Alpha`/`Trade-R1`). Se queda como nuestra especialista tabular (`R² 0,4947 → 0,6555`, **`8,77×`** ops, **`120,3×`** menos activaciones, **`-64,8 %`** VRAM en `1B_F5` `4.931 ms/st`, `0` OOM) y único puente seguro hacia ejecución realista con costes de impacto.

### Tabla de los `2` Datasets Autónomos Purificados (`DS1` y `DS2`) y Cómo se Construyeron

| Propiedad | `DS1` — *Century Continuous Edition* (`1926 → HOY`) | `DS2` — *Modern Multimodal Edition* (`2000 → HOY`) |
|---|---|---|
| **Cobertura y Sello Causal** | `1871` macro / `1926-07-01` renta variable a `2026` (`Mode A < 2024`, `Mode B` sellado) | `2000-01-03` a `2026` (`Mode A < 2024`, `Mode B` sellado, `modern_filter_start_date = 2000-01-01`) |
| **Volumen Materializado** | `2.163` ficheros (`10,5435 GiB`, `0` symlinks, SHA `54105045…`) | `446` ficheros (`8,2351 GiB`, `0` symlinks, SHA `1e3b42cc…`) |
| **Relación exacta desde el año 2000** | **Superconjunto exacto de `DS2` + historia `1926–1999` (`+1.718` ficheros, `+2,31 GiB`)** | **`444 / 446` ficheros (`100 %` de los datos `2000+`, `99,97 %` bytes) son idénticos bit a bit (`SHA-256`) a `DS1`** (`391` misma ruta + `53` `holdout_2024` mismo hash; los `2` restantes son índice y log) |
| **Purificación y Enriquecimiento** | `95.756 → 0` inv. OHLC; `758.354 → 0` `NaN` activos; `489` quiebras preservadas; `NDS-Hurst` (`18,5×` menos sesgo 1926); `21,46M` filas `century_purified` | `655/656 (99,85 %)` bajas US y `141/141 (100 %)` bajas CN pre-2024; `3,93B` barras `1m` `DIFF=0`; `116.884` celdas reparadas reversibles (`+43.892` `binary64`); `620` vars enciclopédicas (`1.257` totales `FP64`, `0` pares `|r|>0,999`) |

#### Proceso completo de construcción, reparación, enriquecimiento y sellado de `DS1` y `DS2`
Todo el proceso se ejecuta de forma determinista y sin tocar los archivos originales (`11/11` fuentes intactas bit a bit, `78/78` pruebas `-W error`) en [`scripts/v15_materialize_purified_dataset.py`](scripts/v15_materialize_purified_dataset.py) y [`scripts/v15_complete_2datasets_encyclopedia.py`](scripts/v15_complete_2datasets_encyclopedia.py):

1. **Integración multi-fuente sin tope de activos:** une los paneles diarios US (`6.037 × 15.300`) y CN (`5.816 × 5.318`), la historia secular **`century_purified/`** (`US 1926–1999`: `20,64M` filas; `CN 1992–1999`: `818K` filas), cripto (`2014–2026`), `holdout_2024` (`62,77M` filas), `20/21` series macro `FRED` cosechadas en vivo para `Mode B` (`2024–2026`, dejando `GOLDAMGBD228NLBM` HTTP 404 sin fabricar datos), rescate intradía `1m` (`3.932M` barras con `DIFF=0` + `5` tablas por activo con `135.259` filas), y auditoría en solo lectura de `external_v14/` (`2,35 GiB`: SEC `8-K`/XBRL PIT, CNINFO PIT, llamadas de resultados, Benzinga, FOMC, GDELT, OAP/JKP/AQR/KF, derivados Binance) y `external_v13/` (`11,96 GiB`: `finmultitime`, `us_delisted`, `binance_vision`, `baostock`).
2. **Reparación forense celda a celda 100 % reversible (`116.884` filas en libro mayor + `quality_flags_u16.npy`):**
   - **`panels/US`:** localizado el `100 %` (`95.756 / 95.756`) de inversiones `OHLC` en el bloque secundario (`col >= 4.213`); reparadas `107.478` barras (`116.831` celdas), `11.719 → 0` `NaN` parciales, `3` precios `<= 0` (`WMLP`, `GBB`, `BLJ`), `1.213` aperturas corruptas recortadas a `[L, H]` sin fabricar mechas falsas (`EMX O=100.001`, `PETQ O=0,0001`), `1` `H<L` (`AMCA`) y **`1` única corrección de `close_adj` en `32,34M` barras** (`EPR-C 2012-12-28`, salto `0,1×`), con reversibilidad `uint32` `SHA-256` `4/4`.
   - **`CBOE VIX`, `FINRA`, `Moody's` y `holdout_2024`:** `47 → 0` inversiones de apertura en `VIX`; `3` símbolos `"NA"` restaurados en `FINRA` + desplazamiento a reloj `T+1` XNYS `09:30 ET` (`19.707` `Mode A` / `9.900` `Mode B`); derivados `9.536` (`Mode A`) + `730` (`Mode B`) diferenciales `Moody's DBAA - DAAA` en `FP64` (sin rellenar ICE BofA sintéticamente); cuarentena de `finrpt_cn.parquet` (`6.825` textos vacíos -> `QUARANTINE_EMPTY_TEXT_ARTIFACT`); y empalme causal **`forward_chain_holdout_ohlc_causal`** en la costura `2023-12-29 → 2024-01-02` corrigiendo la escala *houfuquan* vs *backward-adj* en `810` acciones CN (`0,2670 → 0,99853`, `0.000e+00` fuga futura).
3. **Arranque causal `Y2K` (`520` sesiones `1997–1999`) sin sesgo de supervivencia ni fuga post-2023:** construido exclusivamente desde archivos congelados pre-2024 (`Quandl WIKI 2018-03-27` + `Stooq 2017-11-10` para US; `baostock` para CN, con guarda *fail-closed* `max_date < 2024-01-01` que elimina fugas de splits 2026 como `BKNG`), logrando **`655/656` (`99,85 %`) bajas históricas US** y **`141/141` (`100 %`) bajas CN**, para que `2000-01-03` arranque con el `100 %` de sus indicadores poblados y `0` `NaN`.
4. **Enciclopedia `FP64` (`620` vars no redundantes + `<feat>__era_i8`) y purificación en `6` etapas:** `140` variables macro/curva/ciclo (incluyendo `fsi_causal` con `5,06×` menos `VR(5)` que `NFCI` y reindexación mensual exacta en el hueco `2025-10` de `CPIAUCSL`/`UNRATE`), `146/145/145` variables de amplitud, liquidez y Física Oculta de Mercado (`#2512`: absorción sistémica, `BVC`, `lead_lag_asym`, `9` factores `Q5-Q1`) y `44` de `FINRA`, cada una con su etiqueta `int8` `<feat>__era_i8` (`+1/0/-1`, `0,19 MiB` ZSTD, **`758.354 → 0` `NaN` activos**), más la cadena causal de `6` etapas (`78,08×` menos ruido microestructural).
5. **Sellado autónomo con *hardlinks* POSIX (`0` symlinks) y paridad criptográfica `2000+`:** ambos manifiestos `SHA-256` (`DS1` y `DS2`) comparten exactamente los mismos `444` archivos de datos desde el año 2000 (`0` discrepancias `SHA-256`, idénticos tipos `FP32/FP64` y mismas columnas), añadiendo `DS1` únicamente los `1.718` ficheros previos al año 2000 (`1926–1999`), y ambos están respaldados con verificación `SHA-256` (`0 differences found`) en `gdrive2:mars-titan-v15/`.

---

## 3. Despliegue en Arquitectura Blackwell (`500M / 1B / 4B`): Memoria Unificada (`DGX Spark GB10`) vs. Google Cloud Discreta (`NVIDIA RTX PRO 6000`)

```mermaid
flowchart TD
    OPT["Optimizador Pure-IEEE FP32 (fused_opt_triton_fp32.py: 24/24 cubins + 6/6 TwoSum + SO2, PTX .ftz.f32=0, STACK=0 B, +0 B/p opt.eval())"]

    subgraph Unified["Topología Unificada Blackwell: NVIDIA DGX Spark GB10 (sm_121, 121,69 GiB LPDDR5X, tope <= 117 GiB)"]
        U_GUARD["Guarda Fail-Closed: bema_cpu_offload=True BLOQUEADO (ValueError: BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY)"]
        U_500["500M_F5 vivo (487,85M): 8,99 -> 12,20 GiB, 2.922 ms/st, RAM 67,1 GiB"]
        U_1B["1B_F1 (21,12 GiB, 5.603 ms/st) & 1B_F5 (23,59 GiB, 4.931 ms/st, -64,6% pre, 0 OOM)"]
        U_4B["4,0B Extrap. desde D=5120 vivo (17,67 GiB, RAM 83,86G): ~77,91 s/paso"]
    end

    subgraph Discrete["Topología Discreta Blackwell en Google Cloud: VRAM GDDR7 Dedicada + RAM Host Independiente (bema_cpu_offload=True PERMITIDO)"]
        D_1X["Google Cloud 1x NVIDIA RTX PRO 6000 96G (Blackwell sm_120): 4,0B DDP + offload -> F1 80,55 / F5 79,43 GiB (Host ~29,7G, ~19,19 s/paso)"]
        D_2X["Google Cloud 2x NVIDIA RTX PRO 6000 192G (Blackwell sm_120): 4,0B ZeRO-2/FSDP -> F1 65,66 / F5 57,19 GiB/GPU (~10,25 s/paso)"]
    end

    OPT --> U_GUARD
    U_GUARD --> U_500
    U_GUARD --> U_1B
    U_GUARD --> U_4B
    OPT --> D_1X
    OPT --> D_2X
```

### Matriz Verificada de Escala `500M / 1B / 4B` en `FP32` IEEE Estricto (Arquitectura Blackwell · Ola 5)

| Hardware Blackwell / Topología | Escala y Familia | Política de Optimizador / Sharding | Huella de Memoria (Medida en Vivo o Certificado `meta` `0 B` CPU) | Latencia por Paso (`FP32` IEEE) |
|---|---|---|---|---|
| **`DGX Spark GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`500M_F5`** (`487,85M`) | DEFAULT (`step_chunk=4M`, `+0 B/p` `eval`, `offload=False`) | **Vivo:** `8,99 GiB` (`19,78 B/p`) pre → `12,20 GiB` (`26,86 B/p`) cool (`RAM=67,1G`) | **`2.922 / 3.012 ms/st`** (`0` sync) |
| **`DGX Spark GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`1B_F1`** (`942,69M`) | DEFAULT + Ola 5 (`TwoSum` 3-limb, `NS-5` reciclado) | **Vivo:** `15,48 GiB` pre → `21,12 GiB` (`24,06 B/p`) cool (`RAM=80,5G`) | **`5.602,7 ms/st` (`-9,7 %` vs W4)**, `52,16 TFLOP/st` |
| **`DGX Spark GB10` (`sm_121`, Unificada `<= 117 GiB`)** | **`1B_F5`** (`959,58M`) | DEFAULT + Ola 5 (sin *workaround*) | **Vivo:** **`17,38 GiB` (`-64,6 %` vs `49,11 GiB`)** pre → **`23,59 GiB` (`26,39 B/p`, `0` OOM)** (`RAM=79,3G`) | **`4.931,0 ms/st` (`-17,6 %` vs W4)**, `47,71 TFLOP/st` |
| **`Google Cloud 1× RTX PRO 6000` (`sm_120`, `96 GiB`)** *(Producción)* | **`4,0B`** (`4,015–4,183B`) | `ddp` + `bema_cpu_offload=True` (`D <= 6144`) | **Cert. `meta` (`0 B` CPU):** `F1 80,55 / 84,00 GiB`, `F5 79,43 / 84,00 GiB` (Host `29,46–29,72 GiB`) | **`~19,19 s/st`** *(extrap. `D=5120` vivo)* |
| **`Google Cloud 2× RTX PRO 6000` (`sm_120`, `192 GiB`)** *(Producción)* | **`4,0B`** (`4,015–4,183B`) | `zero2` (`F1`) / `fsdp` (`F5`) | **Cert. `meta` (`0 B` CPU):** `F1 65,66 GiB/GPU`, `F5 57,19 GiB/GPU` | **`~10,25 s/st`** *(extrap. `D=5120` vivo)* |
| **`Laboratorio Local RTX 5050 Laptop` (`sm_120`, `8 GiB`)** *(Etapa 1)* | **`D=128..512`** (`F1..F5`, `ceddf98f` vivo) | `Exp A 5/5 PASS`, `CUDA 221/221`, `131` cubins `0` PTX `.ftz` (`6,37 GiB` útiles) | **Vivo (`ceddf98f`):** `95–328 MiB` alloc (`500M/1B/4B` → `OOM` en `8 GiB`) | `291–3.080 ms` (`T=8`) · `2,27 ms` `CUDAGraph` (`77,3×`) |
| **`Google Cloud A4 HGX B200` (`sm_100`, `180 GiB` HBM3e)** *(Contingencia)* | **`4,0B`** (`28 B/p` residentes) | `ddp` sin *offload* agresivo (`75 TFLOPS` no-Tensor, `7,7–8,0 TB/s`) | **Teórico `FP32`:** `~110 GiB << 165 GiB` seguros en `1× GPU` | Contingencia opcional post-`P0.7` |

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
    RL->>RL: WorldStepperV3SoA C++20 (106.48x, 16/16 0-bit, i128 femto-NAV) + TC-LOO-GRPO + CI-KNE (0-sync)
    RL->>Aud: Predicciones OOS + Ledgers JSONL SHA-256 (0x0000 TraceMask)
    Aud->>Aud: Puerta Fail-Closed 45/45 métricas + Mode-B Seal (2024+ bloqueado)
```

### Recibos Cuantitativos Verificados (Olas 4–5 y Auditoría Integral `354` Fuentes / `65` Suites)

| Área Certificada | Métrica / Artefacto | Resultado Verificado (Olas 4–5 + Auditoría Integral) | Notas de Rigor y Transparencia |
|---|---|---|---|
| **Pilar A (`55`-ep `F1..F5` + `49` HPO)** | Choque `Ep29/Ep28`, núcleo Triton y `225/225` métricas | `1.74×–4.21× → 0.93–1.14×`; **`F1 3,94×`** y **`F5 2,93×`** más rápidas (`55` ép); `TwoSum` 3-limb **`35,9–42,1×`** (`D=64`) / **`18,1–19,6×`** (`D=2048`); `5/5` familias `fill_uninitialized_memory=False` **`0-ULP` (`-18,7 %..-32,3 %`)** | Ventanas Mode-A pre-2024; `0` NaN; ledgers JSONL SHA-256 `ok=True`; `DS1`/`DS2` completos reservados para producción |
| **Pilar B (`nsys` / `cuobjdump` / Hot-Path Blackwell)** | Trazas GPU, SASS/PTX y núcleos *hot-path* | `nsys` limpio (`0` ATen syncs); **`34/34` cubins** (`24` opt + `6` `TwoSum` + **`4` Blackwell Hot-Path `CAP_PSD` `22,8×` / `AGC` `44,6×` / `GRAM_EIG` `17,75×` / `SCHULZ_INV` `62,93×` en `(24,8,8)` `max_diff=5,33e-15`**) + `SO(2)` `sqrt.rn`/`div.rn` (`0 B` stack, **`PTX .ftz.f32=0`**, `0` derrames); `SSA FM-8` `N=2.000` **`150,6×`**; `_sanitize` **`4,78×`**; `GradientWeightObserver` **`-83,5 %..-87,6 %` syncs** (`9.276→1.530` en `F1`, `13.446→1.668` en `F5`); `K3-CRPS-FZ0` activo con `horizon_mask`; `PCGrad+FAMO` **`-33 %` `autograd.grad`**; `use_gaussian_gap_init` **`-8,9 %..-17,9 %`** CRPS OOS | `ncu` bloqueado por host (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`); nunca evadido; `cholesky_ex` en `12×12` medido más lento (`0,83×`) y revertido a `solve_ex` |
| **Aprendizaje SOTA & 2 Innovaciones Propias (`CQ-TWC` + `GP-STF`)** | `v15_cq_twc_and_gp_stf.py`, `FinanceFAMO`, `SN-TeleLoss`, `AGC` | **A/B justa en `NVIDIA GB10` (`IEEE FP32/FP64`, cero trampas):** OOS **`RankIC +0,2291 → +0,2513` (`+9,7 %`)**, **`CRPS 0,07223 → 0,07166`**, **`DirAcc 58,0 % → 59,3 %` (`+1,3 pp`)**, **`Turnover 1,218 → 0,278` (`-77,2 %`, `4,38×` menos rotación)**, **`Sharpe 2× +28,72 → +29,23`**; en estrés de sobreconfianza `CQ-TWC` reduce **`ECE -68,1 %`** (`0,2139 → 0,0682`) y **`Brier -64,8 %`** (`0,1544 → 0,0543`) | Corregidos `crps_deep` (fuga `-0,33/-0,50` a `dfl_group`), inanición `75:1` de `FinanceFAMO`, `SN-TeleLoss` `4!=10`, trampa `AGC` Paso 1 en `W_out=0`, y `weight_decay=0` en cabezas de lectura (`AdamC`/`Muon-SW`) |
| **Pilar C (SFT + RL C++20)** | Calibración y Simulador C++20 | `VennAbers` ECE **`-73,5 %..-94,3 %`**; `Split-CQR+ACI` `PICP_80 -> 75,0–75,6 %`; `WorldStepperV3SoA` **`106,48×`** (`1.384,3 → 13,0 ms`); `GRPO` & `KNE` `0`-sync | **`16/16` mundos idénticos `0`-bit SHA-256** entre `x86-64` y `ARM64` (`F5` tronco congelado + política residual) |
| **Geometría Wave-4** | `IG-DLR`, `SpecLip`, `HED`, `TraceBreaker` | Fisher $\kappa: 6,400 \to 1.0000$ (`14.0×`/`29.7×` menos *regret*); $\|J\|_2 \le 1.3359$ (`73.8×` menos `FP64 d884`); `HED` `-50.5 %` ES (`0.3399 GiB` @ `N=15,030`); Pébay **`673.8×`** en `95σ` SDC | `FP64 gradcheck=PASS`, `0` `cuSOLVER`, `4/4` rollbacks `0`-sync |
| **Pruebas Formales y Auditoría** | `tests/v15/` + `355` archivos fuente | **`65` suites**, **`3,202+` tests**, **`1,000+` `@given`**; `67/67` `SO(2)`+DeltaNet GPU; `30/30` Wave-5+Audit+Adversarial GPU (`-W error`); `4/4` C++20; `73/73` `site/`; **`25` defectos reales cerrados (incl. `1 P0 + 6 P1 + 3 P2` de auditoría adversarial hostil)** | Auditoría adversarial hostil + dual `Neon XHigh + Carbon High` (`GO`); `0` `W4/W5` pendientes |

---

## 5. Inicio Rápido y Puertas de Verificación (`Makefile`)

Requisitos: **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), **CMake 3.25+** con compilador C++20 (`g++`/`clang++` con OpenMP) y **Node.js 20+** para la suite del observatorio web estático.

```bash
# 1. Sincronizar entorno bloqueado (Python + dependencias exactas uv.lock)
make setup

# 2. Linter rápido, formato y batería integral CPU (Commit #5: 6.506 passed, 0 failed, 0 errors)
make lint
make check

# 3. Suite canónica V15 en CPU (tests/v15/, propiedades Hypothesis @given)
CUDA_VISIBLE_DEVICES="" make test-v15

# 4. Compilar motores nativos C++20/17 (-fno-fast-math -ffp-contract=off) y pasar 6/6 CTest
make native-build
CUDA_VISIBLE_DEVICES="" make test-native

# 5. Validar aplicación estática GitHub Pages (site/: 95+ pruebas estado URL, CSP y Memoria I+D)
CUDA_VISIBLE_DEVICES="" make docs

# 6. Auditorías formales y de dependencias (Z3 3/3, referencias matemáticas externas 17/17, 0 CVEs) + monitor TUI
CUDA_VISIBLE_DEVICES="" make audit-z3
CUDA_VISIBLE_DEVICES="" make audit-oracles
CUDA_VISIBLE_DEVICES="" make audit-deps
make monitor

# 7. Suite en GPU Blackwell / CUDA (requiere GPU compatible con IEEE FP32 estricto)
make test-cuda
```

Para servir localmente el **Observatorio y Atlas Arquitectónico V15** ([`site/`](site/README.md)):

```bash
uv run python scripts/serve_observatory.py --port 8765
```

### 5.1 Flujos Operativos Blackwell, Campañas Promovidas y Compuertas Pre-Paso-0

La guía operativa completa —con recetas de **1 comando** separadas para **(a) Laboratorio local `NVIDIA GeForce RTX 5050` (`8 GiB` WDDM2, `C_alloc = 5.400 MiB`, `K <= 4` `CUDAGraph`)**, **(b) Producción en Google Cloud G4 (`g4-standard-48` `1×` / `g4-standard-96` `2× NVIDIA RTX PRO 6000 Blackwell`, `96/192 GiB`, `shard_workers` y `DDP/ZeRO-2` real sin GPU inactiva)** y **(c) relevo atómico `_SYNC_OK.json` post-sync hacia almacenamiento remoto**— vive en **[`LEEME_ENTRENAMIENTO.md`](LEEME_ENTRENAMIENTO.md)**.

```bash
# 1. Compuerta global 18/18 Triton Zero-FTZ (cubins Blackwell sm_120/sm_100):
uv run pytest -q -W error tests/v15/test_strict_fp32_ptx_gate.py

# 2. Perfilador Extremo por Función (modos off / lightweight / extreme + auditor AST de syncs):
CUDA_VISIBLE_DEVICES="" uv run python scripts/profile_extreme_blackwell.py \
  --mode extreme --device cpu --steps 4 --synthetic-e2e-bench --fail-on-inconsistency

# 3. Simulador C++20 libre de arbitraje Gatheral (ow_impact_mode=1), Horizontes (O20 != O2O) y Dual-Stage Blackwell:
CUDA_VISIBLE_DEVICES="" uv run pytest -q -W error \
  tests/v15/test_p0_1_gatheral_no_arbitrage.py \
  tests/v15/test_canonical_horizons_and_first_passage.py \
  tests/v15/test_blackwell_pro6000_dual_stage.py

# 4. Dry-run de campaña promovida Wave 3F (US / CN / CRYPTO, RTX 5050 o 1×/2× RTX PRO 6000):
CUDA_VISIBLE_DEVICES="" uv run python scripts/run_wave3f_5family_predictive_breakthrough_campaign.py \
  --hardware-profile g4_pro6000_96g --market CN --families F1,F2,F3,F4,F5 \
  --seeds 42 --breadth 1024 --epochs 12 --mps-workers 5 --dry-run

# 5. Dry-run del lanzador unificado Blackwell (rtx_5050 | g4-standard-48 | g4-standard-96 | a4-highgpu):
bash scripts/launch_v15_blackwell_gcp_dgx_autosize.sh \
  --hardware g4-standard-96 --dataset dual --stage train_certify \
  --market ALL_WITH_CRYPTO --families F1,F2,F3,F4,F5,OMNI_5FAM --seeds 42 --dry-run
```

- **Interruptores arquitectónicos verificados (`0-ULP` apagados):** `F1` reloj semigrupo (`use_f1_semigroup_clock`) y ortogonalidad cuadrática; `F2` `DampedSO2ChordCell` (`use_f2_damped_so2_chord`) y aislamiento `FM-8` `0-ULP`; `F3` abstención `129p` (`use_f3_stress_abstention`), `eval_graph_1` (`28,13×`) y `ET-BLoM` (`--v15-expert-tied-loop`, también en `OMNI_5FAM`); `F4` `NamedMarketFeatureBundle` (`T05..T31`) y `LiquidNeuralODECore` Cox-Matthews ETD4RK (`use_f4_continuous_liquid_ode`); `F5` `_F5TabMMiniHead` (`use_f5_tabm_mini_head`, `< 8K` params con incertidumbre epistémica); y `P0-4` escalado único $\sqrt{h}$ (`legacy_double_sqrt_vol_env=False`). Ver trazas `nsys`/`ncu` y opciones completas en [`LEEME_ENTRENAMIENTO.md`](LEEME_ENTRENAMIENTO.md).

---

## 6. Memoria Hiperexhaustiva de Investigación: Todas las Investigaciones de los 15 Agentes, Innovaciones, Descartes y Lecciones Aprendidas

El relato íntegro en español llano —sin jergas oscuras, incluyendo todas las campañas en nuestra **DGX Spark (`GB10` Blackwell)**, las investigaciones bibliográficas de todos los agentes de esta sesión, cada innovación propia, cada adaptación SOTA y **todo lo probado y descartado**— vive en **[`docs/research/memoria_investigacion_unificada_mars_titan.md`](docs/research/memoria_investigacion_unificada_mars_titan.md)** y se renderiza interactivamente en la pestaña **`Memoria I+D`** del [Observatorio Web (`https://gonxkz.github.io/mars-titan/`)](https://gonxkz.github.io/mars-titan/).

### 6.1 Investigaciones profundas realizadas por los 15 agentes especializados de la sesión (`2024–2026` SOTA)
- **Competidores SOTA `2024–2026` y trampas de protocolo:** evaluación primaria de `FinMamba`, `FactorGCL`, `MC-JEPA`, `STOCK-JEPA`, `ACT`, `LambdaRankIC`, `STRATA`, `TabM`, `PRISM-VQ`, `R&D-Agent-Quant`, `DoubleAdapt`, `DUET`, `CrossLinear`, `Chronos-2`, `TimesFM-2.5`, `Moirai-2` y `Look-Ahead-Bench` → adoptamos hipergrafos dispersos `O(N·M·D)`, `MC-JEPA` con factor de mercado *leave-one-out*, `LambdaRankIC`, `TabM`, `DeepSeek-V3` MoE sin pérdida auxiliar y ensembles heterogéneos (`DL + GBDT + lineal`), mientras **descartamos modelos fundacionales congelados** (`Kronos` post-`2024-06`, `Chronos-2`, `TimesFM-2.5`) y protocolos no transversales (`SAMBA`, `MambaStock`).
- **Teoría `F1 / MCC` y desacoplamiento de ruido:** prueba por el Teorema de Sheppard de por qué centrar retornos a media cero diluye `MCC` (`CN 0,024`, `US 0,012` exactos a 3 decimales); separación de deriva causal $\hat{\mu}_{m,t}$ + alfa ortogonal $\hat{\alpha}_{i,t}$ (`Δ = 0` en `RankIC`/`Sharpe`) + `Soft-MCC`/`Macro-Soft-F1`/`Student-t β-NLL`/`FinanceFAMO`.
- **Post-entrenamiento (`SFT/DFL` vs. `RL`) y calibración multi-métrica:** `Venn-Abers` (`-73,5 %..-94,3 %` ECE) + `Split-CQR` asimétrico + `Online ACI / Conformal PID` + reordenación de Chernozhukov + `DR-SCRC / CA-OCRC` (`heapq O(log N)`). Respaldado en `Catch Alpha (ICAIF 2026)`, `MACE` y `Trade-R1`, **`Etapa 4 RL` (`F5` en exclusiva) congela el tronco predictivo** y entrena el `100 %` de la política residual de ejecución + críticos (`CVaR-Dr.GRPO`, `IQL/Cal-QL`, `CI-KNE-League`) sobre C++20 `WorldStepperV3SoA` (`106,48×`, **`16/16` mundos idénticos bit a bit**).
- **Deep Research 3 pistas (`2025–2026` SOTA + Auditoría forense + 2 innovaciones propias `CQ-TWC` y `GP-STF`):** síntesis primaria de `AdamC` (`arXiv:2506.02285`), `Muon-SW` (`arXiv:2607.23777`), `STRATA` (`arXiv:2608.28060`), `LambdaRankIC` (`arXiv:2605.00501`) y `CLUE` (`arXiv:2505.22803`); eliminación de `5` cuellos de botella de aprendizaje en vivo (`crps_deep`, `FinanceFAMO` `75:1`, `SN-TeleLoss` `4!=10`, trampa `AGC` Paso 1 y `readout_wd=0`) y creación de **`CQ-TWC`** (inversión probit exacta en `z=0` + barrera primal-dual causal de Winkler + guarda unilateral de curtosis) y **`GP-STF`** (objetivo infinito de Riccati de Gârleanu–Pedersen proyectado en el símplex unitario `L1` + deriva ortogonal `FM-8` de invarianza `0-ULP` en `RankIC`).
- **Primeros principios, 5 inversiones de paradigma, 5 teoremas `FP64` y doctrina *Zero-Dependency*:** demostración en `FP64` del techo de Bayes Gaussiano (`95 %` incondicional exige `IC = 0,9877`), trampa homogénea, prohibición de barreras asimétricas ($R \ge 1,0$ obligatorio), horizonte óptimo $H^\star = 1,25643\,\tau_d$ y suelo binomial finito; auditoría de `9` repositorios cuantitativos abiertos descartando dependencias frágiles en favor de implementación 100 % *clean-room* nativa.

### 6.2 Todo lo probado, quitado, reemplazado o descartado (y qué aprendimos)

| Elemento probado y quitado / sustituido | Por qué falló o se descartó (causa raíz verificada) | Solución definitiva en MARS-TITAN V15 |
|---|---|---|
| **`4.767` archivos heredados (Ola 1) + `59` módulos V10 (Ola 4)** | Código muerto, `30/30` duplicados `SHA-256` y rutas obsoletas | Base limpia (`-85,0 %` archivos), `5` familias cerradas y `65` suites V15 |
| **Baja precisión (`BF16/FP16/FP8/TF32`) y truncado `.ftz` / `sqrt.approx`** | `7` bits de mantisa y `.ftz` aplastan valores singulares y normas `1e-40` | `IEEE FP32/FP64` puro (`9/9` `'ieee'`, `tl.sqrt_rn`/`div_rn`, `.ftz.f32=0`) |
| **Mezcla de mercados US/CN/Crypto, `-alpha_t`, liquidez `$10M` y ceros `1926–1999`** | Fuga entre regímenes, `SR +20+` falso, `corr 0,989` sintético y ceros irreales | Muro `FM-8` (`0.000e+00`), SEC/CNINFO PIT (`corr 0,039`), `EraTag {-1,0,+1}` y `NIPE-Era` (`0,415→0,991`) |
| **`F2_apex_synthesis` (`SSPG-RS`) y `JEPA` lineal al `30 %`** | Disrupción de fase compleja (`-8,5` SR) y ganancia neutra/negativa (`-0,0004` IC) | `F2_holonic_apex` en `SO(2)` real (`+9,41` SR) y transferencia sensible por familia |
| **RL libre en pesos predictivos, barreras asimétricas y suelo rotación `< 0,15`** | Destruye `CRPS`, dispara rotación `6–12×` y fabrica aciertos falsos con `EV < 0` | `F5` RL con tronco congelado + política residual + $R \ge 1,0$ + tope unilateral de rotación |
| **Bucle Python `12`-bandas `frexp` en `ssa_temporal.py`** | `1.526` lanzamientos/llamada (`271×`) y `58,7 %` del tiempo en `D=2048` | Núcleo Triton `FP64` 3-extremidades (`35,9–42,1×` `D=64`, `18,1–19,6×` `D=2048`, `-94,4 %` lanz.) |
| **`_foreach_*` sin trocear, copia `bema_live_y` y `offload` en DGX** | Explosión `79,9 B/p`, OOM en `1B_F5` (`60,9 GiB`) y colisión en memoria unificada | `step_chunk=4M`, `+0 B` `opt.eval()`, bloqueo *fail-closed* de `offload` en `GB10` (`-64,6 %` VRAM) |
| **Reinicio ingenuo `Schedule-Free` al enfriar (choque época 29)** | Salto `10×` de paso y picos de pérdida `1,74×–4,21×` al enfriar | Techo algebraico cerrado $c_{k+1} \le 1 - \beta_1$ (`0,93×–1,14×` en `F1..F5`) |
| **`torch.equal` en `FM-8`, `nn.Dropout`-only en checkpointing y `SDPA` no determinista** | Sincronizaciones GPU→CPU, `13` fallos `BPTT-2`, desvío en `F.dropout` funcional y avisos SDPA | Seguimiento `_version` + sonda RNG paso 1 (`0.000e+00`) + `math_sdp` + `fill_uninit=False` (`5/5` `0-ULP`) |
| **Tamaños fijos manuales (`500M`/`1B`/`4B`) o `7,27B` en `96 GiB`** | `7,27B` excede `96 GiB FP32` y fijar parámetros ignora `DS1`/`DS2` reales | `500M`/`1B`/`4B` solo como estrés; en producción manda el **autosizer dinámico `DS1`/`DS2`** |
| **Universo estático *ex-post* `Wave 3A` (`P0-SURV-1`) y `13` archivos muertos (`2.942` LOC)** | Filtrar activos por cobertura completa de ventana inyectaba sesgo de supervivencia; `13` archivos legados duplicaban rutas en `#1A` | Universo causal *point-in-time* + poda `13` archivos en `#1A` (`9cddf0e6`) y carga diferida PEP 562 (`0` `torch` ansioso) |
| **Modas `2025–2026` con fuga o sobrecoste (`Nash-MTL`, `PCGrad` simétrico, `SO(3)`/volteo de signo, `Engram` con IDs de emisor, `9B` en `192 GiB`) y contaminación `PYARROW_IGNORE_TIMEZONE` de `pandera`** | `FAMO` 1-paso en retornos colapsaba `ON1 R²`; `SO(3)` destruye apalancamiento; `9B` desborda `90 GiB/GPU`; `pandera` borraba el huso horario al escribir parquet | `Wave 3N` (`FAMO` auxiliar EMA + `SharedExpertCAGrad` + `OPLoRA` + `CWD` `FP32` `12,06 B/p`), `Wave 3M` sin IDs de emisor, techo `7B` `FSDP2` y restauración `try/finally` del entorno en `v15_external_math_oracles_and_z3.py` |

### 6.3 Lanzador de Producción Blackwell y Documentación Completa
1. **[`docs/research/memoria_investigacion_unificada_mars_titan.md`](docs/research/memoria_investigacion_unificada_mars_titan.md)** — **Memoria Unificada e Hiperexhaustiva de Investigación (Capítulos 1–15)** con glosario, Olas 1–5 en DGX Spark, investigaciones de los `15` agentes, hipótesis `H1–H5`, descartes honestos, **Capítulos 9–11 (Fases 0–2A y cierre Triton)**, **Capítulo 12 (`bf59da91`: consolidación `#1A–#2`, `8` campañas `5/5`, `Wave 4C` `0`-femto y hallazgos forenses)** y **Capítulo 13 (Commit `#5` `23443003`: `Olas 3J–3N`, `360°-JEPA`, RL `4D–4F R3`, purificador `DS1+DS2` `.v15b` `Wave 5E`, escalado `7B <= 91 EUR`, cosecha `20/20` `Wave 3J` + `L//2 = 2/3` y cierre `6.506` pruebas `0` fallos)**.
2. **[Observatorio Interactivo en GitHub Pages (`https://gonxkz.github.io/mars-titan/`)](https://gonxkz.github.io/mars-titan/)** — Pestaña **`Memoria I+D`** unificada (`14` hitos en `Capítulos 1–13`), pestaña de evidencia **`Olas 3B–5E · 23443003`** (`95+` pruebas `make docs`) + Atlas interactivo, telemetría y explorador Blackwell servidos estáticamente desde [`site/`](site/README.md).
3. **Lanzadores de Producción Blackwell (`DS1` / `DS2` / `dual` — `RTX 5050` ↔ Google Cloud G4 `1×/2× RTX PRO 6000` / `A4 B200`):**
   - [`scripts/launch_v15_blackwell_gcp_dgx_autosize.sh`](scripts/launch_v15_blackwell_gcp_dgx_autosize.sh) y lanzadores promovidos de campaña ([`scripts/run_wave3c_5family_mastery_campaign.py`](scripts/run_wave3c_5family_mastery_campaign.py), [`scripts/run_wave3d_5family_mastery_campaign.py`](scripts/run_wave3d_5family_mastery_campaign.py), [`scripts/run_wave3e_wave4_wave4b_real_oos_eval.py`](scripts/run_wave3e_wave4_wave4b_real_oos_eval.py), [`scripts/run_wave3f_5family_predictive_breakthrough_campaign.py`](scripts/run_wave3f_5family_predictive_breakthrough_campaign.py)) — Ejecución 100 % Blackwell (`rtx5050_8g`, `g4_pro6000_96g`, `g4_2x_pro6000_192g`, `a4-highgpu`), compuerta pre-paso-0 cero-FTZ PTX, `shard_workers` y `DDP/ZeRO-2` real, reanudación atómica `resume_manifest.json` + `_SYNC_OK.json` y respaldo `rclone --ignore-case` / `GCS` excluyendo `Mode B` y secretos.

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
  - [`data_pipeline/`](src/mars_titan/v15/data_pipeline/__init__.py): Pipeline causal de `6` etapas ([`causal_denoising_innovations_v2.py`](src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py)), purificador no destructivo `DS1+DS2` y constructor `.v15b` Active-CSR ([`wave5e_ds1_ds2_purifier_and_v15b_builder.py`](src/mars_titan/v15/data_pipeline/wave5e_ds1_ds2_purifier_and_v15b_builder.py)), rescate intradía `1m` y cosechadores blindados contra SSRF RFC 3490.
  - [`families/`](src/mars_titan/v15/families/__init__.py): Registro cerrado `F1..F5` ([`adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py)), [`dataset_era_adapter.py`](src/mars_titan/v15/families/dataset_era_adapter.py), [`dual_ssa_bridge.py`](src/mars_titan/v15/families/dual_ssa_bridge.py), [`unified_horizon_head.py`](src/mars_titan/v15/families/unified_horizon_head.py) y los motores frontera promovidos **`Olas 3J–3N`** (`wave3j_pretrain_jepa_v2_5families.py`, `wave3k_zero_gap_frontier_5families.py`, `wave3l_cross_chart_dual_proto_jepa_5families.py`, `wave3m_logsig_engram_prior_jepa_5families.py`, `wave3n_frontier_calibration_cautious_oplora_5families.py`).
  - [`kernels/`](src/mars_titan/v15/kernels/__init__.py): Aritmética exacta `EFDD` de `106` bits ([`exact_numerics.py`](src/mars_titan/v15/kernels/exact_numerics.py)), [`ssa_temporal.py`](src/mars_titan/v15/kernels/ssa_temporal.py) y `18/18` módulos Triton Blackwell IEEE `FP32` (incl. [`wave3k_blackwell_fused_triton_kernels.py`](src/mars_titan/v15/kernels/wave3k_blackwell_fused_triton_kernels.py) con `0 B` derrames en `sm_120`).
  - [`rl_worlds/`](src/mars_titan/v15/rl_worlds/__init__.py) y [`stats/`](src/mars_titan/v15/stats/__init__.py): Leyes de mercado `i128` femto-NAV, puente C++20 `SoA` (`wave4c_native_cpp20_bridge.py`), pila RL institucional **`Olas 4D–4F R3`** (`wave4d_adaptive_deadzone_and_5family_rl_tuning.py`, `wave4e_neural_cvar_calql_5family_rl.py`, `wave4f_multiagent_institutional_rl_arena_5families.py`), control conformal selectivo (`selective_conformal.py`, `wave3e_vol_std_conformal_upgrade.py`) y carga diferida PEP 562 (`0` `torch` ansioso).
  - [`campaigns/`](src/mars_titan/v15/campaigns/__init__.py): Registro canónico de campañas (`registry.py`) y motor de ejecución `Mode A` (`mode_a_campaign_runtime.py`) con descubrimiento real multi-mercado **`US + CN + CRYPTO`** y paridad `.v15b`.
  - [`tier_b/`](src/mars_titan/v15/tier_b/__init__.py): Geometría, pérdidas y trazas Wave-4 (`wave4_geometry_loss_and_traces.py`), verificador HPO/anchura (`v15_hpo_and_scaling_verifier.py`), auditoría `45`-métricas/autosize (`metrics_45_autosize_audit.py`), acoplamiento `F1..F5` (`intra_family_deep_coupling.py`), currículo `SSL`, motor `SFT/RL`, liga multi-agente y los motores promovidos `Wave 3H`.
  - [`canonical_horizons_and_first_passage.py`](src/mars_titan/v15/canonical_horizons_and_first_passage.py) y [`per_stock_instant_forecast.py`](src/mars_titan/v15/per_stock_instant_forecast.py): Registro canónico de `18` horizontes (`O20 != O2O`), distribución de primer paso ($u_j + d_j + s_j = 1$) y adaptador unificado por acción e instante (`F1..F5`, `§16`).
- **[`src/mars_titan/profiling/extreme_function_profiler.py`](src/mars_titan/profiling/extreme_function_profiler.py)** y **[`src/mars_titan/ops/`](src/mars_titan/ops/__init__.py)** — Perfilador extremo de `3` modos (`off/lightweight/extreme`, `HiddenSyncGuard` + AST), arnés Blackwell `Proton`/`Memray`, monitor TUI en vivo (`v15_live_tui_monitor.py`), telemetría GPU, verificador Z3 + referencias matemáticas externas y los orquestadores promovidos **`Olas 5A–5D`** (`wave5a_autonomous_scale_trainer_and_monitor.py`, `wave5b_unified_4phase_5family_production_trainer.py`, motor `Wave 5C` de física `FSDP2` y guarda `<= 91 EUR`, y `wave5d_blackwell_baremetal_zerocopy_and_profiler.py`, con carga diferida PEP 562).
- **[`src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py`](src/mars_titan/models/mmarrs/fused_opt_triton_fp32.py)** y **[`src/mars_titan/ops/blackwell_async_concurrency.py`](src/mars_titan/ops/blackwell_async_concurrency.py)** — Optimizador fusionado Triton pure-IEEE (`18/18` módulos cero-`.ftz`, `+0 B/p` `opt.eval()`) y contratos de memoria unificada vs. discreta (`500M / 1B / 4B / 7B`).
- **[`native/`](native/README.md)** — Motores C++20/C17 bare-metal (`6/6` CTest: `v15_world_sim_core` con `ow_impact_mode=1` Gatheral 2010, `v15_multiagent_sim`, `v15_rollout_soa`, `v15_baremetal_w3b`, `wave4_v15_sim_upgrade`, `wave4c_native_cpp20_accel` `OW3+Bucci`) con paridad `0-ULP` entre `AMD EPYC` y `ARM64 Grace`.
- **[`scripts/`](scripts/README.md)** — Orquestador completo Wave 5/6 (`5` familias, `4` fases, `54` métricas: [`run_wave5_full_stack_5family_campaign.py`](scripts/run_wave5_full_stack_5family_campaign.py)), banco hiperexhaustivo de estrés y perfilado `9` ejes ([`run_live_gpu_hyperexhaustive_stress_profiler.py`](scripts/run_live_gpu_hyperexhaustive_stress_profiler.py)), entrenador canónico de `5` familias ([`train_and_certify_5families_fp32.py`](scripts/train_and_certify_5families_fp32.py)), `4` lanzadores promovidos de campaña ([`run_wave3c_5family_mastery_campaign.py`](scripts/run_wave3c_5family_mastery_campaign.py), [`run_wave3d_5family_mastery_campaign.py`](scripts/run_wave3d_5family_mastery_campaign.py), [`run_wave3e_wave4_wave4b_real_oos_eval.py`](scripts/run_wave3e_wave4_wave4b_real_oos_eval.py), [`run_wave3f_5family_predictive_breakthrough_campaign.py`](scripts/run_wave3f_5family_predictive_breakthrough_campaign.py)), monitor TUI ([`v15_live_tui_monitor.py`](scripts/v15_live_tui_monitor.py)), perfilador extremo ([`profile_extreme_blackwell.py`](scripts/profile_extreme_blackwell.py)), lanzador Blackwell ([`launch_v15_blackwell_gcp_dgx_autosize.sh`](scripts/launch_v15_blackwell_gcp_dgx_autosize.sh) + [`launch_v15_rank_worker.py`](scripts/launch_v15_rank_worker.py)), autosizer sin tope ([`full_dataset_autosize_hpo_fp32.py`](scripts/full_dataset_autosize_hpo_fp32.py)), constructores `DS1`/`DS2` y servidor local del observatorio.
- **[`site/`](site/README.md)**, **[`configs/`](configs/README.md)**, **[`data/`](data/README.md)** y **[`thesis/`](thesis/README.md)** — Observatorio web estático sin CDN externa (CSP `'self'`), perfiles de hardware `FP32` estricto ([`rtx_pro_6000_96gb_fp32_strict.json`](configs/hardware/rtx_pro_6000_96gb_fp32_strict.json), [`dgx_gb10_128gb_fp32_strict.json`](configs/hardware/dgx_gb10_128gb_fp32_strict.json)), catálogos y fuentes académicas.

---

## 8. Citación y Licencia

Distribuido bajo licencia **[MIT](LICENSE)** (avisos de terceros en [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); metadatos académicos en [`CITATION.cff`](CITATION.cff)).

# MARS-TITAN V15

**Arquitectura Causal Multimodal en `IEEE-754 FP32` Estricto (`#1934`) — `5` Familias Canónicas (`F1–F5`), `2` Datasets Bitemporales (`DS1` 1926–2026 y `DS2` 2000–2026), Kernels Triton Blackwell (`sm_120`/`sm_121`) y Motores Bare-Metal C++20/17 Multi-Arquitectura (`AMD EPYC G4` + `ARM64 Grace` `0-ULP`)**

Proyecto de investigación y desarrollo de **Gonzalo García Lama** sobre memoria neuronal adaptativa, eliminación causal de ruido financiero, calibración conformal selectiva y aprendizaje por refuerzo verificable bajo garantías matemáticas formales.

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)

[Observatorio y Atlas Arquitectónico Web (GitHub Pages)](https://gonxkz.github.io/mars-titan/) · [Dossier Wave-3 en Español (13 Diagramas Mermaid)](docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md) · [Dossier Wave-2 en Español](docs/research/v15_wave2_innovations_and_architecture_dossier_es.md) · [Libro Mayor de Defensa Científica V15 (§1–§10)](docs/research/v15_master_scientific_defense_and_audit_ledger.md) · [Contribuir](CONTRIBUTING.md)

---

> [!IMPORTANT]
> **Declaración de Honestidad Científica Brutal (Estado Actual V15):**
> 1. **`0` entrenamientos predictivos completos de la campaña MARS-TITAN V15 han sido ejecutados todavía.** El corte fuera de muestra **`Mode B` (`>= 2024-01-01T00:00:00Z`) permanece `100 %` sellado** mediante bloqueo criptográfico unidireccional (`_v15_mode_b_tainted`, invariante `INV-D01`).
> 2. **Física de la información financiera:** Los mercados poseen un suelo irreducible de entropía de Bayes–Shannon muy elevado ($R^2_{\text{1d}} \approx 0.1\%\text{–}0.5\%$). Afirmar mejoras de `400×–500×` en predicción cruda de retornos fuera de muestra violaría la teoría de la información.
> 3. **Qué sí está medido y demostrado hoy:** Todos los factores cuantitativos reportados en la documentación V15 (`1.64×` a `90,397×`) son **certificados internos verificados en vivo** de condicionamiento numérico `FP64`, contracción espectral de Jacobianos ($\rho(J) \le 1$), supresión causal de ruido de microestructura (`78.08×`), velocidad de kernels Triton IEEE `FP32` auditados con `cuobjdump` (`212` `cubins`, `71.5×–103.6×` CUDA Graphs) y simuladores C++20 `SoA` (`384×–2,551×`, `0-ULP` entre `x86-64` y `ARM64`).

---

## English Executive Summary

**MARS-TITAN V15** is a bitemporal, strict **`IEEE-754 FP32` (`#1934`)** multimodal quantitative research stack uniting **`5` canonical model families (`F1–F5`)** over **`2` point-in-time purified datasets (`DS1` Century `1926–2026` and `DS2` Modern Multimodal `2000–2026`)** across US equities, China A-shares, and crypto assets (`9` legal `FM-8` market-instrument cohorts with `0.000e+00` cross-cohort gradient bleed). Every subsystem is enforced via **9-knob PyTorch `fp32_precision='ieee'` runtime + autograd backward guards** (`0` `TF32`/`BF16`/`FP16`/`FP8`/`complex*`), **`212` `cuobjdump`-verified Blackwell Triton `cubins`** (`sm_120` RTX PRO 6000 & `sm_121` DGX Spark GB10), and **multi-architecture C++20/C17 bare-metal kernels** achieving literal **`0-ULP` cross-ISA IEEE parity** between `AMD EPYC Zen4/5 (G4)` and `ARM64 NVIDIA Grace`. **Scientific status:** **`0` predictive V15 campaign trainings have been executed yet** and `Mode B` (`2024+`) remains `100%` sealed; all `35` Wave-3 mathematical upgrades, `22` proven invariants (`INV-D/S/P`), `7/10` cross-seam counterexamples closed in code in Wave-3 (`CX-02, CX-03a/b, CX-05, CX-07, CX-08a/c/d, CX-09, CX-10a/b` + `DR-SCRC`, with `3` legacy seam items `CX-01`, `CX-03c/CX-04`, `CX-06` + `CX-08b` default flag explicitly tracked for the next hardening cycle), and `48` V15 property-test suites (`2,467` tests, `753` Hypothesis `@given` properties) are pre-registered and verified prior to campaign launch.

---

## Arquitectura Global Canónica de MARS-TITAN V15

```mermaid
flowchart TD
    subgraph Datasets["2 Datasets Bitemporales Sellados (Mode A < 2024-01-01Z | Mode B Sellado)"]
        DS1["DS1: Century Continuous (1926-2026, 2,163 ficheros, 10.54 GiB, EraTag tri-estado {-1, 0, +1})"]
        DS2["DS2: Modern Multimodal (2000-2026, 446 ficheros, 8.24 GiB, intradía 1m + SEC/CNINFO + macro PIT)"]
        W2O["Enciclopedia Wave-2 + Dual-TRIE Wave-3 (43,892 reparaciones binary64, 1,257 features FP64, Woodbury 433.5x)"]
    end

    subgraph Ingress["Purificación Causal y Aislamiento Transversal FM-8 (128 Cubetas, 0.000e+00 Fuga)"]
        CD6["V15CausalDenoisingPipeline (6 etapas: Tukey 50%-breakdown -> Obs-MODWT -> Joseph Kalman -> MA-RMT-SURE -> JS -> KKT)"]
        ERA["DatasetEraAdapter + NIPE-Era (Proyección nula + ganancia Fisher: coseno 1930 vs 2023 de 0.415 -> 0.991)"]
        FM8["V15FamilyAdapterWrapper (9 particiones legales FM-8, Single-Zero W_out=0, Guardia IEEE FP32 #1934)"]
    end

    subgraph Families["5 Familias Canónicas de Modelos ( Registro Inmutable MappingProxyType F1..F5 )"]
        F1["F1: Titans MAC y Memoria 3-Niveles (PHDM-TTT, SD-Huber-MAC, PS-DiffMAC, FM8-Lyap3Mem)"]
        F2["F2: Holonic SSM e Hipergrafo FHRR en SO2 Real (CH-Holonic Hermítico, Kuramoto R=1.0, PS-FHRR-HG)"]
        F3["F3: Looped Transformer, DCA y MoE (KM-FPR, CSC-Loop, CKS-MoE, SAC-DCA 56,725x, Eq-Verifier-SGNA)"]
        F4["F4: Liquid Neural ODE y Arsenal 32 Herramientas (ISO-mHC Cayley, OPTI-LOTO + NATC 5.10x)"]
        F5["F5: Tabular y Agentic Apex (CAT-TabM atan-asinh, Trust-TTC Coupled-Schulz 162.1x, Único en RL Etapa 4)"]
    end

    subgraph SharedOut["Puente Espectral, Cabezal Multi-Horizonte y Currículo de 5 Etapas"]
        SSA["DualSSABridge (HW-tSSA Student-t 50%-breakdown, BM-DC-RoPE bitemporal, TP-eRank, HSR-Norm, ConicGLU)"]
        UHH["UnifiedHorizonHead (12 Horizontes H_1MIN..H_1Y x 19 Cuantiles > 8 ULP32 + Ruina, SN-TeleLoss, CB-EAG)"]
        STG["Etapas 1-5: LS-SSL -> SFT NS-SPCR -> DFL KKT -> RL F5 (TC-LOO-GRPO + CI-KNE-League + MC-ReSTEM) -> DR-SCRC"]
    end

    DS1 --> W2O
    DS2 --> W2O
    W2O --> CD6
    CD6 --> ERA
    ERA --> FM8
    FM8 --> F1
    FM8 --> F2
    FM8 --> F3
    FM8 --> F4
    FM8 --> F5
    F1 --> SSA
    F2 --> SSA
    F3 --> SSA
    F4 --> SSA
    F5 --> SSA
    SSA --> UHH
    UHH --> STG
```

---

## Las `5` Familias Canónicas de Modelos (`F1–F5`)

El registro [`src/mars_titan/v15/families/adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py) expone un conjunto cerrado e inmutable de exactamente **`5` familias** (`"F6"` o alias externos son rechazados en tiempo de construcción bajo `INV-P05`). Todas comparten aislamiento duro `FM-8 = 0.000e+00`, geometría `Single-Zero` (`W_out = 0` en `step 0`), puente espectral [`dual_ssa_bridge.py`](src/mars_titan/v15/families/dual_ssa_bridge.py) y cabezal distributivo [`unified_horizon_head.py`](src/mars_titan/v15/families/unified_horizon_head.py):

| Familia | Paradigma Matemático Central | Innovaciones Clave Wave-2 & Wave-3 | Garantía Numérica / Recibo en Vivo (`FP64` / IEEE `FP32`) |
|---|---|---|---|
| **`F1`** | **Titans MAC & Memoria Asociativa Neuromodulada de 3 Niveles** | `PHDM-TTT` (transporte Householder en Stiefel), `SD-Huber-MAC` (escala causal `< t` + puerta impar), `PS-DiffMAC` (resta previa + `GroupRMSNorm`), `FM8-Lyap3Mem` | Contención **`1,000,000×`** ante choque $10^6\sigma$; residuo modo común **`0.000e+00`** (curando `487.2×` ruido en calma); contracción exacta de Lyapunov **`0.950000`** |
| **`F2`** | **Holonic Behavioral SSM & Memoria Hipergráfica FHRR en `SO(2)` Real** | `CH-Holonic` (`[Novedad propia]`, Gram–Schmidt Hermítico $\mathbb{C}^P \cong \mathbb{R}^{2P}$ sin `complex*` + Kuramoto rotante), `PS-FHRR-HG` (Laplaciano dual pasa-baja/alta) | Conservación de Parseval **`1.96e-11`**; coherencia de onda rotante **`R: 0.1057 → 1.0000`** (`0.00°` desfase); **`27.5×`** acierto Hopfield (`75.54 %`) |
| **`F3`** | **Looped Transformer, Deep Cross-Attention (`DCA`), `MoR` & `MoE`** | `KM-FPR` + `CSC-Loop` ($\rho(J) \le 1$), `CKS-MoE` (enrutador continuo exacto-$K$), `SAC-DCA` (`[Novedad propia]`), `Eq-Verifier-SGNA` (disperso $O(N K_e)$ cero-sync) | Estabilización Jacobiana `SAC-DCA` **`56,725×`** (`7.89e4 → 1.39`); `0.00 %` salto `train/eval`; **`7.4×`** speedup CPU y **`20.3×`** menos RAM (`6.97 GB → 343.7 MB`) |
| **`F4`** | **Liquid Neural ODE & Arsenal Cognitivo de `32` Herramientas** | `ISO-mHC` (flujo residual isométrico de Cayley $\|Q\|_2 = 1$), `OPTI-LOTO + NATC` (`[Novedad propia]`, crédito marginal ortogonalizado por `FM-8`) | Esperanza nula exacta $\mathbb{E}[\Delta q] = 0$ sobre ruido blanco (curando inversión `15.6×` cuando $\text{IC}_{\text{full}} < 0$); **`5.10×`** mayor brecha alfa-vs-ruido |
| **`F5`** | **Tabular & Agentic Apex (Única Familia Habilitada en RL Etapa 4)** | `CAT-TabM` (compactificación biyectiva $\frac{2}{\pi}\arctan(\operatorname{asinh}(\cdot))$ con máscara `EraTag`), `Trust-TTC` (*Coupled-Schulz* sin `cuSOLVER`), `TC-LOO-GRPO`, `CI-KNE-League` | $R^2$ fuera de muestra bajo ruido Student-$t_3$ **`0.4947 → 0.6555`**; Jacobiano `TTC` **`162.1×`** más suave; **`5.21e-13`** invarianza a `10×` clones en liga de Nash |

---

## Los `2` Datasets Bitemporales Autónomos (`DS1` y `DS2`)

Construidos y auditados con trazabilidad SHA-256 mediante [`scripts/v15_complete_2datasets_encyclopedia.py`](scripts/v15_complete_2datasets_encyclopedia.py), [`scripts/v15_materialize_purified_dataset.py`](scripts/v15_materialize_purified_dataset.py) y [`scripts/v15_wave2_encyclopedia_builder.py`](scripts/v15_wave2_encyclopedia_builder.py) (documentados en [`reports/v15_2datasets_encyclopedic_bible.md`](reports/v15_2datasets_encyclopedic_bible.md) y [`reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md`](reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md)):

| Propiedad | `DS1` — *Century Continuous Edition* (`1926 → HOY`) | `DS2` — *Modern Multimodal Edition* (`2000 → HOY`) |
|---|---|---|
| **Rango temporal y corte causal** | `1926-01-02` a `2026`; **`Mode A` `< 2024-01-01T00:00:00Z`**; **`Mode B` `2024+` sellado** | `2000-01-03` a `2026`; **`Mode A` `< 2024-01-01T00:00:00Z`**; **`Mode B` `2024+` sellado** |
| **Volumen materializado base** | `2,163` ficheros autónomos (`10.5435 GiB`, `0` symlinks, `54105045…`) | `446` ficheros autónomos (`8.2351 GiB`, `0` symlinks, `1e3b42cc…`) |
| **Semántica de disponibilidad (`EraTag`)** | Tri-estado exacto `int8`: `-1 (ERA_ABSENT)`, `0 (STALE_PIT)`, `+1 (FRESH)` (`0` celdas `NaN` activas) | Tri-estado exacto `int8`: `-1 (ERA_ABSENT)`, `0 (STALE_PIT)`, `+1 (FRESH)` (`0` celdas `NaN` activas) |
| **Cohortes legales `FM-8` (`128` cubetas)** | `9` particiones aisladas (`US_EQ 17`, `US_ETF 18`, `US_FUT 22`, `US_OPT 23`, `CN_EQ 35`, `CN_FUT 38`, `CN_OPT 39`, `CRYPTO_SPOT 52`, `CRYPTO_PERP 53`) | Las mismas `9` particiones legales `FM-8` con alta densidad intradía `1m`, fundamentales `SEC XBRL` / `CNINFO` y macro `PIT` |
| **Enriquecimiento Wave-2 & Wave-3** | `43,892` reparaciones reversibles `binary64`, `1,257` features ortogonales `FP64` (`|r| <= 0.9988`), `NIPE-Era` (`cos 0.991`), `NDS-Hurst` (`18.5×` menos sesgo proxy 1926) | `Dual-TRIE` Woodbury $60 \times 60$ (**`433.5×` más rápido** en $N=1200$), `Obs-Wavelet` post-halt y `V15CausalDenoisingPipeline` (**`78.08×`** supresión de varianza) |

---

## Matriz de Hardware Bare-Metal, Kernels Blackwell y Paridad `0-ULP`

Todo el stack V15 obedece la política estricta **`#1934` (`fp32_precision='ieee'`)**: cero `TF32`, cero `BF16`/`FP16`/`FP8` y cero tipos `complex*`, verificada en `forward` y en `autograd` C++ `backward` (`INV-P01`, `INV-P02`, `INV-P09`):

| Plataforma Objetivo | CPU / Host & Compilación Nativa C++20/17 | Acelerador GPU & Kernels Triton IEEE `FP32` | Recibos de Rendimiento y Exactitud Verificados |
|---|---|---|---|
| **Nodos Cloud `G4` (Producción Escala)** | **`AMD EPYC Zen4/Zen5` (`x86-64`, `AVX-512 zmm` 512-bit)** · `-fno-fast-math -ffp-contract=off` + `MARS_TITAN_NATIVE_ARCH=ON` ([`configs/hardware/rtx_pro_6000_96gb_fp32_strict.json`](configs/hardware/rtx_pro_6000_96gb_fp32_strict.json)) | **NVIDIA RTX PRO 6000 Blackwell (`96 GB` ECC, `sm_120`)** · `cubins` IEEE `FP32` puros sin instrucciones `hmma`/`qmma`/`tf32` | Rollout C++20 `SIMD8-EFT` **`6.21×–7.83×`** (20 hilos); `K-REPRO-EFT` **`55.6×`** vs `AccurateSum` con **`0-ULP`** respecto a `ARM64` |
| **Estación Local `DGX Spark`** | **`ARM64 NVIDIA Grace` (`NEON` 128-bit $\times 4$, 20 núcleos)** · OpenMP dinámico sin bloqueo Big.LITTLE ([`configs/hardware/dgx_gb10_128gb_fp32_strict.json`](configs/hardware/dgx_gb10_128gb_fp32_strict.json)) | **NVIDIA GB10 Grace-Blackwell (`128 GB` UMA, `sm_121`)** · **`212` `cubins`** auditados con `cuobjdump` (`44/44` `tl.dot(..., input_precision="ieee")`) | `PretrainCUDAGraphRunner` **`71.50×–103.63×`** (`0` syncs); `FE-2` RevIN **`62.93×–66.40×`** (`9.96×` menos VRAM); `WorldStepperV3SoA` **`994×–2,551×`** |
| **Respaldo Data-Center `Hopper`** | Host `x86-64` / `ARM64` bajo guardia IEEE-754 idéntica | **NVIDIA H100 (`80 GB` HBM3, `sm_90`)** · Misma guardia `#1934` `allow_tf32=False` | Compatibilidad funcional estricta `FP32` para validación cruzada y rivales |

---

## Inicio Rápido y Puertas de Verificación (`Makefile`)

Requisitos: **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), **CMake 3.25+** con compilador C++20 (`g++` o `clang++` con OpenMP) y **Node.js 20+** para la suite de pruebas del observatorio web estático.

```bash
# 1. Sincronizar entorno bloqueado (Python + dependencias exactas uv.lock)
make setup

# 2. Linter rápido, formato y auditoría estructural del repositorio
make lint
uv run python scripts/check_repository.py

# 3. Suite canónica V15 en CPU (invariantes, propiedades Hypothesis, familias F1..F5 y datos)
CUDA_VISIBLE_DEVICES="" make test-v15

# 4. Compilar motores nativos C++20/17 (-fno-fast-math -ffp-contract=off) y pasar CTest (3/3)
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

## Mapa Verificado del Repositorio

- **[`src/mars_titan/v15/`](src/mars_titan/v15/__init__.py)** — Núcleo canónico V15:
  - [`contracts/`](src/mars_titan/v15/contracts/__init__.py): Leyes temporales `PIT`, UIDs de 62 bits ([`asset_uid.py`](src/mars_titan/v15/contracts/asset_uid.py)), etiquetas multi-horizonte ([`horizon_labels.py`](src/mars_titan/v15/contracts/horizon_labels.py)), KKT de Fredholm y formato binario `MT15`.
  - [`data_pipeline/`](src/mars_titan/v15/data_pipeline/__init__.py): Pipeline causal de `6` etapas ([`causal_denoising_innovations_v2.py`](src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py)), purificador cero-ruido, rescate intradía `1m` y cosechadores públicos blindados contra SSRF RFC 3490.
  - [`families/`](src/mars_titan/v15/families/__init__.py): Registro cerrado `F1..F5` ([`adapter_registry.py`](src/mars_titan/v15/families/adapter_registry.py)), [`dataset_era_adapter.py`](src/mars_titan/v15/families/dataset_era_adapter.py), [`dual_ssa_bridge.py`](src/mars_titan/v15/families/dual_ssa_bridge.py) y [`unified_horizon_head.py`](src/mars_titan/v15/families/unified_horizon_head.py).
  - [`kernels/`](src/mars_titan/v15/kernels/__init__.py): Aritmética exacta `EFDD` de `106` bits ([`exact_numerics.py`](src/mars_titan/v15/kernels/exact_numerics.py)) y los `4` módulos Triton Blackwell IEEE `FP32` (`fe_and_targets`, `ssa`, `geometry`, `decision`).
  - [`rl_worlds/`](src/mars_titan/v15/rl_worlds/__init__.py) y [`stats/`](src/mars_titan/v15/stats/__init__.py): Leyes de mercado `i128` femto-NAV, puente C++20 `SoA`, control conformal selectivo ([`selective_conformal.py`](src/mars_titan/v15/stats/selective_conformal.py)) y certificación estadística.
  - [`tier_b/`](src/mars_titan/v15/tier_b/__init__.py): Acoplamiento intra-familia `F1..F5` ([`intra_family_deep_coupling.py`](src/mars_titan/v15/tier_b/intra_family_deep_coupling.py)), currículo `SSL` con CUDA Graphs ([`pretrain_world_model_curriculum.py`](src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py)), motor `SFT/RL` ([`posttrain_sft_rl_engine.py`](src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py)), liga multi-agente ([`multiagent_selfplay_env.py`](src/mars_titan/v15/tier_b/multiagent_selfplay_env.py)) y `PRM` financiero verificable ([`frontier_rl_selfplay_prm.py`](src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py)).
- **[`native/`](native/README.md)** — Motores C++20/C17 bare-metal (`v15_world_sim_core`, `v15_multiagent_sim`, `v15_rollout_soa`, `v15_exact_math.hpp`, `accurate_sum.hpp`) con paridad exacta `0-ULP` entre `AMD EPYC` y `ARM64 Grace`.
- **[`scripts/`](scripts/README.md)** — Entrenador canónico de `5` familias ([`train_and_certify_5families_fp32.py`](scripts/train_and_certify_5families_fp32.py)), constructores enciclopédicos de `DS1`/`DS2`, orquestadores de flota y servidor local del observatorio.
- **[`site/`](site/README.md)** — Aplicación web estática (GitHub Pages) sin dependencias de CDN externas, con estricta política CSP `'self'`, visor de telemetría `uPlot` y **Atlas Interactivo de Arquitectura V15**.
- **[`configs/`](configs/README.md)**, **[`data/`](data/README.md)** y **[`thesis/`](thesis/README.md)** — Perfiles de hardware `FP32` estricto, catálogos macroeconómicos/manifiestos y fuentes académicas del proyecto.

---

## Dossiers de Investigación e Informes de Auditoría V15

1. **[`docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md)** — Dossier maestro de Wave-3 en español claro y riguroso (`17` innovaciones fundacionales, `18` mejoras `1:1` por familia/RL/C++20, `22` invariantes `[PROVEN]`, `7/10` contraejemplos cerrados en código + `DR-SCRC`, `3` costuras heredadas en seguimiento y `13` diagramas Mermaid).
2. **[`docs/research/v15_wave2_innovations_and_architecture_dossier_es.md`](docs/research/v15_wave2_innovations_and_architecture_dossier_es.md)** — Dossier de Wave-2 en español (`6` pilares: enciclopedia bitemporal, aislamiento cero-sync `FM-8`, C++20/SSRF RFC 3490, `212` cubins Blackwell, CUDA Graphs `SSL` y denoising causal v2).
3. **[`docs/research/v15_master_scientific_defense_and_audit_ledger.md`](docs/research/v15_master_scientific_defense_and_audit_ledger.md)** — Libro mayor acumulativo de defensa científica, trazabilidad SHA-256 y trampas permanentes de plataforma (§1–§10).
4. **[`docs/research/v15_formal_invariants_and_property_proofs.md`](docs/research/v15_formal_invariants_and_property_proofs.md)** y **[`reports/v15_commit3_formal_invariants_and_counterexamples.md`](reports/v15_commit3_formal_invariants_and_counterexamples.md)** — Especificación formal de invariantes y pruebas basadas en propiedades.
5. **[`reports/v15_2datasets_encyclopedic_bible.md`](reports/v15_2datasets_encyclopedic_bible.md)**, **[`reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md`](reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md)** y **[`reports/v15_purified_dataset_repair_ledger.md`](reports/v15_purified_dataset_repair_ledger.md)** — Biblia enciclopédica y libro contable reversible `binary64` de `DS1` y `DS2`.
6. **[`reports/v15_blackwell_fp32_kernels_report.md`](reports/v15_blackwell_fp32_kernels_report.md)** y **[`reports/v15_wave2_causal_denoising_innovations_v2.md`](reports/v15_wave2_causal_denoising_innovations_v2.md)** — Auditoría PTX/SASS en `sm_120`/`sm_121` y pruebas del pipeline causal de `6` etapas.

---

## Citación y Licencia

Distribuido bajo licencia **[MIT](LICENSE)** (avisos de terceros en [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); metadatos académicos en [`CITATION.cff`](CITATION.cff)).

# 02. Arquitecturas Detalladas de Familias MARS-TITAN: Base Titans-MAC, `F1..F5`, `OMNI_5FAM_APEX` y `3MEM_M8`

> **Identidad de repositorio (`archify` — evidencia primaria fijada):**
> - **Rama y commit fijado (`HEAD`):** `mmarrs-titan` @ `aba58f7b88879f18e7ffb14fb738a5639c453a19`.
> - **Alcance:** Desglose arquitectónico respaldado en código fuente, formas de tensor, flujos causales de memoria, razones empíricas de rendimiento (archivo verificado de 30 modelos en `/home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md`) e impacto por subsistema para las ocho arquitecturas propias del ecosistema `F1..F5`, `OMNI` y `3MEM`.

**Resumen ejecutivo.** Sobre el núcleo original `Titans-MAC` con políticas episódicas maduras `M0..M3`, MARS-TITAN construye cinco familias arquitectónicas ortogonales (`F1` Titans-MAC, `F2` Holographic Brain / Holonic, `F3` MMARRS-Titan MoE + JEPA, `F4` Cognitive Core + Riemannian Gauge + Arsenal-32, `F5` Apex Agentic + Verified TTC), la síntesis unificada `MARS_TITAN_OMNI_5FAM_APEX` y la arquitectura de triple escala temporal `3MEM_M8_apex_synthesis`, todas acoplables de forma no invasiva a `ApexSynthesisFamilyWrapper` (`SSPG-RS` en 5 etapas, `0.00e+00` deriva cuando `enabled=False`). Esta descomposición modular permite auditar qué mecanismo concreto explica cada ganancia —desde la estabilidad en `4/4` universos de `F1_apex_synthesis` (`SR1x +11.33 US / +10.13 CN`) y el récord absoluto de `F5_apex_synthesis` (`SR1x +12.60 CN / +10.52 US`) hasta la causa exacta del bloqueo temprano en `ep=6` de `F2_holonic_apex` antes del parche de `erank_collapse_guard`.

---

## 1. Mapa de Composición y Envoltorios de Familias (`classDiagram`)

Todas las variantes de campaña en [`scripts/train_and_certify_5families_fp32.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L515-L830) se ensamblan a partir de cinco núcleos independientes más dos arquitecturas de síntesis (`3MEM`, `OMNI`), envueltas de forma opcional y reversible por `ApexSynthesisFamilyWrapper`, `RiemannianGaugeFamilyWrapper`, `HolonicAttachmentHandle` y `Arsenal32AttachmentHandle`.

```mermaid
classDiagram
    class TitansMACCore {
        +PersistentTokens P_4
        +NeuralFastMemory M_DxD
        +mac_attention(P, h, S)
        +update_internal_surprise()
    }
    class FinancialSessionM0M3 {
        +str admission_m0_m1_m2_m3
        +int pending_queue_max_32768
        +step(batches, feedback)
        +_resolve(outcomes, excluded)
    }
    class StandaloneHolographicBrainModel {
        +HRRModernHopfieldMemory
        +RMTSpilloverHypergraph
        +UnitaryFHRR_LGN_PI
    }
    class MultiScaleHolonicPhaseTower {
        +int n_modalities_5
        +int n_galaxies_24
        +int n_hemispheres_2
        +CrossScaleResonanceGate
        +HolonicScaleConservationLoss
    }
    class MMARRSTitan {
        +SigmoidLossFreeFactorMoE
        +DiffInducedFactorCrossAttention
        +DeepCrossAttention_mHC
        +CrossSectionalJEPAPretrainer
    }
    class TitansCognitiveCore {
        +ContextEngineerGPU
        +DifferentiableQuantToolbox
        +ToolRouter_GRPO_LOTO
        +AdaptiveHaltGate
    }
    class MassiveQuantToolArsenal32 {
        +int domains_8_x_tools_4
        +VectorizedMarketSignalBank32
        +PrecisionWeightedToolConsensus
    }
    class CausalRiemannianGaugeOperator {
        +CausalFisherMetricTransport_FP64Polar
        +InvariantSpuriousGaugeProjector
        +CausalNaturalTangentAdaptation
        +InfoGeomUtilityLoss
    }
    class MarsTitanThreeMemoryV3 {
        +CausalThreeMemoryBank_FastMedSlow
        +UnitaryFHRRPhaseBinder
        +EpistemicPrecisionWriteGate
        +DynamicDepthMemoryRouter
        +CompactQuantToolAdapter
    }
    class MarsTitanF5ApexAgentic {
        +StudentTSpectralSurpriseGate
        +AgenticToolConsensusBlock_T1_T6
        +CausalBestOfSTTCVerifier_S5
        +RegimeGatedCausalTTC
        +WhitenedOrthoAlphaHead
    }
    class MarsTitanOmni5FamilyApex {
        +_OmniContinuumMemoryBank
        +MultiScaleHolonicPhaseTower
        +CausalOptimalSVShrinkage
        +CausalFisherMetricTransport
        +_OmniCognitiveSpecialistRouter
        +ClosedLoopNoiseCoupledDualHead
    }
    class ApexSynthesisFamilyWrapper {
        +Stage1_CausalOptimalSVShrinkage
        +Stage2_CausalFisherMetricTransport
        +Stage3_MuPCPrecisionYaadMemory
        +Stage4_InterLoop_v2_Birkhoff_mHC
        +Stage5_SCRC_LiquidityCalibratedHead
    }

    FinancialSessionM0M3 o-- TitansMACCore : envuelve núcleo congelado
    StandaloneHolographicBrainModel *-- MultiScaleHolonicPhaseTower : F2_holonic_apex
    TitansCognitiveCore *-- MassiveQuantToolArsenal32 : F4_arsenal32
    TitansCognitiveCore <.. CausalRiemannianGaugeOperator : RiemannianGaugeFamilyWrapper
    MarsTitanF5ApexAgentic *-- MarsTitanThreeMemoryV3 : Pilar 1 3MEM M7
    MarsTitanOmni5FamilyApex *-- MultiScaleHolonicPhaseTower : Rama F2 compleja aislada
    ApexSynthesisFamilyWrapper o-- TitansMACCore : F1_apex_synthesis
    ApexSynthesisFamilyWrapper o-- MMARRSTitan : F3_apex_synthesis
    ApexSynthesisFamilyWrapper o-- TitansCognitiveCore : F4_apex_synthesis
    ApexSynthesisFamilyWrapper o-- MarsTitanF5ApexAgentic : F5_apex_synthesis
    ApexSynthesisFamilyWrapper o-- MarsTitanThreeMemoryV3 : 3MEM_M8_apex_synthesis
```

---

## 2. Base `Titans-MAC` y Memoria Episódica (`M0..M3`)

El fundamento histórico del proyecto (Entregable 2, [`docs/diagrams/models/titans-mac.json`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/diagrams/models/titans-mac.json#L1-L122), [`src/mars_titan/memory/financial_session.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/memory/financial_session.py#L59-L61), [`src/mars_titan/memory/write_scores.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/memory/write_scores.py#L47-L53)) separa rigurosamente **dos memorias con contratos distintos**:
1. **Memoria neuronal rápida interna `M_t` (`Titans-MAC`, `mac_online`):** MLP `D x D` sin expansión ni sesgo que se actualiza en tiempo de inferencia mediante sorpresa de entrada (`l = ||M(k) - v||^2`, `S_t = eta_t S_{t-1} - theta_t grad l`, `M_t = (1 - alpha_t) M_{t-1} + S_t`) **sin tocar jamás etiquetas**.
2. **Banco episódico externo `M0..M3` (`FinancialSession`):** almacena episodios **exclusivamente tras madurar la etiqueta en `t + h`** y refina la salida congelada del núcleo en `K` pasos (`K=1, 2, 4`) sin reescribir la memoria rápida `M_t`.

```mermaid
flowchart LR
    subgraph INPUTS["Entrada del Instante t (Con Máscaras)"]
        X["4 Modalidades + Macro -> Fusión -> Token S = x_t [N, D]"]
        P["Memoria Persistente P (4 tokens aprendidos, fija en inferencia)"]
    end

    subgraph MAC["Núcleo Titans-MAC (mac_online, C=1, BPTT=8)"]
        M_PREV["Memoria Rápida M_{t-1} (pesos D x D por flujo, sin etiquetas)"]
        ATTN["Atención MAC: y = Attn([P ; h ; S]), h = M_{t-1}(q)"]
        UPD["Actualización por Sorpresa: S_t = eta_t S_{t-1} - theta_t grad ||M(k)-v||^2"]
        M_CURR["Memoria Rápida M_t = (1 - alpha_t) M_{t-1} + S_t"]
        GATE["Puerta de Salida: o_t = y (x) M_t(y)"]
        HEAD["Cabeza de Cuantiles (mediana + niveles)"]
    end

    subgraph EPISODIC["Banco Episódico Maduro M0..M3 (FinancialSession)"]
        READ["Lectura Episódica Causal (solo episodios confirmados g - 1)"]
        REF["Refinador K pasos (sin escribir en M_t)"]
        PENDING["Cola de Pendientes -> Espera maduración t + h"]
        WRITE["Política de Admisión M0 / M1 / M2 / M3 (episodic_m3_three_index_v1)"]
    end

    X -->|"S"| ATTN
    P -->|"P"| ATTN
    M_PREV -->|"h = M_{t-1}(q)"| ATTN
    ATTN -->|"y en S"| UPD --> M_CURR
    M_CURR -->|"M_t(y)"| GATE
    ATTN -->|"y"| GATE -->|"o_t"| HEAD
    HEAD -->|"Predicción núcleo"| REF
    READ -->|"Episodios similares maduros"| REF
    REF -->|"Emisión final y_hat_t"| PENDING
    PENDING -->|"Etiqueta madura y_{t-h} en _resolve()"| WRITE
    WRITE -->|"Commit atómico generación g"| READ
```

| Política | Definición en código | Qué almacena | Mecanismo de selección / puntuación | Propósito experimental (`titans-mac-architecture.md:234-244`) |
|---|---|---|---|---|
| **`M0` (`no_bank`)** | `admission="m0"` (`financial_session.py:203`) | Nada (`0` episodios) | Ninguna escritura | Control emparejado (`A1`): mide el efecto de parámetros y cálculo del refinador sin memoria episódica. |
| **`M1` (reservorio uniforme)** | `WRITING = {"m1", *THREE_INDEX}` (`L60`) | Episodios maduros hasta capacidad `B_mem` | Muestreo de reservorio uniforme | Control (`A2`): aísla el valor del contenido de episodios maduros con `K=1, 2, 4`. |
| **`M2` (error maduro)** | `THREE_INDEX` (`financial_session.py:60`) | Episodios maduros con cupos | Prioriza episodios por magnitud del error maduro `|y - y_hat|` | Prueba (`A3`): evalúa si conservar sorpresas maduras supera al reservorio uniforme a igual capacidad física. |
| **`M3` (tres índices)** | `episodic_m3_three_index_v1` (`write_scores.py:47-53, 144-202`) | Episodios maduros con 3 índices y cupos | `score = w_e * e_norm + w_a * a_norm + w_r * r_norm` (error maduro + anomalía + relevancia/frescura `expm1(log_age)` y noticias, normalizados con `x / (x + train_median)`) | Prueba (`A11`): evalúa si añadir anomalía y relevancia multimodal mejora la selección sobre `M2` sin fuga de `val/eval`. |

---

## 3. Familia `F1_apex_synthesis` (Campeón Universal `4/4` Universos)

**Composición exacta en código:** [`train_and_certify_5families_fp32.py:528-567`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L528-L567) + [`apex_synthesis_sota.py:107-122, 672-2200`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/apex_synthesis_sota.py#L107-L122).
- **Base (`F1_super_champ`):** `family="titans_original"`, `variant="t15b_full_v2"`, fusión multimodal `MM1_staleness_evidential` (`US_2013`) o `MM3_full_cm_align_drop` (`CN` / `US_2015`), cabeza `WhitenedOrthoAlphaHead` (QR-ortogonal `TabM` + hitos blanqueados `O(N R D)`), optimizador `CautiousOrthoGradOptimizerWrapper`, `PeriodicASAMController` (`rho=0.05, k=4`), `FisherWeightedModelSoup`, `bptt_steps=1`, `agc_mode="all"`.
- **Envoltorio `ApexSynthesisFamilyWrapper` (`APEX_SYNTHESIS_PRESETS["F1_apex_synthesis"]`):** `sv_rank=16`, `gauge_rank=12`, `yaad_mode="shared_keys"`, `yaad_huber_delta=1.5`, `max_loops=3`, `tbptt_grad_steps=2`, `depth_scale_alpha=1.0`, `birkhoff_sinkhorn_iters=6`, `preserve_phase_norm=False`, `residual_gate_init=0.02`.

```mermaid
flowchart TD
    IN["Sesión t: 5 Modalidades + physics_v4 + modality_mask [N, F_in]"]
    ENC["Base F1: titans_original (t15b_full_v2) + MM1/MM3 -> h_0 [N, D]"]

    subgraph SSPG["ApexSynthesisOperator (SSPG-RS, 5 Etapas, O(N*D*r), 0 Host-Sync)"]
        S1["Etapa 1 (W7A): CausalOptimalSVShrinkage (r=16, Gavish-Donoho MP + preservación idio Wiener) -> h_sv [N, D]"]
        S2["Etapa 2 (W8D): CausalFisherMetricTransport (r=12, cov lt t + Woodbury + Denman-Beavers) -> h_g [N, D]"]
        S3["Etapa 3 (muPC + MIRAS-Yaad): MuPCPrecisionYaadMemory (shared_keys, delta=1.5 Huber, escala (D*K_eff)^-0.5)"]
        S4["Etapa 4 (InterLoop v2+): IntermediateDepthAggregator (Sinkhorn 6-iter mHC) + IntermediateLatentLoopCell (K<=3, TBPTT=2, CompleteP K^-1)"]
        S5["Etapa 5 (SCRC + Calib): SCRCDelayedConformalGate (HARD_GROSS_FLOOR_MIN=0.65) + LiquidityAmplitudeCalibratedHead (tanh/Huber + sqrt(adv/med_adv))"]
    end

    OUT["Salida PRE: alpha [N, 6], q9 [N, 9], epistemic_logvar -> WhitenedOrthoAlphaHead"]
    MAT["step_matured(y_madura lt t): actualiza trazas Yaad filtradas por precisión pi (picos brownianos pi->0 bloqueados)"]

    IN --> ENC --> S1 --> S2 --> S3 --> S4 --> S5 --> OUT
    S3 -.->|"Lee *_traces lt t"| S4
    MAT -.->|"Escritura causal Huber con clipping Frobenius"| S3
```

### Por qué `F1_apex_synthesis` logra `SR1x +11.33 US / +10.13 CN` de forma consistente en `4/4` universos

| Universo (`INDEX.md:29-32`) | Dimensión `D` | `Rank IC` (PRE -> POST) | `ECE` (PRE -> POST) | `SR1x` (PRE -> POST) | Causa arquitectónica verificada |
|---|---:|---:|---:|---:|---|
| **`US__moderno`** | `512` | `0.07267 -> 0.06303` | `0.12403 -> 0.01008` | `9.25 -> 11.33` | La combinación de `Titans-MAC` (`bptt=1`, baja varianza) + `W7A` SV Shrinkage + blanqueo Fisher + `MIRAS-Yaad` con claves compartidas evita sobreajuste de alta varianza en universos amplios de EE. UU. |
| **`CN__moderno`** | `768` | `0.05524 -> 0.05505` | `0.14982 -> 0.00751` | `7.77 -> 10.13` | `LiquidityAmplitudeCalibratedHead` controla la inflación de amplitud (`3.55x` observada sin tope) y amortigua microcaps ilíquidas bajo impuesto CN (`15 bps`). |
| **`US__continuo`** | `512` | `0.06673 -> 0.05845` | `0.12121 -> 0.00577` | `7.61 -> 10.07` | El transporte de métrica Fisher (`W8D`) reorienta las direcciones latentes a lo largo de cambios de régimen seculares (`1926–2023`) sin requerir matrices `N x N`. |
| **`CN__continuo`** | `384` | `0.06322 -> 0.05894` | `0.12977 -> 0.00846` | `5.59 -> 9.71` | `CautiousOrthoGrad` + `PeriodicASAM` + `FisherWeightedModelSoup` mantienen `4/4` universos sobre `SR1x >= 9.71` y `ECE <= 0.0101` sin colapsos ni `NaNs`. |

---

## 4. Familia `F2_holonic_apex` (Torre Holónica de Fase Compleja Multiescala)

**Composición exacta en código:** [`train_and_certify_5families_fp32.py:569-597, 2595`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L569-L597) + [`holonic_multiscale_holographic_sota.py:1-150, 209-1251`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/holonic_multiscale_holographic_sota.py#L1-L150) + [`neuro_brain_sota.py:2406`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/neuro_brain_sota.py#L2406).
- **Base (`F2_super_champ`):** `family="holographic_brain"`, `variant="nb_v2_fhrr_lgn_pi"`, `dca_mode="grn_v3_dynamic"`, adaptador `f2_ghrr` (`CN`) o `f2_clifford` (`US`), `use_polar_head=True`, `w_churn=0.03`, `w_latent_cov=0.02`.
- **Variación `F2_holonic_apex`:** acopla `MultiScaleHolonicPhaseTower` con 4 escalas anidadas de fasores complejos `P = D // 2` (`O(N * M * P)`, `0` matrices `N x N`, `0` llamadas a `cuSOLVER`, prototipos complejos ortogonales inicializados por DFT determinista `_init_dft_complex_prototypes`).

```mermaid
flowchart TD
    IN["Latente Holográfico Base h [N, D] + modality_mask [N, 5] (P = D / 2 pares complejos)"]

    subgraph BOTTOMUP["Renormalización Holográfica Ascendente (O(N * M * P), SO(2) Unitario)"]
        SC0["Escala 0 (5 Modalidades / Células): 5 celdas complejas enmascaradas -> coherencia Kuramoto R_0 + campo Psi_0 [N, P]"]
        SC1["Escala 1 (N Activos): fusión con portadora Psi_0 -> fasores unitarios z_1 [N, P] + coherencia R_1"]
        SC2["Escala 2 (M=24 Galaxias Latentes): afinidad de fase compleja (temp=0.50) -> campos Psi_g [M, P] + R_g (decay 0.90)"]
        SC3["Escala 3 (2 Hemisferios + 1 Campo Universo): renormalización -> (Psi_h, R_h) (decay 0.95) -> (Psi_U, R_U)"]
    end

    subgraph TOPDOWN["Demodulación Descendente de Fase Conjugada (z_n * conj(Psi))"]
        DM1["Onda Macro = z_n * conj(Psi_U)"]
        DM2["Onda Hemisférica y Galáctica = z_n * conj(Psi_h), z_n * conj(Psi_g)"]
        DM3["Residuo Idiosincrásico Puro = componente ortogonal tras demodulación"]
    end

    GATE["CrossScaleResonanceGate: atenúa galaxias ruidosas (R_g bajo), frena pánico sistémico (R_U gt 0.72), amplifica resonancia"]
    LOSS["HolonicScaleConservationLoss: entropía de galaxias (0.50) + ortogonalidad hermítica (0.35) + conservación Parseval (0.15)"]
    OUT["Salida Polar: cabeza polar preservando norma compleja (preserve_phase_norm=True)"]

    IN --> SC0 --> SC1 --> SC2 --> SC3
    SC3 --> DM1
    SC2 --> DM2
    SC1 --> DM3
    DM1 --> GATE
    DM2 --> GATE
    DM3 --> GATE
    SC2 -.-> LOSS
    SC3 -.-> LOSS
    GATE --> OUT
```

### Diagnóstico exacto de por qué `F2_holonic_apex` se detuvo en `ep=6` antes del parche (`aba58f7b`)

La evidencia primaria en los logs archivados revela la causa exacta del bajo rendimiento PRE/POST de `F2_holonic_apex` (`SR1x +0.51 CN__moderno`, `-0.51 US__moderno`, `INDEX.md:33-34`):
- **Evidencia literal en log (`v14_classified_archive/F2_family/F2_holonic_apex/US__moderno/seed_42/train.log:2`):**
  `[S6][US_2013][F2_holonic_apex][s42][fp32_strict][adaptive_learning:erank_collapse_guard] ep=6(best=6,jepa=6) val=+0.03469 oos=+0.03159 SR1x/2x=-3.30/-7.62 w=best_val nan=0 wall=8749.8s`
- **Evidencia literal en log (`CN__moderno/seed_42/train.log:2`):**
  `[S6][CN_2013][F2_holonic_apex][s42][fp32_strict][adaptive_learning:erank_collapse_guard] ep=6(best=2,jepa=6) val=+0.05821 oos=+0.05566 SR1x/2x=+0.17/-0.51 w=best_val nan=0 wall=9424.1s`
- **Causa raíz arquitectónica + de ciclo de vida:** La torre holónica proyecta los `N` activos sobre variedades unitarias de fase de rango intrínsecamente bajo (`M=24` galaxias -> `2` hemisferios -> `1` campo global), produciendo un `eRank` sano pero compacto (`~1.5–4.5`). La antigua guarda `erank_collapse_guard` (política v1) exigía un umbral proporcional a la anchura (`erank / D >= 0.04`, es decir `eRank >= 10.24` en `D=256` y `>= 15.36` en `D=384`) **sin exigir estancamiento en `val`**. En cuanto se superó `min_epochs=4` más `erank_patience=2` (`4 + 2 = ep 6`), mató a `F2_holonic_apex` en US **en la misma época en la que batía su mejor `val` (`best=6`)**, impidiendo la convergencia de sus fases galácticas. En `aba58f7b` se eliminó el umbral relativo (`min_erank_ratio=0.0`), se fijó `min_abs_erank=1.005` y se bloqueó cualquier disparo mientras `improved or is_best`.

---

## 5. Familia `F3_apex_synthesis`, Codificación Predictiva `MC-JEPA` y Escalera de Escala (`S_17M` a `XL_4B`)

**Composición exacta en código:** [`train_and_certify_5families_fp32.py:530, 599-625`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L599-L625) + [`model.py:163`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/model.py#L163) (`MMARRSTitan`) + [`dl_lifecycle_masterpiece_sota.py:864-1180`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dl_lifecycle_masterpiece_sota.py#L864-L1005) (`CrossSectionalJEPAPretrainer`) + [`scalable_moe_loop_mcjepa_v12.py:531`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py#L531) (`MCJEPAPretrainerV12`) + [`campaign_v13/jobs.py:76-132`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/training/campaign_v13/jobs.py#L76-L132) + [`campaign_v13/ladder.py:104-194`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/training/campaign_v13/ladder.py#L104-L194).
- **Base (`F3_super_champ`):** `family="mmarrs_titan"`, `variant="v14c_tied_xasset_cf"`, `MM2_crossmodal_interact` (`US_2013`) o `MM3_full_cm_align_drop`, `dca_mode="grn_v3_dynamic"`, `dca_use_mhc=True` (`D3_dca_plus_mhc`), `carbon_adapter="f3_sigmoid_moe"` (`SigmoidLossFreeFactorMoE`), `use_diff_xasset_attn=True`, `use_periodic_asam=True` (`rho=0.05`), `bptt_steps=2`, `max_loops=2`.
- **Envoltorio `ApexSynthesisFamilyWrapper` (`F3_apex_synthesis`):** `sv_rank=16`, `gauge_rank=12`, `yaad_mode="standard"`, y **estrictamente `max_loops=1, tbptt_grad_steps=1`** (`apex_synthesis_sota.py:139-153`) para respetar la regla del Capítulo 14 (`total_loops <= 3` sumando el bucle interno del núcleo `MMARRSTitan` y el bucle externo del envoltorio).

```mermaid
flowchart TD
    subgraph JEPA["Fase 0: Preentrenamiento Predictivo Multimodal (Solo train, 0 fuga test)"]
        J_IN["Sesión t: 5 Modalidades enmascaradas + proxy de mercado leave-one-out c_{-i,t}"]
        J_CTX["Encoder Contexto (CrossSectionalJEPAPretrainer / MCJEPAPretrainerV12)"]
        J_TGT["Encoder Objetivo EMA (stop-grad)"]
        J_LOSS["Pérdida MC-JEPA: u_i = a_phi(z_i) + B_psi(z_i)*g(c_{-i,t}) + VICReg var/cov + InfoNCE residual"]
    end

    subgraph F3_CORE["Núcleo F3_apex_synthesis (MMARRSTitan + SSPG-RS)"]
        MM["MM2/MM3 Fusión Multimodal + _TabMTechnicalSkip -> [N, D]"]
        DIFFX["DiffInducedFactorCrossAttention (O(N*R), sustracción modo común) + Hipergrafo RMT"]
        MOE["SigmoidLossFreeFactorMoE (balanceo sin aux-loss) + D3_dca_plus_mhc (Birkhoff Sinkhorn)"]
        APEX["ApexSynthesisOperator (W7A r=16 + W8D r=12 + Yaad + InterLoop max_loops=1 + SCRC >= 0.65)"]
        HEAD["MultiHorizonGranularHead -> alpha [N, 6], q9 [N, 9]"]
    end

    subgraph LADDER["Escalera de Escala CompleteP + Halving Validado (ladder.py + jobs.py)"]
        S["S_17M (16.7M, d=384, L=3, K=2, 1+8 exp)"]
        M["M_135M (135.1M, d=768, L=4, K=2, 2+12 exp, grad_ckpt)"]
        L["L_1_1B (1.03B, d=1536, L=6, K=3, 2+16 exp, grad_ckpt)"]
        XL["XL_4B (4.05B, d=2048, L=8, K=3, 2+18 exp, G4 exclusivo)"]
        XXL["XXL_7_27B (7.27B, d=2048, L=12, K=3, 2+22 exp, blueprint)"]
    end

    J_IN --> J_CTX --> J_LOSS
    J_IN --> J_TGT --> J_LOSS
    J_CTX -.->|"Inicializa representaciones"| MM
    MM --> DIFFX --> MOE --> APEX --> HEAD
    S -->|"Rung val"| M -->|"Rung val"| L -->|"Rung val"| XL -->|"Blueprint 96-121 GB"| XXL
```

### Tabla exacta de la Escalera de Escala (`V12_5_SIZE_CONFIGS`, `jobs.py:76-132`) y resultados `F3_apex_synthesis`

| Peldaño | Parámetros totales (`d_in=64, d_macro=16`) | `d_model` | `d_ff` (shared / expert) | `n_layers` | `n_loops` (prof. ef.) | Expertos (`shared + routed`, `top_k`) | `grad_ckpt` | Restricción operativa |
|---|---:|---:|---:|---:|---:|---:|:---:|---|
| **`S_17M`** | `16.7 M` | `384` | `512 / 512` | `3` | `2` (`6`) | `1 + 8` (`k=2`) | No | Base rápida DGX GB10 y G4 |
| **`M_135M`** | `135.1 M` | `768` | `1024 / 1024` | `4` | `2` (`8`) | `2 + 12` (`k=2`) | Sí | Escalado intermedio DGX / G4 |
| **`L_1_1B`** | `1,030 M` (`1.03 B`) | `1536` | `2048 / 2048` | `6` | `3` (`18`) | `2 + 16` (`k=2`) | Sí | Escala 1B FP32 con `FactoredCautiousAdamWFP32` |
| **`XL_4B`** | `4,046 M` (`4.05 B`) | `2048` | `4096 / 4096` | `8` | `3` (`24`) | `2 + 18` (`k=2`) | Sí | Exclusivo G4 (`96 GB`), drena hermanos (`7eb9b1df`) |
| **`XXL_7_27B`** | `7,268 M` (`7.27 B`) | `2048` | `4096 / 4096` | `12` | `3` (`36`) | `2 + 22` (`k=2`) | Sí | Blueprint `build_7b_moe_loop_blueprint()` (`~0.92B` activos) |

En el archivo verificado (`INDEX.md:35-37`), `F3_apex_synthesis` (usando `propose_width_candidates` en `ladder.py:57-101`, seleccionando `D=768` en CN y `D=384` en US) alcanza **`SR1x = +11.46` en `CN__continuo`** (`ECE 0.14255 -> 0.00701`), **`+10.71` en `CN__moderno`** y **`+9.81` en `US__moderno`** (`ECE 0.13311 -> 0.00449`).

---

## 6. Familia `F4_apex_synthesis` (Núcleo Cognitivo, Transporte Métrico Riemanniano y `Arsenal-32`)

**Composición exacta en código:** [`cognitive_core.py:195-2377`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py#L195-L2377) + [`riemannian_gauge_alpha_sota.py:576-2034`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/riemannian_gauge_alpha_sota.py#L576-L2034) + [`massive_tool_arsenal_32_sota.py:100-517`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py#L100-L517) + [`train_and_certify_5families_fp32.py:627-655, 4274-4293`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L627-L655).

La familia `F4` combina ingeniería de contexto en GPU (`ContextEngineerGPU`), enrutamiento de herramientas financieras diferenciables (`ToolRouter` + `GRPO-LOTO`, ampliable a `MassiveQuantToolArsenal32` de 8 dominios × 4 herramientas = 32 herramientas vectorizadas por `einsum` en `< 1 ms` a `N=6,000`), y geometría de información riemanniana (`CausalRiemannianGaugeOperator` / `ApexSynthesisFamilyWrapper`).

```mermaid
flowchart TD
    IN["Sesión t: 5 Modalidades + physics_v4 + contexto macro -> ContextEngineerGPU [N, D]"]

    subgraph COG["Núcleo Cognitivo F4 (TitansCognitiveCore + Arsenal-32)"]
        CORE["_WeightTiedContractiveCore (espectral) + AdaptiveHaltGate"]
        ROUTE["Enrutador Jerárquico Disperso (AGC EXENTO via exclude_f4!): 8 Dominios -> 32 Herramientas (top_k=6..8)"]
        ARS["MassiveQuantToolArsenal32: T01-T04 Tendencia, T05-T08 Reversión, T09-T12 Microestructura, T13-T16 Factor/Grafo, T17-T20 Cola/Vol, T21-T24 Fundamentales PIT, T25-T28 News/Velas, T29-T32 Macro/Veto"]
        CONS["PrecisionWeightedToolConsensus + GRPO-LOTO Advantage Prior (w=0.15)"]
    end

    subgraph GAUGE["Transporte Métrico Riemanniano (CausalRiemannianGaugeOperator / SSPG-RS Stage 2)"]
        COV["CausalFisherMetricTransport: traza cov lt t (mu, Q, S, v) en O(N*D*r), Cholesky-QR 0 cuSOLVER"]
        PSD["Proyección PSD Polar-Sign FP64 96-iter: X_{k+1} = 0.5 X_k (3I - X_k^2), S_+ = 0.5(S + |S|) + shift 2*ULP FP32"]
        WOOD["Woodbury + Denman-Beavers (10 iter): isometría Sigma_{lt t}^(-1/2) -> marco tangente canónico h_tilde"]
        IRM["InvariantSpuriousGaugeProjector: suma directa ortogonal h_tilde = h_inv (+) h_spur (IRMv1 / V-REx)"]
        NAT["CausalNaturalTangentAdaptation: paso natural en step_matured con bola KL y bola Frobenius"]
    end

    OUT["InfoGeomUtilityLoss (FM-8 US 5bps / CN 15bps + CVaR + gross_floor >= 0.65) -> Predicción PRE"]

    IN --> CORE --> ROUTE --> ARS --> CONS
    CONS --> COV --> PSD --> WOOD --> IRM --> NAT --> OUT
```

### Dos innovaciones críticas de estabilidad e ingeniería en `F4`

1. **Proyección PSD polar-sign en FP64 de 96 iteraciones (`CausalFisherMetricTransport._cap_psd_cov_matrix`, `riemannian_gauge_alpha_sota.py:671-728`):**
   - **Problema resuelto:** Al actualizar o recargar matrices de covarianza `r x r` (`s_cov_traces`), errores de redondeo o entradas extremas (`2e38 * I` o matrices indefinidas `diag(1, -2^-42)`) provocaban fallos de Cholesky o requerían `torch.linalg.eigh` (que dispara sincronizaciones `cuSOLVER` CPU-GPU).
   - **Mecanismo exacto:** Factoriza `s_max` *antes* de simetrizar (`0.5*(S + S.T)`), normaliza por norma de Frobenius y aplica 96 iteraciones de signo polar directo en **FP64**: `X_{k+1} = 0.5 * X_k (3I - X_k^2)` (`1.5^96 ≈ 8e16 > 2^53`, cubriendo todo el rango dinámico de la mantisa de 53 bits de FP64 con `0` llamadas a `cuSOLVER`/`LAPACK` y `0` host-syncs), calcula `S_+ = 0.5 * (S + |S|)`, limita traza y Frobenius a `max_var_per_dim * r`, y suma un desplazamiento mínimo de `2 * eps_fp32 * ||S_out||_F * I` cuando una matriz indefinida vuelve a FP32.
2. **Parche `agc_mode="exclude_f4"` (`train_and_certify_5families_fp32.py:4274-4293`):**
   - **Problema resuelto:** El *Adaptive Gradient Clipping* global (`AGC`) aplastaba los logits y sesgos de enrutamiento de herramientas (`router_*`, `tool_router`, `arsenal32`, `grpo_loto_prior_bias`) porque sus pesos tienen norma pequeña pero requieren gradientes agudos para especializar herramientas.
   - **Mecanismo exacto:** `_select_agc_params(model, "exclude_f4")` recorre el árbol real de submódulos (`model.named_modules()`, seguro bajo envoltorios como `ApexSynthesisFamilyWrapper`) y excluye por `id(p)` todos los parámetros bajo subárboles de `_F4_AGC_EXCLUDE_ATTRS`, preservando la nitidez del enrutador cognitivo en `F4`, `F5`, `3MEM` y `OMNI`.

---

## 7. Familia `F5_apex_synthesis` (Récord Absoluto: `SR1x +12.60 CN / +10.52 US`)

**Composición exacta en código:** [`mars_titan_f5_apex_agentic.py:1-160, 232-1495`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py#L1-L160) + [`extreme_noise_rejection_sota.py:1443-1460`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/extreme_noise_rejection_sota.py#L1443-L1460) + [`train_and_certify_5families_fp32.py:532, 657-714`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L657-L714).

`F5_apex_synthesis` integra los cinco pilares de `MarsTitanF5ApexAgentic` bajo `ApexSynthesisFamilyWrapper` (`sv_rank=16`, `gauge_rank=12`, `max_loops=3`, `tbptt_grad_steps=2`, `CautiousOrthoGrad`, `FisherWeightedModelSoup`, `agc_mode="exclude_f4"`), eliminando el colapso por doble enrutamiento al ejecutar el consenso bayesiano de herramientas **después** de los bucles del tronco y aplicando verificación causal en tiempo de inferencia (**Verified TTC Gate**).

```mermaid
flowchart TD
    IN["Sesión t: 5 Modalidades (MM3) + asset_ids int64 + adv_usd + w_prev"]

    subgraph P1["Pilar 1: 3MEM M7 + Sorpresa Espectral"]
        M3["MarsTitanThreeMemoryV3 (Fast/Med/Slow) + StudentTSpectralSurpriseGate (IRLS suprime 20-sigma sin cegar matured_error)"]
    end

    subgraph P2["Pilar 2: Tronco MoE + Bucles Birkhoff + Fase SO(2)"]
        MOE["SigmoidLossFreeFactorMoE (_F5MoETrunkWrapper) + K=2..3 Birkhoff mHC"]
        DCA["DeepCrossAttention 3-way Q/K/V + DiffInducedFactorCrossAttention (OrthogonalFactorBasisAdapter) + SO(2) PhaseDemodulator"]
    end

    subgraph ALIGN["Alineación Causal por ID de Activo (_align_prev_by_ids, L1275-1308)"]
        IDS["argsort + searchsorted estrictamente en int64 (0 host-syncs, rechaza float aliasing, IPOs -> 0, 0 desalineación de filas)"]
    end

    subgraph P3["Pilar 3: Núcleo Agéntico de Herramientas (Sin Doble Colapso)"]
        AG["AgenticToolConsensusBlock (T1..T6 MarketAnalysisToolSuite + GRPO-LOTO + PrecisionWeightedToolConsensus)"]
        OPT["Módulos opcionales F5: MassiveQuantToolArsenal32 + CausalOptimalSVShrinkage + CausalSignalNoiseVIB"]
    end

    subgraph P4["Pilar 4: Verified TTC Gate (0 Lookahead)"]
        SIMP["EpistemicLoopSimplex sobre K bucles + step_matured(..., keep_grad=False) en eval()"]
        TTC["CausalBestOfSTTCVerifier: genera S=5 candidatos causales -> verifica contra T6 PreTradeCounterfactualStressTool (5 choques) y neutralidad factorial"]
        RGATE["RegimeGatedCausalTTC: puerta monótona por SNR / entropía / obsolescencia modal"]
    end

    subgraph P5["Pilar 5: Cabeza Ortogonal + SSPG-RS"]
        HEAD["WhitenedOrthoAlphaHead + ApexSynthesisFamilyWrapper (W7A + W8D + Yaad + SCRC >= 0.65 + LiquidityAmplitudeCalibratedHead)"]
    end

    IN --> M3 --> MOE --> DCA
    IN --> IDS
    IDS -->|"w_prev_in, pa_prev, prev_a_use alineados por asset_ids"| AG
    IDS --> OPT
    DCA --> AG --> OPT --> SIMP --> TTC --> RGATE --> HEAD
```

### Por qué `F5_apex_synthesis` batió el récord absoluto (`SR1x +12.60 CN / +10.52 US`) y qué resuelve `_align_prev_by_ids`

1. **Alineación segura ante IPOs y exclusiones (`_align_prev_by_ids`, `mars_titan_f5_apex_agentic.py:1275-1308`):** En universos reales no supervivientes (`US` y `CN`), el vector de activos cambia de tamaño y orden cada día por salidas a bolsa, suspensiones y exclusiones. Alinear estados previos (`w_prev`, `last_f5_arsenal32_prev_alpha`, `last_f5_extreme_prev_alpha`) por índice de fila corrompería el cálculo de rotación y persistencia entre acciones distintas. `_align_prev_by_ids` valida tipos enteros estrictos (`_int_dtypes`), ordena `prev_ids` con `torch.argsort(..., stable=True)` y resuelve coincidencias exactas vía `torch.searchsorted` en GPU (`0` sincronizaciones CPU-GPU), poniendo `0.0` en IPOs nuevas y devolviendo `None` si falta identificación en un lado para jamás mezclar activos.
2. **Verified TTC Gate (`CausalBestOfSTTCVerifier` + `T6` + `RegimeGatedCausalTTC`):** Antes de emitir la cartera final, genera `S=5` hipótesis causales y las somete a 5 choques contrafactuales instantáneos de mercado (`PreTradeCounterfactualStressTool`) y verificación de neutralidad factorial, rechazando apuestas frágiles en régimen de pánico sin violar la causalidad ni ocultarse en efectivo (`HARD_GROSS_FLOOR_MIN=0.65`).
3. **Evidencia cuantitativa verificada (`INDEX.md:40-41`):**
   - **`CN__moderno` (`D=384`):** `Rank IC = 0.06339 -> 0.06396 (+0.00057)`, `F1 = 0.3881 -> 0.5263`, `MCC = 0.0389 -> 0.0435`, `ECE = 0.13457 -> 0.00701`, **`SR1x = 9.53 -> 12.60`** (récord absoluto de todo el archivo V14).
   - **`US__moderno` (`D=256`):** `F1 = 0.5728 -> 0.5497`, `MCC = 0.0758 -> 0.0591`, `ECE = 0.09513 -> 0.00771`, **`SR1x = 4.45 -> 10.52`** (segundo mayor Sharpe US detrás de `F1_apex_synthesis` `+11.33`).

---

## 8. `MARS_TITAN_OMNI_5FAM_APEX` (Síntesis Unificada de las 5 Familias)

**Composición exacta en código:** [`omni_5family_grand_synthesis_sota.py:1-160, 191-650`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/omni_5family_grand_synthesis_sota.py#L1-L160) + [`train_and_certify_5families_fp32.py:800-826`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L800-L826).

`MarsTitanOmni5FamilyApex` evita la "sopa de arquitecturas" aislando en **cuatro ramas paralelas con linaje explícito** el aporte ortogonal de cada familia y fusionándolas en el politopo de Birkhoff (`mHC`, 6 iteraciones Sinkhorn). La decisión arquitectónica clave es **mantener la torre de fase compleja de `F2` estrictamente separada del blanqueo de covarianza real de `F3`** para no destruir las rotaciones unitarias `(cos, sin)`.

```mermaid
flowchart LR
    IN["5 Modalidades + physics_v4 (48d) + context (8d) + exposures (4d) + rmt (5d)"]
    ENC["_OmniMultiModalEncoder (MM3 con máscara de ausencias) -> h_in [N, D]"]

    subgraph BRANCHES["4 Ramas Ortogonales Paralelas (O(N * D * r), IEEE FP32)"]
        B1["Rama F1 + 3MEM: _OmniContinuumMemoryBank (Fast 0.55 / Med 0.85 / Slow 0.97, rank 16) + MuPCPrecisionYaadMemory"]
        B2["Rama F2 (Aislada del Blanqueo Real): MultiScaleHolonicPhaseTower (preset_f2_holonic_apex, M=24 galaxias, preserve_phase_norm=True)"]
        B3["Rama F3 (Real): CausalOptimalSVShrinkage (r=16) -> CausalFisherMetricTransport (r=12) -> muPC"]
        B4["Rama F4 (AGC-Exenta): _OmniCognitiveSpecialistRouter (6 especialistas dispersos, cuello de botella 0.5, balanceo 0.02)"]
    end

    subgraph FUSION["Fusión Birkhoff + Refinamiento + Salida F5"]
        MHC["IntermediateDepthAggregator (Birkhoff mHC 6-iter Sinkhorn sobre 4 ramas)"]
        LOOP["InterLoop v2+ (IntermediateLatentLoopCell: max_loops=2, TBPTT=2, CompleteP K^-1, Ouro halting)"]
        DUAL["ClosedLoopNoiseCoupledDualHead: subespacios disjuntos (z_sig, z_noise), beta-NLL 0.5, sustracción cerrada de ruido"]
        SCRC["SCRCDelayedConformalGate (gross_floor >= 0.65) + LiquidityAmplitudeCalibratedHead (clip 2.5 sigma, cap 0.25)"]
    end

    IN --> ENC
    ENC --> B1 --> MHC
    ENC --> B2 --> MHC
    ENC --> B3 --> MHC
    ENC --> B4 --> MHC
    MHC --> LOOP --> DUAL --> SCRC
```

- **Evidencia cuantitativa verificada (`INDEX.md:44-45`):**
  - **`CN__moderno` (`D=384, ep=9`):** **mayor `Rank IC` de todas las familias `F1..F5`/`3MEM`/`OMNI`** (`0.07143 -> 0.06671`), `MCC = 0.0466 -> 0.0438`, `ECE = 0.15361 -> 0.00765`, `SR1x = 6.80 -> 9.42`.
  - **`US__moderno` (`D=512, ep=6`):** `Rank IC = 0.05660 -> 0.04844`, `ECE = 0.11016 -> 0.00707`, `SR1x = 4.70 -> 7.73`.

---

## 9. Familia `3MEM_M8_apex_synthesis` (`CausalThreeMemoryBank` + `HRRModernHopfieldMemory`)

**Composición exacta en código:** [`mars_titan_3mem_sota.py:1-160, 250-2581`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py#L1-L160) + [`hypergraph_hrr.py:104-390`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/hypergraph_hrr.py#L104-L390) + [`train_and_certify_5families_fp32.py:533, 772-798`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L772-L798).
- **Selección de núcleo (`3MEM_M8_super_crown` + `ApexSynthesisFamilyWrapper`):** `M5_mars_titan_v3_unified` (`CN`) / `M7_mars_titan_v4_crown` (`US`) + `MM3_full_cm_align_drop` + `WhitenedOrthoAlphaHead` + `CautiousOrthoGradOptimizerWrapper` + `FisherWeightedModelSoup` + `agc_mode="exclude_f4"` + `bptt_steps=2`.

### 9.1 Arquitectura `CausalThreeMemoryBank` (3 Escalas Temporales + Doble Eje)

```mermaid
flowchart TD
    IN["Sesión t: x_t [N, F] + asset_ids [N] -> ObservedSlotEncoder + MissingnessAwareSetModalityFusion -> h_raw [N, D]"]

    subgraph BANK["CausalThreeMemoryBank (Lectura estricto lt t -> Escritura en step_matured)"]
        BIND["UnitaryFHRRPhaseBinder: rotaciones Givens 2D exactas (0 FFT, paridad norma L2 lt 1e-5) -> vincula (key, role_escala)"]
        M1["Memoria 1 (Rápida / Episódica): alta plasticidad, alpha_1 en [0.18, 0.55]"]
        M2["Memoria 2 (Media / Semántica): rotación multisemana, alpha_2 en [0.04, 0.14]"]
        M3["Memoria 3 (Lenta / Estructural): retención de régimen, alpha_3 en [0.005, 0.025]"]
        AXIS1["Eje 1 (Cohorte): 1 única llamada batched FP32 solve_ex [3*H, d_h, d_h] + Row-Huber + Tukey c=4.685 + CSOS + Frobenius"]
        AXIS2["Eje 2 (Por Activo): tablas B_fast, B_fast_mom, B_med, B_slow (max 32768) indexadas vía searchsorted (0 syncs, IPO-safe)"]
        PI["EpistemicPrecisionWriteGate (Pi): escala tasas de escritura y consolidación difusiva (máxima protección en Slow)"]
    end

    subgraph ROUTE["Ruteo Dinámico, Bucles y Herramientas"]
        DIFF["DiffInducedFactorCrossAttention + ManifoldHyperConnectionLoop (mHC Sinkhorn n=4, max_loops=2..3)"]
        DYN["DynamicDepthMemoryRouter: mezcla por activo sobre [h_raw, mem_fast, mem_med, mem_slow, loop_1..k] (lCKA lt 0.995)"]
        TOOL["CompactQuantToolAdapter: soft top-k=2/4 sobre 4 herramientas GPU (Neutralizer, Vol/Tail, Residualizer, FISTA)"]
        APEX["ApexSynthesisFamilyWrapper + WhitenedOrthoAlphaHead -> Predicción PRE"]
    end

    IN --> BIND
    BIND --> M1 & M2 & M3
    M1 & M2 & M3 --> AXIS1 & AXIS2
    AXIS1 & AXIS2 --> DIFF --> DYN --> TOOL --> APEX
    PI -.->|"Modula escrituras maduras en step_matured"| M1 & M2 & M3
```

### 9.2 Diagrama de Escritura y Lectura Holográfica Asociativa (`HRRModernHopfieldMemory`)

En [`src/mars_titan/models/mmarrs/hypergraph_hrr.py:104-390`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/hypergraph_hrr.py#L104-L390), `HRRModernHopfieldMemory` (usada en `HolographicBrain3L` y la genealogía `F2`/holográfica) implementa enlace circular `O(d log d)` vía FFT, compresión equivariante a `k_proto=4` prototipos de sesión (media de régimen + prototipos selectivos `M3` positivos/negativos por señal madura), tope sin sincronización `_rms_cap_val(max_rms=2.0)` y **escritura 100% atómica por sesión** sobre un búfer circular de `max_slots=512` ranuras más 4 trazas temporales superpuestas (`5d / 21d / 63d / 252d` con decaimientos `0.80, 0.95, 0.985, 0.996`).

```mermaid
flowchart LR
    subgraph WRITE["Escritura Atómica por Sesión: store(query, value, regime_key, sector_key, return_signal)"]
        W1["Validación Finita sin Sync: row_ok & ctx_ok -> batch_ok (bool en dispositivo)"]
        W2["Enlace Holográfico (_encode_key): circular_bind(q, regime_key) y circular_bind(..., sector_key) vía irfft(rfft(a)*rfft(b))"]
        W3["Tope RMS Escala-Invariante: _rms_cap_val(v, max_rms=2.0) seguro hasta +-1e20"]
        W4["Compresión de Prototipos (_compress_session_prototypes): 1 ancla media + prototipos M3 (+/- retorno) -> k_proto=4"]
        W5["Actualización 100% Atómica (torch.where sobre all_ok): si falla CUALQUIER ranura o traza, NADA muta"]
    end

    subgraph STATE["Estado Persistente (Auto-Sanado en _load_from_state_dict)"]
        SLOTS["Buffer Circular Hopfield: slot_keys [512, D], slot_vals [512, D], slot_filled [512], write_ptr"]
        TRACES["4 Trazas Superpuestas Multiescala: traces [4, D] (decays 0.80 / 0.95 / 0.985 / 0.996)"]
    end

    subgraph READ["Lectura Asociativa Causal: retrieve(query, regime_key, sector_key)"]
        R1["Codifica consulta q_enc = _encode_key(q, regime_key, sector_key)"]
        R2["Atención Modern Hopfield: softmax(beta * q_enc @ slot_keys^T) sobre slot_filled (beta=6.0) -> v_hop"]
        R3["Mezcla de Trazas Aprendible: trace_proj(sum_m w_m * traces[m]) (o circular_unbind)"]
        R4["Fusión Residual: out_proj(v_hop + v_traces) (identidad exacta cuando buffer está vacío)"]
    end

    W1 --> W2 --> W3 --> W4 --> W5
    W5 -->|"Escribe k_proto ranuras + avanza write_ptr"| SLOTS
    W5 -->|"EMA de prototipo medio"| TRACES
    SLOTS --> R2
    TRACES --> R3
    R1 --> R2 --> R4
    R3 --> R4
```

- **Evidencia cuantitativa verificada de `3MEM_M8_apex_synthesis` (`INDEX.md:42-43`):**
  - **`US__moderno` (`D=256, ep=6`):** `Rank IC = 0.06234 -> 0.05536`, `F1 = 0.4738 -> 0.5439`, `ECE = 0.12913 -> 0.00663`, **`SR1x = 8.78 -> 9.71`**.
  - **`CN__moderno` (`D=768, ep=6`):** `Rank IC = 0.05535 -> 0.05369`, `F1 = 0.4796 -> 0.5088`, `MCC = 0.0220 -> 0.0321`, `ECE = 0.14006 -> 0.00840`, **`SR1x = 4.46 -> 9.50`**.

---

## 10. Resumen Comparativo de Familias e Impacto No Financiero

| Familia / Modelo | Innovación arquitectónica central | Archivo fuente principal | Mejor `SR1x` POST (`INDEX.md`) | `ECE` POST | Mejora de sistema más allá del retorno |
|---|---|---|---:|---:|---|
| **Base `Titans-MAC` + `M0..M3`** | Separación memoria rápida `M_t` (sin etiquetas) vs banco episódico maduro `M0..M3` | `financial_session.py`, `write_scores.py` | — *(base Entregable 2)* | — | Garantía formal de `0` fuga temporal y paridad bit-a-bit `mac_online == M0(readout=None)`. |
| **`F1_apex_synthesis`** | `Titans-MAC` + 5 etapas `SSPG-RS` (`W7A` + `W8D` + `Yaad` + `InterLoop` + `SCRC`) | `apex_synthesis_sota.py` | **`+11.33` US / `+10.13` CN** (`4/4` universos `>= +9.71`) | `0.0058–0.0101` | Mayor estabilidad cross-universo y control de amplitud/liquidez sin colapsos. |
| **`F2_holonic_apex`** | 4 escalas de fase compleja `SO(2)` (Celdas -> Activos -> 24 Galaxias -> 2 Hemisferios -> Universo) | `holonic_multiscale_holographic_sota.py` | `+0.51` CN / `-0.51` US *(pre-parche `ep=6`)* | `0.0059–0.0065` | `O(N*M*P)` sin `cuSOLVER`; reveló el fallo crítico de `erank_collapse_guard` v1 (`best=6`). |
| **`F3_apex_synthesis`** | `MMARRSTitan` MoE + `DiffX` + `D3 mHC` + `MC-JEPA` + Escalera `S_17M..XL_4B` | `model.py`, `ladder.py`, `jobs.py` | **`+11.46` CN continuo / `+10.71` CN mod** | `0.0045–0.0072` | Escalabilidad controlada hasta `7.27B` FP32 y `max_loops=1` respetando `total_loops <= 3`. |
| **`F4_apex_synthesis`** | `TitansCognitiveCore` + `Arsenal-32` + `CausalFisherMetricTransport` FP64 polar-sign + `exclude_f4` | `riemannian_gauge_alpha_sota.py`, `massive_tool_arsenal_32_sota.py` | `+4.54` US / `+0.79` CN *(pre-parche `ep=6`)* | `0.0061–0.0079` | Proyección PSD exacta en 53 bits con `0` `cuSOLVER` y enrutamiento libre de aplastamiento AGC. |
| **`F5_apex_synthesis`** | 5 Pilares Agénticos + `Verified TTC Gate` (`S=5` + `T6`) + `_align_prev_by_ids` | `mars_titan_f5_apex_agentic.py` | **`+12.60` CN / `+10.52` US** *(récord)* | `0.0070–0.0077` | Eliminación de desalineación ante IPOs/delistings con `0` syncs y veto contrafactual pre-trade. |
| **`MARS_TITAN_OMNI_5FAM_APEX`** | 4 ramas ortogonales aisladas (F2 compleja separada de F3 real) + fusión Birkhoff `mHC` | `omni_5family_grand_synthesis_sota.py` | `+9.42` CN / `+7.73` US | `0.0071–0.0077` | Máximo `Rank IC` entre las 5 familias (`0.07143` PRE / `0.06671` POST en `CN__moderno`). |
| **`3MEM_M8_apex_synthesis`** | `CausalThreeMemoryBank` 3 escalas (Fast/Med/Slow) + Givens `FHRR` + `solve_ex` batched | `mars_titan_3mem_sota.py`, `hypergraph_hrr.py` | `+9.71` US / `+9.50` CN | `0.0066–0.0084` | Memoria multiescala `0` syncs segura en universos irregulares (`N=0/1`, `NaN`, IPOs) y escritura atómica HRR. |

---

## 11. Verificación del Lector y No Resuelto / Incertidumbre

- **Comprobación de flujos (Reader Check):**
  - *¿Por qué `F2_holonic_apex` y `F4_apex_synthesis` muestran `SR1x` más bajo en el archivo histórico de 30 modelos?* Ambos terminaron abruptamente en `ep=6` bajo la política v1 de `erank_collapse_guard` (con `F2` US en `best=6` y `F4` en `best=1` aún en fase temprana de adaptación); sus reentrenamientos completos con la política v2 (`aba58f7b`) están fuera de ese archivo histórico inicial.
  - *¿Existe colisión entre la geometría de fase compleja de `F2` y el blanqueo Fisher de `F3` en `OMNI_5FAM_APEX`?* No: `MarsTitanOmni5FamilyApex` mantiene ambas ramas estrictamente en paralelo y solo fusiona sus salidas en el agregador Birkhoff `mHC`.
- **No resuelto / Incertidumbre:**
  - En la tabla de 30 ejecuciones archivadas (`INDEX.md`), `F2_holonic_apex`, `F4_apex_synthesis`, `F5_apex_synthesis`, `3MEM_M8_apex_synthesis` y `MARS_TITAN_OMNI_5FAM_APEX` disponen de ejecuciones archivadas en los universos `moderno` (`CN__moderno` y `US__moderno`), mientras que la cobertura completa `4/4` (`moderno` + `continuo` en ambos mercados) está completa para `F1_apex_synthesis`, `V12_5_SYMPLECTIC_FISHER_MCJEPA` y `V12_6_DUALPATH` (y `3/4` para `F3_apex_synthesis` y `V12_7_DFL_PARETO_APEX`).
  - La línea experimental metacognitiva (`F6` / `consciousness_predictive_brain_sota.py`) existe en el código pero queda deliberadamente fuera del alcance oficial del TFM y no forma parte de los modelos archivados de Entregable 3.

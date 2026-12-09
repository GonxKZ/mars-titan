# Memoria Científica Cruzada — Síntesis Auditada de la Campaña `agy2` (`Carbon Swarm`) sobre `MARS-TITAN / MMARRS-TITAN`

**Fecha de consolidación:** 25 de noviembre de 2026  
**Propósito:** Consolidar con rigor de defensa de tesis doctoral (TFM) los resultados empíricos verificados en disco de la campaña paralela `agy2` (`Carbon Swarm`, ejecutada en sandbox aislado `/tmp/carbon_mmarrs_sandbox` con cero mutaciones al repositorio activo), documentando: (1) métricas exactas trazables a disco, (2) ganadores auditados, corregidos y absorbidos en `src/mars_titan/`, (3) candidatos honestamente falsificados o cuarentenados con su causa raíz exacta, y (4) hallazgos ortogonales reservados para la síntesis final de Fase 6 y el despliegue `2000–2023` en **RTX PRO 6000 (`sm_120`, `96 GB`, `2.000 CCU`)**.

**Artefactos en disco auditados (100 % trazabilidad, `0` números estimados):**
- Memoria e informes `agy2`: `scratch/carbon_swarm/CARBON_RESEARCH_MEMORY.md`, `scratch/carbon_swarm/CARBON_SOTA_REPORT.md`, `scratch/carbon_swarm/CARBON_RL_REPORT.md`, `scratch/carbon_swarm/notes/10_domain_skills_granular_audit.md`.
- Ledgers y resúmenes JSON/JSONL.GZ: `scratch/carbon_swarm/carbon_experiments.jsonl.gz`, `scratch/carbon_swarm/results/paired_ablation_summary.json` (`61` corridas Carbon, `48` contrastes pareados), `scratch/carbon_swarm/results/multimodal_ablation_experiments.jsonl.gz` (`72` corridas: `US_2013`, `CN_2013`, `US_2015`), `scratch/carbon_swarm/results/kernel_benchmarks_summary.json`, `scratch/carbon_swarm/carbon_rl_experiments.jsonl.gz` (`106` registros) + `scratch/carbon_swarm/results/rl_lifecycle_summary.json`, y `scratch/carbon_swarm/results/multidecade_scaling_summary.json` + `multidecade_scaling_experiments.jsonl.gz` (`8` registros).
- Invariantes verificados en el 100 % de las trazas: sello temporal `< 2024-01-01` (`epoch_day < 19723`, `max_session_date = 2023-12-29`), separación estricta `US` vs `CN` (**FM-8**, `T+1` + `10 bps` *stamp duty* en CN), `strict FP32` IEEE por defecto, universo completo `max_assets = None` (`O(N)` verificado hasta `N = 5.600` y `asset_id <= 27.495`), `5` modalidades activas y `0 %` neurociencia en `F2`, `F3`, `F4`, kernels y RL.

---

## 1. Descubrimientos Empíricos Verificados de `agy2` (Trazas Exactas en Disco)

### 1.1 Bloque DL Arquitectónico y Transversal (`paired_ablation_summary.json` & `carbon_experiments.jsonl.gz`)

Evaluación pareada por sesión con errores estándar Newey–West HAC (`lag=5`) y ajuste Benjamini–Hochberg (`q_BH` sobre `48` contrastes) en `US_2013` (`tr=80/val=120/cal=61/eval=251`, $N \approx 2{,}550$, `592` ensayos acumulados US, CSCV `PBO = 0,0000`) y `CN_2013` (`tr=120/val=118/cal=60/eval=237`, $N \approx 609$, `317` ensayos acumulados CN, CSCV `PBO = 0,0000`; **`909` ensayos globales**):

| Familia / Eje | Modelo / Variante `agy2` | `US_2013` (`val / OOS [Δ, t_NW, q_BH] / SR1x / SR2x`) | `CN_2013` (`val / OOS [Δ, t_NW, q_BH] / SR1x / SR2x`) | Veredicto `agy2` |
| :--- | :--- | :--- | :--- | :---: |
| **F1** (`base US +0,05740, SR +6,55`; `CN +0,06466, SR +4,95`) | `f1_carbon_full_sota` *(Woodbury + Householder `n_p=3` + Whitened Trunk + Equiv. Quantile)* | `+0,0570 / +0,06178 (+438 bps, t=+6,52, q=0,000) / +8,96 / +7,31` (`CRPS 0,00710`, `+397 bps` vs mem. congelada) | `+0,0623 / +0,06588 (+122 bps, t=+1,33, q=0,223) / +4,69` | **KEEP (US)** / **COND. (CN)** |
| **F1** | `f1_carbon_whitened_ortho_head` *(Whitened Trunk sin `tanh` + OrthoEnsemble `K=8`)* | `OOS +0,06075 (+335 bps, t=+5,30, q=0,000) / +8,30` (`net1 t=+5,71`) | `+0,0632 / +0,06768 (+302 bps, t=+2,65, q=0,0148) / +4,56` | **KEEP (US + CN)** |
| **F2** *(0 % neuro; `base US +0,05940, SR +7,89`; `CN +0,06046, SR +4,23`)* | `f2_carbon_ghrr_spectral_k1` *(`U(2)` GHRR 0-FFT + Coherencia Espectral, `K=1`)* | `+0,0578 / +0,06385 (+445 bps, t=+3,76, q=0,00056) / +9,99` (`VRAM 407 vs 1096 MB = 2,7×` menos) | `+0,0619 / +0,06915 (+869 bps, t=+3,71, q=0,00066) / +4,52` | **KEEP (Campeón F2)** |
| **F2** *(0 % neuro)* | `f2_carbon_clifford_moe_k1` *(`Spin(4)` Rotor MoE bivectorial `u ∧ v`, `K=1`)* | `OOS +0,06284 (+344 bps, t=+2,66, q=0,0148) / +10,04` *(líder SR1x F2 US)* | **`+0,0625`** *(líder val CN)* `/ +0,06906 (+860 bps, t=+3,89, q=0,00037) / +4,44` | **KEEP** |
| **F2** *(0 % neuro)* | `f2_carbon_resonator_k3` *(Resonador `K=3` sin MoE; `lCKA 0,9989 -> 0,9511`)* | **`+0,0583`** *(líder val US)* `/ +0,06206 / +9,76` (`CRPS 0,00702`) | `OOS +0,06512 (+466 bps, t=+2,12, q=0,049)` (`lCKA 0,9710`) | **KEEP (aislado)** |
| **F3** (`base US +0,06330, SR +9,51`; `CN +0,06326, SR +5,21`) | `f3_carbon_moe_only` *(`SigmoidLossFreeFactorMoE`, `K=1`, `384 vs 1892 MB = 4,9×` menos VRAM)* | `+0,0614 / +0,06627 (+297 bps, t=+2,48, q=0,022) / +8,99 / +7,18` (`pureIC +0,0548`) | `+0,05310 (-1.016 bps, t=-2,84)` *(falsificado en CN)* | **KEEP (US)** / **REJECT (CN)** |
| **F3** | `f3_carbon_loop_predictor_corrector` *(PC `K=3` + Deflación NS `r=6`, `lCKA 0,757`)* | `+0,04383 (-1.947 bps, t=-8,18, q=0,000)` *(falsificado en US)* | **`+0,0668 / +0,07425 (+1.099 bps!!, t=+4,16, q=0,00014) / +6,40 / +3,09`** (`224 MB`) | **KEEP (CN)** / **REJECT (US)** |
| **F4** *(0 % neuro; `base US +0,06597, SR +8,00`; `CN +0,04841, SR +2,68, SR2x -1,61`)* | `f4_carbon_full_v3` *(`T11–T14` + `GRPO-LOTO` + `K=3`, `lCKA 0,9618`)* | **`+0,0697 / +0,07308 (+711 bps, t=+4,31, q=0,00007) / +12,01 / +10,23`** (`CRPS 0,00673`, `DSR_emp 0,963`) | `+0,06774 (+1.933 bps, t=+4,69, q=0,000) / +4,68 / +2,01` | **KEEP (Global)** |
| **F4** *(0 % neuro)* | `f4_carbon_new_tools_only_uniform` / `f4_carbon_grpo_router_base_tools` | Uniform: `+0,0729 / +0,07090 (+493 bps) / +12,24 / +10,54`; Base+GRPO: `-1.518 bps` *(REJECT US)* | Base+GRPO: **`+0,0681 / +0,07052 (+2.211 bps!!, t=+6,67, q=0,000) / +5,31`** (`158 MB`) | **KEEP (Uniform US+CN / Base+GRPO CN)** |
| **Transversal** *(sobre `f1_champ_v2`)* | `tv_cautious_orthograd_soup` *(`C-ScheduleFree + OrthoGrad + FisherSoup`)* | **`+0,0609 / +0,06364 (+624 bps, t=+3,37, q=0,0018) / +13,42 / +12,29`** (`+6,87` SR1x) | `-137 bps` (`p=0,243`, neutro IC; `SR2x +1,53 -> +1,88`) | **KEEP (US)** / **COND. (CN)** |
| **Transversal** | `tv_denoise_12sig` *(12 señales causales + James-Stein)* | `OOS +0,06214 (+474 bps, t=+4,10, q=0,00019)` (`SR1x` crudo `4,84`, requiere Fase 2) | `-557 bps (t=-3,63, q=0,00082)` *(falsificado CN)* | **COND. (US)** / **REJECT (CN)** |

### 1.2 Bloque Multimodalidad Extrema (`JEPA + Dustbin Sinkhorn OT + HyperFiLM`, `72/72` corridas en disco)

Extraído directamente de `scratch/carbon_swarm/results/multimodal_ablation_experiments.jsonl.gz` (`72` corridas completadas en `US_2013`, `CN_2013` y `US_2015` — ampliando las `24` corridas iniciales de `CARBON_RESEARCH_MEMORY.md`):

- **`US_2013` (`24` corridas):**
  - **`F4` (`s42`):** `mm_jepa_sinkhorn_hyperfilm_full` establece el techo individual `agy2` en US: **`val +0,0741 / OOS +0,0772`** (`+262 bps` vs `naive +0,0746`, `+116 bps` vs `drop100 +0,0761`, `SR1x/2x +18,39 / +16,25`, `drop_50% +0,0782`, `drop_100% +0,0791`, `CKA = 0,9976`, `10-sigma +0,0775` con masa `dustbin 0,237 -> 0,287`).
  - **`F2`:** `mm_sinkhorn_only` (`s42`) sube de `naive +0,0622` (2 semillas) a **`+0,0685`** (`SR1x +10,50`, `drop_50% +0,0696`, `drop_100% +0,0706`, `CKA = 0,9991`, `dustbin 0,323 -> 0,379`); `full` (`2` semillas) alcanza `+0,0672 (d50 +0,0682, d100 +0,0691, CKA 0,9993)`.
  - **`F1` / `F3` (`CONDITIONAL`):** `F1 full` empata a `naive` en limpio (`+0,0624` vs `+0,0624`, `2` semillas) pero eleva `drop_100%` (`+0,0607 -> +0,0648`, `CKA 0,7588 -> 0,9991`) mientras el placebo colapsa (`+0,0544`); `F3 full` (`+0,0653`) cede ligeramente en limpio frente a `naive` (`+0,0663`) manteniendo `CKA = 0,9993`.
- **`CN_2013` (`24` corridas, recién extraídas de disco):**
  - **`F2`:** `mm_sinkhorn_only` (`+0,0630, SR1x +4,55, CKA 0,9995`) y `mm_jepa_only` (`+0,0627`) baten a `naive` (`+0,0611, SR1x +3,35`) y `drop100` (`+0,0613`, que cae en U a `+0,0566` en `d50`). *(Nota honesta: `F2 placebo` alcanzó `+0,0675` en 1 semilla `s42`, exigiendo confirmación multi-semilla).*
  - **`F1`:** `mm_jepa_only` lidera limpio (`+0,0625, SR1x +4,01, CKA 0,9994` vs `naive +0,0590`); `full` empata (`+0,0589`) con `CKA = 0,9997`.
  - **`F3`:** `full` lidera tanto IC como Sharpe (`+0,0436, SR1x +3,09` vs `naive +0,0421 / +2,49` y `drop100 +0,0400 / d50 +0,0292`).
  - **`F4`:** `full` mejora a `naive` (`+0,0525` vs `+0,0477`, `CKA 0,9995`), pero `drop100` (`+0,0570`) supera a ambos en IC bruto (aunque `full` mejora `SR1x +2,76` vs `+2,37`).
- **`US_2015` volátil (`24` corridas, recién extraídas de disco):**
  - **`F2`:** `mm_sinkhorn_only` (`+0,0253, SR1x +2,92, CKA 0,9994`) y `mm_jepa_only` (`+0,0249`) baten a `naive` (`+0,0241`) y `drop100` (`+0,0232`).
  - **`F3`:** `full` lidera (`+0,0250, SR1x +3,11, CKA 0,9994` vs `naive +0,0233 / +2,57`).
  - **`F4`:** `full` rescata `naive` en `+54 bps` y **`+1,88` Sharpe** (`+0,0186 / SR +0,53 / SR2x -5,38 -> +0,0240 / SR +2,41 / SR2x -0,21`, `CKA 0,9989`), empatando en IC con `drop100` (`+0,0245`) pero superándolo en `SR1x/2x`.
  - **`F1`:** neutro en limpio (`+0,0225` `sinkhorn` / `naive`), con `CKA = 0,9991–0,9996`.

### 1.3 Kernels Blackwell `strict FP32` (`kernel_benchmarks_summary.json`, `NVIDIA GB10 sm_121`)

- **`k1_assoc_delta_scan`** (Neumaier compensado FP32): `T=16`: **`386,5×` fwd / `29,1×` fwbw** (`0,028 / 1,439 ms`, `fwd_err = 9,54e-7`, `bwd_err = 5,72e-6 < 1e-5`, HVP `PASS` `2,44e-4`); `T=64`: **`91,0×` fwd / `33,7×` fwbw** (`0,621 / 5,757 ms`, `bwd_err = 7,63e-6 < 1e-5`).
- **`k3_xsec_robust_loss`** (Sterbenz max-shift + Neumaier): `N=609..5.600, H=6`: **`50,3×–59,7×` fwd / `4,22×–6,13×` fwbw** (`0,059–0,071 ms` fwd, `1,009–1,703 ms` fwbw), `fwd_err <= 7,15e-7`, **`bwd_err <= 5,82e-10`**, HVP `5,82e-11` (`PASS` total).
- **`k2_unitary_rotor`** (`N=609..5.600, D=128..256`): tras eliminar la carrera inter-warp inicial (`113,75`), logra `47×–522×` fwd / `17,2×–20,4×` fwbw (`fwd_err <= 1,43e-6`), pero el `bwd_max_abs_err` en `FP32` plano sobre suma sin normalizar (`3,05e-5` a `2,44e-4`) quedó en `CONDITIONAL` hasta migrar la reducción `dim=0` a `FP64` (parcheado en código en `#114`, pendiente re-medición GPU).
- **Prueba cuantitativa de supremacía `strict FP32` (`N=5.600, 5 modalidades [133d], D=256, H=6`):** `strict FP32` = `14,69 ms`, `471,5 MB` VRAM, **`fwd_err = 1,04e-6`**; `TF32` = `13,22 ms` (`1,11×`), **`err = 1,82e-3` (`1.741×` peor)**; `BF16` = `11,11 ms` (`1,32×`), `439,6 MB`, **`err = 1,72e-2` (`16.494×` peor)**.

### 1.4 RL Frontier Ortogonal y Ciclo de Vida Mandato A (`rl_lifecycle_summary.json`, `106` registros, `seeds=42,43,44`)

- **Ganadores RL (`post_proj_violation_rate = 0,0000` en `99/99` corridas, `proxy_never_exceeds_net = True`, `zsync = True`, `O(N)` verificado en `N = 5.500` con ratio `4×` de solo `1,21×–1,83×` y `<= 982 MB` VRAM):**
  - **`RectifiedFlowPortfolioPolicy` (`OT-CFM + Flow Q-Learning`):** #1 absoluto en **`CN_2013`** (`SR1x +2,38 ± 0,18`, `95% CI [+0,34, +4,71]`, **`SR2x +2,05`**, `t_NW vs PPO = +4,26`, `TO 0,040`), #1 en estrés **`US_2015`** (`SR1x +3,53 ± 0,26`, **`SR2x +2,77`**), #1 RL en **Zero-Shot `US_2013 -> US_2015`** (`SR1x +3,07`, **`SR2x +2,70`**), y #1 `SR2x` acoplado a `.npz` 4-familias US (`SR1x +9,87, SR2x +9,36, MaxDD 0,16 %`).
  - **`VerifiableSimPOTrajectoryAgent` (`SimPO + CPL` sin referencia):** #1 RL acoplado a `.npz` 4-familias US (`SR1x +10,07 ± 0,52`, `SR2x +9,14`, **`MaxDD 0,04 %`**) y #1 `SR2x` en `.npz` 4-familias CN (`SR1x +4,23`, **`SR2x +3,48`**, `MaxDD 0,80 %`); #1 Calmar en `US_2015` (`+11,76`).
- **Mecanismo anti-olvido `OGP + EWC` (`US_2013 -> adaptar US_2015 -> re-test US_2013`, 3 semillas):** deriva de retención de solo **`|\Delta SR| = 0,002–0,013`** (media `0,0077`) frente a **`0,745–0,918`** en SGD ingenuo (**`~110×` menor olvido catastrófico**).
- **Ciclo de Vida Mandato A (`LearnThenTest` + `Pareto 6D`):**
  - `LearnThenTestSelectiveAbstention` (`Waudby-Smith & Ramdas`, `Fixed-Sequence FWER` $\delta=0,05$): **`ltt_certified = True`** en `US_2013` (`p = 0,0179`, `UCB = 0,3206`) y `CN_2013` (`p = 0,0267`, `UCB = 0,3313`); colapsa **`ECE` en `-93,8 %` US (`0,4259 -> 0,0264`) y `-97,4 %` CN (`0,3891 -> 0,0101`)**, mejora `AURC` frente a azar (`0,0825 vs 0,0989` US; `0,1123 vs 0,1221` CN), eleva `active RankIC` (`+0,0658 -> +0,0789` US; `+0,0722 -> +0,0796` CN), resiste choques `Cauchy 8σ` sin oráculo (`SR1x +6,59` US / `+3,53` CN), y ante deriva extrema limita `MaxDD <= 0,11 %` (US) / `0,28 %` (CN).
  - `MultiObjectiveParetoHyperSearch` (6D `qEHVI/ParEGO`): en `US_2013` eleva el stack 4-familias a **`OOS SR1x = +12,69, Sortino +40,61, Calmar +80,57, MaxDD 0,38 %, RankIC +0,0692`** (`0` acantilados).

### 1.5 Streaming Multidécada `O(1)`, `muP` (`D=128..512`) y Auditoría de 30 Skills (`multidecade_scaling_summary.json` & `notes/10_domain_skills_granular_audit.md`)

- **Streaming CPU `O(1)` (`< 2024-01-01`):** `US 2000–2023` (`6.037` ses. $\times$ `4.213` act.) -> `792,8 KB` de estado, `peak_rss = 1,773 GB < 4,0 GB`, `causality_max_abs_diff = 0,0`, `0` NaNs en `50/90/100 %`; `CN 2006–2023` (`4.372` ses. $\times$ `810` act.) -> `163,3 KB`, `1,773 GB` RSS, `diff = 0,0`.
- **Comprobación de coordenadas `muP` (`D ∈ {128, 256, 384, 512}`, `L=3, E=12`):** `PASS` en `4/4` familias (`ratio <= 1,41 <= 2,0`). Primer par GPU `US tr=160` en `F3` (`multidecade_scaling_experiments.jsonl.gz`): `D2_base` (`OOS +0,0537, SR1x +4,52`) -> `D2_mdstream` (**`OOS +0,0671, SR1x +10,63`**).
- **Auditoría forense `rigor-verifier` (`30/30` skills, `notes/10_domain_skills_granular_audit.md`):** Detectó y cerró `D1–D3` (DSR acumulativo + CSCV `np.array_split` sin truncado de cola), `K1–K4` (reducción `FP64` en `k2`, eliminación de `torch.tensor` runtime, autotune + formas primas/no contiguas), `P1–P3` (`side="left"` PIT `+1d`, puerta pre-fit ADF+KPSS, `purge >= 63d + embargo >= 13d`), `A1–A5` (`router_z_loss`, `solve_ex/cholesky_ex`, `max_asset_table >= 32.768`) y `H1–H7`.

---

## 2. Ganadores de `agy2` Independientemente Auditados, Corregidos y Absorbidos en `src/mars_titan/`

Ningún artefacto de `agy2` se fusionó a ciegas: cada pieza fue sometida a auditoría adversaria independiente (`#452`, `#462`, `#475`, `#487`, `#491`) y re-verificada con `pytest`, `ruff`, `audit_zero_host_syncs == 0` y `TorchDispatchMode`:

| Módulo en Producción (`src/mars_titan/`) | Piezas Absorbidas desde `agy2` | Correcciones / Endurecimiento Aplicados en Nuestra Auditoría | Verificación Independiente |
| :--- | :--- | :--- | :--- |
| [`carbon_verified_winners.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/carbon_verified_winners.py) | `WhitenedOrthoAlphaHead`, `CautiousOrthoGradOptimizerWrapper`, `FisherWeightedModelSoup`, `GHRRSpectralMixAdapter`, `CliffordRotorMoEAdapter` (`k=1`), `SigmoidLossFreeFactorMoE`, `CognitiveToolsV3Expansion` (`T11–T14 + GRPO-LOTO`) | (1) `CautiousOrthoGrad.from_mup` corrigiendo el bug Mode-A (`20/40` params inelegibles en F1/M8) + `wd=0` en `readout/routers/embeddings/ortho_r/ortho_s` + `betas=(0.9,0.95), eps=1e-10`; (2) cableado de `update_matured_advantage_prior()` vivo en `F4` `train()` (`delta_L1=0,272–0,275`, `eval=0,0`); (3) `router_z_loss` acumulado y propagado al gradiente de `F3` + despacho disperso `E >= 8` (`parity 7,45e-9`); (4) autograd analítico puro en `GHRR/Clifford` (sin `k2` Triton defectuoso). | **`15/15 pytest`**, `ruff 0`, `0` host-syncs (`#475` GREEN) |
| [`blackwell_fp32_kernels_v2.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py) | Kernels estrictos `FP32`: `k1_assoc_delta_scan` (`29,1–33,7×`), `k2_unitary_rotor` (`17,2–20,4×`), `k3_xsec_robust_loss` (`4,22–6,13×`) | (1) `#452` P1: slot ficticio OOB `[cap+1]` en `k1` evitando sobreescribir `asset_id=0`; (2) `#452` P1/P2: máscara `l_fin/weights>0` anti-fuga NaN y eliminación de `torch.tensor()` runtime en `k2`; (3) `#464/#475`: reducción Split-N **`192 CTAs` (`sm_120`) / `96 CTAs` (`sm_121`)** en `k3` (`3,2 % -> 100 %` ocupación SM), `ptxas-blackwell`: `36–44` regs FP32, **`0` spills, `0` `atom.`**, FP64 `gradcheck` + `gradgradcheck`. | **`ruff 0`, `0` syncs, `0` spills**, `pytest` GREEN (`#475`) |
| [`wave6_rl_innovations_sota.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/wave6_rl_innovations_sota.py) | Conceptos `RectifiedFlow (OT-CFM)` y `OrthogonalGradientProjector (OGP)` | Reimplementación `0`-sync nativa integrada con `VectorizedMarketSandboxEnv` (7 escenarios de estrés), 6 herramientas de mercado (`T1–T6`), `AdversarialRegimeCurriculum` (`scatter_` `0`-sync) y `EpistemicConformalRLMetaRouter`. Corregida sobrescritura del búfer circular de `OGP` (`rank == max_rank`, omitiendo slot evictado `j == _slot`) y guarda `g ∈ span(U)` (`post_orth_residual = 0,0`). | **`9/9 pytest`**, `0` live syncs (`TorchDispatchMode`), `0,00e+00` lookahead (`#487` GREEN) |

---

## 3. Candidatos de `agy2` Honestamente Falsificados o Cuarentenados (Registro Anti-Regresión)

| Candidato `agy2` | Evidencia Empírica / Forense | Causa Raíz Exacta | Decisión |
| :--- | :--- | :--- | :---: |
| **`f1_carbon_woodbury_delta` (aislado)** | `US -681 bps (t_NW=-6,76, SR1x +6,55 -> +2,01)`; `CN -165 bps` | Precondicionar por $P_R \approx (\Lambda + U U^\top)^{-1}$ sin blanqueado espectral previo amplifica direcciones colineales de ruido microestructural. | **REJECT aislado** |
| **`f3_carbon_loop_predictor_corrector` (`r=6`) en US** | `US -1.947 bps (t_NW=-8,18)` *(frente a `+1.099 bps` en CN)* | Deflacionar los top-`6` modos singulares en cada paso destruye prima factorial genuina mid-cap/estilo en US (`N~2.500`), aunque purgue crowding común en CN (`N~609`). | **QUARANTINE US** (`FM-8`: solo CN / `r=0..2` US) |
| **`f3_carbon_full_loop_moe_cf_critic` & `f2_full_resonator_rotor_moe`** | F3 full: `US -2.096 bps`, `CN -1.131 bps` (`< placebo`); F2 full `<= uniform/placebo` | Sobreamortiguación de dispersión `alpha` + dilución de crédito del router al apilar MoE dentro de `K=3` bucles en ventanas cortas. | **REJECT** |
| **`f4_carbon_new_tools_soft_no_grpo`** | `US -290 bps` vs base (`-783` vs uniform); `CN -882` vs uniform | Un router suave sin ventaja contrafactual `GRPO-LOTO` sobreajusta el banco ampliado de herramientas. | **REJECT** |
| **`tv_jepa_sigreg` & `tv_ortho_vrex_loss` (ventanas cortas)** | `US -1.262 bps (t=-15,18)` y `-643 bps (t=-7,82)` en `tr=80` | Pre-entrenar invarianza temporal/V-REx en `80` sesiones desplaza el tronco lejos de la señal supervisada `1d`. | **REJECT `< 200` ses.** *(COND. solo `2000–2022`)* |
| **`tv_denoise_12sig` en CN** | `CN -557 bps (t=-3,63)` *(frente a `+474 bps` en US)* | Los límites diarios `±10 %` de A-shares sesgan derivadas Savitzky-Golay `15–45d` e innovaciones de Kalman. | **REJECT CN** |
| **`CUDAGraphStaticStepRunner`** | Inicialmente `parity_ok=False (fwd_err=0,0107)`; corregido en `#38` a `0,0`, pero **cuarentenado en `#452`** | Sensibilidad estructural ante universos reales con $N_t$ variable por sesión (IPOs/delistings) y riesgo de captura silenciosa fuera de forma estática. | **QUARANTINED (`#452`)** |
| **`k2_unitary_rotor` backward original (`FP32` plano)** | Carrera inicial `113,75` FP32 / `312,0` BF16; tras `#38`, aún `3,05e-5..2,44e-4 > 1e-5` | Acumulación `FP32` sin normalizar sobre $N \in [609, 5600]$ filas en `d_rotor`/`d_gamma` (parche `FP64` en `#114` pendiente de re-medición GPU). | **CONDITIONAL** *(bloqueado `< 1e-5`)* |
| **`HierarchicalOptionsPortfolioAgent` & `AdversarialMaximinStressRLAgent`** | Hier: `SR=0,00` (`100 %` cash); Adv: `SR2x -2,00 CN / -3,78 US15`, ambos `zsync=False` | `deliberation_cost=150 bps` ($30\times$ retorno diario) en Hier; sobre-rotación minimax (`TO 0,30–0,52`) en Adv; `torch.linalg.solve/cholesky` syncs `cuSOLVER`. | **REJECT** |
| **`ContinualContextMetaRLAgent` (política base) & `Pareto 6D` CN sin suelo** | MetaRL: `US SR1x=-8,62, MDD=17,9 %`; Pareto CN: `SR1x=+1,67, DSR≈0` | MetaRL optimiza `-net_ret.mean()` sin inercia de rotación (solo el mecanismo `OGP` es `KEEP`); Pareto CN sin `min_coverage >= 0,50` sobre-abtiene. | **REJECT política** *(OGP: KEEP)* |

---

## 4. Hallazgos Ortogonales de `agy2` Reservados para la Síntesis Final Fase 6 / RTX PRO 6000

1. **`UnbalancedSinkhornModalCoupler (Dustbin OT)` + `CrossModalMaskedLatentJEPA` + `LowRankOrthogonalHyperFiLM`:** Especialmente atractivo en `F2` (`US/CN/US15`) y `F4` (`US +0,0772, SR1x +18,39`, `US15 +54 bps`), candidato directo para contraste controlado frente a `MM1/MM2/MM3` sobre las 5 familias (`F1–F5`) en histórico completo `2000–2023`.
2. **`LearnThenTestSelectiveAbstention` (`Waudby-Smith & Ramdas` Fixed-Sequence FWER) & `VerifiableSimPOTrajectoryAgent`:** Candidatos de alta complementariedad para la capa de post-entrenamiento/ejecución en Fase 6 junto a `Stage-2 F7-b + Mondrian PID + Venn-Abers` y `Wave-6B EpistemicConformalRLMetaRouter` (`RectifiedFlow + OGP`), aportando garantías finito-muestrales sobre cobertura de riesgo y reducción de `ECE` (`-94 %/-97 %`).
3. **`f3_carbon_loop_predictor_corrector` específico de mercado CN (`FM-8`) y `CS-JEPA` exclusivamente multidécada (`6.037` sesiones):** Ambas hipótesis demostraron fracaso en el dominio opuesto (`US` para `r=6`; `tr=80` para `CS-JEPA`), por lo que solo se reevaluarán estrictamente dentro de su dominio válido (`CN` para `PC`; `2000–2022` en RTX PRO 6000 para `CS-JEPA`).
4. **Colas `agy2` aún en curso (`run_carbon_f5_apex_lab.py` y escalado multidécada GPU):** Se integrarán únicamente cuando sus trazas `.jsonl.gz` y verificaciones adversarias estén completas y selladas en disco (`< 2024-01-01`).


---

## 5. Actualización Final de Escalado Multidécada `agy2` (`58` filas, `multidecade_scaling_experiments.jsonl.gz`)

*(Consolidación final sobre la traza sellada `< 2024-01-01` de `58` registros en `scratch/carbon_swarm/results/multidecade_scaling_experiments.jsonl.gz`; `0` NaNs, `strict FP32`, FM-8 US vs CN estrictamente separados):*

- **`F3 (mmarrs_titan)` — Ley de Capacidad `muP` (`L=2, E=12`):** Barrido de `23` corridas en `US` y `17` corridas en `CN` confirmando transferencia `muP` estable:
  - **`US` (`n_tr=160`):** techo **`val +0,082581 / OOS +0,079326`**, `SR1x +11,93–+12,83`, `SR2x +6,73–+8,42` (y en `n_tr=80`: `OOS +0,076835, SR1x +16,6309, SR2x +12,2147`).
  - **`CN` (`n_tr=240`, timbre `10 bps`):** techo **`val +0,075292 / OOS +0,076670`**, `SR1x +4,50–+5,14`.
- **Comparativa Transversal de 4 Familias Multidécada (`US n_tr=160` & `CN n_tr=240`):**
  - **`US` (`n_tr=160`):** `F1` (`OOS +0,07048, SR1x +10,71, SR2x +7,08`), `F2` (`OOS +0,06959, SR1x +12,36, SR2x +8,35`), `F3` (**`OOS +0,07933, SR1x +12,83, SR2x +8,42`**), `F4` (`OOS +0,07431, SR1x +13,70, SR2x +8,99`).
  - **`CN` (`n_tr=240`):** `F1` (`OOS +0,08674, SR1x +8,08, SR2x +1,98`), `F2` (**`val +0,09270, OOS +0,09638, SR1x +7,78, SR2x +0,69`**), `F3` (`OOS +0,07667, SR1x +5,14`), `F4` (`OOS +0,08856, SR1x +7,53, SR2x +0,28`).
- **Prueba Empírica de No Estacionariedad en 24 Años Sin Ponderación por Recencia:** Entrenar todos los años (`2000–2022`) con peso uniforme diluye los regímenes estructurales recientes; integrar `recency_half_life ∈ {None, 1260, 756}` días hábiles en `scripts/full_dataset_autosize_hpo_fp32.py` y `docs/research/rtx_pro_6000_champions_manifest.json.gz` resuelve la no estacionariedad sin perder cobertura de crisis (`2008/2015/2020/2022`).


---

## 6. Campañas Nocturna y Vespertina `agy2` (2026-11-25 16:12): `F5 Apex` (`56` corridas), `RL Wave-2` (`552` corridas) y `Wave-2 Frontier` (`42` corridas EN CURSO)

*(Auditoría directa sobre las trazas en disco `scratch/carbon_swarm/results/f5_apex_experiments.jsonl.gz`, `rl_wave2_frontier_experiments.jsonl.gz` y `wave2_frontier_experiments.jsonl.gz`; sello `< 2024-01-01`, `strict FP32`, `0` NaNs.)*

### 6.1 Benchmark Independiente `F5 Apex` (`56` corridas, `US_2013`, `US_2015`, `CN_2013`)

- **`US_2015` (estrés fuera de muestra, `3` semillas):** `f5_apex_full` domina a las 4 familias campeonas (`F1..F4`): `oosIC = +0,03281` (**+12 % a +18 %**), `SR1x = +4,73` (**+91 % a +431 %**), `SR2x = +3,78` (único positivo frente a `-0,16..-3,21`) y `MaxDD = 1,05 %` (**-38 % a -50 % menos caída**).
- **`CN_2013` (`3` semillas, timbre `10 bps`):** `f5_apex_full` encabeza la rentabilidad ajustada al riesgo (`SR1x = +4,28`, **+21 % a +212 %** sobre `F1..F4`), es el único brazo con `SR2x` positivo (`+0,73`) y registra el menor `MaxDD` (`1,23 %`, **-6 % a -53 %**).
- **Falsificación honesta (`US_2013` calmado):** el *Test-Time Computing* agresivo del prototipo paralelo `agy2` degradó `f5_apex_full` (`oosIC +0,02014, SR1x +3,98`) mientras que **`f5_apex_no_ttc`** obtuvo **`oosIC +0,06648, SR1x +14,04, SR2x +11,27, MaxDD 0,30 %`** (y eliminar `3mem` o `vsa_dca` en `CN` / `agentic_tools` en `US_2015` colapsó las corridas a `0,0`). **Regla adoptada:** compuerta condicional de régimen/incertidumbre para el *Test-Time Computing* en `F5`.

### 6.2 RL Frontera Ola-2 (`552` corridas: `450` `per_family` + `36` `meta_5fam` + `65` `multidecade_ood` + `1` `full_univ`)

- **Benchmark `full_univ` (`N = 5.500`, `strict FP32`):** `zero_host_syncs = True`, `all_finite = True`, `post_proj_violation_rate = 0,0000` en `552/552` corridas; consumo `66,7–69,1 MB` VRAM y latencia proyectada en **RTX PRO 6000** de `0,865 ms` (`market_toolkit_mt1_mt6`) a `4,594 ms` (`simpo_flow_ogp_full`).
- **Ganadores confirmados (`per_family`, `450` corridas):**
  - **EE. UU. (`n = 30`):** `wave1_clipped_safe_ppo` (`SR1x +7,92, SR2x +6,43, DD 0,30 %`, **+56 % SR1x / +116 % SR2x / -69 % DD** vs `stage2_static`) y `wave1_verifiable_simpo` (`SR1x +7,32, SR2x +6,37, DD 0,08 %`, **+45 % SR1x / +114 % SR2x / -92 % DD**).
  - **China (`n = 15`):** `twap_smooth` (`+2,89 / +2,09`), `wave1_rectified_flow` (`+2,77 / +2,03 / DD 1,51 %`, **+15 % SR1x / +92 % SR2x / -64 % DD**) y `wave1_verifiable_simpo` (`+2,63 / +1,64 / DD 0,72 %`, **-83 % DD**).
  - **`meta_5fam` (`n = 36`):** `inv_vol_5fam` (`US +6,90 / +2,76 / DD 1,97 %`) y `wave1_meta_ensemble` (`US +6,82 / +2,62 / DD 2,04 %`).
- **Falsificación honesta (`REJECT` por sobre-conservadurismo / *cash-hiding*):** `simpo_flow_ogp_full`, `cvar_flow_shield_full` y `meta_family_exp3_ogp` de `agy2` Ola-2 redujeron el riesgo escondiéndose en liquidez (`DD 0,00–0,02 %`, pero `SR1x <= +0,05` o negativo en `per_family` y `multidecade_ood`). Quedan **RECHAZADOS**; en producción se exige siempre suelo mínimo de exposición (`gross_floor >= 0,65`).

### 6.3 `Wave-2 Frontier` (`42` corridas, EN CURSO en GPU `sm_121`)

- En **`CN_2013`**, `wave2_arch_plus_tail_reliability` mejora la rentabilidad ajustada al riesgo de **`F3` en `+40 %`** (`+3,39 -> +4,75`, `SR2x -2,02 -> -0,02`, `-22 %` caída) y de **`F2` en `+83 %`** (`+2,14 -> +3,92`, `-37 %` caída).
- En **`US_2013`**, `F4 base_v2` marca `oosIC +0,07993, SR1x +18,31, SR2x +15,17, DD 0,25 %` y varios brazos `wave2` no superan a `placebo_ctrl`. **Estado:** `INVESTIGATE` (en curso en `tmux: agy2`, sin promoción hasta cierre multi-semilla y superación de placebo).

---

## 7. Cierre Nocturno `agy2` (2026-11-26): `Wave-2 Frontier` Completo (`136` corridas) y `Family Arch HPO + muP` (`24` corridas)

*(Auditoría directa en modo lectura sobre `wave2_frontier_experiments.jsonl.gz` (`136` filas, `0` NaNs) y `family_arch_hpo_experiments.jsonl.gz` (`24` filas, `0` NaNs), `strict FP32`, sello `< 2024-01-01`.)*

### 7.1 `Wave-2 Frontier` Completo (`136` filas: `4` benchmarks `N = 5.500` + `132` ablaciones `US_2013 / CN_2013 / US_2015`)

- **Benchmark `full_universe` (`N = 5.500`, `133d` multimodal, `D = 128`, `K_tab = 16`, `strict FP32`):** las `4/4` familias (`F1..F4`) cumplen `zero_host_syncs = True` y `finite_output = True` con huella reducida de VRAM:
  - `F1` (`f1_wave2_muon_omega_memory`): `68,14 ms/paso`, `368,4 MB` VRAM (`544.437` params).
  - `F2` (`f2_wave2_cayley_chebyshev_vsa`): `175,29 ms/paso`, `1.055,3 MB` VRAM (`378.157` params).
  - `F3` (`f3_wave2_anderson_adaptive_deflation`): `187,74 ms/paso`, `1.634,7 MB` VRAM (`1.348.315` params).
  - `F4` (`f4_wave2_irls_conformal_tools`): `240,98 ms/paso`, `1.473,3 MB` VRAM (`769.550` params).
- **Victorias confirmadas (impulsadas por `tail_reliability`):**
  - **`CN_2013`:** `wave2_arch_plus_tail_reliability` eleva `F3 (mmarrs_titan)` en **`+40,1 %` SR1x** (`+3,39 -> +4,75`), mejora `SR2x` de `-2,02 -> -0,02` (`+2,00` puntos) y recorta `MaxDD` **`-22,0 %`** (`1,59 % -> 1,24 %`); en `F2 (holographic_brain)` eleva `SR1x` **`+83,2 %`** (`+2,14 -> +3,92`) y reduce `MaxDD` **`-37,4 %`** (`1,74 % -> 1,09 %`); en `F1` mejora `SR2x` (`-2,47 -> -1,46`) y reduce `MaxDD` **`-12,4 %`** (`1,70 % -> 1,49 %`).
  - **`US_2015` (estrés fuera de muestra):** `wave2_arch_plus_tail_reliability` eleva `F3` en **`+10,4 %` OOS IC** (`+0,03134 -> +0,03459`), `SR1x` de `+0,18 -> +1,35` y recorta `MaxDD` **`-54,6 %`** (`3,83 % -> 1,74 %`); en `F1` eleva `SR1x` **`+51,4 %`** (`+1,48 -> +2,24`), `SR2x` de `-3,21 -> -0,40` y corta `MaxDD` **`-37,6 %`** (`2,74 % -> 1,71 %`).
  - **`US_2013`:** `F1 wave2_arch_plus_tail_reliability` salta **`+224,7 %` SR1x** (`+3,08 -> +10,00`, `SR2x +0,16 -> +7,83`, `MaxDD 4,18 % -> 0,58 % [-86,1 %]`).
- **Falsificación honesta (NO promover arquitectura Wave-2 aislada sin `tail_reliability`):**
  - En `US_2013`, **`F4 base_v2`** (`oosIC = +0,07993, SR1x = +18,31, SR2x = +15,17, MaxDD = 0,25 %`) superó claramente a todos los brazos `wave2` (`oosIC +0,06252..+0,06591, SR2x +10,31..+10,50`).
  - `wave2_arch_only` sin `tail_reliability` empató o quedó por detrás de `placebo_ctrl` en múltiples pares (en particular `US_2015 F3`: `SR1x -0,81` frente a `placebo_ctrl +0,66` y `SR2x -7,97` vs `-4,90`). **Veredicto:** el motor real de ganancia es la pérdida de fiabilidad de colas (`tail_reliability`), ya cubierta por nuestra pérdida `Wave-6A TailMonotonicRankLoss` + `Wave-7A DualPolarityNoiseDeadzoneLoss`; los módulos `wave2_arch_only` permanecen en `REJECT/DO_NOT_PROMOTE`.

### 7.2 `Family Arch HPO + muP Coordinate Check` (`24` filas, `strict FP32`)

- **Verificación `muP` en GPU en las `5/5` familias (`D = 128..512`, `K_tab = 16`):** **5/5 `PASSED` (`100 %`)** — invariancia de escala confirmada para expansión sin techo de ancho:
  - `F1 (titans_original)`: `max/min = 1,382`, `out_ratio = 1,103`, exponente `0,245` (`PASSED`).
  - `F2 (holographic_brain)`: `max/min = 1,141`, `out_ratio = 1,020`, exponente `0,094` (`PASSED`).
  - `F3 (mmarrs_titan)`: `max/min = 1,031`, `out_ratio = 1,074`, exponente `0,004` (`PASSED`).
  - `F4 (titans_cognitive_core)`: `max/min = 1,110`, `out_ratio = 1,458`, exponente `0,029` (`PASSED`).
  - `3MEM (mars_titan_3mem)`: `max/min = 1,052`, `out_ratio = 1,108`, exponente `0,032` (`PASSED`).
- **Barrido Arquitectónico `F1` en `US_2013` (`18` corridas):**
  - `D = 256, L = 2, K_tab = 16` alcanza el óptimo neto ajustado por riesgo: **`SR1x = +16,10, SR2x = +12,68, MaxDD = 0,34 %`** (**`+18,4 %` más SR2x** frente a la base `D = 128, K_tab = 8` de `+10,71`).
  - `D = 512, L = 2` reduce la caída máxima hasta **`0,286 %`** (`SR2x = +11,15`, `-15,1 %` DD vs `D = 128`), y `wr8_hd16` marca el pico de precisión direccional (`oosIC = +0,07764`). Confirma `K_tab = 16` y `D >= 256` como base de producción para `F1` en **RTX PRO 6000**.

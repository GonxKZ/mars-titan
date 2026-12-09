# Campaña `V13 → V14`: Ejecución en 4 Universos, Diagnósticos Forenses, Parches Ola 1–2, Incidentes Operativos y Hoja de Ruta

> **Resumen ejecutivo:** Entre el `29 de noviembre` y el `2 de diciembre de 2026`, la campaña evolucionó desde `dataset_v13` hacia el conjunto canónico libre de sesgos `dataset_v14_complete` (`18/18` bloques certificados `< 2024-01-01`, `4` universos `US/CN moderno+continuo` con `+431` criptoactivos), archivando y verificando criptográficamente **`30/30` modelos completos (`SHA-256` 100 % OK)**. La auditoría forense de esa producción real destapó el falso paro temprano `erank_collapse_guard` (`25/30` modelos cortados en `ep=3..6`) y `4` fallos numéricos `P0`, resueltos en el parche integral Ola 1 (`aba58f7b`, tras `8` pases `Codex GPT-6.2 Astra Max`), antes de encarar la aceleración *bare-metal* + `6` `P0` transversales de Ola 2, el estudio controlado `2020–2023` del Entregable 3 y la hoja de ruta Fase 4 hacia el test final sellado `2024`.

---

## 1. Cronología completa `V13 → V14 → Ola 1 → Ola 2 → Entregable 3 → Fase 4`

```mermaid
flowchart TD
    V13["29-30 nov: Dataset v13 (5030e635..86787fee), OAuth gdrive2, 109/109 smokes, pausa 13:01 CET"]
    V14D["30 nov - 1 dic 02:18: dataset_v14_complete (18/18 VERIFIED, 0 phantom-alpha, BaoStock+CNINFO 100%, 49,08 GiB)"]
    PK["1 dic 05:45-17:16: Packs A+B+C (311f66b7..e8e59e8c), 2x G4 + DGX, marco H1-H4, modelos #1-#12"]
    ERANK["1 dic 19:10-19:39: Descubrimiento falso erank_collapse_guard (14/17 -> 25/30) + 4 bugs P0 vivos (#1390)"]
    OPS1["1 dic 21:26-22:36: Crisis swap DGX (--workers 3->2) y apagon DNS IPv6 ISP (salvamento f1 + cura IPv4)"]
    W1["1 dic 20:33 - 2 dic 03:28: Auditoria 8 pases Codex GPT-6.2 Astra Max -> Commit Wave 1 aba58f7b (33 ficheros)"]
    OPS2["2 dic 03:28-06:15: 30/30 archivados SHA-256, bug modulos worktree_prod, pausa DGX + backup Drive, 100% G4"]
    W2["2 dic (en curso): Wave 2 Bare-Metal Ranks 1-5 + 6 P0 transversales (#1399) -> auditoria Codex Astra"]
    E3["Entregable 3: Estudio controlado 4 anos 2020-2023 (US 1.006 / CN 970 ses., 10 campeones + 16 rivales, 45 metricas)"]
    F4["Fase 4: Barrido secular 1926-2023 + escalera <= XL_4B + Fase 2 intradia 1m..1h + apertura unica holdout 2024"]

    V13 --> V14D
    V14D --> PK
    PK --> ERANK
    ERANK --> OPS1
    OPS1 --> W1
    W1 --> OPS2
    OPS2 --> W2
    W2 --> E3
    E3 --> F4
```

---

## 2. De `dataset_v13` a `dataset_v14_complete` y los Paquetes `A + B + C` (`29 nov. → 1 dic. tarde`)

### Qué falló en `v13` y por qué se pausó el `30 de noviembre` a las `13:01 CET`

Al iniciar la transición hacia la campaña completa (`§22.13`, commits `5030e635..86787fee`), una auditoría forense de disco y código destapó defectos graves heredados de etapas anteriores ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L1598-L2024), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L218-L246)):
- **Panel recortado encubierto y doble escala `muP`:** los brazos etiquetados «desde 2000» entrenaban sobre `2.100` sesiones (`2015–2023`) con un hueco `1999–2015`, y aplicar `base_lr_override = base·128/D` sobre `apply_mup_init_and_param_groups` redujo el LR proporcional a `(128/D)²` en modelos anchos.
- **Defectos de datos en cinta histórica:** `shift(-1)` tras eliminar filas inválidas desplazaba el objetivo varios días; precios crudos en `1992–1999` filtraban desdoblamientos `3:2`, `4:3` y `5:4` como retornos espurios; y el ticker `ALL` (Allstate) colisionaba con un comodín de cadena.
- **Infraestructura de subida y humo en DGX:** el cliente compartido de `rclone` bloqueó la subida a Drive -> resuelto migrando a proyecto OAuth propio gratuito **`gdrive2:`** (`0` diffs en `42` objetos / `25,978 GiB`); el bloqueo multi-trabajador en `smoke-US-continuo` se diagnosticó como giro `CU_CTX_SCHED_SPIN` en `nvidia-cuda-mps-server -force-tegra` al lanzar procesos fríos sin `decision.json` (cerrándose **`109/109` humos con `0` NaN**).

A las `13:01 CET` del `30 de noviembre`, se pausó `v13` para construir un **único dataset canónico libre de sesgo de supervivencia y certificado bajo rigor `ml4t-*` (`dataset_v14_complete`)**, aterrizado en `20` commits locales (`685644ad..ff9c4169`, [living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L2025-L2135)):

1. **Eliminación del espejismo `phantom-alpha` (`-alpha_t`):** sustituido el objetivo por el retorno cubierto por beta causal `r_cc[t+1] - beta_t * f_cc[t+1]` (`f88a9d4f`). La regla mecánica `-trailing_252d_mean(r_cc)` desplomó su Sharpe artificial de **`+20+` → `-0,1878` (US)** y **`-0,1561` (CN)** (`#1193`).
2. **Fundamentales `100 %` PIT reales sin proxies sintéticos:** eliminados los respaldos precio/volumen (`EP/BP/SP/CFP`); `corr(ta_cmf_20, fac_cashflow_yield_cfp)` cayó de **`0,9887` → `+0,0169` (US)** y **`-0,0131` (CN)**. Se purgaron las `8` series FRED no-vintage (`0/548` US y `0/527` CN recortados `> 10 %`) y se verificó empíricamente `daily_lag_1d` en CN durante el crash COVID (`2020-03-13..18`).
3. **Cierre `100 %` de Etapa 3 CN y unificación `+431` criptoactivos sin sesgo de supervivencia:** **`BaoStock` `8.070/8.070`** (`1990–2023`, `15.097.582` filas, factor causal `F_causal` desde `preclose` eliminando `53` caídas falsas `-16,2 %` con `median_ticker_corr = 0,999478`, `a49532d1`) y **`CNINFO` `216/216`** (`2006–2023`, `5.904.990` comunicados, `0` errores `403/429`).
4. **Veredicto `CERTIFIED FOR FULL TRAINING` (`#1193`) y publicación atómica (`#1194`):** `18/18` bloques `VERIFIED.json` (`US modern` `6.037` ses., `32.008.619` filas, `physics_dim = 2.031`; `US century` `19.611` ses., `20.644.429` filas; `CN modern` `5.816` ses. `2000–2023`, `13.969.397` filas, `physics_dim = 1.937`; `CN century` `1.930` ses. `1992–1999`, `818.063` filas), empaquetados en `59/59` fragmentos (`85,043 → 49,081 GiB` zstd, `5.154` SHA-256 OK) en `gdrive2:mars-titan-v14/`.
5. **Optimizadores Triton multi-tensor FP32 (`739cfcdb`) y Paquetes `A + B + C` (`311f66b7..e8e59e8c`):**
   - `CautiousOrthoGrad` **`1,787 ms` (`46,6×`)** y `FactoredCautiousAdamWFP32` **`0,971 ms` (`67,3×`)** con anillo `_PinnedStagingRing` protegido por `torch.cuda.Event` (`0,000e+00` en ráfagas de `72` pasos tras cazar sobreescritura DMA de `0,475/1,347` en `#1131`).
   - **Pack A (`311f66b7`, `181` tests):** post-entrenamiento Beyond-SOTA (`WNS-Geo`, `HEB-MCP/DR-GP`, `WC-DSCRC/HT-GPD-CP`, `IVAP+Platt`, `E-Shift` determinista dominado por Vovk, `O-GP-Stack`) + motor `C++17/OpenMP` **`4,30×` más rápido** (`0/4.500` discrepancias en *weighted quickselect*, `18/18` victorias/empates `CRPS`, `Cov80 0,799–0,804`, `Cov90 0,897–0,905`).
   - **Pack B (`04e082e2`, `65` tests):** calibración `PRE`, fix `moe_load_bias_step`, paridad `FP64` en DFL `V12.7`, `CPUEpochBoundarySWA` uniforme `<= 4B`, `prob_up` no saturante y sello `< 2024`.
   - **Pack C (`25b60e7d`, `64` tests):** evaluador *fail-closed* de `45` métricas, Christoffersen `CC` con balance de Markov de Euler, Protocolo 9b estrictamente sobre `investable` y varianza Chan/Welford.
   - Marco formal **`H1–H4`** (`§22.13.40`, [living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L2181-L2212)) contrastando `PRE` puro vs `V12.7` DFL end-to-end vs `PRE+POST` causal y referencia bibliográfica formal Kakushadze & Serur (2018), *"151 Trading Strategies"*, SSRN `3247865`.

---

## 3. Ejecución V14 en 4 universos: archivo clasificado `30/30` modelos verificados (`SHA-256`)

Al corte del `2 de diciembre de 2026` (`03:30:34 UTC`), el archivo clasificado oficial ([INDEX.json](file:///home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.json) y [INDEX.md](file:///home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md#L1-L58)) consolidó **`30/30` modelos entrenados sobre los 4 universos de `dataset_v14_complete`** (`30` checkpoints, `30` `PRE NPZ`, `30` `POST NPZ`, **`sha256_verified_all = True`** en `gdrive2:mars-titan-v14/final_classified_models`):

- **Distribución verificada:** por fuente **`colab_f1 = 14`, `colab_f3 = 3`, `dgx = 13`**; por universo **`CN__moderno = 11`, `US__moderno = 10`, `CN__continuo = 6`, `US__continuo = 3`**; `10` familias pobladas (`F1..F5`, `3MEM`, `OMNI_5FAM_APEX`, `V12.5`, `V12.6`, `V12.7`; `RIVALS_SOTA = 0` pendientes tras completar el bloque núcleo `V12`).
- **Hitos representativos verificados en [INDEX.md](file:///home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md#L27-L58):**
  - **`F5_apex_synthesis CN moderno`:** `POST IC = 0,06396`, **`SR1x = +12,60`**, `ECE = 0,00701` (`ep=6`).
  - **`F3_apex_synthesis CN continuo`:** `PRE → POST IC = 0,04723 → 0,05102`, **`SR1x = +11,46`**, `ECE = 0,00701` (`ep=6`).
  - **`F1_apex_synthesis` (`4/4` universos completos):** `US moderno SR1x +11,33`, `CN moderno SR1x +10,13`, `US continuo SR1x +10,07`, `CN continuo SR1x +9,71` (`ECE 0,00577–0,01008`, todos `ep=6`).
  - **`MARS_TITAN_OMNI_5FAM_APEX` y `3MEM_M8_apex_synthesis`:** `OMNI CN mod` `PRE IC 0,07143 → POST 0,06671`, `SR1x +9,42` (`ep=9`); `3MEM_M8 US mod` `SR1x +9,71`, `CN mod SR1x +9,50` (`ep=6`).
  - **`V12.5_SYMPLECTIC_FISHER_MCJEPA` (`4/4` universos):** lidera el orden puro en China (**`CN continuo POST IC = 0,09270`**, `SR1x +3,18`; **`CN moderno POST IC = 0,08299`**, `SR1x +2,52`, `ep=11`, `best=7`).
  - **`V12.6_DUALPATH CN moderno` (1.er modelo completo Pack A+B):** `PRE IC 0,04220 → POST IC 0,05219 (+23,7 %)`, `SR1x -0,48 → +3,77`, `ECE = 0,00857` (`ep=3`).
  - **`V12.7_DFL_PARETO_APEX US moderno` (`#30`):** `POST IC = 0,03527`, **`SR1x = +6,79`**, `ECE = 0,00722` (`ep=4`).
  - **Señales de alerta inmediatas en el propio archivo:** `F2_holonic_apex US moderno` (`SR1x -0,51`), `F4_apex_synthesis CN moderno` (`SR1x +0,79`, `PRE -4,96`) y `V12.6_DUALPATH US continuo` (`val_score = -593.540.069,28`, `SR1x -4,88`) delataron anomalías internas que dispararon la auditoría forense de producción.

---

## 4. La gran caza forense: falso paro `erank_collapse_guard`, `4` bugs `P0` vivos y los `8` pases de `Codex GPT-6.2 Astra Max` (`aba58f7b`)

### 4.1 Descubrimiento del bug de paro prematuro `erank_collapse_guard` (`ep = 3..6`)

El `1 de diciembre` a las `19:10 CET` (`#1384`), al auditar los primeros `17` recibos archivados, se descubrió que **`0/17`** alcanzaban `max_epochs`, pero **`14/17`** (`10/10` `F1..F5`, `2/2` `V12.6`, `2/2` `V12.7`) habían sido **detenidos abruptamente en exactamente `min_epochs`** (`ep=6` en `F1..F5`, `ep=3..4` en `V12.6/V12.7`) por `erank_collapse_guard`, saltándose por completo el enfriamiento `WSD` y el promedio `SWA`. Al cerrar los `30` modelos del archivo ([INDEX.json](file:///home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.json)), la inspección directa confirmó la magnitud exacta:

- **`25 / 30` modelos (`83,3 %`)** pararon por `erank_collapse_guard` (`16/17` de `F1..F5/3MEM/OMNI` en `ep=6`, `4/4` de `V12.6` en `ep=3..4`, `5/5` de `V12.7` en `ep=4`). Solo `OMNI CN moderno` (`ep=9`, `overfit_gap_guard_warmdown`) y las `4` corridas de `V12.5` sin `use_adaptive_wsd` (`patience`, `ep=5..11`) escaparon.
- **Evidencia irrefutable de falsos positivos:** **`6` de los `25`** modelos cortados (`F1 US cont ep=6/best=6`, `F2 US mod ep=6/best=6`, `F5 US mod ep=6/best=6`, `3MEM_M8 US mod ep=6/best=6`, `V12.7 PARETO US mod ep=4/best=4`, `V12.7 SYMP_MOE CN mod ep=4/best=4`) fueron **asesinados en la misma época en que batían su récord histórico de validación**.
- **Causa raíz matemática doble:** (1) `HiddenRankFloorRegularizer` mide el rango de participación `(tr C)^2 / tr(C^2)` de la penúltima capa `lat_h`; en regresión bursátil 1D, una red bien alineada concentra sanamente `lat_h` en `1,05..4,15` factores predictivos (*Neural Collapse* clásico), por lo que dividir entre `D = 256..4096` (`min_erank_ratio = 0,03` exigía `erank >= 23,0` en `D=768` y `>= 76,8` en `D=2560`!) era $O(1/D)$-roto; (2) `erank_collapse_strikes` acumulaba *strikes* durante el *warmup* (`ep < min_epochs`) y **no se reiniciaba a `0` al mejorar validación (`improved` / `is_best`)**.

### 4.2 Los `4` bugs `P0` activos descubiertos en producción viva (`#1390`)

En paralelo (`19:39 CET`, `#1390`), `@ml4t-quant-auditor` auditó los pesos reales `best_model.pt` y las trazas de los `17` modelos, reproduciendo **cuatro fallos `P0` activos**:

1. **P0-1 — Ausencia de guardia *zero-sync* `found_inf` antes de `opt.step()` (`train_and_certify_5families_fp32.py:4968-5023`):** con `gn_t = Inf`, `clip_grad_norm_` multiplicaba `p.grad *= 2,0/Inf = 0,0 → 0,0 * Inf = NaN` y `opt.step()` sobrescribía todos los pesos sin pasar `found_inf`. En **`F2_holonic_apex CN moderno`**, el paso `11800` corrompió **`75.480` tensores de pesos y gradientes con `NaN`**, dejando muertas las épocas `4–6` (`val_ic = 0,0`).
2. **P0-2 — Realimentación positiva sin cota en `hrr_hopfield.slot_vals` y `replay_memory.proto_latent` + `vicreg_covariance_loss O(h^4)` + `F4 agc_mode="off"`:** `HRRModernHopfieldMemory.store` y `_store_hrr_zero_sync` normalizaban solo las claves y guardaban `h` crudo en `slot_vals`, realimentado por `x0 = x0 + retrieved` (`~1,017×/paso → 3,47e27`). En `F2` (`w_latent_cov = 0,02`), `vicreg_covariance_loss` escaló como `O(h^4)` hasta **`2,81e31`** (`oos_crps = 0,1213`, `cov80 = 17,7 %`); en `F4`, el *override* `agc_mode="off"` disparó **`grad_norm` hasta `1,69e7`** con **`99,0 %` de recorte** en CN (`42.110/42.544`) y `97,7 %` en US (`oos_sr_1x = -4,958`).
3. **P0-3 — `.sqrt()` sin épsilon en `mars_titan_f5_apex_agentic.py:686,699`:** cuando `w_cands @ f_mat == 0` al inicio de cada época (`s_idx = 0`), `PowBackward0` inyectaba exactamente **`402` tensores de gradiente `NaN`** en `F5 CN moderno` (`8` eventos exactos en los `4` arranques de peldaño y `4` inicios de época).
4. **P0-4 — `Sortino` sin suelo de volatilidad y `val_score` sin cota en `V12.7` (`run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py:404-411,697-700`):** `sqrt(down_var + 1e-8)` explotaba el gradiente `200×` en ventanas de `12` sesiones todas positivas, y `val_score` sin compuerta permitía que una época con `val_rank_ic = -0,0318` venciera a épocas con IC positivo.

### 4.3 Auditoría adversarial de `8` pases `Codex GPT-6.2 Astra Max` → Commit Wave 1 **`aba58f7b`**

Entre las `20:33 CET` del 1 de diciembre y las `03:27:51 CET` del 2 de diciembre, el parche integral fue sometido a **ocho pases consecutivos de auditoría adversarial independiente** con `Codex GPT-6.2 Astra Max` (`/tmp/codex_v14_lifecycle_p0_audit.md`, `/tmp/codex_v14_lifecycle_p0_signoff.md`, `/tmp/codex_v14_wave1_final_signoff.md` y `/tmp/codex_v14_wave1_pass{4..8}_signoff.md`) junto a `@ml4t-quant-auditor`, aterrizando el commit **`aba58f7b`** (`33` ficheros, `+13.427/-1.162`, `0` push):

- **Evolución real de los 8 pases:** cada pase de Codex construyó contraejemplos extremos en aritmética IEEE-754 que obligaron a endurecer la base más allá de la corrección inicial:
  - *Pases 1–3:* cerraron la contaminación de `SessionStore` con fechas mixtas `[19722, 19723]`, el rollback de `FisherWeightedModelSoup` y buffers mutables (`_gov_`, `CausalThreeMemoryBank` LRU), el *rank* invariante a escala (`HiddenRankFloorRegularizer`) en `1e-35..1e35`, `vicreg` en `±2e38` y el VJP en `V12.7` ante cotangentes gigantes.
  - *Pase 4 (`#1425`):* `@ml4t-quant-auditor` detectó que el método acoplado Newton–Schulz en `FP32` de `12` iteraciones comprimía `-81,5 %` los autovalores subdominantes en `CausalFisherMetricTransport` -> elevado a `FP64`.
  - *Pases 5–7 (`#1439`):* blindaje de `SessionStore` frente a subclases falsas, validación estricta de momentos de optimizador (`exp_avg_sq >= 0`, `_step_t`, `amsgrad`), guarda `best_sd` con cero pasos aceptados, rollback preservando `dtype`, y sustitución de NS al cuadrado por **iteración polar directa en `FP64`** (`X_{k+1} = 0,5 * X_k (3I - X_k^2)`) sin `cuSOLVER`.
  - *Pase 8 y cierre `aba58f7b` (`#1442–#1444`):* *half-spread* ULP libre de desbordamiento `(0,5*h_max) - (0,5*h_min) > 1,05*col_ulp`, polar-sign `FP64` de **`96` iteraciones** (`1,5^96 ≈ 8e16 > 2^53`), VJP exacto por regla del cociente en picos saturados de `V12.7`, aislamiento `try/except BaseException` en los `7` componentes del rollback atómico, `os.stat` para no tragar `EIO` en Python 3.14, y rechazo del contraejemplo `datetime64[Y]` `2^55` en los `3` validadores NPZ (`#1444`).
- **Puerta de verificación de `aba58f7b`:** `311/311` (`+438` en pases 7–8) `pytest` CPU desde raíz sin `PYTHONPATH`, pruebas reales en Blackwell `NVIDIA GB10 (sm_121)` (`CUDA_PASS7_ALL_WITNESSES_PASS`), `ruff` `0` errores, `TOTAL_FORWARD_SYNC_FINDINGS: 0` y `4/4` cargas `strict=True` de checkpoints archivados `V12.5` (`0` claves rotas).

```mermaid
stateDiagram-v2
    [*] --> Warmup: ep menor que effective_min_epochs (strikes congelados en 0)
    Warmup --> EntrenamientoActivo: ep >= effective_min_epochs y paso aceptado
    EntrenamientoActivo --> RollbackAtomico: loss o grad_norm no finito (found_inf=True)
    RollbackAtomico --> EntrenamientoActivo: 0 pesos NaN y 7 estados restaurados
    EntrenamientoActivo --> EntrenamientoActivo: improved o is_best (reinicia erank y overfit strikes a 0)
    EntrenamientoActivo --> ColapsoReal: erank <= 1.005 Y sin mejora Y strikes >= erank_patience
    EntrenamientoActivo --> WSDWarmdown: paciencia agotada u overfit_gap sostenido
    WSDWarmdown --> CierreSWA: enfriamiento WSD + SWA/EMA + FisherSoup
    ColapsoReal --> CierreSWA: restaura mejor checkpoint pre-colapso
    CierreSWA --> [*]: verifica sello pre-2024 y exporta NPZ + SHA-256
```

---

## 5. Bitácora operativa de incidentes reales y lecciones de producción (`1–2 diciembre 2026`)

| Incidente operativo (fecha/hora CET) | Síntoma y daño evitado | Causa raíz verificada | Solución permanente y efecto medido |
| :--- | :--- | :--- | :--- |
| **1. Apagón DNS IPv6 del ISP** (`1 dic. 22:11–22:31`, `#1410–#1412`) | `v14-colab-watcher` cerró `f3` por `stale_heartbeat` (`push_seq=150` guardado en Drive `14 s` antes -> `0` pérdida) y entraba en bucle `stop_failed` cada `95 s` listo para matar `f1` (`18,5 h` activo) en cuanto volviera la red. | IPv4 WAN operaba (`9,5 ms` a `1.1.1.1`), pero `systemd-resolved` en `wlP9s9` cambió al DNS IPv6 roto del ISP (`2a0c:5a80:0:2::1`). | (1) Parar `v14-colab-watcher.service` primero; (2) `nmcli` fijando IPv4 `1.1.1.1 9.9.9.9 8.8.8.8` con `ipv6.ignore-auto-dns yes`; (3) limpiar `stop_request` en `watcher_state.json` y reiniciar. **`f1` 100 % salvado (`99 %` GPU, `0` stops, `0` errores DNS desde entonces)**. |
| **2. Saturación de *swap* en DGX GB10** (`1 dic. 17:10–22:22`, `#1372, #1405, #1410`) | Al subir DGX de `--workers 2` a `--workers 3` con trabajos `US`, la GPU se hundió al `12 %` (mediana 60m **`2 %`**), `RAM` subió a `85/121 GiB`, `swap` al `84 %` (`54/63 GiB`) y `vmstat` alcanzó **`185 MB/s` de *thrashing*** (`wa = 29 %`). | Memoria unificada LPDDR5X (`121 GiB`) compartida entre CPU y GPU; `3` workers `US` simultáneos desbordaron la RAM física provocando paginación continua. | Reducción a **`--workers 2`** + limpieza de contadores de crash (`0` épocas perdidas): *thrashing* cayó **`-99,8 %`** (`185 MB/s → 280/8 KB/s`), `+52 GiB` de RAM libre y GPU recuperada al **`94 %`** (`wa = 0 %`). |
| **3. Módulos Python mezclados en `worktree_prod`** (`2 dic. 03:28–06:05`, `#1446, #1449`) | `V12_7_DFL_PARETO_APEX US continuo` y `SYMP_MOE US continuo` fallaron con `TypeError: AdaptiveConvergenceConfig.__init__() got an unexpected keyword argument 'min_abs_erank'`. | `worktree_prod` avanzó (`e8e59e8c → aba58f7b`) mientras `v14-dgx-companion.service` llevaba vivo desde las `21:27 CET` con el viejo `dl_lifecycle_masterpiece_sota` cacheado en `sys.modules`. | Reinicio limpio del supervisor + reseteo atómico bajo `queue/lock` (`crashes=0`) -> ambos trabajadores reanudaron en `aba58f7b` con `0` `TypeError`. **Regla permanente:** todo avance de `worktree_prod` obliga a reiniciar el supervisor. |
| **4. Escasez `503` en Colab, sidecar `repo.tar.gz.sha256` desactualizado y pausa ordenada de DGX** (`2 dic. 02:26–06:27`, `#1449–#1459`) | Google Colab respondió `503` a nuevos `G4`; además, a las `06:15 CET` `f1` obtuvo una `G4` pero falló en `step 'code'` (`0,71 CCU`) por desajuste de hash; y se requería liberar la `GB10` para validar Ola 2. | `repo.tar.gz` se actualizó a `aba58f7b` (`SHA-256 5893dcf0…`) sin refrescar su archivo *sidecar* `repo.tar.gz.sha256` (`1f2960b8…`) en Drive; `colab_g4_relay_watcher_v13.py` exige tipos GPU distintos en `--gpu-priority`. | Actualizado `repo.tar.gz.sha256` (`5893dcf0…`, regla permanente: subir siempre `.tar.gz` + `.sha256` juntos), fijado `--gpu-priority G4` (`2.602,06 CCU` restantes frente a techo `2.900`), pausa limpia de DGX (`0` procs GPU) y copia verificada (`106` ficheros / `2,674 GiB`, `0` diffs) en `gdrive2:mars-titan-v14/backups/dgx_paused_20261202_0615/`. |

---

## 6. Ola 2 en curso: aceleración *bare-metal* (`Ranks 1–5`) y `6` `P0` transversales

Al cierre de `aba58f7b`, dos auditorías independientes —el análisis *bare-metal* de `Codex GPT-6.2 Astra Max` ([/tmp/codex_v14_baremetal_perf_audit.md](file:///tmp/codex_v14_baremetal_perf_audit.md#L1-L120)) y el barrido transversal de `@ml4t-quant-auditor` (`#1399`)— definieron **Ola 2** (`#1447`, **en implementación y validación en `GB10` libre — cifras de mejora *AFTER* aún pendientes de cierre y auditoría**):

1. **Top 5 aceleradores *bare-metal* (estimaciones de ingeniería previas a medición *AFTER*, con requisito estricto de paridad `IEEE FP32`):**
   - **Rank 1 (V12.6, est. `1,3–2,5×` DGX):** sustituir el banco de activos Python en CPU de `dual_path_orthogonal_symplectic_v12_6.py:67` (`26,01–26,89 millones` de iteraciones Python y `12,60–13,02 GiB` CPU↔GPU por época en US!) por una tabla ordenada en GPU `[U, 3, D]` (`~5,78 MiB`) preservando paridad exacta con IDs únicos y duplicados.
   - **Rank 2 (Todas las familias + V12, est. `1,01–1,15×` paso):** vía rápida *rank-only* en `HiddenRankFloorRegularizer` cuando `w_cov == 0` (eliminando la GEMM descartada `D×D` de `~40.000 millones` de FLOPs por llamada en `N=4.803, D=2.048`) + `collect_metrics=False` en la segunda pasada de `ASAM`.
   - **Rank 3 (`XL_4B` cero-OOM crítico):** espacio de trabajo acotado en bytes para `MC-JEPA EMA` (eliminando el pico temporal de `+15,08 GiB` sobre `4,05B` parámetros `FP32`) + recuento real de filas en `SessionSequence` (`9.908` frente al muestreo 3-puntos `9.830`).
   - **Rank 4 (V12.7, est. `1,03–1,20×` época):** streamer H2D persistente por época (evitando reconstruir hilos, *streams*, eventos y *slabs* cada `12` sesiones).
   - **Rank 5 (Evaluación, est. `1,10–1,60×` val):** eliminar la doble lectura perezosa en `zip(sessions, iter(sessions))` en `train_and_certify_5families_fp32.py:3168` y añadir modo solo-métricas en validación `V12.5/6`.
2. **Los `6` bugs `P0` transversales de `#1399` cerrándose en Ola 2:**
   - **P0-1:** endurecimiento del sello `< 2024` en `sota_certification_harness.py:106` (`NaN → INT64_MIN` pasaba) y `pareto_v12_sota.py:1028`, más sello de caché NPZ en `rivals_v13/engine.py:757`.
   - **P0-2:** crash `NaN` en `V12.6` con `N = 1` (`std(unbiased=True)` -> `NaN` envenenando `mem_bank._state`).
   - **P0-3:** envenenamiento permanente de `domain_logit_ema_traces` en `MassiveQuantToolArsenal32` (`h ~ 1e20`).
   - **P0-4:** envenenamiento permanente de `_mu`/`_cov` en `TurbulenceVolDrawdownTool` (`1e20`) y `sqrt(0.0)` sin épsilon en `wave6_rl_innovations_sota.py:843`.
   - **P0-5:** desbordamiento `DivBackward0` en `student_t_beta_nll` (`pareto_v12_sota.py:603`) y picos de gradiente **`88.765×` / `122.941×`** en predicciones constantes en `soft_and_lambda_rankic_loss` y `granular_heads.py:344`.
   - **P0-6:** `NaN` en `BCE` dentro de `CausalSignalNoiseVIB` (`extreme_noise_rejection_sota.py:880`) a `1e20`.

---

## 7. Estudio controlado `4 años (2020–2023)` para Entregable 3 y Hoja de Ruta Fase 4

Una vez Ola 2 supere la auditoría completa de `Codex GPT-6.2 Astra Max` + `@ml4t-quant-auditor-2` con `0` errores, se ejecutará sobre `dataset_v14_complete` el **estudio controlado multirégimen `2020–2023`** diseñado explícitamente para cerrar el **Entregable 3** en continuidad exacta con la Entrega 2 (`#1450`, `#1452`):

| Mercado (`v14_window_2020_2023`, `0 GiB` extra) | Total `2020–2023` (`day_int ∈ [18262, 19723)`) | `Train` (`2020–2021`, bruto / ef. `gap=6`) | `Val` (`2022 H1`, bruto / ef.) | `Cal` (`2022 H2`, bruto / ef.) | `Eval OOS` (`2023`, mismo año que Entrega 2) | Filas y sello |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`US` moderno** (`manifest.json`, `#1459`) | **`1.006`** | `505` / **`499`** | `124` / **`118`** | `127` / **`121`** | `250` / **`250`** | `9.092.852` filas (`max_N=9.908`), `max_day = 19720 < 19723` |
| **`CN` moderno** (`manifest.json`, `#1459`) | **`970`** | `486` / **`480`** | `117` / **`111`** | `125` / **`119`** | `242` / **`242`** | `4.612.489` filas (`max_N=5.454`), `max_day = 19720 < 19723` |

*(Nota metodológica: el brazo canónico `v14_window_2020_2023` / `window_2020_2023` aplica `gap = 6` sesiones = `1` purga + `5` embargo entre cortes sin duplicar datos en disco y sin colisionar en el archivador Drive con los `30` modelos históricos `moderno`/`continuo`, `#1459`, `#1461`.)*

- **Alcance comparativo justo (Nivel 1 obligatorio + Nivel 2 por tiempo disponible):** los **`10` campeones nucleares** (`F1`, `F2`, `F3`, `F4`, `F5`, `OMNI_5FAM`, `3MEM_M8`, `V12.5`, `V12.6`, `V12.7`) frente a los **`16` rivales oficiales** (`Zero`, `Ridge`, `LightGBM`, `XGBoost`, `DLinear`, `GRU`, `LSTM`, `CompactTransformer`, `PatchTST`, `iTransformer`, `TimeMixer`, `MambaStock`, `MASTER_CrossStock`, `MASTER_Official`, `Kronos_ZeroShot` y `Kronos_FineTuned` — señalando explícitamente que los pesos preentrenados de `Kronos` vieron velas hasta junio de `2024`), todos bajo `IEEE FP32`, sello `< 2024-01-01` y auditoría severa Pack C (`45` métricas + `9` pruebas de robustez + bootstrap por bloques).
- **Hoja de Ruta Fase 4 (post-Entregable 3 hacia cierre definitivo del TFM):**
  1. **Barrido secular completo (`1926–2023` US / `1990–2023` CN) + escalera `<= XL_4B`:** completar en Colab `G4` (`2.602 CCU` preservados) y DGX con `aba58f7b` + Ola 2 todos los modelos sin el recorte prematuro `erank_collapse_guard`.
  2. **Fase 2 Multi-Horizonte Intradía (`1m / 5m / 15m / 1h` + `1d`):** explotar `/home/gpic/.local/state/mars-titan/multiframe_market_lake_v10/` (ya sellado `< 2024`, `0 %` sintético, `88,61 %` cobertura US + `810/810` CN), primero a coste GPU `0` mediante atribución causal Protocolo 9b del bloque `intraday_10tf_v2` y después en entrenamiento nativo multi-horizonte ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L2251-L2255)).
  3. **Apertura única e irreversible del test final sellado `2024`:** construir el conjunto final con [`scripts/build_sealed_2024_holdout_v11.py`](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/build_sealed_2024_holdout_v11.py) únicamente cuando todos los hiperparámetros, pesos y calibradores queden congelados, manteniendo hasta entonces virginidad `100 %` (`0` filas `>= 2024-01-01`).

---

## 8. Innovaciones V13–V14 por subsistema y efecto medible (más allá del Sharpe/IC)

```mermaid
flowchart LR
    V1["dataset_v14_complete + BaoStock F_causal + sello multi-capa < 2024"] --> O1["Inmunidad fugas: phantom-alpha +20 -> -0,188; 0 proxies EDGAR; bloquea datetime64 2^55"]
    V2["Wave 1 aba58f7b (found_inf, HRR cap, Polar FP64 96-iter, VJP DFL)"] --> O2["Estabilidad numerica: elimina 75.480 NaN en F2, 402 NaN en F5 y deriva PSD en Gauge"]
    V3["min_abs_erank=1,005 ULP + strikes post-warmup + F4 agc=exclude_f4"] --> O3["Salud de rango y gradiente: cura 25/30 paros falsos y recorte 99% (1,69e7) en F4"]
    V4["Pack A (WNS-Geo, WC-DSCRC, IVAP, E-Shift) + Pack C (45 metricas + CC)"] --> O4["Calibracion y rigor: ECE 0,15 -> 0,006-0,008, Cov90 0,897-0,905, 18/18 CRPS, 4,30x C++17"]
    V5["Triton opt multi-tensor + _PinnedStagingRing + Wave 2 Ranks 1-5"] --> O5["Eficiencia GPU/VRAM: opt 46,6x-67,3x, 0 DMA race, DGX -99,8% thrash -> 94% GPU"]
    V6["Archivador SHA-256 + worktree_prod + DNS IPv4 permanente"] --> O6["Fiabilidad operativa: 30/30 modelos SHA-256 OK en Drive, 0 datos perdidos, 0 errores DNS"]
```

| Subsistema | Innovación V13–V14 | Efecto medible en el sistema | Evidencia primaria |
| :--- | :--- | :--- | :--- |
| **Integridad temporal y datos** | Eliminación `-alpha_t`, EDGAR/BaoStock `100 %` PIT (`F_causal`), `431` cripto sin sesgo, sello `< 2024` en `SessionStore`/NPZ/recibos | Inmunidad a fugas `< 2024` y sesgo de supervivencia | Sharpe mecánico `+20+ → -0,1878/-0,1561`; `corr(ta_cmf_20, cfp) 0,9887 → +0,0169`; `53` caídas falsas eliminadas; `datetime64[Y] 2^55` rechazado (`aba58f7b`, `#1193`, `#1444`). |
| **Estabilidad numérica y memoria** | Guardia *zero-sync* `found_inf`, cota de norma en `HRR`/`replay_memory`, polar-sign `FP64` `96` iters, `.sqrt(+eps)`, VJP DFL cociente, rollback `7` estados | Estabilidad numérica `FP32` y fidelidad de memoria | Cierra `75.480` NaN (`F2 CN`), `402` NaN/época (`F5 CN`), explosión `3,47e27`/`2,81e31`, `200×` Sortino (`V12.7`) y deriva PSD `-81,5 %` (`aba58f7b`, `#1390`, `#1425`, `#1443`). |
| **Ciclo de vida y convergencia** | `min_abs_erank = 1,005` con *half-spread* ULP, reinicio de strikes en mejora, `agc_mode="exclude_f4"` en `F4` | Salud de gradientes y rango (`eRank`) | Corrige la causa raíz que cortó `25/30` modelos en `ep=3..6` (`6/25` en su mejor época) y libera a `F4` del recorte `99 %` (`grad_norm 1,69e7`) (`#1389`, `#1390`, `aba58f7b`). |
| **Post-entrenamiento y evaluación** | Pack A (`WNS-Geo`, `HEB-MCP`, `WC-DSCRC`, `IVAP+Platt`, `E-Shift`, `C++17/OpenMP`) + Pack C (`45` métricas, `VaR05 CC` Euler) | Calibración (`ECE`, `cov_90`, `CRPS`) y rigor de auditoría | `ECE` baja de `~0,10–0,15 → 0,005–0,012` en los `30/30` modelos; `Cov90 = 0,897–0,905`; `18/18` CRPS wins/ties; `4,30×` más rápido (`0/4.500` diffs WQ) ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L2221-L2223), [INDEX.md](file:///home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.md#L29-L58)). |
| **Bare-metal y operaciones** | Triton multi-tensor (`CautiousOrthoGrad`, `FactoredAdamW`), `_PinnedStagingRing`, `--workers 2` DGX, `nmcli` IPv4, archivador `SHA-256` | Rendimiento GPU/VRAM y fiabilidad operativa | Optimizadores **`46,6×` / `67,3×`** (`0,000e+00` en `72` pasos); *thrashing* DGX **`-99,8 %`** (GPU `12 % → 94 %`); **`30/30` modelos `SHA-256` OK** en Drive ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L2084-L2087), `#1405`, `#1412`). |

---

## 9. Tabla consolidada de fallos `V13 → V14`, causas raíz y soluciones

| Hipótesis / Intento | Qué falló | Causa raíz verificada | Solución / Evidencia primaria |
| :--- | :--- | :--- | :--- |
| **Guardia `erank_collapse_guard` por ratio `erank/D`** | Cortó `25/30` (`83,3 %`) modelos en `ep=3..6` (incluyendo `6/25` en su exacta época récord), saltando WSD y SWA. | En regresión 1D el *Neural Collapse* sano produce `erank ∈ [1,02; 4,15]`; dividir por `D` (`O(1/D)`) y acumular strikes en *warmup* sin resetear al mejorar destruía el entrenamiento. | `min_abs_erank = 1,005` (con *half-spread* ULP) + strikes estrictamente post-*warmup* con reset en `improved/is_best` (`aba58f7b`, `#1389`, `#1443`). |
| **Entrenamiento `F2`/`F4`/`F5`/`V12.7` sin guardas `P0` de `#1390`** | `75.480` NaN en `F2 CN`; `grad_norm 1,69e7` (`99 %` clip) en `F4`; `402` NaN/época en `F5`; explosión `200×` en `V12.7`. | `opt.step()` sin `found_inf`, `slot_vals` sin cota (`O(h^4)` en VICReg), `F4 agc="off"`, `.sqrt()` sin épsilon y `Sortino` sin suelo de volatilidad. | Corrección integral en `aba58f7b` (`311/311` + `438` pytest CPU + Blackwell `sm_121` CUDA PASS, `#1443–#1444`). |
| **Objetivo residual con `-alpha_t` y proxies EDGAR en `v13`** | Regla mecánica trivial lograba Sharpe `+20+` (`phantom-alpha`); `corr(ta_cmf_20, cfp) = 0,9887`. | Restar media rezagada `-alpha_t` creaba deriva mecánica; 4 canales fundamentales caían silenciosamente en proxies precio/volumen. | Objetivo `r_cc[t+1] - beta_t * f_cc[t+1]` y fundamentales PIT `100 %` reales (`f88a9d4f`, `a49532d1`, `#1193`: `SR = -0,1878/-0,1561`). |
| **DGX `--workers 3`, DNS IPv6 del ISP y *fast-forward* sin reinicio** | GPU DGX al `12 %` (`185 MB/s` swap); cierre de `f3` y bucle de muerte sobre `f1`; `TypeError min_abs_erank` en `V12.7`. | Contención LPDDR5X unificada (`121 GiB`); DNS IPv6 roto `2a0c:5a80:0:2::1`; módulos viejos en `sys.modules` tras actualizar `worktree_prod`. | `--workers 2` (`-99,8 %` thrash, GPU `94 %`), `nmcli` IPv4 fijo (`0` errores DNS, `f1` salvado) y reinicio obligatorio del supervisor (`#1405`, `#1412`, `#1449`). |
| **Banco Python CPU en `V12.6` + `6` `P0` residuales (`#1399`)** | `26M` iteraciones Python y `13 GiB`/época CPU↔GPU en `V12.6`; crash `N=1` en `V12.6`; `NaN` en `1e20` en `Arsenal-32`/`Turbulence`/`VIB`. | Transferencias D2H/H2D por sesión, `std(unbiased=True)` con `N=1` y faltas de normalización previa a cuadrados/BCE. | En cierre dentro de **Ola 2** (tabla GPU `5,78 MiB` + Ranks 1–5 + cierre `6` `P0`, `#1447`, pendiente de auditoría final). |

---

## 10. No resuelto / Incertidumbre (a fecha `2 diciembre 2026`, `06:24 CET`)

- **Ola 2 aún en implementación y pendiente de auditoría final:** los aceleradores *bare-metal* (`Ranks 1–5`) y los `6` `P0` transversales de `#1399` están siendo implementados en GPU `GB10` libre (`#1447`, `#1451`); sus cifras reales de aceleración *BEFORE → AFTER* y el veredicto de `Codex GPT-6.2 Astra Max` + `@ml4t-quant-auditor-2` aún no existen y no deben anticiparse.
- **Hallazgos residuales del Pase 8 de Codex (`/tmp/codex_v14_wave1_pass8_signoff.md`):** tras el Pase 8, el bloqueo `P0` de `datetime64[Y] 2^55` fue cerrado antes de sellar `aba58f7b` (`#1444`), pero el informe del Pase 8 también dejó registrados casos de borde `P1` de aritmética extrema (`SessionStore` truncado con *sidecar* `__bcast.npy` no declarado, `exp_avg_sq=1e40` FP64 cargado en FP32, cociente DFL con dos picos separados `5e-7`, `diag(-2^48, 1)`, `V12.7` `EIO` en exportación, y alias JSON `day_int=None` en evaluación V12.7) que conviene tener rastreados como endurecimiento posterior sin invalidar los datos reales `dataset_v14_complete`.
- **Estudio controlado `2020–2023` (Entregable 3) y auditoría 3 vías Pack C de los `30` modelos:** el estudio `2020–2023` comenzará únicamente tras certificar Ola 2 (`0` resultados inventados); asimismo, en el archivo histórico de `30/30` modelos, la auditoría estricta de 3 vías (`Unified / Equities / Crypto`, `45` métricas + `9` pruebas de robustez) con Pack C completo está cerrada sobre modelos iniciales (`#1–#6`) y pendiente de barrido unificado final sobre los `30` modelos y los `16` rivales.
- **Contaminación declarada de `Kronos` y virginidad absoluta de `2024`:** los pesos oficiales de `Kronos` (`arXiv:2508.02739`) se preentrenaron hasta junio de `2024`, por lo que siempre debe figurar con nota al pie como referencia superior contaminada; el conjunto **`holdout_2024` sigue 100 % virgen y cerrado** (`0` filas `>= 2024-01-01` leídas en ninguna etapa).

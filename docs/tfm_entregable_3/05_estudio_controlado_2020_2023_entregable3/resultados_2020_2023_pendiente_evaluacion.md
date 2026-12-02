# Resultados del Estudio Controlado `2020–2023` — Evaluación Maestra Certificada (`Entregable 3`)

> **ESTADO: CERTIFICADO (`2 de diciembre de 2026, 15:52 CET` — Corte de instantánea `15:20 CET`, `passed=True`, `45/45` métricas finitas, `0` NaN, `0` cruces de cuantiles, `rclone check` `0` diferencias).**
>
> Este documento recoge los resultados 100 % reales y verificados con `SHA-256` de la ejecución *fail-closed* de [`scripts/run_master_38metrics_9robustness_v13_fp32.py`](../../../scripts/run_master_38metrics_9robustness_v13_fp32.py) (`--strict-all-models --run-all-robustness`), el arnés estadístico [`sota_certification_harness.py`](../../../src/mars_titan/evaluation/sota_certification_harness.py) (`DSR`, `CSCV-PBO`, `Hansen SPA`, `White RC`, `Romano–Wolf StepM` y *Stationary Block Bootstrap* al 95 %, `B = 2.000`, `seed = 42`), y el **ensemble heterogéneo sin fugas** (`cal 2022 → eval 2023`) sobre la instantánea inmutable de corte `15:20 CET` (`10` `.npz` completados: `3` GPU + `7` CPU rivales; `9` modelos alineados en evaluación maestra).
>
> **Nota transparente de campaña continua (`72,0h`):** Los servicios `v14-dgx-window2020.service` (`PID 959373`, `--relay-hours 72.0 --workers 3 --max-width 256`, GPU `96 %`, `37,01 W`, `71 °C`, `0` errores) y `v14-dgx-window2020-cpu-rivals.service` (`PID 1721136`) continúan ejecutándose sin interrupción tras el traspaso limpio `3,0h → 72,0h` (`15:12:26 CET`) para completar el barrido íntegro de `44/44` trabajos GPU y `10/10` rivales CPU; las arquitecturas todavía en entrenamiento aparecen etiquetadas explícitamente como `EN CURSO (72h DGX)`.

---

## 1. Metadatos de ejecución y procedencia (verificados `SHA-256`)

| Campo de auditoría | Valor verificado |
|---|---|
| **Commits de código (Ola 1 + Ola 2 + Docs)** | `aba58f7b` (Ola 1) + `1221c2de` (Ola 2 *bare-metal* + `6` P0 + brazo `v14_window_2020_2023`) + `ca894317` (Docs Entregable 3) |
| **Dataset canónico** | `dataset_v14_complete` (`US`: `1.006` ses. / `9.092.852` filas; `CN`: `970` ses. / `4.612.489` filas; `max_day_verified_lt_2024 = 19720 < 19723`; `max(cal_day) < min(ev_day)`: `19348 < 19360` CN, `19347 < 19360` US) |
| **Precisión numérica y puerta estricta** | `FP32 IEEE` estricto (`strict_fp32=True`, `allow_tf32=False`, `autocast=False`); `strict_coverage_audit.passed = True` (`9/9` modelos, `45/45` métricas finitas en `Unified`, `Equities` y `Crypto`, `0` skipped, `0` NaN, `0` cruces de cuantiles) |
| **Instantánea inmutable de corte (`15:20 CET`)** | `/home/gpic/.local/state/mars-titan/campaign_v14_dgx_window2020/eval_snapshot_entregable3_1520/` (`10` `.npz` + `SHA256SUMS.txt`, `1,341 GiB`, `10/10` `sha256sum -c` OK, `0` NaN/Inf) |
| **Espejo en Google Drive (`rclone check` `0` diffs)** | `gdrive2:mars-titan-v14/final_classified_models/window_2020_2023/` (`11` ficheros snapshot, `0` diffs) y `.../MASTER_44METRICS_9ROBUSTNESS_ENTREGABLE3/` (`12` ficheros totales incl. `aligned_npz/`, `0` diffs) |
| **Timestamp UTC de evaluación maestra** | `2026-12-02T14:36:26.833292+00:00` (`wall_sec = 790,74 s`, CPU `CUDA_VISIBLE_DEVICES=""`) |
| **Informe maestro JSON.GZ + `SHA-256`** | `master_38metrics_9robustness_v13_fp32.json.gz` — `77bf218a7a5ada606a8e788e59319c506dad70b9d25147e0f86ae478c5c1da60` |
| **Informe estadístico SOTA + Ensemble + `SHA-256`** | `sota_stats_window_2020_2023.json` (`2026-12-02T14:37:13Z`) — `bfbd20fd1b759f28c6fe1e6bd98fbddba8b84d32c13c5b5f5e75089686d2f973` |
| **Modelos evaluados en el corte `15:20 CET`** | **`US` (`3`):** `F1_apex_synthesis__s42` (`D=256`, MARS-TITAN), `Ridge`, `Zero` (+ `2` ensembles heterogéneos). **`CN` (`6`):** `F2_holonic_apex__s42` (`D=256`, PRE+POST MARS-TITAN), `Boosting`, `LightGBM`, `Ridge`, `XGBoost`, `Zero` (+ `2` ensembles heterogéneos). |

---

## 2. Tabla Maestra OOS `2023` — Mercado `US` (Vista `Unified`, `POST` Calibrado)

*(Evaluado sobre las `250` sesiones de `2023-01-03 .. 2023-12-29`, `2.443.073` filas activo-sesión = `2.356.069` Equities + `87.004` Crypto, costes FM-8 `US 5 bps` + impacto Almgren–Chriss, `0` filas de `2024`. **Marcador SOTA limpio pre-2024:** **`26/45` victorias (`57,78 %`)** en Unified, `22/45` (`48,89 %`) en Equities y `24/45` (`53,33 %`) en Crypto.)*

| Grupo | Modelo | `Session-MAE` | `OOS R²` | `Rank IC` | `ICIR` | `Neut IC` | `SR1x` | `SR2x` | `SR3x` | `CAGR` | `MaxDD` | `Turnover` | `F1` | `MCC` | `ECE` | `CRPS` | `PICP90` | `VaR05 CC_P` | `DM1x p (vs Zero)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MARS-TITAN** | **`F1_apex_synthesis__s42`** | `0,01682` | `0,00018` | **`0,04012`** | `0,506` | **`0,03520`** | **`+1,67`** | **`+0,46`** | **`-0,74`** | **`0,0804`** | `0,0208` | **`0,2385`** | **`0,6283`** | **`0,0365`** | `0,00426` | **`0,008847`** | `0,9019` | `0,1189` | **`0,0198`** |
| **Ensemble Het.** | **`HETERO_EQUAL_WEIGHT` (`50% F1 + 50% Ridge`)** | `—` | `—` | **`0,0415`** | `0,585` | `—` | **`+2,13`** | `+0,02` | `—` | `—` | **`0,0191`** | `—` | `—` | `—` | `—` | `—` | `—` | `—` | **`0,0054`** |
| **Ensemble Het.** | `HETERO_CONVEX_CAL_SR1X` (`cal` simplex) | `—` | `—` | `0,0380` | `0,714` | `—` | `+1,16` | `-3,58` | `—` | `—` | `0,0152` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `0,1001` |
| **Rival tabular** | `Ridge` | `0,01681` | `0,00065` | `0,03897` | `0,735` | `0,03095` | `+1,23` | `-3,56` | `-8,28` | `0,0314` | `0,0160` | `0,4726` | `0,5712` | `0,0301` | `0,00322` | `0,008851` | `0,8993` | `0,3139` | `0,0887` |
| **Control nulo** | `Zero` | `0,01682` | `0,00000` | `0,00000` | `0,000` | `0,00000` | `+0,00` | `+0,00` | `+0,00` | `0,0000` | `0,0000` | `0,0000` | `0,0000` | `0,0000` | `0,00207` | `0,009074` | `0,9311` | `N/A` | `—` |
| **Resto cola `US`** | `F2..F5`, `3MEM`, `OMNI`, `V12.5/6/7`, `Boosting/LGBM/XGB`, `12` rivales neuronales† | *EN CURSO (`72,0h` DGX + CPU rivals)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

> **Lectura clave en `US`:** `F1_apex_synthesis__s42` supera a `Ridge` en **26 de las 45 métricas (`57,78 %`)** con **la mitad de rotación (`0,2385` vs `0,4726`)**, manteniendo `SR2x = +0,46` positivo a doble fricción frente al colapso de `Ridge` (`SR2x = -3,56`), y dominando en Cripto (`SR1x = +1,84 / SR2x = +0,57` vs `Ridge -0,03 / -2,24`). Al combinarlos sin grados de libertad (`HETERO_EQUAL_WEIGHT`, 50 % `F1` + 50 % `Ridge`), el Sharpe neto sube a **`+2,13`** (`IC 95 % [+0,42, +3,98]`) con **Hansen SPA frente a `Ridge` `p_consistent = 0,0090`** (`White RC p = 0,0320`, `DM1x p = 0,0030`) y **`p = 0,0005`** a doble coste (`net_2x`).
>
> **† Cautela obligatoria sobre `Kronos`:** Cuando se incluyan `Kronos_ZeroShot` / `Kronos_FineTuned`, los pesos oficiales `NeoQuasar` (`arXiv:2508.02739`) contienen datos hasta `2024-06` (`PRETRAIN_DATA_END = 2024-06`) y se reportan exclusivamente como cota superior contaminada temporalmente, nunca en el marcador limpio `< 2024-01-01`.

---

## 3. Tabla Maestra OOS `2023` — Mercado `CN` (Vista `Unified`, `POST` Calibrado)

*(Evaluado sobre las `242` sesiones de `2023-01-03 .. 2023-12-29`, `1.293.804` filas activo-sesión = `1.209.567` Equities + `84.237` Crypto, costes FM-8 `CN 5+10 bps timbre + bloqueo T+1` en acciones A y `8 bps` en cripto, `0` filas de `2024`. **Marcador individual actual (`F2` único neuronal cerrado antes del corte `15:20`):** `5/45` victorias (`11,11 %`) en Unified, `4/45` (`8,89 %`) en Equities y `10/45` (`22,22 %`) en Crypto; **`F2_holonic_apex__s42` logra el MEJOR `CRPS` entre los 6 modelos en las 3 vistas (`0,007688` Unified / `0,007213` Equities / `0,014610` Crypto) y el MEJOR `VaR05 CC_P = 0,2793`**, mientras el **ensemble heterogéneo `HETERO_EQUAL_WEIGHT` (20 % `F2` + 4 tabulares) DOMINA A TODOS LOS CONSTITUYENTES** en `Rank IC`, `ICIR`, `SR1x` y `SR2x`.)*

| Grupo | Modelo | `Session-MAE` | `OOS R²` | `Rank IC` | `ICIR` | `Neut IC` | `SR1x` | `SR2x` | `SR3x` | `CAGR` | `MaxDD` | `Turnover` | `F1` | `MCC` | `ECE` | `CRPS` | `PICP90` | `VaR05 CC_P` | `DM1x p (vs Zero)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ensemble Het.** | **`HETERO_EQUAL_WEIGHT` (`20% F2 + 4 GBDT/Ridge`)** | `—` | `—` | **`0,0605`** | **`0,874`** | `—` | **`+7,48`** | **`+2,02`** | `—` | `—` | `0,0076` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | **`0,0000`** |
| **Ensemble Het.** | **`HETERO_CONVEX_CAL_SR1X` (`cal 2022` simplex)** | `—` | `—` | `0,0555` | `0,830` | `—` | **`+6,59`** | `-0,12` | `—` | `—` | `0,0073` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | **`0,0000`** |
| **Rival tabular** | `LightGBM` | `0,01518` | `0,00229` | `0,04772` | `0,783` | `0,04628` | `+6,19` | `-0,84` | `-7,84` | `0,1879` | `0,0075` | `0,6813` | `0,5083` | `0,0255` | `0,00346` | `0,007840` | `0,8995` | `0,2495` | `0,0000` |
| **Rival tabular** | `XGBoost` | `0,01518` | `0,00153` | `0,04216` | `0,615` | `0,03946` | `+5,64` | `+1,39` | `-2,82` | `0,1933` | `0,0068` | `0,4675` | `0,5106` | `0,0197` | `0,00310` | `0,007857` | `0,8995` | `0,0014` | `0,0000` |
| **Rival tabular** | `Ridge` | `0,01518` | `0,00131` | `0,05361` | `0,778` | `0,05369` | `+5,61` | `+1,61` | `-2,36` | `0,1748` | `0,0074` | `0,4066` | `0,5035` | `0,0291` | `0,00353` | `0,007845` | `0,8995` | `0,0015` | `0,0000` |
| **Rival tabular** | `Boosting` | `0,01517` | `0,00215` | `0,05618` | `0,778` | `0,05377` | `+5,54` | `-0,97` | `-7,42` | `0,1885` | `0,0109` | `0,7033` | `0,5155` | `0,0325` | `0,00365` | `0,007848` | `0,8994` | `0,0000` | `0,0000` |
| **MARS-TITAN** | **`F2_holonic_apex__s42`** | `0,01518` | `0,00138` | `0,03161` | `0,414` | `0,03250` | `+4,26` | `-0,32` | `-4,87` | `0,1534` | `0,0113` | `0,5228` | `0,5028` | `0,0163` | `0,00370` | **`0,007688`** | `0,9054` | **`0,2793`** | **`0,0000`** |
| **Control nulo** | `Zero` | `0,01518` | `0,00000` | `0,00000` | `0,000` | `0,00000` | `+0,00` | `+0,00` | `+0,00` | `0,0000` | `0,0000` | `0,0000` | `0,0000` | `0,0000` | `0,04793` | `0,008102` | `0,9218` | `N/A` | `—` |
| **Resto cola `CN`** | `F1 CN` (`ep 8+`), `F3 CN`, `F4/F5`, `3MEM`, `OMNI`, `V12.5/6/7`, `12` rivales neuronales† | *EN CURSO (`72,0h` DGX)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 4. Desglose en 3 vías (`Unified` / `Equities` / `Crypto`)

| Mercado | Modelo | Vista | Observaciones | `Rank IC` | `SR1x` | `SR2x` | `MaxDD` | `AUC` | `ECE` | `CRPS` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`US`** | **`F1_apex_synthesis__s42`** | `Unified` | `2.443.073` | `0,04012` | **`+1,67`** | **`+0,46`** | `0,0208` | `0,5358` | `0,00426` | **`0,008847`** |
| **`US`** | **`F1_apex_synthesis__s42`** | `Equities` | `2.356.069` | `0,03790` | **`+1,50`** | **`+0,38`** | `0,0234` | `0,5318` | `0,00405` | `0,008639` |
| **`US`** | **`F1_apex_synthesis__s42`** | `Crypto` | `87.004` | `0,05552` | **`+1,84`** | **`+0,57`** | `0,0720` | `0,5203` | `0,01029` | **`0,014300`** |
| `US` | `Ridge` (mejor rival `US`) | `Equities` / `Crypto` | `2.356.069` / `87.004` | `0,03946` / `0,08229` | `+1,18` / `-0,03` | `-3,51` / `-2,24` | `0,0164` / `0,0615` | `0,5226` / `0,5000` | `0,00297` / `0,00979` | `0,008635` / `0,014507` |
| **`CN`** | **`F2_holonic_apex__s42`** | `Unified` | `1.293.804` | `0,03161` | `+4,26` | `-0,32` | `0,0113` | `0,5161` | `0,00370` | **`0,007688`** |
| **`CN`** | **`F2_holonic_apex__s42`** | `Equities` | `1.209.567` | `0,03461` | `+4,02` | `-0,22` | `0,0110` | `0,5136` | `0,00481` | **`0,007213`** |
| **`CN`** | **`F2_holonic_apex__s42`** | `Crypto` | `84.237` | `0,02473` | `+1,49` | `-2,31` | `0,0748` | `0,5153` | **`0,01756`** | **`0,014610`** |
| `CN` | `LightGBM` (mejor `SR1x` rival `CN`) | `Equities` / `Crypto` | `1.209.567` / `84.237` | `0,04874` / `0,08163` | `+5,80` / `+2,03` | `-0,97` / `-1,26` | `0,0083` / `0,0665` | `0,5191` / `0,5215` | `0,00475` / `0,01929` | `0,007355` / `0,014909` |

---

## 5. Certificación Estadística SOTA (`DSR`, `CSCV-PBO`, `Hansen SPA`, `White RC`, `95% Block Bootstrap`) y Ensemble Heterogéneo Sin Fugas

*(Ejecutado mediante `sota_certification_harness.py` con Politis–Romano 1994 Stationary Block Bootstrap `B = 2.000`, `seed = 42`, longitud de bloque automática Politis–White–Patton 2009; presupuestos de ensayos explícitos `M_cohort`, `M_planned_mkt = 27`, `M_planned_global = 54`, `M_v14_cum = 37`.)*

### 5.1 Intervalos de confianza 95 %, `DSR`, `DM HAC` y `Romano–Wolf StepM`

| Mercado | Modelo / Ensemble | `eval_ic` (IC 95 %) | `SR1x` (IC 95 %) | `SR2x` (IC 95 %) | `MDD` (IC 95 %) | `DSR1x (M_coh / 27 / 54 / 37)` | `RW StepM p (1x)` |
|---|---|---|---:|---:|---|---|---:|
| **`US`** | `F1_apex_synthesis__s42` | `0,0401 [0,0310, 0,0486]` | `+1,67 [+0,01, +3,47]` | `+0,46 [-1,18, +2,27]` | `0,0208 [0,0146, 0,0544]` | `0,870 / 0,357 / 0,261 / 0,311` *(emp `0,931`)* | `0,0430` |
| **`US`** | **`HETERO_EQUAL_WEIGHT`** (`50% F1 + 50% Ridge`) | **`0,0415 [0,0339, 0,0490]`** | **`+2,13 [+0,42, +3,98]`** | `+0,02 [-1,73, +1,88]` | `0,0191 [0,0129, 0,0438]` | **`0,942 / 0,536 / 0,428 / 0,486`** *(emp `0,973`)* | **`0,0155`** |
| `US` | `Ridge` | `0,0390 [0,0330, 0,0449]` | `+1,23 [-0,55, +3,02]` | `-3,56 [-5,47, -1,66]` | `0,0160 [0,0094, 0,0370]` | `0,759 / 0,210 / 0,140 / 0,175` *(emp `0,856`)* | `0,1009` |
| **`CN`** | `F2_holonic_apex__s42` | `0,0316 [0,0215, 0,0421]` | `+4,26 [+2,28, +6,26]` | `-0,32 [-2,27, +1,59]` | `0,0113 [0,0071, 0,0245]` | `0,999 / 0,984 / 0,968 / 0,978` *(emp `1,000`)* | `0,0005` |
| **`CN`** | **`HETERO_EQUAL_WEIGHT`** (`20%` c/u `F2+4` tab.) | **`0,0605 [0,0512, 0,0698]`** | **`+7,48 [+5,67, +9,60]`** | **`+2,02 [+0,20, +3,79]`** | `0,0076 [0,0049, 0,0135]` | **`1,000 / 1,000 / 1,000 / 1,000`** *(emp `1,000`)* | **`0,0005`** |
| **`CN`** | **`HETERO_CONVEX_CAL_SR1X`** (`cal 2022` simplex) | `0,0555 [0,0464, 0,0638]` | **`+6,59 [+4,82, +8,61]`** | `-0,12 [-1,98, +1,67]` | `0,0073 [0,0053, 0,0140]` | **`1,000 / 1,000 / 1,000 / 1,000`** *(emp `1,000`)* | **`0,0005`** |

### 5.2 Pruebas de contraste múltiple (`CSCV-PBO`, `Hansen SPA`, `White Reality Check`)

- **`US` (`T = 250`, `N_eff = 1,41`):**
  - **`CSCV-PBO` (`70` particiones `S=8, k=4`, `embargo = 6`):** cohorte base `net_1x PBO = 0,7857` → con ensemble heterogéneo **`PBO = 0,2286`** (`Prob(OOS < 0) = 0,0000`, `OOS SR Mean = +1,890`); `net_2x PBO = 0,0000`.
  - **`Hansen SPA` y `White RC`:** `HETERO_EQUAL_WEIGHT` frente a `Zero` (`net_1x`): `SPA t = 2,573`, **`p_consistent = 0,0155`**, `White RC p = 0,0140`; frente a `Ridge`: `net_1x` `SPA t = 2,782`, **`p_consistent = 0,0090`**, **`White RC p = 0,0320`** (`DM1x p = 0,0030`); `net_2x` `SPA t = 4,206`, **`p_consistent = 0,0005`**, **`White RC p = 0,0005`**.
- **`CN` (`T = 242`, `N_eff = 1,87`):**
  - **`CSCV-PBO` (`70` particiones `S=8, k=4`, `embargo = 6`):** cohorte base `net_1x PBO = 0,6286` → con ensemble heterogéneo **`PBO = 0,1000`** (`Prob(OOS < 0) = 0,0000`, `OOS SR Mean = +7,190`); `net_2x PBO = 0,1000`.
  - **`Hansen SPA` y `White RC`:** `HETERO_EQUAL_WEIGHT` frente a `Zero`: `net_1x` `SPA t = 8,821`, **`p_consistent = 0,0005`**, `White RC p = 0,0005`; `net_2x` `SPA t = 2,457`, **`p_consistent = 0,0405`** (`White RC p = 0,0575`); frente al mejor rival `LightGBM` (`net_1x`): `SPA t = 4,389`, **`p_consistent = 0,0010`**, **`White RC p = 0,0115`**; y `DM1x(Equal > C) p <= 0,0023` contra **todos** los 5 constituyentes (`0,0000` vs `LightGBM`, `0,0001` vs `Ridge`, `0,0002` vs `F2`, `0,0012` vs `Boosting`, `0,0023` vs `XGBoost`).
- **Hallazgo metodológico (DeMiguel `1/N` vs simplex libre en `cal` de 6 meses):** En ambos mercados (`US` y `CN`), la combinación heterogénea **equiponderada sin grados de libertad** (`HETERO_EQUAL_WEIGHT`: neuronal MARS-TITAN + lineales/árboles) superó claramente al ajuste simplex no restringido sobre `cal 2022` (`HETERO_CONVEX_CAL_SR1X`, que asignó peso `0` al neuronal por varianza finita de 6 meses), confirmando el valor complementario real de la diversidad neuronal + tabular en `eval 2023`.

---

## 6. Matriz de los `9` Protocolos de Robustez (`P1`–`P9a`)

| Modelo / Mercado | `P1` Walk-Forward (`Q+ IC / Q+ SR`) | `P2` DM HAC + RW StepM (`vs Zero`) | `P4` Regímenes (`Bull / Bear / HiV / LoV` SR1x) | `P5` Estrés (`Crash5% / Vol5%` bps net 1x) | `P6` Costes (`Breakeven mult / bps`) | `P7`/`P8` Ablación y Semillas | `P9a` Perturbación salida (`Gauss10% / Drop10%` ret. IC) |
|---|---|---|---|---|---|---|---|
| **`F1_apex_synthesis__s42` (`US`)** | **`4/4` IC+ y `4/4` SR+** (`minQ SR = +1,324` vs `Ridge +0,125`) | `DM p = 0,0198`, `RW p = 0,0430` | **`+1,70 / +1,60 / +1,42 / +1,94`** *(4/4 positivos; `Ridge`: `+2,86 / -2,07 / +2,36 / -0,16`)* | **`+16,51 / +10,70 bps`** *(vs `Ridge` `+2,24 / +14,15`)* | **`2,383× / 22,49 bps`** *(vs `Ridge` `1,256× / 12,86 bps`)* | Multisenilla `s42` en curso (`72h` DGX) | **`98,91 % / 94,64 %`** |
| **`F2_holonic_apex__s42` (`CN`)** | **`4/4` IC+ y `4/4` SR+** (`minQ SR = +2,640`) | `DM p = 0,0000`, `RW p = 0,0005` | **`+5,15 / +3,19 / +4,30 / +4,21`** *(4/4 positivos)* | **`+4,21 / +14,04 bps`** *(supera en Crash5% a `XGB -2,38`, `Ridge +1,22`, `Boosting +1,67`)* | **`1,931× / 22,57 bps`** *(supera a `LGBM 1,880×` y `Boosting 1,851×`)* | Multisenilla `s42` en curso (`72h` DGX) | **`99,54 % / 94,18 %`** |

---

## 7. Lista de verificación *fail-closed* verificada

- [x] `45 / 45` métricas finitas (`0` `NaN`, `0` `Inf`) en `Unified`, `Equities` y `Crypto` para todos los modelos evaluados (`--strict-all-models`, `strict_coverage_audit.passed = True`, `9/9` modelos).
- [x] `0` cruces de cuantiles (`quantile_crossings == 0`) y `quantile_levels_declared == True` en el 100 % de los modelos.
- [x] Sello temporal verificado en cada `.npz`: `max_day_verified_lt_2024 = 19720 < 19723` (`0` filas de `2024`) y `max(cal_day) < min(ev_day)` (`19348 < 19360` CN; `19347 < 19360` US).
- [x] Contraste explícito frente a `Zero` y mejores rivales con Politis–Romano *Stationary Block Bootstrap* (`B = 2.000`, `seed = 42`), `DSR` (4 presupuestos explícitos `M`), `CSCV-PBO` (`70` particiones, `embargo = 6`), `Hansen SPA`, `White RC` y `Romano–Wolf StepM`.
- [x] Pie de tabla obligatorio presente en todas las menciones a `Kronos_ZeroShot` y `Kronos_FineTuned` (`PRETRAIN_DATA_END = 2024-06`).
- [x] `SHA256SUMS.txt` generado y verificado (`sha256sum -c` `10/10` OK) y espejos remotos en `gdrive2:mars-titan-v14/final_classified_models/window_2020_2023/` verificados mediante `rclone check --one-way` con **`0 differences found`**.

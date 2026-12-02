# Inventario Completo y Análisis Científico de los `30` Modelos Históricos V14

> **Resumen ejecutivo:** Este documento presenta la matriz íntegra y 100 % verificada de los **`30` modelos históricos completos** entrenados durante la campaña MARS-TITAN V14 sobre los cuatro universos oficiales (`CN moderno`, `US moderno`, `CN continuo`, `US continuo`), leída directamente de `/home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.json` (`generated_utc = 2026-12-02T03:30:34.454021+00:00`). Los `30/30` modelos cuentan con checkpoints `.pt`, predicciones `PRE` y `POST` `.npz`, recibos, telemetría y verificación criptográfica **`SHA-256` al 100 % (`sha256_verified_all = True`, `0` discrepancias)**. Se acompaña de un análisis científico riguroso y honesto que distingue el orden predictivo (`Rank IC`) del rendimiento neto de cartera (`Net Sharpe`), compara la eficiencia de `CN` frente a `US`, cuantifica el impacto sistemático del post-entrenamiento conformal (`PRE → POST`) y documenta por qué `25/30` modelos —y especialmente `F2` y `F4`— fueron frenados antes de desplegar la Ola 1 (`aba58f7b`).

---

## 1. Resumen del inventario verificado (`INDEX.json`)

- **Destino en Google Drive:** `gdrive2:mars-titan-v14/final_classified_models`
- **Total de modelos clasificados:** **`30`** (`30` checkpoints, `30` NPZ `PRE`, `30` NPZ `POST`, `30/30` `SHA-256` verificados, `0` `NaN` en evaluación `ev_raw_nan_count`, `0` cruces de cuantiles `oos_q_crossings`).
- **Distribución por universo:** `CN__moderno = 11`, `US__moderno = 10`, `CN__continuo = 6`, `US__continuo = 3`.
- **Distribución por nodo / hardware:** `colab_f1` (`RTX PRO 6000 G4`) = `14`, `colab_f3` (`RTX PRO 6000 G4`) = `3`, `dgx` (`NVIDIA DGX Spark GB10`) = `13`.
- **Nota metodológica de lectura:** Las métricas de las tablas siguientes corresponden al resumen estructurado del entrenador guardado en `INDEX.json` (vista unificada `PRE` vs `POST`). La auditoría definitiva en 3 vías (`Unified / Equities / Crypto`, `45/45` métricas + `9` protocolos de robustez + `VaR05 CC`) se ejecuta mediante Pack C (`run_master_38metrics_9robustness_v13_fp32.py`, ya verificado en detalle para los primeros 6 modelos en `§22.13.39` y `§22.13.41`).

| Familia | Modelos completados | Universos cubiertos | Fuentes | `SHA-256` |
|---|---:|---|---|:-:|
| `F1_family` (`F1_apex_synthesis`) | `4` | `CN mod`, `CN cont`, `US mod`, `US cont` (**4/4**) | `colab_f1` | `4/4 OK` |
| `F2_family` (`F2_holonic_apex`) | `2` | `CN mod`, `US mod` | `colab_f1` | `2/2 OK` |
| `F3_family` (`F3_apex_synthesis`) | `3` | `CN mod`, `CN cont`, `US mod` | `colab_f3` | `3/3 OK` |
| `F4_family` (`F4_apex_synthesis`) | `2` | `CN mod`, `US mod` | `colab_f1` | `2/2 OK` |
| `F5_family` (`F5_apex_synthesis`) | `2` | `CN mod`, `US mod` | `colab_f1` | `2/2 OK` |
| `3MEM_family` (`3MEM_M8_apex_synthesis`) | `2` | `CN mod`, `US mod` | `colab_f1` | `2/2 OK` |
| `OMNI_5FAM_APEX` (`MARS_TITAN_OMNI_5FAM_APEX`) | `2` | `CN mod`, `US mod` | `colab_f1` | `2/2 OK` |
| `V12_5_family` (`V12_5_SYMPLECTIC_FISHER_MCJEPA`) | `4` | `CN mod`, `CN cont`, `US mod`, `US cont` (**4/4**) | `dgx` | `4/4 OK` |
| `V12_6_family` (`V12_6_DUALPATH`) | `4` | `CN mod`, `CN cont`, `US mod`, `US cont` (**4/4**) | `dgx` | `4/4 OK` |
| `V12_7_family` (`DFL_PARETO_APEX`, `DFL_SYMP_MOE`) | `5` | `CN mod` (2), `CN cont` (2), `US mod` (1) | `dgx` | `5/5 OK` |
| **Total** | **`30`** | **4 universos oficiales (`seed = 42`)** | `17 G4 + 13 DGX` | **`30/30 OK`** |

---

## 2. Matriz completa de los `30` modelos por universo (`100 %` datos reales de `INDEX.json`)

*(Ordenados por `POST SR1x` descendente dentro de cada universo. Columnas: `ep (best)` = épocas ejecutadas y mejor época en validación; `PRE_IC` / `POST_IC` = Spearman Rank IC OOS; `SR1x/2x/3x` = Sharpe neto anualizado a `1×`, `2×` y `3×` costes de fricción FM-8; `MaxDD` = caída máxima a `1×`; `TO` = rotación media diaria; `Cov80/90` = cobertura empírica de intervalos nominales `80 % / 90 %`.)*

### 2.1 Universo `CN moderno` (`2000–2023`, `11` modelos)

| Modelo | Anchura / Config | Fuente | `ep (best)` | Motivo de parada | `wall_s` | `PRE_IC` | `POST_IC` | `POST_ICIR` | `SR1x (PRE -> POST)` | `POST_SR2x` | `POST_SR3x` | `POST_MaxDD` | `ECE (PRE -> POST)` | `POST_F1` | `POST_MCC` | `POST_TO` | `Cov80/Cov90` | `SHA` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| `F5_apex_synthesis` | `384` | `colab_f1` | `6 (2)` | `erank_collapse_guard` | `21032s` | `0.06339` | `0.06396` | `0.9602` | `+9.534 -> +12.595` | `+8.067` | `+3.553` | `0.64%` | `0.13457 -> 0.00701` | `0.5263` | `+0.0435` | `0.5282` | `0.7995/0.8992` | `OK` |
| `F3_apex_synthesis` | `768` | `colab_f3` | `6 (2)` | `erank_collapse_guard` | `17816s` | `0.05857` | `0.05252` | `0.8781` | `+7.371 -> +10.709` | `+5.443` | `+0.207` | `0.49%` | `0.15753 -> 0.00722` | `0.5131` | `+0.0336` | `0.4910` | `0.8046/0.9055` | `OK` |
| `F1_apex_synthesis` | `768` | `colab_f1` | `6 (1)` | `erank_collapse_guard` | `12224s` | `0.05524` | `0.05505` | `0.8507` | `+7.773 -> +10.130` | `+3.286` | `-3.493` | `0.69%` | `0.14982 -> 0.00751` | `0.5353` | `+0.0313` | `0.7205` | `0.8026/0.9034` | `OK` |
| `3MEM_M8_apex_synthesis` | `768` | `colab_f1` | `6 (5)` | `erank_collapse_guard` | `1326s` | `0.05535` | `0.05369` | `0.8274` | `+4.461 -> +9.497` | `+4.448` | `-0.602` | `0.79%` | `0.14006 -> 0.00840` | `0.5088` | `+0.0321` | `0.5311` | `0.8021/0.9024` | `OK` |
| `MARS_TITAN_OMNI_5FAM_APEX` | `384` | `colab_f1` | `9 (2)` | `overfit_gap_guard_warmdown` | `15137s` | `0.07143` | `0.06671` | `1.0899` | `+6.797 -> +9.424` | `+4.249` | `-0.904` | `0.66%` | `0.15361 -> 0.00765` | `0.5208` | `+0.0438` | `0.4841` | `0.8038/0.9040` | `OK` |
| `V12_6_DUALPATH` | `D256` | `dgx` | `3 (2)` | `erank_collapse_guard` | `1838s` | `0.04220` | `0.05219` | `0.6429` | `-0.478 -> +3.768` | `+1.585` | `-0.587` | `2.54%` | `0.01418 -> 0.00857` | `0.5233` | `+0.0390` | `0.2490` | `0.7992/0.8996` | `OK` |
| `V12_7_DFL_PARETO_APEX` | `PARETO_APEX` | `dgx` | `4 (3)` | `erank_collapse_guard` | `921s` | `0.03750` | `0.03268` | `0.3717` | `+14.588 -> +3.651` | `+1.316` | `-1.009` | `2.18%` | `0.00228 -> 0.01158` | `0.4818` | `+0.0188` | `0.2461` | `0.7994/0.8996` | `OK` |
| `V12_7_DFL_SYMP_MOE` | `SYMP_MOE` | `dgx` | `4 (4)` | `erank_collapse_guard` | `3492s` | `0.04140` | `0.04545` | `0.4947` | `+13.963 -> +2.682` | `+0.333` | `-2.012` | `2.04%` | `0.00104 -> 0.00664` | `0.4966` | `+0.0266` | `0.3328` | `0.7992/0.8996` | `OK` |
| `V12_5_SYMPLECTIC_FISHER_MCJEPA` | `S_17M` | `dgx` | `11 (7)` | `patience` | `4261s` | `0.08822` | `0.08299` | `0.7066` | `+1.470 -> +2.520` | `+0.941` | `-0.645` | `3.08%` | `0.02154 -> 0.01192` | `0.4418` | `+0.0558` | `0.2389` | `0.7994/0.8992` | `OK` |
| `F4_apex_synthesis` | `768` | `colab_f1` | `6 (1)` | `erank_collapse_guard` | `22320s` | `0.03336` | `0.03487` | `0.4611` | `-4.958 -> +0.785` | `-2.010` | `-4.786` | `4.09%` | `0.15269 -> 0.00792` | `0.5130` | `+0.0165` | `0.3631` | `0.7994/0.8992` | `OK` |
| `F2_holonic_apex` | `384` | `colab_f1` | `6 (2)` | `erank_collapse_guard` | `12590s` | `0.05048` | `0.05038` | `0.4305` | `+0.122 -> +0.514` | `-0.203` | `-0.905` | `3.78%` | `0.10222 -> 0.00589` | `0.5242` | `+0.0429` | `0.1021` | `0.7994/0.8992` | `OK` |

### 2.2 Universo `US moderno` (`2000–2023`, `10` modelos)

| Modelo | Anchura / Config | Fuente | `ep (best)` | Motivo de parada | `wall_s` | `PRE_IC` | `POST_IC` | `POST_ICIR` | `SR1x (PRE -> POST)` | `POST_SR2x` | `POST_SR3x` | `POST_MaxDD` | `ECE (PRE -> POST)` | `POST_F1` | `POST_MCC` | `POST_TO` | `Cov80/Cov90` | `SHA` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| `F1_apex_synthesis` | `512` | `colab_f1` | `6 (5)` | `erank_collapse_guard` | `11754s` | `0.07267` | `0.06303` | `0.9353` | `+9.253 -> +11.332` | `+5.408` | `-0.284` | `0.73%` | `0.12403 -> 0.01008` | `0.5638` | `+0.0224` | `0.5194` | `0.8024/0.9011` | `OK` |
| `F5_apex_synthesis` | `256` | `colab_f1` | `6 (6)` | `erank_collapse_guard` | `17124s` | `0.05003` | `0.03207` | `0.6596` | `+4.452 -> +10.521` | `+4.578` | `-1.294` | `0.64%` | `0.09513 -> 0.00771` | `0.5497` | `+0.0591` | `0.3312` | `0.8005/0.8991` | `OK` |
| `F3_apex_synthesis` | `384` | `colab_f3` | `6 (2)` | `erank_collapse_guard` | `20075s` | `0.06042` | `0.05225` | `0.7380` | `+8.668 -> +9.811` | `+3.647` | `-2.328` | `0.90%` | `0.13311 -> 0.00449` | `0.5285` | `-0.0006` | `0.5910` | `0.8017/0.8998` | `OK` |
| `3MEM_M8_apex_synthesis` | `256` | `colab_f1` | `6 (6)` | `erank_collapse_guard` | `15230s` | `0.06234` | `0.05536` | `0.7967` | `+8.783 -> +9.714` | `+3.967` | `-1.597` | `1.08%` | `0.12913 -> 0.00663` | `0.5439` | `+0.0193` | `0.5725` | `0.8005/0.8992` | `OK` |
| `MARS_TITAN_OMNI_5FAM_APEX` | `512` | `colab_f1` | `6 (5)` | `erank_collapse_guard` | `14155s` | `0.05660` | `0.04844` | `0.6884` | `+4.702 -> +7.730` | `-1.235` | `-9.589` | `1.19%` | `0.11016 -> 0.00707` | `0.5234` | `+0.0260` | `0.5553` | `0.8005/0.8991` | `OK` |
| `V12_7_DFL_PARETO_APEX` | `PARETO_APEX` | `dgx` | `4 (4)` | `erank_collapse_guard` | `16871s` | `0.03891` | `0.03527` | `0.6899` | `+7.003 -> +6.786` | `+2.317` | `-2.001` | `0.72%` | `0.02885 -> 0.00722` | `0.5420` | `+0.0426` | `0.2978` | `0.8007/0.8994` | `OK` |
| `F4_apex_synthesis` | `256` | `colab_f1` | `6 (1)` | `erank_collapse_guard` | `19268s` | `0.02640` | `0.01192` | `0.2303` | `-0.201 -> +4.535` | `+0.462` | `-3.616` | `1.61%` | `0.11273 -> 0.00609` | `0.5455` | `+0.0079` | `0.4175` | `0.8005/0.8992` | `OK` |
| `V12_5_SYMPLECTIC_FISHER_MCJEPA` | `S_17M` | `dgx` | `9 (5)` | `patience` | `10192s` | `0.03445` | `0.03736` | `0.6958` | `-5.789 -> +0.575` | `-0.885` | `-2.326` | `4.50%` | `0.09703 -> 0.00318` | `0.5600` | `+0.0164` | `0.2225` | `0.8005/0.8992` | `OK` |
| `F2_holonic_apex` | `256` | `colab_f1` | `6 (6)` | `erank_collapse_guard` | `11860s` | `0.03115` | `0.02006` | `0.2983` | `-4.484 -> -0.507` | `-3.123` | `-5.492` | `7.50%` | `0.12336 -> 0.00650` | `0.5903` | `+0.0339` | `0.2081` | `0.8006/0.8992` | `OK` |
| `V12_6_DUALPATH` | `D256` | `dgx` | `3 (1)` | `erank_collapse_guard` | `5158s` | `0.00084` | `-0.01105` | `-0.1263` | `-3.550 -> -1.099` | `-3.320` | `-5.553` | `7.56%` | `0.02660 -> 0.00745` | `0.6190` | `-0.0113` | `0.2470` | `0.8010/0.9007` | `OK` |

### 2.3 Universo `CN continuo` (`1992–2023`, `6` modelos)

| Modelo | Anchura / Config | Fuente | `ep (best)` | Motivo de parada | `wall_s` | `PRE_IC` | `POST_IC` | `POST_ICIR` | `SR1x (PRE -> POST)` | `POST_SR2x` | `POST_SR3x` | `POST_MaxDD` | `ECE (PRE -> POST)` | `POST_F1` | `POST_MCC` | `POST_TO` | `Cov80/Cov90` | `SHA` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| `F3_apex_synthesis` | `768` | `colab_f3` | `6 (2)` | `erank_collapse_guard` | `23647s` | `0.04723` | `0.05102` | `0.7835` | `+9.408 -> +11.455` | `+7.865` | `+4.238` | `0.60%` | `0.14255 -> 0.00701` | `0.5162` | `+0.0223` | `0.4304` | `0.7999/0.9001` | `OK` |
| `F1_apex_synthesis` | `384` | `colab_f1` | `6 (4)` | `erank_collapse_guard` | `15964s` | `0.06322` | `0.05894` | `0.9137` | `+5.590 -> +9.711` | `+5.294` | `+0.888` | `0.69%` | `0.12977 -> 0.00846` | `0.5046` | `+0.0206` | `0.4702` | `0.8032/0.9038` | `OK` |
| `V12_6_DUALPATH` | `D256` | `dgx` | `4 (1)` | `erank_collapse_guard` | `1044s` | `0.08078` | `0.06755` | `0.6590` | `+3.840 -> +3.264` | `+1.894` | `+0.522` | `2.97%` | `0.00734 -> 0.00815` | `0.5277` | `+0.0321` | `0.1830` | `0.8039/0.9046` | `OK` |
| `V12_5_SYMPLECTIC_FISHER_MCJEPA` | `S_17M` | `dgx` | `11 (7)` | `patience` | `5164s` | `0.09547` | `0.09270` | `0.7232` | `+2.676 -> +3.184` | `+1.786` | `+0.383` | `3.11%` | `0.00000 -> 0.01055` | `0.3869` | `+0.0512` | `0.2476` | `0.7994/0.8992` | `OK` |
| `V12_7_DFL_PARETO_APEX` | `PARETO_APEX` | `dgx` | `4 (2)` | `erank_collapse_guard` | `7009s` | `0.05834` | `0.04731` | `0.4578` | `+14.555 -> +1.978` | `-0.329` | `-2.620` | `2.77%` | `0.00027 -> 0.00721` | `0.4999` | `+0.0212` | `0.3584` | `0.7992/0.8996` | `OK` |
| `V12_7_DFL_SYMP_MOE` | `SYMP_MOE` | `dgx` | `4 (3)` | `erank_collapse_guard` | `5167s` | `0.02042` | `0.04531` | `0.3892` | `+14.961 -> +1.626` | `-0.768` | `-3.153` | `3.09%` | `0.00112 -> 0.00487` | `0.4968` | `+0.0291` | `0.4041` | `0.7991/0.8995` | `OK` |

### 2.4 Universo `US continuo` (`1926–2023`, `3` modelos)

| Modelo | Anchura / Config | Fuente | `ep (best)` | Motivo de parada | `wall_s` | `PRE_IC` | `POST_IC` | `POST_ICIR` | `SR1x (PRE -> POST)` | `POST_SR2x` | `POST_SR3x` | `POST_MaxDD` | `ECE (PRE -> POST)` | `POST_F1` | `POST_MCC` | `POST_TO` | `Cov80/Cov90` | `SHA` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| `F1_apex_synthesis` | `512` | `colab_f1` | `6 (6)` | `erank_collapse_guard` | `62005s` | `0.06673` | `0.05845` | `0.8507` | `+7.609 -> +10.073` | `+3.306` | `-3.092` | `0.78%` | `0.12121 -> 0.00577` | `0.5599` | `+0.0442` | `0.5697` | `0.8020/0.9008` | `OK` |
| `V12_5_SYMPLECTIC_FISHER_MCJEPA` | `S_17M` | `dgx` | `5 (1)` | `patience` | `9626s` | `0.00732` | `0.00258` | `0.0331` | `-7.912 -> -2.947` | `-5.416` | `-7.786` | `7.27%` | `0.06627 -> 0.01141` | `0.5795` | `+0.0009` | `0.2816` | `0.8011/0.9008` | `OK` |
| `V12_6_DUALPATH` | `D256` | `dgx` | `3 (1)` | `erank_collapse_guard` | `22028s` | `0.01429` | `0.01177` | `0.2218` | `-13.893 -> -4.885` | `-12.136` | `-19.295` | `8.25%` | `0.43871 -> 0.00745` | `0.5610` | `-0.0273` | `0.5204` | `0.8006/0.8993` | `OK` |

---

## 3. Análisis científico honesto (hallazgos clave para la defensa del TFM)

### 3.1 `Rank IC` frente a `Net Sharpe`: por qué ordenar bien no basta por sí solo

Uno de los hallazgos más instructivos de estos `30` modelos es la **disociación estructural entre la correlación de rangos (`Rank IC`) y el Sharpe neto después de costes (`SR1x/2x/3x`)**:

- **`V12.5 S_17M` logra el récord absoluto de `Rank IC` puro en China** (`0,09547 → 0,09270` en `CN continuo` y `0,08822 → 0,08299` en `CN moderno`), entrenando `11` épocas con `MC-JEPA`. Sin embargo, su Sharpe neto `POST SR1x` se queda en `+3,184` y `+2,520`, con `MaxDD` de `3,08–3,11 %`.
- En contraste, **`F5_apex_synthesis CN moderno`** (`POST Rank IC = 0,06396`, `ICIR = 0,9602`) alcanza **`POST SR1x = +12,595`, `SR2x = +8,067`, `SR3x = +3,553`** y `MaxDD = 0,64 %`, y **`F3_apex_synthesis CN continuo`** (`POST Rank IC = 0,05102`) alcanza **`POST SR1x = +11,455`, `SR2x = +7,865`, `SR3x = +4,238`** y `MaxDD = 0,60 %`.
- **Explicación económica:** El `Rank IC` pondera por igual los aciertos en la parte media de la distribución y en días de baja dispersión, mientras que el Sharpe neto de una cartera ponderada por liquidez/volatilidad depende de la **estabilidad diaria (`ICIR`: `0,85–1,09` en `F1`/`F3`/`F5`/`OMNI` frente a `0,71–0,72` en `V12.5`)**, de la **concentración de señal en las colas líquidas** y de la **rotación efectiva**.
- **Comportamiento singular de `V12.7` (DFL Sharpe):** En `CN`, `V12.7` logra **`PRE SR1x = +13,963 .. +14,961`** (y `PRE SR3x = +9,936 .. +11,068`) gracias a que su pérdida DFL optimiza directamente el Sharpe neto con costes durante el entrenamiento; sin embargo, al pasarle el alineador genérico `POST` basado en rangos, su `SR1x` cae a `+1,626 .. +3,651` porque la transformación no lineal altera las ponderaciones finas aprendidas en extremo a extremo. Esta observación valida empíricamente el planteamiento de nuestra **Hipótesis H2**: en `V12.7`, las salidas `PRE` y `POST` deben compararse por separado.

### 3.2 Asimetría de eficiencia de mercado: `CN` frente a `US`

El contraste entre los dos mercados reproduce un resultado clásico de las finanzas empíricas con extraordinaria consistencia a través de las diez familias:
- **China (`CN`, acciones A + cripto):** mayor participación minorista, mayor dispersión transversal y presencia ahora real de fundamentales PIT (`BaoStock + CNINFO`), lo que permite a varias familias mantener Sharpe neto positivo incluso a **`3×` costes** (`F3 CN cont +4,238`, `F5 CN mod +3,553`, `F1 CN cont +0,888`, `V12.6 CN cont +0,522`, `V12.5 CN cont +0,383`).
- **Estados Unidos (`US`, mercado institucional altamente eficiente):** la señal residual es más estrecha y la fricción de rotación castiga severamente cualquier exceso de ruido. Aun así, **`F1_apex_synthesis`** demuestra consistencia sobresaliente en **`4/4` universos** (`US moderno`: `POST Rank IC = 0,06303, ICIR = 0,9353, SR1x = +11,332, SR2x = +5,408`; `US continuo 1926–2023`: `POST SR1x = +10,073, SR2x = +3,306`), seguido de cerca en `US moderno` por **`F5`** (`SR1x = +10,521, SR2x = +4,578`), **`F3`** (`SR1x = +9,811, SR2x = +3,647`), **`3MEM_M8`** (`SR1x = +9,714, SR2x = +3,967`, `POST Rank IC = 0,05536`), **`OMNI_5FAM`** (`SR1x = +7,730`) y **`V12.7 PARETO_APEX`** (`SR1x = +6,786, SR2x = +2,317`). En cambio, `V12.5` y `V12.6` sufren en `US continuo` (`1926–2023`, donde el cambio estructural de 98 años exige una memoria más rica y `V12.6` registró `val_score = -593.540.069,28` antes de cortarse en época 3).

### 3.3 Impacto sistemático del post-entrenamiento conformal (`PRE → POST`)

En el conjunto de los `30` modelos (resolviendo directamente el diagnóstico de escala de la Entrega 2, §4.2.4):
1. **Calibración probabilística (`ECE`):** el error de calibración esperado cae de `0,095–0,158` en `PRE` a **`0,00318–0,01192`** en `POST` (reducciones del **`-75 %` al `-96 %`** en todas las familias `F1`–`F5`, `3MEM` y `OMNI`).
2. **Cobertura conformal exacta y `0` cruces:** los `30/30` modelos quedan clavados en **`Cov80 ∈ [0,7991, 0,8046]`** (objetivo nominal `0,80`) y **`Cov90 ∈ [0,8991, 0,9055]`** (objetivo nominal `0,90`), con **`0` cruces de cuantiles** en los 30 modelos.
3. **Recorte de rotación y rescate de Sharpe `2×`:** en `F1`–`F5`/`3MEM`/`OMNI`, la rotación media desciende drásticamente (por ejemplo `F1 US moderno`: `0,8951 → 0,5194`; `F5 US moderno`: `0,9858 → 0,3312`), revirtiendo `SR2x` de fuertemente negativo en `PRE` a claramente positivo en `POST` (en `F1 US mod`: `-1,471 → +5,408`; en `F5 US mod`: `-13,506 → +4,578`).

### 3.4 Por qué `F2` y `F4` (y `25/30` modelos) quedaron por debajo de su potencial pre-parche Ola 1

Es imprescindible presentar con transparencia en la defensa por qué `F2_holonic_apex` y `F4_apex_synthesis` arrojaron cifras débiles en esta tanda histórica (`F2`: `SR1x +0,514 CN / -0,507 US`; `F4`: `SR1x +0,785 CN / +4,535 US`):
1. **Parada prematura generalizada (`25/30` modelos):** todos los modelos `F1`–`F5`/`3MEM`/`OMNI US` (`ep = 6`) y `V12.6`/`V12.7` (`ep = 3..4`) fueron cortados por el fallo `erank_collapse_guard` antes de entrar en WSD *warmdown* o SWA (excepto `OMNI CN moderno`, que alcanzó `ep = 9`, y los cuatro `V12.5` sin esa guarda). En particular, `F2 US moderno`, `F1 US continuo`, `F5 US moderno`, `3MEM_M8 US moderno` y `V12.7` (`US mod` / `CN mod`) fueron detenidos **en la misma época en la que batían su récord de validación**.
2. **Defectos numéricos específicos ya diagnosticados y cerrados en Ola 1 (`aba58f7b`):**
   - En **`F2_holonic_apex`**, `hrr_hopfield.slot_vals` sin cota RMS alimentó la pérdida `O(h^4)` de `vicreg_covariance_loss` (`2,81e31`) y, al faltar `found_inf`, corrompió `75.480` pesos en `F2 CN` (`best_ep = 2`, épocas `4–6` muertas, `PRE CRPS = 0,1213`).
   - En **`F4_apex_synthesis`**, `agc_mode="off"` + `slot_vals` sin cota llevaron a recortar el `97,7–99,0 %` de los pasos (`grad_norm = 1,69e7`, `best_ep = 1`).
3. **Consecuencia metodológica:** Estos `30` modelos conforman una línea base histórica verificada de altísimo valor, mientras que el **estudio controlado `2020–2023`** (ejecutado íntegramente tras Ola 1 `aba58f7b` + Ola 2) medirá a `F1`–`F5`, `3MEM_M8`, `OMNI_5FAM`, `V12.5`–`V12.7` y los `16` rivales en igualdad real sin paradas falsas ni explosiones numéricas.

# Protocolo del Estudio Controlado `2020–2023` (Entregable 3) y Mapeo Directo con la Entrega 2

> **Resumen ejecutivo:** Este documento formaliza la conexión directa entre la **Segunda Entrega del TFM** (`Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf`, UNIR, 9 de noviembre de 2026) y el **estudio controlado multi-régimen `2020–2023`** diseñado para el **Entregable 3**. Manteniendo exactamente el mismo año de evaluación fuera de muestra (**`2023`**, sello duro `< 2024-01-01` `epoch_day < 19723`, periodo `2024` estrictamente cerrado), el protocolo compara en condiciones 100 % idénticas y sobre el **100 % de los activos reales sin submuestreo** de `dataset_v14_complete` (`US`: `1.006` sesiones / `9.092.852` filas; `CN`: `970` sesiones / `4.612.489` filas) a los **`10` campeones MARS-TITAN** frente a los **`16` competidores oficiales**, aplicando el evaluador severo *fail-closed* de **`45` métricas**, **`9` protocolos de robustez** y *bootstrap* circular por bloques.

---

## 1. Trazabilidad exacta: Entrega 2 → Entregable 3

La tabla siguiente mapea punto por punto las decisiones metodológicas, hallazgos y huecos declarados en `Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf` (§3.3, §4.1.4, §4.2, §4.3 y §5.2) con su resolución técnica y experimental en el Entregable 3:

| Sección de Entrega 2 | Qué establecía o dejaba pendiente la Entrega 2 | Cómo se ejecuta y supera en Entregable 3 (V14) |
|---|---|---|
| **§3.3.1–3.3.2 (Enfoque y protocolo temporal, pp. 17–18)** | Ventanas temporales sucesivas sin mezcla de etiquetas entre fronteras; separación `train / val / cal / test`; **`2023` como periodo OOS de desarrollo** y **`2024` cerrado** hasta la evaluación final única. | Respetado al 100 %: `train (2020–2021) → val (2022 H1) → cal (2022 H2) → test OOS (2023)` con **embargo de `5` sesiones** (`DEFAULT_EMBARGO_SESSIONS = 5`), sello duro `epoch_day < 19723` verificado en todos los puntos de entrada/salida y **`holdout_2024` 100 % cerrado**. |
| **§3.3.3 y Tabla 3 (Cómo se evalúa, pp. 19–20)** | `Session-MAE` como métrica principal de escala, `IC` / `Rank IC` como contraste de ordenación, *bootstrap* circular por bloques de `16` días (`2.000` réplicas, sensibilidad `8` y `32` días), corrección simultánea **Romano–Wolf** y comprobación de **Holm**, calibración CQR solo en `cal` y referencia obligatoria **`Zero`**. | Todo preservado y ampliado al evaluador maestro *fail-closed* de **`45` métricas** (`REQUIRED_44_METRICS` en 5 grupos: Error puntual, Clasificación/Calibración, Alfa transversal, Economía/Riesgo e Incertidumbre/Colas con `VaR05` Kupiec + Christoffersen `CC`), **`9` protocolos de robustez** (incluido Protocolo `9b` sobre entradas `X` reales) y test de **Diebold–Mariano HAC**. |
| **§4.1.1 y §4.2.1 (Datos `v3.1`, pp. 21–22, 32–33)** | `5.023` activos (`4.213` US + `810` CN), `18.698.976` filas (`2000–2023`), con dos limitaciones señaladas explícitamente en §4.3 y §5.2: **sesgo de supervivencia** de FinMultiTime y **cobertura de fundamentales en China de solo `0,7 %`**. | Reemplazado por **`dataset_v14_complete`** (`18/18` bloques certificados `CERTIFIED FOR FULL TRAINING`, `0` canales muertos/constantes, `0` *phantom-alpha*): `US/modern` (`15.731` activos, `32.008.619` filas, `physics_dim = 2.031`) y `CN/modern` (`5.749` activos, `13.969.397` filas, `physics_dim = 1.937`, con fundamentales PIT reales de BaoStock `99–100 %` y `5,90M` comunicados CSRC de CNINFO). |
| **§4.1.4 y Tabla 5 (Soluciones comparadas, p. 31)** | Comparaciones por pares con un solo cambio frente a control propio (`Transformer vs Titans-MAC`, `M0..M3`, red de áreas, grupos de activos vs barajados, cualquier modelo vs `Zero`). | Ejecución controlada en paridad total de las `10` arquitecturas propias (`F1`–`F5`, `3MEM_M8`, `OMNI_5FAM`, `V12.5`, `V12.6`, `V12.7`) frente a `Zero`, `CompactTransformer` y otros `14` competidores oficiales SOTA (`16` en total), más ablaciones de Tier 2 y Protocolo 7 (`--ablate-blocks`). |
| **§4.2.4 (Diagnóstico de escala, pp. 35–36)** | Ninguna referencia mejoraba a `Zero` porque predecían amplitudes `65×–165×` excesivas (`λ` mediano `0,015` y `0,006`) y con `64` activos el efecto mínimo detectable era `1,3–11×` mayor que cualquier mejora real. | **Resuelto en dos dimensiones:** (1) potencia estadística máxima usando el **100 % de los activos reales** (`~4.300–5.450` acciones/día en CN y `~7.500–9.900` en US, frente a `64` o `256`); (2) **arquitectura desacoplada `PRE` + `POST` conformal** (`ParetoConformalPostTrainingAligner`, Pack A `311f66b7`), contrastada frente al brazo end-to-end `V12.7` DFL (Hipótesis H1/H2). |
| **§4.2.5–4.2.6 (Criba declarada y RL sintético, pp. 37–38)** | Criba de 22 variantes y evaluación con datos reales pendientes; políticas RL probadas solo en mundos sintéticos de 16 activos. | En V14 las familias y variantes completas ya se entrenan y evalúan sobre datos reales históricos (`30` modelos completos ya archivados) y en el estudio controlado `2020–2023` post-parches Ola 1 (`aba58f7b`) + Ola 2. |

---

## 2. Diseño exacto de la ventana controlada multi-régimen `2020–2023`

### 2.1 Por qué `2020–2023` (`4` años completos, `US` y `CN`, 100 % activos reales)

La ventana `2020–2023` reúne tres propiedades metodológicas decisivas para el Entregable 3:
1. **Diversidad extrema de regímenes en cuatro años consecutivos:** incluye el desplome pandémico de **COVID-19 (2020 Q1)**, la expansión alcista de alta liquidez (**2020–2021**), el choque inflacionario y el mercado bajista por subidas de tipos de interés (**2022**), y la recuperación heterogénea con dispersión sectorial y presión macroeconómica distinta entre EE. UU. y China (**2023**).
2. **Idéntico año de evaluación OOS (`2023`) que la Entrega 2:** garantiza comparabilidad directa y transparente con el desarrollo previo sin tocar el periodo sellado `2024`.
3. **Máxima densidad multimodal y cobertura real sin submuestreo:** en `2020–2023` las noticias, los fundamentales PIT (`SEC EDGAR` en US y `BaoStock + CNINFO` en CN), los bloques intradía (`intraday_10tf_v2`, `intraday_traj_v2`) y el contexto cripto (`431` activos sin sesgo de supervivencia) alcanzan su mayor cobertura histórica real.

### 2.2 Cortes exactos verificados en `dataset_v14_complete` (`v14_window_2020_2023`, `epoch_day < 19723`)

Cifras extraídas directamente de los manifiestos binarios verificados en `/home/gpic/.local/state/mars-titan/dataset_v14_complete/store/{CN,US}/modern/manifest.json` y del diseño sin duplicación (`#1459`, `0 GiB` de disco extra mediante cortes *zero-copy* `SessionSequence.from_store` y **`gap = 6` = `1` sesión de purga + `5` sesiones de embargo** entre particiones):

| Mercado | Partición (Régimen) | Rango exacto de fechas | Sesiones (brutas / efectivas con `gap=6`) | Filas brutas activo-sesión | Media `N`/sesión | Mín. / Máx. `N` |
|---|---|---|---:|---:|---:|---:|
| **`CN`** (`physics_dim = 1.937`) | **`train`** (COVID + expansión `2020–2021`) | `2020-01-02 .. 2021-12-31` *(ef.: `..2021-12-23`)* | **`486` / `480`** | `2.093.878` | `4.308,4` | `3.824 / 4.899` |
| **`CN`** | **`val`** (Bajista inflacionario `2022 H1`) | `2022-01-04 .. 2022-06-30` *(ef.: `..2022-06-22`)* | **`117` / `111`** | `582.526` | `4.978,9` | `4.899 / 5.043` |
| **`CN`** | **`cal`** (Ajuste conformal `2022 H2`) | `2022-07-01 .. 2022-12-30` *(ef.: `..2022-12-22`)* | **`125` / `119`** | `642.281` | `5.138,2` | `5.033 / 5.222` |
| **`CN`** | **`test OOS`** (Evaluación `2023`) | `2023-01-03 .. 2023-12-29` | **`242` / `242`** | `1.293.804` | `5.346,3` | `5.221 / 5.454` |
| **`CN`** | **Total ventana `2020–2023`** | `2020-01-02 .. 2023-12-29` (`max_day = 19720 < 19723`) | **`970` / `952`** | **`4.612.489`** | `4.755,1` | `3.824 / 5.454` |
| **`US`** (`physics_dim = 2.031`) | **`train`** (COVID + expansión `2020–2021`) | `2020-01-02 .. 2021-12-31` *(ef.: `..2021-12-22`)* | **`505` / `499`** | `4.223.708` | `8.363,8` | `7.465 / 9.474` |
| **`US`** | **`val`** (Bajista inflacionario `2022 H1`) | `2022-01-03 .. 2022-06-30` *(ef.: `..2022-06-22`)* | **`124` / `118`** | `1.193.518` | `9.625,1` | `9.446 / 9.798` |
| **`US`** | **`cal`** (Ajuste conformal `2022 H2`) | `2022-07-01 .. 2022-12-30` *(ef.: `..2022-12-21`)* | **`127` / `121`** | `1.232.553` | `9.705,1` | `9.476 / 9.859` |
| **`US`** | **`test OOS`** (Evaluación `2023`) | `2023-01-03 .. 2023-12-29` | **`250` / `250`** | `2.443.073` | `9.772,3` | `9.644 / 9.908` |
| **`US`** | **Total ventana `2020–2023`** | `2020-01-02 .. 2023-12-29` (`max_day = 19720 < 19723`) | **`1.006` / `988`** | **`9.092.852`** | `9.038,6` | `7.465 / 9.908` |

**Reglas de aislamiento aplicadas en todos los entrenadores (`5families`, `V12.5/6/7`, `rivals_v13`):**
- Brazo canónico independiente **`v14_window_2020_2023`** (nombre corto `window_2020_2023`, archivado automáticamente en `<MKT>__window_2020_2023/seed_42/` con **cero colisión** respecto a los `30` modelos de `moderno` y `continuo`).
- Purga + embargo causal de **`gap = 6` sesiones** (`1` purga + `DEFAULT_EMBARGO_SESSIONS = 5`) entre fronteras `train|val`, `val|cal` y `cal|test`.
- Todos los entrenamientos arrancan **únicamente tras superar la auditoría dual de la Ola 2** (parches Ola 1 `aba58f7b` + Ola 2), garantizando `0` paradas falsas `erank_collapse_guard`, `0` explosiones de gradiente en `F2`/`F4`/`F5`/`V12.7` y pleno acceso a WSD + SWA.
- **Nivel 1 (obligatorio antes de `12:30 CET`):** los **`10` campeones MARS-TITAN** (`F1_apex_synthesis`, `F2_holonic_apex`, `F3_apex_synthesis`, `F4_apex_synthesis`, `F5_apex_synthesis`, `3MEM_M8_apex_synthesis`, `MARS_TITAN_OMNI_5FAM_APEX`, `V12_5_SYMPLECTIC_FISHER_MCJEPA`, `V12_6_DUALPATH`, `V12_7_DFL_PARETO_APEX`/`V12_7_DFL_SYMP_MOE`) + los **`16` rivales oficiales** en **ambos mercados (`US` y `CN`)**.
- **Nivel 2 (todo el margen remanente hasta `12:30 CET`):** variaciones arquitectónicas clave y ablaciones (`F1..F5` variaciones y `V12.5` ablaciones sin innovaciones).

---

## 3. Catálogo completo de las `45` métricas obligatorias y los `9` protocolos de robustez

Definido y aplicado en modo *fail-closed* por [`scripts/run_master_38metrics_9robustness_v13_fp32.py`](../../../scripts/run_master_38metrics_9robustness_v13_fp32.py) (`--strict-all-models --run-all-robustness`) y [`src/mars_titan/evaluation/master_38metrics_robustness_audit_v12.py`](../../../src/mars_titan/evaluation/master_38metrics_robustness_audit_v12.py) sobre las tres vistas **`Unified`**, **`Equities`** y **`Crypto`**:

### 3.1 Las `45` métricas institucionales (`REQUIRED_44_METRICS`, líneas 89–140)

| Grupo | Cantidad | Métricas exactas exigidas (`0` NaN, `0` cruces de cuantiles) |
|---|---:|---|
| **A. Error puntual** | `6` | `session_mae` *(principal Entrega 2)*, `pooled_mae`, `rmse`, `mse`, `oos_r2`, `mase` *(más `oos_r2_demeaned` y `mase_vs_zero` como diagnóstico)* |
| **B. Clasificación y calibración probabilística** | `11` | `directional_accuracy`, `precision`, `recall`, `f1_score`, `macro_f1`, `balanced_accuracy`, `mcc`, `auc_roc`, `log_loss`, `brier_score`, `ece` *(más `mce` y `auc_roc_score`)* |
| **C. Alfa transversal (*Cross-Sectional*)** | `4` | `rank_ic` *(Spearman medio por sesión)*, `icir`, `neutralized_ic` *(tras neutralización factorial ajustada antes de `target_valid`)*, `top_quintile_spread_bps` |
| **D. Economía y riesgo de cartera** | `14` | `sharpe_1x`, `sharpe_2x`, `sharpe_3x`, `max_drawdown`, `cagr`, `sortino`, `win_rate`, `expectancy_bps`, `calmar`, `profit_factor`, `turnover`, `net_return_ann`, `jensens_alpha_ann`, `cvar_95` |
| **E. Incertidumbre, intervalos y *backtesting* de colas** | `10` | `crps`, `pinball_mean`, `pinaw_80`, `pinaw_90`, `picp_80`, `picp_90`, `var05_rate`, `var05_kupiec_p`, `var05_christoffersen_p`, `var05_cc_p` *(con puerta binaria `var05_cc_pass` y balance exacto de Markov `n00..n11`)* |
| **Total exigido** | **`45`** | **Evaluado en `3` cortes (`Unified`, `Equities`, `Crypto`) + `PRE` vs `POST` + `MARS_TITAN_GRAND_V13_ENSEMBLE` (solo modelos MARS-TITAN, `0` rivales)** |

### 3.2 Los `9` protocolos de robustez + inferencia estadística

1. **Protocolo 1 — Análisis *Walk-Forward* (`Q1..Q4`):** divide `2023` en 4 trimestres cronológicos y audita estabilidad de `Rank IC`, `Sharpe 1x/2x`, `F1`, `MCC`, `MDD`, `CRPS` y `ECE` por trimestre (`positive_ic_quarters`, `min_quarter_ic`).
2. **Protocolo 2 — Evaluación OOS completa + significación estadística:** las `45` métricas acompañadas de contraste **Diebold–Mariano HAC** (`diebold_mariano_hac`) y *bootstrap* circular por bloques (`16` días, `2.000` réplicas, sensibilidad `8`/`32` días) con corrección simultánea **Romano–Wolf** y **Holm** frente a `Zero` y `CompactTransformer`.
3. **Protocolo 3 — Generalización entre mercados y brazos:** consistencia simultánea en `US` vs `CN` (y en el archivo histórico, `moderno` vs `continuo`).
4. **Protocolo 4 — Robustez por regímenes de mercado:** estratificación OOS en cuatro subconjuntos (`Bull` `r_m > 0`, `Bear` `r_m <= 0`, `HighVol` por encima de mediana, `LowVol` por debajo).
5. **Protocolo 5 — Pruebas de estrés extremo:** evaluación aislada sobre el **peor `5 %` de días de desplome** (`Worst5Pct_CrashDays`) y el **peor `5 %` de días de choque de volatilidad** (`Top5Pct_VolShockDays`).
6. **Protocolo 6 — Sensibilidad a costes de transacción:** curva completa en `{0,5×, 1,0×, 1,5×, 2,0×, 3,0×, 5,0×}` de los costes reales FM-8 (`US 5 bps`, `CN 5+10 bps timbre + bloqueo`, `Crypto 8 bps`) + cálculo exacto del **multiplicador de equilibrio (`breakeven_cost_multiplier`)** y **puntos básicos de equilibrio por rotación (`breakeven_bps_per_turnover`)**.
7. **Protocolo 7 — Estudios de ablación:** comparación frente a variaciones arquitectónicas y ablaciones de bloques de características (`--ablate-blocks`, sufijo `__NO_<bloque>`).
8. **Protocolo 8 — Estabilidad multi-semilla:** media, desviación estándar, mínimo y máximo a través de semillas independientes (`s42`, `s101`, `s7` cuando estén disponibles).
9. **Protocolo 9 (`9a` y `9b`) — Perturbación real de datos:**
   - **`9a` (Perturbación de salida):** ruido gaussiano causal `{1 %, 5 %, 10 %}` escalado mediante varianza expansiva de Chan/Welford sin cancelación catastrófica + `10 %` de *dropout* aleatorio de activos por sesión.
   - **`9b` (Perturbación real de entradas `X` desde checkpoint en `FP32`):** recarga el checkpoint `.pt`, verifica primero `strict_replay` contra las predicciones `PRE` archivadas sobre `(day, aid)` e inyecta ruido gaussiano y *dropout* de características directamente en el tensor de entrada `X`.

---

## 4. Hoja de ruta de Fase 4 (Post-Entregable 3 y Defensa Final)

Una vez cerrado y entregado el **Entregable 3** sobre el estudio controlado `2020–2023` (y complementado por el inventario de los `30` modelos históricos completos), la **Fase 4** completará el ciclo científico del TFM con tres líneas estrictamente ordenadas:

1. **Barrido secular completo post-Ola 1 + Ola 2 (`1926–2023` y `1992–2023`):** re-entrenamiento completo sin paradas prematuras de los ganadores seleccionados sobre los 4 universos seculares completos (`US continuo 1926–2023`, `US moderno 2000–2023`, `CN continuo 1992–2023`, `CN moderno 2000–2023`) y ejecución exclusiva en Colab `G4` de la escalera de tamaños `V12_5_SCALE_LADDER` (`S_17M → M_135M → L_1_1B → XL_4B`).
2. **Explotación multi-horizonte intradía (`1m / 5m / 15m / 1h` + `1d`):** aprovechamiento del lago intradía ya sellado `< 2024` (`/home/gpic/.local/state/mars-titan/multiframe_market_lake_v10/`, `zero_synthetic_policy = true`, `88,61 %` cobertura en `4.202` tickers US + minutal CN), primero mediante estratificación de microestructura y atribución causal Protocolo `9b` de `intraday_10tf_v2`, y después con entrenamiento nativo multi-horizonte.
3. **Apertura única e irreversible del periodo sellado `2024` (`holdout_2024`):** tal como se comprometió formalmente en la Entrega 2 (§3.3.2 y §5.2), el año `2024` se abrirá **una sola vez**, con todos los hiperparámetros, candidatos, calibradores y controles congelados de antemano y registrados con hash `SHA-256`, publicando el resultado definitivo íntegro sea favorable o desfavorable.

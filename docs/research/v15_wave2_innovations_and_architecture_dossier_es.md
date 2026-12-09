# MARS-TITAN V15 (Wave-2) — Dossier Científico y Arquitectónico para Tribunal: Innovaciones Matemáticas, Purificación Bitemporal y Núcleo Bare-Metal en IEEE FP32 Estricto

> **Resumen Ejecutivo (2 frases):** Este dossier documenta con rigor matemático y pedagógico los seis pilares de ingeniería científica completados y auditados adversarialmente en la **Ola 2 (Wave-2)** de **MARS-TITAN V15**: la enciclopedia bitemporal reversible de dos grandes corpus históricos (`DS1` `1926→HOY` y `DS2` `2000→HOY`), el acoplamiento interno libre de fugas en las **5 familias canónicas (`F1`–`F5`)**, el núcleo nativo C++20/C++17 con blindaje SSRF RFC 3490, los cuatro módulos de *kernels* Triton para GPUs NVIDIA Blackwell (`sm_120`/`sm_121`) en precisión IEEE `FP32` pura, el motor de preentrenamiento autosupervisado con **CUDA Graphs** de cero sincronizaciones y el *pipeline* de filtrado causal de ruido (*denoising* v2) con calibración conformal selectiva. Cada subsistema ha superado múltiples rondas de auditoría hostil cruzada (`Gemini 4 Neon XHigh` + `Gemini 4 Carbon High`) demostrando **`0.000e+00` de fuga temporal Point-in-Time (PIT)**, **`0.000e+00` de contaminación entre mercados (`FM-8`)** y **`0` instrucciones de precisión reducida (`TF32`/`BF16`/`FP16`/`FP8`)**, dejando la plataforma lista para ejecutar su campaña experimental predictiva.

> [!IMPORTANT]
> **Declaración de Honestidad Científica Brutal (`0` Entrenamientos Predictivos V15 Ejecutados Aún):**
> A fecha de cierre de esta Ola 2 (`2026-12-07`), **se han ejecutado exactamente `0` entrenamientos predictivos de campaña con MARS-TITAN V15**. Siguiendo el protocolo epistemológico del Trabajo de Fin de Máster ([v15_master_scientific_defense_and_audit_ledger.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/v15_master_scientific_defense_and_audit_ledger.md)), este documento **separa de forma tajante** dos planos que jamás deben confundirse ante un tribunal académico:
> 1. **Hechos de ingeniería, exactitud numérica, integridad de datos y aceleración computacional YA MEDIDOS Y CERTIFICADOS en vivo:**
>    - **`384.2×–440.9×`** de aceleración en simulación multiagente reactiva C++20 Structure-of-Arrays (`B=16, omp=16`, y hasta **`994.4×–2,551.1×`** en `WorldStepperV3SoA` por lotes / **`421×–544.6×`** en barridos vectorizados OpenMP multi-mundo) con **`0` bits de discrepancia SHA-256** frente al oráculo exacto en Python.
>    - **`212` binarios compilados de GPU (`cubins`)** para arquitecturas NVIDIA Blackwell (`sm_120` y `sm_121`: `158` vivos en `NVIDIA GB10` + `54` compilados offline para ambas arquitecturas, más `214` variantes en el barrido exhaustivo de *autotuning*) desensamblados instrucción a instrucción con `cuobjdump`, verificando **`44/44` productos matriciales `tl.dot(..., input_precision="ieee")`**, **`0` instrucciones `TF32`/`BF16`/`FP16`/`FP8`** y **`0 B` de derrame de registros a pila (*stack spill*)** en los caminos rápidos principales.
>    - **`43,892` reparaciones reversibles exactas bit a bit en `binary64`** sobre los paneles históricos (`0 / 36,814` discrepancias `uint64` al revertir contra los `memmaps` originales) y **`927` nuevas variables causales ortogonales en `FP64` puro** (`1,257` variables enciclopédicas totales sumadas a las `330` de Wave-1, con `0` pares colineales $|r| > 0.999$), empaquetadas en **`29` ficheros Parquet ZSTD (`231.525 MiB` totales en `wave2_overlays/`)**.
>    - **`78.08×` de reducción de varianza de ruido/atípicos** en el *pipeline* unificado de *denoising* causal (`V15CausalDenoisingPipeline`, `400 × 16` acciones líquidas reales de EE. UU. en `DS2` post-calentamiento, reduciendo el exceso de curtosis de `6.69 → 1.14`, junto con **`5.74×–1,379.2×`** de reducción del error cuadrático medio *reducible* en oráculos controlados).
>    - **`71.50×–103.63×` de aceleración en GPU `NVIDIA GB10`** en el motor de preentrenamiento autosupervisado mediante `PretrainCUDAGraphRunner` (`0` sincronizaciones CPU-GPU por paso y `0.00 ULP` de deriva en el profesor EMA mediante suma compensada Kahan-Knuth `TwoSum`).
>    - **`0.000e+00` de fuga de información futura (PIT)** y **`0.000e+00` de contaminación cruzada entre mercados (`FM-8`)**, manteniendo el conjunto de evaluación final **`Mode B` (`2024-01-01 → HOY`) 100 % sellado y virgen**.
> 2. **Hipótesis predictivas fuera de muestra (*Out-of-Sample*, OOS) PENDIENTES DE VALIDACIÓN EMPÍRICA:**
>    - Determinar cuánto mejoran estas innovaciones las **`45` métricas institucionales** (`Rank IC`, `Sharpe neto 1x/2x/3x` con costes fechados, `CRPS` sobre 19 cuantiles + átomo de ruina, `CVaR-95`, contrastes de calibración de `Kupiec` y `Christoffersen`, `DSR` y `CSCV-PBO`) cuando se ejecuten los entrenamientos multi-semilla de los Escalones 1, 2 (`NVIDIA GB10`) y 3 (`NVIDIA RTX PRO 6000 Blackwell`) frente a controles tabulares purgados (`ARM_0_PURGED_GBDT`) y rivales externos del estado del arte.

---

## 0. Mapa Global de la Arquitectura Wave-2 y Guía Pedagógica de Términos Clave

Antes de entrar en las ecuaciones y demostraciones de cada pilar, conviene establecer en lenguaje llano **cómo encajan las seis piezas de Wave-2** dentro de un sistema cuantitativo institucional y qué significan exactamente los cinco invariantes transversales que gobiernan todo el código.

### 0.1 Los Cinco Invariantes Físicos y Matemáticos de MARS-TITAN V15

1. **Bitemporalidad Estricta (*Point-in-Time*, PIT) y Muro Temporal `Mode A` / `Mode B`:**
   - En finanzas reales, cada dato tiene **dos fechas distintas**: cuándo ocurrió el fenómeno económico (`obs_ts_ns`, por ejemplo, el trimestre fiscal que cerró el 31 de marzo) y el instante exacto en nanosegundos UTC en que el servidor público o el regulador lo publicó y el mercado pudo leerlo sin viajar al futuro (`avail_ts_ns`, por ejemplo, el 28 de septiembre a las 12:00 UTC). Usar la primera fecha en lugar de la segunda introduce **sesgo de anticipación (*lookahead bias*)**: el modelo aparenta adivinar crisis que aún no se habían publicado.
   - Además, dividimos toda la historia en dos cámaras estancas separadas por el corte `SEAL_CUTOFF_TS_NS = 1,704,067,200,000,000,000` (`2024-01-01T00:00:00Z`): **`Mode A` (`< 2024-01-01Z`)** para investigación, selección de variables y validación *walk-forward*, y **`Mode B` (`>= 2024-01-01Z`)** bloqueado criptográficamente (*fail-closed* con `SealViolationError`) hasta el examen final.
2. **Honestidad Tri-Estado de Era (`EraTag ∈ {-1, 0, +1}`):**
   - Cuando entrenamos desde `1926` hasta hoy, muchas fuentes modernas no existían en décadas pasadas (las velas de 1 minuto empiezan en `1992`/`2000`, el mercado cripto 24/7 en `2014`/`2017`, los cortos diarios de FINRA RegSHO en agosto de `2018`). Rellenar con `0.0` un dato inexistente engaña a una red neuronal haciéndole creer que «la inflación o el flujo de cortos valía cero». Por ello, cada variable lleva emparejada una etiqueta entera con signo de 8 bits (`int8`):
     - **`-1` (`ERA_ABSENT`):** la fuente aún no existía o ha expirado; su peso matemático es exactamente `0.0` y su gradiente es `0.0`.
     - **`0` (`STALE_PIT`):** el último dato publicado sigue vigente pero envejece (por ejemplo, un indicador mensual publicado hace 12 días); permanece **ACTIVO** con decaimiento exponencial suave según su antigüedad $\exp(-\Delta t / \tau)$.
     - **`+1` (`FRESH`):** observación recién publicada en la sesión actual; peso completo `1.0`.
3. **Aislamiento Duro entre Mercados e Instrumentos (`FM-8`):**
   - En experimentos previos ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L30)), mezclar acciones de EE. UU. (`XNYS`/`NASDAQ`, liquidación libre, sin límite diario de precio) con acciones clase A de China (`XSHG`/`XSHE`, bloqueo de venta `T+1`, límites diarios `±10 %`/`±20 %`, impuesto de timbre) degradó ambos mercados de forma estadísticamente significativa ($t < -2.5$). Definimos este fallo como **Failure Mode 8 (`FM-8`)**.
   - Para erradicarlo por construcción, cada fila lleva un identificador entero canónico $p = 16 \cdot \text{market\_id} + \text{instrument\_type}$ perteneciente al conjunto cerrado de **9 particiones legales** $\{17, 18, 22, 23, 35, 38, 39, 52, 53\}$ (más `-1` para filas de relleno o *padding*). Ninguna media, varianza, matriz de covarianza, atención transversal ni memoria rápida puede cruzar dos particiones distintas: una perturbación de $+10^7$ en China o Cripto altera en exactamente **`0.000e+00` bits** las predicciones y gradientes de EE. UU.
4. **Ley de Precisión Numérica IEEE-754 `FP32` / `FP64` Pura (`#1934`):**
   - En procesamiento de lenguaje natural se suelen usar formatos recortados de 16 o 19 bits (`BF16`, `FP16`, `TF32`), que conservan solo entre 7 y 10 bits de mantisa (aproximadamente 2 o 3 cifras decimales exactas). En finanzas, donde la relación señal-ruido (*Signal-to-Noise Ratio*, SNR) ronda $0.01\text{–}0.05$ y debemos restar costes de transacción de pocos puntos básicos ($1\text{ bps} = 10^{-4}$) o acumular medias móviles con factor $\tau = 0.9999$, 10 bits de mantisa borran literalmente la señal frente al error de redondeo.
   - La regla `#1934` exige **IEEE-754 `binary32` (`FP32`, 23 bits de mantisa explícita, 24 bits de precisión)** para todos los pesos y activaciones neuronales, con promoción ascendente a **IEEE-754 `binary64` (`FP64`, 53 bits de precisión)** o aritmética entera exacta de 128 bits (`int128`) en reducciones, estadística y simulación. Cualquier intento de activar `TF32`, `BF16`, `FP16`, `FP8` o `autocast` aborta la ejecución de inmediato (*fail-closed*).
5. **Clausura en 5 Familias Arquitectónicas Canónicas (`F1`–`F5`) y Puentes `Single-Zero` (`W_out = 0`):**
   - El sistema admite única y exclusivamente cinco paradigmas matemáticos ortogonales (`F1` Titans/Memoria Rápida, `F2` Fase Holónica $SO(2)$/HRR, `F3` Transformer en Bucle/MoE, `F4` Núcleo Cognitivo Contractive ODE + Herramientas Diferenciables y `F5` Síntesis Agéntica Tabular/Multimodal + Ejecución RL). Todo órgano nuevo se injerta mediante un puente residual cuya última matriz lineal sin sesgo se inicializa exactamente a cero ($W_{\text{out}} = 0$), garantizando que en el instante inicial el modelo base no sufre perturbación alguna (`0.000e+00`), pero recibe gradientes vivos desde el primer paso de retropropagación.

```mermaid
flowchart TD
    subgraph P1["Pilar 1 (W2-A): Enciclopedia Bitemporal DS1 y DS2"]
        RAW["Fuentes Crudas Selladas (1926-2026) y 181 Feeds HTTP 200"]
        REP["Libro Reversible binary64 (43,892 Celdas Reparadas, 0 Bit Diff)"]
        OVL["6 Paquetes Ortogonales FP64 (927 Nuevas Features + EraTag int8)"]
        RAW --> REP --> OVL
    end

    subgraph P6["Pilar 6 (W2-F): Pipeline de Denoising Causal v2 (6 Etapas)"]
        DEN1["Consenso Multimodal 50% Breakdown + MODWT + Kalman Joseph"]
        DEN2["RMT-BBP Real Pura + James-Stein SURE + Pesos KKT Inversos al Ruido"]
        DEN1 --> DEN2
    end

    subgraph P45["Pilares 4 y 5 (W2-D y W2-E): GPU Blackwell IEEE FP32 y SSL Cero-Sync"]
        TRI["4 Modulos Triton sm_120/sm_121 (212 Cubins, 44/44 tl.dot IEEE, 0 TF32)"]
        SSL["PretrainCUDAGraphRunner (0 Syncs, Kahan TwoSum, Mascara 9-Bit Rollback)"]
        TRI --> SSL
    end

    subgraph P2["Pilar 2 (W2-B1 y W2-B2): 5 Familias Canonicas F1-F5 y Entrenador FP32"]
        FAM["F1 Titans | F2 Holonic SO2 | F3 Looped MoE | F4 Neural ODE Tools | F5 Apex"]
        FM8["Aislamiento FM-8 (128 Cubetas, 0.000e+00 Bleed) + Single-Zero W_out=0"]
        FAM --> FM8
    end

    subgraph P3["Pilar 3 (W2-C1 y W2-C2): Nucleo C++20/C++17, Seguridad y Calibracion"]
        CPP["Rollout SoA C++20 i128 Femto-NAV (384x-544.6x, 0-Bit SHA-256 Parity)"]
        CAL["Pareto Aligner C++17 + Conformal/Venn-Abers/RCPS + Guardia SSRF RFC 3490"]
        CPP --> CAL
    end

    OVL -->|"Mode A (< 2024-01-01Z)"| DEN1
    DEN2 -->|"Tensores FP32 Purificados"| TRI
    SSL -->|"Representaciones Latentes"| FAM
    FM8 -->|"12 Horizontes x 19 Cuantiles + Ruina"| CPP
```

---

## 1. Pilar 1 (`W2-A`): Enciclopedia Bitemporal `DS1` (`1926→HOY`) y `DS2` (`2000→HOY`)

### 1.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

Un modelo de aprendizaje profundo financiero es tan fiable como la higiene física y temporal de sus datos históricos. Al auditar celda por celda los archivos históricos crudos que cubren un siglo de mercados en EE. UU. (`DS1`, desde `1926`), el periodo moderno multimodal (`DS2`, desde `2000`), las acciones A de China (`1990+`) y criptoactivos (`2014+`), descubrimos **cuatro patologías graves** que habrían falseado cualquier entrenamiento si no se corregían sin destruir la trazabilidad original:

1. **Corrupciones de escala y unidades en cintas históricas (*contraejemplos reales medidos*):**
   - **El acantilado `100×` de Berkshire Hathaway (`BRK-A`):** hasta el `2013-07-26`, la base histórica pública Quandl WIKI multiplicaba por `100` el volumen de acciones de `BRK-A` (convención antigua de *round-lots*), pasando artificialmente de `24,800` acciones el `2013-07-26` a `300` acciones el `2013-07-29` (un salto espurio de `82.67×`), y dejando además `20` sesiones posteriores (`2013-07-29..2013-08-23`) con el volumen medio diario en dólares (`ADV`) inflado en **`$5.37B`** en vez de **`$53.0M`**. Peor aún: entre el `2018-03-28` y el `2023-12-29` (`1,440` sesiones de `BRK-A` y `1,443` de `BRK-B`), WIKI terminó su cobertura y dejó las cotizaciones en `NaN` y el volumen en `0.0`.
   - **Moneda equivocada en China (`PetroChina 601857.SS`):** la matriz `CN/adv_usd.npy` etiquetaba como dólares estadounidenses (`USD`) cifras que en realidad estaban en yuanes (`CNY`). El día del debut de PetroChina (`2007-11-05`), figuraban **`69.99B` supuestos dólares** en lugar de los **`$9.384B USD`** reales al tipo de cambio *Point-in-Time* `DEXCHUS = 7.4582`.
   - **Impresiones imposibles y series muertas:** el *ticker* `FEP` registraba el `2011-04-26` un volumen corrupto de `2.848B` de títulos (`$88.99B` en un solo día para una empresa pequeña, contaminando `15` días de mediana móvil); `CRRS` presentaba un salto falso del **`+4,853.4 %` (`49.5336×`)** el `2000-01-03` que disparaba la curtosis transversal del mercado a `1,071.89`; y el diferencial `TEDRATE` (descontinuado el `2022-01-21` tras el fin del LIBOR) seguía arrastrándose congelado durante **`4.9` años** hasta `2026` como si estuviese vivo.
2. **Pérdida silenciosa de `728,011` anuncios corporativos publicados en viernes y sábado:**
   - Cuando una empresa presenta un hecho relevante (`SEC Form 8-K`, `10-K/10-Q` en EDGAR, noticias de Benzinga o transcripciones de resultados) un viernes tras el cierre, un sábado o un domingo, los tres días aterrizan en la misma sesión ejecutable: **la apertura del lunes siguiente**. El alineador ingenuo con `bday_lag=1` proyectaba viernes, sábado y domingo sobre el mismo lunes, pero **sobrescribía** el viernes y el sábado quedándose solo con el último registro del domingo (que suele tener poquísimos anuncios). En vivo medimos que el lunes `2004-09-13` se reportaba $\ln(1+2) = 1.098612$ en `SEC 8-K` cuando en realidad se habían acumulado **`576` hechos relevantes** ($\ln(577) = 6.357842$), borrando **`728,011` eventos reales** en EE. UU. (`17.88 %` de Benzinga, `6.86 %` de *Earnings Calls*, `4.28 %` de `SEC 8-K`).
3. **Fugas sutiles de publicación internacional y académica (*contraejemplos medidos en auditoría Pass-3 a Pass-5*):**
   - Asumir que un factor académico diario o un dato macroeconómico trimestral está disponible al día siguiente de terminar el mes es falso. Inspeccionando las marcas de tiempo internas (`ZipInfo.date_time`) de los ficheros oficiales descargados:
     - Los libros Excel diarios de **AQR (`BAB` y `QMJ`)** compilados el `2026-11-27` solo llegaban hasta el `2026-09-30` (un retardo real de publicación por lotes mensuales de **`87–91` días naturales**). Con un retardo ingenuo de `75` días se filtraban `11–12` días de septiembre antes de que el archivo existiese en el servidor (`w2_aqr_bab_usa_ret1d` el `2026-11-16` filtraba `-0.000320` de septiembre en vez del `+0.002383` de agosto).
     - El crédito total del **Banco de Pagos Internacionales (`BIS WS_TC`)** presentaba un retardo real de servidor de **`163` días** tras el cierre del trimestre (`43` días de fuga bajo un retardo estándar de `120` días).
     - Las `6` series mensuales chinas de **OECD / FMI en FRED** (`CPALTT01CNM657N`, `BSCICP03CNM665S`, etc.) tardan entre `30` y `90` días en consolidarse internacionalmente, y las métricas *on-chain* de Bitcoin en `Blockchain.com` se muestrean cada **`4` días** (por lo que tomar `30` filas hacia atrás medía `120` días en lugar de `30`, inflando el horizonte `4×`).
4. **Inmutabilidad forense de Wave-1:**
   - No podíamos modificar ni un solo byte de los `2,225` ficheros ya sellados en Wave-1 (`DS1` `54105045…` y `DS2` `1e3b42cc…`), porque invalidaríamos todas las firmas criptográficas previas.

### 1.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

El constructor [v15_wave2_encyclopedia_builder.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/v15_wave2_encyclopedia_builder.py) resuelve los cuatro problemas mediante una arquitectura **100 % aditiva, determinista y reversible bit a bit** (`v15.wave2_encyclopedia.5.0`, ejecutada con `--skip-network` sobre `181` fuentes oficiales `HTTP 200` cacheadas y verificadas por SHA-256):

1. **Libro Mayor de Reparación Reversible en `IEEE-754 binary64` (`43,892` celdas):**
   - Los archivos originales de Wave-1 jamás se tocan. Todas las correcciones se materializan como `17` capas Parquet independientes en `wave2_overlays/repairs/` respaldadas por [wave2_repair_ledger.parquet](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/wave2_overlays/repairs/wave2_repair_ledger.parquet).
   - Para cada celda reparada $(r, c)$ del campo $f$, el libro almacena la representación entera sin signo exacta de 64 bits (`uint64` IEEE-754) antes y después:
     $$\text{bits}_{\text{raw}}(r, c) = \operatorname{reinterpret\_u64}\!\left(X_{\text{Wave1}}^{(f)}[r, c]\right), \qquad \text{bits}_{\text{new}}(r, c) = \operatorname{reinterpret\_u64}\!\left(X_{\text{Wave2}}^{(f)}[r, c]\right).$$
   - **Invariante de reversibilidad exacta:** aplicar la operación inversa sobre las `36,814` celdas de `panels/US` (`8` campos) arroja **`0` bits de diferencia** (incluyendo distinción entre `+0.0`, `-0.0` y patrones `NaN` canónicos) frente a los `memmaps` crudos `.npy` en disco. En `BRK-A`, la costura entre el tramo reparado (`2013-08-23`, `ri=3431`, `$52.64M`) y el primer día intacto (`2013-08-26`, `ri=3432`, `$52.72M`) queda perfectamente continua (`+0.15 %`).
2. **Operador de Alineación Bitemporal Causal con Expiración Tri-Estado (`pit_asof_align_fp64`):**
   - Sea $\mathcal{G} = \{t_1 < t_2 < \dots < t_G\}$ la rejilla de instantes de decisión en nanosegundos UTC (con soporte explícito para marcas negativas pre-1970 hasta `1926-01-01Z` $= -1,388,534,400 \times 10^9\text{ ns}$, reservando únicamente `INT64_MIN` y `-1 ns` en ventanas de cierre intradía como centinelas). Para una fuente con observaciones $(t_{\text{obs},k}, t_{\text{avail},k}, v_k)$ donde $t_{\text{avail},k} = \mathcal{C}_{\text{PIT}}(t_{\text{obs},k}) \ge t_{\text{obs},k}$, el índice causal vigente en $t_g \in \mathcal{G}$ es:
     $$k^*(t_g) = \max\left\{\,k \;\middle|\; t_{\text{avail},k} \le t_g\,\right\}, \qquad \Delta_{\text{days}}(t_g) = \frac{t_g - t_{\text{avail}, k^*(t_g)}}{86{,}400 \times 10^9}.$$
   - La asignación biyectiva `(valor FP64, EraTag int8)` obedece:
     $$\left(\tilde{x}(t_g),\; e(t_g)\right) = \begin{cases} (\text{NaN},\; -1) & \text{si no existe } k \text{ con } t_{\text{avail},k} \le t_g \text{ o } \Delta_{\text{days}}(t_g) > D_{\max} \text{ o } v_{k^*} \notin \mathbb{R}, \\ (v_{k^*},\; +1) & \text{si } t_{\text{avail},k^*} \in (t_{g-1},\, t_g] \text{ y } \Delta_{\text{days}}(t_g) \le D_{\max}, \\ (v_{k^*},\; 0) & \text{si } t_{\text{avail},k^*} \le t_{g-1} \text{ y } \Delta_{\text{days}}(t_g) \le D_{\max}. \end{cases}$$
   - Esta definición garantiza dos invariantes auditados exhaustivamente en las `927` variables: **`TOTAL_ACTIVE_NONFINITE == 0`** (ninguna celda con $e \in \{0, +1\}$ contiene `NaN` o `±Inf`) y **`TOTAL_INACTIVE_FINITE == 0`** (ninguna celda con $e = -1$ contiene un número finito fantasma).
   - Los retardos $\mathcal{C}_{\text{PIT}}$ se calibran con margen de seguridad positivo respecto a los servidores reales: **BIS** $= \text{fin de trimestre} + 180\text{ d}$ ($D_{\max}=300\text{ d}$, frente a $163\text{ d}$ medidos); **AQR diario** $= t_{\text{obs}} + 95\text{ d}$ a las `12:00Z` ($D_{\max}=140\text{ d}$, frente a $87\text{–}91\text{ d}$ medidos); **OECD/FMI China mensual** $= \text{fin de mes} + 90\text{ d}$ ($D_{\max}=140\text{ d}$); **Ken French / JKP / OAP** $= +75\text{ d}$ (frente a $49\text{–}56\text{ d}$ medidos en los `21` archivos `.zip`); **Fed GSW / TIPS** $= +7$ días hábiles; **GPR diario** $= +4$ días hábiles; **OFR FSI** $= +3$ días hábiles; **Fed H.15 / ACM / Tesoro TGA** $= +2$ días hábiles; **NYFed SOFR/EFFR/OBFR** $= +1$ día hábil a las `13:00Z` (`08:00 ET`).
3. **Agregación Causal Fin de Semana → Lunes en DuckDB antes de Transformaciones No Lineales:**
   - Para evitar sobrescribir viernes y sábados, cada evento crudo con fecha UTC $d$ se proyecta **primero** a su fecha efectiva de disponibilidad de lunes a viernes mediante aritmética ISO de día de la semana ($\operatorname{ISODOW}(d) \in \{1,\dots,7\}$, donde $5=\text{viernes}, 6=\text{sábado}, 7=\text{domingo}$):
     $$d_{\text{avail}}(d) = \begin{cases} d + 3\text{ días} & \text{si } \operatorname{ISODOW}(d) = 5 \text{ (viernes } \to \text{ lunes)}, \\ d + 2\text{ días} & \text{si } \operatorname{ISODOW}(d) = 6 \text{ (sábado } \to \text{ lunes)}, \\ d + 1\text{ día} & \text{en cualquier otro caso (domingo } \to \text{ lunes; lun..jue } \to \text{ mar..vie)}. \end{cases}$$
   - Solo **después** de agrupar por $d_{\text{avail}}$ en SQL (`GROUP BY av_d`) se calculan conteos exactos `COUNT(*)`, emisores únicos `COUNT(DISTINCT cik)`, proporciones temáticas (`safe_div_f64`), transformaciones $\ln(1 + N)$ y medias/z-scores móviles causales (`ma21`, `z63`), preservando el **`100 %` de los eventos de fin de semana (`0 %` de pérdida)** tanto en las `5` familias de eventos de EE. UU. (incluyendo `19.65M` hechos XBRL) como en las `4` tablas documentales de China (`ChFinAnn`, `Eastmoney`, `Dojo`).
4. **Puerta de Ortogonalidad Anti-Redundancia Ajustada Exclusivamente en `Mode A`:**
   - De `942` variables candidatas diseñadas en `6` paquetes multimodales, se descartan en `Mode A` (`< 2024-01-01Z`, sin mirar jamás `Mode B`) `2` columnas vacías en `Mode A` y `13` variables redundantes con correlación lineal de Pearson $|r| > 0.999$, reteniendo **`927` nuevas variables puras en `FP64`** (`336` curvas macro/liquidez/crédito/vintages RTDSM, `119` superficie de volatilidad y dispersión CBOE, `174` factores académicos `1926–2026`, `94` física intradía `1m`/SEC/FOMC/COT de EE. UU., `120` física/curva ChinaBond/macro NBS de acciones A chinas y `84` derivados/on-chain/DeFi cripto).
   - **Cota verificada en matriz completa:** entre las `927 × 927` parejas nuevas (`W2 × W2`, $\max |r| = 0.998792$) y frente a las `592` columnas de referencia de Wave-1 (`W2 × W1`, $\max |r| = 0.998671$) existen **`0` parejas con $|r| > 0.999`**. Sumadas a las `330` variables de enciclopedia de Wave-1 (`0` colisiones de nombres), MARS-TITAN V15 alcanza **`1,257` variables enciclopédicas causales en `FP64`**.

### 1.3 (c) Diagrama de Arquitectura del Pilar `W2-A`

```mermaid
flowchart LR
    subgraph IN["1. Fuentes Primarias y Cosecha Verificada"]
        W1["Paneles Wave-1 Inmutables (DS1 10.54 GiB, DS2 8.24 GiB)"]
        HTTP["181 Feeds Oficiales Cacheados HTTP 200 (SHA-256 Verificado)"]
        EV["Eventos US y CN (SEC 8-K, EDGAR, XBRL, Benzinga, ChFinAnn)"]
    end

    subgraph PIT["2. Motor Bitemporal y Reparacion Reversible"]
        LED["Libro Mayor binary64 (43,892 Filas, 0/36,814 Bit Diff u64)"]
        DUCK["Agregacion DuckDB Fin de Semana (Vie+Sab+Dom hacia Lunes 12:00Z)"]
        LAG["Relojes PIT Empiricos (BIS 180d, AQR 95d, OECD CN 90d, KF 75d)"]
    end

    subgraph GATE["3. Puerta Ortogonal Mode A (< 2024-01-01Z)"]
        DEDUP["Filtro Anti-Colinealidad (|r| <= 0.999 en W2xW2 y W2xW1)"]
        BIJ["Biyeccion FP64 + EraTag int8 (-1 Ausente, 0 Stale, +1 Fresh)"]
    end

    subgraph OUT["4. Salida ZSTD Sellada (29 Parquets, 231.525 MiB Total)"]
        MA["12 Overlays Mode A + Mode B (927 Features, 41.74 MB ZSTD, 4.52x)"]
        RP["17 Parquets de Reparacion Aditiva (25.52 MB ZSTD, 0 Mutacion W1)"]
    end

    W1 --> LED --> RP
    HTTP --> LAG --> DEDUP
    EV --> DUCK --> DEDUP
    DEDUP --> BIJ --> MA
```

### 1.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** La indexación bitemporal *as-of* y la agregación de eventos fuera de horario hacia la siguiente apertura bursátil son prácticas estándar de ingeniería de datos institucional; su valor aquí reside en la calibración forense contra marcas de tiempo reales de servidor (`ZipInfo`, `163d` BIS, `87–91d` AQR) y en eliminar el defecto de sobrescritura de fin de semana sobre `31.7M+` registros documentales.
- **`[Síntesis]`:** El acoplamiento biyectivo de cada columna `float64` con su máscara tri-estado `<feat>__era_i8` (`int8 ∈ {-1, 0, +1}`) unificando macroeconomía centenaria (`1926+`), factores académicos, microestructura de `1m` y métricas *on-chain* bajo compresión columnar ZSTD (`4.18×` global / `4.52×` en *overlays*) sin tocar los manifiestos sellados de Wave-1.
- *Salvedades transparentes declaradas:* los factores diarios de AQR y Ken French reconstruyen su historia completa con la última versión de CRSP/XpressFeed, y las series CLI de la OCDE para China aplican doble filtro Hodrick-Prescott bilateral; por ello quedan documentadas explícitamente en la Sección 9 del reporte para ser excluidas cuando se active el modo `strict_pit_only=True`. Asimismo, el panel S&P 500 `2024–2025` de `Mode B` (`497` *tickers*) lleva etiqueta explícita de composición actual (`SP500_CONSTITUENTS_MIT_HF`) confinada estrictamente a `Mode B`, y el apagón estadístico del BLS en octubre de `2025` (`CPIAUCSL`, `UNRATE`) se conserva honestamente como `NaN / era_i8 = -1` sin interpolar jamás.

### 1.5 (e) Recibos Verificados Exactos

- **Código y Pruebas:** [v15_wave2_encyclopedia_builder.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/v15_wave2_encyclopedia_builder.py) (`11,945` líneas, `474,523 B`, SHA-256 `0e132a5d2b71ff6779958887cf1d28361c5e282b17efa4b4e467135ae9c36573`), [test_v15_wave2_encyclopedia_builder.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_wave2_encyclopedia_builder.py) (`1,925` líneas, SHA-256 `6d16fca4ec9056b70354cc550eea065ffe60ac1c76b89befba8b60c31349b207`, **`45/45` tests en verde** bajo `pytest -W error` incluyendo `27` propiedades Hypothesis deterministas `@settings(derandomize=True, database=None)` en `4.47–10.01 s`).
- **Informe Primario y Manifiestos Sellados:** [v15_wave2_encyclopedic_data_audit_and_enrichment.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md) (`SHA-256: 06614aca31e658c87f3b6e8ea4111dd01e6e655e01b0023fa0ffc0b7b4022b4c`, `46/46` enlaces verificados); manifiestos unificados Wave-2 `DS1` (`2,376` entradas, SHA-256 `cca5eef674f9c878de55fb7ed8c91a700f9b5840b21eb06f34903b06949ad9ab`) y `DS2` (`659` entradas, SHA-256 `7309d33dd8e3454ed2d9c3a0ba9768415f341e1e705dac84ebfbf81463ea7a23`); huella total en disco `242,771,292 B` (**`231.525 MiB`**, `5.65 %` del presupuesto de `4.0 GiB`).
- **Certificación Adversarial Dual Pass-5 (`10.0/10 · 0 P0 / 0 P1 / 0 P2 · GO`):** firmada independientemente por `Gemini 4 Neon XHigh` y `Gemini 4 Carbon High`.
- **Literatura Primaria:** Fama & French (1993, 2015); Frazzini & Pedersen (2014, *Betting Against Beta*); Asness, Frazzini & Pedersen (2019, *Quality Minus Junk*); Gürkaynak, Sack & Wright (2007, `FEDS 2006-28`, curva NSS nominal); Gürkaynak, Sack & Wright (2010, `FEDS 2008-05`, curva TIPS); Adrian, Crump & Moench (2013, primas por plazo ACM); Baker, Bloom & Davis (2016, *Economic Policy Uncertainty*); Caldara & Iacoviello (2022, *Geopolitical Risk*); Jensen, Kelly & Pedersen (2023, *JKP Factor Taxonomy*).

---

## 2. Pilar 2 (`W2-B1` y `W2-B2`): Las `5` Familias Canónicas (`F1`–`F5`), Acoplamiento Profundo V15 y Entrenador Estricto IEEE `FP32`

### 2.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

Para evitar la «sopa homogénea» de entrenar diez variantes casi idénticas del mismo Transformer que cometen los mismos errores durante un *crash* bursátil, MARS-TITAN V15 concentra toda su capacidad representacional en **cinco familias matemáticas genuinamente distintas (`F1`–`F5`)**, enriquecidas internamente por el motor de acoplamiento [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py) y entrenadas mediante [train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py). Al someter esta integración completa a pruebas hostiles en Wave-2, detectamos y cerramos **cinco defectos estructurales reales**:

1. **Contaminación cruzada `FM-8` oculta en normalizaciones transversales y atención cruzada (`DCA`):**
   - Aunque los cabezales finales separaban EE. UU. y China, en `--v15-native-mode` la señal auxiliar `u_sig` restaba una media global `u_sig.mean(dim=0)` mezclando EE. UU. (`17`), China (`35`) y filas de relleno (`-1`), filtrando entre `2.22e-05` y `7.93e-04` de *alpha* espurio en las `5/5` familias cuando China sufría un choque de `+500`. Asimismo, al invocar el núcleo `F3` con factores de exposición reales (`exposures` + `rmt_loadings`), la estandarización interna `_standardize_factor_concat` y el simulador contrafactual `cf_sim` mezclaban mercados provocando una fuga de hasta **`0.8255`** en el estado oculto (`0.0255` en *alpha*), y los lotes compuestos 100 % por relleno (`[-1]*N`) abortaban con `ValueError: ILLEGAL_FM8_PARTITION_ID`.
2. **Fugas de grafos de autograduación y rotura de `copy.deepcopy(model)` tras entrenar (`[Carbon P0-1 / Neon P1-2]`):**
   - En los ciclos *walk-forward* y en el guardado de pesos EMA/SWA en CPU, el entrenador clona el modelo con `copy.deepcopy(model)`. En `F3_super_champ`, el envoltorio de expertos `attach_sigmoid_factor_moe_to_f3` interceptaba `model.forward` pero no `model.forward_session`, acumulando **4 tensores vivos `<MulBackward0>` por sesión** en `_accum_z_losses` (una fuga ilimitada de memoria RAM/VRAM) y haciendo explotar `copy.deepcopy` con `RuntimeError: Only Tensors created explicitly by the user (graph leaves) support the deepcopy protocol`. En `F4_super_champ` y en tres adjuntos de Wave-6 ocurría el mismo fallo al no limpiar `_step_caches` dentro de un bloque `finally:`.
3. **Muerte silenciosa del balanceo de expertos MoE en `F3_super_champ` (`[Neon P1-1]`):**
   - El método `_wrapped_rc_update_biases` buscaba por error el atributo `"sig_moe"` en lugar de `"moe"` dentro de `_F3SigmoidMoEBridge`, dejando la actualización libre de pérdidas auxiliares (`router_balance_bias`) en **`0.000e+00`** (un *no-op* silencioso que permitía el colapso de enrutamiento hacia un único experto).
4. **Puertas traseras contra la política IEEE `FP32` (`#1934`) y colisión de API en PyTorch `2.14.0+cu130`:**
   - Varias entradas públicas (`WoodburyEigenAlphaProjector`, `GRPOLOTOToolRouter`, `TitansCognitiveCore` con `state["cognitive_notes"]` o `_apply_fe2_revin_to_splits`) aceptaban o convertían en silencio tensores `bfloat16`, `float16`, `float8` o `complex64` (descartando la parte imaginaria) en lugar de abortar *fail-closed*. Además, en PyTorch `2.14`, si un usuario configura la nueva API oficial `torch.backends.fp32_precision = "ieee"` y un validador lee a continuación la propiedad antigua `torch.backends.cudnn.allow_tf32`, el motor C++ de PyTorch lanza un `RuntimeError` por mezcla de APIs.
5. **Envenenamiento por gradientes `NaN` transitorios y deriva del contador de pasos en `MuonHybridOptimizer`:**
   - Si un lote aislado producía un gradiente `NaN`, la rama AdamW de `MuonHybridOptimizer` carecía de máscara sin sincronización y corrompía permanentemente los momentos `exp_avg` y `exp_avg_sq`; y al añadir la protección, incrementar `st["step"]` durante `5` pasos `NaN` saltados encogía un **`50.9 %`** la corrección de sesgo $(1 - \beta_1^t)$ del primer paso sano posterior. Por último, el aislamiento de buffers por partición sobrescribía los vectores singulares `.u` y `.v` recién actualizados por `update_spectral_buffers()` en `_SpectralLinear` (`F2_holonic_apex`).

### 2.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

#### Las `5` Familias Canónicas (`CANONICAL_FIVE_FAMILIES = ("F1", "F2", "F3", "F4", "F5")`)

Cada familia ataca la no estacionariedad financiera con un sesgo inductivo matemático distinto, prohibiendo cualquier sexta familia (`build_v15_native_bundle("F6")` lanza `ValueError: STRICT_5_FAMILY_BOUNDARY`):

| Familia | Nombre y Paradigma Matemático | Ecuación Nuclear de Actualización / Inferencia | Fortaleza Financiera Principal |
| :---: | :--- | :--- | :--- |
| **`F1`** | **Titans-MAC + Memoria Neuronal `3MEM_M8` + `QK-Norm` Diferencial** ([mac.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/titans/mac.py), [mars_titan_3mem_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py)) | Memoria rápida asociativa en tiempo de test: $M_t = (1 - \alpha_t) M_{t-1} - \eta_t \nabla_M \mathcal{L}_{\text{Huber/Yaad}}(M_{t-1} k_t, v_t)$, combinada con atención diferencial normalizada $A_{\text{diff}} = (\operatorname{softmax}(\hat{Q}_1 \hat{K}_1^\top) - \lambda \operatorname{softmax}(\hat{Q}_2 \hat{K}_2^\top)) V$. | Adaptación plástica rápida a residuos persistentes por activo sin reentrenar pesos globales y cancelación de ruido de modo común. |
| **`F2`** | **Torre Holónica de Fase $SO(2)$ + Hipergrafo Holográfico `HRR`/Hopfield** ([holonic_multiscale_holographic_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/holonic_multiscale_holographic_sota.py), [hypergraph_hrr.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/hypergraph_hrr.py)) | Representación realificada por pares $(x_{2j}, x_{2j+1}) \in \mathbb{R}^2 \setminus \{0\}$ sobre el grupo de rotaciones $SO(2)$ con retracción preservadora de norma (`preserve_phase_norm=True`) y enlace holográfico circular/bloques (`GHRR`) sin usar tipos `complex*`. | Captura de ciclos multiescala, sincronización de fase sectorial (freno de pánico de Kuramoto) y memoria episódica inmune a explosiones de norma. |
| **`F3`** | **Transformer Recurrente en Bucle `MoR-Loom-PC` + `DCA` + `SigmoidFactorMoE`** ([mor_loom_pc.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mor_loom_pc.py), [deep_cross_attention_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/deep_cross_attention_sota.py)) | Refinamiento iterativo de pesos compartidos ($k = 1 \dots K_{\max} \le 4$) con codificación predictiva verificada y mezcla dispersa de expertos guiada por sesgos libres de pérdida auxiliar: $g_e(x) = \sigma(w_e^\top x + b_e^{\text{bal}})$. | Especialización condicional por régimen macroeconómico y contagio transversal de factores (`DCA`) con coste paramétrico controlado. |
| **`F4`** | **Núcleo Cognitivo Contractive Neural ODE + Router `GRPO-LOTO` sobre Arsenal de 6/32 Herramientas** ([cognitive_core.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py), [massive_tool_arsenal_32_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py)) | Integración amortiguada $h_{k+1} = (1 - \gamma_k) h_k + \gamma_k \Phi(h_k, \sum_{m \in \text{Top-}k} \pi_m T_m(X_t))$ donde $\{T_m\}_{m=1}^{32}$ son operadores cuantitativos diferenciables en GPU (descomposición RMT, factibilidad de cartera, *spillover* SVD, filtro de Hurst) entrenados por ventaja *Leave-One-Tool-Out*. | Delega el álgebra lineal exacta a herramientas matemáticas explícitas en GPU en vez de forzar a una red densa a aproximar inversas o autovalores. |
| **`F5`** | **Síntesis Agéntica Tabular/Multimodal `Apex` + `OMNI_5FAM` + Cabezal 12H×19Q + `Cal-QL`** ([mars_titan_f5_apex_agentic.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py), [omni_5family_grand_synthesis_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/omni_5family_grand_synthesis_sota.py)) | Fusión tabular `TabM`/multimodal con consenso ponderado por precisión epistémica, emisión monótona de `12` horizontes $\times$ (`19` cuantiles + $p_{\text{ruin}}$ + $p_{\text{abstain}}$) y única familia autorizada en Etapa 4 para control de ritmo de ejecución RL (`Cal-QL` acotado inferiormente por $V^{\text{DFL}}$). | Domina la frontera señal-coste en regímenes turbulentos (`US_2015`, `CN_2023`) acoplando incertidumbre probabilística completa con ejecución consciente del impacto. |

#### Teorema del Puente Residual `Single-Zero` (`W_out = 0`) frente al Bloqueo `Double-Zero` (`FM-5`)

Al conectar cualquier órgano nuevo $g_\phi(h)$ de V15 a una capa oculta existente $h \in \mathbb{R}^{N \times D}$:
$$h' = h + g_\phi(h)\, W_{\text{out}}, \qquad g_\phi(h) = \sigma(h W_{\text{in}} + b_{\text{in}}),$$
inicializamos **únicamente** la proyección final sin sesgo a cero exacto ($W_{\text{out}}^{(0)} = \mathbf{0}$), manteniendo $W_{\text{in}}^{(0)} \neq \mathbf{0}$ ortogonal/Xavier ([Bachlechner et al., ReZero, `arXiv:2003.04887`](https://arxiv.org/abs/2003.04887)):
1. **Identidad bit a bit en $t=0$:** $h'^{(0)} = h + g_\phi(h)\mathbf{0} = h$ (`max_delta = 0.000e+00`, salvo que existan `NaN` prohibidos, previamente enmascarados por `EraTag`).
2. **Ausencia de bloqueo de silla (`FM-5`):** si tanto $W_{\text{in}}$ como $W_{\text{out}}$ fuesen cero (*Double-Zero*) con activación $\sigma(0)=0$, ambas derivadas $\partial \mathcal{L} / \partial W_{\text{out}} = g_\phi(h)^\top \delta_{h'} = \mathbf{0}$ y $\partial \mathcal{L} / \partial W_{\text{in}} = \mathbf{0}$ se anularían simultáneamente para siempre. Con **`Single-Zero`**, en el paso $0$ tenemos $g_\phi(h) \neq \mathbf{0} \implies \frac{\partial \mathcal{L}}{\partial W_{\text{out}}}\big|_{t=0} = g_\phi(h)^\top \frac{\partial \mathcal{L}}{\partial h'} \neq \mathbf{0}$ (verificado numéricamente en `INV-P04` con norma $[8.999, 3.479]$), lo que mueve $W_{\text{out}}^{(1)} \neq \mathbf{0}$ en el primer paso del optimizador y desbloquea inmediatamente $\frac{\partial \mathcal{L}}{\partial \phi}\big|_{t=1} \neq \mathbf{0}$.
3. **Interruptor `enabled=False`:** cortocircuita el cómputo antes de consumir ningún número aleatorio ni tocar buffers, devolviendo el tensor de entrada con deriva **`0.000e+00`** y paridad exacta de estado del generador pseudoaleatorio (`RNG`).

#### Aislamiento Vectorizado `FM-8` de `128` Cubetas con Cero Sincronizaciones CPU-GPU

En lugar de ejecutar `for pid in torch.unique(fm8_ids):` (que obliga a la GPU a detenerse y copiar escalares a la CPU mediante `cudaStreamSynchronize`), observamos que el código canónico:
$$p = 16 \cdot m + i \in \{17, 18, 22, 23, 35, 38, 39, 52, 53\} \subset \{0, 1, \dots, 127\}$$
es una **biyección por división euclídea** ($m = \lfloor p / 16 \rfloor$, $i = p \bmod 16$). Reservamos la cubeta `128` como sumidero inerte para las filas de relleno (`p = -1`). Para cualquier operación transversal (centrado de medias, varianza en `FP64`, simulación contrafactual `cf_sim`, balanceo MoE o proyección de cartera), acumulamos todas las particiones en paralelo sobre tensores de tamaño fijo `[129, D]` mediante `scatter_add_` y reindexamos con `gather`, aplicando doble `torch.where(valid_mask, ..., 0.0)` para anular las filas `PAD = -1`. Resultado medido hasta Pass-7 (`#2856`/`#2857`) a lo largo de `F1..F5` (tanto envueltos como desenrollados en `eval` y `train`, y en secuencias temporales `t=0 -> t=1 -> t=2` con BPTT de 3 pasos): **`0.000e+00` de fuga directa y `0.000e+00` de fuga de gradiente**, con **`0` sincronizaciones host-dispositivo** bajo `ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)`.

#### Guardia Fail-Closed de los `9` Interruptores `fp32_precision` de PyTorch `2.14` (`#1934`) y CRPS Exacto $O(Q)$

- **Árbol jerárquico de 9 nodos `fp32_precision`:** en PyTorch `2.14.0+cu130`, un proceso recién arrancado tiene `torch.backends.cudnn.conv.fp32_precision == 'tf32'` y `cudnn.rnn.fp32_precision == 'tf32'` por defecto. Nuestros validadores inspeccionan sin mutar nada al importar (`0` efectos laterales en arranque limpio) los **9 nodos**: `backends`, `cuda.matmul`, `cudnn`, `cudnn.conv`, `cudnn.rnn`, `mkldnn`, `mkldnn.matmul`, `mkldnn.conv` y `mkldnn.rnn`. Si los nodos nuevos están fijados a `'ieee'`, se omite la lectura de las propiedades heredadas `allow_tf32` evitando el fallo por mezcla de APIs; si cualquiera vale `'tf32'` o `'bf16'`, o si `autocast` está activo, se lanza `RuntimeError` / `TypeError: STRICT_FP32_POLICY_VIOLATION (#1934)`.
- **CRPS Discreto y Lineal a Trozos Exacto en $O(Q)$ sin Sincronización (`exact_discrete_crps_oq_fp64` / `sqf_linear_crps_fp64`):**
  - La fórmula clásica de Gneiting & Raftery (2007) para el *Continuous Ranked Probability Score* sobre $Q$ átomos cuantílicos $\{q_k\}_{k=1}^Q$ con masas $\{m_k\}_{k=1}^Q$:
    $$\operatorname{CRPS}(F, y) = \sum_{k=1}^Q m_k |q_k - y| - \frac{1}{2} \sum_{j=1}^Q \sum_{k=1}^Q m_j m_k |q_j - q_k|$$
    cuesta $O(Q^2)$ operaciones y presenta ambigüedades de subgradiente cuando dos cuantiles empatan ($q_j = q_k$). Reordenando algebraicamente mediante sumas prefijas acumuladas $M_k = \sum_{j \le k} m_j$ sobre cuantiles ordenados, el segundo término colapsa exactamente en tiempo lineal $O(Q)$:
    $$\frac{1}{2}\sum_{j,k} m_j m_k |q_j - q_k| = \sum_{k=1}^{Q-1} M_k (1 - M_k)(q_{k+1} - q_k),$$
    logrando error de máquina **`<= 3.33e-16`** frente al doble bucle $O(Q^2)$, gradientes exactos `[0.0]*Q` en empates colapsados y verificación de monotonía / ausencia de `NaN` sin invocar `bool(tensor.any())` en GPU (`0` syncs).

### 2.3 (c) Diagrama de Arquitectura del Pilar `W2-B1 / W2-B2`

```mermaid
flowchart TD
    IN["Lote Multimodal FP32 + EraTag int8 + fm8_partition_ids"]
    G1934["Guardia Fail-Closed #1934 (9 Knobs fp32_precision = ieee, 0 sub-FP32/complex)"]
    BUCK["Enrutador Vectorizado FM-8 (128 Cubetas p = 16*m + i, Cubeta 128 = PAD -1)"]

    subgraph FAMS["5 Familias Canonicas Cerradas (Prohibido F6)"]
        F1["F1: Titans-MAC + Memoria 3MEM_M8 + QK-Norm Diferencial"]
        F2["F2: Torre Holonica SO(2) Realificada + Hipergrafo HRR/Hopfield"]
        F3["F3: Transformer en Bucle MoR-Loom-PC + DCA + SigmoidFactorMoE"]
        F4["F4: Nucleo Contractive Neural ODE + GRPO-LOTO 6/32 GPU Tools"]
        F5["F5: Sintesis Agentica Tabular/Multimodal Apex + OMNI_5FAM"]
    end

    SZ["Puentes Residuales Single-Zero (W_out = 0: Delta t0 = 0.000e+00, Grad t0 != 0)"]
    UHH["UnifiedHorizonHead (12 Horizontes x 19 Cuantiles Monotonos + p_ruin + p_abstain)"]
    OPT["MuonHybridOptimizer / ScheduleFree (Contador Step GPU Inmune a NaN + Limpieza finally deepcopy)"]

    IN --> G1934 --> BUCK
    BUCK --> F1 & F2 & F3 & F4 & F5
    F1 & F2 & F3 & F4 & F5 --> SZ --> UHH --> OPT
```

### 2.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** La arquitectura base `Titans-MAC`/`MIRAS` (Behrouz et al., 2025), la atención diferencial con `QK-Norm` (Ye et al., 2024; Dehghani et al., 2023), el balanceo MoE sin pérdida auxiliar (Wang et al., DeepSeek-V3, 2024), el optimizador `Muon` por iteración de Newton-Schulz (Jordan et al., 2024), el puente `ReZero` (Bachlechner et al., 2020) y la identidad $O(Q)$ de Gneiting & Raftery (2007) son adaptaciones rigurosas de literatura conocida, endurecidas contra patologías financieras (`18σ` *crashes*, subnormales, pasos `NaN` y grafos retenidos en `deepcopy`).
- **`[Síntesis]`:** El aislamiento transversal y temporal sin sincronizaciones CPU-GPU mediante la biyección euclídea de `128` cubetas `FM-8` acoplada a las `5` familias heterogéneas (`F1`–`F5`), preservando buffers acoplados a parámetros (`.u`/`.v` de `_SpectralLinear`), compatibilidad con PyTorch `2.14` puro (`9` interruptores `'ieee'`) y honestidad de era (`infer_era_presence_and_reason`).
- **`[Novedad propia]` *(estrictamente acotada a resultados formales verificados en el repositorio)*:** La caja certificada de contracción `2×2` para compuertas de memoria `PT1` de `Titans` con contraejemplo racional exacto al límite ingenuo de calentamiento de 252 pasos ([novelty-ledger.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/novelty-ledger.md#L68)) y la formulación `GRPO-LOTO` (*Leave-One-Tool-Out*) sobre herramientas cuantitativas diferenciables en GPU dentro de `F4`/`F5`.

### 2.5 (e) Recibos Verificados Exactos

- **Módulos Sellados y Editados en Wave-2 Pass-7 (`#2856` Neon `9.9/10` + `#2857` Carbon `10.0/10`, `0 P0 / 0 P1 / 0 P2 / 0 stubs · GO`):**
  - `W2-B1` sellado Dual `10.0/10 · GO` (`#2785`/`#2789`): [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py) (`10,926` líneas, SHA-256 `683392a24b974ab0400dd73022acff8c6dd5406dd389c3c429cb2bca311ee812`), [test_w2_families_v15_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_families_v15_properties.py) (`SHA-256: 3173a108c1c9e6f97f2c87623d814291d98055fcdb2632c46fb4b62e7c0a67d2`).
  - `W2-B2` + Entrenador Pass-7 Dual `GO` (`Neon 9.9/10 #2856` + `Carbon 10.0/10 #2857`, `0 P0 / 0 P1 / 0 P2 / 0 stubs`): [train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py) (`SHA-256: 3cfff73311b5f01c51151bb9c59698f4b98a39d67e82de33b91750d044b4e73a`), [autotuner_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/autotuner_sota.py) (`150e3716…`), [carbon_verified_winners.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/carbon_verified_winners.py) (`877f15ce…`), [cognitive_core.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py) (`1bad8edf…`), [deep_cross_attention_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/deep_cross_attention_sota.py) (`10ca5a31…`), [hypergraph_hrr.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/hypergraph_hrr.py) (`8b352aea…`), [model.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/model.py) (`d8474103…`), [mor_loom_pc.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mor_loom_pc.py) (`cd9d95d6…`), [omni_5family_grand_synthesis_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/omni_5family_grand_synthesis_sota.py) (`3a59ff0b…`), [wave6_frontier_innovations_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/wave6_frontier_innovations_sota.py) (`a45087dd…`), [test_w2_models_core_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_models_core_properties.py) (`aca3dbba…`).
  - Líneas base históricas congeladas verificadas idénticas bit a bit (`START == END`): [scalable_moe_loop_mcjepa_v12.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py) (`8ee51c72…`) y [dual_path_orthogonal_symplectic_v12_6.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py) (`faa6ba6a…`).
- **Baterías de Pruebas Reales Ejecutadas (`CPU-ONLY`, `-W error`):** `116 passed` en la puerta Pass-7 (`test_w2_models_core_properties.py` + `test_{autotuner_sota,carbon_verified_winners}.py`), `158 passed` en la puerta V15 (`test_w2_models_core_properties.py` + `test_w2_causal_denoising_innovations_v2.py` + `test_w2_e2e_denoise_5families_2datasets.py`), `69 passed` en `W2-B1+B2` propiedades, `86 passed, 19 CUDA-skipped` en las `6` suites nucleares `tests/models/` y `45 passed` en las `4` suites de adjuntos (`26/26` pruebas de arranque virgen limpio, `0` `ast.Assert` en producción, `audit_zero_host_syncs == 0`).
- **Literatura Primaria:** Behrouz, Zhong & Mirrokni (2025, *Titans: Learning to Memorize at Test Time*, `arXiv:2501.00663`); Ye et al. (2024, *Differential Transformer*, `arXiv:2410.05258`); Dehghani et al. (ICML 2023, *Scaling Vision Transformers to 22B*, `arXiv:2302.05442`); Plate (1995, *Holographic Reduced Representations*); Ramsauer et al. (ICLR 2021, *Hopfield Networks is All You Need*); Gorishniy et al. (ICLR 2025, *TabM*, `arXiv:2410.24210`); Bachlechner et al. (2020, *ReZero*, `arXiv:2003.04887`); Gneiting & Raftery (2007, *Strictly Proper Scoring Rules*, *JASA*).

---

## 3. Pilar 3 (`W2-C1` y `W2-C2`): Núcleo Nativo Bare-Metal C++20/C++17, Seguridad SSRF RFC 3490, Escritura Atómica y RL/Observabilidad

### 3.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

Cuando un sistema de aprendizaje por refuerzo o evaluación institucional simula miles de trayectorias de mercado con libro de órdenes límite, comisiones reales, impacto transitorio de Obizhaeva–Wang, leyes bursátiles chinas (`T+1`, límites de precio al céntimo o *fen*, rebaja del impuesto de timbre de `10` a `5 bps` el `2023-08-28`) y acciones corporativas, o cuando descarga datos públicos y guarda artefactos en disco, aparecen **cuatro vulnerabilidades críticas de rendimiento, precisión y ciberseguridad**:

1. **El impuesto del `97.2 %–98.0 %` en la frontera Python ↔ C++ (`AoS` vs `SoA`):**
   - Aunque el paso individual de mercado estaba escrito en C++20 rápido (`5.12 µs` para `N=16` activos), llamar a C++ desde Python **paso a paso** consumía `180.03 µs` (`198.95 µs` con observaciones): **`97.16 %` del tiempo de CPU se desperdiciaba** validando escalares en Python (`25.2 %`), empaquetando listas de objetos *Array-of-Structures* (`AoS`) en `ctypes` (`22.5 %`), calculando hashes byte a byte (`13.9 %`) y desempaquetando `2·N` `dataclass` nuevas en cada paso (`32.1 %`). Para el universo completo de EE. UU. (`N=4,213`), un solo paso tardaba `55.13 ms` en vez de `0.99 ms`.
2. **Desbordamiento y borrado silencioso a `0.0` en el alineador C++17 `pareto_aligner_omp.cpp` (`[C12-FIN-P1-2]`):**
   - En la calibración post-entrenamiento (`neutralize_sessions_f64`), el solucionador QR de Householder reescalaba las exposiciones de factores pero **no** el vector de puntuaciones `score`. Ante valores finitos extremos de prueba de estrés (`score = [-1.5e308, ..., +1.5e308]`), el producto interno `ydot` desbordaba `binary64` a `±Inf → NaN` y devolvía silenciosamente el vector sin neutralizar con código de error `0`; y en neutralización parcial (`gamma = 0.5`), para cualquier `|score| > 1.34e154` (108 órdenes de magnitud por debajo de `DBL_MAX`), la suma de cuadrados `vb += db * db` desbordaba a `+Inf` y **borraba toda la señal de salida a `[-0.0, 0.0, ...]`** cuando la fórmula matemática $(1-\gamma)s/\sigma_s + \gamma s_\perp/\sigma_\perp$ es analíticamente invariante a escala y de orden $O(1)$. Igualmente, `cdf_implied_prob_up_sorted_f64` desbordaba `q_hi - q_lo` en cuantiles que cruzaban cero (`[-1e308]*4 + [+1e308]*5`), devolviendo `0.65` en lugar del **`0.575` exacto**.
3. **Ataque SSRF (*Server-Side Request Forgery*) mediante separadores Unicode RFC 3490 en `curl` + `libidn2` (`[C12-FIN-P1-1]`):**
   - Nuestro recolector HTTP [public_harvesters.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/public_harvesters.py) prohibía direcciones privadas (`127.0.0.1`, `localhost`, metadatos cloud `169.254.169.254`, CGNAT `100.64.0.1`) inspeccionando `urllib.parse.urlsplit(url).hostname`. Sin embargo, la norma internacional de nombres de dominio **RFC 3490 §3.1** define tres caracteres Unicode asiáticos equivalentes al punto ASCII `.`: el punto ideográfico `。` (`U+3002`), el punto de ancho completo `．` (`U+FF0E`) y el punto ideográfico de medio ancho `｡` (`U+FF61`).
   - **Contraejemplo real reproducido en auditoría (sin tráfico externo):** al pasar `'https://127。0。0。2/a'`, Python veía una cadena que no coincidía con `'127.0.0.2'` y la dejaba pasar; acto seguido, `curl 8.5.0` (enlazado con `libidn2/2.3.7`) traducía `。` a `.` antes de abrir el *socket* TCP e **intentaba conectarse en vivo a `127.0.0.2:443`**!
4. **Escrituras no atómicas en disco y mutación post-registro de oponentes RL congelados:**
   - Seis módulos escribían archivos JSON/Parquet truncando directamente el destino o usando nombres temporales predecibles `.{pid}.tmp` sin `O_NOFOLLOW` ni `fsync` (vulnerables a corrupción por corte eléctrico o ataques de enlace simbólico). Además, en la liga de auto-juego `multiagent_selfplay_env.py`, un agente registrado como «congelado» (`frozen=True`) podía alterar en secreto sus decisiones después del registro mutando el atributo de una clase auxiliar (`fake_mod.MutCfg.val[0] = -777777.0`) o un submódulo cíclico sin que cambiase su huella SHA-256, o provocar una denegación de servicio (`int_max_str_digits`) si una constante contenía `10**5000`.

### 3.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

1. **Rollout Vectorizado C++20 Structure-of-Arrays (`SoA`) con Contabilidad Exacta `i128` Femto-NAV y Acumulador `DD64`:**
   - En [v15_rollout_soa.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_rollout_soa.cpp), [v15_multiagent_sim.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_multiagent_sim.cpp) y el puente [rollout_soa_bridge.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/rollout_soa_bridge.py), sustituimos `T` llamadas Python por **una única llamada C ABI sin copias (`zero-copy`)** sobre bloques contiguos de memoria `[B, T, N]` (*Structure-of-Arrays*): $B$ mundos paralelos repartidos por OpenMP (`#pragma omp parallel for schedule(static)`), $T$ pasos temporales ejecutados en caché L1/L2 sin una sola reserva dinámica de memoria (`0` `new`/`malloc` dentro del bucle) y $N$ activos.
   - **Contabilidad monetaria exacta en `int128` (*femto-unidades*):** para que el valor liquidativo (*Net Asset Value*, NAV) y el efectivo no sufran deriva de coma flotante ni dependan del orden de suma entre arquitecturas ARM64 y x86-64, toda magnitud monetaria se representa como entero con signo de 128 bits en unidades de $10^{-15}$ (`FEMTO_SCALE = 1,000,000,000,000,000` $< 2^{53}$):
     $$\text{NAV}_{\text{femto}, t} = \text{Cash}_{\text{femto}, t} + \sum_{i=1}^N \operatorname{round\_ties\_even}\!\left(\frac{q_{\text{micro}, i, t} \cdot P_{\text{femto}, i, t}}{10^6}\right) \in \mathbb{Z}_{128},$$
     y las políticas lineales internas evalúan sus productos escalares mediante el acumulador doble-doble compensado `DD64` (`TwoSum` de Knuth + `std::fma(a, b, -p)` compilado estrictamente con `-fno-fast-math -ffp-contract=off` y preescalado diádico `std::frexp`/`std::ldexp` cuando $|\text{exp}| > 900$).
   - **Paridad criptográfica de `0` bits y aceleración medida:** el motor verifica solapamiento de punteros (`V15_ROLLOUT_BUFFER_ALIASING`), alineación natural LP64, sello `Mode A` y aislamiento `FM-8` con **reversión atómica todo-o-nada** si cualquier paso falla. El digest SHA-256 terminal es **idéntico bit a bit (`0`-bit drift)** entre `1` y `8`/`16` hilos OpenMP y frente al espejo exacto en Python, logrando:
     - **`197.6×–315.2×`** en un mundo (`B=1`) y **`994.4×–2,551.1×`** en `B=16` mundos para `WorldStepperV3SoA` (`24,004 µs → 9.41 µs` por paso-mundo en `N=256`);
     - **`46.4×–50.3×`** en un mundo y **`384.2×–440.9×`** (`B=16, omp=16`, `47,015.8 µs → 106.63 µs` en `N=4,213`; **`393.2×–544.6×`** según configuración de lote/hilos `B=16..32` en `MultiAgentMarketEnv` SoA) para la simulación reactiva de 5 poblaciones con materialización directa de observaciones en `FP32`.
2. **Invariancia Diádica de 623 Décadas en `pareto_aligner_omp.cpp` (`C++17 ASan + UBSan Clean`):**
   - En [pareto_aligner_omp.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/calibration/native/pareto_aligner_omp.cpp#L854-L997), antes de ejecutar la factorización QR o la mezcla parcial $0 < \gamma < 1$, extraemos el exponente binario máximo de las puntuaciones finitas de la sesión:
     $$M_s = \max_{i} |s_i| = m_s \cdot 2^{e_s}, \quad m_s \in [0.5, 1), \qquad \tilde{s}_i = \operatorname{ldexp}(s_i,\, -e_s) \in [-1, 1].$$
   - Toda la proyección ortogonal de factores $\tilde{s}_\perp = \tilde{s} - X (X^\top X + \lambda I)^{-1} X^\top \tilde{s}$ y la combinación estandarizada $(1-\gamma)\tilde{s}/\sigma_{\tilde{s}} + \gamma \tilde{s}_\perp / \sigma_{\tilde{s}_\perp}$ se evalúan en coordenadas preescaladas $\tilde{s}$ (donde $2^{e_s}$ se cancela exactamente en el cociente). Si $\gamma = 1$ y algún residuo reescalado $\operatorname{ldexp}(\tilde{s}_{\perp,i}, e_s)$ superase `DBL_MAX` (por ejemplo, $s = [1.7\text{e}308, 1.7\text{e}308, 1.7\text{e}308, -1.7\text{e}308]$, cuyo residuo analítico es $-2.55\text{e}308 < -\text{DBL\_MAX}$), se aplica un retroceso diádico uniforme mínimo de `1` bit preservando suma cero y proporción transversal exacta (`out[3]/out[0] == -3.000000000000` a `1e-13`). Del mismo modo, `cdf_straddle_frac_f64` preescala $(q_{\text{lo}}, q_{\text{hi}})$ por $0.5$ cuando superan $10^{300}$, devolviendo **`0.575000` exacto** en `±DBL_MAX`.
3. **Muralla Anti-SSRF RFC 3490 / UTS-46 y Validación Salto a Salto en `public_harvesters.py` y `high_density_public_sources.py`:**
   - En [public_harvesters.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/public_harvesters.py#L327-L422), `_validate_public_https_url` impone **`host.isascii() and parsed.netloc.isascii()`** y la expresión regular estricta `re.fullmatch(r"[a-z0-9.-]+", host_l)` **antes** de cualquier comprobación de nombres internos, conversión `socket.inet_aton` (que caza notaciones octales `0177.0.0.1`, hexadecimales `0x7f000001`, decimales `2130706433` y abreviadas `127.1`) o validación `ipaddress.ip_address` (`is_global`, bloqueando CGNAT `100.64.0.0/10`, RFC 1918, loopback, link-local IMDS e IPv6 mapeado).
   - Además, `curl` se ejecuta **jamás con `-L` (`--location`)**: cada redirección HTTP `30x` se intercepta en Python y su cabecera `Location:` vuelve a pasar completa por `_validate_public_https_url` antes de autorizar el siguiente salto. Verificado contra **`71/71` vectores SSRF hostiles + `6/6` vectores de envenenamiento por redirección + sonda diferencial `ctypes` directa contra `libidn2.so`** (`idn2_to_ascii_8z`), además de la lista blanca cerrada `ALLOWED_PUBLIC_HOSTS` y cuarentena `NON_STRICT_PIT_FEATURE_SET` (`14/14` series) en [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py). Si un servidor externo responde con un reto anti-bot o CAPTCHA, el recolector devuelve inmediatamente `(403, b"", "blocked_by_challenge")` sin intentar jamás sortearlo.
4. **Escritura Atómica POSIX (`6/6` Escritores) y Hash Transitivo Anti-Suplantación en `multiagent_selfplay_env.py`:**
   - Los `6` escritores de persistencia crean un archivo temporal con nombre aleatorio `uuid4().hex` en el mismo directorio destino usando `os.open(..., O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)`, vuelcan y sincronizan físicamente (`flush()` + `os.fsync()`), verifican el SHA-256 leído de disco, rechazan enlaces simbólicos existentes o colgantes (`PermissionError`), ejecutan el reemplazo atómico `os.replace`, sincronizan el directorio padre y eliminan cualquier `.tmp` huérfano incluso ante `BaseException` (`KeyboardInterrupt`).
   - En [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py#L3448-L3566), queda prohibido `pickle` (`UNTRUSTED_PICKLE_FORBIDDEN`); `_hash_global_binding` recorre transitivamente con detección de ciclos (`_MAX_GLOBAL_BINDING_DEPTH = 12`) clases heredadas, metaclases, métodos estáticos, propiedades, cierres y submódulos no pertenecientes a *frameworks* verificados en `sys.modules`, codificando enteros arbitrarios vía `_hash_exact_int_bytes` (`to_bytes` en lugar de `repr` decimal, inmune a `±10**5000`). En paralelo, [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py) garantiza críticas `Cal-QL` coercitivas $\min(Q_{\text{cal}} - V^{\text{DFL}}) \ge 0$ y recompensas potenciales telescópicas de Ng–Harada–Russell libres de *reward hacking*, mientras [v15_observability_traces.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/v15_observability_traces.py) resuelve con exactitud la frontera de desbordamiento `tie-to-even` de enteros gigantes en `binary64` (`±(2^1024 - 2^970)`).

### 3.3 (c) Diagrama de Secuencia del Pilar `W2-C1 / W2-C2`

```mermaid
sequenceDiagram
    participant PY as "Python Host (Zero-Copy / Validador)"
    participant CURL as "Guardia SSRF RFC 3490 + curl sin -L"
    participant SOA as "Motor C++20 SoA OpenMP (i128 Femto-NAV)"
    participant FS as "Escritor Atomico POSIX (O_NOFOLLOW + fsync)"

    PY->>CURL: "1. Solicita URL HTTPS publica"
    Note over PY,CURL: "Rechaza no-ASCII (U+3002/FF0E/FF61), inet_aton, CGNAT, IMDS (71/71 bloqueados antes de libidn2)"
    CURL-->>PY: "Payload verificado SHA-256 (o 403 fail-closed ante CAPTCHA)"
    PY->>SOA: "2. Unica llamada C ABI v15_rollout_soa_execute([B, T, N] punteros contiguos)"
    Note over SOA: "OpenMP sobre B mundos, T pasos en L1/L2, 0 mallocs, DD64 -ffp-contract=off, i128 exacto"
    SOA-->>PY: "out_nav_fp64 + out_obs_fp32 + SHA-256 terminal (0-bit drift, 384x-544.6x speedup)"
    PY->>FS: "3. Persistir artefacto o manifiesto"
    Note over FS: "O_CREAT|O_EXCL|O_NOFOLLOW 0o600 uuid4.tmp -> fsync -> verificar SHA-256 -> os.replace"
    FS-->>PY: "Confirmacion atomica (0 archivos .tmp huerfanos)"
```

### 3.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** La transformación de *Array-of-Structures* (`AoS`) a *Structure-of-Arrays* (`SoA`), el endurecimiento SSRF frente a homógrafos IDNA/RFC 3490, la escritura atómica POSIX `write-fsync-rename`, el uso de `Cal-QL` (Nakamoto et al., NeurIPS 2023) y el moldeado potencial de recompensas (Ng, Harada & Russell, ICML 1999) son técnicas clásicas de ingeniería de sistemas y aprendizaje por refuerzo aplicadas aquí sin concesiones.
- **`[Síntesis]`:** La contabilidad financiera determinista multi-mercado en enteros de 128 bits (`i128` *femto-NAV*) con leyes microestructurales fechadas (`XNYS`, `XSHG`/`XSHE` `T+1` y timbre `10→5 bps`, `CRYPTO 24/7` *funding* 8h) que logra **paridad criptográfica exacta de `0` bits SHA-256** entre Python puro y C++20 multihilo OpenMP, combinada con el preescalado diádico de 623 órdenes de magnitud en `pareto_aligner_omp.cpp` y la auditoría transitiva anti-mutación de grafos de objetos Python para ligas de auto-juego.

### 3.5 (e) Recibos Verificados Exactos

- **Certificación Adversarial Dual Pass-3 (`10.0/10 · 0 P0 / 0 P1 / 0 P2 · GO`):** firmada tanto por `Gemini 4 Neon XHigh` como por `Gemini 4 Carbon High` con `15/15` archivos Pass-3 y `139/139` archivos del árbol `W2-C1/C2` idénticos bit a bit (`START == END`).
- **Artefactos Clave y SHA-256 Verificados:**
  - [v15_rollout_soa.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_rollout_soa.cpp) (`3af83634f302c478f09eaef9d761b677b30fbbd45c8b2d1cf8d1444b755ed96b`), [v15_multiagent_sim.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_multiagent_sim.cpp) (`fb117dd3f8bbd410cbf1d61341b69cba0f4e7270dd454a4ff34807b2b0e4d4af`), [rollout_soa_bridge.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/rollout_soa_bridge.py) (`d6c5a29de6641945c5da8692c1d533ef99690209d120720b56cfcfcdce2518e3`).
  - [pareto_aligner_omp.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/calibration/native/pareto_aligner_omp.cpp) (`e0cc5705e236ba2f7b0b783f2d874330d8f2f8081802fc881d98ac8db2862b42`).
  - [public_harvesters.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/public_harvesters.py) (`0397d54d3fa1d7c2674be01b88fba2561c9592721ecb1038d0d3a2542595278d`) y [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py) (`1e6d12a657b40fc3dcd2e71eb3b16d4453f4988d73c9586da5292a69a9a24342`), reporte [v15_high_density_sources_audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_high_density_sources_audit.md).
  - [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py) (`5d88bdf02fc85c24fd8c8f54b3e30547a5ceb0ee26c4921efe202e230735ff0e`), [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py) (`4864e70c5f8ed81c2c757ef13e43e9099a4afb4c3d832f5e4fe13384c7a0e970`), [blackwell_fp32_profile.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/ops/blackwell_fp32_profile.py) (`c90fcdf652a6312340870a3975062d4011008c545f9efeada399c9e12e3a71aa`), [v15_observability_traces.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/v15_observability_traces.py) (`c5bc6ac4376c777d56e6af0b1ef0fb7e586bb65b350939272b7beae1f72915ae`).
- **Pruebas y Sanitizadores:** `ctest` C++20 Release `3/3 passed in 0.36s` + `ASan+UBSan -Werror -fno-sanitize-recover=all` `3/3 passed`; `pareto_aligner_omp.cpp` C++17 `ASan+UBSan -Werror` `100 % PASS`; `pytest -W error` combinado **`211 passed, 3 CUDA-skipped in 70.28s`** (+ `34 passed` en PRM; `128/128` tests auditados con *hook* de cero fugas de entorno/determinismo; `67/67` módulos con arranque virgen limpio).
- **Literatura y Estándares Primarios:** IETF **RFC 3490** (*IDNA*, Fältström, Hoffman & Costello, 2003); Unicode **UTS #46**; Obizhaeva & Wang (2013, *Optimal trading strategy and supply/demand dynamics*, *J. Financial Markets*); Nakamoto et al. (NeurIPS 2023, *Cal-QL*, `arXiv:2303.05479`); Ng, Harada & Russell (ICML 1999, *Policy invariance under reward transformations*); Knuth (1997, *TAOCP Vol. 2*, `TwoSum`).

---

## 4. Pilar 4 (`W2-D`): Los `4` Módulos de Kernels Triton Blackwell IEEE `FP32` (`sm_120` y `sm_121`)

### 4.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

Programar *kernels* personalizados en Triton (`3.8.0` sobre CUDA `13.0`) para la nueva generación de GPUs **NVIDIA Blackwell** —tanto nuestro nodo local **`NVIDIA GB10` (`sm_121`, 48 SMs, 24 MB L2, 273 GB/s LPDDR5X unificada)** como el nodo objetivo **`NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, 188 SMs, 128 MB L2, 96 GB GDDR7 @ 1,597 GB/s)**— presenta **cinco trampas de hardware y compilador** que pasan desapercibidas si no se desensambla el código máquina real (`PTX` y `SASS`):

1. **Truncamiento silencioso a `TF32` en `tl.dot` y literales `FP64` truncados a `FP32` por Triton `3.8.0`:**
   - Por defecto, `tl.dot(A, B)` en Triton emite instrucciones Tensor Core `TF32` que truncan los 13 bits inferiores de la mantisa `FP32` (error relativo $\sim 2^{-10} \approx 10^{-3}$, destruyendo la ley `#1934`). Además, descubrimos una trampa crítica del compilador Triton `3.8.0`: escribir un literal decimal como `1e-12` o `1e-6` dentro de un kernel `@triton.jit` sobre tensores `tl.float64` **lo redondea primero a `float32`** (`0d3D71979980000000`), inyectando ruido de $10^{-7}$ en cálculos que pretendían ser exactos a $10^{-16}$.
2. **Techo estricto de Memoria Compartida (`SMEM`) en Blackwell (`99 KiB` frente a `228 KiB` de H100):**
   - A diferencia de una H100 (`sm_90`), cada multiprocesador (`SM`) de Blackwell workstation/cliente (`sm_120`/`sm_121`) permite un máximo hardware *opt-in* de **`101,376 B` (`99 KiB`)** de memoria compartida por bloque (`CTA`). Plantillas heredadas de H100 (`128×64, stages=4` = `177 KiB`) o incluso `(64×32, stages=2)` a dimensión `D=128` (`98,432 B` > tope seguro de `96 KiB`) provocaban fallos `OutOfResources` en tiempo de ejecución o derramaban cientos de bytes de registros a memoria local lenta (*stack spill* de `704–1,544 B`).
3. **Explosión de VRAM $O(M \cdot T \cdot W)$ y límite de rejilla `gridDim.y > 65,535` en normalización móvil RevIN (`FE-2`):**
   - Calcular media y varianza móvil causal sobre una ventana $W=252$ en PyTorch estándar mediante `tensor.unfold` materializa una vista gigante de **`4.35 GiB`** de VRAM (frente a `447.3 MiB` reales), falla por hardware CUDA cuando la longitud temporal $T \ge 65,536$ si se mapea a `gridDim.y`, y en el pase *backward* un valor `NaN` fuera de la ventana activa contaminaba los gradientes pasados a través del producto IEEE `0.0 * NaN = NaN` (`CARBON-C4A-R2-P1-1`).
4. **Giro espurio de `±90°` por fusión `fma.rn.f64` en la geometría $SO(2)$ de `F2` (`K6-F2-SO2`):**
   - Al calcular el ángulo entre un estado de fase $h \in \mathbb{R}^2$ y una perturbación casi paralela $d \approx \alpha h$ (con magnitudes grandes $10^{12}\dots 10^{35}$), el determinante 2D $h_x d_y - h_y d_x$ vale analíticamente $0$. Sin embargo, si `ptxas` contrae la resta en una instrucción `fma.rn.f64(hx, dy, -hy*dx)`, el error de redondeo asimétrico del segundo producto no es cero y domina el signo, provocando una **rotación falsa de `±90°`**.
5. **Tasa `1:64` de `FP64` en Blackwell y atascos por cuantiles empatados en `K3-CRPS-FZ0`:**
   - En `sm_120`/`sm_121`, las unidades `FP64` van `64×` más lentas que las `FP32` (`0.484 TFLOPS` vs `31.0 TFLOPS` en `GB10`). Si el kernel de pérdida probabilística conjunta `CRPS + Fissler–Ziegel (VaR, ES)` cae a `FP64` cada vez que dos de los 19 cuantiles empatan (`50,556 × 20` celdas), emite `~8,785` instrucciones `f64` y se ralentiza a `8.640 ms`.

### 4.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

Los cuatro módulos sellados en `src/mars_titan/v15/kernels/` resuelven cada cuello de botella combinando algoritmos libres de error (*Error-Free Transformations*, EFT) en ensamblador PTX `.rn.f32` con promociones puntuales exactas en `FP64` mediante *bitcasts* enteros de 64 bits (`struct.unpack('<q', struct.pack('<d', x))[0]` → `tl.int64` → `.to(tl.float64, bitcast=True)`):

1. **[triton_v15_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py) (`FE-1..4`, destacando `FE-2` Two-Stack Chan–Welford $O(M \cdot T)$):**
   - En lugar de recalcular cada ventana deslizante $[t-W+1, t]$ en $O(W)$ pasos ni materializar tensores `unfold` en $O(M \cdot T \cdot W)$, `FE-2` divide el eje temporal en bloques de tamaño $W$ (algoritmo de dos pilas de **Van Herk–Gil–Werman**), precalcula estadísticas sufijas y prefijas mediante la **fórmula paralela libre de cancelación de Chan–Golub–LeVeque (1979)** en `FP64`:
     $$n_{AB} = n_A + n_B, \quad \delta = \mu_B - \mu_A, \quad \mu_{AB} = \mu_A + \delta \frac{n_B}{n_{AB}}, \quad M_{2,AB} = M_{2,A} + M_{2,B} + \delta^2 \frac{n_A n_B}{n_{AB}},$$
     y fusiona cada ventana en **$O(1)$ operaciones por instante**, con rejilla linealizada 1D `gridDim.x` (soportando $T \ge 65,536$) y retropropagación analítica `_CausalRevInTwoStackFn` con compuerta de cotangente cero (`has_gy`, `has_gs`), reduciendo el tiempo en `GB10` de **`54.501 ms → 0.821 ms` (`66.40×` en Pass-1 / `0.866 ms` = `62.93×` con todas las guardas Pass-3)** y la VRAM en **`9.96×` (`4.35 GiB → 447.3 MiB`)**, con `0 B` de *stack spill*.
2. **[triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py) (`K1-TSSA` Temporal y `K2-CSSSA` Transversal `FM-8`):**
   - Implementan atención Flash-style con `44/44` llamadas `tl.dot(..., input_precision="ieee")`, *online softmax* en base 2 (`exp2`) desplazado por el máximo para evitar desbordamientos, aislamiento duro `FM-8` en `int8` dentro del mosaico sin sincronizaciones, particionado `split-N` para saturar los `188` SMs de `sm_120`, activación de copias asíncronas hardware `cp.async` (`0 → 38..140` instrucciones) y poda estricta del espacio de *autotuning* bajo el techo **`SMEM <= 98,304 B (96 KiB) < 101,376 B`** (máximo real medido en todos los `cubins`: **`91,456 B`**).
3. **[triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py) (`K5-DELTANET` con Freno de Yaad y `K6-F2-SO2` Sin Contracción FMA):**
   - `K5-DELTANET`: regla delta rápida con normalización de claves en la esfera unidad `FP64`, freno robusto de Yaad $\operatorname{hypot}(\|e_t\|_2, \delta)$ contra valores atípicos de $10^4\sigma$, producto escalar `dalpha` exacto en `tl.float64` dividido en 4 vías y barrera de alcance CTA (`bar.sync 0; fence.acq_rel.cta; bar.sync 0;`, `0` interbloqueos a `2,048` CTAs, `1.83×–2.27×` de aceleración).
   - `K6-F2-SO2`: retracción en el grupo $SO(2)$ con cargas vectoriales `.v2.b32`, preescalado diádico `ldexp`, determinante 2D en PTX **no contraído** (`mul.rn.f64` seguido de `sub.rn.f64`, eliminando al `100 %` el giro espurio de `±90°` hasta $2^{600}$) y cota subnormal $2^{-126}$ en *backward* (`0 B` de *spill*, `0.577 → 0.149 ms` = **`3.86×`**, alcanzando **`230.9 GB/s` = `84.6 %` del pico físico de memoria de `GB10`**).
4. **[triton_v15_decision_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_decision_kernels.py) (`K3-CRPS-FZ0` Double-Single `.rn.f32` y `K4-KKT-VAL` Cero-Spill):**
   - `K3-CRPS` / `K3-CRPS-FZ0`: ejecuta la integral `CRPS` + pérdida estrictamente propia de Fissler–Ziegel `(VaR, ES)` usando **aritmética Dekker Double-Single (`hi + lo`)** con redondeo IEEE explícito en PTX (`add.rn.f32`, `mul.rn.f32`, `fma.rn.f32` inline-asm, inmune a fusiones del compilador). Esto proporciona **`48` bits efectivos de mantisa usando `0` instrucciones `FP64`** en el camino rápido (`0 B` de *spill*, error máximo `<= 2.00e-09` / `7.44e-09` frente al oráculo `FP64` en `20,000` filas de estrés), acelerando `fwd+bwd` **`11.01×`** en cuantiles normales (`4.084 → 0.371 ms`, **`74.07×` frente a PyTorch Eager**) y **`22.51×`** en cuantiles empatados (`8.640 → 0.384 ms`, `0 / 50,556` caídas a `FP64`).
   - `K4-KKT` / `K4-KKT-VAL`: proyector de pesos de cartera neutrales con cajas $[l_i, u_i]$ y tope de apalancamiento bruto en `tl.float64` exacto (`4e-16`), troceado en bloques `C=1024, warps=8` para lograr **`0 B` de *stack spill*** hasta $N=4,096$, con validador fusionado de 5 bits en `out_err_flag` diferido (`0.082–0.096 ms`, **`5.04×–5.91×`**, `0` syncs, apto para CUDA Graphs) y detector de solapamiento de memoria por intervalos virtuales absolutos de bytes `(lo_ptr, hi_ptr_exclusive)` que caza vistas desplazadas `untyped_storage()[16:]` y `from_dlpack`.

### 4.3 (c) Diagrama de Arquitectura del Pilar `W2-D`

```mermaid
flowchart TD
    subgraph MODS["4 Modulos Triton Sellados (src/mars_titan/v15/kernels/)"]
        M1["triton_v15_fe_and_targets.py: FE-1 RankGauss | FE-2 Two-Stack RevIN O(M*T) 62.9x-66.4x | FE-3 QIS | FE-4 19Q"]
        M2["triton_v15_ssa_kernels.py: K1-TSSA Temporal | K2-CSSSA Transversal FM-8 (44/44 tl.dot IEEE + cp.async)"]
        M3["triton_v15_geometry_kernels.py: K5-DELTANET Yaad + FP64 dalpha | K6-F2-SO2 Det .rn.f64 Sin Giro 90 Grados (84.6% BW)"]
        M4["triton_v15_decision_kernels.py: K3-CRPS-FZ0 Dekker DS 48-Bit (0 ops f64, 11x-22.5x) | K4-KKT-VAL Chunked 0-Spill"]
    end

    subgraph COMP["Compilacion Dual Blackwell (Triton 3.8.0 + CUDA 13.0)"]
        SM121["Target Local: NVIDIA GB10 (sm_121, 48 SMs, 24 MB L2, 158 Cubins Vivos)"]
        SM120["Target Escalon 3: RTX PRO 6000 Blackwell (sm_120, 188 SMs, 128 MB L2, 54 Cubins Offline Dual)"]
    end

    subgraph AUDIT["Auditoria Binaria cuobjdump --dump-resource-usage -sass (212 / 214 Cubins)"]
        A1["0 Tokens PTX Prohibidos (.tf32, .bf16, .f16, .e4m3, .e5m2, wgmma, tcgen05)"]
        A2["0 Instrucciones SASS Baja Precision (0 HMMA/QMMA/BMMA/HADD2/HMUL2)"]
        A3["SMEM Max = 91,456 B <= 98,304 B (96 KiB) < 101,376 B Limite Fisico Opt-In"]
        A4["Bitcasts Exactos i64 -> f64 (0 Literales FP64 Truncados a FP32) + Memcheck 0 Fallos"]
    end

    M1 & M2 & M3 & M4 --> SM121 & SM120
    SM121 & SM120 --> A1 & A2 & A3 & A4
```

### 4.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** La atención por mosaicos con *online softmax* (Dao et al., FlashAttention-2, 2023), el algoritmo de ventanas deslizantes de dos pilas (Van Herk, 1992; Gil & Werman, 1993), la fusión paralela de momentos (Chan, Golub & LeVeque, 1979), la aritmética Double-Single de Dekker (1971) y la regla `DeltaNet` (Yang et al., NeurIPS 2024) son algoritmos clásicos reescritos a bajo nivel PTX/Triton para el perfil de registros y `99 KiB` SMEM de NVIDIA Blackwell.
- **`[Síntesis]`:** El kernel `K3-CRPS-FZ0` que evalúa y retropropaga simultáneamente la pérdida estrictamente propia de `19` cuantiles + Fissler–Ziegel `(VaR, ES)` con precisión de `48` bits usando exclusivamente instrucciones escalares `.rn.f32` (`0` operaciones `FP64` incluso con cuantiles empatados), junto con la retracción `K6-F2-SO2` inmune a inversión colineal por FMA y la validación diferida `K4-KKT-VAL` compatible con **CUDA Graphs** de cero sincronizaciones.
- *Compromiso técnico documentado con honestidad:* en `K4-KKT` sin validación a $N \in \{2048, 4096\}$, el troceado `C=1024` elimina todo el derrame de pila (`0 B` spill) y acelera `K4-KKT-VAL` (`1.61×–1.80×`), a cambio de una relectura de caché L1 en el camino sin validación (`0.214 → 0.315 ms`); y en `K5_bwd_D64`, exigir exactitud `FP64` incondicional en `dalpha` deja un derrame residual controlado de `120–192 B` manteniendo **`1.83×–2.27×`** de mejora neta (`0 B` de derrame en `D=32`).

### 4.5 (e) Recibos Verificados Exactos

- **Los `4` Módulos Sellados (`10.0/10 · 0 P0 / 0 P1 / 0 P2 · GO`, intactos desde `#2686` hasta Pass-7 `#2821`):**
  - [triton_v15_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py) (`SHA-256: 0bdece77aef57a313fdf46c63c13af0cffe65ffe62536f06e17aa88d8e5b4938`)
  - [triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py) (`SHA-256: a6d1a15037fb1713ee76342f1c692a0b023711e36109121b2b074be38ff7e21d`)
  - [triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py) (`SHA-256: e5b45595f6f0cddab32659baac963a03e3a865fd194ca16f89ae9f11d374c84c`)
  - [triton_v15_decision_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_decision_kernels.py) (`SHA-256: 484f137cd8087bc8019737dea2c7981c32cb94ee4ed2dabbbc5bb2feec308f30`)
- **Informe Primario y Pruebas en Hardware Real (`NVIDIA GB10 sm_121`):** [v15_blackwell_fp32_kernels_report.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_blackwell_fp32_kernels_report.md), [test_v15_blackwell_triton_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_blackwell_triton_fp32.py) y [test_v15_fast_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_fast_fe_and_targets.py) (**`312 passed in 96.55s–243.61s`** con `-W error`, `0` fallos en `compute-sanitizer --tool memcheck`, `212` `cubins` verificados en Wave-2 Pass-4 + `214` en Commit 4).
- **Literatura Primaria:** Dekker (1971, *A floating-point technique for extending the available precision*, *Numerische Mathematik*); Chan, Golub & LeVeque (1979, *Updating Formulae and a Pairwise Algorithm for Computing Sample Variances*); Van Herk (1992) & Gil & Werman (1993); Dao (2023, *FlashAttention-2*, `arXiv:2307.08691`); Fissler & Ziegel (2016, *Higher order elicitability and Osband's principle*, *Annals of Statistics*); Yang et al. (NeurIPS 2024, *Parallelizing Linear Transformers with the Delta Rule*, `arXiv:2406.06484`).

---

## 5. Pilar 5 (`W2-E`): Preentrenamiento SSL de Modelo del Mundo Cero-Sincronizaciones con CUDA Graphs

### 5.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

En la Etapa 1 del currículum V15, las cinco familias aprenden la «física del mercado» (volatilidad realizada, saltos, liquidez, geometría de estados latentes `JEPA`/`SIGReg`) mediante aprendizaje autosupervisado (*Self-Supervised Learning*, SSL) sobre décadas de datos `Mode A` antes de ver etiquetas de decisión. Al perfilar en vivo el motor inicial sobre nuestra GPU **`NVIDIA GB10`**, descubrimos **tres problemas gravísimos**:

1. **La GPU iba hasta `2.36×` MÁS LENTA que un solo hilo de CPU por culpa de `1,385–1,578` sincronizaciones por paso:**
   - En `F4` (`D=256`), un paso de entrenamiento tardaba **`209.03 ms` en la GPU `GB10` frente a `88.52 ms` en 1 hilo de CPU** (`122.08 ms` vs `79.99 ms` en `F1`). ¿Por qué? Porque cada llamada a `bool(torch.isfinite(t).all())`, cada bucle Python `for pid in sorted(rows_by_pid.keys()):`, cada lectura `.item()` en el balanceador de pérdidas y cada `torch.equal` en el profesor EMA obligaba a la CPU a frenar en seco y esperar a que la GPU vaciase toda su cola de trabajo (`1,385` a `1,578` paradas completas por cada lote). Además, cualquier `.item()` hace **imposible** capturar el paso dentro de un **`CUDA Graph`** (`RuntimeError: cudaStreamCaptureUnsupported`).
2. **Estancamiento numérico del profesor EMA en `FP32` y desbordamiento en `±FLT_MAX`:**
   - En arquitecturas tipo `JEPA` (Assran et al., 2023), la red «profesor» $\bar{\theta}_t$ se actualiza como media móvil exponencial muy lenta de la red «estudiante» $\theta_t$:
     $$\bar{\theta}_t = \tau \bar{\theta}_{t-1} + (1 - \tau)\theta_t, \qquad \tau \in [0.9999,\, 0.99999].$$
   - En `FP32` estándar (cuya unidad en la última posición es $\operatorname{ulp}(1) = 2^{-23} \approx 1.19 \times 10^{-7}$), si un peso del profesor vale $\bar{\theta} = 1.0$ y el estudiante se mueve ligeramente a $\theta = 1.001$, la actualización vale $(1 - 0.99999)(0.001) = 10^{-8} < \frac{1}{2}\operatorname{ulp}(1)$: **el redondeo IEEE `FP32` descarta el `100 %` de la actualización y el profesor queda congelado permanentemente**. Por otro lado, una compensación ingenua de Kahan sin reescalar desborda a `±Inf` cuando los tensores se acercan a `±FLT_MAX` ($3.4028 \times 10^{38}$).
3. **¿Cómo hacer cumplir controles *fail-closed* de seguridad (fugas post-2024, quimeras `FM-8`, desbordamiento módulo-256 en `EraTag`, `lr = NaN`) DENTRO de un `CUDA Graph` sin detener la GPU ni corromper los pesos?**
   - Dentro de un `CUDA Graph` pregrabado, la CPU no puede ejecutar un `if` condicional para abortar antes de `optimizer.step()`. En las auditorías hostiles Pass-2 a Pass-6 se reprodujeron ataques extremos:
     - Pasar `lr_tensor = NaN` o `-1.0` envenenaba `33/33` parámetros y `12/12` buffers EMA con `fault_flag == 0`.
     - Pasar un entero ancho `era_tag = 256` o `257` en `int64` y convertirlo directamente con `.to(torch.int8)` sufría **envolvimiento módulo 256**, transformando `256 → 0 (STALE_PIT)` y `257 → +1 (FRESH)` sin disparar ninguna alarma!
     - Compartir un mismo tensor `lr` (o vistas `.view(())` aliadas) entre dos grupos de parámetros de `AdamW` (`decay` / `no_decay`) sobrescribía el valor instantáneo durante la captura de `PretrainCUDAGraphRunner(..., restore_initial_state=True)`, y devolver tensores sin `.detach()` retenía referencias al grafo C++ `AccumulateGrad` entre *streams* CUDA.

### 5.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

El motor [pretrain_world_model_curriculum.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py) (`PretrainWorldModelEngine` + `PretrainCUDAGraphRunner`) logra velocidad de hardware puro manteniendo **todas** las garantías científicas mediante cuatro mecanismos matemáticos en dispositivo:

1. **Suma Compensada Kahan–Knuth `TwoSum` de 2 Etapas Libre de Desbordamiento (`0.00 ULP` de Deriva):**
   - Cada parámetro del profesor EMA mantiene en GPU un par de tensores `FP32` `(hi, lo)` cuya suma formal representa el estado con ~48 bits de precisión. Para evitar cualquier desbordamiento intermedio hasta `±FLT_MAX` ($\forall \tau \in [0, 1]$), escalamos los sumandos por $\frac{1}{4}$ (exacto en binario, resta 2 al exponente sin perder un solo bit de mantisa), descomponemos $\tau = \tau_{\text{hi}} + \tau_{\text{lo}}$ y $(1-\tau)$ con exactitud, aplicamos dos etapas sucesivas de la transformación libre de error `TwoSum(a, b)` de Knuth:
     $$s = \operatorname{fl}(a + b), \quad \hat{b} = \operatorname{fl}(s - a), \quad e = \operatorname{fl}\!\left(\operatorname{fl}(a - \operatorname{fl}(s - \hat{b})) + \operatorname{fl}(b - \hat{b})\right) \implies a + b = s + e \text{ (exacto)},$$
     acumulando tanto los términos principales como los residuos cruzados `lo`, y reescalamos al final por $4$.
   - Para la familia `F2`, la actualización EMA respeta la geometría circular $SO(2)$ mediante interpolación geodésica polar (`SLERP`), incluyendo manejo exacto de vectores antípodas $(1,0) \leftrightarrow (-1,0) \to (0,1)$.
   - **Recibo numérico medido en `GB10`:** tras `1,000` pasos EMA con $\tau = 0.9999$ y $\tau = 0.99999$, el error de `hi` frente a un oráculo exacto `Decimal` de 120 dígitos es **`0.00 ULP`** ($|\text{hi} + \text{lo} - \theta_{\text{FP64}}| \le 2.30 \times 10^{-13}$), incluyendo $\tau = 2.9 \times 10^{-8} < 2^{-25}$ y entradas en `±FLT_MAX`.
2. **Cortafuegos Asíncrono de `9` Bits en Dispositivo (`fault_flag_i32`) con Saturación Anti-Wraparound:**
   - Todas las comprobaciones se evalúan mediante álgebra booleana vectorizada en GPU sin un solo `.item()`, acumulando con `bitwise_or_` un registro entero estático `fault_flag_i32`:
     - **Bit `1` (`0x001`):** pérdida, gradiente, entrada activa o `lr_tensor` no finito (`NaN`/`±Inf`) o `lr_tensor < 0`.
     - **Bit `2` (`0x002`):** violación del sello `Mode A` (`ts_ns >= SEAL_CUTOFF_TS_NS` en cualquiera de los 4 tensores temporales o `batch_max_train_ts_t`).
     - **Bit `4` (`0x004`):** violación de madurez del maestro `B1` en `F5` (`b1_matured_ts_ns >= context_ts_ns`).
     - **Bit `8` (`0x008`):** violación de causalidad temporal `JEPA` (`target_ts_ns <= context_ts_ns` en filas activas).
     - **Bit `16` (`0x010`) / Bit `64` (`0x040`):** violación de madurez observable o pesos de purificador negativos.
     - **Bit `32` (`0x020`):** centinela `PADDING_TS_NS` / `INT64_MIN` o fecha pre-1926 en fila activa.
     - **Bit `128` (`0x080` — Guardia `FM-8`):** cualquier ID de partición fuera de las 9 particiones legales (cazando las `12/12` quimeras ilegales como `19` o `64`, así como `-1` en una fila marcada como activa `row_valid_mask=True`).
     - **Bit `256` (`0x100` — Guardia `EraTag` con *clamp* previo):** al copiar etiquetas de era desde enteros anchos (`int16`/`int32`/`int64`) al buffer estático `int8`, ejecutamos `torch.clamp(raw, -2, 2).to(torch.int8)` **antes** del *cast*, de modo que `±256`, `±65536` o `±2^{40}` aterrizan en `±2` (jamás en `{-1, 0, +1}`) y enclavan el bit `256` con **`0` syncs**. (Un lote con 5 fallos simultáneos enclava exactamente `426 = 2 | 8 | 32 | 128 | 256` sin enmascararse entre sí).
3. **Rollback Atómico Sin Ramas (`(0, 0, 0, 0, 0, 0)`) y Captura en 2 Pasadas de `PretrainCUDAGraphRunner`:**
   - Sea `bad_step = (fault_flag_i32 != 0)`. Antes de `optimizer.step()`, los gradientes y `group["lr"]` se anulan con `torch.where(bad_step, 0.0, ...)`, y tras el paso se restauran sin ramas los pesos, los buffers EMA `(hi, lo)`, los contadores `step` del optimizador y los tensores `lr` originales desde instantáneas previas. Si `bad_step` es verdadero, la mutación neta en `(params, buffers, ema_hi, ema_lo, opt_exp_avg, opt_step)` es literalmente **`(0, 0, 0, 0, 0, 0)`** sin romper el `CUDA Graph`.
   - En `PretrainCUDAGraphRunner.__init__`, una **instantánea en 2 pasadas** clona primero todos los `group["lr"]` (respetando tensores compartidos, vistas `.view(())` aliadas y mezcla `float` + `Tensor`) y envuelve el calentamiento y la captura en `try / except BaseException`, revirtiendo el `100 %` del estado bit a bit si ocurre cualquier excepción a mitad de captura. Además, los `6` tensores de `PretrainZeroSyncStepResult` salen siempre desconectados (`.detach()`, `requires_grad=False`, `grad_fn=None`) en todas las rutas de retorno.
   - **Aceleración medida en vivo sobre `NVIDIA GB10` (`F1`, 3 particiones `[17, 35, 52]`):**
     - `128 × 256`: Eager `142.146 ms` (`1,668` syncs) $\to$ Eager 0-sync `16.777 ms` (`8.47×`, `0` syncs) $\to$ **`CUDAGraph` `1.636 ms` (`86.87×`, `0` syncs)**.
     - `512 × 512`: Eager `365.456 ms` (`1,668` syncs) $\to$ Eager 0-sync `23.864 ms` (`15.31×`, `0` syncs) $\to$ **`CUDAGraph` `3.527 ms` (`103.63×`, `0` syncs)**.
     - `1024 × 1024`: Eager `791.089 ms` (`1,668` syncs) $\to$ Eager 0-sync `36.068 ms` (`21.93×`, `0` syncs) $\to$ **`CUDAGraph` `11.065 ms` (`71.50×`, `0` syncs)**.

### 5.3 (c) Diagrama de Estados del Pilar `W2-E`

```mermaid
stateDiagram-v2
    [*] --> PreflightHost
    state "1. Preflight Host (#1934 9-Knobs IEEE + Snapshot 2-Pasadas Multi-Group LR)" as PreflightHost
    state "2. Calentamiento y Captura en Stream Lateral (try/except BaseException)" as WarmupCapture
    state "3. Replay Estacionario CUDAGraph (0 Syncs CPU-GPU, 71.5x-103.6x GB10)" as GraphReplay
    state "4. Evaluacion Mascara 9-Bit en GPU (Bits 1..256: NaN, Seal, B1, Causality, FM-8 128, EraTag 256)" as DeviceMask
    state "5. Commit Valido (AdamW Capturable + Kahan TwoSum 2-Etapas 0.00 ULP + .detach 6 Salidas)" as ValidCommit
    state "6. Rollback Atomico Branchless en GPU (torch.where -> Mutacion (0,0,0,0,0,0), 0 Syncs)" as DeviceRollback
    state "7. Rollback Excepcion de Captura (Restaura Params, Buffers, Opt State y Tipos Float LR)" as CaptureRollback

    PreflightHost --> WarmupCapture : "Entradas estaticas y clamp EraTag [-2, +2]"
    WarmupCapture --> CaptureRollback : "Excepcion en warmup o captura"
    CaptureRollback --> [*]
    WarmupCapture --> GraphReplay : "Grafo capturado y restore_initial_state=True"
    GraphReplay --> DeviceMask : "Ejecucion de kernels fusionados F1..F5"
    DeviceMask --> ValidCommit : "fault_flag_i32 == 0"
    DeviceMask --> DeviceRollback : "fault_flag_i32 != 0 (ej. mascara 426)"
    ValidCommit --> GraphReplay : "Siguiente lote (lectura asincrona cada K pasos)"
    DeviceRollback --> GraphReplay : "Pesos intactos, alerta diferida en stream de telemetria"
```

### 5.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** Las arquitecturas predictivas de espacio latente `I-JEPA` (Assran et al., CVPR 2023), la regularización isotrópica característica `SIGReg` / Epps–Pulley (Balestriero & LeCun, 2025), el ponderador homocedástico de tareas de Kendall, Gal & Cipolla (CVPR 2018, acotado en $s_i \in [-4, 4]$), los `CUDA Graphs` y el algoritmo `TwoSum` de Knuth son técnicas establecidas de literatura científica y computación GPU.
- **`[Síntesis]`:** Unificar en un único grafo estático de GPU de **cero sincronizaciones** los objetivos específicos de las `5` familias (`F2` geodésica $SO(2)$, `F3` centroides *Leave-One-Out* multi-fecha `MC-JEPA`, `F4` entropía de *router* con iteración de potencias de 4 pasos libre de `cuSOLVER`, `F5` destilación madurada `B1` + `K3-CRPS`), gobernado por un cortafuegos temporal/particional de `9` bits con reversión atómica sin ramas en dispositivo y actualización EMA `TwoSum` de dos etapas escalada a `0.25` inmune a `±FLT_MAX`.

### 5.5 (e) Recibos Verificados Exactos

- **Certificación Adversarial Dual Pass-7 (`10.0/10 · 0 P0 / 0 P1 / 0 P2 · GO`):** firmada de forma independiente sobre hardware exclusivo `cuda:0 NVIDIA GB10` tanto por `Gemini 4 Carbon High` (`#2815`) como por `Gemini 4 Neon XHigh` (`#2821`), liberando la GPU en reposo (`P8`, `5.64–6.83 W`, `0` procesos de usuario).
- **Artefactos y SHA-256 Verificados:**
  - [pretrain_world_model_curriculum.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py) (`SHA-256: 91f4acaa08afedf631845145463db0532d62d7bec17e9549bf1e2d157345ce0c`).
  - [test_w2_gpu_ssl_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_gpu_ssl_properties.py) (`SHA-256: e77c4a53376d07943523a09562195681ad478d09245358a40e71bceb612b7ea6`) y [test_v15_pretrain_world_model_curriculum.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_pretrain_world_model_curriculum.py).
  - Concurrencia asíncrona y certificados racionales de memoria hasta `D=4096`/`8192`: [blackwell_async_concurrency.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/ops/blackwell_async_concurrency.py) (`95.49 %` cobertura de ramas).
- **Baterías de Pruebas Reales Ejecutadas en `NVIDIA GB10`:** **`170 passed in 83.03s–85.08s`** bajo `pytest -p no:cacheprovider -W error` (`0` fallos, `0` omitidos, `0` avisos; `10/10` `@given` deterministas; `60/60` `pytest.raises` con `match=` literal; `12/12` bucles `param_groups` auditados línea por línea).
- **Literatura Primaria:** Assran et al. (CVPR 2023, *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, `arXiv:2301.08243`); Balestriero & LeCun (2025, `arXiv:2511.08544`); Kendall, Gal & Cipolla (CVPR 2018, `arXiv:1705.07115`); Higham (2002, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM).

---

## 6. Pilar 6 (`W2-F`): Pipeline de Denoising Causal v2 (6 Etapas) y Calibración Conformal Selectiva E2E

### 6.1 (a) Qué problema real resolvemos (en lenguaje llano + contraejemplos numéricos medidos)

Las series financieras crudas están dominadas por ruido microestructural (rebote entre precio de compra y venta o *bid-ask bounce*), valores atípicos de colas pesadas (*fat-tail glitches* con exceso de curtosis de **`286.86`** en tasas de *funding* cripto de 8h o **`193.44`** en primeras publicaciones macroeconómicas `UNRATE`), matrices de correlación muestrales contaminadas en un `~30 %–60 %` por autovalores aleatorios de Marchenko–Pastur y sensores multimodales que a veces discrepan salvajemente o faltan en ciertas décadas.

Al diseñar un sistema de limpieza de ruido (*denoising*) y cuantificación de incertidumbre para finanzas, existen **cuatro trampas mortales** que la literatura ingenua comete constantemente y que aquí resolvemos con contraejemplos medidos:

1. **La ilusión de suavizar el futuro (confundir error *reducible* con el Suelo Irreducible de Bayes):**
   - Muchos artículos aplican filtros wavelet o de Kalman a toda la serie (usando datos de mañana para suavizar hoy) o, peor aún, **suavizan la variable objetivo $Y_{t+1}$**, proclamando falsas caídas de error de `100×` en predicción de retornos.
   - **Demostración empírica medida en `Mode A` (`2010–2023`, $T_{\text{eff}} = 3,510$ sesiones reales de EE. UU.):** el factor de mercado contemporáneo `mkt_rf` explica el $85.9 \%$ ($r = 0.9267$) del retorno del mismo día, pero **desfasado estrictamente un día ($t \to t+1$)** la correlación lineal máxima cae a **`|r| = 0.0463` ($R^2 = 0.214 %$)**. Es decir, **el `~99.79 %` de la varianza lineal diaria es innovación aleatoria nueva ($\varepsilon_{t+1}$, noticias no ocurridas aún en $t$)**. Ningún filtro causal legítimo puede adivinar $\varepsilon_{t+1}$; el *denoising* causal se aplica **exclusivamente a las variables de entrada $X_{\le t}$, a las covarianzas transversales, a las prioris maduradas y a los pesos de precisión de la función de pérdida $w_{i,t}$ — JAMÁS a los objetivos de evaluación $Y_{t+1}$**.
2. **Secuestro del consenso multimodal por desviación media (`MeanAD`) o flujos empatados (`[Pass-1 P1-1]`):**
   - Si tenemos $M=5$ fuentes midiendo una misma señal económica y `2` de ellas sufren un fallo simultáneo o `1` mete un pico de `+18σ`, un estimador de escala basado en la desviación absoluta media (`MeanAD`) se infla linealmente con el pico, ensanchando la ventana de aceptación y permitiendo que el fallo contamine el consenso; y si dos flujos limpios tienen varianza cero momentánea (`ss == 0`), filtrarlos fuera rompía el punto de ruptura del 50 %.
3. **Colapso por colinealidad de ETFs apalancados (`QQQ` + `TQQQ`) y divisiones subnormales en pesos KKT (`[W2F-F4-P2-01]`):**
   - En datos reales de `panels/US`, las `16` cotizadas con mayor volumen en dólares incluyen simultáneamente `QQQ` y `TQQQ` (ETF apalancado `3×` sobre el mismo Nasdaq-100). Su casi colinealidad hunde el menor autovalor a $\lambda_{16} = 0.0004$, engañando al pelado iterativo por traza si no se separan antes los ETFs (`FM-8 = 22`) de las acciones individuales (`FM-8 = 17`). Además, en el ponderador inverso al ruido (`causal_inverse_noise_weights_fp64`), si una partición mezclaba `3` activos en movimiento con `1` activo suspendido de varianza exactamente `0.0` bajo un suelo subnormal `rel_var_floor = 5e-324`, el denominador desbordaba `binary64` bajo `-W error` o colapsaba a pesos uniformes en lugar de asignar el tope exacto KKT `[0.3333, 0.3333, 0.3333, 3.0]`.
4. **Alucinación de confianza ante choques fuera de distribución (OOD):**
   - Una red neuronal puntual sigue emitiendo predicciones con apariencia segura cuando sus sensores de entrada reciben un choque corrupto de `14σ`. Necesitamos que el sistema **ensanche automáticamente sus intervalos cuantílicos y se abstenga de operar con garantía estadística en muestra finita** cuando el régimen o la calidad sensorial se degradan.

### 6.2 (b) Cómo funciona por dentro y su formulación matemática exacta (ecuaciones y cotas)

El módulo [causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py) (`5,045` líneas, `0` tipos `complex*`, `140/140` divisiones auditadas en AST contra subnormales `1e-310` y extremos `±1.5e308` mediante escalado diádico causal por ventana `frexp`/`_safe_ldexp`) encadena **6 etapas en línea estrictamente causales** dentro de `V15CausalDenoisingPipeline` (más una **7.ª herramienta offline de selección purgada en `Mode A`**):

#### Descomposición Exacta del Riesgo Fuera de Muestra (Suelo de Bayes)
Para $Y_{t+1} = f^*(X_{\le t}) + \varepsilon_{t+1}$ con $\mathbb{E}[\varepsilon_{t+1} \mid \mathcal{F}_t] = 0$:
$$\mathbb{E}\!\left[(Y_{t+1} - \hat{f}(X_{\le t}))^2\right] = \underbrace{\mathbb{E}[\varepsilon_{t+1}^2]}_{\text{Suelo Irreducible de Bayes}} + \underbrace{\mathbb{E}\!\left[(f^*(X_{\le t}) - \hat{f}(X_{\le t}))^2\right]}_{\text{Riesgo Reducible (Ruido de Entrada + Varianza de Estimacion)}}.$$
Las 6 etapas minimizan exclusivamente el segundo sumando con deriva de prefijo temporal **`0.000e+00`** y fuga `FM-8` **`0.000e+00`**:

1. **Etapa 1 — Consenso Multimodal con Punto de Ruptura del 50 % y Puerta Bipeso de Tukey (`causal_cross_modal_consensus_denoise_fp64`):**
   - Dados $M$ canales $\{x_{t,i,m}\}_{m=1}^M$ con etiquetas `EraTag` ($-1$ enmascarado a peso $0$, $0$ activo con decaimiento $\exp(-\text{age}/\tau)$, $+1$ peso $1$), se ancla la localización en la **mediana no ponderada** $\tilde{\mu}_{t,i} = \operatorname{median}_{m \in \mathcal{A}} (x_{t,i,m})$ y la escala $s_c = \max(\operatorname{median}_{m \in \mathcal{A}}(\hat{\sigma}_m),\, 1.4826 \cdot \operatorname{MAD}(x_{t,i,\mathcal{A}}))$ (incluyendo canales limpios de varianza cero, sin contaminar con pares externos). Cada canal recibe una puerta de coherencia redescendente $C^1$ tipo **Tukey Biweight** con núcleo plano para $|z_m| \le k$ ($k \ge 0.25$) que se anula **exactamente a `0.0` para $|z_m| \ge 3k$**:
     $$g(z_m) = \begin{cases} 1 & |z_m| \le k, \\ \left(1 - \left(\frac{|z_m| - k}{2k}\right)^2\right)^2 & k < |z_m| < 3k, \\ 0 & |z_m| \ge 3k, \end{cases} \qquad w_m \propto \frac{f_m \, g(z_m)}{\hat{\sigma}_m^2 + \varepsilon_v}, \qquad M_{\text{eff}} = \min\!\left(k_{\text{act}},\, \frac{(\sum_m w_m)^2}{\sum_m w_m^2}\right).$$
   - En el oráculo multimodal con picos `+18σ`, reduce el error en los picos **`224.1×`** y el MSE frente al canal corrupto en **`1,379.2×`** (`59.51×` frente a la media simple); en `1,931` sesiones reales de EE. UU. con `5` flujos reduce la varianza **`2.53×`** gestionando dinámicamente la entrada en vigor de FINRA en `2018` ($M_{\text{eff}}: 2.88 \to 3.12$).
2. **Etapa 2 — Banco Wavelet Causal MODWT *à-trous* con Canal de Saltos de Cola (`causal_modwt_bayes_shrink_fp64`):**
   - Convolución diádica **estrictamente lateral izquierda** (cero muestras futuras) con familias `haar`, `d4`, `db4` y `sym4`/`LA(8)` verificadas a precisión **`<= 1e-14`** en reconstrucción perfecta $c_{J,t} + \sum_{j=1}^J w_{j,t} = x_t$. Aplica umbralización adaptativa **BayesShrink / HybridSURE** (con la división exacta por $N$ de la Ec. 21 de Donoho–Johnstone y división enmascarada pre-acotada inmune a $\sigma_n \sim 10^{-309}$) y extrae por separado un canal `jump_shock_zscore` centrado en la mediana histórica `median(seg_j[:-1])` para preservar al `100 %` los saltos genuinos de crisis (`1929`, `2020`) sin falsas alarmas en rampas lineales.
3. **Etapa 3 — Filtro de Kalman Robusto Student-t / Huber en Forma Simétrica de Joseph (`causal_huber_kalman_state_space_fp64`):**
   - Modelo de espacio de estados de 2 dimensiones $\xi_t = [\text{nivel}_t,\, \text{deriva}_t]^\top$ con deriva amortiguada $\phi \in (0,1)$. Ante una innovación $e_t = y_t - H \hat{\xi}_{t|t-1}$ con varianza predictiva $S_t = H P_{t|t-1} H^\top + R_t$, infla la varianza de observación $R_t^* = R_t / \omega(z_t)$ (donde $\omega(z) = \frac{\nu}{\nu + \max(0, |z|-\delta)^2}$ en modo híbrido continuo $C^0$ Student-t/Yaad, e infla adicionalmente $R_t$ por $\exp(+\text{age}/\tau)$ en `STALE_PIT = 0`, pasando a modo *solo-predicción* en `ERA_ABSENT = -1`).
   - La matriz de covarianza se actualiza mediante la **forma estabilizada de Joseph** (Bierman, 1977):
     $$P_{t|t} = (I - K_t H)\, P_{t|t-1}\, (I - K_t H)^\top + K_t R_t^* K_t^\top,$$
     que es suma de dos matrices semidefinidas positivas y por tanto **nunca pierde simetría ni positividad por cancelación numérica** (a diferencia de $(I - K_t H)P_{t|t-1}$). En el oráculo con ruido Student-t ($\nu=3$) y saltos `±9`, reduce el MSE **`17.49×` (`+12.43 dB` SNR)** en `9.41 ms`; en las `35` series reales `Mode A`, aplasta la curtosis extrema (`286.86 → 3.58` en *funding* cripto, `193.44 → 9.03` en `UNRATE`, `50.86 → 2.68` en dividendos chinos) reduciendo la rotación `2.60×–5.69×`.
4. **Etapa 4 — Limpieza Transversal Espectral RMT–BBP–RIE en Aritmética 100 % Real (`causal_rmt_rie_cross_sectional_denoise_fp64`):**
   - Dentro de cada partición `FM-8`, limpia los autovalores muestrales $\{\lambda_k\}$ de la matriz de correlación rodante usando el **estimador invariante a rotación (RIE) de Bun–Bouchaud–Potters (2017)** evaluando la transformada de Stieltjes *leave-one-out* sin usar ni un solo número complejo (`0` `complex*`):
     $$\operatorname{Re}\!\left(\frac{1}{z_k - \lambda_j}\right) = \frac{\lambda_k - \lambda_j}{(\lambda_k - \lambda_j)^2 + \eta^2}, \qquad \operatorname{Im}\!\left(\frac{1}{z_k - \lambda_j}\right) = \frac{-\eta}{(\lambda_k - \lambda_j)^2 + \eta^2}, \quad z_k = \lambda_k - i\eta,$$
     con paridad **`< 1e-13`** frente a una referencia compleja independiente, combinada con contracción analítica de Ledoit–Wolf y proyección de factores de Wiener (`6.11×` menos MSE de factores en oráculo; en `Diverse-16` y `Diverse-32` US reales separa limpiamente `4–7` factores sistémicos de un `~30 %` de ruido de Marchenko–Pastur).
5. **Etapa 5 — Contracción Empírica de Bayes James–Stein / SURE Gobernada por Madurez (`causal_james_stein_shrinkage_fp64`):**
   - Contrae estimaciones transversales heterocedásticas hacia la media ponderada por precisión de su partición `FM-8`, exigiendo estrictamente `matured_at_ts_ns <= decision_cutoff_ts_ns` (`PITMaturityViolationError` si se intenta usar una estadística no madurada) e incluyendo el término exacto de divergencia de Stein $2(m-3)(y_i - \hat{\mu})^2 / (\chi^2)^2$ en el riesgo insesgado SURE (`16.41×–16.44×` menor riesgo cuadrático en oráculo; ratio SURE **`0.1865`** en US y **`0.2000`** en CN reales).
6. **Etapa 6 — Pesos de Precisión Inversos al Ruido Microestructural con Proyección KKT Exacta (`causal_inverse_noise_weights_fp64`):**
   - Estima la varianza de ruido microestructural combinando en espacio logarítmico seguro (`_safe_log_ratio_arr_fp64`) los estimadores de rango de **Garman–Klass (1980)**, **Parkinson (1980)**, el rebote autocovariante de **Roll (1984)** y la horquilla de 2 días ajustada por saltos nocturnos de **Corwin–Schultz (2012)** $(t-1, t)$, penalizados por iliquidez ADV y antigüedad `EraTag`, y proyecta los pesos inversos sobre la caja con suma conservada:
     $$\min_{w \in \mathbb{R}^m} \frac{1}{2} \|w - w_{\text{raw}}\|_2^2 \quad \text{s.a.} \quad \frac{1}{m}\sum_{i=1}^m w_i = 1, \quad w_{\min} \le w_i \le w_{\max}$$
     mediante búsqueda exacta de puntos de ruptura KKT en $O(m \log m)$ con denominador blindado `max(..., 1e-300)` (reduciendo la varianza del gradiente estocástico **`36.15×`**, en línea con *RHO-Loss* de Mindermann et al., ICML 2022).
   - **Recibo del Pipeline Unificado (`V15CausalDenoisingPipeline`, `400 × 16` acciones top-ADV US reales en `DS2`, post-calentamiento `[60:]`):** reduce la varianza de **`5.8277e-4 → 7.4638e-6` (`78.08×`)** y el exceso de curtosis de **`6.69 → 1.14`** (`SHA-256` de auditoría `db4c442cf37f2074fc875eb3f48dcdb0c7814686d1add7f0690c370730292f41`), soportando modo `purify` y puente `single_zero_residual` (`residual_gate = 0.0 => 0.000e+00`) conectado al entrenador mediante `--v15-denoise-v2`.
   - *(Adicionalmente, `purged_fdr_signal_gate_fp64` criba variables exclusivamente en `Mode A` combinando bootstrap estacionario de Politis–Romano, contraste tipo knockoff y control FDR de Benjamini–Yekutieli bajo dependencia arbitraria: **`0 / 20` falsos positivos sintéticos y `0 / 10` falsos positivos en placebos reales**).*

#### Validación E2E Cero-Alucinaciones sobre `1,000` Sesiones Reales de `DS2` (`2020–2023`, `Mode A`)

En [test_w2_e2e_denoise_5families_2datasets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_e2e_denoise_5families_2datasets.py#L706-L935), encadenamos el pipeline completo sobre **`1,000` sesiones multimercado reales de `DS2`** (`999` pares causales $t \to t+1$ prediciendo la dispersión transversal real del día siguiente en EE. UU., sin multiplicadores manuales ni monedas sintéticas):
- División cronológica estricta: **Entrenamiento `[0:300]`** $\to$ **Calibración retenida `[300:750]` (`450` sesiones)** $\to$ **Test retenido `[750:999]` (`249` sesiones)**.
- Ante choques corruptos de `14σ` inyectados únicamente en los sensores de entrada $X_t$ (manteniendo el objetivo futuro real $Y_{t+1}$ intacto):
  1. El rango intercuantílico aprendido por `UnifiedHorizonHead` se expande genuinamente **`1.37×`** y su probabilidad de abstención salta de **`0.543 → 0.939`**.
  2. La predicción **Split-Conformal** normalizada alcanza una cobertura empírica real en test del **`86.7 %`** ($\ge 85.0 \%$ objetivo para $\alpha = 0.15$).
  3. El calibrador isotónico multiprobabilístico **Venn–Abers** alimenta al certificador de riesgo por bloques embargados **RCPS** (*Risk-Controlling Prediction Sets*, tamaño de bloque `5`, embargo `1`, $\alpha = 0.25, \delta = 0.10$), logrando **`100 %` de abstención en barras con choque sensorial**, reduciendo la tasa de error selectivo a **`0.119 < 0.201`** y bajando el MAE en las predicciones aceptadas a **`0.150 < 0.197`**.

### 6.3 (c) Diagramas de Arquitectura del Pilar `W2-F` (2 Diagramas: Denoising 6-Etapas y Calibración Conformal Selectiva E2E)

```mermaid
flowchart LR
    RAW["Entradas Causales X_{<=t} + OHLCV/ADV + EraTag (-1, 0, +1) + FM-8"]

    subgraph PIPE["V15CausalDenoisingPipeline (6 Etapas Estrictamente Causales en FP64 -> FP32)"]
        S1["Etapa 1: Consenso Multimodal (Mediana 50% Breakdown + MAD Puro + Puerta C1 Tukey Biweight)"]
        S2["Etapa 2: MODWT Causal a-trous (sym4/db4/d4/haar + BayesShrink + Canal Jump-Shock)"]
        S3["Etapa 3: Kalman Robusto Student-t/Huber (Nivel+Deriva + Covarianza SPD en Forma de Joseph)"]
        S4["Etapa 4: RMT-BBP-RIE por FM-8 (Stieltjes Leave-One-Out 100% Real, 0 complex*)"]
        S5["Etapa 5: James-Stein / SURE Empirico de Bayes (Gobernado por Reloj de Madurez PIT)"]
        S6["Etapa 6: Pesos de Precision Inversos al Ruido (GK+Parkinson+Roll+Corwin-Schultz + KKT O(m log m))"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end

    BRG["Puente Neural FP32 (#1934): Modo purify o Single-Zero (residual_gate = 0.0 => 0.000e+00)"]
    BY["Puerta Offline Mode A: Purged Bootstrap + Benjamini-Yekutieli FDR (0/10 Falsos Positivos)"]

    RAW --> S1
    RAW -.->|"Solo seleccion en Train Mode A (< 2024)"| BY
    S6 --> BRG
```

```mermaid
flowchart TD
    DS2["1,000 Sesiones Reales DS2 Mode A (2020-2023, 999 Pares t -> t+1)"]
    SPL["Particion Cronologica Estricta: Train [0:300] | Calibracion [300:750] | Test OOS [750:999]"]
    DEN["Denoising Causal v2 + Telemetria jump_shock_zscore (Sin Tocar Jamas Target Real Y_{t+1})"]
    UHH2["UnifiedHorizonHead (19 Cuantiles Monotonos + Confidence + p_abstain: IQR x1.37 y p_abstain 0.543->0.939 en Choque)"]

    subgraph CERT["Certificacion Cero-Alucinaciones en Muestra Finita (Calibracion -> Test)"]
        CONF["Split-Conformal Normalizado por IQR (Cobertura OOS Real = 86.7% >= 85% Nominal)"]
        VA["Calibrador Isotonico Inductivo Venn-Abers (Cotas p0 <= p_minimax <= p1 Monotonas)"]
        RCPS["Control de Riesgo Selectivo RCPS por Bloques Embargados (Bloque=5, Embargo=1, UCB <= alpha)"]
        VA --> RCPS
    end

    DEC["Decision Selectiva OOS: 100% Abstencion en Choques Sensoriales | Riesgo 0.119 < 0.201 | MAE 0.150 < 0.197"]

    DS2 --> SPL --> DEN --> UHH2
    UHH2 --> CONF
    UHH2 --> VA
    CONF & RCPS --> DEC
```

### 6.4 (d) Clasificación Honesta de Novedad

- **`[Re-ingeniería]`:** Los estimadores individuales —Marchenko–Pastur (1967), RIE de Bun–Bouchaud–Potters (2017), MODWT causal (Renaud, Starck & Murtagh, 2003; Percival & Walden, 2000), BayesShrink/SureShrink (Chang, Yu & Vetterli, 2000; Donoho & Johnstone, 1995), filtro de Kalman Student-t en forma de Joseph (Bierman, 1977; Roth, Özkan & Gustafsson, 2013), contracción SURE heterocedástica (Xie, Kou & Brown, 2012), estimadores de horquilla/rango (Garman–Klass, Parkinson, Roll, Corwin–Schultz), FDR de Benjamini–Yekutieli (2001), calibración Venn–Abers (Vovk & Petej, 2014) y RCPS (Bates et al., *JACM* 2021)— pertenecen a sus autores originales, todos citados explícitamente.
- **`[Síntesis]`:** Encadenar las `6` etapas bajo un marco diádico causal común (`frexp`/`_safe_ldexp` invariante en `[1e-12, 1e150]` e inmune a saltos de `400` órdenes de magnitud `1e-200 → 1e150`), implementando la transformada de Stieltjes BBP 100 % en números reales (`0` `complex*`), sincronizando la propagación tri-estado `EraTag` desde el consenso con punto de ruptura del 50 % hasta el filtro de Kalman y los pesos KKT, e integrándolo con abstención selectiva certificada Venn–Abers + RCPS por bloques embargados.

### 6.5 (e) Recibos Verificados Exactos

- **Código, Pruebas y Reporte Primario (`Pass-5`, `#2822` + `#2832`):**
  - [causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py) (`5,045` líneas, `210,817 B`, SHA-256 `17b1ff66def4d156d6f4e07e707b2af5e1485fb2e6d9b2ad5e1119efa3229e9f`).
  - [test_w2_causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_causal_denoising_innovations_v2.py) (`2,834` líneas, SHA-256 `4dc4884246a33a3d3e1643c8901931b188ca94ba1e99f2f7d7e167bb4c025426`).
  - [test_w2_e2e_denoise_5families_2datasets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_e2e_denoise_5families_2datasets.py) (`1,158` líneas, SHA-256 `1944506d093bf4d51ca5c20b72c53e8ae491de47a488c61768b2863dc69c6459`).
  - [v15_wave2_causal_denoising_innovations_v2.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_wave2_causal_denoising_innovations_v2.md) (`SHA-256: d21aab876f6437bdef91fb45cf9c870c0be65c8e3b688d8f4176f1afb4ec62c3`).
- **Cobertura y Ejecución Verificadas (`CPU-ONLY`, `-W error`):** **`85 passed in 49.48s`** (`78` tests unitarios/Hypothesis + `7` tests E2E sobre datos reales `DS1`/`DS2` × `F1..F5`; `0` avisos, `0` *mocks*); **cobertura combinada `95.42 %`** (**`97.10 %` líneas** `2,611 / 2,689` · **`90.71 %` ramas** `869 / 958`); `35/35` series reales `Mode A` con `causality_drift = 0.000e+00` y `fm8_bleed = 0.000e+00`.
- **Literatura Primaria:** Bun, Bouchaud & Potters (2017, *Physics Reports*, `arXiv:1610.08104`); Ledoit & Wolf (2004, 2020); Percival & Walden (2000); Donoho & Johnstone (1995); Bierman (1977); Roth, Özkan & Gustafsson (2013); Corwin & Schultz (2012, *Journal of Finance*); Xie, Kou & Brown (2012, *JASA*); Beaton & Tukey (1974); Mindermann et al. (ICML 2022, `arXiv:2206.07137`); Benjamini & Yekutieli (2001); Vovk & Petej (2014, *Venn-Abers Predictors*); Bates, Angelopoulos, Lei, Malik & Jordan (2021, *Distribution-Free, Risk-Controlling Prediction Sets*, *JACM*).

---

## 7. Matriz Consolidada de Recibos Wave-2 y Sección de Incertidumbre / Límites No Resueltos

### 7.1 Tabla Maestra de Artefactos, Verificaciones y Clasificación Epistemológica

| Pilar Wave-2 | Artefactos Principales Verificados | Clasificación de Novedad | Métrica / Cota Medida en Vivo | Batería de Tests y Estado |
| :--- | :--- | :--- | :--- | :--- |
| **`W2-A` Enciclopedia Bitemporal `DS1` + `DS2`** | [v15_wave2_encyclopedia_builder.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/v15_wave2_encyclopedia_builder.py), [v15_wave2_encyclopedic_data_audit_and_enrichment.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md) | `[Re-ingeniería]` + `[Síntesis]` | `43,892` reparaciones `binary64` (`0` bit diffs), `927` nuevas features (`1,257` totales), `29` Parquets ZSTD (`231.525 MiB`), `0 %` caída fin de semana | `45/45` `pytest -W error` · Dual `10.0/10 · GO` |
| **`W2-B1 / W2-B2` `5` Familias + Entrenador `FP32`** | [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py), [train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py) | `[Re-ingeniería]` + `[Síntesis]` + `[Novedad propia]` *(caja PT1 / GRPO-LOTO)* | `Single-Zero W_out=0` (`0.000e+00`), `FM-8` `128` cubetas (`0.000e+00` bleed, `0` syncs), `9` knobs PyTorch `2.14` `'ieee'`, `deepcopy` post-`train()` limpio | `116` Pass-7 + `158` V15 + `86` core + `45` attach `PASS` (`W2-B1` Dual `10.0/10 · GO`; `W2-B2` Pass-7 Dual `9.9–10.0/10 · GO` `#2856/#2857`) |
| **`W2-C1 / W2-C2` Núcleo C++20/17, SSRF y RL** | [v15_rollout_soa.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/native/src/v15_rollout_soa.cpp), [pareto_aligner_omp.cpp](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/calibration/native/pareto_aligner_omp.cpp), [public_harvesters.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/public_harvesters.py), [multiagent_selfplay_env.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/multiagent_selfplay_env.py) | `[Re-ingeniería]` + `[Síntesis]` | `384.2×–440.9×` (`MultiAgent` SoA) / `421×–544.6×` / hasta `2,551×` (`WorldStepper` SoA) con `0`-bit SHA-256; `71/71` SSRF RFC 3490 + `libidn2`; `6/6` escritores atómicos | `3/3` CTest Rel+ASan/UBSan + `211` + `34` `pytest -W error` · Dual `10.0/10 · GO` |
| **`W2-D` `4` Módulos Triton Blackwell `FP32`** | [triton_v15_fe_and_targets.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_fe_and_targets.py), [triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py), [triton_v15_geometry_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_geometry_kernels.py), [triton_v15_decision_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_decision_kernels.py) | `[Re-ingeniería]` + `[Síntesis]` | `212` `cubins` (`sm_120`+`sm_121`) con `0` TF32/BF16, `44/44` `tl.dot` IEEE, `FE-2` `62.9×–66.4×` (`9.96×` menos VRAM), `K3-FZ0` `11.0×–22.5×`, `K6` `84.6 %` BW | `312/312` `pytest -W error` en `GB10` + `memcheck` `0` fallos · Dual `10.0/10 · GO` |
| **`W2-E` Preentrenamiento SSL CUDA Graphs** | [pretrain_world_model_curriculum.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py), [test_w2_gpu_ssl_properties.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_w2_gpu_ssl_properties.py) | `[Re-ingeniería]` + `[Síntesis]` | `71.50×–103.63×` en `GB10` (`0` syncs), Kahan `TwoSum` `0.00 ULP`, máscara 9-bit (`FM-8` `128`, `EraTag` `256`) y rollback `(0,0,0,0,0,0)` | `170/170` `pytest -W error` en `GB10` · Dual `10.0/10 · GO` |
| **`W2-F` Denoising Causal v2 + Conformal E2E** | [causal_denoising_innovations_v2.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py), [v15_wave2_causal_denoising_innovations_v2.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_wave2_causal_denoising_innovations_v2.md) | `[Re-ingeniería]` + `[Síntesis]` | `78.08×` reducción varianza `DS2` US (`400×16`), `5.74×–1,379.2×` MSE reducible sintético, `86.7 %` cobertura conformal y riesgo RCPS `0.119 < 0.201` (`1,000` ses. `DS2`) | `85/85` `pytest -W error` (`95.42 %` cov. combinada: `97.10 %` L / `90.71 %` B) · Dual `9.9–10.0/10 · GO` |

### 7.2 No Resuelto, Límites Físicos e Incertidumbre Abierta (Transparencia ante el Tribunal)

1. **Validación Predictiva Fuera de Muestra Pendiente (`0` Entrenamientos V15 Ejecutados):**
   - Ninguna mejora de velocidad (`103.6×` CUDA Graph, `544.6×` C++20 SoA) ni de limpieza de ruido en entradas (`78.08×`) constituye por sí misma prueba de rentabilidad bursátil (*alpha*). Queda pendiente ejecutar la campaña experimental pre-registrada de `4` brazos en `Mode A` (`ARM_0` GBDT Purgado vs `ARM_1` Etapa 1+2 vs `ARM_2` Etapa 1+2+3 DFL vs `ARM_3` Etapa 1+2+3+4 `F5` RL) con 3 semillas (`42, 43, 44`) y costes fechados (`1×, 2×, 3×`) antes de congelar pesos y abrir una sola vez `Mode B` (`2024 → HOY`).
2. **Tiempos en `RTX PRO 6000 Blackwell (sm_120)` Proyectados por *Roofline*:**
   - Los `cubins` de `sm_120` han sido compilados offline y auditados instrucción a instrucción con `cuobjdump`, pero las latencias en milisegundos medidas en vivo corresponden al host local **`NVIDIA GB10 (sm_121)`**; los tiempos reales de pared en `sm_120` se medirán al ejecutar el Escalón 3 en Google Colab G4.
3. **Retardo de Fase Causal en Wavelets `sym4` de Nivel Alto (`J=4`) y Pelado MP con ETFs Apalancados:**
   - Un filtro causal lateral izquierdo `sym4` de 4 niveles abarca `56` barras pasadas e introduce retardo de grupo en oscilaciones muy rápidas (por lo que se combina siempre con el filtro de Kalman Student-t de deriva amortiguada, cuyo retardo lineal es casi nulo). En `RMT`, mezclar activos subyacentes y ETFs apalancados (`QQQ` + `TQQQ`) en cestas pequeñas requiere respetar estrictamente la separación de particiones `FM-8` (`17` acciones vs `22` índices/ETFs).
4. **Imposibilidad Matemática de Certificar Riesgo Selectivo en Horizonte Anual `H_1Y` y Límites de Fuentes Gratuitas:**
   - Certificar `174` bloques anuales independientes con embargo exigiría `44,635` sesiones bursátiles (más que las `25,648` sesiones de todo un siglo en EE. UU.), por lo que `H_1Y` emite obligatoriamente la etiqueta honesta `UNCERTIFIED_ABSTAIN`. Asimismo, ante la ausencia de pagos exactos de exclusión CRSP Tier-1 en fuentes gratuitas, los `9,829` episodios de *delisting* emplean prioris etiquetadas `dlret_is_imputed=True` auditadas bajo análisis de sensibilidad de 4 brazos (`-30 %`, `-55 %`, `-100 %`).

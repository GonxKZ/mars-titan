# Fase Inicial de Investigación: De la Entrega 1 a la Entrega 2 y la Edición `v3.1` (*Point-in-Time*)

> **Resumen ejecutivo:** La fase inicial de MARS-TITAN (mayo–noviembre de 2026) transformó una propuesta conceptual ambiciosa en una base experimental *point-in-time* rigurosa (`v3.1`, `18.698.976` muestras de `5.023` activos en EE. UU. y China, sellada `< 2024-01-01`), demostrando empíricamente que ningún modelo clásico ni variante exploratoria inicial superaba con señal propia a la predicción constante cero debido a un error de amplitud de `65×–165×` (`diagnose_prediction_scale.py`). Separar el orden transversal (`IC`) de la escala (`λ`), introducir rangos gaussianos por sesión (`xrank`), ampliar el banco episódico de `1.024` sorpresas a `63` sesiones completas (`~250.000` filas) y desacoplar nivel/incertidumbre (`F7-b`) desbloqueó el salto de `0,0776` a `0,1193` de `IC` en `US 2013` y fijó las invariantes científicas de todo el proyecto posterior.

---

## 1. Línea temporal de la Fase Inicial (`mayo → 22 noviembre 2026`)

```mermaid
flowchart TD
    E1["8 may 2026: Propuesta original (45 pp PDF, O1-O6, sin resultados empiricos)"]
    REV["18 sep 2026: Revision critica (8 correcciones) y adversarial (12 objeciones R01-R12)"]
    P1["26 sep 2026: Fase 1 Edicion estricta (1.587 corridas, Zero MAE 0,01471181 sin batir)"]
    V31["Oct 2026: Edicion v3.1 Point-in-Time (2000-2023, 18,70M filas, 5.023 activos, 0 filas 2024)"]
    TIT["8-18 oct 2026: Titans-MAC + MARS-TITAN (M0..M3), gate_bias, fastpath=False, microensayo 28 trabajos"]
    OCT["18-20 oct 2026: 6 rondas exploratorias (64 activos US, -11%..-21% vs base pero peor que Zero)"]
    DIAG["23 oct 2026: Diagnostico de escala (281 predictores, amplitud 65x-165x, lambda=0 en 43%-61%)"]
    E2["9 nov 2026: Entrega 2 UNIR (criba 22 variantes / 2.048 trabajos, red de areas y grupos implementados)"]
    INF["22 nov 2026: Punto de inflexion (xrank IC 0,1163 > LightGBM 0,1122; 3-seed 0,1193; H1-H5; FM-7 y FM-8)"]

    E1 --> REV
    REV --> P1
    P1 --> V31
    V31 --> TIT
    TIT --> OCT
    OCT --> DIAG
    DIAG --> E2
    E2 --> INF
```

---

## 2. Orígenes: de la Entrega 1 a las revisiones crítica y adversarial (`mayo–septiembre 2026`)

El punto de partida del TFM fue la propuesta técnica inicial de Gonzalo García Lama fechada el **8 de mayo de 2026** (`45` páginas PDF: `8` preliminares y `37` de cuerpo, anexos y bibliografía), revisada íntegramente el **18 de septiembre de 2026** en [original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L1-L121) y sometida a falsación documental en [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L1-L188) (commit fundacional `d126b511`, `2026-09-18`).

### Qué se planteó primero y qué problemas metodológicos se detectaron antes de entrenar

La propuesta original ya acertaba en priorizar la disponibilidad temporal de los datos y los retornos residuales, pero contenía **ocho riesgos metodológicos prioritarios** ([original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L37-L102)) y **doce objeciones adversariales (`R01–R12`)** ([adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L17-L168)) que habrían invalidado el estudio si se hubieran implementado sin depurar:

| Objeción / Revisión | Qué podía fallar si no se corregía | Ajuste arquitectónico y de protocolo incorporado | Fuente primaria |
| :--- | :--- | :--- | :--- |
| **Fuga en actualización de memoria** (Corr. 1 / `R04`) | El pseudoalgoritmo original predecía y actualizaba la memoria con «efecto residual futuro» y *regret* dentro del mismo lote, antes de que madurara la etiqueta. | Separación estricta de instante de decisión, fin de horizonte y maduración; el error escrito procede **siempre** de la predicción emitida en su día (`e_j = \|y_j - y_hat_emitida\|`), nunca recalculada después. | [original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L39-L46), [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L49-L58) |
| **Disponibilidad heterogénea y revisiones macro** (Corr. 2 / `R05`) | Filtrar noticias por fecha de evento (`tau <= t`) o sobrescribir PIB/macro con revisiones posteriores de FRED introduce conocimiento futuro silencioso. | Regla unificada `t_available <= t_decision` por modalidad; en ALFRED las revisiones son eventos nuevos que jamás reescriben instantáneas pasadas. | [original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L47-L54), [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L59-L68) |
| **Ambigüedad de «causal» y «contrafactual»** (Corr. 3 / `R11`) | Presentar ablaciones o residualización de mercado como inferencia causal económica (Pearl 2009) carece de supuestos de identificación. | Se acotó explícitamente que «causal» significa exclusivamente **respetar el orden temporal de disponibilidad** (sin fuga futura); las métricas predictivas se separan de las carteras simuladas. | [original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L55-L62), [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L119-L130) |
| **Incompatibilidad de claves en replay y capacidad finita** (`R01`, `R03`) | Si el codificador muta mientras el banco retiene episodios antiguos, la consulta nueva y la clave antigua dejan de vivir en el mismo espacio. | Codificador, normalizadores y pesos compartidos congelados dentro de cada tramo; episodios ligados a `encoder_revision`; contraste obligatorio frente a muestreo uniforme (`M1`) a igualdad de escrituras. | [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L19-L48) |
| **Sobre-promesa de capacidad (185–255M en 8 GB VRAM)** (Corr. 6 / `R08`) | El presupuesto inicial de 8 GB VRAM carecía de medición real de activaciones, optimizador y contención. | Partir de modelos compactos medidos (`64` dims iniciales, codificadores congelados MiniLM `384d` y ResNet18 `512d`) con registro de picos RSS/VRAM y latencias. | [original-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/original-review.md#L79-L86), [Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf) (§1.1, p. 2) |
| **Data snooping y métricas sin jerarquía** (Corr. 5, 7, 8 / `R12`) | Elegir el mejor modelo o la mejor métrica tras mirar validación produce ganadores espurios (White 2000). | Protocolo pre-declarado antes de ejecutar: ventanas sucesivas con purga, bootstrap circular por bloques de `16` sesiones (`2.000` réplicas), corrección simultánea Romano–Wolf (2005) + Holm, y **test final de `2024` cerrado** hasta el final. | [adversarial-review.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/adversarial-review.md#L131-L140), [Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf) (§3.3.3, pp. 19–20) |

Estas correcciones se tradujeron en la secuencia formal de seis objetivos verificables **`O1` a `O6`** ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §3.2, p. 16): datos *point-in-time* (`O1`), etiqueta residual apertura-cierre con maduración (`O2`), implementación de `MARS-TITAN` con `M0..M3` (`O3`), red de áreas y grupos de activos (`O4`), comparación bajo protocolo común (`O5`) y análisis crítico de costes y limitaciones (`O6`).

---

## 3. Primera fase experimental: edición estricta y el muro de la predicción cero (`septiembre 2026`)

Antes de construir `v3.1`, se ejecutó la primera fase de referencias sobre la **edición estricta**, que exigía la presencia simultánea de las cuatro modalidades (precios, noticias, fundamentales y gráficos) y los `140` indicadores macroeconómicos.

### Auditoría de población y resultados verificados

1. **Corte de auditoría estadounidense (`26 septiembre 2026`, `18:04:32 UTC`):** documentado en [population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L1-L111) sobre `1.548.307` muestras de entrenamiento (`2009-07-24` a `2022-12-29`, `3.335` sesiones, `2.055` activos) y `261.069` muestras de validación (`2023-01-03` a `2023-12-22`, `246` sesiones, `2.168` activos; `6.993` filas excluidas por historia insuficiente, cruce de frontera o falta de sesión siguiente; recálculo independiente de `159` archivos de validación con `0` discrepancias a tolerancia `10⁻¹²`):
   - **Control `Zero`:** `MAE` por sesión de validación = **`0,0149903752`** ([population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L55)).
   - **Modelos clásicos (`Ridge` y `XGBoost`):** `Ridge` empeoró `+4,58 %` (`0,01567666`) y `XGBoost` (`3` semillas idénticas) empeoró `+0,38 %` (`0,01504729`) frente a `Zero` ([population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L46-L55); reconciliado en [master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L28-L36)).
   - **Referencias neuronales (`3` semillas `42, 43, 44`):** `RNN` (`0,01498065`, `-0,0649 %`), `DLinear` (`0,01498158`, `-0,0587 %`), `GRU` (`0,01498171`, `-0,0578 %`) y `LSTM` (`0,01498190`, `-0,0565 %`) obtuvieron reducciones minúsculas sin significación por bloques temporales ([population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L48-L55)).
   - **Falsación total de continuaciones y adaptadores (`24/24` + `62/62`):** las `24` continuaciones neuronales MAE/MSE empeoraron todas respecto a su padre (de `+0,00001293` en `rnn/mae` a `+0,00009783` en `lstm/mse`, bajando el error de entrenamiento en `20/24` — sobreajuste puro), y **ninguno de los `62` adaptadores** (`REINFORCE`, `expected`, `MAE`, `KLPO` con `beta ∈ {0,03, 0,1, 0,3}`) mejoró al padre: el mejor (`rnn/mae`) empeoró `+0,416 %` y `klpo_full (beta=0,03)` degradó **`+13,395 %`** ([population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L59-L101)).
2. **Campaña completa de la primera fase en la Entrega 2 (`1.587` ejecuciones, 4 ventanas crecientes nov. 2022 → evaluación sep.–dic. 2023, `72.662` filas, `69` sesiones):** documentada en [Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf) (§4.2.2, pp. 33–34):
   - Incluyó `160` referencias y continuaciones neuronales, `1.352` ejecuciones posteriores a la selección (`528` ajustes de posentrenamiento + `756` evaluaciones de estados congelados) y `75` ejecuciones sintéticas de RL (`PPO` `+22,34 %` y `Double DQN` `+21,59 %` en `512` mundos con `10 bps` de coste, cayendo `PPO` a `-23,74 %` con señal invertida y `-0,30 %` sin señal, §4.2.6, p. 38).
   - **Resultado demoledor frente a `Zero` (`MAE = 0,01471181`):** `XGBoost` quedó `+0,29 %` por encima, las redes recurrentes y `DLinear` entre `+3,9 %` y `+5,1 %`, y `Ridge` más de `10×` peor. La **única** salida que batió nominalmente a cero fue la continuación con `MSE` de `DLinear` (`0,01470991`, `-0,013 %`), pero la autopsia demostró que era un espejismo: **predijo exactamente cero en el `97,24 %` de las observaciones** y solo ganó en septiembre.
   - **Lección metodológica crítica:** en **`334` de los `528` ajustes**, el selector conservó el estado inicial porque ningún paso adicional mejoraba la validación, y en varios métodos la aparente mejora procedía únicamente de discretizar la salida. A partir de ese momento se impuso comparar siempre cada ajuste con la salida inicial de la misma política.

---

## 4. Edición `v3.1` *Point-in-Time* y arquitectura `MARS-TITAN` sobre `Titans-MAC` (`octubre 2026`)

Exigir las cuatro modalidades presentes a la vez había mutilado la historia (arrancando solo en noviembre de 2022). Para resolverlo se diseñó y verificó la **edición `v3.1`** ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §4.1.1 y §4.2.1, pp. 21–22 y 32–33):

- **Cobertura real auditada:** parte de `5.676` identificadores en FinMultiTime y retiene los **`5.023` activos con precios** (`4.213` de EE. UU. desde enero de `2000` y `810` de China desde enero de `2006`), totalizando **`18.698.976` muestras** de activo-sesión (`17.142.187` etiquetas aceptadas hasta `2022`, `1.235.785` en `2023`, `321.004` excluidas con motivo registrado y **`0` filas de `2024`**).
- **Ausencia explícita sin imputación engañosa:** las filas se conservan aunque falten noticias (`17,5 %` presentes en EE. UU., `13,1 %` en China; `16,9 %` global) o fundamentales (`38,1 %` en EE. UU., apenas **`0,7 %`** en China; `32,5 %` global), señalando cada ausencia con una marca por modalidad, máscara por variable y antigüedad (*age*) para que todos los modelos lean exactamente las mismas filas.
- **Etiqueta residual causal:** emitida `5` minutos tras el cierre para el retorno apertura-cierre de la sesión siguiente descontando el factor de mercado (`SPY` en EE. UU., `CSI 300` en China) con `alpha_hat` y `beta_hat` estimados por OLS sobre las `252` sesiones pasadas (mínimo `126` pares). La verificación independiente recalculó bit a bit `512` gráficos, `256` textos y `223.459` etiquetas de `60` activos con **`0` discrepancias**.

### Adaptación financiera de `Titans-MAC`, políticas `M0..M3` y red de áreas

Sobre `v3.1` se implementó la adaptación financiera de `Titans-MAC` (Behrouz et al., NeurIPS 2025) y las ampliaciones desactivables de `MARS-TITAN` ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L1-L204)):

1. **Defectos reales atrapados al implementar el núcleo `Titans-MAC`:**
   - **Colapso de memoria por olvido inicial (`alpha ≈ 0,5`):** el artículo original no fijaba sesgo (*bias*) en las proyecciones de las puertas `alpha_t`, `eta_t`, `theta_t`; sin sesgo, `sigmoid(0) ≈ 0,5` borraba la mitad de la memoria en cada observación y llevaba la memoria de dos capas a lecturas nulas. Se creó la identidad con `gate_bias` como variante separada para comparar sin alterar la referencia `linear_v1` ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L37), [Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), p. 23).
   - **Discrepancia en el orden del contexto MAC:** las actas escriben `[P; S; h]` (ec. 7) mientras la figura 4a y el preprint v1 usan `[P; h; S]`; se fijó `[P; h; S]` en configuración y pruebas de perturbación futura ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L41-L43)).
   - **Sensibilidad FP32, `fastpath=False` y RNG:** la reproducción numérica del `18 oct.` detectó sensibilidad `FP32` al congelar parámetros de la mezcla completa (corregida en `#678` conservando las `15.936` predicciones bit a bit), fallo `FP64` en la ruta fusionada (`fastpath=False` obligatorio) y dependencia futura del RNG v1 en el banco (aislada en banco v2) ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L24-L28)).
2. **Las cuatro políticas de escritura diferida del banco episódico (`M0..M3`):** comparten capacidad física (`1.024` en receta principal; `32` en microensayo; `128` en ronda combinada), mecanismo de lectura (`K ∈ {1, 2, 4}`) y número de escrituras ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), Tabla 4, p. 25):
   - **`M0` (Sin banco):** no guarda nada; lectura vacía conservando el refinador (control del efecto puro del bloque refinador).
   - **`M1` (Uniforme):** reservorio aleatorio de episodios maduros (contrasta si guardar episodios ayuda).
   - **`M2` (Error maduro):** cupos `50 %` uniforme, `25 %` mayor error emitido `|y_j - y_hat_emitida|` y `25 %` más recientes.
   - **`M3` (Sorpresa completa):** mismos cupos `50 / 25 / 25 %`, ordenando el cupo selectivo por `s_j = w_e * e_tilde + w_a * a_tilde + w_r * r_tilde` (error maduro + anomalía de mercado + relevancia económica, normalizados `x / (x + kappa)` con `kappa` estimado solo en entrenamiento).
3. **Red de áreas con puente compartido y grupos difusos de activos:** implementados y verificados en doble precisión (`FP64`), pero aún sin entrenar en la Entrega 2 ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §4.1.3, pp. 27–31): `17` bloques de entrada proyectados en `19` áreas (`53.379` parámetros en `D=64`, ajuste LoRA inicializado a cero para paridad exacta al construir) comunicadas por puente en anillo de `2` ciclos, más grupos de activos sin parámetros construidos solo con la ventana de `64` sesiones pasadas (volatilidad, momentum, spread diario Abdi & Ranaldo 2017, beta y `8` clústeres de correlación por `c`-medias difusas).

```mermaid
sequenceDiagram
    participant C as Cohorte de sesion t (t_available <= t)
    participant S as Instantanea inmutable (Gen g-1)
    participant M as Titans-MAC + Lector K pasos
    participant Q as Cola pendiente de etiquetas
    participant B as Banco episodico (M0..M3)

    C->>S: 1. Fija instantanea unica para todos los activos de la sesion t
    S->>M: 2. Lee pesos rapidos W_{t-1} y episodios confirmados M_{t-1}
    M->>Q: 3. Emite y guarda prediccion inmutable y_hat_emitida (sin ver y_t)
    Note over M,B: Pesos rapidos solo se actualizan con entradas observadas x_t (cero etiquetas futuras)
    Q-->>B: 4. Al madurar etiqueta en t+1 (cierre siguiente), calcula e_j = |y_j - y_hat_emitida|
    B->>S: 5. Aplica politica M0..M3 en orden canonico (invariante a permutacion) -> Gen g
```

---

## 5. Microensayo, rondas exploratorias de octubre y el diagnóstico decisivo de escala (`18–23 octubre 2026`)

### Microensayo de memoria (`18 octubre 2026`) y 6 rondas exploratorias (`64` activos US, evaluación `2023`)

Para descartar ideas defectuosas antes de comprometer cientos de horas de GPU, se fijó primero el [microensayo de memoria](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/memory-microstudy.md#L1-L37) (`fold-000` de `v3.1`, `4` activos elegidos determinísticamente por SHA-256: `KT`, `WINA`, `ESP`, `TCX`, `3.760` filas de ajuste, `28` trabajos reales en `FP32` estricto sin `TF32`, presupuesto `3.600 s` GPU y `6 GiB` RAM) y a continuación **seis rondas exploratorias sobre `64` activos de EE. UU. evaluados en `2023`** ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), Tabla 6, pp. 34–35):

| Ronda exploratoria (oct. 2026) | Qué se probó | Resultado medido (MAE por sesión) | Diagnóstico inmediato |
| :--- | :--- | :--- | :--- |
| **Memoria combinada** (`combined-memory-20261018`) | Combinaciones de memorias sobre el núcleo (`44` de `83` trabajos completados, `K=1`, cap `128`). | La mejor reduce el MAE **`-10,92 %`** frente al núcleo, pero queda **`+7,20 %` por encima de `Zero`**. | Incluso `M0` (refinador sin banco) mejoró al padre -> mejora no atribuible a la recuperación episódica ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L19)). |
| **Refinamientos** (`refinement-development-20261019`) | `48` selectores (parar/refinar/reconsultar banco) y `16` medias de salidas. | **`0/64`** superan a `Zero`; quedan entre **`+2,24 %` y `+6,58 %`** por encima. | Repetir pasos de refinamiento no corrige el sesgo de escala del predictor base. |
| **Plasticidad** | Modulación de escritura en memoria neuronal según coherencia de gradientes (`11` ajustes). | **`-12,95 %`** frente a su punto de partida, pero sin mejora frente a una tasa fija. | La mejora era puramente amortiguación frente a una base sobredimensionada. |
| **Captura local** | Plasticidad por fila de la matriz de memoria en lugar de global (`15` ajustes). | La variante local tiene **`+7,20 %` más MAE** que la global. | Descartada: añade ruido por fila sin ganancia de señal. |
| **Vías de cuantiles** (`quantile-feedback-20261020`) | Separar señales de varios percentiles de la predicción (`25` ajustes). | **`-21,30 %`** frente a su referencia, pero aún **`+7,32 %` por encima de `Zero`**. | Mayor reducción relativa de octubre, aún perdiendo claramente frente a predecir cero. |
| **Competencia de claves** (`key-competition-20261020`) | Claves compitiendo por la escritura, con y sin restar su media. | Restar la media aumenta el error un **`+36 %`**. | Descartada: desestabiliza severamente las lecturas de memoria. |

### El descubrimiento forense: `diagnose_prediction_scale.py` (`23 octubre 2026`)

¿Cómo podían ciertas variantes reducir el MAE entre un `11 %` y un `21 %` frente a su referencia y, sin embargo, perder todas contra `Zero`? Para responder sin reentrenar modelos, se construyó [scripts/diagnose_prediction_scale.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/diagnose_prediction_scale.py#L1-L80), que midió por separado el **orden (`IC`)** y el **factor de escala óptimo (`λ`)** calibrado en `oct.–dic. 2022` (`62` sesiones) y evaluado en `2023` (`249` sesiones) sobre la población principal (`64` activos, `15.936` filas, `Zero MAE = 0,01584945`) y una ampliación (`256` activos, `63.679` filas, `Zero MAE = 0,01333346`) ([Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §4.2.4, pp. 35–36):

- **Amplitud masivamente inflada (`65×` a `165×`):** las pendientes medianas de calibración fueron **`0,015`** (`64` activos) y **`0,006`** (`256` activos), frente al valor ideal `1,0`. Las redes emitían movimientos entre `65` y `165` veces más grandes que el retorno residual realizable.
- **Contracción masiva hacia cero:** la calibración eligió **`λ = 0`** (equivalente a abstenerse y predecir cero exacto) en el **`43 %`** de los `281` predictores de la población de `64` activos y en el **`61 %`** de la de `256` activos.
- **Orden insuficiente con poblaciones pequeñas:** ningún `IC` medio entre los `281` predictores resultó distinguible de cero con intervalos simultáneos; tras escalar con `λ`, la mayor mejora sobre `Zero` fue solo del **`0,028 %`** (`64` activos) y **`0,053 %`** (`256` activos), mientras el **efecto mínimo detectable** era entre **`1,3×` y `11×` mayor**.

**Cuatro reformas estructurales derivadas del diagnóstico:** (1) la pérdida frente a `Zero` era ante todo un problema de escala; (2) el `MAE` mezcla orden y amplitud, por lo que las cribas pasaron a usar el **`IC` como contraste principal** y `MAE` escalado con `λ` como contraste de amplitud; (3) se abandonaron las poblaciones de `64` activos para subir a `256` activos y `4` orígenes anuales (`2019–2022`) en la criba declarada de la Entrega 2 (`22` entradas ejecutables en `6` grupos `A–F`, `2.048` trabajos, `173,2 h` estimadas sobre límite de `150 h`, Tabla 7, p. 37); y (4) la familia de contrastes múltiples se fija siempre antes de ejecutar.

---

## 6. El punto de inflexión del 22 de noviembre de 2026: desbloqueo del orden, `H1–H5`, `FM-7` y `FM-8`

El tránsito definitivo desde las rondas inconcluyentes de la Entrega 2 hacia un sistema capaz de batir consistentemente a los mejores modelos tabulares se produjo en la campaña DGX documentada al inicio del cuaderno vivo ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L21-L202)) y consolidada en [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L10-L76) (origen de desarrollo `US 2013`, `46` rasgos causales `long_horizon_v2`, dejando limpios `2014–2023` y sellado `2024`):

1. **Ruptura del techo predictivo (`0,0776 → 0,1193` Session IC):**
   - Receta original con `46` rasgos: `IC = 0,0776`.
   - Añadir término de pérdida de `IC` por sesión (`w=3`) y rama densa (`TechnicalDense 128×2`): **`0,1107`** (`+0,007` término IC + `+0,008` rama densa).
   - Añadir **rangos gaussianos por sesión (`xrank`)** en la rama: **`0,1163`** (`+0,0055, t = 4,4`), convirtiéndose en el **primer modelo Titans que bate a `LightGBM` fuera de muestra (`0,1122`, `p = 0,017`)** con las mismas entradas ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L25-L27)).
   - **Validación causal de la memoria en línea (`3` semillas `42, 43, 44`, ensamble por rangos):** **`0,1193`** de `Session IC`, separando limpiamente `mac_online` sobre `mac_frozen` (**`+0,0031, t = 3,5`**) y sobre `mac_disabled` (**`+0,0044, t = 3,8`**) ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L14)).
2. **Contraste riguroso de las cinco hipótesis abiertas (`H1–H5`) y sonda interna `F-1` (`22 noviembre 2026`):**
   - **`H1-a` / `H1-b` (¿por qué la memoria no aprendía lo suficiente?):** reestimar la cabeza compartida en línea con etiquetas maduras dio **`+0,0001` (`t = 0,05`)** en evaluación (falsada: sobreajusta calibración `+0,003` sin ganancia OOS; placebo barajado `-0,0190`). En cambio, la **memoria por activo del residuo maduro** (semivida `21`, peso `0,1`) ganó **`+0,0017` (`t = 2,42`)** con placebo permutado entre activos negativo (`-0,0010, t = -4,53`) — demostrando que la señal online persistente es **específica de cada activo**. Combinada con banco de vecinos y regla HRR-delta (`WP5`), sumó `+0,0020..+0,0034` en `13/13` modelos con `13/13` placebos negativos ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L35-L100), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L15)).
   - **`H2` (obsolescencia de 2 años en pesos externos):** **falsada** en `US 2013` tabular (reajustar hasta `2011`/`2012` dio `-0,0005` y `-0,0019`, `t = -0,9 / -1,5`) ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L102-L111)).
   - **`H3-a` (variación diaria macro × beta por activo):** **falsada** (`-0,0002` a `-0,0014`, `t = -1,86`) porque **`139` de los `140` indicadores macro** se publican semanal o mensualmente (solo uno cambia a diario) ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L113-L135)).
   - **`H4-a` (causa real de los lectores episódicos inertes):** ampliar el banco de `1.024` sorpresas a **`63` sesiones completas (`~250.000` filas)** guardando el residuo madurado recortado a `±3` (lectura de `256` vecinos por coseno) elevó el IC en **`+0,0016` (`t = 2,78`)** incluso con claves por proyección aleatoria (superando a claves de capa oculta `+0,0007`), frente a un placebo permutado de **`-0,0006` (`t = -2,42`)**. El cuello de botella no eran las claves, sino el **tamaño ridículo del banco (`1.024 < 1/4` de una sesión)** y llenar la memoria de saltos irrepetibles ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L137-L163)).
   - **`H5-a` (cambios de optimizador) y `F-1` (sonda interna de memoria):** `Adam beta2=0,95` (`-0,0018` cal), `5` sesiones/paso (`-0,0011`) y `wd=0,01` (`-0,0001`) no ayudaron; además `F-1` reveló que la pérdida asociativa interna de Titans oscilaba entre `16` y `48` sin converger ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L165-L186)).
3. **Resolución de dos fallos fundacionales (`FM-7` y `FM-8`) y purga de `PLR`:**
   - **`FM-7` (inflación de escala `10×` por la pérdida de IC):** optimizar `Session IC` inflaba la dispersión de `0,14` a `1,1–1,9`. Desacoplar orden (modelo IC), nivel (`LAD`) y cuantiles (gemelo `noic` *pinball* + conformal `Mondrian + ACI`) en **`F7-b`** redujo el error *pinball* **`-43 %`**, desplomó el **`ECE` de `0,148 → 0,028`** y clavó una cobertura calibrada del **`90,03 %`** ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L17,L29)).
   - **`FM-8` (interferencia entre mercados EE. UU. + China):** entrenar conjuntamente `4.213` acciones US y `810` acciones A CN degradó **ambos mercados** (`-0,004..-0,005` US y `-0,007..-0,010` CN, `t < -2,5`) por reglas `T+1`, límites diarios y factor CSI 300 -> ley permanente de entrenamiento y calibración estrictamente separados ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L30)).
   - **Rechazo de embeddings periódicos `PLR`:** sobreajustaron ruido de alta frecuencia (`-0,004` a `-0,017` IC OOS) y fueron retirados permanentemente en favor de `xrank` ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L31)).

---

## 7. Innovaciones por subsistema y su impacto medible (más allá del Sharpe y el IC)

```mermaid
flowchart LR
    I1["Edicion v3.1 PIT + mascaras explicitas + sello < 2024"] --> E1["Inmunidad fugas: 0 filas 2024, 0 discrepancias en 223.459 etiquetas"]
    I2["Titans-MAC gate_bias + fastpath=False + FP32 estricto"] --> E2["Estabilidad numerica: fin de olvido 50%/paso y paridad exacta en 15.936 filas"]
    I3["Cola de maduracion + banco 63 sesiones (~250k filas)"] --> E3["Fidelidad causal de memoria: +0,0016 IC (t=2,78) vs placebo -0,0006 (t=-2,42)"]
    I4["Desacoplamiento F7-b (IC orden + LAD nivel + Mondrian ACI)"] --> E4["Calibracion probabilistica: ECE 0,148 -> 0,028, pinball -43%, cov90 90,03%"]
    I5["Separacion estricta FM-8 (US y CN independientes)"] --> E5["Salud de representacion: elimina interferencia t < -2,5 entre regimenes T+1 y SPY"]
    I6["Rangos por sesion xrank + parada por val IC"] --> E6["Salud de gradiente y aprendizaje: descongela lectores y supera a LightGBM (p=0,017)"]
```

| Subsistema | Innovación clave de la Fase Inicial | Dimensión de mejora del sistema | Impacto cuantitativo verificado | Evidencia primaria |
| :--- | :--- | :--- | :--- | :--- |
| **Datos e integridad temporal** | Edición `v3.1` *point-in-time* con máscaras, antigüedad y recálculo independiente | Inmunidad `< 2024` y ausencia de fuga futura | `18.698.976` filas (`5.023` activos), `0` filas `2024`, `0` errores en `512` gráficos, `256` textos y `223.459` etiquetas; recálculo de `159` archivos de val a `10⁻¹²`. | [Entrega 2](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf) (§4.2.1), [population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L105) |
| **Núcleo numérico `Titans-MAC`** | `gate_bias` en puertas (`alpha, eta, theta`), `fastpath=False`, `FP32` sin `TF32` y corrección de *layout* `#678` | Estabilidad numérica y paridad reproducible | Elimina el borrado del `50 %/paso` (`alpha ≈ 0,5`) y garantiza reproducción exacta en las `15.936` predicciones de prueba al congelar parámetros. | [titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L24-L37) |
| **Memoria episódica y en línea** | Escritura estrictamente tras madurar `e_j = \|y_j - y_hat_emitida\|` + salto de banco `1.024 → ~250k` filas (`63` sesiones) + EMA por activo | Fidelidad causal de memoria | Valida memoria online (`+0,0031` vs congelada `t=3,5`; `+0,0044` vs sin memoria `t=3,8`), memoria por activo (`+0,0017`, placebo `-0,0010`) y banco 63d (`+0,0016`, placebo `-0,0006`). | [living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L60-L163), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L14-L18) |
| **Calibración y distribución** | `diagnose_prediction_scale.py` + arquitectura desacoplada `F7-b` (`IC` + `LAD` + `noic` *pinball* + `Mondrian + ACI`) | Calibración (`ECE`, `cov_90`, *pinball*) y escala | Identifica sobre-amplitud `65×–165×` (`FM-7`), corta *pinball* **`-43 %`**, reduce **`ECE` de `0,148 → 0,028`** y logra **`90,03 %`** de cobertura nominal `90 %`. | [diagnose_prediction_scale.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/diagnose_prediction_scale.py#L1-L15), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L17,L29) |
| **Normalización y criterio de parada** | `xrank` (rangos gaussianos por sesión), ley `FM-8` (US/CN separados) y selección por `val Session IC` | Salud de gradientes y capacidad de discriminación | Eleva `IC` `0,0776 → 0,1163` (superando a LightGBM `0,1122, p=0,017`), desbloquea lectores congelados en época 0 por MAE y evita interferencia `t < -2,5` entre EE. UU. y China. | [living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L25-L31), [mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L30-L34) |

---

## 8. Registro consolidado de fallos, causas raíz y resoluciones (Fase Inicial)

| Hipótesis / Intento | Qué falló | Causa raíz verificada | Solución / Evidencia primaria |
| :--- | :--- | :--- | :--- |
| **Edición estricta completa (Fase 1, `1.587` corridas)** | Ningún modelo clásico o neuronal batió con señal propia a `Zero` (`MAE 0,01471181`). `DLinear MSE` ganó `-0,013 %` prediciendo `0` en el `97,24 %` de las filas. | Exigir `4` modalidades + `140` macro recortó la historia a nov. 2022 (`69` sesiones eval); el MAE bruto penalizó brutalmente errores de escala en retornos diarios ruidosos. | Creación de `v3.1` (`2000–2023`, `18,70M` filas con máscaras) y regla de comparar siempre frente a `Zero` y estado inicial ([Entrega 2](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §4.2.1–4.2.2). |
| **Continuaciones MAE/MSE (`24`) y adaptadores KLPO/REINFORCE (`62`)** | `24/24` continuaciones y `62/62` adaptadores empeoraron la validación del padre (hasta `+13,395 %` en `klpo_full beta=0,03`). `334/528` ajustes quedaron en el estado inicial. | Sobreajuste sin parada temprana en continuaciones; en adaptadores discretos, la mediana discreta difería del objetivo esperado de entrenamiento y el estado inicial no competía en la selección. | Descarte permanente de los `62` adaptadores y `24` continuaciones sin regularizar; inclusión obligatoria del estado inicial en la selección ([population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L59-L101)). |
| **Puertas de `Titans-MAC` sin sesgo (*bias*)** | La memoria de dos capas tendía a lecturas nulas tras pocos pasos. | Sin término independiente, `alpha_t ≈ sigmoid(0) = 0,5` borraba la mitad del estado en cada observación. | Incorporación de `gate_bias` explícito como variante contrastada sin mutar la referencia `linear_v1` ([titans-mac-architecture.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/titans-mac-architecture.md#L37)). |
| **Rondas exploratorias de octubre (`64` activos) + banco de `128`/`1.024` sorpresas** | Variantes bajaban `-11 %..-21 %` MAE vs base, pero seguían `+2,2 %..+7,3 %` peor que `Zero`; `M0` (sin banco) mejoraba igual que `M1..M3`; competencia de claves con media restada subió error `+36 %`. | Predicciones `65×–165×` demasiado amplias (`λ=0` en `43 %–61 %` de `281` modelos); población de `64` activos sin potencia estadística; banco de `1.024` filas (`< 1/4` sesión) lleno de saltos irrepetibles; parada temprana por MAE ciega al orden. | Separación orden (`IC`) vs escala (`λ`) en `diagnose_prediction_scale.py`, salto a banco de `63` sesiones completas (`H4-a`, `+0,0016` vs placebo `-0,0006`) y parada por `val Session IC` ([Entrega 2](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf) §4.2.3–4.2.4, [living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L137-L163)). |
| **Entrenamiento conjunto US + CN (`5.008` activos) y embeddings `PLR`** | Caída simultánea en US (`-0,004..-0,005`) y CN (`-0,007..-0,010`, `t < -2,5`); `PLR` cayó `-0,004..-0,017` IC. | Incompatibilidad estructural (`T+1`, bandas de precio, factor `CSI 300` vs `SPY`) y sobreajuste de frecuencias periódicas sobre ruido financiero no estacionario. | Ley inviolable `FM-8` (aislamiento total US/CN) y sustitución definitiva de `PLR` por rangos gaussianos `xrank` ([mmarrs_experiment_memory.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/mmarrs_experiment_memory.md#L30-L31)). |
| **Cabeza compartida en línea (`H1-a`), macro diaria (`H3-a`) y `Adam beta2=0,95` (`H5-a`)** | Ganancia nula o negativa en evaluación (`+0,0001`, `-0,0014`, `-0,0018` cal). | La relación global rasgos-retorno no deriva tan rápido; `139/140` series macro no son diarias; `beta2=0,95` añade varianza sin beneficio. | Centrar adaptación online en residuo por activo y episodios; modelar macro solo por eventos/publicaciones PIT; conservar `AdamW` estándar ([living-research-log.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/living-research-log.md#L60-L186)). |

---

## 9. No resuelto / Incertidumbre (al cierre de la Fase Inicial)

- **Campaña de `8` orígenes de la Entrega 2 (`comparison-campaign-v1.json`) y criba de `2.048` trabajos:** al entregarse la Entrega 2 (`9 nov. 2026`), la red de áreas, los grupos de activos y la criba de `22` entradas estaban implementados y probados técnicamente (`N4`), pero sin ejecutar en su rejilla original de `8` orígenes porque la investigación evolucionó inmediatamente hacia el programa multimodal `MMARRS-TITAN` (Olas 1–11) y el dataset canónico `v14` ([master_catalog_entregable2_and_families.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/master_catalog_entregable2_and_families.md#L268)).
- **Limitaciones heredadas de `v3.1`:** escasa cobertura de fundamentales en China (`0,7 %` en `v3.1`, resuelta posteriormente en la Ola 9 hasta `99,89 %`), sesgo de supervivencia en el catálogo FinMultiTime (atacado después en los datasets `v10`/`v14` con cinta histórica y bajas BaoStock/DoltHub) y codificadores preentrenados `MiniLM`/`ResNet18` publicados con posterioridad a las fechas simuladas (`historical_simulation=false`, documentado abiertamente en [population-and-results-audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/population-and-results-audit.md#L38) y [Entrega 2](file:///home/gpic/Descargas/Gonzalo_Garcia_Lama_MARS_TITAN_Entrega_2.pdf), §4.3 y §5.2).
- **Test final de `2024`:** permaneció **100 % sellado y sin abrir** durante toda la Fase Inicial (`0` filas `>= 2024-01-01`).

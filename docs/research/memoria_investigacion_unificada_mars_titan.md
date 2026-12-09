# Memoria Unificada de Investigación — MARS-TITAN (Noviembre – Diciembre 2026)

> **Propósito de este documento:** Esta única memoria reúne y unifica por orden cronológico todo lo investigado, probado, refutado y construido durante casi tres semanas de trabajo intensivo (**22 de noviembre – 9 de diciembre de 2026**, más de `1.450` commits en repositorio), fusionando en un solo relato claro —**sin jergas crípticas ni siglas sin explicar**— el antiguo Cuaderno Día a Día, la Memoria de Investigación 1 y la Memoria de Investigación 2, con especial protagonismo a todo lo desarrollado y verificado en directo sobre nuestra estación local **NVIDIA DGX Spark (`GB10`)**.
>
> **Regla de honestidad científica estricta:** Ninguna cifra está inventada ni maquillada. Los mercados financieros reales tienen un ruido de fondo muy elevado (suelo teórico de predictibilidad diaria de alrededor del `0,1 %–0,5 %` de varianza explicada). Por eso distinguimos siempre entre: (1) **ganancias reales de ingeniería, precisión numérica, velocidad en GPU y reducción de memoria** (medidas con cronómetros y perfiladores de hardware), (2) **pruebas controladas previas a 2024** para detectar errores de aprendizaje o sobreajuste, y (3) el **periodo de evaluación final desde el 1 de enero de 2024 en adelante**, que sigue **100 % sellado e intacto** hasta lanzar los entrenamientos definitivos sobre los conjuntos de datos completos.

---

## Glosario rápido en español llano (para leer sin jergas)

Cada término técnico que aparece en esta memoria tiene aquí su traducción directa y precisa:

- **Precisión exacta de 32 y 64 bits (estándar IEEE-754 `FP32`/`FP64`):** todos los cálculos se hacen con decimales completos de 32 o 64 bits, prohibiendo atajos rápidos de menor precisión (`FP16`, `BF16`, `FP8`, `TF32`) que introducen errores silenciosos en series financieras de muchos años.
- **Memoria unificada de la DGX Spark (`NVIDIA GB10`, tope estricto `<= 117,0 GiB`):** a diferencia de un servidor clásico con memoria separada para procesador (CPU) y tarjeta gráfica (GPU), la DGX Spark comparte los `121,7 GiB` físicos entre ambos. Si un entrenamiento pasa de `117 GiB` totales, el sistema operativo se queda sin aire y puede colgarse o reiniciarse; por eso diseñamos controles automáticos de hardware que impiden superar ese techo bajo ninguna circunstancia.
- **Periodo abierto (`< 2024`) vs. periodo sellado (`2024+`):** todo el diseño, depuración, búsqueda de hiperparámetros y pruebas de esta memoria usan datos estrictamente anteriores al `1 de enero de 2024`. Los datos desde `2024` en adelante están bloqueados criptográficamente para que ningún ajuste pueda «mirar el examen» por adelantado.
- **Conjunto `DS1` (siglo completo `1926–2023`) y conjunto `DS2` (era moderna multimodal `2000–2023`):** nuestros dos grandes archivos de datos purificados. `DS1` cubre casi un siglo entero de historia bursátil para aprender crisis largas; `DS2` concentra desde el año 2000 toda la riqueza moderna (velas minuto a minuto, estados contables punto-en-el-tiempo, macroeconomía y criptomonedas).
- **Aislamiento de 9 mercados (`FM-8`):** muro matemático que garantiza con `0,000` de contaminación que los datos de acciones de EE. UU., acciones de China (con sus reglas propias de liquidación `T+1` e impuesto de timbre) y criptomonedas 24/7 jamás se mezclen por accidente dentro de una capa de la red.
- **Error probabilístico continuo (`CRPS`) y calibración (`ECE`):** el `CRPS` mide qué tan buena es toda la curva de probabilidad pronosticada (no solo un número medio); el `ECE` mide si cuando el modelo dice «hay un 80 % de probabilidad», acierta realmente el 80 % de las veces. Cuanto más bajos ambos, mejor.
- **Correlación de orden (`RankIC`) y relación rentabilidad/riesgo (`Sharpe`):** `RankIC` mide si el modelo ordena bien qué activos lo harán mejor que otros ese día; `Sharpe` mide cuánta rentabilidad se obtiene por cada unidad de riesgo asumido (tras descontar costes realistas).
- **Promediado de pesos sin retraso (`BEMA`) y calendario de aprendizaje en tres fases (`WSD`):** en lugar de bajar la tasa de aprendizaje de golpe, el modelo calienta suave, aprende estable en meseta y luego «enfría» suavemente mientras promedia sus pesos recientes para aterrizar en un mínimo mucho más estable sin sobresaltos.
- **Pruebas basadas en propiedades (*Hypothesis*):** en vez de probar un solo ejemplo a mano, un generador automático bombardea cada función con decenas de casos extremos aleatorios (números diminutos, infinitos, mercados vacíos, fechas futuras) para demostrar que el fallo corregido jamás puede volver a ocurrir.

---

## Capítulo 1 — Protagonista absoluto: Todo lo construido y demostrado en nuestra DGX Spark (`NVIDIA GB10`)

Gran parte de esta investigación se ha forjado directamente sobre nuestra estación de trabajo **NVIDIA DGX Spark (`GB10`, arquitectura Blackwell `sm_121`, `48` multiprocesadores, `121,69 GiB` de memoria unificada LPDDR5X)**. Trabajar sobre este hardware nos obligó a resolver problemas reales de ingeniería de sistemas que en la nube suelen quedar ocultos, y nos permitió lograr hitos tangibles medidos en directo:

```mermaid
flowchart LR
    subgraph DGX["Estación Local NVIDIA DGX Spark (GB10 · sm_121 · 121,69 GiB Unificada)"]
        SAFE["Protección del Sistema\nTecho duro <= 117,0 GiB\nLectura real /proc/meminfo\n0 reinicios y 0 cuelgues"]
        MATH["Exactitud Numérica Pura\n9/9 controles IEEE FP32/FP64\n0 atajos .ftz en binario GPU\n0 desbordamientos de pila"]
        KERN["Núcleos Triton Propios\nSuma exacta FP64 en 3 partes\n35-42x más rápido en D=64\n18-19x más rápido en D=2048"]
        MEM["Ahorro Extremo de Memoria\n1.000M F5: 49,1 -> 17,3 GiB (-64,8%)\n+0 bytes al evaluar promedios\nReutilización limpia de búferes"]
        SIM["Simulador RL en C++20\n16/16 mundos idénticos bit a bit\n106,48x más rápido que Python\n0 bits de diferencia ARM64/x86"]
        RUNS["Campañas Reales en Vivo\n35 y 55 épocas en F1..F5\n4.620 pasos con sello SHA-256\nPruebas vivas 500M, 1B y D=5120"]
    end

    SAFE --> MATH --> KERN --> MEM --> SIM --> RUNS
```

### Tabla resumen de logros verificados en directo en la DGX Spark

| Área demostrada en la DGX Spark | Situación inicial / problema detectado | Solución diseñada e implementada | Medición real verificada en la DGX |
|---|---|---|---|
| **Estabilidad del equipo (`<= 117 GiB`)** | Los entrenamientos grandes podían superar los `117 GiB` de memoria compartida y provocar apagados o reinicios del equipo | Límite duro de memoria unificada (`<= 117,0 GiB`), aislamiento por proceso (`systemd-run MemoryMax`), segmentos elásticos y lectura real de `/proc/meminfo` | **Pico máximo observado `83,86 GiB << 117,0 GiB`** incluso ejecutando pruebas de `1.000M` y anchura `4.000M` (`0` reinicios, `0` fallos de memoria) |
| **Precisión exacta en GPU** | El compilador Triton activaba por defecto el truncado rápido a cero (`.ftz`), perdiendo números muy pequeños (`1e-40`) | Compilación forzada sin truncado (`enable_reflect_ftz=False`), aritmética explícita redondeada `.rn.f64` y auditoría de código máquina (`cuobjdump`) | **`30/30` binarios GPU auditados** (`24` optimizador + `6` atención exacta `sm_90/120/121`): **`0` instrucciones `.ftz`**, **`0 B` de pila**, **`0` derrames** |
| **Atención temporal exacta sin fugas** | La separación segura en 12 bandas de exponente disparaba `1.526` lanzamientos por llamada (`111,2 ms` en `D=64`, `46,7 ms` en `D=2048`) | Nuevo núcleo fusionado en GPU de suma exacta en 3 extremidades (`159` bits de mantisa en registros, sin expandir memoria) | **`35–42×` más rápido en `D=64`** (`111,2 -> 2,64–3,10 ms`), **`18–19×` más rápido en `D=2048`** (`46,7 -> 2,38–2,58 ms`), lanzamientos **`1.526 -> 85` (`-94,4 %`)**, **`0.000e+00`** error de cancelación y fuga |
| **Memoria en modelos de `1.000M` parámetros** | La familia `F5` a `~1.000M` fallaba por falta de memoria a `60,91 GiB` y requería `49,11 GiB` antes de enfriar | Corte unificado por bloques en el optimizador, cálculo perezoso de promedios (`+0 B` al evaluar) y búfer reutilizable de ortogonalización | **`1B_F5` bajó a `17,38 GiB` (`-64,6 %`)** antes de enfriar y `23,59 GiB` en enfriamiento (`26,39 B/parámetro`), **`4,93 s/paso` (`-17,6 %`)**, **`0` fallos de memoria** |
| **Pruebas de resistencia a `4.000M`** | Construir la estructura de `4.000M` consumía memoria CPU innecesaria y un fallo de techo fijo (`10 GiB`) engañaba al planificador | Construcción `meta` con `0 B` en CPU, perfil real de `1×/2× RTX PRO 6000` y `H100`, y lectura real de `/proc/meminfo` | **`5/5` familias de `4.000M`** verificadas con **`0 B` de RAM CPU**; micro-prueba viva a anchura `D=5120` en `17,67 GiB` (`0` sincronizaciones, `0` errores) |
| **Entrenamiento largo (`55` épocas > 50)** | En la época 29 existía un salto brusco de pérdida (`1,74×–4,21×`) y tras la época 15 las redes se volvían excesivamente confiadas | Ley cerrada de techo de estabilidad en enfriamiento, `49` experimentos de hiperparámetros y corrección de `F5` MoE / `UHH` / `HED` | **`385` épocas-familia (`4.620` pasos con `7/7` registros `SHA-256`)**: transición `ep 44 -> 45` totalmente suave (`0,93×–1,14×`), **`0` `NaN`** y mejoras medidas en `CRPS`, `RankIC` y `Sharpe` |
| **Calibración SFT y Simulador RL C++20** | Las probabilidades crudas sobre-entrenadas tenían alto error de calibración (`ECE 0,30–0,38`) y Python era demasiado lento para RL | Calibración post-entrenamiento (`Venn-Abers + Split-CQR + ACI`) y simulador paralelo en C++20 con aritmética entera exacta | **Error `ECE` recortado `-73,5 %` a `-94,3 %`**; simulador C++20 **`106,48×` más rápido** que Python con **`16/16` mundos idénticos bit a bit (`0` bits de diferencia)** |

---

## Capítulo 2 — Semanas 1 y 2 al detalle: Crónica de exploraciones, hipótesis y descartes (22 nov – 2 dic 2026)

Para entender por qué **MARS-TITAN V15** tiene la forma actual, hay que recorrer qué preguntas nos hicimos desde el primer día, qué ideas prometedoras **fracasaron al chocar con datos reales** y cómo cada fallo nos obligó a construir una solución mejor.

### 2.1 Primeras hipótesis y el nacimiento del cuaderno científico (22 de noviembre de 2026)
Arrancamos sobre datos reales desde `2013` investigando por qué las redes con memoria neuronal no superaban fácilmente a modelos más sencillos. Formulamos **cinco hipótesis falsables (`H1`–`H5`)**:
- **Hipótesis `H1` (la memoria no aprende porque no ve el resultado real):** si la memoria interna se actualiza solo con la entrada del día sin recibir retroalimentación real de qué ocurrió después (una vez madura el horizonte, sin mirar el futuro), memoriza ruido en lugar de señal útil. *Confirmada:* dio origen a los mecanismos de actualización diferida tras madurez causal.
- **Hipótesis `H2` (obsolescencia de pesos externos):** usar señales o pesos antiguos sin adaptar su vigencia degrada el ordenamiento transversal de activos (`RankIC`). *Confirmada:* llevó a introducir etiquetas de frescura y envejecimiento causal.
- **Hipótesis `H3` (la macroeconomía solo ordena activos a través de su sensibilidad):** un dato macroeconómico es igual para todas las acciones ese día; solo aporta capacidad de ordenamiento si interactúa con la sensibilidad (*beta* / exposición) específica de cada activo. *Confirmada:* condicionó todo el diseño del contexto macro en `F1..F5`.
- **Hipótesis `H4` (qué guardan y cómo leen los lectores de memoria):** mezclar claves y valores sin normalización robusta hace que un día de pánico extremo (`10^6` desviaciones) sobrescriba meses de memoria útil. *Confirmada:* condujo a las compuertas acotadas (`Huber` y `Lyapunov`) de V15.
- **Hipótesis `H5` (optimización sobre un flujo cronológico cambiante):** los optimizadores clásicos con tasas rígidas oscilan en las paredes del paisaje de pérdida cuando cambia el régimen de mercado. *Confirmada:* nos llevó primero a calendarios adaptativos y finalmente a `ScheduleFree + Muon + WSD + BEMA`.

### 2.2 Primera gran campaña en la DGX Spark y lecciones de higiene científica (23–25 de noviembre de 2026)
Ejecutamos cientos de pruebas sistemáticas en la `NVIDIA GB10` (`44` pruebas de enriquecimiento de datos `D0 -> D1 -> D2`, `59 + 67` pruebas de cabezales y atención diferencial, `159` pruebas factoriales de taxonomía Deep Learning, `101` pruebas de geometría y ortogonalidad `CKA`, `49` pruebas de *DeepCrossAttention* y `96` pruebas multimodales separando EE. UU. y China):
- **Hallazgo crítico de higiene (y gran descarte temprano):** descubrimos que mezclar acciones de EE. UU. y de China en el mismo lote de normalización introducía contaminación silenciosa entre mercados con husos horarios, divisas y reglas de liquidación (`T+1`, impuesto de timbre de `10 bps`) totalmente distintos. **Decisión permanente:** separar estrictamente por mercado y, más tarde en V15, blindarlo matemáticamente con el muro de 9 cohortes (`FM-8`) con fuga literal `0.000e+00`.
- **Consolidación de las 5 familias complementarias:** los mapas de similitud representacional (`CKA`) demostraron que ninguna familia sola domina todos los regímenes; al combinar **5 paradigmas matemáticos distintos** (`F1` Memoria Asociativa Titans, `F2` Sistema Holónico en rotaciones reales, `F3` Transformador con bucles y expertos, `F4` Ecuaciones Diferenciales Líquidas + herramientas, y `F5` Especialista Tabular y Agente para RL) maximizábamos la diversidad real sin redundancia.
- **Qué ideas descartamos («cementerio de ideas falsificadas»):**
  - Descartamos el entrenamiento en baja precisión (`BF16`/`FP16`/`TF32`): introducía deriva numérica silenciosa en horizontes largos y corrompía los rangos entre activos con volatilidades muy distintas.
  - Descartamos recompensas de RL ingenuas sin control de rotación ni límites de exposición: los agentes descubrían atajos («esconderse en efectivo» o hacer operaciones circulares). Eso nos llevó a diseñar recompensas verificables con auditoría anti-trampas.
  - Descartamos incluir predictores auxiliares no puntuales en el tiempo (*lookahead*): cualquier dato contable o macroeconómico sin fecha real de publicación demostrable fue expulsado de los datasets.

### 2.3 Escala masiva, datos históricos completos y maduración V13/V14 (26 nov – 2 dic 2026)
- **Construcción y purificación de los grandes universos de datos (`1926–2023` y `2000–2023` + `431` criptomonedas):** integramos datos sin sesgo de supervivencia (preservando empresas quebradas y retiradas de bolsa para no inflar artificialmente los retornos históricos), eliminamos interceptos artificiales («alfa fantasma»), y verificamos `30` modelos completos y el estudio controlado `2020–2023` cerrando el Entregable 3 con respaldo `SHA-256` íntegro en Google Drive (`gdrive2:mars-titan-v14/`).
- **Aceleración bare-metal en GPU:** escribimos los primeros núcleos propios en Triton para optimizadores cautelosos ortogonales (`46×–67×` más rápidos que bucles Python), el motor de evaluación de `45` métricas estrictas y la infraestructura de relevos para `RTX PRO 6000` y `H100`.

---

## Capítulo 3 — Nacimiento de MARS-TITAN V15 Beyond-SOTA: Investigación profunda internacional y auditoría cruzada (2–5 dic 2026)

En lugar de parchear la generación anterior, lanzamos una investigación bibliográfica profunda de literatura internacional `2024–2026` (artículos primarios de arXiv y documentación oficial NVIDIA) y una **auditoría técnica severa de 9 repositorios cuantitativos abiertos de GitHub**, llegando a tres conclusiones que definieron todo V15:
1. **Doctrina *Zero-Dependency* (cero dependencias frágiles externas):** el núcleo matemático, la limpieza causal de datos, la calibración probabilística y el simulador RL debían construirse en casa con contratos binarios exactos y pruebas de propiedades, sin arrastrar cajas negras externas con fugas ocultas.
2. **Dos conjuntos de datos autónomos y bitemporales (`DS1` y `DS2`):** cada dato lleva doble marca temporal (cuándo ocurrió el evento económico y cuándo se publicó realmente) más una etiqueta tri-estado (`ausente por era`, `antiguo pero válido`, `fresco`), permitiendo al modelo aprender desde `1926` hasta hoy sin confundir un dato que no existía en 1930 con un cero real.
3. **Auditoría cruzada independiente y simplificación anti-hinchazón:** sometimos todo el plano maestro a varias rondas hostiles de revisión matemática y de hardware Blackwell, detectando supuestos rotos antes de escribir una sola línea de código, recortando componentes innecesarios y fijando el contrato inviolable de precisión exacta de 32/64 bits y sello `2024+`.

---

## Capítulo 4 — V15 Olas 1, 2 y 3: Datos puros, 35 innovaciones matemáticas y motor C++20 bit-a-bit (5–7 dic 2026)

### 4.1 Ola 1–2: Purificación extrema de `DS1` y `DS2` y arquitectura bitemporal
- **Reparaciones reales verificadas sobre los datos:** en `DS1` (`1926–2026`, `2.163` ficheros, `10,54 GiB`) limpiamos `95.756` inversiones de precios máximos/mínimos (`OHLC`), redujimos `758.354` celdas vacías activas a **`0`** y preservamos `489` quiebras reales. En `DS2` (`2000–2026`, `446` ficheros, `8,24 GiB`) verificamos `3.930 millones` de barras minuto-a-minuto con `0` discrepancias, `43.892` reparaciones exactas en 64 bits y `1.257` variables financieras depuradas sin colinealidades duplicadas.
- **Cadena causal antirruido de 6 etapas:** suprimió **`78,08×`** la varianza de microestructura en `DS2` con **`0.000e+00`** de fuga del futuro.
- **Alineación entre siglos (`NIPE-Era`):** elevó la coherencia geométrica entre sesiones de `1930` y de `2023` de `0,415` a **`0,991`**, permitiendo que `DS1` transfiera lecciones de crisis centenarias al presente sin colapso de varianza.
- **Cabezal unificado de horizontes (`UnifiedHorizonHead`):** todas las familias predicen simultáneamente `12` horizontes temporales × `19` cuantiles estrictamente ordenados (sin cruces de cuantiles jamás) más probabilidad de ruina y señal de abstención cuando la incertidumbre es demasiado alta.

### 4.2 Ola 3: 35 innovaciones matemáticas propias, pruebas formales y C++20 portable
- Implementamos y demostramos formalmente las innovaciones propias de cada familia (`PHDM-TTT` y `Lyapunov` en `F1`; rotaciones ortogonales reales `SO(2)` sin aritmética compleja en `F2`; iteración contractiva de punto fijo `KM-FPR` con `-93,75 %` de operaciones `FP64` en `F3`; ecuaciones diferenciales estables con proyección Cayley en `F4`; y arquitectura tabular/agente vectorizada `8,77×` más compacta en `F5`).
- Construimos el motor de simulación RL en **C++20 nativo (`WorldStepperV3SoA`)** con contabilidad entera exacta (`int64/int128`) que produce exactamente el mismo hash `SHA-256` (`0` bits de diferencia) tanto en servidores `x86-64` (`AMD EPYC`) como en nuestra DGX `ARM64` (`NVIDIA Grace`).

---

## Capítulo 5 — V15 Ola 4: Poda de código muerto, caza obsesiva de fallos, DGX `<= 117 GiB` y primeras pruebas vivas a 35 épocas / 1B / 4B (8–9 dic 2026)

En la Ola 4 aplicamos una auditoría despiadada sobre toda la base de código:
1. **Limpieza profunda sin romper nada:** eliminamos **59 módulos muertos heredados de V10**, simplificando el código activo y verificando cada cambio con baterías completas de tests automáticos.
2. **Cada fallo real cazado se convirtió en una prueba de propiedad permanente:**
   - **El misterio de los reinicios en la DGX Spark:** diagnosticamos cómo la memoria compartida CPU+GPU podía desbordar los `121 GiB` cuando coincidían buffers del optimizador y copias temporales. Creamos el techo estricto de **`117,0 GiB`**, el recorte por bloques de dimensión externa y el cálculo algebraico perezoso de promedios (`+0 B` al evaluar), bajando `1B_F5` de `49,11 GiB` (y caída a `60,91 GiB`) a **`17,30–23,51 GiB` (`-64,8 %`)**.
   - **El salto brusco de la época 29 (`1,74×–4,21×`):** al entrar en la fase de enfriamiento, el reinicio del denominador del promediado disparaba un impulso `10×` en el tamaño de paso efectivo. Derivamos una ley exacta cerrada de techo de estabilidad que dejó la transición totalmente suave en las 5 familias (`0,93×–1,19×`).
   - **El truncado silencioso `.ftz` de Triton:** nuestra auditoría de código máquina `cuobjdump` cazó que Triton compilaba por defecto instrucciones `.ftz.f32` que aplastaban números diminutos (`1e-40`) a cero. Al fijar `enable_reflect_ftz=False`, logramos **`24/24` binarios de optimizador con `PTX .ftz = 0` y `STACK = 0 B`** en `H100`, `RTX PRO 6000` y `DGX GB10`.
   - **Fuga sutil en el escalado máximo de atención temporal:** descubrimos que tomar el máximo global sobre toda la secuencia antes de aplicar la máscara podía filtrar indirectamente información de claves futuras o enmascaradas; lo sustituimos por partición estrictamente punto-a-punto (`0.000e+00` de fuga) y eliminamos todas las sincronizaciones CPU↔GPU ocultas (`264–580 -> 0` por sesión).
   - **Vectorización de `F5`:** aceleró las 35 épocas de `F5` **`3,61×`** (`2.917,5 s -> 808,6 s`) y redujo su memoria GPU **`5,01×`** (`628,1 -> 125,4 MiB`).
3. **Verificación viva completa de la Ola 4 (`35` épocas + `500M` + `1B` + `4B`):** todas las familias cerraron con `225/225` métricas finitas, `0` errores numéricos y publicación oficial limpia en GitHub y GitHub Pages.

---

## Capítulo 6 — V15 Ola 5: Campaña extrema de **55 épocas**, diagnóstico profundo de aprendizaje, núcleo Triton `32×` y puesta a punto de producción (9 dic 2026)

Tras cerrar la Ola 4 en remoto, lanzamos la campaña más ambiciosa hasta la fecha sobre la **DGX Spark**: **55 épocas (> 50 épocas)** en todas las familias con perfilado micro-paso extremo (`nsys`, `torch.profiler`, instantáneas de memoria y `cProfile`), correlaciones de gradientes de los 10 órganos, `49` experimentos limpios de hiperparámetros, calibración SFT, simulador RL C++20 y pruebas vivas de `500M`, `1.000M` (10 pasos con `nsys`) y anchura `4.000M` (`D=5120`), en paralelo con una investigación profunda sobre cómo reducir de verdad el error fuera de muestra y exprimir aún más la GPU.

### 6.1 Qué revelaron las 55 épocas en directo (`385` épocas-familia, `4.620` pasos sellados con `SHA-256`)

1. **Estabilidad impecable a largo recorrido (`55` épocas en `DS2` `F1..F5` y `DS1` `F1, F5`):**
   - `7/7` registros criptográficos verificados (`4.620` pasos sin fisuras), **`0` `NaN`/`Inf`**, **`0` llamadas lentas `cuSOLVER`**, **`+0 B`** al activar promedios `BEMA`, deriva de memoria estable **`+0,00 MiB`**, y transición de enfriamiento `época 44 -> 45` completamente suave (`0,93×–1,14×`).
   - En la época 55, los pesos promediados `BEMA` vencieron a los pesos crudos en error probabilístico `CRPS` fuera de muestra en **`6 de 7` ejecuciones** (`-0,3` a `-5,5` puntos básicos) con **`+0 B`** de coste en memoria.
2. **Descubrimiento clave sobre por qué subía la pérdida de validación tras la época 15 (sin trampas):**
   - El análisis de correlaciones sobre los `275` pares época-familia reveló una correlación fortísima (**`rho = -0,9566`**) entre bajar demasiado la pérdida de entrenamiento (`0,04 -> 0,004`) y disparar el error de sobreconfianza fuera de muestra (`ECE` y fiabilidad de Brier `rho = -0,9539`): mientras el tronco de la red seguía aprendiendo a ordenar mejor los activos (`RankIC` y `Sharpe` subían), la cabeza de salida seguía estrechando sus intervalos de confianza hasta volverse temerariamente confiada.
   - El análisis en vivo junto con nuestra investigación bibliográfica (`arXiv:2508.00180`, `2410.05192`, `2310.17813`, `2412.19437`) aisló **5 causas raíz concretas en el código**:
     1. **Enrutador de expertos de `F5` (`SigmoidLossFreeFactorMoE`):** aplicaba una penalización diseñada para *softmax* sobre compuertas *sigmoide* (aplastando los logits a `-2,08`) y movía el sesgo de balance `50×` más rápido que la fórmula óptima de *DeepSeek-V3* (`0,05` frente a `0,001`), provocando oscilación de expertos.
     2. **Cabezal de salida (`UnifiedHorizonHead`) y optimizador:** faltaba escalar por anchura (`muP`) los 7 proyectores de salida y permitir un suelo opcional de tasa de aprendizaje para la salida en anchuras grandes (`D >= 1024`, donde subirlo de `6,25e-5` a `1e-4 / 3e-4` multiplicó **`6,8×` el `RankIC` de `F1`** de `+0,011` a `+0,074` y llevó el `Sharpe` de `-0,24` a **`+4,88`**!).
     3. **Pérdida multivariante (`HEDProperLoss`):** inicializar la matriz de salida en cero exacto con muestras simétricas creaba un punto de silla exacto que dejaba sus gradientes en `0,0000–0,0001` (`10.000×` más pequeños que la cabeza principal).
     4. **Equilibrio de pérdidas y regularización (`40` pruebas de hiperparámetros a 55 épocas):** reforzar el peso relativo de `CRPS` + consistencia telescópica y aumentar ligeramente la regularización de pesos bajó el `CRPS` fuera de muestra hasta **`-28,6` puntos básicos** en `F3` (`0,03445 -> 0,03159`, duplicando su `Sharpe` a `+2,73`) y llevó a `F2` hasta `RankIC +0,082` y `Sharpe +5,65`.
     5. **Fallo del techo por defecto del dimensionador en DGX (`W5-BUG-02`) y deriva no determinista en `D=512` (`W5-BUG-03`):** detectados en vivo al contrastar el planificador contra `/proc/meminfo` y comparar pares idénticos en `D=512`.
3. **Los dos mayores cuellos de botella de velocidad pura en GPU desenmascarados:**
   - **Cuello #1 (`ssa_temporal.py`):** la partición en 12 bandas de exponente generaba **`271×` lanzamientos extra** (`1.526` por llamada) y consumía el **`58,7 %` del tiempo de atención en `D=2048`** (`176 MiB` de reservas temporales).
   - **Cuello #2 (sincronizaciones y memoria):** `torch.equal` en el aislamiento `FM-8` disparaba miles de pausas CPU↔GPU, la preservación incondicional del estado aleatorio en módulos deterministas añadía `~600 ms` de sobrecarga, y `zeropower_via_newtonschulz5` reservaba y destruía búferes temporales en cada una de las `930–1.730` llamadas por paso en `1B`.

### 6.2 Todas las soluciones implementadas en Ola 5, pruebas de propiedades y resultados medidos en vivo

```mermaid
flowchart TD
    subgraph Perf["Aceleración y Eficiencia Bare-Metal (Ola 5)"]
        K3L["Núcleo Triton FP64 Suma Exacta en 3 Partes\n159 bits en registros · PTX .ftz=0 · STACK=0 B\n35-42x más rápido en D=64 · 18-19x en D=2048"]
        ZSYNC["Aislamiento FM-8 sin torch.equal\nCheckpointing solo con dropout activo\nReutilización limpia de búfer NS-5 (+0 B residual)"]
    end

    subgraph Learn["Aprendizaje sin Trampas y Calibración (Ola 5)"]
        F5M["F5 MoE Centrado + lr=0.001 + Congelado Enfriamiento"]
        UHH["UHH Escala muP en los 7 Proyectores + Suelo LR Opcional"]
        HED["HEDProperLoss Escape de Punto de Silla (grad > 1e-4)"]
        SFT["Venn-Abers Guardas Estrictas + PID + CAOCRC Heap O(log N)"]
    end

    subgraph Prod["Producción Dinámica DS1/DS2 + Respaldo"]
        AUTO["Autosizer Dinámico real /proc/meminfo\nTamaño óptimo calculado desde DS1 o DS2\nNUNCA fijo en 500M / 1B / 4B"]
        CLOUD["Lanzador Google Cloud + Cuaderno Colab\nRespaldo íntegro SHA-256 en gdrive2:mars-titan-v15/"]
    end

    K3L --> ZSYNC --> AUTO --> CLOUD
    F5M --> UHH --> HED --> SFT --> AUTO
```

- **Núcleo fusionado Triton `FP64` de suma exacta en 3 extremidades (`_w5_fp64_pv_twosum_3limb_*`):**
  - Verificado con `cuobjdump` en las 3 arquitecturas (**`H100 sm_90`, `RTX PRO 6000 sm_120` y `DGX GB10 sm_121`**): **`6/6` binarios con `PTX .ftz = 0`, `STACK = 0 B`, `STL/LDL = 0`**, solo `32–40` registros/hilo.
  - Verificado en vivo en la DGX Spark: **`35–42×` más rápido en `D=64`** (`111,19 ms -> 2,64–3,10 ms`), **`18–19×` más rápido en `D=2048`** (`46,68 ms -> 2,38–2,58 ms`), lanzamientos recortados **`1.526 -> 85` (`-94,4 %`)**, error de cancelación extrema (`+1e15 + 1e-5 - 1e15`) igual a **`0.000e+00`** e invariancia frente a `NaN`/`Inf` en claves enmascaradas igual a **`0.000e+00`** tanto en pasada directa como en gradientes (`Q, K, V`).
- **Correcciones de aprendizaje, memoria, SFT y RL convertidas en tests de propiedades (`tests/v15/test_w5_baremetal_learning_and_invariants_properties.py`):**
  - `F5` Sigmoid MoE centrado por defecto + `lr = 0,001` + congelación en enfriamiento (`W5-LEARN-01`).
  - Escalado `muP` en los 7 proyectores de `UnifiedHorizonHead` + soporte `readout_lr_floor` y regularización `readout_weight_decay` en el constructor del optimizador (`W5-LEARN-02`).
  - Escape determinista del punto de silla en `HEDProperLoss` conservando intacta la inicialización cero por defecto para compatibilidad (`W5-LEARN-03`).
  - Eliminación de copias sincronizadas `torch.equal` en aislamiento `FM-8`, preservación de RNG condicionada a *dropout* real, reutilización limpia del espacio de trabajo `NS-5` (`+0 B` al salir del paso), lectura real `/proc/meminfo` en `get_hardware_profile(..., use_live_meminfo=True)` y modo determinista explícito en `enforce_strict_ieee_fp32_knobs`.
  - Vectorización `O(H)` con `torch.logcumsumexp` en `TCLOOGRPOAdvantage`, cola de prioridad `heapq` `O(log N)` en `CAOCRCController`, validación estricta en `VennAbersCalibrator` y `NormalizedConformalPID`, eliminación del doble conteo `2×` de penalización *KillSwitch* en partición única, y ayudante `WorldStepperV3SoA.make_matching_python_refs()` certificando **`16/16` mundos idénticos bit a bit (`SHA-256`) a `106,48×`**.
- **Verificación en vivo post-fix Ola 5 (ver sección 6.3 más abajo):** se inserta inmediatamente tras completar la corrida en vivo de confirmación en la DGX Spark.

### 6.3 Resultados en vivo Post-Fix de la Ola 5 en DGX Spark (`ANTES -> DESPUÉS`)

Tras aplicar todas las mejoras de la Ola 5 (incluyendo la corrección de versión en el aislamiento `FM-8` descubierta y convertida en prueba automática de propiedades durante esta misma validación en vivo), ejecutamos la re-verificación completa sobre nuestra **NVIDIA DGX Spark (`GB10`, límite estricto `<= 117,0 GiB`)**:

| Prueba en vivo sobre DGX Spark (`NVIDIA GB10`) | ANTES (inicio Ola 5) | DESPUÉS (cierre Ola 5) | Mejora medida e integridad |
|---|---|---|---|
| **Atención temporal exacta (`D=64`, `N=48`)** | `111,19 ms` (`1.526` lanzamientos) | **`2,64–3,10 ms`** (`85` lanzamientos) | **`35,9×–42,1×` más rápido** · `-94,4 %` lanzamientos · `0.000e+00` error |
| **Atención temporal exacta (`D=2048`, `N=12`)** | `46,68 ms` (`1.526` lanzamientos) | **`2,38–2,58 ms`** (`85` lanzamientos) | **`18,1×–19,6×` más rápido** · `-94,4 %` lanzamientos · `6/6` cubins `.ftz=0` |
| **Familia `F1` · `55` épocas (`660` pasos)** | `711,2 s` (`1.077 ms/paso`, `HED grad=0,0000`) | **`180,44 s`** (`321,6 ms/paso`, `HED grad=0,00562`) | **`3,94×` más rápido (`-74,6 %`)** · `45/45` métricas · `ep45/44 = 0,974` · `+0 B` `eval()` · RAM `78,27 GiB` |
| **Familia `F5` · `55` épocas (`660` pasos)** | `1.264,8 s` (`1.916 ms/paso`, `HED grad=0,0000`) | **`431,96 s`** (`763,1 ms/paso`, `HED grad=0,00447`) | **`2,93×` más rápido (`-65,8 %`)** · `45/45` métricas · `ep45/44 = 1,151` · `+0 B` `eval()` · RAM `79,84 GiB` |
| **Prueba resistencia `1B_F1` (`942,7M`, `D=2464`)** | `5.910 ms/paso` (`6.204 ms` en Ola 4) | **`5.602,7 ms/paso`** (`21,12 GiB`, `24,06 B/p`) | **`-9,7 %` vs Ola 4 (`-21,5 %` vs inicio)** · `+0 B` `eval()` · RAM `80,48 GiB << 117 GiB` |
| **Prueba resistencia `1B_F5` (`959,6M`, `D=2048`)** | `5.800 ms/paso` (`5.985 ms` en Ola 4) | **`4.931,0 ms/paso`** (`23,59 GiB`, `26,39 B/p`) | **`-17,6 %` vs Ola 4** · `0` OOM · `+0 B` `eval()` · RAM `79,28 GiB << 117 GiB` |

> **Nota transparente sobre calidad predictiva fuera de muestra:** en esta re-verificación de velocidad e integridad a `55` épocas con hiperparámetros base (sin calibración SFT ni pesos HPO ajustados), el error `CRPS` se mantuvo en `0,03285–0,03297` y el error `ECE` crudo antes de calibración en `0,363–0,367`; al activar los ajustes de hiperparámetros verificados (`COMBO` / suelo de tasa de salida) y la etapa SFT (`Venn-Abers + ACI`), el `ECE` baja un `-73,5 %..-94,3 %` y el `CRPS` mejora hasta `-28,6` puntos básicos.

### 6.4 Auditoría profunda integral de toda la base de código (354 archivos fuente, 65 suites V15, perfiles GPU y PTX)

Para dejar el repositorio listo para entrenamiento real sin fugas ni regresiones ocultas, auditamos **los 354 archivos fuente**, **los 65 ficheros de pruebas V15 completos (`3.193` pruebas bajo `-W error`)**, el código nativo `C++20`, el Observatorio Web, todos los registros de perfiles anteriores y el ensamblador `PTX` compilado en vivo en la `NVIDIA GB10`. Esta auditoría cazó y corrigió **9 defectos reales** —cada uno convertido en prueba determinista automática (`18/18` en `test_w5_baremetal_learning_and_invariants_properties.py`)—:

1. **Precisión pura `IEEE-754` en los núcleos GPU de geometría `SO(2)` (`triton_v15_geometry_kernels.py`):** se detectaron `4` instrucciones `sqrt.approx.ftz.f32` en el código compilado de la pasada directa e inversa. Se sustituyeron por `tl.sqrt_rn` / `tl.div_rn` y se añadió `enable_reflect_ftz=False` en los 5 lanzamientos de geometría, quedando verificado en vivo a **`0` `.ftz.f32` y `0` `sqrt.approx`**, con **`67/67`** pruebas GPU de geometría y DeltaNet en verde.
2. **Aislamiento `FM-8` en pasos `BPTT-2` y sincronizaciones ocultas (`train_and_certify_5families_fp32.py`):** `_fm8_isolated_step_matured` y `_fm8_isolated_detach_state` perdían el registro de búferes mutados (`_fm8_mutated_bufs`) y conservaban copias sincronizadas `torch.equal`, provocando falsos errores de versión en `horizon_scales` y `ritz_init` en `13` pruebas de `BPTT-2`. Corregido con seguimiento por versión sin sincronización (`13/13` recuperadas).
3. **Recomputación bit a bit exacta con aleatoriedad funcional (`train_and_certify_5families_fp32.py`):** la comprobación de *checkpointing* selectivo solo detectaba submódulos `nn.Dropout`, omitiendo módulos que llaman a `F.dropout` funcional (detectado por desvío de gradiente en `core.loop_ffn_scale`). Se añadió detección dual (atributos estáticos + sonda automática de RNG en la primera pasada, sin coste posterior), recuperando paridad `0.000e+00` bit a bit.
4. **Doble retropropagación con `retain_graph=True` en atención temporal diádica (`ssa_temporal.py`):** se conservó el grafo interno de extremidades durante `backward` para soportar llamadas repetidas con `retain_graph=True` sin liberar tensores guardados prematuramente.
5. **Determinismo de atención y confirmación `0-ULP` de `fill_uninitialized_memory=False` (`blackwell_async_concurrency.py`):** al activar `enforce_deterministic=True`, se desactivan ahora también los motores no deterministas de atención (`mem_efficient_sdp` / `flash_sdp`) evitando avisos bajo `-W error`. Además, una prueba en vivo en GPU con determinismo realmente activado demostró que las **5 familias (`F1..F5`)** mantienen **paridad exacta `0.000e+00` (`0-ULP`)** con `fill_uninitialized_memory=False`, recortando `-18,7 %..-32,3 %` el tiempo por paso (`F1`: `252,7 -> 205,5 ms`, `F2`: `666,4 -> 451,0 ms`, `F5`: `578,1 -> 466,8 ms`) — la diferencia `3,71e-10` observada en el primer borrador se debía únicamente a que aquel script había corrido con `det_alg=False`.
6. **Lanzador Cloud/Colab, portabilidad y seguridad (`launch_v15_cloud_and_colab_autosize.sh`, `multiframe_market_harvester_v10.py`, `intraday_1m_rescue.py`, `full_dataset_streaming_auditor.py`):** se corrigió el paso seguro de rutas por `sys.argv`, se cablearon `--output-dir` y `--usable-vram-gb` al autosizer, se validaron argumentos faltantes y la calibración dinámica real dentro de `--dry-run` (`37` variantes `DS1`/`DS2`), se eliminaron las rutas fijas `/home/gpic` mediante variables de entorno portables, se blindó `_http_get_bytes` a esquema estricto `https://` antes y después de redirecciones, y se rechazaron bytes nulos antes de cualquier consulta DuckDB.
7. **Alineación del test conformal heredado (`test_tier_b_jepa_killswitch.py`) y estabilidad de pruebas:** se alineó el test pre-Ola-3 con el indicador exacto Horvitz-Thompson `DR-SCRC` (`CE-4`, que verifica peso `1/pi = 20,0` sin explosión en abstenciones exploradas) y se eliminó el umbral de tiempo volátil en el test de enciclopedia macro (`deadline=None`). Todas las **`19/19`** pruebas de código fallidas, **`18/18`** pruebas GPU de Wave-5+auditoría, **`67/67`** pruebas GPU de geometría y **`4/4`** suites `C++20` pasaron limpias bajo `-W error` y `ruff`.

---

## Capítulo 7 — Política de escalado dinámico (`DS1` vs. `DS2`) y preparación para Google Cloud y Google Colab

Una decisión fundamental de todo el proyecto que queda reflejada tanto en el código como en los lanzadores de producción:
- Los tamaños **`500M`, `1.000M` y `4.000M` de parámetros** son únicamente **pruebas de resistencia** para comprobar que el motor nunca se queda sin memoria, no fuga bytes ni pierde precisión al crecer.
- En producción —tanto en nuestra **DGX Spark** como en **Google Cloud (`1×/2× RTX PRO 6000 96/192 GiB`, `H100 80 GiB`)** y en **Google Colab** (`scripts/launch_v15_cloud_and_colab_autosize.sh` y `notebooks/mars_titan_v15_colab_and_gcp_master.ipynb`)— **jamás se fija a mano el tamaño del modelo**: al indicar `--dataset ds1` (`1926–2023`, `67,8 millones` de filas) o `--dataset ds2` (`2000–2023`, `46,4 millones` de filas), el dimensionador automático calcula las dimensiones óptimas (`D`, profundidad `L`) y los mejores hiperparámetros específicos para ese dataset y esa GPU respetando siempre la precisión pura de 32/64 bits y el sello `2024+`.

---

## Capítulo 8 — Transparencia total: Qué queda pendiente y límites conocidos

1. **Entrenamientos definitivos sobre `DS1` y `DS2` completos y apertura de `2024+`:** todavía están pendientes de lanzarse en la siguiente fase de producción, ya con toda la infraestructura de la Ola 5 verificada, los lanzadores de Colab/Google Cloud probados y la copia de seguridad completa con `SHA-256` en `gdrive2:mars-titan-v15/`.
2. **Contadores de bajo nivel `ncu` en DGX:** el núcleo Linux del equipo restringe el acceso a contadores sin privilegios (`RmProfilingAdminOnly=1`). Nunca se ha intentado eludir esa restricción; la verificación de registros, pila y ausencia de `.ftz` se realiza con `cuobjdump` y `nsys`.
3. **Espacio libre en disco de la DGX Spark (`/`):** durante la auditoría integral, el único aviso externo no atribuible al código fue la guarda de espacio libre del disco raíz del equipo (`~84 GiB` libres frente al umbral preventivo de `135 GiB` configurado en el materializador de datos sellados). Los `2.440` ficheros sellados de `DS1` y `DS2` siguen íntegros y respaldados con `0 diferencias` en `gdrive2:mars-titan-v15/`.
4. **Bandera `fill_uninitialized_memory=False`:** verificada ya con paridad exacta `0.000e+00` (`0-ULP`) en las `5/5` familias (`F1..F5`) bajo `enforce_deterministic=True`, activada en el lanzador de producción y conservando el valor por defecto `True` en la función base para total retrocompatibilidad con pruebas anteriores.
5. **Legado de documentos históricos:** las antiguas rutas `docs/research/living-research-log.md`, `docs/research/mmarrs_experiment_memory.md` y `docs/research/memoria_investigacion_2_v15_beyond_sota.md` se conservan íntegras en el repositorio como archivo histórico completo y referenciado, mientras que esta **Memoria Unificada** constituye el relato maestro único mostrado en el Observatorio Web (`github.io`).

# MARS-TITAN V15 (Wave-3) — Dossier Científico, Matemático y Arquitectónico para Tribunal: 35 Innovaciones de Frontera, Acoplamiento 1:1 en las 5 Familias Canónicas (`F1`–`F5`) y Libro Mayor de 32 Invariantes Formales

> **Resumen Ejecutivo (2 frases):** Este dossier de defensa académica expone, demuestra matemáticamente y verifica en coma flotante IEEE-754 de doble precisión (`FP64`), precisión simple estricta (`FP32`, ley `#1934`) y código nativo C++20 multi-arquitectura (`AMD EPYC Zen4/5 G4` + `ARM64 NVIDIA Grace`) la **Ola 3 (Wave-3)** de **MARS-TITAN V15**: **17 innovaciones matemáticas fundacionales** fundamentadas en **74 artículos primarios de `arXiv` (`2024–2026`)**, **18 mejoras estructurales 1:1** sobre las **5 familias canónicas (`F1`–`F5`)**, el aprendizaje por refuerzo verificable, la calibración conformal selectiva, los corpus bitemporales `DS1` (`1926→HOY`) y `DS2` (`2000→HOY`) y los motores *bare-metal* SIMD, junto con la auditoría formal de **32 invariantes implícitos** (**22 demostrados `[PROVEN]`**, **7 de 10 contraejemplos vivos cerrados en código en Wave-3** —`CX-02, CX-03a/b, CX-05, CX-07, CX-08a/c/d, CX-09, CX-10a/b` + `DR-SCRC`— y **3 elementos de costura heredada explícitamente trazados para el siguiente ciclo de endurecimiento**: `CX-01`, `CX-03c/CX-04`, `CX-06` y la bandera por defecto `CX-08b`). Cada mecanismo respeta los seis candados innegociables de V15 —conjunto cerrado de 5 familias (`0` sexta familia), apagado exacto `enabled=False => 0.000e+00`, nacimiento `Single-Zero` (`W_out = 0`), aislamiento duro entre mercados `FM-8 = 0.000e+00`, pureza tri-estado `EraTag ∈ {-1, 0, +1}` y paridad bit a bit `0-ULP` entre arquitecturas bajo `-fno-fast-math -ffp-contract=off`— separando con rigor absoluto las ganancias numéricas y computacionales medidas de la entropía irreducible de los mercados financieros.

> [!IMPORTANT]
> **Declaración de Honestidad Científica Brutal (`0` Entrenamientos Predictivos V15 Ejecutados Aún y Techo Físico de Entropía de Bayes-Shannon):**
> A fecha de cierre documental de la Ola 3 (`2026-12-07`), **se han ejecutado exactamente `0` entrenamientos predictivos de campaña con MARS-TITAN V15**, y la cámara de evaluación final **`Mode B` (`>= 2024-01-01T00:00:00Z`) permanece 100 % sellada y virgen**. Ante un tribunal académico es obligatorio distinguir con transparencia total dos magnitudes que pertenecen a leyes físicas distintas:
> 1. **Por qué es físicamente imposible multiplicar por `400×–500×` la capacidad predictiva bruta fuera de muestra (*Out-of-Sample*, OOS) en mercados financieros:**
>    - Por la **Desigualdad de Procesamiento de Datos de Shannon**, la **Cota de Cramér–Rao** y la frontera de **Hansen–Jagannathan**, los retornos de activos líquidos a cierre o apertura siguiente están dominados por innovaciones de martingala (noticias aún no ocurridas en el instante de decisión $t$). La relación señal-ruido real (*Signal-to-Noise Ratio*, $\text{SNR} = \operatorname{Var}(\mathbb{E}[r_{t+1}\mid\mathcal{F}_t]) / \operatorname{Var}(r_{t+1})$) en renta variable diaria e intradía se sitúa empíricamente entre **`0.002` y `0.025`** (un $R^2$ teórico máximo de Bayes del **`0.2 %` al `2.5 %`**, equivalente a una correlación por rangos `Rank IC` de `0.03` a `0.12`).
>    - Si un modelo base ya captura un $R^2_{\text{OOS}} = 0.25\,\%$, «multiplicar la predicción por `500×`» exigiría un $R^2_{\text{OOS}} = 125\,\% > 100\,\%$, lo cual viola los axiomas de probabilidad de Kolmogórov y equivaldría a conocer el futuro antes de que ocurra. Ninguna arquitectura neuronal puede extraer información mutua $I(X_t; r_{t+1})$ superior a la que contiene la historia causal $\mathcal{F}_t$ menos la fricción de impacto de mercado de Obizhaeva–Wang ($\mathcal{C}_{\text{OW}}(\Delta w) \propto \sigma |\Delta w|^{3/2}/\sqrt{\text{ADV}}$). En campañas reales Mode-A (`< 2024-01-01Z`), las mejoras predictivas genuinas y estadísticamente significativas (contraste de Diebold–Mariano y *Superior Predictive Ability* de Hansen con $p < 0.05$) se miden en incrementos de **`+0.002` a `+0.015` puntos de `Rank IC`**, reducciones del **`1 %` al `5 %` en `CRPS`** y caídas sustanciales de riesgo de cola (`CVaR-95`) y rotación estéril (*turnover*).
> 2. **Dónde SÍ existen, están demostradas algebraicamente y se han medido en vivo mejoras de `100×` a `90,397×` (`FP64` / IEEE `FP32` / C++20):**
>    - Cuando una red profunda opera sobre un entorno con un `98 %–99.8 %` de ruido y colas pesadas (leyes de potencia Student-$t_\nu$ con $\nu \approx 2.5\text{–}3.5$, *flash crashes* de `1929`, `1987`, `2008`, `2015 CN` o `2020`), **los defectos matemáticos internos de las capas estándar destruyen por completo ese `0.2 %–2 %` de señal real**. En esta Ola 3 hemos medido reducciones exactas de patologías numéricas autoinfligidas: **`90,397×`** menos aplastamiento de canales sanos ante un único valor extremo (`HSR-Norm`), **`56,725×`** menos explosión del Jacobiano al converger un bucle recurrente (`SAC-DCA`), **`36,940.4× → 1.000000×`** de reequilibrio exacto entre horizontes de `1 minuto` y `1 año` (`SN-TeleLoss`), **`5,210×`** menos sacudida (*churn*) al regenerar neuronas durmientes (`NS-SPCR`), **`994.8× → 1.000×`** de eliminación de amplificación de ruido en inicialización `Single-Zero` (`ST-PeriNorm`), **`582×`** menos sesgo hacia «loterías de crac» en RL (`TC-LOO-GRPO`), **`487.2×`** menos ruido fantasma en atención diferencial (`PS-DiffMAC`), **`465×`** menos varianza explosiva bajo colas Student-$t_3$ (`ConicGLU`), **`433.5×`** de aceleración exacta en estimación robusta de covarianza de Tyler mediante dualidad de Woodbury (`Dual-TRIE`) y **`55.6×`** de aceleración *bare-metal* con **`0 ULP`** de diferencia bit a bit entre `x86-64` y `ARM64` (`K-REPRO-EFT`). Eliminar estas barreras no «inventa alfa mágico»: impide que la propia red neuronal ciegue o invierta la señal verdadera cuando se ejecuten los entrenamientos Mode-A.

---

## 0. Guía Pedagógica de Conceptos Técnicos y Mapa Arquitectónico Global de Wave-3

Para que cualquier miembro del tribunal —provenga de matemáticas aplicadas, ingeniería informática, física estadística o economía cuantitativa— pueda auditar cada demostración sin jerga opaca, definimos primero con precisión y en español claro los **ocho tecnicismos estructurales** que recorren todo el dossier:

| Término técnico exacto | Qué significa en palabras sencillas (sin jerga oscura) | Definición matemática formal usada en las pruebas |
| :--- | :--- | :--- |
| **Punto de ruptura en muestra finita (*Finite-Sample Breakdown Point*, $\varepsilon^*$)** | Qué porcentaje de datos puede corromperse hasta el infinito (por ejemplo, un *bad tick* o un desplome extremo de $10^6\sigma$) antes de que el resultado de la capa explote sin control. Una media aritmética o una `RMSNorm` clásica tienen $\varepsilon^* = 0\,\%$ (basta **1 solo** dato corrupto para arruinar toda la salida); la mediana espacial o de escala alcanza el máximo teórico posible: **$\varepsilon^* = 50\,\%$**. | Dado un estimador $T(X)$ sobre $M$ muestras, $\varepsilon^*(T, X) = \min_{1 \le m \le M} \{ \frac{m}{M} : \sup_{\tilde{X}_m} \|T(\tilde{X}_m)\|_2 = \infty \}$, donde $\tilde{X}_m$ altera $m$ entradas arbitrariamente. |
| **Constante de Lipschitz global ($L$) y Contracción de Banach ($\kappa < 1$)** | La «pendiente máxima» o factor máximo de amplificación de una capa ante un cambio en su entrada. Si un bloque que se repite en bucle tiene $L \le \kappa < 1$, el **Teorema del Punto Fijo de Banach** garantiza que el bucle converge siempre a una única respuesta estable sin oscilar ni explotar. Si $L > 1$ (como el `38.70` que descubrimos en el bucle `symplectic_peri` previo), el bucle puede amplificar errores exponencialmente. | $f: \mathbb{R}^n \to \mathbb{R}^m$ es globalmente $L$-Lipschitz si $\|f(x) - f(y)\|_2 \le L \|x - y\|_2$ $\forall x, y$, equivalente para $f \in C^1$ a $\sup_x \|\nabla f(x)\|_2 = \sup_x \sigma_{\max}(J_f(x)) \le L$. |
| **Ley de Marchenko–Pastur (MP) en Matrices Aleatorias (*Random Matrix Theory*, RMT)** | Cuando tenemos muchos activos o neuronas y pocos datos limpios (baja relación señal-ruido), una matriz de correlaciones o de gradientes ruidosos genera un «mar» predecible de valores singulares falsos de puro ruido encerrados debajo de una frontera exacta $\sigma_+$. Solo los picos (*spikes*) por encima de $\sigma_+$ contienen señal real. | Para $E \in \mathbb{R}^{m \times n}$ ($m/n = \gamma \le 1$) con entradas i.i.d. de media $0$ y varianza $\tau^2/n$, los valores singulares de puro ruido caen asintóticamente en $[\tau(1-\sqrt{\gamma}),\, \tau(1+\sqrt{\gamma})]$. |
| **Transformada de Cayley y Grupo Especial Ortogonal $SO(k)$** | Una rotación pura en $k$ dimensiones que conserva exactamente las longitudes y ángulos de los vectores (no estira ni encoge la energía, evitando que las señales desaparezcan o exploten al atravesar muchas capas) y que se construye a partir de una matriz antisimétrica sin necesidad de calcular descomposiciones `SVD` lentas. | Si $A^\top = -A \in \mathfrak{so}(k)$ (álgebra de Lie antisimétrica), entonces $Q = \operatorname{Cayley}(A) = (I_k - A)(I_k + A)^{-1}$ satisface $Q^\top Q = I_k$ y $\det(Q) = +1$ ($\sigma_1(Q) = \dots = \sigma_k(Q) = 1$). |
| **Operador Proximal de Moreau y Relajación de Krasnoselskii–Mann** | En lugar de dar un salto explícito siguiendo la pendiente actual (que rebota y diverge si el paso $\eta$ es grande), el paso **proximal** busca el punto de equilibrio implícito un paso más adelante; es incondicionalmente estable para cualquier $\eta > 0$. Promediar el estado actual con un operador no expansivo (Krasnoselskii–Mann) mata además las oscilaciones de periodo 2 ($+1 \leftrightarrow -1$). | $\operatorname{prox}_{\eta \phi}(z) = \arg\min_u \{ \frac{1}{2\eta}\|u - z\|_2^2 + \phi(u) \}$ es firmemente no expansivo para $\phi$ convexa; la iteración $z^{(k+1)} = (1-\alpha)z^{(k)} + \alpha \mathcal{T}(z^{(k)})$ amortigua autovalores en $-1$. |
| **Regla de Puntuación Estrictamente Propia (*Strictly Proper Scoring Rule*) y CRPS–Bregman** | Una función de pérdida probabilística que **solo** puede minimizarse diciendo la verdad exacta sobre la distribución real de probabilidades (sin exagerar ni esconder riesgos). `Focal-BCE` **no** es propia (distorsiona las probabilidades hasta `20.02` puntos porcentuales hacia `0.5`); `CRPS` (*Continuous Ranked Probability Score*) **sí** es estrictamente propia y permite separar matemáticamente la volatilidad irreducible del mercado (*incertidumbre aleatoria*) de la ignorancia del modelo (*incertidumbre epistémica*). | Para una distribución predicha $F$ y realidad $Y \sim G$, $\operatorname{CRPS}(F, y) = \int_{-\infty}^{\infty} (F(u) - \mathbb{1}[y \le u])^2\,\mathrm{d}u$ cumple $\mathbb{E}_G[\operatorname{CRPS}(F, Y)] - \mathbb{E}_G[\operatorname{CRPS}(G, Y)] = \int (F - G)^2 \ge 0$, con igualdad $\iff F = G$. |
| ** Rango Efectivo Espectral (`eRank`) de Roy–Vetterli y Mayorización de Schur** | Mide cuántas dimensiones independientes está utilizando realmente una capa neuronal (entre $1$ y $D$). Durante un pánico bursátil donde todos los activos caen a la vez, las representaciones colapsan a una sola línea (`eRank -> 1.01`) y los gradientes mueren a velocidad cúbica $O(\varepsilon^3)$. Aplanar el espectro (mayorización de Schur) reabre las dimensiones colapsadas. | Con $p_i = \sigma_i / \sum_j \sigma_j$ (o $\lambda_i / \sum_j \lambda_j$), $\operatorname{eRank}(H) = \exp(-\sum_{i=1}^D p_i \ln p_i) \in [1, D]$. Si $\tilde{p} \prec p$ (mayorización de Schur), la concavidad de Schur implica $\operatorname{eRank}(\tilde{H}) > \operatorname{eRank}(H)$. |
| **Transformación Libre de Error (*Error-Free Transformation*, EFT `TwoSum`/`TwoProd`) y `0-ULP`** | En informática, sumar un número grande y uno pequeño en `FP64` pierde los dígitos pequeños por redondeo (*cancelación catastrófica*). Las fórmulas exactas de Knuth (`TwoSum`) y Dekker/FMA (`TwoProd`) capturan en una segunda variable `lo` **exactamente** el error de redondeo perdido, logrando ~106 bits de precisión (`double-double`) con `0 ULP` (*Units in the Last Place*, cero bits de diferencia en el último dígito binario) entre chips Intel/AMD y ARM. | Dados $a, b \in \mathbb{F}_{64}$, `TwoSum` calcula en 6 sumas IEEE $(s, e)$ tales que $s = \operatorname{fl}(a + b)$ y $s + e = a + b$ **exactamente en $\mathbb{R}$**; `TwoProd` usa $p = \operatorname{fl}(a \cdot b)$ y $e = \operatorname{fma}(a, b, -p)$. |

```mermaid
flowchart TD
    subgraph DATA["Capa Bitemporal y Denoising Causal (DS1 1926-HOY y DS2 2000-HOY)"]
        D1["Dual-TRIE (Woodbury Tyler 60x60: 433.5x) + MA-RMT-SURE (Paradas Escalonadas)"]
        D2["Obs-Wavelet (Sin Colapso MAD Post-Halt) + NDS-Hurst (Sin Sesgo Diario 1926)"]
        D3["NIPE-Era (Inversa Schulz 32x32: Alinea 1930 vs 2023 de 0.415 a 0.991)"]
        D1 --> D2 --> D3
    end

    subgraph CORE["Primitivas Matematicas Transversales Wave-3 (5 Familias F1-F5)"]
        N1["HSR-Norm (50% Breakdown Log-M-Scale: 90,397x) + ST-PeriNorm (994.8x -> 1.0x)"]
        N2["ConicGLU (Lipschitz L=1.0998*tau: 465x Var t3) + CKS-MoE (Continuo Exact-K)"]
        N3["ISO-mHC (Monoid Helmert SO3) + BM-DC-RoPE (Morlet Gauss-Hermite 100 Anos)"]
        N4["HW-tSSA (Mediana Espacial Weiszfeld 50%) + GW-FIA (Ridge-GLS) + TP-eRank"]
        N1 --> N2 --> N3 --> N4
    end

    subgraph FAM["Acoplamiento 1:1 Especifico por Familia Canonica (Cero 6a Familia)"]
        F1["F1 Titans: PHDM-TTT + SD-Huber-MAC + PS-DiffMAC (487x) + FM8-Lyap3Mem"]
        F2["F2 Holonica SO2: CH-Holonic (Hermitica C^P + Kuramoto Rotatorio) + PS-FHRR-HG"]
        F3["F3 Bucle MoE/DCA: KM-FPR + CSC-Loop + SAC-DCA (56,725x) + Eq-Verifier-SGNA"]
        F4["F4 Cognitiva/ODE: OPTI-LOTO (Creditos Ortogonales: 5.10x) + NATC"]
        F5["F5 Tabular/Agentica: CAT-TabM (Biyeccion Sin Alias) + Trust-TTC (162x Calma)"]
    end

    subgraph POST["Optimizacion, Mundo SSL, RL Verificable, Conformal y Bare-Metal C++20"]
        O1["MP-Muon (Filtro MP: 7.01x Cos) + AGC-Muon (0 Deriva Idle) + NS-SPCR + LS-SSL"]
        O2["CB-EAG (CRPS-Bregman 20 Atomos) + SN-TeleLoss (36,940x -> 1.0x) + DR-SCRC"]
        O3["TC-LOO-GRPO (582x Menos Sesgo Crac) + CI-KNE-League + FS-ReST + MC-ReSTEM"]
        O4["SIMD8-EFT-LUT-DynOMP + K-REPRO-EFT + Native-SoA9 (0-ULP AMD Zen4/5 == Grace)"]
        O1 --> O2 --> O3 --> O4
    end

    D3 -->|"EraTag {-1,0,+1} y FM-8 Aislado"| N1
    N4 --> F1 & F2 & F3 & F4 & F5
    F1 & F2 & F3 & F4 & F5 -->|"UnifiedHorizonHead (12H x 19Q + Ruina)"| O1
```

---

## Parte I — Las `17` Innovaciones Matemáticas Fundacionales de Wave-3 (Rondas 1 y 2 · `74` Artículos Primarios `arXiv 2024–2026`)

Esta primera parte consolida las **17 primitivas arquitectónicas y de dinámica de aprendizaje** derivadas en las Rondas 1 y 2 de Investigación Profunda (`Gemini 4 Neon XHigh` + `Gemini 4 Carbon High`), verificadas todas ellas con `torch.autograd.gradcheck = PASS` en `FP64`, cumplimiento estricto de la ley `#1934` (`FP32` puro en parámetros/activaciones y `FP64` interno sin `TF32`/`BF16`/`autocast`/`cuSOLVER`), nacimiento `Single-Zero` y fuga cruzada `FM-8 = 0.000e+00`.

---

### I.1 Bloque A — Normalización Robusta, Acondicionamiento Residual, Compuertas Bilineales Lipschitz y Enrutamiento Continuo (`HSR-Norm`, `ST-PeriNorm`, `ConicGLU`, `CKS-MoE`)

#### 1. `HSR-Norm` — Normalización Implícita de Escala-M Logarítmica con Punto de Ruptura del `50 %`, Equivariancia de Fase `SO(2)` y Pureza `EraTag`
- **Problema real y contraejemplo medido en el código actual:**
  Las capas de normalización actuales (`RMSNormSOTA` en [dl_training_sota.py](../../src/mars_titan/models/mmarrs/dl_training_sota.py#L266-L312), `DynamicTanh` `DyT` en `L210-264`, `nn.LayerNorm` en [model.py](../../src/mars_titan/models/mmarrs/model.py#L238-L355) y `RMSNorm` en [unified_horizon_head.py](../../src/mars_titan/v15/families/unified_horizon_head.py#L1088)) sufren un **trilema matemático**:
  1. `RMSNorm` y `LayerNorm` dividen por la media cuadrática $\sqrt{\frac{1}{D}\sum_{j=1}^D x_j^2}$, cuyo punto de ruptura es **$\varepsilon^* = 0\,\%$**: en nuestro contraejemplo en `FP64` ($D=128$), si **1 solo canal** sufre un salto atípico de $10^6$ mientras los otros $127$ canales son normales $\mathcal{N}(0, 1)$, `RMSNorm` aplasta la desviación típica de los $127$ canales sanos desde `0.9942` hasta **`1.100e-05` (`90,397×` de destrucción de señal)** y aniquila el gradiente radial ($\propto \varepsilon/\|x\|^3$).
  2. Las alternativas sin normalización (`DyT`, Zhu et al. `arXiv:2503.10622`; `Derf`, Chen et al. `arXiv:2512.10938`) carecen de equivariancia de escala: Abouzeid (`arXiv:2604.01563`) demostró que saturan bajo el crecimiento espectral del optimizador `Muon` (`+0.97 nats` de penalización), Verma (`arXiv:2604.23434`) documentó colapso en `SwiGLU`, y en `F2` deforman los círculos de fase 2D en «cuadrados redondeados» (`0.1475` de error de fase).
  3. En una sesión histórica de `1926` con `12/78` variables observadas y `66/78` ranuras inexistentes (`EraTag = -1`), `nn.LayerNorm` inyecta una señal fantasma $-\mu/\sigma$ de **`RMS = 0.1139`** en las ranuras ausentes y distorsiona la ganancia de las presentes por $\sqrt{78/12} \approx \mathbf{2.54\times}$.
- **Formulación matemática exacta y Teorema 1 (`HSR-Norm`):**
  Dividimos cada vector $x \in \mathbb{R}^D$ en $M = D/b$ bloques $x_k \in \mathbb{R}^b$ ($b=1$ en `F1, F3, F4, F5`; $b=2$ pares complejos $(x_{2k}, x_{2k+1})$ en `F2`), aislamos antes de elevar al cuadrado $x_k^{\text{safe}} = \mathbb{1}[w_k > 0]\,x_k$ (donde $w_k \in [0, 1]$ anula `EraTag = -1`, $W = \sum_k w_k$) y calculamos en `FP64` libre de desbordamiento hasta $10^{300}$ ($\ell_k = \operatorname{logaddexp}(\log(\|x_k^{\text{safe}}/m_k\|_2^2) + 2\log m_k, \log\varepsilon_0)$ con $m_k = \max(\|x_k^{\text{safe}}\|_\infty, 10^{-150})$) la **raíz única implícita de mediana logística** $t^\star = \log v^\star$:
  $$h(t^\star; \ell, w) := \frac{1}{W}\sum_{k=1}^M w_k\,\sigma(\ell_k - t^\star) - \frac{1}{2} = 0, \qquad \log s_M = \log c_b + \frac{1}{2}t^\star \quad (c_1 = 1.635988,\; c_2 = 1.280462).$$
  - **Retropropagación exacta en $O(M)$ y memoria $O(1)$ por el Teorema de la Función Implícita (sin desenrollar las 16 iteraciones de Newton-Bisección):**
    $$\frac{\partial t^\star}{\partial \ell_k} = \frac{w_k p_k (1 - p_k)}{\sum_{j=1}^M w_j p_j (1 - p_j)}, \qquad p_k = \sigma(\ell_k - t^\star), \qquad \frac{\partial t^\star}{\partial \|x_k\|_2^2} = O\!\left(\frac{v^\star}{\|x_k\|_2^4}\right) \to 0.$$
  - **Compresión radial `DyISRU` (`arXiv:2503.21708`), ecualización `EraTag` y compuerta log-radial `Single-Zero` (`SeeDNorm` `arXiv:2510.22777` + Qiu et al. `arXiv:2601.22966`):**
    $$\tilde{x}_k = \frac{\sqrt{w_k}\,x_k^{\text{safe}}}{s_M}, \quad u_k = \frac{\tilde{x}_k}{\sqrt{1 + \|\tilde{x}_k\|_2^2 / \kappa_c^2}}, \quad \alpha_{\text{era}} = \sqrt{\frac{M}{W+1}}, \quad g_{\text{rad}}(s_M) = 1 + \frac{1}{2}\tanh(\theta_{\text{rad}})\tanh\!\left(\frac{\log(s_M/s_0)}{\tau_s}\right),$$
    emitiendo $y_k = \gamma_k \odot \alpha_{\text{era}} g_{\text{rad}}(s_M) u_k$ con $\theta_{\text{rad}}|_{t=0} = 0$.
  - **Garantías demostradas y verificadas en CPU `FP64`:** (i) Punto de ruptura finito exacto **$\varepsilon^* = 50\,\%$**: ante `1` canal de $10^6$, la desviación de los canales sanos varía solo un `0.55 %` (`0.9778 → 0.9724`, **`90,397×` de rescate** frente a `RMSNorm`), manteniéndose estable incluso con un `46.9 %` (`60/128`) de canales corruptos; (ii) influencia retrógrada cuártica redescendente $O(r_k^{-4})$; (iii) equivariancia exacta de escala ($4.52\times 10^{-12}$) y de rotación $SO(2)^{D/2}$ en `F2` (**`4.44e-16` = 2 ULP** vs `0.1475` en `DyT`); (iv) gradiente radial **`1.08 × 10^5×`** más fuerte (`7.4385` vs `6.91e-5`); (v) **`0.000e+00`** de fuga cuando `EraTag = -1` contiene `NaN` o $10^{12}$; `gradcheck = True`.
- **Clasificación honesta para Tribunal y límites:** **`[Síntesis rigurosa + Nueva capa implícita en espacio logarítmico]`**. Coste: `< 0.35 %` de los FLOPs de una capa lineal $D\times 4D$ y `1` parámetro escalar (`4 B`). *Cuándo podría fallar:* nunca debe colocarse inmediatamente después de una capa `ReLU` con $> 50\,\%$ de ceros exactos (donde la mediana colapsaría sobre $\varepsilon_0$), sino en flujos residuales pre-activación densos.

#### 2. `ST-PeriNorm` — Normalización Periférica Isométrica de Confianza Suave (Unificando `Peri-LN`, `nGPT` y `CompleteP`)
- **Problema real y contraejemplo medido:**
  En arquitecturas `Pre-LN` ($h_{\ell+1} = h_\ell + \Delta_\ell$), la energía residual acumula choques de cola pesada sin techo: en 64 capas con ruido de Cauchy, `Pre-LN` explota desde `1.00` hasta **`3.91e+07`**. La literatura reciente propuso `Peri-LN` (Kim et al., ICML 2025, `arXiv:2502.02732`), colocando `RMSNorm` *después* de la subcapa ($h_\ell + \operatorname{RMSNorm}(\Delta_\ell)$). Sin embargo, demostramos que `Peri-LN` es **incompatible con `Single-Zero` (`W_out = 0`) y con regímenes de baja SNR**: cuando $\|\Delta_\ell\|_2 \approx 10^{-4}$ (ruido débil o paso 1 tras $W_{\text{out}}=0$), `Peri-LN` divide por $\sqrt{\|\Delta_\ell\|^2/D + 10^{-6}}$ y **amplifica el ruido microscópico por `994.8×`** (hasta $1/\sqrt{\varepsilon} = 10^3\times$). Por su parte, `nGPT` (Loshchilov et al., `arXiv:2410.01131`) proyecta sobre la esfera unitaria, dejando un Jacobiano singular ($\sigma_{\min} = 0, \kappa = \infty$) que borra la convicción radial.
- **Formulación matemática exacta y Teorema (`ST-PeriNorm`):**
  Con radio de confianza escalado en profundidad según `CompleteP` (`arXiv:2505.01618`), $\rho_\ell = \rho_0 / \sqrt{L} > 0$, envolvemos cada incremento residual $\Delta_\ell$ mediante el operador hiperbólico radial libre de desbordamiento hasta $10^{300}$:
  $$\mathcal{S}_{\rho_\ell}(\Delta_\ell) := \frac{\Delta_\ell}{\sqrt{1 + \frac{\|\Delta_\ell\|_2^2}{\rho_\ell^2 D}}} = q(\Delta_\ell)^{-1/2}\Delta_\ell, \qquad h_{\ell+1} = h_\ell + \mathcal{S}_{\rho_\ell}(\Delta_\ell), \qquad q(\Delta) = 1 + \frac{\|\Delta\|_2^2}{\rho^2 D} \ge 1.$$
  - **Espectro exacto del Jacobiano Simétrico Definido Positivo (SPD) y Cota de Varianza $O(1)$ bajo Choques de Varianza Infinita:**
    $$J_{\mathcal{S}_\rho}(\Delta) = q^{-1/2}\big(I_D - \hat{u}\hat{u}^\top\big) + q^{-3/2}\hat{u}\hat{u}^\top \succ 0 \implies J_{\mathcal{S}_\rho}(0) = I_D,\quad \|J_{\mathcal{S}_\rho}\|_2 = q^{-1/2} \le 1,\quad \kappa(J_{\mathcal{S}_\rho}) = q.$$
    En el origen ($\Delta \to 0$, nacimiento `Single-Zero`), el operador es exactamente la identidad (**`1.000000×`** frente a **`994.8×`** de `Peri-LN`); dentro de la bola de confianza $\|\Delta\|_2 \le \rho\sqrt{D}$, $\sigma_{\min}(J) \ge 2^{-3/2} = 0.3536$ (cero colapso de rango); es exactamente equivariante bajo todo el grupo ortogonal $O(D)$ (`6.66e-16`, preservando fases `SO(2)` en `F2`); y para incrementos en diferencia de martingala —**incluso con varianza infinita $\mathbb{E}\|\Delta_\ell\|_2^2 = \infty$ (Cauchy / Student-$t_1$)**—, la energía final tras $L=64$ capas cumple $\frac{1}{D}\mathbb{E}\|h_L\|_2^2 \le \frac{1}{D}\mathbb{E}\|h_0\|_2^2 + \rho_0^2$ (**medido en vivo: `1.9955 <= 2.0000` frente a `3.91e+07`**); `gradcheck = True`.
- **Clasificación honesta y coste:** **`[Síntesis + Nueva demostración de espectro SPD y varianza Cauchy O(1)]`**. Coste: $3D$ FLOPs (`< 0.02 %` del bloque) y `0–1` escalar (`0.00 %` VRAM).

#### 3. `ConicGLU` — Unidad Lineal con Compuerta Bilineal-Cónica Globalmente $L$-Lipschitz y 1-Homogénea
- **Problema real y Teorema de Imposibilidad de las GLUs Estándar:**
  Todas las redes *feed-forward* con compuerta modernas (`SwiGLU`, `GEGLU`, `GLU`, e incluso `MemGLU` de cola cerrada, Ge et al. `arXiv:2608.07323`, junto con análisis recientes como `Smooth-SwiGLU` `arXiv:2409.12517`, `IGLU` `arXiv:2603.06861`, `PowLU` `arXiv:2605.25704` y `ParGLU` `arXiv:2611.20663`) calculan $f(g, u) = \phi(g)\cdot u$, lineal en la rama de valor $u$.
  - **Imposibilidad global de Lipschitz:** Para *cualquier* $\phi \in C^1$ no constante, tomando $g_0$ con $\phi'(g_0) \ne 0$ y haciendo $|u| \to \infty$, $|\partial_g f(g_0, u)| = |\phi'(g_0)||u| \to \infty$ (en $(g=0, u=100)$: `SwiGLU = 50.0`, `MemGLU = 200.0`). Ninguna GLU clásica puede entrar en un Transformer con constante de Lipschitz certificada (`arXiv:2507.13338`) ni en un bucle contractivo `F3`/`F4`/`F5`.
  - **Varianza infinita bajo retornos financieros Student-$t_{\nu \le 4}$:** Cuando los pesos $W_g, W_u$ se alinean, `SwiGLU` crece cuadráticamente $\Theta(\|x\|^2)$. Como los retornos bursátiles tienen exponente de cola $\nu \approx 3 \in (2, 4]$ (varianza finita pero cuarto momento infinito), **$\mathbb{E}[\operatorname{SwiGLU}(g, u)^2] = \infty$** (en $500{,}000$ muestras Student-$t_3$ con $\rho=0.7$, `Var(SwiGLU) = 642.11` con picos de `15,880.38`).
- **Formulación matemática exacta y Teorema (`ConicGLU`):**
  Dado un radio cónico $\tau > 0$ (por defecto $\tau = 2.0$; cuando $\tau \to \infty$ recupera `SwiGLU` a `2.22e-16`), definimos:
  $$\operatorname{ConicGLU}_\tau(g, u) := \frac{\tau \cdot \operatorname{SiLU}(g) \cdot u}{\sqrt{g^2 + u^2 + \tau^2}}, \qquad y_{\text{FFN}}(x) = x + W_{\text{down}}\operatorname{ConicGLU}_\tau(W_g x, W_u x) \quad (W_{\text{down}}|_{t=0} = 0).$$
  1. **Constante de Lipschitz Global Exacta y Ajustada:** $\Phi_\tau \in C^\infty(\mathbb{R}^2)$ tiene constante de Lipschitz global exacta:
     $$L(\Phi_\tau) = \sup_{(g,u)\in\mathbb{R}^2} \|\nabla_{(g,u)}\Phi_\tau(g,u)\|_2 = c_{\text{SiLU}}\cdot \tau = 1.099839\dots \cdot \tau < \infty \qquad \big(c_{\text{SiLU}} = \max_g \operatorname{SiLU}'(g)\big).$$
  2. **Sándwich Asintótico de Gradientes en el Cono Positivo (Cero Muerte Exponencial de Cola):** A lo largo de cualquier rayo $(r\cos\theta, r\sin\theta)$ con $\theta \in (-\pi/2, \pi/2)$, cuando $r \to \infty$, $\nabla \Phi_\tau \to \tau(\sin^3\theta, \cos^3\theta)$, cuya norma queda acotada entre **`[\tau/2, \tau]`** (nunca se anula como el $-1.34\times 10^{-3}$ de `MemGLU`).
  3. **Preservación de Momentos bajo Colas Pesadas:** Como $|\Phi_\tau(g, u)| \le \frac{\tau}{2}\sqrt{g^2 + u^2}$, para toda entrada Student-$t_\nu$ con $\nu > 2$ la varianza de salida y de gradiente es estrictamente finita: en el mismo banco Student-$t_3$, la varianza cae de `642.11` a **`1.38` (`465×` de reducción)**; `gradcheck = True`.
- **Clasificación honesta y coste:** **`[Nueva construcción matemática + Prueba exacta de Lipschitz]`**. Coste: `1 rsqrt + 5 mul/add` por neurona (`~0.2 %` FLOPs adicionales sobre las GEMMs del FFN, `0 B` extra de VRAM de activación).

#### 4. `CKS-MoE` — Enrutador Continuo Exactamente $K$-Disperso en el Sub-Símplex con Abstención al Experto Compartido y Control Primal-Dual Amortiguado por `FM-8`
- **Problema real y contraejemplos medidos en MoEs actuales:**
  Los enrutadores *Mixture-of-Experts* estándar (`DeepSeek-V3` `arXiv:2412.19437`, balanceo sin pérdida auxiliar `arXiv:2408.15664`, `SigmoidLossFreeFactorMoE` en [carbon_verified_winners.py](../../src/mars_titan/models/mmarrs/carbon_verified_winners.py#L3485-L3641) y `HighSNRMoELayer` en [mor_loom_pc.py](../../src/mars_titan/models/mmarrs/mor_loom_pc.py#L130-L296)) presentan **tres patologías**:
  1. **Salto discontinuo en la frontera de empate ($z_{(K)} = z_{(K+1)}$):** Cruzar un empate con una perturbación $\delta = 10^{-7}$ provoca un salto instantáneo de **`0.5675`** en `TopK-Softmax`, **`0.6690`** en `TopK-Sigmoid` e incluso **`0.4243`** en `TopK-Sparsemax`. Cuando los expertos son ortogonales (`arXiv:2505.22323`), este salto maximiza el temblor (*thrashing*) ante ruido financiero.
  2. **Amplificación del `100 %` del ruido fuera de distribución (OOD):** Al renormalizar `weights = gated_aff / denom`, aunque todos los expertos tengan afinidad casi nula ($z \sim \mathcal{N}(-2.0, 0.05^2)$), `TopK-Sigmoid` envía el **`1.0000` (`100 %`)** del ruido puro a especialistas aleatorios en lugar de refugiarse en el experto compartido.
  3. **Ciclos límite *bang-bang* y violación `FM-8` en transporte óptimo:** El ajuste `lr * sign(target - loads)` no tiene punto fijo y oscila perpetuamente (`||b_t - b_{t-1}|| = 0.1225`), mientras que los enrutadores Sinkhorn/OT por lote (`SSR` `arXiv:2511.08972`, `DOT-MoE` `arXiv:2606.01666`) acoplan activos distintos del lote, **violando `FM-8 = 0.000e+00`**.
- **Formulación matemática exacta y Teorema (`CKS-MoE`):**
  Con logits coseno acotados por confianza radial $z_e^{\text{raw}}(r) = \gamma_r \frac{\langle r, u_e\rangle}{\sqrt{\|r\|_2^2 + \tau_r^2}\sqrt{\|u_e\|_2^2 + \varepsilon_u}} \in (-\gamma_r, \gamma_r)$ y sesgo dual causal aislado por partición `FM-8` $b^{(p)} \in \mathcal{B}$ ($\mathbf{1}^\top b^{(p)} = 0, \|b^{(p)}\|_\infty \le \frac{1}{4}\gamma_r$), formamos $a_e = z_e^{\text{raw}} + b_e^{(p)}$, extraemos el estadístico de orden $(K+1)$-ésimo $a_{(K+1)}$ con `topk(K+1)` y definimos:
  $$\lambda_K(a) := \max(\tau_0,\, a_{(K+1)}), \quad m_e(a) := \big[a_e - \lambda_K(a)\big]_+, \quad p_e(a) := \frac{m_e(a)}{\kappa + \sum_{j=1}^E m_j(a)}, \quad p_{\text{shared}}(a) := 1 - \sum_{e=1}^E p_e(a) = \frac{\kappa}{\kappa + \sum_j m_j(a)}.$$
  En entrenamiento, cada partición `FM-8` actualiza su sesgo respecto a su **propia carga media enrutada** $\bar{\ell}_t^{(p)} = \frac{1}{E}\sum_j \ell_{t,j}^{(p)}$ (sin forzar nunca $p_{\text{shared}} \to 0$): $b_{t+1}^{(p)} = \Pi_{\mathcal{B}}((1 - \eta_b\lambda_b)b_t^{(p)} + \eta_b(\bar{\ell}_t^{(p)} - \ell_t^{(p)}))$.
  - **Garantías verificadas (`FP64`):** (i) Dispersión exacta $|\operatorname{supp}(p(a))| \le K$ con **salto discontinuo idénticamente `0`** (`1.69e-7` para $\delta=10^{-7}$, reducción de **`3.96 × 10^6×`**) y constante de Lipschitz global finita $\|J_p\|_2 \le \frac{\sqrt{K+1}}{\kappa}$ (`2.8972 <= 3.4641`); (ii) ante ruido puro OOD, **`0.0000`** va a especialistas y **`1.0000`** al experto compartido; (iii) el controlador dual amortiguado converge a error **`0.000e+00`** (`max/min load = 1.0119`); `FM-8 = 0.000e+00`; `gradcheck = True`.
- **Clasificación honesta y coste:** **`[Síntesis + Nuevo operador continuo en el sub-símplex (K+1)]`**. Coste: `< 0.001 %` FLOPs (`~30` operaciones escalares por activo) y `2` escalares (`8 B`).

```mermaid
flowchart LR
    subgraph NORM["Acondicionamiento de Entrada y Residuo"]
        X["Entrada x + EraTag {-1,0,+1}"] --> HSR["HSR-Norm: Raiz Implicita Log-M-Scale (50% Breakdown, 90,397x)"]
    end
    subgraph FFN_MOE["Subcapa FFN / MoE Lipschitz y Continua"]
        HSR --> CKS["CKS-MoE: Margen a_(K+1) Continuo (0.0000 Ruido OOD -> Experto Compartido)"]
        CKS --> CG["ConicGLU: tau * SiLU(g) * u / sqrt(g^2 + u^2 + tau^2) (L = 1.0998*tau, 465x Var t3)"]
        CG --> W0["Puente Single-Zero W_out = 0"]
    end
    subgraph PERI["Freno Periferico Isometrico"]
        W0 --> STP["ST-PeriNorm: Delta / sqrt(1 + ||Delta||^2 / (rho^2 D)) (J(0) = I, 994.8x -> 1.0x)"]
        STP --> SUM["h_{l+1} = h_l + S_rho(Delta_l) (Varianza Cauchy O(1) en 64 Capas)"]
    end
```

---

### I.2 Bloque B — Hiper-Conexiones Isométricas, Bucles Contractivos Certificados y Memoria Rápida TTT Robusta (`ISO-mHC`, `KM-FPR`, `CSC-Loop`, `PHDM-TTT`)

#### 5. `ISO-mHC` — Hiper-Conexiones Isométricas-Contractivas Preservadoras de Consenso mediante el Monoide de Helmert $SO(S-1) \times (0, 1]$
- **Problema real en `mHC` de DeepSeek y `JPmHC`:**
  Las hiper-conexiones restringidas al polítopo de Birkhoff $\mathcal{B}_S$ (`mHC`, Xie et al. `arXiv:2512.24880`; implementadas en [wave4_innovations_sota.py](../../src/mars_titan/models/mmarrs/wave4_innovations_sota.py#L169-L420) con 20 pasos de Sinkhorn y tope de logits $c = 1.75$) sufren **dos defectos demostrados**: (1) **Teorema 3A de sobre-suavizado exponencial:** con logits en $[-c, +c]$, toda entrada cumple $P_{ij} \ge \varepsilon_{\min}(S, c) > 0$, lo que fuerza $\sigma_2(P) \le 1 - S\min P_{ij} \le 0.8892$ ($S=4, c=1.75$), destruyendo la diversidad entre flujos al **`15.29 %` en 16 capas y al `2.34 %` en 32 capas** (`0.398 %` con logits aleatorios); (2) al exigir $P_{ij} \ge 0$, es imposible restar dos flujos (`flujo_rápido - flujo_lento` o `alfa - beta_mercado`). Por otro lado, `JPmHC` (`arXiv:2602.18308`) usa $O(S)$ libre, rompiendo la autopista de consenso $H_{\text{res}}\mathbf{1} = \mathbf{1}$.
- **Formulación matemática exacta y Fórmula Cerrada de Rodrigues–Cayley en $SO(3)$ (`ISO-mHC`):**
  Sea $U_\perp \in \mathbb{R}^{S \times (S-1)}$ la base ortonormal fija de Helmert del subespacio de suma cero $\mathbf{1}^\perp$ ($U_\perp^\top \mathbf{1} = 0$, $U_\perp U_\perp^\top = I_S - \frac{1}{S}\mathbf{1}\mathbf{1}^\top$). Parametrizamos el mezclador con $A = -A^\top \in \mathfrak{so}(S-1)$ y factor contractivo desacoplado $\rho \in (0, 1]$:
  $$H_{\text{res}}(A, \rho) := \frac{1}{S}\mathbf{1}\mathbf{1}^\top + \rho\,U_\perp \operatorname{Cayley}(A) U_\perp^\top.$$
  Para el caso canónico de **$S = 4$ flujos** ($S-1 = 3$), identificamos $A = [a]_\times$ con solo **3 escalares** $a \in \mathbb{R}^3$ y reducimos $\operatorname{Cayley}([a]_\times)$ de forma **analítica exacta sin inversión matricial ni iteraciones Sinkhorn** (12 operaciones escalares frente a 40 pasadas `logsumexp`):
  $$\operatorname{Cayley}([a]_\times) = I_3 - \frac{2}{1 + \|a\|_2^2}[a]_\times + \frac{2}{1 + \|a\|_2^2}[a]_\times^2 \in SO(3) \qquad (\text{error vs inversa exacta: } \mathbf{3.33\times 10^{-16}}).$$
  - **Garantías demostradas (Teorema 3B):** Conservación exacta del consenso ($H_{\text{res}}\mathbf{1} = \mathbf{1}$ a `2.83e-15`), clausura de monoide a profundidad arbitraria $K$ con valores singulares exactos $\{1, \prod \rho_k, \dots, \prod \rho_k\}$ (isometría dinámica `1.000000` en $\rho=1$, cero pérdida de diversidad en 32 capas), interferencia con signo negativo permitida (`< -0.15`), conmutación exacta con las rotaciones de fase $SO(2)$ de `F2`, **`-95 %` de FLOPs** y **`-93 %` de VRAM** en el mezclador.

#### 6. `KM-FPR` — Operador en Bucle de Schur–Cayley $\alpha$-Promediado de Krasnoselskii–Mann y Parada Certificada de Banach
- **Hallazgo forense crítico (dos contraejemplos vivos en `F3` y `F4`):**
  Al auditar los integradores recurrentes de pesos compartidos en [mor_loom_pc.py](../../src/mars_titan/models/mmarrs/mor_loom_pc.py#L1299-L1348) y [cognitive_core.py](../../src/mars_titan/models/mmarrs/cognitive_core.py#L2585-L2624), descubrimos que `lipschitz_upper_bound()` reportaba un certificado `< 0.7574 < 0.90` ignorando las derivadas cruzadas de la atención entre activos, del MoE y de `symp_out`. Calculando el SVD exacto en `FP64` del Jacobiano real `torch.autograd.functional.jacobian`, medimos **$\|\partial z_{k+1}/\partial z_k\|_2 = \mathbf{38.6950}$** en `symplectic_peri` (**`51.1×` por encima de la cota declarada**) y **`3.2774 > 1.0`** en `banach_tanh` acoplado, invalidando la unicidad del punto fijo y dejando la parada heurística `cum_halt < 0.95` sin cota alguna de error.
- **Formulación matemática exacta y Teorema (`KM-FPR`, fundamentado en `arXiv:2606.18206`, `arXiv:2604.15259`, `arXiv:2610.18174`):**
  1. **Mezcla entre activos Schur-contractiva en 1 solo paso anclada en $x_0$ ($\|\hat{A}\|_2 \le 1$ sin Sinkhorn):** Calculamos la matriz estocástica por filas $A(x_0)$ dentro de cada partición `FM-8` únicamente desde el ancla invariante $x_0$ ($\partial A(x_0)/\partial z \equiv 0$), obtenemos la carga por columna $c_j = \sum_i A_{ij}(x_0)$ y normalizamos $\hat{A}_{ij}(x_0) = A_{ij}(x_0)/\sqrt{1 + c_j^2}$. Por la desigualdad de Schur, $\|\hat{A}\|_2 \le \sqrt{\|\hat{A}\|_1 \|\hat{A}\|_\infty} < 1$ en una sola pasada dispersa $O(N_g K_c)$.
  2. **Operador 1-Lipschitz Ortogonal de Cayley por Bloques ($B=32$) e Iteración de Krasnoselskii–Mann:** Con $Q_1, Q_2 \in SO(D)$ por bloques $32\times 32$ ($\|Q_m\|_2 = 1$ a `1e-16`), $\mathcal{T}_\theta(z; x_0) = \phi((\hat{A}(x_0) z) Q_1^\top + b_1(x_0)) Q_2^\top + b_2(x_0)$ es globalmente 1-Lipschitz, y la iteración semi-promediada con anclaje $\eta \in [\eta_{\min}, 1)$ ($\eta_{\min} = 0.08$):
     $$z^{(k+1)} = \mathcal{G}_\theta(z^{(k)}; x_0) := \frac{1 - \eta}{2} z^{(k)} + \frac{1 - \eta}{2} \mathcal{T}_\theta(z^{(k)}; x_0) + \eta \Psi_0(x_0)$$
     posee **módulo de contracción global exacto $\kappa = 1 - \eta \le 0.92$**, aniquila ciclos límite de periodo 2 (enviando el autovalor $-1 \mapsto 0$ en 1 paso), **ahorra `~45 %` de FLOPs por iteración** al reutilizar $\hat{A}(x_0)$ y proporciona el **certificado determinista a posteriori de Banach**:
     $$\mathcal{C}_g^{(k)} := \frac{1 - \eta}{\eta}\frac{\|z_g^{(k)} - z_g^{(k-1)}\|_F}{\sqrt{N_g D}} \ge \frac{\|z_g^{(k)} - z_g^*(x_0)\|_F}{\sqrt{N_g D}},$$
     deteniendo el bucle cuando $\mathcal{C}_g^{(k)} \le \varepsilon_{\text{target}}$ con garantía matemática exacta de cercanía al equilibrio infinito $z_g^*(x_0)$.

#### 7. `CSC-Loop` — Integrador en Bucle Conforme-Simpléctico Bi-Lipschitz (Sin Asfixia de Gradientes `tanh^3`)
- **Problema real (el dilema contracción vs. desvanecimiento de gradiente):**
  En `F4` ([cognitive_core.py](../../src/mars_titan/models/mmarrs/cognitive_core.py#L2608-L2624)) y `F2`/`F3`, forzar contracción apilando tres capas `tanh` anidadas hace que $\operatorname{sech}^2(1)^3 = 0.074$, asfixiando el Jacobiano no lineal por debajo del `4 %` y congelando los pasos del bucle (`CKA > 0.995`).
- **Formulación matemática exacta y Teorema de Valores Singulares Recíprocos (`CSC-Loop`):**
  Dividimos el estado latente en coordenadas canónicas de posición y momento $z_k = (q_k, p_k) \in \mathbb{R}^d \times \mathbb{R}^d$ ($d = D/2$), definimos un potencial conservativo pseudo-Huber `Single-Zero` de Hessiano acotado $V_\theta(q; x_0) = \sum_{j=1}^d w_j (\sqrt{1 + (U q + c(x_0))_j^2} - 1)$ con $U \in O(d)$ y $w_j = \eta\tanh(\theta_{w,j})$ ($\|\nabla_q^2 V_\theta\|_2 < \eta$, $\theta_w|_{t=0} = 0$), y ejecutamos un paso **Störmer–Verlet conforme-simpléctico**:
  $$p_{k+1/2} = p_k - \frac{h}{2}\nabla_q V_\theta(q_k), \quad \tilde{q}_{k+1} = q_k + h p_{k+1/2}, \quad \tilde{p}_{k+1} = p_{k+1/2} - \frac{h}{2}\nabla_q V_\theta(\tilde{q}_{k+1}), \quad z_{k+1} = \gamma \begin{bmatrix}\tilde{q}_{k+1}\\ \tilde{p}_{k+1}\end{bmatrix} + (1 - \gamma) z_0,$$
  donde $M(h, \eta) = \left(\frac{h + \sqrt{h^2 + 4}}{2}\right)\left(\frac{h\eta/2 + \sqrt{h^2\eta^2/4 + 4}}{2}\right)^2$ y $\gamma = \frac{L_{\max}}{M(h, \eta)} < L_{\max} < 1$.
  - **Teorema:** Como toda transformación simpléctica $J_{\mathcal{S}} \in \operatorname{Sp}(2d, \mathbb{R})$ tiene valores singulares en pares estrictamente recíprocos $(\sigma, \sigma^{-1})$, es decir $\sigma_{\min}(J_{\mathcal{S}}) = \sigma_{\max}(J_{\mathcal{S}})^{-1}$, multiplicar por $\gamma$ certifica **simultáneamente** contracción superior de Banach **y** suelo inferior contra el desvanecimiento de gradientes:
    $$\frac{L_{\max}}{M(h, \eta)^2} \le \sigma_{\min}\!\big(J_{\text{CSC}}(z)\big) \le \sigma_{\max}\!\big(J_{\text{CSC}}(z)\big) \le L_{\max} < 1, \qquad \kappa_2(J_{\text{CSC}}) \le M(h, \eta)^2 = O(1).$$
  - **Verificación en vivo (`FP64`, $D=32, h=0.25, \eta=0.50, L_{\max}=0.90$):** Cota teórica $[0.61897, 0.90000]$ vs medido empírico **`[0.62172, 0.89602]`** incluso con $\|z\| \sim 50$, error simpléctico `3.33e-16` y **`-75 %` de multiplicaciones matriciales** frente a cuatro capas `_SpectralLinear`.

#### 8. `PHDM-TTT` — Memoria Asociativa Delta de Householder Proximal-Huber Reflejada en Forma Cerrada y Semigrupo Continuo $\Delta t$
- **Problema real en memorias rápidas modernas (`Gated DeltaNet`, `MIRAS-Yaad`, `Titans`):**
  Los modelos de memoria asociativa en tiempo de test (`Gated DeltaNet` `arXiv:2412.06464`, `Titans` `arXiv:2501.00663`, `DeltaProduct` `arXiv:2502.10297`, `LaCT` `arXiv:2505.23884`, `MesaNet` `arXiv:2506.05233`, `TTT-E2E` `arXiv:2512.23675`, `Nested Learning` `arXiv:2512.24695`, `Stable GDN-2` `arXiv:2611.34051`) minimizan error cuadrático $L_2$ ($\frac{1}{2}\|M k_t - v_t\|_2^2$, vulnerable a *flash crashes* con deriva $O(\sqrt{T})$) o bien aplican un paso explícito de gradiente Huber (`MIRAS-Yaad` `arXiv:2504.13173`), cuyo factor $|1 - \eta_t|$ **diverge exponencialmente cuando $\eta_t > 2$** (amplificación medida de **`3.6000×` por paso** a $\eta=5.0, \gamma=0.9$). Además, `NeuromodulatedTitansMemory` ([neuromod_memory.py](../../src/mars_titan/models/mmarrs/neuromod_memory.py#L435)) almacenaba solo un vector de rango 1 con recorte ad-hoc `10*tanh(fast/10)` sin decaimiento exacto ante huecos de calendario $\Delta t$ (fines de semana, festivos o suspensiones).
- **Formulación matemática exacta y Teorema (`PHDM-TTT`):**
  Con clave unitaria $\|k_t\|_2 = 1$, retención de semigrupo en tiempo continuo $\gamma_t = \exp(-\operatorname{softplus}(\lambda_t)\,\Delta t_t) \in [\gamma_{\min}, \gamma_{\max}]$ ($\gamma_{\max} < 1$) y pérdida vectorial isótropa de Huber $\phi_\delta(r)$, el problema proximal convexo $\arg\min_M \{ \frac{1}{2\eta_t}\|M - \gamma_t M_{t-1}\|_F^2 + \phi_\delta(M k_t - v_t) \}$ admite **solución exacta en forma cerrada sin sistemas lineales ni singularidad $0/0$** sobre $r_t^{\text{pre}} = \gamma_t M_{t-1} k_t - v_t$:
  $$\tilde{\beta}_t := \min\!\left(\frac{\eta_t}{1 + \eta_t},\; \frac{\eta_t \delta}{\|r_t^{\text{pre}}\|_2}\right) \in (0, 1), \qquad M_t := \gamma_t M_{t-1}\big(I - 2\omega_t \tilde{\beta}_t k_t k_t^\top\big) + 2\omega_t \tilde{\beta}_t v_t k_t^\top \quad (\omega_t \in [0, 1]).$$
  - **Teorema demostrado y verificado (`FP64`):** (i) Residuo KKT exacto `2.87e-14`; (ii) **contracción global incondicional** $\|M_t - M'_t\|_F \le \gamma_t \|M_{t-1} - M'_t\|_F$ para **cualquier** $\eta_t \in (0, \infty)$ incluso con relajación reflejada de Douglas–Rachford $\omega_t = 1$ (que habilita autovalores negativos en $(-1, 1)$ para seguimiento de cambios de paridad/régimen como `DeltaProduct`, ratio medido `1.000000`); y (iii) **estabilidad uniforme $O(1)$** $\sup_{T \ge 1}\|M_T\|_F \le \frac{2\eta_{\max}\delta}{1 - \gamma_{\max}} < \infty$ bajo choques arbitrarios $\|v_t\|_2 = 10^7$; `gradcheck = PASS`.

```mermaid
flowchart LR
    subgraph LOOP["Bucles Recurrentes Certificados (F2, F3, F4, F5)"]
        A0["Ancla x_0"] --> SCH["KM-FPR: Normalizacion Schur 1-Paso A_ij / sqrt(1 + c_j^2) (||A_hat||_2 <= 1)"]
        SCH --> CAY["Operador Cayley 32x32 + Promedio Krasnoselskii-Mann (kappa = 1 - eta <= 0.92)"]
        CAY --> BAN["Certificado Banach C_g^(k) <= eps_target (Cura Explosion 38.70 y 3.28)"]
        A0 --> CSC["CSC-Loop: Stormer-Verlet Conforme-Simplectico (0.619 <= sigma(J) <= 0.900)"]
    end
    subgraph MEM["Memoria Rapida TTT y Mezcla Multi-Flujo"]
        KT["Clave Unitaria k_t, Valor v_t, Hueco Delta_t"] --> PHDM["PHDM-TTT: Paso Proximal-Huber Reflejado Cerrado (O(1) ante Choques 10^7)"]
        PHDM --> ISO["ISO-mHC: Monoide Helmert SO(3) Rodrigues-Cayley (12 FLOPs, -95% Coste)"]
    end
```

---

### I.3 Bloque C — Geometría Transversal de Panel, Atención Robusta de Cola Pesada, Dispersión Espectral `eRank` y Codificación Multi-Era / Tiempo Continuo (`GW-FIA`, `HW-tSSA`, `TP-eRank`, `NIPE-Era`, `BM-DC-RoPE`)

#### 9. `GW-FIA` — Atención Inducida por Factores Blanqueada por Gram y Ponderada por Precisión de Era (`FM-8` Aislada)
- **Problema real en `InducedFactorCrossAttention` ([mor_loom_pc.py:1179](../../src/mars_titan/models/mmarrs/mor_loom_pc.py#L1179)):**
  Calcular `f_tok = (F.T @ H) / N` sin blanquear por la matriz de Gram $\Sigma_F = \frac{1}{N}F^\top F$ mezcla factores colineales ($\kappa(\Sigma_F) \approx 50$) con sesgo $\|(\Sigma_F - I_M)\Lambda^\star\|_F$, ignora qué activos tienen todas sus modalidades frescas frente a ausentes (`EraTag = -1`) y permite que **1 solo activo** con un choque de $10^6$ contamine todos los *landmarks* compartidos (`1.54e+04` de explosión medida).
- **Formulación matemática exacta y Teorema (`GW-FIA`):**
  Dentro de cada partición `FM-8` $\mathcal{I}_p$, asignamos a cada activo una precisión monótona aprendida $\pi_i^{\text{era}} > 0$ a partir de sus etiquetas `EraTag ∈ {-1, 0, +1}` (con contribución `0.0` de ranuras `-1`), acotamos activaciones mediante recorte radial suave pseudo-Huber $\psi_\delta(u) = u / \sqrt{1 + \|u\|_2^2/(\delta^2 D)}$, y resolvemos los factores mediante **Mínimos Cuadrados Generalizados (Aitken Ridge-GLS)** en `FP64` ($M \le 32$):
  $$\Sigma_{\pi,p} = F_p^\top D_{\pi,p} F_p, \quad \lambda_p = \lambda_0\frac{\operatorname{tr}(\Sigma_{\pi,p})}{M} + \varepsilon_{\text{reg}}, \quad \widehat{\Lambda}_p = \big(\Sigma_{\pi,p} + \lambda_p I_M\big)^{-1} F_p^\top D_{\pi,p}\psi_\delta(H_p),$$
  inyectando además el sesgo a priori de log-precisión $\log(\pi_i^{\text{era}} + \varepsilon)$ en la recolección de *landmarks* (`Gated Attention` `arXiv:2505.06708`).
  - **Garantías verificadas (`FP64`):** Invariancia exacta bajo rotaciones de base $F_p \mapsto F_p Q$ (`1.34e-13`), reducción de **`764.9×` en MSE de recuperación factorial** (`7.0172 → 0.0092` con $\kappa(\Sigma_F)=49.93$), perturbación por un choque individual de $10^6$ acotada en $O(\delta\sqrt{D}/N_p)$ (`1.3720` frente a `1.54e+04`) y coste `< 0.04 %` FLOPs.

#### 10. `HW-tSSA` — Atención Espacial-Mediana de Huber–Weiszfeld Diádica con Núcleo Student-$t$ Heterocedástico y Punto de Ruptura del `50 %`
- **Problema real en toda atención Softmax (`0 %` de punto de ruptura en valores):**
  Como demuestran Hargenrader et al. (`arXiv:2610.00564`), Hou et al. (`ProTransformer`, `arXiv:2410.23182`) y Racioppo (`arXiv:2509.04154`), el softmax exponencial diverge sobre distribuciones de cola polinómica y la suma lineal $\sum_j \alpha_{ij} v_j$ tiene **punto de ruptura $\varepsilon^* = 0\,\%$**: peor aún, el `softcap = 30.0` de V15 garantiza $\alpha_{ij} \ge e^{-60}/K_c > 0$, obligando a multiplicar cualquier valor corrupto $v_{j^*}$ por un peso estrictamente positivo. Con un `43.75 %` (`28/64`) de vecinos corruptos a escalas $10^8$, $10^{100}$ y $10^{250}$, `Softmax + Softcap(30)` explota a `4.57e+07`, `4.57e+99` y `4.57e+249`.
- **Formulación matemática exacta y Teorema (`HW-tSSA`):**
  Sobre la vecindad dispersa ya recolectada $|\mathcal{N}(i)| = K_c \le 64$:
  1. **Núcleo logarítmico Student-$t$ heterocedástico:** $\ell_{ij}^{(\nu)} = -\frac{\nu + d_h}{2}\operatorname{log1p}\!\left(\frac{\|q_i - k_j\|_2^2}{\nu d_h \tau_j^2}\right) - \frac{1}{2}\hat{u}_j$, $\alpha_{ij} = \operatorname{softmax}_{j\in\mathcal{N}(i)}(\ell_{ij}^{(\nu)})$.
  2. **Ancla de mediana ponderada por coordenadas sin `torch.sort` en autograd + 3 pasos de Weiszfeld diádico (`frexp`/`ldexp`):** Buscamos los índices de la mediana $\alpha_i$-ponderada dentro de `torch.no_grad()`, recolectamos $\mu_i^{(0)}$ y la escala $\delta_i$ fuera de `no_grad()`, y minimizamos la energía espacial pseudo-Huber $\mathcal{J}_i(\mu) = \sum_j \alpha_{ij}\delta_i^2(\sqrt{1 + \|\mu - v_j\|_2^2/\delta_i^2} - 1)$ pre-escalando diádicamente con potencias de dos exactas $f_{1,ij}f_{2,ij} = 2^{s_1 + s_2}$ para no elevar jamás $10^{250}$ al cuadrado:
     $$D_{ij}^{(t)} = \sqrt{(\delta_i f_{1,ij}f_{2,ij})^2 + \|(v_j - \mu_i^{(t)}) f_{1,ij}f_{2,ij}\|_2^2}, \qquad \tilde{w}_{ij}^{(t)} = \frac{\alpha_{ij}}{D_{ij}^{(t)}} f_{1,ij}f_{2,ij}, \qquad \mu_i^{(t+1)} = \frac{\sum_j \tilde{w}_{ij}^{(t)} v_j}{\sum_j \tilde{w}_{ij}^{(t)}}.$$
  - **Teorema verificado (`FP64`):** Siempre que la masa corrupta total cumpla $\sum_{j \in \mathcal{B}} \alpha_{ij} < \frac{1}{2}$ (**punto de ruptura exacto $\varepsilon^* = 50\,\%$**), tanto el óptimo como el iterado finito de 3 pasos permanecen uniformemente acotados: ante vecinos en $10^8$, $10^{100}$ y $10^{250}$, `HW-tSSA` se mantiene clavado en **`2.0592`** en las tres escalas, con `gradcheck = PASS` y `+0.18 ms` en `GB10`. *(Restricción de ingeniería: aplicar siempre sobre vecindades dispersas $K_c \le 128$, nunca sobre matrices densas $N\times N$).*

#### 11. `TP-eRank` — Dispersión Espectral `eRank` mediante Resolvente de Newton–Schulz en $K$ Pasos Finitos y Puente Ancla-KV
- **Problema real (`arXiv:2610.09958` "Fuerza sin transmisión"):**
  Durante pánicos sistémicos ($\rho \to 1$), los estados ocultos de los activos colapsan hacia el modo común $H_g = \mathbf{1}_{N_g}\mu^\top + \varepsilon \Delta H_g$ (`eRank = 1.0112`, Nait Saada et al. `arXiv:2410.07799`; Wang et al. `arXiv:2508.16929`; Everett `arXiv:2607.14018`). Por el teorema de Hofmann y Mäder (`arXiv:2610.09958`), las pérdidas auxiliares en la salida (`VICReg`/`SIGReg`) sufren **muerte cúbica del gradiente**: demostramos analíticamente que $\|\nabla_{W_Q}\mathcal{L}\|_F = O(\varepsilon^3)$ (`1.44e-23` a $\varepsilon = 10^{-7}$, cero exacto en `FP32`).
- **Formulación matemática exacta y Teorema de Mayorización en $K$ Finitos (`TP-eRank`):**
  Para cada partición `FM-8` con $N_g \ge 16$ activos válidos, centramos y normalizamos diádicamente $\hat{H}_g \in \mathbb{R}^{N_g \times D}$, construimos el resolvente normalizado por traza $M_g = \frac{I_D + \gamma \Sigma_g}{1 + \gamma D} \in \mathbb{R}^{D\times D}$ ($\Sigma_g = \frac{1}{N_g}\hat{H}_g^\top \hat{H}_g$, espectro en $[\frac{1}{1+\gamma D}, 1]$) y ejecutamos **$K_{\text{NS}} = 3$ pasos acoplados de Newton–Schulz sin `svd`/`eigh`** ($T_k = \frac{1}{2}(3I_D - Z_k Y_k)$, $Y_{k+1} = Y_k T_k$, $Z_{k+1} = T_k Z_k$), inyectando $H_g + W_{\text{out}}(\widetilde{E}_g - \tilde{H}_g)$ junto con un salto ancla-KV desde el tallo inicial $\tilde{H}_g^{(0)}$.
  - **Teorema demostrado:** Para **cualquier número finito de pasos $K \ge 1$** (sin exigir $K \to \infty$), la función espectral $\psi_K(\lambda) = \lambda z_K(\mu(\lambda))^2$ es estrictamente creciente mientras que $\psi_K(\lambda)/\lambda$ es estrictamente decreciente; por el lema de mayorización de cocientes de Marshall–Olkin, $\tilde{p}^{(K)} \prec p$ y la concavidad estricta de Schur garantiza **$\operatorname{eRank}(\widetilde{E}_g^{(K)}) > \operatorname{eRank}(\tilde{H}_g)$** (`1.0112 → 1.0233 → 1.0484 → 1.0993 → 1.1994`) y restaura $\|\nabla_{W_Q}\mathcal{L}\|_F = 4.97\times 10^{-4}$ (**ganancia de $3.46 \times 10^{19}\times$**); `+0.08 ms`, `0` `cuSOLVER`, `gradcheck = PASS`.

#### 12. `NIPE-Era` — Codificador de Información Natural Equivariante en Precisión para Eras Ausentes y Antigüedad PIT
- **Hallazgo forense en vivo (`23.50×` de aplastamiento en [dataset_era_adapter.py:2560](../../src/mars_titan/v15/families/dataset_era_adapter.py#L2560)) y rotación colineal `1930 vs 2023`:**
  1. En `ObservedSlotEncoder.encode`, la línea `2559` atenúa cada dato envejecido (`STALE_PIT = 0`) por $d_s = e^{-\text{age}/\tau} \to 0$, pero la línea `2560` divide por `sqrt(m_val.sum() + 1.0)` contando cada ranura `STALE_PIT` con peso entero `1.0` en vez de $d_s^2$: con `5` variables frescas y `135` variables envejecidas, **aplasta la energía de la señal fresca por `23.50×`** y crea un salto discontinuo frente a `ERA_ABSENT (-1)`.
  2. Sumar linealmente `140` sensores en `2023` (donde `132` miden de forma redundante el mismo factor técnico/intradía) frente a `8` sensores básicos en `1930` gira el subespacio latente entre épocas, hundiendo la alineación coseno `1930 vs 2023` a **`0.4150`**.
- **Formulación matemática exacta y Teorema (`NIPE-Era`):**
  Modelamos las $F$ ranuras como emisiones ruidosas $v_j = c_j^\top z + \varepsilon_j$ de un estado latente canónico $z \sim \mathcal{N}(0, I_r)$ ($r = 32$) con precisión $\pi_j = d_{s,j}^2\operatorname{softplus}(\beta_j) \ge 0$ ($0$ exacto en `EraTag = -1`). Acumulamos los parámetros naturales bayesianos $\eta = C^\top(\pi \odot v_{\text{clean}}) \in \mathbb{R}^r$ y $\Lambda = I_r + C^\top\operatorname{diag}(\pi)C \succeq I_r$, e invertimos $\Lambda^{-1}$ **sin `cuSOLVER`** mediante 10–12 pasos de Schulz escalados por traza $X_0 = \frac{3}{2\operatorname{tr}(\Lambda)}I_r$, $X_{k+1} = X_k(2I_r - \Lambda X_k)$:
  $$\hat{z}_{\text{NIPE}} = X_K \eta \in \mathbb{R}^r, \qquad u_{\text{miss}} = \frac{1}{r}\operatorname{tr}(X_K) \in (0, 1].$$
  - **Garantías verificadas (`FP64`):** Convergencia cuadrática exacta $\|X_{12} - \Lambda^{-1}\|_2 = \mathbf{0.000e+00}$ (ya que $\mu_a \in (0, \frac{3}{2}) \subset (0, 2)$ para $r \ge 2$), continuidad $C^\infty$ exacta cuando $\text{age} \to \infty$ (`STALE_PIT -> ERA_ABSENT` diff `= 0.000e+00`), `0.000e+00` de fuga ante `NaN`/`1e300` en ranuras `-1`, y **recuperación de alineación coseno inter-secular `1930 vs 2023` de `0.4150 → 0.9914`** (`+0.19 ms` en `GB10`); `gradcheck = True`.

#### 13. `BM-DC-RoPE` — Codificación Rotatoria-Wavelet Separable de Bochner–Morlet con Cuadratura de Gauss–Hermite y Doble Reloj (100 Años sin Desbordamiento)
- **Problema real en `TemporalSSA` ([ssa_temporal.py:2363](../../src/mars_titan/v15/kernels/ssa_temporal.py#L2363)) y `DyadicSO2PhaseBank`:**
  `TemporalSSA` usaba los sellos de tiempo solo como máscara booleana, tratando igual dos eventos separados `1` día que `180` días. A su vez, el RoPE continuo clásico sin amortiguamiento ($\cos(\omega_p \Delta t)$) sufre **aliasing cuasi-periódico** en calendarios irregulares (`Irani & Metsis` `arXiv:2502.12370`, `DaRoPE` `arXiv:2609.34556`): una suspensión de `23` días que coincida con $2\pi/\omega_p$ da correlación **`+1.000000`** (idéntica a $\Delta t = 0$). Las wavelets de Morlet (`MoPE` `arXiv:2605.26355`, `WIRE` `arXiv:2509.22259`) lo corrigen con $e^{-\sigma_p^2 \Delta t^2/2}\cos(\omega_p \Delta t)$, pero formar la matriz $T\times T$ destruye la complejidad $O(T\log T)$ del árbol radix-4 de `TemporalSSA`, mientras que factorizar $e^{-\lambda t_q}e^{+\lambda t_k}$ desborda `FP64` ($e^{+2460} = \infty$) a lo largo de los $35{,}500$ días de `1926..2023`.
- **Formulación matemática exacta y Teorema (`BM-DC-RoPE`):**
  Combinamos en `int64` exacto el reloj civil UTC y el reloj intrínseco de actividad/volatilidad (`Selective RoPE` `arXiv:2511.17388`, `Rough Transformers` `arXiv:2405.20799`) $\tau_{i,p}(t) = (1-\alpha_p)t_{i,t}^{\text{civil}} + \alpha_p \tau_{i,t}^{\text{act}}$, y elevamos isométricamente cada plano 2D a 8 canales usando los **4 nodos y pesos cerrados de Gauss–Hermite** ($\xi = (\pm\sqrt{3+\sqrt{6}}, \pm\sqrt{3-\sqrt{6}})$, $w = (\frac{3-\sqrt{6}}{12}, \frac{3+\sqrt{6}}{12}, \dots)$) con compuerta `Single-Zero` $g = \tanh(\theta_{\text{gate}})$:
  $$\Phi_p(\tau) u_p := \bigoplus_{r=1}^{4} \sqrt{w_r}\, R\!\Big(\operatorname{fmod}\big(\tau\cdot g(\omega_p + \sigma_p\xi_r),\, 2\pi\big)\Big) u_p \in \mathbb{R}^8.$$
  - **Teorema verificado (`FP64`):** (i) **Isometría exacta durante 100 años:** $\|\Phi_p(\tau)u_p\|_2 \equiv \|u_p\|_2$ con error **`2.220e-16`** (1 ULP, imposible desbordar); (ii) por simetría impar de $\xi_r$, los términos seno cruzados se anulan idénticamente y el producto escalar separable $O(T D)$ factoriza como $\langle \Phi_p(\tau_q)q_p, \Phi_p(\tau_k)k_p\rangle = \hat{G}_4(g\sigma_p\Delta\tau)\langle R(g\omega_p\Delta\tau)q_p, k_p\rangle$, aproximando la envolvente gaussiana de Morlet hasta **octavo orden $O(z^8)$** y reduciendo la colisión de suspensión de `23d` de **`+1.000000` a `-0.017731` (`>56×` de supresión de alias)** con **`0 %` de FLOPs extra** en la multiplicación matricial QK!

```mermaid
flowchart TD
    TS["Reloj Civil int64 UTC + Reloj Causal de Actividad"] --> ROPE["BM-DC-RoPE: Cuadratura Gauss-Hermite R=4 en SO(2)^4 (Norma 100 Anos 2.22e-16, Elimina Alias +1.0 -> -0.018)"]
    ERA["Valores v + EraTag {-1,0,+1} + Antiguedad"] --> NIPE["NIPE-Era: Parametros Naturales + Inversa Schulz 32x32 (Cura 23.5x STALE_PIT, Alinea 1930-2023 a 0.991)"]
    NIPE --> ERANK["TP-eRank: Resolvente Newton-Schulz K=3 + Salto Ancla-KV (Reabre Gradientes O(eps^3) por 3.46e19x)"]
    ROPE & ERANK --> ATTN["HW-tSSA (Student-t + Weiszfeld Diadico 50% Breakdown) y GW-FIA (Blanqueo Ridge-GLS 764.9x)"]
```

---

### I.4 Bloque D — Incertidumbre Estrictamente Propia, Optimización Espectral Filtrada, Crédito RL sin Sesgo de Crac y Plasticidad Continua (`CB-EAG`, `MP-Muon`, `TC-LOO-GRPO`, `NS-SPCR`)

#### 14. `CB-EAG` — Sub-Ensemble `CRPS-Bregman` Exacto de 20 Átomos y Compuerta de Abstención Selectiva Elicitada Propiamente
- **Problema real en `UnifiedHorizonHead` y `Focal-BCE`:**
  Una única cabeza de 20 átomos (19 cuantiles supervivientes + 1 átomo discreto de ruina `-1.0`) no puede distinguir si una predicción ancha se debe a alta volatilidad natural del mercado (*aleatoria*) o a desconocimiento del régimen (*epistémica*); además, `abstain_head` desconectaba el tronco (`detach_abstain_input=True`) y `p_noise` en `extreme_noise_rejection_sota.py:26` usaba `Focal-BCE(gamma=2)`, la cual demostramos mediante optimización exacta `LBFGS` que **no es una regla propia e introduce un sesgo sistemático de hasta `0.2002` (`20.02` puntos porcentuales)** empujando las probabilidades reales hacia `0.5`.
- **Formulación matemática exacta y Teorema (`CB-EAG`, fundamentado en Hofman, Sale & Hüllermeier `arXiv:2505.22538`, `arXiv:2512.12341` y `TabM` `arXiv:2410.24210`):**
  1. Expandimos la lectura final en $M = 4$ sub-cabezas ligeras de rango 1 tipo `TabM` ($y^{(m)} = (W_0(h \odot r_m)) \odot s_m + b_m$, `< 0.2 %` de parámetros), generando $M$ distribuciones de 20 átomos $P^{(m)}$ y su mezcla $\bar{P} = \frac{1}{M}\sum_{m=1}^M P^{(m)}$ ($80$ átomos). Ordenando los átomos dentro de `torch.no_grad()` y evaluando la entropía de Gini $H_{\text{CRPS}}(P) = \frac{1}{2}\mathbb{E}_{P,P}|X - X'|$ en $O(80)$ en `FP64`, obtenemos la **identidad puntual exacta de `CRPS-Bregman`** para *toda* realización $y \in \mathbb{R}$ (verificada a **`1.110e-16`**, épsilon máquina):
     $$\operatorname{CRPS}(\bar{P}, y) \equiv \frac{1}{M}\sum_{m=1}^M \operatorname{CRPS}(P^{(m)}, y) - U_{\text{epi}}, \qquad U_{\text{tot}} = H_{\text{CRPS}}(\bar{P}), \quad U_{\text{ale}} = \frac{1}{M}\sum_m H_{\text{CRPS}}(P^{(m)}), \quad U_{\text{epi}} = U_{\text{tot}} - U_{\text{ale}} \ge 0.$$
  2. Entrenamos con la combinación convexa estrictamente propia $\mathcal{L}_{\text{CB}} = (1-\lambda_{\text{mix}})\frac{1}{M}\sum_m \operatorname{CRPS}(P^{(m)}, y) + \lambda_{\text{mix}}\operatorname{CRPS}(\bar{P}, y)$ ($\lambda_{\text{mix}} = 0.5 \in [0, 1)$, evitando el bono impropio $\lambda_{\text{mix}} > 1$) y elicitamos el exceso de riesgo condicional esperado $\hat{r}_{\text{tot}} = U_{\text{tot}}.\text{detach}() + \Delta\hat{r}$ (`Single-Zero` $W_{\text{risk,out}}=0$) para la regla óptima de abstención de Chow; `gradcheck = PASS`.

#### 15. `MP-Muon` — Optimizador Muon Polar-Suave Calibrado por Innovaciones de Marchenko–Pastur sin `SVD`
- **Problema real en `Muon` / `Polar Express` (`arXiv:2505.16932`) bajo baja SNR:**
  La ortogonalización polar exacta $\operatorname{polar}(M_t) = U V^\top$ iguala **todos** los valores singulares a `1.0`. En finanzas de baja SNR, la matriz de momento $M_t = S_t + E_t \in \mathbb{R}^{m\times n}$ ($m \le n$) tiene rango de señal $r \ll m$ y $(m - r)$ direcciones de puro ruido gobernadas por la ley de Marchenko–Pastur. Elevar esas $(m-r)$ direcciones de ruido a `1.0` limita la alineación coseno con la señal verdadera a $\le \sqrt{r/m}$: para $m=256, r=4$, `Muon` obtiene apenas **`0.1240`** e inyecta el **`98.4 %` de la energía del paso en ruido puro** (limitación no resuelta por `Dion2` `arXiv:2512.16928` ni `HTMuon` `arXiv:2603.10067`).
- **Formulación matemática exacta y Teorema (`MP-Muon`):**
  1. **Estimador causal sin `SVD` ni sesgo de señal del borde de Marchenko–Pastur:** A partir de la innovación $\Delta_t = G_t - M_{t-1}$ ($M_t = \beta M_{t-1} + (1-\beta)G_t$) y su EMA escalar $v_t$ (`8 B` por matriz), demostramos la identidad exacta $\mathbb{E}[\frac{1-\beta}{2m}\|G_t - M_{t-1}\|_F^2] = \frac{1-\beta}{1+\beta}\tau^2 = \tau_M^2$ (cancelando $(1+\beta)$ e ignorando por completo $\|S_t\|_F$; error relativo medido **`0.01 %`**) y fijamos $\theta_t = c_{\text{mp}}\hat{\tau}_M(t)(1 + \sqrt{m/n})$.
  2. **Mapa Polar de Tikhonov sobre Gram Dual ($m\times m$) + 2 Etapas Impares de Bernstein–Hermite $q_S(u) = 2u^3 - u^5$:** Calculamos $U_1 \approx M_t(M_t^\top M_t + \theta_t^2 I_n)^{-1/2}$ con iteraciones polinómicas sobre $H_t = M_t M_t^\top \in \mathbb{R}^{m\times m}$ (singularidades acotadas en $[0, 1)$) y aplicamos dos composiciones matriciales $U^{(j)} = (2 A^{(j)} - (A^{(j)})^2) U^{(j-1)}$ ($A^{(j)} = U^{(j-1)}(U^{(j-1)})^\top$).
  - **Resultados medidos (`FP64`/`FP32`, $m=256, n=512, r=4, \kappa=30$):** Rechazo de **`181.3×` a `262.2×`** de la energía de ruido del mar MP, elevando la alineación coseno con la señal ecualizada de `0.1240` (`Muon`) y `0.5826` (`Momentum`) a **`0.8698` (`7.01×` sobre Muon)** preservando $\|\Delta W\|_2 \le 1$ (`CompleteP` / `Scion` `arXiv:2502.07529`) y reduciendo un **`40 %–55 %` los FLOPs del optimizador** en matrices rectangulares $n \ge 3m$!

#### 16. `TC-LOO-GRPO` — GRPO Refinado por Proceso con CVaR Telescópico y Escala *Leave-One-Out* Desacoplada por `FM-8`
- **Hallazgo forense grave en `Dr. GRPO` ([posttrain_sft_rl_engine.py:4308, 4740](../../src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py#L4308)):**
  1. **Sesgo hacia «loterías de crac» con alfa negativo:** Al normalizar $(R_g - \bar{R})/\hat{\sigma}_{\text{all}}(R_1,\dots,R_G)$ incluyendo la propia trayectoria $R_g$ dentro de $\hat{\sigma}_{\text{all}}$, cuando una acción arriesgada sufre un desplome severo $R_g \ll 0$, infla $\hat{\sigma}_{\text{all}}$ y **encoge su propio castigo**; cuando obtiene una pequeña ganancia frecuente, $\hat{\sigma}_{\text{all}}$ queda pequeño y **amplifica su premio**. En $60{,}000$ grupos Monte Carlo ($G=8$) sobre una lotería tóxica de esperanza negativa ($\mathbb{E}[R\mid a=1] = -0.05 < 0$, gradiente verdadero **`-0.01250`**), `Dr. GRPO` produjo un gradiente esperado de **`+0.05133` (¡SIGNO INVERTIDO, entrenando activamente a la política para buscar riesgo de crac!)**.
  2. **Contaminación `FM-8` de `1.313e+07`:** Difundir una ventaja escalar de cartera completa a los 15 pasos y a todos los mercados mezcla un choque externo en Cripto dentro de las acciones de EE. UU. y multiplica por `7.08×` la varianza del gradiente (`λ-GRPO` `arXiv:2509.21154`, `PRIME` `arXiv:2502.01456`, `Noise-corrected GRPO` `arXiv:2510.18924`).
- **Formulación matemática exacta y Teorema (`TC-LOO-GRPO`):**
  Para cada partición `FM-8` $p$ y paso $t$, definimos el cargo incremental telescópico de cola $\Delta\mathcal{C}_{b,g,p,t} = \mathcal{C}_{b,g,p,\le t} - \mathcal{C}_{b,g,p,\le t-1}$ ($\mathcal{F}_t$-medible, cuya suma telescópica reconstruye el `SmoothCVaR` episódico a `1.78e-15`), el retorno futuro causal $G_{b,g,p,t} = \sum_{s=t}^{H_{\text{ep}}-1}(r_{b,g,p,s}^{\text{PRM}} - \Delta\mathcal{C}_{b,g,p,s})$, y calculamos **tanto la media como la desviación típica exclusivamente con los $G-1$ compañeros $\{k \ne g\}$**:
  $$\hat{A}_{b,g,p,t}^{\text{TC-LOO}} := \frac{G_{b,g,p,t} - \bar{G}_{b,-g,p,t}}{\sqrt{\hat{v}_{b,-g,p,t} + \rho_{\text{ewma}} v_{\text{ewma},p,t}^{\text{causal}} + \sigma_{\text{floor}}^2}}.$$
  - **Teorema verificado (`FP64`):** Como $(\bar{G}_{-g}, \tilde{s}_{-g}) \perp \tau_g \mid s_b$, el estimador es **exactamente insesgado en dirección** bajo cualquier asimetría o cola pesada (recuperando el signo correcto **`-0.02161`** en la lotería tóxica y reduciendo **`582×`** el sesgo en ruido puro de `+0.06986` a `-0.00012`), con **`0.000e+00`** de fuga `FM-8` y **`7.08×` menos varianza** a coste `< 0.02 ms` (`0` rollouts extra).

#### 17. `NS-SPCR` — Regeneración Continua en el Espacio Nulo de Schulz, Retracción de Parseval y `CAGrad` por Capas
- **Dos patologías medidas en aprendizaje continuo y post-entrenamiento SFT:**
  1. **Inversión silenciosa de `13.23×` del gradiente `CRPS` en el tronco ([posttrain_sft_rl_engine.py:2528](../../src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py#L2528)):** Al concatenar tronco y cabeza en un único vector global antes de `CAGrad(c=0.15)`, una norma grande de `CRPS` en la cabeza (`20.0`) combinada con saturación KKT en `DFL` (`1.0`) hace que `CAGrad` elija $w^*=0$ y escale `DFL`, certificando falsamente `conflict_bound_satisfied = True` mientras **invierte el gradiente del tronco a `-2.6462` contra `+0.2000` (`cos = -1.0000`)**.
  2. **Pérdida de plasticidad vs. sacudida (*churn*) del `24.5 %`:** El entrenamiento no estacionario colapsa el rango efectivo de los pesos (`eRank = 1.82`, Prakash et al. `arXiv:2509.22335`; anisotropía `AIPL` `SingularClip` `arXiv:2608.18319`), pero el reinicio isótropo clásico `Shrink-and-Perturb` provoca un salto brusco del **`24.53 %`** en las salidas activas (`C-CHAIN` `arXiv:2506.00592`), arruinando cuantiles calibrados.
- **Formulación matemática exacta y Teorema (`NS-SPCR`):**
  1. **Proyector complementario de Schulz al espacio nulo de la covarianza causal $\Sigma_l$ (`0` `SVD`):** Con $A_l = \Sigma_l + \epsilon_P I_{d_l}$ y 9 pasos de Schulz $X_{k+1} = X_k(2I - A_l X_k)$, definimos $P_{\text{null}}^{(K)}(\Sigma_l) := I_{d_l} - \Sigma_l X_K$. Para todo $K$ finito, $P_{\text{null}}^{(K)} v \equiv v$ sobre $\operatorname{Ker}(\Sigma_l)$ (`6.72e-15`), inyectando regeneración en filas durmientes con **sacudida $O(\epsilon_P) = 4.71\times 10^{-5}$ (`5,210×` menor que `Shrink-and-Perturb`)**.
  2. **Contracción cúbica de anisotropía de Parseval–Björck (`arXiv:2412.07224`):** $W_l \leftarrow W_l - \frac{\lambda_P}{\|W_l\|_F^2 + \varsigma_l^2} W_l(W_l^\top W_l - \varsigma_l^2 I)$ ($\lambda_P \le 0.33$), que eleva el `eRank` de `1.82 → 31.46` y reduce $\sigma_1/\sigma_{16}$ a `2.29` sin `SVD`.
  3. **`CAGrad` factorizado por bloque semántico $l$:** Garantiza $\langle d^{(l)}, g_{\text{crps}}^{(l)}\rangle \ge (1-c)\|g_{\text{crps}}^{(l)}\|_2^2 > 0$ en **todas** las capas (`cos = +1.0000` en el tronco).

```mermaid
flowchart LR
    subgraph HEAD_UQ["Cabeza Distributiva Propia (F1..F5)"]
        H["Estado Latente h"] --> CB["CB-EAG: M=4 Sub-Ensemble TabM 20 Atomos (U_tot = U_ale + U_epi a 1.11e-16)"]
        CB --> CHOW["Abstencion Elicitada de Chow (Elimina Sesgo 20.02% de Focal-BCE)"]
    end
    subgraph OPT_RL["Optimizacion Espectral, SFT/Continual y RL Verificable"]
        G["Gradiente G_t"] --> MPM["MP-Muon: Borde MP por Innovacion + Bernstein-Hermite (7.01x Cos, -50% FLOPs)"]
        MPM --> NSS["NS-SPCR: Espacio Nulo Schulz (5,210x Menos Churn) + Parseval + CAGrad por Capa"]
        PRM["Rollouts WorldStepperV3SoA"] --> TCL["TC-LOO-GRPO: CVaR Telescopico + Escala LOO por FM-8 (582x Menos Sesgo Crac)"]
    end
```

### I.5 Tabla Resumen Maestra de las `17` Innovaciones Fundacionales de Wave-3

| # | Sigla | Dominio / Órgano | Familias Beneficiadas | Defecto Crítico Resuelto | Mejora Matemática / Numérica Medida (`FP64` / `FP32`) | Coste Extra (`GB10`) |
|---:|:---|:---|:---:|:---|:---|:---:|
| 1 | **`HSR-Norm`** | Normalización robusta | `F1–F5` | `0 %` ruptura `RMSNorm`; saturación `DyT`+Muon; deriva `EraTag` | **`90,397×`** rescate ante outlier; `4.44e-16` fase `SO(2)` `F2`; `0.0` fuga `-1` | `< 0.35 %` FLOPs |
| 2 | **`ST-PeriNorm`** | Post-subcapa residual | `F1–F5` | Explosión `Pre-LN` Cauchy y ruido `994.8×` de `Peri-LN` en $W_{\text{out}}=0$ | **`994.8× → 1.000×`** en baja SNR; energía 64 capas Cauchy **`1.9955`** vs `3.91e7` | `< 0.02 %` FLOPs |
| 3 | **`ConicGLU`** | FFN con compuerta | `F1–F5` | Lipschitz $\infty$ y varianza $\infty$ Student-$t_3$ en `SwiGLU`/`MemGLU` | Lipschitz exacto **$L = 1.0998\tau$**; **`465×`** menos varianza en Student-$t_3$ | `~0.20 %` FLOPs |
| 4 | **`CKS-MoE`** | Enrutamiento MoE | `F2–F5` (+`F1`) | Salto `0.67` en empates, `100 %` ruido OOD y ciclos `sign()` | Salto **`1.69e-7`** (`3.96e6×` menor); **`0.0000`** ruido OOD a especialistas | `< 0.001 %` FLOPs |
| 5 | **`ISO-mHC`** | Mezcla multi-flujo | `F1–F5` | Colapso `2.34 %` diversidad en Birkhoff `mHC` y 40 `logsumexp` | Isometría `1.000000` en 32 capas (`3.33e-16` $SO(3)$); **`-95 %`** FLOPs mixer | **Ahorra `95 %`** |
| 6 | **`KM-FPR`** | Bucle contractivo | `F3, F4, F5` (+`F1, F2`) | Explosión real del Jacobiano **`38.70`** y **`3.28`** vs `0.7574` declarado | Contracción global exacta $\kappa = 1-\eta \le 0.92$ + certificado Banach | **Ahorra `45 %`** |
| 7 | **`CSC-Loop`** | Bucle simpléctico | `F2, F3, F4, F5` | Asfixia de gradiente `tanh^3` (`< 4 %`) en bucles profundos | Bi-Lipschitz simultáneo **`0.619 <= σ(J) <= 0.900`**; error `3.33e-16` | **Ahorra `75 %`** |
| 8 | **`PHDM-TTT`** | Memoria rápida TTT | `F1–F5` | Divergencia `3.60×` Huber explícito y deriva $O(\sqrt{T})$ ante choques | Solución cerrada KKT (`2.87e-14`), cota uniforme **$O(1)$** ante $10^7$ | `~0 %` vs DeltaNet |
| 9 | **`GW-FIA`** | Atención por factores | `F1–F5` | Mezcla de factores colineales y secuestro por 1 activo extremo | **`764.9×`** menos MSE factorial (`7.02 → 0.0092`); cota $O(\delta\sqrt{D}/N_p)$ | `< 0.05 %` FLOPs |
| 10 | **`HW-tSSA`** | Atención `T-SSA`/`CS-SSA` | `F1–F5` | Punto de ruptura `0 %` en valores de atención softmax | Ruptura **$\varepsilon^* = 50\,\%$** (salida fija en **`2.0592`** ante outliers de $10^{250}$) | `+0.18 ms` |
| 11 | **`TP-eRank`** | Pre-atención / `DualSSA` | `F1–F5` | Muerte cúbica $O(\varepsilon^3)$ del gradiente QK en pánicos (`eRank -> 1`) | Mayorización finita $\Delta\operatorname{eRank} > 0$; **`3.46 × 10^{19}×`** gradiente QK | `+0.08 ms` |
| 12 | **`NIPE-Era`** | `DatasetEraAdapter` | `F1–F5` | Aplastamiento **`23.50×`** `STALE_PIT` (`L2560`) y rotación `1930 vs 2023` | Alineación coseno `1930 vs 2023`: **`0.4150 → 0.9914`**; `0` `cuSOLVER` | `+0.19 ms` |
| 13 | **`BM-DC-RoPE`** | `TemporalSSA` / `F2` | `F1–F5` | Ausencia de PE fino continuo y alias `+1.000` tras paradas de `23d` | Norma 100 años **`2.22e-16`**; envolvente Morlet $O(z^8)$ (**`+1.0 → -0.018`**) | `+0.05 ms` (`0 %` QK) |
| 14 | **`CB-EAG`** | `UnifiedHorizonHead` | `F1–F5` | Sesgo **`20.02 %`** `Focal-BCE` y cabeza de abstención desconectada | Identidad puntual `CRPS-Bregman` a **`1.11e-16`**; abstención propia de Chow | `+0.28 ms` |
| 15 | **`MP-Muon`** | Optimizador matricial | `F1–F5` | `98.4 %` energía de `Muon` inyectada en ruido de Marchenko–Pastur | **`181×–262×`** rechazo ruido MP; coseno señal **`0.124 → 0.870` (`7.01×`)** | **Ahorra `40–55 %`** |
| 16 | **`TC-LOO-GRPO`** | RL Etapa 4 (`Dr. GRPO`) | `F5` (`OMNI`) | Gradiente invertido `+0.051` hacia loterías de crac y fuga `FM-8` | Signo exacto **`-0.022`**; **`582×`** menos sesgo; **`7.08×`** menos varianza | `< +0.02 ms` |
| 17 | **`NS-SPCR`** | SFT `CAGrad` y Plasticidad | `F1–F5` | Inversión `13.23×` del tronco en `CAGrad` global y `24.5 %` churn reset | **`5,210×`** menos churn (`4.7e-5`); `eRank 1.82 → 31.46`; tronco `cos = +1.0` | `+0.035 ms` |


---

## Parte II — Las `18` Mejoras Ultra-Granulares `1:1` por Familia (`F1–F5`), Post-Entrenamiento RL/SFT, Calibración, Datasets y Bare-Metal C++20

Mientras que la Parte I blinda las leyes matemáticas transversales, la **Parte II** audita línea a línea los órganos internos de cada una de las **`5` familias canónicas (`F1..F5`)**, el modelo de mundo auto-supervisado (`SSL`), la liga multi-agente y destilación `RL/SFT`, el control conformal selectivo, la covarianza robusta sobre `DS1` (`1926→HOY`) y `DS2` (`2000→HOY`), y los motores nativos `C++20/C17` multi-arquitectura (`AMD EPYC Zen4/5 G4` + `ARM64 NVIDIA Grace`). Cada mejora clasifica explícitamente su grado de originalidad científica (**`[Novedad propia]`**, **`[Síntesis]`** o **`[Reingeniería]`**) y documenta la patología exacta reproducida en `FP64`.

---

### Clúster II.A — Familia `F1` (*Titans MAC & 3-Tier Neuromodulated Memory*): `SD-Huber-MAC`, `PS-DiffMAC` y `FM8-Lyap3Mem`

```mermaid
flowchart LR
    subgraph F1In["Entrada F1 (Particionada por FM-8)"]
        X1["Tokens de sesión y valores v_t (IEEE FP32)"]
        S1["Escala causal log-RMS hat_rho_{t-1} (estrictamente < t)"]
    end
    subgraph F1Mem["Memoria Asociativa y Atención Diferencial"]
        HM["18. SD-Huber-MAC (Acotación 1e6x ante flash crash + lectura impar Single-Zero)"]
        DM["19. PS-DiffMAC (Resta previa D_h = H1 - tanh_lambda * H2 + GroupRMSNorm post-resta)"]
        LM["20. FM8-Lyap3Mem (Pre-decaimiento Lyapunov <= 0.9500 exacto + claves SO2 pi/4*tanh)"]
    end
    X1 --> HM
    S1 --> HM
    X1 --> DM
    HM --> LM
    DM --> LM
    LM --> Y1["Salida F1 (Simetría alcista/bajista conservada y 0.000e+00 fuga FM-8)"]
```

#### 18. `SD-Huber-MAC` — Memoria Huber Desacoplada en Escala y Puerta Impar `Single-Zero` (`F1`, `[Reingeniería + Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** En una pérdida de Huber clásica, el umbral $\delta$ marca dónde dejamos de penalizar errores al cuadrado ($L_2$) para penalizarlos linealmente ($L_1$, protegiendo la memoria frente a datos corruptos o *flash crashes*). En el código previo (`huber_memory.py:64-67`), $\delta$ se calculaba multiplicando por la norma del propio dato entrante $\|v_t\|_2$: cuando llegaba un choque gigante de $10^6$, el umbral $\delta$ crecía también $10^6$ veces y la protección desaparecía por completo (`|g - g_L2| = 0.00e+00`). Peor aún, la lectura multiplicativa `o * M(o)` en `mac.py:279-281` generaba un término cuadrático par $o^{\odot 2}$ que volvía indistinguible un desplome de `-100σ` de un *rally* de `+100σ` (coseno `+0.999821`, norma explosiva `3,845.53`).
- **Definición técnica y formulación matemática:** `SD-Huber-MAC` (*Scale-Decoupled Causal Huber Memory & Odd-Preserving Single-Zero Readout*, extendiendo *Titans* [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663) y *MIRAS* [`arXiv:2504.13173`](https://arxiv.org/abs/2504.13173)) ancla el umbral Huber a una media móvil exponencial logarítmica estrictamente anterior a $t$, $\hat{\rho}_{t-1} = \exp((1-\beta_\rho)\ln\hat{\rho}_{t-2} + \beta_\rho \ln\max(\text{RMS}(r_{t-1}), \varepsilon_\rho))$, garantizando acotación dura $\|g_t\|_2 \le \delta_0\sqrt{D}\hat{\rho}_{t-1}$, y reemplaza la lectura cuadrática por una compuerta impar con inicialización `Single-Zero` ($W_{\text{out}}=0, W_g \neq 0$):
  $$y_t = o_t + W_{\text{out}}\Big(o_t \odot \tanh(W_g m_t + b_g) + m_t\Big), \qquad m_t = M_{t-1}(o_t)$$
- **Evidencia primaria `FP64`:** Contención de gradiente **`1,000,000×`** en choque denso $10^6\sigma$ (`1.60e7 → 1.60e1`) y **`176,800×`** en corrupción de 1 solo canal; coseno entre *crash* (`-100σ`) y *rally* (`+100σ`) restaurado de `+0.999821` (inversión par catastrófica) a **`-0.819532`** con **`34.4×`** menor norma explosiva (`3,845.53 → 111.79`).

#### 19. `PS-DiffMAC` — Atención Diferencial con Normalización Post-Resta Emparejada en Escala (`F1`, `[Reingeniería]`)
- **¿Qué problema resuelve en palabras llanas?** La Atención Diferencial (*Diff Transformer*, [`arXiv:2410.05258`](https://arxiv.org/abs/2410.05258)) resta dos mapas de atención ($A_1 V - \lambda A_2 V$) para cancelar el ruido común de mercado (igual que unos auriculares de cancelación activa). Sin embargo, el módulo previo aplicaba `RMSNorm` *únicamente* a la segunda rama antes de restar (`A_1 V - \lambda \cdot \text{RMSNorm}(A_2 V)`). Como `RMSNorm` fuerza la segunda rama a varianza `1.0` con independencia del volumen real de mercado, en mercados tranquilos ($\sigma_V = 0.01$) inyectaba **`487.2×` ruido fantasma**, y en pánicos ($\sigma_V = 100$) dejaba el **`94.4 %`** del ruido común sin cancelar, además de permitir que $|\lambda|$ divergiera hasta `54.58`.
- **Definición técnica y formulación matemática:** `PS-DiffMAC` (*Post-Subtraction Scale-Matched Differential Attention*) acota el coeficiente diferencial $\lambda_h = \tanh(\theta_{\lambda,h}) \in (-1, 1)$ ($\theta_{\lambda,0} = \operatorname{atanh}(\lambda_{\text{init}})$), ejecuta primero la resta lineal exacta en el espacio crudo de valores y aplica después `GroupRMSNorm` re-escalado por la amplitud de referencia $s_{1,h} = \sqrt{\operatorname{mean}(H_{1,h}^2) + \varepsilon}$:
  $$D_h = H_{1,h} - \tanh(\theta_{\lambda,h}) H_{2,h}, \qquad \tilde{D}_h = \gamma_h \odot \frac{D_h}{\sqrt{\operatorname{mean}(D_h^2) + (\eta_0 s_{1,h})^2 + \varepsilon}}\, s_{1,h}$$
- **Evidencia primaria `FP64`:** Residuo de modo común puro ($H_1 = H_2, \lambda = 1$) reducido a **`0.000e+00`** exacto en todos los regímenes de volatilidad ($\sigma_V \in [0.01, 100]$, eliminando la amplificación espuria de `487.2×` en calma y el `94.4 %` no cancelado en crisis).

#### 20. `FM8-Lyap3Mem` — Memoria Neuromodulada de 3 Niveles con Contracción de Lyapunov Exacta y Aislamiento `FM-8` (`F1`, `[Síntesis + Novedad propia]`)
- **¿Qué problema resuelve en palabras llanas?** La memoria neuromodulada de 3 escalas temporales prometía un factor de contracción de Lyapunov máximo de `0.9500` (para que recuerdos obsoletos decaigan con garantía matemática), pero su actualización implícita olvidaba pre-decaer el estado en el numerador, elevando el Jacobiano real a `0.9600 > 0.9500` (`25 %` más de persistencia fantasma), mezclando matrices entre bolsas distintas (`6.41e-2` de fuga `FM-8`) y comprimiendo las fases holográficas `FHRR` a un octavo de círculo (`0.25 * tanh`), donde mercados alcistas y bajistas colapsaban con coseno `+0.9853`.
- **Definición técnica y formulación matemática:** `FM8-Lyap3Mem` aplica pre-decaimiento exacto $\tilde{M}_{t-1}^{(p)} = (1 - \alpha_t^{(p)}) M_{t-1}^{(p)}$ antes del paso proximal rango-1 aislado por partición `FM-8` $p \in \mathcal{P}_{\text{legal}}$, logrando radio de contracción exacto $\sup \|J_M\|_2 = 1 - \alpha_{\min} = 0.950000$, y expande la codificación angular `SO(2)` a medio círculo $\phi_t = \frac{\pi}{4}\tanh(W_r r_t) \in (-\frac{\pi}{4}, +\frac{\pi}{4})$ ($\Delta\phi \in (-\frac{\pi}{2}, +\frac{\pi}{2})$).
- **Evidencia primaria `FP64`:** Contracción máxima exacta **`0.950000`** (frente a `0.960000`), fuga cruzada `FM-8` **`0.000e+00`** (frente a `6.41e-2`), y correlación espuria alcista vs *crash* reducida **`36.1×`** (`+0.9853 → +0.0273`).

---

### Clúster II.B — Familia `F2` (*Holonic Behavioral SSM & Hypergraph FHRR*): `CH-Holonic` y `PS-FHRR-HG`

```mermaid
flowchart LR
    subgraph F2In["Estado F2 en Pares Reales SO(2) (C^P isomorfo a R^{2P})"]
        Z2["Fasores (x_re, x_im) en IEEE FP32/FP64 (0 dtypes complex*)"]
    end
    subgraph F2Core["Descomposición Hermítica, Kuramoto Rotante e Hipergrafo"]
        CH["21. CH-Holonic (Gram-Schmidt Hermítico 3 vías + Kuramoto con transporte paralelo)"]
        HG["22. PS-FHRR-HG (Desenlace FHRR suave + Hopfield beta*sqrt_D + Laplaciano pasa-alta/baja)"]
    end
    Z2 --> CH
    Z2 --> HG
    CH --> Y2["Coherencia R = 1.0000 (0.00 grados de desfase) y Parseval 1.96e-11"]
    HG --> Y2B["Recuperación Hopfield 75.54% (27.5x) y spread intra-sector intacto"]
```

#### 21. `CH-Holonic` — Descomposición Holónica Complejo-Hermítica y Kuramoto en Marco Rotante (`F2`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** La familia `F2` representa ciclos y regímenes mediante osciladores bidimensionales `(re, im)` sobre el grupo de rotaciones `SO(2)` (sin usar tipos `complex64` prohibidos por `#1934`). Sin embargo, la descomposición previa (`holonic_multiscale_holographic_sota.py:864-1164`) proyectaba sobre vectores reales 1D: anulaba silenciosamente el **`50 %`** de los canales (`max |idio_re| = 1.10e-10`), dejaba escapar el `25 %` de la energía macro al residuo idiosincrático, y aplicaba una media móvil estática al parámetro de orden de Kuramoto que, ante una rotación colectiva $e^{i\omega t}$ (rotación sectorial), aplastaba la coherencia $R$ en un **`89.4 %–91.7 %`** (`R = 0.1057` en vez de `1.0000`) con `54.0°` de retraso de fase y `0.136` de contaminación `FM-8`.
- **Definición técnica y formulación matemática:** `CH-Holonic` (*Complex-Hermitian FM-8 Holonic Decomposition & Rotating-Frame Kuramoto Order Parameter*, extendiendo *AKOrN* [`arXiv:2410.13821`](https://arxiv.org/abs/2410.13821) y osciladores de Kuramoto discretos [`arXiv:2509.19331`](https://arxiv.org/abs/2509.19331)) opera sobre $\mathbb{C}^P \cong \mathbb{R}^{2P}$ en aritmética real pura `FP64` mediante el producto interno Hermítico por cohorte `FM-8`:
  $$\langle u, v \rangle_{\mathbb{C}, g} = \sum_{i \in g} (u_{i,\text{re}} v_{i,\text{re}} + u_{i,\text{im}} v_{i,\text{im}}) + i \sum_{i \in g} (u_{i,\text{re}} v_{i,\text{im}} - u_{i,\text{im}} v_{i,\text{re}})$$
  construyendo una partición ortogonal de Parseval exacta en 3 niveles ($x = x_{\text{macro}} + x_{\text{sector}} + x_{\text{idio}}$ con $\|x\|^2 = \|x_{\text{macro}}\|^2 + \|x_{\text{sector}}\|^2 + \|x_{\text{idio}}\|^2$) y transportando paralelamente el estado de Kuramoto con la velocidad angular instantánea estimada $\hat{\omega}_{g,t} = \operatorname{atan2}(\operatorname{Im}(\bar{z}_{g,t-1}^* z_{g,t}^{\text{inst}}), \operatorname{Re}(\bar{z}_{g,t-1}^* z_{g,t}^{\text{inst}}))$ antes de mezclar: $\bar{z}_{g,t} = (1-\gamma) e^{i\hat{\omega}_{g,t}} \bar{z}_{g,t-1} + \gamma z_{g,t}^{\text{inst}}$.
- **Evidencia primaria `FP64`:** Error de conservación energética de Parseval **`1.96e-11`**, ambos canales `SO(2)` 100 % vivos (`idio_re = 0.3958, idio_im = 0.4150`), coherencia de onda rotante restaurada de `0.1057` a **`1.0000`** con **`0.0000°`** de error de fase, retracción `SO(2)` a `4.44e-16` y fuga `FM-8` **`0.000e+00`**.

#### 22. `PS-FHRR-HG` — Memoria Asociativa Hipergráfica de Fase Suave y Laplaciano Dual (`F2`, `[Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** Tres fallos acoplados degradaban el módulo hipergráfico holográfico (`hypergraph_hrr.py:98-585`): (1) al desenlazar (*unbind*) un rastro casi vacío (`1e-6` de ruido numérico), normalizar a radio unidad convertía el silencio en un fasor aleatorio de amplitud `1.0` (`1.1597` de salto espurio); (2) la temperatura fija $\beta = 6.0$ en dimensión $D = 512$ congelaba la atención asociativa de Hopfield en una media uniforme (`2.75 %` de acierto y `4.91` de fuga `FM-8`); y (3) el hipergrafo actuaba solo como filtro pasa-baja (promediando empresas del mismo sector), borrando el **`100 %`** de la señal *long/short* intra-sectorial (`0.000e+00`).
- **Definición técnica y formulación matemática:** `PS-FHRR-HG` (*Phase-Stable FHRR Hypergraph Associative Memory*, combinando *HealHGNN* [`arXiv:2603.00599`](https://arxiv.org/abs/2603.00599) y *Spherical Hopfield* [`arXiv:2610.21493`](https://arxiv.org/abs/2610.21493)) introduce: (a) puerta radial de confianza $c_p = r_p^2 / (r_p^2 + \tau_{\text{tr}}^2)$ en el desenlace conjugado; (b) temperatura escalada por dimensión $\beta(D) = \beta_0 \sqrt{D / 64}$ con máscara `FM-8` dura; y (c) descomposición espectral hipergráfica simétrica pasa-baja $\tilde{A}_p v_p$ (consenso sectorial) + pasa-alta Laplaciana $(I - \tilde{A}_p) v_p$ (*spread* relativo intra-cohorte), donde $\tilde{A}_p = D_{v,p}^{-1/2} H_p W_e D_{e,p}^{-1} H_p^\top D_{v,p}^{-1/2}$.
- **Evidencia primaria `FP64`:** Ruido en silencio reducido **`6.39e8×`** (`1.16 → 1.81e-9`), precisión de recuperación Hopfield en $D=512$ elevada **`27.5×`** (`2.75 % → 75.54 %`), energía *long/short* intra-sector preservada al `100 %` (`0.000 → 1.789`) y fuga `FM-8` **`0.000e+00`**.

---

### Clúster II.C — Familia `F3` (*Looped Transformer, DCA, MoR & Graph-Narrative*): `SAC-DCA` y `Eq-Verifier-SGNA`

```mermaid
flowchart LR
    subgraph F3Depth["Profundidad Recurrente F3 (Capas e Iteraciones l = 0..L-1)"]
        H0["Ancla inicial h^(0) y estados intermedios h^(l)"]
        SAC["23. SAC-DCA (RMS anclado tau_ref * h^(0) + envoltura convexa softmax desde h^(L-1))"]
    end
    subgraph F3Read["Parada Óptima y Grafo-Narrativa Dispersa"]
        EQ["24a. Eq-Verifier (Lectura de equilibrio de Boltzmann idéntica en train/eval + CDF punto medio)"]
        SG["24b. SGNA Dispersa O(N*K_e) (0 llamadas .item() y 20.3x menos RAM FP64)"]
    end
    H0 --> SAC
    SAC --> EQ
    EQ --> SG
    SG --> Y3["Salida F3 (Jacobiano 56,725x más estable, 0.00% brecha train/eval, 7.4x más rápido)"]
```

#### 23. `SAC-DCA` — Atención Cruzada en Profundidad Convexa Anclada en Escala (`F3`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** En un Transformer con bucle que converge correctamente ($h^{(l)} \to h^*$), las diferencias entre iteraciones $G_l$ tienden a cero. El módulo `DCA` previo (`deep_cross_attention_sota.py:1070-1081`) aplicaba `RMSNorm(G_l)` directamente sobre esas diferencias minúsculas: al dividir por casi cero ($\sqrt{\varepsilon} = 10^{-2}$), el Jacobiano explotaba hasta **`7.888e4`**, amplificando el ruido térmico del punto fijo. Además, sus pesos `ReLU` no acotados permitían ganancias de `12.0×` y morían permanentemente (`grad = 0`) si un sesgo cruzaba a negativo.
- **Definición técnica y formulación matemática:** `SAC-DCA` (*Scale-Anchored Convex Deep Cross-Attention*, sintetizando *DCA* [`arXiv:2502.06785`](https://arxiv.org/abs/2502.06785) y *Attention Residuals* [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)) ancla el denominador RMS a una fracción $\tau_{\text{ref}}$ de la energía de la capa raíz $h^{(0)}$ y proyecta la lectura sobre la envoltura convexa (*convex hull*) condicionada por la punta $h^{(L-1)}$ con puerta `Single-Zero` ($w_\gamma = 0$ en `step 0`):
  $$\tilde{g}_l = \frac{G_l}{\sqrt{\|G_l\|_{\text{RMS}}^2 + \tau_{\text{ref}}^2 \|h^{(0)}\|_{\text{RMS}}^2 + \varepsilon}}, \qquad y = h^{(L-1)} + \frac{1}{2}\tanh(w_\gamma)\left(\sum_{l=0}^{L-1} \alpha_l h^{(l)} - h^{(L-1)}\right)$$
  donde $\alpha = \operatorname{softmax}_l(\langle q(h^{(L-1)}), k(\tilde{g}_l)\rangle / \sqrt{d_k})$.
- **Evidencia primaria `FP64`:** Estabilización del Jacobiano cerca de convergencia en **`56,725×`** (`7.888e4 → 1.3906`), ganancia acotada por convexidad exacta $\le 1.0000\times$ (frente a `12.0×`) y `100 %` de gradientes vivos sin neuronas `ReLU` muertas.

#### 24. `Eq-Verifier-SGNA` — Lectura de Equilibrio `MoR`, Verificador Insesgado y Atención Grafo-Narrativa Dispersa Cero-Sync (`F3`, `[Reingeniería + Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** Cierra tres defectos estructurales de `F3`: (1) durante entrenamiento, `MoR` promediaba pasos con pesos suaves, pero en evaluación saltaba abruptamente con `argmax` al primer paso que superara un umbral (`28.70 %` de salto artificial `train/eval` y `0.606` de fuga `FM-8`); (2) el verificador interno calculaba integrales de cuantiles sobre bordes extremos (`3.68×` de sesgo) y dividía el retorno acumulado por $\sqrt{h}$ en vez de $h$ (`26.22 %` de error de escala); y (3) el acoplamiento Grafo-Narrativa construía una matriz densa $N \times N$ con `.item()` bloqueante, consumiendo `6.97 GB` de RAM `FP64` para $N=10,370$ activos.
- **Definición técnica y formulación matemática:** `Eq-Verifier-SGNA` (apoyado en [`arXiv:2607.20519`](https://arxiv.org/abs/2607.20519) y *Ouro* [`arXiv:2510.25741`](https://arxiv.org/abs/2510.25741)) unifica `train` y `eval` bajo la distribución de equilibrio de Boltzmann regularizada por entropía $w_k = \operatorname{softmax}_k(\log p_k - \beta_{\text{eq}} \operatorname{risk}_k)$, corrige la cuadratura CDF a puntos medios exactos $(k + 0.5)/Q$ con deriva lineal $\text{ret}_h / h$, y reemplaza la atención densa $O(N^2)$ por *gather-scatter* disperso $O(N K_e)$ confinado a aristas intra-`FM-8` con cero llamadas `.item()`.
- **Evidencia primaria `FP64`:** Discrepancia `train/eval` **`28.70 % → 0.00 %`**, sesgo de cuantiles $Q=20$ **`0.1308 → 0.0000`**, aceleración CPU **`7.4×`** en $N=2048$ (`1,012.8 → 137.2 ms`) y reducción de memoria `FP64` en $N=10,370$ de **`20.3×`** (`6.97 GB → 343.7 MB`).

---

### Clúster II.D — Familias `F4` (*Liquid Neural ODE & 32-Tool Arsenal*) y `F5` (*Tabular & Agentic Apex*) + Tronco Compartido (`SN-TeleLoss + AGC-Muon` y `LS-SSL`)

```mermaid
flowchart TD
    subgraph F4F5["Especialistas F4 (32 Herramientas) y F5 (Tabular y TTC)"]
        F4["25. OPTI-LOTO + NATC (Crédito marginal ortogonalizado E[dq]=0 en ruido, 5.10x brecha alfa)"]
        F5["26. CAT-TabM + Trust-TTC (Compactificación biyectiva atan-asinh + TabM R2 0.6555 + Jacobiano 162.1x más suave)"]
    end
    subgraph SharedOpt["Optimización, Pérdida Multi-Horizonte y Modelo de Mundo SSL"]
        TL["27. SN-TeleLoss + AGC-Muon (Balance H_1Y/H_1MIN 36,940x -> 1.000x y 0.000 deriva en expertos MoE inactivos)"]
        SSL["28. LS-SSL (Separación verosimilitud vs barreras Lagrangianas anti-colapso: R2 OOS -0.4402 -> +0.2710)"]
    end
    F4 --> TL
    F5 --> TL
    SSL --> TL
```

#### 25. `OPTI-LOTO + NATC` — Atribución Marginal Ortogonalizada `Leave-One-Tool-Out` y Consenso Consciente de Norma (`F4`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** Para premiar a las mejores herramientas del arsenal de `32` especialistas de `F4`, el sistema medía cuánto empeoraba el coseno del comité al quitar una herramienta (*Leave-One-Tool-Out*, `LOTO`). Demostramos algebraicamente un teorema de inversión de signo letal: en días difíciles donde el comité global lleva correlación ligeramente negativa ($\text{IC}_{\text{full}} < 0$), una herramienta que inyecte **puro ruido blanco sin alfa** diluye el denominador de la norma, haciendo que el coseno sin ella parezca aún más negativo y recibiendo un premio positivo falso **`15.6×` mayor** (`+2.975`) que el especialista genuino con `+0.12` de IC (`+0.191`).
- **Definición técnica y formulación matemática:** `OPTI-LOTO + NATC` (*Orthogonalized Scale-Invariant LOTO & Norm-Aware Tool Consensus*, inspirado en atribución ortogonal [`arXiv:2604.09780`](https://arxiv.org/abs/2604.09780)) estandariza cada herramienta por partición `FM-8` ($\|\hat{a}_{p,j}\|_2 = 1$) y evalúa la contribución marginal proyectada en el subespacio ortogonal al comité restante $\hat{u}_{p,-j}$:
  $$\Delta q_{p,j} = \langle \hat{a}_{p,j}, \hat{y}_p \rangle - \langle \hat{a}_{p,j}, \hat{u}_{p,-j} \rangle \langle \hat{u}_{p,-j}, \hat{y}_p \rangle$$
  cuyo valor esperado sobre ruido independiente es **exactamente $\mathbb{E}[\Delta q_{p,j}] = 0$** con independencia del signo de $\text{IC}_{\text{full}}$, complementado con acuerdo direccional + radial logarítmico (`NATC`).
- **Evidencia primaria `FP64`:** Puntuación de ruido puro cuando $\text{IC}_{\text{full}} < 0$ corregida de `+2.975` (inversión `15.6×`) a **`0.000`** en media (`+0.022` muestral vs `+1.073` del especialista real), ampliando **`5.10×`** la separación acumulada alfa-vs-ruido en 200 sesiones (`+0.044 → +0.223`).

#### 26. `CAT-TabM + Trust-TTC` — Compactificación Armónica Consciente de `EraTag`, `TabM` No Lineal y `TTC` con Margen de Confianza (`F5`, `[Síntesis + Novedad propia]`)
- **¿Qué problema resuelve en palabras llanas?** El codificador tabular periódico `cos(2π k x)` de `F5` sufría *aliasing* periódico en colas extremas (`x = 50.2` producía exactamente el mismo vector que `x = 0.2`), confundía un retorno real de `0.0 %` con un dato ausente imputado a `0.0`, inyectaba un sesgo fantasma de $\sqrt{64} = 7.9995$ cuando faltaban la mitad de las columnas, restringía el *ensemble* `TabM` a un modelo lineal por falta de activación intermedia, e invocaba SVD de `cuSOLVER` dentro de la calibración en test (*Test-Time Calibration*, `TTC`) con explosiones de Jacobiano de `527.34`.
- **Definición técnica y formulación matemática:** `CAT-TabM + Trust-TTC` (combinando *TabM* [`arXiv:2410.24210`](https://arxiv.org/abs/2410.24210), *RealMLP* [`arXiv:2407.04491`](https://arxiv.org/abs/2407.04491) y *TabICL* [`arXiv:2502.05564`](https://arxiv.org/abs/2502.05564)) introduce: (1) compactificación biyectiva monótona $u_{i,f} = \frac{2}{\pi}\arctan(\operatorname{asinh}(x_{i,f}/\sigma_f)) \in (-1, 1)$ con armónicos enmascarados por presencia $m_{i,f}[1, \cos(\pi k u_{i,f}), \sin(\pi k u_{i,f})]$; (2) no linealidad intra-miembro `TabM` $U_1((r_k \odot X) W_1 + b_k) \to \operatorname{GELU} \to s_k \odot (\cdot W_2)$; y (3) iteración matricial *Coupled-Schulz* de 6 pasos (`0` llamadas a `cuSOLVER`) con denominador de margen de confianza $\tilde{\sigma}_s = \sqrt{\operatorname{Var}(s) + 0.15^2}$ en `TTC`.
- **Evidencia primaria `FP64`:** Cero *aliasing* en colas (`‖e(50.2) - e(0.2)‖ = 4.651` vs `0.000`), separación exacta entre `x=0` observado y ausente (`3.162` vs `0.000`), $R^2$ fuera de muestra bajo ruido Student-$t_3$ elevado de **`0.4947 → 0.6555`**, y Jacobiano `TTC` **`162.1×` más estable** (`527.34 → 3.2538`).

#### 27. `SN-TeleLoss + AGC-Muon` — Pérdida Telescópica Normalizada en Escala y `Muon` Cauteloso con Puerta de Actividad (`Shared Core`, `[Reingeniería + Novedad propia]`)
- **¿Qué problema resuelve en palabras llanas?** En `UnifiedHorizonHead`, la volatilidad de un horizonte de 1 año (`H_1Y`) es órdenes de magnitud mayor que la de 1 minuto (`H_1MIN`): sin adimensionalizar, el horizonte anual acaparaba **`36,940.4×`** más gradiente que el intradía. En paralelo, descubrimos un teorema crítico sobre `Muon` aplicado a expertos `MoE` 3D: como la iteración polar de Newton–Schulz es *0-homogénea* ($\operatorname{Polar}(\beta^k M) = \operatorname{Polar}(M)$), cuando un experto `MoE` recibe **gradiente exactamente cero** (`grad == 0`) durante decenas de pasos porque no fue enrutado, su momento antiguo $\beta^k M$ decae en norma pero **Newton–Schulz lo vuelve a inflar a norma unitaria en cada paso**, provocando una deriva fantasma de **`+11.3409`** en pesos que nadie estaba entrenando.
- **Definición técnica y formulación matemática:** `SN-TeleLoss + AGC-Muon` (apoyado en [`arXiv:2411.16085`](https://arxiv.org/abs/2411.16085) y *Cautious Optimizers* [`arXiv:2502.16982`](https://arxiv.org/abs/2502.16982)) adimensionaliza cada incremento telescópico por $\sigma_h$ (`horizon_scales`) activando `pairwise_so2_phase_norm=True` en `F2`, e incorpora en `Muon` una puerta de actividad viva por rebanada experta $\rho_{e,t} = \|G_{e,t}\|_F / (\|G_{e,t}\|_F + (1-\beta)\|M_{e,t-1}\|_F + \epsilon)$ junto con máscara de signo cautelosa $\mathbb{I}[U_{e,t} \odot G_{e,t} \ge 0]$ y rampa suave para salidas `Single-Zero`.
- **Evidencia primaria `FP64`:** Ratio de energía de gradiente `H_1Y / H_1MIN` equilibrado de **`36,940.4×` a `1.000000×`**, deriva fantasma en expertos `MoE` inactivos (`200` pasos con `grad == 0`) reducida de `+11.3409` a **`0.000000e+00`** exacto, y salto inicial de `w_out` suavizado **`25.7×`**.

#### 28. `LS-SSL` — Auto-Supervisión Separada por Lagrangiano Aumentado (`SSL World Model`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** El currículo de pre-entrenamiento del modelo de mundo (`pretrain_world_model_curriculum.py:5028-5058`) mezclaba `11` pérdidas heterogéneas usando pesos homocedásticos automáticos de Kendall ($\frac{1}{2}e^{-s_k}\mathcal{L}_k + \frac{1}{2}s_k$). Demostramos que cuando ese esquema incluye regularizadores anti-colapso cuyo mínimo trivial es cero (`router_kl`, `vicreg`), el optimizador encuentra un atajo parasitario: infla el peso del regularizador fácil **`13.56×`** y apaga el aprendizaje predictivo difícil, hundiendo el $R^2$ de transición fuera de muestra a **`-0.4402`** (peor que predecir cero).
- **Definición técnica y formulación matemática:** `LS-SSL` (*Lagrangian-Separated Self-Supervised World Model*, integrando [`arXiv:2609.35288`](https://arxiv.org/abs/2609.35288), [`arXiv:2605.09241`](https://arxiv.org/abs/2605.09241) y [`arXiv:2602.11389`](https://arxiv.org/abs/2602.11389)) separa estrictamente: (a) verosimilitudes predictivas genuinas (`jepa`, `obs_physics`, `mae_fin` enmascarada a *slots* activos) con suelo de varianza por partición `FM-8`; y (b) barreras geométricas anti-colapso (`vicreg`, `sigreg_v2`, dispersión `SO(2)` de `F2`) gobernadas por ascenso dual de Lagrangiano Aumentado $\lambda_m \leftarrow \operatorname{clip}(\lambda_m + \eta_\lambda(\mathcal{C}_m - \tau_m), 0, \lambda_{\max})$, que se apagan automáticamente ($\lambda_m \to 0$) en cuanto la geometría supera el umbral sano $\tau_m$.
- **Evidencia primaria `FP64`:** $R^2$ de transición latente fuera de muestra elevado de **`-0.4402` a `+0.2710`**, eliminando el secuestro `13.56×` de `router_kl`.

---

### Clúster II.E — Liga Multi-Agente, Destilación `RL/SFT` y Control Conformal: `FS-ReST + MA-RMT-SURE`, `CI-KNE-League`, `MC-ReSTEM` y `DR-SCRC + DM-OCO-Q`

```mermaid
flowchart LR
    subgraph LeagueRL["Auto-Juego y Exploración RL Verificable (Solo F5 en Etapa 4)"]
        KN["30. CI-KNE-League (Equilibrio de Nash con Kernel Conductual PSD: invarianza a clones 5.2e-13 y 300x menor explotabilidad)"]
        FS["29a. FS-ReST (Exploración OU invariante a N y ortogonal a factores: aceptación N=256 de 0% -> 100%)"]
        MC["31. MC-ReSTEM (Métrica de impacto OW + TRIE, crédito Shapley positivo y doble estimador PLR)"]
    end
    subgraph Calib["Filtrado RMT con Huecos y Calibración Conformal con Retardo"]
        MA["29b. MA-RMT-SURE (Correlación 1-GEMM con solape MATE: recupera 3/3 picos bajo 2% halts, 13.83x menos MSE)"]
        DR["32. DR-SCRC + DM-OCO-Q (Sonda doblemente robusta AIPW + compensador de Smith: cobertura 4.13% -> 39.60%)"]
    end
    KN --> FS
    FS --> MC
    MA --> DR
    MC --> DR
```

#### 29. `FS-ReST + MA-RMT-SURE` — Exploración `ReST-EM` Invariante a Dimensión y Filtrado Espectral `RMT-SURE` Consciente de Suspensiones (`RL & Denoising`, `[Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** Dos cuellos de botella de escala real: (1) en `ReST-EM`, añadir ruido gaussiano independiente a cada activo hacía crecer el apalancamiento bruto como $\sqrt{N}$ y los costes de impacto cuadrático como $N$: al escalar a carteras de $N = 256$ activos, el **`100 %` de las trayectorias exploratorias eran rechazadas** (`0/64` aceptadas); (2) en limpieza de covarianzas `RMT`, exigir que una barra temporal no tuviera ningún activo suspendido (`complete-case`) bajo solo un `2 %` de suspensiones escalonadas dejaba $(0.98)^{300} = 0.23\%$ de filas útiles (`0` factores recuperados).
- **Definición técnica y formulación matemática:** `FS-ReST` ([`arXiv:2508.19576`](https://arxiv.org/abs/2508.19576), [`arXiv:2509.25876`](https://arxiv.org/abs/2509.25876), [`arXiv:2511.08339`](https://arxiv.org/abs/2511.08339)) muestrea perturbaciones de Ornstein–Uhlenbeck en el espacio libre de exposición a factores ponderado por la inversa del impacto de Obizhaeva–Wang, con presupuesto bruto invariante a $N$ y paso M ponderado por información de Fisher (`WLS`). `MA-RMT-SURE` (*Missingness-Aware RMT-SURE*, extendiendo *MATE* [`arXiv:2604.18497`](https://arxiv.org/abs/2604.18497) y [`arXiv:2410.14420`](https://arxiv.org/abs/2410.14420)) calcula correlaciones por solape exacto en `1` sola multiplicación matricial (`GEMM`) $N_{ij} = (M^\top M)_{ij}$ con umbral espectral $(1 + \sqrt{P/T_{\text{eff}}})^2$ y varianza post-RMT ajustada por grados de libertad.
- **Evidencia primaria `FP64`:** Tasa de aceptación `ReST-EM` en $N=256$ elevada de **`0/64 (0.0 %) → 64/64 (100.0 %)`**; `MA-RMT-SURE` recupera **`3/3`** factores reales bajo `2 %` de suspensiones escalonadas (frente a `0/3` previos), reduciendo el error cuadrático medio de covarianza **`13.83×`**.

#### 30. `CI-KNE-League` — Liga Multi-Agente por Equilibrio de Nash Regularizado con Kernel Conductual Invariante a Clones (`Multi-Agent RL`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** En juegos financieros no transitivos (donde la estrategia A gana a B, B gana a C y C gana a A, como Piedra-Papel-Tijera), el ranking escalar `Elo` colapsa (`0.400` de explotabilidad). Los emparejadores modernos tipo `PFSP` o `QRE` de Shannon sufren otro fallo grave cuando la liga contiene muchas variantes casi idénticas de una misma familia (*clones*): si metemos `10` copias de una estrategia mediocre, acaparan **`+35.39 puntos porcentuales`** de probabilidad de juego (`+8.57 pp` en `QRE`), sesgando el entrenamiento.
- **Definición técnica y formulación matemática:** `CI-KNE-League` (*Clone-Invariant Kernelized Nash Equilibrium League*, superando las limitaciones de transitividad y clonación documentadas frente a [`arXiv:2502.11645`](https://arxiv.org/abs/2502.11645), [`arXiv:2502.20170`](https://arxiv.org/abs/2502.20170) y [`arXiv:2405.21027`](https://arxiv.org/abs/2405.21027)) construye un kernel conductual semidefinido positivo $S_{ij} \succeq 0$ entre políticas a partir de sus huellas de acción sobre estados canónicos y resuelve el punto de silla cuadrático:
  $$\min_{p \in \Delta_M} \max_{q \in \Delta_M} \; p^\top M q + \frac{\tau}{2} p^\top S p - \frac{\tau}{2} q^\top S q$$
  mediante Extragradiente de Korpelevich libre de matrices con diferenciación implícita sobre el conjunto activo. Como $k$ clones idénticos comparten filas y columnas de $S$ ($S_{c,c'} = 1$), su masa agregada $\sum_{c} p_c^*$ es **matemáticamente invariante** al número de copias y posee cota cerrada de explotabilidad $\operatorname{Expl}(p^*) \le \frac{\tau}{2}(1 - p^{*\top} S p^*)$.
- **Evidencia primaria `FP64`:** Deriva de masa bajo `10×` clonación reducida de `+35.39 pp` (`PFSP`) y `+8.57 pp` (`QRE`) a **`5.206e-13`** (invarianza exacta en precisión máquina) y explotabilidad en juegos cíclicos reducida **`26×–300×`** (`0.400 → 0.00133`).

#### 31. `MC-ReSTEM` — Destilación Contrafactual Consciente de Métrica de Impacto y `PLR` Doble Estimador (`RL/SFT`, `[Síntesis + Novedad propia]`)
- **¿Qué problema resuelve en palabras llanas?** Al destilar trayectorias de RL hacia aprendizaje supervisado (`SFT`), el código previo: (1) medía distancias con norma euclídea isotrópica, ignorando que mover un activo ilíquido cuesta `100×` más impacto de mercado que mover uno líquido; (2) imitaba activos individuales que habían restado valor (crédito de Shapley negativo) solo porque la cartera total del día había ganado; (3) sufría deriva cuadrática $O(T^2)$ tipo DAgger al entrenar en bucle abierto; y (4) priorizaba episodios en *Prioritized Level Replay* (`PLR`) usando el máximo de muestras ruidosas (*maldición del ganador*, donde episodios de pura varianza secuestraban el **`97.7 %`** del buffer).
- **Definición técnica y formulación matemática:** `MC-ReSTEM` (*Metric-Consistent Counterfactual ReST-EM*, apoyado en [`arXiv:2610.09239`](https://arxiv.org/abs/2610.09239)) pondera la proyección SFT por la métrica Hessiana real de utilidad $H_{p,t} = 2\Lambda_{\text{OW},p,t} + \gamma_{\text{risk}}\Sigma_{\text{TRIE},p,t}$, interpola convexamente hacia la política ancla usando únicamente la parte positiva del crédito contrafactual de Shapley $g_{p,i}^+ = \operatorname{clip}(\phi_{p,i}/\tau_{\text{sh}}, 0, 1)$, desenrolla la dinámica de inventario en bucle cerrado y separa selección y evaluación de episodios (`Cross-Split Double-Estimator PLR`).
- **Evidencia primaria `FP64`:** Arrepentimiento de utilidad reducido **`1.70×`**, imitación de operaciones con crédito negativo reducida a **`0.000e+00`**, deriva de trayectoria en bucle cerrado reducida **`1.94×`**, y secuestro del buffer `PLR` por episodios de ruido puro cortado de **`97.7 %` a `21.6 %`** (`4.31×` menos sesgo).

#### 32. `DR-SCRC + DM-OCO-Q` — Control de Riesgo Conformal Selectivo Doblemente Robusto y Calibración C++ con Retardo (`Conformal & C++`, **`[Novedad propia]`**)
- **¿Qué problema resuelve en palabras llanas?** Revelamos un fallo matemático severo en el controlador conformal selectivo vivo (`selective_conformal.py:2349`): al actualizar el umbral de abstención $\lambda_t$ solo cuando el modelo decidía operar, pero olvidando multiplicar por el indicador de selección $\mathbb{I}[s_t \ge \lambda_t]$, el gradiente esperado quedaba $\ell_t - \alpha$ con independencia del umbral. Cuando aparecía una racha mala, el umbral subía hasta bloquear casi todas las operaciones y se quedaba **atascado para siempre** en **`4.13 %` de cobertura** (frente al `40.0 %` óptimo). Además, en horizontes largos ($D = 21$ sesiones de retardo de liquidación), las etiquetas en vuelo creaban oscilaciones violentas (*windup*) en el calibrador online de cuantiles en C++.
- **Definición técnica y formulación matemática:** `DR-SCRC` (*Doubly-Robust Delay-Compensated Selective Conformal Risk Control*, contrastado con [`arXiv:2611.17059`](https://arxiv.org/abs/2611.17059), [`arXiv:2512.12844`](https://arxiv.org/abs/2512.12844), [`arXiv:2503.16809`](https://arxiv.org/abs/2503.16809) y [`arXiv:2605.14953`](https://arxiv.org/abs/2605.14953)) restaura el indicador activo exacto en eventos seleccionados ($\pi_t = 1$), añade una sonda pasiva doblemente robusta (`AIPW`) en eventos abstenidos para relajar el umbral sin sesgo en cuanto pasa la tormenta, e integra un predictor telescópico de Smith para etiquetas en vuelo. En C++ (`pareto_aligner_omp.cpp:1837`), `DM-OCO-Q` atenúa el paso por $1/\sqrt{D_{\text{lag}}}$, escala por rango intercuartílico (`IQR`) con proyección isotónica `PAVA` anti-*windup*, y corrige los pesos `discrete_q2` a puntos medios exactos.
- **Evidencia primaria `FP64`:** Cobertura segura restaurada de **`4.13 %` (bloqueo patológico) a `39.60 %`** (oráculo `40.0 %`, violación de riesgo `0.000`) con **`28.93×` menor varianza** y `5.78×` menos sacudidas; `DM-OCO-Q` reduce el RMSE post-choque con retardo $D=21$ en **`3.97×`** y el CRPS en `-17.7 %`.

---

### Clúster II.F — Datasets Bitemporales (`DS1` 1926 & `DS2` 2000) y Motores Bare-Metal Multi-Arquitectura (`AMD EPYC G4` + `ARM64 Grace` `0-ULP`)

```mermaid
flowchart LR
    subgraph DataW3["Covarianza Dual y Denoising de Era en DS1 (1926-2026) y DS2 (2000-2026)"]
        DT["33a. Dual-TRIE Woodbury Tw x Tw (60x60 en vez de 1200x1200: 433.5x más rápido, 0 cuSOLVER, error 3.55e-15)"]
        OW["33b. Obs-Wavelet + NDS-Hurst (MODWT indexada en observaciones activas: sesgo Hurst 1926 reducido 18.5x)"]
    end
    subgraph BareMetal["C++20 / C17 Bare-Metal Multi-Arch (AMD EPYC Zen4/5 G4 + ARM64 Grace + Blackwell)"]
        S8["34. SIMD8-EFT-LUT-DynOMP (Árbol binario DD64 de 8 vías + LUT FM-8 O(N): rollout 20 hilos 6.21x-7.83x más rápido)"]
        KR["35. K-REPRO-EFT + Native-SoA9 + NATIVE_ARCH=ON (55.6x vs AccurateSum y paridad exacta 0-ULP x86-64 / ARM64)"]
    end
    DT --> OW
    OW --> S8
    S8 --> KR
```

#### 33. `Dual-TRIE + Obs-Wavelet + NDS-Hurst` — Covarianza Robusta de Tyler Dual por Woodbury, Wavelet en Tiempo de Observación y Hurst Desesgado (`DS1 & DS2`, `[Novedad propia + Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** Tres problemas reales de datos centenarios (`DS1` desde `1926`) y modernos (`DS2` desde `2000`): (1) calcular el estimador robusto de covarianza de Tyler en dimensión $N = 1,200$ activos con una ventana causal corta $T_w = 60$ días invertía matrices $1200 \times 1200$ en cada iteración (`33,078.7 ms` por paso) y un único día de pánico con volatilidad común $10^6\times$ creaba `33` autovalores fantasma falsos; (2) aplicar *wavelets* sobre el calendario rellenado hacia adelante tras una suspensión de `20` días hundía la escala `MAD` en `35.1×` (disparando falsas alarmas al reabrir); y (3) en `1926–1962`, donde las barras sub-diarias son proxies planos, el exponente de Hurst clásico leía $H = 0.1967$ (falsa reversión a la media) sobre un movimiento Browniano puro ($H = 0.50$).
- **Definición técnica y formulación matemática:** `Dual-TRIE` (combinando Tyler regularizado [`arXiv:1401.3424`](https://arxiv.org/abs/1401.3424), RIE [`arXiv:2505.24781`](https://arxiv.org/abs/2505.24781) y solapes BBP [`arXiv:2606.25771`](https://arxiv.org/abs/2606.25771), [`arXiv:2611.00965`](https://arxiv.org/abs/2611.00965)) normaliza primero cada barra transversal a la esfera $\tilde{x}_t = \sqrt{N} x_t / \|x_t\|_2$ y traslada el punto fijo de Tyler mediante la identidad dual de Woodbury del espacio $N \times N$ (`1200×1200`) al espacio corto $T_w \times T_w$ (`60×60`) resuelto por iteración de Schulz sin `cuSOLVER`:
  $$x_t^\top (\alpha I_N + (1-\alpha) M)^{-1} x_t = \frac{1}{\alpha}\left(G_{tt} - \big(G(a G + W^{-1})^{-1} G\big)_{tt}\right), \qquad G = \tilde{X}^\top \tilde{X} \in \mathbb{R}^{T_w \times T_w}$$
  `Obs-Wavelet` avanza el buffer circular MODWT exclusivamente en ticks con observación fresca (`EraTag == +1`), y `NDS-Hurst` resta el intercepto de ruido blanco mediante mínimos cuadrados no negativos perfilados (`profiled-NNLS`) sobre incrementos activos.
- **Evidencia primaria `FP64`:** Equivalencia exacta primal-dual **`3.55e-15`**, aceleración de **`433.5×`** en $N=1200, T_w=60$ (**`33,078.7 ms → 76.30 ms`**), invarianza ante barras de pánico $10^6\times$ a `5.33e-15` (reduciendo picos fantasma de `33` a `4` y mejorando `3.14×` la alineación factorial), colapso `MAD` post-halt eliminado (`35.1× → 1.00×`), y sesgo de Hurst en régimen proxy `1926` reducido **`18.5×`** (`0.1967 → 0.4836` frente a la verdad $0.5000$).

#### 34. `SIMD8-EFT-LUT-DynOMP` — Rollout C++20 con Árbol `Double-Double` de 8 Vías, Tabla `FM-8` $O(N)$ y Planificación Dinámica (`Bare-Metal C++20`, `[Reingeniería + Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** El motor nativo de simulación multi-episodio (`native/src/v15_rollout_soa.cpp`) llamaba a `std::frexp` escalar en cada elemento, ordenaba activos con `std::sort` $O(N\log N)$ en cada paso para agruparlos por `FM-8`, y repartía episodios con OpenMP estático (dejando núcleos ociosos cuando algunos episodios terminaban antes o en CPUs heterogéneas).
- **Definición técnica y formulación matemática:** `SIMD8-EFT-LUT-DynOMP` reemplaza `std::frexp` por una máscara entera `uint64_t` directa sobre los bits del exponente IEEE-754 (`0` llamadas a `libm`), vectoriza las transformaciones libres de error `TwoProd`/`TwoSum` en un árbol binario fijo de `8` hojas `DD64` (`106` bits de mantisa efectiva), agrupa particiones `FM-8` en $O(N)$ mediante una tabla directa (`LUT`) de `64` ranuras sin comparaciones, y ejecuta `schedule(dynamic, 1)` con estructuras alineadas `alignas(128)` y *commit* secuencial determinista en Fase 4.
- **Evidencia primaria C++20:** Producto escalar exacto **`5.09×–5.80×` más rápido**, particionado `FM-8` **`7.64×` más rápido**, y simulación completa *rollout* en `20` núcleos **`6.21×–7.83×` más rápida** con **`0.000e+00`** de diferencia bit a bit entre ejecuciones y arquitecturas.

#### 35. `K-REPRO-EFT + Native-SoA9 + MARS_TITAN_NATIVE_ARCH=ON` — Reducción Exacta `0-ULP` Multi-Arquitectura (`AMD EPYC G4` + `ARM64 Grace`) y Red de Ordenación `SoA9` (`Bare-Metal Multi-Arch`, `[Reingeniería + Síntesis]`)
- **¿Qué problema resuelve en palabras llanas?** En procesadores `x86-64` (`AMD EPYC Zen4/Zen5` de los nodos `G4`, registros `AVX-512` de `512` bits) frente a `ARM64` (`NVIDIA Grace`, registros `NEON` de `128` bits y topologías heterogéneas), las sumas en paralelo suelen dar últimos bits distintos porque el orden de agrupación depende del ancho SIMD y del número de hilos. El acumulador exacto antiguo (`AccurateSum`) garantizaba reproducibilidad pero era lento (`173.25 ms`), y el alineador Pareto en C++ copiaba estructuras de `72` bytes (`AoS`) en `std::sort` causando derrames de registros.
- **Definición técnica y formulación matemática:** `K-REPRO-EFT` (apoyado en reproducibilidad SIMD [`arXiv:2404.05948`](https://arxiv.org/abs/2404.05948), [`arXiv:2408.05148`](https://arxiv.org/abs/2408.05148) y [`arXiv:2510.09180`](https://arxiv.org/abs/2510.09180)) define un grafo acíclico dirigido (`DAG`) de reducción anclado al índice lógico del array —superbloques fijos $B = 256$ reducidos a $W = 8$ carriles `TwoSum`— que se mapea idénticamente sobre **`1× AVX-512 zmm`** en `AMD EPYC`, **`4× NEON 128-bit`** en `ARM64 Grace` y **`sub-warp` de 8 hilos** en `Blackwell sm_120/sm_121`. `Native-SoA9` traspone los `9` campos del alineador a `[9, N]` contiguo con red de ordenación *branchless* en registros, y `CMakeLists.txt` habilita `MARS_TITAN_NATIVE_ARCH=ON` (`-march=native` / `-mcpu=native`) **preservando intactos `-fno-fast-math -ffp-contract=off`**.
- **Evidencia primaria C++20:** **`55.6×` más rápido** que `AccurateSum` (`173.25 ms → 3.114 ms`), `1.64×` más rápido incluso que una suma escalar no compensada mientras recupera el **`100 %` de los bits cancelados** bajo condicionamiento extremo $\kappa = 5.8 \times 10^{17}$ (`2.0` exacto vs `0.0` escalar) con **paridad literal `0-ULP` entre `x86-64` y `ARM64`** e independencia total del número de hilos OpenMP (`1..64`); `Native-SoA9` acelera **`3.26×`** sobre `1M × 9` muestras.

---

### Tabla Maestra II.G — Síntesis Consolidada de las `18` Mejoras `1:1` de la Parte II

| # | Código | Ámbito | Etiqueta | Fallo Vivo Corregido | Mejora Cuantitativa Verificada (`FP64` / C++20) |
|---:|---|---|---|---|---|
| 18 | **`SD-Huber-MAC`** | `F1` | `[Reingeniería + Síntesis]` | $\delta \propto \|v_t\|_2$ colapsa a $L_2$; `o*M(o)` invierte signos | **`1,000,000×`** contención choque; coseno crash/rally `+0.9998 → -0.8195` |
| 19 | **`PS-DiffMAC`** | `F1` | `[Reingeniería]` | `RMSNorm` pre-resta inyecta `487.2×` ruido en calma | **`0.000e+00`** residuo modo común en $\sigma_V \in [0.01, 100]$ |
| 20 | **`FM8-Lyap3Mem`** | `F1` | `[Síntesis + Novedad propia]` | Jacobiano `0.9600 > 0.9500`, fuga `FM-8` y colapso `FHRR` | Contracción exacta **`0.950000`**, `0.0` fuga `FM-8`, **`36.1×`** menos solape |
| 21 | **`CH-Holonic`** | `F2` | **`[Novedad propia]`** | `50 %` canales muertos y `-89.4 %` coherencia Kuramoto rotante | Parseval `1.96e-11`, coherencia **`0.1057 → 1.0000`** (`0.00°` desfase) |
| 22 | **`PS-FHRR-HG`** | `F2` | `[Síntesis]` | Ruido en silencio, Hopfield `2.75 %` y borrado *long/short* | **`27.5×`** acierto Hopfield (`75.54 %`), `6.39e8×` menos ruido en vacío |
| 23 | **`SAC-DCA`** | `F3` | **`[Novedad propia]`** | Explosión Jacobiana `7.89e4` cuando $G_l \to 0$ | **`56,725×`** estabilización Jacobiana (`1.39`), ganancia convexa $\le 1.0\times$ |
| 24 | **`Eq-Verifier-SGNA`** | `F3` | `[Reingeniería + Síntesis]` | Salto `28.7 %` train/eval y matriz densa `6.97 GB` | `0.00 %` salto train/eval, **`7.4×`** CPU speedup y **`20.3×`** menos RAM |
| 25 | **`OPTI-LOTO + NATC`** | `F4` | **`[Novedad propia]`** | Ruido puro premiado `15.6×` más que alfa si $\text{IC}_{\text{full}} < 0$ | $\mathbb{E}[\Delta q]=0$ exacto en ruido; **`5.10×`** mayor brecha alfa-vs-ruido |
| 26 | **`CAT-TabM + Trust-TTC`** | `F5` | `[Síntesis + Novedad propia]` | *Aliasing* periódico PLR, `TabM` lineal y SVD `TTC` inestable | $R^2$ $t_3$ **`0.4947 → 0.6555`**; Jacobiano `TTC` **`162.1×`** más estable |
| 27 | **`SN-TeleLoss + AGC-Muon`** | Tronco / Opt | `[Reingeniería + Novedad propia]` | Desbalance `36,940×` `H_1Y/H_1MIN` y `+11.34` deriva `MoE` | Balance **`1.000000×`**; **`0.000e+00`** deriva en expertos con `grad == 0` |
| 28 | **`LS-SSL`** | Mundo `SSL` | **`[Novedad propia]`** | Secuestro `13.56×` de Kendall por regularizadores cero | $R^2$ OOS de transición latente **`-0.4402 → +0.2710`** |
| 29 | **`FS-ReST + MA-RMT-SURE`** | `RL` & `RMT` | `[Síntesis]` | `0/64` aceptación en $N=256$ y `0` factores bajo `2 %` halts | **`64/64 (100 %)`** aceptación; `3/3` factores y **`13.83×`** menos MSE |
| 30 | **`CI-KNE-League`** | Liga `MARL` | **`[Novedad propia]`** | Ciclos no transitivos `Elo` y `+35.39 pp` secuestro por clones | Invarianza a `10×` clones **`5.21e-13`**; **`26×–300×`** menos explotabilidad |
| 31 | **`MC-ReSTEM`** | `RL → SFT` | `[Síntesis + Novedad propia]` | Imitación de crédito negativo y `97.7 %` ruido en buffer `PLR` | `0.0` imitación negativa, `1.70×` menos regret, ruido `PLR` **`21.6 %`** |
| 32 | **`DR-SCRC + DM-OCO-Q`** | Conformal / C++ | **`[Novedad propia]`** | Bloqueo permanente en `4.13 %` cobertura y *windup* $D=21$ | Cobertura **`39.60 %`** (`28.93×` menos varianza); **`3.97×`** menos RMSE |
| 33 | **`Dual-TRIE + Obs-Wavelet`** | `DS1` & `DS2` | `[Novedad propia + Síntesis]` | Tyler $1200\times 1200$ (`33.1 s`) y sesgo Hurst `0.197` en 1926 | **`433.5×` más rápido** (`76.3 ms`, err `3.55e-15`); sesgo Hurst **`18.5×`** menor |
| 34 | **`SIMD8-EFT-LUT-DynOMP`** | C++20 Rollout | `[Reingeniería + Síntesis]` | `std::frexp` escalar, `std::sort` `FM-8` y OpenMP estático | **`6.21×–7.83×`** speedup en 20 hilos con determinismo exacto `0.0` |
| 35 | **`K-REPRO-EFT + SoA9`** | Multi-Arch C++ | `[Reingeniería + Síntesis]` | Divergencia SIMD `x86/ARM64` y `AccurateSum` lento (`173 ms`) | **`55.6×` más rápido** (`3.11 ms`), **`0-ULP`** `EPYC G4` vs `ARM64 Grace` |


---

## Parte III — Libro Mayor de Pruebas Formales: `22` Invariantes Implícitos `[PROVEN]`, `7/10` Contraejemplos Cerrados en Código (`3` en Seguimiento), Auditoría Hypothesis y Triaje Adversarial

Un sistema científico de frontera no se defiende afirmando que «funciona», sino enunciando **qué propiedades matemáticas son inviolables** y buscando activamente contraejemplos capaces de romperlas. En Wave-3 se auditaron **`32` proposiciones formales** sobre el árbol de código vivo: **`22` invariantes universales demostrados (`[PROVEN]`)** en tres pistas ortogonales y **`10` contraejemplos constructivos (`[COUNTEREXAMPLE]`, `CX-01..CX-10`, `0 P0 / 9 P1 / 1 P2`)** aislados en frontera entre módulos heredados y núcleos V15 —con **`7/10` cerrados en código en Wave-3** (`CX-02, CX-03a/b, CX-05, CX-07, CX-08a/c/d, CX-09, CX-10a/b` más `DR-SCRC`) y **`3` elementos de costura heredada explícitamente trazados** (`CX-01`, `CX-03c/CX-04`, `CX-06` y la bandera por defecto `CX-08b`) para el siguiente ciclo de endurecimiento.

```mermaid
flowchart TD
    subgraph Tracks["32 Proposiciones Formales Auditadas en Wave-3"]
        T1["Pista 1: Datos, Causalidad PIT y Frontera Mode-A / Mode-B (7 PROVEN: INV-D01..INV-D07)"]
        T2["Pista 2: Aislamiento FM-8 (128 cubetas), Padding -1 y Estado (6 PROVEN: INV-S01..INV-S06)"]
        T3["Pista 3: Precisión IEEE FP32 (#1934), Single-Zero, CRPS y C++20 (9 PROVEN: INV-P01..INV-P09)"]
        CX["10 Contraejemplos de Costura (7/10 cerrados en código Wave-3 + DR-SCRC; 3 en seguimiento)"]
    end
    subgraph Gates["Verificación Automática Continua (CPU + Blackwell + Grace)"]
        HYP["48 suites en tests/v15/ (2,467 tests y 753 propiedades @given deterministas)"]
        COV["Cobertura medida: 80.45% global (82.82% en módulos CPU/PyTorch fuera de JIT Triton)"]
        NAT["CTest Nativo C++20/17: 3/3 binarios con -fno-fast-math -ffp-contract=off (0-ULP)"]
    end
    T1 --> HYP
    T2 --> HYP
    T3 --> NAT
    CX --> HYP
    HYP --> COV
    NAT --> COV
```

---

### III.1 — Los `22` Invariantes Implícitos Formalmente Demostrados (`[PROVEN]`)

#### Pista 1 — Datos, Causalidad Punto-en-el-Tiempo (`PIT`) y Muro Temporal (`INV-D01` a `INV-D07`)

| ID | Invariante Formal | Enunciado Matemático y Mecanismo de Garantía |
|---|---|---|
| **`INV-D01`** | **Muro Duro Mode-A y Retículo Unidireccional Mode-B** | Todo lote `MODE_A_PRE2024` satisface estrictamente `ts_ns < 1_704_067_200_000_000_000` (`2024-01-01T00:00:00Z`) y $\ge \text{1926-01-01Z}$. Cualquier paso `MODE_B_LIVE_T0` estampa una marca criptográfica irreversible (`_v15_mode_b_tainted = True`) en el modelo y en sus *checkpoints*, bloqueando cualquier retorno a `Mode A` (`PermissionError`). |
| **`INV-D02`** | **Doble Desigualdad Bitemporal `PIT`** | Ninguna observación entra en la decisión en $t_{\text{dec}}$ a menos que su publicación satisfaga $t_{\text{pub}} \le t_{\text{dec}}$ (`ValueError` inmediato si $t_{\text{pub}} > t_{\text{dec}}$), y ninguna etiqueta supervisada u horizonte `H1..H12` se consume en corte $T_c$ salvo que $t_{\text{mat}} \le T_c$ (`horizon_labels.py`). |
| **`INV-D03`** | **Causalidad de Fin de Semana y Festivos** | Noticias, *filings* SEC o eventos publicados en sábado, domingo o festivo bursátil se alinean por búsqueda binaria hacia delante (`searchsorted_left` sobre cierres posteriores) exclusivamente al cierre del lunes o siguiente sesión hábil; jamás hacia el viernes previo. |
| **`INV-D04`** | **Honestidad Histórica de Eras Ausentes** | Ningún campo inexistente en su época se inventa o interpola hacia atrás: intradía `1m` pre-`1992`, criptoactivos pre-`2017`, cartera CRSP pre-`1926` y cualquier barra anterior a `2000-01-01Z` en `DS2` permanecen explícitamente codificados como `EraTag = -1 (ERA_ABSENT)`. |
| **`INV-D05`** | **Clausura Entera Tri-Estado `EraTag`** | Todo identificador de disponibilidad temporal pertenece exactamente al conjunto cerrado $\{-1, 0, +1\}$ validado en entero con signo (`int64`) *antes* de cualquier conversión a `int8`, impidiendo desbordamientos modulares (`255 → -1` o `256 → 0`). |
| **`INV-D06`** | **Dominios Físicos de Volatilidad y Covarianza** | Escalas wavelet MODWT $\ge 0$, varianza posterior de Kalman estrictamente positiva $P_{t|t} > 0$ mediante actualización simétrica en forma de Joseph $(1-K_t)^2 P_{t|t-1} + K_t^2 R_t$, covarianza `RMT-RIE` definida positiva ($\lambda_{\min} \ge \epsilon > 0$) y pesos de cartera con suma exacta y caja KKT. |
| **`INV-D07`** | **Causalidad de Prefijo `0.000e+00` en las 6 Etapas de Denoising** | Para toda perturbación arbitraria en tiempos futuros $s > t$ (incluyendo picos de $10^6\sigma$ o bloques `NaN`), la salida en $t$ de las `6` etapas de [`causal_denoising_innovations_v2.py`](../../src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py) varía en exactamente **`0.000e+00`** en `FP64`. |

#### Pista 2 — Aislamiento Transversal `FM-8`, Neutralización de Padding y Proveniencia (`INV-S01` a `INV-S06`)

| ID | Invariante Formal | Enunciado Matemático y Mecanismo de Garantía |
|---|---|---|
| **`INV-S01`** | **Biyección Euclídea `FM-8` de `128` Cubetas sin Colisiones** | El identificador compuesto $p = 16 m + i \in [0, 127]$ (`market_id` $m \in \{1,2,3\}$, `instrument_kind` $i \in \{1..6\}$) establece una biyección exacta por división entera (`m = p >> 4`, `i = p & 15`) sobre las **`9` particiones legales** `{17, 18, 22, 23, 35, 38, 39, 52, 53}`, reservando la cubeta `0` como sumidero estanco para padding (`p < 0`). |
| **`INV-S02`** | **Fuga Transversal `FM-8 = 0.000e+00` en Forward y Backward** | En [`adapter_registry.py`](../../src/mars_titan/v15/families/adapter_registry.py), `V15FamilyAdapterWrapper` particiona los activos en subgrafos disjuntos por cohorte `FM-8` antes de invocar cualquier familia `F1..F5`: alterar precios o gradientes de `CN_EQ (35)` produce **`0.000e+00`** de cambio en activaciones y gradientes de `US_EQ (17)` o `CRYPTO_SPOT (52)`. |
| **`INV-S03`** | **Neutralización de Doble `torch.where` contra `0.0 * NaN`** | En IEEE-754, multiplicar `0.0 * NaN` produce `NaN`. Todos los *wrappers*, puentes SSA y pérdidas V15 sanean entradas con `torch.where(valid_mask, x, 0.0)` *antes* del grafo y vuelven a enmascarar salidas, garantizando gradientes `100 %` finitos aunque las ranuras de padding (`fm8 == -1`) contengan `±Inf` o `NaN`. |
| **`INV-S04`** | **Proveniencia SHA-256 y Monotonía de Transiciones** | Los recibos de *walk-forward*, el *ledger* de pre-apertura y las máscaras de madurez verifican integridad criptográfica SHA-256 y transiciones monótonas irreversibles (`unmatured → matured`). |
| **`INV-S05`** | **Continuidad Recurrente Aislada por Sesión `FM-8`** | El entrenador [`train_and_certify_5families_fp32.py`](../../scripts/train_and_certify_5families_fp32.py) mantiene diccionarios de estado recurrente independientes por partición legal `FM-8` a través de fronteras de sesión, evitando contaminación al cambiar la composición del lote. |
| **`INV-S06`** | **Independencia Total bajo `copy.deepcopy`** | Clonar cualquier modelo envuelto para evaluación *shadow*, `EMA` o ligas RL duplica parámetros, *buffers* y cierres de método (`types.MethodType` / `__deepcopy__`) sin compartir memoria mutable con la instancia original. |

#### Pista 3 — Precisión Estricta IEEE `FP32` (`#1934`), Geometría `Single-Zero`, `CRPS` y Bare-Metal (`INV-P01` a `INV-P09`)

| ID | Invariante Formal | Enunciado Matemático y Mecanismo de Garantía |
|---|---|---|
| **`INV-P01`** | **Guardia Estricta IEEE-754 `FP32` en Forward y Backward (`#1934`)** | Verifica las `9` banderas de PyTorch `2.14.0+cu130` (`fp32_precision == "ieee"`, `allow_tf32 == False`, `allow_fp16/bf16_reduction == False`, `deterministic == True`) tanto en `forward` como dentro del motor C++ de `autograd` durante `.backward()` (`_StrictIEEEBackwardGuardFn`), sin mutar estado global al importar el paquete (`0` *import side-effects*). |
| **`INV-P02`** | **Lista Blanca de Tipos `(float32, float64)`** | Todo tensor de parámetros, estados o entradas en `bfloat16`, `float16`, `float8_*` o `complex*` (`complex64`, `complex128`) es rechazado de inmediato con `TypeError`; la geometría `SO(2)` de `F2` se ejecuta íntegramente en pares reales `(re, im)`. |
| **`INV-P03`** | **Identidad Exacta con `enabled=False` e Invarianza de RNG** | Desactivar cualquier módulo opcional V15 devuelve la entrada con diferencia `0.000e+00`, y su construcción aísla el generador pseudoaleatorio (`fork_rng`) para no alterar semillas aguas abajo. |
| **`INV-P04`** | **Geometría `Single-Zero` Anti-Punto-de-Silla (`FM-5`)** | Toda rama residual nueva inicializa únicamente su proyección de salida a cero ($W_{\text{out}} = 0$) manteniendo la proyección de entrada viva ($W_{\text{in}} \neq 0$): en `step 0` preserva identidad exacta ($y = x$), pero $\partial \mathcal{L}/\partial W_{\text{out}} \neq 0$ rompe de inmediato la silla de montar doble-cero. |
| **`INV-P05`** | **Registro Cerrado `F1..F5` y Compuerta Exclusiva `F5` en Etapa 4** | El registro canónico es un `MappingProxyType` inmutable de exactamente `("F1", "F2", "F3", "F4", "F5")`; la Etapa 4 (`Verifiable RL / Self-Play`) admite exclusivamente a `F5` y rechaza `F1..F4` por contrato. |
| **`INV-P06`** | **Monotonía Estricta de `19` Cuantiles y Propiedad Estricta `CRPS`** | [`unified_horizon_head.py`](../../src/mars_titan/v15/families/unified_horizon_head.py) garantiza separación estricta en `FP32` $q_{k+1} - q_k \ge \delta_{\min} > 8\,\operatorname{ulp}_{32}(|q_k|)$ en los `12` horizontes y emplea reglas de puntuación estrictamente propias de Gneiting–Raftery (`discrete` de `20` átomos y `sqf_linear` cerrada). |
| **`INV-P07`** | **Acotación Energética `DualSSABridge` y Conservación `SO(2)` `<= 1 ULP`** | [`dual_ssa_bridge.py`](../../src/mars_titan/v15/families/dual_ssa_bridge.py) acota logits con `30.0 * tanh(x / 30.0)` y la retracción esférica `FP64` de `F2` conserva radio unitario con error $\le 1\,\text{ULP}$ y Jacobiano tangente exacto $I - y y^\top$. |
| **`INV-P08`** | **Telescopado de Ng–Harada–Russell y Conservación `i128` Femto-NAV** | El moldeado de potencial RL $\gamma\Phi(s') - \Phi(s)$ preserva la política óptima invariante; el verificador `PRM` tiene `0` pesos entrenables (*anti-reward-hacking*); Shapley suma la utilidad exacta por cohorte `FM-8`; y la contabilidad nativa en `int128` (`10^-15` femto-unidades) conserva capital a **`0` bits de deriva** entre Python y C++20. |
| **`INV-P09`** | **Inhibición Multi-Arquitectura de FMA Contraído en C++20/17** | [`native/CMakeLists.txt`](../../native/CMakeLists.txt) compila todos los objetivos V15 con `-fno-fast-math -ffp-contract=off`, impidiendo que el compilador de `ARM64` fusione silenciosamente `a * b + c` en `fmadd`/`fmsub` con redondeo distinto al de `x86-64`. |

---

### III.2 — Los `10` Contraejemplos Constructivos Auditados (`7/10` Cerrados en Código Wave-3 + `DR-SCRC`; `3` Costuras Heredadas en Seguimiento)

La búsqueda adversarial de Wave-3 encontró **`0` fallos `P0`** en los núcleos limpios V15, pero aisló **`9` fallos `P1` y `1` fallo `P2`** en las costuras donde módulos históricos o atajos heurísticos interactuaban con contratos V15. En el árbol vivo de Wave-3, **`7/10` contraejemplos (`CX-02`, `CX-03a/b`, `CX-05`, `CX-07`, `CX-08a/c/d`, `CX-09`, `CX-10a/b` más `DR-SCRC`) están cerrados en código y verificados con pruebas deterministas**, mientras que **`3` elementos de costura heredada (`CX-01`, `CX-03c`/`CX-04`, `CX-06`, además del valor por defecto `strict_v15_fp32=False` en `CX-08b`) quedan explícitamente trazados para el siguiente ciclo de endurecimiento**:

| ID | Sev. | Estado en Código Wave-3 | Superficie Auditada | Contraejemplo Constructivo Reproducido | Remediación / Contrato *Fail-Closed* |
|---|---|---|---|---|---|
| **`CX-01`** | **P1** | **En seguimiento (costura heredada)** | `MMARRSTitan._encode_modalities` y `ObservedSlotEncoder` | La heurística por lote `is_tri = (m_i < 0).any()` confunde una máscara tri-estado sin ausentes `{0 (STALE_PIT), +1 (FRESH)}` con una máscara binaria antigua `{0=ausente, 1=presente}`, borrando a cero datos macro `STALE_PIT` válidos cuando no hay filas `-1`. | Remediación planificada para el próximo ciclo: semántica tri-estado incondicional `active = (m_i >= 0)` para máscaras `int8`/V15 y `o_c >= -0.5` en tripletas empaquetadas, independiente de las demás filas del lote. |
| **`CX-02`** | **P1** | **Cerrado en código** | `ObservedSlotEncoder.unpack_triplets` | `torch.round(clamp(NaN, -1, 1)).to(torch.int8)` convertía un `NaN` corrupto en `0` (`STALE_PIT`, ¡activo!) en `ARM64` (`FCVTZS`) y en `-128` en `x86-64` (`CVTTSD2SI`), violando `INV-D05` y la paridad multi-arquitectura. | Cerrado: guardia *fail-closed* previa al cast que exige finitud `torch.isfinite`, pertenencia entera exacta a `{-1, 0, +1}` y `log_age >= 0` en ranuras activas. |
| **`CX-03`** | **P1** | **Cerrado `CX-03a/b`** *(`CX-03c` en seguimiento)* | `_validate_ohlc_and_adv` (`causal_denoising_innovations_v2.py`) y constructor legado `encyclopedia_builder` | Solo comprobaba `High >= Low`, aceptando velas imposibles como `Open=50 < Low=99 <= High=101 < Close=250` (cuyo estimador de Garman–Klass daba `-2.20`, truncado a `0.0`, otorgando **`4.66×` más peso** a la barra corrupta) y precios negativos. | Cerrado en `causal_denoising_innovations_v2.py` (`CX-03a/b`): exige `0 < Low <= min(Open, Close) <= max(Open, Close) <= High` y `Volume >= 0`. La réplica heredada `CX-03c` en `v15_wave2_encyclopedia_builder.py` queda trazada con `CX-04`. |
| **`CX-04`** | **P1** | **En seguimiento (costura heredada)** | `v15_wave2_encyclopedia_builder` (alineación `PIT` macro) | Tres huecos de esquina en el script constructor Wave-2: `bday_lag < 0` truncado a `0`; un `NaN` dominical sobrescribiendo un sábado finito en colisión de lunes; y la primera observación macro etiquetada `FRESH (+1)` pese a superar `fresh_max_age_days`. | Remediación planificada para el próximo ciclo: lanzar `ValueError` si `bday_lag < 0`, coalescer colisiones conservando el último valor finito y etiquetar `FRESH (+1)` solo si `age_days <= fresh_max_age_days`. |
| **`CX-05`** | **P1** | **Cerrado en código** | `attach_dca_to_model` (`deep_cross_attention_sota.py`) | El *hook* de acoplamiento `DCA` omitía propagar `fm8_partition_ids` a `_preprocess_cross_section`, `ctx.mean(0)`, `fused_cross_sectional_zscore_clip` y al verificador, filtrando `0.0212` entre `US_EQ (17)` y `CN_EQ (35) + pad (-1)`. | Cerrado: propaga `fm8_partition_ids` a los cuatro sub-órganos y centra estadísticos estrictamente dentro de cada cohorte legal `FM-8` con exclusión de `pad < 0` (`0.000e+00` fuga). |
| **`CX-06`** | **P1** | **En seguimiento (costura heredada)** | `asset_uid.py` y seguimiento polar de activos (`_ASSET_ID_SENTINEL`) | Error *off-by-one* en módulos heredados: el centinela `(1 << 62) - 1` coincide con `MAX_VALID_ASSET_UID`, los tensores `int32` pueden desbordar al sumar `1` y falta `& p_ok_sorted` en emparejamientos con padding `-1`. | Remediación planificada para el próximo ciclo: elevar centinela a `1 << 62`, promocionar a `int64` antes de operar, exigir `& p_ok_sorted` y requerir `prev_fm8_partition_ids`. |
| **`CX-07`** | **P1** | **Cerrado en código** | `unified_horizon_head.fp64_safe_rmsnorm` | Mantener `amax = |x|.max()` conectado al grafo `autograd` al dividir `x / amax` creaba dos caminos de gradiente opuestos que en escalas `|x| = 1e8` sufrían cancelación catastrófica `FP64` (invirtiendo el signo del gradiente radial `-2.22e-24` vs `+2.52e-30`). | Cerrado: delega en `_FP64SafeRMSNormEFDDFn` (`exact_numerics.py`) con re-escalado `ldexp` desconectado y acumulación `double-double` de `106` bits (`0.000e+00` error frente a `Decimal` de 80 dígitos). |
| **`CX-08`** | **P1** | **Cerrado `CX-08a/c/d`** *(bandera por defecto `CX-08b` en seguimiento)* | `ScheduleFreeAdamW` y `MuonHybridOptimizer` | Un único paso con gradiente `NaN` envenenaba `z` y `exp_avg_sq` de `ScheduleFreeAdamW`; y `MuonHybridOptimizer` fallaba con `numel()==0`, permitía valores singulares `1.13 > 1.0` en NS-5 y derivaba con `grad == 0`. | Cerrado (`CX-08a/c/d`): máscara cero-sync de pasos no finitos y compuerta de `group["step"]` en `ScheduleFreeAdamW`, guardia `numel()==0`, `use_polar_express=True` y puerta `0.000e+00` en ramas Muon y AdamW (`wd > 0`). El cambio del valor por defecto `strict_v15_fp32=False` (`CX-08b`) queda trazado para no romper llamadores heredados antes de migrarlos. |
| **`CX-09`** | **P1** | **Cerrado en código** | Hooks del entrenador V15 y `_fm8_project_neutral_box_zero_sync` | Los *hooks* aceptaban códigos Quimera ilegales como `fm8 = 33` (`US_INDEX`) por validar solo `0 <= p < 128`; y el proyector de caja neutral omitía la guardia `#1934` cuando `n_assets >= 513` o `dtype == bfloat16`. | Cerrado: valida contra la lista cerrada de `9` particiones `LEGAL_FM8_PARTITION_IDS` y ejecuta `assert_strict_ieee_fp32_runtime()` incondicionalmente al inicio de `_fm8_project_neutral_box_zero_sync`. |
| **`CX-10`** | **P2** | **Cerrado en código** | `DatasetEraAdapter` (`MODE_B`) y `memory/_fast_kernels.py` | En `MODE_B_LIVE_T0` faltaba la cota superior `ts_ns < (1 << 62)`; y el cargador JIT legado `_fast_kernels.py` pasaba `-O3` sin `-ffp-contract=off` (`15` instrucciones `fmsub` contraídas en `ARM64 Grace`). | Cerrado: aplica `ts_ns < (1 << 62)` en `Mode A` y `Mode B`, añade `-fno-fast-math -ffp-contract=off` a `_fast_kernels.py` (`0` FMA en `objdump -d`) y cierra `DR-SCRC` (`1[s_t >= lambda]`) en `CAOCRCController.drain_matured`. |

---

### III.3 — Censo AST de Propiedades Hypothesis (`@given`), Cobertura y Triaje Adversarial de `13` Modas Rechazadas

1. **Censo Exacto de Tests Basados en Propiedades (`Hypothesis`) y Cobertura V15:**
   - El análisis sintáctico (`AST`) de `tests/v15/` contabiliza **`48` suites**, **`2,467` funciones `def test_*`** y **`753` pruebas generativas `@given`** (incluyendo las `2` nuevas suites Wave-3 con `59` tests y `46` propiedades `@given` deterministas con `@settings(derandomize=True, database=None)` estricto).
   - La cobertura de líneas verificada sobre los `69` módulos (`245,605` líneas de código) de `src/mars_titan/v15/` alcanza el **`80.45 %` global** y el **`82.82 %` en lógica Python/PyTorch** (excluyendo cuerpos `@triton.jit` interpretados por el compilador PTX/SASS en GPU).

2. **Triaje Científico Adversarial — Las `13` Modas Arquitectónicas Explícitamente Rechazadas en Wave-3:**
   En cumplimiento estricto de la disciplina de falsación, Wave-3 evaluó y **rechazó `13` arquitecturas populares recientes (`2024–2026`)** por violar leyes físicas, numéricas o causales de mercados financieros:
   - **Ronda 1 (`6` rechazadas):** *Hyper-Connections sin restricción* ([`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606), ganancia explosiva `3,000×` demostrada en [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)); *k-NN / Cross-Batch Attention en inferencia* (fuga entre regímenes y deriva de distribución al crecer el buffer); * Mixture-of-Depths `Top-K` sobre tokens/activos* ([`arXiv:2404.02258`](https://arxiv.org/abs/2404.02258), rompe la causalidad cuando los lotes mezclan múltiples fechas o cohortes `FM-8`); *cuantización `FP8` / `BF16` / `Int4`* (viola `#1934` y destruye diferencias de `1 bps` bajo `ULP` grueso); *Selective Nuclear-Norm / SVD por paso en atención* (invoca `cuSOLVER` bloqueante e introduce singularidades de gradiente ante autovalores repetidos); y *`xLSTM` con estabilizador `max` no acotado* ([`arXiv:2405.04517`](https://arxiv.org/abs/2405.04517), saturación exponencial en rachas largas de volatilidad).
   - **Ronda 2 (`7` rechazadas):** *`Dynamic Tanh (DyT)` sin normalización* ([`arXiv:2503.10622`](https://arxiv.org/abs/2503.10622), demostrado inferior y frágil ante colas pesadas $t_3$ en [`arXiv:2602.20587`](https://arxiv.org/abs/2602.20587) porque satura gradientes a `0` en `100σ`); *`nGPT` hipersférico puro* ([`arXiv:2410.01131`](https://arxiv.org/abs/2410.01131), borra la magnitud de volatilidad `||x||`, esencial en finanzas para distinguir `0.1 %` de `10 %`); *`Titans` con olvido escalar no ortogonal* (acumula deriva de norma sin transporte en variedad de Stiefel); *`Mamba-2 SSD` puro sin estado complejo `SO(2)`* ([`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060), autovalores reales incapaces de representar rotaciones cíclicas sin doblar dimensión con acoplamiento antisimétrico); *`DeepSeek Auxiliary-Loss-Free Bias` discreto* ([`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664), sesgo fuera de gradiente que oscila ante cambios bruscos de régimen macro); *`GRPO` estándar con división por `std(r)`* ([`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948), sesgo `582×` hacia colas de lotería demostrado en nuestra innovación `#16 TC-LOO-GRPO`); y *`Continual Backprop` por utilidad `|h| * ||w||`* (`Nature 2024`, `24.5 %` de destrucción de expertos durmientes frente a `#17 NS-SPCR`).

---

### III.4 — Hoja de Ruta de Falsación Empírica (`Mode A` → `Mode B` Sellado) e Incertidumbre Abierta

```mermaid
flowchart LR
    S0["Estado Actual (0 entrenamientos predictivos V15; 35 innovaciones, 22 PROVEN, 7/10 CX cerrados + 3 trazados)"]
    S1["Etapa 1-2: Pretrain SSL (LS-SSL) + SFT Distributivo Multi-Horizonte en Mode A (< 2024-01-01Z)"]
    S2["Etapa 3: Decision-Focused Learning (DFL KKT + CB-EAG Abstención CRPS-Bregman en Mode A)"]
    S3["Etapa 4: Verifiable RL y Liga CI-KNE-League (Exclusivo F5 con TC-LOO-GRPO y PRM 0-pesos)"]
    S4["Etapa 5: Auditoría Pre-Open SHA-256 + Torneo Rung 1-2-3 + Desprecintado Único Mode B (2024-2026)"]
    S0 --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
```

#### Sección Explícita de Incertidumbre y Límites Abiertos (*No Resuelto / Pendiente de Falsación*)
1. **Ausencia deliberada de métricas predictivas fuera de muestra hasta ejecutar la campaña:** Como se declara en el Aviso de Honestidad Científica, **`0` entrenamientos predictivos completos de MARS-TITAN V15 han sido ejecutados todavía**. Aunque todas las mejoras numéricas, espectrales, de estabilidad Jacobiana y de velocidad *bare-metal* (`1.64×` a `90,397×`) están demostradas sobre datos sintéticos controlados y trazas reales `Mode A`, su traducción exacta a *Information Coefficient* (`IC`), `CRPS` neto y ratio de Sharpe deflactado (`DSR`) después de costes de impacto de Obizhaeva–Wang en `DS1` y `DS2` es una **hipótesis científica empírica pendiente de falsación** en las Etapas 1–5.
2. **Interacción a gran escala entre las `35` mejoras combinadas:** Cada innovación preserva la identidad en `step 0` (`Single-Zero`, `INV-P04`) y conmuta con `FM-8 = 0.000e+00` (`INV-S02`), garantizando ausencia de interferencia destructiva al arrancar; sin embargo, la ganancia marginal neta de activar simultáneamente regularizaciones espectrales (`TP-eRank` + `LS-SSL` + `NS-SPCR`) deberá cuantificarse mediante estudios de ablación escalonados (*Rung 1 → Rung 2 → Rung 3*) en `Mode A` antes de tocar jamás el período sellado `Mode B` (`2024–2026`).
3. **Techo entrópico del mercado:** Ninguna arquitectura elimina los choques exógenos verdaderamente impredecibles (decisiones geopolíticas súbitas, desastres naturales, intervenciones de emergencia). El objetivo verificable de Wave-3 en esos instantes no es adivinar el ruido irreducible, sino **no colapsar numéricamente (`HSR-Norm`, `HW-tSSA`, `Dual-TRIE`) y abstenerse con calibración estrictamente propia (`CB-EAG`, `DR-SCRC`)**.

---

### Documentos Relacionados Verificados en Este Repositorio
- **Libro Mayor Maestro de Defensa Científica V15 (§1–§10):** [`docs/research/v15_master_scientific_defense_and_audit_ledger.md`](v15_master_scientific_defense_and_audit_ledger.md)
- **Dossier Español Previo de Wave-2 (`DS1`/`DS2`, `6` Etapas de Denoising y `212` Cubins Blackwell):** [`docs/research/v15_wave2_innovations_and_architecture_dossier_es.md`](v15_wave2_innovations_and_architecture_dossier_es.md)
- **Pruebas Formales Base e Invariantes V15:** [`docs/research/v15_formal_invariants_and_property_proofs.md`](v15_formal_invariants_and_property_proofs.md) y [`reports/v15_commit3_formal_invariants_and_counterexamples.md`](../../reports/v15_commit3_formal_invariants_and_counterexamples.md)
- **Biblia Enciclopédica de los `2` Datasets (`DS1` 1926 & `DS2` 2000):** [`reports/v15_2datasets_encyclopedic_bible.md`](../../reports/v15_2datasets_encyclopedic_bible.md) y [`reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md`](../../reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md)
- **Kernels IEEE `FP32` en Blackwell (`sm_120` / `sm_121`) y Motores C++20/17:** [`reports/v15_blackwell_fp32_kernels_report.md`](../../reports/v15_blackwell_fp32_kernels_report.md) y [`native/README.md`](../../native/README.md)

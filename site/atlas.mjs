// Atlas canónico de arquitectura, datasets bitemporales y hardware bare-metal de MARS-TITAN V15.
// Módulo puro sin acceso a red ni mutaciones globales, verificable directamente desde Node.js.

export const SCIENTIFIC_STATUS = Object.freeze({
  version: "V15 Wave-3",
  predictiveTrainingsExecuted: 0,
  modeACutoffIso: "2024-01-01T00:00:00Z",
  modeACutoffNs: "1704067200000000000",
  modeBSealed: true,
  canonicalFamiliesCount: 5,
  bitemporalDatasetsCount: 2,
  legalFm8PartitionsCount: 9,
  fm8BucketsTotal: 128,
  wave3InnovationsCount: 35,
  provenInvariantsCount: 22,
  closedCounterexamplesCount: 7,
  trackedLegacySeamCounterexamplesCount: 3,
  auditedCounterexamplesTotal: 10,
  blackwellVerifiedCubins: 212,
  v15TestSuitesCount: 48,
  v15TestsCount: 2467,
  v15HypothesisPropertiesCount: 753,
  honestyHeadline: "0 entrenamientos predictivos V15 ejecutados aún · Mode B (2024+) 100 % sellado",
  entropyExplanation:
    "Los mercados financieros presentan un suelo irreducible de entropía de Bayes y Shannon muy alto (R² diario típico entre 0,1 % y 0,5 %), por lo que multiplicar por 400x o 500x el acierto predictivo crudo fuera de muestra es físicamente imposible. Todos los multiplicadores verificados en V15 (1,64x a 90.397x) miden estabilidad numérica FP64, contracción espectral de Jacobianos, filtrado causal de microestructura y aceleración bare-metal en IEEE FP32 estricto (#1934) y C++20.",
});

export const LEGAL_FM8_PARTITIONS = Object.freeze([
  { id: 17, code: "US_EQ", market: "EE. UU.", instrument: "Acciones (CRSP / SEC XBRL)" },
  { id: 18, code: "US_ETF", market: "EE. UU.", instrument: "ETFs e índices negociables" },
  { id: 22, code: "US_FUT", market: "EE. UU.", instrument: "Futuros líquidos" },
  { id: 23, code: "US_OPT", market: "EE. UU.", instrument: "Opciones y superficie implícita" },
  { id: 35, code: "CN_EQ", market: "China", instrument: "Acciones A (SSE / SZSE / CNINFO)" },
  { id: 38, code: "CN_FUT", market: "China", instrument: "Futuros domésticos" },
  { id: 39, code: "CN_OPT", market: "China", instrument: "Opciones domésticas" },
  { id: 52, code: "CRYPTO_SPOT", market: "Cripto", instrument: "Pares spot 24/7 sin sesgo de supervivencia" },
  { id: 53, code: "CRYPTO_PERP", market: "Cripto", instrument: "Futuros perpetuos y financiación" },
]);

export const SHARED_ORGANS = Object.freeze([
  {
    name: "V15CausalDenoisingPipeline",
    modulePath: "src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py",
    role: "Purificación causal de 6 etapas antes del codificador",
    guarantee: "Causalidad de prefijo exacta 0.000e+00 (INV-D07) y supresión de varianza de microestructura 78,08x en DS2 real.",
  },
  {
    name: "DatasetEraAdapter",
    modulePath: "src/mars_titan/v15/families/dataset_era_adapter.py",
    role: "Alineación bitemporal DS1/DS2 y proyección nula NIPE-Era",
    guarantee: "Tri-estado EraTag {-1, 0, +1} cerrado (INV-D05) y coseno representacional 1930 vs 2023 elevado de 0,415 a 0,991.",
  },
  {
    name: "DualSSABridge",
    modulePath: "src/mars_titan/v15/families/dual_ssa_bridge.py",
    role: "Puente espectral selectivo temporal y transversal",
    guarantee: "Atención Student-t 50 %-breakdown (HW-tSSA), cuerda bitemporal BM-DC-RoPE (2,22e-16 a 100 años) y softcap=30,0.",
  },
  {
    name: "UnifiedHorizonHead",
    modulePath: "src/mars_titan/v15/families/unified_horizon_head.py",
    role: "Cabezal distributivo de 12 horizontes x 19 cuantiles + ruina",
    guarantee: "Monotonía estricta > 8 ULP32 (INV-P06), pérdida telescópica SN-TeleLoss (1,000x H_1Y/H_1MIN) y abstención CB-EAG.",
  },
  {
    name: "V15Wave3ArchitectureSuite",
    modulePath: "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py",
    role: "Contratos matemáticos transversales Wave-3 para F1..F5",
    guarantee: "HSR-Norm (90.397x), ST-PeriNorm (994,8x), ConicGLU (Lipschitz 1,0998*tau), Single-Zero W_out=0 y guardia #1934.",
  },
]);

export const CANONICAL_FAMILIES = Object.freeze([
  {
    id: "F1",
    shortLabel: "F1 · Titans MAC",
    title: "Familia F1: Titans Memory-As-Context y Memoria Neuromodulada de 3 Niveles",
    paradigm: "Memoria rápida en tiempo de inferencia sobre variedad de Stiefel + atención diferencial emparejada en escala",
    stage4RlEligible: false,
    stageGateLabel: "Etapas 1-3 y 5 (Etapa 4 RL reservada en exclusiva a F5 por INV-P05)",
    equation: "M_t = M_{t-1}(I - eta_t v_t v_t^T) - xi_t grad_L_Huber(M_{t-1}; k_t, v_t),   y_t = o_t + W_out(o_t * tanh(W_g m_t + b_g) + m_t)",
    equationNote: "Transporte ortogonal de Householder proyectivo (PHDM-TTT) con escala Huber estrictamente anterior a t y puerta impar Single-Zero.",
    organs: [
      { code: "PHDM-TTT", role: "Transporte Householder", detail: "Olvido direccional en variedad de Stiefel (traza acotada 1,0000)" },
      { code: "SD-Huber-MAC", role: "Memoria Huber causal < t", detail: "Contención 1.000.000x ante choque 10^6 sigma y simetría impar" },
      { code: "PS-DiffMAC", role: "Atención diferencial post-resta", detail: "Residuo de modo común 0.000e+00 en volatilidad 0,01..100" },
      { code: "FM8-Lyap3Mem", role: "3 escalas neuromoduladas", detail: "Contracción exacta de Lyapunov 0,950000 y claves SO(2) pi/4" },
    ],
    metrics: [
      { label: "Contención de gradiente en flash crash", value: "1.000.000x", detail: "Escala log-RMS causal hat_rho_{t-1} independiente de ||v_t||" },
      { label: "Separación coseno crash (-100s) vs rally (+100s)", value: "-0,8195", detail: "Corrige inversión cuadrática par previa (+0,9998)" },
      { label: "Cancelación de ruido común PS-DiffMAC", value: "0.000e+00", detail: "Elimina 487,2x de ruido fantasma en regímenes de baja volatilidad" },
      { label: "Radio espectral de memoria 3-niveles", value: "0,950000", detail: "Cota de Lyapunov exacta con 0.000e+00 de fuga entre cohortes FM-8" },
    ],
  },
  {
    id: "F2",
    shortLabel: "F2 · Holonic SO(2)",
    title: "Familia F2: Holonic Behavioral SSM e Hipergrafo Holográfico FHRR en SO(2) Real",
    paradigm: "Geometría complejo-hermítica C^P isomorfa a R^{2P} en pares reales (re, im) sin dtypes complex*",
    stage4RlEligible: false,
    stageGateLabel: "Etapas 1-3 y 5 (100 % pares reales IEEE FP32/FP64 bajo INV-P02 y #1934)",
    equation: "<u, v>_{C,g} = Sum_{i in g}(u_re v_re + u_im v_im) + i Sum_{i in g}(u_re v_im - u_im v_re),   z_bar_t = (1 - gamma) e^{i omega_hat_t} z_bar_{t-1} + gamma z_t",
    equationNote: "Novedad propia CH-Holonic: ortogonalización de Gram-Schmidt hermítica en 3 escalas + parámetro de orden de Kuramoto en marco rotante.",
    organs: [
      { code: "CH-Holonic", role: "Gram-Schmidt hermítico 3 vías", detail: "Descomposición macro + sector + idio con Parseval 1,96e-11" },
      { code: "Kuramoto-SO(2)", role: "Transporte paralelo rotante", detail: "Coherencia R = 1,0000 y 0,0000 grados de retraso en onda rotante" },
      { code: "PS-FHRR-Unbind", role: "Desenlace radial suave", detail: "Puerta c_p = r^2 / (r^2 + tau^2): 6,39e8x menos ruido en silencio" },
      { code: "Dual-Laplacian-HG", role: "Hipergrafo Hopfield + spread", detail: "Temperatura beta*sqrt(D/64) (75,54 % acierto) y rama pasa-alta" },
    ],
    metrics: [
      { label: "Coherencia de Kuramoto bajo rotación sectorial", value: "1,0000", detail: "Sube desde 0,1057 (error de fase reducido de 54,0° a 0,0000°)" },
      { label: "Conservación energética de Parseval", value: "1,96e-11", detail: "100 % de canales (re, im) activos sin pérdida del 50 % imaginario" },
      { label: "Recuperación asociativa Hopfield (D = 512)", value: "27,5x", detail: "Precisión elevada de 2,75 % a 75,54 % con máscara FM-8 estricta" },
      { label: "Retracción geodésica en variedad SO(2)", value: "<= 1 ULP", detail: "Determinante .rn.f64 no contraído sin inversiones colineales" },
    ],
  },
  {
    id: "F3",
    shortLabel: "F3 · Looped DCA/MoE",
    title: "Familia F3: Looped Transformer Contractivo, Deep Cross-Attention y MoE Continuo",
    paradigm: " Iteración de punto fijo Krasnoselskii-Mann no expansiva + atención en profundidad convexa y grafo disperso cero-sync",
    stage4RlEligible: false,
    stageGateLabel: "Etapas 1-3 y 5 (Razonamiento recurrente acotado rho(J) <= 1 sin explosión por profundidad)",
    equation: "z^{(k+1)} = (1 - alpha_k) z^{(k)} + alpha_k T_cayley(z^{(k)}; x),   g_tilde_l = G_l / sqrt(||G_l||_RMS^2 + tau_ref^2 ||h^{(0)}||_RMS^2 + eps)",
    equationNote: "Novedad propia SAC-DCA combinada con KM-FPR, CSC-Loop, enrutador exacto-K CKS-MoE y lectura de equilibrio de Boltzmann.",
    organs: [
      { code: "KM-FPR + CSC-Loop", role: "Bucle contractivo rho(J) <= 1", detail: "Elimina amplificaciones de 38,7x y 3,28x al iterar en inferencia" },
      { code: "CKS-MoE", role: "Enrutador continuo exacto-K", detail: "Proyección C^1 con soporte exacto K y 0,0000 fuga de expertos ruido" },
      { code: "SAC-DCA", role: "Atención en profundidad convexa", detail: "Denominador anclado a h^(0): Jacobiano 56.725x más estable" },
      { code: "Eq-Verifier-SGNA", role: "Boltzmann + grafo O(N*K_e)", detail: "0,00 % brecha train/eval, 7,4x más rápido en CPU y 20,3x menos RAM" },
    ],
    metrics: [
      { label: "Estabilización Jacobiana en convergencia (SAC-DCA)", value: "56.725x", detail: "Norma reducida de 7,888e4 a 1,3906 cuando los deltas G_l -> 0" },
      { label: "Consistencia de parada MoR entre train y eval", value: "0,00 %", detail: "Elimina el salto de 28,70 % del umbral discreto argmax" },
      { label: "Ahorro de memoria RAM FP64 en N = 10.370 activos", value: "20,3x", detail: "Baja de 6,97 GB densos a 343,7 MB dispersos con 0 llamadas .item()" },
      { label: "Fuga de ruido fuera de distribución en CKS-MoE", value: "0,0000", detail: "Frente a 20,7 % de masa residual en softmax denso bajo choque OOD" },
    ],
  },
  {
    id: "F4",
    shortLabel: "F4 · Liquid 32-Tools",
    title: "Familia F4: Liquid Neural ODE Isométrico y Arsenal Cognitivo de 32 Herramientas",
    paradigm: "Flujo continuo en grupo ortogonal especial SO(n) por transformada de Cayley + atribución marginal ortogonalizada",
    stage4RlEligible: false,
    stageGateLabel: "Etapas 1-3 y 5 (Integración multi-flujo con conservación exacta de norma)",
    equation: "Q(A) = (I - A)(I + A)^{-1} in SO(n),   Delta_q_{p,j} = <a_hat_{p,j}, y_hat_p> - <a_hat_{p,j}, u_hat_{p,-j}><u_hat_{p,-j}, y_hat_p>",
    equationNote: "Novedad propia OPTI-LOTO + NATC: elimina el teorema de inversión de signo cuando el comité global tiene correlación negativa.",
    organs: [
      { code: "ISO-mHC", role: "Conexiones múltiples de Cayley", detail: "Matriz antisimétrica A^T = -A con ||Q||_2 = 1,000000 exacto" },
      { code: "Liquid-ODE-Core", role: "Constantes de tiempo adaptativas", detail: "Integración estable en intervalos irregulares y cierres de mercado" },
      { code: "OPTI-LOTO", role: "Crédito marginal ortogonal", detail: "E[Delta_q] = 0 exacto sobre ruido blanco aunque IC_full < 0" },
      { code: "NATC-Consensus", role: "Consenso direccional y radial", detail: "Combina fase angular y acuerdo log-radial con energía leaky" },
    ],
    metrics: [
      { label: "Separación acumulada especialista real vs ruido", value: "5,10x", detail: "Brecha en 200 sesiones ampliada de +0,044 a +0,223 sin inversión" },
      { label: "Premio espurio a herramienta de ruido puro", value: "0,000", detail: "Corrige inversión previa de 15,6x (+2,975 a ruido vs +0,191 a alfa)" },
      { label: "Conservación espectral de flujo residual ISO-mHC", value: "1,000000", detail: "Frente a ganancias explosivas de hasta 3.000x en Hyper-Connections libres" },
      { label: "Aislamiento transversal de atribución por mercado", value: "0.000e+00", detail: "Estandarización unitaria ejecutada estrictamente por cohorte FM-8" },
    ],
  },
  {
    id: "F5",
    shortLabel: "F5 · Tabular & RL Apex",
    title: "Familia F5: Tabular & Agentic Apex (Única Familia Habilitada en RL Verificable Etapa 4)",
    paradigm: "Compactificación armónica biyectiva sin aliasing + ensemble TabM no lineal + liga de Nash invariante a clones",
    stage4RlEligible: true,
    stageGateLabel: "Etapas 1-5 completas · ÚNICA familia autorizada en Etapa 4 (Verifiable RL y Self-Play, INV-P05)",
    equation: "u_{i,f} = (2/pi) arctan(asinh(x_{i,f} / sigma_f)),   min_p max_q  p^T M q + (tau/2) p^T S p - (tau/2) q^T S q",
    equationNote: "Combina CAT-TabM, calibración en test Coupled-Schulz sin cuSOLVER (Trust-TTC), TC-LOO-GRPO y liga CI-KNE-League.",
    organs: [
      { code: "CAT-TabM", role: "Compactificación + TabM GELU", detail: "Elimina aliasing periódico PLR y sube R^2 bajo t_3 a 0,6555" },
      { code: "Trust-TTC", role: "Calibración test Coupled-Schulz", detail: "0 llamadas cuSOLVER y Jacobiano 162,1x más suave (527,3 -> 3,25)" },
      { code: "TC-LOO-GRPO", role: "Ventaja LOO truncada sin 1/std", detail: "Reduce 582x el sesgo hacia colas de lotería con PRM de 0 pesos" },
      { code: "CI-KNE-League", role: "Equilibrio de Nash con kernel S", detail: "Invarianza a 10x clones (5,21e-13) y 26x-300x menor explotabilidad" },
    ],
    metrics: [
      { label: "R² fuera de muestra en colas pesadas Student-t3", value: "0,6555", detail: "Mejora frente a 0,4947 del ensemble TabM linealizado previo" },
      { label: "Estabilidad Jacobiana de calibración Trust-TTC", value: "162,1x", detail: "Iteración matricial polinómica en FP32 puro sin SVD bloqueante" },
      { label: "Supresión de sesgo de lotería en RL (TC-LOO-GRPO)", value: "582x", detail: "Elimina la penalización inversa por varianza en regímenes calmados" },
      { label: "Invarianza a clonación 10x en liga multi-agente", value: "5,21e-13", detail: "Frente a +35,39 puntos porcentuales de secuestro en PFSP clásico" },
    ],
  },
]);

export const BITEMPORAL_DATASETS = Object.freeze([
  {
    id: "DS1",
    shortLabel: "DS1 · Century (1926-2026)",
    title: "DS1: Century Continuous Edition (1926 -> HOY, 100 Años Bitemporales)",
    span: "1926-01-02 a 2026 (Mode A < 2024-01-01T00:00:00Z · Mode B 2024+ sellado)",
    filesCount: "2.163 ficheros autónomos (0 symlinks)",
    sizeGib: "10,5435 GiB base + overlays ZSTD Wave-2 (231,5 MiB)",
    shaPrefix: "54105045...",
    purpose:
      "Estudiar memoria secular a través de la Gran Depresión (1929), estanflación (1973), lunes negro (1987), burbuja punto-com (2000), crisis global (2008) y pandemia (2020) sin inventar jamás modalidades inexistentes en su época (INV-D04).",
    segments: [
      { label: "1926-1962 · CRSP diario + macro base", x: 24, w: 230, tone: "era-historic", note: "Intradía y cripto en EraTag = -1 (ausencia histórica honesta)" },
      { label: "1963-1991 · Expansión fundamental PIT", x: 258, w: 185, tone: "era-mid", note: "Alineación NIPE-Era (coseno 1930 vs 2023: 0,991)" },
      { label: "1992-2016 · Apertura CN + intradía 1m", x: 447, w: 195, tone: "era-modern", note: "SSE/SZSE causal y rescate de 3,93B barras de 1 minuto" },
      { label: "2017-2023 · Multimodal + cripto Mode A", x: 646, w: 154, tone: "era-full", note: "9 cohortes FM-8 activas (< 2024-01-01Z)" },
      { label: "2024-2026 · Mode B SELLADO", x: 806, w: 130, tone: "era-sealed", note: "Bloqueado por _v15_mode_b_tainted" },
    ],
    highlights: [
      { label: "Celdas NaN activas tras purificación", value: "0", detail: "758.354 NaN crudos convertidos a semántica exacta EraTag {-1, 0, +1}" },
      { label: "Sesgo de supervivencia US Y2K deslistadas", value: "99,85 %", detail: "655 de 656 emisores deslistados recuperados con retornos de liquidación" },
      { label: "Corrección de sesgo de Hurst en proxy 1926", value: "18,5x", detail: "NDS-Hurst restaura H = 0,4836 (verdad Browniana 0,50 vs 0,1967 previo)" },
      { label: "Alineación inter-siglo NIPE-Era (1930 vs 2023)", value: "0,991", detail: "Evita el derrumbe de varianza por bloques legítimamente ausentes" },
    ],
  },
  {
    id: "DS2",
    shortLabel: "DS2 · Modern Multimodal (2000-2026)",
    title: "DS2: Modern Multimodal Edition (2000 -> HOY, Alta Densidad PIT)",
    span: "2000-01-03 a 2026 (Mode A < 2024-01-01T00:00:00Z · Mode B 2024+ sellado)",
    filesCount: "446 ficheros autónomos (0 symlinks)",
    sizeGib: "8,2351 GiB base + 1.257 features ortogonales FP64",
    shaPrefix: "1e3b42cc...",
    purpose:
      "Maximizar riqueza multimodal simultánea (precios ajustados y crudos, intradía multi-escala desde 1 minuto, textos regulatorios SEC XBRL / CNINFO con marca de segundo exacto, curvas macro PIT y 431 pares cripto) bajo covarianza robusta Dual-TRIE.",
    segments: [
      { label: "Pre-2000 · Prohibido por contrato INV-D04", x: 24, w: 150, tone: "era-absent", note: "Rechazo inmediato si ts < 2000-01-01Z" },
      { label: "2000-2016 · US + CN A-Shares + Intradía + XBRL", x: 178, w: 380, tone: "era-modern", note: "Vie+Sáb+Dom -> cierre del lunes (728.011 eventos US rescatados)" },
      { label: "2017-2023 · Multimodal completo + 431 Cripto Mode A", x: 562, w: 238, tone: "era-full", note: "1.257 features ortogonales FP64 (max |r| = 0,9988 < 0,999)" },
      { label: "2024-2026 · Mode B SELLADO", x: 806, w: 130, tone: "era-sealed", note: "497 tickers US y 629 sesiones CN listos y precintados" },
    ],
    highlights: [
      { label: "Reparaciones reversibles bit-exactas binary64", value: "43.892", detail: "Libro contable auditado (BRK-A, PetroChina USD, vencimiento TEDRATE)" },
      { label: "Aceleración covarianza robusta Dual-TRIE", value: "433,5x", detail: "Identidad de Woodbury 60x60 en 76,3 ms vs 33.078,7 ms (error 3,55e-15)" },
      { label: "Supresión de ruido causal de 6 etapas", value: "78,08x", detail: "Curtosis reducida de 6,69 a 1,14 con 0.000e+00 de fuga futura" },
      { label: "Cobertura conformal selectiva DR-SCRC", value: "39,60 %", detail: "Corrige el bloqueo patológico del 4,13 % con 28,93x menor varianza" },
    ],
  },
]);

export const HARDWARE_MATRIX = Object.freeze([
  {
    id: "g4-epyc-rtx6000",
    shortLabel: "G4 · AMD EPYC + RTX PRO 6000",
    title: "Nodo Cloud G4: AMD EPYC Zen4/Zen5 (x86-64) + NVIDIA RTX PRO 6000 Blackwell (sm_120)",
    cpuArch: "x86-64 AMD EPYC Zen4/Zen5 · Registros SIMD AVX-512 (1 x zmm de 512 bits = 8 carriles FP64)",
    gpuArch: "NVIDIA RTX PRO 6000 Blackwell Server Edition · 96 GB GDDR7 ECC · Compute Capability sm_120",
    configPath: "configs/hardware/rtx_pro_6000_96gb_fp32_strict.json",
    precisionContract: "fp32_precision='ieee' (#1934) · 0 instrucciones TF32/BF16/FP16/FP8 · -fno-fast-math -ffp-contract=off + MARS_TITAN_NATIVE_ARCH=ON",
    metrics: [
      { label: "Paridad cruzada de reducción K-REPRO-EFT vs ARM64", value: "0-ULP", detail: "Superbloques B=256 anclados a índice idénticos a Grace NEON" },
      { label: "Aceleración K-REPRO-EFT frente a AccurateSum", value: "55,6x", detail: "3,114 ms vs 173,25 ms recuperando el 100 % de bits en kappa = 5,8e17" },
      { label: "Rollout C++20 SIMD8-EFT-LUT-DynOMP (20 núcleos)", value: "6,21x-7,83x", detail: "LUT FM-8 O(N) sin std::sort y cero llamadas escalares a std::frexp" },
      { label: "Capacidad máxima en IEEE FP32 estricto sin cuantizar", value: "Hasta 4B", detail: "Escalera verificada hasta ~78 GiB VRAM sin degradar mantisa de 24 bits" },
    ],
  },
  {
    id: "dgx-grace-gb10",
    shortLabel: "DGX Spark · ARM64 Grace + GB10",
    title: "Estación Local DGX Spark: ARM64 NVIDIA Grace + GB10 Grace-Blackwell (sm_121)",
    cpuArch: "ARM64 NVIDIA Grace (20 núcleos ARMv9) · 4 x registros NEON de 128 bits + OpenMP dinámico sin bloqueo heterogéneo",
    gpuArch: "NVIDIA GB10 Grace-Blackwell · 128 GB memoria unificada coherente · Compute Capability sm_121",
    configPath: "configs/hardware/dgx_gb10_128gb_fp32_strict.json",
    precisionContract: "212 cubins auditados con cuobjdump (44/44 tl.dot input_precision='ieee', 0 fma contraído no autorizado en C++20/17)",
    metrics: [
      { label: "Aceleración PretrainCUDAGraphRunner cero-sync", value: "71,5x-103,6x", detail: "365,46 ms -> 3,527 ms eliminando 1.578 sincronizaciones host/paso" },
      { label: "Kernel Triton FE-2 Chan-Welford RevIN causal", value: "62,9x-66,4x", detail: "Reduce consumo de VRAM 9,96x con guarda exacta de cotangente cero" },
      { label: "Simulador C++20 WorldStepperV3SoA (i128 femto-NAV)", value: "994x-2.551x", detail: "0 bits de deriva SHA-256 entre 1 hilo, 16 hilos y referencia Python" },
      { label: "Kernel Triton K3-CRPS-FZ0 (Dekker Double-Single)", value: "11,0x-22,5x", detail: "Aritmética .rn.f32 compensada con SMEM <= 91.456 B y 0 B stack spill" },
    ],
  },
  {
    id: "hopper-h100",
    shortLabel: "Data-Center · NVIDIA H100 (sm_90)",
    title: "Respaldo Data-Center Hopper: Host IEEE-754 + NVIDIA H100 HBM3 (sm_90)",
    cpuArch: "Host x86-64 / ARM64 bajo el mismo árbol CMake -fno-fast-math -ffp-contract=off",
    gpuArch: "NVIDIA H100 SXM / PCIe · 80 GB HBM3 · Compute Capability sm_90 con TensorFloat-32 bloqueado por hardware-guard",
    configPath: "src/mars_titan/v15/contracts/types.py",
    precisionContract: "Guardia _StrictIEEEBackwardGuardFn activa en forward y en motor C++ autograd backward (allow_tf32 = False incondicional)",
    metrics: [
      { label: "Banderas IEEE-754 auditadas en arranque limpio", value: "9 / 9", detail: "Cero mutación global al importar mars_titan.v15 (INV-P01)" },
      { label: "Aislamiento transversal FM-8 en 128 cubetas", value: "0.000e+00", detail: "Subgrafos disjuntos por mercado e instrumento en forward y backward" },
      { label: "Cobertura verificada del núcleo V15 (69 módulos)", value: "80,45 %", detail: "82,82 % en lógica Python/PyTorch y 753 propiedades Hypothesis @given (48 suites)" },
      { label: "Alineador Pareto Native-SoA9 (1M x 9 muestras)", value: "3,26x", detail: "Red de ordenación branchless en 9 registros sin derrames a pila" },
    ],
  },
]);

export function getFamily(id) {
  return CANONICAL_FAMILIES.find(item => item.id === id) ?? CANONICAL_FAMILIES[0];
}

export function getDataset(id) {
  return BITEMPORAL_DATASETS.find(item => item.id === id) ?? BITEMPORAL_DATASETS[0];
}

export function getHardware(id) {
  return HARDWARE_MATRIX.find(item => item.id === id) ?? HARDWARE_MATRIX[0];
}

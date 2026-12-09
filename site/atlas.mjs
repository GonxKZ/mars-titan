// Atlas canónico de arquitectura, datasets bitemporales, explorador Blackwell 500M/1B/4B
// y mediciones reales verificadas en nuestra DGX Spark (MARS-TITAN V15 Ola 5).
// Módulo puro sin acceso a red ni mutaciones globales, verificable directamente desde Node.js.

const GIB = 1024 ** 3;

export const SCIENTIFIC_STATUS = Object.freeze({
  version: "V15 Ola 5 (DGX Spark)",
  predictiveTrainingsExecuted: 0,
  controlledModeACertifications: 5,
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
  wave4TritonCommitCubins: 24,
  wave5TritonTwoSumCubins: 6,
  v15TestSuitesCount: 64,
  v15TestsCount: 2890,
  v15HypothesisPropertiesCount: 1005,
  honestyHeadline:
    "0 campañas definitivas sobre DS1/DS2 completos ejecutadas aún · Periodo 2024+ 100 % sellado · Verificado en vivo en DGX Spark (NVIDIA GB10 <= 117 GiB): 55 épocas F1..F5, núcleo Triton 35-42x más rápido, 1B/4B sin OOM y RL C++20 106,48x (16/16 mundos bit-exactos)",
  entropyExplanation:
    "Los mercados financieros reales presentan un ruido de fondo muy elevado (predictibilidad diaria teórica de 0,1 % a 0,5 %), por lo que multiplicar por cientos de veces el acierto crudo de retornos es físicamente imposible. Todas las pruebas controladas previas a 2024 en la DGX Spark verifican exactitud numérica en 32/64 bits, estabilidad a 55 épocas, 225/225 métricas finitas, +0 B al evaluar promedios, aceleración real en GPU/C++20 y dimensionado dinámico DS1/DS2 antes de lanzar los entrenamientos completos.",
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
    guarantee: "Atención Student-t 50 %-breakdown (HW-tSSA), cuerda bitemporal BM-DC-RoPE (2,22e-16 a 100 años) y 0 host-syncs ATen.",
  },
  {
    name: "UnifiedHorizonHead",
    modulePath: "src/mars_titan/v15/families/unified_horizon_head.py",
    role: "Cabezal distributivo de 12 horizontes x 19 cuantiles + ruina",
    guarantee: "Monotonía estricta > 8 ULP32 (INV-P06), uhh_default_zero_sync_pass = True (5/5) y abstención CB-EAG.",
  },
  {
    name: "V15Wave3ArchitectureSuite",
    modulePath: "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py",
    role: "Contratos matemáticos transversales Wave-3 para F1..F5",
    guarantee: "HSR-Norm (90.397x), ST-PeriNorm (994,8x), ConicGLU (Lipschitz 1,0998*tau), Cayley-Schulz elevado (-93,75 % FP64) y precisión exacta de 32/64 bits.",
  },
  {
    name: "V15Wave4LossAndTraceSuite",
    modulePath: "src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py",
    role: "Geometría Wave-4 (IGDLR, SpecLip, HED) y TraceHub cero-sync",
    guarantee: "10/10 órganos con gradientes finitos en 35 ép y 1B, TraceMask 0x0000 (175/175), 5/5 ledgers SHA-256 verificados y 0 B CPU en meta 4B.",
  },
]);

export const V15_STACK_NODES = Object.freeze([
  {
    id: "ds-pit",
    x: 16,
    y: 26,
    w: 164,
    h: 72,
    code: "DS1 / DS2 PIT",
    short: "Bitemporal < 2024Z",
    title: "Datasets Bitemporales Autónomos DS1 (1926-2026) y DS2 (2000-2026)",
    stage: "Entrada sellada Mode A",
    modulePath: "src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py",
    before: "758.354 celdas NaN crudas, sesgo de supervivencia pre-2000 y riesgo de contaminación 2024+.",
    after: "DS2_US_2008_GFC SHA-256 bit-idéntico (dce5578f...81ed0f), max_epoch_day 14162 < 19723, Mode B 100 % sellado y 78,08x supresión causal de microestructura.",
    metrics: [
      { label: "Sello Mode B (2024+)", value: "100 % sellado" },
      { label: "Fuga futura (INV-D07)", value: "0.000e+00" },
      { label: "Supresión ruido DS2", value: "78,08x" },
    ],
  },
  {
    id: "era-adapter",
    x: 204,
    y: 26,
    w: 164,
    h: 72,
    code: "EraAdapter",
    short: "NIPE-Era + FM-8",
    title: "DatasetEraAdapter y Aislamiento Transversal FM-8 (128 Cubetas)",
    stage: "Alineación inter-siglo",
    modulePath: "src/mars_titan/v15/families/dataset_era_adapter.py",
    before: "Colapso de varianza por bloques ausentes (coseno 1930 vs 2023 = 0,415) e interferencia cruzada US/CN.",
    after: "EraTag tri-estado {-1, 0, +1} cerrado, NIPE-Era eleva coseno 1930/2023 a 0,991 y FM-8 aísla 9 cohortes legales en 128 cubetas con 0.000e+00 de fuga.",
    metrics: [
      { label: "Coseno 1930 vs 2023", value: "0,415 -> 0,991" },
      { label: "Fuga transversal FM-8", value: "0.000e+00" },
      { label: "Gradientes 1B finitos", value: "0 NaN (10/10)" },
    ],
  },
  {
    id: "dual-ssa",
    x: 392,
    y: 26,
    w: 170,
    h: 72,
    code: "DualSSA (0-sync)",
    short: "HW-tSSA + BM-DC-RoPE",
    title: "DualSSABridge Espectral (Temporal + Transversal, 0 Host-Sync ATen)",
    stage: "Atención subcuadrática",
    modulePath: "src/mars_titan/v15/kernels/ssa_temporal.py",
    before: "1.282 sincronizaciones CPU-GPU (170,9 ms/paso) y 1.526 lanzamientos por atención (111,2 ms en D=64, 46,7 ms en D=2048).",
    after: "0 sincronizaciones en 5/5 familias y nuevo núcleo Triton FP64 en 3 partes (159 bits en registros, 0 .ftz): 35-42x más rápido en D=64 (2,64 ms), 18-19x en D=2048 (2,56 ms) y 94,4 % menos lanzamientos (85).",
    metrics: [
      { label: "Host-syncs ATen sesión", value: "264..580 -> 0" },
      { label: "Núcleo Triton TwoSum 3-partes", value: "35-42x más rápido" },
      { label: "Lanzamientos por llamada", value: "1.526 -> 85 (-94,4 %)" },
    ],
  },
  {
    id: "families-core",
    x: 586,
    y: 26,
    w: 170,
    h: 72,
    code: "F1..F5 Core",
    short: "5 Familias Canónicas",
    title: "Cinco Familias Arquitectónicas Canónicas (F1 a F5, 500M / 1B / 4B)",
    stage: "Núcleo representacional",
    modulePath: "src/mars_titan/v15/families/adapter_registry.py",
    before: "Antes de la vectorización, F5 tardaba 2.917,5 s en 35 épocas (281.692 lanzamientos, 628,1 MiB) y fallaba por falta de memoria a 1B en 60,91 GiB.",
    after: "F5 acelera 3,61x (808,6 s) y baja 5,01x en VRAM (125,4 MiB); en Ola 5 supera 55 épocas sin sobresaltos (0,93-1,14x), 1B_F1 corre en 5,91 s/paso y 1B_F5 en 23,51 GiB (5,80 s/paso, 0 fallos).",
    metrics: [
      { label: "F5 35-ép tiempo pared", value: "2.917,5s -> 808,6s" },
      { label: "F5 35-ép VRAM pico", value: "628,1 -> 125,4 MiB" },
      { label: "1B_F5 enfriamiento", value: "OOM -> 23,51 GiB" },
    ],
  },
  {
    id: "wave3-suite",
    x: 780,
    y: 26,
    w: 164,
    h: 72,
    code: "Wave-3 (KMFPR)",
    short: "-93,75 % FP64 GEMM",
    title: "V15Wave3ArchitectureSuite (35 Innovaciones + Cayley-Schulz Elevado)",
    stage: "Geometría contractiva",
    modulePath: "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py",
    before: "El bucle interno repetía 24 iteraciones FP64 Cayley-Schulz en cada paso (2.914 d884gemm/paso en F2).",
    after: "Elevar Q = Cayley(S) fuera del bucle elimina el 93,75 % (15/16) de los GEMM FP64 en csc_loop y 75 % en km_fpr con identidad 0-ULP (0.000e+00), junto a HSR-Norm (90.397x).",
    metrics: [
      { label: "Reducción FP64 Cayley", value: "-93,75 % (0-ULP)" },
      { label: "HSR-Norm estabilidad", value: "90.397x" },
      { label: "F2 FP64 d884 tiempo", value: "14,57 -> 6,84 ms" },
    ],
  },
  {
    id: "wave4-suite",
    x: 780,
    y: 146,
    w: 164,
    h: 72,
    code: "Wave-4 Suite",
    short: "IGDLR·SpecLip·HED",
    title: "Wave-4: IGDLR, SpecLip, HEDProperLoss y V15ZeroSyncTraceHub",
    stage: "Trazado y geometría W4",
    modulePath: "src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py",
    before: "Inicialización meta 4B reservaba matrices FP64 multi-GiB en CPU (MEM-BUG-07) y faltaban ledgers SHA-256 por paso.",
    after: "5/5 modelos 4.0B en meta verifican 0 B CPU, 10/10 órganos con gradientes finitos (ep28->ep35 y 1B), TraceMask 0x0000 en 175/175 épocas y 5/5 ledgers JSONL SHA-256 (2.100 pasos).",
    metrics: [
      { label: "4.0B meta CPU bytes", value: "0 B (5/5 PASS)" },
      { label: "Ledgers SHA-256", value: "2.100 pasos ok" },
      { label: "TraceMask 0x0000", value: "175 / 175" },
    ],
  },
  {
    id: "uhh",
    x: 544,
    y: 146,
    w: 204,
    h: 72,
    code: "UHH (12H x 19Q)",
    short: ">8 ULP · 0-sync 5/5",
    title: "UnifiedHorizonHead (12 Horizontes x 19 Cuantiles + Abstención CB-EAG)",
    stage: "Cabezal distributivo",
    modulePath: "src/mars_titan/v15/families/unified_horizon_head.py",
    before: "EXP-35EP-BUG-02 disparaba sincronizaciones host dentro del cabezal por defecto y el lr readout 1/D estrangulaba D grande.",
    after: "uhh_default_zero_sync_pass = True en 5/5 familias, 225/225 ranuras finitas en la taxonomía de 45 métricas (0 NaN/Inf) y monotonía estricta > 8 ULP32.",
    metrics: [
      { label: "UHH 0-sync por defecto", value: "5 / 5 PASS" },
      { label: "Taxonomía 45 métricas", value: "225 / 225 finitas" },
      { label: "Monotonía cuantiles", value: "> 8 ULP32" },
    ],
  },
  {
    id: "triton-opt",
    x: 274,
    y: 146,
    w: 238,
    h: 72,
    code: "Triton FP32 SF-Muon+BEMA",
    short: "24/24 cubins · .ftz=0",
    title: "ScheduleFreeMuon + WSD+BEMA en Triton IEEE FP32 Puro (PTX .ftz=0)",
    stage: "Optimizador bare-metal",
    modulePath: "src/mars_titan/models/mmarrs/wave4_innovations_sota.py",
    before: "Choque 1,74x-4,21x en época 29 (EXP-35EP-BUG-01), fuga +4 B/p en opt.eval() (MEM-BUG-01) y 79,56 GiB de churn temporal a 1B.",
    after: "Choque ep29 eliminado (0,931x..1,192x), opt.eval() +0 B (+0,0000 B/p), 0 cuSOLVER y 24/24 cubins sm_90/120/121 certificados con 0 B stack, 0 .ftz y 0 MMA sub-FP32.",
    metrics: [
      { label: "Choque Ep28 -> Ep29", value: "4,21x -> 0,93-1,19x" },
      { label: "Delta VRAM opt.eval()", value: "+0 B (+0,00 B/p)" },
      { label: "Cubins PTX .ftz / stack", value: "24/24 · 0 / 0 B" },
    ],
  },
  {
    id: "sft-rl",
    x: 16,
    y: 146,
    w: 226,
    h: 72,
    code: "SFT Conformal & RL C++20",
    short: "ECE -87% · C++20 56,4x",
    title: "Calibración SFT Venn-Abers + ACI y Motor RL C++20 WorldStepperV3SoA",
    stage: "Post-entrenamiento y RL",
    modulePath: "native/src/v15_rollout_soa.cpp",
    before: "ECE fuera de muestra crudo entre 0,224 y 0,382 con cobertura baja; simulador Python 1.384,31 ms.",
    after: "Calibración Venn-Abers + ACI recorta ECE un -73,5 %..-94,3 %; el simulador C++20 WorldStepperV3SoA acelera 106,48x con 16/16 mundos idénticos bit a bit (0 bits de diferencia SHA-256).",
    metrics: [
      { label: "Reducción error calibración SFT", value: "-73,5 % a -94,3 %" },
      { label: "Simulador RL C++20", value: "106,48x vs Python" },
      { label: "Paridad exacta multi-mundo", value: "16 / 16 mundos (0 bit)" },
    ],
  },
]);

export const BLACKWELL_SCALES = Object.freeze([
  { id: "500M", label: "500M", runtimeOverheadGib: 2.4 },
  { id: "1B", label: "1.0B", runtimeOverheadGib: 3.4 },
  { id: "4B", label: "4.0B", runtimeOverheadGib: 5.6 },
]);

export const BLACKWELL_MODES = Object.freeze([
  {
    id: "pre_cool_20b",
    label: "Pre-Cooldown (20 B/p)",
    gpuBytesPerParam: 20,
    hostBytesPerParam: 0,
    ringGib: 0,
    canonicalMom0Bytes: 16.15,
    note: "Estado residente pre-enfriamiento (param + grad + x + z + mom/v = 20 B/p; 16,15 B/p con muon_momentum=0).",
  },
  {
    id: "on_gpu_bema_28b",
    label: "On-GPU WSD+BEMA (28 B/p)",
    gpuBytesPerParam: 28,
    hostBytesPerParam: 0,
    ringGib: 0,
    canonicalMom0Bytes: 24.15,
    note: "BEMA residente en GPU (+bema_anchor + bema_ema = 28 B/p). Post-MEM-BUG-01, opt.eval() añade +0,0000 B/p.",
  },
  {
    id: "discrete_offload_20b",
    label: "Discrete BEMA Offload (20+8 B/p)",
    gpuBytesPerParam: 20,
    hostBytesPerParam: 8,
    ringGib: 0.0625,
    canonicalMom0Bytes: 16.15,
    requiresDiscrete: true,
    note: "Solo GPUs discretas (is_unified_memory=False): descarga bema_anchor + bema_ema (8 B/p) a DDR5 vía anillo DMA 4x16 MiB (0,276 s ocultos tras 18-26 s de cómputo).",
  },
]);

export const BLACKWELL_HARDWARE = Object.freeze([
  {
    id: "dgx-gb10",
    label: "DGX GB10 (<= 117 GiB Unified)",
    shortLabel: "DGX GB10 · sm_121",
    arch: "sm_121",
    isUnified: true,
    gpus: 1,
    physicalGib: 121.69,
    hardCapGib: 117.0,
    osReserveGib: 10.0,
    effectiveCapGib: 107.0,
    hostRamGib: 0,
    bwGbps: 273,
    step4BSec: 83.0,
    shardingLabel: "Memoria unificada coherente LPDDR5X (CPU + GPU comparten los mismos 121,69 GiB físicos)",
  },
  {
    id: "rtx6000-1x",
    label: "1x RTX PRO 6000 (96 GiB)",
    shortLabel: "1x RTX 6000 · sm_120",
    arch: "sm_120",
    isUnified: false,
    gpus: 1,
    physicalGib: 96.0,
    hardCapGib: 84.0,
    osReserveGib: 0,
    effectiveCapGib: 84.0,
    hostRamGib: 176.0,
    bwGbps: 1597,
    step4BSec: 20.44,
    shardingLabel: "96 GiB GDDR7 ECC discretos + 176 GiB Host DDR5 por PCIe 5.0 x16 (~58-63 GB/s DMA)",
  },
  {
    id: "rtx6000-2x",
    label: "2x RTX PRO 6000 (192 GiB)",
    shortLabel: "2x RTX 6000 · sm_120",
    arch: "sm_120",
    isUnified: false,
    gpus: 2,
    physicalGib: 96.0,
    hardCapGib: 84.0,
    osReserveGib: 0,
    effectiveCapGib: 84.0,
    hostRamGib: 176.0,
    bwGbps: 3194,
    step4BSec: 10.92,
    shardingLabel: "192 GiB totales (96 GiB/GPU, tope seguro 84 GiB/GPU): ZeRO-2 / FSDP divide estado en 2 GPUs; DDP con offload cabe en 80,8 GiB/GPU",
  },
  {
    id: "h100-80g",
    label: "H100 SXM (80 GiB)",
    shortLabel: "H100 SXM · sm_90",
    arch: "sm_90",
    isUnified: false,
    gpus: 1,
    physicalGib: 80.0,
    hardCapGib: 72.0,
    osReserveGib: 0,
    effectiveCapGib: 72.0,
    hostRamGib: 176.0,
    bwGbps: 3350,
    step4BSec: 38.43,
    shardingLabel: "80 GiB HBM3 (tope seguro 72 GiB) + Host DDR5; a 4B requiere offload con muon_momentum=0 (65,72 GiB <= 72 GiB)",
  },
]);

export const BLACKWELL_BLUEPRINTS = Object.freeze({
  "500M": Object.freeze({
    F1: { d: 1856, l: 5, heads: 29, params: 511_318_671, frozen: 24_200_411, lrMuon: "1,040e-3", lrAdamW: "2,241e-5", maxTensorMiB: 78.84, maxTensor: "cks_moe.expert_up [6,1856,1856]", tensors: 363, liveReceipt: null },
    F2: { d: 1792, l: 5, heads: 28, params: 513_424_520, frozen: 6_476_314, lrMuon: "7,700e-4", lrAdamW: "1,964e-5", maxTensorMiB: 73.5, maxTensor: "cks_moe.expert_up [6,1792,1792]", tensors: 441, liveReceipt: null },
    F3: { d: 1536, l: 6, heads: 24, params: 491_049_348, frozen: 14_208_231, lrMuon: "9,600e-4", lrAdamW: "2,500e-5", maxTensorMiB: 81.0, maxTensor: "shared_moe.routed_w_gate [6,1536,2304]", tensors: 512, liveReceipt: null },
    F4: { d: 1664, l: 5, heads: 26, params: 495_702_649, frozen: 12_586_637, lrMuon: "8,250e-4", lrAdamW: "2,115e-5", maxTensorMiB: 84.5, maxTensor: "opti_loto.tool_weights [8,1664,1664]", tensors: 553, liveReceipt: null },
    F5: { d: 1472, l: 5, heads: 23, params: 487_850_035, frozen: 8_691_428, lrMuon: "7,500e-4", lrAdamW: "2,174e-5", maxTensorMiB: 99.19, maxTensor: "trunk_ffn.routed_w_gate [8,1472,2208]", tensors: 641, liveReceipt: "Prueba de resistencia en DGX Spark: pre 8,99 GiB (19,78 B/p) -> enfriamiento 12,20 GiB (26,86 B/p), 2,93 s/paso, 0 sync, +0 B al evaluar promedios." },
  }),
  "1B": Object.freeze({
    F1: { d: 2464, l: 5, heads: 38, params: 930_472_270, frozen: 45_995_547, lrMuon: "1,040e-3", lrAdamW: "1,625e-5", maxTensorMiB: 150.0, maxTensor: "cks_moe.expert_up [6,2560,2560]", tensors: 363, liveReceipt: "Prueba de resistencia en DGX Spark (Ola 5): pre 15,48 GiB -> enfriamiento 21,12 GiB (24,06 B/p), 5,60 s/paso (-9,7 % vs Ola 4), +0 B eval, 0 fallos." },
    F2: { d: 2496, l: 5, heads: 39, params: 992_560_080, frozen: 12_534_938, lrMuon: "7,700e-4", lrAdamW: "1,410e-5", maxTensorMiB: 142.59, maxTensor: "cks_moe.expert_up [6,2496,2496]", tensors: 442, liveReceipt: null },
    F3: { d: 2176, l: 8, heads: 34, params: 1_020_680_338, frozen: 28_484_071, lrMuon: "9,600e-4", lrAdamW: "1,765e-5", maxTensorMiB: 162.56, maxTensor: "shared_moe.routed_w_gate [6,2176,3264]", tensors: 518, liveReceipt: null },
    F4: { d: 2368, l: 5, heads: 37, params: 1_000_301_041, frozen: 25_413_517, lrMuon: "8,250e-4", lrAdamW: "1,487e-5", maxTensorMiB: 171.13, maxTensor: "opti_loto.tool_weights [8,2368,2368]", tensors: 554, liveReceipt: null },
    F5: { d: 2048, l: 5, heads: 32, params: 942_770_130, frozen: 16_811_012, lrMuon: "7,500e-4", lrAdamW: "1,563e-5", maxTensorMiB: 192.0, maxTensor: "trunk_ffn.routed_w_gate [8,2048,3072]", tensors: 641, liveReceipt: "Prueba de resistencia en DGX Spark (Ola 5): pre 17,38 GiB (-64,6 %) -> enfriamiento 23,59 GiB (26,39 B/p), 4,93 s/paso (-17,6 % vs Ola 4), 0 OOM." },
  }),
  "4B": Object.freeze({
    F1: { d: 5120, l: 6, heads: 80, params: 3_978_804_905, frozen: 183_741_467, lrMuon: "1,040e-3", lrAdamW: "8,125e-6", maxTensorMiB: 600.0, maxTensor: "cks_moe.expert_up [6,5120,5120]", tensors: 366, liveReceipt: "Meta 4,162B totales = 0 B CPU (PASS) + micro-bench live D=5120 GB10 (525,7M): 17,67 GiB pico, RAM 68,75 GiB << 117 GiB, 0 NaN, 0 sync." },
    F2: { d: 4992, l: 6, heads: 78, params: 4_057_882_168, frozen: 49_989_914, lrMuon: "7,700e-4", lrAdamW: "7,051e-6", maxTensorMiB: 570.38, maxTensor: "cks_moe.expert_up [6,4992,4992]", tensors: 444, liveReceipt: "Meta 4,108B totales = 0 B CPU (MEM-BUG-07 cerrado, PASS)." },
    F3: { d: 4352, l: 8, heads: 68, params: 4_069_701_160, frozen: 113_787_623, lrMuon: "9,600e-4", lrAdamW: "8,824e-6", maxTensorMiB: 650.25, maxTensor: "shared_moe.routed_w_gate [6,4352,6528]", tensors: 518, liveReceipt: "Meta 4,184B totales = 0 B CPU (MEM-BUG-07 cerrado, PASS)." },
    F4: { d: 4736, l: 6, heads: 74, params: 4_079_364_217, frozen: 101_293_709, lrMuon: "8,250e-4", lrAdamW: "7,432e-6", maxTensorMiB: 684.5, maxTensor: "opti_loto.tool_weights [8,4736,4736]", tensors: 556, liveReceipt: "Meta 4,181B totales = 0 B CPU (MEM-BUG-07 cerrado, PASS)." },
    F5: { d: 4160, l: 6, heads: 65, params: 3_945_702_745, frozen: 69_291_044, lrMuon: "7,500e-4", lrAdamW: "7,692e-6", maxTensorMiB: 792.19, maxTensor: "trunk_ffn.routed_w_gate [8,4160,6240]", tensors: 644, liveReceipt: "Meta 4,015B totales = 0 B CPU (MEM-BUG-07 cerrado, PASS); 2x RTX 6000 FSDP: 57,19 / 84,00 GiB." },
  }),
});

/**
 * Evaluador determinista de capacidad, seguridad fail-closed en memoria unificada
 * y margen de VRAM/Host DDR5 para cualquier tupla (scale, family, hardware, mode).
 */
export function evaluateMemoryConfiguration({
  scale = "4B",
  family = "F1",
  hardware = "rtx6000-1x",
  mode = "discrete_offload_20b",
} = {}) {
  const scaleObj = BLACKWELL_SCALES.find(s => s.id === scale) ?? BLACKWELL_SCALES[2];
  const hwObj = BLACKWELL_HARDWARE.find(h => h.id === hardware) ?? BLACKWELL_HARDWARE[1];
  const modeObj = BLACKWELL_MODES.find(m => m.id === mode) ?? BLACKWELL_MODES[2];
  const bp = BLACKWELL_BLUEPRINTS[scaleObj.id]?.[family] ?? BLACKWELL_BLUEPRINTS["4B"].F1;

  const frozenGib = (bp.frozen * 4) / GIB;
  const isSharded2x = hwObj.id === "rtx6000-2x" && modeObj.id === "on_gpu_bema_28b";
  // En 2x RTX PRO 6000 con On-GPU WSD+BEMA (28 B/p), ZeRO-2 / FSDP reparte estado en 2 GPUs (~16 B/p ZeRO-2, ~14 B/p FSDP).
  const effectiveGpuBpp = isSharded2x ? 16 : modeObj.gpuBytesPerParam;
  const gpuStaticGib = (bp.params * effectiveGpuBpp) / GIB;
  const gpuOverheadGib = frozenGib + scaleObj.runtimeOverheadGib + modeObj.ringGib;
  const gpuPeakGib = gpuStaticGib + gpuOverheadGib;
  const hostRamGib = (bp.params * modeObj.hostBytesPerParam) / GIB + (modeObj.hostBytesPerParam > 0 ? modeObj.ringGib : 0);

  // Mom=0 canonical headroom (16.15 / 24.15 B/p)
  const mom0GpuBpp = isSharded2x ? 14 : modeObj.canonicalMom0Bytes;
  const gpuPeakMom0Gib = (bp.params * mom0GpuBpp) / GIB + gpuOverheadGib;

  const unifiedSystemGib = hwObj.isUnified ? gpuPeakGib + hostRamGib + hwObj.osReserveGib : gpuPeakGib;
  const unifiedMom0Gib = hwObj.isUnified ? gpuPeakMom0Gib + hostRamGib + hwObj.osReserveGib : gpuPeakMom0Gib;

  let status = "GO";
  let statusLabel = "GO · Seguro en presupuesto";
  let explanation = `Pico por GPU ${gpuPeakGib.toFixed(2)} GiB <= tope seguro ${hwObj.hardCapGib.toFixed(1)} GiB (con muon_momentum=0 baja a ${gpuPeakMom0Gib.toFixed(2)} GiB).`;

  if (hwObj.isUnified && modeObj.requiresDiscrete) {
    status = "FORBIDDEN";
    statusLabel = "BLOQUEADO FAIL-CLOSED · Memoria Unificada";
    explanation =
      `ValueError(BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY): en DGX GB10 (${hwObj.arch}), CPU y GPU comparten los mismos ${hwObj.physicalGib} GiB LPDDR5X. Descargar ${hostRamGib.toFixed(2)} GiB ahorra 0,00 B físicos, añade +64 MiB de anillo y esquiva set_per_process_memory_fraction (total ${unifiedSystemGib.toFixed(2)} GiB).`;
  } else if (hwObj.isUnified) {
    if (unifiedSystemGib > hwObj.hardCapGib) {
      if (unifiedMom0Gib <= hwObj.hardCapGib) {
        status = "TIGHT_GO";
        statusLabel = "TIGHT GO · Solo con muon_momentum=0";
        explanation = `A 28 B/p completos alcanza ${unifiedSystemGib.toFixed(2)} GiB (> tope duro ${hwObj.hardCapGib.toFixed(1)} GiB con ${hwObj.osReserveGib} GiB OS); con muon_momentum=0 canónico queda en ${unifiedMom0Gib.toFixed(2)} GiB <= ${hwObj.hardCapGib.toFixed(1)} GiB.`;
      } else {
        status = "OOM";
        statusLabel = "OOM · Excede tope duro <= 117 GiB";
        explanation = `Consumo unificado estimado ${unifiedSystemGib.toFixed(2)} GiB supera el tope duro de ${hwObj.hardCapGib.toFixed(1)} GiB (físico ${hwObj.physicalGib} GiB).`;
      }
    } else {
      const margin = hwObj.hardCapGib - unifiedSystemGib;
      explanation = `Consumo unificado total ${unifiedSystemGib.toFixed(2)} GiB (incl. ${hwObj.osReserveGib.toFixed(0)} GiB OS) <= tope duro ${hwObj.hardCapGib.toFixed(1)} GiB (margen libre ${margin.toFixed(2)} GiB).`;
    }
  } else if (gpuPeakGib > hwObj.physicalGib) {
    if (gpuPeakMom0Gib <= hwObj.hardCapGib) {
      status = "TIGHT_GO";
      statusLabel = "TIGHT GO · Requiere muon_momentum=0";
      explanation = `Peor caso 20 B/p (${gpuPeakGib.toFixed(2)} GiB) supera los ${hwObj.physicalGib.toFixed(0)} GiB físicos, pero con muon_momentum=0 canónico (${gpuPeakMom0Gib.toFixed(2)} GiB <= ${hwObj.hardCapGib.toFixed(1)} GiB seguros) es factible en ${hwObj.shortLabel}.`;
    } else {
      status = "OOM";
      statusLabel = "HARD OOM · Excede VRAM física";
      explanation = `Pico estimado ${gpuPeakGib.toFixed(2)} GiB supera la VRAM física (${hwObj.physicalGib.toFixed(1)} GiB). Activa Discrete BEMA Offload (20+8 B/p) o sharding 2x ZeRO-2/FSDP.`;
    }
  } else if (gpuPeakGib > hwObj.hardCapGib) {
    if (gpuPeakMom0Gib <= hwObj.hardCapGib) {
      status = "TIGHT_GO";
      statusLabel = "GO con muon_momentum=0";
      explanation = `Peor caso 20 B/p (${gpuPeakGib.toFixed(2)} GiB) supera el tope seguro de ${hwObj.hardCapGib.toFixed(1)} GiB, pero con muon_momentum=0 canónico (${gpuPeakMom0Gib.toFixed(2)} GiB <= ${hwObj.hardCapGib.toFixed(1)} GiB) pasa holgado.`;
    } else {
      status = "OOM";
      statusLabel = "RIESGO OOM · Supera tope seguro";
      explanation = `Pico estimado ${gpuPeakGib.toFixed(2)} GiB supera el tope seguro de ${hwObj.hardCapGib.toFixed(1)} GiB en ${hwObj.shortLabel}.`;
    }
  } else if (isSharded2x) {
    explanation = `Con ZeRO-2/FSDP en 2x RTX PRO 6000 cada GPU sostiene ${gpuPeakGib.toFixed(2)} GiB <= ${hwObj.hardCapGib.toFixed(1)} GiB (sin sharding DDP excedería 96 GiB, MEM-BUG-03 cerrado).`;
  }

  const gaugeDenominator = hwObj.physicalGib;
  const primaryFillRatio = Math.min(1, (hwObj.isUnified ? unifiedSystemGib : gpuPeakGib) / gaugeDenominator);
  const staticFillRatio = Math.min(1, gpuStaticGib / gaugeDenominator);
  const capMarkerRatio = Math.min(1, hwObj.hardCapGib / gaugeDenominator);
  const hostFillRatio = hwObj.hostRamGib > 0 ? Math.min(1, hostRamGib / hwObj.hostRamGib) : 0;

  return {
    scale: scaleObj.id,
    family,
    hardware: hwObj,
    mode: modeObj,
    blueprint: bp,
    isSharded2x,
    effectiveGpuBpp,
    gpuStaticGib,
    gpuOverheadGib,
    gpuPeakGib,
    gpuPeakMom0Gib,
    hostRamGib,
    unifiedSystemGib,
    status,
    statusLabel,
    explanation,
    primaryFillRatio,
    staticFillRatio,
    capMarkerRatio,
    hostFillRatio,
    stepWallSec: scaleObj.id === "4B" ? hwObj.step4BSec : null,
  };
}

export const WAVE4_BENCHMARKS = Object.freeze({
  exp35Summary: Object.freeze([
    { family: "F1", wallBefore: "237,7 s", wallAfter: "446,1 s", shockBefore: "2,47x", shockAfter: "0,931x", ep35Loss: "0,02134", vramBefore: "115,8 MiB", vramAfter: "110,0 MiB", evalDelta: "+0 B", atenSyncs: "264 -> 0", ledger: "ok (420 · f6df91ac11)", crps: "0,03115", rankIc: "+0,0704", sharpe1x: "+3,435", eceRaw: "0,3319" },
    { family: "F2", wallBefore: "416,7 s", wallAfter: "565,5 s", shockBefore: "4,21x", shockAfter: "1,192x", ep35Loss: "0,00676", vramBefore: "124,6 MiB", vramAfter: "121,7 MiB", evalDelta: "+0 B", atenSyncs: "288 -> 0", ledger: "ok (420 · 74d45f2525)", crps: "0,03204", rankIc: "+0,0438", sharpe1x: "+2,332", eceRaw: "0,3490" },
    { family: "F3", wallBefore: "433,2 s", wallAfter: "572,4 s", shockBefore: "2,42x", shockAfter: "0,956x", ep35Loss: "0,02603", vramBefore: "157,3 MiB", vramAfter: "126,0 MiB", evalDelta: "+0 B", atenSyncs: "276 -> 0", ledger: "ok (420 · 62d86f27b7)", crps: "0,03042", rankIc: "+0,0391", sharpe1x: "+2,222", eceRaw: "0,2997" },
    { family: "F4", wallBefore: "451,1 s", wallAfter: "601,2 s", shockBefore: "1,74x", shockAfter: "0,999x", ep35Loss: "0,02960", vramBefore: "129,7 MiB", vramAfter: "123,5 MiB", evalDelta: "+0 B", atenSyncs: "276 -> 0", ledger: "ok (420 · 154110d011)", crps: "0,02893", rankIc: "+0,0569", sharpe1x: "+7,061", eceRaw: "0,2579" },
    { family: "F5", wallBefore: "2.917,5 s", wallAfter: "808,6 s (3,61x)", shockBefore: "2,49x", shockAfter: "1,002x", ep35Loss: "0,01896", vramBefore: "628,1 MiB", vramAfter: "125,4 MiB (5,01x)", evalDelta: "+0 B", atenSyncs: "580 -> 0", ledger: "ok (420 · 8ee3ef4570)", crps: "0,03100", rankIc: "-0,0125", sharpe1x: "-3,730", eceRaw: "0,3077" },
  ]),
  liveScale: Object.freeze([
    { stage: "500M_F5 (D=1472, L=5)", params: "487,85M", preCool: "27,68 -> 8,99 GiB (19,78 B/p)", wsdBema: "39,55 -> 12,20 GiB (26,86 B/p)", evalDelta: "+0 B", wallCool: "2.925,8 ms", integrity: "0 sync · 0 cuSOLVER · RAM 57,5 GiB" },
    { stage: "1B_F1 (D=2464, L=5, opt default)", params: "930,47M", preCool: "16,34 -> 15,43 GiB (17,81 B/p)", wsdBema: "22,65 -> 21,07 GiB (24,32 B/p)", evalDelta: "+0 B", wallCool: "6.203,9 ms (-13,0 %)", integrity: "0 sync · 0 cuSOLVER · RAM 61,9 GiB" },
    { stage: "1B_F5 (D=2048, L=5, opt default)", params: "942,77M", preCool: "49,11 -> 17,30 GiB (-64,8 %)", wsdBema: "OOM 60,91 -> 23,51 GiB (26,77 B/p)", evalDelta: "+0 B", wallCool: "5.984,7 ms", integrity: "0 OOM · 0 sync · 0 cuSOLVER · RAM 65,7 GiB" },
    { stage: "4.0B D=5120 micro-bench live GB10", params: "525,68M bloque", preCool: "13,76 GiB", wsdBema: "17,67 GiB (36,09 B/p)", evalDelta: "+0 B", wallCool: "10,67-11,74 s", integrity: "0 NaN · 0 sync · RAM 68,75 GiB << 117 GiB" },
  ]),
  sftCalibration: Object.freeze([
    { family: "F1", eceRaw: "0,30029", eceCal: "0,05849", eceDelta: "-80,5 %", picp80: "37,0 % -> 75,6 %", picp90: "46,3 % -> 86,9 %", latency: "162,2 ms", evalDelta: "+0 B" },
    { family: "F2", eceRaw: "0,32738", eceCal: "0,04236", eceDelta: "-87,1 %", picp80: "21,2 % -> 75,0 %", picp90: "27,6 % -> 86,6 %", latency: "156,8 ms", evalDelta: "+0 B" },
    { family: "F3", eceRaw: "0,26715", eceCal: "0,04783", eceDelta: "-82,1 %", picp80: "41,9 % -> 75,6 %", picp90: "51,4 % -> 86,9 %", latency: "157,4 ms", evalDelta: "+0 B" },
    { family: "F4", eceRaw: "0,22406", eceCal: "0,06116", eceDelta: "-72,7 %", picp80: "46,5 % -> 75,0 %", picp90: "55,9 % -> 86,8 %", latency: "156,7 ms", evalDelta: "+0 B" },
    { family: "F5", eceRaw: "0,26601", eceCal: "0,05049", eceDelta: "-81,0 %", picp80: "39,6 % -> 75,2 %", picp90: "50,6 % -> 86,7 %", latency: "156,8 ms", evalDelta: "+0 B" },
  ]),
  rlStack: Object.freeze([
    { component: "C++20 WorldStepperV3SoA (16 mundos en paralelo)", latency: "106,48x más rápido que Python", memory: "168,7 KiB", receipt: "16/16 mundos idénticos bit a bit (0 bits de diferencia SHA-256, OMP 1t == 4t)" },
    { component: "MinimaxCVaRVerifiedLookahead (T=8, A=8)", latency: "1.216,04 ms", memory: "1.839,0 KiB", receipt: "0 NaN en Mode A" },
    { component: "TCLOOGRPOAdvantage (N=48, D=64, GPU)", latency: "520,37 ms", memory: "64,36 MiB VRAM", receipt: "strict_zero_sync_pass = True · 0 cuSOLVER · 0 NaN" },
    { component: "CIKNEKernelNashLeague (4 agentes, 64 iters)", latency: "26,96 ms", memory: "64,31 MiB VRAM", receipt: "strict_zero_sync_pass = True · 0 cuSOLVER · 0 NaN" },
  ]),
  unresolvedNotes: Object.freeze([
    "NVIDIA Nsight Compute (ncu) devuelve error de permisos del núcleo en este equipo no privilegiado (RmProfilingAdminOnly=1); la auditoría de registros, pila y código máquina se completó con cuobjdump sobre los 30/30 binarios Triton (24 optimizador + 6 suma exacta en 3 partes, 0 .ftz, 0 B pila).",
    "El nuevo núcleo Triton FP64 en 3 partes (Ola 5) ha resuelto el antiguo cuello de botella de las 12 bandas de exponente: acelera 35-42x en D=64 (111,2 -> 2,64 ms) y 18-19x en D=2048 (46,7 -> 2,56 ms), reduciendo lanzamientos de 1.526 a 85 (-94,4 %).",
    "La paridad multi-mundo 16/16 del simulador RL C++20 quedó cerrada al 100 % en Ola 5 (0 bits de diferencia SHA-256 en todos los mundos y con OpenMP paralelo).",
    "La bandera experimental fill_uninitialized_memory=False aceleró el relleno de memoria 26.564x pero dejó una lectura residual de 3,71e-10; por rigor extremo permanece desactivada por defecto hasta ponerla a cero exacto.",
  ]),
});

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
      { label: "Prueba 1B_F1 en DGX Spark (930,5M)", value: "21,07 GiB", detail: "24,32 B/p en enfriamiento, 5,91 s/paso, 0 fallos numéricos" },
      { label: "Transición de enfriamiento (55 ép)", value: "0,93x", detail: "Caída totalmente suave (vs salto 2,47x anterior), RankIC +0,074 en D=1024" },
      { label: "Radio espectral de memoria 3-niveles", value: "0,950000", detail: "Cota de Lyapunov exacta con 0.000e+00 de fuga entre cohortes FM-8" },
    ],
  },
  {
    id: "F2",
    shortLabel: "F2 · Holonic SO(2)",
    title: "Familia F2: Holonic Behavioral SSM e Hipergrafo Holográfico FHRR en SO(2) Real",
    paradigm: "Geometría complejo-hermítica C^P isomorfa a R^{2P} en pares reales (re, im) sin dtypes complex*",
    stage4RlEligible: false,
    stageGateLabel: "Etapas 1-3 y 5 (100 % pares reales de 32/64 bits sin números complejos nativos)",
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
      { label: "FP64 d884gemm tras elevar Cayley-Schulz", value: "-53,0 %", detail: "Tiempo FP64 reducido de 14,57 ms a 6,84 ms/paso con paridad 0-ULP" },
      { label: "Calibración SFT Venn-Abers en DGX", value: "ECE 0,0424", detail: "Reducción -87,1 % desde 0,3274; pérdida final 0,00676" },
      { label: "Retracción geodésica en variedad SO(2)", value: "<= 1 ULP", detail: "Determinante .rn.f64 no contraído sin inversiones colineales" },
    ],
  },
  {
    id: "F3",
    shortLabel: "F3 · Looped DCA/MoE",
    title: "Familia F3: Looped Transformer Contractivo, Deep Cross-Attention y MoE Continuo",
    paradigm: "Iteración de punto fijo Krasnoselskii-Mann no expansiva + atención en profundidad convexa y grafo disperso cero-sync",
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
      { label: "Transición de enfriamiento en DGX", value: "0,956x", detail: "Caída suave (vs 2,42x antes); VRAM enfriamiento 157,3 -> 126,0 MiB" },
      { label: "Ahorro de memoria RAM FP64 en N = 10.370 activos", value: "20,3x", detail: "Baja de 6,97 GB densos a 343,7 MB dispersos con 0 llamadas .item()" },
      { label: "Calibración SFT y mejora CRPS Ola 5", value: "-28,6 bps", detail: "CRPS fuera de muestra 0,03445 -> 0,03159 y Sharpe +1,13 -> +2,73" },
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
      { label: "CRPS y Sharpe en ventana controlada", value: "0,02893", detail: "Menor CRPS entre F1..F5, Sharpe +7,061, transición suave 0,999x" },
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
      { label: "Aceleración F5 vectorizada en DGX", value: "3,61x", detail: "Tiempo de pared 2.917,5 s -> 808,6 s y lanzamientos 281,7k -> 79,5k" },
      { label: "Reducción VRAM y 1B_F5 sin OOM", value: "5,01x", detail: "628,1 -> 125,4 MiB en D=64; 1B_F5 en 23,51 GiB (5,80 s/paso, 0 OOM)" },
      { label: "Simulador RL C++20 WorldStepperV3SoA", value: "106,48x", detail: "16/16 mundos idénticos bit a bit (0 bits de diferencia SHA-256)" },
      { label: "Invarianza a clonación 10x en liga multi-agente", value: "5,21e-13", detail: "TC-LOO-GRPO y CI-KNE verificados en GPU con strict_zero_sync_pass = True" },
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
      { label: "Verificación live Wave-4 en DS2_US_2008_GFC", value: "225 / 225", detail: "SHA dce5578f...81ed0f bit-idéntico, 5 familias x 45 métricas finitas" },
    ],
  },
]);

export const HARDWARE_MATRIX = Object.freeze([
  {
    id: "g4-epyc-rtx6000",
    shortLabel: "G4 · AMD EPYC + RTX PRO 6000",
    title: "Nodo Cloud G4: AMD EPYC Zen4/Zen5 (x86-64) + NVIDIA RTX PRO 6000 Blackwell (sm_120)",
    cpuArch: "x86-64 AMD EPYC Zen4/Zen5 · Registros SIMD AVX-512 (1 x zmm de 512 bits = 8 carriles FP64)",
    gpuArch: "NVIDIA RTX PRO 6000 Blackwell Server Edition · 96 GB GDDR7 ECC (+ 176 GiB Host DDR5) · Compute Capability sm_120",
    configPath: "configs/hardware/rtx_pro_6000_96gb_fp32_strict.json",
    precisionContract: "Precisión exacta 32/64 bits (0 TF32/BF16/FP16/FP8) · 30/30 binarios Triton .ftz=0 · descarga BEMA a RAM host permitida",
    metrics: [
      { label: "Paridad cruzada K-REPRO-EFT vs ARM64", value: "0-ULP", detail: "Superbloques B=256 anclados a índice idénticos a Grace NEON" },
      { label: "4.0B IEEE FP32 con BEMA Offload (1x GPU)", value: "80,55 GiB", detail: "Cabe en 84 GiB seguros (96 GiB GDDR7) + 29,72 GiB DDR5; 20,44 s/paso" },
      { label: "2x RTX PRO 6000 (192 GiB) 4.0B FSDP/ZeRO-2", value: "10,92 s/paso", detail: "65,66 GiB/GPU (F1 ZeRO-2) o 57,19 GiB/GPU (F5 FSDP) sin offload" },
      { label: "Cubins sm_120 SF-Muon+BEMA (cuobjdump)", value: "8 / 8 PASS", detail: "0 B stack, 0 .ftz, 0 MMA sub-FP32, 34-60 registros/hilo" },
    ],
  },
  {
    id: "dgx-grace-gb10",
    shortLabel: "DGX Spark · ARM64 Grace + GB10",
    title: "Estación Local DGX Spark: ARM64 NVIDIA Grace + GB10 Grace-Blackwell (sm_121)",
    cpuArch: "ARM64 NVIDIA Grace (20 núcleos ARMv9) · 4 x registros NEON de 128 bits + OpenMP dinámico sin bloqueo heterogéneo",
    gpuArch: "NVIDIA GB10 Grace-Blackwell · 121,69 GiB LPDDR5X unificada (tope duro <= 117,0 GiB) · Compute Capability sm_121",
    configPath: "configs/hardware/dgx_gb10_128gb_fp32_strict.json",
    precisionContract: "212 cubins Wave-3 + 24 cubins Wave-4 auditados (.ftz=0, 0 B stack); bema_cpu_offload=True bloqueado fail-closed en unificada",
    metrics: [
      { label: "Pruebas 1B_F1 & 1B_F5 en DGX Spark", value: "21,1 / 23,5 GiB", detail: "24,32 y 26,77 B/p, RAM máx 83,86 GiB << 117 GiB, 0 OOM" },
      { label: "Núcleo Triton suma exacta 3-partes", value: "35-42x", detail: "D=64: 111,2 -> 2,64 ms · D=2048: 46,7 -> 2,56 ms (-94,4 % lanzamientos)" },
      { label: "Simulador C++20 WorldStepperV3SoA", value: "106,48x", detail: "16/16 mundos idénticos bit a bit (SHA-256, 0 bits de diferencia)" },
      { label: "Micro-prueba viva D=5120 (ancho 4B)", value: "17,67 GiB", detail: "525,7M bloque live, RAM 68,75 GiB << 117 GiB, 0 NaN, 0 sync" },
    ],
  },
  {
    id: "hopper-h100",
    shortLabel: "Data-Center · NVIDIA H100 (sm_90)",
    title: "Respaldo Data-Center Hopper: Host IEEE-754 + NVIDIA H100 HBM3 (sm_90)",
    cpuArch: "Host x86-64 / ARM64 bajo el mismo árbol CMake -fno-fast-math -ffp-contract=off",
    gpuArch: "NVIDIA H100 SXM / PCIe · 80 GB HBM3 (tope seguro 72 GiB) · Compute Capability sm_90 con TF32 bloqueado",
    configPath: "src/mars_titan/v15/contracts/types.py",
    precisionContract: "Guardia _StrictIEEEBackwardGuardFn activa en forward y backward; 8/8 cubins sm_90 Wave-4 PASS (0 B stack, 0 .ftz)",
    metrics: [
      { label: "Banderas IEEE-754 auditadas en arranque", value: "9 / 9", detail: "Todas en 'ieee', cero mutación global al importar mars_titan.v15 (INV-P01)" },
      { label: "4.0B con mom=0 + Discrete BEMA Offload", value: "65,72 GiB", detail: "F1 65,72 GiB / F5 64,73 GiB <= 72 GiB seguros (+ 29,7 GiB Host, 38,43 s/paso)" },
      { label: "Cubins sm_90 SF-Muon+BEMA (cuobjdump)", value: "8 / 8 PASS", detail: "32-54 registros/hilo, 0 B stack, 0 derrames locales, 0 .ftz" },
      { label: "Cobertura verificada del núcleo V15", value: "80,45 %", detail: "2.878 pruebas en 63 suites y 999 propiedades Hypothesis @given (Wave-4)" },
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

export function getStackNode(id) {
  return V15_STACK_NODES.find(item => item.id === id) ?? V15_STACK_NODES[0];
}

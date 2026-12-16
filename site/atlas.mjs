// Atlas canónico de arquitectura, datasets bitemporales, explorador Blackwell 500M/1B/4B,
// línea base Fase 0 (RTX 5050 sm_120), taxonomía de 45 métricas + 9 protocolos y SOTA internacional.
// Módulo puro sin acceso a red ni mutaciones globales, verificable directamente desde Node.js.

const GIB = 1024 ** 3;

export const SCIENTIFIC_STATUS = Object.freeze({
  version: "V15 Consolidada 23443003 (#5) · 56 módulos 2/2 · 6.506 pruebas 0 fallos · 20/20 Wave 3J",
  phase0Commit: "2b3e3102",
  phase1Commit: "ceddf98f",
  wave2Commit: "1d7483dc",
  phase1MutationKills: 41,
  phase1SubtleBugsClosed: 24,
  phase1CubinsZeroFtz: 131,
  wave2GpuSuitePass: "155/155",
  wave2CubinsZeroFtz: 44,
  astraC1C8Closed: "8/8",
  phase1FormalClosureVerdict: "CLEAR",
  phase2ATrainingStatus: "IN_PROGRESS",
  phase2ARun1Status: "COMPLETED",
  phase2ARun2Status: "IN_PROGRESS",
  astraReview3Status: "COMPLETED",
  astraReview3ThreadId: "01a26fff-aeec-7b23-8716-1c1b53658067",
  phase2ARun1Pbo: 0.2266,
  expBVerdict: "NO_INCREMENTAL_INFO_OVER_PERMUTATION (FAIL 0/5)",
  expB2DflC20Receipt: "+22,65 % (1x) / +21,32 % (2x) · 0-femto · 0-bit",
  astraReview2ThreadId: "01a26ea7-dff7-7693-8169-03576f0064ea",
  // Campañas completas de universo DS1+DS2 sin tope (N = 4.000–15.000): aún ninguna.
  predictiveTrainingsExecuted: 0,
  fullUniverseDs1Ds2CampaignsCompleted: 0,
  modeACampaigns5of5Completed: 14,
  consolidationCommit: "23443003",
  priorConsolidationCommit: "bf59da91",
  dualCertifiedModules: 56,
  importableModules: 381,
  makeCheckSummary: "6.506 passed, 0 failed, 0 errors",
  nativeCtestSuites: "6/6",
  certificationGate: "2/2 NEON_GO + CARBON_GO",
  controlledModeACertifications: 5,
  modeACutoffIso: "2024-01-01T00:00:00Z",
  modeACutoffNs: "1704067200000000000",
  modeBSealed: true,
  canonicalFamiliesCount: 5,
  bitemporalDatasetsCount: 2,
  legalFm8PartitionsCount: 9,
  fm8BucketsTotal: 128,
  canonicalMetricsCount: 45,
  robustnessProtocolsCount: 9,
  wave3InnovationsCount: 35,
  provenInvariantsCount: 22,
  closedCounterexamplesCount: 7,
  trackedLegacySeamCounterexamplesCount: 3,
  auditedCounterexamplesTotal: 10,
  blackwellVerifiedCubins: 212,
  wave4TritonCommitCubins: 24,
  wave5TritonTwoSumCubins: 6,
  phase0AuditedCubins: 134,
  v15TestSuitesCount: 65,
  v15TestsCount: 2890,
  makeCheckTestsPassedCount: 6506,
  v15HypothesisPropertiesCount: 1005,
  honestyHeadline:
    "Consolidación V15 #5 (23443003 · 56 módulos 2/2 · 6.506 pruebas 0 fallos · CTest 6/6 · 381 módulos · 0 CVEs) · 20/20 Wave 3J D=128 Top-512 + 10/10 Wave 3G+3H+VolStd (L//2=3 supera a 2 en 4/5 familias) en RTX PRO 6000 · Mode B 100 % sellado",
  entropyExplanation:
    "El Commit #5 (23443003) consolida las Olas 3J–5E y cierra el saneamiento CPU 101 -> 0 fallos. Las pruebas Wave 3G+3H+VolStd confirmaron las curas de MSE (-24,7 %..-54,3 %) y CRPS (-5,7 %..-38,4 %), mientras Wave 3J D=128 Top-512 elevó CN F1 a R² +0,00411 / RankIC +0,07542 y CN F4 a +4,0x; aún no hay campañas de universo completo DS1+DS2 y Mode B sigue 100 % sellado.",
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
    after: "Choque ep29 eliminado (0,931x..1,192x), opt.eval() +0 B (+0,0000 B/p), 0 cuSOLVER y 24/24 cubins Blackwell sm_120/sm_121 certificados con 0 B stack, 0 .ftz y 0 MMA sub-FP32.",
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
    short: "ECE -87% · C++20 106,5x",
    title: "Calibración SFT Venn-Abers + ACI y Motor RL C++20 WorldStepperV3SoA",
    stage: "Post-entrenamiento y RL",
    modulePath: "native/src/v15_rollout_soa.cpp",
    before: "ECE fuera de muestra crudo entre 0,224 y 0,382 con cobertura baja; simulador Python 1.384,31 ms y brechas contables/logp cazadas en Fase 0.",
    after: "Calibración Venn-Abers + ACI recorta ECE un -73,5 %..-94,3 %; WorldStepperV3SoA C++20 acelera 106,48x (16/16 mundos 0-bit). En Fase 1 RL de producción queda bloqueado hasta certificar partida doble, logp latente-z y jerarquía Zero-RL DFL -> IQL.",
    metrics: [
      { label: "Reducción error calibración SFT", value: "-73,5 % a -94,3 %" },
      { label: "Simulador RL C++20", value: "106,48x vs Python" },
      { label: "Política RL Fase 1", value: "BLOCK -> P0.5..P0.7" },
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
    id: "rtx6000-1x",
    label: "1x RTX PRO 6000 (96 GiB · GCP G4)",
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
    step4BSec: 19.19,
    shardingLabel: "Protagonista producción Google Cloud G4: 96 GiB GDDR7 ECC (188 SMs, 120 TFLOPS FP32, 75,1 FLOP/byte) + 176 GiB DDR5 host por PCIe 5.0 x16",
  },
  {
    id: "rtx6000-2x",
    label: "2x RTX PRO 6000 (192 GiB · GCP G4)",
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
    step4BSec: 10.25,
    shardingLabel: "Producción multi-GPU Google Cloud G4: 192 GiB GDDR7 totales (tope seguro 84 GiB/GPU); ZeRO-2 / FSDP divide estado 4B en 2 GPUs sin offload",
  },
  {
    id: "rtx5050-8g",
    label: "RTX 5050 Laptop (8 GiB · Lab Local)",
    shortLabel: "RTX 5050 · sm_120",
    arch: "sm_120",
    isUnified: false,
    gpus: 1,
    physicalGib: 7.96,
    hardCapGib: 6.37,
    osReserveGib: 0,
    effectiveCapGib: 6.37,
    hostRamGib: 9.7,
    bwGbps: 384,
    step4BSec: null,
    shardingLabel: "Etapa 1 Laboratorio Local WSL2 (20 SMs, 7,68-13,63 TFLOPS FP32, 6,37 GiB útiles tras escritorio y margen 512 MiB): ideal para D=128..512, PTX/SASS y Exp A/B; 500M/1B/4B requieren Google Cloud G4",
  },
  {
    id: "b200-180g",
    label: "HGX B200 (180 GiB · Contingencia A4)",
    shortLabel: "HGX B200 · sm_100",
    arch: "sm_100",
    isUnified: false,
    gpus: 1,
    physicalGib: 180.0,
    hardCapGib: 165.0,
    osReserveGib: 0,
    effectiveCapGib: 165.0,
    hostRamGib: 256.0,
    bwGbps: 7700,
    step4BSec: 14.5,
    shardingLabel: "Contingencia opcional Google Cloud A4: 180 GiB HBM3e (75 TFLOPS FP32 no-Tensor, 9,4-9,7 FLOP/byte) que aloja 4B completo a 28 B/p sin offload",
  },
  {
    id: "dgx-gb10",
    label: "DGX GB10 (<= 117 GiB · Histórico W1-5)",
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
    step4BSec: 77.91,
    shardingLabel: "Referencia histórica Olas 1–5: memoria unificada coherente LPDDR5X (121,69 GiB compartidos CPU+GPU; descarga a CPU prohibida fail-closed)",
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
  const hwObj = BLACKWELL_HARDWARE.find(h => h.id === hardware) ?? BLACKWELL_HARDWARE[0];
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
    "NVIDIA Nsight Compute (ncu) devuelve error de permisos del núcleo en hardware sin privilegios (RmProfilingAdminOnly=1); en Fase 1 (ceddf98f, 131 cubins) y Ola 2 (1d7483dc, 44 cubins frescos) auditamos sm_120a con cuobjdump --dump-sass confirmando 0 PTX .ftz, 0 .approx, 0 SASS .FTZ prohibido y 0 Tensor-Core MMA.",
    "Ola 2 (1d7483dc) eliminó el sobrecoste 0-FTZ de Fase 1: F1 (280,57 ms), F3 (713,53 ms), F4 defecto (2.951,57 ms), F4 opcional 1x (2.337,24 ms, -24,1 % / -22,0 % VRAM), F5 (1.905,82 ms, 8->0 syncs) y PostTrainSFT (220,78 ms, 274->7 syncs -97,4 %) ya baten la línea base Fase 0 a 0-FTZ estricto; F2 (sin tocar, 404,18 ms) mostró +3,8 % de varianza térmica del portátil con -3,34 MiB VRAM y 0 syncs.",
    "La batería GPU V15 + Ola 2 alcanzó 155/155 (100 %) PASS en 101,24 s sobre RTX 5050 (cerrando los 2 fixtures heredados de Fase 0, los 19 literales Triton recortados y los 7/7 tests de paridad 0-sync), más Transfer Package 0-ULP PASS (5/5 subnormales).",
    "Exp B (US Mode A 2010–2017, FAIL 0/5 por rotación 1,004/d) condujo a Exp B2 sobre el mismo panel: B5_dfl_causal_band recuperó +23,46 %/+22,53 % (C++20 WorldStepperV3SoA 0-femto +22,65 %/+21,32 %), pero frente al pasivo EW64 (+12,86 %, p20d=0,1490) aún no alcanza Bonferroni < 1 %.",
    "GPT-6.3 Astra Max Review #3 (thread 01a26fff-aeec-7b23-8716-1c1b53658067, 10m 11s, 12.684 tok. razon.) aprobó Cierre Formal Fase 1 = CLEAR (8/8 C1–C8), dictaminó Run 1 Ingeniería GO / Valor económico FAIL TO ESTABLISH / Promoción BLOCK y condicionó Run 2 restringido (EN CURSO) a 4 reparaciones obligatorias del evaluador; Mode B 100 % sellado.",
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
    stageGateLabel: "Etapas 1-5 en registro (INV-P05) · RL de producción BLOQUEADO en Fase 1 hasta certificar P0.5–P0.7 (orden: Zero-RL DFL & BC -> IQL [F3 primero] -> CODAC -> CVaR-DrGRPO)",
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
    shortLabel: "Google Cloud G4 · RTX PRO 6000",
    title: "Protagonista Producción Google Cloud G4: AMD EPYC + NVIDIA RTX PRO 6000 Blackwell (sm_120)",
    cpuArch: "x86-64 AMD EPYC Zen4/Zen5 · Registros SIMD AVX-512 (1 x zmm de 512 bits = 8 carriles FP64)",
    gpuArch: "NVIDIA RTX PRO 6000 Blackwell Server Edition · 96 GiB GDDR7 ECC (192 GiB en 2x) · 188 SMs · 120 TFLOPS FP32 · 1.597 GB/s (75,1 FLOP/byte) · sm_120",
    configPath: "configs/hardware/rtx_pro_6000_96gb_fp32_strict.json",
    precisionContract: "Precisión exacta IEEE-754 32/64 bits (0 TF32/BF16/FP16/FP8) · descarga BEMA a RAM host DDR5 permitida · campañas completas DS1/DS2",
    metrics: [
      { label: "Techo FP32 y cresta aritmética", value: "120 TFLOPS", detail: "75,1 FLOP/byte (>2x más exigente en fusión y eliminación de syncs que RTX 5050)" },
      { label: "4.0B IEEE FP32 con BEMA Offload (1x GPU)", value: "80,55 GiB", detail: "Cabe en 84 GiB seguros (96 GiB GDDR7) + 29,72 GiB DDR5; ~19,19 s/paso" },
      { label: "2x RTX PRO 6000 (192 GiB) 4.0B FSDP/ZeRO-2", value: "10,25 s/paso", detail: "65,66 GiB/GPU (F1 ZeRO-2) o 57,19 GiB/GPU (F5 FSDP) sin offload" },
      { label: "Paridad cruzada K-REPRO-EFT vs ARM64", value: "0-ULP", detail: "Superbloques B=256 anclados a índice idénticos entre x86-64 EPYC y ARM64 Grace" },
    ],
  },
  {
    id: "lab-rtx5050-8g",
    shortLabel: "Lab Local · RTX 5050 (8 GiB)",
    title: "Etapa 1 Laboratorio Local WSL2: AMD Ryzen 7 + NVIDIA GeForce RTX 5050 Laptop Blackwell (sm_120)",
    cpuArch: "x86-64 AMD Ryzen 7 260 (16 hilos) · 9,7 GiB RAM WSL2 · compilación nativa C++20 -fno-fast-math -ffp-contract=off",
    gpuArch: "NVIDIA GeForce RTX 5050 Laptop · 8 GiB GDDR7 (6,37 GiB útiles reales) · 20 SMs · 7,68-13,63 TFLOPS FP32 · 384 GB/s · sm_120",
    configPath: "src/mars_titan/ops/blackwell_fp32_profile.py",
    precisionContract: "Misma ISA sm_120 que RTX PRO 6000 · Ola 2 (1d7483dc) certificada en vivo: 155/155 GPU PASS, 0-sync en F1–F5, Transfer Package 0-ULP, 8/8 C1–C8 cerrados, 0 PTX .ftz / 0 .approx / 0 MMA · Fase 2A F1–F5 EN CURSO",
    metrics: [
      { label: "Puerta GPU Ola 2 (1d7483dc)", value: "155/155 PASS", detail: "148/148 v15 GPU + 7/7 paridad 0-sync (101,24 s) · Transfer Package 0-ULP + 5/5 subnormales" },
      { label: "0-Sync F1–F5 & PostTrainSFT", value: "0 / -97,4 %", detail: "F5 8->0 syncs (Jacobi cíclico) · SFT 274->7 (-97,4 %) · F4 1x -24,1 % (-22,0 % VRAM)" },
      { label: "PTX/SASS (131 F1 + 44 O2 cubins)", value: "0 .ftz / 0 MMA", detail: "0 PTX .ftz · 0 .approx · 0 SASS .FTZ prohibido · 0 MMA · 19/19 literales Triton cerrados" },
      { label: "Astra #3 & Fase 2A Run 2", value: "F1 CLEAR · Run 2", detail: "Astra #3: Cierre Fase 1 CLEAR (8/8 C1–C8), Run 1 valor económico FAIL -> 4 reparaciones + Run 2 EN CURSO" },
    ],
  },
  {
    id: "a4-hgx-b200",
    shortLabel: "Contingencia A4 · HGX B200",
    title: "Contingencia Cloud Gran Escala A4: NVIDIA HGX B200 Blackwell HBM3e (sm_100)",
    cpuArch: "Host x86-64 de alta capacidad (256+ GiB DDR5) bajo el mismo árbol CMake -fno-fast-math -ffp-contract=off",
    gpuArch: "NVIDIA HGX B200 · 180 GiB HBM3e (tope seguro 165 GiB) · 64 warps/SM · 228 KB SMEM/SM · 75 TFLOPS FP32 no-Tensor · 7,7-8,0 TB/s · sm_100",
    configPath: "native/CMakeLists.txt (CUDA_ARCHITECTURES 100-real;120-real;121-real)",
    precisionContract: "Blackwell sm_100 puro IEEE-754 FP32/FP64 sin TF32 ni Tensor Cores; respaldo si DS1 completo exige 180 GiB sin sharding agresivo",
    metrics: [
      { label: "Memoria HBM3e dedicada", value: "180 GiB", detail: "4,0B a 28 B/p (~110 GiB) cabe íntegro en 1x GPU sin descarga a CPU" },
      { label: "Ancho de banda y cresta", value: "7,7-8,0 TB/s", detail: "Cresta aritmética 9,4-9,7 FLOP/byte con 75 TFLOPS FP32 no-Tensor" },
      { label: "Recursos por multiprocesador sm_100", value: "228 KB SMEM", detail: "64 warps/SM frente a 48 warps/SM y 128 KB SMEM en sm_120" },
      { label: "Estado de ejecución", value: "PENDIENTE", detail: "Contingencia opcional tras superar puertas P0.0..P0.7 y campañas G4" },
    ],
  },
  {
    id: "dgx-grace-gb10",
    shortLabel: "Histórico W1-5 · DGX GB10",
    title: "Referencia Histórica Olas 1–5: Estación DGX Spark ARM64 Grace + GB10 Blackwell (sm_121)",
    cpuArch: "ARM64 NVIDIA Grace (20 núcleos ARMv9) · 4 x registros NEON de 128 bits + OpenMP dinámico sin bloqueo heterogéneo",
    gpuArch: "NVIDIA GB10 Grace-Blackwell · 121,69 GiB LPDDR5X unificada (tope duro <= 117,0 GiB) · Compute Capability sm_121",
    configPath: "configs/hardware/dgx_gb10_128gb_fp32_strict.json",
    precisionContract: "Recibos históricos Olas 1–5 archivados (212 cubins W3 + 24 W4 + 6 W5); bema_cpu_offload=True bloqueado fail-closed en unificada",
    metrics: [
      { label: "Pruebas 1B_F1 & 1B_F5 en DGX Spark", value: "21,1 / 23,5 GiB", detail: "24,06 y 26,39 B/p, RAM máx 83,86 GiB << 117 GiB, 0 OOM" },
      { label: "Núcleo Triton suma exacta 3-partes", value: "35-42x", detail: "D=64: 111,2 -> 2,64 ms · D=2048: 46,7 -> 2,56 ms (-94,4 % lanzamientos)" },
      { label: "Simulador C++20 WorldStepperV3SoA", value: "106,48x", detail: "16/16 mundos idénticos bit a bit (SHA-256, 0 bits de diferencia)" },
      { label: "Micro-prueba viva D=5120 (ancho 4B)", value: "17,67 GiB", detail: "525,7M bloque live, RAM 68,75 GiB << 117 GiB, 0 NaN, 0 sync" },
    ],
  },
]);

export const PHASE1_CLOSURE_RECEIPTS = Object.freeze({
  commit: "ceddf98f",
  date: "2026-12-13",
  gpu: "NVIDIA GeForce RTX 5050 Laptop (sm_120a · 8 GiB / 6,37 GiB útiles)",
  verdictBadge: "155/155 GPU · 8/8 C1–C8 (1d7483dc) · Fase 2A F1–F5 EN CURSO",
  tracksSignedOff: 6,
  subtleBugsClosed: 24,
  mutationKills: 41,
  mutationTotal: 41,
  expAGates: Object.freeze([
    { gate: "A1 · SO(2)", requirement: "seed=2252/42 + 2.888 casos adversarios (e=-110..-1)", measurement: "0 violaciones · peor rel dh 1,32e-6 / 1,39e-6 · so2_check 0 viol.", status: "VERIFIED", tone: "verified" },
    { gate: "A2 · FM-8 & Mode B", requirement: "100 perturbaciones FM-8 (9 cubetas) + ET-BLoM 16p + allowlist", measurement: "0.000e+00 fuga F4 y ET-BLoM · 6/6 rutas selladas rechazadas", status: "VERIFIED", tone: "verified" },
    { gate: "A3 · Policy Gradient", requirement: "2^18 = 262.144 muestras (<= 5 SE) + F5/Residual Overlay", measurement: "Analítico máx 1,94 SE · F5Overlay 0,37/0,43 SE · Residual 1,09/0,19 SE", status: "VERIFIED", tone: "verified" },
    { gate: "A4 · C++20 Partida Doble", requirement: "BUILD-01 + 0-bit Py/C++20 + DoubleEntry + 7 casos extremos", measurement: "sha256=5ecfd7032ec031e07dfeef44 · 7/7 casos PASS · native 4/4", status: "VERIFIED", tone: "verified" },
    { gate: "A5 · PTX/SASS + Subnormales", requirement: "sm_120a .ftz=0 / .approx=0 / MMA=0 + 5 sondas no plegadas", measurement: "88 cubins 0/0/0/0 · 4 sondas 0 ULP + exp2(-127) 1 ULP subnormal", status: "VERIFIED", tone: "verified" },
  ]),
  beforeAfterBenchmarks: Object.freeze([
    { component: "sm_120a PTX .ftz / .approx / SASS .FTZ / MMA (131 cubins)", before: "5.365 / >1k / ~4.400+ / 0", after: "0 / 0 / 0 / 0 (+130 F2I enteros)", delta: "-100 % FTZ aritmético", tone: "verified" },
    { component: "DualSSABridge default_auto (N=64 / N=128 · K2-CSSSA 0-FTZ)", before: "392,6 / 404,9 ms · 146 syncs", after: "15,72 / 19,41 ms · 19 syncs", delta: "24,98x / 20,86x · -53..-59 % VRAM", tone: "verified" },
    { component: "ET-BLoM V2 (256x128 & 512x256, 1/2/3p, 0 syncs)", before: "46,1..119,9 ms · 493,2 MiB (3p)", after: "25,5..82,2 ms · 369,9 MiB (3p)", delta: "1,30x–1,62x · -123,3 MiB (-25,0 %)", tone: "verified" },
    { component: "PretrainCUDAGraphRunner (Parquet real Mode A N=64)", before: "4,259 ms (Eager F1 175,4 ms)", after: "2,269 ms · 28.205/s · 0 syncs", delta: "1,88x Grafo · 77,3x vs Eager F1", tone: "verified" },
    { component: "WorldStepperV3SoA C++20 (W=16, T=8, N=4 = 512 pasos)", before: "67,70 ms (32 pasos Py F0)", after: "2,387 ms (214.459 pasos/s)", delta: "453,7x Py F0 · 937,7x Py F1", tone: "verified" },
    { component: "F1–F5 secuencial T=8 + SO(2) pr=True (coste 0-FTZ honesto)", before: "285..2.968 ms · SO(2) 0,767 ms", after: "291..3.080 ms (-2,4..-3,0 MiB) · 0,860 ms", delta: "+0,35 %..+6,2 % (SO2 +12,1 %) -> Fase 2A", tone: "pending" },
    { component: "Experimento B (US Mode A 2010–2017 · H_O2O · 64 PIT · 68,8 s)", before: "B1 +5,69 % · B2 +1,63 % · B0 0 %", after: "CANDIDATE -4,94 % (1x) / -24,67 % (2x) · 1,004/d", delta: "FAIL 0/5 (NO_INCREMENTAL_INFO)", tone: "contaminated" },
    { component: "GPT-6.3 Astra Max Review #2 (11m 14s · 11.219 tok. razon.)", before: "Review #1 = BLOCK (2b3e3102)", after: "Perf 2A GO · Ing. F1 COND-GO · F2A 6h COND-GO", delta: "Cierre BLOCK pendiente C1–C8", tone: "pending" },
  ]),
  expBResults: Object.freeze({
    verdict: "NO_INCREMENTAL_INFO_OVER_PERMUTATION (FAIL 0/5)",
    window: "US Mode A 2010–2017 (eval 2015–2017 · 755 sesiones · H_O2O · 64 PIT · max_epoch_day 17529 < 19723)",
    runtime: "68,80 s · 0,0318 GiB alloc · 0 violaciones contables (res <= 4,4e-16) · FM-8 0.000e+00",
    diagnosis: "Las 6 herramientas estáticas F4 degradaron RankIC (+0,0164 -> +0,0138) e inflaron rotación (+35,3 % hasta 1,004/d, ~19,7 %/año costes 1x), borrando incluso el alfa bruto de B2_ridge5 (~+16,6 %/año). Prioridad Fase 2A: asignación consciente de costes/rotación + F1/F3.",
    strategies: Object.freeze([
      { strategy: "B1_momentum", net1x: "+5,69 %/año", net2x: "-1,87 %/año", sharpe1x: "+0,3076", maxDd1x: "25,07 %", rankIc: "-0,0020", turnover: "0,3828/d", note: "#1 en 1x por menor rotación", tone: "verified" },
      { strategy: "B2_ridge5", net1x: "+1,63 %/año", net2x: "-13,30 %/año", sharpe1x: "+0,0602", maxDd1x: "45,75 %", rankIc: "+0,0164", turnover: "0,7421/d", note: "Alfa bruto ~+16,6 %/año borrado por rotación", tone: "verified" },
      { strategy: "B0_cash", net1x: "+0,00 %/año", net2x: "+0,00 %/año", sharpe1x: "N/A", maxDd1x: "0,00 %", rankIc: "N/A", turnover: "0,0000/d", note: "Referencia libre de riesgo", tone: "sealed" },
      { strategy: "B4_permuted_tools_ridge", net1x: "-0,73 %/año", net2x: "-16,18 %/año", sharpe1x: "-0,0272", maxDd1x: "46,19 %", rankIc: "+0,0176", turnover: "0,7728/d", note: "Control de herramientas permutadas", tone: "pending" },
      { strategy: "B3_fp32_gbdt32", net1x: "-4,14 %/año", net2x: "-23,77 %/año", sharpe1x: "-0,1594", maxDd1x: "41,73 %", rankIc: "+0,0112", turnover: "0,9868/d", note: "Árboles FP32 estrictos (32 árboles)", tone: "pending" },
      { strategy: "CANDIDATE_f4_6tool_ridge", net1x: "-4,94 %/año", net2x: "-24,67 %/año", sharpe1x: "-0,1950", maxDd1x: "43,16 %", rankIc: "+0,0138", turnover: "1,0036/d", note: "Pierde 0/5 (p01 < 0, 1x y 2x)", tone: "contaminated" },
    ]),
  }),
  astraReview2: Object.freeze({
    threadId: "01a26ea7-dff7-7693-8169-03576f0064ea",
    duration: "11m 14s (2026-12-13T09:06:53Z -> 09:18:17Z)",
    reasoningTokens: 11219,
    verdicts: Object.freeze([
      { scope: "Ingeniería Fase 1 (ceddf98f)", verdict: "CONDITIONAL-GO", tone: "pending" },
      { scope: "Cierre formal Fase 1 (C1–C8)", verdict: "BLOCK", tone: "contaminated" },
      { scope: "Rendimiento local Fase 2A", verdict: "GO", tone: "verified" },
      { scope: "Campaña reducida 6h GPU (F1/F3)", verdict: "CONDITIONAL-GO", tone: "pending" },
      { scope: "Planes nube/campaña completos", verdict: "BLOCK", tone: "contaminated" },
      { scope: "Mode B (2024+)", verdict: "100 % SELLADO", tone: "sealed" },
    ]),
    keyObjections: Object.freeze([
      "Multiplicidad Holm imposible en 540 celdas: 0,05/540 = 9,259e-5 < 1/10.001 = 9,999e-5 (bootstrap 10k no puede rechazar ni #1).",
      "Aritmética de reloj pared: 1 sola pasada US en F1–F5 tarda 6,01 h a tasas secuenciales (30 pasadas 3 paneles = 103,94 h) -> recortado a 6 h GPU en F1+F3.",
      "Exactitud matemática vs underflow gradual: exp2(-127,0) = 0x003fffff vs 0x00400000 (1 ULP subnormal) debe separarse de la referencia exacta; resume en el mismo dispositivo exige 0 ULP.",
      "Submuestreo de colas CVaR (3,2 eventos/grupo en G=32/64) -> aplazar CVaR-DrGRPO y CODAC; priorizar asignación consciente de costes e IQL congelado.",
    ]),
  }),
});

export const WAVE2_SILICON_RECEIPTS = Object.freeze({
  commit: "1d7483dc",
  date: "2026-12-13",
  gpu: "NVIDIA GeForce RTX 5050 Laptop (sm_120a · 8 GiB / 6,37 GiB útiles)",
  phase2ATrainingStatus: "IN_PROGRESS",
  phase2ATrainingBadge: "Fase 2A F1–F5: EN CURSO",
  gpuSuite: "155/155 PASS (148/148 V15 GPU + 7/7 Ola 2 0-sync · 101,24 s)",
  astraC1C8: "8/8 CLOSED_VERIFIED (C1–C8 cerrados en silicio 1d7483dc)",
  cubinsAudit: "44 cubins sm_120a frescos: 0 PTX .ftz · 0 .approx · 0 SASS .FTZ prohibido · 0 MMA",
  transferPackage:
    "blackwell_transfer_package.py export -> verify --strict-commit (25 s, exit 0, 13 archivos): resume 0,0 (max_ulp=0), D02 NaN 0,0, FM-8 0,0, WorldStepperV3 0-bit/0-femto y 5/5 subnormales PASS.",
  threeWayPerf: Object.freeze([
    { component: "F1 · MarsTitanThreeMemoryV3", ph0: "284,72 ms", ph1: "290,95 ms", w2: "280,57 ms", speedup: "1,015x F0 / 1,037x F1", alloc: "98,45 -> 95,43 -> 95,11 MiB", syncs: "0 -> 0 -> 0", tone: "verified" },
    { component: "F2 · StandaloneHolographicBrain (sin tocar)", ph0: "387,81 ms", ph1: "389,18 ms", w2: "404,18 ms", speedup: "0,960x F0 (varianza térmica)", alloc: "214,36 -> 211,93 -> 211,02 MiB", syncs: "0 -> 0 -> 0", tone: "pending" },
    { component: "F3 · MMARRSTitan", ph0: "723,97 ms", ph1: "750,58 ms", w2: "713,53 ms", speedup: "1,015x F0 / 1,052x F1", alloc: "268,57 -> 266,15 -> 265,23 MiB", syncs: "0 -> 0 -> 0", tone: "verified" },
    { component: "F4 · Default (5x cacheado 0-ULP)", ph0: "2.968,21 ms", ph1: "3.080,22 ms", w2: "2.951,57 ms", speedup: "1,006x F0 / 1,044x F1", alloc: "330,38 -> 327,83 -> 327,30 MiB", syncs: "0 -> 0 -> 0", tone: "verified" },
    { component: "F4 · Final-Head-Only (1x opt-in)", ph0: "2.968,21 ms", ph1: "3.080,22 ms", w2: "2.337,24 ms", speedup: "1,318x F1 (-24,1 % / -22,0 % VRAM)", alloc: "330,38 -> 327,83 -> 255,62 MiB", syncs: "0 -> 0 -> 0", tone: "verified" },
    { component: "F5 · Apex Agentic (Jacobi cíclico)", ph0: "1.910,68 ms", ph1: "2.029,48 ms", w2: "1.905,82 ms", speedup: "1,003x F0 / 1,065x F1", alloc: "209,95 -> 206,93 -> 206,61 MiB", syncs: "8 -> 8 -> 0", tone: "verified" },
    { component: "PostTrainSFTEngine Arm A (F1 T=8, N=16)", ph0: "247,22 ms", ph1: "238,89 ms", w2: "220,78 ms", speedup: "1,120x F0 / 1,082x F1 (-97,4 % syncs)", alloc: "75,44 -> 72,42 -> 72,30 MiB", syncs: "278 -> 274 -> 7", tone: "verified" },
  ]),
  expB2Summary:
    "Exp B2 (US Mode A 2010–2017 H_O2O, 64 PIT, 755 ses., CPU 531,69 s): la asignación DFL consciente de costes recupera el alfa bruto borrado por rotación y certifica 18/18 rollouts C++20 WorldStepperV3SoA (0-femto, 0-bit) + 3 políticas offline IQL (2.265 transiciones, rango 55,36/64, respaldo 0,0000).",
  expB2Incumbents: Object.freeze([
    { strategy: "B0b_ew64_passive", m45_1x: "+12,86 %", m45_2x: "+12,62 %", sr1x: "+0,888", turnover: "0,0171/d", cpp1x: "+12,35 % (0,878)", cpp2x: "+12,02 % (0,854)", note: "Referencia pasiva 64 PIT (p=0,149 vs DFL)", tone: "sealed" },
    { strategy: "B1_momentum", m45_1x: "+5,69 %", m45_2x: "-1,87 %", sr1x: "+0,308", turnover: "0,3828/d", cpp1x: "+5,10 % (0,324)", cpp2x: "-0,02 % (-0,001)", note: "Titular Exp B sin control DFL", tone: "pending" },
    { strategy: "B2_ridge5", m45_1x: "+1,63 %", m45_2x: "-13,30 %", sr1x: "+0,060", turnover: "0,7421/d", cpp1x: "+1,16 % (0,046)", cpp2x: "-10,43 % (-0,417)", note: "Top-8 diario ingenuo quema alfa", tone: "contaminated" },
    { strategy: "B5_zero_rl_dfl", m45_1x: "+13,77 %", m45_2x: "+9,65 %", sr1x: "+0,490", turnover: "0,1964/d", cpp1x: "+10,82 % (0,398)", cpp2x: "+6,51 % (0,240)", note: "Fijo lambda=1 (p=0,0000 2x vs B2)", tone: "verified" },
    { strategy: "B5_dfl_causal_band", m45_1x: "+23,46 %", m45_2x: "+22,53 %", sr1x: "+0,947", turnover: "0,0430/d", cpp1x: "+22,65 % (0,928)", cpp2x: "+21,32 % (0,874)", note: "0-femto · 0-bit · 3/3 años vs B0b/B1/B2", tone: "verified" },
    { strategy: "B6_bc", m45_1x: "+17,26 %", m45_2x: "+13,99 %", sr1x: "+0,655", turnover: "0,1556/d", cpp1x: "+13,97 % (0,544)", cpp2x: "+10,41 % (0,406)", note: "BC continuo FP32 (p=0,0000 2x vs B2)", tone: "verified" },
  ]),
});

export const PHASE2A_RUN1_RECEIPTS = Object.freeze({
  commit: "1d7483dc / 66c706f2",
  date: "2026-12-13",
  gpu: "NVIDIA GeForce RTX 5050 Laptop (sm_120 · IEEE FP32 estricto)",
  wallClock: "3h 56m 41s",
  peakVramMib: 194.3,
  vramCapMib: 5632,
  pboCscv: 0.2266,
  pboPass: true,
  gate4Status: "NOT_YET_CLEARED",
  gate4Badge: "Fase 1 CLEAR (Astra #3) · Promoción BLOCK · Run 2 EN CURSO",
  run2Status: "IN_PROGRESS",
  astraReview3Status: "COMPLETED",
  splitSummary:
    "US Mode A H_O2O 64 PIT (max_day 19720 < 19723, purga 5d): train 1.008 · cal_stage2 126 · cal_rl 123 · DEV 2018–2020 (756 ses.) · LOCKED CONFIRM 2021–2023 (750 ses.).",
  invariantsSummary:
    "0-ULP SSL permutación (0.0e+00 en 4/4) · SFT ||Δθ_backbone||_2 = 5,84..10,84 (8/8) · 0-ULP resume en mitad de corrida (US_F1_TA_s42: 0.0e+00) · 8/8 rollouts C++20 WorldStepperV3SoA 0-femto · respaldo 0,0000 · CSCV PBO = 0,2266 < 0,25 (128 splits).",
  diagnosis:
    "F3_TA superó a B5 en ambas semillas en 2021–2023 (s137 SR +0,890/+0,806), pero Astra Review #3 señaló que las 12/12 trayectorias perdieron en DEV frente a B5 (+1,278) y B0b (+1,301), consumiendo 2021–2023 como desarrollo inspeccionado. Run 2 restringido (P0 F1/F3 -> F2 TA -> F5 TA) está EN CURSO tras aplicar las 4 reparaciones obligatorias del evaluador.",
  incumbents: Object.freeze([
    { name: "B0_cash", devSr: "N/A", confSr1x: "N/A", confSr2x: "N/A", confAnn1x: "+0,00 %", confDd: "0,00 %", confTo: "0,0000", cpp0f: "—", tone: "sealed" },
    { name: "B0b_ew64_passive", devSr: "+1,301 / +1,276", confSr1x: "+0,739", confSr2x: "+0,713", confAnn1x: "+7,12 %", confDd: "13,28 %", confTo: "0,0158", cpp0f: "0f", tone: "verified" },
    { name: "B1_momentum", devSr: "+0,543 / +0,190", confSr1x: "-0,130", confSr2x: "-0,437", confAnn1x: "-3,18 %", confDd: "35,06 %", confTo: "0,3917", cpp0f: "—", tone: "contaminated" },
    { name: "B2_ridge5", devSr: "+1,613 / +0,995", confSr1x: "+0,159", confSr2x: "-0,317", confAnn1x: "+4,58 %", confDd: "37,98 %", confTo: "0,6770", cpp0f: "—", tone: "pending" },
    { name: "B3_fp32_gbdt32", devSr: "+0,376 / -0,871", confSr1x: "-1,604", confSr2x: "-2,851", confAnn1x: "-16,72 %", confDd: "40,42 %", confTo: "0,7963", cpp0f: "—", tone: "contaminated" },
    { name: "B5_zero_rl_dfl", devSr: "+1,883 / +1,752", confSr1x: "+0,192", confSr2x: "+0,063", confAnn1x: "+5,51 %", confDd: "38,10 %", confTo: "0,1743", cpp0f: "0f", tone: "pending" },
    { name: "B5_dfl_causal_band", devSr: "+1,278 / +1,235", confSr1x: "+0,428", confSr2x: "+0,369", confAnn1x: "+9,74 %", confDd: "29,34 %", confTo: "0,0567", cpp0f: "0f", tone: "verified" },
    { name: "B6_bc", devSr: "+1,050 / +0,968", confSr1x: "+0,018", confSr2x: "-0,064", confAnn1x: "+0,46 %", confDd: "51,11 %", confTo: "0,1044", cpp0f: "0f", tone: "pending" },
  ]),
  neuralRuns: Object.freeze([
    { runId: "US_F1_TA_s42", devSr: "+0,344 / -0,511", confSr1x: "+0,336", confSr2x: "-0,592", confAnn1x: "+3,30 %", confDd: "10,73 %", confEce: "0,1761", confIc: "+0,0282", confTo: "0,5600", dsr1x: "0,719", note: "#1 CONF RankIC (rotación sin calibrar)", tone: "pending" },
    { runId: "US_F1_TA_s137", devSr: "-0,304 / -0,977", confSr1x: "-0,711", confSr2x: "-1,453", confAnn1x: "-14,76 %", confDd: "54,16 %", confEce: "0,1794", confIc: "-0,0195", confTo: "0,8173", dsr1x: "0,041", note: "Rotación excesiva 0,817/d", tone: "contaminated" },
    { runId: "US_F1_TB_s42", devSr: "-0,583 / -1,587", confSr1x: "-0,868", confSr2x: "-1,892", confAnn1x: "-7,30 %", confDd: "26,88 %", confEce: "0,1610", confIc: "+0,0065", confTo: "0,5447", dsr1x: "0,010", note: "SSL 0-ULP (probe +0,0182), alta rotación", tone: "contaminated" },
    { runId: "US_F1_TB_s137", devSr: "+0,006 / -1,152", confSr1x: "-1,414", confSr2x: "-2,648", confAnn1x: "-15,89 %", confDd: "46,97 %", confEce: "0,1748", confIc: "+0,0136", confTo: "0,8743", dsr1x: "0,000", note: "SSL 0-ULP (probe +0,0214), alta rotación", tone: "contaminated" },
    { runId: "US_F1_TC_s42", devSr: "-0,118 / -0,993", confSr1x: "-0,832", confSr2x: "-1,661", confAnn1x: "-4,02 %", confDd: "15,25 %", confEce: "0,1610", confIc: "+0,0065", confTo: "0,2715", dsr1x: "0,004", note: "IQL mejora a F1_TB (-50 % TO, 0f)", tone: "pending" },
    { runId: "US_F1_TC_s137", devSr: "+0,067 / -1,272", confSr1x: "-1,267", confSr2x: "-2,411", confAnn1x: "-8,50 %", confDd: "29,20 %", confEce: "0,1748", confIc: "+0,0136", confTo: "0,5180", dsr1x: "0,000", note: "IQL mejora a F1_TB (-41 % TO, 0f)", tone: "pending" },
    { runId: "US_F3_TA_s42", devSr: "+0,880 / +0,782", confSr1x: "+0,478", confSr2x: "+0,380", confAnn1x: "+7,75 %", confDd: "32,84 %", confEce: "0,1824", confIc: "-0,0127", confTo: "0,1003", dsr1x: "0,287", note: "Vence a B5 en 1x y 2x (p20d=0,672)", tone: "verified" },
    { runId: "US_F3_TA_s137", devSr: "+1,011 / +0,899", confSr1x: "+0,890", confSr2x: "+0,806", confAnn1x: "+6,31 %", confDd: "8,22 %", confEce: "0,1829", confIc: "+0,0106", confTo: "0,0403", dsr1x: "0,530", note: "Líder global: bate a los 8 incumbentes", tone: "verified" },
    { runId: "US_F3_TB_s42", devSr: "+0,888 / +0,379", confSr1x: "+0,638", confSr2x: "+0,095", confAnn1x: "+4,70 %", confDd: "11,48 %", confEce: "0,1918", confIc: "+0,0179", confTo: "0,2677", dsr1x: "0,337", note: "SSL sube RankIC (-0,0127 -> +0,0179)", tone: "verified" },
    { runId: "US_F3_TB_s137", devSr: "+0,571 / -0,279", confSr1x: "+0,429", confSr2x: "-0,486", confAnn1x: "+3,73 %", confDd: "10,95 %", confEce: "0,1758", confIc: "+0,0131", confTo: "0,5340", dsr1x: "0,202", note: "SSL sube RankIC (+0,0106 -> +0,0131)", tone: "pending" },
    { runId: "US_F3_TC_s42", devSr: "+0,894 / +0,278", confSr1x: "+0,007", confSr2x: "-0,601", confAnn1x: "+0,03 %", confDd: "8,90 %", confEce: "0,1918", confIc: "+0,0179", confTo: "0,2050", dsr1x: "0,054", note: "IQL +DEV / 0f, sobre-conservador CONF", tone: "pending" },
    { runId: "US_F3_TC_s137", devSr: "+0,742 / -0,069", confSr1x: "+0,100", confSr2x: "-0,655", confAnn1x: "+0,51 %", confDd: "8,84 %", confEce: "0,1758", confIc: "+0,0131", confTo: "0,2695", dsr1x: "0,068", note: "IQL +DEV / 0f, sobre-conservador CONF", tone: "pending" },
  ]),
  astraReview3: Object.freeze({
    threadId: "01a26fff-aeec-7b23-8716-1c1b53658067",
    duration: "10m 11s (2026-12-13T15:22:24Z -> 15:32:47Z)",
    reasoningTokens: 12684,
    phase1FormalClosure: "CLEAR",
    c1C8Disposition: "8/8 ACCEPTED",
    verdicts: Object.freeze([
      { scope: "Cierre formal ingeniería Fase 1 (1d7483dc + 66c706f2)", verdict: "CLEAR (8/8 C1–C8 ACCEPTED)", tone: "verified" },
      { scope: "Run 1 factibilidad de ingeniería", verdict: "GO", tone: "verified" },
      { scope: "Run 1 valor económico incremental / Promoción", verdict: "FAIL TO ESTABLISH / BLOCK", tone: "contaminated" },
      { scope: "Calibración cal_stage2 (escala a>=0, b=0, λ=2 / T>0)", verdict: "CONDITIONAL-GO / GO safeguards", tone: "pending" },
      { scope: "Run 2 local RTX 5050 (2h 03m 19s restantes)", verdict: "CONDITIONAL-GO — restricted", tone: "pending" },
      { scope: "Expansión Fase 2B / Offline IQL / Cloud G4 2B-0", verdict: "DEFER / BLOCK", tone: "contaminated" },
      { scope: "Mode B (>= 2024-01-01Z)", verdict: "REMAIN 100 % SEALED", tone: "sealed" },
    ]),
    evaluatorRepairs: Object.freeze([
      "1) Bootstrap unilateral superior sobre media diaria emparejada H1: E[d_t] > 0 (>= 9.999 remuestras, +1, bloques 20d/40d) reemplazando p bilateral de Sharpe.",
      "2) Purga real de 5 sesiones bursátiles US (no 5 días naturales de 3–4 laborables) + aserción max(target_avail_ts) < min(next_decision_ts).",
      "3) Un único libro contable económico canónico + tope causal ex-ante 10 % vol anualizada (20 sesiones previas, 0 apalancamiento, ±10 % uso riesgo) + series diarias en --reuse-baselines-json.",
      "4) Calibradores escalares no degenerados en cal_stage2: a >= 0, b = 0, lambda_tc = 2 congelado (a = 0 falla) + T > 0 fuera de decisiones de cartera.",
    ]),
  }),
});

export const PHASE0_RTX5050_BASELINE = Object.freeze({
  commit: "2b3e3102",
  date: "2026-12-13",
  gpu: "NVIDIA GeForce RTX 5050 Laptop (sm_120a · 8 GiB / 6,37 GiB útiles)",
  gateVerdict: "BLOCK -> P0.0..P0.8 (GPT-6.3 Astra Max Review #1)",
  sequentialFamilies: Object.freeze([
    { family: "F1", model: "MarsTitanThreeMemoryV3", params: "307.481", p50Ms: "284,72 ms", throughput: "1.798,3/s", allocResMib: "98,45 / 324 MiB", syncs: "0", liveGrads: "17/19 (memory_bank)", status: "verified" },
    { family: "F2", model: "StandaloneHolographicBrainModel", params: "655.806", p50Ms: "387,81 ms", throughput: "1.320,2/s", allocResMib: "214,36 / 664 MiB", syncs: "0", liveGrads: "32/32 (holographic_3l)", status: "verified" },
    { family: "F3", model: "MMARRSTitan", params: "1.209.156", p50Ms: "723,97 ms", throughput: "707,2/s", allocResMib: "268,57 / 464 MiB", syncs: "0", liveGrads: "21/21 (neuromod_mem)", status: "verified" },
    { family: "F4", model: "MMARRSTitan + Arsenal32", params: "783.446", p50Ms: "2.968,21 ms (10,4x F1)", throughput: "172,5/s", allocResMib: "330,38 / 556 MiB", syncs: "0", liveGrads: "206/208 (arsenal+mem)", status: "verified" },
    { family: "F5", model: "MarsTitanF5ApexAgentic", params: "1.342.801", p50Ms: "1.910,68 ms", throughput: "268,0/s", allocResMib: "209,95 / 436 MiB", syncs: "8 (1/ses.)", liveGrads: "86/89 (t0_* muertos)", status: "verified" },
  ]),
  microBenchmarks: Object.freeze([
    { component: "PretrainWorldModelEngine (Parquet real Mode A)", baseline: "171,48 ms · 886 syncs", fastPath: "4,26 ms · 0 syncs (CUDAGraph)", delta: "40,3x · 15.028,8/s", status: "verified" },
    { component: "DualSSABridge K2-CSSSA (N=64 / N=128)", baseline: "392,6 / 404,9 ms · 146 syncs", fastPath: "12,6 / 13,4 ms · 19 syncs", delta: "31,1x / 30,3x (requiere P0.2 .ftz=0)", status: "verified" },
    { component: "ET-BLoM V2 (256x128 -> 512x256, 0 syncs)", baseline: "0,71 ms (off) -> 46,1 ms (1p)", fastPath: "78,4 ms (2p, -48,0 %) · 119,9 ms (3p, 493 MiB)", delta: "+122-130 MiB/pasada FP64", status: "verified" },
    { component: "F2 SO(2) Retract fwd+bwd (1024x128)", baseline: "0,744 ms (preserve=False)", fastPath: "0,767 ms (preserve=True) · 73,04 MiB", delta: "VJP tangencial 2D: 560x menos error", status: "verified" },
    { component: "Auditoría hardware sm_120a (134 cubins / 24 kernels)", baseline: "0 / 134 MMA Tensor-Core", fastPath: "100/134 PTX .ftz · 109/134 SASS .FTZ", delta: "16/134 estrictos 0/0 -> cierre P0.2", status: "verified" },
  ]),
});

export const CANONICAL_45_METRICS_GROUPS = Object.freeze([
  {
    id: "base-31",
    group: "31 Métricas Base Canónicas",
    count: 31,
    scope: "Exactitud puntual, distribución probabilística, clasificación direccional, rendimiento financiero y riesgo",
    examples: "mae, rmse, crps, pinball_mean, ece, brier, rank_ic, pearson_ic, hit_rate, mcc, sharpe_1x, sortino, calmar, max_drawdown, turnover, var05, es05",
    modeAStatus: "VERIFIED (225/225 finitas en pruebas controladas)",
    fullCampaignStatus: "PENDING (campañas completas DS1/DS2)",
  },
  {
    id: "expansions-8",
    group: "8 Expansiones de Nivel y Estrés de Costes",
    count: 8,
    scope: "Robustez de ejecución 2x/3x costes, cobertura conformal al 90 % y pruebas de backtesting VaR",
    examples: "pooled_mae, sharpe_2x, sharpe_3x, picp_90, pinaw_90, var05_kupiec_p, var05_christoffersen_p, var05_cc_p",
    modeAStatus: "VERIFIED (motor V15Canonical45MetricsEngine)",
    fullCampaignStatus: "PENDING (campañas completas DS1/DS2)",
  },
  {
    id: "differentiated-6",
    group: "6 Métricas Diferenciadas de Señal y Equilibrio",
    count: 6,
    scope: "Calidad transversal neutralizada, dispersión de quintiles y equilibrio multiclase",
    examples: "precision, macro_f1, balanced_accuracy, icir, neutralized_ic, top_quintile_spread_bps",
    modeAStatus: "VERIFIED (cierre METRIC-01 sin centinelas falsos)",
    fullCampaignStatus: "SEALED en Mode B (>= 2024-01-01Z)",
  },
]);

export const ROBUSTNESS_9_PROTOCOLS = Object.freeze([
  { id: "P1", name: "Walk-Forward Purgado y Embargado", rule: "Splits cronológicos estrictos con purga real por madurez de etiqueta (sin fuga D02/D04)", status: "VERIFIED" },
  { id: "P2", name: "CPCV y Probabilidad de Sobreajuste (PBO)", rule: "Combinatorial Purged Cross-Validation + PBO para rechazar ganadores sobreajustados", status: "VERIFIED" },
  { id: "P3", name: "Deflated Sharpe Ratio (DSR)", rule: "Corrección por ensayos múltiples con anualización única (cierre E16)", status: "VERIFIED" },
  { id: "P4", name: "Hansen SPA y White Reality Check", rule: "Pruebas de superioridad predictiva frente a la jerarquía de controles B0..B6", status: "PENDING" },
  { id: "P5", name: "Bootstrap de Bloques de 20 Días", rule: "10.000 remuestras por bloques cronológicos + pantalla Bonferroni 1 % (ejecutado en Exp B: 0/5 victorias)", status: "VERIFIED" },
  { id: "P6", name: "Estrés de Costes 1x / 2x / 3x + Fechas", rule: "Comisiones, spread, impacto Obizhaeva-Wang y timbre CN fechado 10 -> 5 bps (2023-08-28)", status: "VERIFIED" },
  { id: "P7", name: "Regímenes y Choques Contrafactuales", rule: "Estrés por crisis históricas (2008 GFC, 2020 COVID) y choques analíticos 0-fuga", status: "VERIFIED" },
  { id: "P8", name: "Aislamiento Transversal FM-8 (0-ULP)", rule: "100 perturbaciones entre las 9 cohortes US/CN/Crypto con fuga exacta 0.000e+00 (Exp A2)", status: "VERIFIED" },
  { id: "P9", name: "Frontera Sellada Mode B (2024+)", rule: "Lista blanca fail-closed Mode A y candado irreversible >= 2024-01-01T00:00:00Z", status: "SELLADO" },
]);

export const EXTERNAL_SOTA_BASELINES = Object.freeze([
  {
    paper: "Kronos",
    ref: "arXiv:2508.02739v1 (AAAI 2026)",
    window: "Pre-train <= 2024-06 · Test >= 2024-07",
    comparability: "CONTAMINADO Mode B",
    tone: "contaminated",
    receipt: "Kronos_large: CSI300 AER 0,2193 / IR 1,4177; Price RankIC 0,0267 (11 mkts); GARCH vence en NASDAQ Vol (0,1259 vs 0,1503). Descalificado para Mode B.",
  },
  {
    paper: "FinTSB",
    ref: "arXiv:2502.18834 (FCS 2026)",
    window: "Train 2008–2023 -> Test 2024 (CSI 300)",
    comparability: "Limpio Mode A -> B",
    tone: "verified",
    receipt: "Protocolo más limpio frente a nuestro corte: documenta colapso OOS en 2024 en 11 modelos DL (Localformer IC 0,044 -> 0,003).",
  },
  {
    paper: "FinVerse",
    ref: "arXiv:2608.03259 (Ago 2026)",
    window: "Pre-train < 2020 · Eval 2020–2025",
    comparability: "Limpio Mode A (2020-23)",
    tone: "verified",
    receipt: "43 TSFMs (r=0,43 vs GIFT-Eval): #1 Reverso Small, #2 Chronos-2 Synth, #3 TimesFM 2.5; brecha punto vs cartera (TiRex 1.1 #1/#22 vs TimesFM 2.0 #38/#1).",
  },
  {
    paper: "FinWorld",
    ref: "arXiv:2508.02292v2",
    window: "2015-05..2025-05 (corte 2023-05)",
    comparability: "Solapamiento Mode B (16m)",
    tone: "pending",
    receipt: "DJ30 líder TimeXer (0,0529/0,0062); cartera líder SAC (S&P500 SR 1,599, DJ30 SR 1,597). Anomalía de escala MDD en Tabla 4 documentada.",
  },
  {
    paper: "FinMultiTime",
    ref: "arXiv:2506.05019v2",
    window: "Hasta 2025 (HS300 / S&P500 H=24/48/96)",
    comparability: "Solapamiento Mode B",
    tone: "pending",
    receipt: "Bimodal FTS-Text-MoE; evidencia colas extremas en TimeNet H=24 S&P500 (MAE 0,0052 vs MSE 0,0594, RMSE ~47x MAE).",
  },
  {
    paper: "MASTER",
    ref: "arXiv:2312.15235",
    window: "CSI 300 / CSI 800 pre-2024",
    comparability: "Limpio Mode A",
    tone: "verified",
    receipt: "Referencia canónica de atención mercado-activo en Tabla 1 primaria (ya enfrentado en Mode A en Olas 1–2).",
  },
  {
    paper: "TradeMaster",
    ref: "NeurIPS 2023",
    window: "DJ30 pre-2024",
    comparability: "Limpio Mode A",
    tone: "verified",
    receipt: "Referencia clásica de RL financiero en Tabla 2 primaria; referencia histórica frente a nuestra política Phase 1 Zero-RL DFL -> IQL.",
  },
]);

// Recibos verificados de la consolidación V15 (bf59da91) y de las Olas 3B–4C en silicio
// Blackwell. Solo cifras con huella SHA-256 en disco; lo no medido queda marcado como pendiente.
export const WAVES_3B_TO_4C_RECEIPTS = Object.freeze({
  consolidationCommit: "bf59da91",
  branch: "wave5/v15-master-integration",
  dualCertifiedModules: 42,
  importableModules: 367,
  repoFilesVerified: 949,
  certificationGate: "2/2 NEON_GO + CARBON_GO (Gemini 4 Neon XHigh + Gemini 4 Carbon High)",
  commits: Object.freeze([
    { id: "#1A", sha: "9cddf0e6", summary: "32 módulos Olas 3B–4C, simulador Wave 4 C++20 y poda de 13 ficheros muertos", receipt: "703/703 pruebas · CTest 5/5 + ASan/UBSan 5/5" },
    { id: "#1B", sha: "e205a8e6", summary: "4 herramientas, grupos PEP 735 y objetivos make monitor/audit-*", receipt: "audit-z3 3/3 · audit-oracles 17/17 · 240 paquetes sin CVE" },
    { id: "#1C", sha: "3c43a4ad", summary: "Registro canónico, runtime Mode A y 4 lanzadores de campaña", receipt: "87/87 pruebas · 361 módulos · 935 ficheros" },
    { id: "#2", sha: "bf59da91", summary: "6 módulos Olas 3E/3H/4C, 6.ª suite CTest y descubrimiento US + CN", receipt: "93/93 pruebas · CTest 6/6 · 367 módulos · 949 ficheros" },
  ]),
  ctestSuites: Object.freeze([
    "v15_world_sim_core",
    "v15_multiagent_sim",
    "v15_rollout_soa",
    "v15_baremetal_w3b",
    "v15_wave4_cpp20_sim_upgrade",
    "v15_wave4c_cpp20_accel",
  ]),
  g4Campaigns: Object.freeze([
    { tag: "wave3c_top1024_s42", wave: "Ola 3C", config: "16 ép + 5 SSL · CUDAGraph", wallS: 4572.82, smPeakMean: "100 % / 92,54 %", vramMib: 10663, sha256: "7ab58f655e248b7e35caf9fad08272d1328d370e832cea77c6975438035a67a9", headline: "Sharpe C++20 2x +3,84..+5,47 puntos en 5/5" },
    { tag: "wave3c_top256_s42_clean", wave: "Ola 3C", config: "16 ép + 5 SSL · inmediata", wallS: 7133.71, smPeakMean: "100 % / 73,89 %", vramMib: 10739, sha256: "f21224a3a56bd155c3538382d2dd09662c90d6ef74027f06d15362a165efd6dd", headline: "GP-01 PASS 3/5 · F3 RankIC +0,02297" },
    { tag: "wave3c_top256_modern1764_s42", wave: "Ola 3C", config: "16 ép + 5 SSL · modern_1764", wallS: 10383.96, smPeakMean: "100 % / 73,78 %", vramMib: 11695, sha256: "47cd706371ea488713446084da02e74e7102fb6ac61c9c8390b3d8833fc56ed9", headline: "RankIC crudo sube en 5/5 frente a historia completa" },
    { tag: "wave3d_paired_top256_s42", wave: "Ola 3D", config: "pareada · 4 ép · 5 MPS", wallS: 3591.11, smPeakMean: "100 % / 61,90 %", vramMib: 3811, sha256: "4954d810a574885aae9bb72f69662f55e04ab21a79480673a79ac6baa3f455e8", headline: "F1 gana 5/5 métricas · F3 RankIC +0,0243" },
    { tag: "wave3d_paired_top1024_s42", wave: "Ola 3D", config: "pareada · 4 ép · memoria 2.048", wallS: 3601.79, smPeakMean: "100 % / 61,75 %", vramMib: 3811, sha256: "e987388ae7c61e22a44138de52b90d83950a6da3d3be6c34a3b5e3a986466218", headline: "F3 RankIC +0,0256 · F1 +0,0225" },
    { tag: "wave3d_paired_top256_ep12_s42", wave: "Ola 3D", config: "pareada · 12 ép", wallS: 10056.7, smPeakMean: "100 % / 62,29 %", vramMib: 4063, sha256: "3489a57a45bc51d28a91434cffdd4dc179f0d29bef7e4f28ea520db78beabd1b", headline: "F2 gana Sharpe +0,380 · F3/F5 sobre-amplifican" },
    { tag: "wave3f_paired_us_top256_ep12_s42", wave: "Ola 3F", config: "pareada · 12 ép · M1..M5", wallS: 9622.28, smPeakMean: "100 % / 63,29 %", vramMib: 4047, sha256: "1abeaaa58a80f5335394b62002331a79fef5ff9372f5ff67441d5b655876e9cd", headline: "FP ECE_lo -19..-73 % en 5/5 · CRPS +0,95..+1,97 %" },
    { tag: "wave3f_paired_us_top1024_ep12_s42", wave: "Ola 3F", config: "pareada · 12 ép · memoria 2.048", wallS: 9708.5, smPeakMean: "100 % / 63,14 %", vramMib: 4047, sha256: "09d26fe826cd4f089475d96be225fc8338040d59be70598f942f02357de9caa7", headline: "F5 Sharpe -0,337 -> +0,448 · CRPS +1,01..+1,98 %" },
  ]),
  wave3fTop1024: Object.freeze([
    { family: "F1", mse: "+0,11 %", rankIc: "+0,02110 -> +0,01205", sharpe: "-0,111 -> -0,428", eceLo: "0,0494 -> 0,0401", crps: "+1,33 %", tone: "pending" },
    { family: "F2", mse: "-0,00 %", rankIc: "+0,01982 -> +0,01923", sharpe: "+0,249 -> +0,160", eceLo: "0,0692 -> 0,0186", crps: "+1,98 %", tone: "pending" },
    { family: "F3", mse: "+0,05 %", rankIc: "+0,02176 -> +0,02025", sharpe: "-0,054 -> +0,336", eceLo: "0,0445 -> 0,0329", crps: "+1,21 %", tone: "pending" },
    { family: "F4", mse: "-0,03 %", rankIc: "+0,01148 -> +0,01529", sharpe: "-0,777 -> -0,158", eceLo: "0,0425 -> 0,0330", crps: "+1,25 %", tone: "verified" },
    { family: "F5", mse: "-0,51 %", rankIc: "+0,01692 -> +0,02139", sharpe: "-0,337 -> +0,448", eceLo: "0,0572 -> 0,0223", crps: "+1,01 %", tone: "verified" },
  ]),
  wave4cRealOos: Object.freeze({
    domain: "US",
    assets: 188,
    sessions: 1001,
    rlEpochs: 40,
    elapsedS: 245.77,
    maxResidualFemto: 0,
    reportSha256: "e91b6e04fba95d06b2198dd6c2255905af8f8f17e81e4370dd9cc3285933f760",
    families: Object.freeze([
      { family: "F1", before2x: "-0,154", after2x: "+0,764", maxDd: "0,239 -> 0,076", turnover: "0,002", pbo: "0,200", gate: "REJECT" },
      { family: "F2", before2x: "+1,299", after2x: "+0,000", maxDd: "0,080 -> 0,000", turnover: "0,000", pbo: "0,100", gate: "REJECT" },
      { family: "F3", before2x: "+1,294", after2x: "+0,000", maxDd: "0,134 -> 0,000", turnover: "0,000", pbo: "0,000", gate: "REJECT" },
      { family: "F4", before2x: "+0,680", after2x: "-0,539", maxDd: "0,082 -> 0,004", turnover: "0,000", pbo: "0,400", gate: "REJECT" },
      { family: "F5", before2x: "-1,055", after2x: "-0,809", maxDd: "0,792 -> 0,642", turnover: "0,270", pbo: "0,200", gate: "REJECT" },
    ]),
  }),
  pending: Object.freeze([
    { item: "Olas 3G + 3H + 3E VolStd con las 4 curas (US/CN, L//2 = 2/3)", status: "EN EJECUCIÓN" },
    { item: "Ola 4D: zona muerta adaptativa KKT", status: "EN AUDITORÍA 2/2" },
    { item: "Preentrenamiento JEPA V2 y plano F1 de tres memorias", status: "PENDIENTE" },
    { item: "Campañas de universo completo DS1 + DS2 en 1×/2× RTX PRO 6000", status: "PENDIENTE" },
  ]),
  modeBSealed: true,
});

// Recibos verificados del Commit #5 (23443003) y Olas 3J–5E en silicio NVIDIA Blackwell sm_120.
export const WAVES_3J_TO_5E_RECEIPTS = Object.freeze({
  commitSha: "23443003",
  commitFullSha: "234430038c1d6efd740f6b192ed81b8707a26c0f",
  branch: "wave5/v15-master-integration",
  dualCertifiedModulesTotal: 56,
  importableModules: 381,
  makeCheckPassed: 6506,
  makeCheckFailed: 0,
  makeCheckErrors: 0,
  makeCheckSkipped: 189,
  makeCheckSeconds: 5876.66,
  ctestSuites: 6,
  z3Audits: "3/3",
  mathReferenceAudits: "17/17",
  openCves: 0,
  tritonZeroFtzModules: 18,
  wave4fR3: Object.freeze({
    sha256: "19e78aa5e31ca46eaa9e2621daad654f8f6076ee896eac89be67f987dd84443c",
    mutantsKilled: "24/24",
    firewallBlocked: "104/104",
    whiteNoiseSeedsZeroTurnover: "20/20",
    haltedGrossCapDiscontinuity: "0,0",
  }),
  siliconTritonSm120: Object.freeze({
    receiptSha256: "4160519a92ca650cb061a9537c87274602cb08ed09bb07448a4074f6eedce3dd",
    sigregMaxErrFp64: "1,63e-11",
    spillsBytes: 0,
  }),
  wave3jD128Top512Completed: "20/20",
  wave3jHighlights: Object.freeze([
    { label: "CN s42 · F1", sha256: "b2b0664e7cd61b5f22d82afffbbfb78972731e9a24462bc483d29f86e284e96c", metric: "R² +0,00287 -> +0,00411 · RankIC +0,04132 -> +0,07542 · Dir F1 0,537 -> 0,557" },
    { label: "CN s42 · F4", sha256: "9c7550cf0b5da9b847135b2ce12a9726ec378f32e68421a111682136b5a39864", metric: "R² +0,00043 -> +0,00174 (+4,0x) · RankIC -0,02613 -> +0,07761 · SR2x -5,046 -> +0,028" },
    { label: "US s43 · F3", sha256: "bc38501fa735071608ee260fac557560728490cb6c28742626ae3e4eff055ad6", metric: "MSE -0,04 % (t=+2,38) · R² +0,00038 -> +0,00073 · RankIC +0,0161 -> +0,0241" },
    { label: "US s42 · F5", sha256: "b99ea36100589d1912fa038ecdd200cbe8735f57f2d59658e056765ce4b305d0", metric: "CRPS -0,13 % (t=+2,72) · Dir F1 0,500 -> 0,616" },
    { label: "CN s43 · F5", sha256: "c16dc763e2dc68314a964573e41c64af4e6b2a7eaf198bb49cc81cb07cc125f8", metric: "R² +0,00157 -> +0,00169 · RankIC +0,0463 -> +0,0552 · Dir F1 0,352 -> 0,468" },
  ]),
  wave3g3hVolStd: Object.freeze([
    { variant: "L//2 = 2 (US Top-256 ep8)", sha256: "882ba78730ea45f33eed92d2b7c3ea45d19c0f00b0f6f86bb0163673ae2a541c", mse: "-24,70 %..-54,31 %", crps: "-5,74 %..-38,20 %", note: "eb_n=188,0 · 5/5 0-ULP · PICP90 0,985..0,991 conservadora" },
    { variant: "L//2 = 3 (US Top-256 ep8)", sha256: "a10fb1f3b3e06e960dcf04e17a225037229f1534f66b600813db89f4aef2d829", mse: "-24,73 %..-54,34 %", crps: "-6,10 %..-38,39 %", note: "Supera a L//2=2 en 4/5 familias (F1/F2/F3/F5) en MSE y CRPS; F5 R² +0,01932" },
  ]),
  scaleGuard2xPro6000: Object.freeze({
    budgetCapEur: 91.0,
    safeSpendCapEur: 77.35,
    spotMaxHours: 18.76,
    standardMaxHours: 8.21,
    fit7bRangeGibPerGpu: "59,01–87,69 GiB/GPU (<= 90 GiB)",
    overflow9bRangeGibPerGpu: "90,46–110,38 GiB/GPU (rechazado)",
    v15bOpenSecUs15300: 0.0081,
  }),
  modeBSealed: true,
});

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

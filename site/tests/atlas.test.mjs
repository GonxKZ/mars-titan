import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  SCIENTIFIC_STATUS,
  LEGAL_FM8_PARTITIONS,
  SHARED_ORGANS,
  V15_STACK_NODES,
  BLACKWELL_SCALES,
  BLACKWELL_MODES,
  BLACKWELL_HARDWARE,
  CANONICAL_FAMILIES,
  BITEMPORAL_DATASETS,
  HARDWARE_MATRIX,
  WAVE4_BENCHMARKS,
  PHASE1_CLOSURE_RECEIPTS,
  WAVE2_SILICON_RECEIPTS,
  PHASE2A_RUN1_RECEIPTS,
  PHASE0_RTX5050_BASELINE,
  WAVES_3B_TO_4C_RECEIPTS,
  WAVES_3J_TO_5E_RECEIPTS,
  CANONICAL_45_METRICS_GROUPS,
  ROBUSTNESS_9_PROTOCOLS,
  EXTERNAL_SOTA_BASELINES,
  evaluateMemoryConfiguration,
  getFamily,
  getDataset,
  getHardware,
  getStackNode,
} from "../atlas.mjs";
import { wrapSvgLines } from "../view-method.mjs";

const SITE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("estado científico V15 declara honestamente 0 campañas completas DS1/DS2 y Mode B sellado", () => {
  assert.equal(SCIENTIFIC_STATUS.predictiveTrainingsExecuted, 0);
  assert.equal(SCIENTIFIC_STATUS.controlledModeACertifications, 5);
  assert.equal(SCIENTIFIC_STATUS.modeBSealed, true);
  assert.equal(SCIENTIFIC_STATUS.modeACutoffIso, "2024-01-01T00:00:00Z");
  assert.equal(SCIENTIFIC_STATUS.canonicalFamiliesCount, 5);
  assert.equal(SCIENTIFIC_STATUS.bitemporalDatasetsCount, 2);
  assert.equal(SCIENTIFIC_STATUS.wave3InnovationsCount, 35);
  assert.equal(SCIENTIFIC_STATUS.wave4TritonCommitCubins, 24);
  assert.equal(SCIENTIFIC_STATUS.provenInvariantsCount, 22);
  assert.equal(SCIENTIFIC_STATUS.closedCounterexamplesCount, 7);
  assert.equal(SCIENTIFIC_STATUS.trackedLegacySeamCounterexamplesCount, 3);
  assert.equal(SCIENTIFIC_STATUS.auditedCounterexamplesTotal, 10);
  assert.equal(SCIENTIFIC_STATUS.v15TestSuitesCount, 65);
  assert.equal(SCIENTIFIC_STATUS.v15TestsCount, 2890);
  assert.equal(SCIENTIFIC_STATUS.v15HypothesisPropertiesCount, 1005);
  assert.equal(SCIENTIFIC_STATUS.phase0Commit, "2b3e3102");
  assert.equal(SCIENTIFIC_STATUS.phase1Commit, "ceddf98f");
  assert.equal(SCIENTIFIC_STATUS.phase1MutationKills, 41);
  assert.equal(SCIENTIFIC_STATUS.phase1CubinsZeroFtz, 131);
  assert.equal(SCIENTIFIC_STATUS.canonicalMetricsCount, 45);
  assert.equal(SCIENTIFIC_STATUS.robustnessProtocolsCount, 9);
});

test("registro canónico del atlas contiene exactamente F1..F5 y reserva RL Etapa 4 a F5", () => {
  assert.deepEqual(
    CANONICAL_FAMILIES.map(f => f.id),
    ["F1", "F2", "F3", "F4", "F5"]
  );
  for (const fam of CANONICAL_FAMILIES) {
    assert.equal(fam.organs.length, 4, `${fam.id} debe documentar 4 órganos principales`);
    assert.equal(fam.metrics.length, 4, `${fam.id} debe documentar 4 recibos cuantitativos`);
    assert.equal(fam.stage4RlEligible, fam.id === "F5");
  }
  assert.equal(getFamily("F6").id, "F1", "familias fuera de F1..F5 hacen fallback seguro a F1");
});

test("datasets bitemporales DS1 y DS2, órganos compartidos y las 9 cohortes legales FM-8 están completos", () => {
  assert.deepEqual(
    BITEMPORAL_DATASETS.map(d => d.id),
    ["DS1", "DS2"]
  );
  assert.deepEqual(
    LEGAL_FM8_PARTITIONS.map(p => p.id),
    [17, 18, 22, 23, 35, 38, 39, 52, 53]
  );
  assert.equal(SHARED_ORGANS.length, 6);
  const w3Organ = SHARED_ORGANS.find(o => o.name === "V15Wave3ArchitectureSuite");
  assert.ok(w3Organ);
  assert.equal(w3Organ.modulePath, "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py");
  assert.equal(getDataset("DS2").id, "DS2");
  assert.equal(getDataset("UNKNOWN").id, "DS1");
});

test("pila interactiva V15 Wave-1..4 tiene 9 nodos clicables con pruebas ANTES/DESPUÉS", () => {
  assert.equal(V15_STACK_NODES.length, 9);
  for (const node of V15_STACK_NODES) {
    assert.ok(node.before.length > 10);
    assert.ok(node.after.length > 10);
    assert.equal(node.metrics.length, 3);
  }
  assert.equal(getStackNode("triton-opt").id, "triton-opt");
  assert.equal(getStackNode("inexistente").id, "ds-pit");
});

test("explorador Blackwell 500M/1B/4B bloquea fail-closed offload en DGX GB10, marca OOM en RTX 5050 y valida G4/B200", () => {
  assert.equal(BLACKWELL_SCALES.length, 3);
  assert.equal(BLACKWELL_MODES.length, 3);
  assert.equal(BLACKWELL_HARDWARE.length, 5);
  assert.equal(BLACKWELL_HARDWARE.some(h => /h100|sm_90/i.test(`${h.id} ${h.arch} ${h.label}`)), false);

  // DGX GB10 unificada + Discrete BEMA Offload -> FORBIDDEN fail-closed!
  const gb10Offload = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F1",
    hardware: "dgx-gb10",
    mode: "discrete_offload_20b",
  });
  assert.equal(gb10Offload.status, "FORBIDDEN");
  assert.ok(gb10Offload.explanation.includes("BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY"));

  // 1x RTX PRO 6000 (96 GiB) + 4B On-GPU 28 B/p -> HARD OOM (> 96 GiB)
  const rtx28b = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F1",
    hardware: "rtx6000-1x",
    mode: "on_gpu_bema_28b",
  });
  assert.equal(rtx28b.status, "OOM");
  assert.ok(rtx28b.gpuPeakGib > 96);

  // 1x RTX PRO 6000 + 4B Discrete BEMA Offload -> GO (<= 84 GiB seguro)
  const rtxOffload = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F1",
    hardware: "rtx6000-1x",
    mode: "discrete_offload_20b",
  });
  assert.equal(rtxOffload.status, "GO");
  assert.ok(rtxOffload.gpuPeakGib <= 84.0);
  assert.ok(rtxOffload.hostRamGib > 28 && rtxOffload.hostRamGib < 32);

  // 2x RTX PRO 6000 + 4B On-GPU 28 B/p sharded -> GO
  const rtx2x = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F5",
    hardware: "rtx6000-2x",
    mode: "on_gpu_bema_28b",
  });
  assert.equal(rtx2x.status, "GO");
  assert.equal(rtx2x.isSharded2x, true);

  // RTX 5050 Laptop 8 GiB + 500M/1B/4B -> OOM (laboratorio local D=128..512)
  for (const scale of ["500M", "1B", "4B"]) {
    const lab5050 = evaluateMemoryConfiguration({
      scale,
      family: "F1",
      hardware: "rtx5050-8g",
      mode: "discrete_offload_20b",
    });
    assert.equal(lab5050.status, "OOM", `RTX 5050 8 GiB debe reportar OOM para ${scale}`);
  }

  // HGX B200 180 GiB (sm_100) + 4B On-GPU 28 B/p -> GO sin offload
  const b200 = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F1",
    hardware: "b200-180g",
    mode: "on_gpu_bema_28b",
  });
  assert.equal(b200.status, "GO");
  assert.ok(b200.gpuPeakGib <= 165.0);
});

test("tablas de mediciones reales en DGX cubren 5 familias, 500M/1B/4B, SFT y RL", () => {
  assert.equal(WAVE4_BENCHMARKS.exp35Summary.length, 5);
  assert.equal(WAVE4_BENCHMARKS.liveScale.length, 4);
  assert.equal(WAVE4_BENCHMARKS.sftCalibration.length, 5);
  assert.equal(WAVE4_BENCHMARKS.rlStack.length, 4);
  assert.equal(WAVE4_BENCHMARKS.unresolvedNotes.length, 5);
});

test("matriz bare-metal cubre exclusivamente perfiles NVIDIA Blackwell (RTX PRO 6000, RTX 5050, B200, DGX GB10)", () => {
  assert.equal(HARDWARE_MATRIX.length, 4);
  assert.ok(getHardware("g4-epyc-rtx6000").gpuArch.includes("sm_120"));
  assert.ok(getHardware("lab-rtx5050-8g").gpuArch.includes("sm_120"));
  assert.ok(getHardware("a4-hgx-b200").gpuArch.includes("sm_100"));
  assert.ok(getHardware("dgx-grace-gb10").gpuArch.includes("sm_121"));
  assert.equal(HARDWARE_MATRIX.some(h => /h100|sm_90/i.test(`${h.id} ${h.gpuArch} ${h.title}`)), false);
});

test("cierre Fase 1 (ceddf98f) registra 6 pistas, 24 bugs, 41/41 mutantes y Exp A 5/5 PASS", () => {
  assert.equal(PHASE1_CLOSURE_RECEIPTS.commit, "ceddf98f");
  assert.equal(PHASE1_CLOSURE_RECEIPTS.tracksSignedOff, 6);
  assert.equal(PHASE1_CLOSURE_RECEIPTS.subtleBugsClosed, 24);
  assert.equal(PHASE1_CLOSURE_RECEIPTS.mutationKills, 41);
  assert.equal(PHASE1_CLOSURE_RECEIPTS.mutationTotal, 41);
  assert.equal(PHASE1_CLOSURE_RECEIPTS.expAGates.length, 5);
  assert.ok(PHASE1_CLOSURE_RECEIPTS.expAGates.every(g => g.status === "VERIFIED"));
  assert.equal(PHASE1_CLOSURE_RECEIPTS.beforeAfterBenchmarks.some(r => /PENDING Exp B|PENDING Astra Review #2/.test(r.delta)), false);
});

test("Experimento B (FAIL 0/5 honesto) y GPT-6.3 Astra Max Review #2 están íntegros y trazables", () => {
  const expB = PHASE1_CLOSURE_RECEIPTS.expBResults;
  assert.match(expB.verdict, /NO_INCREMENTAL_INFO_OVER_PERMUTATION/);
  assert.equal(expB.strategies.length, 6);
  assert.equal(expB.strategies[0].strategy, "B1_momentum");
  assert.equal(expB.strategies.at(-1).strategy, "CANDIDATE_f4_6tool_ridge");
  assert.equal(expB.strategies.at(-1).tone, "contaminated");

  const astra2 = PHASE1_CLOSURE_RECEIPTS.astraReview2;
  assert.equal(astra2.threadId, "01a26ea7-dff7-7693-8169-03576f0064ea");
  assert.equal(astra2.reasoningTokens, 11219);
  assert.equal(astra2.verdicts.length, 6);
  assert.equal(astra2.keyObjections.length, 4);
  assert.ok(astra2.verdicts.some(v => v.scope.includes("Rendimiento local") && v.verdict === "GO"));
  assert.ok(astra2.verdicts.some(v => v.scope.includes("Cierre formal") && v.verdict === "BLOCK"));
});

test("Ola 2 (1d7483dc) certifica 155/155 GPU, 0-sync F1–F5, 8/8 C1–C8, Exp B2 DFL y Fase 2A EN CURSO", () => {
  assert.equal(SCIENTIFIC_STATUS.wave2Commit, "1d7483dc");
  assert.equal(SCIENTIFIC_STATUS.phase2ATrainingStatus, "IN_PROGRESS");
  assert.equal(SCIENTIFIC_STATUS.astraC1C8Closed, "8/8");
  assert.equal(WAVE2_SILICON_RECEIPTS.commit, "1d7483dc");
  assert.equal(WAVE2_SILICON_RECEIPTS.phase2ATrainingStatus, "IN_PROGRESS");
  assert.equal(WAVE2_SILICON_RECEIPTS.threeWayPerf.length, 7);
  const familyRows = WAVE2_SILICON_RECEIPTS.threeWayPerf.slice(0, 6);
  assert.ok(familyRows.every(r => r.syncs.endsWith("-> 0")), "F1..F5 deben cerrar en 0 syncs");
  assert.equal(WAVE2_SILICON_RECEIPTS.threeWayPerf[5].syncs, "8 -> 8 -> 0");
  assert.equal(WAVE2_SILICON_RECEIPTS.threeWayPerf[6].syncs, "278 -> 274 -> 7");
  assert.equal(WAVE2_SILICON_RECEIPTS.expB2Incumbents.length, 6);
  const dfl = WAVE2_SILICON_RECEIPTS.expB2Incumbents.find(r => r.strategy === "B5_dfl_causal_band");
  assert.ok(dfl);
  assert.match(dfl.cpp1x, /\+22,65 %/);
  assert.match(dfl.cpp2x, /\+21,32 %/);
});

test("Fase 2A Run 1 (F1+F3) registra 8 incumbentes, 12 corridas, PBO 0,2266, Puerta 4 abierta y Run 2 EN CURSO", () => {
  assert.equal(SCIENTIFIC_STATUS.phase2ARun1Status, "COMPLETED");
  assert.equal(SCIENTIFIC_STATUS.phase2ARun2Status, "IN_PROGRESS");
  assert.equal(SCIENTIFIC_STATUS.astraReview3Status, "COMPLETED");
  assert.equal(SCIENTIFIC_STATUS.phase1FormalClosureVerdict, "CLEAR");
  assert.equal(PHASE2A_RUN1_RECEIPTS.incumbents.length, 8);
  assert.equal(PHASE2A_RUN1_RECEIPTS.neuralRuns.length, 12);
  assert.ok(PHASE2A_RUN1_RECEIPTS.pboCscv < 0.25 && PHASE2A_RUN1_RECEIPTS.pboPass === true);
  assert.equal(PHASE2A_RUN1_RECEIPTS.gate4Status, "NOT_YET_CLEARED");
  assert.equal(PHASE2A_RUN1_RECEIPTS.run2Status, "IN_PROGRESS");
  assert.equal(PHASE2A_RUN1_RECEIPTS.astraReview3Status, "COMPLETED");

  const f3Best = PHASE2A_RUN1_RECEIPTS.neuralRuns.find(r => r.runId === "US_F3_TA_s137");
  assert.ok(f3Best);
  assert.equal(f3Best.confSr1x, "+0,890");
  assert.equal(f3Best.confSr2x, "+0,806");
  assert.equal(f3Best.confDd, "8,22 %");

  const f1BestIc = PHASE2A_RUN1_RECEIPTS.neuralRuns.find(r => r.runId === "US_F1_TA_s42");
  assert.ok(f1BestIc);
  assert.equal(f1BestIc.confIc, "+0,0282");
});

test("GPT-6.3 Astra Max Review #3 certifica Cierre Formal Fase 1 CLEAR (8/8 C1–C8) y 4 reparaciones obligatorias", () => {
  const astra3 = PHASE2A_RUN1_RECEIPTS.astraReview3;
  assert.equal(astra3.threadId, "01a26fff-aeec-7b23-8716-1c1b53658067");
  assert.equal(astra3.reasoningTokens, 12684);
  assert.equal(astra3.phase1FormalClosure, "CLEAR");
  assert.equal(astra3.c1C8Disposition, "8/8 ACCEPTED");
  assert.equal(astra3.verdicts.length, 7);
  assert.equal(astra3.evaluatorRepairs.length, 4);
  assert.ok(astra3.verdicts.some(v => v.verdict.includes("CLEAR") && v.tone === "verified"));
  assert.ok(astra3.verdicts.some(v => v.verdict.includes("FAIL TO ESTABLISH") && v.tone === "contaminated"));
});

test("Fase 0 RTX 5050, reconciliación 45 métricas (31+8+6), 9 protocolos y SOTA Mode B están completos", () => {
  assert.equal(PHASE0_RTX5050_BASELINE.commit, "2b3e3102");
  assert.equal(PHASE0_RTX5050_BASELINE.sequentialFamilies.length, 5);
  assert.equal(PHASE0_RTX5050_BASELINE.microBenchmarks.length, 5);

  const totalMetrics = CANONICAL_45_METRICS_GROUPS.reduce((acc, g) => acc + g.count, 0);
  assert.equal(totalMetrics, 45);
  assert.deepEqual(CANONICAL_45_METRICS_GROUPS.map(g => g.count), [31, 8, 6]);
  assert.equal(ROBUSTNESS_9_PROTOCOLS.length, 9);
  const p5 = ROBUSTNESS_9_PROTOCOLS.find(p => p.id === "P5");
  assert.ok(p5);
  assert.equal(p5.status, "VERIFIED");

  const kronos = EXTERNAL_SOTA_BASELINES.find(row => row.paper === "Kronos");
  assert.ok(kronos);
  assert.equal(kronos.tone, "contaminated");
  assert.match(kronos.comparability, /CONTAMINADO/i);
  assert.ok(EXTERNAL_SOTA_BASELINES.some(row => row.paper === "FinTSB" && row.tone === "verified"));
});

test("wrapSvgLines envuelve texto por frontera de palabra sin truncar a mitad de término", () => {
  const lines = wrapSvgLines("Contracción exacta de Lyapunov 0,950000", 22, 2);
  assert.equal(lines.length, 2);
  assert.equal(lines[0], "Contracción exacta de");
  assert.ok(lines[1].length <= 22);
});

test("publish_manifest.json valida SHA-256 y tamaño de los activos públicos en site/", () => {
  const manifestPath = path.join(SITE_DIR, "data", "publish_manifest.json");
  assert.ok(fs.existsSync(manifestPath), "site/data/publish_manifest.json debe existir");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  assert.ok(Array.isArray(manifest.files) && manifest.files.length >= 10);
  for (const entry of manifest.files) {
    const filePath = path.join(SITE_DIR, entry.path);
    assert.ok(fs.existsSync(filePath), `falta archivo publicado ${entry.path}`);
    const raw = fs.readFileSync(filePath);
    assert.equal(raw.byteLength, entry.bytes, `tamaño distinto en ${entry.path}`);
    const sha = createHash("sha256").update(raw).digest("hex");
    assert.equal(sha, entry.sha256, `SHA-256 distinto en ${entry.path}`);
  }
});

test("site/ mantiene política Blackwell-only (0 H100/H1000/sm_90), 0 Colab, 0 #448 y 0 innerHTML", () => {
  const checkedFiles = [
    "index.html",
    "atlas.mjs",
    "view-method.mjs",
    "view-research.mjs",
    "README.md",
    path.join("data", "observatory.json"),
    path.join("data", "research_memories.json"),
  ];
  for (const rel of checkedFiles) {
    const txt = fs.readFileSync(path.join(SITE_DIR, rel), "utf8");
    assert.equal(/\b(?:h1000|h100|sm_90)\b/i.test(txt), false, `${rel} no debe referenciar Hopper H100/H1000/sm_90`);
    assert.equal(/\bcolab\b/i.test(txt), false, `${rel} no debe incluir flujo operativo Colab`);
    assert.equal(/issues\/448|\b#448\b/.test(txt), false, `${rel} no debe mantener referencias heredadas a #448`);
  }
  for (const fname of fs.readdirSync(SITE_DIR)) {
    if (!fname.endsWith(".mjs") && !fname.endsWith(".js")) continue;
    const raw = fs.readFileSync(path.join(SITE_DIR, fname), "utf8");
    const stripped = raw.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
    assert.equal(/\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b/.test(stripped), false, `${fname} no debe usar innerHTML`);
  }
});

test("index.html mantiene CSP estricta 'self', cero estilos inline y las 8 pestañas en orden", () => {
  const html = fs.readFileSync(path.join(SITE_DIR, "index.html"), "utf8");
  assert.ok(html.includes("default-src 'self'; script-src 'self'; style-src 'self'"));
  assert.equal(/\sstyle\s*=/i.test(html), false, "index.html no debe contener atributos style inline bajo CSP 'self'");
  assert.equal(/https?:\/\/cdn\./i.test(html), false, "index.html no debe cargar CDNs externas");

  const tabMatches = [...html.matchAll(/role="tab"[^>]*data-view="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(tabMatches, [
    "campana",
    "curvas",
    "recursos",
    "memoria",
    "rl",
    "registros",
    "investigacion",
    "metodo",
  ]);
  assert.ok(html.includes('id="research-subtabs"'));
  assert.ok(html.includes('id="research-scrubber-host"'));
  assert.ok(html.includes('id="atlas-v15-stack-svg"'));
  assert.ok(html.includes('id="atlas-explorer"'));
  assert.ok(html.includes('id="atlas-family-tabs"'));
  assert.ok(html.includes('id="atlas-dataset-tabs"'));
  assert.ok(html.includes('id="atlas-hw-tabs"'));
  assert.ok(html.includes('id="atlas-evidence-tabs"'));
  assert.ok(html.includes('data-evidence="waves3b4c"'));
  assert.ok(html.includes('id="atlas-evidence-panel"'));
  assert.ok(html.includes('id="flow-diagram"'));
  assert.ok(html.includes('id="flow-token"'));
  assert.ok(html.includes('id="flow-play"'));
});

test("WAVES_3B_TO_4C_RECEIPTS certifica bf59da91, 4 commits, 6/6 CTest, 8 campañas G4 con SHA-256 reales y Wave 4C 0-femto", () => {
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.consolidationCommit, "bf59da91");
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.modeBSealed, true);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.dualCertifiedModules, 42);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.commits.length, 4);
  assert.deepEqual(
    WAVES_3B_TO_4C_RECEIPTS.ctestSuites,
    [
      "v15_world_sim_core",
      "v15_multiagent_sim",
      "v15_rollout_soa",
      "v15_baremetal_w3b",
      "v15_wave4_cpp20_sim_upgrade",
      "v15_wave4c_cpp20_accel",
    ]
  );
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.g4Campaigns.length, 8);
  for (const run of WAVES_3B_TO_4C_RECEIPTS.g4Campaigns) {
    assert.match(run.sha256, /^[0-9a-f]{64}$/, `${run.tag} debe portar SHA-256 hex64 real`);
    assert.ok(run.wave.length > 0 && run.headline.length > 0);
  }
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.wave3fTop1024.length, 5);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.wave4cRealOos.assets, 188);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.wave4cRealOos.sessions, 1001);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.wave4cRealOos.maxResidualFemto, 0);
  assert.match(WAVES_3B_TO_4C_RECEIPTS.wave4cRealOos.reportSha256, /^[0-9a-f]{64}$/);
  assert.equal(WAVES_3B_TO_4C_RECEIPTS.wave4cRealOos.families.length, 5);
  assert.ok(WAVES_3B_TO_4C_RECEIPTS.pending.length >= 4);
});

test("SCIENTIFIC_STATUS y WAVES_3J_TO_5E_RECEIPTS sincronizan Commit #5 (23443003) manteniendo Mode B sellado y cero tokens prohibidos en site/", () => {
  assert.equal(SCIENTIFIC_STATUS.consolidationCommit, "23443003");
  assert.equal(SCIENTIFIC_STATUS.priorConsolidationCommit, "bf59da91");
  assert.equal(SCIENTIFIC_STATUS.modeBSealed, true);
  assert.equal(SCIENTIFIC_STATUS.dualCertifiedModules, 56);
  assert.equal(SCIENTIFIC_STATUS.importableModules, 381);
  assert.equal(SCIENTIFIC_STATUS.nativeCtestSuites, "6/6");
  assert.equal(SCIENTIFIC_STATUS.modeACampaigns5of5Completed, 14);

  assert.equal(WAVES_3J_TO_5E_RECEIPTS.commitSha, "23443003");
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.makeCheckPassed, 6506);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.makeCheckFailed, 0);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.makeCheckErrors, 0);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.openCves, 0);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.tritonZeroFtzModules, 18);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.wave3jD128Top512Completed, "20/20");
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.wave3jHighlights.length, 5);
  for (const h of WAVES_3J_TO_5E_RECEIPTS.wave3jHighlights) {
    assert.match(h.sha256, /^[0-9a-f]{64}$/);
  }
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.wave3g3hVolStd.length, 2);
  for (const g of WAVES_3J_TO_5E_RECEIPTS.wave3g3hVolStd) {
    assert.match(g.sha256, /^[0-9a-f]{64}$/);
  }
  assert.match(WAVES_3J_TO_5E_RECEIPTS.wave4fR3.sha256, /^[0-9a-f]{64}$/);
  assert.match(WAVES_3J_TO_5E_RECEIPTS.siliconTritonSm120.receiptSha256, /^[0-9a-f]{64}$/);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.scaleGuard2xPro6000.budgetCapEur, 91.0);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.scaleGuard2xPro6000.safeSpendCapEur, 77.35);
  assert.equal(WAVES_3J_TO_5E_RECEIPTS.modeBSealed, true);

  const activeFiles = [
    "index.html",
    "atlas.mjs",
    "view-method.mjs",
    "view-research.mjs",
    "view-campaign.mjs",
    "physics.mjs",
    "app.js",
    "drawer.mjs",
    "README.md",
  ];
  const banned = [
    /\bcolab\b/i,
    /\b(?:h1000|h100|sm_90)\b/i,
    /\bnvidia\s+h200\b|\bh200\s+/i,
    /\bhopper\b/i,
    /\bmimo\b/i,
    /\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i,
    /issues\/448|#448\b/i,
  ];
  for (const fname of activeFiles) {
    const raw = fs.readFileSync(path.join(SITE_DIR, fname), "utf8");
    for (const rx of banned) {
      assert.equal(rx.test(raw), false, `${fname} no debe contener patrón prohibido ${rx}`);
    }
  }
});

test("styles.css implementa supresión de transición al cambiar tema, GPU scaleX y responsive scrubber <= 1360px", () => {
  const css = fs.readFileSync(path.join(SITE_DIR, "styles.css"), "utf8");
  assert.ok(css.includes(":root.theme-switching"), "debe suprimir flash de transición al cambiar tema");
  assert.ok(css.includes("transform-origin: 0 50%; transform: scaleX(0);"), "las barras deben animarse por scaleX en GPU");
  assert.ok(css.includes("@media (max-width: 1360px)"), "el scrubber debe evitar colisión de 13 etiquetas en <= 1360px");
});

test("view-method.mjs renderiza los recibos waves3b4c y waves3j5e por defecto sin innerHTML y mantiene los 6 sub-tabs de evidencia", () => {
  const vm = fs.readFileSync(path.join(SITE_DIR, "view-method.mjs"), "utf8");
  assert.ok(vm.includes("WAVES_3B_TO_4C_RECEIPTS"));
  assert.ok(vm.includes("WAVES_3J_TO_5E_RECEIPTS"));
  assert.ok(vm.includes('evidenceTab: "waves3b4c"'));
  assert.ok(vm.includes('atlasSelection.evidenceTab === "waves3b4c"'));
  const html = fs.readFileSync(path.join(SITE_DIR, "index.html"), "utf8");
  const evidenceTabs = [...html.matchAll(/data-evidence="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(evidenceTabs, ["waves3b4c", "phase2a", "phase1", "phase0", "metrics45", "sota"]);
});

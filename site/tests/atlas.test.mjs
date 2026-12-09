import test from "node:test";
import assert from "node:assert/strict";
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
  evaluateMemoryConfiguration,
  getFamily,
  getDataset,
  getHardware,
  getStackNode,
} from "../atlas.mjs";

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
  assert.equal(SCIENTIFIC_STATUS.v15TestSuitesCount, 63);
  assert.equal(SCIENTIFIC_STATUS.v15TestsCount, 2878);
  assert.equal(SCIENTIFIC_STATUS.v15HypothesisPropertiesCount, 999);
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

test("explorador Blackwell 500M/1B/4B bloquea fail-closed offload en DGX GB10 y desbloquea 4B en 1x RTX 6000", () => {
  assert.equal(BLACKWELL_SCALES.length, 3);
  assert.equal(BLACKWELL_MODES.length, 3);
  assert.equal(BLACKWELL_HARDWARE.length, 4);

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

  // H100 80G + 4B Discrete BEMA Offload -> TIGHT_GO (GO con mom=0 <= 72 GiB)
  const h100 = evaluateMemoryConfiguration({
    scale: "4B",
    family: "F1",
    hardware: "h100-80g",
    mode: "discrete_offload_20b",
  });
  assert.equal(h100.status, "TIGHT_GO");
  assert.ok(h100.gpuPeakMom0Gib <= 72.0);
});

test("tablas de recibos Wave-4 (#3240) cubren 5 familias, live 500M/1B/4B, SFT y RL", () => {
  assert.equal(WAVE4_BENCHMARKS.exp35Summary.length, 5);
  assert.equal(WAVE4_BENCHMARKS.liveScale.length, 4);
  assert.equal(WAVE4_BENCHMARKS.sftCalibration.length, 5);
  assert.equal(WAVE4_BENCHMARKS.rlStack.length, 4);
  assert.equal(WAVE4_BENCHMARKS.unresolvedNotes.length, 4);
});

test("matriz bare-metal cubre G4 EPYC sm_120, DGX Grace sm_121 y Hopper H100 sm_90", () => {
  assert.equal(HARDWARE_MATRIX.length, 3);
  assert.ok(getHardware("g4-epyc-rtx6000").gpuArch.includes("sm_120"));
  assert.ok(getHardware("dgx-grace-gb10").gpuArch.includes("sm_121"));
  assert.ok(getHardware("hopper-h100").gpuArch.includes("sm_90"));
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
  assert.ok(html.includes('id="flow-diagram"'));
  assert.ok(html.includes('id="flow-token"'));
  assert.ok(html.includes('id="flow-play"'));
});

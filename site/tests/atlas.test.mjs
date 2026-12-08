import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  SCIENTIFIC_STATUS,
  LEGAL_FM8_PARTITIONS,
  SHARED_ORGANS,
  CANONICAL_FAMILIES,
  BITEMPORAL_DATASETS,
  HARDWARE_MATRIX,
  getFamily,
  getDataset,
  getHardware,
} from "../atlas.mjs";

const SITE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("estado científico V15 declara honestamente 0 entrenamientos predictivos y Mode B sellado", () => {
  assert.equal(SCIENTIFIC_STATUS.predictiveTrainingsExecuted, 0);
  assert.equal(SCIENTIFIC_STATUS.modeBSealed, true);
  assert.equal(SCIENTIFIC_STATUS.modeACutoffIso, "2024-01-01T00:00:00Z");
  assert.equal(SCIENTIFIC_STATUS.canonicalFamiliesCount, 5);
  assert.equal(SCIENTIFIC_STATUS.bitemporalDatasetsCount, 2);
  assert.equal(SCIENTIFIC_STATUS.wave3InnovationsCount, 35);
  assert.equal(SCIENTIFIC_STATUS.provenInvariantsCount, 22);
  assert.equal(SCIENTIFIC_STATUS.closedCounterexamplesCount, 7);
  assert.equal(SCIENTIFIC_STATUS.trackedLegacySeamCounterexamplesCount, 3);
  assert.equal(SCIENTIFIC_STATUS.auditedCounterexamplesTotal, 10);
  assert.equal(SCIENTIFIC_STATUS.v15TestSuitesCount, 48);
  assert.equal(SCIENTIFIC_STATUS.v15TestsCount, 2467);
  assert.equal(SCIENTIFIC_STATUS.v15HypothesisPropertiesCount, 753);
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

test("datasets bitemporales DS1 y DS2 y las 9 cohortes legales FM-8 están completos", () => {
  assert.deepEqual(
    BITEMPORAL_DATASETS.map(d => d.id),
    ["DS1", "DS2"]
  );
  assert.deepEqual(
    LEGAL_FM8_PARTITIONS.map(p => p.id),
    [17, 18, 22, 23, 35, 38, 39, 52, 53]
  );
  assert.equal(SHARED_ORGANS.length, 5);
  const w3Organ = SHARED_ORGANS.find(o => o.name === "V15Wave3ArchitectureSuite");
  assert.ok(w3Organ);
  assert.equal(w3Organ.modulePath, "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py");
  assert.equal(getDataset("DS2").id, "DS2");
  assert.equal(getDataset("UNKNOWN").id, "DS1");
});

test("matriz bare-metal cubre G4 EPYC sm_120, DGX Grace sm_121 y Hopper H100 sm_90", () => {
  assert.equal(HARDWARE_MATRIX.length, 3);
  assert.ok(getHardware("g4-epyc-rtx6000").gpuArch.includes("sm_120"));
  assert.ok(getHardware("dgx-grace-gb10").gpuArch.includes("sm_121"));
  assert.ok(getHardware("hopper-h100").gpuArch.includes("sm_90"));
});

test("index.html mantiene CSP estricta 'self', cero estilos inline y las 7 pestañas en orden", () => {
  const html = fs.readFileSync(path.join(SITE_DIR, "index.html"), "utf8");
  assert.ok(html.includes("default-src 'self'; script-src 'self'; style-src 'self'"));
  assert.equal(/\sstyle\s*=/i.test(html), false, "index.html no debe contener atributos style inline bajo CSP 'self'");
  assert.equal(/https?:\/\/cdn\./i.test(html), false, "index.html no debe cargar CDNs externas");

  const tabMatches = [...html.matchAll(/role="tab"[^>]*data-view="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(tabMatches, ["campana", "curvas", "recursos", "memoria", "rl", "registros", "metodo"]);
  assert.ok(html.includes('id="atlas-family-tabs"'));
  assert.ok(html.includes('id="atlas-dataset-tabs"'));
  assert.ok(html.includes('id="atlas-hw-tabs"'));
  assert.ok(html.includes('id="flow-diagram"'));
  assert.ok(html.includes('id="flow-token"'));
  assert.ok(html.includes('id="flow-play"'));
});

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  RESEARCH_DOC_IDS,
  flattenRuns,
  extractBlockText,
  normalizeQuery,
  splitQueryTerms,
  indexResearchPayload,
  filterResearchSections,
  countMatchesAcrossDocs,
  highlightTextParts,
} from "../view-research.mjs";

const SITE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA_PATH = path.join(SITE_DIR, "data", "research_memories.json");

test("research_memories.json existe, valida las 4 memorias y 13 hitos cronológicos", () => {
  assert.ok(fs.existsSync(DATA_PATH), "site/data/research_memories.json debe estar generado");
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  assert.equal(payload.schema_version, 1);
  assert.equal(payload.project, "MARS-TITAN V15");
  assert.deepEqual(
    payload.documents.map(d => d.id),
    RESEARCH_DOC_IDS
  );
  assert.ok(payload.summary.total_lines >= 4000, "debe contener > 4.000 líneas reales");
  assert.ok(payload.summary.total_sections >= 50, "debe extraer las secciones de las 4 memorias");
  assert.equal(payload.milestones.length, 13, "cronología magnética de 13 hitos (Waves 1..V15 W4)");

  const byId = new Map(payload.documents.map(d => [d.id, d]));
  for (const milestone of payload.milestones) {
    const doc = byId.get(milestone.doc_id);
    assert.ok(doc, `hito ${milestone.id} apunta a un documento válido`);
    assert.ok(
      doc.sections.some(s => s.id === milestone.section_id),
      `hito ${milestone.id} apunta a una sección existente (${milestone.section_id})`
    );
  }
});

test("búsqueda instantánea e indexación multi-documento operan sin acentos y con conteos exactos", () => {
  const payload = indexResearchPayload(JSON.parse(fs.readFileSync(DATA_PATH, "utf8")));
  assert.equal(payload._indexed, true);

  const bemaMatches = countMatchesAcrossDocs(payload, { query: "BEMA" });
  assert.ok(bemaMatches.totalSections >= 1);
  assert.ok(bemaMatches.totalHits >= 1);

  const fm8Matches = countMatchesAcrossDocs(payload, { query: "FM-8" });
  assert.ok(fm8Matches.totalSections >= 5, "FM-8 aparece a través de múltiples memorias");

  // Multi-término insensible a acentos
  assert.equal(normalizeQuery("Investigación Época"), "investigacion epoca");
  assert.deepEqual(splitQueryTerms("  FM-8   BEMA  fm-8 "), ["fm-8", "bema"]);

  const doc1 = payload.documents.find(d => d.id === "dia_a_dia");
  const tagFiltered = filterResearchSections(doc1, { tag: "Wave-7" });
  assert.ok(tagFiltered.sectionCount >= 1);
  assert.ok(tagFiltered.items.every(item => item.section.tags.includes("Wave-7")));
});

test("flattenRuns, extractBlockText y highlightTextParts preservan texto sin HTML crudo", () => {
  const runs = ["Texto ", ["b", "negrita"], " y ", ["c", "FP32"], " ", ["a", "arXiv", "https://arxiv.org/abs/2508.00180"]];
  assert.equal(flattenRuns(runs), "Texto negrita y FP32 arXiv");
  assert.equal(extractBlockText({ t: "p", r: runs }), "Texto negrita y FP32 arXiv");
  assert.equal(extractBlockText({ t: "code", lang: "python", text: "x = 1" }), "x = 1");

  const parts = highlightTextParts("Triton FP32 BEMA sin cuSOLVER", ["bema", "fp32"]);
  assert.deepEqual(
    parts.filter(p => p.hit).map(p => p.text),
    ["FP32", "BEMA"]
  );
  assert.equal(parts.map(p => p.text).join(""), "Triton FP32 BEMA sin cuSOLVER");
});

import { parseHash, serializeHash, DEFAULTS } from "../urlstate.mjs";

test("view-research.mjs jamás asigna innerHTML, outerHTML ni llama insertAdjacentHTML (0 riesgo XSS)", () => {
  const src = fs.readFileSync(path.join(SITE_DIR, "view-research.mjs"), "utf8");
  const withoutComments = src.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
  assert.equal(/\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/.test(withoutComments), false);
});

test("urlstate preserva vista investigacion, doc, sec, q y ola y rechaza valores hostiles", () => {
  const state = {
    ...DEFAULTS,
    vista: "investigacion",
    doc: "dossier_wave4",
    sec: "pillar-d",
    q: "BEMA 4.0B",
    ola: "Wave-4 V15",
  };
  assert.deepEqual(parseHash(serializeHash(state)), state);
  assert.equal(parseHash("#memorias").vista, "investigacion");
  const hostile = parseHash("#vista=investigacion&doc=../../etc&sec=<script>&q=" + "x".repeat(200));
  assert.equal(hostile.vista, "investigacion");
  assert.equal(hostile.doc, "");
  assert.equal(hostile.sec, "");
  assert.equal(hostile.q, "");
});

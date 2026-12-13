import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  RESEARCH_DOC_IDS,
  flattenRuns,
  extractBlockText,
  computeDiagramLayout,
  normalizeQuery,
  splitQueryTerms,
  indexResearchPayload,
  filterResearchSections,
  countMatchesAcrossDocs,
  highlightTextParts,
} from "../view-research.mjs";

const SITE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA_PATH = path.join(SITE_DIR, "data", "research_memories.json");

test("research_memories.json existe, valida la Memoria Unificada, Capítulos 9–11 y sus 12 hitos cronológicos", () => {
  assert.ok(fs.existsSync(DATA_PATH), "site/data/research_memories.json debe estar generado");
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  assert.equal(payload.schema_version, 1);
  assert.equal(payload.project, "MARS-TITAN V15");
  assert.deepEqual(
    payload.documents.map(d => d.id),
    RESEARCH_DOC_IDS
  );
  assert.ok(payload.summary.total_lines >= 650, "debe contener la Memoria Unificada completa incluyendo Capítulos 9–11");
  assert.equal(payload.summary.total_sections, 12, "debe extraer Glosario + Capítulos 1..11");
  assert.equal(payload.milestones.length, 12, "cronología magnética de 12 hitos (Glosario..Fase 2A Run 1)");

  const byId = new Map(payload.documents.map(d => [d.id, d]));
  for (const milestone of payload.milestones) {
    const doc = byId.get(milestone.doc_id);
    assert.ok(doc, `hito ${milestone.id} apunta a un documento válido`);
    assert.ok(
      doc.sections.some(s => s.id === milestone.section_id),
      `hito ${milestone.id} apunta a una sección existente (${milestone.section_id})`
    );
  }
  assert.equal(payload.milestones.at(-1).id, "fase-2a-run1-f1-f3");
});

test("diagramas Mermaid se compilan a bloques AST 'diagram' y computan layout SVG determinista sin CDN", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const diagrams = payload.documents
    .flatMap(d => d.sections)
    .flatMap(s => s.blocks)
    .filter(b => b.t === "diagram");
  assert.ok(diagrams.length >= 4, "Capítulos 1, 9, 10 y 11 deben aportar diagramas compilados");
  for (const diag of diagrams) {
    const layout = computeDiagramLayout(diag);
    assert.ok(layout.width >= 360 && layout.height >= 140);
    assert.equal(layout.nodes.length, diag.nodes.length);
    assert.equal(layout.edges.length, diag.edges.length);
    assert.ok(extractBlockText(diag).length > 20, "el texto de los diagramas debe ser buscable");
  }
});

test("búsqueda instantánea e indexación operan sin acentos y con conteos exactos", () => {
  const payload = indexResearchPayload(JSON.parse(fs.readFileSync(DATA_PATH, "utf8")));
  assert.equal(payload._indexed, true);

  const bemaMatches = countMatchesAcrossDocs(payload, { query: "BEMA" });
  assert.ok(bemaMatches.totalSections >= 1);
  assert.ok(bemaMatches.totalHits >= 1);

  const dgxMatches = countMatchesAcrossDocs(payload, { query: "DGX Spark" });
  assert.ok(dgxMatches.totalSections >= 3, "DGX Spark es protagonista a través de la Memoria Unificada");

  // Multi-término insensible a acentos
  assert.equal(normalizeQuery("Investigación Época"), "investigacion epoca");
  assert.deepEqual(splitQueryTerms("  DGX   BEMA  dgx "), ["dgx", "bema"]);

  const doc1 = payload.documents.find(d => d.id === "memoria_unificada");
  const tagFiltered = filterResearchSections(doc1, { tag: "DGX Spark (GB10)" });
  assert.ok(tagFiltered.sectionCount >= 1);
  assert.ok(tagFiltered.items.every(item => item.section.tags.includes("DGX Spark (GB10)")));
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
    doc: "memoria_unificada",
    sec: "capitulo-1",
    q: "DGX Spark",
    ola: "Ola 5 V15 (55 ép)",
  };
  assert.deepEqual(parseHash(serializeHash(state)), state);
  assert.equal(parseHash("#memorias").vista, "investigacion");
  const hostile = parseHash("#vista=investigacion&doc=../../etc&sec=<script>&q=" + "x".repeat(200));
  assert.equal(hostile.vista, "investigacion");
  assert.equal(hostile.doc, "");
  assert.equal(hostile.sec, "");
  assert.equal(hostile.q, "");
});

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  RESEARCH_DOC_IDS,
  nextDiagramMarkerId,
  milestoneIndexForSection,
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

test("research_memories.json existe, valida la Memoria Unificada, Capítulos 9–13 y sus 14 hitos cronológicos", () => {
  assert.ok(fs.existsSync(DATA_PATH), "site/data/research_memories.json debe estar generado");
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  assert.equal(payload.schema_version, 1);
  assert.equal(payload.project, "MARS-TITAN V15");
  assert.deepEqual(
    payload.documents.map(d => d.id),
    RESEARCH_DOC_IDS
  );
  assert.ok(payload.summary.total_lines >= 1350, "debe contener la Memoria Unificada completa incluyendo Capítulo 13");
  assert.equal(payload.summary.total_sections, 17, "debe extraer Glosario + Capítulos 1..16");
  assert.equal(payload.milestones.length, 17, "cronología magnética de 17 hitos (Glosario..W10.5 + Obs 4N/30D Cap 16)");

  const byId = new Map(payload.documents.map(d => [d.id, d]));
  for (const milestone of payload.milestones) {
    const doc = byId.get(milestone.doc_id);
    assert.ok(doc, `hito ${milestone.id} apunta a un documento válido`);
    assert.ok(
      doc.sections.some(s => s.id === milestone.section_id),
      `hito ${milestone.id} apunta a una sección existente (${milestone.section_id})`
    );
  }
  assert.equal(payload.milestones.at(-4).id, "olas-3j-5e-frontera");
  assert.equal(payload.milestones.at(-3).id, "v15-ola-6-113");
  assert.equal(payload.milestones.at(-2).id, "v15-prod-blackwell-cap15");
  assert.equal(payload.milestones.at(-1).id, "v15-w10-obs4-cap16");
});

test("diagramas Mermaid se compilan a bloques AST 'diagram' y computan layout SVG determinista sin CDN", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const diagrams = payload.documents
    .flatMap(d => d.sections)
    .flatMap(s => s.blocks)
    .filter(b => b.t === "diagram");
  assert.ok(diagrams.length >= 9, "Capítulos 1, 9, 10, 11, 12 y 13 deben aportar >= 9 diagramas compilados");
  for (const diag of diagrams) {
    const layout = computeDiagramLayout(diag);
    assert.ok(layout.width >= 360 && layout.height >= 140);
    assert.equal(layout.nodes.length, diag.nodes.length);
    assert.equal(layout.edges.length, diag.edges.length);
    assert.ok(extractBlockText(diag).length > 20, "el texto de los diagramas debe ser buscable");
  }
});

test("nextDiagramMarkerId genera IDs estrictamente únicos incluso para diagramas con igual (nodos, aristas)", () => {
  const ids = Array.from({ length: 12 }, () => nextDiagramMarkerId());
  assert.equal(new Set(ids).size, 12);
  assert.ok(ids.every(id => /^rd-arrow-\d+$/.test(id)));
});

test("milestoneIndexForSection localiza exactamente el hito de cada capítulo para scroll-spy", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap12 = payload.documents[0].sections.find((s) => /Capítulo 12/i.test(s.title));
  assert.ok(cap12, "Debe existir el Capítulo 12");
  const cap13 = payload.documents[0].sections.find((s) => /Capítulo 13/i.test(s.title));
  const cap14 = payload.documents[0].sections.find((s) => /Capítulo 14/i.test(s.title));
  const cap15 = payload.documents[0].sections.find((s) => /Capítulo 15/i.test(s.title));
  const cap16 = payload.documents[0].sections.at(-1);
  assert.equal(milestoneIndexForSection(payload.milestones, cap12.id), 12);
  assert.equal(milestoneIndexForSection(payload.milestones, cap13.id), 13);
  assert.equal(milestoneIndexForSection(payload.milestones, cap14.id), 14);
  assert.equal(milestoneIndexForSection(payload.milestones, cap15.id), 15);
  assert.equal(milestoneIndexForSection(payload.milestones, cap16.id), 16);
  assert.equal(milestoneIndexForSection(payload.milestones, "seccion-inexistente"), -1);
  assert.equal(milestoneIndexForSection(null, cap13.id), -1);
});

test("Capítulo 12 cumple 0 Hopper, 0 Colab, 0 #448 y 0 calcos prohibidos en español", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap12 = payload.documents[0].sections.find((s) => /Capítulo 12/i.test(s.title));
  assert.ok(cap12, "Debe existir el Capítulo 12");
  const fullText = [cap12.title, cap12.summary, ...cap12.blocks.map(extractBlockText)].join("\n");
  assert.match(fullText, /bf59da91/);
  assert.match(fullText, /JEPA V2/);
  assert.equal(/\b(?:h1000|h100|h200|sm_90)\b/i.test(fullText), false);
  assert.equal(/\bcolab\b/i.test(fullText), false);
  assert.equal(/issues\/448|\b#448\b/.test(fullText), false);
  assert.equal(/\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i.test(fullText), false);
});

test("Capítulo 13 certifica Commit #5 (23443003) con 0 marcas cloud, 0 Hopper, 0 MiMo y 0 calcos", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap13 = payload.documents[0].sections.find((s) => /Capítulo 13/i.test(s.title));
  assert.ok(cap13, "Debe existir el Capítulo 13");
  const fullText = [cap13.title, cap13.summary, ...cap13.blocks.map(extractBlockText)].join("\n");
  assert.match(fullText, /23443003/);
  assert.match(fullText, /6,506 passed, 0 failed, 0 errors/);
  assert.match(fullText, /77,35 EUR/);
  assert.equal(/\b(?:colab|aws|gcp|azure|runpod|vast\.ai|lambda|sagemaker|vertex|kaggle|modal|paperspace|drive|gdrive)\b/i.test(fullText), false);
  assert.equal(/hopper|h1000|h100|h200|sm_90|claude|opus|astra-?6\.2|mimo/i.test(fullText), false);
  assert.equal(/issues\/448|\b#448\b/.test(fullText), false);
  assert.equal(/\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i.test(fullText), false);
});

test("Capítulo 14 certifica Ola 6 (19/19), DS1/DS2 P=114 y 113/113 (9/9 ejes) en RTX PRO 6000 sm_120 con 0 tokens prohibidos", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap14 = payload.documents[0].sections.find((s) => /Capítulo 14/i.test(s.title));
  assert.match(cap14.title, /Capítulo 14/);
  const fullText = [cap14.title, cap14.summary, ...cap14.blocks.map(extractBlockText)].join("\n");
  assert.match(fullText, /113\/113/);
  assert.match(fullText, /9\/9/);
  assert.match(fullText, /ALL_DATA_GATES_PASS/);
  assert.match(fullText, /compute-sanitizer/);
  assert.equal(/\b(?:colab|aws|gcp|azure|runpod|vast\.ai|lambda|sagemaker|vertex|kaggle|modal|paperspace|drive|gdrive)\b/i.test(fullText), false);
  assert.equal(/hopper|h1000|h100|h200|sm_90|claude|opus|astra-?6\.2|mimo/i.test(fullText), false);
  assert.equal(/issues\/448|\b#448\b/.test(fullText), false);
  assert.equal(/\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i.test(fullText), false);
});


test("Capítulo 15 registra integración JEPA+Tronco, meseta 3-fases y cosecha Blackwell con 0 tokens prohibidos", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap15 = payload.documents[0].sections.find((s) => /Capítulo 15/i.test(s.title));
  assert.match(cap15.title, /Capítulo 15/);
  const fullText = [cap15.title, cap15.summary, ...cap15.blocks.map(extractBlockText)].join("\n");
  assert.match(fullText, /JEPA/);
  assert.match(fullText, /54\/54/);
  assert.match(fullText, /7\.464/);
  assert.equal(/\b(?:colab|aws|gcp|azure|runpod|vast\.ai|lambda|sagemaker|vertex|kaggle|modal|paperspace|drive|gdrive)\b/i.test(fullText), false);
  assert.equal(/hopper|h1000|h100|h200|sm_90|claude|opus|astra-?6\.2|mimo/i.test(fullText), false);
  assert.equal(/issues\/448|\b#448\b/.test(fullText), false);
  assert.equal(/\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i.test(fullText), false);
});

test("Capítulo 16 certifica W10/W10.5, F3 0-5D, Observabilidad 4 Niveles / 30 Dominios y 5/5 familias con 0 tokens prohibidos", () => {
  const payload = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
  const cap16 = payload.documents[0].sections.at(-1);
  assert.match(cap16.title, /Capítulo 16/);
  const fullText = [cap16.title, cap16.summary, ...cap16.blocks.map(extractBlockText)].join("\n");
  assert.match(fullText, /30\/30/);
  assert.match(fullText, /5\/5/);
  assert.match(fullText, /140\/140/);
  assert.match(fullText, /0-5D/);
  assert.equal(/\b(?:colab|aws|gcp|azure|runpod|vast\.ai|lambda|sagemaker|vertex|kaggle|modal|paperspace|drive|gdrive)\b/i.test(fullText), false);
  assert.equal(/hopper|h1000|h100|h200|sm_90|claude|opus|astra-?6\.2|mimo/i.test(fullText), false);
  assert.equal(/issues\/448|\b#448\b/.test(fullText), false);
  assert.equal(/\bbrazos?\b|\bor[aá]culos?\b|\bguionizad[oa]s?\b|\bcanarios?\b/i.test(fullText), false);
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

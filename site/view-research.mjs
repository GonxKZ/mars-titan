// Vista «Memoria I+D» del Observatorio MARS-TITAN V15.
// Presenta la Memoria Unificada de Investigación (sin jergas, con foco en Google Cloud
// RTX PRO 6000 Blackwell, laboratorio local RTX 5050 y recibos históricos DGX Spark)
// con scrubber cronológico magnético, diagramas Mermaid->SVG CSP-safe, FLIP,
// búsqueda instantánea y renderizado Markdown progresivo 100 % seguro (0 innerHTML).

import {
  createGlidingPill,
  createMagneticScrubber,
  captureFlipRects,
  playFlipSpring,
  SPRING_PRESETS,
} from "./physics.mjs";

export const RESEARCH_DOC_IDS = Object.freeze([
  "memoria_unificada",
]);

const SVG_NS = "http://www.w3.org/2000/svg";
const SAFE_URL_RE = /^https?:\/\//i;
const CHUNK_INITIAL = 18;
const CHUNK_STEP = 28;

// Contador monotónico de marcadores SVG: dos diagramas con el mismo número de nodos y
// aristas ya no comparten `id`, así que ocultar uno nunca borra las flechas del otro.
let diagramMarkerSeq = 0;
export function nextDiagramMarkerId() {
  diagramMarkerSeq += 1;
  return `rd-arrow-${diagramMarkerSeq}`;
}

// ============================================================================
// Funciones puras de indexación, búsqueda y tokenización (testables en Node.js)
// ============================================================================

export function flattenRuns(runs) {
  if (!Array.isArray(runs)) return "";
  let out = "";
  for (const run of runs) {
    if (typeof run === "string") out += run;
    else if (Array.isArray(run) && typeof run[1] === "string") out += run[1];
  }
  return out;
}

export function extractBlockText(block) {
  if (!block || typeof block !== "object") return "";
  switch (block.t) {
    case "p":
    case "h":
      return flattenRuns(block.r);
    case "quote":
      return (block.p ?? []).map(flattenRuns).join(" ");
    case "ul":
    case "ol":
      return (block.items ?? []).map(flattenRuns).join(" ");
    case "table": {
      const head = (block.h ?? []).map(flattenRuns).join(" ");
      const body = (block.rows ?? []).map(row => row.map(flattenRuns).join(" ")).join(" ");
      return `${head} ${body}`;
    }
    case "code":
    case "formula":
      return block.text ?? "";
    case "diagram": {
      const sgText = (block.subgraphs ?? []).map(s => s.label ?? "").join(" ");
      const nodeText = (block.nodes ?? []).map(n => (n.lines ?? []).join(" ")).join(" ");
      return `${sgText} ${nodeText} ${block.text ?? ""}`.trim();
    }
    default:
      return "";
  }
}

export function normalizeQuery(raw) {
  return String(raw ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

export function splitQueryTerms(raw) {
  const norm = normalizeQuery(raw);
  if (!norm) return [];
  return [...new Set(norm.split(/\s+/).filter(Boolean))].slice(0, 8);
}

export function indexResearchPayload(payload) {
  if (!payload || !Array.isArray(payload.documents)) return payload;
  if (payload._indexed) return payload;
  for (const doc of payload.documents) {
    for (const sec of doc.sections ?? []) {
      const chunks = [sec.title ?? "", sec.date ?? "", (sec.tags ?? []).join(" ")];
      for (const block of sec.blocks ?? []) chunks.push(extractBlockText(block));
      sec._searchNorm = normalizeQuery(chunks.join(" "));
      sec._titleNorm = normalizeQuery(sec.title ?? "");
    }
  }
  payload._indexed = true;
  return payload;
}

function countOccurrences(haystack, needle) {
  if (!needle) return 0;
  let count = 0;
  let pos = 0;
  while (count < 200) {
    const idx = haystack.indexOf(needle, pos);
    if (idx === -1) break;
    count++;
    pos = idx + needle.length;
  }
  return count;
}

export function filterResearchSections(doc, { query = "", tag = "" } = {}) {
  const sections = doc?.sections ?? [];
  const terms = splitQueryTerms(query);
  const tagClean = String(tag ?? "").trim();
  const matched = [];
  let totalHits = 0;

  for (const sec of sections) {
    if (tagClean && !(sec.tags ?? []).includes(tagClean)) continue;
    if (!terms.length) {
      matched.push({ section: sec, hits: 0 });
      continue;
    }
    const hay = sec._searchNorm ?? normalizeQuery(`${sec.title ?? ""} ${sec.summary ?? ""}`);
    let allPresent = true;
    let secHits = 0;
    for (const term of terms) {
      const c = countOccurrences(hay, term);
      if (c === 0) {
        allPresent = false;
        break;
      }
      secHits += c;
    }
    if (allPresent) {
      matched.push({ section: sec, hits: secHits });
      totalHits += secHits;
    }
  }

  return { items: matched, sectionCount: matched.length, totalHits, terms };
}

export function countMatchesAcrossDocs(payload, { query = "", tag = "" } = {}) {
  const counts = {};
  let grandTotalSections = 0;
  let grandTotalHits = 0;
  for (const doc of payload?.documents ?? []) {
    const res = filterResearchSections(doc, { query, tag });
    counts[doc.id] = { sections: res.sectionCount, hits: res.totalHits };
    grandTotalSections += res.sectionCount;
    grandTotalHits += res.totalHits;
  }
  return { byDoc: counts, totalSections: grandTotalSections, totalHits: grandTotalHits };
}

export function highlightTextParts(text, terms) {
  const raw = String(text ?? "");
  if (!terms || !terms.length || !raw) return [{ text: raw, hit: false }];
  const lower = raw.toLowerCase();
  const escaped = terms
    .filter(t => t.length >= 2)
    .map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!escaped.length) return [{ text: raw, hit: false }];

  const rx = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = [];
  let lastIdx = 0;
  let match;
  let guard = 0;
  while ((match = rx.exec(lower)) !== null && guard++ < 48) {
    const start = match.index;
    const end = start + match[0].length;
    if (start > lastIdx) parts.push({ text: raw.slice(lastIdx, start), hit: false });
    parts.push({ text: raw.slice(start, end), hit: true });
    lastIdx = end;
    if (rx.lastIndex === start) rx.lastIndex++;
  }
  if (lastIdx < raw.length) parts.push({ text: raw.slice(lastIdx), hit: false });
  return parts.length ? parts : [{ text: raw, hit: false }];
}

// ============================================================================
// Renderizador DOM seguro (0 innerHTML)
// ============================================================================

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children) {
    if (typeof child === "string") node.appendChild(document.createTextNode(child));
    else if (child) node.appendChild(child);
  }
  return node;
}

function appendHighlightedText(parent, text, terms) {
  if (!terms?.length) {
    parent.appendChild(document.createTextNode(text));
    return;
  }
  for (const part of highlightTextParts(text, terms)) {
    if (part.hit) parent.appendChild(el("mark", { className: "research-mark", text: part.text }));
    else parent.appendChild(document.createTextNode(part.text));
  }
}

function renderInlineRuns(parent, runs, terms) {
  for (const run of runs ?? []) {
    if (typeof run === "string") {
      appendHighlightedText(parent, run, terms);
      continue;
    }
    if (!Array.isArray(run) || run.length < 2) continue;
    const [kind, val, href] = run;
    if (kind === "b") {
      const node = document.createElement("strong");
      appendHighlightedText(node, val, terms);
      parent.appendChild(node);
    } else if (kind === "i") {
      const node = document.createElement("em");
      appendHighlightedText(node, val, terms);
      parent.appendChild(node);
    } else if (kind === "c") {
      const node = document.createElement("code");
      appendHighlightedText(node, val, terms);
      parent.appendChild(node);
    } else if (kind === "m") {
      const node = el("span", { className: "math-inline" });
      appendHighlightedText(node, val, terms);
      parent.appendChild(node);
    } else if (kind === "a" && typeof href === "string" && SAFE_URL_RE.test(href)) {
      const link = el("a", { href, target: "_blank", rel: "noopener noreferrer" });
      appendHighlightedText(link, val, terms);
      parent.appendChild(link);
    } else {
      appendHighlightedText(parent, String(val ?? ""), terms);
    }
  }
}

export function computeDiagramLayout(block) {
  const nodes = Array.isArray(block?.nodes) ? block.nodes : [];
  const subgraphs = Array.isArray(block?.subgraphs) ? block.subgraphs : [];
  const edges = Array.isArray(block?.edges) ? block.edges : [];
  const pad = 16;
  const sgPad = 14;
  const sgHeader = 28;
  const gapX = 24;
  const gapY = 14;

  // Agrupar nodos en columnas por subgrafo (o fila única si hay 1 subgrafo horizontal).
  const groups = [];
  if (subgraphs.length > 1) {
    const assigned = new Set();
    for (const sg of subgraphs) {
      const members = nodes.filter(n => n.subgraph === sg.id);
      for (const m of members) assigned.add(m.id);
      if (members.length) groups.push({ id: sg.id, label: sg.label, members, vertical: true });
    }
    const loose = nodes.filter(n => !assigned.has(n.id));
    if (loose.length) groups.push({ id: "_other", label: "", members: loose, vertical: true });
  } else {
    const sg = subgraphs[0] ?? null;
    groups.push({ id: sg?.id ?? "_all", label: sg?.label ?? "", members: nodes, vertical: false });
  }

  const placedNodes = new Map();
  const placedGroups = [];
  let cursorX = pad;
  let maxBottom = pad + 80;

  for (const grp of groups) {
    if (!grp.vertical) {
      // Disposición en rejilla 3 columnas x N filas para evitar cajas comprimidas en móvil/desktop.
      const cols = Math.min(3, Math.max(1, grp.members.length));
      const boxW = 276;
      const gx = cursorX;
      const gy = pad;
      const headerOff = grp.label ? sgHeader : 0;
      const rowHeights = [];
      grp.members.forEach((n, idx) => {
        const row = Math.floor(idx / cols);
        const h = Math.max(66, 22 + (n.lines?.length ?? 1) * 16);
        rowHeights[row] = Math.max(rowHeights[row] ?? 0, h);
      });
      const rowYs = [];
      let yAcc = gy + sgPad + headerOff;
      for (let r = 0; r < rowHeights.length; r++) {
        rowYs[r] = yAcc;
        yAcc += rowHeights[r] + gapY;
      }
      grp.members.forEach((n, idx) => {
        const col = idx % cols;
        const row = Math.floor(idx / cols);
        const x = gx + sgPad + col * (boxW + gapX);
        const y = rowYs[row];
        const h = rowHeights[row];
        placedNodes.set(n.id, { ...n, x, y, w: boxW, h });
      });
      const gw = sgPad * 2 + cols * boxW + (cols - 1) * gapX;
      const gh = Math.max(96, yAcc - gapY + sgPad - gy);
      if (grp.label) placedGroups.push({ id: grp.id, label: grp.label, x: gx, y: gy, w: gw, h: gh });
      cursorX = gx + gw + gapX;
      maxBottom = Math.max(maxBottom, gy + gh + pad);
    } else {
      const boxW = 264;
      const gx = cursorX;
      const gy = pad;
      const headerOff = grp.label ? sgHeader : 0;
      let yAcc = gy + sgPad + headerOff;
      for (const n of grp.members) {
        const h = Math.max(64, 22 + (n.lines?.length ?? 1) * 16);
        placedNodes.set(n.id, { ...n, x: gx + sgPad, y: yAcc, w: boxW, h });
        yAcc += h + gapY;
      }
      const gw = boxW + sgPad * 2;
      const gh = Math.max(96, yAcc - gapY + sgPad - gy);
      if (grp.label) placedGroups.push({ id: grp.id, label: grp.label, x: gx, y: gy, w: gw, h: gh });
      cursorX = gx + gw + gapX;
      maxBottom = Math.max(maxBottom, gy + gh + pad);
    }
  }

  const width = Math.max(360, cursorX - gapX + pad);
  const height = Math.max(140, maxBottom);
  const placedEdges = [];
  for (const edge of edges) {
    const src = placedNodes.get(edge.from);
    const dst = placedNodes.get(edge.to);
    if (!src || !dst) continue;
    placedEdges.push({ ...edge, src, dst });
  }
  return { width, height, groups: placedGroups, nodes: [...placedNodes.values()], edges: placedEdges };
}

function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== null && value !== undefined) node.setAttribute(key, String(value));
  }
  for (const child of children) {
    if (typeof child === "string") node.appendChild(document.createTextNode(child));
    else if (child) node.appendChild(child);
  }
  return node;
}

function renderDiagramBlock(block) {
  const layout = computeDiagramLayout(block);
  const markerId = nextDiagramMarkerId();
  const svg = svgEl("svg", {
    viewBox: `0 0 ${layout.width} ${layout.height}`,
    width: layout.width,
    height: layout.height,
    role: "img",
    class: "research-diagram-svg",
    "aria-label": layout.groups[0]?.label || "Diagrama arquitectónico de investigación",
  });
  svg.appendChild(svgEl("title", {}, [layout.groups.map(g => g.label).join(" · ") || "Diagrama de flujo MARS-TITAN V15"]));
  svg.appendChild(
    svgEl("defs", {}, [
      svgEl("marker", { id: markerId, viewBox: "0 0 8 8", refX: "7", refY: "4", markerWidth: "7", markerHeight: "7", orient: "auto" }, [
        svgEl("path", { d: "M0 0L8 4L0 8z", class: "rd-arrow-head" }),
      ]),
    ])
  );

  for (const grp of layout.groups) {
    svg.appendChild(
      svgEl("g", { class: "rd-group" }, [
        svgEl("rect", { x: grp.x, y: grp.y, width: grp.w, height: grp.h, rx: 4 }),
        svgEl("text", { x: grp.x + 12, y: grp.y + 20, class: "rd-group-label" }, [grp.label]),
      ])
    );
  }

  for (const edge of layout.edges) {
    const { src, dst } = edge;
    const sameCol = Math.abs(src.x - dst.x) < 20;
    const sameRow = Math.abs(src.y - dst.y) < 20;
    let d;
    if (sameRow && dst.x > src.x) {
      d = `M${src.x + src.w} ${src.y + src.h / 2} H${dst.x - 3}`;
    } else if (sameCol && dst.y > src.y) {
      d = `M${src.x + src.w / 2} ${src.y + src.h} V${dst.y - 3}`;
    } else if (dst.x >= src.x + src.w) {
      const x1 = src.x + src.w;
      const y1 = src.y + src.h / 2;
      const x2 = dst.x - 3;
      const y2 = dst.y + dst.h / 2;
      const midX = (x1 + x2) / 2;
      d = `M${x1} ${y1} C${midX} ${y1} ${midX} ${y2} ${x2} ${y2}`;
    } else {
      // Salto de fila derecha -> izquierda en rejilla 3x2
      const x1 = src.x + src.w / 2;
      const y1 = src.y + src.h;
      const x2 = dst.x + dst.w / 2;
      const y2 = dst.y - 3;
      const midY = (y1 + y2) / 2;
      d = `M${x1} ${y1} V${midY} H${x2} V${y2}`;
    }
    svg.appendChild(
      svgEl("path", {
        d,
        class: edge.dashed ? "rd-edge is-dashed" : "rd-edge",
        "marker-end": `url(#${markerId})`,
      })
    );
  }

  for (const node of layout.nodes) {
    const textChildren = (node.lines ?? []).map((line, i) =>
      svgEl("text", {
        x: node.x + 11,
        y: node.y + 21 + i * 15,
        class: i === 0 ? "rd-node-title" : "rd-node-sub",
      }, [line])
    );
    svg.appendChild(
      svgEl("g", { class: "rd-node" }, [
        svgEl("title", {}, [(node.lines ?? []).join(" — ")]),
        svgEl("rect", { x: node.x, y: node.y, width: node.w, height: node.h, rx: 3 }),
        ...textChildren,
      ])
    );
  }

  const caption = layout.groups.length
    ? `Diagrama interactivo SVG (CSP estricta · ${layout.nodes.length} bloques)`
    : "Diagrama arquitectónico SVG (CSP estricta)";
  return el("figure", { className: "research-diagram" }, [
    el("figcaption", { className: "research-code-lang mono small", text: caption }),
    el("div", { className: "research-diagram-scroll" }, [svg]),
    el("details", { className: "research-diagram-source" }, [
      el("summary", { text: "Ver fuente Mermaid estructurada" }),
      el("pre", {}, [el("code", { text: block.text ?? "" })]),
    ]),
  ]);
}

function renderSingleBlock(block, terms) {
  switch (block.t) {
    case "p": {
      const p = document.createElement("p");
      renderInlineRuns(p, block.r, terms);
      return p;
    }
    case "h": {
      const tag = block.lvl === 3 ? "h4" : "h5";
      const h = el(tag, { className: `research-h research-h${block.lvl}`, id: block.id ? `rh-${block.id}` : null });
      renderInlineRuns(h, block.r, terms);
      return h;
    }
    case "quote": {
      const bq = el("blockquote", { className: "research-callout" });
      for (const para of block.p ?? []) {
        const p = document.createElement("p");
        renderInlineRuns(p, para, terms);
        bq.appendChild(p);
      }
      return bq;
    }
    case "ul":
    case "ol": {
      const list = el(block.t, { className: "research-list" });
      for (const itemRuns of block.items ?? []) {
        const li = document.createElement("li");
        renderInlineRuns(li, itemRuns, terms);
        list.appendChild(li);
      }
      return list;
    }
    case "table": {
      const aligns = block.a ?? [];
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headTr = document.createElement("tr");
      (block.h ?? []).forEach((cellRuns, idx) => {
        const th = el("th", { className: aligns[idx] === "r" ? "num" : null });
        renderInlineRuns(th, cellRuns, terms);
        headTr.appendChild(th);
      });
      thead.appendChild(headTr);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      for (const row of block.rows ?? []) {
        const tr = document.createElement("tr");
        row.forEach((cellRuns, idx) => {
          const td = el("td", { className: aligns[idx] === "r" ? "num" : null });
          renderInlineRuns(td, cellRuns, terms);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      return el("div", { className: "table-scroll research-table-wrap", tabindex: "0", role: "region", "aria-label": "Tabla de resultados de investigación" }, [table]);
    }
    case "diagram":
      return renderDiagramBlock(block);
    case "code": {
      const lang = block.lang || "text";
      const label = lang === "mermaid" ? "Diagrama Mermaid (fuente estructurada)" : lang;
      return el("figure", { className: "research-code-block" }, [
        el("figcaption", { className: "research-code-lang mono small", text: label }),
        el("pre", {}, [el("code", { text: block.text ?? "" })]),
      ]);
    }
    case "formula":
      return el("pre", { className: "research-formula" }, [el("code", { text: block.text ?? "" })]);
    case "hr":
      return el("hr", { className: "research-rule" });
    default:
      return null;
  }
}

// ============================================================================
// Controlador interactivo de la vista Memorias I+D
// ============================================================================

const researchState = {
  status: "idle", // idle | loading | ready | error
  error: "",
  payload: null,
  activeDoc: "memoria_unificada",
  activeSection: "",
  query: "",
  tag: "",
  milestoneIndex: 0,
  expanded: new Set(),
  bound: false,
  subtabPill: null,
  scrubber: null,
  chunkTokens: new Map(),
};

let activeCtx = null;
let searchDebounce = null;
let scrollSpy = null;

// Devuelve el índice del hito cuya sección coincide con `sectionId` (o -1). Pura y testeable.
export function milestoneIndexForSection(milestones, sectionId) {
  if (!Array.isArray(milestones) || !sectionId) return -1;
  return milestones.findIndex(m => m?.section_id === sectionId);
}

// Seguimiento pasivo de la lectura: sincroniza el índice lateral y el scrubber con la
// tarjeta visible sin escuchar `scroll` (0 reflujos) y sin interferir con un arrastre.
function bindScrollSpy(streamEl, tocEl, items) {
  scrollSpy?.disconnect();
  scrollSpy = null;
  if (typeof IntersectionObserver !== "function" || !streamEl || !tocEl) return;
  const ids = items.map(({ section }) => section.id);
  scrollSpy = new IntersectionObserver(entries => {
    const visible = entries
      .filter(e => e.isIntersecting)
      .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
    const sectionId = visible[0]?.target?.dataset?.sectionId;
    if (!sectionId || sectionId === researchState.activeSection) return;
    researchState.activeSection = sectionId;
    const pos = ids.indexOf(sectionId);
    tocEl.querySelectorAll(".research-toc-btn").forEach((btn, i) => {
      btn.setAttribute("aria-current", i === pos ? "true" : "false");
    });
    const scrubber = researchState.scrubber;
    const idx = milestoneIndexForSection(researchState.payload?.milestones, sectionId);
    if (idx >= 0 && scrubber && !scrubber.isDragging?.() && idx !== researchState.milestoneIndex) {
      researchState.milestoneIndex = idx;
      scrubber.setIndex(idx, { immediate: false, notify: false });
      updateMilestoneReadout(researchState.payload.milestones[idx]);
    }
  }, { rootMargin: "-18% 0px -68% 0px", threshold: 0 });
  for (const card of streamEl.querySelectorAll(".research-card")) scrollSpy.observe(card);
}

function cancelChunkRender(sectionId) {
  const token = researchState.chunkTokens.get(sectionId);
  if (token) {
    token.cancelled = true;
    researchState.chunkTokens.delete(sectionId);
  }
}

function renderBlocksProgressive(container, blocks, terms, sectionId) {
  cancelChunkRender(sectionId);
  container.replaceChildren();
  if (!blocks || !blocks.length) return;

  const firstSlice = Math.min(CHUNK_INITIAL, blocks.length);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < firstSlice; i++) {
    const node = renderSingleBlock(blocks[i], terms);
    if (node) frag.appendChild(node);
  }
  container.appendChild(frag);
  if (firstSlice >= blocks.length) return;

  const token = { cancelled: false };
  researchState.chunkTokens.set(sectionId, token);
  let cursor = firstSlice;

  const step = () => {
    if (token.cancelled || !container.isConnected) return;
    const end = Math.min(cursor + CHUNK_STEP, blocks.length);
    const batch = document.createDocumentFragment();
    for (let i = cursor; i < end; i++) {
      const node = renderSingleBlock(blocks[i], terms);
      if (node) batch.appendChild(node);
    }
    container.appendChild(batch);
    cursor = end;
    if (cursor < blocks.length) requestAnimationFrame(step);
    else researchState.chunkTokens.delete(sectionId);
  };
  requestAnimationFrame(step);
}

async function ensurePayloadLoaded(ctx) {
  if (researchState.status === "ready" || researchState.status === "loading") return;
  researchState.status = "loading";
  renderResearchBody(ctx);
  try {
    const url = new URL("./data/research_memories.json", import.meta.url);
    const response = await fetch(url, { credentials: "omit" });
    if (!response.ok) throw new Error(`HTTP ${response.status} al leer research_memories.json`);
    const data = await response.json();
    if (!data || !Array.isArray(data.documents)) throw new Error("Formato de memorias no válido");
    researchState.payload = indexResearchPayload(data);
    researchState.status = "ready";
    researchState.error = "";
    // Auto-expand first section of each document on initial load
    for (const doc of data.documents) {
      if (doc.sections?.[0]) researchState.expanded.add(`${doc.id}:${doc.sections[0].id}`);
    }
  } catch (err) {
    researchState.status = "error";
    researchState.error = err?.message ?? "No se pudieron cargar las memorias.";
  }
  renderResearchBody(ctx);
}

function syncFromUrlState(ctx) {
  const s = ctx?.state ?? {};
  if (s.doc && RESEARCH_DOC_IDS.includes(s.doc)) researchState.activeDoc = s.doc;
  if (typeof s.sec === "string") researchState.activeSection = s.sec;
  if (typeof s.q === "string") researchState.query = s.q;
  if (typeof s.ola === "string") researchState.tag = s.ola;
}

function getActiveDoc() {
  const docs = researchState.payload?.documents ?? [];
  return docs.find(d => d.id === researchState.activeDoc) ?? docs[0] ?? null;
}

function renderScrubber(ctx) {
  const host = document.getElementById("research-scrubber-host");
  const payload = researchState.payload;
  if (!host || !payload?.milestones?.length) return;

  if (researchState.scrubber) {
    researchState.scrubber.setIndex(researchState.milestoneIndex, { immediate: false });
    updateMilestoneReadout(payload.milestones[researchState.milestoneIndex]);
    return;
  }

  const milestones = payload.milestones;
  const readout = el("div", { className: "scrubber-readout", id: "research-milestone-readout", "aria-live": "polite" });
  const track = el("div", { className: "scrubber-track", id: "research-scrubber-track" }, [
    el("div", { className: "scrubber-rail", "aria-hidden": "true" }, [
      el("span", { className: "scrubber-fill", id: "research-scrubber-fill" }),
    ]),
    ...milestones.map((m, idx) => {
      const pct = milestones.length > 1 ? (idx / (milestones.length - 1)) * 100 : 0;
      const isMid = idx === Math.floor((milestones.length - 1) / 2);
      const tick = el("button", {
        type: "button",
        className: `scrubber-tick${idx === researchState.milestoneIndex ? " is-active" : ""}${isMid ? " is-midpoint" : ""}`,
        "data-milestone-index": String(idx),
        "aria-label": `${m.label}: ${m.note}`,
      }, [
        el("span", { className: "scrubber-dot", "aria-hidden": "true" }),
        el("span", { className: "scrubber-tick-label", text: m.label }),
      ]);
      tick.style.left = `${pct.toFixed(3)}%`;
      return tick;
    }),
    el("div", {
      className: "scrubber-thumb",
      id: "research-scrubber-thumb",
      role: "slider",
      tabindex: "0",
      "aria-label": "Línea temporal cronológica de investigación MARS-TITAN",
    }),
  ]);

  host.replaceChildren(
    el("div", { className: "scrubber-head" }, [
      el("div", {}, [
        el("h2", { className: "h3", text: "Cronología magnética de la investigación (Noviembre – Diciembre 2026)" }),
        el("p", { className: "caption", text: "Arrastra, lanza con inercia, pulsa un hito o usa las flechas izquierda y derecha para saltar directamente al capítulo." }),
      ]),
      readout,
    ]),
    track
  );

  const fillEl = document.getElementById("research-scrubber-fill");
  const thumbEl = document.getElementById("research-scrubber-thumb");
  researchState.scrubber = createMagneticScrubber({
    trackEl: track,
    fillEl,
    thumbEl,
    milestones,
    initialIndex: researchState.milestoneIndex,
    onPreview: (idx, item) => {
      researchState.milestoneIndex = idx;
      updateMilestoneReadout(item);
    },
    onCommit: (idx, item) => {
      researchState.milestoneIndex = idx;
      updateMilestoneReadout(item);
      jumpToMilestone(ctx, item);
    },
  });
  updateMilestoneReadout(milestones[researchState.milestoneIndex]);
}

function updateMilestoneReadout(item) {
  const elReadout = document.getElementById("research-milestone-readout");
  if (!elReadout || !item) return;
  elReadout.replaceChildren(
    el("span", { className: "scrubber-date mono", text: `${item.label} · ${item.date}` }),
    el("span", { className: "scrubber-note", text: item.note })
  );
}

function jumpToMilestone(ctx, milestone) {
  if (!milestone) return;
  const targetDoc = milestone.doc_id;
  const targetSec = milestone.section_id;
  researchState.activeDoc = targetDoc;
  researchState.activeSection = targetSec;
  researchState.tag = "";
  const tagSelect = document.getElementById("research-tag");
  if (tagSelect) tagSelect.value = "";
  if (targetSec) researchState.expanded.add(`${targetDoc}:${targetSec}`);
  ctx?.set({ doc: targetDoc, sec: targetSec, ola: "" }, { render: false });
  renderSubtabs(ctx);
  renderActiveDocument(ctx, { scrollToSection: targetSec, animateFlip: true });
}

function renderSubtabs(ctx) {
  const container = document.getElementById("research-subtabs");
  const payload = researchState.payload;
  if (!container || !payload) return;

  const subnav = container.closest(".research-subnav");
  if (subnav) subnav.hidden = (payload.documents?.length ?? 0) <= 1;

  const counts = countMatchesAcrossDocs(payload, { query: researchState.query, tag: researchState.tag });
  const hasFilter = Boolean(researchState.query.trim() || researchState.tag);

  if (!container.querySelector('[role="tab"]')) {
    for (const doc of payload.documents) {
      const btn = el("button", {
        type: "button",
        role: "tab",
        id: `subtab-${doc.id}`,
        "data-doc": doc.id,
        "aria-selected": String(doc.id === researchState.activeDoc),
        tabindex: doc.id === researchState.activeDoc ? "0" : "-1",
      }, [
        el("span", { className: "subtab-label", text: doc.short_label }),
        el("span", { className: "subtab-count mono", "data-doc-count": doc.id }),
      ]);
      btn.addEventListener("click", () => selectDoc(ctx, doc.id));
      btn.addEventListener("keydown", event => {
        const tabs = [...container.querySelectorAll('[role="tab"]')];
        const idx = tabs.indexOf(btn);
        const nextMap = { ArrowRight: idx + 1, ArrowLeft: idx - 1, Home: 0, End: tabs.length - 1 };
        const next = nextMap[event.key];
        if (next === undefined) return;
        event.preventDefault();
        const target = tabs[(next + tabs.length) % tabs.length];
        target.focus();
        selectDoc(ctx, target.dataset.doc);
      });
      container.appendChild(btn);
    }
    researchState.subtabPill = createGlidingPill(container, '[role="tab"][aria-selected="true"]', {
      pillClass: "glide-pill glide-pill-sub",
      insetX: 4,
      preset: SPRING_PRESETS.snappy,
    });
  }

  for (const btn of container.querySelectorAll('[role="tab"]')) {
    const id = btn.dataset.doc;
    const active = id === researchState.activeDoc;
    btn.setAttribute("aria-selected", String(active));
    btn.tabIndex = active ? 0 : -1;
    const badge = btn.querySelector("[data-doc-count]");
    if (badge) {
      const c = counts.byDoc[id];
      badge.textContent = hasFilter ? `${c?.sections ?? 0}` : `${payload.documents.find(d => d.id === id)?.section_count ?? 0}`;
      badge.classList.toggle("is-zero", hasFilter && (c?.sections ?? 0) === 0);
    }
  }
  requestAnimationFrame(() => researchState.subtabPill?.sync());
}

function selectDoc(ctx, docId) {
  if (!RESEARCH_DOC_IDS.includes(docId)) return;
  researchState.activeDoc = docId;
  const doc = getActiveDoc();
  if (doc?.sections?.[0]) researchState.expanded.add(`${doc.id}:${doc.sections[0].id}`);
  ctx?.set({ doc: docId, sec: "" }, { render: false });
  renderSubtabs(ctx);
  renderActiveDocument(ctx, { animateFlip: true });
}

function populateTagFilter() {
  const select = document.getElementById("research-tag");
  const tags = researchState.payload?.summary?.tags ?? [];
  if (!select) return;
  const currentOpts = [...select.options].map(o => o.value).join("|");
  const expected = ["", ...tags].join("|");
  if (currentOpts !== expected) {
    select.replaceChildren(
      el("option", { value: "", text: "Todas las olas y temas" }),
      ...tags.map(t => el("option", { value: t, text: t }))
    );
  }
  select.value = researchState.tag;
}

function renderActiveDocument(ctx, { scrollToSection = "", animateFlip = false } = {}) {
  const doc = getActiveDoc();
  const metaEl = document.getElementById("research-doc-meta");
  const tocEl = document.getElementById("research-toc-list");
  const streamEl = document.getElementById("research-stream");
  const statusEl = document.getElementById("research-search-status");
  if (!doc || !metaEl || !tocEl || !streamEl) return;

  const beforeCards = animateFlip ? captureFlipRects(streamEl.querySelectorAll(".research-card")) : null;
  const filtered = filterResearchSections(doc, { query: researchState.query, tag: researchState.tag });
  const cross = countMatchesAcrossDocs(researchState.payload, { query: researchState.query, tag: researchState.tag });
  const hasFilter = Boolean(researchState.query.trim() || researchState.tag);

  // Meta editorial del documento activo
  const sourceNote = `${doc.rel_path} · SHA-256 ${(doc.sha256 ?? "").slice(0, 12)}`;

  metaEl.replaceChildren(
    el("div", { className: "research-doc-head" }, [
      el("div", {}, [
        el("h2", { text: doc.title }),
        el("p", { className: "caption", text: doc.subtitle }),
      ]),
      el("div", { className: "research-doc-stats mono small" }, [
        el("span", { text: `${doc.section_count} secciones · ${doc.line_count.toLocaleString("es-ES")} líneas · ${doc.word_count.toLocaleString("es-ES")} palabras` }),
        el("span", { text: sourceNote }),
      ]),
    ])
  );

  // Intro del documento cuando no hay filtro activo
  if (!hasFilter && doc.intro_blocks?.length) {
    const introBox = el("div", { className: "research-doc-intro" });
    for (const block of doc.intro_blocks) {
      const node = renderSingleBlock(block, []);
      if (node) introBox.appendChild(node);
    }
    metaEl.appendChild(introBox);
  }

  // Estado de búsqueda
  if (statusEl) {
    if (hasFilter) {
      statusEl.textContent = `${filtered.sectionCount} capítulos coincidentes en la Memoria Unificada (${cross.totalHits} ocurrencias).`;
    } else {
      statusEl.textContent = `Mostrando ${doc.section_count} capítulos de la Memoria Unificada. Pulsa "/" para buscar cualquier tema o arrastra la línea temporal.`;
    }
  }

  // Índice lateral (TOC)
  tocEl.replaceChildren(
    ...filtered.items.map(({ section, hits }) => {
      const isCurrent = section.id === researchState.activeSection;
      const btn = el("button", {
        type: "button",
        className: "research-toc-btn",
        "aria-current": isCurrent ? "true" : "false",
      }, [
        el("span", { className: "research-toc-title", text: section.title }),
        el("span", {
          className: "research-toc-meta mono",
          text: hits > 0 ? `${hits} coinc.` : section.date || `L${section.line_start}`,
        }),
      ]);
      btn.addEventListener("click", () => {
        const key = `${doc.id}:${section.id}`;
        researchState.activeSection = section.id;
        researchState.expanded.add(key);
        ctx?.set({ doc: doc.id, sec: section.id }, { render: false });
        renderActiveDocument(ctx, { scrollToSection: section.id, animateFlip: true });
      });
      return el("li", {}, [btn]);
    })
  );

  // Estado vacío si no hay resultados
  if (!filtered.items.length) {
    scrollSpy?.disconnect();
    scrollSpy = null;
    streamEl.replaceChildren(
      el("div", { className: "empty research-empty", role: "status" }, [
        el("h3", { className: "h3", text: "Sin coincidencias en este documento" }),
        el("p", {
          text: "Prueba con otro término en español llano (por ejemplo: DGX Spark, 55 épocas, Triton, BEMA, memoria unificada, RTX PRO 6000 o C++20).",
        }),
        el("button", {
          type: "button",
          className: "button",
          id: "research-clear-empty",
          text: "Limpiar búsqueda y filtros",
        }),
      ])
    );
    document.getElementById("research-clear-empty")?.addEventListener("click", () => clearFilters(ctx));
    return;
  }

  // Cancelar renderizados progresivos anteriores antes de reconstruir el stream
  for (const key of [...researchState.chunkTokens.keys()]) cancelChunkRender(key);

  const cards = [];
  for (const { section, hits } of filtered.items) {
    const key = `${doc.id}:${section.id}`;
    const isExpanded =
      researchState.expanded.has(key) ||
      section.id === scrollToSection ||
      (hasFilter && filtered.items.length <= 4);

    const card = el("article", {
      className: `research-card${isExpanded ? " is-expanded" : ""}${section.id === researchState.activeSection ? " is-target" : ""}`,
      id: `rc-${doc.id}-${section.id}`,
      "data-section-id": section.id,
      "data-flip-key": key,
    });

    const toggleBtn = el("button", {
      type: "button",
      className: "research-card-toggle",
      "aria-expanded": String(isExpanded),
      "aria-controls": `rc-body-${doc.id}-${section.id}`,
    }, [
      el("span", { className: "research-card-chevron", "aria-hidden": "true", text: "▸" }),
      el("span", { className: "research-card-heading" }, [
        el("span", { className: "research-card-title" }),
        el("span", {
          className: "research-card-meta mono",
          text: [
            section.date,
            `L${section.line_start}-${section.line_end}`,
            `${section.word_count} pal.`,
            section.table_count ? `${section.table_count} tab.` : "",
            hits > 0 ? `${hits} coinc.` : "",
          ].filter(Boolean).join(" · "),
        }),
      ]),
    ]);
    renderInlineRuns(toggleBtn.querySelector(".research-card-title"), section.title_runs ?? [section.title], filtered.terms);

    const summaryEl = el("p", { className: "research-card-summary" });
    appendHighlightedText(summaryEl, section.summary, filtered.terms);

    const bodyEl = el("div", {
      className: "research-card-body",
      id: `rc-body-${doc.id}-${section.id}`,
      hidden: !isExpanded,
    });

    if (isExpanded) {
      renderBlocksProgressive(bodyEl, section.blocks, filtered.terms, key);
    }

    toggleBtn.addEventListener("click", () => {
      const siblingCards = [...streamEl.querySelectorAll(".research-card")];
      const rectsBefore = captureFlipRects(siblingCards);
      const nextOpen = !researchState.expanded.has(key);
      if (nextOpen) {
        researchState.expanded.add(key);
        researchState.activeSection = section.id;
      } else {
        researchState.expanded.delete(key);
        cancelChunkRender(key);
      }
      card.classList.toggle("is-expanded", nextOpen);
      toggleBtn.setAttribute("aria-expanded", String(nextOpen));
      bodyEl.hidden = !nextOpen;
      if (nextOpen && !bodyEl.childElementCount) {
        renderBlocksProgressive(bodyEl, section.blocks, filtered.terms, key);
      }
      playFlipSpring(rectsBefore, siblingCards, { preset: SPRING_PRESETS.fluid });
    });

    card.append(toggleBtn, summaryEl, bodyEl);
    cards.push(card);
  }

  streamEl.replaceChildren(...cards);
  if (beforeCards) playFlipSpring(beforeCards, cards, { preset: SPRING_PRESETS.fluid });
  bindScrollSpy(streamEl, tocEl, filtered.items);

  if (scrollToSection) {
    const targetCard = document.getElementById(`rc-${doc.id}-${scrollToSection}`);
    if (targetCard) {
      requestAnimationFrame(() => {
        targetCard.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
      });
    }
  }
}

function clearFilters(ctx) {
  researchState.query = "";
  researchState.tag = "";
  const input = document.getElementById("research-search");
  const select = document.getElementById("research-tag");
  if (input) input.value = "";
  if (select) select.value = "";
  ctx?.set({ q: "", ola: "" }, { render: false });
  renderSubtabs(ctx);
  renderActiveDocument(ctx);
}

function bindResearchControls(ctx) {
  if (researchState.bound) return;
  researchState.bound = true;

  const searchInput = document.getElementById("research-search");
  const tagSelect = document.getElementById("research-tag");
  const expandAllBtn = document.getElementById("research-expand-all");
  const collapseAllBtn = document.getElementById("research-collapse-all");

  searchInput?.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    const val = searchInput.value;
    searchDebounce = setTimeout(() => {
      researchState.query = val;
      ctx?.set({ q: val.slice(0, 120) }, { render: false });
      renderSubtabs(ctx);
      renderActiveDocument(ctx);
    }, 90);
  });

  searchInput?.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      event.preventDefault();
      clearFilters(ctx);
    }
  });

  tagSelect?.addEventListener("change", () => {
    researchState.tag = tagSelect.value;
    ctx?.set({ ola: researchState.tag }, { render: false });
    renderSubtabs(ctx);
    renderActiveDocument(ctx);
  });

  expandAllBtn?.addEventListener("click", () => {
    const doc = getActiveDoc();
    if (!doc) return;
    for (const sec of doc.sections) researchState.expanded.add(`${doc.id}:${sec.id}`);
    renderActiveDocument(ctx, { animateFlip: true });
  });

  collapseAllBtn?.addEventListener("click", () => {
    const doc = getActiveDoc();
    if (!doc) return;
    for (const sec of doc.sections) researchState.expanded.delete(`${doc.id}:${sec.id}`);
    renderActiveDocument(ctx, { animateFlip: true });
  });

  // Atajo global "/" para enfocar búsqueda dentro de Memorias I+D
  document.addEventListener("keydown", event => {
    if (activeCtx?.state?.vista !== "investigacion") return;
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    event.preventDefault();
    searchInput?.focus();
  });
}

function renderResearchBody(ctx) {
  const loadingEl = document.getElementById("research-loading");
  const errorEl = document.getElementById("research-error");
  const shellEl = document.getElementById("research-shell");
  if (!shellEl) return;

  if (researchState.status === "loading" || researchState.status === "idle") {
    if (loadingEl) loadingEl.hidden = false;
    if (errorEl) errorEl.hidden = true;
    shellEl.hidden = true;
    return;
  }

  if (researchState.status === "error") {
    if (loadingEl) loadingEl.hidden = true;
    shellEl.hidden = true;
    if (errorEl) {
      errorEl.hidden = false;
      errorEl.replaceChildren(
        el("h2", { className: "h3", text: "No se pudo cargar el archivo de memorias" }),
        el("p", { text: researchState.error }),
        el("button", { type: "button", className: "button", id: "research-retry", text: "Reintentar" })
      );
      document.getElementById("research-retry")?.addEventListener("click", () => {
        researchState.status = "idle";
        ensurePayloadLoaded(ctx);
      });
    }
    return;
  }

  if (loadingEl) loadingEl.hidden = true;
  if (errorEl) errorEl.hidden = true;
  shellEl.hidden = false;

  const searchInput = document.getElementById("research-search");
  if (searchInput && searchInput.value !== researchState.query) searchInput.value = researchState.query;
  populateTagFilter();
  renderScrubber(ctx);
  renderSubtabs(ctx);
  renderActiveDocument(ctx, { scrollToSection: researchState.activeSection });
}

export function renderResearch(ctx) {
  activeCtx = ctx;
  syncFromUrlState(ctx);
  bindResearchControls(ctx);
  if (researchState.status === "idle") {
    ensurePayloadLoaded(ctx);
    return;
  }
  renderResearchBody(ctx);
}

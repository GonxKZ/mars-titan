// Vista de Método, Atlas Arquitectónico V15 Wave-1..4, Explorador Interactivo Blackwell
// 500M/1B/4B y Recibos Verificados #3240. Conserva intacto el recorrido causal (#flow-diagram)
// y usa física de muelles + FLIP (physics.mjs) con 0 innerHTML y CSP estricta ('self').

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
  evaluateMemoryConfiguration,
  WAVE4_BENCHMARKS,
  PHASE1_CLOSURE_RECEIPTS,
  WAVE2_SILICON_RECEIPTS,
  PHASE2A_RUN1_RECEIPTS,
  PHASE0_RTX5050_BASELINE,
  CANONICAL_45_METRICS_GROUPS,
  ROBUSTNESS_9_PROTOCOLS,
  EXTERNAL_SOTA_BASELINES,
  WAVES_3B_TO_4C_RECEIPTS,
  WAVES_3J_TO_5E_RECEIPTS,
  getFamily,
  getDataset,
  getHardware,
  getStackNode,
} from "./atlas.mjs";
import {
  captureFlipRects,
  playFlipSpring,
  createSpringMeter,
  SPRING_PRESETS,
} from "./physics.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";

// Recorrido en coordenadas del viewBox del SVG clásico de método.
const ROUTE = [
  [140, 148, 1], [236, 148, 2], [392, 148, 3], [632, 148, 3], [696, 148, 4], [804, 148, 5],
  [804, 104, 6],
];
const SPEED = 140;
let running = null;

const atlasSelection = {
  family: "F1",
  dataset: "DS1",
  hardware: "g4-epyc-rtx6000",
  stackNode: "triton-opt",
  evidenceTab: "waves3b4c",
  explorer: {
    scale: "4B",
    family: "F1",
    hardware: "rtx6000-1x",
    mode: "discrete_offload_20b",
  },
  bound: false,
};

export function wrapSvgLines(text, maxChars = 30, maxLines = 2) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const lines = [];
  let current = "";
  for (let i = 0; i < words.length; i++) {
    const word = words[i];
    const candidate = current ? `${current} ${word}` : word;
    if (candidate.length <= maxChars || !current) {
      current = candidate;
    } else if (lines.length + 1 < maxLines) {
      lines.push(current);
      current = word;
    } else {
      const remaining = `${current} ${word}`;
      current = remaining.length > maxChars ? `${remaining.slice(0, Math.max(1, maxChars - 1))}…` : remaining;
      break;
    }
  }
  if (current) {
    lines.push(current.length > maxChars ? `${current.slice(0, Math.max(1, maxChars - 1))}…` : current);
  }
  return lines.slice(0, maxLines);
}

let meters = null;

function steps(svg, upTo) {
  for (const node of svg.querySelectorAll("[data-step]")) {
    node.classList.toggle("lit", Number(node.dataset.step) <= upTo);
  }
}

export function playFlow() {
  const svg = document.getElementById("flow-diagram");
  const token = document.getElementById("flow-token");
  const button = document.getElementById("flow-play");
  if (!svg || !token || !button || running) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  button.disabled = true;
  const finish = () => {
    running = null;
    button.disabled = false;
    token.classList.remove("is-visible");
    setTimeout(() => steps(svg, 0), 1600);
  };
  if (reduced) {
    let step = 0;
    running = setInterval(() => {
      steps(svg, ++step);
      if (step >= 6) {
        clearInterval(running);
        finish();
      }
    }, 700);
    return;
  }
  const lengths = ROUTE.slice(1).map(([x, y], i) => Math.hypot(x - ROUTE[i][0], y - ROUTE[i][1]));
  const total = lengths.reduce((a, b) => a + b, 0);
  const started = performance.now();
  token.classList.add("is-visible");
  const frame = now => {
    let travelled = ((now - started) / 1000) * SPEED;
    if (travelled >= total) {
      const [x, y] = ROUTE.at(-1);
      token.setAttribute("cx", x);
      token.setAttribute("cy", y);
      steps(svg, 6);
      finish();
      return;
    }
    let segment = 0;
    while (travelled > lengths[segment]) travelled -= lengths[segment++];
    const [x0, y0] = ROUTE[segment];
    const [x1, y1, step] = ROUTE[segment + 1];
    const t = travelled / lengths[segment];
    token.setAttribute("cx", x0 + (x1 - x0) * t);
    token.setAttribute("cy", y0 + (y1 - y0) * t);
    steps(svg, t > 0.9 ? step : ROUTE[segment][2]);
    running = requestAnimationFrame(frame);
  };
  running = requestAnimationFrame(frame);
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, String(value));
  }
  for (const child of children) {
    if (typeof child === "string") node.appendChild(document.createTextNode(child));
    else if (child) node.appendChild(child);
  }
  return node;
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

function formatGib(val) {
  return `${val.toFixed(2).replace(".", ",")} GiB`;
}

function formatParams(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(3).replace(".", ",")}B`;
  return `${(n / 1e6).toFixed(2).replace(".", ",")}M`;
}

function syncRadioGroup(containerId, activeValue, attrName) {
  const container = document.getElementById(containerId);
  if (!container) return;
  for (const btn of container.querySelectorAll('[role="radio"]')) {
    const selected = btn.getAttribute(attrName) === activeValue;
    btn.setAttribute("aria-checked", String(selected));
    btn.tabIndex = selected ? 0 : -1;
  }
}

function bindRadioGroup(containerId, attrName, onSelect) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const buttons = [...container.querySelectorAll('[role="radio"]')];
  for (const btn of buttons) {
    btn.addEventListener("click", () => onSelect(btn.getAttribute(attrName)));
    btn.addEventListener("keydown", event => {
      const idx = buttons.indexOf(btn);
      const next = {
        ArrowRight: idx + 1,
        ArrowDown: idx + 1,
        ArrowLeft: idx - 1,
        ArrowUp: idx - 1,
        Home: 0,
        End: buttons.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      const target = buttons[(next + buttons.length) % buttons.length];
      target.focus();
      onSelect(target.getAttribute(attrName));
    });
  }
}

// ============================================================================
// 1. Diagrama SVG Interactivo de la Pila Completa V15 Wave-1..4 (9 Nodos)
// ============================================================================

function renderV15StackSvg() {
  const svg = document.getElementById("atlas-v15-stack-svg");
  if (!svg) return;
  svg.replaceChildren();

  svg.appendChild(
    svgEl("title", {}, [
      "Pila completa MARS-TITAN V15 (Wave-1 a Wave-4): pulsa cualquier órgano para inspeccionar su prueba verificada ANTES y DESPUÉS",
    ])
  );
  svg.appendChild(
    svgEl("defs", {}, [
      svgEl("marker", { id: "stack-arrow", viewBox: "0 0 8 8", refX: "7", refY: "4", markerWidth: "7", markerHeight: "7", orient: "auto" }, [
        svgEl("path", { d: "M0 0L8 4L0 8z", class: "stack-arrow-head" }),
      ]),
    ])
  );

  // Conectores de fila 1 (izq -> der), bajada a fila 2, y fila 2 (der -> izq)
  const wires = [
    "M180 62 H200",
    "M368 62 H388",
    "M562 62 H582",
    "M756 62 H776",
    "M862 98 V142",
    "M780 182 H752",
    "M544 182 H516",
    "M274 182 H246",
  ];
  for (const d of wires) {
    svg.appendChild(svgEl("path", { class: "stack-wire", d, "marker-end": "url(#stack-arrow)" }));
  }

  // Etiquetas de dirección sutiles
  svg.appendChild(svgEl("text", { x: 16, y: 16, class: "stack-lane-label" }, ["Etapa de entrada causal, atención y núcleo representacional"]));
  svg.appendChild(svgEl("text", { x: 16, y: 134, class: "stack-lane-label" }, ["Post-entrenamiento, optimizador Triton FP32 y trazado Wave-4"]));

  V15_STACK_NODES.forEach((node, index) => {
    const selected = node.id === atlasSelection.stackNode;
    const g = svgEl(
      "g",
      {
        class: selected ? "stack-node is-selected" : "stack-node",
        role: "button",
        tabindex: selected ? "0" : "-1",
        "aria-pressed": String(selected),
        "aria-label": `${node.code}: ${node.title}`,
        "data-stack-node": node.id,
      },
      [
        svgEl("rect", { x: node.x, y: node.y, width: node.w, height: node.h, rx: 3 }),
        svgEl("text", { x: node.x + 12, y: node.y + 24, class: "stack-node-code" }, [node.code]),
        svgEl("text", { x: node.x + 12, y: node.y + 44, class: "stack-node-short" }, [node.short]),
        svgEl("text", { x: node.x + 12, y: node.y + 60, class: "stack-node-stage" }, [node.stage]),
      ]
    );
    g.addEventListener("click", () => selectStackNode(node.id));
    g.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectStackNode(node.id);
        return;
      }
      const nextMap = {
        ArrowRight: index + 1,
        ArrowDown: index + 1,
        ArrowLeft: index - 1,
        ArrowUp: index - 1,
        Home: 0,
        End: V15_STACK_NODES.length - 1,
      };
      const targetIdx = nextMap[event.key];
      if (targetIdx === undefined) return;
      event.preventDefault();
      const wrapped = (targetIdx + V15_STACK_NODES.length) % V15_STACK_NODES.length;
      const targetNode = V15_STACK_NODES[wrapped];
      selectStackNode(targetNode.id);
      svg.querySelector(`[data-stack-node="${targetNode.id}"]`)?.focus();
    });
    svg.appendChild(g);
  });
}

function selectStackNode(nodeId) {
  const detail = document.getElementById("atlas-v15-stack-detail");
  const before = detail ? captureFlipRects([detail]) : null;
  atlasSelection.stackNode = getStackNode(nodeId).id;
  renderV15StackSvg();
  renderV15StackDetail();
  if (detail && before) playFlipSpring(before, [detail], { preset: SPRING_PRESETS.snappy });
}

function renderV15StackDetail() {
  const panel = document.getElementById("atlas-v15-stack-detail");
  if (!panel) return;
  const node = getStackNode(atlasSelection.stackNode);

  panel.replaceChildren(
    el("div", { className: "stack-detail-head" }, [
      el("div", {}, [
        el("h3", { className: "atlas-subtitle", text: node.title }),
        el("p", { className: "caption mono", text: `${node.stage} · ${node.modulePath}` }),
      ]),
    ]),
    el("div", { className: "stack-compare-grid" }, [
      el("div", { className: "stack-compare-col is-before" }, [
        el("h4", { className: "stack-col-label", text: "ANTES (línea base / #3160)" }),
        el("p", { text: node.before }),
      ]),
      el("div", { className: "stack-compare-col is-after" }, [
        el("h4", { className: "stack-col-label", text: "DESPUÉS (verificado en hardware Blackwell)" }),
        el("p", { text: node.after }),
      ]),
    ]),
    el(
      "dl",
      { className: "atlas-metrics" },
      node.metrics.map(m =>
        el("div", { className: "atlas-metric" }, [
          el("dt", { text: m.label }),
          el("dd", { className: "atlas-metric-val", text: m.value }),
        ])
      )
    )
  );
}

// ============================================================================
// 2. Explorador Interactivo Blackwell 500M / 1B / 4B con Barras de Muelle
// ============================================================================

function ensureExplorerMeters() {
  if (meters) return meters;
  const staticFill = document.getElementById("exp-bar-static");
  const peakFill = document.getElementById("exp-bar-peak");
  const capMarker = document.getElementById("exp-cap-marker");
  const hostFill = document.getElementById("exp-bar-host");
  if (!staticFill || !peakFill || !capMarker || !hostFill) return null;

  meters = {
    staticFill: createSpringMeter(staticFill, { mode: "scaleX", preset: SPRING_PRESETS.meter }),
    peakFill: createSpringMeter(peakFill, { mode: "scaleX", preset: SPRING_PRESETS.meter }),
    hostFill: createSpringMeter(hostFill, { mode: "scaleX", preset: SPRING_PRESETS.meter }),
    capMarker,
  };
  return meters;
}

function renderBlackwellExplorer({ immediate = false } = {}) {
  const { scale, family, hardware, mode } = atlasSelection.explorer;
  syncRadioGroup("explorer-scale-tabs", scale, "data-scale");
  syncRadioGroup("explorer-family-tabs", family, "data-exp-family");
  syncRadioGroup("explorer-hw-tabs", hardware, "data-exp-hw");
  syncRadioGroup("explorer-mode-tabs", mode, "data-exp-mode");

  const result = evaluateMemoryConfiguration({ scale, family, hardware, mode });
  const m = ensureExplorerMeters();

  if (m) {
    m.staticFill.set(result.staticFillRatio, { immediate });
    m.peakFill.set(result.primaryFillRatio, { immediate });
    m.hostFill.set(result.hostFillRatio, { immediate });
    const barTrack = document.getElementById("exp-gauge-track");
    if (barTrack) {
      const width = barTrack.getBoundingClientRect().width || 400;
      const capPx = Math.max(0, Math.min(width, result.capMarkerRatio * width));
      m.capMarker.style.transform = `translate3d(${capPx.toFixed(1)}px, 0, 0)`;
    }
  }

  const verdictEl = document.getElementById("exp-verdict");
  if (verdictEl) {
    verdictEl.dataset.status = result.status;
    verdictEl.replaceChildren(
      el("strong", { className: "exp-verdict-title", text: result.statusLabel }),
      el("p", { className: "exp-verdict-copy", text: result.explanation })
    );
  }

  const gpuCaption = document.getElementById("exp-gpu-label");
  if (gpuCaption) {
    const usedText = result.hardware.isUnified
      ? `${formatGib(result.unifiedSystemGib)} unificados (GPU ${formatGib(result.gpuPeakGib)} + OS ${result.hardware.osReserveGib} GiB)`
      : `${formatGib(result.gpuPeakGib)} pico/GPU (estático ${formatGib(result.gpuStaticGib)} + runtime ${formatGib(result.gpuOverheadGib)})`;
    gpuCaption.textContent = `${usedText} · Tope seguro ${result.hardware.hardCapGib.toFixed(0)} GiB / Físico ${result.hardware.physicalGib.toFixed(1).replace(".", ",")} GiB`;
  }

  const hostRow = document.getElementById("exp-host-row");
  const hostLabel = document.getElementById("exp-host-label");
  if (hostRow && hostLabel) {
    if (result.hardware.isUnified) {
      hostLabel.textContent = "Pool unificado LPDDR5X: CPU y GPU comparten el mismo pool físico (descarga a CPU prohibida fail-closed).";
    } else if (result.hostRamGib > 0) {
      hostLabel.textContent = `Host DDR5 BEMA Offload: ${formatGib(result.hostRamGib)} de ${result.hardware.hostRamGib.toFixed(0)} GiB disponibles (DMA PCIe 5.0 ~0,28 s ocultos).`;
    } else {
      hostLabel.textContent = `Host DDR5 Offload: 0,00 GiB (BEMA residente en GPU o pre-cooldown; ${result.hardware.hostRamGib.toFixed(0)} GiB DDR5 libres).`;
    }
  }

  const cards = document.getElementById("exp-cards");
  if (cards) {
    const bp = result.blueprint;
    const stepText = result.hardware.id === "rtx5050-8g"
      ? "Laboratorio local D=128..512 (500M/1B/4B requieren Google Cloud G4)"
      : result.stepWallSec
        ? `${result.stepWallSec.toFixed(2).replace(".", ",")} s/paso (extrapolación 4B FP32)`
        : result.scale === "1B"
          ? "4,93 - 5,60 s/paso medidos en histórico GB10"
          : "2,92 - 3,01 s/paso medidos en histórico GB10";
    cards.replaceChildren(
      el("div", { className: "atlas-metric" }, [
        el("dt", { text: "Geometría y parámetros" }),
        el("dd", { className: "atlas-metric-val", text: `${formatParams(bp.params)}` }),
        el("dd", { className: "atlas-metric-note", text: `(D=${bp.d}, L=${bp.l}, ${bp.heads}x64) · ${formatParams(bp.frozen)} frozen (4 B/p) · ${bp.tensors} tensores` }),
      ]),
      el("div", { className: "atlas-metric" }, [
        el("dt", { text: "Regla muP LR (Muon / AdamW)" }),
        el("dd", { className: "atlas-metric-val", text: bp.lrMuon }),
        el("dd", { className: "atlas-metric-note", text: `AdamW hidden/readout ${bp.lrAdamW} · Mayor tensor ${bp.maxTensorMiB.toFixed(1).replace(".", ",")} MiB (${bp.maxTensor})` }),
      ]),
      el("div", { className: "atlas-metric" }, [
        el("dt", { text: "Margen mom=0 y opt.eval()" }),
        el("dd", { className: "atlas-metric-val", text: formatGib(result.gpuPeakMom0Gib) }),
        el("dd", { className: "atlas-metric-note", text: `Con muon_momentum=0 (${result.isSharded2x ? "14 B/p FSDP" : "16,15/24,15 B/p"}) · opt.eval() añade +0,0000 B/p` }),
      ]),
      el("div", { className: "atlas-metric" }, [
        el("dt", { text: "Velocidad y ancho de banda" }),
        el("dd", { className: "atlas-metric-val", text: `${result.hardware.bwGbps} GB/s` }),
        el("dd", { className: "atlas-metric-note", text: stepText }),
      ])
    );
  }

  const receiptEl = document.getElementById("exp-live-receipt");
  if (receiptEl) {
    if (result.hardware.id === "rtx5050-8g") {
      receiptEl.hidden = false;
      receiptEl.replaceChildren(
        el("strong", { text: "Línea base local RTX 5050 (2b3e3102): " }),
        document.createTextNode(
          "6,37 GiB útiles reales tras escritorio y margen 512 MiB. Los 5 núcleos reales F1..F5 corren en 68–504 MiB (D=128..512), mientras 500M/1B/4B en FP32 estricto se ejecutan en Google Cloud RTX PRO 6000 (96/192 GiB) o contingencia B200 (180 GiB)."
        )
      );
    } else if (result.blueprint.liveReceipt) {
      receiptEl.hidden = false;
      receiptEl.replaceChildren(
        el("strong", { text: "Recibo verificado en hardware Blackwell: " }),
        document.createTextNode(result.blueprint.liveReceipt)
      );
    } else {
      receiptEl.hidden = false;
      receiptEl.replaceChildren(
        el("strong", { text: "Certificación de arquitectura: " }),
        document.createTextNode(
          `Parámetros exactos verificados en meta device (0 B CPU) para ${result.family} ${result.scale}. ${result.hardware.shardingLabel}.`
        )
      );
    }
  }
}

// ============================================================================
// 3. Familias F1..F5, Datasets DS1/DS2 y Matriz de Hardware (Existentes + FLIP)
// ============================================================================

function renderFamilySvg(family) {
  const svg = document.getElementById("atlas-family-svg");
  if (!svg) return;
  svg.replaceChildren();

  svg.appendChild(svgEl("title", {}, [`Esquema arquitectónico V15 para ${family.title}`]));
  svg.appendChild(
    svgEl("desc", {}, [
      `Flujo en IEEE FP32 estricto desde DS1/DS2 y denoising causal de 6 etapas, pasando por DatasetEraAdapter, aislamiento FM-8 de 128 cubetas, los cuatro órganos internos de ${family.id}, DualSSABridge y UnifiedHorizonHead.`,
    ])
  );

  const leftBlocks = [
    { y: 22, h: 66, title: "Denoising Causal (6 etapas)", sub1: "Tukey 50 % + Obs-MODWT", sub2: "Joseph Kalman + MA-RMT" },
    { y: 102, h: 66, title: "DatasetEraAdapter", sub1: "EraTag {-1, 0, +1} cerrado", sub2: "NIPE-Era cos 1930/2023 = 0,991" },
    { y: 182, h: 66, title: "Aislamiento FM-8 (#1934)", sub1: "9 cohortes en 128 cubetas", sub2: "0.000e+00 fuga · IEEE FP32" },
  ];
  for (const b of leftBlocks) {
    svg.appendChild(
      svgEl("g", { class: "atlas-node" }, [
        svgEl("rect", { x: 10, y: b.y, width: 196, height: b.h, rx: 3 }),
        svgEl("text", { x: 22, y: b.y + 22, class: "atlas-node-title" }, [b.title]),
        svgEl("text", { x: 22, y: b.y + 41, class: "atlas-node-sub" }, [b.sub1]),
        svgEl("text", { x: 22, y: b.y + 57, class: "atlas-node-sub" }, [b.sub2]),
      ])
    );
  }

  svg.appendChild(
    svgEl("path", {
      class: "atlas-wire",
      d: "M206 55 C230 55 230 135 252 135 M206 135 H252 M206 215 C230 215 230 135 252 135",
    })
  );

  const coreGroup = svgEl("g", { class: "atlas-core" }, [
    svgEl("rect", { x: 252, y: 16, width: 426, height: 238, rx: 3, class: "atlas-core-frame" }),
    svgEl("text", { x: 268, y: 40, class: "atlas-core-heading" }, [
      `${family.id} · Núcleo Canónico (Single-Zero W_out = 0 en paso 0)`,
    ]),
  ]);

  family.organs.forEach((organ, index) => {
    const col = index % 2;
    const row = Math.floor(index / 2);
    const ox = 268 + col * 202;
    const oy = 56 + row * 94;
    const detailLines = wrapSvgLines(organ.detail, 28, 2);
    coreGroup.appendChild(
      svgEl("g", { class: "atlas-organ" }, [
        svgEl("title", {}, [`${organ.code} (${organ.role}): ${organ.detail}`]),
        svgEl("rect", { x: ox, y: oy, width: 190, height: 82, rx: 2 }),
        svgEl("text", { x: ox + 10, y: oy + 20, class: "atlas-organ-code" }, [organ.code]),
        svgEl("text", { x: ox + 10, y: oy + 38, class: "atlas-node-title" }, [wrapSvgLines(organ.role, 24, 1)[0] ?? organ.role]),
        detailLines[0] ? svgEl("text", { x: ox + 10, y: oy + 58, class: "atlas-node-sub" }, [detailLines[0]]) : null,
        detailLines[1] ? svgEl("text", { x: ox + 10, y: oy + 72, class: "atlas-node-sub" }, [detailLines[1]]) : null,
      ])
    );
  });
  svg.appendChild(coreGroup);

  svg.appendChild(
    svgEl("path", {
      class: "atlas-wire",
      d: "M678 135 H714 M832 86 V102 M832 168 V184",
    })
  );

  const rightBlocks = [
    {
      y: 20,
      h: 66,
      cls: "atlas-node",
      title: "DualSSABridge + Wave-3/4",
      sub1: "HW-tSSA + BM-DC-RoPE",
      sub2: "HSR-Norm + IGDLR/TraceHub",
    },
    {
      y: 102,
      h: 66,
      cls: "atlas-node",
      title: "UnifiedHorizonHead",
      sub1: "12H (1m..1y) x 19Q (>8 ULP)",
      sub2: "0-sync 5/5 + CB-EAG",
    },
    {
      y: 184,
      h: 66,
      cls: family.stage4RlEligible ? "atlas-node atlas-node-rl-open" : "atlas-node atlas-node-rl-gated",
      title: family.stage4RlEligible ? "Etapa 4 RL (F5 · Gate Fase 1)" : "Etapa 4 RL: Cerrada (INV-P05)",
      sub1: family.stage4RlEligible ? "BLOCK hasta P0.5..P0.7 (DFL->IQL)" : "Entrena Etapas 1-3 + Conformal",
      sub2: family.stage4RlEligible ? "C++20 WorldStepper 106,48x" : "Solo F5 en registro (IQL post-P0.7)",
    },
  ];

  for (const b of rightBlocks) {
    svg.appendChild(
      svgEl("g", { class: b.cls }, [
        svgEl("rect", { x: 714, y: b.y, width: 236, height: b.h, rx: 3 }),
        svgEl("text", { x: 726, y: b.y + 22, class: "atlas-node-title" }, [b.title]),
        svgEl("text", { x: 726, y: b.y + 41, class: "atlas-node-sub" }, [b.sub1]),
        svgEl("text", { x: 726, y: b.y + 57, class: "atlas-node-sub" }, [b.sub2]),
      ])
    );
  }
}

function renderFamilyPanel({ animate = false } = {}) {
  const family = getFamily(atlasSelection.family);
  syncRadioGroup("atlas-family-tabs", family.id, "data-family");
  renderFamilySvg(family);

  const panel = document.getElementById("atlas-family-panel");
  if (!panel) return;
  const before = animate ? captureFlipRects([panel]) : null;

  const metricsGrid = el(
    "dl",
    { className: "atlas-metrics" },
    family.metrics.map(m =>
      el("div", { className: "atlas-metric" }, [
        el("dt", { text: m.label }),
        el("dd", { className: "atlas-metric-val", text: m.value }),
        el("dd", { className: "atlas-metric-note", text: m.detail }),
      ])
    )
  );

  panel.replaceChildren(
    el("div", { className: "atlas-family-header" }, [
      el("div", {}, [
        el("h3", { className: "atlas-subtitle", text: family.title }),
        el("p", { className: "caption", text: `${family.paradigm} · ${family.stageGateLabel}` }),
      ]),
    ]),
    el("div", { className: "atlas-equation-box" }, [
      el("p", { className: "eyebrow", text: "Ley matemática gobernante (IEEE FP32 / testigos FP64)" }),
      el("p", { className: "atlas-equation mono", text: family.equation }),
      el("p", { className: "caption", text: family.equationNote }),
    ]),
    metricsGrid
  );
  if (before) playFlipSpring(before, [panel], { preset: SPRING_PRESETS.snappy });
}

function renderDatasetSvg(dataset) {
  const svg = document.getElementById("atlas-dataset-svg");
  if (!svg) return;
  svg.replaceChildren();

  svg.appendChild(svgEl("title", {}, [`Línea temporal bitemporal de ${dataset.title}`]));
  svg.appendChild(
    svgEl("desc", {}, [
      `${dataset.span}. Separación estricta en 2024-01-01T00:00:00Z entre Mode A de investigación y Mode B sellado.`,
    ])
  );

  for (const seg of dataset.segments) {
    const maxChars = Math.max(16, Math.floor((seg.w - 16) / 6.6));
    const noteLine = wrapSvgLines(seg.note, maxChars, 1)[0] ?? "";
    const labelLine = wrapSvgLines(seg.label, Math.max(14, Math.floor((seg.w - 16) / 7.2)), 1)[0] ?? seg.label;
    svg.appendChild(
      svgEl("g", { class: `atlas-era ${seg.tone}` }, [
        svgEl("title", {}, [`${seg.label} — ${seg.note}`]),
        svgEl("rect", { x: seg.x, y: 20, width: seg.w, height: 54, rx: 2 }),
        svgEl("text", { x: seg.x + 8, y: 42, class: "atlas-node-title" }, [labelLine]),
        svgEl("text", { x: seg.x + 8, y: 60, class: "atlas-node-sub" }, [noteLine]),
      ])
    );
  }

  svg.appendChild(svgEl("line", { x1: 802, y1: 10, x2: 802, y2: 96, class: "atlas-wall-line" }));
  svg.appendChild(
    svgEl("text", { x: 802, y: 112, "text-anchor": "middle", class: "atlas-wall-label" }, [
      "Muro INV-D01: 2024-01-01T00:00:00Z (Mode B 100 % sellado)",
    ])
  );
  svg.appendChild(
    svgEl("text", { x: 24, y: 112, class: "atlas-node-sub" }, [
      "EraTag tri-estado int8: -1 (ERA_ABSENT histórico) · 0 (STALE_PIT conocido) · +1 (FRESH observado en barra)",
    ])
  );
}

function renderDatasetPanel() {
  const ds = getDataset(atlasSelection.dataset);
  syncRadioGroup("atlas-dataset-tabs", ds.id, "data-dataset");
  renderDatasetSvg(ds);

  const panel = document.getElementById("atlas-dataset-panel");
  if (!panel) return;

  panel.replaceChildren(
    el("div", { className: "atlas-ds-summary" }, [
      el("h3", { className: "atlas-subtitle", text: ds.title }),
      el("p", { className: "caption", text: ds.purpose }),
      el("dl", { className: "facts atlas-facts" }, [
        el("div", {}, [el("dt", { text: "Cobertura y corte" }), el("dd", { className: "mono", text: ds.span })]),
        el("div", {}, [el("dt", { text: "Materialización" }), el("dd", { className: "mono", text: ds.filesCount })]),
        el("div", {}, [el("dt", { text: "Volumen auditado" }), el("dd", { className: "mono", text: ds.sizeGib })]),
        el("div", {}, [el("dt", { text: "Raíz SHA-256" }), el("dd", { className: "mono", text: ds.shaPrefix })]),
      ]),
    ]),
    el(
      "dl",
      { className: "atlas-metrics" },
      ds.highlights.map(h =>
        el("div", { className: "atlas-metric" }, [
          el("dt", { text: h.label }),
          el("dd", { className: "atlas-metric-val", text: h.value }),
          el("dd", { className: "atlas-metric-note", text: h.detail }),
        ])
      )
    )
  );
}

function renderHardwarePanel() {
  const hw = getHardware(atlasSelection.hardware);
  syncRadioGroup("atlas-hw-tabs", hw.id, "data-hw");

  const panel = document.getElementById("atlas-hw-panel");
  if (!panel) return;

  panel.replaceChildren(
    el("div", { className: "atlas-ds-summary" }, [
      el("h3", { className: "atlas-subtitle", text: hw.title }),
      el("dl", { className: "facts atlas-facts" }, [
        el("div", {}, [el("dt", { text: "Arquitectura CPU / SIMD" }), el("dd", { text: hw.cpuArch })]),
        el("div", {}, [el("dt", { text: "Acelerador GPU" }), el("dd", { text: hw.gpuArch })]),
        el("div", {}, [el("dt", { text: "Contrato IEEE-754 (#1934)" }), el("dd", { className: "mono", text: hw.precisionContract })]),
        el("div", {}, [el("dt", { text: "Perfil en repositorio" }), el("dd", { className: "mono", text: hw.configPath })]),
      ]),
    ]),
    el(
      "dl",
      { className: "atlas-metrics" },
      hw.metrics.map(m =>
        el("div", { className: "atlas-metric" }, [
          el("dt", { text: m.label }),
          el("dd", { className: "atlas-metric-val", text: m.value }),
          el("dd", { className: "atlas-metric-note", text: m.detail }),
        ])
      )
    )
  );
}

// ============================================================================
// 4. Tablas Estáticas: Órganos, FM-8 y Recibos Verificados Wave-4 (#3240)
// ============================================================================

function renderStaticTablesOnce() {
  const organsBody = document.getElementById("atlas-organs-tbody");
  if (organsBody && !organsBody.childElementCount) {
    for (const organ of SHARED_ORGANS) {
      organsBody.appendChild(
        el("tr", {}, [
          el("td", { className: "mono", text: organ.name }),
          el("td", { text: organ.role }),
          el("td", { text: organ.guarantee }),
          el("td", { className: "mono small", text: organ.modulePath }),
        ])
      );
    }
  }

  const fm8Body = document.getElementById("atlas-fm8-tbody");
  if (fm8Body && !fm8Body.childElementCount) {
    for (const part of LEGAL_FM8_PARTITIONS) {
      fm8Body.appendChild(
        el("tr", {}, [
          el("td", { className: "num", text: String(part.id) }),
          el("td", { className: "mono", text: part.code }),
          el("td", { text: part.market }),
          el("td", { text: part.instrument }),
        ])
      );
    }
  }

  const exp35Body = document.getElementById("atlas-w4-exp35-tbody");
  if (exp35Body && !exp35Body.childElementCount) {
    for (const row of WAVE4_BENCHMARKS.exp35Summary) {
      exp35Body.appendChild(
        el("tr", {}, [
          el("td", { className: "mono", text: row.family }),
          el("td", { className: "mono", text: `${row.wallBefore} -> ${row.wallAfter}` }),
          el("td", { className: "mono", text: `${row.shockBefore} -> ${row.shockAfter}` }),
          el("td", { className: "num", text: row.ep35Loss }),
          el("td", { className: "mono", text: `${row.vramBefore} -> ${row.vramAfter}` }),
          el("td", { className: "num", text: row.crps }),
          el("td", { className: "num", text: row.rankIc }),
          el("td", { className: "num", text: row.sharpe1x }),
          el("td", { className: "mono small", text: `${row.atenSyncs} · ${row.evalDelta} · ${row.ledger}` }),
        ])
      );
    }
  }

  const scaleBody = document.getElementById("atlas-w4-scale-tbody");
  if (scaleBody && !scaleBody.childElementCount) {
    for (const row of WAVE4_BENCHMARKS.liveScale) {
      scaleBody.appendChild(
        el("tr", {}, [
          el("td", { className: "mono", text: row.stage }),
          el("td", { className: "num", text: row.params }),
          el("td", { className: "mono", text: row.preCool }),
          el("td", { className: "mono", text: row.wsdBema }),
          el("td", { className: "num", text: row.evalDelta }),
          el("td", { className: "mono", text: row.wallCool }),
          el("td", { className: "small", text: row.integrity }),
        ])
      );
    }
  }

  const sftBody = document.getElementById("atlas-w4-sft-tbody");
  if (sftBody && !sftBody.childElementCount) {
    for (const row of WAVE4_BENCHMARKS.sftCalibration) {
      sftBody.appendChild(
        el("tr", {}, [
          el("td", { className: "mono", text: row.family }),
          el("td", { className: "mono", text: `${row.eceRaw} -> ${row.eceCal} (${row.eceDelta})` }),
          el("td", { className: "mono", text: row.picp80 }),
          el("td", { className: "mono", text: row.picp90 }),
          el("td", { className: "num", text: row.latency }),
          el("td", { className: "num", text: row.evalDelta }),
        ])
      );
    }
  }

  const rlBody = document.getElementById("atlas-w4-rl-tbody");
  if (rlBody && !rlBody.childElementCount) {
    for (const row of WAVE4_BENCHMARKS.rlStack) {
      rlBody.appendChild(
        el("tr", {}, [
          el("td", { className: "mono", text: row.component }),
          el("td", { className: "mono", text: row.latency }),
          el("td", { className: "num", text: row.memory }),
          el("td", { text: row.receipt }),
        ])
      );
    }
  }

  const unresolvedList = document.getElementById("atlas-w4-unresolved");
  if (unresolvedList && !unresolvedList.childElementCount) {
    for (const note of WAVE4_BENCHMARKS.unresolvedNotes) {
      unresolvedList.appendChild(el("li", { text: note }));
    }
  }
}

function statusPill(text, tone = "verified") {
  return el("span", { className: `status-pill is-${tone} mono`, text });
}

function renderEvidenceExplorer({ animate = false } = {}) {
  const panel = document.getElementById("atlas-evidence-panel");
  if (!panel) return;
  syncRadioGroup("atlas-evidence-tabs", atlasSelection.evidenceTab, "data-evidence");
  const before = animate ? captureFlipRects([panel]) : null;

  if (atlasSelection.evidenceTab === "waves3b4c") {
    const w = WAVES_3B_TO_4C_RECEIPTS;
    const w5 = WAVES_3J_TO_5E_RECEIPTS;
    const w3jTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Cosecha 20/20 Wave 3J D=128 Top-512 en RTX PRO 6000" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Corrida Wave 3J (D=128 Top-512)" }),
            el("th", { text: "Resultados pareados OFF -> ON verificados" }),
            el("th", { text: "SHA-256" }),
          ]),
        ]),
        el("tbody", {}, w5.wave3jHighlights.map(row =>
          el("tr", {}, [
            el("td", { className: "mono small", text: row.label }),
            el("td", { className: "small", text: row.metric }),
            el("td", { className: "mono small", text: `${row.sha256.slice(0, 12)}…` }),
          ])
        )),
      ]),
    ]);

    const w3gTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Comparativa L//2=2 vs L//2=3 Wave 3G+3H+VolStd" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Variante Wave 3G+3H+VolStd" }),
            el("th", { className: "num", text: "Δ MSE (5/5)" }),
            el("th", { className: "num", text: "Δ CRPS (5/5)" }),
            el("th", { text: "Lectura honesta" }),
            el("th", { text: "SHA-256" }),
          ]),
        ]),
        el("tbody", {}, w5.wave3g3hVolStd.map(row =>
          el("tr", {}, [
            el("td", { className: "mono small", text: row.variant }),
            el("td", { className: "num mono", text: row.mse }),
            el("td", { className: "num mono", text: row.crps }),
            el("td", { className: "small", text: row.note }),
            el("td", { className: "mono small", text: `${row.sha256.slice(0, 12)}…` }),
          ])
        )),
      ]),
    ]);

    const commitsTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Consolidación V15 commits 1A a 2" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Commit" }),
            el("th", { text: "Hash" }),
            el("th", { text: "Contenido promovido" }),
            el("th", { text: "Recibo verificado" }),
          ]),
        ]),
        el("tbody", {}, w.commits.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.id }),
            el("td", { className: "mono", text: row.sha }),
            el("td", { className: "small", text: row.summary }),
            el("td", { className: "mono small", text: row.receipt }),
          ])
        )),
      ]),
    ]);

    const g4Table = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Ocho campañas 5/5 verificadas en RTX PRO 6000" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Campaña (RTX PRO 6000)" }),
            el("th", { text: "Ola y configuración" }),
            el("th", { className: "num", text: "Pared (s)" }),
            el("th", { text: "SM pico / medio" }),
            el("th", { className: "num", text: "VRAM" }),
            el("th", { text: "Hallazgo medido" }),
            el("th", { text: "SHA-256" }),
          ]),
        ]),
        el("tbody", {}, w.g4Campaigns.map(row =>
          el("tr", {}, [
            el("td", { className: "mono small", text: row.tag }),
            el("td", { className: "small", text: `${row.wave} · ${row.config}` }),
            el("td", { className: "num mono", text: row.wallS.toFixed(1).replace(".", ",") }),
            el("td", { className: "mono small", text: row.smPeakMean }),
            el("td", { className: "num mono", text: `${row.vramMib.toLocaleString("es-ES")} MiB` }),
            el("td", { className: "small", text: row.headline }),
            el("td", { className: "mono small", text: `${row.sha256.slice(0, 12)}…` }),
          ])
        )),
      ]),
    ]);

    const w3fTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Ola 3F Top-1024 ep12 pareada antes y después" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Familia" }),
            el("th", { className: "num", text: "Δ MSE" }),
            el("th", { text: "RankIC (Antes -> Después)" }),
            el("th", { text: "Sharpe (Antes -> Después)" }),
            el("th", { text: "FP ECE_lo (Antes -> Después)" }),
            el("th", { className: "num", text: "Δ CRPS" }),
          ]),
        ]),
        el("tbody", {}, w.wave3fTop1024.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.family }),
            el("td", { className: "num mono", text: row.mse }),
            el("td", { className: "mono small", text: row.rankIc }),
            el("td", { className: "mono small", text: row.sharpe }),
            el("td", { className: "mono small", text: row.eceLo }),
            el("td", { className: "num mono", text: row.crps }),
          ])
        )),
      ]),
    ]);

    const w4cTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Ola 4C RL C++20 0-femto real-OOS US" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Familia" }),
            el("th", { className: "num", text: "Sharpe 2x antes" }),
            el("th", { className: "num", text: "Sharpe 2x tras RL" }),
            el("th", { text: "Caída máxima" }),
            el("th", { className: "num", text: "Rotación" }),
            el("th", { className: "num", text: "PBO" }),
            el("th", { text: "Puerta 11+1" }),
          ]),
        ]),
        el("tbody", {}, w.wave4cRealOos.families.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.family }),
            el("td", { className: "num mono", text: row.before2x }),
            el("td", { className: "num mono", text: row.after2x }),
            el("td", { className: "mono small", text: row.maxDd }),
            el("td", { className: "num mono", text: row.turnover }),
            el("td", { className: "num mono", text: row.pbo }),
            el("td", {}, [statusPill(row.gate, "pending")]),
          ])
        )),
      ]),
    ]);

    const pendingList = el("ul", { className: "plain-list caption" }, [
      ...w.pending.map(p => el("li", {}, [statusPill(p.status, "pending"), " ", p.item])),
      el("li", {}, [statusPill("MODE B SELLADO", "sealed"), " Periodo 2024+ con 0 lecturas en todas las campañas."]),
    ]);

    panel.replaceChildren(
      el("div", { className: "evidence-head" }, [
        el("h3", { className: "atlas-subtitle", text: `Commit #5 (${w5.commitSha}) · ${w5.dualCertifiedModulesTotal} módulos 2/2 · ${w5.makeCheckPassed.toLocaleString("es-ES")} pruebas (${w5.makeCheckFailed} fallos)` }),
        statusPill(`CTest ${w5.ctestSuites}/6 · 0 CVEs`, "verified"),
      ]),
      el("p", { className: "caption", text: `Rama ${w5.branch}: ${w5.importableModules} módulos importables, ${w5.tritonZeroFtzModules}/18 Triton cero-.ftz (SIGReg sm_120 ${w5.siliconTritonSm120.sigregMaxErrFp64}, 0 B derrames), Wave 4F R3 (${w5.wave4fR3.mutantsKilled} mutantes, ${w5.wave4fR3.firewallBlocked} cortafuegos, ${w5.wave4fR3.whiteNoiseSeedsZeroTurnover} ruido blanco 0,0), .v15b ${w5.scaleGuard2xPro6000.v15bOpenSecUs15300}s y arquitectura 2× RTX PRO 6000 <= ${w5.scaleGuard2xPro6000.budgetCapEur} EUR (7B en ${w5.scaleGuard2xPro6000.fit7bRangeGibPerGpu}; Spot ${w5.scaleGuard2xPro6000.spotMaxHours}h / Standard ${w5.scaleGuard2xPro6000.standardMaxHours}h).` }),
      el("h3", { className: "h3 atlas-subhead", text: `Cosecha completa ${w5.wave3jD128Top512Completed} Wave 3J (D=128 Top-512, US y China real) en RTX PRO 6000` }),
      w3jTable,
      el("h3", { className: "h3 atlas-subhead", text: "Ambas campañas 5/5 Wave 3G + 3H + Wave 3E VolStd (L//2 = 2 vs. L//2 = 3 · advertencias honestas)" }),
      w3gTable,
      el("h3", { className: "h3 atlas-subhead", text: `Base consolidada previa (${w.consolidationCommit} · ${w.dualCertifiedModules} módulos · CTest ${w.ctestSuites.length}/6)` }),
      commitsTable,
      el("h3", { className: "h3 atlas-subhead", text: "Ocho campañas 5/5 iniciales en RTX PRO 6000 sm_120 (Olas 3C, 3D y 3F)" }),
      g4Table,
      el("h3", { className: "h3 atlas-subhead", text: "Ola 3F Top-1024 (12 épocas, pareado): avance 5/5 en primer paso y diagnóstico del CRPS" }),
      w3fTable,
      el("h3", { className: "h3 atlas-subhead", text: `Ola 4C RL C++20 real-OOS (${w.wave4cRealOos.domain} · ${w.wave4cRealOos.assets}×${w.wave4cRealOos.sessions} · ${w.wave4cRealOos.maxResidualFemto} femto · SHA ${w.wave4cRealOos.reportSha256.slice(0, 12)}…)` }),
      w4cTable,
      el("h3", { className: "h3 atlas-subhead", text: "Trabajo pendiente y sellos permanentes (cero cifras proyectadas)" }),
      pendingList
    );
  } else if (atlasSelection.evidenceTab === "phase2a") {
    const r1 = PHASE2A_RUN1_RECEIPTS;
    const incTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Los 8 incumbentes Fase 2A Run 1 DEV y CONF" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Incumbente (US Mode A)" }),
            el("th", { className: "num", text: "DEV SR 1x/2x" }),
            el("th", { className: "num", text: "CONF SR 1x" }),
            el("th", { className: "num", text: "CONF SR 2x" }),
            el("th", { className: "num", text: "CONF Ann 1x" }),
            el("th", { className: "num", text: "MaxDD" }),
            el("th", { className: "num", text: "TO/d" }),
            el("th", { text: "C++20 0f" }),
          ]),
        ]),
        el("tbody", {}, r1.incumbents.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.name }),
            el("td", { className: "num mono small", text: row.devSr }),
            el("td", { className: "num mono", text: row.confSr1x }),
            el("td", { className: "num mono", text: row.confSr2x }),
            el("td", { className: "num mono", text: row.confAnn1x }),
            el("td", { className: "num mono", text: row.confDd }),
            el("td", { className: "num mono", text: row.confTo }),
            el("td", {}, [statusPill(row.cpp0f, row.tone)]),
          ])
        )),
      ]),
    ]);

    const runsTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Las 12 corridas neuronales F1 y F3 de Fase 2A Run 1" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Corrida (F1/F3 · TA/TB/TC)" }),
            el("th", { className: "num", text: "DEV SR 1x/2x" }),
            el("th", { className: "num", text: "CONF SR 1x" }),
            el("th", { className: "num", text: "CONF SR 2x" }),
            el("th", { className: "num", text: "MaxDD" }),
            el("th", { className: "num", text: "ECE" }),
            el("th", { className: "num", text: "RankIC" }),
            el("th", { className: "num", text: "TO/d" }),
            el("th", { text: "Diagnóstico" }),
          ]),
        ]),
        el("tbody", {}, r1.neuralRuns.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.runId }),
            el("td", { className: "num mono small", text: row.devSr }),
            el("td", { className: "num mono", text: row.confSr1x }),
            el("td", { className: "num mono", text: row.confSr2x }),
            el("td", { className: "num mono", text: row.confDd }),
            el("td", { className: "num mono", text: row.confEce }),
            el("td", { className: "num mono", text: row.confIc }),
            el("td", { className: "num mono", text: row.confTo }),
            el("td", {}, [statusPill(row.note, row.tone)]),
          ])
        )),
      ]),
    ]);

    const astra3 = r1.astraReview3;
    const astra3Table = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Veredictos GPT-6.3 Astra Max Review #3" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Decisión de puerta (ASTRA-REVIEW-03)" }),
            el("th", { text: "Veredicto independiente" }),
          ]),
        ]),
        el("tbody", {}, astra3.verdicts.map(v =>
          el("tr", {}, [
            el("td", { text: v.scope }),
            el("td", {}, [statusPill(v.verdict, v.tone)]),
          ])
        )),
      ]),
    ]);

    panel.replaceChildren(
      el("div", { className: "evidence-head" }, [
        el("h3", { className: "atlas-subtitle", text: `Fase 2A Run 1 COMPLETADO (F1 + F3 · ${r1.wallClock} · ${r1.peakVramMib.toFixed(1).replace(".", ",")} MiB) · Astra #3 Fase 1 CLEAR · Run 2 EN CURSO` }),
        statusPill(r1.gate4Badge, "pending"),
      ]),
      el("p", { className: "caption", text: `${r1.splitSummary} ${r1.invariantsSummary}` }),
      el("p", { className: "caption", text: r1.diagnosis }),
      el("div", { className: "evidence-head atlas-subhead" }, [
        el("h3", { className: "h3", text: `GPT-6.3 Astra Max Review #3 (thread ${astra3.threadId.slice(0, 13)}… · ${astra3.reasoningTokens.toLocaleString("es-ES")} tokens razonamiento)` }),
        statusPill(`Fase 1 ${astra3.phase1FormalClosure} (${astra3.c1C8Disposition})`, "verified"),
      ]),
      el("p", { className: "caption", text: `${astra3.duration}. Cuatro reparaciones obligatorias del evaluador antes de lanzar Run 2 restringido (P0 F1/F3 -> F2 TA -> F5 TA):` }),
      astra3Table,
      el("ul", { className: "plain-list caption atlas-unresolved-list" }, astra3.evaluatorRepairs.map(item => el("li", { text: item }))),
      el("h3", { className: "h3 atlas-subhead", text: "8 Incumbentes No Triviales (DEV 2018–2020 y LOCKED CONFIRM 2021–2023)" }),
      incTable,
      el("h3", { className: "h3 atlas-subhead", text: "12 Corridas Neuronales F1 y F3 (TA SFT · TB SSL->SFT · TC Offline IQL)" }),
      runsTable
    );
  } else if (atlasSelection.evidenceTab === "phase1") {
    const expATable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Puerta GPU Experimento A en RTX 5050" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Puerta Exp A" }),
            el("th", { text: "Requisito de falsación" }),
            el("th", { text: "Recibo medido en RTX 5050 (ceddf98f)" }),
            el("th", { text: "Estado" }),
          ]),
        ]),
        el("tbody", {}, PHASE1_CLOSURE_RECEIPTS.expAGates.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.gate }),
            el("td", { className: "small", text: row.requirement }),
            el("td", { className: "mono small", text: row.measurement }),
            el("td", {}, [statusPill(row.status, row.tone)]),
          ])
        )),
      ]),
    ]);

    const baTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Comparativa ANTES frente a DESPUÉS Fase 1" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Componente / Puerta" }),
            el("th", { text: "ANTES (Fase 0 · 2b3e3102)" }),
            el("th", { text: "DESPUÉS (Fase 1 · ceddf98f)" }),
            el("th", { text: "Mejora / Estado" }),
          ]),
        ]),
        el("tbody", {}, PHASE1_CLOSURE_RECEIPTS.beforeAfterBenchmarks.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.component }),
            el("td", { className: "mono small", text: row.before }),
            el("td", { className: "mono small", text: row.after }),
            el("td", {}, [statusPill(row.delta, row.tone)]),
          ])
        )),
      ]),
    ]);

    const expB = PHASE1_CLOSURE_RECEIPTS.expBResults;
    const expBTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Tabla completa Experimento B US Mode A 2010-2017" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Estrategia (US 2015–2017 · 755 ses.)" }),
            el("th", { className: "num", text: "Neto 1x" }),
            el("th", { className: "num", text: "Neto 2x" }),
            el("th", { className: "num", text: "Sharpe 1x" }),
            el("th", { className: "num", text: "MaxDD 1x" }),
            el("th", { className: "num", text: "RankIC" }),
            el("th", { className: "num", text: "Rotación" }),
            el("th", { text: "Diagnóstico" }),
          ]),
        ]),
        el("tbody", {}, expB.strategies.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.strategy }),
            el("td", { className: "num mono", text: row.net1x }),
            el("td", { className: "num mono", text: row.net2x }),
            el("td", { className: "num mono", text: row.sharpe1x }),
            el("td", { className: "num mono", text: row.maxDd1x }),
            el("td", { className: "num mono", text: row.rankIc }),
            el("td", { className: "num mono", text: row.turnover }),
            el("td", {}, [statusPill(row.note, row.tone)]),
          ])
        )),
      ]),
    ]);

    const astra2 = PHASE1_CLOSURE_RECEIPTS.astraReview2;
    const astraTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Veredictos GPT-6.3 Astra Max Review #2" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Decisión de puerta (ASTRA-REVIEW-02)" }),
            el("th", { text: "Veredicto independiente" }),
          ]),
        ]),
        el("tbody", {}, astra2.verdicts.map(v =>
          el("tr", {}, [
            el("td", { text: v.scope }),
            el("td", {}, [statusPill(v.verdict, v.tone)]),
          ])
        )),
      ]),
    ]);

    panel.replaceChildren(
      el("div", { className: "evidence-head" }, [
        el("h3", { className: "atlas-subtitle", text: `Fase 1 (${PHASE1_CLOSURE_RECEIPTS.commit} · ${PHASE1_CLOSURE_RECEIPTS.date}): 6 pistas, ${PHASE1_CLOSURE_RECEIPTS.subtleBugsClosed} bugs cerrados, ${PHASE1_CLOSURE_RECEIPTS.mutationKills}/${PHASE1_CLOSURE_RECEIPTS.mutationTotal} mutantes` }),
        statusPill(PHASE1_CLOSURE_RECEIPTS.verdictBadge, "pending"),
      ]),
      el("p", { className: "caption", text: `${PHASE1_CLOSURE_RECEIPTS.gpu}. Exp A 5/5 PASS (154,39 s, pico 0,382 GiB), make test-cuda 221/221, native 4/4, so2_check 0 violaciones y 131 cubins sm_120a con 0 PTX .ftz.` }),
      expATable,
      el("h3", { className: "h3 atlas-subhead", text: "Comparativa ANTES (Fase 0 · 2b3e3102) -> DESPUÉS (Fase 1 · ceddf98f)" }),
      baTable,
      el("div", { className: "evidence-head atlas-subhead" }, [
        el("h3", { className: "h3", text: "Experimento B Canónico (C7 · US Mode A 2010–2017 · H_O2O · 64 PIT)" }),
        statusPill(expB.verdict, "contaminated"),
      ]),
      el("p", { className: "caption", text: `${expB.runtime}. ${expB.diagnosis}` }),
      expBTable,
      el("div", { className: "evidence-head atlas-subhead" }, [
        el("h3", { className: "h3", text: `GPT-6.3 Astra Max Review #2 (thread ${astra2.threadId.slice(0, 13)}… · ${astra2.reasoningTokens.toLocaleString("es-ES")} tokens razonamiento)` }),
        statusPill(astra2.duration, "pending"),
      ]),
      astraTable,
      el("ul", { className: "plain-list caption atlas-unresolved-list" }, astra2.keyObjections.map(item => el("li", { text: item }))),
      el("div", { className: "evidence-head atlas-subhead" }, [
        el("h3", { className: "h3", text: `Ola 2 (${WAVE2_SILICON_RECEIPTS.commit} · RTX 5050): ${WAVE2_SILICON_RECEIPTS.gpuSuite}` }),
        statusPill(WAVE2_SILICON_RECEIPTS.phase2ATrainingBadge, "pending"),
      ]),
      el("p", { className: "caption", text: `${WAVE2_SILICON_RECEIPTS.astraC1C8}. ${WAVE2_SILICON_RECEIPTS.cubinsAudit}. ${WAVE2_SILICON_RECEIPTS.transferPackage}` }),
      el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Comparativa a tres bandas Fase 0, Fase 1 y Ola 2 en RTX 5050" }, [
        el("table", {}, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Componente en silicio RTX 5050" }),
              el("th", { className: "num", text: "F0 (2b3e3102)" }),
              el("th", { className: "num", text: "F1 (ceddf98f)" }),
              el("th", { className: "num", text: "Ola 2 (1d7483dc)" }),
              el("th", { text: "VRAM (F0 -> F1 -> O2)" }),
              el("th", { text: "Syncs" }),
              el("th", { text: "Mejora" }),
            ]),
          ]),
          el("tbody", {}, WAVE2_SILICON_RECEIPTS.threeWayPerf.map(row =>
            el("tr", {}, [
              el("td", { className: "mono", text: row.component }),
              el("td", { className: "num mono", text: row.ph0 }),
              el("td", { className: "num mono", text: row.ph1 }),
              el("td", { className: "num mono", text: row.w2 }),
              el("td", { className: "mono small", text: row.alloc }),
              el("td", { className: "mono", text: row.syncs }),
              el("td", {}, [statusPill(row.speedup, row.tone)]),
            ])
          )),
        ]),
      ]),
      el("div", { className: "evidence-head atlas-subhead" }, [
        el("h3", { className: "h3", text: "Descubrimiento Exp B2: Titulares DFL Conscientes de Costes & C++20 0-Femto" }),
        statusPill("18/18 C++20 0-femto · Offline IQL READY", "verified"),
      ]),
      el("p", { className: "caption", text: WAVE2_SILICON_RECEIPTS.expB2Summary }),
      el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Tabla Exp B2 titulares conscientes de costes y C++20 WorldStepperV3SoA" }, [
        el("table", {}, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Estrategia (US 2015–2017)" }),
              el("th", { className: "num", text: "45M 1x" }),
              el("th", { className: "num", text: "45M 2x" }),
              el("th", { className: "num", text: "SR 1x" }),
              el("th", { className: "num", text: "Rotación" }),
              el("th", { className: "num", text: "C++20 SoA 1x" }),
              el("th", { className: "num", text: "C++20 SoA 2x" }),
              el("th", { text: "Lectura" }),
            ]),
          ]),
          el("tbody", {}, WAVE2_SILICON_RECEIPTS.expB2Incumbents.map(row =>
            el("tr", {}, [
              el("td", { className: "mono", text: row.strategy }),
              el("td", { className: "num mono", text: row.m45_1x }),
              el("td", { className: "num mono", text: row.m45_2x }),
              el("td", { className: "num mono", text: row.sr1x }),
              el("td", { className: "num mono", text: row.turnover }),
              el("td", { className: "num mono", text: row.cpp1x }),
              el("td", { className: "num mono", text: row.cpp2x }),
              el("td", {}, [statusPill(row.note, row.tone)]),
            ])
          )),
        ]),
      ])
    );
  } else if (atlasSelection.evidenceTab === "metrics45") {
    const metricsTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Desglose de las 45 métricas canónicas" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Bloque (31 + 8 + 6 = 45)" }),
            el("th", { className: "num", text: "N" }),
            el("th", { text: "Alcance y métricas principales" }),
            el("th", { text: "Estado Mode A" }),
            el("th", { text: "Campañas DS1/DS2 · Mode B" }),
          ]),
        ]),
        el("tbody", {}, CANONICAL_45_METRICS_GROUPS.map(g =>
          el("tr", {}, [
            el("td", { className: "mono", text: g.group }),
            el("td", { className: "num mono", text: String(g.count) }),
            el("td", {}, [
              el("div", { text: g.scope }),
              el("div", { className: "caption mono", text: g.examples }),
            ]),
            el("td", {}, [statusPill(g.modeAStatus, "verified")]),
            el("td", {}, [statusPill(g.fullCampaignStatus, g.fullCampaignStatus.startsWith("SEALED") ? "sealed" : "pending")]),
          ])
        )),
      ]),
    ]);

    const protoTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Los 9 protocolos de robustez" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "ID" }),
            el("th", { text: "Protocolo de validación y robustez" }),
            el("th", { text: "Regla científica verificada" }),
            el("th", { text: "Estado" }),
          ]),
        ]),
        el("tbody", {}, ROBUSTNESS_9_PROTOCOLS.map(p => {
          const tone = p.status === "VERIFIED" ? "verified" : p.status === "SELLADO" ? "sealed" : "pending";
          return el("tr", {}, [
            el("td", { className: "mono", text: p.id }),
            el("td", { text: p.name }),
            el("td", { className: "small", text: p.rule }),
            el("td", {}, [statusPill(p.status, tone)]),
          ]);
        })),
      ]),
    ]);

    panel.replaceChildren(
      el("h3", { className: "atlas-subtitle", text: "Reconciliación exacta 45/45 métricas diagnósticas y 9 protocolos de robustez" }),
      el("p", { className: "caption", text: "Fuente única: V15Canonical45MetricsEngine (metrics_45_autosize_audit.py). Jamás se usan 45 métricas como 45 intentos para escoger un ganador." }),
      metricsTable,
      el("h3", { className: "h3 atlas-subhead", text: "Los 9 protocolos de validación estadística, costes y sello causal" }),
      protoTable
    );
  } else if (atlasSelection.evidenceTab === "sota") {
    const sotaTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Comparativa SOTA internacional y contaminación Mode B" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Referencia SOTA" }),
            el("th", { text: "Ventana de datos primaria" }),
            el("th", { text: "Comparabilidad Mode A/B" }),
            el("th", { text: "Cifras primarias auditadas y advertencias" }),
          ]),
        ]),
        el("tbody", {}, EXTERNAL_SOTA_BASELINES.map(row =>
          el("tr", {}, [
            el("td", {}, [
              el("strong", { text: row.paper }),
              el("div", { className: "caption mono", text: row.ref }),
            ]),
            el("td", { className: "mono small", text: row.window }),
            el("td", {}, [statusPill(row.comparability, row.tone)]),
            el("td", { className: "small", text: row.receipt }),
          ])
        )),
      ]),
    ]);

    panel.replaceChildren(
      el("h3", { className: "atlas-subtitle", text: "Registro SOTA internacional verificado (2023–2026) frente a nuestro sello Mode B (2024+)" }),
      el("p", { className: "caption", text: "Todas las cifras provienen de las tablas primarias de arXiv/actas. Los modelos preentrenados sobre 2024+ (como Kronos) quedan marcados explícitamente como contaminados para Mode B." }),
      sotaTable
    );
  } else {
    const famTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Línea base Fase 0 F1 a F5 en RTX 5050" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Familia" }),
            el("th", { className: "num", text: "Parámetros" }),
            el("th", { className: "num", text: "Pared p50" }),
            el("th", { className: "num", text: "Caudal" }),
            el("th", { text: "Alloc / Res" }),
            el("th", { className: "num", text: "Syncs" }),
            el("th", { text: "Gradientes memoria/núcleo" }),
          ]),
        ]),
        el("tbody", {}, PHASE0_RTX5050_BASELINE.sequentialFamilies.map(row =>
          el("tr", {}, [
            el("td", {}, [el("strong", { className: "mono", text: row.family }), el("div", { className: "caption mono", text: row.model })]),
            el("td", { className: "num mono", text: row.params }),
            el("td", { className: "num mono", text: row.p50Ms }),
            el("td", { className: "num mono", text: row.throughput }),
            el("td", { className: "mono", text: row.allocResMib }),
            el("td", { className: "num mono", text: row.syncs }),
            el("td", { className: "small mono", text: row.liveGrads }),
          ])
        )),
      ]),
    ]);

    const microTable = el("div", { className: "table-scroll atlas-table-wrap", tabindex: "0", role: "region", "aria-label": "Micro-benchmarks y auditoría PTX/SASS en RTX 5050" }, [
      el("table", {}, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Componente / Auditoría Fase 0" }),
            el("th", { text: "Denominador ANTES (2b3e3102)" }),
            el("th", { text: "Medición observada en silicio sm_120a" }),
            el("th", { text: "Hallazgo / Acción Fase 1" }),
          ]),
        ]),
        el("tbody", {}, PHASE0_RTX5050_BASELINE.microBenchmarks.map(row =>
          el("tr", {}, [
            el("td", { className: "mono", text: row.component }),
            el("td", { className: "mono small", text: row.baseline }),
            el("td", { className: "mono small", text: row.fastPath }),
            el("td", { className: "small", text: row.delta }),
          ])
        )),
      ]),
    ]);

    panel.replaceChildren(
      el("div", { className: "evidence-head" }, [
        el("h3", { className: "atlas-subtitle", text: `Línea base física Fase 0 (${PHASE0_RTX5050_BASELINE.commit} · ${PHASE0_RTX5050_BASELINE.date})` }),
        statusPill(PHASE0_RTX5050_BASELINE.gateVerdict, "pending"),
      ]),
      el("p", { className: "caption", text: `${PHASE0_RTX5050_BASELINE.gpu}. Medición secuencial T=8 step_matured (N=64, D=128, 512 muestras, warmup=5, repeats=20) + auditoría cuobjdump de 134 cubins.` }),
      famTable,
      el("h3", { className: "h3 atlas-subhead", text: "Motores, núcleos rápidos y auditoría hardware PTX/SASS (134 cubins sm_120a)" }),
      microTable
    );
  }
  if (before) playFlipSpring(before, [panel], { preset: SPRING_PRESETS.snappy });
}

export function bindMethodAtlas() {
  if (atlasSelection.bound) return;
  atlasSelection.bound = true;

  bindRadioGroup("atlas-family-tabs", "data-family", nextId => {
    atlasSelection.family = getFamily(nextId).id;
    renderFamilyPanel({ animate: true });
  });
  bindRadioGroup("atlas-dataset-tabs", "data-dataset", nextId => {
    atlasSelection.dataset = getDataset(nextId).id;
    renderDatasetPanel();
  });
  bindRadioGroup("atlas-hw-tabs", "data-hw", nextId => {
    atlasSelection.hardware = getHardware(nextId).id;
    renderHardwarePanel();
  });
  bindRadioGroup("atlas-evidence-tabs", "data-evidence", nextTab => {
    atlasSelection.evidenceTab = ["waves3b4c", "phase2a", "phase1", "phase0", "metrics45", "sota"].includes(nextTab) ? nextTab : "waves3b4c";
    renderEvidenceExplorer({ animate: true });
  });

  // Controles del Explorador Blackwell 500M / 1B / 4B
  bindRadioGroup("explorer-scale-tabs", "data-scale", nextScale => {
    atlasSelection.explorer.scale = BLACKWELL_SCALES.some(s => s.id === nextScale) ? nextScale : "4B";
    renderBlackwellExplorer();
  });
  bindRadioGroup("explorer-family-tabs", "data-exp-family", nextFam => {
    atlasSelection.explorer.family = getFamily(nextFam).id;
    renderBlackwellExplorer();
  });
  bindRadioGroup("explorer-hw-tabs", "data-exp-hw", nextHw => {
    atlasSelection.explorer.hardware = BLACKWELL_HARDWARE.some(h => h.id === nextHw) ? nextHw : "rtx6000-1x";
    renderBlackwellExplorer();
  });
  bindRadioGroup("explorer-mode-tabs", "data-exp-mode", nextMode => {
    atlasSelection.explorer.mode = BLACKWELL_MODES.some(m => m.id === nextMode) ? nextMode : "discrete_offload_20b";
    renderBlackwellExplorer();
  });

  renderStaticTablesOnce();
  renderV15StackSvg();
  renderV15StackDetail();
  renderBlackwellExplorer({ immediate: true });
  renderFamilyPanel();
  renderDatasetPanel();
  renderHardwarePanel();
  renderEvidenceExplorer();
}

export function renderMethod() {
  bindMethodAtlas();
  renderStaticTablesOnce();
  renderV15StackSvg();
  renderV15StackDetail();
  renderBlackwellExplorer({ immediate: true });
  renderFamilyPanel();
  renderDatasetPanel();
  renderHardwarePanel();
  renderEvidenceExplorer();
}

export { SCIENTIFIC_STATUS, CANONICAL_FAMILIES, BITEMPORAL_DATASETS, HARDWARE_MATRIX };

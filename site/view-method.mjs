// Vista de Método y Atlas Arquitectónico de MARS-TITAN V15.
// Conserva intacto el recorrido animado del esquema causal (#flow-diagram / playFlow)
// y renderiza de forma interactiva las 5 familias canónicas (F1..F5), los 2 datasets
// bitemporales (DS1 y DS2) y la matriz de hardware bare-metal sin estilos inline (CSP 'self').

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
} from "./atlas.mjs";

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
  bound: false,
};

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

  // Bloques de entrada compartidos (izquierda)
  const leftBlocks = [
    { y: 22, h: 66, title: "Denoising Causal (6 etapas)", sub1: "Tukey 50 % + Obs-MODWT", sub2: "Joseph Kalman + MA-RMT" },
    { y: 102, h: 66, title: "DatasetEraAdapter", sub1: "EraTag {-1, 0, +1} cerrado", sub2: "NIPE-Era cos 1930/2023 = 0,991" },
    { y: 182, h: 66, title: "Aislamiento FM-8 (#1934)", sub1: "9 cohortes en 128 cubetas", sub2: "0.000e+00 fuga · IEEE FP32" },
  ];
  for (const b of leftBlocks) {
    const g = svgEl("g", { class: "atlas-node" }, [
      svgEl("rect", { x: 10, y: b.y, width: 196, height: b.h, rx: 3 }),
      svgEl("text", { x: 22, y: b.y + 22, class: "atlas-node-title" }, [b.title]),
      svgEl("text", { x: 22, y: b.y + 41, class: "atlas-node-sub" }, [b.sub1]),
      svgEl("text", { x: 22, y: b.y + 57, class: "atlas-node-sub" }, [b.sub2]),
    ]);
    svg.appendChild(g);
  }

  // Conectores entrada -> núcleo de familia
  svg.appendChild(
    svgEl("path", {
      class: "atlas-wire",
      d: "M206 55 C230 55 230 135 252 135 M206 135 H252 M206 215 C230 215 230 135 252 135",
    })
  );

  // Contenedor central de la familia seleccionada (4 órganos 2x2)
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
    coreGroup.appendChild(
      svgEl("g", { class: "atlas-organ" }, [
        svgEl("rect", { x: ox, y: oy, width: 190, height: 82, rx: 2 }),
        svgEl("text", { x: ox + 10, y: oy + 21, class: "atlas-organ-code" }, [organ.code]),
        svgEl("text", { x: ox + 10, y: oy + 40, class: "atlas-node-title" }, [organ.role]),
        svgEl("text", { x: ox + 10, y: oy + 60, class: "atlas-node-sub" }, [organ.detail.slice(0, 34)]),
        organ.detail.length > 34
          ? svgEl("text", { x: ox + 10, y: oy + 74, class: "atlas-node-sub" }, [organ.detail.slice(34, 70)])
          : null,
      ])
    );
  });
  svg.appendChild(coreGroup);

  // Conectores núcleo -> salida compartida
  svg.appendChild(
    svgEl("path", {
      class: "atlas-wire",
      d: "M678 135 H714 M832 86 V102 M832 168 V184",
    })
  );

  // Columna derecha: DualSSABridge -> UnifiedHorizonHead -> Etapa 4 Gate
  const rightBlocks = [
    {
      y: 20,
      h: 66,
      cls: "atlas-node",
      title: "DualSSABridge + Wave-3",
      sub1: "HW-tSSA + BM-DC-RoPE",
      sub2: "HSR-Norm + ConicGLU",
    },
    {
      y: 102,
      h: 66,
      cls: "atlas-node",
      title: "UnifiedHorizonHead",
      sub1: "12H (1m..1y) x 19Q (>8 ULP)",
      sub2: "SN-TeleLoss + CB-EAG",
    },
    {
      y: 184,
      h: 66,
      cls: family.stage4RlEligible ? "atlas-node atlas-node-rl-open" : "atlas-node atlas-node-rl-gated",
      title: family.stage4RlEligible ? "Etapa 4 RL: HABILITADA (F5)" : "Etapa 4 RL: Cerrada (INV-P05)",
      sub1: family.stage4RlEligible ? "TC-LOO-GRPO + CI-KNE-League" : "Entrena Etapas 1-3 + Conformal",
      sub2: family.stage4RlEligible ? "MC-ReSTEM + DR-SCRC (39,6 %)" : "Solo F5 entra en auto-juego RL",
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

function renderFamilyPanel() {
  const family = getFamily(atlasSelection.family);
  syncRadioGroup("atlas-family-tabs", family.id, "data-family");
  renderFamilySvg(family);

  const panel = document.getElementById("atlas-family-panel");
  if (!panel) return;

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
    svg.appendChild(
      svgEl("g", { class: `atlas-era ${seg.tone}` }, [
        svgEl("rect", { x: seg.x, y: 20, width: seg.w, height: 54, rx: 2 }),
        svgEl("text", { x: seg.x + 8, y: 42, class: "atlas-node-title" }, [seg.label]),
        svgEl("text", { x: seg.x + 8, y: 60, class: "atlas-node-sub" }, [seg.note.slice(0, Math.max(18, Math.floor(seg.w / 6.2)))]),
      ])
    );
  }

  // Muro duro Mode A / Mode B en x = 802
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
}

export function bindMethodAtlas() {
  if (atlasSelection.bound) return;
  atlasSelection.bound = true;

  bindRadioGroup("atlas-family-tabs", "data-family", nextId => {
    atlasSelection.family = getFamily(nextId).id;
    renderFamilyPanel();
  });
  bindRadioGroup("atlas-dataset-tabs", "data-dataset", nextId => {
    atlasSelection.dataset = getDataset(nextId).id;
    renderDatasetPanel();
  });
  bindRadioGroup("atlas-hw-tabs", "data-hw", nextId => {
    atlasSelection.hardware = getHardware(nextId).id;
    renderHardwarePanel();
  });

  renderStaticTablesOnce();
  renderFamilyPanel();
  renderDatasetPanel();
  renderHardwarePanel();
}

export function renderMethod() {
  bindMethodAtlas();
  renderStaticTablesOnce();
  renderFamilyPanel();
  renderDatasetPanel();
  renderHardwarePanel();
}

export { SCIENTIFIC_STATUS, CANONICAL_FAMILIES, BITEMPORAL_DATASETS, HARDWARE_MATRIX };

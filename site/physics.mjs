// Motor de física de interfaz, manipulación directa y continuidad espacial (FLIP)
// para MARS-TITAN V15. 100 % Vanilla ES Modules, sin dependencias externas,
// compatible con CSP estricta (`style-src 'self'` mediante CSSOM `transform`),
// `prefers-reduced-motion: reduce` y pruebas unitarias puras en Node.js.

export const SPRING_PRESETS = Object.freeze({
  snappy: Object.freeze({ stiffness: 440, damping: 34, mass: 1, precision: 0.35, velocityPrecision: 0.5 }),
  fluid: Object.freeze({ stiffness: 300, damping: 28, mass: 1, precision: 0.3, velocityPrecision: 0.4 }),
  tactile: Object.freeze({ stiffness: 360, damping: 25, mass: 1, precision: 0.25, velocityPrecision: 0.35 }),
  meter: Object.freeze({ stiffness: 260, damping: 26, mass: 1, precision: 0.0008, velocityPrecision: 0.002 }),
});

const MAX_FRAME_DT = 0.032;
const SUBSTEP_DT = 0.004;

export function prefersReducedMotion() {
  if (typeof globalThis.matchMedia !== "function") return false;
  try {
    return globalThis.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

/**
 * Integrador sub-paso semi-implícito de Euler para un oscilador armónico amortiguado:
 *   a = (-k * (x - target) - c * v) / m
 * Mantiene estabilidad numérica en saltos de fotograma (hasta 32 ms) y preserva la
 * velocidad en interrupciones al vuelo.
 */
export function stepSpring(state, target, dtSeconds, config = SPRING_PRESETS.fluid) {
  const stiffness = config.stiffness ?? 300;
  const damping = config.damping ?? 28;
  const mass = config.mass ?? 1;
  const precision = config.precision ?? 0.3;
  const velocityPrecision = config.velocityPrecision ?? 0.4;

  let x = Number.isFinite(state.x) ? state.x : target;
  let v = Number.isFinite(state.v) ? state.v : 0;
  let remaining = Math.min(Math.max(dtSeconds, 0), MAX_FRAME_DT);

  if (remaining === 0) {
    const settled = Math.abs(x - target) <= precision && Math.abs(v) <= velocityPrecision;
    return settled ? { x: target, v: 0, settled: true } : { x, v, settled: false };
  }

  while (remaining > 1e-9) {
    const h = Math.min(remaining, SUBSTEP_DT);
    const accel = (-stiffness * (x - target) - damping * v) / mass;
    v += accel * h;
    x += v * h;
    remaining -= h;
  }

  const settled = Math.abs(x - target) <= precision && Math.abs(v) <= velocityPrecision;
  return settled ? { x: target, v: 0, settled: true } : { x, v, settled: false };
}

/**
 * Resistencia hiperbólica tipo banda elástica (rubber-band) cuando un arrastre
 * sobrepasa los bordes del carril [0, dimension].
 */
export function rubberBand(overshoot, dimension, coeff = 0.55) {
  if (!overshoot || dimension <= 0) return 0;
  const abs = Math.abs(overshoot);
  const resisted = (abs * coeff * dimension) / (dimension + coeff * abs);
  return overshoot < 0 ? -resisted : resisted;
}

/**
 * Proyección de inercia tras soltar un gesto rápido (flick): calcula el punto
 * natural de frenado antes de encajar al hito magnético más cercano.
 */
export function projectFlick(position, velocityPxPerSec, timeConstantSec = 0.14) {
  if (!Number.isFinite(velocityPxPerSec)) return position;
  return position + velocityPxPerSec * timeConstantSec;
}

/**
 * Encuentra el índice del hito más cercano a `value` en un arreglo creciente.
 */
export function nearestDetentIndex(value, detents) {
  if (!Array.isArray(detents) || !detents.length) return -1;
  let bestIdx = 0;
  let bestDist = Math.abs(value - detents[0]);
  for (let i = 1; i < detents.length; i++) {
    const dist = Math.abs(value - detents[i]);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Atracción magnética suave cerca de los hitos durante el arrastre lento.
 */
export function applyMagneticPull(position, detents, radiusPx = 18, strength = 0.35) {
  if (!detents.length || radiusPx <= 0) return position;
  const idx = nearestDetentIndex(position, detents);
  const delta = detents[idx] - position;
  const abs = Math.abs(delta);
  if (abs >= radiusPx) return position;
  const factor = (1 - abs / radiusPx) * strength;
  return position + delta * factor;
}

/**
 * Controlador genérico de muelles multi-canal sobre `requestAnimationFrame`.
 * Interrumpible al vuelo sin reiniciar velocidad.
 */
export class SpringDriver {
  constructor(initialValues, onUpdate, config = SPRING_PRESETS.fluid, env = {}) {
    this.config = config;
    this.onUpdate = onUpdate;
    this.raf = env.raf ?? (fn => globalThis.requestAnimationFrame(fn));
    this.caf = env.caf ?? (id => globalThis.cancelAnimationFrame(id));
    this.now = env.now ?? (() => globalThis.performance.now());
    this.reducedMotion = env.reducedMotion ?? prefersReducedMotion;

    this.channels = initialValues.map(x => ({ x, v: 0 }));
    this.targets = [...initialValues];
    this.frameId = null;
    this.lastTime = null;
    this.onRest = null;
  }

  get values() {
    return this.channels.map(c => c.x);
  }

  get velocities() {
    return this.channels.map(c => c.v);
  }

  snap(values) {
    this.stop();
    for (let i = 0; i < this.channels.length; i++) {
      const next = values[i] ?? this.channels[i].x;
      this.channels[i].x = next;
      this.channels[i].v = 0;
      this.targets[i] = next;
    }
    this.onUpdate(this.values);
  }

  setTarget(nextTargets, { velocities = null, onRest = null, immediate = false } = {}) {
    this.onRest = onRest;
    for (let i = 0; i < this.channels.length; i++) {
      if (nextTargets[i] !== undefined) this.targets[i] = nextTargets[i];
      if (velocities && velocities[i] !== undefined) this.channels[i].v = velocities[i];
    }
    if (immediate || this.reducedMotion()) {
      this.snap(this.targets);
      this.onRest?.();
      this.onRest = null;
      return;
    }
    if (this.frameId === null) {
      this.lastTime = this.now();
      this.frameId = this.raf(this._tick);
    }
  }

  _tick = timestamp => {
    const dt = this.lastTime === null ? 0.016 : (timestamp - this.lastTime) / 1000;
    this.lastTime = timestamp;
    let allSettled = true;
    for (let i = 0; i < this.channels.length; i++) {
      const next = stepSpring(this.channels[i], this.targets[i], dt, this.config);
      this.channels[i].x = next.x;
      this.channels[i].v = next.v;
      if (!next.settled) allSettled = false;
    }
    this.onUpdate(this.values);
    if (allSettled) {
      this.frameId = null;
      this.lastTime = null;
      const done = this.onRest;
      this.onRest = null;
      done?.();
      return;
    }
    this.frameId = this.raf(this._tick);
  };

  stop() {
    if (this.frameId !== null) {
      this.caf(this.frameId);
      this.frameId = null;
    }
    this.lastTime = null;
  }
}

/**
 * Indicador deslizante con muelle físico para barras de pestañas o selectores
 * segmentados. Anima únicamente `transform: translate3d(x, 0, 0) scaleX(w)`
 * (cero reflows, CLS = 0).
 */
export function createGlidingPill(container, activeSelector, {
  pillClass = "glide-pill",
  insetX = 0,
  preset = SPRING_PRESETS.snappy,
} = {}) {
  if (!container || typeof document === "undefined") {
    return { sync() {}, destroy() {} };
  }

  let pill = container.querySelector(`:scope > .${pillClass}`);
  if (!pill) {
    pill = document.createElement("span");
    pill.className = pillClass;
    pill.setAttribute("aria-hidden", "true");
    container.prepend(pill);
  }
  container.classList.add("has-glide-pill");

  let initialized = false;
  const driver = new SpringDriver([0, 0], ([x, w]) => {
    if (w <= 0.5) {
      pill.style.opacity = "0";
      return;
    }
    pill.style.opacity = "1";
    pill.style.transform = `translate3d(${x.toFixed(2)}px, 0, 0) scaleX(${Math.max(1, w).toFixed(2)})`;
  }, preset);

  function measureActive() {
    const active = container.querySelector(activeSelector);
    if (!active) return null;
    const cRect = container.getBoundingClientRect();
    const aRect = active.getBoundingClientRect();
    if (aRect.width <= 0 || cRect.width <= 0) return null;
    const x = aRect.left - cRect.left + container.scrollLeft + insetX;
    const w = Math.max(4, aRect.width - insetX * 2);
    return [x, w];
  }

  function sync({ immediate = false } = {}) {
    const geom = measureActive();
    if (!geom) return;
    if (!initialized || immediate) {
      initialized = true;
      driver.snap(geom);
    } else {
      driver.setTarget(geom);
    }
  }

  const ro = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => sync({ immediate: true }))
    : null;
  ro?.observe(container);

  return {
    sync,
    destroy() {
      driver.stop();
      ro?.disconnect();
    },
  };
}

/**
 * Controlador de barra/aguja animada por muelle (`scaleX` o `translateX`).
 */
export function createSpringMeter(element, { mode = "scaleX", preset = SPRING_PRESETS.meter, initial = 0 } = {}) {
  if (!element) return { set() {}, snap() {}, destroy() {} };
  const apply = ([val]) => {
    if (mode === "scaleX") {
      const clamped = Math.max(0, Math.min(1, val));
      element.style.transform = `scaleX(${clamped.toFixed(4)})`;
    } else {
      element.style.transform = `translate3d(${val.toFixed(2)}px, 0, 0)`;
    }
  };
  const driver = new SpringDriver([initial], apply, preset);
  apply([initial]);
  return {
    set(target, { immediate = false } = {}) {
      driver.setTarget([target], { immediate });
    },
    snap(target) {
      driver.snap([target]);
    },
    destroy() {
      driver.stop();
    },
  };
}

/**
 * Continuidad espacial FLIP (First, Last, Invert, Play) impulsada por muelles físicos.
 * Captura posiciones previas antes de una mutación DOM y asienta suavemente los nodos
 * que se desplazaron usando únicamente `transform: translate3d(...)`.
 */
// Clave estable de continuidad espacial: `data-flip-key`, luego `id` y, como último recurso,
// la propia referencia del nodo. Así el FLIP sobrevive a `replaceChildren` con nodos nuevos.
export function flipKeyOf(el) {
  return el?.dataset?.flipKey || el?.id || el;
}

export function captureFlipRects(elements) {
  const rects = new Map();
  for (const el of elements ?? []) {
    if (!el || typeof el.getBoundingClientRect !== "function") continue;
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 || rect.height > 0) rects.set(flipKeyOf(el), rect);
  }
  return rects;
}

export function playFlipSpring(beforeRects, elements, {
  preset = SPRING_PRESETS.fluid,
  maxElements = 24,
  env = {},
} = {}) {
  if (!beforeRects || !beforeRects.size || prefersReducedMotion()) return [];
  const drivers = [];
  let count = 0;
  for (const el of elements ?? []) {
    if (count >= maxElements) break;
    const before = beforeRects.get(flipKeyOf(el));
    if (!before || typeof el.getBoundingClientRect !== "function") continue;
    const after = el.getBoundingClientRect();
    const dx = before.left - after.left;
    const dy = before.top - after.top;
    if (Math.abs(dx) < 1 && Math.abs(dy) < 1) continue;
    count++;
    const driver = new SpringDriver([dx, dy], ([x, y]) => {
      el.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0)`;
    }, preset, env);
    driver.setTarget([0, 0], {
      onRest: () => {
        el.style.transform = "";
      },
    });
    drivers.push(driver);
  }
  return drivers;
}

/**
 * Scrubber cronológico magnético con manipulación directa (Pointer Capture),
 * inercia tras flick, resistencia rubber-band en extremos, detents magnéticos
 * y navegación accesible completa por teclado (`ArrowLeft`/`ArrowRight`/`Home`/`End`).
 */
export function createMagneticScrubber({
  trackEl,
  fillEl,
  thumbEl,
  milestones,
  initialIndex = 0,
  onPreview = null,
  onCommit = null,
}) {
  if (!trackEl || !thumbEl || !Array.isArray(milestones) || !milestones.length) {
    return { setIndex() {}, isDragging: () => false, destroy() {} };
  }

  let activeIndex = Math.max(0, Math.min(milestones.length - 1, initialIndex));
  let dragging = false;
  let pointerId = null;
  let dragStartX = 0;
  let dragOriginPos = 0;
  let lastPointerX = 0;
  let lastPointerT = 0;
  let smoothVelocity = 0;
  let currentX = 0;
  let trackWidth = 1;

  function detents() {
    const count = milestones.length;
    if (count <= 1) return [0];
    return milestones.map((_, idx) => (idx / (count - 1)) * trackWidth);
  }

  function updateAria(index) {
    const item = milestones[index];
    thumbEl.setAttribute("aria-valuemin", "0");
    thumbEl.setAttribute("aria-valuemax", String(milestones.length - 1));
    thumbEl.setAttribute("aria-valuenow", String(index));
    thumbEl.setAttribute("aria-valuetext", `${item.label} (${item.date}): ${item.note}`);
    for (const btn of trackEl.querySelectorAll("[data-milestone-index]")) {
      const idx = Number(btn.dataset.milestoneIndex);
      btn.classList.toggle("is-active", idx === index);
      btn.setAttribute("aria-current", idx === index ? "step" : "false");
    }
  }

  function renderPos(x) {
    currentX = x;
    const clampedRatio = trackWidth > 0 ? Math.max(0, Math.min(1, x / trackWidth)) : 0;
    thumbEl.style.transform = `translate3d(${x.toFixed(2)}px, -50%, 0)`;
    if (fillEl) fillEl.style.transform = `scaleX(${clampedRatio.toFixed(4)})`;
  }

  const driver = new SpringDriver([0], ([x]) => renderPos(x), SPRING_PRESETS.tactile);

  function measure({ immediate = true } = {}) {
    const rect = trackEl.getBoundingClientRect();
    trackWidth = Math.max(1, rect.width);
    const stops = detents();
    const target = stops[activeIndex] ?? 0;
    if (immediate) driver.snap([target]);
    else driver.setTarget([target]);
    updateAria(activeIndex);
  }

  function setIndex(index, { immediate = false, notify = false, velocity = 0 } = {}) {
    const clamped = Math.max(0, Math.min(milestones.length - 1, index));
    activeIndex = clamped;
    const stops = detents();
    const target = stops[clamped] ?? 0;
    updateAria(clamped);
    if (immediate) driver.snap([target]);
    else driver.setTarget([target], { velocities: [velocity] });
    if (notify) onCommit?.(clamped, milestones[clamped]);
  }

  function positionFromClientX(clientX) {
    const rect = trackEl.getBoundingClientRect();
    trackWidth = Math.max(1, rect.width);
    return clientX - rect.left;
  }

  let startTickIndex = null;
  let movedDistance = 0;

  function onPointerDown(event) {
    if (event.button !== undefined && event.button !== 0) return;
    const targetBtn = event.target?.closest?.("[data-milestone-index]");
    startTickIndex = targetBtn ? Number(targetBtn.dataset.milestoneIndex) : null;
    movedDistance = 0;

    driver.stop();
    dragging = true;
    pointerId = event.pointerId;
    trackEl.classList.add("is-dragging");
    thumbEl.classList.add("is-dragging");
    try {
      trackEl.setPointerCapture?.(pointerId);
    } catch {
      /* synthetic pointer event without capture */
    }
    const rawPos = positionFromClientX(event.clientX);
    dragStartX = event.clientX;
    dragOriginPos = Math.max(0, Math.min(trackWidth, rawPos));
    lastPointerX = event.clientX;
    lastPointerT = performance.now();
    smoothVelocity = 0;

    const stops = detents();
    const pulled = applyMagneticPull(dragOriginPos, stops, Math.min(20, trackWidth / (milestones.length * 2.2)), 0.3);
    renderPos(pulled);
    const idx = startTickIndex !== null ? startTickIndex : nearestDetentIndex(pulled, stops);
    if (idx !== activeIndex) {
      activeIndex = idx;
      updateAria(idx);
      onPreview?.(idx, milestones[idx]);
    }
    event.preventDefault();
  }

  function onPointerMove(event) {
    if (!dragging || (pointerId !== null && event.pointerId !== pointerId)) return;
    const now = performance.now();
    const dt = Math.max(0.001, (now - lastPointerT) / 1000);
    const instantV = (event.clientX - lastPointerX) / dt;
    smoothVelocity = smoothVelocity * 0.65 + instantV * 0.35;
    movedDistance = Math.max(movedDistance, Math.abs(event.clientX - dragStartX));
    lastPointerX = event.clientX;
    lastPointerT = now;

    const raw = dragOriginPos + (event.clientX - dragStartX);
    let visualPos = raw;
    if (raw < 0) visualPos = rubberBand(raw, trackWidth, 0.45);
    else if (raw > trackWidth) visualPos = trackWidth + rubberBand(raw - trackWidth, trackWidth, 0.45);
    else {
      const stops = detents();
      visualPos = applyMagneticPull(raw, stops, Math.min(18, trackWidth / (milestones.length * 2.5)), 0.32);
    }
    renderPos(visualPos);
    const clampedIdx = nearestDetentIndex(Math.max(0, Math.min(trackWidth, raw)), detents());
    if (clampedIdx !== activeIndex) {
      activeIndex = clampedIdx;
      updateAria(clampedIdx);
      onPreview?.(clampedIdx, milestones[clampedIdx]);
    }
  }

  function finishDrag(event) {
    if (!dragging) return;
    dragging = false;
    trackEl.classList.remove("is-dragging");
    thumbEl.classList.remove("is-dragging");
    if (pointerId !== null) {
      try {
        trackEl.releasePointerCapture?.(pointerId);
      } catch {
        /* ignore */
      }
      pointerId = null;
    }
    const stops = detents();
    let finalIdx;
    let clampedVel = 0;
    if (movedDistance < 5 && startTickIndex !== null) {
      finalIdx = startTickIndex;
      thumbEl.focus?.();
    } else {
      const projected = projectFlick(currentX, smoothVelocity, 0.12);
      const clampedProjected = Math.max(0, Math.min(trackWidth, projected));
      finalIdx = nearestDetentIndex(clampedProjected, stops);
      clampedVel = Math.max(-2400, Math.min(2400, smoothVelocity));
    }
    startTickIndex = null;
    setIndex(finalIdx, { notify: true, velocity: clampedVel });
    if (event) event.preventDefault?.();
  }

  function onKeyDown(event) {
    const map = {
      ArrowRight: activeIndex + 1,
      ArrowUp: activeIndex + 1,
      ArrowLeft: activeIndex - 1,
      ArrowDown: activeIndex - 1,
      PageUp: activeIndex + 2,
      PageDown: activeIndex - 2,
      Home: 0,
      End: milestones.length - 1,
    };
    const next = map[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setIndex(next, { notify: true });
  }

  trackEl.addEventListener("pointerdown", onPointerDown);
  trackEl.addEventListener("pointermove", onPointerMove);
  trackEl.addEventListener("pointerup", finishDrag);
  trackEl.addEventListener("pointercancel", finishDrag);
  thumbEl.addEventListener("keydown", onKeyDown);

  const ro = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => {
        if (!dragging) measure({ immediate: true });
      })
    : null;
  ro?.observe(trackEl);

  measure({ immediate: true });

  return {
    setIndex,
    measure,
    getIndex: () => activeIndex,
    isDragging: () => dragging,
    destroy() {
      driver.stop();
      ro?.disconnect();
      trackEl.removeEventListener("pointerdown", onPointerDown);
      trackEl.removeEventListener("pointermove", onPointerMove);
      trackEl.removeEventListener("pointerup", finishDrag);
      trackEl.removeEventListener("pointercancel", finishDrag);
      thumbEl.removeEventListener("keydown", onKeyDown);
    },
  };
}

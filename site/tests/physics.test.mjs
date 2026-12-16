import test from "node:test";
import assert from "node:assert/strict";
import {
  SPRING_PRESETS,
  stepSpring,
  rubberBand,
  projectFlick,
  nearestDetentIndex,
  applyMagneticPull,
  SpringDriver,
  flipKeyOf,
  captureFlipRects,
  playFlipSpring,
  createMagneticScrubber,
} from "../physics.mjs";

test("stepSpring converge al objetivo, es estable con dt grande y preserva velocidad al vuelo", () => {
  let state = { x: 0, v: 0 };
  for (let i = 0; i < 180; i++) {
    state = stepSpring(state, 100, 1 / 60, SPRING_PRESETS.fluid);
  }
  assert.equal(state.settled, true);
  assert.equal(state.x, 100);
  assert.equal(state.v, 0);

  // Salto de fotograma grande (500 ms) acotado internamente sin divergir ni NaN.
  const jumped = stepSpring({ x: 0, v: 250 }, 100, 0.5, SPRING_PRESETS.snappy);
  assert.ok(Number.isFinite(jumped.x) && Number.isFinite(jumped.v));
  assert.ok(Math.abs(jumped.x) < 400);

  // Interrupción al vuelo: invertir objetivo conserva velocidad instantánea inicial.
  const mid = stepSpring({ x: 0, v: 0 }, 200, 0.016, SPRING_PRESETS.tactile);
  assert.ok(mid.v > 0);
  const redirected = stepSpring(mid, 0, 0.004, SPRING_PRESETS.tactile);
  assert.ok(redirected.v < mid.v, "el muelle frena la inercia previa sin teletransportar");
  assert.ok(redirected.x > mid.x * 0.5);
});

test("rubberBand aplica resistencia hiperbólica simétrica y acotada en extremos", () => {
  assert.equal(rubberBand(0, 500), 0);
  const pos = rubberBand(100, 500, 0.55);
  const neg = rubberBand(-100, 500, 0.55);
  assert.ok(pos > 0 && pos < 100);
  assert.equal(neg, -pos);
  const extreme = rubberBand(10_000, 500, 0.55);
  assert.ok(extreme < 500, "la resistencia asintótica nunca supera la dimensión del carril");
});

test("projectFlick, nearestDetentIndex y applyMagneticPull resuelven inercia e imanes", () => {
  const detents = [0, 100, 200, 300, 400];
  assert.equal(nearestDetentIndex(149, detents), 1);
  assert.equal(nearestDetentIndex(151, detents), 2);
  assert.equal(nearestDetentIndex(-50, detents), 0);
  assert.equal(nearestDetentIndex(999, detents), 4);

  const projected = projectFlick(120, 900, 0.14);
  assert.ok(projected > 200);
  assert.equal(nearestDetentIndex(projected, detents), 2);

  // Atracción magnética acerca posiciones dentro del radio y deja intactas las lejanas.
  const pulled = applyMagneticPull(108, detents, 18, 0.4);
  assert.ok(pulled < 108 && pulled > 100);
  assert.equal(applyMagneticPull(150, detents, 18, 0.4), 150);
});

test("SpringDriver respeta prefers-reduced-motion con snap instantáneo y soporta interrupción", () => {
  const frames = [];
  let t = 0;
  const seen = [];
  const driver = new SpringDriver(
    [0, 10],
    vals => seen.push([...vals]),
    SPRING_PRESETS.snappy,
    {
      raf: fn => {
        frames.push(fn);
        return frames.length;
      },
      caf: () => {},
      now: () => t,
      reducedMotion: () => false,
    }
  );

  let rested = false;
  driver.setTarget([100, 50], { onRest: () => { rested = true; } });
  assert.equal(frames.length, 1);
  // Retarget al vuelo tras 2 fotogramas conservando velocidad.
  for (let i = 0; i < 2; i++) {
    t += 16;
    frames.shift()(t);
  }
  assert.ok(driver.velocities[0] > 0, "tiene velocidad en vuelo");
  driver.setTarget([20, 80], { onRest: () => { rested = true; } });
  assert.ok(driver.velocities[0] > 0, "retarget preserva velocidad sin reseteo");

  let guard = 0;
  while (frames.length && guard++ < 300) {
    t += 16;
    frames.shift()(t);
  }
  assert.equal(rested, true);
  assert.deepEqual(driver.values, [20, 80]);

  // Modo movimiento reducido: salta al instante sin pedir requestAnimationFrame.
  let rafCalls = 0;
  const reduced = new SpringDriver(
    [0],
    vals => seen.push([...vals]),
    SPRING_PRESETS.fluid,
    {
      raf: () => { rafCalls++; return 1; },
      caf: () => {},
      now: () => 0,
      reducedMotion: () => true,
    }
  );
  let snapDone = false;
  reduced.setTarget([250], { onRest: () => { snapDone = true; } });
  assert.equal(rafCalls, 0);
  assert.equal(snapDone, true);
  assert.deepEqual(reduced.values, [250]);
});

test("captureFlipRects registra rectángulos no vacíos y playFlipSpring tolera entorno sin DOM", () => {
  const fakeEl = {
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 100, height: 40 }),
    style: { transform: "" },
  };
  const rects = captureFlipRects([fakeEl, null]);
  assert.equal(rects.size, 1);
  assert.equal(rects.get(fakeEl).top, 20);
  // Sin desplazamiento (before == after) no crea drivers innecesarios.
  const drivers = playFlipSpring(rects, [fakeEl]);
  assert.equal(drivers.length, 0);
});

test("flipKeyOf y captureFlipRects preservan continuidad FLIP al reemplazar nodos DOM por data-flip-key", () => {
  const oldNode = {
    id: "rc-memoria-cap12",
    dataset: { flipKey: "memoria_unificada:cap12" },
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 320, height: 80 }),
    style: { transform: "" },
  };
  const newNode = {
    id: "rc-memoria-cap12",
    dataset: { flipKey: "memoria_unificada:cap12" },
    getBoundingClientRect: () => ({ left: 10, top: 180, width: 320, height: 80 }),
    style: { transform: "" },
  };
  assert.equal(flipKeyOf(oldNode), "memoria_unificada:cap12");
  assert.equal(flipKeyOf(oldNode), flipKeyOf(newNode));

  const before = captureFlipRects([oldNode]);
  assert.equal(before.get("memoria_unificada:cap12").top, 20);
  const queued = [];
  const fakeEnv = {
    raf: fn => {
      queued.push(fn);
      return queued.length;
    },
    caf: () => {},
    now: () => 0,
    reducedMotion: () => false,
  };
  const drivers = playFlipSpring(before, [newNode], { env: fakeEnv });
  assert.equal(drivers.length, 1);
  assert.equal(queued.length, 1);
  // Avanza un frame sintético de 16 ms para verificar el transform GPU translate3d.
  queued[0](16);
  assert.match(newNode.style.transform, /^translate3d\(/);
  drivers[0].stop();
});

test("createMagneticScrubber expone isDragging() seguro incluso en el respaldo sin DOM", () => {
  const noop = createMagneticScrubber({ trackEl: null, fillEl: null, thumbEl: null, milestones: [] });
  assert.equal(noop.isDragging(), false);
});

// Auditoría visual e interactiva con Playwright (Chromium headless) para:
// - Pestaña «Memorias I+D» (4 documentos, scrubber magnético, búsqueda "/", sub-pill físico)
// - Pestaña «Método y V15» (Pila SVG 9 nodos, Explorador Blackwell 500M/1B/4B, tablas #3240)
// - Todas las 8 pestañas en 1440x900 (claro y oscuro) y 390x844 móvil (claro y oscuro)
// - Cero errores de consola, cero pageerror, cero violaciones CSP, cero peticiones rotas y 0 overflow.
//
// Uso: node site/tests/research-atlas-browser.mjs RUTA/playwright/index.mjs [CARPETA_CAPTURAS]

import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { pathToFileURL } from "node:url";

if (!process.argv[2]) throw new Error("Indica la ruta local de playwright/index.mjs");
const { chromium } = await import(pathToFileURL(process.argv[2]).href);
const shotsDir = process.argv[3] ?? "/home/gpic/.cache/v15_audit/site_screenshots";
await mkdir(shotsDir, { recursive: true });

const siteRoot = new URL("../", import.meta.url);
const ALLOWED_PATH = /^(index\.html|styles\.css|[a-z][a-z0-9-]*\.m?js|vendor\/uplot\/[\w.]+|fonts\/[\w.-]+|data\/[\w.-]+\.json)$/;
const MIME = {
  html: "text/html",
  css: "text/css",
  js: "text/javascript",
  mjs: "text/javascript",
  json: "application/json",
  woff2: "font/woff2",
};

const brokenRequests = [];
const server = createServer(async (req, res) => {
  const cleanPath = new URL(req.url, "http://127.0.0.1").pathname.slice(1) || "index.html";
  if (cleanPath === "data/deployment.json") {
    res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ frontend_sha: "a".repeat(40), data_sha: "b".repeat(40), packaged_at: "2026-12-09T16:00:00Z" }));
    return;
  }
  if (!ALLOWED_PATH.test(cleanPath)) {
    // `/api/status` and `data/traces/index.json` are optional live/trace probes
    if (cleanPath !== "api/status" && cleanPath !== "data/traces/index.json") {
      brokenRequests.push(`404 ${cleanPath}`);
    }
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("");
    return;
  }
  try {
    const body = await readFile(new URL(cleanPath, siteRoot));
    const ext = cleanPath.split(".").pop();
    res.writeHead(200, { "Content-Type": `${MIME[ext] ?? "application/octet-stream"}; charset=utf-8` });
    res.end(body);
  } catch {
    brokenRequests.push(`404 ${cleanPath}`);
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("");
  }
});

await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch({
  executablePath: "/opt/google/chrome/chrome",
  headless: true,
  args: ["--disable-gpu", "--disable-dev-shm-usage"],
});

const results = [];
async function check(name, fn) {
  try {
    await fn();
    results.push([true, name]);
    console.log(`✔ ${name}`);
  } catch (err) {
    results.push([false, name]);
    console.error(`✘ ${name}\n  ${err.stack?.split("\n").slice(0, 5).join("\n  ")}`);
  }
}

async function settle(page, ms = 220) {
  await page.waitForTimeout(ms);
  await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
}

async function openContext({ width = 1440, height = 900, scheme = "light", hash = "" } = {}) {
  const context = await browser.newContext({
    viewport: { width, height },
    colorScheme: scheme,
    timezoneId: "Europe/Madrid",
    locale: "es-ES",
  });
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", e => problems.push(`pageerror: ${e.message}`));
  page.on("console", msg => {
    if (msg.type() === "error") {
      // Optional probe 404s only for /api/status or traces
      const txt = msg.text();
      if (!/status of 404/.test(txt)) problems.push(`console: ${txt}`);
    }
  });
  page.on("response", res => {
    const url = res.url();
    if (res.status() >= 400 && !url.endsWith("/api/status") && !url.endsWith("/data/traces/index.json")) {
      problems.push(`http ${res.status()}: ${url}`);
    }
  });
  await page.addInitScript(() => {
    window.__clsScore = 0;
    document.addEventListener("securitypolicyviolation", e => {
      console.error(`CSP VIOLATION: ${e.violatedDirective} -> ${e.blockedURI}`);
    });
    if (typeof PerformanceObserver === "function") {
      try {
        new PerformanceObserver(list => {
          for (const entry of list.getEntries()) {
            if (!entry.hadRecentInput) window.__clsScore += entry.value;
          }
        }).observe({ type: "layout-shift", buffered: true });
      } catch {
        /* unsupported */
      }
    }
  });
  await page.goto(origin + hash, { waitUntil: "networkidle" });
  await settle(page, 250);
  return { context, page, problems };
}

try {
  // 1. Desktop 1440x900 Light — full interactive walk
  const { context: dLightCtx, page: dLight, problems: dLightProblems } = await openContext({
    width: 1440,
    height: 900,
    scheme: "light",
  });

  await check("Desktop 1440x900 Light: recorre las 8 pestañas con pill deslizante y 0 overflow", async () => {
    const views = ["campana", "curvas", "recursos", "memoria", "rl", "registros", "investigacion", "metodo"];
    for (const v of views) {
      await dLight.locator(`#tab-${v}`).click();
      await settle(dLight, 180);
      assert.equal(await dLight.locator(`#tab-${v}`).getAttribute("aria-selected"), "true");
      assert.equal(await dLight.locator(`#${v}`).isVisible(), true);
      const overflow = await dLight.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      assert.ok(overflow <= 0, `vista ${v} desborda ${overflow}px en 1440x900`);
    }
    const pillTransform = await dLight.locator("#tabs > .glide-pill-main").evaluate(el => el.style.transform);
    assert.match(pillTransform, /translate3d\(/, "el pill principal usa transform translate3d");
    assert.deepEqual(dLightProblems, []);
  });

  await check("Memorias I+D: carga 4 memorias, sub-tabs con pill, scrubber drag+teclado, búsqueda '/' y FLIP", async () => {
    await dLight.locator("#tab-investigacion").click();
    await dLight.locator("#research-shell").waitFor({ state: "visible" });
    await settle(dLight, 260);

    // Captura Desktop Light — Memorias I+D (Día a Día)
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-investigacion-dia.png`, fullPage: false });

    // Probar los 4 sub-tabs
    for (const docId of ["memoria_1", "memoria_2", "dossier_wave4", "dia_a_dia"]) {
      await dLight.locator(`#subtab-${docId}`).click();
      await settle(dLight, 180);
      assert.equal(await dLight.locator(`#subtab-${docId}`).getAttribute("aria-selected"), "true");
      assert.ok((await dLight.locator(".research-card").count()) >= 4, `${docId} debe mostrar capítulos`);
    }

    // Arrastrar el scrubber magnético con puntero hasta el extremo derecho (35 ép / 1B / 4B)
    const trackBox = await dLight.locator("#research-scrubber-track").boundingBox();
    assert.ok(trackBox && trackBox.width > 200);
    await dLight.mouse.move(trackBox.x + 20, trackBox.y + 22);
    await dLight.mouse.down();
    await dLight.mouse.move(trackBox.x + trackBox.width - 8, trackBox.y + 22, { steps: 10 });
    await dLight.mouse.up();
    await settle(dLight, 320);
    assert.equal(await dLight.locator("#subtab-dossier_wave4").getAttribute("aria-selected"), "true");
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-investigacion-wave4.png`, fullPage: false });

    // Navegación por teclado en el scrubber
    await dLight.locator("#research-scrubber-thumb").focus();
    await dLight.keyboard.press("Home");
    await settle(dLight, 220);
    assert.equal(await dLight.locator("#subtab-dia_a_dia").getAttribute("aria-selected"), "true");

    // Búsqueda instantánea con atajo "/" y limpieza con Escape
    await dLight.locator("#research-toc-list").click({ position: { x: 4, y: 4 } });
    await dLight.keyboard.press("/");
    await dLight.keyboard.type("BEMA");
    await settle(dLight, 260);
    const statusText = await dLight.locator("#research-search-status").textContent();
    assert.match(statusText ?? "", /coincidentes/);
    await dLight.locator("#subtab-dossier_wave4").click();
    await settle(dLight, 200);
    assert.ok((await dLight.locator(".research-mark").count()) >= 1, "debe resaltar coincidencias con <mark>");
    await dLight.locator("#research-search").focus();
    await dLight.keyboard.press("Escape");
    await settle(dLight, 200);
    assert.equal(await dLight.locator("#research-search").inputValue(), "");
    assert.deepEqual(dLightProblems, []);
  });

  await check("Método y V15: pila SVG 9 nodos clicables, explorador Blackwell 500M/1B/4B y recibos #3240", async () => {
    await dLight.locator("#tab-metodo").click();
    await dLight.evaluate(() => window.scrollTo(0, 0));
    await settle(dLight, 260);
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-metodo-top.png`, fullPage: false });

    // Clicar nodo SVG "dual-ssa" y verificar prueba ANTES -> DESPUÉS
    await dLight.locator("#atlas-stack-heading").scrollIntoViewIfNeeded();
    await dLight.locator('[data-stack-node="dual-ssa"]').click();
    await settle(dLight, 240);
    const stackDetail = await dLight.locator("#atlas-v15-stack-detail").textContent();
    assert.match(stackDetail ?? "", /DualSSABridge/);
    assert.match(stackDetail ?? "", /264\.\.580 -> 0/);
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-v15-stack-svg.png`, fullPage: false });

    // Explorador Blackwell: comprobar fail-closed en DGX GB10 + Discrete Offload
    await dLight.locator("#atlas-explorer").scrollIntoViewIfNeeded();
    await settle(dLight, 200);
    await dLight.locator('#explorer-hw-tabs [data-exp-hw="dgx-gb10"]').click();
    await settle(dLight, 240);
    assert.equal(await dLight.locator("#exp-verdict").getAttribute("data-status"), "FORBIDDEN");
    assert.match((await dLight.locator("#exp-verdict").textContent()) ?? "", /BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY/);
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-explorer-gb10-forbidden.png`, fullPage: false });

    // Cambiar a 1x RTX PRO 6000 + Discrete Offload -> GO (<= 84 GiB)
    await dLight.locator('#explorer-hw-tabs [data-exp-hw="rtx6000-1x"]').click();
    await settle(dLight, 240);
    assert.equal(await dLight.locator("#exp-verdict").getAttribute("data-status"), "GO");
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-explorer-rtx6000-4b.png`, fullPage: false });

    // Cambiar a 1B + F5 -> recibo live #3240
    await dLight.locator('#explorer-scale-tabs [data-scale="1B"]').click();
    await dLight.locator('#explorer-family-tabs [data-exp-family="F5"]').click();
    await settle(dLight, 240);
    assert.match((await dLight.locator("#exp-live-receipt").textContent()) ?? "", /23,51 GiB/);

    // Bajar a tablas Wave-4 #3240
    await dLight.locator("#atlas-w4-bench-heading").scrollIntoViewIfNeeded();
    await settle(dLight, 200);
    assert.equal(await dLight.locator("#atlas-w4-exp35-tbody tr").count(), 5);
    assert.equal(await dLight.locator("#atlas-w4-scale-tbody tr").count(), 4);
    await dLight.screenshot({ path: `${shotsDir}/desktop-light-wave4-tables.png`, fullPage: false });

    const cls = await dLight.evaluate(() => window.__clsScore);
    assert.ok(cls < 0.02, `CLS inesperado en desktop light: ${cls}`);
    assert.deepEqual(dLightProblems, []);
  });
  await dLightCtx.close();

  // 2. Desktop 1440x900 Dark
  const { context: dDarkCtx, page: dDark, problems: dDarkProblems } = await openContext({
    width: 1440,
    height: 900,
    scheme: "dark",
    hash: "#vista=investigacion",
  });
  await check("Desktop 1440x900 Dark: Memorias I+D y Método V15 sin errores ni overflow", async () => {
    await dDark.locator("#research-shell").waitFor({ state: "visible" });
    await settle(dDark, 260);
    let overflow = await dDark.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    assert.ok(overflow <= 0, `investigacion dark 1440 desborda ${overflow}px`);
    await dDark.screenshot({ path: `${shotsDir}/desktop-dark-investigacion.png`, fullPage: false });

    await dDark.locator("#tab-metodo").click();
    await settle(dDark, 260);
    overflow = await dDark.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    assert.ok(overflow <= 0, `metodo dark 1440 desborda ${overflow}px`);
    await dDark.screenshot({ path: `${shotsDir}/desktop-dark-metodo.png`, fullPage: false });
    await dDark.locator("#atlas-explorer").scrollIntoViewIfNeeded();
    await settle(dDark, 240);
    await dDark.screenshot({ path: `${shotsDir}/desktop-dark-explorer.png`, fullPage: false });
    assert.deepEqual(dDarkProblems, []);
  });
  await dDarkCtx.close();

  // 3. Mobile 390x844 Light & Dark
  for (const scheme of ["light", "dark"]) {
    const { context: mCtx, page: mPage, problems: mProblems } = await openContext({
      width: 390,
      height: 844,
      scheme,
    });
    await check(`Mobile 390x844 ${scheme}: las 8 pestañas tienen 0 overflow, 0 errores y capturas limpias`, async () => {
      for (const v of ["campana", "curvas", "recursos", "memoria", "rl", "registros", "investigacion", "metodo"]) {
        await mPage.locator(`#tab-${v}`).click();
        await settle(mPage, 220);
        const overflow = await mPage.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
        assert.ok(overflow <= 0, `mobile ${scheme} ${v} desborda ${overflow}px`);
      }
      await mPage.locator("#tab-investigacion").click();
      await mPage.locator("#research-shell").waitFor({ state: "visible" });
      await settle(mPage, 240);
      await mPage.screenshot({ path: `${shotsDir}/mobile-${scheme}-investigacion.png`, fullPage: false });

      await mPage.locator("#tab-metodo").click();
      await settle(mPage, 240);
      await mPage.screenshot({ path: `${shotsDir}/mobile-${scheme}-metodo.png`, fullPage: false });
      await mPage.locator("#atlas-explorer").scrollIntoViewIfNeeded();
      await settle(mPage, 240);
      await mPage.screenshot({ path: `${shotsDir}/mobile-${scheme}-explorer.png`, fullPage: false });

      assert.deepEqual(mProblems, []);
    });
    await mCtx.close();
  }

  await check("Cero peticiones HTTP locales rotas (4xx/5xx) en toda la sesión", async () => {
    assert.deepEqual(brokenRequests, []);
  });
} finally {
  await browser.close();
  server.close();
}

const failed = results.filter(([ok]) => !ok).length;
console.log(`\nPlaywright audit: ${results.length - failed} de ${results.length} comprobaciones superadas`);
process.exitCode = failed ? 1 : 0;

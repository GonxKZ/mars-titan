# `site/` — Observatorio Científico y Atlas Arquitectónico MARS-TITAN V15 (GitHub Pages)

Aplicación web estática, `100 %` autónoma y verificable sin servidor de backend, publicada automáticamente en GitHub Pages mediante [`.github/workflows/pages.yml`](../.github/workflows/pages.yml). Combina el **Observatorio de Telemetría e Integridad Experimental** (`uPlot` local, estado completo en URL y modo de trazas locales) con el **Atlas Interactivo de Arquitectura MARS-TITAN V15** (`5` familias canónicas `F1–F5`, `2` datasets bitemporales `DS1` 1926–2026 y `DS2` 2000–2026, matriz de hardware bare-metal `AMD EPYC G4` / `ARM64 Grace` / `Blackwell sm_120·sm_121` y aviso explícito de honestidad científica: `0` entrenamientos predictivos V15 ejecutados aún y `Mode B` `2024+` sellado).

```mermaid
flowchart LR
    A["Artefactos locales o snapshot estático (site/data/observatory.json)"] --> B["site/sources.mjs y site/model.mjs (Validación, frescura e índices)"]
    C["site/atlas.mjs (Atlas canónico V15: Familias F1..F5, DS1/DS2 y Hardware 0-ULP)"] --> D["site/view-method.mjs (Esquemas SVG interactivos, ecuaciones e invariantes)"]
    B --> E["site/app.js + Vistas uPlot (Campaña, Curvas, Recursos, Memoria, RL y Registros)"]
    D --> E
```

---

## Arquitectura del Frontend y Contratos de Seguridad

- **Cero dependencias externas en tiempo de ejecución (`CSP: default-src 'self'`):** Tipografías autoalojadas en `fonts/` (`Newsreader`, `Atkinson Hyperlegible Next` y `Atkinson Hyperlegible Mono` en `.woff2`) y motor gráfico [`vendor/uplot/`](vendor/uplot/LICENSE) (`uPlot 1.6.32`). Cero etiquetas `<script>` o `<style>` en línea y cero atributos HTML `style="..."`.
- **Estado reproducible en la URL ([`urlstate.mjs`](urlstate.mjs)):** El fragmento `#vista=...` codifica pestaña activa, mercado, familia, variante, serie, ventana temporal y tema visual sin recargar la página.
- **Accesibilidad y movimiento reducido:** Navegación completa por teclado (`ArrowLeft`, `ArrowRight`, `Home`, `End` sobre `[role="tablist"]`), contraste WCAG AA en tema claro y oscuro, numerales tabulares y respeto estricto de `@media (prefers-reduced-motion: reduce)`.
- **Módulos principales:**
  - [`index.html`](index.html) y [`styles.css`](styles.css) — Estructura semántica, franja de estado científico V15 y sistema de diseño editorial/técnico.
  - [`atlas.mjs`](atlas.mjs) y [`view-method.mjs`](view-method.mjs) — Datos estructurados puros y renderizador interactivo SVG/DOM del **Atlas Arquitectónico MARS-TITAN V15** (`F1–F5`, `DS1`/`DS2`, hardware multi-arquitectura e invariantes Wave-3).
  - [`app.js`](app.js), [`state.mjs`](state.mjs), [`model.mjs`](model.mjs), [`sources.mjs`](sources.mjs), [`charts.mjs`](charts.mjs), [`decimate.mjs`](decimate.mjs), [`traces.mjs`](traces.mjs), [`drawer.mjs`](drawer.mjs), [`ui.mjs`](ui.mjs), [`format.mjs`](format.mjs) y [`scheduler.mjs`](scheduler.mjs) — Núcleo reactivo ligero y vistas de telemetría (`view-campaign.mjs`, `view-curves.mjs`, `view-resources.mjs`, `view-traces.mjs`, `view-policies.mjs`, `view-records.mjs`).

---

## Ejecución Local y Suite de Pruebas (`make docs`)

Para abrir la aplicación localmente con las mismas cabeceras de seguridad que GitHub Pages:

```bash
uv run python scripts/serve_observatory.py --port 8765
```

Para ejecutar todas las pruebas unitarias y de contratos de módulos (`site/tests/*.test.mjs`):

```bash
make docs
```

Referencias científicas vinculadas desde el Atlas:
- [`../README.md`](../README.md) — Visión general de MARS-TITAN V15.
- [`../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md) — Dossier completo de las `35` innovaciones Wave-3 y `32` proposiciones formales.
- [`../docs/research/v15_master_scientific_defense_and_audit_ledger.md`](../docs/research/v15_master_scientific_defense_and_audit_ledger.md) — Libro mayor de defensa científica y auditoría (§1–§10).
- [`../reports/v15_observability_telemetry_benchmark.md`](../reports/v15_observability_telemetry_benchmark.md) — Informe de telemetría y rendimiento del observatorio V15.

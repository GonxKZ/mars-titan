# `site/` — Observatorio Científico, Memoria Unificada I+D y Atlas Arquitectónico MARS-TITAN V15 (GitHub Pages)

Aplicación web estática, `100 %` autónoma y verificable sin servidor de backend, publicada automáticamente en GitHub Pages mediante [`.github/workflows/pages.yml`](../.github/workflows/pages.yml). Combina:

1. **Observatorio de Telemetría e Integridad Experimental** (`uPlot` local, estado completo en URL y modo de trazas locales en `Campaña`, `Curvas`, `Recursos`, `Memoria`, `RL` y `Registros`).
2. **Pestaña dedicada `Memoria I+D` (`tab-investigacion`)** que muestra la **Memoria Unificada de Investigación** (`docs/research/memoria_investigacion_unificada_mars_titan.md`, Capítulos 1–11 incluyendo Fase 0 `2b3e3102`, Fase 1 `ceddf98f`, Ola 2 `1d7483dc` y **Capítulo 11: Fase 2A Run 1 `F1 + F3` + §11.5 `GPT-6.3 Astra Max Review #3` `Fase 1 CLEAR`**) compilada mediante [`scripts/build_research_memories_site_data.py`](../scripts/build_research_memories_site_data.py) hacia `site/data/research_memories.json`, con línea temporal magnética de `12` hitos, diagramas Mermaid compilados a SVG puro (CSP `'self'`, cero CDN), búsqueda instantánea (`/`), renderizado Markdown seguro (`0` `innerHTML`) y carga progresiva a `60 fps`.
3. **Atlas Interactivo de Arquitectura V15, Explorador Blackwell `500M / 1B / 4B` y Evidencia Fase 2A Run 1 & Astra #3 / Ola 2 (`1d7483dc`) / 45 Métricas / SOTA** (`Método y V15`): diagrama SVG clicable de 9 bloques, explorador **100 % NVIDIA Blackwell** (`1×/2× RTX PRO 6000` Google Cloud G4, laboratorio local `RTX 5050 8 GiB`, contingencia `HGX B200 180 GiB` e histórico `DGX GB10 <= 117 GiB`), las 5 familias (`F1..F5`), datasets bitemporales (`DS1`/`DS2`), comparador interactivo de **Fase 2A Run 1 y Astra Review #3 (`Cierre Fase 1 CLEAR 8/8 C1–C8`, `Run 1` auditado, `4` reparaciones obligatorias del evaluador y `Run 2` restringido `EN CURSO`)** y Fase 1 + Ola 2 (`155/155` GPU, `0`-sync `F1–F5`), línea base Fase 0 (`RTX 5050`), reconciliación de `45` métricas + `9` protocolos y SOTA internacional vs `Mode B`, más verificación de integridad `SHA-256` mediante `site/data/publish_manifest.json` (`0` campañas completas `DS1`/`DS2` en nube aún; `2024+` `100 %` sellado).

```mermaid
flowchart LR
    M["docs/research/memoria_investigacion_unificada_mars_titan.md"] --> G["scripts/build_research_memories_site_data.py"]
    G --> R["site/data/research_memories.json"]
    R --> VR["site/view-research.mjs (Memoria I+D, 0 innerHTML)"]
    P["site/physics.mjs (Springs, FLIP, Magnetic Scrubber, Gliding Pill)"] --> VR
    P --> VM["site/view-method.mjs (Pila 9 bloques + Explorador 500M/1B/4B)"]
    C["site/atlas.mjs (Familias F1..F5, DS1/DS2, Blackwell, DGX Spark)"] --> VM
    A["site/data/observatory.json"] --> E["site/app.js + Vistas uPlot"]
    VR --> E
    VM --> E
```

---

## Arquitectura del Frontend y Contratos de Seguridad

- **Cero dependencias externas en tiempo de ejecución (`CSP: default-src 'self'`):** Tipografías autoalojadas en `fonts/` (`Newsreader`, `Atkinson Hyperlegible Next` y `Atkinson Hyperlegible Mono` en `.woff2`) y motor gráfico [`vendor/uplot/`](vendor/uplot/LICENSE) (`uPlot 1.6.32`). Cero etiquetas `<script>` o `<style>` en línea, cero atributos HTML `style="..."` y cero `innerHTML`.
- **Motor de física de interfaz (`physics.mjs`):** Integrador de muelles amortiguados en `requestAnimationFrame` con preservación de velocidad al vuelo, resistencia hiperbólica *rubber-band*, proyección de inercia *flick* y continuidad espacial FLIP (`transform`-only, `CLS = 0`), con salto instantáneo automático bajo `@media (prefers-reduced-motion: reduce)`.
- **Estado reproducible en la URL ([`urlstate.mjs`](urlstate.mjs)):** El fragmento `#vista=...` codifica pestaña activa (`investigacion`, `metodo`, `campana`, etc.), documento (`doc`), capítulo (`sec`), búsqueda (`q`), filtro de ola (`ola`), mercado, serie y ventana temporal sin recargar la página.
- **Accesibilidad:** Navegación completa por teclado (`ArrowLeft`, `ArrowRight`, `Home`, `End` en `[role="tablist"]`, `[role="radiogroup"]` y `[role="slider"]`; `/` para buscar y `Esc` para limpiar en `Memoria I+D`), contraste WCAG AA en tema claro y oscuro y soporte `forced-colors`.
- **Manifiesto público verificado (`site/data/publish_manifest.json`):** `.github/workflows/pages.yml` ejecuta `node --test site/tests/*.test.mjs` y comprueba el `SHA-256` de cada activo público listado antes de desplegar en GitHub Pages.

---

## Regeneración de Memorias y Suite de Pruebas (`make docs`)

Para regenerar `site/data/research_memories.json` de forma determinista e idempotente cuando cambien las memorias en `docs/research/`:

```bash
python3 scripts/build_research_memories_site_data.py
```

Para abrir la aplicación localmente con las mismas cabeceras de seguridad que GitHub Pages:

```bash
uv run python scripts/serve_observatory.py --port 8765
```

Para ejecutar todas las pruebas unitarias y de contratos de módulos (`site/tests/*.test.mjs`):

```bash
make docs
```

# `site/` — Observatorio Científico, Memorias I+D y Atlas Arquitectónico MARS-TITAN V15 (GitHub Pages)

Aplicación web estática, `100 %` autónoma y verificable sin servidor de backend, publicada automáticamente en GitHub Pages mediante [`.github/workflows/pages.yml`](../.github/workflows/pages.yml). Combina:

1. **Observatorio de Telemetría e Integridad Experimental** (`uPlot` local, estado completo en URL y modo de trazas locales en `Campaña`, `Curvas`, `Recursos`, `Memoria`, `RL` y `Registros`).
2. **Pestaña dedicada `Memorias I+D` (`tab-investigacion`)** que hila las cuatro memorias vivas (`Memoria Día a Día`, `Memoria de Investigación 1`, `Memoria de Investigación 2 V15 Beyond-SOTA` y `Dossier Wave-4`) generadas mediante [`scripts/build_research_memories_site_data.py`](../scripts/build_research_memories_site_data.py) hacia `site/data/research_memories.json`, con scrubber cronológico magnético, búsqueda instantánea multi-documento (`/`), renderizado Markdown seguro (`0` `innerHTML`) y carga progresiva a `60 fps`.
3. **Atlas Interactivo de Arquitectura V15 y Explorador Blackwell `500M / 1B / 4B`** (`Método y V15`): diagrama SVG clicable de 9 órganos de la pila Wave-1..4 con recibos ANTES -> DESPUÉS (`#3240`), explorador directo de memoria unificada (`DGX GB10 <= 117 GiB` con guardia fail-closed) frente a discreta (`1x/2x RTX PRO 6000`, `H100 80 GiB`), 5 familias canónicas (`F1..F5`), datasets bitemporales (`DS1`/`DS2`), y tablas honestas de certificación controlada Mode A (`0` campañas completas `DS1`/`DS2` ejecutadas aún; `Mode B 2024+` `100 %` sellado).

```mermaid
flowchart LR
    M["docs/research/*.md (4 memorias vivas)"] --> G["scripts/build_research_memories_site_data.py"]
    G --> R["site/data/research_memories.json"]
    R --> VR["site/view-research.mjs (Memorias I+D, 0 innerHTML)"]
    P["site/physics.mjs (Springs, FLIP, Magnetic Scrubber, Gliding Pill)"] --> VR
    P --> VM["site/view-method.mjs (Pila 9 nodos + Explorador 500M/1B/4B)"]
    C["site/atlas.mjs (Familias F1..F5, DS1/DS2, Blackwell 4B, Recibos #3240)"] --> VM
    A["site/data/observatory.json"] --> E["site/app.js + Vistas uPlot"]
    VR --> E
    VM --> E
```

---

## Arquitectura del Frontend y Contratos de Seguridad

- **Cero dependencias externas en tiempo de ejecución (`CSP: default-src 'self'`):** Tipografías autoalojadas en `fonts/` (`Newsreader`, `Atkinson Hyperlegible Next` y `Atkinson Hyperlegible Mono` en `.woff2`) y motor gráfico [`vendor/uplot/`](vendor/uplot/LICENSE) (`uPlot 1.6.32`). Cero etiquetas `<script>` o `<style>` en línea, cero atributos HTML `style="..."` y cero `innerHTML`.
- **Motor de física de interfaz (`physics.mjs`):** Integrador de muelles amortiguados en `requestAnimationFrame` con preservación de velocidad al vuelo, resistencia hiperbólica *rubber-band*, proyección de inercia *flick* y continuidad espacial FLIP (`transform`-only, `CLS = 0`), con salto instantáneo automático bajo `@media (prefers-reduced-motion: reduce)`.
- **Estado reproducible en la URL ([`urlstate.mjs`](urlstate.mjs)):** El fragmento `#vista=...` codifica pestaña activa (`investigacion`, `metodo`, `campana`, etc.), documento (`doc`), capítulo (`sec`), búsqueda (`q`), filtro de ola (`ola`), mercado, serie y ventana temporal sin recargar la página.
- **Accesibilidad:** Navegación completa por teclado (`ArrowLeft`, `ArrowRight`, `Home`, `End` en `[role="tablist"]`, `[role="radiogroup"]` y `[role="slider"]`; `/` para buscar y `Esc` para limpiar en `Memorias I+D`), contraste WCAG AA en tema claro y oscuro y soporte `forced-colors`.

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

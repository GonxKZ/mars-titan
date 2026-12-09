# Reproducibilidad Criptográfica en Google Drive y Bitácora Operativa

> **Resumen ejecutivo:** Todos los datos, el código empaquetado, los **`30` modelos históricos completos** (con sus checkpoints, predicciones `PRE`/`POST`, recibos y telemetría) y los respaldos de checkpoints pausados en DGX residen replicados en **`gdrive2:mars-titan-v14/`** con verificación criptográfica `SHA-256` sin errores (`sha256_verified_all = True`). Este documento detalla la estructura exacta de almacenamiento, los comandos reproducibles de verificación y la bitácora transparente de todos los incidentes operativos registrados durante la campaña y sus soluciones definitivas.

---

## 1. Mapa exacto de almacenamiento y artefactos (`gdrive2:mars-titan-v14/` y local)

### 1.1 Jerarquía oficial en Google Drive (`gdrive2:mars-titan-v14/`)

| Ruta en Google Drive | Contenido exacto | Integridad verificada |
|---|---|---|
| `gdrive2:mars-titan-v14/data/dataset_v14_complete/` | Los **4 universos oficiales** (`US/modern`, `US/century`, `CN/modern`, `CN/century` + `431` cripto integrados en los almacenes y `18/18` bloques verificados; excluyendo `CRYPTO` independiente y `holdout_2024`). `59/59` fragmentos (`5.223` ficheros, `85,043 GiB` brutos → `49,081 GiB` comprimidos `zstd -1`). | `MANIFEST.sha256` (`9b68c4077c6bb2cb…`) + `BUNDLES.json` · `5.154` verificaciones SHA-256 (`0` problemas) · `rclone check`: `0 differences found`. |
| `gdrive2:mars-titan-v14/code/v14-20261201-4uni/repo.tar.gz` | Archivo limpio del código fuente generado con `git archive` (sin `.git`, sin `.so`, sin `holdout_2024`), actualizado tras el despliegue de Ola 1 (`aba58f7b`), acompañado de su fichero de suma `repo.tar.gz.sha256`. | Versión Ola 1 (`aba58f7b`): SHA-256 `5893dcf0cc15df9b552114b4c991f19b6c1ec9c7bae9d70393ebd2b5a5e5d462`, MD5 `a3ae2e1919ec26554e346027ed0caba8` *(versión previa `e8e59e8c`: `5.772` entradas, `40.368.079 B`, SHA-256 `1f2960b8a1bdacbe…`)*. |
| `gdrive2:mars-titan-v14/final_classified_models/` | Archivo clasificado automático de los **`30` modelos completados** organizados como `<Familia>/<Modelo>/<Mercado__brazo>/seed_<N>/`, con `INDEX.json`, `INDEX.md`, `best_model.pt`, `swa_model.pt`/`.best.pt`, NPZ `PRE` y `POST`, configuración, recibo, telemetría y `SHA256SUMS.txt` por hoja. | **`30/30` modelos con `sha256_verified = True`** (`hash_mismatches = []`), `30/30` checkpoints, `30/30` PRE NPZ y `30/30` POST NPZ (`INDEX.json` `2026-12-02T03:30:34Z`, re-verificado a las `06:27 CET`: `files_changed_total=0, synced=True`). |
| `gdrive2:mars-titan-v14/runs/v14-4u-20261201/` | Estado vivo sincronizado cada `300 s` por los relevos de Colab (`f1` hasta `push_seq = 268`, `f3` hasta `push_seq = 150`, incluyendo checkpoints `jepa_done_*.pt` y pausas limpias `relay_deadline`). | `_SYNC_OK.json` atómico por pulso de subida (`0` pérdida de datos en cierres de relevo). |
| `gdrive2:mars-titan-v14/backups/dgx_paused_20261202_0615/` | Respaldo explícito de los checkpoints en curso (`56/56` ficheros = `2,668 GiB`) y estado de `campaign_v14_dgx` (`2,674 GiB` totales) al pausar la DGX el `2026-12-02` para liberar la GPU a la verificación CUDA de Ola 2 y al estudio `2020–2023`. | `rclone check --one-way`: **`0 differences found` (`106 matching files`)**, incluyendo `V12_7_DFL_SYMP_MOE US moderno` `last_checkpoint.pt` (`210,75 MB`, SHA-256 `53ddf261…`) y `.best.pt` (`70,09 MB`). |

### 1.2 Rutas locales de operación y servicios `systemd` de usuario

- **Repositorio principal de desarrollo:** `/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt` (rama `mmarrs-titan`, `HEAD = aba58f7b`).
- **Árbol de trabajo de producción (`worktree_prod`):** `/home/gpic/.local/state/mars-titan/campaign_v14_dgx/worktree_prod` (aislado del árbol de desarrollo para evitar interferencias mientras se editan parches).
- **Staging local del archivo clasificado:** `/home/gpic/.local/state/mars-titan/v14_classified_archive/` (enlaces duros locales sin duplicación de disco + `INDEX.json` / `INDEX.md`).
- **Servicios `systemd` de usuario (`~/.config/systemd/user/`):**
  - `v14-colab-watcher.service`: vigilancia, relevos `22,5 h` y caza automática `100 % G4` (`--gpu-priority G4`, `--ccu-cap 2900 --ccu-reserve 40`, `--new-retry-seconds 300`, wrapper `colab_ipv4`).
  - `v14-dgx-companion.service`: ejecución local en DGX GB10 (`--workers 2`, `MemoryMax=96 GiB`, `NVIDIA_TF32_OVERRIDE=0`, `MARS_TITAN_ALLOW_TF32=0`, MPS activo).
  - `v14-classified-archiver.timer` / `.service`: clasificación y sincronización incremental cada `30 min` hacia `gdrive2:mars-titan-v14/final_classified_models/` con guarda de espacio libre (`--min-free-gib 25.0 --verify`).

---

## 2. Comandos reproducibles de verificación criptográfica y sello temporal

Los siguientes comandos son estrictamente de solo lectura y permiten a cualquier revisor comprobar de forma independiente la integridad de los artefactos:

```bash
# 1. Verificar integridad SHA-256 de TODOS los modelos clasificados en disco local
cd /home/gpic/.local/state/mars-titan/v14_classified_archive
for f in $(rg --files -g 'SHA256SUMS.txt'); do
  (cd "$(dirname "$f")" && sha256sum -c --quiet SHA256SUMS.txt) || echo "FAIL: $f"
done

# 2. Verificar coincidencia exacta local <-> Google Drive (solo lectura, cero borrados)
rclone check \
  /home/gpic/.local/state/mars-titan/v14_classified_archive \
  gdrive2:mars-titan-v14/final_classified_models \
  --one-way

# 3. Verificar estado del índice clasificado y que el 100% de hojas tienen SHA-256 válido
python3 -c '
import json
d = json.load(open("/home/gpic/.local/state/mars-titan/v14_classified_archive/INDEX.json"))
print("total_models:", d["summary"]["total_models"],
      "sha256_verified_all:", d["summary"]["sha256_verified_all"],
      "generated_utc:", d["generated_utc"])
assert d["summary"]["sha256_verified_all"] is True
assert all(e["sha256_verified"] and not e["hash_mismatches"] for e in d["entries"])
'

# 4. Verificar sello temporal < 2024-01-01 (epoch_day < 19723) en el dataset canónico
/home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
  /home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/sync_and_classify_v14_drive.py \
  --verify --drive-remote gdrive2:mars-titan-v14

# 5. Verificar commit de Ola 1 y puerta de pruebas CPU sin PYTHONPATH adicional
cd /home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt
git rev-parse HEAD
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
  /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -q \
  tests/training/test_v14_p0_numerical_stability.py \
  tests/models/test_v14_lifecycle_erank_differential.py \
  tests/training/test_v14_property_based_invariants.py
```

---

## 3. Bitácora operativa de incidentes reales y resoluciones definitivas

Mantener un registro honesto de los problemas de infraestructura encontrados durante una campaña multi-GPU de varios días forma parte esencial de la reproducibilidad de ingeniería:

### Incidente 1 — Caída de resolución DNS IPv6 del proveedor de internet (`2026-12-01 ~22:26 CET`)

- **Síntoma y riesgo:** El servidor DNS IPv6 asignado automáticamente por el operador (`2a0c:5a80:0:2::1`) dejó de resolver correctamente los dominios de Google (`colab.research.google.com`, `oauth2.googleapis.com`), amenazando con provocar falsos errores de latido (*stale heartbeat*) y un cierre prematuro indeseado del nodo activo `f1` en mitad de su relevo.
- **Solución definitiva aplicada (`#1412`):**
  1. Reconfiguración permanente de la interfaz de red mediante `nmcli` ignorando el DNS automático IPv6/IPv4 del operador y fijando servidores IPv4 públicos redundantes (`1.1.1.1 9.9.9.9 8.8.8.8`), verificada con `resolvectl status`.
  2. Mantenimiento del envoltorio `colab_ipv4` (`/home/gpic/.local/state/mars-titan/colab_v14_watcher/colab_ipv4`), que antepone siempre direcciones `AF_INET` (IPv4) en `socket.getaddrinfo` antes de invocar `colab_cli`.
  3. Limpieza atómica de las marcas transitorias de error en `watcher_state.json` y reinicio seguro de `v14-colab-watcher.service`.
- **Resultado verificado:** **`0` errores DNS** sostenidos desde las `22:26 CET`; el nodo `f1` se salvó sin interrupciones (`anchor_restarted node=f1`), completó `#23`–`#28` y cerró limpiamente su relevo de `22,694 h` (`forced=False`, `push_seq=268`, `0` pérdida de datos).

### Incidente 2 — Trashing de *swap* en memoria unificada `DGX GB10` con `--workers 3` (`2026-12-01 21:20–21:33 CET`)

- **Síntoma y causa raíz (`#1401`):** Al escalar `v14-dgx-companion.service` a `--workers 3` coincidiendo con `3` paneles `US` simultáneos (`V12_7 US continuo` con pico `26,5 GiB`, `V12_6 US continuo` y `V12_6 US moderno`) y procesos externos del host compartiendo los mismos `121 GiB` de memoria unificada LPDDR5X, el *swap* subió al `84 %` (`54/63 GiB`), `vmstat` registró **`185 MB/s` de trasiego (`si + so`)** y `29 %` de espera I/O (`wa`), desplomando la utilización mediana de la GPU a **`2 %`**.
- **Solución definitiva (`#1405`):** Reducción limpia de `--workers 3` a **`--workers 2`** en `v14-dgx-companion.service` (conservando `MemoryMax = 96 GiB` y limpiando los contadores de reinicio planificado a `crashes = 0` bajo bloqueo de cola).
- **Impacto medido `ANTES → DESPUÉS` (`21:26 → 21:32 CET`):**
  - RAM disponible en el host: `36 GiB → 88 GiB` (**`+52 GiB`**).
  - Uso de *swap*: `54 GiB → 30 GiB` (**`-24 GiB`**).
  - Trasiego de *swap* (`si + so`): `185 MB/s → 0,29 MB/s` (**`-99,8 %`**).
  - Espera de disco (`wa`) y procesos bloqueados (`b`): `wa = 29 %, b = 18 → wa = 2 %, b = 0`.
  - Utilización de la GPU `GB10`: mediana `2 %` (`12 %` puntual) → **`46–94 %` (mediana `51 %`)** con `0` OOM y `0` trabajos fallidos.

### Incidente 3 — Lección de módulos mezclados en `worktree_prod` (`2026-12-02 03:28–06:05 CET`)

- **Síntoma y causa raíz (`#1446`, `#1449`):** A las `03:28 CET` se actualizó `worktree_prod` mediante *fast-forward* (`e8e59e8c → aba58f7b`) mientras el supervisor `v14-dgx-companion.service` (`PID 426781`, arrancado a las `21:27 CET`) seguía vivo en memoria con el módulo antiguo `dl_lifecycle_masterpiece_sota` cargado en `sys.modules`. Al arrancar un nuevo trabajo (`V12_7_DFL_PARETO_APEX US continuo` y `V12_7_DFL_SYMP_MOE US continuo`), el código nuevo en disco intentó pasar el parámetro `min_abs_erank` a la clase antigua en memoria, lanzando `TypeError: AdaptiveConvergenceConfig.__init__() got an unexpected keyword argument 'min_abs_erank'`.
- **Resolución y regla operativa permanente:** Reinicio limpio de `v14-dgx-companion.service` sobre `aba58f7b` y restablecimiento atómico de los trabajos afectados a `pending` (`crashes = 0`), verificado con ambos trabajadores entrenando en GPU sin `TypeError`. **Regla permanente adoptada:** nunca actualizar en caliente el código de un `worktree_prod` mientras haya procesos Python persistentes leyendo de ese directorio sin un reinicio planificado atómico en frontera de checkpoint (o alternativamente usar directorios de versión inmutables por *release*).

### Incidente 4 — Escasez de stock `503` en Colab y prioridad `100 % G4` (`2026-12-02 02:02–06:05 CET`)

- **Contexto:** Tras cerrar limpiamente tanto `f3 relay_1` (`12,692 h`, `push_seq = 150`) como `f1 relay_1` (`22,694 h`, `forced = False`, `push_seq = 268`, completando `#27` y `#28` `3MEM_M8 CN/US moderno`), Google Colab comenzó a devolver `503 Service Unavailable` al intentar asignar nuevos entornos (`Active assignments: 0`, consumo `0,00 CCU/h`).
- **Decisión operativa (`#1448`, `#1449`):** En lugar de alternar el `50 %` de los reintentos hacia `H100` (`18,05 CCU/h`, menor VRAM para `XL_4B`), se verificó en [`scripts/colab_g4_relay_watcher_v13.py`](../../../scripts/colab_g4_relay_watcher_v13.py) (líneas 452–454) que `--gpu-priority` exige tipos de GPU distintos y se configuró **`--gpu-priority G4`** (**`100 % G4`** en los 5 nodos `f1..f5`, respetando el suelo de seguridad `--new-retry-seconds 300`). De este modo `v14-colab-watcher.service` sigue cazando nodos `G4` automáticamente ya arrancando de forma nativa sobre el nuevo `repo.tar.gz` (`aba58f7b`), mientras el presupuesto se preserva intacto (`2.602,06 CCU` disponibles).

### Incidente 5 — Vigilancia preventiva de disco raíz `/` (`2026-12-02 01:26–06:27 CET`)

- **Contexto:** Actividades de compilación externas a nuestro proyecto en el mismo servidor provocaron oscilaciones bruscas en el espacio libre de `/` (`151 GiB → 99 GiB → 51 GiB → 71–72 GiB` libres), mientras el crecimiento neto de nuestros artefactos V14 fue mínimo (`+1,3 GiB`).
- **Medidas:** El archivador mantiene activa la guarda *fail-closed* `--min-free-gib 25.0`, todos los datos activos V14 (`108,2 GiB` entre `dataset_v14_complete`, `v14_classified_archive` y `campaign_v14_dgx`) están estrictamente inventariados, y se identificaron en modo solo-lectura `~4,8–5,5 GiB` de artefactos antiguos V13 como candidatos seguros de poda únicamente bajo autorización explícita, sin tocar jamás ficheros externos al proyecto.

### Incidente 6 — Desfase del fichero *sidecar* `repo.tar.gz.sha256` en Drive (`2026-12-02 06:15–06:19 CET`)

- **Síntoma y causa raíz (`#1459`):** Al adquirir `f1` un entorno `G4` a las `05:15:24Z`, el arranque *fail-closed* abortó en el paso `code` (`the code archive does not match its SHA-256`, `0,71 CCU` consumidas) porque `repo.tar.gz` se había actualizado con Ola 1 (`aba58f7b`, SHA-256 `5893dcf0…`) mientras el fichero acompañante `repo.tar.gz.sha256` en Drive conservaba todavía el hash anterior (`1f2960b8…`).
- **Resolución y regla operativa permanente:** Se actualizó de inmediato `gdrive2:mars-titan-v14/code/v14-20261201-4uni/repo.tar.gz.sha256` a `5893dcf0cc15df9b552114b4c991f19b6c1ec9c7bae9d70393ebd2b5a5e5d462  repo.tar.gz` (verificado con `rclone cat`). **Regla permanente:** todo despliegue de código a Google Drive (incluida la Ola 2) debe subir y verificar conjuntamente el par inseparable `repo.tar.gz` + `repo.tar.gz.sha256`. Por el lado positivo, el incidente confirmó empíricamente que el chequeo criptográfico *fail-closed* del arranque de Colab impide ejecutar código sin verificación de integridad.

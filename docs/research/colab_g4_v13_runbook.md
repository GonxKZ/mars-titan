# Guía de operación: campaña v13 en Google Colab G4 (RTX PRO 6000, 96 GB)

Cómo se lanzan, vigilan, relevan y paran los nodos de Colab de la campaña v13 desde la DGX.
Todo se hace con la CLI de Colab (orden `colab`) y con `rclone` contra Google Drive. La rama no
está en GitHub: el código viaja a Drive como un fichero.

| Pieza | Fichero | Dónde corre |
| --- | --- | --- |
| Vigilante de relevos | `scripts/colab_g4_relay_watcher_v13.py` | DGX |
| Arranque de la máquina | `scripts/colab_g4_bootstrap_v13.sh` | dentro de la VM de Colab |
| Generador de cuadernos | `scripts/make_colab_g4_notebooks_v13.py` | DGX |
| Cuadernos | `notebooks/colab_g4_v13_f{1..5}_*.ipynb` | kernel de Colab |
| Pruebas | `tests/ops/test_colab_g4_relay_watcher_v13.py` | DGX, sin Colab ni GPU |

Los cuadernos y el orquestador antiguos (`notebooks/colab_rtx_pro_6000_*.ipynb`,
`scripts/colab_rtx_pro_6000_relay_orchestrator.py`) no se usan: clonan una rama que no existe
en GitHub.

Reglas que estas piezas hacen cumplir y que no se desactivan:

- Solo GPU **RTX PRO 6000, capacidad de cómputo 12.0, >= 88 GB**; en otra máquina el arranque
  falla y el vigilante para la sesión.
- **FP32 estricto**: `NVIDIA_TF32_OVERRIDE=0`, sin TF32 ni autocast; se comprueba con una
  multiplicación de matrices contra una referencia en float64.
- **Datos anteriores a 2024-01-01** (día época < 19723) y ningún nombre con `holdout_2024`: se
  comprueba al hacer el manifiesto, antes de descargar y después de descargar.
- **Tope de 2.000 CCU** con reserva; sesiones de 24 h como máximo, relevo a las **22,5 h**.

## 1. Herramientas instaladas en la DGX

| Herramienta | Versión | Cómo se instaló | Comprobación |
| --- | --- | --- | --- |
| CLI de Colab | google-colab-cli 0.8.0 | `uv tool install google-colab-cli` | `colab version` |
| rclone | v1.76.0 (linux-arm64) | binario oficial en `~/.local/bin/rclone` | `rclone version` |

El zip de rclone se verificó contra el `SHA256SUMS` oficial de la versión
(`ee169016675e23a69d77240565133ff7dbc9b33d16fa8f7053d4af39f1eaeb78`) y la firma PGP de ese
fichero es correcta (clave `FBF737ECE9F8AB18604BD2AC93935E02FF3B54FA`).

Dentro de la VM el arranque instala sus propios binarios x86-64 con la suma fijada en el
script: rclone v1.76.0 (`b00f00b3…46df7`) y uv 0.12.21 (`23f02075…c52c0`).

### Banderas reales de la CLI (0.8.0)

Comprobadas con `colab --help` y `colab help <orden>`; no hay más banderas que estas.

| Orden | Banderas |
| --- | --- |
| global | `--auth {oauth2,adc}` (por defecto **oauth2**), `-c/--client-oauth-config`, `--config`, `--logtostderr` |
| `colab new` | `-s NOMBRE`, `--gpu {T4,L4,G4,H100,A100}`, `--tpu`, `--high-mem` |
| `colab exec` | `-s`, `-f FICHERO` (`.py` o `.ipynb`), `--timeout SEG` (silencio máximo; 0 = sin límite; por defecto 30), `--env CLAVE=VALOR`, `--output-image` |
| `colab run` | `-s`, `--gpu`, `--tpu`, `--high-mem`, `--keep`, `--timeout`, `--env`, `script [args]` |
| `colab ssh` | `-s`, `-i/--identity CLAVE`, `--proxy-mode`, `--gpu`, `--tpu`, `--high-mem`, `--rm`, `-- ORDEN` |
| `colab upload` | `-s`, `LOCAL REMOTO` (un fichero) |
| `colab download` | `-s`, `REMOTO LOCAL` (un fichero) |
| `colab ls` | `-s`, `[ruta]` (por defecto `content`) |
| `colab status` | `-s` |
| `colab sessions` | (ninguna) |
| `colab stop` | `-s` |
| `colab log` | `-s`, `-n N`, `-t TIPO`, `-o FICHERO` (`.ipynb`, `.md`, `.txt`, `.jsonl`) |
| `colab url` | `-s`, `--host`, `--open` |
| `colab install` | `-s`, `-r requirements`, `paquetes…` |
| `colab drivemount` | `-s`, `[ruta]` — interactivo, **no se usa** |
| `colab auth` | `-s` — credenciales de GCP dentro de la VM, interactivo, **no se usa** |
| `colab whoami` | (ninguna; orden oculta de diagnóstico) |
| `colab usage` | (ninguna): saldo de CCU, consumo por hora y sesiones activas |

Detalles que importan y que el vigilante ya tiene en cuenta:

- `colab status -s X` y `colab stop -s X` **salen con código 0 aunque la sesión no exista**;
  hay que leer el texto (`[colab] Session 'X' not found.`).
- `colab new -s X` sobre un nombre que ya existe crea **otra** máquina y deja huérfana la
  anterior, que sigue gastando. El vigilante mira siempre `colab status` antes de crear y, si la
  sesión existe, la adopta.
- `colab exec` guarda en `~/.config/colab-cli/history/` el código y la salida de cada ejecución,
  y `--env` se inyecta como código: **nunca pases secretos por `colab exec`**.
- `colab ssh` necesita `~/.ssh/id_ed25519.pub` o `-i`; en la DGX no hay ninguna clave con ese
  nombre. El vigilante **no usa ssh**. Para entrar a mano:
  `ssh-keygen -t ed25519 -N "" -f ~/.ssh/colab_g4_ed25519` y luego
  `colab ssh -s f1 -i ~/.ssh/colab_g4_ed25519 -- nvidia-smi`.

## 2. Autorización única (la haces tú, una sola vez, en tu terminal)

Hazlo en una terminal del escritorio de la DGX (no por ssh): las dos órdenes abren o piden un
navegador y el token de Colab se guarda en el llavero de GNOME.

**a) Drive para rclone, remoto `gdrive`:**

```bash
rclone config create gdrive drive scope=drive.file
```

Se abre el navegador: entra con la cuenta de Google del Drive y acepta. Comprueba con
`rclone about gdrive:` (debe mostrar la cuota, sin error; `rclone lsd gdrive:` también vale y
al principio no lista nada). `scope=drive.file` hace que rclone
solo vea lo que rclone ha subido: es justo lo que hace falta y limita el daño si la credencial
se filtrara. Todo lo que lea la campaña tiene que subirse con este mismo remoto.

**b) CLI de Colab (oauth2 con navegador; no hace falta gcloud):**

```bash
colab sessions
```

Imprime una dirección: ábrela, entra con la cuenta que tiene las unidades de cómputo, acepta
los permisos (los pide el cliente OAuth del SDK de Google: perfil, correo, cloud-platform,
colaboratory y drive.file) y pega en la terminal el código que muestra Google. Debe terminar
con `[colab] No active sessions found on server.`

Comprueba que quedó guardado:

```bash
colab sessions     # ya NO debe pedir el código
colab whoami       # tu correo y el alcance .../auth/colaboratory
colab usage        # saldo de CCU
```

Si vuelve a pedir el código o avisa `Could not save the OAuth token to the OS keyring`, esa
terminal no llega al llavero: repítelo desde una terminal del escritorio con la sesión abierta.
El vigilante necesita el llavero desbloqueado mientras corre (bloquear la pantalla no molesta;
cerrar la sesión del escritorio sí).

## 3. Qué hay que subir a Drive antes de lanzar

Disposición en Drive (carpeta `gdrive:mars-titan-v13`):

```text
code/<campaña>/repo.tar.gz (+ repo.tar.gz.sha256)     el repositorio, como fichero
data/dataset_v13_launch/…                             store/, blocks/ y MANIFEST.sha256
runs/<campaña>/<nodo>/…                               resultados (los escribe cada VM)
kernels/native/<clave>.tar.gz                         librería nativa compilada en Colab
kernels/triton/<clave>-<nodo>.tar.gz                  caché de kernels Triton por nodo
```

Órdenes (desde la raíz del repositorio; `PY` es el Python del entorno de la DGX):

```bash
CAMP=v13-20261130
STAGE=$HOME/.local/state/mars-titan/colab_g4_v13/staging/$CAMP
V13=$HOME/.local/state/mars-titan/dataset_v13_launch

# 1. Código: árbol de trabajo (seguido + sin seguir no ignorado), determinista, con SHA-256.
$PY scripts/colab_g4_relay_watcher_v13.py pack-code --out $STAGE/code --campaign-id $CAMP
rclone copy $STAGE/code/$CAMP gdrive:mars-titan-v13/code/$CAMP --progress

# 2. Datos: el manifiesto es la lista de lo que viaja. Falla si algún nombre lleva holdout_2024.
$PY scripts/colab_g4_relay_watcher_v13.py data-manifest --data-root $V13 \
    --include store --include blocks --out $STAGE/data/MANIFEST.sha256
rclone copy $V13 gdrive:mars-titan-v13/data/dataset_v13_launch \
    --files-from-raw $STAGE/data/MANIFEST.files --transfers 4 --drive-chunk-size 128M --progress
rclone check $V13 gdrive:mars-titan-v13/data/dataset_v13_launch \
    --files-from-raw $STAGE/data/MANIFEST.files --one-way
# 3. El manifiesto se sube el ÚLTIMO: una VM nunca ve un manifiesto con datos a medias.
rclone copyto $STAGE/data/MANIFEST.sha256 \
    gdrive:mars-titan-v13/data/dataset_v13_launch/MANIFEST.sha256
```

Si el código cambia, repite el paso 1 (misma campaña): cada VM lo detecta por la suma y lo
vuelve a traer en su siguiente arranque. Drive admite 750 GB de subida al día por cuenta.

## 4. Presupuesto: cuántas horas caben

El vigilante cuenta **CCU = horas de sesión × tarifa configurada**, desde `colab new` hasta
`colab stop` (el arranque también gasta). Presupuesto útil = tope − reserva (2.000 − 40 = 1.960),
repartido a partes iguales entre los nodos salvo que se indique `--node-budget f1=…`.

- Un nodo recibe una petición de parada ordenada 24 minutos antes de agotar su parte (el
  lanzador tarda hasta 10 en cerrar bien y luego va el envío final) y se para sin esperar a
  nada cuando la agota. El total nunca supera tope − reserva.
- Además se lee `colab usage`: si el saldo real ha bajado más que el presupuesto útil desde que
  arrancó el vigilante, se para todo aunque la tarifa configurada fuese demasiado baja.
- La tarifa hay que **leerla, no suponerla**: con la primera sesión arrancada, `colab usage`
  muestra `Usage rate: X/hr`. Si no coincide con `--ccu-rate` el vigilante lo avisa
  (`ccu_rate_mismatch`); corrige la tarifa y reinícialo con el mismo `--state-dir`.

Con la tarifa que figura en la documentación anterior (13,08 CCU/h, **sin verificar**) el
ensayo en seco da, para 5 nodos:

```text
node  phase             relay sess    hours       CCU    budget
f1    budget_exhausted      2    2    29.77    389.35    392.00
…     (igual f2…f5)
TOTAL CCU 1946.74 of 1960.00 usable (2000 cap - 40 reserve)
```

Es decir: **5 nodos × 48 h no caben en 2.000 CCU a 13,08 CCU/h** (harían falta unas 3.140).
Caben 29,8 h por nodo con 5 nodos, 37 h con 4 o 48 h con 3. Decide antes de lanzar.

## 5. Ensayo en seco (no toca Colab ni Drive)

```bash
$PY scripts/colab_g4_relay_watcher_v13.py run --campaign-id $CAMP --ccu-rate 13.08 --dry-run
```

Imprime cada orden que ejecutaría (`DRY-RUN: colab new -s f1 --gpu G4` …), simula la campaña con
un reloj propio y termina con la tabla de horas y CCU por nodo. No crea sesiones, no llama a
`colab` ni a `rclone` y no escribe estado.

## 6. Lanzamiento

```bash
systemd-run --user --unit=colab-g4-v13 --collect -p MemoryMax=2G -p MemorySwapMax=0 \
  --working-directory=$PWD -- \
  $PY scripts/colab_g4_relay_watcher_v13.py run \
    --campaign-id $CAMP --nodes f1,f2,f3,f4,f5 \
    --ccu-rate <tarifa leída en colab usage> --ccu-cap 2000 --ccu-reserve 40 \
    --drive-remote gdrive:mars-titan-v13 \
    --colab-bin $HOME/.local/bin/colab --rclone-bin $HOME/.local/bin/rclone
journalctl --user -u colab-g4-v13 -f          # ver lo que hace
```

Por cada nodo el vigilante: comprueba que la sesión no existe, la crea
(`colab new -s <nodo> --gpu G4`), sube el script de arranque, los ajustes del nodo y la
credencial de rclone, y ejecuta el arranque dentro del kernel
(`colab exec -s <nodo> --timeout 0 -f …/v13_anchor.py`). Después consulta cada 2 minutos el
latido de la máquina (`colab download` de `/content/work/state/heartbeat.json`).

Por qué el arranque va por el kernel y no por ssh: Colab mantiene viva una sesión mientras su
kernel está ocupado. La celda del arranque sigue ejecutándose (siguiendo la campaña) hasta que
el nodo termina, así la máquina no se recupera por inactividad; el lanzador y el supervisor van
aparte, en su propia sesión de procesos, y sobreviven aunque el kernel se reinicie.

Opciones útiles: `--workers N` (se pasa al lanzador), `--high-mem`, `--node-budget f5=500`,
`--poll-seconds`, `--set-env V13_CLAVE=valor` (ajustes del arranque, ver apartado 9),
`--state-dir` (por defecto `~/.local/state/mars-titan/colab_g4_v13/<campaña>`).

Parar el vigilante (`systemctl --user stop colab-g4-v13` o Ctrl-C) **no para las sesiones**: lo
dice al salir. Vuelve a lanzarlo con el mismo `--state-dir` y sigue donde estaba, sin crear
sesiones duplicadas.

## 7. Seguimiento

```bash
$PY scripts/colab_g4_relay_watcher_v13.py status --state-dir <dir>   # nodos, horas, CCU
tail -f <dir>/logs/f1.anchor.r1.log                                  # salida del arranque
tail -f <dir>/events.jsonl                                           # todo lo que decide
colab usage                                                          # saldo y consumo reales
colab log -s f1 -n 20                                                # lo que la CLI ha hecho en esa sesión
colab url -s f1 --open                                               # la máquina en el navegador
rclone lsf gdrive:mars-titan-v13/runs/$CAMP/f1/                      # lo que ya está en Drive
```

En el navegador, sube el cuaderno del nodo y ejecuta las celdas 0, 1 y 5 con
`LIVE_PLOTS = True`: pinta pérdidas, normas de gradiente, validación y VRAM leyendo
`telemetry/*.jsonl.gz`. La celda 4 muestra la tabla de kernels del preflight del lanzador
(activo, paridad, aceleración) y la 6 los recibos. Sin navegador, el mismo cuaderno corre con
`colab exec -s f1 --timeout 0 -f notebooks/colab_g4_v13_f1_titans.ipynb` (solo si el vigilante
no está usando ese kernel: un kernel ejecuta una cosa cada vez).

## 8. Relevos, caídas y parada

| Situación | Qué ve el vigilante | Qué hace |
| --- | --- | --- |
| Relevo normal (22,5 h) | latido `finished` + `relay_timeout`, envío final confirmado | `colab stop`, sesión nueva, restaura de Drive y reanuda |
| El lanzador no sale solo | sesión de 23,0 h | pide parada ordenada; si a los 20 min no ha empezado el envío final, o a las 23,5 h en todo caso, `colab stop` y relevo |
| Sesión caída | `colab status`: `not found` | mira el último envío en Drive; crea otra sesión y reanuda |
| Máquina colgada | el latido no cambia en 15 min | `colab stop` y sesión nueva (cuenta como fallo) |
| Arranque fallido (GPU, datos, kernels…) | latido `failed` con el paso y el error, o más de 90 min preparando | `colab stop`; un reintento; al segundo fallo, nodo `failed` |
| Nodo terminado | `finished` + `completed` | `colab stop`; no se vuelve a crear |
| Presupuesto agotado | contador o saldo real | parada ordenada y `colab stop`; nodo `budget_exhausted` |
| `colab new` rechazado | código de salida 1 | reintenta a los 2, 4, 8… min (máx. 30); no cuenta CCU |

Parar nodos a mano, guardando resultados:

```bash
$PY scripts/colab_g4_relay_watcher_v13.py stop --state-dir <dir> --nodes f1,f3   # o sin --nodes: todos
```

El vigilante pide a cada máquina que pare, espera al envío final a Drive, hace `colab stop` y no
la vuelve a crear. **Emergencia** (parar ya, se pierde lo no enviado, como mucho 5 minutos):
la misma orden y a continuación `colab stop -s f1`. Si el vigilante no está corriendo, basta
`colab stop -s <nodo>`. Comprueba siempre con `colab sessions` que no queda nada: una línea
`[?]` es una máquina huérfana que solo se puede cerrar desde la web de Colab
(Entorno de ejecución → Gestionar sesiones).

## 9. Qué hace el arranque dentro de la máquina

`bash /content/colab_g4_bootstrap_v13.sh anchor` (lo lanza el vigilante; a mano también vale con
`colab ssh -s f1 -i <clave> -- bash /content/colab_g4_bootstrap_v13.sh anchor`). Cada paso deja
una marca y no se repite; todo vive en `/content/work` (SSD local), nunca en Drive montado.

1. **Hardware**: GPU, capacidad 12.0, >= 88 GB, disco, RAM y núcleos.
2. **rclone** fijado y verificado; **credencial**: el vigilante saca solo la sección `[gdrive]`
   (`rclone config show gdrive`, sin imprimirla), la sube con `colab upload` y la máquina la
   mueve a `/content/work/secrets/rclone.conf` (permisos 600) y destruye la copia subida. Se
   borra al terminar la sesión (tras el envío final confirmado), si el arranque falla y si otro
   relevo toma el nodo.
3. **Cerrojo**: escribe `_LEASE.json` con el número de relevo. Una máquina antigua que siga viva
   lo ve antes de cada envío, mata su lanzador y deja de escribir.
4. **Código**: baja `repo.tar.gz`, comprueba su SHA-256 y lo descomprime.
5. **Datos**: baja exactamente los ficheros de `MANIFEST.sha256` y calcula el SHA-256 de cada
   uno una sola vez, comparándolo con ese manifiesto **y** con los manifiestos propios del
   conjunto (`store/*/*/manifest.json`, `blocks/*/*/manifest.json`). Exige día < 19723 y
   `float32`. Antes comprueba que caben en el disco.
6. **Resultados anteriores** del nodo: solo los del último envío confirmado.
7. **Entorno**: `uv sync --locked --no-dev` con los extras `cuda research data reinforcement
   optimizers` (torch 2.14.0+cu130, triton 3.8.0).
8. **Verificación**: torch + CUDA + GPU correcta, FP32 estricto, versión de triton, índices de
   universo anteriores a 2024 y `--help` del lanzador.
9. **Kernels propios**: restaura de Drive la caché de Triton (`TRITON_CACHE_DIR`) y la librería
   nativa; si no está, la compila una vez con las mismas opciones que la de la DGX
   (`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DMARS_TITAN_BUILD_SIMULATION=ON
   -DMARS_TITAN_BUILD_EPISODIC_PYTHON=ON -DMARS_TITAN_TORCH_ENVIRONMENT=<entorno>`), comprueba
   que carga con los cargadores del repositorio y la guarda en Drive. Exporta
   `MARS_TITAN_NATIVE_LIBRARY`, `MARS_TITAN_EPISODIC_NATIVE`, `TORCH_CUDA_ARCH_LIST=12.0` y
   `CMAKE_CUDA_ARCHITECTURES=120`. **Si la compilación falla el arranque falla** (código 3, paso
   `native`, registro en `logs/native_build.log` y en Drive `_logs/relay_N/`).
10. **CUDA MPS** y **lanzamiento** en segundo plano de
    `scripts/run_family_campaign_v13_fp32.py --node … --hardware rtx_pro_6000 --data-root …
    --out-root /content/work/runs --campaign-id … --relay-hours <22,5 menos lo ya gastado>`.
11. **Supervisor**: latido cada minuto; cada 5 minutos envía a Drive los ficheros completos (los
    que se están escribiendo esperan al siguiente envío, salvo los registros de solo añadir) y,
    al final, renombra el marcador `_SYNC_OK.json`: una restauración solo ve conjuntos
    confirmados. Al salir el lanzador hace el envío final, lo comprueba con `rclone check` y
    borra la credencial.

Ajustes del arranque (`--set-env` en el vigilante): `V13_UV_EXTRAS` (`all` = todos),
`V13_NATIVE=skip` (no compilar; decide la puerta de kernels del lanzador),
`V13_NATIVE_CMAKE_ARGS`, `V13_REQUIRE_MPS=1`, `V13_LAUNCHER_EXTRA_ARGS`,
`V13_MIN_DISK_GIB`, `V13_PUSH_INTERVAL_S`.

Estados finales del `status.json` del lanzador y cómo se leen (hay una prueba que falla si el
lanzador añade un estado que el arranque no conoce):

| Estado del lanzador | Significado para el vigilante |
| --- | --- |
| `campaign_complete`, `dry_run_complete` | nodo terminado: `colab stop` y fin |
| `relay_complete` | quedan trabajos: relevo (salvo que el motivo sea `ccu_budget`: presupuesto agotado) |
| `workers_failed`, `stopped_with_open_jobs`, cualquier otro | fallo: un reintento y, si se repite, nodo `failed` |

Para parar, el supervisor envía SIGTERM al lanzador (que cierra sus trabajos por su cuenta) y
espera hasta 10 minutos antes de matar el grupo de procesos (`V13_STOP_GRACE_S`). El fichero
`STOP` que el lanzador usa en su carpeta nunca se envía a Drive. Los puntos de control deben
escribirse con fichero temporal y renombrado (los `*.tmp` y `*.partial` nunca se envían).

## 10. Prueba corta antes del lanzamiento real

Un nodo con el lanzador en modo de ensayo (`--dry-run`: preflight, puerta de kernels y trabajos
sintéticos; termina en minutos, así que comprueba toda la cadena menos el relevo). Para ver
también un relevo, quita `--set-env …--dry-run` y deja los límites de 45 minutos:

```bash
$PY scripts/colab_g4_relay_watcher_v13.py run --campaign-id $CAMP-prueba --nodes f1 \
  --ccu-rate 13.08 --ccu-cap 45 --ccu-reserve 5 \
  --relay-hours 0.75 --hard-relay-hours 1.0 --max-session-hours 1.25 \
  --set-env V13_LAUNCHER_EXTRA_ARGS=--dry-run
```

Qué mirar, porque no se ha podido probar sin una sesión real:

1. Que `colab new -s f1 --gpu G4` concede la G4 y cuánto marca `colab usage` (tarifa real).
2. Que el arranque pasa el paso `native`: la imagen de Colab necesita cmake >= 3.24, ninja, un
   compilador con C++20 y las cabeceras de OpenSSL; el script instala cmake/ninja y
   `libssl-dev` si faltan, pero el compilador es el de la imagen.
3. Que CUDA MPS arranca dentro del contenedor (si no, avisa y sigue sin MPS).
4. Que la sesión sigue viva pasada una hora con el kernel ocupado por el arranque.
5. Que tras el relevo la segunda sesión no recompila kernels ni la librería nativa y el
   lanzador reanuda.
6. Tiempo real del arranque completo (descarga de datos + entorno): se descuenta de las 22,5 h.

## 11. Recuperar resultados y problemas frecuentes

```bash
rclone copy gdrive:mars-titan-v13/runs/$CAMP $HOME/.local/state/mars-titan/colab_g4_v13/resultados/$CAMP --progress
```

| Síntoma | Causa y arreglo |
| --- | --- |
| `'colab sessions' failed` al arrancar el vigilante | CLI sin autorizar o llavero bloqueado: apartado 2 |
| `rclone remote 'gdrive' is not configured` | falta el apartado 2a |
| `session_refused … Allocation refused` | sin cupo o demasiadas sesiones: reintenta solo; mira `colab sessions` |
| nodo `failed`: `gpu_check` | Colab dio otra GPU; se paró sin gastar más |
| nodo `failed`: `data` | falta `MANIFEST.sha256`, falta un fichero en Drive o no coincide un SHA-256: apartado 3 |
| nodo `failed`: `native` | no compiló la librería: lee `_logs/relay_N/native_build.log` en Drive |
| `ccu_rate_mismatch` | la tarifa real no es la configurada: corrígela y reinicia el vigilante |
| `foreign_assignments` | hay sesiones de Colab que no son de esta campaña y también gastan |
| latido `fenced` | dos máquinas para el mismo nodo: la antigua se ha parado sola |

Regenerar los cuadernos: `$PY scripts/make_colab_g4_notebooks_v13.py` (con `--check` solo
comprueba). Pruebas: `PYTHONPATH=src:scripts pytest -q tests/ops/test_colab_g4_relay_watcher_v13.py`.


## 12. Cambios de operación tras la prueba real del 30-nov (léelo antes de lanzar)

**Tarifa y máquina medidas:** G4 = 11,20 CCU/h, 48 vCPU, 176 GiB de RAM, 96 GB de VRAM. La GPU se satura con unos 8 entrenamientos: usa `--workers 8` (con 19 el caudal total no sube).

**Los datos viajan en paquetes, no fichero a fichero.** Drive limita las peticiones del cliente compartido de rclone; con paquetes hacen falta ~25 veces menos y cada arranque baja 26 GiB en vez de 60.

```bash
# 1. Manifiesto por fichero (sigue siendo la referencia: un SHA-256 por fichero).
PYTHONPATH=src:scripts python scripts/colab_g4_relay_watcher_v13.py data-manifest --data-root "$V13" \
  --include store/US/modern --include store/US/century --include store/CN/modern \
  --include store/CN/century --include blocks --include grid --out "$STAGE/data/MANIFEST.v3.sha256"
# 2. Paquetes tar+zstd y comprobación byte a byte de cada miembro contra el manifiesto.
python scripts/pack_dataset_bundles_v13.py pack   --data-root "$V13" --manifest "$STAGE/data/MANIFEST.v3.sha256" --out-dir "$STAGE/bundle_out" --target-gib 3
python scripts/pack_dataset_bundles_v13.py verify --manifest "$STAGE/data/MANIFEST.v3.sha256" --out-dir "$STAGE/bundle_out"
# 3. Subida: SIEMPRE en una sola petición por fichero (el cierre de las subidas troceadas es lo
#    que Drive rechaza cuando el cliente compartido está saturado). Índice y manifiesto, al final.
rclone copy "$STAGE/bundle_out/bundles" gdrive:mars-titan-v13/data/dataset_v13_launch/bundles --drive-upload-cutoff 5G --transfers 1
rclone check "$STAGE/bundle_out/bundles" gdrive:mars-titan-v13/data/dataset_v13_launch/bundles --one-way
rclone copyto "$STAGE/data/MANIFEST.v3.sha256" gdrive:mars-titan-v13/data/dataset_v13_launch/MANIFEST.sha256
rclone copyto "$STAGE/bundle_out/BUNDLES.json"  gdrive:mars-titan-v13/data/dataset_v13_launch/BUNDLES.json
```

Si la subida se atasca, reparte los paquetes entre varios procesos `rclone` (cada proceso reintenta como mucho cada 16 s).

**En la máquina:** el arranque ve `BUNDLES.json`, baja los paquetes, comprueba su SHA-256, extrae y vuelve a calcular el SHA-256 de cada fichero contra el manifiesto. `V13_DATA_GROUPS=grid,blocks/CN,store/CN/modern` baja solo esos grupos (un grupo es `grid`, `blocks/<MERCADO>/<bloque>` o `store/<MERCADO>/<parte>`; vale un prefijo). Arranque completo medido: 11 min.

**Si Drive no deja bajar**, empuja los paquetes a la caché de la máquina por ssh (≈ 6 MiB/s) y relanza la preparación: los que ya están con su tamaño no se bajan, y se comprueban igual.

```bash
colab ssh -s f1 -- "mkdir -p /content/work/cache/bundles && cat > /content/work/cache/bundles/NOMBRE.tar.zst" < "$STAGE/bundle_out/bundles/NOMBRE.tar.zst"
```

**Solo hay una conexión ssh por máquina.** Una orden ssh que deja un proceso en segundo plano sin `nohup … > fichero 2>&1 < /dev/null &` ocupa el canal (las siguientes dan 429). El vigilante usa el canal del núcleo (`colab exec`), así que ssh queda libre para mirar.

**Una G4 puede alojar varias familias** (hace falta porque con 11,2 CCU/h solo caben 3 G4 de 48 h):

```bash
--set-node-env "f1:V13_LAUNCHER_EXTRA_ARGS=--blocks $SIX --extra-nodes f2"      # F1 + F2 en la sesión f1
--set-node-env "f3:V13_LAUNCHER_EXTRA_ARGS=--blocks $SIX --extra-nodes f4 --skip V12_5_SCALE_LADDER"
```

**La escalera de tamaños va en su propia G4** (necesita la GPU sola), con otro vigilante, otro identificador de campaña y prefijo de sesión para que los nombres no choquen:

```bash
python scripts/colab_g4_relay_watcher_v13.py run --nodes f3 --campaign-id v13-20261130-ladder --session-prefix lad- \
  --workers 1 --ccu-rate 11.2 --ccu-cap 320 --ccu-reserve 10 --code-archive code/v13-20261130/repo.tar.gz \
  --set-env V13_DATA_GROUPS=grid,blocks/CN,store/CN/modern \
  --set-env "V13_LAUNCHER_EXTRA_ARGS=--blocks $SIX --only V12_5_SCALE_LADDER__CN__moderno__s42 --ladder-max-stretch-hours 9"
```

Medido: 17 M, 135 M, 1,1B y 4B caben (4B usa 78 GiB); 7,27B no cabe en 96 GB en FP32 estricto.

**Cuando Colab niega la G4** (`Service Unavailable`): es falta de máquinas, no la cuenta. El vigilante reintenta cada 5 min como máximo (`--new-retry-cap-seconds`) y adopta una sesión que ya exista con el nombre del nodo, así que también se puede crear a mano con `colab new -s f1 --gpu G4`.

**En los relevos**, los trabajos de la línea V12 paran en frontera de época; un trabajo de familia puede perder la época o el pre-entrenamiento en curso (reanuda desde su último punto de control).

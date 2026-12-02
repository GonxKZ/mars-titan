# Infraestructura *Bare-Metal*, Kernels Triton `FP32` y Gobierno de Presupuesto (`DGX GB10` + `Colab G4`)

> **Resumen ejecutivo:** La campaña MARS-TITAN V14 opera sobre una flota dual de arquitectura **NVIDIA Blackwell** con coste de cómputo optimizado y cero relajación de precisión numérica: (1) estación local **`NVIDIA DGX Spark GB10` (`sm_121`)** de memoria unificada (`128 GB` LPDDR5X, `0 CCU/h`) dedicada a `V12.5`/`V12.6`/`V12.7`, los `16` rivales oficiales y el estudio controlado `2020–2023`; y (2) nodos en nube **`Google Colab G4` (`NVIDIA RTX PRO 6000 Blackwell`, `sm_120`, `96 GB` GDDR7 ECC)** dedicados a `F1`–`F5`, `3MEM_M8`, `OMNI_5FAM` y la escalera exclusiva hasta `XL_4B`. Toda la ejecución impone **`FP32 IEEE` estricto (`allow_tf32=False`)**, cero sincronizaciones CPU↔GPU en el paso *forward*, kernels Triton medidos por arquitectura y forma (`54` formas en `sm_120` con `96,8 %` activos; `18` formas en `sm_121`), y un techo duro presupuestario de **`<= 2.900 CCU`** (`2.602,06 CCU` restantes verificadas a `2026-12-02 06:05 CET`).

---

## 1. Perfiles exactos de hardware (`blackwell_fp32_profile.py`)

Los parámetros físicos de cada plataforma están codificados y auditados en [`src/mars_titan/ops/blackwell_fp32_profile.py`](../../../src/mars_titan/ops/blackwell_fp32_profile.py) (líneas 101–194):

| Especificación | Flota A — `NVIDIA DGX Spark GB10` (`sm_121`) | Flota B — `Colab G4 RTX PRO 6000` (`sm_120`) | Respaldo configurado — `Colab H100` (`sm_90`) *(despriorizado en favor de `100 % G4`)* |
|---|---|---|---|
| **Chip / Arquitectura** | `GB10` · Blackwell `sm_121` (compute `12.1`) | `GB202` · Blackwell `sm_120` (compute `12.0`) | `GH100` · Hopper `sm_90` (compute `9.0`) |
| **Topología de memoria** | **Memoria unificada LPDDR5X** compartida CPU + GPU (`128 GB` nominales / `~121 GiB` útiles) | **GDDR7 ECC dedicada** (`96,0 GB` / `97.887 MiB` totales, `84,0 GB` útiles) | **HBM3 dedicada** (`80,0 GB` totales, `72,0 GB` útiles) |
| **Límite de memoria usable / presupuesto** | `54,0 GB` perfil base (`MemoryMax = 103.079.215.104 B` ≈ `96 GiB` en servicio `systemd` para proteger el escritorio) | `84,0 GB` útiles (`12 GB` reserva para contexto CUDA, asignador y MPS) | `72,0 GB` útiles (`8 GB` reserva) |
| **Multiprocesadores (SMs) / Núcleos CUDA** | `48` SMs · `6.144` núcleos CUDA | `188` SMs · `24.064` núcleos CUDA | `132` SMs · `16.896` núcleos CUDA |
| **Caché L2 / Memoria compartida por SM** | `24 MB` L2 · `128 KB` SMEM/SM (`100 KB` dinámica) | `128 MB` L2 · `128 KB` SMEM/SM (`100 KB` dinámica) | `50 MB` L2 · `228 KB` SMEM/SM (`227 KB` dinámica) |
| **Ancho de banda de memoria** | `273,0 GB/s` | `1.597,0 GB/s` (`5,85×` sobre GB10) | `3.350,0 GB/s` |
| **Rendimiento pico `FP32 IEEE` estricto** | `31,0 TFLOPS` (punto *ridge*: `113,6 FLOP/B`) | `120,0 TFLOPS` (punto *ridge*: `75,1 FLOP/B`) | `67,0 TFLOPS` (punto *ridge*: `20,0 FLOP/B`) |
| **Aceleración `FP32` relativa vs GB10** | `1,0×` (referencia local) | `3,2×` | `2,6×` |
| **Tarifa real / nominal de cómputo** | **`0,00 CCU/h`** (hardware local propio) | **`11,20 CCU/h`** real medida (`13,08` nominal perfil) | `18,05 CCU/h` |
| **Pila de software verificada** | `PyTorch 2.14.0+cu130` · `Triton 3.8.0` · MPS activo | `PyTorch 2.14.0+cu130` · `Triton 3.8.0` · `g++ 13.3.0` OpenMP | `PyTorch 2.14.0+cu130` · `Triton 3.8.0` |

**Implicación clave de la topología unificada en `DGX GB10`:** A diferencia de la `G4` (donde la GPU tiene `96 GB` GDDR7 aislados de la RAM del host), en la `GB10` los tensores CUDA, las cachés de datos CPU, los búferes fijados (*pinned*) y los procesos del sistema operativo compiten por el **mismo presupuesto físico de `121 GiB` LPDDR5X**. Por ello, cualquier sobre-suscripción de trabajadores empuja la memoria del host a *swap* y estrangula la GPU (incidente medido y corregido al bajar de `--workers 3` a `--workers 2`, detallado en [`reproducibilidad_drive_y_bitacora_operativa.md`](../06_operaciones_y_reproducibilidad/reproducibilidad_drive_y_bitacora_operativa.md)).

---

## 2. Contrato estricto `FP32 IEEE` e invariante de cero sincronizaciones

### 2.1 Por qué `FP32 IEEE` estricto (rechazo verificado de `TF32`, `FP16` y `BF16`)

En predicción de retornos bursátiles residuales diarios, las diferencias entre activos ganadores y perdedores son del orden de pocos puntos básicos (`10^{-4}` a `10^{-3}`), mientras que las características acumuladas y las matrices de covarianza abarcan varios órdenes de magnitud. La pérdida de mantisa de `BF16` (`7` bits de mantisa) o `TF32` (`10` bits de mantisa en Tensor Cores) introduce sesgos de redondeo no deterministas y degrada el orden transversal (`Rank IC`) y las ortogonalizaciones factoriales.

El proyecto impone por construcción (`blackwell_fp32_profile.py`, `worker.py:551`, unidades `systemd`):
- `precision = "fp32_strict"`, `torch.float32` como precisión maestra de pesos y activaciones.
- `torch.backends.cuda.matmul.allow_tf32 = False` y `torch.backends.cudnn.allow_tf32 = False`.
- Variables de entorno duras `NVIDIA_TF32_OVERRIDE=0` y `MARS_TITAN_ALLOW_TF32=0`.
- `torch.set_float32_matmul_precision("highest")`, `autocast = False`, `SDPBackend.MATH` y `input_precision="ieee"` en todo `tl.dot` de Triton.
- **Transparencia sobre `FP64`:** determinadas operaciones numéricamente sensibles —la pérdida diferenciable de cartera DFL en `V12.7`, la reducción de `gamma` en `K7`, la proyección PSD polar de 96 iteraciones en `CausalFisherMetricTransport` y las métricas de certificación/calibración `POST`— se elevan explícitamente a **`FP64`** para evitar cancelación catastrófica, sin descender jamás a `FP16`/`BF16`/`TF32`.

### 2.2 Disciplina de cero sincronizaciones CPU↔GPU en el bucle caliente

Cada llamada a `.item()`, `.cpu()`, `.tolist()`, `.numpy()` o a rutinas `cuSOLVER` síncronas (`svd`, `eigh`, `solve` comprobado por sesión) vacía la cola de comandos CUDA y frena la GPU. Para evitarlo:
- El analizador estático `audit_zero_host_syncs` verifica **`TOTAL_FORWARD_SYNC_FINDINGS: 0`** en todos los módulos núcleo de `F1`–`F5`, `3MEM` y `OMNI`.
- El guardián en tiempo de ejecución `ZeroSyncAndCuSolverDispatchGuard` intercepta cualquier sincronización implícita durante las pruebas.
- En el optimizador multi-tensor Triton (`fused_opt_triton_fp32.py`), la transferencia asíncrona de punteros de gradiente e hiperparámetros utiliza un anillo fijado protegido por eventos CUDA (`_PinnedStagingRing`, hasta `64` ranuras, `< 85 KB`), eliminando tanto la sincronización como la corrupción DMA bajo ráfagas de `72` pasos consecutivos (`max_diff = 0,000e+00`).
- Los dos cuellos de botella de sincronización heredados fuera de `F1`–`F5` (`V12.6` banco CPU y `V12.5` `counts.tolist()` en MoE) están explícitamente catalogados y abordados a partir de la Ola 2.

---

## 3. Kernels Triton fusionados `FP32` y aceleración medida en ambas GPUs

Antes de lanzar cualquier campaña, el lanzador ejecuta una puerta de certificación (`kernel_gate.py`) con GPU exclusiva que verifica, para cada pareja `(N, D)` del mercado:
1. **Paridad numérica estricta:** `|fused - reference| <= atol + rtol · |reference|` elemento a elemento y cota L2 relativa en `FP32 IEEE`.
2. **Ganancia estadística real:** un kernel solo permanece activo si el límite superior del intervalo de confianza al `95 %` sobre `9` repeticiones intercaladas no cae por debajo de `0,97×`. Si una forma concreta es más lenta en una arquitectura (por ejemplo, `6/18` formas de `bk_soft_moe_combine` en `sm_121`), se desactiva automáticamente para esa forma exacta manteniendo el resto activo.

### Mediciones reales verificadas desde `kernel_decision_sm_120.json` (`f3`) y `decision_sm_121.json` (`dgx`)

| Kernel Triton `FP32` | `G4 sm_120` (activos / `54` formas) | Mediana / Máx. `sm_120` | Error máx. `sm_120` | `DGX sm_121` (activos / `18` formas) | Mediana / Máx. `sm_121` | Error máx. `sm_121` |
|---|---:|---:|---:|---:|---:|---:|
| **`k1_assoc_delta_scan`** | `54 / 54` | **`20,68×`** / `20,68×` | `2,98e-08` | `18 / 18` | **`35,48×`** / `35,48×` | `2,98e-08` |
| **`k2_unitary_rotor`** | `54 / 54` | **`20,39×`** / **`34,11×`** | `1,67e-06` | `18 / 18` | **`34,40×`** / **`41,66×`** | `1,43e-06` |
| **`k3_xsec_robust_loss`** | `54 / 54` | `1,72×` / `11,96×` | `8,34e-07` | `18 / 18` | `1,88×` / `12,64×` | `7,15e-07` |
| **`k4_rmsnorm_silu_gate`** | `54 / 54` | `1,09×` / `3,57×` | `9,54e-06` | `18 / 18` | `1,84×` / `3,32×` | `9,54e-06` |
| **`k5_birkhoff_attnres_mix`** | `54 / 54` | **`4,33×`** / `7,07×` | `1,67e-06` | `18 / 18` | **`6,80×`** / `7,86×` | `9,54e-07` |
| **`k6_rmsnorm_fp32`** | `54 / 54` | `1,76×` / `4,42×` | `2,86e-06` | `18 / 18` | `1,98×` / `3,89×` | `1,91e-06` |
| **`k7_residual_add_rmsnorm`** | `54 / 54` | `1,44×` / `1,50×` | `2,38e-06` | `18 / 18` | `1,28×` / `1,47×` | `1,91e-06` |
| **`bk_zscore_clip`** | `54 / 54` | `1,29×` / `2,33×` | `1,43e-06` | `18 / 18` | `1,35×` / `2,23×` | `1,43e-06` |
| **`bk_soft_moe_combine`** | `54 / 54` | `1,03×` / `1,18×` | `5,96e-07` | `12 / 18` | `0,93×` / `1,13×` | `9,54e-07` |
| **`bk_pinball_crps`** | `54 / 54` | `1,16×` / `1,17×` | `1,86e-09` | `18 / 18` | `1,15×` / `1,33×` | `9,31e-10` |
| **`bk_neuromod_update`** | `52 / 54` | `1,16×` / `2,96×` | `4,77e-07` | `18 / 18` | `1,53×` / `3,29×` | `4,77e-07` |
| **`hw_pt1_huber_update`** | `35 / 54` | `1,35×` / `3,20×` | `4,77e-07` | `14 / 18` | `1,70×` / `3,55×` | `4,77e-07` |

*(Resumen global en `f3 sm_120`: **`627 / 648` ranuras activas (`96,8 %`)**, `648 / 648` paridades `FP32` aprobadas; en `f1 sm_120`: `539 / 576` activos, `576 / 576` paridades `FP32` aprobadas, pico `34,53×` en `k2_unitary_rotor@10370x1024`. Los kernels `k8_cautious_adamw` y `titans_fused_memory_write` no se conmutan por esta tabla porque los optimizadores multi-tensor y escrituras se gestionan mediante sus propias puertas.)*

### Aceleradores *bare-metal* adicionales verificados (`§22.13.37` y `§22.13.41`)

- **Optimizadores multi-tensor Triton `FP32` (`160` tensores / `4,057M` params en `sm_121`):**
  - `CautiousOrthoGrad(ortho=T, caut=T)`: **`1,787 ms`** p50 (**`46,6×`** frente a `83,3 ms` referencia; `3` lanzamientos CUDA, `0` `cudaMalloc`, `max_abs_diff = 4,768e-07`).
  - `FactoredCautiousAdamWFP32`: **`0,971 ms`** p50 (**`67,3×`** frente a `65,4 ms` referencia; `5` lanzamientos CUDA, `0` `cudaMalloc`, `max_abs_diff = 2,384e-07`).
- **Alineador post-entrenamiento `C++17 + OpenMP` (Pack A `311f66b7`):** compilado con `-O3 -fno-fast-math -ffp-contract=off -fopenmp` (`g++ 13.3.0`), logrando **`4,30×`** de aceleración real (`7,19 s` frente a `30,95 s` en `F1 CN moderno`, `584K` filas, `max |Δpred| = 0,0`, `max |Δq| = 5,684e-14`).
- **Almacén `SessionStore` *zero-copy* + `BlockAugmenter` CSR:** `7,5–15×` más rápido que la carga legacy (`21,60 ms/sesión` en `US moderno`, `20,70 ms/sesión` en `US continuo`, `2,37 ms/sesión` en `CRYPTO` en `GB10`).

---

## 4. Salvaguardas contra fragmentación de VRAM y OOM (incluyendo `XL_4B`)

1. **Asignador CUDA VMM sin fragmentación:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6` fijado **antes** de inicializar CUDA (`train_and_certify_5families_fp32.py:63`), evitando que paneles con número variable de acciones (`N_t` entre `914` y `9.908`) fragmenten la memoria compartida en `GB10` o la GDDR7 en `G4`.
2. **Drenaje exclusivo de trabajadores para `XL_4B` (`7eb9b1df`):** `V12_5_SCALE_LADDER` lleva `exclusive=True` (`queue.py:188-193`); antes de arrancar en `G4 96 GiB`, los trabajadores hermanos drenan limpiamente hasta dejar el 100 % de la GPU libre. Además, `f3` está bloqueado exclusivamente a `G4` (`--node-gpu-priority f3=G4`) porque `H100 80 GiB` carece de holgura para `XL_4B`.
3. **Contabilidad exacta de `XL_4B` (`4.047,753M` params / `826,528M` activos):** una copia `FP32` pesa `15,08 GiB` (pesos + gradientes + primeros momentos `~45,24 GiB`), con `FactoredCautiousAdamWFP32` reduciendo los estados del optimizador a `~8,5 B/param`, `CPUEpochBoundarySWA` manteniendo la copia SWA en RAM del host (`ema_cpu_swa_param_threshold = 0`), `CausalWeightEMA.state_dict(to_cpu=True)` con `0 B` de pico GPU (Ola 1) y actualización EMA de `MC-JEPA` por grupos acotados en bytes (Ola 2, Rango 3) para impedir el pico transitorio de `+15,08 GiB`.

---

## 5. Gobierno presupuestario de Colab (`<= 2.900 CCU`)

El controlador [`scripts/colab_g4_relay_watcher_v13.py`](../../../scripts/colab_g4_relay_watcher_v13.py) impone un techo duro auditado en disco (`--ccu-cap 2900 --ccu-reserve 40` sobre un saldo base de `2.997,21 CCU`, dejando `2.860,00 CCU` utilizables y preservando `~97 CCU` intactas de margen).

- **Política de acelerador vigente (desde `2026-12-02 05:55 CET`):** `--gpu-priority G4` (`100 % G4` en los 5 nodos `f1..f5`, `--new-retry-seconds 300`), evitando malgastar `18,05 CCU/h` en `H100` (`+61 %` más caro que `G4` a `11,20 CCU/h` con menos VRAM).
- **Relevos automáticos sin pérdida de datos:** `--relay-hours 22.5`, `--hard-relay-hours 23.1`, `--max-session-hours 23.5`, sincronización a Drive cada `300 s` (`V13_PUSH_INTERVAL_S=300`) y verificación `V13_MIN_DISK_GIB=140`.
- **Balance real verificado (`colab_ipv4 usage`, `2026-12-02 06:05 CET`, `#1449`):**
  - Saldo real disponible: **`2.602,06 CCU`** (`0,00 CCU/h` de consumo actual mientras busca stock `G4`).
  - Gasto real acumulado de toda la campaña V14 hasta la fecha (`17` modelos G4 completos, incluyendo `F1` 4/4, `F2` 2/2, `F3` 3/3, `F4` 2/2, `F5` 2/2, `3MEM_M8` 2/2, `OMNI_5FAM` 2/2): **`395,15 CCU`** (`396,32 CCU` en libro interno).
  - Margen libre bajo el techo operativo de `2.860 CCU`: **`2.463,68 CCU`** (**`86,1 %` del presupuesto aún disponible**).

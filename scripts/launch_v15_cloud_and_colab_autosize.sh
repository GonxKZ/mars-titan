#!/usr/bin/env bash
# ==============================================================================
# MARS-TITAN V15 (Wave-5) — Lanzador de Producción para Google Cloud, Colab y DGX
# ==============================================================================
# - Precisión pura IEEE-754 FP32/FP64 (#1934): CERO BF16/FP16/FP8/TF32/autocast.
# - Tamaño de red e hiperparámetros SIEMPRE calculados automáticamente a partir
#   del dataset completo elegido (DS1 1926-2023 o DS2 2000-2023) y del hardware
#   real detectado (DGX Spark GB10 <= 117 GiB con /proc/meminfo en vivo,
#   1x/2x RTX PRO 6000 96/192 GiB o H100 80 GiB). NUNCA fija a mano 500M/1B/4B.
# - Sello estricto Mode A (< 2024-01-01) y verificación SHA-256 contra
#   gdrive2:mars-titan-v15/ antes de entrenar.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASET="${V15_DATASET:-ds2}"                 # ds1 (1926-2023) | ds2 (2000-2023)
FAMILIES="${V15_FAMILIES:-F1,F2,F3,F4,F5}"
HARDWARE="${V15_HARDWARE:-auto}"              # auto | dgx_gb10_unified_le117g | 1x_rtx_pro_6000_96g | 2x_rtx_pro_6000_192g | h100_80g
SHARDING="${V15_SHARDING:-auto}"              # auto | ddp | zero2 | fsdp
DRIVE_REMOTE="${V15_DRIVE_REMOTE:-gdrive2:mars-titan-v15}"
DATA_ROOT="${V15_DATA_ROOT:-${REPO_ROOT}/data}"
OUT_DIR="${V15_OUT_DIR:-${REPO_ROOT}/runs/v15_${DATASET}}"
EPOCHS="${V15_EPOCHS:-55}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Uso: bash scripts/launch_v15_cloud_and_colab_autosize.sh [opciones]
  --dataset {ds1|ds2}        Dataset completo para calcular tamaño e hiperparámetros óptimos (defecto: ds2)
  --families F1,F2,...       Familias a entrenar (defecto: F1,F2,F3,F4,F5)
  --hardware TIER            auto | dgx_gb10_unified_le117g | 1x_rtx_pro_6000_96g | 2x_rtx_pro_6000_192g | h100_80g
  --sharding MODE            auto | ddp | zero2 | fsdp
  --data-root DIR            Carpeta local con los datos DS1/DS2 descargados y verificados
  --out-dir DIR              Carpeta de salida de checkpoints, trazas y métricas
  --drive-remote REMOTE      Remoto rclone (defecto: gdrive2:mars-titan-v15)
  --epochs N                 Épocas objetivo (defecto: 55)
  --dry-run                  Valida entorno, hardware, autosizer y comandos sin entrenar
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "ERROR: La opción '$2' requiere un valor." >&2
    usage
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) require_arg $# "$1"; DATASET="$2"; shift 2 ;;
    --families) require_arg $# "$1"; FAMILIES="$2"; shift 2 ;;
    --hardware) require_arg $# "$1"; HARDWARE="$2"; shift 2 ;;
    --sharding) require_arg $# "$1"; SHARDING="$2"; shift 2 ;;
    --data-root) require_arg $# "$1"; DATA_ROOT="$2"; shift 2 ;;
    --out-dir) require_arg $# "$1"; OUT_DIR="$2"; shift 2 ;;
    --drive-remote) require_arg $# "$1"; DRIVE_REMOTE="$2"; shift 2 ;;
    --epochs) require_arg $# "$1"; EPOCHS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; usage; exit 2 ;;
  esac
done

case "${DATASET,,}" in
  ds1|ds2) DATASET="${DATASET,,}" ;;
  *) echo "ERROR: --dataset debe ser 'ds1' o 'ds2' (recibido: ${DATASET})" >&2; exit 2 ;;
esac

if [[ -x "${HOME}/.local/share/mars-titan/dgx-us-py312/bin/python" ]]; then
  PYTHON_BIN="${HOME}/.local/share/mars-titan/dgx-us-py312/bin/python"
else
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Reglas inmutables de precisión exacta FP32/FP64 y estabilidad de memoria
export NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/scripts:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}"

echo "[V15 Wave-5] Dataset=${DATASET^^} | Familias=${FAMILIES} | Hardware=${HARDWARE} | Épocas=${EPOCHS} | DryRun=${DRY_RUN}"
echo "[V15 Wave-5] Remoto respaldo: ${DRIVE_REMOTE} | Salida: ${OUT_DIR}"

# Paso 1: Verificar hardware real, política IEEE FP32 pura y calcular dimensiones óptimas DESDE DS1/DS2
"${PYTHON_BIN}" - "${DATASET}" "${HARDWARE}" "${SHARDING}" "${OUT_DIR}" <<'PYEOF'
import json, pathlib, sys
import torch
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    detect_local_hardware_profile,
    get_hardware_profile,
)

dataset_id, hw_req, shard_req, out_dir = sys.argv[1:5]
knobs = enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
assert all(v == "ieee" for v in knobs.values() if v is not None), f"Non-IEEE knob: {knobs}"

if hw_req == "auto":
    hw = detect_local_hardware_profile()
else:
    smode = None if shard_req == "auto" else shard_req
    use_live = hw_req in ("dgx_gb10_unified_le117g", "gb10_unified_le117g") and pathlib.Path("/proc/meminfo").is_file()
    hw = get_hardware_profile(hw_req, sharding_mode=smode, use_live_meminfo=use_live)

plan = {
    "dataset": dataset_id,
    "autosize_policy": "dynamic_from_full_dataset_never_hardcoded_500m_1b_4b",
    "hardware_profile": hw.profile_id,
    "arch": hw.arch,
    "num_gpus": hw.num_gpus,
    "usable_vram_gb": round(float(hw.usable_vram_gb), 2),
    "is_unified_memory": bool(hw.is_unified_memory),
    "sharding_mode": hw.sharding_mode,
    "ieee_fp32_verified": True,
    "cuda_available": bool(torch.cuda.is_available()),
}
out_path = pathlib.Path(out_dir) / f"v15_preflight_hardware_{dataset_id}.json"
out_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
print("[V15 Preflight OK]", json.dumps(plan))
PYEOF

# Paso 2: Invocar el dimensionador automático sobre el dataset completo (DS1 o DS2)
if [[ "${DATASET}" == "ds1" ]]; then
  DATASET_VERSION="v10_continuo"
else
  DATASET_VERSION="v10"
fi
PREFLIGHT_JSON="${OUT_DIR}/v15_preflight_hardware_${DATASET}.json"
read -r HW_TARGET NUM_GPUS USABLE_VRAM < <(
  "${PYTHON_BIN}" - "${PREFLIGHT_JSON}" <<'PYEOF'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(d["arch"], d["num_gpus"], d["usable_vram_gb"])
PYEOF
)

AUTOSIZE_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/full_dataset_autosize_hpo_fp32.py"
  --master-dataset-version "${DATASET_VERSION}"
  --hardware-target "${HW_TARGET}"
  --precision fp32_strict
  --num-gpus "${NUM_GPUS}"
  --usable-vram-gb "${USABLE_VRAM}"
  --max-unified-mem-gib 117.0
  --epochs "${EPOCHS}"
  --max-assets 0
  --require-full-history
  --v15-scaling
  --materialization-root "${DATA_ROOT}"
  --output-dir "${OUT_DIR}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] Comando autosizer DS1/DS2 (${DATASET^^} -> ${DATASET_VERSION}):"
  printf '  %q' "${AUTOSIZE_CMD[@]}"
  printf '\n'
  "${PYTHON_BIN}" -m py_compile "${REPO_ROOT}/scripts/full_dataset_autosize_hpo_fp32.py" "${REPO_ROOT}/scripts/train_and_certify_5families_fp32.py"
  DRYRUN_CAL_JSON="${OUT_DIR}/v15_dryrun_calibration_${DATASET}.json"
  "${AUTOSIZE_CMD[@]}" --calibrate-scaling-only > "${DRYRUN_CAL_JSON}"
  "${PYTHON_BIN}" - "${DRYRUN_CAL_JSON}" <<'PYEOF'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
champs = d.get("champions", {})
print(f"[DRY-RUN] Calibración guardada en {sys.argv[1]} ({len(champs)} variantes, version={d.get('dataset_version')}, hw={d.get('hardware_target')})")
PYEOF
  echo "[DRY-RUN] Compilación, preflight y calibración dinámica DS1/DS2 100 % OK."
  exit 0
fi

echo "[V15 Wave-5] Ejecutando dimensionamiento automático e hiperparámetros óptimos para ${DATASET^^} (${DATASET_VERSION})..."
"${AUTOSIZE_CMD[@]}"
echo "[V15 Wave-5] Plan óptimo completado para ${DATASET^^}."

#!/usr/bin/env bash
# ==============================================================================
# MARS-TITAN V15 — Lanzador Unificado 100% NVIDIA Blackwell (Strict IEEE FP32)
# ==============================================================================
# Soporta EXCLUSIVAMENTE perfiles NVIDIA Blackwell verificados:
#   - rtx_5050 / sm_120_rtx5050         : Local RTX 5050 (8 GiB, 20 SMs, ZeroCopy)
#   - g4-standard-48 / colab_g4         : 1x RTX PRO 6000 Blackwell (96 GiB, 188 SMs)
#   - g4-standard-96                    : 2x RTX PRO 6000 Blackwell (192 GiB, torchrun)
#   - a4-highgpu / b200_a4              : Contingencia HGX B200 (sm_100, 180 GiB HBM3e)
#   - dgx_gb10_unified_le117g           : Referencia archivada DGX Spark GB10 (sm_121)
#
# PROHIBIDO (fallo cerrado inmediato):
#   - Hopper sm_90 (H100/H200), Ada sm_89, Ampere sm_80 (A100), SKUs sm_120 no
#     verificados (RTX 5060/5070/5080/5090), TF32/BF16/FP16/FP8, fallback CPU
#     silencioso y cualquier ruta/dato Mode B (>= 2024-01-01T00:00:00Z).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASET="${V15_DATASET:-ds2}"                 # ds1 (1926-2023) | ds2 (2000-2023) | dual
FAMILIES="${V15_FAMILIES:-F1,F2,F3,F4,F5}"
MARKET="${V15_MARKET:-ALL}"                   # US | CN | CRYPTO | ALL (US,CN) | ALL_WITH_CRYPTO
SEEDS="${V15_SEEDS:-42}"
HARDWARE="${V15_HARDWARE:-auto}"              # auto | rtx_5050 | g4-standard-48 | g4-standard-96 | a4-highgpu | dgx_gb10_unified_le117g
SHARDING="${V15_SHARDING:-auto}"              # auto | ddp | zero2 | fsdp
DISTRIBUTED_MODE="${V15_DISTRIBUTED_MODE:-shard_workers}"  # shard_workers | ddp
PROFILER_MODE="${MARS_TITAN_PROFILER_MODE:-off}"           # off | lightweight | extreme
MICRO_BATCH="${V15_MICRO_BATCH:-}"
GRAD_ACCUM="${V15_GRAD_ACCUM:-}"
TRAINER_SCRIPT="${V15_TRAINER_SCRIPT:-}"
STAGE="${V15_STAGE:-autosize}"                # preflight | autosize | train_certify | full
DRIVE_REMOTE="${V15_DRIVE_REMOTE:-}"
GCS_URI="${V15_GCS_URI:-}"
DATA_ROOT="${V15_DATA_ROOT:-${MARS_TITAN_SEALED_ROOT:-${REPO_ROOT}/data}}"
OUT_DIR="${V15_OUT_DIR:-${REPO_ROOT}/runs/v15_${DATASET}}"
EPOCHS="${V15_EPOCHS:-55}"
STOP_GRACE_S="${V15_STOP_GRACE_S:-600}"
TRANSFER_BUNDLE="${V15_TRANSFER_BUNDLE:-}"
RESUME=0
DRY_RUN=0
ALLOW_CPU_DRY_RUN=0

usage() {
  cat <<'EOF'
Uso: bash scripts/launch_v15_cloud_and_colab_autosize.sh [opciones]
  --dataset {ds1|ds2}        Dataset completo Mode A (<2024) para autosize/entreno (defecto: ds2)
  --families F1,F2,...       Familias a entrenar (defecto: F1,F2,F3,F4,F5)
  --market {US|CN|ALL}       Mercado FM-8 aislado (defecto: ALL; US y CN nunca se mezclan)
  --seeds CSV                Semillas deterministas (defecto: 42)
  --hardware TIER            auto | rtx_5050 | g4-standard-48 | 1x_rtx_pro_6000_96g | colab_g4
                             | g4-standard-96 | 2x_rtx_pro_6000_192g | a4-highgpu | b200_a4
                             | dgx_gb10_unified_le117g  (Hopper H100/sm_90 y A100 PROHIBIDOS)
  --stage STAGE              preflight | autosize | train_certify | full (defecto: autosize)
  --sharding MODE            auto | ddp | zero2 | fsdp
  --distributed-mode MODE    shard_workers | ddp (defecto: shard_workers en g4-standard-96)
  --profiler-mode MODE       off | lightweight | extreme (defecto: off; validado fail-closed)
  --micro-batch N            Tamaño micro-batch por GPU (validado fail-closed contra el trainer)
  --grad-accum N             Pasos gradient accumulation (en 2x DDP se divide /2 por paridad)
  --trainer-script PATH      Script trainer objetivo (defecto: train_and_certify_5families_fp32.py)
  --data-root DIR            Carpeta local Mode A verificada por ModeAAllowlist
  --out-dir DIR              Carpeta de salida en SSD local (checkpoints atómicos + .sha256)
  --drive-remote REMOTE      Remoto rclone/GCS opcional para sincronización atómica verificada
  --transfer-bundle PATH     Paquete Local-to-Definitive a verificar antes de entrenar
  --epochs N                 Épocas objetivo (defecto: 55)
  --resume                   Reanuda desde último checkpoint atómico con verificación SHA-256
  --dry-run                  Valida entorno, hardware, autosizer y comandos sin entrenar
  --allow-cpu-dry-run        Solo permitido junto a --dry-run en CI CPU (nunca en entreno real)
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
    --market) require_arg $# "$1"; MARKET="$2"; shift 2 ;;
    --seeds) require_arg $# "$1"; SEEDS="$2"; shift 2 ;;
    --hardware) require_arg $# "$1"; HARDWARE="$2"; shift 2 ;;
    --stage) require_arg $# "$1"; STAGE="$2"; shift 2 ;;
    --sharding) require_arg $# "$1"; SHARDING="$2"; shift 2 ;;
    --distributed-mode) require_arg $# "$1"; DISTRIBUTED_MODE="$2"; shift 2 ;;
    --profiler-mode) require_arg $# "$1"; PROFILER_MODE="$2"; shift 2 ;;
    --micro-batch) require_arg $# "$1"; MICRO_BATCH="$2"; shift 2 ;;
    --grad-accum) require_arg $# "$1"; GRAD_ACCUM="$2"; shift 2 ;;
    --trainer-script) require_arg $# "$1"; TRAINER_SCRIPT="$2"; shift 2 ;;
    --data-root) require_arg $# "$1"; DATA_ROOT="$2"; shift 2 ;;
    --out-dir) require_arg $# "$1"; OUT_DIR="$2"; shift 2 ;;
    --drive-remote) require_arg $# "$1"; DRIVE_REMOTE="$2"; shift 2 ;;
    --gcs-uri) require_arg $# "$1"; GCS_URI="$2"; shift 2 ;;
    --transfer-bundle) require_arg $# "$1"; TRANSFER_BUNDLE="$2"; shift 2 ;;
    --epochs) require_arg $# "$1"; EPOCHS="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-cpu-dry-run) ALLOW_CPU_DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; usage; exit 2 ;;
  esac
done

case "${DATASET,,}" in
  ds1|ds2|dual) DATASET="${DATASET,,}" ;;
  *) echo "ERROR: --dataset debe ser 'ds1' o 'ds2' (o 'dual'; recibido: ${DATASET})" >&2; exit 2 ;;
esac

case "${STAGE,,}" in
  preflight|autosize|train_certify|full) STAGE="${STAGE,,}" ;;
  *) echo "ERROR: --stage inválido '${STAGE}' (preflight|autosize|train_certify|full)" >&2; exit 2 ;;
esac

case "${MARKET^^}" in
  US|CN|CRYPTO|ALL|ALL_WITH_CRYPTO) MARKET="${MARKET^^}" ;;
  *) echo "ERROR: --market inválido '${MARKET}' (US|CN|CRYPTO|ALL|ALL_WITH_CRYPTO)" >&2; exit 2 ;;
esac

case "${SHARDING,,}" in
  auto|ddp|zero2|fsdp) SHARDING="${SHARDING,,}" ;;
  *) echo "ERROR: --sharding inválido '${SHARDING}' (auto|ddp|zero2|fsdp)" >&2; exit 2 ;;
esac

case "${DISTRIBUTED_MODE,,}" in
  shard_workers|ddp) DISTRIBUTED_MODE="${DISTRIBUTED_MODE,,}" ;;
  *) echo "ERROR: --distributed-mode inválido '${DISTRIBUTED_MODE}' (shard_workers|ddp)" >&2; exit 2 ;;
esac

case "${PROFILER_MODE,,}" in
  off|lightweight|extreme) PROFILER_MODE="${PROFILER_MODE,,}" ;;
  *) echo "ERROR: --profiler-mode inválido '${PROFILER_MODE}' (off|lightweight|extreme)" >&2; exit 2 ;;
esac

if [[ "${ALLOW_CPU_DRY_RUN}" -eq 1 && "${DRY_RUN}" -ne 1 ]]; then
  echo "ERROR: --allow-cpu-dry-run solo está permitido junto con --dry-run (prohibido fallback CPU en ejecución real)." >&2
  exit 2
fi

# Normalización estricta Blackwell-only (rechazo fail-closed de Hopper/Ada/Ampere/consumer no verificado)
CANON_HW=""
EXPECTED_NUM_GPUS=1
case "${HARDWARE,,}" in
  auto) CANON_HW="auto"; EXPECTED_NUM_GPUS=0 ;;
  rtx_5050|rtx5050|rtx_5050_8gb|sm_120_rtx5050|gb207)
    CANON_HW="rtx_5050_sm120"; EXPECTED_NUM_GPUS=1 ;;
  g4-standard-48|g4_standard_48|1x_rtx_pro_6000_96g|colab_g4|colab_g4_rtx_pro_6000|rtx_pro_6000|rtx_pro_6000_96gb)
    CANON_HW="1x_rtx_pro_6000_96g"; EXPECTED_NUM_GPUS=1 ;;
  g4-standard-96|g4_standard_96|2x_rtx_pro_6000_192g)
    CANON_HW="2x_rtx_pro_6000_192g"; EXPECTED_NUM_GPUS=2 ;;
  a4-highgpu|a4_highgpu|b200_a4|b200|b200_180gb|b200_sm100|hgx_b200|sm_100)
    CANON_HW="b200_sm100"; EXPECTED_NUM_GPUS=1 ;;
  dgx_gb10_unified_le117g|gb10_unified_le117g|dgx_gb10|sm_121)
    CANON_HW="dgx_gb10_unified_le117g"; EXPECTED_NUM_GPUS=1 ;;
  h100*|h200*|gh200*|sm_90*|hopper*|a100*|a10*|a30*|a40*|sm_80*|sm_86*|ampere*|l4|l4_*|l4-*|l40*|sm_89*|ada*|rtx_40*|rtx40*|rtx_30*|rtx30*|t4|t4_*|t4-*|sm_75*|turing*|v100*|p100*|sm_70*|volta*|rtx_5060*|rtx_5070*|rtx_5080*|rtx_5090*|cpu)
    echo "ERROR: Hardware '${HARDWARE}' PROHIBIDO (solo NVIDIA Blackwell verificado: rtx_5050, g4-standard-48, g4-standard-96, a4-highgpu/b200_a4, dgx_gb10)." >&2
    exit 2 ;;
  *)
    echo "ERROR: Perfil --hardware desconocido '${HARDWARE}'." >&2
    usage
    exit 2 ;;
esac

# Resolver intérprete Python (prioridad: .venv del repo -> PYTHON_BIN -> python3)
if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
  :
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "${HOME}/.local/share/mars-titan/dgx-us-py312/bin/python" ]]; then
  PYTHON_BIN="${HOME}/.local/share/mars-titan/dgx-us-py312/bin/python"
else
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Reglas inmutables de precisión estricta IEEE-754 FP32/FP64 (#1934)
export NVIDIA_TF32_OVERRIDE="0"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0"
export MARS_TITAN_PRECISION="fp32_strict"
export MARS_TITAN_AUTOCAST="0"
export MARS_TITAN_ALLOW_TF32="0"
export MARS_TITAN_PRE_2024_DAY_LIMIT="19723"
export MARS_TITAN_PROFILER_MODE="${PROFILER_MODE}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONHASHSEED="42"
export CUDA_MODULE_LOADING="LAZY"
export OMP_WAIT_POLICY="PASSIVE"
export TORCHINDUCTOR_FX_GRAPH_CACHE="1"
export TORCHINDUCTOR_AUTOGRAD_CACHE="1"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/scripts:${PYTHONPATH:-}"

case "${CANON_HW}" in
  b200_sm100)
    export TORCH_CUDA_ARCH_LIST="10.0"
    export CMAKE_CUDA_ARCHITECTURES="100"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
    export OMP_NUM_THREADS="4" MKL_NUM_THREADS="4" OPENBLAS_NUM_THREADS="4"
    export CUDA_DEVICE_MAX_CONNECTIONS="8"
    ;;
  2x_rtx_pro_6000_192g)
    export TORCH_CUDA_ARCH_LIST="12.0"
    export CMAKE_CUDA_ARCHITECTURES="120"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:256"
    export OMP_NUM_THREADS="4" MKL_NUM_THREADS="4" OPENBLAS_NUM_THREADS="4"
    export CUDA_DEVICE_MAX_CONNECTIONS="8"
    export NCCL_P2P_LEVEL="PHB"
    export NCCL_ALGO="Ring"
    export TORCH_NCCL_BLOCKING_WAIT="1"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING="1"
    ;;
  1x_rtx_pro_6000_96g)
    export TORCH_CUDA_ARCH_LIST="12.0"
    export CMAKE_CUDA_ARCHITECTURES="120"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:256"
    export OMP_NUM_THREADS="4" MKL_NUM_THREADS="4" OPENBLAS_NUM_THREADS="4"
    export CUDA_DEVICE_MAX_CONNECTIONS="8"
    ;;
  dgx_gb10_unified_le117g)
    export TORCH_CUDA_ARCH_LIST="12.1"
    export CMAKE_CUDA_ARCHITECTURES="121"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
    export OMP_NUM_THREADS="2" MKL_NUM_THREADS="2" OPENBLAS_NUM_THREADS="2"
    ;;
  *)
    export TORCH_CUDA_ARCH_LIST="12.0"
    export CMAKE_CUDA_ARCHITECTURES="120"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
    export OMP_NUM_THREADS="2" MKL_NUM_THREADS="2" OPENBLAS_NUM_THREADS="2"
    ;;
esac

mkdir -p "${OUT_DIR}"

CHILD_PID=""
sync_verified_to_remote() {
  local allow_best_effort="${1:-0}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  if [[ -z "${DRIVE_REMOTE}" && -z "${GCS_URI}" ]]; then
    return 0
  fi
  "${PYTHON_BIN}" - "${OUT_DIR}" "${CANON_HW}" "${DRIVE_REMOTE}" "${GCS_URI}" <<'PYEOF'
import os
import pathlib
import shutil
import subprocess
import sys

from mars_titan.ops.blackwell_dual_stage_scale import (
    build_gcs_sync_command,
    build_rclone_sync_command,
    build_resume_manifest,
    write_sync_ok_marker,
)

out_dir, tier_id, drive_remote, gcs_uri = sys.argv[1:5]
for stale_name in ("_SYNC_OK.json", "_SYNC_OK.json.sha256"):
    stale_p = pathlib.Path(out_dir) / stale_name
    if stale_p.exists():
        stale_p.unlink()
build_resume_manifest(
    out_dir,
    tier_id=tier_id,
    git_sha=os.environ.get("MARS_TITAN_GIT_SHA", "HEAD"),
)
if drive_remote:
    dest = f"{drive_remote.rstrip('/')}/{os.path.basename(out_dir.rstrip('/'))}"
    cmd = build_rclone_sync_command(out_dir, dest)
    subprocess.run(cmd, check=True)
    write_sync_ok_marker(out_dir, remote_dest=dest, sync_backend="rclone")
if gcs_uri:
    dest_gcs = f"{gcs_uri.rstrip('/')}/{os.path.basename(out_dir.rstrip('/'))}"
    cli = "gcloud" if shutil.which("gcloud") else "gsutil"
    cmd = build_gcs_sync_command(out_dir, dest_gcs, cli=cli)
    subprocess.run(cmd, check=True)
    backend = "gcloud_storage" if cli == "gcloud" else "gsutil"
    write_sync_ok_marker(out_dir, remote_dest=dest_gcs, sync_backend=backend)
PYEOF
  local rc=$?
  if [[ "${rc}" -ne 0 && "${allow_best_effort}" -ne 1 ]]; then
    echo "ERROR: Fallo crítico en sincronización remota verificada (exit=${rc})." >&2
    return "${rc}"
  fi
  return 0
}

_graceful_shutdown() {
  echo "[SIGNAL] SIGTERM/SIGINT recibido — cierre ordenado (gracia=${STOP_GRACE_S}s)..." >&2
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    local waited=0
    while kill -0 "${CHILD_PID}" 2>/dev/null && [[ "${waited}" -lt "${STOP_GRACE_S}" ]]; do
      sleep 2
      waited=$((waited + 2))
    done
  fi
  sync_verified_to_remote 1 || true
  exit 143
}
trap _graceful_shutdown SIGTERM SIGINT

echo "[V15 Blackwell] Dataset=${DATASET^^} | Stage=${STAGE} | Familias=${FAMILIES} | Market=${MARKET} | HW=${CANON_HW} | DryRun=${DRY_RUN}"

# Paso 1: Preflight fail-closed Mode A + Blackwell-only + IEEE-754 + Zero-FTZ PTX + Cache separado
PREFLIGHT_JSON="${OUT_DIR}/v15_preflight_hardware_${DATASET}.json"
"${PYTHON_BIN}" - \
  "${DATASET}" "${CANON_HW}" "${SHARDING}" "${PREFLIGHT_JSON}" "${DATA_ROOT}" \
  "${EXPECTED_NUM_GPUS}" "${DRY_RUN}" "${ALLOW_CPU_DRY_RUN}" "${REPO_ROOT}" <<'PYEOF'
import json
import os
import pathlib
import sys

from mars_titan.v15.contracts.mode_a_allowlist import assert_mode_a_path_tokens_safe

(
    dataset_id,
    hw_req,
    shard_req,
    out_json_str,
    data_root_str,
    exp_gpus_s,
    dry_run_s,
    allow_cpu_dry_s,
    repo_root_str,
) = sys.argv[1:10]
exp_gpus = int(exp_gpus_s)
dry_run = int(dry_run_s) == 1
allow_cpu_dry = int(allow_cpu_dry_s) == 1

assert_mode_a_path_tokens_safe(data_root_str)

import torch

from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.ops.blackwell_dual_stage_scale import run_zero_ftz_preflight_gate
from mars_titan.ops.blackwell_fp32_profile import (
    UnsupportedHardwareError,
    assert_blackwell_hardware_only,
    build_inductor_cache_key,
)
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    detect_local_hardware_profile,
    get_hardware_profile,
)

knobs = enforce_strict_ieee_fp32_knobs(
    enforce_deterministic=True, fill_uninitialized_memory=False
)
if not all(v == "ieee" for v in knobs.values() if v is not None):
    raise RuntimeError(f"Non-IEEE FP32 knob detected: {knobs}")

if not (dry_run and allow_cpu_dry):
    det_target, det_info = assert_blackwell_hardware_only(check_all_visible=True)
    vis_gpus = int(torch.cuda.device_count())
    if exp_gpus > 0 and vis_gpus < exp_gpus:
        raise UnsupportedHardwareError(
            f"Requested {hw_req!r} requires >= {exp_gpus} Blackwell GPU(s); found {vis_gpus}."
        )
    expected_target_map = {
        "rtx_5050_sm120": "sm_120_rtx5050",
        "1x_rtx_pro_6000_96g": "sm_120",
        "2x_rtx_pro_6000_192g": "sm_120",
        "b200_sm100": "sm_100",
        "dgx_gb10_unified_le117g": "sm_121",
    }
    if hw_req != "auto" and det_target != expected_target_map[hw_req]:
        raise UnsupportedHardwareError(
            f"Hardware mismatch: requested {hw_req!r} ({expected_target_map[hw_req]}), "
            f"detected {det_target!r} ({det_info.get('device_name')!r})."
        )
else:
    det_target = "cpu"
    det_info = {"device_name": "cpu_dry_run_only", "vram_gb": 0.0, "sm_count": 0}
    vis_gpus = 0

if hw_req == "auto":
    if dry_run and allow_cpu_dry:
        hw = get_hardware_profile("1x_rtx_pro_6000_96g")
    else:
        hw = detect_local_hardware_profile()
else:
    smode = None if shard_req == "auto" else shard_req
    use_live = (
        hw_req == "dgx_gb10_unified_le117g"
        and pathlib.Path("/proc/meminfo").is_file()
        and not (dry_run and allow_cpu_dry)
    )
    hw = get_hardware_profile(hw_req, sharding_mode=smode, use_live_meminfo=use_live)

cache_arch_map = {
    "rtx_5050_sm120": "sm_120_rtx5050",
    "1x_rtx_pro_6000_96g": "sm_120",
    "2x_rtx_pro_6000_192g": "sm_120",
    "b200_sm100": "sm_100",
    "dgx_gb10_unified_le117g": "sm_121",
}
cache_arch = cache_arch_map.get(hw.profile_id, hw.arch)
cache_info = build_inductor_cache_key(
    sm_arch=cache_arch,
    hidden_dim=256,
    precision="fp32_strict",
    cache_root=pathlib.Path(out_json_str).parent / "cache",
    device_name=hw.device_name,
    sm_count=int(hw.sms),
    vram_gb=float(hw.vram_gb),
    ftz_disabled=True,
)

z_res = run_zero_ftz_preflight_gate(
    repo_root=repo_root_str,
    python_executable=sys.executable,
    dry_run=dry_run,
)

plan = {
    "dataset": dataset_id,
    "autosize_policy": "dynamic_from_full_dataset_never_hardcoded_500m_1b_4b",
    "hardware_profile": hw.profile_id,
    "arch": hw.arch,
    "cache_arch": cache_arch,
    "detected_target": det_target,
    "visible_gpus": vis_gpus,
    "num_gpus": int(hw.num_gpus),
    "usable_vram_gb": round(float(hw.usable_vram_gb), 2),
    "is_unified_memory": bool(hw.is_unified_memory),
    "sharding_mode": hw.sharding_mode,
    "ieee_fp32_verified": True,
    "enable_reflect_ftz": False,
    "zero_ftz_gate_verified": bool(z_res.passed),
    "mode_a_seal_verified": True,
    "cache_key": cache_info["cache_key"],
    "inductor_cache_dir": cache_info["inductor_cache_dir"],
    "triton_cache_dir": cache_info["triton_cache_dir"],
    "cuda_available": bool(torch.cuda.is_available()),
}

out_path = pathlib.Path(out_json_str)
tmp_path = out_path.with_suffix(".json.tmp")
with tmp_path.open("w", encoding="utf-8") as fh:
    fh.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    fh.flush()
    os.fsync(fh.fileno())
os.replace(tmp_path, out_path)
print(f"[V15 Zero-FTZ Gate OK] dry_run={z_res.dry_run} gate={z_res.gate_test_path}")
print("[V15 Preflight OK]", json.dumps(plan))
PYEOF

read -r HW_TARGET NUM_GPUS USABLE_VRAM INDUCTOR_DIR TRITON_DIR < <(
  "${PYTHON_BIN}" - "${PREFLIGHT_JSON}" <<'PYEOF'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(
    d["cache_arch"],
    d["num_gpus"],
    d["usable_vram_gb"],
    d["inductor_cache_dir"],
    d["triton_cache_dir"],
)
PYEOF
)
export TORCHINDUCTOR_CACHE_DIR="${INDUCTOR_DIR}"
export TRITON_CACHE_DIR="${TRITON_DIR}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

if [[ "${STAGE}" == "preflight" ]]; then
  echo "[V15 Blackwell] Preflight completado (${PREFLIGHT_JSON})."
  exit 0
fi

# Paso opcional: Verificar paquete Local-to-Definitive en GPU destino antes de entrenar
if [[ -n "${TRANSFER_BUNDLE}" ]]; then
  TRANSFER_ARGS=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/blackwell_transfer_package.py"
    verify
    --bundle "${TRANSFER_BUNDLE}"
    --report "${OUT_DIR}/destination_parity_report.json"
  )
  if [[ "${DRY_RUN}" -eq 1 && "${ALLOW_CPU_DRY_RUN}" -eq 1 ]]; then
    TRANSFER_ARGS+=(--device cpu --allow-cpu)
  else
    TRANSFER_ARGS+=(--device cuda:0)
  fi
  echo "[V15 Transfer Gate] Verificando paridad destino desde ${TRANSFER_BUNDLE}..."
  "${TRANSFER_ARGS[@]}"
fi

if [[ "${DATASET}" == "ds1" ]]; then
  DATASET_VERSION="v10_continuo"
else
  DATASET_VERSION="v10"
fi

# Paso 2: Autosize dinámico DS1/DS2 (cuando STAGE es autosize o full)
if [[ "${STAGE}" == "autosize" || "${STAGE}" == "full" ]]; then
  AUTOSIZE_HW="${HW_TARGET}"
  # full_dataset_autosize_hpo_fp32.py acepta targets de VALID_HARDWARE_TARGETS
  AUTOSIZE_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/full_dataset_autosize_hpo_fp32.py"
    --master-dataset-version "${DATASET_VERSION}"
    --hardware-target "${AUTOSIZE_HW}"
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
    "${PYTHON_BIN}" -m py_compile \
      "${REPO_ROOT}/scripts/full_dataset_autosize_hpo_fp32.py" \
      "${REPO_ROOT}/scripts/train_and_certify_5families_fp32.py" \
      "${REPO_ROOT}/scripts/launch_v15_rank_worker.py" \
      "${REPO_ROOT}/scripts/blackwell_transfer_package.py"
    DRYRUN_CAL_TMP="${OUT_DIR}/v15_dryrun_calibration_${DATASET}.json.tmp"
    DRYRUN_CAL_JSON="${OUT_DIR}/v15_dryrun_calibration_${DATASET}.json"
    "${AUTOSIZE_CMD[@]}" --calibrate-scaling-only > "${DRYRUN_CAL_TMP}"
    mv -f "${DRYRUN_CAL_TMP}" "${DRYRUN_CAL_JSON}"
    "${PYTHON_BIN}" - "${DRYRUN_CAL_JSON}" <<'PYEOF'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
champs = d.get("champions", {})
print(f"[DRY-RUN] Calibración guardada en {sys.argv[1]} ({len(champs)} variantes, version={d.get('dataset_version')}, hw={d.get('hardware_target')})")
PYEOF
    if [[ "${STAGE}" == "autosize" ]]; then
      echo "[DRY-RUN] Compilación, preflight y calibración dinámica DS1/DS2 100 % OK."
      exit 0
    fi
  else
    echo "[V15 Blackwell] Ejecutando autosizer dinámico para ${DATASET^^} (${DATASET_VERSION})..."
    "${AUTOSIZE_CMD[@]}" &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    CHILD_PID=""
  fi
fi

# Paso 3: Entrenamiento y certificación 5 familias (single GPU o torchrun 2x RTX PRO 6000)
if [[ "${STAGE}" == "train_certify" || "${STAGE}" == "full" ]]; then
  if [[ "${MARKET}" == "ALL" ]]; then
    MARKETS_ARG="US,CN"
  elif [[ "${MARKET}" == "ALL_WITH_CRYPTO" ]]; then
    MARKETS_ARG="US,CN,CRYPTO"
  else
    MARKETS_ARG="${MARKET}"
  fi

  WORKER_ARGS=(
    --dataset "${DATASET}"
    --markets "${MARKETS_ARG}"
    --families "${FAMILIES}"
    --seeds "${SEEDS}"
    --epochs "${EPOCHS}"
    --data-root "${DATA_ROOT}"
    --out-dir "${OUT_DIR}"
    --profiler-mode "${PROFILER_MODE}"
    --distributed-mode "${DISTRIBUTED_MODE}"
    --sharding "${SHARDING}"
  )
  if [[ "${DISTRIBUTED_MODE}" == "ddp" ]]; then
    EFF_MICRO_BATCH="${MICRO_BATCH:-2}"
    RAW_GRAD_ACCUM="${GRAD_ACCUM:-4}"
    if [[ "${NUM_GPUS}" -ge 2 ]]; then
      if (( RAW_GRAD_ACCUM % NUM_GPUS != 0 )); then
        echo "ERROR: EFFECTIVE_BATCH_INDIVISIBLE: --grad-accum=${RAW_GRAD_ACCUM} debe ser divisible entre ${NUM_GPUS} para paridad 1x->${NUM_GPUS}x DDP." >&2
        exit 2
      fi
      EFF_GRAD_ACCUM=$((RAW_GRAD_ACCUM / NUM_GPUS))
    else
      EFF_GRAD_ACCUM="${RAW_GRAD_ACCUM}"
    fi
    WORKER_ARGS+=(--micro-batch "${EFF_MICRO_BATCH}" --grad-accum "${EFF_GRAD_ACCUM}")
  else
    if [[ -n "${MICRO_BATCH}" ]]; then
      WORKER_ARGS+=(--micro-batch "${MICRO_BATCH}")
    fi
    if [[ -n "${GRAD_ACCUM}" ]]; then
      WORKER_ARGS+=(--grad-accum "${GRAD_ACCUM}")
    fi
  fi
  if [[ -n "${TRAINER_SCRIPT}" ]]; then
    WORKER_ARGS+=(--trainer-script "${TRAINER_SCRIPT}")
  fi
  if [[ "${RESUME}" -eq 1 ]]; then
    WORKER_ARGS+=(--resume)
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    WORKER_ARGS+=(--dry-run)
    if [[ "${ALLOW_CPU_DRY_RUN}" -eq 1 ]]; then
      WORKER_ARGS+=(--allow-cpu-dry-run)
    fi
  fi

  if [[ "${NUM_GPUS}" -ge 2 ]]; then
    TORCHRUN_BIN="$(dirname "${PYTHON_BIN}")/torchrun"
    if [[ ! -x "${TORCHRUN_BIN}" ]]; then
      TORCHRUN_BIN="$(command -v torchrun || true)"
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "[DRY-RUN] Multi-GPU (${NUM_GPUS}x Blackwell, mode=${DISTRIBUTED_MODE}):"
      echo "  torchrun --standalone --nproc_per_node=${NUM_GPUS} ${REPO_ROOT}/scripts/launch_v15_rank_worker.py ${WORKER_ARGS[*]}"
      DRY_PIDS=()
      for r in $(seq 0 $((NUM_GPUS - 1))); do
        MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29500}" \
          RANK="${r}" LOCAL_RANK="${r}" WORLD_SIZE="${NUM_GPUS}" \
          "${PYTHON_BIN}" "${REPO_ROOT}/scripts/launch_v15_rank_worker.py" "${WORKER_ARGS[@]}" &
        DRY_PIDS+=($!)
      done
      for pid in "${DRY_PIDS[@]}"; do
        wait "${pid}"
      done
    else
      if [[ -z "${TORCHRUN_BIN}" ]]; then
        echo "ERROR: torchrun no encontrado para lanzamiento multi-GPU (${NUM_GPUS} GPUs)." >&2
        exit 1
      fi
      "${TORCHRUN_BIN}" --standalone --nproc_per_node="${NUM_GPUS}" \
        "${REPO_ROOT}/scripts/launch_v15_rank_worker.py" "${WORKER_ARGS[@]}" &
      CHILD_PID=$!
      wait "${CHILD_PID}"
      CHILD_PID=""
    fi
  else
    RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/launch_v15_rank_worker.py" "${WORKER_ARGS[@]}" &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    CHILD_PID=""
  fi
fi

sync_verified_to_remote
echo "[V15 Blackwell] Ejecución completada correctamente (dataset=${DATASET^^}, stage=${STAGE}, hw=${HW_TARGET})."

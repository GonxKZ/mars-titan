#!/usr/bin/env bash
# ==============================================================================
# MARS-TITAN Dual-Blackwell Strict-FP32 Production & MPS Campaign Launcher
# ==============================================================================
# Supports:
#   - sm_120: NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, 188 SMs, 2,000 CCU @ 13.08 CCU/h)
#             * Default 5 MPS workers (F1..F5 packed concurrently)
#             * PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256
#             * Managed nvidia-cuda-mps-control daemon with automatic EXIT cleanup trap
#   - sm_121: NVIDIA DGX Spark GB10 (128 GB Unified LPDDR5X, 48 SMs)
#             * Default 1 worker (max 2 safe), NEVER expandable_segments:True!
#             * PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
#
# Hard Institutional Invariants:
#   - Default precision: STRICT IEEE FP32 (NVIDIA_TF32_OVERRIDE=0, autocast=0, allow_tf32=0)
#   - Strict < 2024-01-01 holdout seal (epoch_day < 19723)
#   - Strict FM-8 market isolation (US 2000-2023 and CN 2006-2023 NEVER pooled)
#   - Uncapped full universes (--max-assets 0), all 5 modalities active
#   - Pre-flight <= 2,000 CCU budget guard on Colab RTX PRO 6000
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_SRC="${REPO_ROOT}/src"

DEFAULT_MAT_ROOT="/home/gonzalo/.local/state/mars-titan/history-2000-20261007/materialization"

# Resolve Python binary (prefer repo venv, fallback to python3)
if [[ -x "/home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python" ]]; then
  PYTHON_BIN="/home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="python"
fi

# ------------------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------------------
HARDWARE="auto"
MARKET="ALL"
FAMILIES="all"
MANIFEST="${REPO_ROOT}/docs/research/rtx_pro_6000_champions_manifest.json.gz"
PRECISION="fp32_strict"
MPS_WORKERS=0
STAGE="all"
SEEDS="42,43,44"
EPOCHS=0
STOP_MODE="adaptive_learning"
MIN_EPOCHS=4
MAX_EPOCHS=60
PATIENCE=4
WARMDOWN_EPOCHS=3
ENABLE_JEPA_PRETRAIN=0
ENABLE_NEGATIVE_AWARE=1
ENABLE_AUTOSIZE=0
RL_UPDATES=400
CERT_BOOT=2000
CCU_BUDGET=2000
ALLOW_OVER_BUDGET=0
INCLUDE_3MEM=0
FORCE_WORKERS=0
STRICT_FAIL_ON_2024=0
DRY_RUN=0
DEVICE="cuda:0"
MATERIALIZATION_ROOT="${DEFAULT_MAT_ROOT}"
OUTPUT_ROOT="${REPO_ROOT}/artifacts/rtx_pro_6000_campaign"
STAGE6_SCRIPT="${REPO_ROOT}/scripts/train_and_certify_5families_fp32.py"
WAVE6_SCRIPT="${REPO_ROOT}/scripts/run_wave6_f5_sandbox_fp32.py"

usage() {
  cat <<'EOF'
Usage: launch_colab_rtx_pro_6000_mps.sh [OPTIONS]

Dual-Blackwell Strict-FP32 Production Launcher (RTX PRO 6000 sm_120 & DGX GB10 sm_121)

Options:
  --hardware {rtx_pro_6000,dgx_gb10,auto}   Target Blackwell platform (default: auto)
  --market {US,CN,ALL}                      FM-8 isolated market scope (default: ALL)
  --families {all,F1,F2,F3,F4,F5|csv}       Official families to run (default: all)
  --manifest PATH                           Champion manifest .json/.json.gz
                                            (default: docs/research/rtx_pro_6000_champions_manifest.json.gz)
  --precision {fp32_strict,tf32_optin}      Numeric precision (default: fp32_strict)
  --mps-workers N                           Concurrent GPU workers (0=auto: 5 on sm_120, 1 on sm_121)
  --stage {enrich_d3,full_dataset_autosize,train_5fam,wave6b_rl,certify,all}
                                            Pipeline stage to execute (default: all)
  --seeds CSV                               Deterministic seeds (default: 42,43,44)
  --epochs N                                Override fixed epochs (0 = manifest/regime default)
  --stop-mode {adaptive_learning,fixed}     Pillar-4 convergence stopping (default: adaptive_learning)
  --min-epochs N                            Anti-underfitting minimum epochs (default: 4)
  --max-epochs N                            Adaptive stopping safety ceiling (default: 60)
  --patience N                              Val plateau patience before warmdown (default: 4)
  --warmdown-epochs N                       Phase-2 WSD warmdown epochs (default: 3)
  --enable-jepa-pretrain                    Enable strictly unlabeled dynamic JEPA pretraining
  --enable-negative-aware                   Enable Dual-Polarity Negative-Aware paradigm (default: ON; OFF under innovations=off)
  --no-enable-negative-aware                Disable Dual-Polarity Negative-Aware paradigm
  --enable-autosize                         Run uncapped full-dataset muP autosize+micro-HPO ahead of train_5fam in --stage all
  --rl-updates N                            RL training updates (default: 400)
  --cert-boot N                             Bootstrap resamples for 14-gate cert (default: 2000)
  --ccu-budget N                            Max Colab CCU budget guard (default: 2000)
  --allow-over-budget                       Override CCU budget guard (warn instead of abort)
  --include-3mem                            Also schedule 3MEM_M5/M7/M8 alongside F1..F5
  --force-workers                           Allow >2 workers on DGX GB10 (not recommended)
  --strict-fail-on-2024                     Abort enrich_d3 if raw input contains >=2024 rows
                                            (default: strictly drop >=2024 rows & assert max_day<19723)
  --device DEV                              Torch device (default: cuda:0)
  --python-bin PATH                         Python interpreter override
  --materialization-root PATH               Read-only pre-2024 raw materialization root
  --output-root PATH                        Campaign output root (checkpoints, logs, .npz, D3)
  --stage6-script PATH                      Path to train_and_certify_5families_fp32.py
  --wave6-script PATH                       Path to run_wave6_f5_sandbox_fp32.py
  --dry-run                                 Validate env, manifest, CCU/VRAM & print commands only
  -h, --help                                Show this help message
EOF
}

require_opt_arg() {
  local opt="$1" argc="$2" val="${3:-}"
  if [[ "${argc}" -lt 2 || -z "${val}" ]]; then
    echo "[ERROR] Option '${opt}' requires a non-empty value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hardware) require_opt_arg "$1" "$#" "${2:-}"; HARDWARE="$2"; shift 2 ;;
    --market) require_opt_arg "$1" "$#" "${2:-}"; MARKET="$2"; shift 2 ;;
    --families) require_opt_arg "$1" "$#" "${2:-}"; FAMILIES="$2"; shift 2 ;;
    --manifest) require_opt_arg "$1" "$#" "${2:-}"; MANIFEST="$2"; shift 2 ;;
    --precision) require_opt_arg "$1" "$#" "${2:-}"; PRECISION="$2"; shift 2 ;;
    --mps-workers) require_opt_arg "$1" "$#" "${2:-}"; MPS_WORKERS="$2"; shift 2 ;;
    --stage) require_opt_arg "$1" "$#" "${2:-}"; STAGE="$2"; shift 2 ;;
    --seeds) require_opt_arg "$1" "$#" "${2:-}"; SEEDS="$2"; shift 2 ;;
    --epochs) require_opt_arg "$1" "$#" "${2:-}"; EPOCHS="$2"; shift 2 ;;
    --stop-mode) require_opt_arg "$1" "$#" "${2:-}"; STOP_MODE="$2"; shift 2 ;;
    --min-epochs) require_opt_arg "$1" "$#" "${2:-}"; MIN_EPOCHS="$2"; shift 2 ;;
    --max-epochs) require_opt_arg "$1" "$#" "${2:-}"; MAX_EPOCHS="$2"; shift 2 ;;
    --patience) require_opt_arg "$1" "$#" "${2:-}"; PATIENCE="$2"; shift 2 ;;
    --warmdown-epochs) require_opt_arg "$1" "$#" "${2:-}"; WARMDOWN_EPOCHS="$2"; shift 2 ;;
    --enable-jepa-pretrain) ENABLE_JEPA_PRETRAIN=1; shift ;;
    --enable-negative-aware) ENABLE_NEGATIVE_AWARE=1; shift ;;
    --no-enable-negative-aware) ENABLE_NEGATIVE_AWARE=0; shift ;;
    --enable-autosize) ENABLE_AUTOSIZE=1; shift ;;
    --rl-updates) require_opt_arg "$1" "$#" "${2:-}"; RL_UPDATES="$2"; shift 2 ;;
    --cert-boot) require_opt_arg "$1" "$#" "${2:-}"; CERT_BOOT="$2"; shift 2 ;;
    --ccu-budget) require_opt_arg "$1" "$#" "${2:-}"; CCU_BUDGET="$2"; shift 2 ;;
    --allow-over-budget) ALLOW_OVER_BUDGET=1; shift ;;
    --include-3mem) INCLUDE_3MEM=1; shift ;;
    --force-workers) FORCE_WORKERS=1; shift ;;
    --strict-fail-on-2024) STRICT_FAIL_ON_2024=1; shift ;;
    --device) require_opt_arg "$1" "$#" "${2:-}"; DEVICE="$2"; shift 2 ;;
    --python-bin) require_opt_arg "$1" "$#" "${2:-}"; PYTHON_BIN="$2"; shift 2 ;;
    --materialization-root) require_opt_arg "$1" "$#" "${2:-}"; MATERIALIZATION_ROOT="$2"; shift 2 ;;
    --output-root) require_opt_arg "$1" "$#" "${2:-}"; OUTPUT_ROOT="$2"; shift 2 ;;
    --stage6-script) require_opt_arg "$1" "$#" "${2:-}"; STAGE6_SCRIPT="$2"; shift 2 ;;
    --wave6-script) require_opt_arg "$1" "$#" "${2:-}"; WAVE6_SCRIPT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# ------------------------------------------------------------------------------
# 1. Argument Validation
# ------------------------------------------------------------------------------
case "${HARDWARE}" in
  rtx_pro_6000|dgx_gb10|auto) ;;
  *) echo "[ERROR] Invalid --hardware '${HARDWARE}' (expected rtx_pro_6000|dgx_gb10|auto)" >&2; exit 2 ;;
esac

case "${MARKET}" in
  US|CN|ALL) ;;
  *) echo "[ERROR] Invalid --market '${MARKET}' (expected US|CN|ALL, FM-8 strict)" >&2; exit 2 ;;
esac

case "${PRECISION}" in
  fp32_strict) PY_PRECISION="fp32_strict" ;;
  tf32_optin)  PY_PRECISION="tf32" ;;
  *) echo "[ERROR] Invalid --precision '${PRECISION}' (expected fp32_strict|tf32_optin)" >&2; exit 2 ;;
esac

case "${STAGE}" in
  enrich_d3|full_dataset_autosize|train_5fam|wave6b_rl|certify|all) ;;
  *) echo "[ERROR] Invalid --stage '${STAGE}' (expected enrich_d3|full_dataset_autosize|train_5fam|wave6b_rl|certify|all)" >&2; exit 2 ;;
esac

case "${STOP_MODE}" in
  adaptive_learning|fixed) ;;
  *) echo "[ERROR] Invalid --stop-mode '${STOP_MODE}' (expected adaptive_learning|fixed)" >&2; exit 2 ;;
esac

for _num_pair in \
  "mps-workers:${MPS_WORKERS}" \
  "epochs:${EPOCHS}" \
  "min-epochs:${MIN_EPOCHS}" \
  "max-epochs:${MAX_EPOCHS}" \
  "patience:${PATIENCE}" \
  "warmdown-epochs:${WARMDOWN_EPOCHS}" \
  "rl-updates:${RL_UPDATES}" \
  "cert-boot:${CERT_BOOT}" \
  "ccu-budget:${CCU_BUDGET}"; do
  _k="${_num_pair%%:*}"
  _v="${_num_pair#*:}"
  if ! [[ "${_v}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] --${_k} must be a non-negative integer, got '${_v}'" >&2
    exit 2
  fi
done

if ! [[ "${SEEDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "[ERROR] --seeds must be comma-separated non-negative integers, got '${SEEDS}'" >&2
  exit 2
fi

# ------------------------------------------------------------------------------
# 2. Hardware Auto-Detection (sm_120 RTX PRO 6000 vs sm_121 DGX GB10)
# ------------------------------------------------------------------------------
detect_hardware() {
  local detected=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    local gpu_info
    gpu_info="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [[ "${gpu_info}" == *"12.0"* || "${gpu_info}" == *"RTX PRO 6000"* ]]; then
      detected="rtx_pro_6000"
    elif [[ "${gpu_info}" == *"12.1"* || "${gpu_info}" == *"GB10"* || "${gpu_info}" == *"Spark"* ]]; then
      detected="dgx_gb10"
    fi
  fi
  if [[ -z "${detected}" ]]; then
    detected="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
import torch
if torch.cuda.is_available():
    maj, mn = torch.cuda.get_device_capability(0)
    if (maj, mn) == (12, 0):
        print("rtx_pro_6000")
    elif (maj, mn) == (12, 1):
        print("dgx_gb10")
    else:
        name = torch.cuda.get_device_name(0)
        if "RTX PRO 6000" in name:
            print("rtx_pro_6000")
        elif "GB10" in name or "Spark" in name:
            print("dgx_gb10")
PY
)"
  fi
  echo "${detected}"
}

if [[ "${HARDWARE}" == "auto" ]]; then
  AUTO_HW="$(detect_hardware)"
  if [[ -n "${AUTO_HW}" ]]; then
    HARDWARE="${AUTO_HW}"
    echo "[HW] Auto-detected Blackwell platform: ${HARDWARE}"
  elif [[ "${DRY_RUN}" -eq 1 ]]; then
    HARDWARE="dgx_gb10"
    echo "[HW] No visible GPU during --dry-run; defaulting auto -> dgx_gb10 (pass --hardware rtx_pro_6000 to preview sm_120)"
  else
    echo "[ERROR] --hardware auto could not detect sm_120 or sm_121 GPU. Pass --hardware explicitly or verify CUDA." >&2
    exit 1
  fi
fi

# ------------------------------------------------------------------------------
# 3. Dual-Blackwell Hardware & Strict-FP32 Environment Configuration
# ------------------------------------------------------------------------------
export PYTHONPATH="${REPO_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_MODULE_LOADING="LAZY"
export PYTHONHASHSEED="42"
export MARS_TITAN_PRE_2024_DAY_LIMIT="19723"

if [[ "${PRECISION}" == "fp32_strict" ]]; then
  export NVIDIA_TF32_OVERRIDE="0"
  export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0"
  export MARS_TITAN_PRECISION="fp32_strict"
  export MARS_TITAN_AUTOCAST="0"
  export MARS_TITAN_ALLOW_TF32="0"
  export CUBLAS_WORKSPACE_CONFIG=":4096:8"
else
  export NVIDIA_TF32_OVERRIDE="1"
  export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1"
  export MARS_TITAN_PRECISION="tf32"
  export MARS_TITAN_AUTOCAST="0"
  export MARS_TITAN_ALLOW_TF32="1"
fi

USE_MPS=0
if [[ "${HARDWARE}" == "rtx_pro_6000" ]]; then
  HW_TARGET="sm_120"
  USABLE_VRAM_GB=84
  CCU_PER_HOUR="13.08"
  if [[ "${MPS_WORKERS}" -eq 0 ]]; then
    MPS_WORKERS=5
  fi
  if [[ "${MPS_WORKERS}" -gt 8 ]]; then
    echo "[WARN] Clamping --mps-workers ${MPS_WORKERS} -> 8 (sm_120 ceiling)" >&2
    MPS_WORKERS=8
  fi
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:256"
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4
  if [[ "${MPS_WORKERS}" -gt 1 ]]; then
    USE_MPS=1
  fi
else
  HW_TARGET="sm_121"
  USABLE_VRAM_GB=96
  CCU_PER_HOUR="0.00"
  if [[ "${MPS_WORKERS}" -eq 0 ]]; then
    MPS_WORKERS=1
  fi
  if [[ "${MPS_WORKERS}" -gt 2 && "${FORCE_WORKERS}" -eq 0 ]]; then
    echo "[WARN] DGX GB10 (sm_121) supports 1-2 safe workers; clamping ${MPS_WORKERS} -> 2 (pass --force-workers to override)" >&2
    MPS_WORKERS=2
  fi
  # CRITICAL GB10 INVARIANT: NEVER set expandable_segments:True on sm_121 unified memory!
  export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64"
  export OMP_NUM_THREADS=2
  export MKL_NUM_THREADS=2
  USE_MPS=0
fi

# Hard runtime guard verifying sm_121 NEVER carries expandable_segments
if [[ "${HW_TARGET}" == "sm_121" && "${PYTORCH_CUDA_ALLOC_CONF}" == *"expandable_segments"* ]]; then
  echo "[FATAL] Forbidden expandable_segments detected in PYTORCH_CUDA_ALLOC_CONF on sm_121!" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# 4. Resolve Markets (FM-8 Strictly Separate) & Official Families (F1..F5)
# ------------------------------------------------------------------------------
declare -a MARKETS_LIST=()
if [[ "${MARKET}" == "ALL" ]]; then
  MARKETS_LIST=("US" "CN")
else
  MARKETS_LIST=("${MARKET}")
fi

declare -a CHAMP_LIST=()
add_family_token() {
  local tok="${1^^}"
  case "${tok}" in
    ALL)
      CHAMP_LIST=("F1_super_champ" "F2_super_champ" "F3_super_champ" "F4_super_champ" "F5_super_champ")
      ;;
    F1|F1_SUPER_CHAMP) CHAMP_LIST+=("F1_super_champ") ;;
    F2|F2_SUPER_CHAMP) CHAMP_LIST+=("F2_super_champ") ;;
    F2_HOLONIC|F2_HOLONIC_MULTISCALE) CHAMP_LIST+=("F2_holonic_multiscale") ;;
    F3|F3_SUPER_CHAMP) CHAMP_LIST+=("F3_super_champ") ;;
    F4|F4_SUPER_CHAMP) CHAMP_LIST+=("F4_super_champ") ;;
    F4_ARSENAL32) CHAMP_LIST+=("F4_arsenal32") ;;
    F5|F5_SUPER_CHAMP) CHAMP_LIST+=("F5_super_champ") ;;
    F5_HOLONIC|F5_APEX_HOLONIC) CHAMP_LIST+=("F5_apex_holonic") ;;
    F5_ARSENAL32|F5_APEX_ARSENAL32) CHAMP_LIST+=("F5_apex_arsenal32") ;;
    HOLONIC|ALL_HOLONIC) CHAMP_LIST+=("F2_holonic_multiscale" "F5_apex_holonic") ;;
    ARSENAL32|ALL_ARSENAL32) CHAMP_LIST+=("F4_arsenal32" "F5_apex_arsenal32") ;;
    *)
      echo "[ERROR] Unknown family token '${1}' (expected all|F1|F2|F2_holonic_multiscale|F3|F4|F4_arsenal32|F5|F5_apex_holonic|F5_apex_arsenal32|holonic|arsenal32)" >&2
      exit 2
      ;;
  esac
}

IFS=',' read -r -a _raw_fams <<< "${FAMILIES}"
for _ft in "${_raw_fams[@]}"; do
  _ft_trim="${_ft// /}"
  [[ -z "${_ft_trim}" ]] && continue
  add_family_token "${_ft_trim}"
done
if [[ "${#CHAMP_LIST[@]}" -eq 0 ]]; then
  echo "[ERROR] No families resolved from --families '${FAMILIES}'" >&2
  exit 2
fi
if [[ "${MARS_TITAN_SUITE:-}" == "full_tfm_ablation" && "${MARS_TITAN_INNOVATIONS_MODE:-on}" != "off" ]]; then
  CHAMP_LIST+=("F2_holonic_multiscale" "F5_apex_holonic" "F4_arsenal32" "F5_apex_arsenal32")
fi
if [[ "${INCLUDE_3MEM}" -eq 1 ]]; then
  CHAMP_LIST+=("3MEM_M5_baseline" "3MEM_M7_crown" "3MEM_M8_super_crown")
fi

# Deduplicate preserving order
declare -a UNIQUE_CHAMPS=()
declare -A _SEEN_CHAMPS=()
for _c in "${CHAMP_LIST[@]}"; do
  if [[ -z "${_SEEN_CHAMPS[${_c}]+x}" ]]; then
    _SEEN_CHAMPS["${_c}"]=1
    UNIQUE_CHAMPS+=("${_c}")
  fi
done
CHAMP_CSV="$(IFS=','; echo "${UNIQUE_CHAMPS[*]}")"

# ------------------------------------------------------------------------------
# 5. Manifest Parsing (Dynamic Per-Family Knobs) & CCU / VRAM Budget Estimator
# ------------------------------------------------------------------------------
MANIFEST_PLAN_JSON="$("${PYTHON_BIN}" - "${MANIFEST}" "${HW_TARGET}" "${PY_PRECISION}" "${MARKET}" "${CHAMP_CSV}" "${SEEDS}" "${EPOCHS}" "${MPS_WORKERS}" "${STAGE}" "${CCU_BUDGET}" "${STOP_MODE}" "${MIN_EPOCHS}" "${MAX_EPOCHS}" "${WARMDOWN_EPOCHS}" "${ENABLE_AUTOSIZE}" <<'PY'
import gzip
import json
import sys
from pathlib import Path

(
    manifest_arg,
    hw_target,
    precision,
    market_scope,
    champ_csv,
    seeds_csv,
    epochs_override_s,
    mps_workers_s,
    stage,
    ccu_budget_s,
    stop_mode,
    min_epochs_s,
    max_epochs_s,
    warmdown_epochs_s,
    enable_autosize_s,
) = sys.argv[1:16]

champs = [c.strip() for c in champ_csv.split(",") if c.strip()]
seeds = [int(s.strip()) for s in seeds_csv.split(",") if s.strip()]
epochs_override = int(epochs_override_s)
mps_workers = max(1, int(mps_workers_s))
ccu_budget = float(ccu_budget_s)
min_epochs_cfg = max(1, int(min_epochs_s))
max_epochs_cfg = max(1, int(max_epochs_s))
warmdown_epochs_cfg = max(0, int(warmdown_epochs_s))
enable_autosize = int(enable_autosize_s)
markets = ["US", "CN"] if market_scope == "ALL" else [market_scope]

VALID_MM_ARMS = {
    "MM0_base_set_fusion",
    "MM1_staleness_evidential",
    "MM2_crossmodal_interact",
    "MM3_full_cm_align_drop",
}

# Verified institutional defaults matching MULTIMODAL_FRONTIER_ARMS & #497 US / CN winners
defaults = {
    "F1_super_champ": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM1_staleness_evidential", mm_arm_cn="MM3_full_cm_align_drop"),
    "F2_super_champ": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM0_base_set_fusion", mm_arm_cn="MM3_full_cm_align_drop"),
    "F2_holonic_multiscale": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM0_base_set_fusion", mm_arm_cn="MM3_full_cm_align_drop"),
    "F3_super_champ": dict(D=256, L=2, K=16, E=8, H=4, lr=8.0e-4, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM2_crossmodal_interact", mm_arm_cn="MM3_full_cm_align_drop"),
    "F4_super_champ": dict(D=256, L=2, K=16, E=8, H=4, lr=8.0e-4, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM1_staleness_evidential", mm_arm_cn="MM3_full_cm_align_drop"),
    "F4_arsenal32": dict(D=256, L=2, K=16, E=8, H=4, lr=8.0e-4, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM1_staleness_evidential", mm_arm_cn="MM3_full_cm_align_drop"),
    "F5_super_champ": dict(D=256, L=3, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM3_full_cm_align_drop", mm_arm_cn="MM3_full_cm_align_drop"),
    "F5_apex_holonic": dict(D=256, L=3, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM3_full_cm_align_drop", mm_arm_cn="MM3_full_cm_align_drop"),
    "F5_apex_arsenal32": dict(D=256, L=3, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM3_full_cm_align_drop", mm_arm_cn="MM3_full_cm_align_drop"),
    "3MEM_M5_baseline": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM2_crossmodal_interact", mm_arm_cn="MM3_full_cm_align_drop"),
    "3MEM_M7_crown": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM2_crossmodal_interact", mm_arm_cn="MM3_full_cm_align_drop"),
    "3MEM_M8_super_crown": dict(D=256, L=2, K=16, E=8, H=4, lr=1.0e-3, wd=1.0e-2, epochs_us=6, epochs_cn=8, wave6a=[], mm_arm_us="MM3_full_cm_align_drop", mm_arm_cn="MM3_full_cm_align_drop"),
}

# Narrower default on sm_121 if no manifest overrides it
if hw_target == "sm_121":
    for cfg in defaults.values():
        cfg["D"] = 128

def _check_seal_recursive(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "max_epoch_day" and v is not None and int(v) >= 19723:
                raise SystemExit(
                    f"[FATAL] Manifest violates <2024 holdout seal at {path}.{k}={v} >= 19723"
                )
            _check_seal_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_seal_recursive(item, f"{path}[{idx}]")

manifest_path = Path(manifest_arg)
manifest_loaded = False
manifest_data = {}
if manifest_path.is_file():
    raw_bytes = manifest_path.read_bytes()
    if raw_bytes[:2] == b"\x1f\x8b":
        manifest_data = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    else:
        manifest_data = json.loads(raw_bytes.decode("utf-8"))
    manifest_loaded = True
    _check_seal_recursive(manifest_data)

fam_section = manifest_data.get("families", manifest_data.get("champions", {})) if isinstance(manifest_data, dict) else {}

resolved = {}
for mkt in markets:
    resolved[mkt] = {}
    mkt_sec = manifest_data.get(mkt, {}) if isinstance(manifest_data, dict) else {}
    mkt_fams = mkt_sec.get("families", mkt_sec.get("champions", {})) if isinstance(mkt_sec, dict) else {}
    for cid in champs:
        base = dict(defaults[cid])
        base["mm_arm"] = base["mm_arm_cn"] if mkt == "CN" else base["mm_arm_us"]
        base["lr_override"] = False
        base["wd_override"] = False
        base["mm_arm_override"] = False
        base["recency_half_life"] = 0
        short = cid.split("_")[0]
        ov = mkt_fams.get(cid) or mkt_fams.get(short) or fam_section.get(cid) or fam_section.get(short) or {}
        if isinstance(ov, dict):
            if "hidden_dim" in ov or "D" in ov:
                base["D"] = int(ov.get("hidden_dim", ov.get("D")))
            if "backbone_layers" in ov or "L" in ov:
                base["L"] = int(ov.get("backbone_layers", ov.get("L")))
            if "tabm_k" in ov or "K" in ov:
                base["K"] = int(ov.get("tabm_k", ov.get("K")))
            if "num_experts" in ov or "E" in ov:
                base["E"] = int(ov.get("num_experts", ov.get("E")))
            if "memory_heads" in ov or "H" in ov:
                base["H"] = int(ov.get("memory_heads", ov.get("H")))
            if "base_lr" in ov or "lr" in ov:
                base["lr"] = float(ov.get("base_lr", ov.get("lr")))
                base["lr_override"] = True
            if "weight_decay" in ov or "wd" in ov:
                base["wd"] = float(ov.get("weight_decay", ov.get("wd")))
                base["wd_override"] = True
            if "epochs" in ov:
                base["epochs_us"] = int(ov["epochs"])
                base["epochs_cn"] = int(ov["epochs"])
            if "wave6a_flags" in ov or "wave6a" in ov:
                w6 = ov.get("wave6a_flags", ov.get("wave6a", []))
                base["wave6a"] = list(w6) if isinstance(w6, list) else [str(w6)]
            if "mm_arm" in ov and str(ov["mm_arm"]).strip():
                arm_val = str(ov["mm_arm"]).strip()
                if arm_val not in VALID_MM_ARMS:
                    raise SystemExit(
                        f"[FATAL] Invalid manifest mm_arm={arm_val!r} for {mkt}/{cid}; "
                        f"expected one of {sorted(VALID_MM_ARMS)}"
                    )
                base["mm_arm"] = arm_val
                base["mm_arm_override"] = True
            if "recency_half_life" in ov and ov["recency_half_life"] is not None:
                base["recency_half_life"] = max(0, int(ov["recency_half_life"]))
        eff_ep = epochs_override if epochs_override > 0 else (base["epochs_cn"] if mkt == "CN" else base["epochs_us"])
        base["epochs"] = eff_ep
        resolved[mkt][cid] = base

# Analytical full-history strict-FP32 VRAM & Colab CCU estimator
# Full pre-2024 history: US ~6,037 sessions x 4,213 tickers; CN ~4,372 sessions x 810 tickers
sessions_per_mkt = {"US": 6037, "CN": 4372}
n_assets_mkt = {"US": 4213, "CN": 810}
# Conservative FP32 ms/session baseline on sm_120 (RTX PRO 6000) vs sm_121 (GB10) at D=256
base_ms_sess = {"sm_120": 42.0, "sm_121": 135.0}
ccu_rate = 13.08 if hw_target == "sm_120" else 0.0
usable_vram_gb = 84.0 if hw_target == "sm_120" else 96.0
prec_mult = 1.0 if precision == "fp32_strict" else 0.72

total_gpu_hours = 0.0
peak_serial_vram_gb = 0.0
peak_train_worker_vram_gb = 0.0
for mkt in markets:
    n_sess = sessions_per_mkt[mkt]
    n_ass = n_assets_mkt[mkt]
    if stage in ("enrich_d3", "all"):
        total_gpu_hours += (0.20 if mkt == "US" else 0.12)
        peak_serial_vram_gb = max(peak_serial_vram_gb, 2.5)
    if stage == "full_dataset_autosize" or (stage == "all" and enable_autosize == 1):
        total_gpu_hours += (1.80 if mkt == "US" else 0.90)
        peak_serial_vram_gb = max(peak_serial_vram_gb, 18.0)
    if stage in ("train_5fam", "all"):
        mkt_train_h = 0.0
        for cid in champs:
            cfg = resolved[mkt][cid]
            d_scale = (cfg["D"] / 256.0) ** 1.35
            l_scale = max(1.0, cfg["L"] / 2.0)
            k_scale = 0.85 + 0.15 * (cfg["K"] / 16.0)
            n_scale = max(0.35, n_ass / 4213.0)
            ms_s = base_ms_sess[hw_target] * d_scale * l_scale * k_scale * n_scale * prec_mult
            if cid in ("F3_super_champ", "F5_super_champ", "F5_apex_holonic", "F5_apex_arsenal32"):
                ms_s *= 1.35
            est_ep = (
                min(max_epochs_cfg, max(cfg["epochs"], min_epochs_cfg + warmdown_epochs_cfg + 4))
                if stop_mode == "adaptive_learning"
                else cfg["epochs"]
            )
            run_h = (n_sess * est_ep * len(seeds) * ms_s / 1000.0) / 3600.0
            mkt_train_h += run_h
            # Conservative FP32 peak VRAM per worker at N=4213..6000
            vram_gb = (2.8 + 3.2 * (cfg["D"] / 256.0) * (n_ass / 4213.0) * (1.0 + 0.12 * (cfg["K"] / 16.0)))
            peak_train_worker_vram_gb = max(peak_train_worker_vram_gb, vram_gb)
        # Parallel MPS efficiency factor (~0.82 scaling across packed workers)
        eff_par = min(mps_workers, max(1, len(champs)))
        eff_speedup = 1.0 + 0.82 * (eff_par - 1.0)
        total_gpu_hours += mkt_train_h / eff_speedup
    if stage in ("wave6b_rl", "all"):
        total_gpu_hours += 0.35
        peak_serial_vram_gb = max(peak_serial_vram_gb, 3.0)
    if stage in ("certify", "all"):
        total_gpu_hours += 0.25
        peak_serial_vram_gb = max(peak_serial_vram_gb, 3.0)

eff_vram_par = min(mps_workers, max(1, len(champs))) if stage in ("train_5fam", "all") else 1
packed_vram_gb = max(peak_serial_vram_gb, peak_train_worker_vram_gb * eff_vram_par)
peak_worker_vram_gb = max(peak_serial_vram_gb, peak_train_worker_vram_gb)
est_ccu = total_gpu_hours * ccu_rate
budget_ok = (hw_target != "sm_120") or (est_ccu <= ccu_budget)
vram_ok = packed_vram_gb <= usable_vram_gb

out = dict(
    manifest_path=str(manifest_path),
    manifest_loaded=manifest_loaded,
    hw_target=hw_target,
    precision=precision,
    markets=markets,
    champions=champs,
    seeds=seeds,
    mps_workers=mps_workers,
    est_wall_hours=round(total_gpu_hours, 2),
    ccu_per_hour=ccu_rate,
    est_ccu=round(est_ccu, 1),
    ccu_budget=ccu_budget,
    budget_ok=budget_ok,
    est_peak_worker_vram_gb=round(peak_worker_vram_gb, 2),
    est_packed_vram_gb=round(packed_vram_gb, 2),
    usable_vram_gb=usable_vram_gb,
    vram_ok=vram_ok,
    resolved=resolved,
)
print(json.dumps(out, sort_keys=True))
PY
)"

# Extract summary scalars & render resolved per-family table cleanly
read -r MANIFEST_LOADED EST_WALL_H EST_CCU BUDGET_OK EST_WORKER_VRAM EST_PACKED_VRAM VRAM_OK < <(
  "${PYTHON_BIN}" - "${MANIFEST_PLAN_JSON}" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(
    d["manifest_loaded"],
    d["est_wall_hours"],
    d["est_ccu"],
    d["budget_ok"],
    d["est_peak_worker_vram_gb"],
    d["est_packed_vram_gb"],
    d["vram_ok"],
)
PY
)

echo "=============================================================================="
echo " MARS-TITAN Dual-Blackwell Strict-FP32 Production Launcher"
echo "=============================================================================="
echo " Hardware      : ${HARDWARE} (${HW_TARGET}, usable VRAM ${USABLE_VRAM_GB} GB)"
echo " Precision     : ${PRECISION} -> ${PY_PRECISION} (NVIDIA_TF32_OVERRIDE=${NVIDIA_TF32_OVERRIDE}, AUTOCAST=${MARS_TITAN_AUTOCAST})"
echo " Allocator     : PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
echo " Threads       : OMP_NUM_THREADS=${OMP_NUM_THREADS} MKL_NUM_THREADS=${MKL_NUM_THREADS} CUDA_MODULE_LOADING=${CUDA_MODULE_LOADING}"
echo " MPS Workers   : ${MPS_WORKERS} (USE_MPS=${USE_MPS})"
echo " Markets (FM-8): ${MARKETS_LIST[*]} (strictly separate, <2024 epoch_day < 19723)"
echo " Families      : ${CHAMP_CSV}"
echo " Stage         : ${STAGE} | Seeds: ${SEEDS} | CertBoot: ${CERT_BOOT} | Dry-Run: ${DRY_RUN}"
echo " Convergence   : stop_mode=${STOP_MODE} (min=${MIN_EPOCHS}, max=${MAX_EPOCHS}, patience=${PATIENCE}, warmdown=${WARMDOWN_EPOCHS}, jepa=${ENABLE_JEPA_PRETRAIN})"
echo " Manifest      : ${MANIFEST} (loaded=${MANIFEST_LOADED})"
echo " Budget Est.   : ~${EST_WALL_H}h wall | ~${EST_CCU} / ${CCU_BUDGET} CCU (${CCU_PER_HOUR} CCU/h) | budget_ok=${BUDGET_OK}"
echo " VRAM Est.     : ~${EST_WORKER_VRAM} GB/worker | ~${EST_PACKED_VRAM} / ${USABLE_VRAM_GB} GB packed | vram_ok=${VRAM_OK}"
echo "------------------------------------------------------------------------------"
"${PYTHON_BIN}" - "${MANIFEST_PLAN_JSON}" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(" Resolved Per-Market / Per-Family Plan:")
for mkt in d["markets"]:
    for cid in d["champions"]:
        c = d["resolved"][mkt][cid]
        w6 = ",".join(c["wave6a"]) if c["wave6a"] else "-"
        print(
            f"   [{mkt}] {cid:<20s} D={c['D']:<3d} L={c['L']} K={c['K']:<2d} E={c['E']} H={c['H']} "
            f"ep={c['epochs']:<2d} lr={c['lr']:.1e} wd={c['wd']:.1e} mm={c['mm_arm']} w6a={w6}"
        )
PY
echo "=============================================================================="

if [[ "${BUDGET_OK}" != "True" ]]; then
  if [[ "${ALLOW_OVER_BUDGET}" -eq 1 ]]; then
    echo "[WARN] Estimated CCU (${EST_CCU}) exceeds --ccu-budget (${CCU_BUDGET}), continuing due to --allow-over-budget" >&2
  else
    echo "[FATAL] Estimated CCU (${EST_CCU}) exceeds Colab budget (${CCU_BUDGET} CCU)! Reduce seeds/epochs or pass --allow-over-budget." >&2
    exit 2
  fi
fi

if [[ "${VRAM_OK}" != "True" ]]; then
  echo "[FATAL] Estimated packed VRAM (${EST_PACKED_VRAM} GB) exceeds usable VRAM (${USABLE_VRAM_GB} GB)! Lower --mps-workers." >&2
  exit 2
fi

# ------------------------------------------------------------------------------
# 6. NVIDIA MPS Daemon Lifecycle (sm_120 ONLY) & Cleanup Trap
# ------------------------------------------------------------------------------
MPS_STARTED_BY_US=0
declare -a ACTIVE_PIDS=()

cleanup() {
  local rc=$?
  if [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; then
    for pid in "${ACTIVE_PIDS[@]}"; do
      kill "${pid}" 2>/dev/null || true
    done
  fi
  if [[ "${MPS_STARTED_BY_US}" -eq 1 ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo "[MPS] Shutting down nvidia-cuda-mps-control daemon..."
    echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

start_mps_if_needed() {
  if [[ "${USE_MPS}" -ne 1 ]]; then
    return 0
  fi
  local mps_root="${OUTPUT_ROOT}/mps_runtime"
  export CUDA_MPS_PIPE_DIRECTORY="${mps_root}/pipe"
  export CUDA_MPS_LOG_DIRECTORY="${mps_root}/log"
  local pct=$(( 100 / MPS_WORKERS ))
  if [[ "${pct}" -lt 15 ]]; then pct=15; fi
  local mem_per_w=$(( USABLE_VRAM_GB / MPS_WORKERS ))
  if [[ "${mem_per_w}" -lt 10 ]]; then mem_per_w=10; fi
  local dev_idx="0"
  if [[ "${DEVICE}" =~ ^cuda:([0-9]+)$ ]]; then
    dev_idx="${BASH_REMATCH[1]}"
  fi
  export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${pct}"
  export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="${dev_idx}=${mem_per_w}G"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN][MPS] Would configure CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}"
    echo "[DRY-RUN][MPS] Would set CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE}% CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=${CUDA_MPS_PINNED_DEVICE_MEM_LIMIT}"
    echo "[DRY-RUN][MPS] Would launch: nvidia-cuda-mps-control -d (with EXIT cleanup trap)"
    return 0
  fi

  mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
  if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if [[ -S "${CUDA_MPS_PIPE_DIRECTORY}/control" ]] && echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
      echo "[MPS] Reusing existing nvidia-cuda-mps-control daemon on ${CUDA_MPS_PIPE_DIRECTORY}"
    else
      echo "[MPS] Starting nvidia-cuda-mps-control -d (dev=${dev_idx}, workers=${MPS_WORKERS}, pct=${pct}%, cap=${mem_per_w}G/worker)..."
      nvidia-cuda-mps-control -d
      MPS_STARTED_BY_US=1
    fi
  else
    echo "[WARN] nvidia-cuda-mps-control not found in PATH; proceeding with standard CUDA multi-process scheduling" >&2
  fi
}

run_cmd() {
  local label="$1"
  shift
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf "[DRY-RUN][%s] %q" "${label}" "$1"
    shift
    for arg in "$@"; do
      printf " %q" "${arg}"
    done
    printf "\n"
    return 0
  fi
  echo "[RUN][${label}] $*"
  "$@"
}

# Exact single-wait worker pool helpers (zero double-wait 127 false failures!)
declare -a RUNNING_PIDS=()
FAIL_COUNT=0

remove_pid_from_arrays() {
  local target="$1"
  local -a next_run=()
  local -a next_act=()
  local p
  for p in "${RUNNING_PIDS[@]}"; do
    [[ "${p}" != "${target}" ]] && next_run+=("${p}")
  done
  RUNNING_PIDS=("${next_run[@]+"${next_run[@]}"}")
  for p in "${ACTIVE_PIDS[@]}"; do
    [[ "${p}" != "${target}" ]] && next_act+=("${p}")
  done
  ACTIVE_PIDS=("${next_act[@]+"${next_act[@]}"}")
}

reap_one_worker() {
  local mkt="$1"
  local done_pid=""
  local rc=0
  if [[ "${#RUNNING_PIDS[@]}" -eq 0 ]]; then
    return 0
  fi
  if [[ "${BASH_VERSINFO[0]}" -gt 5 || ( "${BASH_VERSINFO[0]}" -eq 5 && "${BASH_VERSINFO[1]}" -ge 1 ) ]]; then
    if wait -n -p done_pid "${RUNNING_PIDS[@]}"; then
      rc=0
    else
      rc=$?
    fi
  else
    done_pid="${RUNNING_PIDS[0]}"
    if wait "${done_pid}"; then
      rc=0
    else
      rc=$?
    fi
  fi
  if [[ -n "${done_pid}" ]]; then
    remove_pid_from_arrays "${done_pid}"
  fi
  if [[ "${rc}" -ne 0 ]]; then
    echo "[ERROR] Worker PID ${done_pid:-unknown} exited with code ${rc} during train_5fam (${mkt})" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
}

# Helper to query resolved per-market/per-family knob from MANIFEST_PLAN_JSON
get_knob() {
  local mkt="$1" cid="$2" field="$3"
  "${PYTHON_BIN}" - "${MANIFEST_PLAN_JSON}" "${mkt}" "${cid}" "${field}" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
val = data["resolved"][sys.argv[2]][sys.argv[3]][sys.argv[4]]
if isinstance(val, (list, dict)):
    print(json.dumps(val, separators=(",", ":")))
else:
    print(val)
PY
}

# Reload Stage 1.5 locked_full_dataset_manifest_{US,CN}.json into MANIFEST_PLAN_JSON for Stage 2
merge_locked_autosize_manifest() {
  local mkt="$1" locked_path="$2"
  MANIFEST_PLAN_JSON="$("${PYTHON_BIN}" - "${MANIFEST_PLAN_JSON}" "${mkt}" "${locked_path}" <<'PY'
import gzip, json, sys
from pathlib import Path

plan = json.loads(sys.argv[1])
mkt = sys.argv[2]
lp = Path(sys.argv[3])
raw = lp.read_bytes()
lm = json.loads(gzip.decompress(raw).decode("utf-8")) if raw[:2] == b"\x1f\x8b" else json.loads(raw.decode("utf-8"))

def _seal_check(obj, path="locked"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "max_epoch_day" and v is not None and int(v) >= 19723:
                raise SystemExit(f"[FATAL] Locked manifest violates <2024 seal: {path}.{k}={v}")
            _seal_check(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            _seal_check(x, f"{path}[{i}]")

_seal_check(lm)
mkt_sec = lm.get(mkt, {}) if isinstance(lm, dict) else {}
fams = mkt_sec.get("families", mkt_sec.get("champions", lm.get("families", {})))
if isinstance(fams, dict) and mkt in plan.get("resolved", {}):
    for cid, cfg in plan["resolved"][mkt].items():
        ov = fams.get(cid)
        if not isinstance(ov, dict):
            continue
        if "hidden_dim" in ov or "D" in ov:
            cfg["D"] = int(ov.get("hidden_dim", ov.get("D")))
        if "backbone_layers" in ov or "L" in ov:
            cfg["L"] = int(ov.get("backbone_layers", ov.get("L")))
        if "tabm_k" in ov or "K" in ov:
            cfg["K"] = int(ov.get("tabm_k", ov.get("K")))
        if "num_experts" in ov or "E" in ov:
            cfg["E"] = int(ov.get("num_experts", ov.get("E")))
        if "memory_heads" in ov or "H" in ov:
            cfg["H"] = int(ov.get("memory_heads", ov.get("H")))
        if "base_lr" in ov or "lr" in ov:
            cfg["lr"] = float(ov.get("base_lr", ov.get("lr")))
            cfg["lr_override"] = True
        if "weight_decay" in ov or "wd" in ov:
            cfg["wd"] = float(ov.get("weight_decay", ov.get("wd")))
            cfg["wd_override"] = True
        if "mm_arm" in ov and str(ov["mm_arm"]).strip():
            cfg["mm_arm"] = str(ov["mm_arm"]).strip()
            cfg["mm_arm_override"] = True
        if "recency_half_life" in ov and ov["recency_half_life"] is not None:
            cfg["recency_half_life"] = max(0, int(ov["recency_half_life"]))
print(json.dumps(plan))
PY
)"
}

# ------------------------------------------------------------------------------
# 7. Pipeline Stage Executors (Strictly FM-8 Isolated Per Market)
# ------------------------------------------------------------------------------
PRIMARY_SEED="${SEEDS%%,*}"

start_mps_if_needed

for MKT in "${MARKETS_LIST[@]}"; do
  MKT_DIR="${OUTPUT_ROOT}/${MKT}"
  D3_DIR="${MKT_DIR}/d3_enrichment"
  NPZ_DIR="${MKT_DIR}/preds_npz"
  CERT_DIR="${MKT_DIR}/certification"
  LOG_DIR="${MKT_DIR}/logs"
  S6_OUT_GZ="${MKT_DIR}/stage6_5fam_${MKT}_${PY_PRECISION}.jsonl.gz"
  W6B_OUT_GZ="${MKT_DIR}/wave6b_rl_${MKT}_${PY_PRECISION}.jsonl.gz"

  if [[ "${MKT}" == "US" ]]; then
    REGIMES_FOR_MKT="US_2013,US_2015"
    PRIMARY_REGIME="US_2013"
  else
    REGIMES_FOR_MKT="CN_2013"
    PRIMARY_REGIME="CN_2013"
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${D3_DIR}" "${NPZ_DIR}" "${CERT_DIR}" "${LOG_DIR}"
  fi

  echo "------------------------------------------------------------------------------"
  echo " [MARKET=${MKT}] FM-8 Isolated Pipeline | Regimes=${REGIMES_FOR_MKT} | Out=${MKT_DIR}"
  echo "------------------------------------------------------------------------------"

  # ---- STAGE 1: Full-History Pre-2024 D3 Streaming Enrichment ----
  if [[ "${STAGE}" == "enrich_d3" || "${STAGE}" == "all" ]]; then
    declare -a D3_ARGS=(
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/enrich_full_dataset_d3.py"
      --market "${MKT}"
      --mode full_history
      --materialization-root "${MATERIALIZATION_ROOT}"
      --output-dir "${D3_DIR}"
      --precision "${PY_PRECISION}"
      --hardware-target "${HW_TARGET}"
      --device "${DEVICE}"
      --max-assets 0
      --max-sessions 0
      --max-ram-gb 4.0
      --dtype fp32
      --seed "${PRIMARY_SEED}"
    )
    if [[ "${STRICT_FAIL_ON_2024}" -eq 1 ]]; then
      D3_ARGS+=(--strict-fail-on-2024)
    fi
    run_cmd "enrich_d3:${MKT}" "${D3_ARGS[@]}"
  fi

  # ---- STAGE 1.5: Uncapped Full-Dataset muP Auto-Sizing (D=256..1536+) + Micro-HPO ----
  if [[ "${STAGE}" == "full_dataset_autosize" || ( "${STAGE}" == "all" && "${ENABLE_AUTOSIZE}" -eq 1 ) ]]; then
    AUTOSIZE_DIR="${MKT_DIR}/autosize_hpo"
    declare -a AUTOSIZE_ARGS=(
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/full_dataset_autosize_hpo_fp32.py"
      --market "${MKT}"
      --champions "${CHAMP_CSV}"
      --hardware-target "${HW_TARGET}"
      --precision "${PY_PRECISION}"
      --device "${DEVICE}"
      --usable-vram-gb "${USABLE_VRAM_GB}"
      --stop-mode "${STOP_MODE}"
      --seed "${PRIMARY_SEED}"
      --output-dir "${AUTOSIZE_DIR}"
    )
    if [[ "${ENABLE_NEGATIVE_AWARE}" -eq 1 && "${MARS_TITAN_INNOVATIONS_MODE:-on}" != "off" ]]; then
      AUTOSIZE_ARGS+=(--enable-negative-aware)
    else
      AUTOSIZE_ARGS+=(--no-enable-negative-aware)
    fi
    run_cmd "full_dataset_autosize:${MKT}" "${AUTOSIZE_ARGS[@]}"
  fi

  # Feed Stage 1.5 locked_full_dataset_manifest_{US,CN}.json directly into Stage 2 (train_5fam)
  LOCKED_AUTOSIZE_MANIFEST="${MKT_DIR}/autosize_hpo/locked_full_dataset_manifest_${MKT}.json"
  if [[ "${STAGE}" == "train_5fam" || "${STAGE}" == "all" ]]; then
    if [[ -f "${LOCKED_AUTOSIZE_MANIFEST}" ]]; then
      merge_locked_autosize_manifest "${MKT}" "${LOCKED_AUTOSIZE_MANIFEST}"
      echo "[AUTOSIZE->TRAIN][${MKT}] Reloaded locked manifest into Stage 2 knobs: ${LOCKED_AUTOSIZE_MANIFEST}"
    elif [[ "${DRY_RUN}" -eq 1 && "${STAGE}" == "all" && "${ENABLE_AUTOSIZE}" -eq 1 ]]; then
      echo "[DRY-RUN][autosize_handoff:${MKT}] Stage 2 will reload ${LOCKED_AUTOSIZE_MANIFEST} (D,L,K,E,H,lr,wd,recency_half_life)"
    fi
  fi

  # ---- STAGE 2: 5-Family Strict-FP32 Training (MPS-Packed Up To MPS_WORKERS) ----
  if [[ "${STAGE}" == "train_5fam" || "${STAGE}" == "all" ]]; then
    RUNNING_PIDS=()
    FAIL_COUNT=0
    for CID in "${UNIQUE_CHAMPS[@]}"; do
      FAM_D="$(get_knob "${MKT}" "${CID}" "D")"
      FAM_L="$(get_knob "${MKT}" "${CID}" "L")"
      FAM_K="$(get_knob "${MKT}" "${CID}" "K")"
      FAM_E="$(get_knob "${MKT}" "${CID}" "E")"
      FAM_H="$(get_knob "${MKT}" "${CID}" "H")"
      FAM_LR="$(get_knob "${MKT}" "${CID}" "lr")"
      FAM_WD="$(get_knob "${MKT}" "${CID}" "wd")"
      FAM_MM="$(get_knob "${MKT}" "${CID}" "mm_arm")"
      FAM_LR_OV="$(get_knob "${MKT}" "${CID}" "lr_override")"
      FAM_WD_OV="$(get_knob "${MKT}" "${CID}" "wd_override")"
      FAM_MM_OV="$(get_knob "${MKT}" "${CID}" "mm_arm_override")"
      FAM_RHL="$(get_knob "${MKT}" "${CID}" "recency_half_life")"
      FAM_EP="$(get_knob "${MKT}" "${CID}" "epochs")"
      FAM_W6A="$(get_knob "${MKT}" "${CID}" "wave6a")"

      W6A_MAP_ARG=""
      if [[ "${FAM_W6A}" != "[]" && -n "${FAM_W6A}" ]]; then
        W6A_MAP_ARG="{\"${CID}\":${FAM_W6A}}"
      fi

      FAM_GZ="${MKT_DIR}/train_${MKT}_${CID}_${PY_PRECISION}.jsonl.gz"
      FAM_LOG="${LOG_DIR}/train_${MKT}_${CID}_${PY_PRECISION}.log"
      # Per-family isolated cert dir during train_5fam prevents concurrent MPS .tmp races
      FAM_CERT_DIR="${CERT_DIR}/train_${CID}"

      declare -a CMD_ARGS=(
        "${PYTHON_BIN}" "${STAGE6_SCRIPT}"
        --regimes "${REGIMES_FOR_MKT}"
        --champions "${CID}"
        --seeds "${SEEDS}"
        --precision "${PY_PRECISION}"
        --hardware-target "${HW_TARGET}"
        --device "${DEVICE}"
        --hidden-dim "${FAM_D}"
        --tabm-k "${FAM_K}"
        --backbone-layers "${FAM_L}"
        --memory-heads "${FAM_H}"
        --num-experts "${FAM_E}"
        --epochs "${FAM_EP}"
        --stop-mode "${STOP_MODE}"
        --min-epochs "${MIN_EPOCHS}"
        --max-epochs "${MAX_EPOCHS}"
        --patience "${PATIENCE}"
        --warmdown-epochs "${WARMDOWN_EPOCHS}"
        --max-assets 0
        --no-run-stage2
        --no-run-rl
        --no-run-cert
        --out-gz "${FAM_GZ}"
        --npz-dir "${NPZ_DIR}"
        --cert-dir "${FAM_CERT_DIR}"
      )
      if [[ "${ENABLE_JEPA_PRETRAIN}" -eq 1 ]]; then
        CMD_ARGS+=(--enable-jepa-pretrain)
      fi
      if [[ "${ENABLE_NEGATIVE_AWARE}" -eq 1 && "${MARS_TITAN_INNOVATIONS_MODE:-on}" != "off" ]]; then
        CMD_ARGS+=(--enable-negative-aware)
      fi
      if [[ "${FAM_LR_OV}" == "True" ]]; then
        CMD_ARGS+=(--base-lr "${FAM_LR}")
      fi
      if [[ "${FAM_WD_OV}" == "True" ]]; then
        CMD_ARGS+=(--weight-decay "${FAM_WD}")
      fi
      if [[ "${FAM_MM_OV}" == "True" ]]; then
        CMD_ARGS+=(--mm-arm "${FAM_MM}")
      fi
      if [[ -n "${FAM_RHL}" && "${FAM_RHL}" != "0" && "${FAM_RHL}" != "None" ]]; then
        CMD_ARGS+=(--recency-half-life "${FAM_RHL}")
      fi
      if [[ -n "${W6A_MAP_ARG}" ]]; then
        CMD_ARGS+=(--wave6a-map "${W6A_MAP_ARG}")
      fi
      if [[ "${MARS_TITAN_INNOVATIONS_MODE:-on}" == "off" ]]; then
        CMD_ARGS+=(--innovations-off)
      fi
      if [[ "${MARS_TITAN_ENABLE_WAVE6C_POST:-0}" == "1" ]]; then
        CMD_ARGS+=(--enable-wave6c-post)
      fi

      if [[ "${DRY_RUN}" -eq 1 ]]; then
        run_cmd "train_5fam:${MKT}:${CID}:D${FAM_D}_L${FAM_L}_K${FAM_K}_E${FAM_E}_H${FAM_H}" "${CMD_ARGS[@]}"
      elif [[ "${MPS_WORKERS}" -gt 1 ]]; then
        while [[ "${#RUNNING_PIDS[@]}" -ge "${MPS_WORKERS}" ]]; do
          reap_one_worker "${MKT}"
        done
        echo "[MPS-DISPATCH][${MKT}][${CID}] D=${FAM_D} L=${FAM_L} K=${FAM_K} E=${FAM_E} H=${FAM_H} ep=${FAM_EP} mm=${FAM_MM} -> ${FAM_LOG}"
        "${CMD_ARGS[@]}" >"${FAM_LOG}" 2>&1 &
        _wpid=$!
        RUNNING_PIDS+=("${_wpid}")
        ACTIVE_PIDS+=("${_wpid}")
      else
        run_cmd "train_5fam:${MKT}:${CID}" "${CMD_ARGS[@]}"
      fi
    done

    if [[ "${DRY_RUN}" -eq 0 ]]; then
      while [[ "${#RUNNING_PIDS[@]}" -gt 0 ]]; do
        reap_one_worker "${MKT}"
      done
      if [[ "${FAIL_COUNT}" -gt 0 ]]; then
        echo "[FATAL] ${FAIL_COUNT} family worker(s) failed for market ${MKT}! Check logs in ${LOG_DIR}." >&2
        exit 1
      fi
    fi
  fi

  # ---- STAGE 3: Wave-6B Interactive Market Sandbox & Frontier RL (Incl. OOD US_2015) ----
  if [[ "${STAGE}" == "wave6b_rl" || "${STAGE}" == "all" ]]; then
    run_cmd "wave6b_rl:${MKT}" \
      "${PYTHON_BIN}" "${WAVE6_SCRIPT}" \
      --part wave6b_rl \
      --regimes "${PRIMARY_REGIME}" \
      --seeds "${SEEDS}" \
      --precision "${PY_PRECISION}" \
      --hardware-target "${HW_TARGET}" \
      --device "${DEVICE}" \
      --max-assets 0 \
      --rl-updates "${RL_UPDATES}" \
      --npz-source-dir "${NPZ_DIR}" \
      --save-npz-dir "${NPZ_DIR}" \
      --out-gz "${W6B_OUT_GZ}"
  fi

  # ---- STAGE 4: Stage-2 + Safe RL + Wave-6B Router (Zero-Shot OOD) + 14-Gate Cert ----
  # Strictly reuses trained exact-precision .npz files from train_5fam (ZERO silent re-training
  # even when manifest defines heterogeneous per-family (D, L, K, E, H, epochs, wave6a)!).
  if [[ "${STAGE}" == "certify" || "${STAGE}" == "all" ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "[DRY-RUN][certify:${MKT}] Would merge per-family resume logs train_${MKT}_*_${PY_PRECISION}.jsonl.gz -> ${S6_OUT_GZ} (if present)"
      echo "[DRY-RUN][certify:${MKT}] Would run artifact-only Stage-6 Certification (NO re-training!) across regimes=${REGIMES_FOR_MKT} champions=${CHAMP_CSV} precision=${PY_PRECISION} device=${DEVICE} rl_updates=${RL_UPDATES} cert_boot=${CERT_BOOT} npz_dir=${NPZ_DIR} cert_dir=${CERT_DIR}"
    else
      # Only merge per-family logs when at least one exists (never clobber standalone S6_OUT_GZ)
      _found_fam_gz=0
      for CID in "${UNIQUE_CHAMPS[@]}"; do
        FAM_GZ="${MKT_DIR}/train_${MKT}_${CID}_${PY_PRECISION}.jsonl.gz"
        if [[ -s "${FAM_GZ}" ]]; then
          _found_fam_gz=1
          break
        fi
      done
      if [[ "${_found_fam_gz}" -eq 1 ]]; then
        : > "${S6_OUT_GZ}"
        for CID in "${UNIQUE_CHAMPS[@]}"; do
          FAM_GZ="${MKT_DIR}/train_${MKT}_${CID}_${PY_PRECISION}.jsonl.gz"
          if [[ -s "${FAM_GZ}" ]]; then
            cat "${FAM_GZ}" >> "${S6_OUT_GZ}"
          fi
        done
      fi

      echo "[RUN][certify:${MKT}] Artifact-only Stage-6 Certification (regimes=${REGIMES_FOR_MKT}, precision=${PY_PRECISION}, cert_boot=${CERT_BOOT})"
      "${PYTHON_BIN}" - \
        "${STAGE6_SCRIPT}" \
        "${MKT}" \
        "${REGIMES_FOR_MKT}" \
        "${CHAMP_CSV}" \
        "${SEEDS}" \
        "${PY_PRECISION}" \
        "${HW_TARGET}" \
        "${DEVICE}" \
        "${RL_UPDATES}" \
        "${CERT_BOOT}" \
        "${NPZ_DIR}" \
        "${CERT_DIR}" \
        "${S6_OUT_GZ}" \
        "${MANIFEST_PLAN_JSON}" <<'PY'
import datetime
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

(
    stage6_script_s,
    market,
    regimes_csv,
    champ_csv,
    seeds_csv,
    precision,
    hw_target,
    device_str,
    rl_updates_s,
    cert_boot_s,
    npz_dir_s,
    cert_dir_s,
    s6_out_gz_s,
    manifest_plan_s,
) = sys.argv[1:15]

stage6_path = Path(stage6_script_s).resolve()
if str(stage6_path.parent) not in sys.path:
    sys.path.insert(0, str(stage6_path.parent))
spec = importlib.util.spec_from_file_location("stage6_super_champion_cert_lab", str(stage6_path))
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import {stage6_path}")
s6 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = s6
spec.loader.exec_module(s6)

regimes = [r.strip() for r in regimes_csv.split(",") if r.strip()]
champions = [c.strip() for c in champ_csv.split(",") if c.strip()]
seeds = [int(x.strip()) for x in seeds_csv.split(",") if x.strip()]
rl_updates = int(rl_updates_s)
cert_boot = int(cert_boot_s)
npz_dir = Path(npz_dir_s)
cert_dir = Path(cert_dir_s)
cert_dir.mkdir(parents=True, exist_ok=True)
s6_out_gz = Path(s6_out_gz_s)
manifest_plan = json.loads(manifest_plan_s)

bw_profile = s6.build_blackwell_profile(hw_target, precision=precision)
done_map = s6.load_done_gz(s6_out_gz) if s6_out_gz.is_file() else {}

def _resolve_ens_npzs_for_regime(regime: str) -> dict[str, Path]:
    ens_map: dict[str, Path] = {}
    for cid in champions:
        # 1. Prefer canonical pre-built multi-seed ensemble archive of exact precision
        canon_ens = npz_dir / f"stage6_3seed__{regime}__{cid}__{bw_profile.precision}.npz"
        if canon_ens.is_file():
            ens_map[cid] = canon_ens
            continue
        # 2. Otherwise gather exact-precision per-seed .npz files (from done_map first, then glob)
        seed_paths: list[Path] = []
        seen_p: set[Path] = set()
        for rec in done_map.values():
            if (
                str(rec.get("regime")) == regime
                and str(rec.get("champion_id")) == cid
                and str(rec.get("precision")) == bw_profile.precision
                and rec.get("npz_path")
            ):
                p = Path(str(rec["npz_path"]))
                if p.is_file() and p not in seen_p:
                    seen_p.add(p)
                    seed_paths.append(p)
        if not seed_paths and npz_dir.is_dir():
            for p in sorted(npz_dir.glob(f"s6__{regime}__{cid}__{bw_profile.precision}__*.npz")):
                if p.is_file() and p not in seen_p:
                    seen_p.add(p)
                    seed_paths.append(p)
        if seed_paths:
            ens_map[cid] = s6.build_multiseed_champion_npz(
                seed_paths,
                canon_ens,
                market=market,
                regime=regime,
                champion_id=cid,
                precision=bw_profile.precision,
            )
    return ens_map

ens_by_regime: dict[str, dict[str, Path]] = {}
for regime in regimes:
    ens_by_regime[regime] = _resolve_ens_npzs_for_regime(regime)

for regime in regimes:
    ens_npzs = ens_by_regime[regime]
    if not ens_npzs:
        raise FileNotFoundError(
            f"[FATAL] No trained exact-precision ({bw_profile.precision}) .npz artifacts found for "
            f"regime={regime}, champions={champions} in {npz_dir}. Run --stage train_5fam first!"
        )
    stage6_summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        regime=regime,
        market=market,
        precision=bw_profile.precision,
        hardware_target=bw_profile.target,
        seeds=seeds,
        resolved_manifest_market=manifest_plan.get("resolved", {}).get(market, {}),
        champion_ensemble_npzs={k: str(v) for k, v in ens_npzs.items()},
        artifact_only_cert_no_retrain=True,
    )
    avail_fams = [k for k in s6.FIVE_FAM_STAGE6_KEYS if k in ens_npzs]
    have_core_fams = all(k in ens_npzs for k in s6.FOUR_FAM_STAGE6_KEYS)
    if have_core_fams:
        fam_npzs = {k: dict(np.load(ens_npzs[k], allow_pickle=False)) for k in avail_fams}
        ood_fam_npzs = None
        if regime == "US_2013" and "US_2015" in ens_by_regime:
            ood_map = ens_by_regime["US_2015"]
            if all(k in ood_map for k in avail_fams):
                ood_fam_npzs = {k: dict(np.load(ood_map[k], allow_pickle=False)) for k in avail_fams}
        stage6_summary["stage2"] = s6.run_stage6_real_stage2(
            fam_npzs, market=market, device_str=device_str
        )
        stage6_summary["safe_rl"] = s6.run_stage6_safe_rl_suite(
            fam_npzs,
            market=market,
            bw_profile=bw_profile,
            device_str=device_str,
            n_train_steps=rl_updates,
            seed=seeds[0],
        )
        stage6_summary["wave6b_rl_router"] = s6.run_stage6_wave6b_rl_router(
            fam_npzs,
            market=market,
            bw_profile=bw_profile,
            device_str=device_str,
            n_train_steps=max(16, rl_updates // 4),
            seed=seeds[0],
            ood_eval_npzs=ood_fam_npzs,
        )

    cert_p = cert_dir / f"stage6_certification_{regime}_{bw_profile.precision}.json"
    cert_rep = s6.run_stage6_14gate_certification(
        ens_npzs,
        regime=regime,
        market=market,
        cert_out_path=cert_p,
        n_boot=cert_boot,
        seed=seeds[0],
    )
    stage6_summary["certification_json"] = str(cert_p)
    stage6_summary["certified_models"] = list(cert_rep.get("models", {}).keys())

    exec_p = cert_dir / f"stage6_exec_summary_{regime}_{bw_profile.precision}.json"
    s6._write_json_atomic(exec_p, stage6_summary)
    print(f"[STAGE-6 CERTIFY COMPLETE {regime}] models={len(ens_npzs)} -> {exec_p}", flush=True)
PY
    fi
  fi
done

echo "[DONE] MARS-TITAN launcher completed cleanly (hardware=${HARDWARE}, market=${MARKET}, stage=${STAGE}, dry_run=${DRY_RUN})."

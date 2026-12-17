#!/usr/bin/env bash
# Colab G4 (RTX PRO 6000 96 GB, sm_120) / H100 (80 GB HBM3, sm_90) node bootstrap for v13.
#
# Runs INSIDE the Colab VM. It checks the hardware, installs rclone and uv from pinned,
# SHA-256 verified binaries, brings the code archive, the data blocks and the previous
# results of the node from Google Drive to local disk (never through a mounted Drive),
# builds the locked environment, verifies CUDA / strict FP32 / Triton, starts CUDA MPS,
# launches the campaign in the background and pushes results to Drive every few minutes.
# Every step is idempotent, so the same command is used for the first start and for relays.
#
# Usage (from the DGX):
#   colab upload -s f1 scripts/colab_g4_bootstrap_v13.sh /content/colab_g4_bootstrap_v13.sh
#   colab upload -s f1 node.env    /content/v13_node.env
#   colab upload -s f1 rclone.conf /content/v13_rclone.conf
#   colab ssh -s f1 -- bash /content/colab_g4_bootstrap_v13.sh anchor
#
# Commands: anchor (prepare + launch + follow), prepare, launch, status, push, stop, cleanup,
#           verify.
#
# Settings are V13_* variables read from the environment and from /content/v13_node.env
# (plain KEY=VALUE lines, never evaluated by the shell). Required: V13_NODE, V13_CAMPAIGN_ID.

set -euo pipefail
umask 077

# --- pinned tools (official binaries, linux x86_64) ---------------------------------------
RCLONE_VERSION="${V13_RCLONE_VERSION:-v1.76.0}"
RCLONE_SHA256="${V13_RCLONE_SHA256:-b00f00b3266c3764413afe599d3ec316f6f43b3e0ea8a0bc1d186d2133e46df7}"
UV_VERSION="${V13_UV_VERSION:-0.12.21}"
UV_SHA256="${V13_UV_SHA256:-23f02075b652bb1df64178cfae41b5caf160822e720e2663568f3f5d63bc52c0}"

HOLDOUT_TOKEN="holdout_2024"
MAX_EPOCH_DAY=19723 # 2024-01-01: every session day must be strictly below
LAUNCHER_REL="scripts/run_family_campaign_v13_fp32.py"
BOOT_DIR="${V13_BOOT_DIR:-/content}"
ENV_FILE="${V13_ENV_FILE:-${BOOT_DIR}/v13_node.env}"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
STEP_ERROR=""
CURRENT_STEP="init"

log() {
  local line
  line="[v13 $(date -u +%H:%M:%SZ)] $*"
  printf '%s\n' "$line"
  if [[ -n "${LOGS:-}" && -d "${LOGS:-}" ]]; then
    printf '%s\n' "$line" >>"$LOGS/bootstrap.log" 2>/dev/null || true
  fi
}

die() {
  printf '[v13] FATAL: %s\n' "$*" >&2
  exit 2
}

# --- settings ------------------------------------------------------------------------------
load_env_file() {
  local line key value
  [[ -f "$ENV_FILE" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    [[ "$key" =~ ^V13_[A-Z0-9_]+$ ]] || die "invalid key in $ENV_FILE: $key"
    [[ "$value" =~ ^[A-Za-z0-9._:/@%+=,\ -]*$ ]] || die "unsafe value for $key in $ENV_FILE"
    # The environment wins over the file, so a manual override is always possible.
    if [[ -z "${!key+x}" ]]; then
      printf -v "$key" '%s' "$value"
      export "${key?}"
    fi
  done <"$ENV_FILE"
}

load_gpu_profile() {
  local file="$STATE/gpu_profile.env" line key value
  [[ -f "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    case "$key" in
      DETECTED_GPU_TYPE | HARDWARE | GPU_PATTERN | GPU_CAPABILITY | MIN_VRAM_GIB | GPU_ARCH_DOT | GPU_ARCH_NUM | GPU_SM)
        printf -v "$key" '%s' "$value"
        ;;
    esac
  done <"$file"
}

save_gpu_profile() {
  local tmp="$STATE/gpu_profile.env.tmp.$$"
  cat >"$tmp" <<EOF
DETECTED_GPU_TYPE=$DETECTED_GPU_TYPE
HARDWARE=$HARDWARE
GPU_PATTERN=$GPU_PATTERN
GPU_CAPABILITY=$GPU_CAPABILITY
MIN_VRAM_GIB=$MIN_VRAM_GIB
GPU_ARCH_DOT=$GPU_ARCH_DOT
GPU_ARCH_NUM=$GPU_ARCH_NUM
GPU_SM=$GPU_SM
EOF
  mv -f "$tmp" "$STATE/gpu_profile.env"
}

load_settings() {
  load_env_file
  NODE="${V13_NODE:-}"
  CAMPAIGN="${V13_CAMPAIGN_ID:-}"
  [[ "$NODE" =~ ^(f1|f2|f3|f4|f5)$ ]] || die "V13_NODE must be one of f1..f5 (got '$NODE')"
  [[ "$CAMPAIGN" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || die "V13_CAMPAIGN_ID is missing or unsafe"
  RELAY_INDEX="${V13_RELAY_INDEX:-1}"
  [[ "$RELAY_INDEX" =~ ^[0-9]+$ ]] || die "V13_RELAY_INDEX must be an integer"
  DRIVE_REMOTE="${V13_DRIVE_REMOTE:-gdrive:mars-titan-v13}"
  CODE_ARCHIVE="${V13_CODE_ARCHIVE:-code/${CAMPAIGN}/repo.tar.gz}"
  DATA_REMOTE_DIR="${V13_DATA_REMOTE_DIR:-data/dataset_v13_launch}"
  HARDWARE_EXPLICIT="${V13_HARDWARE:-}"
  REQUESTED_GPU_TYPE="$(printf '%s' "${V13_GPU_TYPE:-}" | tr '[:lower:]' '[:upper:]' | tr -d ' ')"
  ALLOWED_GPUS="$(printf '%s' "${V13_ALLOWED_GPUS:-}" | tr '[:lower:]' '[:upper:]' | tr -d ' ')"
  if [[ -z "$ALLOWED_GPUS" ]]; then
    if [[ -n "$REQUESTED_GPU_TYPE" ]]; then
      ALLOWED_GPUS="$REQUESTED_GPU_TYPE"
    elif [[ "$HARDWARE_EXPLICIT" == "h100_80gb" ]]; then
      ALLOWED_GPUS="H100"
    else
      ALLOWED_GPUS="G4"
    fi
  fi
  if [[ "$REQUESTED_GPU_TYPE" == "H100" ]] || { [[ -z "$REQUESTED_GPU_TYPE" ]] && [[ "$HARDWARE_EXPLICIT" == "h100_80gb" ]]; }; then
    DETECTED_GPU_TYPE="H100"
    HARDWARE="${HARDWARE_EXPLICIT:-h100_80gb}"
    GPU_PATTERN="${V13_GPU_NAME_PATTERN:-H100}"
    GPU_CAPABILITY="${V13_COMPUTE_CAP:-9.0}"
    MIN_VRAM_GIB="${V13_MIN_VRAM_GIB:-76}"
  else
    DETECTED_GPU_TYPE="G4"
    HARDWARE="${HARDWARE_EXPLICIT:-rtx_pro_6000}"
    GPU_PATTERN="${V13_GPU_NAME_PATTERN:-RTX PRO 6000}"
    GPU_CAPABILITY="${V13_COMPUTE_CAP:-12.0}"
    MIN_VRAM_GIB="${V13_MIN_VRAM_GIB:-88}"
  fi
  GPU_ARCH_DOT="$GPU_CAPABILITY"
  GPU_ARCH_NUM="${GPU_CAPABILITY//./}"
  GPU_SM="sm_${GPU_ARCH_NUM}"
  RELAY_HOURS="${V13_RELAY_HOURS:-22.5}"
  MIN_LAUNCH_HOURS="${V13_MIN_LAUNCH_HOURS:-0.25}"
  PUSH_INTERVAL_S="${V13_PUSH_INTERVAL_S:-300}"
  HEARTBEAT_INTERVAL_S="${V13_HEARTBEAT_INTERVAL_S:-60}"
  TICK_S="${V13_TICK_S:-5}"
  PUSH_MIN_AGE_S="${V13_PUSH_MIN_AGE_S:-20}"
  STOP_GRACE_S="${V13_STOP_GRACE_S:-600}"
  FINAL_PUSH_RETRY_S="${V13_FINAL_PUSH_RETRY_S:-60}"
  SELF_UNASSIGN_DELAY_S="${V13_SELF_UNASSIGN_DELAY_S:-900}"
  MIN_DISK_GIB="${V13_MIN_DISK_GIB:-60}"
  MIN_RAM_GIB="${V13_MIN_RAM_GIB:-24}"
  MIN_CORES="${V13_MIN_CORES:-4}"
  UV_EXTRAS="${V13_UV_EXTRAS:-cuda research data reinforcement optimizers}"
  UV_SYNC_MODE="${V13_UV_SYNC_MODE:-locked}"
  TORCH_VERSION="${V13_TORCH_VERSION:-2.14.0+cu130}"
  TRITON_VERSION="${V13_TRITON_VERSION:-3.8.0}"
  REQUIRE_MPS="${V13_REQUIRE_MPS:-0}"
  STEP_RETRIES="${V13_STEP_RETRIES:-3}"
  DATA_STEP_RETRIES="${V13_DATA_STEP_RETRIES:-6}"
  DATA_GROUPS="${V13_DATA_GROUPS:-}"
  local value
  for value in "$DRIVE_REMOTE" "$CODE_ARCHIVE" "$DATA_REMOTE_DIR"; do
    [[ "$value" != *"$HOLDOUT_TOKEN"* ]] || die "a remote path contains '$HOLDOUT_TOKEN'"
  done

  WORK="${V13_WORK:-/content/work}"
  STATE="$WORK/state"
  LOGS="$WORK/logs"
  SECRETS="$WORK/secrets"
  BIN="$WORK/bin"
  CODE_ROOT="$WORK/code/$CAMPAIGN"
  REPO="$CODE_ROOT/repo"
  DATA_ROOT="$WORK/data/$(basename "$DATA_REMOTE_DIR")"
  OUT_ROOT="$WORK/runs"
  RUN_DIR="$OUT_ROOT/$CAMPAIGN/$NODE"
  VENV="$WORK/venv"
  RCLONE_CONF="$SECRETS/rclone.conf"
  UPLOADED_CONF="$BOOT_DIR/v13_rclone.conf"
  STOP_REQUEST="$BOOT_DIR/v13_stop_request"
  HEARTBEAT="$STATE/heartbeat.json"
  TOOLS="$STATE/v13_tools.py"
  REMOTE_RUN="$DRIVE_REMOTE/runs/$CAMPAIGN/$NODE"
  LAUNCHER_LOG="$LOGS/launcher.log"
  mkdir -p "$STATE" "$LOGS" "$SECRETS" "$BIN" "$CODE_ROOT" "$RUN_DIR" "$WORK/cache"
  chmod 700 "$SECRETS"
  load_gpu_profile
  export PATH="$BIN:$PATH"
  export RCLONE_CONFIG="$RCLONE_CONF"
  # Drive throttles the request that closes a chunked (resumable) upload of the shared rclone
  # client for long stretches; an upload sent as one request goes through (measured 2026-11-30).
  export RCLONE_DRIVE_UPLOAD_CUTOFF="${V13_DRIVE_UPLOAD_CUTOFF:-4G}"

  # Detached children run from a private, content-addressed copy of this script, so a later
  # re-upload of the bootstrap can never change a script that is being executed.
  local digest
  digest="$(sha256sum <"$SELF" | cut -c1-16)"
  SELF_COPY="$STATE/bootstrap.$digest.sh"
  if [[ ! -f "$SELF_COPY" ]]; then
    install -m 700 "$SELF" "$SELF_COPY.tmp.$$"
    mv -f "$SELF_COPY.tmp.$$" "$SELF_COPY"
  fi
  write_tools
  if [[ ! -s "$STATE/session_start_epoch" ]]; then
    printf '%s\n' "${V13_SESSION_START_EPOCH:-$(date +%s)}" >"$STATE/session_start_epoch"
  fi
  SESSION_START="$(cat "$STATE/session_start_epoch")"
}

# --- python helpers (stdlib only; run with the system python3 or the project venv) --------
write_tools() {
  cat >"$TOOLS.tmp.$$" <<'PYTOOLS'
#!/usr/bin/env python3
"""Helpers of colab_g4_bootstrap_v13.sh. Standard library only, any Python >= 3.8."""
import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time

HEARTBEAT_SCHEMA = "colab_g4_v13_heartbeat/1"
SYNC_SCHEMA = "colab_g4_v13_sync/1"
HOLDOUT_TOKEN = "holdout_2024"
# Final states of the launcher's status.json (campaign_v13/launcher.py) and the older names,
# mapped to what the watcher understands.
LAUNCHER_STATE_ALIASES = {
    "running": "running",
    "campaign_complete": "completed", "dry_run_complete": "completed", "completed": "completed",
    "relay_complete": "relay_timeout", "relay_timeout": "relay_timeout",
    "workers_failed": "failed", "stopped_with_open_jobs": "failed", "failed": "failed",
    "all_jobs_failed": "failed",
}
NEVER_PUSH_PATHS = ("STOP",)  # the launcher's own stop flag must never reach the next relay
NEVER_PUSH = ("*.tmp", "*.tmp.*", "*.partial", "*.part", "*.lock", "*~", ".~*", "*.swp")
APPEND_SAFE = (".jsonl", ".jsonl.gz", ".log", ".txt", ".csv")


def write_json_atomic(path, value):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(value, fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def env_int(name):
    try:
        return int(float(os.environ.get(name, "")))
    except ValueError:
        return None


def gpu_stats():
    query = "--query-gpu=memory.used,memory.total,utilization.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        used, total, util = [int(float(x.strip())) for x in out.splitlines()[0].split(",")]
        return used, total, util
    except Exception:
        return None, None, None


def tail_lines(path, count=12, width=300):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 16384))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [line[:width] for line in text.splitlines()[-count:]]


def cmd_heartbeat(args):
    env = os.environ.get
    used, total, util = gpu_stats()
    try:
        disk_free = round(shutil.disk_usage(env("HB_WORK", "/")).free / 2.0**30, 1)
    except OSError:
        disk_free = None
    write_json_atomic(args.path, {
        "schema": HEARTBEAT_SCHEMA,
        "node": env("HB_NODE", ""),
        "campaign_id": env("HB_CAMPAIGN", ""),
        "relay_index": env_int("HB_RELAY_INDEX"),
        "epoch": time.time(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": args.phase,
        "step": args.step,
        "error": args.error[:1000],
        "launcher_state": env("HB_LAUNCHER_STATE", "none"),
        "launcher_alive": env("HB_LAUNCHER_ALIVE", "0") == "1",
        "launcher_exit_code": env_int("HB_LAUNCHER_EXIT"),
        "relay_hours": env("HB_RELAY_HOURS", ""),
        "stop_requested": env("HB_STOP_REQUESTED", "0") == "1",
        "push_seq": env_int("HB_PUSH_SEQ") or 0,
        "push_last_ok_epoch": env_int("HB_PUSH_LAST_OK"),
        "push_last_rc": env_int("HB_PUSH_LAST_RC"),
        "final_push_ok": env("HB_FINAL_PUSH_OK", "0") == "1",
        "mps_active": env("HB_MPS_ACTIVE", "0") == "1",
        "session_start_epoch": env_int("HB_SESSION_START"),
        "gpu_mem_used_mib": used,
        "gpu_mem_total_mib": total,
        "gpu_util_pct": util,
        "disk_free_gib": disk_free,
        "log_tail": tail_lines(env("HB_LAUNCHER_LOG")) if env("HB_LAUNCHER_LOG") else [],
    })
    return 0


def cmd_status_state(args):
    """Print the launcher state of status.json, but only if it was written by this launch.

    A launcher run with --dry-run writes its status under dry_run/ instead.
    """
    side = os.path.join(os.path.dirname(args.path), "dry_run", "status.json")
    answer = "none"
    for path in (args.path, side):
        data = read_json(path)
        if not isinstance(data, dict):
            continue
        try:
            fresh = os.stat(path).st_mtime >= float(args.launch_epoch) - 2.0
        except OSError:
            fresh = False
        if not fresh:
            answer = "stale"
            continue
        state = LAUNCHER_STATE_ALIASES.get(str(data.get("state")), "unknown")
        budget = data.get("budget") if isinstance(data.get("budget"), dict) else {}
        if state == "relay_timeout" and budget.get("stop_reason") == "ccu_budget":
            state = "budget_exhausted"  # a new session would stop at once: do not relay
        print(state)
        return 0
    print(answer)
    return 0


def cmd_snapshot(args):
    """Choose what this push uploads and what its commit marker lists.

    Files being written right now (younger than --min-age) are deferred, except append-only
    logs, which are safe to upload as a prefix. A deferred file stays in the marker only if an
    older copy of it was committed before, so the marker always describes files that are
    complete on Drive.
    """
    now = time.time()
    previous = read_json(args.previous) or {}
    before = {}
    for entry in previous.get("files", []):
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            before[entry["path"]] = entry
    transfer, committed, deferred, skipped = [], [], 0, 0
    for base, dirs, names in os.walk(args.run_dir):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, args.run_dir)
            if HOLDOUT_TOKEN in rel:
                raise SystemExit("refusing to push a path that contains %s" % HOLDOUT_TOKEN)
            if os.path.islink(path) or not os.path.isfile(path) or "\n" in rel:
                skipped += 1
                continue
            if rel in NEVER_PUSH_PATHS:
                skipped += 1
                continue
            if any(fnmatch.fnmatch(name, pattern) for pattern in NEVER_PUSH):
                skipped += 1
                continue
            try:
                info = os.stat(path)
            except OSError:
                continue
            young = now - info.st_mtime < args.min_age and not rel.endswith(APPEND_SAFE)
            if young:
                deferred += 1
                if rel in before:
                    committed.append(before[rel])
                continue
            transfer.append(rel)
            committed.append({"path": rel, "size": info.st_size})
    with open(args.transfer, "w") as fh:
        fh.write("".join(rel + "\n" for rel in transfer))
    write_json_atomic(args.marker, {
        "schema": SYNC_SCHEMA,
        "seq": args.seq,
        "epoch": now,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "node": os.environ.get("HB_NODE", ""),
        "campaign_id": os.environ.get("HB_CAMPAIGN", ""),
        "relay_index": env_int("HB_RELAY_INDEX"),
        "final": bool(args.final),
        "launcher_state": args.launcher_state,
        "files": committed,
        "bytes": sum(int(entry.get("size") or 0) for entry in committed),
    })
    print(json.dumps({
        "transfer": len(transfer), "committed": len(committed),
        "deferred": deferred, "skipped": skipped,
    }))
    return 0


def marker_paths(marker):
    if not isinstance(marker, dict) or marker.get("schema") != SYNC_SCHEMA:
        raise SystemExit("the sync marker is missing or has an unknown schema")
    paths = []
    for entry in marker.get("files", []):
        rel = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(rel, str) or not rel or rel.startswith("/") or "\n" in rel:
            raise SystemExit("unsafe path in the sync marker")
        if ".." in rel.split("/") or HOLDOUT_TOKEN in rel:
            raise SystemExit("unsafe path in the sync marker")
        paths.append(rel)
    return paths


def cmd_marker_files(args):
    paths = marker_paths(read_json(args.marker))
    with open(args.out, "w") as fh:
        fh.write("".join(rel + "\n" for rel in paths))
    print(len(paths))
    return 0


def cmd_verify_restore(args):
    marker = read_json(args.marker)
    missing, resized = [], []
    for entry in marker.get("files", []):
        path = os.path.join(args.run_dir, entry["path"])
        if not os.path.isfile(path):
            missing.append(entry["path"])
        elif os.path.getsize(path) != entry.get("size"):
            resized.append(entry["path"])
    report = {
        "seq": marker.get("seq"),
        "relay_index": marker.get("relay_index"),
        "launcher_state": marker.get("launcher_state"),
        "files": len(marker.get("files", [])),
        "missing_count": len(missing),
        "missing": missing[:50],
        "resized_count": len(resized),
        "resized": resized[:50],
    }
    write_json_atomic(args.report, report)
    print("restored %d files from push %s (missing %d, changed after the commit %d)" % (
        report["files"], report["seq"], len(missing), len(resized)))
    return 1 if missing else 0


def cmd_relay_hours(args):
    remaining = float(args.relay_hours) - (time.time() - float(args.session_start)) / 3600.0
    print("%.3f" % max(0.0, remaining))
    return 0 if remaining >= float(args.minimum) else 1


def cmd_json_get(args):
    data = read_json(args.path)
    value = data.get(args.key) if isinstance(data, dict) else None
    if value is None:
        return 1
    print(str(value).lower() if isinstance(value, bool) else value)
    return 0


def cmd_verify_env(args):
    """Check torch + CUDA + strict FP32 + Triton. Fails closed without the expected GPU."""
    checks = []

    def check(name, ok, detail, required=True):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail), "required": required})

    try:
        import torch
    except Exception as exc:
        torch = None
        check("import_torch", False, repr(exc))
    if torch is not None:
        check("torch_version", torch.__version__ == args.torch_version, torch.__version__)
        check("default_dtype_float32", torch.get_default_dtype() == torch.float32,
              torch.get_default_dtype())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        flags_off = (
            not torch.backends.cuda.matmul.allow_tf32
            and not torch.backends.cudnn.allow_tf32
            and torch.get_float32_matmul_precision() == "highest"
        )
        check("tf32_flags_off", flags_off, "matmul/cudnn allow_tf32 False, precision highest")
        override = os.environ.get("NVIDIA_TF32_OVERRIDE")
        check("nvidia_tf32_override_0", override == "0", "NVIDIA_TF32_OVERRIDE=%r" % override)
        cublas = os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "")
        check("torch_tf32_env_off", cublas in ("", "0"),
              "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=%r" % cublas)
        check("autocast_disabled", not torch.is_autocast_enabled(), "no autocast context")
        cuda = bool(torch.cuda.is_available())
        check("cuda_available", cuda, "torch.cuda.is_available() = %s" % cuda)
        device = "cuda:0" if cuda else "cpu"
        if cuda:
            name = torch.cuda.get_device_name(0)
            capability = "%d.%d" % torch.cuda.get_device_capability(0)
            total_gib = torch.cuda.get_device_properties(0).total_memory / 2.0**30
            check("gpu_name", args.gpu_pattern in name, name)
            check("gpu_capability", capability == args.capability, capability)
            check("gpu_memory", total_gib >= args.min_vram_gib, "%.1f GiB" % total_gib)
        # Numerical probe: a float32 matmul against a float64 reference. Strict FP32 gives
        # ~1e-7 relative error; TF32 (10-bit mantissa) gives ~1e-4 or worse.
        gen = torch.Generator().manual_seed(1234)
        a = torch.randn(1024, 1024, generator=gen, dtype=torch.float32)
        b = torch.randn(1024, 1024, generator=gen, dtype=torch.float32)
        reference = a.double() @ b.double()
        product = a.to(device) @ b.to(device)
        error = ((product.double().cpu() - reference).norm() / reference.norm()).item()
        check("matmul_dtype_float32", product.dtype == torch.float32, product.dtype)
        check("matmul_fp32_exact", error < 1e-5, "relative error %.3e on %s" % (error, device))
    try:
        import triton
        check("triton_version", triton.__version__ == args.triton_version, triton.__version__)
    except Exception as exc:
        triton = None
        check("triton_version", False, repr(exc))
    if torch is not None and triton is not None and torch.cuda.is_available():
        try:  # informational: a trivial JIT kernel on the GPU
            import triton.language as tl

            @triton.jit
            def _v13_add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
                offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offsets < n
                x = tl.load(x_ptr + offsets, mask=mask)
                y = tl.load(y_ptr + offsets, mask=mask)
                tl.store(out_ptr + offsets, x + y, mask=mask)

            x = torch.arange(4096, dtype=torch.float32, device="cuda")
            y = torch.ones_like(x)
            out = torch.empty_like(x)
            _v13_add[(triton.cdiv(4096, 1024),)](x, y, out, 4096, BLOCK=1024)
            check("triton_jit_smoke", bool(torch.equal(out, x + y)), "vector add", required=False)
        except Exception as exc:
            check("triton_jit_smoke", False, repr(exc)[:300], required=False)
    ok = all(entry["ok"] for entry in checks if entry["required"])
    write_json_atomic(args.out, {"ok": ok, "checks": checks, "python": sys.version.split()[0]})
    for entry in checks:
        tag = "ok  " if entry["ok"] else ("FAIL" if entry["required"] else "warn")
        print("%s %s: %s" % (tag, entry["name"], entry["detail"]))
    return 0 if ok else 1


def cmd_check_epochs(args):
    """Every session day in the universe indexes must be before 2024-01-01."""
    import numpy as np

    checked, violations = [], []
    for base, dirs, names in os.walk(args.data_root):
        if any(HOLDOUT_TOKEN in item for item in list(dirs) + list(names)):
            raise SystemExit("a %s path is present under the data root" % HOLDOUT_TOKEN)
        dirs.sort()
        for name in sorted(names):
            if not (name.startswith("universe_index_") and name.endswith(".npz")):
                continue
            path = os.path.join(base, name)
            with np.load(path, allow_pickle=False) as data:
                if "session_epochs" not in data.files:
                    continue
                epochs = data["session_epochs"]
                top = int(epochs.max()) if epochs.size else -1
            rel = os.path.relpath(path, args.data_root)
            checked.append({"file": rel, "max_epoch_day": top})
            if top >= args.max_epoch_day:
                violations.append(rel)
    print(json.dumps({"checked": checked, "violations": violations}))
    return 1 if violations else 0


def sha256_path(path, chunk=4 << 20):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb", buffering=0) as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_sha_manifest(path):
    """Read a 'sha256sum' style manifest into {relative path: digest}."""
    expected = {}
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line:
                continue
            digest, sep, rel = line.partition("  ")
            unsafe = rel.startswith("/") or ".." in rel.split("/") or HOLDOUT_TOKEN in rel
            if not sep or len(digest) != 64 or not rel or unsafe:
                raise SystemExit("invalid or unsafe line in the data manifest")
            expected[rel] = digest
    return expected


def dataset_expectations(data_root, known, max_epoch_day):
    """Digests and seals declared by the dataset's own manifest.json files.

    Understands the v13/v14 session store (schema session_store_v13: chunks[].sha256), the v13
    feature blocks (schema_version v13_feature_block_*: files{}.sha256/bytes), and the v14 CSR
    feature blocks (schema_version v14_csr_block_*: files{}.sha256/bytes plus optional
    overlay_dir/manifest.json -> overlay_manifest_sha256).
    """
    expected, problems = {}, []
    visited_manifests = set()

    def _check_feature_block_manifest(data, base, rel):
        if rel in visited_manifests:
            return
        visited_manifests.add(rel)
        top = data.get("max_session_epoch_day")
        if not isinstance(top, int) or top >= max_epoch_day:
            problems.append(
                "%s: max_session_epoch_day=%r is not before day %d" % (rel, top, max_epoch_day))
        if data.get("dtype_features") != "float32":
            problems.append("%s: dtype_features=%r is not float32" % (rel, data.get("dtype_features")))
        for name, info in (data.get("files") or {}).items():
            info = info if isinstance(info, dict) else {}
            expected[os.path.join(base, name)] = (info.get("sha256"), info.get("bytes"))
        overlay_dir = data.get("overlay_dir")
        if overlay_dir:
            ov_str = str(overlay_dir).strip()
            ov_parts = [p for p in ov_str.replace("\\", "/").split("/") if p]
            if not ov_str or ov_str.startswith("/") or ".." in ov_parts or HOLDOUT_TOKEN in ov_str:
                problems.append("%s: unsafe overlay_dir=%r" % (rel, overlay_dir))
                return
            ov_rel = os.path.join(base, ov_str, "manifest.json")
            ov_sha = data.get("overlay_manifest_sha256")
            if not isinstance(ov_sha, str) or len(ov_sha) != 64:
                problems.append("%s: missing or invalid overlay_manifest_sha256=%r" % (rel, ov_sha))
            else:
                expected[ov_rel] = (ov_sha, None)
            ov_data = read_json(os.path.join(data_root, ov_rel))
            if not isinstance(ov_data, dict):
                problems.append("unreadable overlay manifest: %s" % ov_rel)
                return
            ov_schema = str(ov_data.get("schema_version", ""))
            if not ov_schema.startswith(("v13_feature_block", "v14_csr_block")):
                problems.append("%s: unexpected overlay schema_version=%r" % (ov_rel, ov_schema))
                return
            _check_feature_block_manifest(ov_data, os.path.dirname(ov_rel), ov_rel)

    for rel in sorted(known):
        if os.path.basename(rel) != "manifest.json":
            continue
        data = read_json(os.path.join(data_root, rel))
        base = os.path.dirname(rel)
        if not isinstance(data, dict):
            problems.append("unreadable dataset manifest: %s" % rel)
            continue
        if data.get("schema") == "session_store_v13":
            last = data.get("last_day")
            if not isinstance(last, int) or last >= max_epoch_day:
                problems.append("%s: last_day=%r is not before day %d" % (rel, last, max_epoch_day))
            for chunk in data.get("chunks") or []:
                for name, digest in (chunk.get("sha256") or {}).items():
                    expected[os.path.join(base, str(chunk.get("dir", "")), name)] = (digest, None)
        elif str(data.get("schema_version", "")).startswith(("v13_feature_block", "v14_csr_block")):
            _check_feature_block_manifest(data, base, rel)
    return expected, problems


def cmd_plan_data(args):
    """Check that every manifest file is on Drive and that the download fits on the disk."""
    expected = parse_sha_manifest(args.manifest)
    sizes = {}
    for item in read_json(args.listing) or []:
        if isinstance(item, dict) and not item.get("IsDir"):
            sizes[item.get("Path")] = int(item.get("Size") or 0)
    missing = sorted(rel for rel in expected if rel not in sizes)
    total = sum(sizes[rel] for rel in expected if rel in sizes)
    local = 0
    for rel in expected:
        path = os.path.join(args.target, rel)
        if rel in sizes and os.path.isfile(path) and os.path.getsize(path) == sizes[rel]:
            local += sizes[rel]
    with open(args.files, "w") as fh:
        fh.write("".join(rel + "\n" for rel in sorted(expected)))
    free = shutil.disk_usage(args.target).free
    need = total - local + int(args.margin_gib * 2**30)
    print(json.dumps({
        "files": len(expected), "bytes": total, "already_local_bytes": local,
        "free_bytes": free, "missing_on_drive": len(missing),
    }))
    if missing:
        print("missing on Drive (%d files), first: %s" % (len(missing), missing[0]))
        return 3
    if need > free:
        print("not enough disk: need %.1f GiB, free %.1f GiB" % (need / 2.0**30, free / 2.0**30))
        return 4
    return 0


def cmd_verify_data(args):
    """Hash every data file once and compare it with MANIFEST.sha256 and the dataset manifests."""
    from concurrent.futures import ThreadPoolExecutor

    expected = parse_sha_manifest(args.manifest)
    declared, problems = dataset_expectations(args.data_root, expected, args.max_epoch_day)
    for rel in sorted(declared):
        if rel not in expected:
            problems.append("declared by a dataset manifest but not shipped: %s" % rel)

    def one(rel):
        path = os.path.join(args.data_root, rel)
        if not os.path.isfile(path):
            return rel, None, 0
        return rel, sha256_path(path), os.path.getsize(path)

    total = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for rel, digest, size in pool.map(one, sorted(expected)):
            if digest is None:
                problems.append("missing: %s" % rel)
                continue
            total += size
            if digest != expected[rel]:
                problems.append("SHA-256 differs from MANIFEST.sha256: %s" % rel)
            want, want_bytes = declared.get(rel, (None, None))
            if want and digest != want:
                problems.append("SHA-256 differs from its dataset manifest: %s" % rel)
            if want_bytes is not None and size != want_bytes:
                problems.append("size differs from its dataset manifest: %s" % rel)
    covered = sum(1 for rel in declared if rel in expected)
    write_json_atomic(args.report, {
        "ok": not problems, "files": len(expected), "bytes": total,
        "covered_by_dataset_manifests": covered,
        "problem_count": len(problems), "problems": problems[:200],
    })
    print("verified %d files (%.2f GiB), %d also against dataset manifests, %d problems" % (
        len(expected), total / 2.0**30, covered, len(problems)))
    for line in problems[:20]:
        print("  " + line)
    return 0 if not problems else 1


BUNDLE_SCHEMA = "v13_data_bundles/1"


def load_bundle_index(index_path, manifest_path):
    """BUNDLES.json must be built for this MANIFEST.sha256 and cover it exactly once."""
    import hashlib

    index = read_json(index_path)
    if not isinstance(index, dict) or index.get("schema") != BUNDLE_SCHEMA:
        raise SystemExit("BUNDLES.json is not a %s index" % BUNDLE_SCHEMA)
    if index.get("compression") != "zstd":
        raise SystemExit("unsupported bundle compression: %r" % index.get("compression"))
    with open(manifest_path, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != index.get("manifest_sha256"):
            raise SystemExit("BUNDLES.json was built for a different MANIFEST.sha256")
    expected = parse_sha_manifest(manifest_path)
    seen, names = set(), set()
    for shard in index.get("shards") or []:
        name = str(shard.get("name", ""))
        bad = "/" in name or name.startswith(".") or name in names or HOLDOUT_TOKEN in name
        if bad or not name.endswith(".tar.zst"):
            raise SystemExit("invalid bundle name in BUNDLES.json: %r" % name)
        names.add(name)
        if len(str(shard.get("sha256", ""))) != 64:
            raise SystemExit("bundle without a SHA-256 in BUNDLES.json: %s" % name)
        for rel in shard.get("files") or []:
            if rel not in expected or rel in seen:
                raise SystemExit("bundle %s lists an unknown or repeated file: %s" % (name, rel))
            seen.add(rel)
    if seen != set(expected):
        raise SystemExit("the bundles do not cover MANIFEST.sha256 exactly once")
    return index, expected


def select_shards(index, groups):
    """All bundles, or only those of the listed groups (prefixes such as store/CN or grid)."""
    wanted = [item.strip().strip("/") for item in (groups or "").split(",") if item.strip()]
    if not wanted:
        return list(index["shards"])

    def inside(group, prefix):
        return group == prefix or group.startswith(prefix + "/")

    known = [str(shard.get("group", "")) for shard in index["shards"]]
    unmatched = [prefix for prefix in wanted if not any(inside(g, prefix) for g in known)]
    if unmatched:
        raise SystemExit("V13_DATA_GROUPS names groups that are not in BUNDLES.json: %s"
                         % ",".join(unmatched))
    return [shard for shard in index["shards"]
            if any(inside(str(shard.get("group", "")), prefix) for prefix in wanted)]


def shard_done(done_dir, shard):
    try:
        with open(os.path.join(done_dir, shard["name"] + ".done")) as fh:
            return fh.read().strip() == shard["sha256"]
    except OSError:
        return False


def cmd_plan_bundles(args):
    """Choose the bundles this session needs and check that they fit on the disk."""
    index, expected = load_bundle_index(args.index, args.manifest)
    chosen = select_shards(index, args.groups)
    files = sorted(rel for shard in chosen for rel in shard["files"])
    with open(args.subset_manifest, "w") as fh:
        fh.write("".join("%s  %s\n" % (expected[rel], rel) for rel in files))
    pending = [shard for shard in chosen if not shard_done(args.done_dir, shard)]
    # A bundle already in the cache with the indexed size (pushed by the operator when Drive is
    # throttled) is not downloaded again; it is still hashed before it is unpacked.
    cached = set()
    for shard in pending:
        path = os.path.join(args.cache_dir, shard["name"])
        if os.path.isfile(path) and os.path.getsize(path) == int(shard["bytes"]):
            cached.add(shard["name"])
    with open(args.pending_out, "w") as fh:
        fh.write("".join(shard["name"] + "\n" for shard in pending))
    with open(args.shards_out, "w") as fh:
        fh.write("".join(s["name"] + "\n" for s in pending if s["name"] not in cached))
    os.makedirs(args.target, exist_ok=True)
    free = shutil.disk_usage(args.target).free
    packed = sum(int(shard["bytes"]) for shard in pending if shard["name"] not in cached)
    raw = sum(int(shard["raw_bytes"]) for shard in pending)
    print(json.dumps({
        "bundles": len(chosen), "pending_bundles": len(pending), "cached_bundles": len(cached),
        "files": len(files), "download_bytes": packed, "raw_bytes": raw, "free_bytes": free,
        "groups": args.groups or "all",
    }))
    need = packed + raw + int(args.margin_gib * 2**30)
    if need > free:
        print("not enough disk: need %.1f GiB, free %.1f GiB" % (need / 2.0**30, free / 2.0**30))
        return 4
    return 0


def extract_shard(shard, cache_dir, target, done_dir, keep):
    """Check one bundle against the index, unpack it and leave a marker. Returns a problem or ''."""
    name = shard["name"]
    path = os.path.join(cache_dir, name)
    if not os.path.isfile(path):
        return "%s: not downloaded" % name
    if os.path.getsize(path) != int(shard["bytes"]) or sha256_path(path) != shard["sha256"]:
        os.unlink(path)  # the retry of the step downloads it again
        return "%s: size or SHA-256 differs from BUNDLES.json (removed)" % name
    tar_cmd = ["tar", "--extract", "--file=-", "--directory=" + target, "--no-same-owner",
               "--no-same-permissions", "--overwrite"]
    log_path = os.path.join(done_dir, name + ".tar.log")
    mode = os.environ.get("V13_ZSTD_MODE", "auto")
    error = ""
    with open(log_path, "wb") as tar_log:
        if mode in ("auto", "binary") and shutil.which("zstd"):
            zstd = subprocess.Popen(["zstd", "-dc", "-q", path], stdout=subprocess.PIPE,
                                    stderr=tar_log)
            tar = subprocess.Popen(tar_cmd, stdin=zstd.stdout, stderr=tar_log)
            zstd.stdout.close()
            tar_rc, zstd_rc = tar.wait(), zstd.wait()
            if tar_rc != 0 or zstd_rc != 0:
                error = "tar exit %d, zstd exit %d" % (tar_rc, zstd_rc)
        else:
            try:
                import zstandard
            except ImportError:
                return "%s: no zstd decompressor (zstd binary or python zstandard)" % name
            tar = subprocess.Popen(tar_cmd, stdin=subprocess.PIPE, stderr=tar_log)
            try:
                with open(path, "rb") as fh:
                    reader = zstandard.ZstdDecompressor().stream_reader(fh, read_size=4 << 20)
                    while True:
                        block = reader.read(4 << 20)
                        if not block:
                            break
                        tar.stdin.write(block)
                tar.stdin.close()
            except (OSError, zstandard.ZstdError) as exc:
                error = "decompression failed: %r" % (exc,)
                tar.kill()
            if tar.wait() != 0 and not error:
                error = "tar exit %d" % tar.returncode
    if error:
        return "%s: %s (see %s)" % (name, error, log_path)
    missing = [rel for rel in shard["files"] if not os.path.isfile(os.path.join(target, rel))]
    if missing:
        return "%s: %d listed files were not unpacked, first %s" % (name, len(missing), missing[0])
    with open(os.path.join(done_dir, name + ".done.tmp"), "w") as fh:
        fh.write(shard["sha256"] + "\n")
    os.replace(os.path.join(done_dir, name + ".done.tmp"), os.path.join(done_dir, name + ".done"))
    os.unlink(log_path)
    if not keep:
        os.unlink(path)
    return ""


def cmd_extract_bundles(args):
    """Unpack every pending bundle in parallel; each is hashed against BUNDLES.json first."""
    from concurrent.futures import ThreadPoolExecutor

    index, _expected = load_bundle_index(args.index, args.manifest)
    pending = [s for s in select_shards(index, args.groups) if not shard_done(args.done_dir, s)]
    os.makedirs(args.done_dir, exist_ok=True)
    os.makedirs(args.target, exist_ok=True)
    started = time.time()

    def one(shard):
        return extract_shard(shard, args.cache_dir, args.target, args.done_dir, args.keep)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        problems = [problem for problem in pool.map(one, pending) if problem]
    print("unpacked %d bundles (%.2f GiB -> %.2f GiB) in %.0f s, %d problems" % (
        len(pending) - len(problems), sum(int(s["bytes"]) for s in pending) / 2.0**30,
        sum(int(s["raw_bytes"]) for s in pending) / 2.0**30, time.time() - started,
        len(problems)))
    for line in problems[:20]:
        print("  " + line)
    return 0 if not problems else 1


def cmd_tree_hash(args):
    import hashlib

    digest = hashlib.sha256()
    for base, dirs, names in os.walk(args.root):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, args.root)
            digest.update(rel.encode() + b"\0" + sha256_path(path).encode() + b"\n")
    for salt in args.salt:
        digest.update(b"salt\0" + salt.encode() + b"\n")
    print(digest.hexdigest())
    return 0


def cmd_dir_stamp(args):
    count, total, newest = 0, 0, 0.0
    for base, _dirs, names in os.walk(args.root):
        for name in names:
            try:
                info = os.stat(os.path.join(base, name))
            except OSError:
                continue
            count += 1
            total += info.st_size
            newest = max(newest, info.st_mtime)
    print("%d:%d:%d" % (count, total, int(newest)))
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("heartbeat")
    p.add_argument("path")
    p.add_argument("--phase", required=True)
    p.add_argument("--step", default="")
    p.add_argument("--error", default="")
    p = sub.add_parser("status-state")
    p.add_argument("path")
    p.add_argument("launch_epoch")
    p = sub.add_parser("snapshot")
    p.add_argument("run_dir")
    p.add_argument("--previous", required=True)
    p.add_argument("--transfer", required=True)
    p.add_argument("--marker", required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--min-age", type=float, default=0.0)
    p.add_argument("--final", type=int, default=0)
    p.add_argument("--launcher-state", default="running")
    p = sub.add_parser("marker-files")
    p.add_argument("marker")
    p.add_argument("out")
    p = sub.add_parser("verify-restore")
    p.add_argument("marker")
    p.add_argument("run_dir")
    p.add_argument("report")
    p = sub.add_parser("relay-hours")
    p.add_argument("relay_hours")
    p.add_argument("session_start")
    p.add_argument("minimum")
    p = sub.add_parser("json-get")
    p.add_argument("path")
    p.add_argument("key")
    p = sub.add_parser("verify-env")
    p.add_argument("--out", required=True)
    p.add_argument("--gpu-pattern", default="RTX PRO 6000")
    p.add_argument("--capability", default="12.0")
    p.add_argument("--min-vram-gib", type=float, default=88.0)
    p.add_argument("--torch-version", default="2.14.0+cu130")
    p.add_argument("--triton-version", default="3.8.0")
    p = sub.add_parser("check-epochs")
    p.add_argument("data_root")
    p.add_argument("--max-epoch-day", type=int, default=19723)
    p = sub.add_parser("plan-data")
    p.add_argument("manifest")
    p.add_argument("listing")
    p.add_argument("target")
    p.add_argument("files")
    p.add_argument("--margin-gib", type=float, default=20.0)
    p = sub.add_parser("verify-data")
    p.add_argument("manifest")
    p.add_argument("data_root")
    p.add_argument("report")
    p.add_argument("--max-epoch-day", type=int, default=19723)
    p.add_argument("--jobs", type=int, default=8)
    p = sub.add_parser("plan-bundles")
    p.add_argument("index")
    p.add_argument("manifest")
    p.add_argument("target")
    p.add_argument("--groups", default="")
    p.add_argument("--done-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--shards-out", required=True)
    p.add_argument("--pending-out", required=True)
    p.add_argument("--subset-manifest", required=True)
    p.add_argument("--margin-gib", type=float, default=20.0)
    p = sub.add_parser("extract-bundles")
    p.add_argument("index")
    p.add_argument("manifest")
    p.add_argument("cache_dir")
    p.add_argument("target")
    p.add_argument("--groups", default="")
    p.add_argument("--done-dir", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--keep", action="store_true")
    p = sub.add_parser("tree-hash")
    p.add_argument("root")
    p.add_argument("--salt", action="append", default=[])
    p = sub.add_parser("dir-stamp")
    p.add_argument("root")
    args = parser.parse_args()
    handler = globals()["cmd_" + args.command.replace("-", "_")]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
PYTOOLS
  mv -f "$TOOLS.tmp.$$" "$TOOLS"
}

tool() {
  python3 "$TOOLS" "$@"
}

# --- heartbeat -----------------------------------------------------------------------------
read_state() { # name default
  if [[ -s "$STATE/$1" ]]; then cat "$STATE/$1"; else printf '%s' "${2:-}"; fi
}

launcher_pid() {
  read_state launcher.pid ""
}

launcher_alive() {
  local pid
  pid="$(launcher_pid)"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

supervisor_alive() {
  local pid
  pid="$(read_state supervisor.pid "")"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

hb_write() { # phase step error
  local alive=0 stop=0
  launcher_alive && alive=1
  [[ -f "$STOP_REQUEST" ]] && stop=1
  HB_NODE="$NODE" HB_CAMPAIGN="$CAMPAIGN" HB_RELAY_INDEX="$RELAY_INDEX" HB_WORK="$WORK" \
    HB_LAUNCHER_STATE="$(read_state launcher.state none)" HB_LAUNCHER_ALIVE="$alive" \
    HB_LAUNCHER_EXIT="$(read_state launcher.exit "")" HB_STOP_REQUESTED="$stop" \
    HB_RELAY_HOURS="$(read_state relay_hours "")" HB_PUSH_SEQ="$(read_state push_seq 0)" \
    HB_PUSH_LAST_OK="$(read_state push_last_ok "")" HB_PUSH_LAST_RC="$(read_state push_last_rc "")" \
    HB_FINAL_PUSH_OK="$(read_state final_push_ok 0)" HB_MPS_ACTIVE="$(read_state mps_active 0)" \
    HB_SESSION_START="$SESSION_START" HB_LAUNCHER_LOG="$LAUNCHER_LOG" \
    tool heartbeat "$HEARTBEAT" --phase "$1" --step "${2:-}" --error "${3:-}" || true
}

hb() { # phase step error; serialised with the preparation ticker
  (
    flock 8
    hb_write "$@"
  ) 8>"$STATE/hb.lock"
}

start_ticker() { # keeps the heartbeat moving during long preparation steps
  local parent=$$
  : >"$STATE/ticker.on"
  (
    while [[ -f "$STATE/ticker.on" ]] && kill -0 "$parent" 2>/dev/null; do
      sleep "$HEARTBEAT_INTERVAL_S"
      (
        flock 8
        if [[ -f "$STATE/ticker.on" ]] && kill -0 "$parent" 2>/dev/null; then
          hb_write preparing "$(read_state current_step "")" ""
          printf 'V13_STATUS %s phase=preparing step=%s\n' "$(date -u +%H:%M:%SZ)" "$(read_state current_step "")"
        fi
      ) 8>"$STATE/hb.lock"
    done
  ) &
}

stop_ticker() {
  (
    flock 8
    rm -f "$STATE/ticker.on"
  ) 8>"$STATE/hb.lock"
}

cleanup_credential() {
  local path
  for path in "$RCLONE_CONF" "$UPLOADED_CONF"; do
    if [[ -f "$path" ]]; then
      shred -u "$path" 2>/dev/null || rm -f "$path"
    fi
  done
}

stop_mps() {
  if [[ "$(read_state mps_started_by_us 0)" == "1" ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$(read_state mps_pipe_dir /tmp/nvidia-mps)" nvidia-cuda-mps-control >/dev/null 2>&1 || true
    printf '0\n' >"$STATE/mps_started_by_us"
    printf '0\n' >"$STATE/mps_active"
  fi
}

fail_step() { # message
  stop_ticker
  log "FAILED at step '$CURRENT_STEP': $1"
  hb failed "$CURRENT_STEP" "$1"
  cleanup_credential
  exit 3
}

run_step() { # name function retries
  local name="$1" fn="$2" attempts="${3:-1}" attempt=1
  CURRENT_STEP="$name"
  printf '%s\n' "$name" >"$STATE/current_step"
  hb preparing "$name" ""
  while true; do
    STEP_ERROR=""
    if "$fn"; then
      return 0
    fi
    if ((attempt >= attempts)); then
      fail_step "${STEP_ERROR:-step failed}"
    fi
    log "step '$name' failed (attempt $attempt of $attempts): ${STEP_ERROR:-unknown error}; retrying"
    sleep "$((attempt * 20))"
    attempt=$((attempt + 1))
  done
}

# --- preparation steps ---------------------------------------------------------------------
rclone_quiet() { # logfile args...
  local logfile="$1"
  shift
  rclone "$@" --log-file "$logfile" --log-level NOTICE --stats 0 --retries 8 --low-level-retries 40
}

step_gpu() {
  local line name mem_mib cap mem_gib disk_gib ram_gib cores
  local allowed_list=() check_list=() tok in_allowed=0 matched=0
  local pat req_cap req_vram req_hw
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    STEP_ERROR="nvidia-smi not found: this is not a GPU runtime"
    return 1
  fi
  line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n 1)"
  IFS=',' read -r name mem_mib cap <<<"$line"
  name="$(printf '%s' "$name" | xargs)"
  mem_mib="$(printf '%s' "${mem_mib:-0}" | xargs)"
  cap="$(printf '%s' "${cap:-}" | xargs)"
  [[ "$mem_mib" =~ ^[0-9]+$ ]] || mem_mib=0
  mem_gib=$((mem_mib / 1024))
  disk_gib=$(($(df -Pk "$WORK" | awk 'NR==2 {print $4}') / 1048576))
  ram_gib=$(($(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576))
  cores="$(nproc --all)"

  IFS=',' read -r -a allowed_list <<<"$ALLOWED_GPUS"
  if ((${#allowed_list[@]} == 0)); then
    STEP_ERROR="GPU check failed: V13_ALLOWED_GPUS is empty"
    return 1
  fi
  for tok in "${allowed_list[@]}"; do
    case "$tok" in
      G4 | H100) ;;
      *)
        STEP_ERROR="GPU check failed: disallowed GPU '$tok' in V13_ALLOWED_GPUS ($ALLOWED_GPUS); only G4 and H100 are supported"
        return 1
        ;;
    esac
  done
  if [[ -n "$REQUESTED_GPU_TYPE" ]]; then
    case "$REQUESTED_GPU_TYPE" in
      G4 | H100) ;;
      *)
        STEP_ERROR="GPU check failed: disallowed V13_GPU_TYPE '$REQUESTED_GPU_TYPE'; only G4 and H100 are supported"
        return 1
        ;;
    esac
    for tok in "${allowed_list[@]}"; do
      [[ "$tok" == "$REQUESTED_GPU_TYPE" ]] && in_allowed=1
    done
    if ((in_allowed == 0)); then
      STEP_ERROR="GPU check failed: V13_GPU_TYPE '$REQUESTED_GPU_TYPE' is not in allowed GPUs [$ALLOWED_GPUS]"
      return 1
    fi
    check_list=("$REQUESTED_GPU_TYPE")
  else
    check_list=("${allowed_list[@]}")
  fi

  for tok in "${check_list[@]}"; do
    if [[ "$tok" == "G4" ]]; then
      pat="${V13_GPU_NAME_PATTERN:-RTX PRO 6000}"
      req_cap="${V13_COMPUTE_CAP:-12.0}"
      req_vram="${V13_MIN_VRAM_GIB:-88}"
      req_hw="rtx_pro_6000"
    else
      pat="${V13_GPU_NAME_PATTERN:-H100}"
      req_cap="${V13_COMPUTE_CAP:-9.0}"
      req_vram="${V13_MIN_VRAM_GIB:-76}"
      req_hw="h100_80gb"
    fi
    if [[ "$name" == *"$pat"* ]]; then
      matched=1
      if [[ "$cap" != "$req_cap" ]]; then
        STEP_ERROR="GPU check failed: compute capability '$cap', need $req_cap (for $tok)"
        return 1
      fi
      if ((mem_gib < req_vram)); then
        STEP_ERROR="GPU check failed: $mem_gib GiB of VRAM, need >= $req_vram (for $tok)"
        return 1
      fi
      if [[ -n "$HARDWARE_EXPLICIT" && "$HARDWARE_EXPLICIT" != "$req_hw" ]]; then
        STEP_ERROR="GPU check failed: V13_HARDWARE '$HARDWARE_EXPLICIT' mismatches detected $tok ($req_hw)"
        return 1
      fi
      DETECTED_GPU_TYPE="$tok"
      HARDWARE="$req_hw"
      GPU_PATTERN="$pat"
      GPU_CAPABILITY="$req_cap"
      MIN_VRAM_GIB="$req_vram"
      GPU_ARCH_DOT="$req_cap"
      GPU_ARCH_NUM="${req_cap//./}"
      GPU_SM="sm_${GPU_ARCH_NUM}"
      break
    fi
  done
  if ((matched == 0)); then
    STEP_ERROR="GPU check failed: found '$name' (cap $cap, $mem_gib GiB), allowed GPUs [$ALLOWED_GPUS]"
    return 1
  fi
  save_gpu_profile
  printf '{"gpu_name": "%s", "gpu_type": "%s", "hardware": "%s", "sm_arch": "%s", "gpu_memory_gib": %s, "compute_capability": "%s", "disk_free_gib": %s, "ram_gib": %s, "cores": %s}\n' \
    "$name" "$DETECTED_GPU_TYPE" "$HARDWARE" "$GPU_SM" "$mem_gib" "$cap" "$disk_gib" "$ram_gib" "$cores" >"$STATE/hardware.json"
  log "hardware: GPU '$name' ($DETECTED_GPU_TYPE / $HARDWARE / $GPU_SM) cap $cap, $mem_gib GiB VRAM; disk free $disk_gib GiB; RAM $ram_gib GiB; $cores cores"
  if ((disk_gib < MIN_DISK_GIB)); then
    STEP_ERROR="disk check failed: $disk_gib GiB free under $WORK, need >= $MIN_DISK_GIB"
    return 1
  fi
  if ((ram_gib < MIN_RAM_GIB)); then
    STEP_ERROR="RAM check failed: $ram_gib GiB, need >= $MIN_RAM_GIB"
    return 1
  fi
  if ((cores < MIN_CORES)); then
    STEP_ERROR="CPU check failed: $cores cores, need >= $MIN_CORES"
    return 1
  fi
}

fetch_verified() { # url sha256 destination
  local url="$1" sha="$2" dest="$3"
  curl -fsSL --retry 5 --retry-delay 3 --max-time 600 -o "$dest" "$url" || return 1
  printf '%s  %s\n' "$sha" "$dest" | sha256sum -c - >/dev/null 2>&1
}

step_rclone() {
  local tmp
  if command -v rclone >/dev/null 2>&1; then
    log "rclone present: $(rclone version 2>/dev/null | head -n 1)"
    return 0
  fi
  if [[ "$(uname -m)" != "x86_64" ]]; then
    STEP_ERROR="rclone is not installed and the pinned binary is for x86_64 only"
    return 1
  fi
  tmp="$(mktemp -d "$WORK/cache/rclone.XXXXXX")"
  if ! fetch_verified "https://downloads.rclone.org/${RCLONE_VERSION}/rclone-${RCLONE_VERSION}-linux-amd64.zip" \
    "$RCLONE_SHA256" "$tmp/rclone.zip"; then
    STEP_ERROR="could not download rclone $RCLONE_VERSION or its SHA-256 does not match"
    rm -rf "$tmp"
    return 1
  fi
  python3 - "$tmp/rclone.zip" "$BIN/rclone" <<'PY' || { STEP_ERROR="could not unpack rclone"; rm -rf "$tmp"; return 1; }
import os, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    member = next(n for n in archive.namelist() if n.endswith("/rclone"))
    with archive.open(member) as src, open(sys.argv[2] + ".tmp", "wb") as dst:
        dst.write(src.read())
os.chmod(sys.argv[2] + ".tmp", 0o755)
os.replace(sys.argv[2] + ".tmp", sys.argv[2])
PY
  rm -rf "$tmp"
  log "rclone installed: $(rclone version | head -n 1) (SHA-256 verified)"
}

step_credential() {
  if [[ -f "$UPLOADED_CONF" ]]; then
    install -m 600 "$UPLOADED_CONF" "$RCLONE_CONF"
    shred -u "$UPLOADED_CONF" 2>/dev/null || rm -f "$UPLOADED_CONF"
  fi
  if [[ ! -s "$RCLONE_CONF" ]]; then
    STEP_ERROR="rclone credential missing: upload it to $UPLOADED_CONF (colab upload) and rerun"
    return 1
  fi
  chmod 600 "$RCLONE_CONF"
  # The configuration is never printed; only reachability of the remote is tested.
  if ! rclone lsf "$DRIVE_REMOTE" --max-depth 1 >/dev/null 2>"$LOGS/rclone_access.log"; then
    STEP_ERROR="cannot list $DRIVE_REMOTE with the uploaded credential (see logs/rclone_access.log)"
    return 1
  fi
}

remote_json_value() { # remote_path key -> prints value, returns 1 when absent
  local tmp="$STATE/remote.$$.json" rc=0
  if ! rclone cat "$1" >"$tmp" 2>/dev/null; then
    rm -f "$tmp"
    return 1
  fi
  tool json-get "$tmp" "$2" || rc=1
  rm -f "$tmp"
  return "$rc"
}

lease_superseded() {
  local remote_index
  remote_index="$(remote_json_value "$REMOTE_RUN/_LEASE.json" relay_index)" || return 1
  [[ "$remote_index" =~ ^[0-9]+$ ]] && ((remote_index > RELAY_INDEX))
}

step_lease() {
  if lease_superseded; then
    STEP_ERROR="a newer relay of node $NODE already owns the run directory on Drive"
    log "FENCED: $STEP_ERROR"
    stop_ticker
    hb fenced lease "$STEP_ERROR"
    cleanup_credential
    exit 4
  fi
  printf '{"relay_index": %s, "epoch": %s, "node": "%s", "campaign_id": "%s"}\n' \
    "$RELAY_INDEX" "$(date +%s)" "$NODE" "$CAMPAIGN" >"$STATE/lease.json"
  if ! rclone_quiet "$LOGS/rclone_lease.log" copyto "$STATE/lease.json" "$REMOTE_RUN/_LEASE.json.uploading" ||
    ! rclone_quiet "$LOGS/rclone_lease.log" moveto "$REMOTE_RUN/_LEASE.json.uploading" "$REMOTE_RUN/_LEASE.json"; then
    STEP_ERROR="could not write the lease on Drive"
    return 1
  fi
}

step_code() {
  local expected archive="$CODE_ROOT/repo.tar.gz" new="$CODE_ROOT/repo.new"
  if ! rclone_quiet "$LOGS/rclone_code.log" copyto "$DRIVE_REMOTE/$CODE_ARCHIVE.sha256" "$archive.sha256"; then
    STEP_ERROR="code checksum not found on Drive: $DRIVE_REMOTE/$CODE_ARCHIVE.sha256"
    return 1
  fi
  expected="$(awk 'NR==1 {print $1}' "$archive.sha256")"
  if [[ ! "$expected" =~ ^[0-9a-f]{64}$ ]]; then
    STEP_ERROR="the code checksum file is not a SHA-256 line"
    return 1
  fi
  if [[ "$(read_state done.code "")" == "$expected" && -f "$REPO/pyproject.toml" ]]; then
    log "code already in place (sha256 ${expected:0:12})"
    return 0
  fi
  if ! rclone_quiet "$LOGS/rclone_code.log" copyto "$DRIVE_REMOTE/$CODE_ARCHIVE" "$archive"; then
    STEP_ERROR="could not download the code archive $DRIVE_REMOTE/$CODE_ARCHIVE"
    return 1
  fi
  if ! printf '%s  %s\n' "$expected" "$archive" | sha256sum -c - >/dev/null 2>&1; then
    STEP_ERROR="the code archive does not match its SHA-256"
    return 1
  fi
  rm -rf "$new"
  mkdir -p "$new"
  if ! tar -xzf "$archive" -C "$new" --strip-components=1 --no-same-owner; then
    STEP_ERROR="could not unpack the code archive"
    return 1
  fi
  if find "$new" -name "*${HOLDOUT_TOKEN}*" -print -quit | grep -q .; then
    STEP_ERROR="the code archive contains a path named $HOLDOUT_TOKEN"
    return 1
  fi
  local needed
  for needed in pyproject.toml uv.lock "$LAUNCHER_REL"; do
    if [[ ! -f "$new/$needed" ]]; then
      STEP_ERROR="the code archive lacks $needed"
      return 1
    fi
  done
  rm -rf "$REPO.old"
  [[ -d "$REPO" ]] && mv "$REPO" "$REPO.old"
  mv "$new" "$REPO"
  rm -rf "$REPO.old"
  printf '%s\n' "$expected" >"$STATE/done.code"
  log "code unpacked (sha256 ${expected:0:12})"
}

ensure_zstd() { # bundles are tar + zstd: a zstd binary or the python module is enough
  local mode="${V13_ZSTD_MODE:-auto}"
  if [[ "$mode" != "python" ]]; then
    command -v zstd >/dev/null 2>&1 && return 0
  fi
  python3 -c 'import zstandard' >/dev/null 2>&1 && return 0
  if [[ "$mode" != "python" ]] && command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" == "0" ]]; then
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd >"$LOGS/apt_zstd.log" 2>&1 || true
    command -v zstd >/dev/null 2>&1 && return 0
  fi
  return 1
}

step_data_bundles() { # remote manifest  (a few large tar.zst bundles instead of 1,700 files)
  local remote="$1" manifest="$2" index="$STATE/data.BUNDLES.json" cache="$WORK/cache/bundles"
  local subset="$STATE/data.MANIFEST.subset.sha256" done_dir="$STATE/bundles_done" digest plan
  if ! rclone_quiet "$LOGS/rclone_data.log" copyto "$remote/BUNDLES.json" "$index.new" ||
    [[ ! -s "$index.new" ]]; then
    STEP_ERROR="could not download $remote/BUNDLES.json"
    return 1
  fi
  if grep -q "$HOLDOUT_TOKEN" "$index.new"; then
    STEP_ERROR="the bundle index lists a path named $HOLDOUT_TOKEN: refusing to download"
    return 1
  fi
  digest="$(cat "$manifest.new" "$index.new" | sha256sum | cut -d' ' -f1):bundles:$DATA_GROUPS"
  if [[ "$(read_state done.data "")" == "$digest" ]]; then
    rm -f "$manifest.new" "$index.new"
    log "data already verified (bundles ${digest:0:12})"
    return 0
  fi
  mv -f "$manifest.new" "$manifest"
  mv -f "$index.new" "$index"
  mkdir -p "$cache" "$done_dir"
  if ! plan="$(tool plan-bundles "$index" "$manifest" "$DATA_ROOT" --groups "$DATA_GROUPS" \
    --done-dir "$done_dir" --cache-dir "$cache" --shards-out "$STATE/data.shards.txt" \
    --pending-out "$STATE/data.pending.txt" --subset-manifest "$subset" 2>&1)"; then
    STEP_ERROR="the data bundles cannot be used: $(printf '%s' "$plan" | tail -n 1 | cut -c1-300)"
    return 1
  fi
  log "data plan (bundles): $(printf '%s' "$plan" | head -n 1)"
  if [[ -s "$STATE/data.pending.txt" ]]; then
    if ! ensure_zstd; then
      STEP_ERROR="no zstd decompressor (zstd binary, python zstandard or apt-get) on this VM"
      return 1
    fi
    # Local SSD only: the arrays are read with memmap, never through a mounted Drive.
    if [[ -s "$STATE/data.shards.txt" ]] &&
      ! rclone copy "$remote/bundles" "$cache" --files-from-raw "$STATE/data.shards.txt" \
      --transfers 6 --checkers 8 --multi-thread-streams 4 --multi-thread-cutoff 512M \
      --retries 8 --low-level-retries 40 --drive-stop-on-download-limit --stats 60s \
      --stats-one-line --log-level INFO --log-file "$LOGS/rclone_data.log"; then
      STEP_ERROR="bundle download failed (see logs/rclone_data.log)"
      return 1
    fi
    if ! tool extract-bundles "$index" "$manifest" "$cache" "$DATA_ROOT" --groups "$DATA_GROUPS" \
      --done-dir "$done_dir" --jobs "$(nproc)" >"$LOGS/data_extract.log" 2>&1; then
      STEP_ERROR="bundle extraction failed: $(tail -n 3 "$LOGS/data_extract.log" | tr '\n' ' ' | cut -c1-400)"
      return 1
    fi
    log "data: $(head -n 1 "$LOGS/data_extract.log")"
  fi
  if find "$DATA_ROOT" -name "*${HOLDOUT_TOKEN}*" -print -quit | grep -q .; then
    STEP_ERROR="a path named $HOLDOUT_TOKEN is present under the data root"
    return 1
  fi
  if find "$DATA_ROOT" -type l -print -quit | grep -q .; then
    STEP_ERROR="a symbolic link is present under the data root"
    return 1
  fi
  # Bundles are only a transport: every file is hashed again against MANIFEST.sha256.
  if ! tool verify-data "$subset" "$DATA_ROOT" "$STATE/data_verify.json" --max-epoch-day "$MAX_EPOCH_DAY" \
    --jobs "$(nproc)" >"$LOGS/data_verify.log" 2>&1; then
    STEP_ERROR="data verification failed: $(tail -n 3 "$LOGS/data_verify.log" | tr '\n' ' ' | cut -c1-400)"
    rm -rf "$done_dir" # a wrong file invalidates the markers: the retry unpacks everything again
    return 1
  fi
  log "data: $(head -n 1 "$LOGS/data_verify.log")"
  printf '%s\n' "$digest" >"$STATE/done.data"
}

step_data() {
  local remote="$DRIVE_REMOTE/$DATA_REMOTE_DIR" manifest="$STATE/data.MANIFEST.sha256" digest plan top
  mkdir -p "$DATA_ROOT"
  if ! rclone_quiet "$LOGS/rclone_data.log" copyto "$remote/MANIFEST.sha256" "$manifest.new"; then
    STEP_ERROR="data manifest not found on Drive: $remote/MANIFEST.sha256 (see the runbook)"
    return 1
  fi
  if grep -q "$HOLDOUT_TOKEN" "$manifest.new"; then
    STEP_ERROR="the data manifest lists a path named $HOLDOUT_TOKEN: refusing to download"
    return 1
  fi
  # One listing of the top folder tells bundles from the file-by-file layout; a failed listing
  # is an error, never a silent fall back to the slower layout.
  if ! top="$(rclone lsf "$remote" --files-only --include "/BUNDLES.json" --retries 8 \
    --low-level-retries 40 2>>"$LOGS/rclone_data.log")"; then
    STEP_ERROR="could not list $remote"
    return 1
  fi
  if [[ "$top" == "BUNDLES.json" ]]; then
    step_data_bundles "$remote" "$manifest"
    return $?
  fi
  if [[ -n "$DATA_GROUPS" ]]; then
    STEP_ERROR="V13_DATA_GROUPS needs the bundle layout, and $remote has no BUNDLES.json"
    return 1
  fi
  digest="$(sha256sum <"$manifest.new" | cut -d' ' -f1)"
  if [[ "$(read_state done.data "")" == "$digest" ]]; then
    log "data already verified (manifest ${digest:0:12})"
    return 0
  fi
  mv -f "$manifest.new" "$manifest"
  if ! rclone lsjson -R --files-only --no-modtime --no-mimetype "$remote" >"$STATE/data.listing.json" 2>>"$LOGS/rclone_data.log"; then
    STEP_ERROR="could not list $remote"
    return 1
  fi
  if ! plan="$(tool plan-data "$manifest" "$STATE/data.listing.json" "$DATA_ROOT" "$STATE/data.files.txt")"; then
    STEP_ERROR="data cannot be fetched: $(printf '%s' "$plan" | tail -n 1)"
    return 1
  fi
  log "data plan: $(printf '%s' "$plan" | head -n 1)"
  # Local SSD only: the arrays are read with memmap, never through a mounted Drive.
  if ! rclone copy "$remote" "$DATA_ROOT" --files-from-raw "$STATE/data.files.txt" \
    --transfers 8 --checkers 16 --multi-thread-streams 4 --retries 5 --low-level-retries 20 \
    --drive-stop-on-download-limit --stats 60s --stats-one-line --log-level INFO \
    --log-file "$LOGS/rclone_data.log"; then
    STEP_ERROR="data download failed (see logs/rclone_data.log)"
    return 1
  fi
  if find "$DATA_ROOT" -name "*${HOLDOUT_TOKEN}*" -print -quit | grep -q .; then
    STEP_ERROR="a path named $HOLDOUT_TOKEN is present under the data root"
    return 1
  fi
  if ! tool verify-data "$manifest" "$DATA_ROOT" "$STATE/data_verify.json" --max-epoch-day "$MAX_EPOCH_DAY" \
    --jobs "$(nproc)" >"$LOGS/data_verify.log" 2>&1; then
    STEP_ERROR="data verification failed: $(tail -n 3 "$LOGS/data_verify.log" | tr '\n' ' ' | cut -c1-400)"
    return 1
  fi
  log "data: $(head -n 1 "$LOGS/data_verify.log")"
  printf '%s\n' "$digest" >"$STATE/done.data"
}

step_restore() {
  local marker="$STATE/restore.marker.json" count
  if [[ "$(read_state done.restore "")" == "$RELAY_INDEX" ]]; then
    return 0
  fi
  if ! rclone cat "$REMOTE_RUN/_SYNC_OK.json" >"$marker" 2>/dev/null || [[ ! -s "$marker" ]]; then
    rm -f "$marker"
    log "no committed results on Drive for $NODE: starting from scratch"
    printf '%s\n' "$RELAY_INDEX" >"$STATE/done.restore"
    return 0
  fi
  if ! count="$(tool marker-files "$marker" "$STATE/restore.files.txt")"; then
    STEP_ERROR="the sync marker on Drive is not usable"
    return 1
  fi
  if ! rclone copy "$REMOTE_RUN" "$RUN_DIR" --files-from-raw "$STATE/restore.files.txt" \
    --transfers 8 --checkers 16 --multi-thread-streams 4 --retries 5 --low-level-retries 20 \
    --stats 60s --stats-one-line --log-level INFO --log-file "$LOGS/rclone_restore.log"; then
    STEP_ERROR="restore of previous results failed (see logs/rclone_restore.log)"
    return 1
  fi
  if ! tool verify-restore "$marker" "$RUN_DIR" "$STATE/restore_report.json" >"$LOGS/restore_verify.log" 2>&1; then
    STEP_ERROR="restore incomplete: $(tail -n 1 "$LOGS/restore_verify.log")"
    return 1
  fi
  cp -f "$marker" "$STATE/push.committed.json"
  tool json-get "$marker" seq >"$STATE/push_seq" 2>/dev/null || true
  log "$(tail -n 1 "$LOGS/restore_verify.log") ($count files listed)"
  printf '%s\n' "$RELAY_INDEX" >"$STATE/done.restore"
}

step_env() {
  local tmp fingerprint flags=() extra
  if ! command -v uv >/dev/null 2>&1; then
    if [[ "$(uname -m)" != "x86_64" ]]; then
      STEP_ERROR="uv is not installed and the pinned binary is for x86_64 only"
      return 1
    fi
    tmp="$(mktemp -d "$WORK/cache/uv.XXXXXX")"
    if ! fetch_verified "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
      "$UV_SHA256" "$tmp/uv.tar.gz"; then
      STEP_ERROR="could not download uv $UV_VERSION or its SHA-256 does not match"
      rm -rf "$tmp"
      return 1
    fi
    if ! tar -xzf "$tmp/uv.tar.gz" -C "$tmp" ||
      ! install -m 755 "$tmp"/uv-x86_64-unknown-linux-gnu/uv "$BIN/uv" ||
      ! install -m 755 "$tmp"/uv-x86_64-unknown-linux-gnu/uvx "$BIN/uvx"; then
      STEP_ERROR="could not unpack uv"
      rm -rf "$tmp"
      return 1
    fi
    rm -rf "$tmp"
    log "uv installed: $(uv --version) (SHA-256 verified)"
  fi
  export UV_PROJECT_ENVIRONMENT="$VENV" UV_CACHE_DIR="$WORK/cache/uv" UV_PYTHON_INSTALL_DIR="$WORK/python"
  export UV_NO_PROGRESS=1
  fingerprint="$(cat "$REPO/uv.lock" "$REPO/pyproject.toml" | sha256sum | cut -d' ' -f1):$UV_EXTRAS:$UV_SYNC_MODE"
  if [[ "$(read_state done.env "")" == "$fingerprint" && -x "$VENV/bin/python" ]]; then
    log "environment already built"
    return 0
  fi
  if [[ "$UV_SYNC_MODE" == "frozen" ]]; then flags+=(--frozen); else flags+=(--locked); fi
  if [[ "$UV_EXTRAS" == "all" ]]; then
    flags+=(--all-extras)
  else
    for extra in ${UV_EXTRAS//,/ }; do flags+=(--extra "$extra"); done
  fi
  log "building the locked environment: uv sync ${flags[*]} --no-dev"
  if ! (cd "$REPO" && uv sync "${flags[@]}" --no-dev) >"$LOGS/uv_sync.log" 2>&1; then
    STEP_ERROR="uv sync failed: $(tail -n 3 "$LOGS/uv_sync.log" | tr '\n' ' ' | cut -c1-400)"
    return 1
  fi
  printf '%s\n' "$fingerprint" >"$STATE/done.env"
}

step_verify() {
  export NVIDIA_TF32_OVERRIDE=0
  unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
  if ! "$VENV/bin/python" "$TOOLS" verify-env --out "$STATE/verify_env.json" \
    --gpu-pattern "$GPU_PATTERN" --capability "$GPU_CAPABILITY" --min-vram-gib "$MIN_VRAM_GIB" \
    --torch-version "$TORCH_VERSION" --triton-version "$TRITON_VERSION" >"$LOGS/verify_env.log" 2>&1; then
    STEP_ERROR="environment verification failed: $(grep '^FAIL' "$LOGS/verify_env.log" | tr '\n' ';' | cut -c1-500)"
    return 1
  fi
  if ! "$VENV/bin/python" "$TOOLS" check-epochs "$DATA_ROOT" --max-epoch-day "$MAX_EPOCH_DAY" \
    >"$LOGS/check_epochs.log" 2>&1; then
    STEP_ERROR="a session day is not before 2024-01-01: $(tail -n 1 "$LOGS/check_epochs.log" | cut -c1-300)"
    return 1
  fi
  if ! (cd "$REPO" && PYTHONPATH="$REPO/src:$REPO/scripts" "$VENV/bin/python" "$LAUNCHER_REL" --help) \
    >"$LOGS/launcher_help.log" 2>&1; then
    STEP_ERROR="the launcher does not start (--help failed): $(tail -n 2 "$LOGS/launcher_help.log" | tr '\n' ' ' | cut -c1-300)"
    return 1
  fi
  log "verified: torch $TORCH_VERSION + CUDA, strict FP32 (no TF32), triton $TRITON_VERSION, launcher importable"
}

# --- custom kernels: Triton cache and the native C++ library --------------------------------
set_launcher_env() { # KEY VALUE  (persisted for cmd_launch and for the notebook)
  local file="$STATE/launcher.env"
  touch "$file"
  grep -v "^$1=" "$file" >"$file.tmp" || true
  printf '%s=%s\n' "$1" "$2" >>"$file.tmp"
  mv -f "$file.tmp" "$file"
}

unset_launcher_env() { # KEY  (remove persisted key from launcher.env)
  local file="$STATE/launcher.env"
  [[ -f "$file" ]] || return 0
  grep -v "^$1=" "$file" >"$file.tmp" || true
  mv -f "$file.tmp" "$file"
}

kernel_names() {
  KERNEL_ROOT="$WORK/kernels"
  TRITON_CACHE="$KERNEL_ROOT/triton"
  TRITON_PREFIX="${GPU_SM}-$(uname -m)-torch${TORCH_VERSION}-triton${TRITON_VERSION}"
  TRITON_KEY="${TRITON_PREFIX}-code$(read_state done.code unknown | cut -c1-12)-${NODE}"
  TRITON_REMOTE="$DRIVE_REMOTE/kernels/triton"
  mkdir -p "$TRITON_CACHE" "$WORK/native"
}

step_triton_cache() {
  local archive latest source="none"
  kernel_names
  set_launcher_env TRITON_CACHE_DIR "$TRITON_CACHE"
  set_launcher_env TORCH_CUDA_ARCH_LIST "$GPU_ARCH_DOT"
  set_launcher_env CMAKE_CUDA_ARCHITECTURES "$GPU_ARCH_NUM"
  set_launcher_env CUDAARCHS "$GPU_ARCH_NUM"
  if [[ "$(read_state done.triton_restore "")" == "$TRITON_KEY" ]]; then
    return 0
  fi
  archive="$KERNEL_ROOT/triton_restore.tar.gz"
  rm -f "$archive"
  if rclone_quiet "$LOGS/rclone_kernels.log" copyto "$TRITON_REMOTE/$TRITON_KEY.tar.gz" "$archive" && [[ -s "$archive" ]]; then
    source="$TRITON_KEY"
  else
    # Another code version of the same node: Triton entries are content addressed, so an
    # older cache is a safe seed and only changed kernels are compiled again.
    latest="$(rclone cat "$TRITON_REMOTE/LATEST-$TRITON_PREFIX-$NODE.txt" 2>/dev/null | head -n 1 || true)"
    if [[ "$latest" =~ ^[A-Za-z0-9._+-]+$ ]] &&
      rclone_quiet "$LOGS/rclone_kernels.log" copyto "$TRITON_REMOTE/$latest.tar.gz" "$archive" && [[ -s "$archive" ]]; then
      source="$latest"
    fi
  fi
  if [[ "$source" != "none" ]]; then
    if tar -xzf "$archive" -C "$TRITON_CACHE" --no-same-owner 2>>"$LOGS/rclone_kernels.log"; then
      tool dir-stamp "$TRITON_CACHE" >"$STATE/triton.stamp"
      log "Triton cache restored from Drive ($source): $(cat "$STATE/triton.stamp") files:bytes:mtime"
    else
      log "WARNING: the Triton cache archive from Drive could not be unpacked; starting empty"
    fi
    rm -f "$archive"
  else
    log "no Triton cache on Drive for $TRITON_KEY: kernels are compiled in this session"
  fi
  printf '%s\n' "$TRITON_KEY" >"$STATE/done.triton_restore"
}

sync_triton_cache() {
  local stamp archive
  kernel_names
  stamp="$(tool dir-stamp "$TRITON_CACHE")"
  if [[ "$stamp" == 0:* || "$stamp" == "$(read_state triton.stamp "")" ]]; then
    return 0
  fi
  archive="$KERNEL_ROOT/triton_upload.tar.gz"
  tar -czf "$archive" -C "$TRITON_CACHE" --exclude='*.tmp.pid_*' . 2>>"$LOGS/rclone_kernels.log" || true
  [[ -s "$archive" ]] || return 1
  printf '%s\n' "$TRITON_KEY" >"$KERNEL_ROOT/triton_latest.txt"
  if rclone_quiet "$LOGS/rclone_kernels.log" copyto "$archive" "$TRITON_REMOTE/$TRITON_KEY.tar.gz.uploading" &&
    rclone_quiet "$LOGS/rclone_kernels.log" moveto "$TRITON_REMOTE/$TRITON_KEY.tar.gz.uploading" "$TRITON_REMOTE/$TRITON_KEY.tar.gz" &&
    rclone_quiet "$LOGS/rclone_kernels.log" copyto "$KERNEL_ROOT/triton_latest.txt" "$TRITON_REMOTE/LATEST-$TRITON_PREFIX-$NODE.txt"; then
    printf '%s\n' "$stamp" >"$STATE/triton.stamp"
    log "Triton cache saved to Drive ($stamp)"
  fi
  rm -f "$archive"
}

native_loads() { # lib ext  -> the repository's own loaders must accept both artefacts
  (cd "$REPO" && MARS_TITAN_NATIVE_LIBRARY="$1" MARS_TITAN_EPISODIC_NATIVE="$2" PYTHONPATH="$REPO/src" \
    "$VENV/bin/python" -c '
from mars_titan.memory.native_backend import load_native
from mars_titan.simulation.native_runtime import load_library

module = load_native()
library = load_library()
print("native ok: abi", module.abi_version, "torch", module.torch_version, type(library).__name__)
') >>"$LOGS/native_load.log" 2>&1
}

ensure_build_tools() {
  local version tools="$WORK/buildtools"
  version="$(cmake --version 2>/dev/null | awk 'NR==1 {print $3}')"
  if [[ -z "$version" || "$(printf '%s\n' 3.24.0 "$version" | sort -V | head -n 1)" != "3.24.0" ]] ||
    ! command -v ninja >/dev/null 2>&1; then
    log "installing cmake/ninja from PyPI wheels (found cmake '${version:-none}')"
    if ! { uv venv "$tools" && uv pip install --python "$tools/bin/python" 'cmake>=3.24,<5' 'ninja>=1.11,<2'; } \
      >>"$LOGS/native_build.log" 2>&1; then
      STEP_ERROR="could not install cmake>=3.24 and ninja for the native build"
      return 1
    fi
    export PATH="$tools/bin:$PATH"
  fi
  if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then
    STEP_ERROR="no C++ compiler on the VM (c++/g++ not found)"
    return 1
  fi
  if [[ ! -f /usr/include/openssl/evp.h ]] && command -v apt-get >/dev/null 2>&1; then
    log "installing libssl-dev (OpenSSL headers are needed by the native build)"
    {
      DEBIAN_FRONTEND=noninteractive apt-get install -y -q libssl-dev ||
        { apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q libssl-dev; }
    } >>"$LOGS/native_build.log" 2>&1 ||
      log "WARNING: apt-get install libssl-dev failed; cmake will report it if it matters"
  fi
}

native_build() { # build_dir out_dir soabi
  local build="$1" out="$2" soabi="$3" jobs ram_gib extra=()
  : >"$LOGS/native_build.log"
  ensure_build_tools || return 1
  ram_gib=$(($(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576))
  jobs="$(nproc)"
  ((jobs > ram_gib / 4)) && jobs=$((ram_gib / 4))
  ((jobs > 16)) && jobs=16
  ((jobs < 1)) && jobs=1
  [[ -n "${V13_NATIVE_CMAKE_ARGS:-}" ]] && read -r -a extra <<<"$V13_NATIVE_CMAKE_ARGS"
  rm -rf "$build"
  log "building the native library (same options as the DGX build; $jobs jobs)"
  # Same configuration as the DGX build directory (~/.local/share/mars-titan/dgx-us-nativo):
  # Ninja, Release, system compiler, simulation library plus the episodic Python extension
  # against the LibTorch of the project environment.
  if ! {
    c++ --version | head -n 1
    cmake --version | head -n 1
    cmake -S "$REPO/native" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
      -DMARS_TITAN_BUILD_SIMULATION=ON -DMARS_TITAN_BUILD_EPISODIC_PYTHON=ON \
      -DMARS_TITAN_TORCH_ENVIRONMENT="$VENV" -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH_NUM" "${extra[@]}" &&
      cmake --build "$build" --target mars_titan_simulation _episodic_native -j "$jobs"
  } >>"$LOGS/native_build.log" 2>&1; then
    STEP_ERROR="native build FAILED (logs/native_build.log): $(tail -n 6 "$LOGS/native_build.log" | tr '\n' ' ' | cut -c1-600)"
    return 1
  fi
  if [[ ! -f "$build/libmars_titan_simulation.so" || ! -f "$build/_episodic_native.$soabi.so" ]]; then
    STEP_ERROR="native build finished without libmars_titan_simulation.so / _episodic_native.$soabi.so"
    return 1
  fi
  mkdir -p "$out"
  install -m 755 "$build/libmars_titan_simulation.so" "$out/libmars_titan_simulation.so"
  install -m 755 "$build/_episodic_native.$soabi.so" "$out/_episodic_native.$soabi.so"
  (cd "$out" && sha256sum libmars_titan_simulation.so "_episodic_native.$soabi.so" >SHA256SUMS)
  printf '{"key": "%s", "built_utc": "%s", "compiler": "%s", "cmake": "%s", "cuda_arch": "%s"}\n' \
    "$NATIVE_KEY" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(c++ --version | head -n 1 | tr -d '"')" \
    "$(cmake --version | head -n 1)" "$GPU_ARCH_NUM" >"$out/BUILD_INFO.json"
}

step_native() {
  local soabi source_hash dir lib ext archive remote
  kernel_names
  if [[ "${V13_NATIVE:-required}" == "skip" ]]; then
    unset_launcher_env MARS_TITAN_NATIVE_LIBRARY
    unset_launcher_env MARS_TITAN_EPISODIC_NATIVE
    unset MARS_TITAN_NATIVE_LIBRARY MARS_TITAN_EPISODIC_NATIVE
    log "native library skipped (V13_NATIVE=skip): the launcher kernel gate decides what to do"
    return 0
  fi
  if [[ ! -f "$REPO/native/CMakeLists.txt" ]]; then
    STEP_ERROR="the code archive has no native/CMakeLists.txt"
    return 1
  fi
  soabi="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')"
  source_hash="$(tool tree-hash "$REPO/native" --salt "${V13_NATIVE_CMAKE_ARGS:-}" | cut -c1-16)"
  NATIVE_KEY="${GPU_SM}-$(uname -m)-${soabi}-torch${TORCH_VERSION}-src${source_hash}"
  dir="$WORK/native/$NATIVE_KEY"
  lib="$dir/libmars_titan_simulation.so"
  ext="$dir/_episodic_native.$soabi.so"
  archive="$WORK/native/$NATIVE_KEY.tar.gz"
  remote="$DRIVE_REMOTE/kernels/native/$NATIVE_KEY.tar.gz"
  : >"$LOGS/native_load.log"
  if [[ ! -f "$lib" || ! -f "$ext" ]]; then
    rm -f "$archive"
    if rclone_quiet "$LOGS/rclone_kernels.log" copyto "$remote" "$archive" && [[ -s "$archive" ]]; then
      mkdir -p "$dir"
      if tar -xzf "$archive" -C "$dir" --no-same-owner && (cd "$dir" && sha256sum -c SHA256SUMS >/dev/null 2>&1); then
        log "native library restored from Drive ($NATIVE_KEY)"
      else
        log "WARNING: the native archive from Drive is corrupt; building again"
        rm -rf "$dir"
      fi
    fi
    rm -f "$archive"
  fi
  if [[ -f "$lib" && -f "$ext" ]] && ! native_loads "$lib" "$ext"; then
    log "WARNING: the cached native library does not load here; building again"
    rm -rf "$dir"
  fi
  if [[ ! -f "$lib" || ! -f "$ext" ]]; then
    native_build "$WORK/native/build-$NATIVE_KEY" "$dir" "$soabi" || return 1
    if ! native_loads "$lib" "$ext"; then
      STEP_ERROR="the native library was built but does NOT load: $(tail -n 3 "$LOGS/native_load.log" | tr '\n' ' ' | cut -c1-400)"
      return 1
    fi
    if tar -czf "$archive" -C "$dir" . &&
      rclone_quiet "$LOGS/rclone_kernels.log" copyto "$archive" "$remote.uploading" &&
      rclone_quiet "$LOGS/rclone_kernels.log" moveto "$remote.uploading" "$remote"; then
      log "native library saved to Drive ($NATIVE_KEY)"
    else
      log "WARNING: could not save the native library to Drive; the next session builds it again"
    fi
    rm -f "$archive"
  fi
  set_launcher_env MARS_TITAN_NATIVE_LIBRARY "$lib"
  set_launcher_env MARS_TITAN_EPISODIC_NATIVE "$ext"
  log "native library ready: $(tail -n 1 "$LOGS/native_load.log")"
}

step_mps() {
  local pipe="/tmp/nvidia-mps"
  printf '0\n' >"$STATE/mps_active"
  if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if [[ "$REQUIRE_MPS" == "1" ]]; then
      STEP_ERROR="nvidia-cuda-mps-control not found and V13_REQUIRE_MPS=1"
      return 1
    fi
    log "WARNING: CUDA MPS is not available on this VM; workers will time-slice the GPU"
    return 0
  fi
  export CUDA_MPS_PIPE_DIRECTORY="$pipe" CUDA_MPS_LOG_DIRECTORY="$LOGS/mps"
  mkdir -p "$pipe" "$LOGS/mps"
  printf '%s\n' "$pipe" >"$STATE/mps_pipe_dir"
  if echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
    log "CUDA MPS already running"
  elif nvidia-cuda-mps-control -d >>"$LOGS/mps/control_start.log" 2>&1 && sleep 1 &&
    echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
    printf '1\n' >"$STATE/mps_started_by_us"
    log "CUDA MPS daemon started"
  else
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    if [[ "$REQUIRE_MPS" == "1" ]]; then
      STEP_ERROR="CUDA MPS did not start and V13_REQUIRE_MPS=1"
      return 1
    fi
    log "WARNING: CUDA MPS did not start; workers will time-slice the GPU"
    return 0
  fi
  printf '1\n' >"$STATE/mps_active"
  set_launcher_env CUDA_MPS_PIPE_DIRECTORY "$pipe"
  set_launcher_env CUDA_MPS_LOG_DIRECTORY "$LOGS/mps"
}

cmd_prepare() {
  if launcher_alive; then
    log "campaign already running (pid $(launcher_pid)); nothing to prepare"
    return 0
  fi
  if [[ -f "$STATE/done.final" ]]; then
    log "this session already finished its work; nothing to prepare"
    return 0
  fi
  log "preparing node $NODE of campaign $CAMPAIGN (relay $RELAY_INDEX) under $WORK"
  start_ticker
  run_step gpu_check step_gpu
  run_step rclone step_rclone "$STEP_RETRIES"
  run_step credential step_credential "$STEP_RETRIES"
  run_step lease step_lease "$STEP_RETRIES"
  run_step code step_code "$STEP_RETRIES"
  # Fail fast: the environment takes minutes and needs no data, the data takes longer.
  run_step env step_env "$STEP_RETRIES"
  run_step data step_data "$DATA_STEP_RETRIES"
  run_step restore step_restore "$STEP_RETRIES"
  run_step verify step_verify
  run_step triton_cache step_triton_cache
  run_step native step_native
  run_step mps step_mps
  stop_ticker
  hb preparing ready ""
  log "node $NODE is ready"
}

# --- launch, supervision and atomic pushes -------------------------------------------------
load_launcher_env() {
  local line
  [[ -f "$STATE/launcher.env" ]] || return 0
  while IFS= read -r line; do
    [[ "$line" == *=* ]] && export "${line%%=*}=${line#*=}"
  done <"$STATE/launcher.env"
  return 0
}

cmd_run_launcher() { # internal: own session, forwards signals, records the exit code
  local child rc=0
  printf '%s\n' "$$" >"$STATE/launcher.pid"
  "$@" &
  child=$!
  trap 'kill -TERM "$child" 2>/dev/null' TERM
  trap 'kill -INT "$child" 2>/dev/null' INT
  while true; do
    wait "$child" && rc=0 || rc=$?
    kill -0 "$child" 2>/dev/null || break
  done
  printf '%s\n' "$rc" >"$STATE/launcher.exit.tmp"
  mv -f "$STATE/launcher.exit.tmp" "$STATE/launcher.exit"
  exit "$rc"
}

ensure_supervisor() {
  local waited=0
  supervisor_alive && return 0
  rm -f "$STATE/supervisor.pid"
  setsid nohup bash "$SELF_COPY" _supervise >>"$LOGS/supervisor.log" 2>&1 </dev/null &
  while [[ ! -s "$STATE/supervisor.pid" ]] && ((waited < 50)); do
    sleep 0.1
    waited=$((waited + 1))
  done
}

cmd_launch() {
  local hours waited=0 args=() extra=()
  local cores default_workers eff_workers launch_workers="" worker_threads arg wval
  local next_is_workers=0 has_extra_workers=0
  CURRENT_STEP="launch"
  if launcher_alive; then
    log "campaign already running (pid $(launcher_pid))"
    ensure_supervisor
    return 0
  fi
  if [[ -f "$STATE/done.final" ]]; then
    log "this session already finished its work; not launching again"
    return 0
  fi
  if [[ -s "$STATE/launch_epoch" ]]; then
    # Launched before in this session and no longer alive: let the supervisor finish the job.
    ensure_supervisor
    return 0
  fi
  if [[ ! -x "$VENV/bin/python" || ! -f "$REPO/$LAUNCHER_REL" ]]; then
    fail_step "the node is not prepared: run 'prepare' first"
  fi
  if [[ -f "$STOP_REQUEST" ]]; then
    log "a stop was requested before the launch: not launching"
    printf 'stopped\n' >"$STATE/launcher.state"
    printf '1\n' >"$STATE/final_push_ok"
    touch "$STATE/done.final"
    hb finished launch ""
    stop_mps
    cleanup_credential
    return 0
  fi
  if ! hours="$(tool relay-hours "$RELAY_HOURS" "$SESSION_START" "$MIN_LAUNCH_HOURS")"; then
    log "only $hours h left before the relay limit: handing over to a fresh session"
    printf 'relay_timeout\n' >"$STATE/launcher.state"
    printf '1\n' >"$STATE/final_push_ok"
    touch "$STATE/done.final"
    hb finished launch ""
    stop_mps
    cleanup_credential
    return 0
  fi
  printf '%s\n' "$hours" >"$STATE/relay_hours"
  case "$HARDWARE" in
    rtx_pro_6000)
      if [[ "$NODE" == "f5" ]]; then default_workers=8; else default_workers=4; fi
      ;;
    h100_80gb)
      if [[ "$NODE" == "f5" ]]; then default_workers=6; else default_workers=3; fi
      ;;
    *) default_workers=1 ;;
  esac
  if [[ -n "${V13_LAUNCHER_EXTRA_ARGS:-}" ]]; then
    read -r -a extra <<<"$V13_LAUNCHER_EXTRA_ARGS"
    for arg in "${extra[@]}"; do
      if [[ "$arg" == "--workers" || "$arg" == --workers=* ]]; then
        has_extra_workers=1
        break
      fi
    done
  fi
  if [[ "$HARDWARE" == "h100_80gb" ]]; then
    if [[ -n "${V13_H100_WORKERS:-}" ]]; then
      launch_workers="$V13_H100_WORKERS"
    elif [[ -n "${V13_WORKERS:-}" ]]; then
      launch_workers="$V13_WORKERS"
    elif ((has_extra_workers == 0)) && [[ "$NODE" == "f1" || "$NODE" == "f5" ]]; then
      launch_workers="$default_workers"
    fi
  elif [[ -n "${V13_WORKERS:-}" ]]; then
    launch_workers="$V13_WORKERS"
  fi
  args=(--node "$NODE" --hardware "$HARDWARE" --data-root "$DATA_ROOT" --out-root "$OUT_ROOT"
    --campaign-id "$CAMPAIGN" --relay-hours "$hours")
  if [[ -n "$launch_workers" ]] && ((has_extra_workers == 0)); then
    args+=(--workers "$launch_workers")
  fi
  if [[ -n "${V13_CCU_RATE:-}" && -n "${V13_CCU_BUDGET:-}" ]]; then
    args+=(--ccu-rate "$V13_CCU_RATE" --ccu-budget "$V13_CCU_BUDGET")
  fi
  if ((${#extra[@]} > 0)); then
    args+=("${extra[@]}")
  fi
  eff_workers="$default_workers"
  for arg in "${args[@]}"; do
    if ((next_is_workers)); then
      if [[ "$arg" =~ ^[0-9]+$ ]] && ((arg > 0)); then eff_workers="$arg"; fi
      next_is_workers=0
    elif [[ "$arg" == "--workers" ]]; then
      next_is_workers=1
    elif [[ "$arg" == --workers=* ]]; then
      wval="${arg#--workers=}"
      if [[ "$wval" =~ ^[0-9]+$ ]] && ((wval > 0)); then eff_workers="$wval"; fi
    fi
  done
  cores="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  if ! [[ "$cores" =~ ^[0-9]+$ ]] || ((cores < 1)); then cores=4; fi
  worker_threads=$((cores / eff_workers))
  if ((worker_threads < 2)); then worker_threads=2; fi
  if ((worker_threads > 6)); then worker_threads=6; fi
  load_launcher_env
  rm -f "$STATE/launcher.exit" "$STATE/launcher.pid"
  printf 'running\n' >"$STATE/launcher.state"
  printf '0\n' >"$STATE/final_push_ok"
  date +%s >"$STATE/launch_epoch"
  log "worker CPU thread caps: OMP=${OMP_NUM_THREADS:-$worker_threads} MKL=${MKL_NUM_THREADS:-$worker_threads} OPENBLAS=${OPENBLAS_NUM_THREADS:-$worker_threads} NUMEXPR=${NUMEXPR_NUM_THREADS:-$worker_threads} (cores=$cores workers=$eff_workers)"
  log "launching: python $LAUNCHER_REL ${args[*]}"
  (
    cd "$REPO"
    export PYTHONPATH="$REPO/src:$REPO/scripts" PYTHONUNBUFFERED=1
    # Strict FP32: TF32 is disabled at library level, whatever the framework flags say.
    export NVIDIA_TF32_OVERRIDE=0 MARS_TITAN_ALLOW_TF32=0
    # Bound per-worker CPU BLAS/OpenMP pools to prevent multi-worker thread oversubscription.
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$worker_threads}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$worker_threads}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$worker_threads}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$worker_threads}"
    unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
    if [[ "${V13_NATIVE:-required}" == "skip" ]]; then
      unset MARS_TITAN_NATIVE_LIBRARY MARS_TITAN_EPISODIC_NATIVE
    fi
    setsid nohup bash "$SELF_COPY" _run-launcher "$VENV/bin/python" "$LAUNCHER_REL" "${args[@]}" >>"$LAUNCHER_LOG" 2>&1 </dev/null &
  )
  while [[ ! -s "$STATE/launcher.pid" ]] && ((waited < 50)); do
    sleep 0.1
    waited=$((waited + 1))
  done
  ensure_supervisor
  hb running launch ""
}

push_once() { # periodic|final -> 0 committed, 1 failed, 9 superseded by a newer relay
  local mode="$1" seq min_age=0 final=0 state summary rc=0
  if lease_superseded; then
    return 9
  fi
  seq=$(($(read_state push_seq 0) + 1))
  if [[ "$mode" == "final" ]]; then final=1; else min_age="$PUSH_MIN_AGE_S"; fi
  state="$(read_state launcher.state running)"
  [[ -f "$STATE/push.committed.json" ]] || printf '{}\n' >"$STATE/push.committed.json"
  if ! summary="$(HB_NODE="$NODE" HB_CAMPAIGN="$CAMPAIGN" HB_RELAY_INDEX="$RELAY_INDEX" tool snapshot "$RUN_DIR" --previous "$STATE/push.committed.json" --transfer "$STATE/push.transfer.txt" --marker "$STATE/push.marker.json" --seq "$seq" --min-age "$min_age" --final "$final" --launcher-state "$state")"; then
    return 1
  fi
  # Each file appears on Drive only when its upload is complete; the marker is renamed into
  # place last, so a restore only ever sees a complete, committed set of files.
  if ! rclone copy "$RUN_DIR" "$REMOTE_RUN" --files-from-raw "$STATE/push.transfer.txt" --local-no-check-updated --transfers 4 --checkers 8 --retries 3 --low-level-retries 10 --drive-chunk-size 64M --drive-stop-on-upload-limit --stats 0 --log-level NOTICE --log-file "$LOGS/rclone_push.log"; then
    rc=1
  fi
  if ((rc == 0 && final == 1)); then
    rclone check "$RUN_DIR" "$REMOTE_RUN" --files-from-raw "$STATE/push.transfer.txt" --one-way --log-level NOTICE --log-file "$LOGS/rclone_push.log" || rc=1
  fi
  if ((rc == 0)); then
    if ! rclone_quiet "$LOGS/rclone_push.log" copyto "$STATE/push.marker.json" "$REMOTE_RUN/_SYNC_OK.json.uploading" ||
      ! rclone_quiet "$LOGS/rclone_push.log" moveto "$REMOTE_RUN/_SYNC_OK.json.uploading" "$REMOTE_RUN/_SYNC_OK.json"; then
      rc=1
    fi
  fi
  printf '%s\n' "$rc" >"$STATE/push_last_rc"
  if ((rc == 0)); then
    cp -f "$STATE/push.marker.json" "$STATE/push.committed.json"
    printf '%s\n' "$seq" >"$STATE/push_seq"
    date +%s >"$STATE/push_last_ok"
    log "push $seq ($mode) committed: $summary"
  else
    log "push $seq ($mode) FAILED (see logs/rclone_push.log)"
  fi
  # Logs travel best effort and are not part of the commit.
  rclone copy "$LOGS" "$REMOTE_RUN/_logs/relay_$RELAY_INDEX" --exclude 'mps/**' --local-no-check-updated --transfers 4 --stats 0 --log-level ERROR >/dev/null 2>&1 || true
  if [[ "$mode" == "periodic" ]]; then
    sync_triton_cache || true
  fi
  return "$rc"
}

fenced_exit() {
  log "FENCED: a newer relay owns the run directory on Drive; stopping this launcher"
  kill -KILL -- "-$(launcher_pid)" 2>/dev/null || true
  stop_mps
  cleanup_credential
  # Written last, like "finished": whoever reads "fenced" may act at once, and by then the
  # credential must already be gone.
  hb fenced supervise "superseded by a newer relay of this node"
  exit 0
}

cmd_supervise() { # internal: heartbeat, periodic pushes, graceful stop, final push
  local now last_hb=0 last_push push_pid="" push_rc term_sent=0 term_epoch=0 state code attempt=0
  local note=""
  printf '%s\n' "$$" >"$STATE/supervisor.pid"
  CURRENT_STEP="supervise"
  last_push="$(date +%s)"
  kernel_names
  log "supervisor started: heartbeat every ${HEARTBEAT_INTERVAL_S}s, push every ${PUSH_INTERVAL_S}s"
  while launcher_alive; do
    now="$(date +%s)"
    if [[ -f "$STOP_REQUEST" ]]; then
      if ((term_sent == 0)); then
        log "stop requested: sending SIGTERM to the launcher"
        kill -TERM "$(launcher_pid)" 2>/dev/null || true
        term_sent=1
        term_epoch="$now"
      elif ((now - term_epoch >= STOP_GRACE_S)); then
        log "launcher still alive ${STOP_GRACE_S}s after SIGTERM: killing its process group"
        kill -KILL -- "-$(launcher_pid)" 2>/dev/null || true
      fi
    fi
    if [[ -n "$push_pid" ]] && ! kill -0 "$push_pid" 2>/dev/null; then
      wait "$push_pid" 2>/dev/null && push_rc=0 || push_rc=$?
      push_pid=""
      ((push_rc == 9)) && fenced_exit
    fi
    if [[ -z "$push_pid" ]] && ((now - last_push >= PUSH_INTERVAL_S)); then
      last_push="$now"
      push_once periodic &
      push_pid=$!
    fi
    if ((now - last_hb >= HEARTBEAT_INTERVAL_S)); then
      hb running supervise ""
      last_hb="$now"
    fi
    sleep "$TICK_S"
  done
  if [[ -n "$push_pid" ]]; then
    wait "$push_pid" 2>/dev/null && push_rc=0 || push_rc=$?
    ((push_rc == 9)) && fenced_exit
  fi
  code="$(read_state launcher.exit unknown)"
  state="$(tool status-state "$RUN_DIR/status.json" "$(read_state launch_epoch 0)")"
  case "$state" in
    completed | relay_timeout | failed | budget_exhausted) ;;
    *)
      if [[ -f "$STOP_REQUEST" ]]; then
        state="stopped"
      elif [[ "$code" == "0" ]]; then
        state="unknown"
      else
        state="failed"
      fi
      ;;
  esac
  printf '%s\n' "$state" >"$STATE/launcher.state"
  log "launcher exited with code $code; state: $state"
  hb finalizing final_push ""
  last_hb="$(date +%s)"
  # The final push can take many minutes: the heartbeat keeps moving so the watcher waits.
  while true; do
    attempt=$((attempt + 1))
    push_once final &
    push_pid=$!
    while kill -0 "$push_pid" 2>/dev/null; do
      now="$(date +%s)"
      if ((now - last_hb >= HEARTBEAT_INTERVAL_S)); then
        hb finalizing final_push "$note"
        last_hb="$now"
      fi
      sleep "$TICK_S"
    done
    wait "$push_pid" 2>/dev/null && push_rc=0 || push_rc=$?
    ((push_rc == 0)) && break
    ((push_rc == 9)) && fenced_exit
    note="final push failing (attempt $attempt): results are NOT yet safe on Drive"
    log "final push failed (attempt $attempt); retrying in ${FINAL_PUSH_RETRY_S}s"
    hb finalizing final_push "$note"
    sleep "$FINAL_PUSH_RETRY_S"
  done
  sync_triton_cache || true
  printf '1\n' >"$STATE/final_push_ok"
  touch "$STATE/done.final"
  stop_mps
  cleanup_credential
  # Written last: once the watcher reads "finished" it may stop the VM at any moment.
  hb finished final_push ""
  log "session finished: launcher state '$state', results committed on Drive, credential removed"
}

follow() {
  local phase now last_print=0
  while true; do
    phase="$(tool json-get "$HEARTBEAT" phase 2>/dev/null || echo unknown)"
    now="$(date +%s)"
    if ((now - last_print >= 60)) || [[ "$phase" == finished || "$phase" == failed || "$phase" == fenced ]]; then
      printf 'V13_STATUS %s phase=%s launcher=%s push=%s\n' "$(date -u +%H:%M:%SZ)" "$phase" "$(read_state launcher.state none)" "$(read_state push_seq 0)"
      last_print="$now"
    fi
    case "$phase" in
      finished) break ;;
      failed | fenced) return 3 ;;
    esac
    if ! supervisor_alive && [[ ! -f "$STATE/done.final" ]]; then
      # The supervisor writes its terminal phase and exits at once: look again before taking
      # its absence for a crash.
      phase="$(tool json-get "$HEARTBEAT" phase 2>/dev/null || echo unknown)"
      case "$phase" in
        finished | failed | fenced) continue ;;
      esac
      log "supervisor is not running: starting it"
      ensure_supervisor
    fi
    sleep "${V13_FOLLOW_TICK_S:-15}"
  done
  log "terminal state reached; waiting ${SELF_UNASSIGN_DELAY_S}s for the watcher before releasing the VM"
  sleep "$SELF_UNASSIGN_DELAY_S"
}

cmd_anchor() {
  # One bootstrap at a time: a second invocation only follows the first.
  exec 9>"$STATE/bootstrap.lock"
  if flock -n 9; then
    cmd_prepare
    cmd_launch
    flock -u 9
  else
    log "another bootstrap is already preparing this node; following it"
  fi
  exec 9>&-
  follow
}

cmd_verify() {
  local python="${V13_PYTHON:-$VENV/bin/python}"
  export NVIDIA_TF32_OVERRIDE=0
  unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
  "$python" "$TOOLS" verify-env --out "$STATE/verify_env.json" --gpu-pattern "$GPU_PATTERN" --capability "$GPU_CAPABILITY" --min-vram-gib "$MIN_VRAM_GIB" --torch-version "$TORCH_VERSION" --triton-version "$TRITON_VERSION"
}

main() {
  local command="${1:-anchor}"
  [[ $# -gt 0 ]] && shift
  load_settings
  case "$command" in
    anchor) cmd_anchor ;;
    prepare) cmd_prepare ;;
    launch) cmd_launch ;;
    status) if [[ -f "$HEARTBEAT" ]]; then cat "$HEARTBEAT" && echo; else echo '{"phase": "none"}'; fi ;;
    push) push_once periodic ;;
    stop)
      date -u +%Y-%m-%dT%H:%M:%SZ >"$STOP_REQUEST"
      log "stop requested: the supervisor stops the launcher and commits the results to Drive"
      ;;
    cleanup)
      stop_mps
      cleanup_credential
      log "MPS stopped and rclone credential removed"
      ;;
    verify) cmd_verify ;;
    _supervise) cmd_supervise ;;
    _run-launcher) cmd_run_launcher "$@" ;;
    *) die "unknown command '$command' (anchor, prepare, launch, status, push, stop, cleanup, verify)" ;;
  esac
}

main "$@"

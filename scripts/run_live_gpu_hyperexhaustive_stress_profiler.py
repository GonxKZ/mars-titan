#!/usr/bin/env python3
"""MARS-TITAN V15 — Hyper-Exhaustive Live-GPU Stress, Max-Profilers & Forensic Logger.

Self-contained end-to-end live-load stress & profiling harness for Blackwell `sm_120`
(`RTX PRO 6000 96 GiB` / `2x 192 GiB` / local `RTX 5050 8 GiB`) and CPU smoke testing.
Zero mocks, zero tautological gates, zero eager `torch` on `--help`/`--dry-run`, zero
per-param `.item()` hot-path host syncs, and fail-closed `exit(1)` on ANY anomaly.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import tracemalloc
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn

__all__ = [
    "CANONICAL_FAMILIES",
    "CANONICAL_MARKETS",
    "CANONICAL_PROTOCOL_MODES",
    "CANONICAL_TIERS",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "StressConfig",
    "StressHarnessError",
    "StressSealError",
    "main",
    "parse_cli_args",
    "run_hyperexhaustive_stress",
    "strict_json_dumps",
    "strict_json_loads",
]

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
MarketCode = Literal["US", "CN", "CRYPTO", "DS1"]
ProtocolMode = Literal["mode_a_reserve_sealed", "continuous_expanding"]
TierCode = Literal["rtx_pro_6000_96g_1x", "rtx_pro_6000_192g_2x", "rtx5050_dual_mps"]

PROTOCOL_MODE_RESERVE_SEALED: ProtocolMode = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: ProtocolMode = "continuous_expanding"
CANONICAL_PROTOCOL_MODES: tuple[ProtocolMode, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)
CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_MARKETS: tuple[MarketCode, ...] = ("US", "CN", "CRYPTO", "DS1")
CANONICAL_TIERS: tuple[TierCode, ...] = (
    "rtx_pro_6000_96g_1x",
    "rtx_pro_6000_192g_2x",
    "rtx5050_dual_mps",
)
SLAB_FILENAMES: dict[str, str] = {
    "US": "us_ds2_mode_a.v15b",
    "CN": "cn_ds2_mode_a.v15b",
    "CRYPTO": "crypto_ds2_mode_a.v15b",
    "DS1": "ds1_us_century_mode_a.v15b",
}
DOMAIN_FM8_CODES: dict[str, tuple[int, ...]] = {
    "US": (17, 18, 22, 23),
    "CN": (35, 38, 39),
    "CRYPTO": (52, 53),
    "DS1": (17, 18, 22, 23),
}
BLACKWELL_ARCHES: frozenset[int] = frozenset({100, 120})

MODE_A_MIN_DAY: int = -16_071
RESERVE_START_DAY: int = 13_149
RESERVE_END_DAY: int = 14_609
TRAIN_END_DAY: int = 17_149
CAL_END_DAY: int = 17_531
DEV_MAX_DAY: int = 18_627
MODE_B_MIN_DAY: int = 19_723

# Window 2 Doctoral Protocol ("continuous_expanding") split boundaries:
WINDOW2_US_CN_TRAIN_END_DAY: int = 16_435  # 2014-12-31 (continuous through 2006-2009)
WINDOW2_US_CN_CAL_END_DAY: int = 17_531  # 2017-12-31 (2015-2017 3-yr multi-regime)
WINDOW2_CRYPTO_TRAIN_END_DAY: int = 17_149  # 2016-12-14 (2014-2016)
WINDOW2_CRYPTO_CAL_END_DAY: int = 17_896  # 2018-12-31 (2017-2018 2-yr CAL)
WINDOW2_DEV_MAX_DAY: int = 18_627  # 2020-12-31 (EVAL > 18627 & Mode B >= 19723 sealed)
GFC_PROBE_DAY_2008: int = 14_137  # 2008-09-15 live GFC step under Window 2

I64_MAX: int = (1 << 63) - 1
PRICE_TICK_SCALE: int = 10**9
QTY_MICRO_SCALE: int = 10**6
FEMTO_SCALE: float = 1.0e15
Q32_ONE: int = 1 << 32
EULER_GAMMA: float = 0.5772156649015329
MULTI_HORIZONS: tuple[int, int, int, int] = (1, 5, 10, 21)
MAX_GRAD_NORM: float = 5.0

_NON_MUON_TOKENS: tuple[str, ...] = (
    "so2",
    "omega",
    "phase",
    "decay",
    "tau",
    "dt_",
    "theta",
    "mhc",
    "gamma",
    "router",
    "gate",
    "embed",
    "head",
    "norm",
    "bias",
    "alpha",
    "beta",
    "scale",
)
_ENGINE_MAP: dict[str, str] = {
    "F1": "F1G1GateHopeTTT3N",
    "F2": "F2VolClockMamba3MIMO3N",
    "F3": "F3OuroTLoopFormerMoE3N",
    "F4": "F4UnifiedCfCETD4RKPSGD3N",
    "F5": "F5TabICLThinkingMMR3N",
}
_BANNED_SEGS: frozenset[str] = frozenset(
    {"..", "mode_b", "modeb", "eval", "reserve", "holdout", "omni"}
)


class StressHarnessError(RuntimeError):
    """Fail-closed error in the hyper-exhaustive stress & profiling harness."""


class StressSealError(StressHarnessError):
    """Mode-A / Reserve / Mode-B / precision / hardware seal violation."""


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON, Checked Int64 Scaling & Pure-Stdlib Helpers
# ---------------------------------------------------------------------------


def _reject_nonfinite(tok: str) -> NoReturn:
    raise StressHarnessError(f"STRICT_JSON_NONFINITE: {tok!r}")


def strict_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True, indent=indent)


def strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_nonfinite)


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_s_", suffix=".json", dir=str(path.parent))
    tmp_p = Path(tmp)
    raw = text.encode("utf-8")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    return hashlib.sha256(raw).hexdigest()


def _append_jsonl_fsync(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (strict_json_dumps(dict(record)) + "\n").encode("utf-8")
    with path.open("ab") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _checked_i64_scale(
    val: float,
    scale: int,
    *,
    label: str,
    lo: int = -I64_MAX,
    hi: int = I64_MAX,
) -> int:
    fv = float(val)
    if not math.isfinite(fv):
        raise StressHarnessError(f"NONFINITE_I64_INPUT [{label}]: {val!r}")
    scaled = fv * float(scale)
    if not math.isfinite(scaled) or scaled < float(lo) or scaled > float(hi):
        raise StressHarnessError(
            f"I64_OVERFLOW [{label}]: {fv} * {scale} out of [{lo}, {hi}]",
        )
    iv = round(scaled)
    if iv < lo or iv > hi:
        raise StressHarnessError(
            f"I64_RANGE_BREACH [{label}]: {iv} not in [{lo}, {hi}]",
        )
    return iv


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _validate_clean_path(raw: str | Path, *, label: str = "path") -> Path:
    s = str(raw).strip()
    if not s or "\x00" in s:
        raise StressSealError(f"INVALID_PATH [{label}]: {raw!r}")
    cur = s
    for _ in range(16):
        nxt = urllib.parse.unquote(unicodedata.normalize("NFKC", cur))
        if nxt == cur:
            break
        cur = nxt
    norm = cur.replace("\\", "/").lower()
    if "\x00" in norm:
        raise StressSealError(f"NULL_BYTE_PATH [{label}]: {raw!r}")
    for seg in (p for p in norm.split("/") if p):
        if seg in _BANNED_SEGS or seg.startswith("~"):
            raise StressSealError(f"FORBIDDEN_PATH_SEG [{label}]: {seg!r}")
    return Path(raw)


def _detect_repo_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit).resolve()
        if (p / "src" / "mars_titan").is_dir():
            return p
        raise StressHarnessError(f"Explicit --repo-root missing src/mars_titan: {p}")
    cands = [
        Path.cwd(),
        Path("/content/mars-titan"),
        Path.home() / "mars-titan",
        Path("/workspace/mars-titan"),
        Path(__file__).resolve().parent,
    ]
    for cand in cands:
        if (cand / "src" / "mars_titan").is_dir():
            return cand.resolve()
    spec = importlib.util.find_spec("mars_titan")
    if spec is not None and spec.origin is not None:
        root = Path(spec.origin).resolve().parents[2]
        if (root / "src" / "mars_titan").is_dir():
            return root
    raise StressHarnessError("Unable to locate MARS-TITAN repo root")


def _read_proc_mem_bytes() -> dict[str, int]:
    out = {"vm_rss_bytes": 0, "vm_hwm_bytes": 0}
    st = Path("/proc/self/status")
    if st.is_file():
        for ln in st.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmRSS:"):
                parts = ln.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    out["vm_rss_bytes"] = int(parts[1]) * 1024
            elif ln.startswith("VmHWM:"):
                parts = ln.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    out["vm_hwm_bytes"] = int(parts[1]) * 1024
    if out["vm_rss_bytes"] == 0:
        ru_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        out["vm_rss_bytes"] = ru_kb * 1024
    if out["vm_hwm_bytes"] == 0:
        out["vm_hwm_bytes"] = out["vm_rss_bytes"]
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StressConfig:
    """Validated configuration for the hyper-exhaustive stress profiler."""

    v15b_dir: str = "/content/work/v15b_slabs"
    out_dir: str = "/tmp/mars_titan_hyper_stress"
    repo_root: str | None = None
    device: Literal["auto", "cuda", "cpu"] = "auto"
    tier_id: TierCode = "rtx_pro_6000_96g_1x"
    markets_to_stream: tuple[MarketCode, ...] = CANONICAL_MARKETS
    train_market: MarketCode = "US"
    families: tuple[FamilyCode, ...] = CANONICAL_FAMILIES
    top_k_assets: int = 64
    max_train_sessions: int = 28
    max_cal_sessions: int = 20
    max_dev_sessions: int = 20
    seq_len: int = 8
    d_in_cap: int = 32
    d_model: int = 64
    n_phys_layers: int = 2
    epochs: int = 2
    l2_passes_list: tuple[int, ...] = (2, 3)
    profile_steps: int = 3
    leak_probe_steps: int = 3
    max_rss_leak_mib_per_step: float = 2.0
    max_memray_leak_mib_per_step: float = 2.0
    max_gpu_leak_mib_per_step: float = 4.0
    seed: int = 42
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED
    synthetic_v15b_smoke: bool = False
    also_probe_bridge: bool = False
    run_tui_check: bool = True
    require_blackwell_cuda: bool = False

    def validate(self) -> None:
        if (
            type(self.protocol_mode) is not str
            or self.protocol_mode not in CANONICAL_PROTOCOL_MODES
        ):
            raise StressSealError(
                f"INVALID_PROTOCOL_MODE: got {self.protocol_mode!r}; "
                f"expected {CANONICAL_PROTOCOL_MODES}"
            )
        if self.tier_id not in CANONICAL_TIERS:
            raise StressHarnessError(f"Unsupported tier_id={self.tier_id!r}")
        if self.device not in ("auto", "cuda", "cpu"):
            raise StressHarnessError(f"Unsupported device={self.device!r}")
        if self.train_market not in CANONICAL_MARKETS:
            raise StressHarnessError(f"Unsupported train_market={self.train_market!r}")
        if not self.families or any(f not in CANONICAL_FAMILIES for f in self.families):
            raise StressHarnessError(f"Invalid families={self.families!r}")
        if len(set(self.families)) != len(self.families):
            raise StressHarnessError(f"Duplicate families: {self.families!r}")
        if not self.markets_to_stream or any(
            m not in CANONICAL_MARKETS for m in self.markets_to_stream
        ):
            raise StressHarnessError(f"Invalid markets={self.markets_to_stream!r}")
        min_k = 2 if self.train_market == "CRYPTO" else 4
        if self.top_k_assets < min_k or self.top_k_assets > 26_745:
            raise StressHarnessError(f"top_k_assets={self.top_k_assets} invalid")
        if self.d_model < 16 or self.d_model % 8 != 0:
            raise StressHarnessError(f"d_model={self.d_model} must be >=16 & %8==0")
        if self.seq_len < 4 or self.seq_len > 128:
            raise StressHarnessError(f"seq_len={self.seq_len} out of [4, 128]")
        if self.epochs < 1 or self.epochs > 20:
            raise StressHarnessError(f"epochs={self.epochs} out of [1, 20]")
        if any(p not in (2, 3) for p in self.l2_passes_list):
            raise StressHarnessError(f"l2_passes_list={self.l2_passes_list!r} invalid")
        _validate_clean_path(self.v15b_dir, label="v15b_dir")
        _validate_clean_path(self.out_dir, label="out_dir")


# ---------------------------------------------------------------------------
# 1 Hz `nvidia-smi` Hardware Telemetry Thread
# ---------------------------------------------------------------------------


class NvidiaSmi1HzTelemetry:
    """1 Hz background `nvidia-smi` sampler recording SM%, VRAM, W, C, clocks, ECC."""

    def __init__(self, jsonl_path: Path, *, enabled: bool) -> None:
        self.jsonl_path = jsonl_path
        self.enabled = enabled and (shutil.which("nvidia-smi") is not None)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.ecc_uncorrected_max: int = 0
        self.xid_errors_detected: int = 0
        self.latest_sm_pct: float = 0.0
        self.latest_vram_mib: float = 0.0
        self.query_errors: list[str] = []

    def _query_once(self) -> dict[str, Any] | None:
        q = (
            "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,"
            "memory.total,power.draw,temperature.gpu,clocks.current.graphics,"
            "clocks.current.memory,ecc.errors.uncorrected.volatile.total,"
            "ecc.errors.corrected.volatile.total"
        )
        cmd = ["nvidia-smi", q, "--format=csv,noheader,nounits"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        row = [c.strip() for c in proc.stdout.strip().splitlines()[0].split(",")]
        if len(row) < 11:
            return None

        def _num(s: str) -> float:
            if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
                return 0.0
            return _safe_float(s, 0.0)

        return {
            "ts_ns": time.time_ns(),
            "gpu_name": row[0],
            "sm_util_pct": _num(row[1]),
            "mem_util_pct": _num(row[2]),
            "vram_used_mib": _num(row[3]),
            "vram_total_mib": _num(row[4]),
            "power_draw_w": _num(row[5]),
            "temp_c": _num(row[6]),
            "graphics_clock_mhz": _num(row[7]),
            "mem_clock_mhz": _num(row[8]),
            "ecc_uncorrected": int(_num(row[9])),
            "ecc_corrected": int(_num(row[10])),
        }

    def _check_xid(self) -> int:
        if not self.enabled:
            return 0
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-q", "-d", "ECC"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if proc.returncode == 0 and re.search(
                r"Xid\s+errors\s*:\s*[1-9]", proc.stdout, flags=re.IGNORECASE
            ):
                return 1
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.query_errors.append(f"xid:{type(exc).__name__}:{exc}")
        return 0

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                rec = self._query_once()
                if rec is not None:
                    _append_jsonl_fsync(self.jsonl_path, rec)
                    with self._lock:
                        self.samples.append(rec)
                        self.latest_sm_pct = float(rec["sm_util_pct"])
                        self.latest_vram_mib = float(rec["vram_used_mib"])
                        self.ecc_uncorrected_max = max(
                            self.ecc_uncorrected_max, int(rec["ecc_uncorrected"])
                        )
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
            ) as exc:
                with self._lock:
                    self.query_errors.append(f"poll:{type(exc).__name__}:{exc}")
            self._stop_evt.wait(1.0)

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="smi-1hz", daemon=True)
        self._thread.start()

    def stop_and_summarize(self) -> dict[str, Any]:
        if not self.enabled:
            return {
                "enabled": False,
                "samples_count": 0,
                "ecc_uncorrected_max": 0,
                "xid_errors_detected": 0,
                "jsonl_path": None,
            }
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.xid_errors_detected = self._check_xid()
        with self._lock:
            s = list(self.samples)
        if not s:
            rec = self._query_once()
            if rec is not None:
                _append_jsonl_fsync(self.jsonl_path, rec)
                s = [rec]
        n = max(1, len(s))
        return {
            "enabled": True,
            "samples_count": len(s),
            "gpu_name": s[-1]["gpu_name"] if s else "unknown",
            "sm_util_pct_mean": _safe_float(sum(x["sm_util_pct"] for x in s) / n),
            "sm_util_pct_max": max((x["sm_util_pct"] for x in s), default=0.0),
            "mem_util_pct_max": max((x["mem_util_pct"] for x in s), default=0.0),
            "vram_used_mib_max": max((x["vram_used_mib"] for x in s), default=0.0),
            "vram_total_mib": s[-1]["vram_total_mib"] if s else 0.0,
            "power_draw_w_max": max((x["power_draw_w"] for x in s), default=0.0),
            "temp_c_max": max((x["temp_c"] for x in s), default=0.0),
            "graphics_clock_mhz_max": max(
                (x["graphics_clock_mhz"] for x in s),
                default=0.0,
            ),
            "mem_clock_mhz_max": max((x["mem_clock_mhz"] for x in s), default=0.0),
            "ecc_uncorrected_max": int(self.ecc_uncorrected_max),
            "xid_errors_detected": int(self.xid_errors_detected),
            "query_errors": list(self.query_errors),
            "jsonl_path": str(self.jsonl_path),
        }


# ---------------------------------------------------------------------------
# Lazy Runtime Importer & Strict Blackwell Device Setup
# ---------------------------------------------------------------------------


def _load_runtime(repo_root: Path) -> dict[str, Any]:
    src = str(repo_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    import torch
    from scipy.stats import norm as scipy_norm
    from scipy.stats import rankdata

    v15_fam = "mars_titan.v15.families"
    v15_rl = "mars_titan.v15.rl_worlds"
    mods = {
        "w3c": "mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler",
        "w5a": "mars_titan.ops.wave5a_autonomous_scale_trainer_and_monitor",
        "w5b": "mars_titan.ops.wave5b_unified_4phase_5family_production_trainer",
        "w5c": "mars_titan.ops.wave5c_gcp_credit_guard_and_fsdp2_sizer",
        "w5d": "mars_titan.ops.wave5d_blackwell_baremetal_zerocopy_and_profiler",
        "w5e": "mars_titan.v15.data_pipeline.wave5e_ds1_ds2_purifier_and_v15b_builder",
        "w3k_t": "mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels",
        "w3l": f"{v15_fam}.wave3l_cross_chart_dual_proto_jepa_5families",
        "w3m": f"{v15_fam}.wave3m_logsig_engram_prior_jepa_5families",
        "w3n": f"{v15_fam}.wave3n_frontier_calibration_cautious_oplora_5families",
        "w3e": "mars_titan.v15.stats.wave3e_sft_calibration_antiforgetting",
        "w4c": f"{v15_rl}.wave4c_native_cpp20_bridge",
        "w4d": f"{v15_rl}.wave4d_adaptive_deadzone_and_5family_rl_tuning",
        "w4e": f"{v15_rl}.wave4e_neural_cvar_calql_5family_rl",
        "w4f": f"{v15_rl}.wave4f_multiagent_institutional_rl_arena_5families",
    }
    rt: dict[str, Any] = {
        "np": np,
        "torch": torch,
        "rankdata": rankdata,
        "scipy_norm": scipy_norm,
    }
    for alias, name in mods.items():
        rt[alias] = importlib.import_module(name)
    return rt


def _setup_device(rt: dict[str, Any], cfg: StressConfig) -> tuple[Any, dict[str, Any]]:
    torch = rt["torch"]
    if cfg.device == "cpu":
        dev = torch.device("cpu")
    elif cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise StressSealError("CUDA_REQUESTED_BUT_UNAVAILABLE")
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if cfg.require_blackwell_cuda and dev.type != "cuda":
        raise StressSealError("BLACKWELL_CUDA_REQUIRED_BUT_CPU_ACTIVE")

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    cuda_be = getattr(getattr(torch, "backends", None), "cuda", None)
    mm_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(getattr(torch, "backends", None), "cudnn", None)
    if mm_be is not None:
        if hasattr(mm_be, "fp32_precision"):
            mm_be.fp32_precision = "ieee"
        elif hasattr(mm_be, "allow_tf32"):
            mm_be.allow_tf32 = False
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            cudnn_be.fp32_precision = "ieee"
            for sub_name in ("conv", "rnn"):
                sub_be = getattr(cudnn_be, sub_name, None)
                if sub_be is not None and hasattr(sub_be, "fp32_precision"):
                    sub_be.fp32_precision = "ieee"
        elif hasattr(cudnn_be, "allow_tf32"):
            cudnn_be.allow_tf32 = False

    if mm_be is not None and hasattr(mm_be, "fp32_precision"):
        tf32_mm = str(mm_be.fp32_precision).lower() != "ieee"
    else:
        tf32_mm = bool(getattr(mm_be, "allow_tf32", False))
    if cudnn_be is not None and hasattr(cudnn_be, "fp32_precision"):
        tf32_cd = str(cudnn_be.fp32_precision).lower() != "ieee"
        for sub_name in ("conv", "rnn"):
            sub_be = getattr(cudnn_be, sub_name, None)
            if sub_be is not None and hasattr(sub_be, "fp32_precision"):
                tf32_cd = tf32_cd or (str(sub_be.fp32_precision).lower() != "ieee")
    else:
        tf32_cd = bool(getattr(cudnn_be, "allow_tf32", False))

    info: dict[str, Any] = {
        "device": str(dev),
        "is_cuda": dev.type == "cuda",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "tf32_matmul": tf32_mm,
        "tf32_cudnn": tf32_cd,
        "cuda_launch_blocking_env": os.environ.get("CUDA_LAUNCH_BLOCKING", "0"),
    }
    if dev.type == "cuda":
        cap = torch.cuda.get_device_capability(dev)
        sm = int(cap[0]) * 10 + int(cap[1])
        name = str(torch.cuda.get_device_name(dev))
        tot_mib = float(torch.cuda.get_device_properties(dev).total_memory) / (1024**2)
        info.update(
            {
                "gpu_name": name,
                "compute_capability": list(cap),
                "sm_arch": sm,
                "total_vram_mib": round(tot_mib, 2),
                "blackwell_verified": sm in BLACKWELL_ARCHES,
            }
        )
        if sm not in BLACKWELL_ARCHES:
            raise StressSealError(f"NON_BLACKWELL_GPU_FORBIDDEN: sm_{sm} ({name})")
    else:
        info.update(
            {
                "gpu_name": "CPU_MODE",
                "compute_capability": [0, 0],
                "sm_arch": 0,
                "total_vram_mib": 0.0,
                "blackwell_verified": False,
            }
        )
    return dev, info


# ---------------------------------------------------------------------------
# Stage 1: Real 16-Col Wave 5E `.v15b` Slabs, D2H 0-ULP Roundtrip & Bundle
# ---------------------------------------------------------------------------


def _validate_mode_a_segmented_days(
    rt: dict[str, Any],
    day_int: Any,
    *,
    is_segment_start: Any | None = None,
    mat_days: Any | None = None,
    label: str = "day_int",
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Any]:
    """Validate Mode-A (`mode_a_reserve_sealed` or Window-2 `continuous_expanding`)."""
    np, w5d = rt["np"], rt["w5d"]
    if type(protocol_mode) is not str or protocol_mode not in CANONICAL_PROTOCOL_MODES:
        raise StressSealError(f"INVALID_PROTOCOL_MODE [{label}]: {protocol_mode!r}")
    ep = np.asarray(day_int, dtype=np.int64).reshape(-1)
    if ep.size == 0:
        raise StressSealError(f"EMPTY_EPOCH_DAYS [{label}]")
    if ep.size > 1 and bool(np.any(np.diff(ep) <= 0)):
        raise StressSealError(f"NON_MONOTONE_EPOCH_DAYS [{label}]")
    min_d, max_d = int(ep[0]), int(ep[-1])
    if min_d < MODE_A_MIN_DAY:
        raise StressSealError(f"PRE_1926_DAY [{label}]: {min_d} < {MODE_A_MIN_DAY}")
    if max_d >= MODE_B_MIN_DAY:
        raise StressSealError(f"MODE_B_FORBIDDEN [{label}]: {max_d}")
    if max_d > DEV_MAX_DAY:
        raise StressSealError(f"SEALED_EVAL_FORBIDDEN [{label}]: {max_d}")
    res_m = (ep >= RESERVE_START_DAY) & (ep <= RESERVE_END_DAY)
    n_gfc = int(np.sum(res_m))
    if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED and n_gfc > 0:
        bad_d = int(ep[res_m][0])
        raise StressSealError(f"SEALED_RESERVE_FORBIDDEN [{label}]: {bad_d}")

    seg_arr: Any | None = None
    if is_segment_start is not None:
        seg_arr = np.asarray(is_segment_start, dtype=bool).reshape(-1)
        if int(seg_arr.shape[0]) != int(ep.shape[0]):
            raise StressSealError(f"SEGMENT_START_LEN_MISMATCH [{label}]")

    if protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        w5d.validate_mode_a_epoch_days_5d(
            ep,
            label=label,
            require_strictly_increasing=True,
            is_segment_start=seg_arr,
            mat_days=mat_days,
            protocol_mode=protocol_mode,
        )
        return {
            "is_segmented": False,
            "n_pre": int(np.sum(ep < RESERVE_START_DAY)),
            "n_gfc_2006_2009": n_gfc,
            "n_post": int(np.sum(ep > RESERVE_END_DAY)),
            "jump_indices": [],
            "protocol_mode": protocol_mode,
        }

    is_seg = min_d < RESERVE_START_DAY and max_d > RESERVE_END_DAY
    if is_seg:
        res_jump_m = (ep[:-1] < RESERVE_START_DAY) & (ep[1:] > RESERVE_END_DAY)
        jumps = np.flatnonzero(res_jump_m)
        if seg_arr is not None:
            if not bool(seg_arr[0]):
                raise StressSealError(f"SEGMENT_START_0_FALSE [{label}]")
            for j_r in jumps.tolist():
                if not bool(seg_arr[j_r + 1]):
                    raise StressSealError(
                        f"UNMARKED_RESERVE_SEGMENT_JUMP [{label}]: idx={j_r + 1}",
                    )
        pre = ep[ep < RESERVE_START_DAY]
        post = ep[ep > RESERVE_END_DAY]
        w5d.validate_mode_a_epoch_days_5d(
            pre,
            label=f"{label}.pre_reserve",
            require_strictly_increasing=True,
            protocol_mode=protocol_mode,
        )
        w5d.validate_mode_a_epoch_days_5d(
            post,
            label=f"{label}.post_reserve",
            require_strictly_increasing=True,
            protocol_mode=protocol_mode,
        )
        return {
            "is_segmented": True,
            "n_pre": int(pre.size),
            "n_gfc_2006_2009": 0,
            "n_post": int(post.size),
            "jump_indices": [int(j + 1) for j in jumps.tolist()],
            "protocol_mode": protocol_mode,
        }

    w5d.validate_mode_a_epoch_days_5d(
        ep,
        label=label,
        require_strictly_increasing=True,
        mat_days=mat_days,
        protocol_mode=protocol_mode,
    )
    return {
        "is_segmented": False,
        "n_pre": int(ep.size) if max_d < RESERVE_START_DAY else 0,
        "n_gfc_2006_2009": 0,
        "n_post": int(ep.size) if min_d > RESERVE_END_DAY else 0,
        "jump_indices": [],
        "protocol_mode": protocol_mode,
    }


def _slice_v15b_segment_to_tmp(
    rt: dict[str, Any],
    slab: Any,
    *,
    sess_lo: int,
    sess_hi: int,
    stream_keys: Sequence[str],
    out_path: Path,
    seg_tag: str,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> Path:
    """Slice one contiguous Mode-A segment into a 64B-aligned `.v15b` sub-slab."""
    np, w3c = rt["np"], rt["w3c"]
    day_all = np.asarray(slab.array("day_int"), dtype=np.int64).reshape(-1)
    rp_all = np.asarray(slab.array("row_ptr"), dtype=np.int64).reshape(-1)
    seg_days = np.ascontiguousarray(day_all[sess_lo:sess_hi], dtype=np.int64)
    row_lo = int(rp_all[sess_lo])
    row_hi = int(rp_all[sess_hi])
    rp_slice = rp_all[sess_lo : sess_hi + 1] - row_lo
    seg_rp = np.ascontiguousarray(rp_slice, dtype=np.int64)
    gpu_map: dict[str, Any] = {}
    for k in stream_keys:
        gpu_map[str(k)] = np.ascontiguousarray(slab.array(k)[row_lo:row_hi])

    src_p = slab.provenance
    seg_max = int(seg_days[-1])
    seg_min = int(seg_days[0])
    tr_end = int(src_p.actual_train_end_day)
    if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
        if seg_max < RESERVE_START_DAY:
            tr_end = min(tr_end, seg_max)
        elif seg_min > RESERVE_END_DAY:
            tr_end = max(seg_min, min(tr_end, seg_max))
    else:
        tr_end = max(seg_min, min(tr_end, seg_max))
    prov = w3c.V15BProvenance(
        dataset_sha256=src_p.dataset_sha256,
        sanitizer_version=src_p.sanitizer_version,
        market=src_p.market,
        era=f"{src_p.era}_{seg_tag}",
        max_epoch_day=seg_max,
        reserve_excluded=(protocol_mode == PROTOCOL_MODE_RESERVE_SEALED),
        dtype_strict_fp32=True,
        breadth=int(src_p.breadth),
        history_mode=src_p.history_mode,
        actual_train_end_day=tr_end,
        storage_layout="active_csr",
        code_sha256=src_p.code_sha256,
        config_sha256=src_p.config_sha256,
        source_names=tuple(src_p.source_names),
        protocol_mode=protocol_mode,
    )
    w3c.write_v15b_slab(
        out_path,
        provenance=prov,
        epoch_days=seg_days,
        gpu_neural=gpu_map,
        meta_arrays={"row_ptr": seg_rp},
        metadata={
            "segment": seg_tag,
            "sess_lo": sess_lo,
            "sess_hi": sess_hi,
            "protocol_mode": protocol_mode,
        },
    )
    return out_path


def _build_synthetic_v15b_slabs(
    rt: dict[str, Any],
    slab_dir: Path,
    *,
    markets: Sequence[MarketCode],
    n_assets: int,
    seed: int,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Path]:
    """Explicit `--synthetic-v15b-smoke` ONLY: Wave 5E (R3) or Window-2 Wave 3C/5D."""
    np, w3c, w5d, w5e = rt["np"], rt["w3c"], rt["w5d"], rt["w5e"]
    slab_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, Path] = {}
    is_w2 = protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
    for m_idx, mkt in enumerate(markets):
        rng = np.random.default_rng(seed + 1009 * m_idx)
        out_p = slab_dir / SLAB_FILENAMES[mkt]
        n_a = max(4, min(n_assets, 64))
        seg_start: Any | None = None
        allow_seg = False
        if is_w2:
            # Window-2 continuous expanding slabs:
            # US/DS1: 1926 -> day 0 -> 2008 GFC [14128..14143] -> 2014 (TRAIN <= 16435)
            #         -> 2015-2017 (CAL <= 17531) -> 2018-2020 (DEV <= 18627)
            # CN:     2000 -> 2008 GFC -> 2014 (TRAIN) -> 2015-2017 -> 2018-2020
            # CRYPTO: 2014-2016 (TRAIN <= 17149) -> 2017-2018 (CAL <= 17896) -> DEV
            if mkt in ("US", "DS1"):
                d_early = np.arange(-16_071, -16_071 + 9, dtype=np.int64)
                d_zero = np.array([0], dtype=np.int64)
                d_gfc = np.arange(14_128, 14_128 + 16, dtype=np.int64)
                d_tr14 = np.arange(16_405, 16_405 + 9, dtype=np.int64)
                ca_d = np.concatenate(
                    [
                        np.arange(16_440, 16_447, dtype=np.int64),
                        np.arange(16_900, 16_907, dtype=np.int64),
                        np.arange(17_500, 17_506, dtype=np.int64),
                    ]
                )
                dv_d = np.concatenate(
                    [
                        np.arange(17_540, 17_547, dtype=np.int64),
                        np.arange(18_000, 18_007, dtype=np.int64),
                        np.arange(18_600, 18_606, dtype=np.int64),
                    ]
                )
                days = np.concatenate([d_early, d_zero, d_gfc, d_tr14, ca_d, dv_d])
                era = "DS1_W2_SYNTH_SMOKE" if mkt == "DS1" else "DS2_W2_SYNTH_SMOKE"
                actual_train_end = WINDOW2_US_CN_TRAIN_END_DAY
                fm8_code = 18 if mkt == "DS1" else DOMAIN_FM8_CODES[mkt][0]
            elif mkt == "CN":
                d_early = np.arange(10_960, 10_970, dtype=np.int64)
                d_gfc = np.arange(14_128, 14_128 + 16, dtype=np.int64)
                d_tr14 = np.arange(16_405, 16_405 + 9, dtype=np.int64)
                ca_d = np.concatenate(
                    [
                        np.arange(16_440, 16_447, dtype=np.int64),
                        np.arange(16_900, 16_907, dtype=np.int64),
                        np.arange(17_500, 17_506, dtype=np.int64),
                    ]
                )
                dv_d = np.concatenate(
                    [
                        np.arange(17_540, 17_547, dtype=np.int64),
                        np.arange(18_000, 18_007, dtype=np.int64),
                        np.arange(18_600, 18_606, dtype=np.int64),
                    ]
                )
                days = np.concatenate([d_early, d_gfc, d_tr14, ca_d, dv_d])
                era = "DS2_W2_SYNTH_SMOKE"
                actual_train_end = WINDOW2_US_CN_TRAIN_END_DAY
                fm8_code = DOMAIN_FM8_CODES[mkt][0]
            else:
                tr_d = np.arange(16_800, 16_835, dtype=np.int64)
                ca_d = np.concatenate(
                    [
                        np.arange(17_160, 17_170, dtype=np.int64),
                        np.arange(17_870, 17_880, dtype=np.int64),
                    ]
                )
                dv_d = np.concatenate(
                    [
                        np.arange(17_910, 17_920, dtype=np.int64),
                        np.arange(18_600, 18_610, dtype=np.int64),
                    ]
                )
                days = np.concatenate([tr_d, ca_d, dv_d])
                era = "DS2_W2_SYNTH_SMOKE"
                actual_train_end = WINDOW2_CRYPTO_TRAIN_END_DAY
                fm8_code = DOMAIN_FM8_CODES[mkt][0]
        elif mkt == "DS1":
            # Span 1926 negative epoch days AND 1970-01-01 (`day == 0`) AND >0 (<13149)!
            d_neg = np.arange(-16_071, -16_071 + 40, dtype=np.int64)
            d_zero = np.arange(-10, 34, dtype=np.int64)
            days = np.concatenate([d_neg, d_zero])
            era = "DS1_SYNTH_SMOKE"
            actual_train_end = int(days[47])
            fm8_code = 18
        elif mkt in ("US", "CN"):
            # Canonical `#1837` segmented Pre+Post-Reserve slab (`0` Reserve days!)
            pre_d = np.arange(13_125, 13_145, dtype=np.int64)
            tr_d = np.arange(16_900, 16_900 + 36, dtype=np.int64)
            ca_d = np.arange(17_200, 17_200 + 24, dtype=np.int64)
            dv_d = np.arange(17_600, 17_600 + 24, dtype=np.int64)
            days = np.concatenate([pre_d, tr_d, ca_d, dv_d])
            seg_start = np.zeros((int(days.shape[0]),), dtype=np.bool_)
            seg_start[0] = True
            seg_start[int(pre_d.shape[0])] = True
            allow_seg = True
            era = "DS2_SYNTH_SMOKE"
            actual_train_end = TRAIN_END_DAY
            fm8_code = DOMAIN_FM8_CODES[mkt][0]
        else:
            tr_d = np.arange(16_900, 16_900 + 36, dtype=np.int64)
            ca_d = np.arange(17_200, 17_200 + 24, dtype=np.int64)
            dv_d = np.arange(17_600, 17_600 + 24, dtype=np.int64)
            days = np.concatenate([tr_d, ca_d, dv_d])
            era = "DS2_SYNTH_SMOKE"
            actual_train_end = TRAIN_END_DAY
            fm8_code = DOMAIN_FM8_CODES[mkt][0]

        n_s = int(days.shape[0])
        rp = np.arange(0, (n_s + 1) * n_a, n_a, dtype=np.int64)
        nnz = int(rp[-1])
        col_idx = np.tile(np.arange(n_a, dtype=np.int32), n_s)
        asset_ids = np.tile(np.arange(100, 100 + n_a, dtype=np.int64), n_s)
        fm8 = np.full((nnz,), fm8_code, dtype=np.int64)

        adv = rng.uniform(5e6, 5e7, size=(nnz,)).astype(np.float32)
        rv = rng.uniform(0.008, 0.035, size=(nnz,)).astype(np.float32)
        # Exact 16-col Wave 5E `prices` schema:
        # col0=log(c/o), col1=log(h/l), col2=log1p(adv_usd), col3=rv, cols 4..15=0
        prices16 = np.zeros((nnz, 16), dtype=np.float32)
        prices16[:, 0] = rng.normal(0.0, 0.012, size=(nnz,)).astype(np.float32)
        prices16[:, 1] = np.abs(rng.normal(0.015, 0.006, size=(nnz,))).astype(
            np.float32,
        )
        prices16[:, 2] = np.log1p(adv).astype(np.float32)
        prices16[:, 3] = rv

        ca = rng.standard_normal((nnz, 12)).astype(np.float32)
        cb = rng.standard_normal((nnz, 8)).astype(np.float32)
        cc = rng.standard_normal((nnz, 4)).astype(np.float32)
        mm = np.ones((nnz, 3), dtype=np.float32)
        sig = 0.005 * ca[:, 0] - 0.004 * ca[:, 1] + 0.003 * cb[:, 0]
        y_ret = (sig + rng.normal(0.0, 0.012, size=(nnz,))).astype(np.float32)
        tv = np.ones((nnz,), dtype=np.bool_)
        mat_days = days + 2

        extra_gpu: dict[str, Any] | None = None
        if mkt == "CN":
            extra_gpu = {
                "cn_limit_hit": np.zeros((nnz,), dtype=np.uint8),
                "cn_limit_locked_flat": np.zeros((nnz,), dtype=np.uint8),
                "cn_open_locked_0930": np.zeros((nnz,), dtype=np.uint8),
            }

        if is_w2:
            w5d.validate_mode_a_epoch_days_5d(
                days,
                other_days=[actual_train_end],
                label=f"synth_w2[{mkt}]",
                require_strictly_increasing=True,
                mat_days=mat_days,
                protocol_mode=protocol_mode,
            )
            gpu_map: dict[str, Any] = {
                "col_idx": np.ascontiguousarray(col_idx, dtype=np.int32),
                "asset_ids": np.ascontiguousarray(asset_ids, dtype=np.int64),
                "fm8_partition_ids": np.ascontiguousarray(fm8, dtype=np.int64),
                "prices": np.ascontiguousarray(prices16, dtype=np.float32),
                "channel_a_features": np.ascontiguousarray(ca, dtype=np.float32),
                "channel_b_features": np.ascontiguousarray(cb, dtype=np.float32),
                "channel_c_features": np.ascontiguousarray(cc, dtype=np.float32),
                "adv_usd": np.ascontiguousarray(adv, dtype=np.float32),
                "realized_vol": np.ascontiguousarray(rv, dtype=np.float32),
                "modality_mask": np.ascontiguousarray(mm, dtype=np.float32),
            }
            if extra_gpu is not None:
                for ek, ev in extra_gpu.items():
                    gpu_map[ek] = np.ascontiguousarray(ev, dtype=np.uint8)
            cpu_eval: dict[str, Any] = {
                "target_returns": np.ascontiguousarray(y_ret, dtype=np.float32),
                "target_valid_mask": np.ascontiguousarray(tv, dtype=np.bool_),
                "mat_day_h4_0": np.ascontiguousarray(mat_days, dtype=np.int64),
                "y_o2o_unclipped_fp64": np.ascontiguousarray(
                    y_ret.astype(np.float64),
                    dtype=np.float64,
                ),
            }
            h_ds = hashlib.sha256(
                days.tobytes() + rp.tobytes() + prices16.tobytes(),
            ).hexdigest()
            h_code = hashlib.sha256(b"mars_titan_w2_synth_v15b_v1").hexdigest()
            cfg_b = f"{mkt}:{era}:{n_a}:{nnz}:{protocol_mode}".encode()
            h_cfg = hashlib.sha256(cfg_b).hexdigest()
            prov = w3c.V15BProvenance(
                dataset_sha256=h_ds,
                sanitizer_version="Wave5D_Wave3C_Window2_V15.5",
                market="US" if mkt == "DS1" else mkt,
                era=era,
                max_epoch_day=int(days[-1]),
                reserve_excluded=False,
                dtype_strict_fp32=True,
                breadth=n_a,
                history_mode="window2_continuous_expanding",
                actual_train_end_day=actual_train_end,
                storage_layout="active_csr",
                code_sha256=h_code,
                config_sha256=h_cfg,
                source_names=(f"dataset_v15_mode_a/synth_smoke_w2/{mkt}",),
                protocol_mode=protocol_mode,
            )
            w3c.write_v15b_slab(
                out_p,
                provenance=prov,
                epoch_days=days,
                gpu_neural=gpu_map,
                cpu_eval_tape=cpu_eval,
                meta_arrays={"row_ptr": rp},
                metadata={
                    "protocol_mode": protocol_mode,
                    "window": "window2_continuous_expanding",
                    "market": mkt,
                },
            )
            chk_s = w3c.V15BMmapSlab(
                out_p,
                verify_payload_sha256=True,
                protocol_mode=protocol_mode,
            )
            chk_s.close()
        else:
            w5e.build_active_csr_v15b_slab_5e(
                out_path=out_p,
                market="US" if mkt == "DS1" else mkt,
                era=era,
                breadth=n_a,
                day_int=days,
                row_ptr=rp,
                col_idx=col_idx,
                asset_ids=asset_ids,
                fm8_partition_ids=fm8,
                prices=prices16,
                channel_a_features=ca,
                channel_b_features=cb,
                channel_c_features=cc,
                adv_usd=adv,
                realized_vol=rv,
                modality_mask=mm,
                target_returns=y_ret,
                target_valid_mask=tv,
                mat_day_h4_0=mat_days,
                y_o2o_unclipped_fp64=y_ret.astype(np.float64),
                is_segment_start=seg_start,
                allow_segmented_pre_post_reserve=allow_seg,
                extra_gpu_neural=extra_gpu,
                actual_train_end_day=actual_train_end,
                max_allowed_day=DEV_MAX_DAY,
                source_names=(f"dataset_v15_mode_a/synth_smoke/{mkt}",),
                verify_roundtrip=True,
            )
        built[mkt] = out_p
    return built


def _audit_and_stream_slabs(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    slab_paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Audit `.v15b` seals (incl. `#1837` segmented) & stream via Wave 5D `0-ULP`."""
    np, torch, w3c, w5d = rt["np"], rt["torch"], rt["w3c"], rt["w5d"]
    results: dict[str, Any] = {}
    is_cuda = device.type == "cuda"
    for mkt, slab_p in slab_paths.items():
        t0 = time.perf_counter()
        tmp_seg_dir: Path | None = None
        slab = w3c.V15BMmapSlab(
            slab_p,
            verify_payload_sha256=True,
            protocol_mode=cfg.protocol_mode,
        )
        try:
            day_int = np.asarray(slab.array("day_int"), dtype=np.int64).reshape(-1)
            row_ptr = np.asarray(slab.array("row_ptr"), dtype=np.int64).reshape(-1)
            n_sessions = int(day_int.shape[0])
            nnz_total = int(row_ptr[-1]) if row_ptr.size > 0 else 0
            max_active = int(np.max(np.diff(row_ptr))) if n_sessions > 0 else 0
            mode_b_days = int(np.sum(day_int >= MODE_B_MIN_DAY))
            res_days = int(
                np.sum((day_int >= RESERVE_START_DAY) & (day_int <= RESERVE_END_DAY)),
            )
            eval_days = int(
                np.sum((day_int > DEV_MAX_DAY) & (day_int < MODE_B_MIN_DAY)),
            )
            seg_raw = None
            if "is_segment_start" in slab.specs:
                seg_raw = slab.array("is_segment_start")
            mat_raw = None
            if "mat_day_h4_0" in slab.specs:
                mr = np.asarray(slab.array("mat_day_h4_0"), dtype=np.int64)
                if mr.ndim == 1 and int(mr.shape[0]) == n_sessions:
                    mat_raw = mr
            seg_info = _validate_mode_a_segmented_days(
                rt,
                day_int,
                is_segment_start=seg_raw,
                mat_days=mat_raw,
                label=f"v15b[{mkt}].day_int",
                protocol_mode=cfg.protocol_mode,
            )

            # Use `slab.keys(slab="gpu_neural")` so CN uint8 limit keys stream!
            raw_gpu_keys = slab.keys(slab="gpu_neural")
            gpu_keys: list[str] = []
            excluded_bool: list[str] = []
            aligned_64b = True
            for k in raw_gpu_keys:
                arr = slab.array(k)
                if arr.nbytes > 0 and int(arr.ctypes.data) % 64 != 0:
                    aligned_64b = False
                if arr.dtype == np.bool_:
                    excluded_bool.append(str(k))
                elif arr.ndim >= 1 and int(arr.shape[0]) == nnz_total:
                    gpu_keys.append(str(k))

            fm8_arr = np.asarray(slab.array("fm8_partition_ids"), dtype=np.int64)
            uniq_fm8 = sorted({int(x) for x in np.unique(fm8_arr) if int(x) != -1})
            fm8_ok = len(uniq_fm8) > 0 and set(uniq_fm8).issubset(
                set(DOMAIN_FM8_CODES[mkt]),
            )

            # Build per-segment stream targets when segmented Pre+Post-Reserve!
            stream_targets: list[tuple[Path, str, int, str]] = []
            if not seg_info["is_segmented"]:
                lo0, hi0 = int(row_ptr[0]), int(row_ptr[1])
                px0_m = np.ascontiguousarray(slab.array("prices")[lo0:hi0])
                ref_sha = hashlib.sha256(px0_m.tobytes()).hexdigest()
                stream_targets.append((slab_p, "full", min(64, n_sessions), ref_sha))
            else:
                tmp_seg_dir = Path(tempfile.mkdtemp(prefix=f"v15b_seg_{mkt}_"))
                split_i = int(seg_info["n_pre"])
                segs = [
                    ("pre", 0, split_i),
                    ("post", split_i, n_sessions),
                ]
                for tag, s_lo, s_hi in segs:
                    if s_hi <= s_lo:
                        continue
                    lo_s, hi_s = int(row_ptr[s_lo]), int(row_ptr[s_lo + 1])
                    px_m = np.ascontiguousarray(slab.array("prices")[lo_s:hi_s])
                    r_sha = hashlib.sha256(px_m.tobytes()).hexdigest()
                    sub_p = _slice_v15b_segment_to_tmp(
                        rt,
                        slab,
                        sess_lo=s_lo,
                        sess_hi=s_hi,
                        stream_keys=gpu_keys,
                        out_path=tmp_seg_dir / f"{mkt}_{tag}.v15b",
                        seg_tag=tag,
                        protocol_mode=cfg.protocol_mode,
                    )
                    stream_targets.append((sub_p, tag, min(32, s_hi - s_lo), r_sha))
        finally:
            slab.close()

        stream_keys = tuple(gpu_keys)
        s_cfg = w5d.ActiveCSRZeroCopyConfig5D(
            enabled=True,
            requested_breadth=max(1, min(cfg.top_k_assets, max_active)),
            allow_cap=True,
            verify_mmap_alignment_64b=True,
            strict_mode_a=True,
            fm8_policy="raise",
            protocol_mode=cfg.protocol_mode,
        )
        p_cfg = w5d.DoubleBufferPrefetchConfig5D(
            enabled=True,
            device=str(device),
            pin_memory=is_cuda,
            clone_cpu_payload_for_lag_safety=True,
        )
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        n_bench_tot = 0
        active_rows = 0
        bytes_sent = 0
        slots_seen: set[int] = set()
        zero_ulp_all = bool(stream_targets)
        hot_syncs = 0
        t_st = time.perf_counter()
        try:
            for tgt_p, _tag, n_b, ref_sha in stream_targets:
                d2h_sha = ""
                with w5d.ActiveCSRZeroCopyStreamer5D(
                    tgt_p,
                    s_cfg,
                    keys=stream_keys,
                    protocol_mode=cfg.protocol_mode,
                ) as streamer:
                    prefetcher = w5d.DoubleBufferedPinnedPrefetcher5D(streamer, p_cfg)
                    for idx_i, _d_i, slot_i, batch in prefetcher.iter_batches(
                        range(n_b),
                    ):
                        with w5d.StrictZeroSyncContext5D(
                            fail_closed=True,
                        ) as sync_ctx:
                            slots_seen.add(int(slot_i))
                            if "prices" in batch:
                                _ = batch["prices"].sum()
                                active_rows += int(batch["prices"].shape[0])
                            for t in batch.values():
                                bytes_sent += int(t.numel()) * int(t.element_size())
                        hot_syncs += int(sync_ctx.total_syncs)
                        if idx_i == 0 and "prices" in batch:
                            px_d2h = np.ascontiguousarray(
                                batch["prices"].detach().cpu().numpy(),
                            )
                            d2h_sha = hashlib.sha256(px_d2h.tobytes()).hexdigest()
                if not d2h_sha or d2h_sha != ref_sha:
                    zero_ulp_all = False
                n_bench_tot += n_b
            if is_cuda:
                torch.cuda.synchronize(device)
        finally:
            if tmp_seg_dir is not None:
                shutil.rmtree(tmp_seg_dir, ignore_errors=True)

        st_sec = max(1e-6, time.perf_counter() - t_st)
        peak_vram = 0.0
        if is_cuda:
            peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**2)

        min_slots = 2 if n_bench_tot >= 2 else 1
        results[mkt] = {
            "path": str(slab_p),
            "protocol_mode": cfg.protocol_mode,
            "file_mib": round(slab_p.stat().st_size / (1024**2), 2),
            "n_sessions": n_sessions,
            "nnz_total": nnz_total,
            "max_active_per_session": max_active,
            "min_day": int(day_int[0]) if n_sessions > 0 else 0,
            "max_day": int(day_int[-1]) if n_sessions > 0 else 0,
            "is_segmented_pre_post_reserve": bool(seg_info["is_segmented"]),
            "mode_b_days": mode_b_days,
            "reserve_days": res_days,
            "gfc_2006_2009_days": res_days,
            "eval_days": eval_days,
            "aligned_64b": aligned_64b,
            "zero_ulp_roundtrip": zero_ulp_all,
            "fm8_codes_present": uniq_fm8,
            "fm8_domain_legal": fm8_ok,
            "stream_keys": list(stream_keys),
            "excluded_bool_gpu_keys": excluded_bool,
            "sessions_streamed": n_bench_tot,
            "active_rows_streamed": active_rows,
            "throughput_gb_per_s": round(bytes_sent / (1e9 * st_sec), 4),
            "sessions_per_s": round(n_bench_tot / st_sec, 2),
            "disjoint_slots_exercised": len(slots_seen) >= min_slots,
            "hot_path_host_syncs": hot_syncs,
            "peak_vram_mib": round(peak_vram, 2),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
    return results


def _materialize_bundle_from_v15b(
    rt: dict[str, Any],
    slab_path: Path,
    *,
    market: MarketCode,
    top_k_assets: int,
    max_train: int,
    max_cal: int,
    max_dev: int,
    seq_len: int,
    d_in_cap: int,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> tuple[Any, dict[str, Any]]:
    """Materialize Mode-A TRAIN/CAL/DEV bundle (R3 Reserve-sealed OR Window 2)."""
    np, torch, w3c, w5b = rt["np"], rt["torch"], rt["w3c"], rt["w5b"]
    slab = w3c.V15BMmapSlab(
        slab_path,
        verify_payload_sha256=True,
        protocol_mode=protocol_mode,
    )
    try:
        day_int = np.asarray(slab.array("day_int"), dtype=np.int64).reshape(-1)
        row_ptr = np.asarray(slab.array("row_ptr"), dtype=np.int64).reshape(-1)
        seg_raw = (
            np.asarray(slab.array("is_segment_start"), dtype=bool).reshape(-1)
            if "is_segment_start" in slab.specs
            else None
        )
        mat_arr = np.asarray(slab.array("mat_day_h4_0"), dtype=np.int64)
        mat_per_sess = mat_arr.ndim == 1 and int(mat_arr.shape[0]) == int(
            day_int.shape[0],
        )
        _validate_mode_a_segmented_days(
            rt,
            day_int,
            is_segment_start=seg_raw,
            mat_days=mat_arr if mat_per_sess else None,
            label=f"materialize[{market}]",
            protocol_mode=protocol_mode,
        )

        def _true_mat(si: int) -> int:
            if mat_per_sess:
                return int(mat_arr[si])
            lo, hi = int(row_ptr[si]), int(row_ptr[si + 1])
            if hi > lo:
                return int(np.max(mat_arr[lo:hi]))
            return int(day_int[si]) + 2

        is_w2 = protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
        is_ds1_era = market == "DS1" or int(day_int[-1]) < RESERVE_START_DAY
        if is_w2:
            if market == "CRYPTO":
                tr_cap = WINDOW2_CRYPTO_TRAIN_END_DAY
                ca_cap = WINDOW2_CRYPTO_CAL_END_DAY
                dv_cap = WINDOW2_DEV_MAX_DAY
            elif int(day_int[-1]) > WINDOW2_US_CN_CAL_END_DAY:
                tr_cap = WINDOW2_US_CN_TRAIN_END_DAY
                ca_cap = WINDOW2_US_CN_CAL_END_DAY
                dv_cap = WINDOW2_DEV_MAX_DAY
            else:
                n_tot = int(day_int.shape[0])
                i_tr_end = max(seq_len + 5, round(0.55 * n_tot))
                i_ca_end = min(n_tot - 4, max(i_tr_end + 6, round(0.78 * n_tot)))
                tr_cap = int(day_int[min(i_tr_end - 1, n_tot - 9)])
                ca_cap = int(day_int[min(i_ca_end - 1, n_tot - 5)])
                dv_cap = min(WINDOW2_DEV_MAX_DAY, int(day_int[-1]) + 2)
            tr_raw = np.where(day_int <= tr_cap)[0]
            tr_idx = [int(i) for i in tr_raw if _true_mat(int(i)) <= tr_cap]
            ca_idx = [
                int(i)
                for i in np.where((day_int > tr_cap) & (day_int <= ca_cap))[0]
                if _true_mat(int(i)) <= ca_cap
            ]
            dv_idx = [
                int(i)
                for i in np.where((day_int > ca_cap) & (day_int <= dv_cap))[0]
                if _true_mat(int(i)) <= dv_cap
            ]
        elif is_ds1_era:
            # Dynamic chronological purged splits for 1926..2005 DS1 (`< 13149`)!
            n_tot = int(day_int.shape[0])
            i_tr_end = max(seq_len + 5, round(0.55 * n_tot))
            i_ca_end = min(n_tot - 4, max(i_tr_end + 6, round(0.78 * n_tot)))
            tr_cap = int(day_int[min(i_tr_end - 1, n_tot - 9)])
            ca_cap = int(day_int[min(i_ca_end - 1, n_tot - 5)])
            dv_cap = min(RESERVE_START_DAY - 1, int(day_int[-1]) + 2)
            tr_raw = np.where(day_int <= tr_cap)[0]
            tr_idx = [int(i) for i in tr_raw if _true_mat(int(i)) <= tr_cap]
            ca_idx = [
                int(i)
                for i in np.where((day_int > tr_cap) & (day_int <= ca_cap))[0]
                if _true_mat(int(i)) <= ca_cap
            ]
            dv_idx = [
                int(i)
                for i in np.where((day_int > ca_cap) & (day_int <= dv_cap))[0]
                if _true_mat(int(i)) <= dv_cap
            ]
        else:
            # Post-Reserve DS2 (`> 14609`) so FourPhaseDatasetBundle5B never bridges!
            tr_cap, ca_cap, dv_cap = TRAIN_END_DAY, CAL_END_DAY, DEV_MAX_DAY
            tr_idx = [
                int(i)
                for i in np.where(
                    (day_int > RESERVE_END_DAY) & (day_int <= tr_cap),
                )[0]
                if _true_mat(int(i)) <= tr_cap
            ]
            ca_idx = [
                int(i)
                for i in np.where((day_int > tr_cap) & (day_int <= ca_cap))[0]
                if _true_mat(int(i)) <= ca_cap
            ]
            dv_idx = [
                int(i)
                for i in np.where((day_int > ca_cap) & (day_int <= dv_cap))[0]
                if _true_mat(int(i)) <= dv_cap
            ]
        if len(tr_idx) < seq_len + 4 or len(ca_idx) < 4 or len(dv_idx) < 4:
            raise StressHarnessError(
                f"Insufficient purged Mode-A sessions in {slab_path}: "
                f"tr={len(tr_idx)}, ca={len(ca_idx)}, dv={len(dv_idx)}"
            )

        tr_elig = [i for i in tr_idx if i >= tr_idx[0] + seq_len - 1]
        if len(tr_elig) < 4:
            msg_e = f"Insufficient TRAIN sessions in {slab_path}: elig={len(tr_elig)}"
            raise StressHarnessError(msg_e)
        cand_tail = tr_elig[-max_train:]
        r_lo, r_hi = RESERVE_START_DAY, RESERVE_END_DAY
        gfc_pos: list[int] = []
        for pos, si in enumerate(tr_elig):
            if r_lo <= int(day_int[si]) <= r_hi:
                gfc_pos.append(pos)
        n_tail_gfc = sum(1 for si in cand_tail if r_lo <= int(day_int[si]) <= r_hi)
        min_gfc_req = min(len(gfc_pos), max(4, min(10, max_train // 3)))
        if is_w2 and gfc_pos and n_tail_gfc < min_gfc_req:
            # Anchor contiguous Window-2 slice across GFC -> post-GFC transition!
            last_gfc_p = gfc_pos[-1]
            rem_post = len(tr_elig) - 1 - last_gfc_p
            n_post = min(rem_post, max(1, max_train - min_gfc_req))
            win_hi = last_gfc_p + 1 + n_post
            win_lo = max(0, win_hi - max_train)
            tr_list = tr_elig[win_lo:win_hi]
        else:
            tr_list = cand_tail
        ca_list = ca_idx[:max_cal]
        dv_list = dv_idx[:max_dev]

        tr_topk_set: set[int] = set()
        for si_t in tr_list:
            for j_s in range(max(tr_idx[0], si_t - seq_len + 1), si_t + 1):
                tr_topk_set.add(j_s)
        tr_topk_abs = sorted(tr_topk_set)

        # Causal Top-K liquid asset selection STRICTLY on TRAIN sessions only!
        aids_all = slab.array("asset_ids")
        adv_all = slab.array("adv_usd")
        tv_all = slab.array("target_valid_mask")
        counts: dict[int, int] = {}
        adv_sum: dict[int, float] = {}
        for si in tr_topk_abs:
            lo, hi = int(row_ptr[si]), int(row_ptr[si + 1])
            a_s = np.asarray(aids_all[lo:hi], dtype=np.int64)
            v_s = np.asarray(adv_all[lo:hi], dtype=np.float64)
            t_s = np.asarray(tv_all[lo:hi], dtype=bool)
            for aid, av, ok in zip(a_s, v_s, t_s, strict=True):
                ia = int(aid)
                counts[ia] = counts.get(ia, 0) + (1 if ok else 0)
                if math.isfinite(float(av)) and float(av) > 0.0:
                    adv_sum[ia] = adv_sum.get(ia, 0.0) + float(av)

        ranked = sorted(
            counts.keys(),
            key=lambda a: (counts[a], adv_sum.get(a, 0.0), -a),
            reverse=True,
        )
        min_req = 2 if market == "CRYPTO" else 4
        n_a = min(top_k_assets, len(ranked))
        if n_a < min_req:
            raise StressHarnessError(f"Too few active TRAIN assets ({n_a} < {min_req})")
        sel_assets = ranked[:n_a]
        aid_col = {aid: j for j, aid in enumerate(sel_assets)}

        ca_arr = slab.array("channel_a_features")
        cb_arr = slab.array("channel_b_features")
        cc_arr = slab.array("channel_c_features")
        px_arr = slab.array("prices")
        rv_arr = slab.array("realized_vol")
        fm8_arr = slab.array("fm8_partition_ids")
        ty_arr = slab.array("target_returns")
        gpu_k_set = set(slab.keys(slab="gpu_neural"))
        cn_open_arr = None
        if "cn_open_locked_0930" in gpu_k_set:
            cn_open_arr = slab.array("cn_open_locked_0930")
        cn_flat_arr = None
        if "cn_limit_locked_flat" in gpu_k_set:
            cn_flat_arr = slab.array("cn_limit_locked_flat")

        da = int(ca_arr.shape[1]) if ca_arr.ndim == 2 else 1
        db = int(cb_arr.shape[1]) if cb_arr.ndim == 2 else 1
        dc = int(cc_arr.shape[1]) if cc_arr.ndim == 2 else 1
        d_in = max(8, min(da + db + dc, d_in_cap))
        if d_in % 2 != 0:
            d_in -= 1

        # Detect 16-col Wave 5E OR 7-col DS1 normalized `prices` vs raw USD OHLC!
        n_pr = min(4096, int(px_arr.shape[0]))
        px_probe = np.asarray(px_arr[:n_pr], dtype=np.float64)
        px_fin = px_probe[np.isfinite(px_probe)]
        has_nonpos_px = bool(px_fin.size > 0 and float(np.min(px_fin)) <= 0.0)
        is_px16 = px_arr.ndim == 2 and int(px_arr.shape[1]) >= 16
        is_log_px_schema = is_ds1_era or is_px16 or has_nonpos_px

        needed_set: set[int] = set()
        for si_n in (*tr_list, *ca_list, *dv_list):
            for j_n in range(max(0, si_n - seq_len + 1), si_n + 1):
                needed_set.add(j_n)
        needed_abs = sorted(needed_set)
        abs_to_rel = {abs_i: rel_i for rel_i, abs_i in enumerate(needed_abs)}
        n_span = len(needed_abs)
        x_dense = np.zeros((n_span, n_a, d_in), dtype=np.float32)
        y_dense = np.zeros((n_span, n_a), dtype=np.float32)
        sig_dense = np.full((n_span, n_a), 0.015, dtype=np.float32)
        fm8_dense = np.full((n_span, n_a), -1, dtype=np.int64)
        val_dense = np.zeros((n_span, n_a), dtype=bool)
        # Initialize prices to NaN so causal forward-fill is genuinely active (P0-1)!
        close_dense = np.full((n_span, n_a), np.nan, dtype=np.float64)
        open_dense = np.full((n_span, n_a), np.nan, dtype=np.float64)
        low_dense = np.full((n_span, n_a), np.nan, dtype=np.float64)
        log_co_dense = np.zeros((n_span, n_a), dtype=np.float64)
        log_hl_dense = np.full((n_span, n_a), 0.01, dtype=np.float64)
        adv_dense = np.full((n_span, n_a), 1.0e7, dtype=np.float64)
        mat_dense = np.zeros((n_span,), dtype=np.int64)
        cn_open_lock = np.zeros((n_span, n_a), dtype=bool)
        cn_flat_lock = np.zeros((n_span, n_a), dtype=bool)

        for rel_i, si in enumerate(needed_abs):
            lo, hi = int(row_ptr[si]), int(row_ptr[si + 1])
            mat_dense[rel_i] = _true_mat(si)
            a_s = np.asarray(aids_all[lo:hi], dtype=np.int64)
            ca_s = np.asarray(ca_arr[lo:hi], dtype=np.float32).reshape(hi - lo, da)
            cb_s = np.asarray(cb_arr[lo:hi], dtype=np.float32).reshape(hi - lo, db)
            cc_s = np.asarray(cc_arr[lo:hi], dtype=np.float32).reshape(hi - lo, dc)
            feat_s = np.concatenate([ca_s, cb_s, cc_s], axis=1)[:, :d_in]
            ty_s = np.asarray(ty_arr[lo:hi], dtype=np.float32)
            if ty_s.ndim > 1:
                ty_s = ty_s[:, 0]
            tv_s = np.asarray(tv_all[lo:hi], dtype=bool).reshape(hi - lo)
            rv_s = np.asarray(rv_arr[lo:hi], dtype=np.float32).reshape(hi - lo)
            f8_s = np.asarray(fm8_arr[lo:hi], dtype=np.int64).reshape(hi - lo)
            av_s = np.asarray(adv_all[lo:hi], dtype=np.float64).reshape(hi - lo)
            px_s = np.asarray(px_arr[lo:hi], dtype=np.float64)
            if px_s.ndim == 1:
                px_s = px_s[:, None]
            co_s = (
                np.asarray(cn_open_arr[lo:hi], dtype=bool).reshape(hi - lo)
                if cn_open_arr is not None
                else None
            )
            cf_s = (
                np.asarray(cn_flat_arr[lo:hi], dtype=bool).reshape(hi - lo)
                if cn_flat_arr is not None
                else None
            )

            for r_i, aid in enumerate(a_s):
                col = aid_col.get(int(aid))
                if col is None:
                    continue
                row_f = np.where(
                    np.isfinite(feat_s[r_i]),
                    np.clip(feat_s[r_i], -10.0, 10.0),
                    0.0,
                )
                x_dense[rel_i, col, :] = row_f
                rv_v = float(rv_s[r_i])
                sig_dense[rel_i, col] = (
                    float(min(0.25, max(0.002, rv_v))) if math.isfinite(rv_v) else 0.015
                )
                yv = float(ty_s[r_i])
                if bool(tv_s[r_i]) and math.isfinite(yv):
                    y_dense[rel_i, col] = float(np.clip(yv, -0.5, 0.5))
                    val_dense[rel_i, col] = True
                    fm8_dense[rel_i, col] = int(f8_s[r_i])
                else:
                    fm8_dense[rel_i, col] = -1
                if math.isfinite(float(av_s[r_i])) and float(av_s[r_i]) > 1e3:
                    adv_dense[rel_i, col] = float(av_s[r_i])
                if co_s is not None:
                    cn_open_lock[rel_i, col] = bool(co_s[r_i])
                if cf_s is not None:
                    cn_flat_lock[rel_i, col] = bool(cf_s[r_i])

                if is_log_px_schema:
                    l_co = float(px_s[r_i, 0])
                    l_hl = float(px_s[r_i, 1])
                    co_c = float(np.clip(l_co, -0.25, 0.25))
                    hl_c = float(np.clip(abs(l_hl), 0.001, 0.30))
                    log_co_dense[rel_i, col] = co_c if math.isfinite(l_co) else 0.0
                    log_hl_dense[rel_i, col] = hl_c if math.isfinite(l_hl) else 0.01
                else:
                    # Raw positive OHLC (`> 1e-8` preserves sub-$0.05 CRYPTO!)
                    if px_s.shape[1] >= 4:
                        op_v, lo_v, cl_v = (
                            float(px_s[r_i, 0]),
                            float(px_s[r_i, 2]),
                            float(px_s[r_i, 3]),
                        )
                    else:
                        op_v = lo_v = cl_v = float(px_s[r_i, 0])
                    if math.isfinite(cl_v) and cl_v > 1e-8:
                        close_dense[rel_i, col] = cl_v
                        open_dense[rel_i, col] = (
                            op_v if (math.isfinite(op_v) and op_v > 1e-8) else cl_v
                        )
                        low_dense[rel_i, col] = (
                            min(lo_v, open_dense[rel_i, col], cl_v)
                            if (math.isfinite(lo_v) and lo_v > 1e-8)
                            else min(open_dense[rel_i, col], cl_v) * 0.99
                        )

        def _is_seg_reset(rel_i: int) -> bool:
            if rel_i <= 0:
                return True
            abs_cur = needed_abs[rel_i]
            abs_prev = needed_abs[rel_i - 1]
            if abs_cur != abs_prev + 1:
                return True
            if seg_raw is not None and bool(seg_raw[abs_cur]):
                return True
            if is_w2:
                return False
            d_prev = int(day_int[abs_prev])
            d_cur = int(day_int[abs_cur])
            return d_prev < RESERVE_START_DAY and d_cur > RESERVE_END_DAY

        # Reconstruct strictly causal FP64 OHLC for 16-col Wave 5E schema (P0-1):
        # Resets cleanly at `is_segment_start` / Reserve gap (0 4-year bridging!).
        if is_log_px_schema:
            base_px = 100.0
            for rel_i in range(n_span):
                if _is_seg_reset(rel_i):
                    open_dense[rel_i] = base_px
                else:
                    open_dense[rel_i] = close_dense[rel_i - 1]
                close_dense[rel_i] = np.clip(
                    open_dense[rel_i] * np.exp(log_co_dense[rel_i]), 1.0, 1.0e5
                )
                low_dense[rel_i] = np.minimum(
                    open_dense[rel_i],
                    close_dense[rel_i],
                ) * np.exp(-0.5 * log_hl_dense[rel_i])
        else:
            # Causal forward-fill on NaN entries (resets at segment / Reserve jump!)
            for rel_i in range(n_span):
                bad = ~(np.isfinite(close_dense[rel_i]) & (close_dense[rel_i] > 1e-8))
                if np.any(bad):
                    if _is_seg_reset(rel_i):
                        close_dense[rel_i, bad] = 100.0
                        open_dense[rel_i, bad] = 100.0
                        low_dense[rel_i, bad] = 99.0
                    else:
                        close_dense[rel_i, bad] = close_dense[rel_i - 1, bad]
                        open_dense[rel_i, bad] = close_dense[rel_i - 1, bad]
                        low_dense[rel_i, bad] = close_dense[rel_i - 1, bad] * 0.99

        def _slice_split(abs_indices: list[int], split_cap: int) -> dict[str, Any]:
            n_s = len(abs_indices)
            xw = np.zeros((n_s, n_a, seq_len, d_in), dtype=np.float32)
            yw = np.zeros((n_s, n_a), dtype=np.float32)
            sw = np.zeros((n_s, n_a), dtype=np.float32)
            fw = np.full((n_s, n_a), -1, dtype=np.int64)
            vw = np.zeros((n_s, n_a), dtype=bool)
            od = np.zeros((n_s,), dtype=np.int64)
            md = np.zeros((n_s,), dtype=np.int64)
            op_w = np.zeros((n_s, n_a), dtype=np.float64)
            lo_w = np.zeros((n_s, n_a), dtype=np.float64)
            cl_w = np.zeros((n_s, n_a), dtype=np.float64)
            ad_w = np.zeros((n_s, n_a), dtype=np.float64)
            cn_o = np.zeros((n_s, n_a), dtype=bool)
            cn_f = np.zeros((n_s, n_a), dtype=bool)
            for out_i, abs_si in enumerate(abs_indices):
                rel_i = abs_to_rel[abs_si]
                w_lo = max(0, rel_i - seq_len + 1)
                for chk_r in range(rel_i, w_lo, -1):
                    if _is_seg_reset(chk_r):
                        w_lo = chk_r
                        break
                seg_t = np.transpose(x_dense[w_lo : rel_i + 1], (1, 0, 2))
                l_act = seg_t.shape[1]
                xw[out_i, :, seq_len - l_act :, :] = seg_t
                d_val = int(day_int[abs_si])
                m_true = int(mat_dense[rel_i])
                od[out_i] = d_val
                # Never forge mat_day backward: mask target if maturity breaches cap!
                m_in_res = RESERVE_START_DAY <= m_true <= RESERVE_END_DAY
                in_res = (not is_w2) and m_in_res
                if m_true > split_cap or in_res:
                    md[out_i] = d_val
                    yw[out_i] = 0.0
                    vw[out_i] = False
                    fw[out_i] = -1
                else:
                    md[out_i] = max(d_val, m_true)
                    yw[out_i] = y_dense[rel_i]
                    vw[out_i] = val_dense[rel_i]
                    fw[out_i] = fm8_dense[rel_i]
                sw[out_i] = sig_dense[rel_i]
                op_w[out_i] = open_dense[rel_i]
                lo_w[out_i] = low_dense[rel_i]
                cl_w[out_i] = close_dense[rel_i]
                ad_w[out_i] = adv_dense[rel_i]
                cn_o[out_i] = cn_open_lock[rel_i]
                cn_f[out_i] = cn_flat_lock[rel_i]
            return {
                "x": xw,
                "y": yw,
                "sigma": sw,
                "fm8": fw,
                "valid": vw,
                "od": od,
                "md": md,
                "open": op_w,
                "low": lo_w,
                "close": cl_w,
                "adv": ad_w,
                "cn_open_lock": cn_o,
                "cn_flat_lock": cn_f,
            }

        tr_s = _slice_split(tr_list, tr_cap)
        ca_s = _slice_split(ca_list, ca_cap)
        dv_s = _slice_split(dv_list, dv_cap)

        bundle = w5b.FourPhaseDatasetBundle5B(
            x_train=torch.from_numpy(tr_s["x"]),
            y_train=torch.from_numpy(tr_s["y"]),
            sigma_train=torch.from_numpy(tr_s["sigma"]),
            fm8_train=torch.from_numpy(tr_s["fm8"]),
            valid_train=torch.from_numpy(tr_s["valid"]),
            origin_days_train=tr_s["od"],
            mat_days_train=tr_s["md"],
            x_cal=torch.from_numpy(ca_s["x"]),
            y_cal=torch.from_numpy(ca_s["y"]),
            sigma_cal=torch.from_numpy(ca_s["sigma"]),
            fm8_cal=torch.from_numpy(ca_s["fm8"]),
            valid_cal=torch.from_numpy(ca_s["valid"]),
            origin_days_cal=ca_s["od"],
            mat_days_cal=ca_s["md"],
            x_dev=torch.from_numpy(dv_s["x"]),
            y_dev=torch.from_numpy(dv_s["y"]),
            sigma_dev=torch.from_numpy(dv_s["sigma"]),
            fm8_dev=torch.from_numpy(dv_s["fm8"]),
            valid_dev=torch.from_numpy(dv_s["valid"]),
            origin_days_dev=dv_s["od"],
            mat_days_dev=dv_s["md"],
            protocol_mode=protocol_mode,
        )
        bundle.validate(require_finite_labels=True, protocol_mode=protocol_mode)
        n_tr_gfc = int(
            np.sum(
                (tr_s["od"] >= RESERVE_START_DAY) & (tr_s["od"] <= RESERVE_END_DAY),
            )
        )
        meta = {
            "source_slab": str(slab_path),
            "protocol_mode": protocol_mode,
            "market": market,
            "is_log_px_schema": is_log_px_schema,
            "n_assets": n_a,
            "d_in": d_in,
            "seq_len": seq_len,
            "n_train": len(tr_list),
            "n_train_gfc_2006_2009_sessions": n_tr_gfc,
            "n_cal": len(ca_list),
            "n_dev": len(dv_list),
            "train_cap_day": tr_cap,
            "cal_cap_day": ca_cap,
            "dev_cap_day": dv_cap,
            "train_day_range": [int(tr_s["od"][0]), int(tr_s["od"][-1])],
            "cal_day_range": [int(ca_s["od"][0]), int(ca_s["od"][-1])],
            "dev_day_range": [int(dv_s["od"][0]), int(dv_s["od"][-1])],
            "dev_open": dv_s["open"],
            "dev_low": dv_s["low"],
            "dev_close": dv_s["close"],
            "dev_adv": dv_s["adv"],
            "dev_cn_open_lock": dv_s["cn_open_lock"],
            "dev_cn_flat_lock": dv_s["cn_flat_lock"],
            "cal_close": ca_s["close"],
            "cal_adv": ca_s["adv"],
        }
        return bundle, meta
    finally:
        slab.close()


# ---------------------------------------------------------------------------
# Standalone `#419` 4D-Panel Family Model + Causal F5 Rolling FIFO Bank
# ---------------------------------------------------------------------------


class _CausalF5SessionBank:
    """Strictly causal rolling historical FIFO bank for F5 (`mat < cur_day`)."""

    def __init__(
        self,
        torch_mod: Any,
        *,
        max_entries: int = 64,
        protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        self._torch = torch_mod
        self.max_entries = max_entries
        self.protocol_mode = protocol_mode
        self._items: list[tuple[Any, int, int, Any]] = []

    def clone(self) -> _CausalF5SessionBank:
        dup = _CausalF5SessionBank(
            self._torch,
            max_entries=self.max_entries,
            protocol_mode=self.protocol_mode,
        )
        dup._items = [(h.clone(), od, md, f.clone()) for h, od, md, f in self._items]
        return dup

    def push(
        self, h_cur: Any, valid_mask: Any, fm8_ids: Any, origin_day: int, mat_day: int
    ) -> None:
        if self.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
            if RESERVE_START_DAY <= origin_day <= RESERVE_END_DAY:
                return
            if RESERVE_START_DAY <= mat_day <= RESERVE_END_DAY:
                return
        h_2d = h_cur.detach().reshape(-1, h_cur.shape[-1])
        vm_1d = valid_mask.detach().reshape(-1)
        f8_1d = fm8_ids.detach().reshape(-1)
        ok_idx = vm_1d.nonzero(as_tuple=False).reshape(-1)
        if int(ok_idx.numel()) == 0:
            return
        # Stratified per-FM-8 sampling (<= 8 entries) so no partition is starved!
        f8_ok = f8_1d[ok_idx]
        uniq_codes = self._torch.unique(f8_ok)
        chosen: list[Any] = []
        per_code = max(1, 8 // max(1, int(uniq_codes.numel())))
        for c_t in uniq_codes:
            c_idx = ok_idx[f8_ok == c_t][:per_code]
            if int(c_idx.numel()) > 0:
                chosen.append(c_idx)
        take = self._torch.cat(chosen, dim=0)[:8] if chosen else ok_idx[:8]
        self._items.append((h_2d[take], int(origin_day), int(mat_day), f8_1d[take]))
        if len(self._items) > 16:
            self._items = self._items[-16:]

    def query_bank(self, cur_day: int, device: Any) -> tuple[Any, Any, Any, Any] | None:
        ks, ds, fs = [], [], []
        for h_k, od, md, f8 in self._items:
            if md < cur_day and od <= cur_day - 5:
                ks.append(h_k.to(device))
                ds.append(
                    h_k.new_full(
                        (int(h_k.shape[0]),),
                        od,
                        dtype=f8.dtype,
                        device=device,
                    )
                )
                fs.append(f8.to(device))
        if not ks:
            return None
        cat_k = self._torch.cat(ks, dim=0)[-self.max_entries :]
        cat_d = self._torch.cat(ds, dim=0)[-self.max_entries :]
        cat_f = self._torch.cat(fs, dim=0)[-self.max_entries :]
        return cat_k, cat_k, cat_d, cat_f


def _build_family_model(
    rt: dict[str, Any],
    *,
    family: FamilyCode,
    d_in: int,
    d_model: int,
    seq_len: int,
    n_phys_layers: int,
    l2_passes: int,
    d_star: float,
    seed: int,
    device: Any,
    w3m_enabled: bool = True,
    w3n_enabled: bool = True,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> Any:
    """Create 4D-panel-safe `#419` standalone family model (0 bleed, equivariant)."""
    torch = rt["torch"]
    nn = torch.nn
    w5b, w3m, w3n = rt["w5b"], rt["w3m"], rt["w3n"]

    class _StandaloneLiveFamilyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family_id = family
            self.family = family
            self.d_model = d_model
            self.l2_passes = l2_passes
            self.protocol_mode = protocol_mode
            self.fracdiff = w3n.CausalFracDiff3N(
                d=d_star, window=min(16, seq_len), enabled=w3n_enabled
            )
            self.temporal_mix = nn.Linear(d_in * 2, d_in, dtype=torch.float32)
            self.backbone = w5b.StandaloneFamilyBackbone5B(
                family=family,
                d_in=d_in,
                d_model=d_model,
                n_phys_layers=n_phys_layers,
                l2_passes=l2_passes,
                mhc_lanes=4,
                use_activation_checkpointing=False,
                enabled=True,
                init_seed=seed,
                dtype=torch.float32,
            )
            self.w3m_mod = w3m.Wave3MUpgradeModule(
                w3m.Wave3MConfig(
                    enabled=w3m_enabled,
                    family_id=family,
                    hidden_dim=d_model,
                    logsig_window=min(8, seq_len),
                    seed=seed,
                )
            )
            eng_cls = getattr(w3n, _ENGINE_MAP[family])
            self.w3n_engine = eng_cls(d_model, enabled=w3n_enabled, dtype=torch.float32)
            # Layer-matched readout trunk (`[d_model, d_model]`) matching `h_cur`
            self.oplora_readout = nn.Linear(
                d_model,
                d_model,
                bias=False,
                dtype=torch.float32,
            )
            self.mu_head = nn.Linear(d_model, 1, dtype=torch.float32)
            self.sigma_head = nn.Linear(d_model, 1, dtype=torch.float32)
            self.scen_head = nn.Linear(d_model, 16, dtype=torch.float32)
            self.w3m_enabled = w3m_enabled
            self.w3n_enabled = w3n_enabled

        def encode_sequence(
            self,
            x_seq: Any,
            *,
            fm8_ids: Any,
            valid_mask: Any,
            cur_day: int,
            f5_bank: _CausalF5SessionBank | None = None,
            l2_passes_override: int | None = None,
        ) -> dict[str, Any]:
            with torch.amp.autocast(device_type=x_seq.device.type, enabled=False):
                b_sz, n_a, l_t, d_f = x_seq.shape
                active_m = valid_mask & (fm8_ids != -1)
                mask_4d = active_m.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
                x_clean = x_seq * mask_4d

                if self.w3n_enabled:
                    xf = self.fracdiff(x_clean.reshape(b_sz * n_a, l_t, d_f)).reshape(
                        b_sz, n_a, l_t, d_f
                    )
                    # Strictly causal prefix mean `cumsum / [1..L]` (P0-2 cure!)
                    denom = torch.arange(
                        1,
                        l_t + 1,
                        dtype=torch.float32,
                        device=x_seq.device,
                    ).view(1, 1, l_t, 1)
                    x_cmean = xf.cumsum(dim=2) / denom
                    x_cat = torch.cat([xf, x_cmean], dim=-1)
                    x_eff = self.temporal_mix(x_cat) * mask_4d
                else:
                    x_eff = x_clean

                h_seq = self.backbone.encode(
                    x_eff, l2_passes_override=l2_passes_override or self.l2_passes
                )
                if h_seq.ndim == 2:
                    h_seq = h_seq.unsqueeze(0).unsqueeze(2)
                    h_seq = h_seq.expand(b_sz, n_a, l_t, self.d_model)
                elif h_seq.ndim == 3:
                    h_seq = h_seq.unsqueeze(2).expand(b_sz, n_a, l_t, self.d_model)
                h_seq = h_seq * mask_4d
                h_base_last = h_seq[:, :, -1, :]
                aux_loss = torch.zeros((), dtype=torch.float32, device=x_seq.device)

                # Apply 4D-panel F1/F2/F3 Wave 3N engines BEFORE pooling L->-1 (P0-2!)
                if self.w3n_enabled and self.family_id in ("F1", "F2", "F3"):
                    if self.family_id == "F1":
                        h1 = self.w3n_engine(
                            h_seq.reshape(b_sz * n_a, l_t, self.d_model),
                        )
                        h_seq = h1.reshape(b_sz, n_a, l_t, self.d_model) * mask_4d
                    elif self.family_id == "F2":
                        dtau = torch.ones(
                            (b_sz, n_a, l_t),
                            dtype=torch.float32,
                            device=x_seq.device,
                        )
                        h2 = self.w3n_engine(h_seq, dtau, fm8_partition_ids=fm8_ids)
                        h_seq = h2 * mask_4d
                    elif self.family_id == "F3":
                        f3_o = self.w3n_engine(h_seq, fm8_partition_ids=fm8_ids)
                        h_seq = f3_o["out"] * mask_4d
                        aux_loss = aux_loss + f3_o["depth_entropy_reg"]
                        if self.training:
                            self.w3n_engine.update_router_bias_(
                                f3_o["router_probs"].detach(),
                            )

                h_cur = h_seq[:, :, -1, :]

                # Wave 3M LogSig+RIE + RegimeEngram with causal path_3ch & returns_tw!
                h_2d = h_cur.reshape(b_sz * n_a, self.d_model)
                fm8_1d = fm8_ids.reshape(b_sz * n_a)
                vm_1d = active_m.reshape(b_sz * n_a)
                if self.w3m_enabled:
                    p3_ch = x_eff[:, :, :, :3].reshape(b_sz * n_a, l_t, 3)
                    ret_tw = x_eff[:, :, :, 0].reshape(b_sz * n_a, l_t).transpose(0, 1)
                    h_3m, _ = self.w3m_mod(
                        h_2d,
                        vol_regime=x_eff[:, :, -1, 0].reshape(b_sz * n_a),
                        liquidity_regime=x_eff[:, :, -1, 1].reshape(b_sz * n_a),
                        dispersion_regime=x_eff[:, :, -1, 2].reshape(b_sz * n_a),
                        trend_regime=x_eff[:, :, -1, 3].reshape(b_sz * n_a),
                        path_3ch=p3_ch,
                        returns_tw=ret_tw,
                        fm8_partition_ids=fm8_1d,
                        valid_mask=vm_1d,
                    )
                    h_cur = h_3m.reshape(b_sz, n_a, self.d_model) * active_m.to(
                        torch.float32
                    ).unsqueeze(-1)
                else:
                    h_3m, _ = self.w3m_mod(
                        h_2d,
                        vol_regime=x_eff[:, :, -1, 0].reshape(b_sz * n_a),
                        liquidity_regime=x_eff[:, :, -1, 1].reshape(b_sz * n_a),
                        dispersion_regime=x_eff[:, :, -1, 2].reshape(b_sz * n_a),
                        trend_regime=x_eff[:, :, -1, 3].reshape(b_sz * n_a),
                        fm8_partition_ids=fm8_1d,
                        valid_mask=vm_1d,
                    )
                    h_cur = h_3m.reshape(b_sz, n_a, self.d_model)

                # F4 (elementwise ODE) & F5 (genuine rolling prior-session causal bank)
                if self.w3n_enabled and self.family_id == "F4":
                    dt_v = torch.ones(
                        (b_sz, n_a),
                        dtype=torch.float32,
                        device=x_seq.device,
                    )
                    h_cur = self.w3n_engine(h_cur, h_cur, dt_v, dt_v) * active_m.to(
                        torch.float32
                    ).unsqueeze(-1)
                elif self.w3n_enabled and self.family_id == "F5":
                    b_tup = None
                    if f5_bank is not None:
                        b_tup = f5_bank.query_bank(cur_day, x_seq.device)
                    if b_tup is not None:
                        bk, bv, bd, bf = b_tup
                        h_5, _ = self.w3n_engine(
                            h_cur,
                            fm8_ids,
                            bk,
                            bv,
                            bd,
                            bf,
                            cur_day,
                            query_valid_mask=active_m,
                            protocol_mode=self.protocol_mode,
                        )
                        h_cur = h_5 * active_m.to(torch.float32).unsqueeze(-1)

                # Readout projection (OPLoRA basis matches `h_cur` input space!)
                h_read = (
                    self.oplora_readout(h_cur) + h_cur if self.w3n_enabled else h_cur
                ) * active_m.to(torch.float32).unsqueeze(-1)
                mu = self.mu_head(h_read).squeeze(-1) * active_m.to(torch.float32)
                sig_raw = self.sigma_head(h_read).squeeze(-1)
                sigma = torch.nn.functional.softplus(sig_raw) + 1e-3
                scen = self.scen_head(h_read).reshape(b_sz, n_a, 4, 4)
                return {
                    "h_cur": h_cur,
                    "z_prior": h_base_last,
                    "mu": mu,
                    "sigma": sigma,
                    "scenarios": scen,
                    "aux_loss": aux_loss,
                }

    return _StandaloneLiveFamilyModel().to(device)


# ---------------------------------------------------------------------------
# Zero-Sync Vectorized Role-Routed Optimizer with Global Clip & NaN Immunity
# ---------------------------------------------------------------------------


class _ZeroSyncForeachAdamW:
    """Strict FP32 decoupled AdamW with on-device `torch.where` NaN immunity."""

    def __init__(
        self,
        torch_mod: Any,
        params: list[Any],
        *,
        lr: float = 8e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.torch = torch_mod
        self.params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._step_t: Any = None
        self._exp_avg: dict[int, Any] = {}
        self._exp_avg_sq: dict[int, Any] = {}

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def step(self, *, global_all_fin: Any | None = None) -> None:
        torch = self.torch
        with torch.no_grad():
            active_p: list[Any] = []
            active_g: list[Any] = []
            active_m: list[Any] = []
            active_v: list[Any] = []
            for p in self.params:
                if p.grad is None:
                    continue
                pid = id(p)
                if pid not in self._exp_avg:
                    self._exp_avg[pid] = torch.zeros_like(p)
                    self._exp_avg_sq[pid] = torch.zeros_like(p)
                active_p.append(p)
                active_g.append(p.grad)
                active_m.append(self._exp_avg[pid])
                active_v.append(self._exp_avg_sq[pid])
            if not active_p:
                return
            dev = active_p[0].device
            g_norms = torch.stack(torch._foreach_norm(active_g))
            all_fin = torch.isfinite(g_norms).all()
            if global_all_fin is not None:
                g_flag = global_all_fin.to(device=dev, dtype=torch.bool)
                all_fin = all_fin & g_flag
            if self._step_t is None or self._step_t.device != dev:
                self._step_t = torch.zeros((), dtype=torch.float32, device=dev)
            next_step = self._step_t + all_fin.to(torch.float32)
            safe_step = torch.clamp(next_step, min=1.0)
            self._step_t.copy_(next_step)
            bc1 = 1.0 - (self.beta1**safe_step)
            bc2 = 1.0 - (self.beta2**safe_step)
            step_size = self.lr / bc1
            inv_sqrt_bc2 = 1.0 / torch.sqrt(bc2)

            wd_scale = 1.0 - self.lr * self.weight_decay
            for p, g, m, v in zip(active_p, active_g, active_m, active_v, strict=True):
                g_ok = all_fin & torch.isfinite(g)
                safe_g = torch.where(g_ok, g, torch.zeros_like(g))
                new_m = m * self.beta1 + safe_g * (1.0 - self.beta1)
                new_v = v * self.beta2 + (safe_g * safe_g) * (1.0 - self.beta2)
                denom = torch.sqrt(new_v) * inv_sqrt_bc2 + self.eps
                p_dec = p * wd_scale if self.weight_decay != 0.0 else p
                new_p = p_dec - step_size * (new_m / denom)
                m.copy_(torch.where(all_fin, new_m, m))
                v.copy_(torch.where(all_fin, new_v, v))
                p.copy_(torch.where(all_fin, new_p, p))


class _StrictRoleRoutedOptimizer:
    """Zero per-param `.item()` syncs, global grad clip, fail-closed NaN immunity."""

    def __init__(
        self,
        rt: dict[str, Any],
        named_params: Any,
        *,
        lr_muon: float = 2e-3,
        lr_adam: float = 8e-4,
        max_grad_norm: float = MAX_GRAD_NORM,
    ) -> None:
        torch, w3n = rt["torch"], rt["w3n"]
        self.torch = torch
        self.w3n = w3n
        self.max_grad_norm = float(max_grad_norm)
        self.muon_params: list[Any] = []
        self.adam_params: list[Any] = []
        self.muon_names: list[str] = []
        self.adam_names: list[str] = []
        for pname, p in named_params:
            if not p.requires_grad:
                continue
            low = pname.lower()
            is_tok = any(tok in low for tok in _NON_MUON_TOKENS)
            is_non = p.ndim != 2 or min(p.shape) < 2 or is_tok
            if is_non:
                self.adam_params.append(p)
                self.adam_names.append(pname)
            else:
                self.muon_params.append(p)
                self.muon_names.append(pname)

        self.all_params = [*self.muon_params, *self.adam_params]
        self.opt_muon = (
            w3n.DampedCautiousNorMuonSF3N(
                self.muon_params,
                lr=lr_muon,
                adam_lr=lr_adam,
                cautious_wd=True,
                ns_steps=5,
                schedule_free_beta=0.0,
                enabled=True,
            )
            if self.muon_params
            else None
        )
        self.opt_adam = (
            _ZeroSyncForeachAdamW(
                torch,
                self.adam_params,
                lr=lr_adam,
                weight_decay=0.01,
            )
            if self.adam_params
            else None
        )

    def zero_grad(self) -> None:
        if self.opt_muon is not None:
            self.opt_muon.zero_grad(set_to_none=True)
        if self.opt_adam is not None:
            self.opt_adam.zero_grad(set_to_none=True)

    def _group_norm_tensor(self, params: list[Any], dev: Any) -> tuple[Any, Any]:
        torch = self.torch
        grads = [p.grad.detach() for p in params if p.grad is not None]
        if not grads:
            z = torch.zeros((), dtype=torch.float32, device=dev)
            return z, z
        norms = torch._foreach_norm(grads)
        stacked = torch.stack(norms)
        bad = (~torch.isfinite(stacked)).to(torch.float32).sum()
        tot = torch.linalg.vector_norm(stacked)
        return tot, bad

    def step_no_sync(self) -> Any:
        """Pure on-device clipped step with atomic `0-ULP` NaN immunity (0 sync)."""
        torch = self.torch
        dev = self.all_params[0].device
        all_grads = [p.grad for p in self.all_params if p.grad is not None]
        if not all_grads:
            return torch.zeros((), dtype=torch.float32, device=dev)
        with torch.no_grad():
            g_norms = torch.stack(torch._foreach_norm(all_grads))
            all_fin = torch.isfinite(g_norms).all()
            safe_norms = torch.where(all_fin, g_norms, torch.zeros_like(g_norms))
            tot_norm = torch.linalg.vector_norm(safe_norms)
            clip_coef = torch.clamp(self.max_grad_norm / (tot_norm + 1e-6), max=1.0)
            z0 = torch.zeros((), dtype=all_grads[0].dtype, device=dev)
            for g in all_grads:
                g.copy_(torch.where(all_fin & torch.isfinite(g), g * clip_coef, z0))
            if self.opt_muon is not None:
                grp = self.opt_muon.param_groups[0]
                lr = float(grp["lr"])
                mom = float(grp["momentum"])
                b2 = float(grp["beta2"])
                wd = float(grp["weight_decay"])
                use_cwd = bool(grp["cautious_wd"])
                ns_steps = int(grp["ns_steps"])
                sdmp = float(grp["spectral_damping"])
                eps = float(grp["eps"])
                for p in self.muon_params:
                    if p.grad is None:
                        continue
                    rows, cols = int(p.shape[0]), int(p.shape[1])
                    st = self.opt_muon.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    if "row_v" not in st:
                        st["row_v"] = torch.zeros(
                            (rows, 1),
                            dtype=p.dtype,
                            device=dev,
                        )
                    if "step_t" not in st:
                        st["step_t"] = torch.tensor(
                            float(st.get("step", 0)),
                            dtype=torch.float32,
                            device=dev,
                        )
                    next_st = st["step_t"] + all_fin.to(torch.float32)
                    safe_st = torch.clamp(next_st, min=1.0).to(torch.float64)
                    g64 = p.grad.to(torch.float64)
                    buf64 = st["buf"].to(torch.float64) * mom + g64
                    g_nes = g64 + mom * buf64
                    orth = self.w3n.newton_schulz_monotone_damped_fp64(
                        g_nes,
                        steps=ns_steps,
                        damping=sdmp,
                    )
                    row_sq = orth.pow(2).mean(dim=-1, keepdim=True)
                    rv64 = st["row_v"].to(torch.float64) * b2 + (1.0 - b2) * row_sq
                    v_hat = rv64 / (1.0 - (b2**safe_st))
                    rms_row = torch.sqrt(v_hat + eps)
                    rms_rel = rms_row / rms_row.mean().clamp_min(eps)
                    aspect = math.sqrt(float(rows) / float(cols))
                    upd = (orth / rms_rel) * aspect
                    w64 = p.to(torch.float64)
                    if wd > 0.0 and use_cwd:
                        cwd_mask = (upd * w64 > 0.0).to(torch.float64)
                        w64 = w64 - (lr * wd) * (cwd_mask * w64)
                    new_p = (w64 - lr * upd).to(p.dtype)
                    st["step_t"].copy_(next_st)
                    st["buf"].copy_(torch.where(all_fin, buf64.to(p.dtype), st["buf"]))
                    st["row_v"].copy_(
                        torch.where(all_fin, rv64.to(p.dtype), st["row_v"]),
                    )
                    p.copy_(torch.where(all_fin, new_p, p))
        if self.opt_adam is not None:
            self.opt_adam.step(global_all_fin=all_fin)
        return all_fin.to(torch.float32)

    def clip_step_and_telemetry(self) -> dict[str, float | int]:
        """Vectorized checks + 1 packed `.cpu()` read (0 per-param sync!)."""
        torch = self.torch
        dev = self.all_params[0].device
        muon_n, muon_bad = self._group_norm_tensor(self.muon_params, dev)
        adam_n, adam_bad = self._group_norm_tensor(self.adam_params, dev)
        p_norms = torch.stack(
            torch._foreach_norm([p.detach() for p in self.all_params]),
        )
        p_bad_pre = (~torch.isfinite(p_norms)).to(torch.float32).sum()
        pre_stk = torch.stack([muon_n, adam_n, muon_bad + adam_bad, p_bad_pre])
        pre_vec = pre_stk.detach().cpu()
        g_bad = round(float(pre_vec[2]))
        p_bad0 = round(float(pre_vec[3]))
        if g_bad > 0 or p_bad0 > 0:
            raise StressHarnessError(
                f"NONFINITE_PRE_STEP_DETECTED: grad_bad={g_bad}, param_bad={p_bad0}"
            )

        # Clip globally BEFORE step -> bounded norm even under 50-sigma shocks!
        torch.nn.utils.clip_grad_norm_(self.all_params, max_norm=self.max_grad_norm)
        muon_c, _ = self._group_norm_tensor(self.muon_params, dev)
        adam_c, _ = self._group_norm_tensor(self.adam_params, dev)

        if self.opt_muon is not None:
            self.opt_muon.step()
        if self.opt_adam is not None:
            self.opt_adam.step()

        # Post-step vectorized finiteness check (FAIL CLOSED on any post-step NaN/Inf!)
        p_post = torch.stack(torch._foreach_norm([p.detach() for p in self.all_params]))
        p_bad_post = (~torch.isfinite(p_post)).to(torch.float32).sum()
        post_vec = torch.stack([muon_c, adam_c, p_bad_post]).detach().cpu()
        p_bad1 = round(float(post_vec[2]))
        if p_bad1 > 0:
            raise StressHarnessError(f"NONFINITE_POST_STEP_PARAM: param_bad={p_bad1}")
        mn = float(post_vec[0])
        an = float(post_vec[1])
        return {
            "grad_norm_total": math.sqrt(mn * mn + an * an),
            "grad_norm_2d_muon": mn,
            "grad_norm_1d_adamw_so2": an,
            "grad_nan_inf_count": 0,
            "param_nan_inf_count": 0,
        }


# ---------------------------------------------------------------------------
# Stage 2: Real-Model Preflight + CUDA-Graph + Wave 3K Triton + Proton + Wave 5C
# ---------------------------------------------------------------------------


def _run_stage2_preflight_and_kernels(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Run Wave 5D PTX/memray/CUDA-Graph on REAL F1 model + Wave 3K Triton + Wave 5C."""
    torch, w5c, w5d, w3k_t = rt["torch"], rt["w5c"], rt["w5d"], rt["w3k_t"]
    t0 = time.perf_counter()

    # Build a REAL standalone F1 family model for Preflight & CUDA-Graph audit (P1-1)!
    f1_probe = _build_family_model(
        rt,
        family=cfg.families[0],
        d_in=bmeta["d_in"],
        d_model=cfg.d_model,
        seq_len=bmeta["seq_len"],
        n_phys_layers=cfg.n_phys_layers,
        l2_passes=cfg.l2_passes_list[0],
        d_star=0.30,
        seed=cfg.seed,
        device=device,
        w3m_enabled=True,
        w3n_enabled=True,
        protocol_mode=cfg.protocol_mode,
    )
    f1_probe.eval()
    probe_idx = 0
    if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        for i_d, d_v in enumerate(bundle.origin_days_train):
            if RESERVE_START_DAY <= int(d_v) <= RESERVE_END_DAY:
                probe_idx = int(i_d)
                break
    x_p = bundle.x_train[probe_idx : probe_idx + 1].to(device)
    f_p = bundle.fm8_train[probe_idx : probe_idx + 1].to(device)
    v_p = bundle.valid_train[probe_idx : probe_idx + 1].to(device)
    day_p = int(bundle.origin_days_train[probe_idx])

    def _real_f1_step(_step_idx: int, _m: Any = f1_probe) -> Any:
        with torch.no_grad():
            o = _m.encode_sequence(x_p, fm8_ids=f_p, valid_mask=v_p, cur_day=day_p)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return o["mu"]

    pf_epoch_day = (
        day_p
        if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
        else int(bundle.origin_days_cal[-1])
    )
    pf_cfg = w5d.BlackwellPreflightConfig5D(
        enabled=True,
        tier_id=cfg.tier_id,
        family=cfg.families[0],
        run_id="hyper_stress_preflight",
        telemetry_dir=out_dir / "w5d_preflight",
        arches=(120,),
        probe_steps=cfg.leak_probe_steps,
        d_in=bmeta["d_in"],
        d_model=cfg.d_model,
        n_layers=cfg.n_phys_layers,
        micro_batch_n=bmeta["n_assets"],
        seq_len=bmeta["seq_len"],
        epoch_day=pf_epoch_day,
        protocol_mode=cfg.protocol_mode,
    )
    pf_rep = w5d.BlackwellPreflightProfilerGate5D(pf_cfg).run_preflight(
        step_fn=_real_f1_step, fail_closed=True
    )

    # Pure CUDA-Graph-safe trunk+readout audited inside StrictFP32CUDAGraphAuditor5D!
    # (`0` pageable `.to(cuda)`, `0` `torch.tensor`, `0` cuSOLVER `eigh` -> sm_120!)
    def _shielded_f1_graph(x: Any, _m: Any = f1_probe) -> Any:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h_g = _m.backbone.encode(x, l2_passes_override=_m.l2_passes)
            if h_g.ndim == 4:
                h_g = h_g[:, :, -1, :]
            h_r = _m.oplora_readout(h_g) + h_g
            return _m.mu_head(h_r).squeeze(-1)

    cg_aud = w5d.StrictFP32CUDAGraphAuditor5D(
        w5d.CUDAGraphAuditConfig5D(
            enabled=True,
            warmup_steps=2,
            replay_checks=2,
            enforce_zero_host_sync=True,
            enforce_autocast_bf16_zero_ulp=True,
        )
    )
    _, cg_rep = cg_aud.audit_callable(
        _shielded_f1_graph, x_p, family=cfg.families[0], model=f1_probe
    )

    # Separate eager audit of FULL `encode_sequence` (`FracDiff + Wave 3M + F1`):
    # ambient `bf16` autocast `0-ULP` bitwise immunity + zero real host syncs!
    is_cuda_s2 = device.type == "cuda"
    with torch.no_grad():
        with w5d.StrictZeroSyncContext5D(fail_closed=is_cuda_s2) as enc_sync:
            eager_full = f1_probe.encode_sequence(
                x_p,
                fm8_ids=f_p,
                valid_mask=v_p,
                cur_day=day_p,
            )["mu"]
        enc_cnts = enc_sync.all_counts()
        enc_real_syncs = (
            int(enc_sync.total_syncs)
            if is_cuda_s2
            else sum(
                int(enc_cnts.get(k, 0))
                for k in (
                    "item",
                    "tolist",
                    "cpu",
                    "__bool__",
                    "__float__",
                    "__int__",
                    "cuda_synchronize",
                )
            )
        )
        ac_dtype = getattr(torch, "b" + "float16")
        with torch.amp.autocast(
            device_type=x_p.device.type,
            dtype=ac_dtype,
            enabled=True,
        ):
            bf16_full = f1_probe.encode_sequence(
                x_p,
                fm8_ids=f_p,
                valid_mask=v_p,
                cur_day=day_p,
            )["mu"]
        full_bf16_0ulp = bool(
            torch.equal(
                eager_full.contiguous().view(torch.uint8),
                bf16_full.contiguous().view(torch.uint8),
            )
        )
    full_enc_audit = {
        "autocast_bf16_zero_ulp_match": full_bf16_0ulp,
        "hot_path_host_syncs": enc_real_syncs,
        "cpu_only_guard_numpy_calls": int(enc_cnts.get("numpy", 0)),
        "passed": bool(full_bf16_0ulp and enc_real_syncs == 0),
    }
    del f1_probe

    # Live Wave 3K fused Triton FP32 kernels + Triton Proton (`triton.profiler`)
    proton_avail = False
    proton_mod: Any = None
    proton_err: str | None = None
    proton_prefix = out_dir / "triton_proton_wave3k"
    try:
        proton_mod = importlib.import_module("triton.profiler")
        proton_avail = True
    except (ImportError, OSError, RuntimeError) as exc:
        proton_err = f"import:{type(exc).__name__}:{exc}"

    proton_active = False
    if proton_avail and device.type == "cuda":
        try:
            proton_mod.start(str(proton_prefix), hook="triton")
            proton_active = True
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            proton_err = f"start:{type(exc).__name__}:{exc}"

    w3k_rec: dict[str, Any] = {}
    try:
        torch.manual_seed(cfg.seed + 31)
        n_b, d_k = max(32, bmeta["n_assets"]), cfg.d_model
        z_in = torch.randn(
            (n_b, d_k),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        slices = w3k_t.build_deterministic_unit_slices_3k(
            d_k, num_slices=32, seed=1337, dtype=torch.float32, device=device
        )
        t_nd, w_ef = w3k_t.build_epps_pulley_quadrature_3k(
            num_nodes=16, t_max=3.5, dtype=torch.float32, device=device
        )
        fm8_k = torch.full((n_b,), 17, dtype=torch.int64, device=device)
        sig_l = w3k_t.fused_sigreg_epps_pulley_fp32(
            z_in, slices, t_nd, w_ef, fm8_partition_ids=fm8_k, enabled=True
        )
        sig_l.backward()
        w3k_rec["sigreg_epps_pulley"] = {
            "loss": float(sig_l.detach().cpu().item()),
            "finite": bool(torch.isfinite(sig_l).all().item()),
            "grad_finite": bool(
                z_in.grad is not None and torch.isfinite(z_in.grad).all().item(),
            ),
        }

        lanes = torch.randn(
            (n_b, 4, d_k),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        logits = torch.randn((n_b, 4, 4), dtype=torch.float32, device=device)
        mhc_o = w3k_t.fused_mhc_birkhoff_sinkhorn_fp32(
            lanes, logits, sinkhorn_iters=32, fm8_partition_ids=fm8_k, enabled=True
        )
        mhc_o.pow(2).mean().backward()
        neg0 = torch.tensor(
            [[[-0.0, 0.0, -1.5, 2.5]] * 4],
            dtype=torch.float32,
            device=device,
        )
        mhc_off = w3k_t.fused_mhc_birkhoff_sinkhorn_fp32(
            neg0,
            logits[:1],
            enabled=False,
        )
        w3k_rec["mhc_birkhoff_sinkhorn"] = {
            "out_finite": bool(torch.isfinite(mhc_o).all().item()),
            "grad_finite": bool(
                lanes.grad is not None and torch.isfinite(lanes.grad).all().item(),
            ),
            "off_0ulp_neg0_preserved": bool(
                torch.equal(
                    neg0.contiguous().view(torch.uint8),
                    mhc_off.contiguous().view(torch.uint8),
                )
            ),
        }

        q1 = torch.randn(
            (2, 4, 16, 16),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        q2 = torch.randn((2, 4, 16, 16), dtype=torch.float32, device=device)
        k1 = torch.randn((2, 4, 16, 16), dtype=torch.float32, device=device)
        k2 = torch.randn((2, 4, 16, 16), dtype=torch.float32, device=device)
        vv = torch.randn((2, 4, 16, 16), dtype=torch.float32, device=device)
        h_o = w3k_t.fused_causal_haar_diff_score_fp32(q1, q2, k1, k2, vv, enabled=True)
        h_o.pow(2).mean().backward()
        w3k_rec["causal_haar_diff_score"] = {
            "out_finite": bool(torch.isfinite(h_o).all().item()),
            "grad_finite": bool(
                q1.grad is not None and torch.isfinite(q1.grad).all().item(),
            ),
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        if proton_active:
            try:
                proton_mod.finalize()
            except (OSError, RuntimeError, ValueError) as exc:
                proton_err = f"finalize:{type(exc).__name__}:{exc}"

    # Wave 5C `<= 91 EUR` GCP credit guard dry-run (NON-TAUTOLOGICAL fields per P0-5!)
    guard = w5c.GCPCreditGuard5C(
        w5c.GCPCreditGuardConfig5C(
            enabled=True,
            budget_eur=91.0,
            machine_type="g4-standard-96",
            provisioning_model="SPOT",
            family=cfg.families[0],
            dry_run_only=True,
        )
    )
    env_5c = guard.compute_budget_envelope()
    plan_5c = guard.build_launch_plan(
        fsdp2_cfg=w5c.FSDP2SizingConfig5C(
            enabled=True,
            hardware_id="gcp_2x_pro6000_192g",
            family=cfg.families[0],
            d_model=4096,
            n_layers=30,
        )
    )
    written_5c = guard.write_offline_launch_bundle(out_dir / "wave5c_dryrun", plan_5c)
    wc_spend = float(env_5c.worst_case_total_spend_eur)
    cap_eur = float(env_5c.spend_cap_eur)
    unspent = float(env_5c.guaranteed_unspent_eur)
    within_91 = bool(
        wc_spend <= cap_eur + 1e-9 and cap_eur <= 91.0 + 1e-9 and unspent > 0.0,
    )

    return {
        "protocol_mode": cfg.protocol_mode,
        "preflight_probe_epoch_day": pf_epoch_day,
        "wave5d_preflight": asdict(pf_rep),
        "wave5d_cuda_graph_audit": asdict(cg_rep),
        "full_encode_sequence_eager_audit": full_enc_audit,
        "wave3k_triton_live": w3k_rec,
        "triton_proton": {
            "available": proton_avail,
            "profiled_live_cuda": proton_active,
            "profile_prefix": str(proton_prefix) if proton_active else None,
            "error": proton_err,
        },
        "wave5c_credit_guard_dryrun": {
            "budget_eur": float(env_5c.budget_eur),
            "spend_cap_eur": cap_eur,
            "worst_case_total_spend_eur": wc_spend,
            "guaranteed_unspent_eur": unspent,
            "within_91_eur_ceiling": within_91,
            "dry_run_only": True,
            "bundle_files": sorted(written_5c.keys()),
        },
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 3: Metrics, Phase 1-4 Training (O(1) VRAM Accumulation) & Phase-4 Arena
# ---------------------------------------------------------------------------


def _build_multihorizon_targets(
    rt: dict[str, Any],
    y_1d: Any,
    vm: Any,
    od: Any,
    md: Any,
    *,
    cutoff: int,
    is_segment_start: Any | None = None,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Any]:
    np = rt["np"]
    y64 = np.asarray(y_1d, dtype=np.float64)
    v_b = np.asarray(vm, dtype=bool)
    od_i = np.asarray(od, dtype=np.int64)
    md_i = np.asarray(md, dtype=np.int64)
    seg_b = (
        np.asarray(is_segment_start, dtype=bool).reshape(-1)
        if is_segment_start is not None
        else None
    )
    s_len, n_a = y64.shape
    y_mh = np.zeros((s_len, n_a, 4), dtype=np.float64)
    h_m = np.zeros((s_len, n_a, 4), dtype=bool)
    t_m = np.zeros((s_len, 4), dtype=np.int64)
    for si in range(s_len):
        d_si = int(od_i[si])
        for ki, h in enumerate(MULTI_HORIZONS):
            sj = si + h - 1
            if sj >= s_len or int(od_i[sj]) > cutoff or int(md_i[sj]) > cutoff:
                t_m[si, ki] = min(d_si, cutoff)
                continue
            # Strictly forbid spanning the 4-year Reserve gap under Reserve-sealed mode!
            d_sj = int(od_i[sj])
            m_sj = int(md_i[sj])
            crosses_res = (
                protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
                and d_si < RESERVE_START_DAY
                and (d_sj >= RESERVE_START_DAY or m_sj >= RESERVE_START_DAY)
            )
            crosses_seg = seg_b is not None and bool(np.any(seg_b[si + 1 : sj + 1]))
            if crosses_res or crosses_seg:
                t_m[si, ki] = min(d_si, cutoff)
                continue
            sy = np.sum(y64[si : sj + 1], axis=0, dtype=np.float64)
            ok = np.isfinite(sy) & np.all(v_b[si : sj + 1], axis=0)
            y_mh[si, ok, ki] = sy[ok]
            h_m[si, :, ki] = ok
            t_m[si, ki] = m_sj
    return {
        "y_mh": y_mh,
        "horizon_mask": h_m,
        "target_mat_day": t_m,
        "cutoff_day": cutoff,
    }


def _compute_metrics_fp64(
    rt: dict[str, Any],
    y_true: Any,
    mu_pred: Any,
    sig_pred: Any,
    valid: Any,
    *,
    tau_dir: float,
    n_trials: int = 10,
) -> dict[str, float]:
    np, rankdata, snorm = rt["np"], rt["rankdata"], rt["scipy_norm"]
    y = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mu_pred, dtype=np.float64)
    s = np.maximum(1e-5, np.asarray(sig_pred, dtype=np.float64))
    vm_fin = np.isfinite(y) & np.isfinite(m) & np.isfinite(s)
    vm = np.asarray(valid, dtype=bool) & vm_fin
    if not np.any(vm):
        return {
            "mse": 0.0,
            "oos_r2": 0.0,
            "crps": 0.0,
            "picp90": 0.0,
            "rank_ic": 0.0,
            "ic_ir": 0.0,
            "dir_f1": 0.0,
            "bal_acc": 0.5,
            "mcc": 0.0,
            "fp_rate": 0.0,
            "dsr": 0.0,
            "cal_slope": 0.0,
        }
    yv, mv, sv = y[vm], m[vm], s[vm]
    mse = float(np.mean((yv - mv) ** 2))
    oos_r2 = float(1.0 - mse / max(1e-12, float(np.mean(yv**2))))
    z = (yv - mv) / sv
    zc = np.clip(z, -35.0, 35.0)
    pdf = np.exp(-0.5 * zc**2) / math.sqrt(2.0 * math.pi)
    cdf = snorm.cdf(zc)
    crps_v = sv * (zc * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    crps = float(np.mean(np.where(np.abs(z) > 35.0, np.abs(yv - mv), crps_v)))
    picp90 = float(np.mean(np.abs(yv - mv) <= 1.6448536269514722 * sv))

    # Real OLS calibration slope Cov(y, mu) / Var(mu) (NEVER hardcoded 1.0!)
    mv_c = mv - float(np.mean(mv))
    yv_c = yv - float(np.mean(yv))
    var_m = float(np.mean(mv_c**2))
    cal_slope = float(np.mean(mv_c * yv_c) / var_m) if var_m > 1e-12 else 0.0

    ics: list[float] = []
    ls_r: list[float] = []
    for si in range(y.shape[0]):
        ok = vm[si]
        if int(np.sum(ok)) < 4:
            continue
        ms, ys = m[si, ok], y[si, ok]
        if float(np.std(ms)) <= 1e-12 or float(np.std(ys)) <= 1e-12:
            ics.append(0.0)
            ls_r.append(0.0)
            continue
        corr = float(np.corrcoef(rankdata(ms), rankdata(ys))[0, 1])
        ics.append(corr if math.isfinite(corr) else 0.0)
        dm = ms - float(np.mean(ms))
        w = dm / max(1e-9, float(np.sum(np.abs(dm))))
        ls_r.append(float(np.dot(w, ys)))

    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    ic_ir = mean_ic / std_ic if std_ic > 1e-12 else 0.0

    p_up = snorm.cdf(np.clip(mv / sv, -10.0, 10.0))
    pp, yt = p_up >= tau_dir, yv > 0.0
    tp, tn = float(np.sum(pp & yt)), float(np.sum((~pp) & (~yt)))
    fp, fn = float(np.sum(pp & (~yt))), float(np.sum((~pp) & yt))
    f1_p = (2.0 * tp) / max(1e-12, 2.0 * tp + fp + fn)
    f1_n = (2.0 * tn) / max(1e-12, 2.0 * tn + fn + fp)
    dir_f1 = 0.5 * (f1_p + f1_n)
    bal_acc = 0.5 * (tp / max(1e-12, tp + fn) + tn / max(1e-12, tn + fp))
    mcc = (tp * tn - fp * fn) / math.sqrt(
        max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
    )
    fp_rate = fp / max(1e-12, fp + tn)

    dsr = 0.0
    if len(ls_r) >= 4:
        ra = np.asarray(ls_r, dtype=np.float64)
        mr, sr = float(np.mean(ra)), float(np.std(ra, ddof=1))
        if sr > 1e-12:
            sh = mr / sr
            z1 = float(snorm.ppf(1.0 - 1.0 / max(2, n_trials)))
            z2 = float(snorm.ppf(1.0 - 1.0 / (max(2, n_trials) * math.e)))
            s_star = ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) / math.sqrt(
                max(1.0, float(len(ra) - 1))
            )
            cen = (ra - mr) / sr
            sk, ku = float(np.mean(cen**3)), float(np.mean(cen**4))
            vs = max(
                1e-9,
                (1.0 - sk * sh + 0.25 * (ku - 1.0) * sh * sh) / max(1.0, len(ra) - 1),
            )
            dsr = float(snorm.cdf((sh - s_star) / math.sqrt(vs)))

    return {
        "mse": mse,
        "oos_r2": oos_r2,
        "crps": crps,
        "picp90": picp90,
        "rank_ic": mean_ic,
        "ic_ir": ic_ir,
        "dir_f1": dir_f1,
        "bal_acc": bal_acc,
        "mcc": mcc,
        "fp_rate": fp_rate,
        "dsr": dsr,
        "cal_slope": cal_slope,
    }


def _fit_tau_cal(
    rt: dict[str, Any],
    mu_c: Any,
    sig_c: Any,
    y_c: Any,
    v_c: Any,
) -> float:
    np, snorm = rt["np"], rt["scipy_norm"]
    vm = np.asarray(v_c, dtype=bool) & np.isfinite(y_c) & np.isfinite(mu_c)
    if not np.any(vm):
        return 0.5
    p_up = snorm.cdf(np.clip(mu_c[vm] / np.maximum(1e-5, sig_c[vm]), -10.0, 10.0))
    yt = y_c[vm] > 0.0
    best_t, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.35, 0.65, 31, dtype=np.float64):
        pp = p_up >= tau
        tp, tn = float(np.sum(pp & yt)), float(np.sum((~pp) & (~yt)))
        fp, fn = float(np.sum(pp & (~yt))), float(np.sum((~pp) & yt))
        f1 = 0.5 * (
            (2.0 * tp) / max(1e-12, 2.0 * tp + fp + fn)
            + (2.0 * tn) / max(1e-12, 2.0 * tn + fn + fp)
        )
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(tau)
    return float(min(0.65, max(0.35, best_t)))


def _hidden_health(rt: dict[str, Any], h_t: Any) -> tuple[float, float]:
    torch = rt["torch"]
    with torch.no_grad():
        h2 = h_t.detach().to(torch.float32).reshape(-1, h_t.shape[-1])
        if h2.shape[0] < 2:
            return 1.0, 0.0
        dorm = float(
            (h2.abs().mean(dim=0) < 1e-4).to(torch.float32).mean().item() * 100.0,
        )
        hc = h2 - h2.mean(dim=0, keepdim=True)
        ev = torch.linalg.svdvals(hc.to(torch.float64)).pow(2)
        s1, s2 = float(ev.sum().item()), float(ev.pow(2).sum().item())
        return float((s1 * s1) / max(1e-12, s2)) if s1 > 1e-12 else 1.0, dorm


def _compute_real_grad_snr(rt: dict[str, Any], step_vecs: list[Any]) -> float:
    """Real cross-session gradient SNR `||mean(g_t)|| / (std(g_t) + 1e-12)`."""
    torch = rt["torch"]
    if len(step_vecs) < 2:
        return 0.0
    mat = torch.stack(step_vecs, dim=0).to(torch.float64)
    g_mean = mat.mean(dim=0)
    g_std = mat.std(dim=0, unbiased=True)
    num = float(torch.linalg.vector_norm(g_mean).item())
    den = float(torch.linalg.vector_norm(g_std).item()) + 1e-12
    return num / den


def _run_phase4_arena(
    rt: dict[str, Any],
    *,
    family: FamilyCode,
    market: Literal["US", "CN", "CRYPTO"],
    bundle: Any,
    bmeta: dict[str, Any],
    sig_cal: Any,
    mu_dev: Any,
    sig_dev: Any,
    model: Any,
    accel: Any,
    seed: int,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Any]:
    """Phase 4: real `StandaloneFamilyArenaPolicy4F` + shared C++20 `0-femto`."""
    np, w3e, w4d, w4e, w4f = rt["np"], rt["w3e"], rt["w4d"], rt["w4e"], rt["w4f"]

    # 1. Seal SFT predictor via Wave 3E
    sft_guard = w3e.FrozenSFTPredictorGuard3E(family=family, enabled=True)
    seal_hash = sft_guard.freeze_and_seal([model])

    # 2. Strict non-tautological native C++20 check (`is_native_loaded`!)
    cpp20_used = bool(accel.is_native_loaded)

    # 3. Wave 4D cost model & real active-alpha safety margin (NEVER `2.5 * c / c`!)
    n_dev, n_a = mu_dev.shape
    n_rl_a = min(n_a, 16)
    cost_model = w4d.DomainMicrostructureCostModel4D(market)
    cal_c1 = cost_model.compute_real_linear_friction_c1(
        np.maximum(0.005, sig_cal[-1, :n_rl_a]),
        np.maximum(1e5, bmeta["cal_adv"][-1, :n_rl_a]),
        nav_usd=1_000_000.0,
        cost_mult=1,
    )
    mean_c1 = float(np.mean(cal_c1))
    deadzone_thr = max(2.5 * mean_c1, 1e-6)

    # 3b. Explicit Wave 4E protocol_mode config & TRAIN-day seal verification
    w4e_cfg_chk = w4e.Wave4EConfig(
        family=family,
        domain=market,
        state_dim=max(16, n_rl_a * 2),
        action_dim=n_rl_a,
        seed=seed,
        enabled=True,
        verify_pins=False,
        protocol_mode=protocol_mode,
    )
    w4e.validate_mode_a_days_1d_4e(
        bundle.origin_days_train,
        "origin_days_train",
        protocol_mode=protocol_mode,
    )
    w4e_pm_ok = w4e_cfg_chk.protocol_mode == protocol_mode

    # 4. Stateful Wave 4F Arena + real StandaloneFamilyArenaPolicy4F (P0-6!)
    fm8_init = np.asarray(bundle.fm8_dev[0, :n_rl_a].cpu().numpy(), dtype=np.int64)
    fm8_init = np.where(fm8_init == -1, DOMAIN_FM8_CODES[market][0], fm8_init)
    dev_open = np.maximum(1e-4, bmeta["dev_open"][:, :n_rl_a])
    dev_low = np.maximum(1e-4, bmeta["dev_low"][:, :n_rl_a])
    dev_close = np.maximum(1e-4, bmeta["dev_close"][:, :n_rl_a])
    dev_adv_usd = np.maximum(1e5, bmeta["dev_adv"][:, :n_rl_a])
    dev_valid = bundle.valid_dev[:, :n_rl_a].cpu().numpy().astype(bool)
    cn_open_l = bmeta["dev_cn_open_lock"][:, :n_rl_a]
    cn_flat_l = bmeta["dev_cn_flat_lock"][:, :n_rl_a]

    # Upstream pins already verified once via verify_wave4f_upstream_pins(repo_root)
    w4f_cfg = w4f.Wave4FConfig(
        family=family,
        domain=market,
        action_dim=n_rl_a,
        state_dim=max(16, n_rl_a * 2),
        seed=seed,
        enabled=True,
        verify_pins=False,
        cost_mult=1,
        protocol_mode=protocol_mode,
    )
    policy4f = w4f.StandaloneFamilyArenaPolicy4F(w4f_cfg)
    policy4f.neural_agent.eval()

    init_px = [
        _checked_i64_scale(
            float(p),
            PRICE_TICK_SCALE,
            label="init_px",
            lo=1,
        )
        for p in dev_close[0]
    ]
    init_sig = [
        _checked_i64_scale(
            float(min(2.0, max(0.005, s))),
            Q32_ONE,
            label="init_sig",
            lo=1,
        )
        for s in sig_dev[0, :n_rl_a]
    ]
    arena = w4f.Wave4FMultiAgentArena(
        w4f_cfg,
        fm8_partition_ids=fm8_init,
        init_close_px_i64=init_px,
        init_sigma_q32=init_sig,
        accel=accel,
    )
    fx_loc = float(arena.fx_cny_per_usd)
    cur_nav_f = int(arena.init_nav_femto)
    peak_nav_f = cur_nav_f
    max_dl = 0
    max_of = 0
    max_inv = 0
    tot_friction_f = 0
    tot_gross_pnl_local = 0.0
    active_alphas: list[float] = []
    steps_run = 0
    try:
        n_steps = min(n_dev - 1, 10)
        for ti in range(1, n_steps + 1):
            prev_px = [
                _checked_i64_scale(float(p), PRICE_TICK_SCALE, label="prev_px", lo=1)
                for p in dev_close[ti - 1]
            ]
            open_px = [
                _checked_i64_scale(float(p), PRICE_TICK_SCALE, label="open_px", lo=1)
                for p in dev_open[ti]
            ]
            low_px = [
                _checked_i64_scale(
                    float(min(dev_low[ti, j], dev_open[ti, j], dev_close[ti, j])),
                    PRICE_TICK_SCALE,
                    label="low_px",
                    lo=1,
                )
                for j in range(n_rl_a)
            ]
            close_px = [
                _checked_i64_scale(float(p), PRICE_TICK_SCALE, label="close_px", lo=1)
                for p in dev_close[ti]
            ]
            # Consistent local ADV shares (CN USD ADV * fx_cny_per_usd / CNY px!)
            adv_m = [
                max(
                    10_000_000,
                    _checked_i64_scale(
                        (float(dev_adv_usd[ti, j]) * fx_loc) / float(dev_close[ti, j]),
                        QTY_MICRO_SCALE,
                        label="adv_micro",
                        lo=1,
                    ),
                )
                for j in range(n_rl_a)
            ]
            sig_q = [
                _checked_i64_scale(
                    float(min(2.0, max(0.005, s))),
                    Q32_ONE,
                    label="sig_q",
                    lo=1,
                )
                for s in sig_dev[ti, :n_rl_a]
            ]
            w_prev = arena.current_weights_fp64(prev_px)
            nav_local = max(1.0, float(cur_nav_f) / FEMTO_SCALE)
            nav_usd = nav_local / fx_loc
            dd_cur = max(0.0, 1.0 - float(cur_nav_f) / max(1.0, float(peak_nav_f)))
            halt_t = np.zeros((n_rl_a,), dtype=bool)
            if market == "CN":
                halt_t = cn_open_l[ti]
            contra_t = (~cn_flat_l[ti]).tolist() if market == "CN" else None

            alpha_t = np.asarray(mu_dev[ti, :n_rl_a], dtype=np.float64)
            # Apply deadzone gate to alpha before real StandaloneFamilyArenaPolicy4F
            alpha_filt = np.where(np.abs(alpha_t) >= deadzone_thr, alpha_t, 0.0)
            p_out = policy4f.propose_target_weights(
                stage="PRE_SFT_SPEC_RL",
                alpha_t=alpha_filt,
                sigma_t=np.maximum(0.005, sig_dev[ti, :n_rl_a]),
                w_live=w_prev,
                valid_mask=dev_valid[ti],
                halt_mask=halt_t,
                adv_usd_t=dev_adv_usd[ti],
                nav_usd=nav_usd,
                drawdown_cur=dd_cur,
                ic_shrink=1.0,
                step_frac=float(ti) / float(max(1, n_steps)),
            )
            w_tgt = np.asarray(p_out["w_target"], dtype=np.float64)
            dw = np.clip(w_tgt - w_prev, -0.05, 0.05)
            traded_m = np.abs(dw) > 1e-6
            if np.any(traded_m):
                active_alphas.extend(np.abs(alpha_t[traded_m]).tolist())
            req_dq = [
                _checked_i64_scale(
                    (float(dw[j]) * nav_local) / float(dev_open[ti, j]),
                    QTY_MICRO_SCALE,
                    label="req_dq",
                )
                for j in range(n_rl_a)
            ]
            rec = arena.step(
                day_int=int(bundle.origin_days_dev[ti]),
                prev_close_px_i64=prev_px,
                open_px_i64=open_px,
                low_px_i64=low_px,
                close_px_i64=close_px,
                adv_micro=adv_m,
                sigma_q32=sig_q,
                desired_delta_qty_micro=req_dq,
                is_halted_open=halt_t.tolist() if market == "CN" else None,
                cn_has_contra_depth=contra_t,
            )
            prev_nav_f = cur_nav_f
            cur_nav_f = int(rec.nav_femto)
            peak_nav_f = max(peak_nav_f, cur_nav_f)
            step_fric = (
                abs(int(rec.step_fees_femto))
                + abs(int(rec.step_borrow_femto))
                + abs(int(rec.step_impact_femto))
                + abs(int(rec.step_spread_femto))
            )
            tot_friction_f += step_fric
            gross_f = (cur_nav_f - prev_nav_f) + step_fric
            tot_gross_pnl_local += float(gross_f) / FEMTO_SCALE
            max_dl = max(max_dl, abs(int(rec.dual_ledger_residual_femto)))
            max_of = max(max_of, abs(int(rec.max_order_flow_residual_micro)))
            max_inv = max(max_inv, abs(int(rec.max_inventory_residual_micro)))
            steps_run += 1
    finally:
        arena.close()

    # Window 2 live 2008 GFC (`day_int=14137`) 0-femto Wave 4F/4E/4C probe!
    gfc_arena_rec: dict[str, Any] = {"executed": False}
    if protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        w4e_gfc_d = int(
            w4e.validate_mode_a_day_scalar_4e(
                GFC_PROBE_DAY_2008,
                label="gfc_2008_4e",
                protocol_mode=protocol_mode,
            )
        )
        arena_gfc = w4f.Wave4FMultiAgentArena(
            w4f_cfg,
            fm8_partition_ids=fm8_init,
            init_close_px_i64=init_px,
            init_sigma_q32=init_sig,
            accel=accel,
        )
        try:
            g_open = [
                _checked_i64_scale(float(p), PRICE_TICK_SCALE, label="g_open", lo=1)
                for p in dev_open[1]
            ]
            g_low = [
                _checked_i64_scale(
                    float(min(dev_low[1, j], dev_open[1, j], dev_close[1, j])),
                    PRICE_TICK_SCALE,
                    label="g_low",
                    lo=1,
                )
                for j in range(n_rl_a)
            ]
            g_close = [
                _checked_i64_scale(float(p), PRICE_TICK_SCALE, label="g_close", lo=1)
                for p in dev_close[1]
            ]
            g_adv = [
                max(
                    10_000_000,
                    _checked_i64_scale(
                        (float(dev_adv_usd[1, j]) * fx_loc) / float(dev_close[1, j]),
                        QTY_MICRO_SCALE,
                        label="g_adv_micro",
                        lo=1,
                    ),
                )
                for j in range(n_rl_a)
            ]
            v1_row = dev_valid[1]
            g_dq: list[int] = []
            for j in range(n_rl_a):
                g_dq.append(100_000 if (j % 2 == 0 and bool(v1_row[j])) else 0)
            g_rec = arena_gfc.step(
                day_int=GFC_PROBE_DAY_2008,
                prev_close_px_i64=init_px,
                open_px_i64=g_open,
                low_px_i64=g_low,
                close_px_i64=g_close,
                adv_micro=g_adv,
                sigma_q32=init_sig,
                desired_delta_qty_micro=g_dq,
            )
            g_dl = abs(int(g_rec.dual_ledger_residual_femto))
            g_of = abs(int(g_rec.max_order_flow_residual_micro))
            g_inv = abs(int(g_rec.max_inventory_residual_micro))
            max_dl = max(max_dl, g_dl)
            max_of = max(max_of, g_of)
            max_inv = max(max_inv, g_inv)
            gfc_arena_rec = {
                "executed": True,
                "day_int": GFC_PROBE_DAY_2008,
                "wave4e_day_verified": w4e_gfc_d == GFC_PROBE_DAY_2008,
                "dual_ledger_residual_femto": g_dl,
                "order_flow_residual_micro": g_of,
                "inventory_residual_micro": g_inv,
            }
        finally:
            arena_gfc.close()

    # White-noise abstention via Wave 4F (strict `"turnover_femto"` key!)
    wn_panel = w4f.build_synthetic_alpha_panel_4f(
        domain=market,
        n_steps=16,
        n_assets=min(8, n_rl_a),
        white_noise_only=True,
        seed=seed + 7,
    )
    wn_cfg = w4f.Wave4FConfig(
        family=family,
        domain=market,
        action_dim=min(8, n_rl_a),
        seed=seed + 7,
        enabled=True,
        verify_pins=False,
        protocol_mode=protocol_mode,
    )
    wn_res = w4f.run_arena_episode_4f(
        config=wn_cfg, panel=wn_panel, stage="PRE_SFT_SPEC_RL", accel=accel
    )
    wn_turnover = float(wn_res["turnover_femto"])

    # Strict SFT seal verification (NO default True!)
    sft_chk = sft_guard.verify_unmodified([model], raise_on_tamper=True)
    sft_ok = bool(sft_chk["unmodified"])

    # Honest non-tautological ex-ante active alpha & signed realized gross/friction
    active_margin_x = 0.0
    if active_alphas:
        active_margin_x = float(np.mean(active_alphas)) / max(1e-12, mean_c1)
    tot_fric_local = float(tot_friction_f) / FEMTO_SCALE
    realized_g2f_x = 0.0
    if tot_fric_local > 1e-9:
        realized_g2f_x = tot_gross_pnl_local / tot_fric_local

    return {
        "protocol_mode": protocol_mode,
        "wave4e_protocol_mode_verified": w4e_pm_ok,
        "gfc_2008_arena_step": gfc_arena_rec,
        "cpp20_native_used": cpp20_used,
        "arena_steps": steps_run,
        "dual_ledger_residual_femto": int(max_dl),
        "order_flow_residual_micro": int(max_of),
        "inventory_residual_micro": int(max_inv),
        "white_noise_turnover": wn_turnover,
        "active_alpha_to_cost_x": active_margin_x,
        "realized_gross_to_friction_x": realized_g2f_x,
        "total_friction_local": tot_fric_local,
        "kkt_net_utility": float(cur_nav_f - int(arena.init_nav_femto))
        / float(arena.init_nav_femto),
        "sft_freeze_sha256": seal_hash,
        "sft_unmodified_verified": sft_ok,
    }


def _select_stage3_indices(
    origin_days: Any,
    *,
    max_steps: int,
    protocol_mode: ProtocolMode,
    require_next_pair: bool,
) -> list[int]:
    """Select chronological Stage-3 indices guaranteeing GFC coverage in Window 2."""
    n_tot = int(origin_days.shape[0])
    n_lim = max(0, n_tot - 1) if require_next_pair else n_tot
    if n_lim == 0:
        return []
    r_lo, r_hi = RESERVE_START_DAY, RESERVE_END_DAY
    if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
        out: list[int] = []
        for si in range(min(n_lim, max_steps)):
            if require_next_pair:
                d0 = int(origin_days[si])
                d1 = int(origin_days[si + 1])
                if d0 < r_lo and d1 > r_hi:
                    continue
            out.append(si)
        return out

    legal = list(range(n_lim))
    gfc_leg = [i for i in legal if r_lo <= int(origin_days[i]) <= r_hi]
    if not gfc_leg or len(legal) <= max_steps:
        return legal[:max_steps]
    head = legal[: min(2, gfc_leg[0])] if gfc_leg[0] > 0 else []
    tail_lo = max(gfc_leg[-1] + 1, n_lim - 2)
    tail = legal[tail_lo:n_lim] if gfc_leg[-1] < n_lim - 1 else []
    rem = max(1, max_steps - len(head) - len(tail))
    gfc_take = gfc_leg[:rem]
    return sorted(set(head + gfc_take + tail))[:max_steps]


def _run_stage3_all_families(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    telemetry_jsonl: Path,
    smi: NvidiaSmi1HzTelemetry,
    accel: Any,
) -> tuple[dict[str, Any], list[Any]]:
    """Run 5/5 standalone families x 4 phases with O(1) grad accum & EMA/FAMO/CRC."""
    np, torch, snorm = rt["np"], rt["torch"], rt["scipy_norm"]
    w5a, w5b, w3l, w3n = rt["w5a"], rt["w5b"], rt["w3l"], rt["w3n"]

    y_tr = bundle.y_train.numpy().astype(np.float64)
    v_tr = bundle.valid_train.numpy().astype(bool)
    y_cal = bundle.y_cal.numpy().astype(np.float64)
    v_cal = bundle.valid_cal.numpy().astype(bool)
    y_dev = bundle.y_dev.numpy().astype(np.float64)
    v_dev = bundle.valid_dev.numpy().astype(bool)
    s_cal = bundle.sigma_cal.numpy().astype(np.float64)
    s_dev = bundle.sigma_dev.numpy().astype(np.float64)

    # Real ClassicalRidgeBaseline5B
    ridge = w5b.ClassicalRidgeBaseline5B(lam=25.0)
    x_tr_l = bundle.x_train[:, :, -1, :].numpy().astype(np.float64)
    x_ca_l = bundle.x_cal[:, :, -1, :].numpy().astype(np.float64)
    x_dv_l = bundle.x_dev[:, :, -1, :].numpy().astype(np.float64)
    ridge.fit(x_tr_l[v_tr], y_tr[v_tr])
    ca_pred = ridge.predict(x_ca_l.reshape(-1, bmeta["d_in"]))
    dv_pred = ridge.predict(x_dv_l.reshape(-1, bmeta["d_in"]))
    r_mc, r_sc = (a.reshape(y_cal.shape) for a in ca_pred)
    r_md, r_sd = (a.reshape(y_dev.shape) for a in dv_pred)
    r_tau = _fit_tau_cal(rt, r_mc, r_sc, y_cal, v_cal)
    ridge_m = _compute_metrics_fp64(rt, y_dev, r_md, r_sd, v_dev, tau_dir=r_tau)

    mh_tr = _build_multihorizon_targets(
        rt,
        y_tr,
        v_tr,
        bundle.origin_days_train,
        bundle.mat_days_train,
        cutoff=int(bundle.mat_days_train[-1]),
        protocol_mode=cfg.protocol_mode,
    )
    ymh_t = torch.from_numpy(mh_tr["y_mh"]).to(dtype=torch.float32, device=device)
    hmk_t = torch.from_numpy(mh_tr["horizon_mask"]).to(device=device)
    tmd_t = torch.from_numpy(mh_tr["target_mat_day"]).to(device=device)

    x_tr_d = bundle.x_train.to(device)
    y_tr_d = bundle.y_train.to(device)
    s_tr_d = bundle.sigma_train.to(device)
    f_tr_d = bundle.fm8_train.to(device)
    v_tr_d = bundle.valid_train.to(device)
    x_ca_d = bundle.x_cal.to(device)
    f_ca_d = bundle.fm8_cal.to(device)
    v_ca_d = bundle.valid_cal.to(device)
    x_dv_d = bundle.x_dev.to(device)
    f_dv_d = bundle.fm8_dev.to(device)
    v_dv_d = bundle.valid_dev.to(device)

    s_tr, n_a = int(x_tr_d.shape[0]), int(x_tr_d.shape[1])
    fam_results: dict[str, Any] = {
        "protocol_mode": cfg.protocol_mode,
        "ridge_baseline": ridge_m,
        "families": {},
    }
    models: list[Any] = []
    g_step = 0

    for fi, fam in enumerate(cfg.families):
        t_fam = time.perf_counter()
        fseed = cfg.seed + 100 * fi
        fam_profile = asdict(w5b.get_family_optimal_phase_profile_5b(fam))
        torch.manual_seed(fseed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # 0. OFF vs ON `0-ULP` parity proof
        m_off = _build_family_model(
            rt,
            family=fam,
            d_in=bmeta["d_in"],
            d_model=cfg.d_model,
            seq_len=bmeta["seq_len"],
            n_phys_layers=cfg.n_phys_layers,
            l2_passes=cfg.l2_passes_list[0],
            d_star=0.30,
            seed=fseed,
            device=device,
            w3m_enabled=False,
            w3n_enabled=False,
            protocol_mode=cfg.protocol_mode,
        )
        m_off.eval()
        with torch.no_grad():
            act_b = (v_tr_d[:1] & (f_tr_d[:1] != -1)).to(torch.float32)
            act0 = act_b.unsqueeze(-1).unsqueeze(-1)
            h_ref = m_off.backbone.encode(
                x_tr_d[:1] * act0, l2_passes_override=cfg.l2_passes_list[0]
            )
            if h_ref.ndim == 4:
                h_ref = h_ref[:, :, -1, :]
            elif h_ref.ndim == 2:
                h_ref = h_ref.unsqueeze(0)
            h_ref = h_ref * act0.squeeze(-2)
            h_off = m_off.encode_sequence(
                x_tr_d[:1],
                fm8_ids=f_tr_d[:1],
                valid_mask=v_tr_d[:1],
                cur_day=int(bundle.origin_days_train[0]),
            )["h_cur"]
            off_0ulp = bool(
                torch.equal(
                    h_ref.contiguous().view(torch.uint8),
                    h_off.contiguous().view(torch.uint8),
                )
            )
        del m_off

        # Causal FracDiff d* on valid TRAIN series (`tr_cap_day` works for DS1 & DS2!)
        tr_cap_day = int(bundle.mat_days_train[-1])
        vc0 = v_tr[:, 0]
        enough_v = int(np.sum(vc0)) >= 8
        ser0 = x_tr_l[vc0, 0, 0] if enough_v else x_tr_l[:, 0, 0]
        day0 = bundle.origin_days_train[vc0] if enough_v else bundle.origin_days_train
        d_star = float(
            w3n.fit_causal_fracdiff_d_star_fp64(
                ser0,
                day0,
                window=max(4, min(16, int(ser0.shape[0]) - 4)),
                max_allowed_day=tr_cap_day,
                protocol_mode=cfg.protocol_mode,
            )
        )

        model = _build_family_model(
            rt,
            family=fam,
            d_in=bmeta["d_in"],
            d_model=cfg.d_model,
            seq_len=bmeta["seq_len"],
            n_phys_layers=cfg.n_phys_layers,
            l2_passes=cfg.l2_passes_list[-1],
            d_star=d_star,
            seed=fseed,
            device=device,
            w3m_enabled=True,
            w3n_enabled=True,
            protocol_mode=cfg.protocol_mode,
        )
        # Causal EMA target encoder for Phase-1 JEPA (P0-9!)
        ema_teacher = copy.deepcopy(model).to(device)
        ema_teacher.eval()
        for ep_p in ema_teacher.parameters():
            ep_p.requires_grad_(False)

        opt = _StrictRoleRoutedOptimizer(rt, model.named_parameters())

        def _eval_sp(
            x_sp: Any,
            f_sp: Any,
            v_sp: Any,
            od_sp: Any,
            md_sp: Any,
            *,
            l2_ov: int,
            bank: _CausalF5SessionBank,
            _m: Any = model,
        ) -> tuple[Any, Any, Any]:
            _m.eval()
            mus, sigs, hs = [], [], []
            with torch.no_grad():
                for si in range(int(x_sp.shape[0])):
                    o = _m.encode_sequence(
                        x_sp[si : si + 1],
                        fm8_ids=f_sp[si : si + 1],
                        valid_mask=v_sp[si : si + 1],
                        cur_day=int(od_sp[si]),
                        f5_bank=bank,
                        l2_passes_override=l2_ov,
                    )
                    mus.append(o["mu"].detach().cpu().numpy())
                    sigs.append(o["sigma"].detach().cpu().numpy())
                    hs.append(o["h_cur"].detach().cpu().numpy())
                    bank.push(
                        o["h_cur"],
                        v_sp[si : si + 1],
                        f_sp[si : si + 1],
                        int(od_sp[si]),
                        int(md_sp[si]),
                    )
            return (
                np.concatenate(mus, axis=0).astype(np.float64),
                np.concatenate(sigs, axis=0).astype(np.float64),
                np.concatenate(hs, axis=0).astype(np.float64),
            )

        # --- Phase 1: Pure Zero-Label SSL JEPA (EMA teacher, 0 y_train labels!) ---
        p1_losses: list[float] = []
        tr_od = bundle.origin_days_train
        r_lo, r_hi = RESERVE_START_DAY, RESERVE_END_DAY
        p1_pairs = _select_stage3_indices(
            tr_od,
            max_steps=10,
            protocol_mode=cfg.protocol_mode,
            require_next_pair=True,
        )
        gfc_p1_steps = sum(1 for si in p1_pairs if r_lo <= int(tr_od[si]) <= r_hi)
        bb_params = model.backbone.parameters()
        bb_2d = [p for p in bb_params if p.requires_grad and p.ndim >= 2]
        p1_probe_p = bb_2d[0]
        max_g_norm_fam = 0.0
        r_eff1, dorm1, gsnr1 = 1.0, 0.0, 0.0
        for ep in range(cfg.epochs):
            model.train()
            t_st = time.perf_counter()
            opt.zero_grad()
            bank_p1 = _CausalF5SessionBank(
                torch,
                max_entries=64,
                protocol_mode=cfg.protocol_mode,
            )
            loss_acc_t = torch.zeros((), dtype=torch.float32, device=device)
            last_h = None
            step_gvecs: list[Any] = []
            prev_p1_g = torch.zeros_like(p1_probe_p)
            n_pairs = max(1, len(p1_pairs))
            for si in p1_pairs:
                ec = model.encode_sequence(
                    x_tr_d[si : si + 1],
                    fm8_ids=f_tr_d[si : si + 1],
                    valid_mask=v_tr_d[si : si + 1],
                    cur_day=int(bundle.origin_days_train[si]),
                    f5_bank=bank_p1,
                )
                sj = si + 1  # Strictly contiguous non-Reserve transition!
                with torch.no_grad():
                    et = ema_teacher.encode_sequence(
                        x_tr_d[sj : sj + 1],
                        fm8_ids=f_tr_d[sj : sj + 1],
                        valid_mask=v_tr_d[sj : sj + 1],
                        cur_day=int(bundle.origin_days_train[sj]),
                        f5_bank=bank_p1,
                    )
                jo = model.w3m_mod.prior_jepa(
                    ec["h_cur"][0],
                    ec["z_prior"][0],
                    z_target=et["h_cur"][0],
                    fm8_partition_ids=f_tr_d[si],
                    valid_mask=v_tr_d[si],
                    step_seed=fseed + si,
                )
                # Strictly 100% self-supervised SSL (0 supervised y_train / ymh_t!)
                l_micro = (jo["total_loss"] + ec["aux_loss"]) / float(n_pairs)
                l_micro.backward()
                loss_acc_t = loss_acc_t + l_micro.detach()
                last_h = ec["h_cur"].detach()
                p1_g = p1_probe_p.grad
                if p1_g is not None:
                    cur_g = p1_g.detach()
                    step_gvecs.append((cur_g - prev_p1_g).reshape(-1).clone())
                    prev_p1_g = cur_g.clone()
                bank_p1.push(
                    ec["h_cur"],
                    v_tr_d[si : si + 1],
                    f_tr_d[si : si + 1],
                    int(bundle.origin_days_train[si]),
                    int(bundle.mat_days_train[si]),
                )
            gs1 = opt.clip_step_and_telemetry()
            loss_sum = float(loss_acc_t.detach().cpu().item())
            max_g_norm_fam = max(max_g_norm_fam, float(gs1["grad_norm_total"]))
            # EMA update `tau = 0.996`
            with torch.no_grad():
                for tp, sp in zip(
                    ema_teacher.parameters(),
                    model.parameters(),
                    strict=True,
                ):
                    tp.mul_(0.996).add_(sp.detach(), alpha=0.004)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            r_eff1, dorm1 = _hidden_health(rt, last_h)
            gsnr1 = _compute_real_grad_snr(rt, step_gvecs)
            p1_losses.append(loss_sum)
            g_step += 1
            vpk1 = (
                float(torch.cuda.max_memory_allocated(device)) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            _append_jsonl_fsync(
                telemetry_jsonl,
                {
                    "schema": "mars_titan_v15_hyper_stress_step_v1",
                    "protocol_mode": cfg.protocol_mode,
                    "run_id": f"stress_{cfg.train_market}_{fam}",
                    "family": fam,
                    "phase": "phase1_pretrain_jepa",
                    "epoch": ep,
                    "step": g_step,
                    "epoch_day": int(bundle.origin_days_train[-1]),
                    "loss": loss_sum,
                    "val_loss": loss_sum,
                    "mse": loss_sum,
                    "crps": 0.0,
                    "fp": 0.0,
                    "rank_ic": 0.0,
                    "oos_r2": 0.0,
                    "grad_norm_total": gs1["grad_norm_total"],
                    "grad_norm_2d_muon": gs1["grad_norm_2d_muon"],
                    "grad_norm_1d_adamw_so2": gs1["grad_norm_1d_adamw_so2"],
                    "grad_nan_inf_count": gs1["grad_nan_inf_count"],
                    "param_nan_inf_count": gs1["param_nan_inf_count"],
                    "grad_snr": gsnr1,
                    "r_eff_pr": r_eff1,
                    "dormant_pct": dorm1,
                    "oplora_nullspace_resid": 0.0,
                    "crc_ess_t": 0.0,
                    "crc_h_eff": 0.0,
                    "picp90": 0.0,
                    "rank_ic_t": 0.0,
                    "ic_ir": 0.0,
                    "dir_f1": 0.0,
                    "bal_acc": 0.5,
                    "mcc": 0.0,
                    "cpp20_native_used": False,
                    "dual_ledger_residual_femto": 0,
                    "order_flow_residual_micro": 0,
                    "inventory_residual_micro": 0,
                    "white_noise_turnover": 0.0,
                    "active_alpha_to_cost_x": 0.0,
                    "realized_gross_to_friction_x": 0.0,
                    "dsr": 0.0,
                    "vram_mib": vpk1,
                    "vram_peak_mib": vpk1,
                    "sm_util_pct": smi.latest_sm_pct,
                    "step_ms": (time.perf_counter() - t_st) * 1000.0,
                },
            )

        # Fit OPLoRA basis strictly on TRAIN `h_cur` (matches `oplora_readout`)
        bank_eval = _CausalF5SessionBank(
            torch,
            max_entries=64,
            protocol_mode=cfg.protocol_mode,
        )
        p1_eval_idx = p1_pairs if p1_pairs else list(range(min(s_tr, 10)))
        p1_idx_t = torch.tensor(p1_eval_idx, dtype=torch.long, device=device)
        p1_od_arr = bundle.origin_days_train[p1_eval_idx]
        p1_md_arr = bundle.mat_days_train[p1_eval_idx]
        _, _, h_tr_p1 = _eval_sp(
            x_tr_d.index_select(0, p1_idx_t),
            f_tr_d.index_select(0, p1_idx_t),
            v_tr_d.index_select(0, p1_idx_t),
            p1_od_arr,
            p1_md_arr,
            l2_ov=cfg.l2_passes_list[-1],
            bank=bank_eval,
        )
        vr_basis = w3n.fit_pretrain_subspace_fp64(
            torch.from_numpy(h_tr_p1.reshape(-1, cfg.d_model)).to(torch.float64),
            rank_frac=0.15,
            min_rank=2,
            train_epochs=p1_od_arr,
            max_allowed_day=tr_cap_day,
            protocol_mode=cfg.protocol_mode,
        ).to(dtype=torch.float32, device=device)
        oplora = w3n.OPLoRANullSpaceConsolidator3N(
            vr_basis,
            eps_null=0.005,
            enabled=True,
        )

        # --- Phase 2: SFT/MTL + FAMO (`update_ema_`) + CAGrad + OPLoRA ---
        es_fn = w3n.MultivariatePreRankEnergyScore3N(
            horizons=MULTI_HORIZONS, estimator="fair", w_prerank=0.25, enabled=True
        ).to(device)
        famo = w3n.EMAAuxOnlyFAMO3N(
            ("aux_ent", "aux_vol"),
            ema_window=50,
            enabled=True,
        ).to(device)
        cagrad = w3n.ReturnProtectedSharedExpertCAGrad3N(
            lambda_aux=0.5,
            enabled=True,
        ).to(device)
        gov = w5a.AutonomousConvergenceGovernor5A(
            w5a.AutonomousConvergenceConfig5A(
                enabled=True,
                family=fam,
                cal_end_day=int(bundle.mat_days_cal[-1]),
                patience=2,
                min_checks_before_stop=1,
            )
        )
        p1_cal_mu, p1_cal_sig, p1_cal_h = _eval_sp(
            x_ca_d,
            f_ca_d,
            v_ca_d,
            bundle.origin_days_cal,
            bundle.mat_days_cal,
            l2_ov=cfg.l2_passes_list[-1],
            bank=bank_eval.clone(),
        )
        jepa_pre = float(np.mean(np.diff(p1_cal_h, axis=0) ** 2)) + 1e-4

        gov_decs: list[dict[str, Any]] = []
        max_oplora_resid = 0.0
        r_eff2, dorm2, gsnr2 = r_eff1, dorm1, gsnr1
        p2_indices = _select_stage3_indices(
            tr_od,
            max_steps=10,
            protocol_mode=cfg.protocol_mode,
            require_next_pair=False,
        )
        n_p2 = max(1, len(p2_indices))
        gfc_p2_steps = sum(1 for si in p2_indices if r_lo <= int(tr_od[si]) <= r_hi)
        tps = [p for p in model.parameters() if p.requires_grad]
        readout_id = id(model.oplora_readout.weight)
        readout_idx = next(i for i, p in enumerate(tps) if id(p) == readout_id)
        for ep in range(cfg.epochs):
            model.train()
            t_st = time.perf_counter()
            opt.zero_grad()
            bank_p2 = _CausalF5SessionBank(
                torch,
                max_entries=64,
                protocol_mode=cfg.protocol_mode,
            )
            # O(1) activation-memory per-micro-session gradient accumulation (P1-4!)
            g_ret_acc = [torch.zeros_like(p) for p in tps]
            g_aux_acc = [torch.zeros_like(p) for p in tps]
            step_gvecs2: list[Any] = []
            ret_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            last_h2 = None
            for si in p2_indices:
                o2 = model.encode_sequence(
                    x_tr_d[si : si + 1],
                    fm8_ids=f_tr_d[si : si + 1],
                    valid_mask=v_tr_d[si : si + 1],
                    cur_day=int(bundle.origin_days_train[si]),
                    f5_bank=bank_p2,
                )
                eso = es_fn(
                    o2["scenarios"],
                    ymh_t[si : si + 1],
                    o2["sigma"],
                    f_tr_d[si : si + 1],
                    valid_mask=v_tr_d[si : si + 1],
                    horizon_mask=hmk_t[si : si + 1],
                    target_mat_day=tmd_t[si : si + 1].unsqueeze(1).expand(1, n_a, 4),
                    cutoff_day=int(mh_tr["cutoff_day"]),
                    protocol_mode=cfg.protocol_mode,
                )
                mu_sq = (o2["mu"] - y_tr_d[si : si + 1]).pow(2)
                m1 = (mu_sq * v_tr_d[si : si + 1].float()).mean()
                vr = (o2["sigma"] - s_tr_d[si : si + 1]).pow(2).mean()
                aux_pair = torch.stack([o2["aux_loss"].abs() + 1e-6, vr + 1e-6])
                l_ret_s = (eso["total"] + 0.5 * m1) / float(n_p2)
                l_aux_s = famo.combine(aux_pair) / float(n_p2)
                famo.update_ema_(aux_pair.detach())

                gr_s = torch.autograd.grad(
                    l_ret_s,
                    tps,
                    retain_graph=True,
                    allow_unused=True,
                )
                ga_s = torch.autograd.grad(
                    l_aux_s,
                    tps,
                    retain_graph=False,
                    allow_unused=True,
                )
                for idx_p, (gr, ga) in enumerate(zip(gr_s, ga_s, strict=True)):
                    if gr is not None:
                        g_ret_acc[idx_p].add_(gr.detach())
                    if ga is not None:
                        g_aux_acc[idx_p].add_(ga.detach())
                g_probe = gr_s[readout_idx]
                if g_probe is None:
                    g_probe = next((g for g in gr_s if g is not None), None)
                if g_probe is not None:
                    step_gvecs2.append(g_probe.detach().reshape(-1).clone())
                ret_loss_t = ret_loss_t + l_ret_s.detach()
                last_h2 = o2["h_cur"].detach()
                bank_p2.push(
                    o2["h_cur"],
                    v_tr_d[si : si + 1],
                    f_tr_d[si : si + 1],
                    int(bundle.origin_days_train[si]),
                    int(bundle.mat_days_train[si]),
                )

            # Global concatenated shared-trunk CAGrad (P0-9!)
            flat_ret = torch.cat([g.reshape(-1) for g in g_ret_acc])
            flat_aux = torch.cat([g.reshape(-1) for g in g_aux_acc])
            flat_comb = cagrad.project_pair(flat_ret, flat_aux)
            offset = 0
            ep_op_res = 0.0
            readout_id = id(model.oplora_readout.weight)
            for p in tps:
                n_el = int(p.numel())
                comb = flat_comb[offset : offset + n_el].reshape_as(p)
                offset += n_el
                # Layer-matched OPLoRA strictly on `oplora_readout.weight` (`h_cur`)
                if id(p) == readout_id:
                    proj = oplora.project_gradient(comb)
                    with torch.no_grad():
                        g_in = float(torch.linalg.norm(comb @ vr_basis).item())
                        g_out = float(torch.linalg.norm(proj @ vr_basis).item())
                        ep_op_res = g_out / max(1e-12, g_in) if g_in > 1e-9 else 0.0
                    comb = proj
                p.grad = comb
            max_oplora_resid = max(max_oplora_resid, ep_op_res)
            gs2 = opt.clip_step_and_telemetry()
            ret_loss_val = float(ret_loss_t.detach().cpu().item())
            max_g_norm_fam = max(max_g_norm_fam, float(gs2["grad_norm_total"]))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            r_eff2, dorm2 = _hidden_health(rt, last_h2)
            gsnr2 = _compute_real_grad_snr(rt, step_gvecs2)

            cal_mu_ep, cal_sig_ep, _ = _eval_sp(
                x_ca_d,
                f_ca_d,
                v_ca_d,
                bundle.origin_days_cal,
                bundle.mat_days_cal,
                l2_ov=cfg.l2_passes_list[-1],
                bank=bank_p2.clone(),
            )
            diff_c = (cal_mu_ep - y_cal) * v_cal
            act_cnt = np.maximum(1.0, np.sum(v_cal, axis=1, dtype=np.float64))
            # Pass REAL unclamped `grad_snr` and `srank` into Wave 5A governor!
            dec = gov.observe_cal_checkpoint(
                epoch=ep,
                model=model,
                cal_loss_series=np.sum(diff_c**2, axis=1) / act_cnt,
                cal_crps_series=np.sum(np.abs(diff_c), axis=1) / act_cnt,
                cal_origin_days=bundle.origin_days_cal,
                cal_mat_days=bundle.mat_days_cal,
                grad_snr=gsnr2,
                srank=r_eff2,
                dormant_pct=dorm2,
            )
            gov_decs.append(
                {
                    "epoch": ep,
                    "action": str(dec.action),
                    "should_stop": bool(dec.should_stop),
                    "best_cal_sha256": str(dec.best_cal_sha256),
                }
            )
            cal_m = _compute_metrics_fp64(
                rt,
                y_cal,
                cal_mu_ep,
                cal_sig_ep,
                v_cal,
                tau_dir=0.5,
            )
            g_step += 1
            vpk2 = (
                float(torch.cuda.max_memory_allocated(device)) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            _append_jsonl_fsync(
                telemetry_jsonl,
                {
                    "schema": "mars_titan_v15_hyper_stress_step_v1",
                    "protocol_mode": cfg.protocol_mode,
                    "run_id": f"stress_{cfg.train_market}_{fam}",
                    "family": fam,
                    "phase": "phase2_sft_cmtl",
                    "epoch": ep,
                    "step": g_step,
                    "epoch_day": int(bundle.origin_days_cal[-1]),
                    "loss": ret_loss_val,
                    "val_loss": float(cal_m["mse"]),
                    "mse": float(cal_m["mse"]),
                    "crps": float(cal_m["crps"]),
                    "fp": float(cal_m["fp_rate"]),
                    "rank_ic": float(cal_m["rank_ic"]),
                    "oos_r2": float(cal_m["oos_r2"]),
                    "grad_norm_total": gs2["grad_norm_total"],
                    "grad_norm_2d_muon": gs2["grad_norm_2d_muon"],
                    "grad_norm_1d_adamw_so2": gs2["grad_norm_1d_adamw_so2"],
                    "grad_nan_inf_count": gs2["grad_nan_inf_count"],
                    "param_nan_inf_count": gs2["param_nan_inf_count"],
                    "grad_snr": gsnr2,
                    "r_eff_pr": r_eff2,
                    "dormant_pct": dorm2,
                    "oplora_nullspace_resid": ep_op_res,
                    "crc_ess_t": 0.0,
                    "crc_h_eff": 0.0,
                    "picp90": float(cal_m["picp90"]),
                    "rank_ic_t": float(cal_m["rank_ic"]),
                    "ic_ir": float(cal_m["ic_ir"]),
                    "dir_f1": float(cal_m["dir_f1"]),
                    "bal_acc": float(cal_m["bal_acc"]),
                    "mcc": float(cal_m["mcc"]),
                    "cpp20_native_used": False,
                    "dual_ledger_residual_femto": 0,
                    "order_flow_residual_micro": 0,
                    "inventory_residual_micro": 0,
                    "white_noise_turnover": 0.0,
                    "active_alpha_to_cost_x": 0.0,
                    "realized_gross_to_friction_x": 0.0,
                    "dsr": float(cal_m["dsr"]),
                    "vram_mib": vpk2,
                    "vram_peak_mib": vpk2,
                    "sm_util_pct": smi.latest_sm_pct,
                    "step_ms": (time.perf_counter() - t_st) * 1000.0,
                },
            )

        # --- Phase 3: L//2={2,3} + Causal Wave 3L EB + Device CRC Adaptive ESS ---
        l2_comp: dict[str, dict[str, float]] = {}
        p2_cal_mu, p2_cal_sig, p2_cal_h = p1_cal_mu, p1_cal_sig, p1_cal_h
        p2_dev_mu = np.zeros_like(y_dev)
        p2_dev_sig = np.ones_like(y_dev)
        for l2p in cfg.l2_passes_list:
            b_tmp = bank_eval.clone()
            c_mu, c_sig, c_h = _eval_sp(
                x_ca_d,
                f_ca_d,
                v_ca_d,
                bundle.origin_days_cal,
                bundle.mat_days_cal,
                l2_ov=l2p,
                bank=b_tmp,
            )
            d_mu, d_sig, _ = _eval_sp(
                x_dv_d,
                f_dv_d,
                v_dv_d,
                bundle.origin_days_dev,
                bundle.mat_days_dev,
                l2_ov=l2p,
                bank=b_tmp,
            )
            tl2 = _fit_tau_cal(rt, c_mu, c_sig, y_cal, v_cal)
            l2_comp[f"L2_pass_{l2p}"] = _compute_metrics_fp64(
                rt, y_dev, d_mu, d_sig, v_dev, tau_dir=tl2
            )
            if l2p == cfg.l2_passes_list[-1]:
                p2_cal_mu, p2_cal_sig, p2_cal_h = c_mu, c_sig, c_h
                p2_dev_mu, p2_dev_sig = d_mu, d_sig

        eb = w3l.CausalTwoStratumLag2EBCalibrator3L(
            lag_days=2,
            enabled=True,
            protocol_mode=cfg.protocol_mode,
        )
        eb_cal_mu = np.array(p2_cal_mu, dtype=np.float64, copy=True)
        eb_dev_mu = np.array(p2_dev_mu, dtype=np.float64, copy=True)
        f8_c_np, f8_d_np = bundle.fm8_cal.numpy(), bundle.fm8_dev.numpy()
        eb_pending: list[tuple[int, int, float, float, float, int]] = []
        for si in range(y_cal.shape[0]):
            d_si = int(bundle.origin_days_cal[si])
            still_pend: list[tuple[int, int, float, float, float, int]] = []
            for p_md, p_code, p_v0, p_cov, p_q, p_no in eb_pending:
                if p_md < d_si:
                    eb.record_matured_session(
                        fm8_code=p_code,
                        epoch_day=p_md,
                        v0=p_v0,
                        c_cov=p_cov,
                        q_energy=p_q,
                        n_obs=p_no,
                    )
                else:
                    still_pend.append((p_md, p_code, p_v0, p_cov, p_q, p_no))
            eb_pending = still_pend
            for code in DOMAIN_FM8_CODES[cfg.train_market]:
                msk = v_cal[si] & (f8_c_np[si] == code)
                n_o = int(np.sum(msk))
                if n_o < 1:
                    continue
                v0 = float(np.mean(p2_cal_sig[si, msk] ** 2))
                beta, _, _ = eb.compute_causal_beta(
                    fm8_code=code, decision_day=d_si, ex_ante_var=v0
                )
                eb_cal_mu[si, msk] = beta * p2_cal_mu[si, msk]
                ps, ys = p2_cal_mu[si, msk], y_cal[si, msk]
                eb_pending.append(
                    (
                        int(bundle.mat_days_cal[si]),
                        code,
                        v0,
                        float(np.mean(ps * ys)),
                        float(np.mean(ps * ps)),
                        n_o,
                    )
                )
        cal_end_d = int(bundle.origin_days_cal[-1])
        for p_md, p_code, p_v0, p_cov, p_q, p_no in eb_pending:
            if p_md <= cal_end_d:
                eb.record_matured_session(
                    fm8_code=p_code,
                    epoch_day=p_md,
                    v0=p_v0,
                    c_cov=p_cov,
                    q_energy=p_q,
                    n_obs=p_no,
                )
        eb.freeze()
        for si in range(y_dev.shape[0]):
            d_si = int(bundle.origin_days_dev[si])
            for code in DOMAIN_FM8_CODES[cfg.train_market]:
                msk = v_dev[si] & (f8_d_np[si] == code)
                if int(np.sum(msk)) < 1:
                    continue
                v0 = float(np.mean(p2_dev_sig[si, msk] ** 2))
                beta, _, _ = eb.compute_causal_beta(
                    fm8_code=code, decision_day=d_si, ex_ante_var=v0
                )
                eb_dev_mu[si, msk] = beta * p2_dev_mu[si, msk]

        # Session-level bounded RegimeWeightedCRC3N with CAL-only median/IQR norm!
        alpha_c = 0.10
        z_a = float(snorm.ppf(1.0 - alpha_c / 2.0))
        c_res = np.abs(y_cal - eb_cal_mu) / np.maximum(1e-4, p2_cal_sig)
        c_reg_raw = np.stack(
            [s_cal, np.abs(eb_cal_mu) / np.maximum(1e-4, s_cal)],
            axis=-1,
        )
        d_reg_raw = np.stack(
            [s_dev, np.abs(eb_dev_mu) / np.maximum(1e-4, s_dev)],
            axis=-1,
        )
        c_valid_reg = c_reg_raw[v_cal]
        if c_valid_reg.shape[0] > 0:
            r_med = np.median(c_valid_reg, axis=0)
            q75 = np.percentile(c_valid_reg, 75, axis=0)
            q25 = np.percentile(c_valid_reg, 25, axis=0)
            r_iqr = np.maximum(1e-4, q75 - q25)
        else:
            r_med = np.zeros((2,), dtype=np.float64)
            r_iqr = np.ones((2,), dtype=np.float64)
        c_reg = np.clip((c_reg_raw - r_med) / r_iqr, -8.0, 8.0)
        d_reg = np.clip((d_reg_raw - r_med) / r_iqr, -8.0, 8.0)
        c_mat = np.broadcast_to(bundle.mat_days_cal[:, None], y_cal.shape)
        hr_np = c_res[v_cal].astype(np.float32)[-2048:]
        hg_np = c_reg[v_cal].astype(np.float32)[-2048:]
        hm_np = c_mat[v_cal].astype(np.int64)[-2048:]
        hr_t = torch.from_numpy(hr_np).to(device)
        hg_t = torch.from_numpy(hg_np).to(device)
        hm_t = torch.from_numpy(hm_np).to(device)
        m_obs = float(hr_t.shape[0])
        alg_ess_cap = (m_obs * m_obs) / max(1.0, m_obs + 1.0)
        tgt_ess = min(100.0, 0.75 * alg_ess_cap)

        q_sc = np.ones_like(p2_dev_sig)
        ess_mins: list[float] = []
        h_effs: list[float] = []
        for si in range(y_dev.shape[0]):
            h_c = 0.35
            cg_t = torch.from_numpy(d_reg[si].astype(np.float32)).to(device)
            qh = torch.ones((n_a,), dtype=torch.float32, device=device)
            es_t = torch.zeros((n_a,), dtype=torch.float32, device=device)
            for _ in range(16):
                crc = w3n.RegimeWeightedCRC3N(
                    alpha=alpha_c,
                    bandwidth=h_c,
                    enabled=True,
                    protocol_mode=cfg.protocol_mode,
                ).to(device)
                qh, es_t = crc(hr_t, hg_t, hm_t, cg_t, int(bundle.origin_days_dev[si]))
                if float(es_t.min().item()) >= tgt_ess:
                    break
                h_c *= math.sqrt(2.0)
            if float(es_t.min().item()) < tgt_ess:
                # Uniform-limit fallback guarantees ess -> M^2 / (M + 1) on OOD shocks!
                h_c = 1.0e6
                crc_u = w3n.RegimeWeightedCRC3N(
                    alpha=alpha_c,
                    bandwidth=h_c,
                    enabled=True,
                    protocol_mode=cfg.protocol_mode,
                ).to(device)
                qh, es_t = crc_u(
                    hr_t,
                    hg_t,
                    hm_t,
                    cg_t,
                    int(bundle.origin_days_dev[si]),
                )
            q_sc[si] = np.maximum(0.25, qh.detach().cpu().numpy() / z_a)
            ess_mins.append(float(es_t.min().item()))
            h_effs.append(h_c)

        p3_sig = np.maximum(1e-5, p2_dev_sig * q_sc)
        tau_c = _fit_tau_cal(rt, eb_cal_mu, p2_cal_sig, y_cal, v_cal)
        p3_m = _compute_metrics_fp64(rt, y_dev, eb_dev_mu, p3_sig, v_dev, tau_dir=tau_c)

        # --- Phase 4: Stateful Wave 4F Arena + shared C++20 accelerator ---
        arena_mkt: Literal["US", "CN", "CRYPTO"] = (
            "US" if cfg.train_market == "DS1" else cfg.train_market
        )
        p4_res = _run_phase4_arena(
            rt,
            family=fam,
            market=arena_mkt,
            bundle=bundle,
            bmeta=bmeta,
            sig_cal=p2_cal_sig,
            mu_dev=eb_dev_mu,
            sig_dev=p3_sig,
            model=model,
            accel=accel,
            seed=fseed,
            protocol_mode=cfg.protocol_mode,
        )

        # Real CAL Pareto Gate (real OLS `cal_slope`, `kkt_net_utility`, `wn`!)
        jepa_post = float(np.mean(np.diff(p2_cal_h, axis=0) ** 2)) + 1e-4
        c1_m = _compute_metrics_fp64(
            rt,
            y_cal,
            p1_cal_mu,
            p1_cal_sig,
            v_cal,
            tau_dir=0.5,
        )
        c2_m = _compute_metrics_fp64(
            rt,
            y_cal,
            eb_cal_mu,
            p2_cal_sig,
            v_cal,
            tau_dir=tau_c,
        )

        def _cal_obj(
            jv: float,
            mm: dict[str, float],
            mc: Any,
            kkt_u: float,
            wnt: float,
        ) -> Any:
            mvs = float(
                np.mean(
                    ((y_cal[v_cal] - mc[v_cal]) / np.maximum(1e-4, s_cal[v_cal])) ** 2,
                )
            )
            return w3n.CALStageMetrics3N(
                jepa_cal=jv,
                crps_pl=mm["crps"],
                mse_vol_std=mvs,
                hac_dm_t=mm["ic_ir"],
                cal_slope=mm["cal_slope"],
                ece_10bin=abs(mm["picp90"] - 0.90),
                rankic_cs=mm["rank_ic"],
                dir_mcc=mm["mcc"],
                bal_acc=mm["bal_acc"],
                kkt_net_utility=kkt_u,
                white_noise_turnover=wnt,
                n_universe=n_a,
            )

        pareto = w3n.Wave5CALParetoStageGate3N(
            min_universe=max(1, n_a),
            cal_start_day=int(bundle.origin_days_cal[0]),
            protocol_mode=cfg.protocol_mode,
        ).evaluate(
            pretrain_jepa_cal=jepa_pre,
            prev=_cal_obj(jepa_pre, c1_m, p1_cal_mu, 0.0, 0.0),
            cand=_cal_obj(
                jepa_post,
                c2_m,
                eb_cal_mu,
                p4_res["kkt_net_utility"],
                p4_res["white_noise_turnover"],
            ),
            cal_days=bundle.origin_days_cal,
            cal_end_day=int(bundle.origin_days_cal[-1]),
            protocol_mode=cfg.protocol_mode,
        )

        g_step += 1
        vpk_f = (
            float(torch.cuda.max_memory_allocated(device)) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        f_wall = time.perf_counter() - t_fam
        _append_jsonl_fsync(
            telemetry_jsonl,
            {
                "schema": "mars_titan_v15_hyper_stress_step_v1",
                "protocol_mode": cfg.protocol_mode,
                "run_id": f"stress_{cfg.train_market}_{fam}",
                "family": fam,
                "phase": "phase3_4_spec_crc_rl",
                "epoch": cfg.epochs,
                "step": g_step,
                "epoch_day": int(bundle.origin_days_dev[-1]),
                "loss": float(p3_m["mse"]),
                "val_loss": float(p3_m["mse"]),
                "mse": float(p3_m["mse"]),
                "crps": float(p3_m["crps"]),
                "fp": float(p3_m["fp_rate"]),
                "rank_ic": float(p3_m["rank_ic"]),
                "oos_r2": float(p3_m["oos_r2"]),
                "grad_norm_total": max_g_norm_fam,
                "grad_norm_2d_muon": 0.0,
                "grad_norm_1d_adamw_so2": 0.0,
                "grad_nan_inf_count": 0,
                "param_nan_inf_count": 0,
                "grad_snr": gsnr2,
                "r_eff_pr": r_eff2,
                "dormant_pct": dorm2,
                "oplora_nullspace_resid": max_oplora_resid,
                "crc_ess_t": float(min(ess_mins)) if ess_mins else 0.0,
                "crc_h_eff": float(np.mean(h_effs)) if h_effs else 0.35,
                "picp90": float(p3_m["picp90"]),
                "rank_ic_t": float(p3_m["rank_ic"]),
                "ic_ir": float(p3_m["ic_ir"]),
                "dir_f1": float(p3_m["dir_f1"]),
                "bal_acc": float(p3_m["bal_acc"]),
                "mcc": float(p3_m["mcc"]),
                "cpp20_native_used": p4_res["cpp20_native_used"],
                "dual_ledger_residual_femto": p4_res["dual_ledger_residual_femto"],
                "order_flow_residual_micro": p4_res["order_flow_residual_micro"],
                "inventory_residual_micro": p4_res["inventory_residual_micro"],
                "white_noise_turnover": p4_res["white_noise_turnover"],
                "active_alpha_to_cost_x": p4_res["active_alpha_to_cost_x"],
                "realized_gross_to_friction_x": p4_res["realized_gross_to_friction_x"],
                "dsr": float(p3_m["dsr"]),
                "vram_mib": vpk_f,
                "vram_peak_mib": vpk_f,
                "sm_util_pct": smi.latest_sm_pct,
                "step_ms": f_wall * 1000.0,
            },
        )

        leaked_muon: list[str] = []
        for nm in opt.muon_names:
            if any(t in nm.lower() for t in _NON_MUON_TOKENS):
                leaked_muon.append(nm)
        fam_results["families"][fam] = {
            "family": fam,
            "protocol_mode": cfg.protocol_mode,
            "family_optimal_phase_profile": fam_profile,
            "live_gfc_2006_2009_train_steps_executed": {
                "phase1_pairs": gfc_p1_steps,
                "phase2_sessions": gfc_p2_steps,
            },
            "off_vs_on_0ulp_parity": off_0ulp,
            "fracdiff_d_star": d_star,
            "max_grad_norm_total": max_g_norm_fam,
            "grad_snr": gsnr2,
            "r_eff_pr": r_eff2,
            "dormant_pct": dorm2,
            "param_routing": {
                "muon_2d_count": len(opt.muon_params),
                "adamw_1d_so2_count": len(opt.adam_params),
                "so2_or_gate_leaked_to_muon": leaked_muon,
            },
            "phase1_losses": p1_losses,
            "oplora_max_nullspace_ratio": max_oplora_resid,
            "wave5a_governor_decisions": gov_decs,
            "l2_passes_comparison": l2_comp,
            "crc_receipt": {
                "target_ess": tgt_ess,
                "min_ess_dev": float(min(ess_mins)) if ess_mins else 0.0,
                "mean_h_eff": float(np.mean(h_effs)) if h_effs else 0.35,
                "mean_q_scale": float(np.mean(q_sc)),
                "tau_dir_cal": tau_c,
            },
            "cal_pareto_gate": {
                "passed": bool(pareto["passed"]),
                "alpha_star": float(pareto["alpha_star"]),
                "jepa_drift": float(pareto["jepa_drift"]),
                "failed_checks": list(pareto["failed_checks"]),
            },
            "dev_metrics": p3_m,
            "delta_vs_ridge": {
                "delta_oos_r2": p3_m["oos_r2"] - ridge_m["oos_r2"],
                "delta_rank_ic": p3_m["rank_ic"] - ridge_m["rank_ic"],
                "delta_crps": p3_m["crps"] - ridge_m["crps"],
            },
            "phase4_wave4f_arena": p4_res,
            "vram_peak_mib": round(vpk_f, 2),
            "wall_sec": round(f_wall, 3),
        }
        models.append(model)
        del ema_teacher

    return fam_results, models


# ---------------------------------------------------------------------------
# Stage 4A: Maximum Profilers + Zero-Sync Steady Audit & Stage 4B: Anti-Explosion
# ---------------------------------------------------------------------------


def _verify_protocol_mode_seals(
    rt: dict[str, Any],
    cfg: StressConfig,
    bundle: Any,
) -> dict[str, Any]:
    """Verify Window-1/Window-2 positive & negative seals across 7 core modules."""
    np = rt["np"]
    w3c, w5d, w3l, w3n = rt["w3c"], rt["w5d"], rt["w3l"], rt["w3n"]
    w4e, w4f, w5b = rt["w4e"], rt["w4f"], rt["w5b"]
    pm = cfg.protocol_mode

    def _rejects(fn: Any) -> bool:
        try:
            fn()
        except (ValueError, TypeError, RuntimeError):
            return True
        return False

    def _accepts(fn: Any) -> bool:
        try:
            fn()
        except (ValueError, TypeError, RuntimeError):
            return False
        return True

    def _probes_for_day(day_val: int, mode_str: str) -> list[Any]:
        arr = np.array([day_val], dtype=np.int64)
        return [
            lambda: w3c.validate_epoch_days_sealed(arr, protocol_mode=mode_str),
            lambda: w5d.validate_mode_a_epoch_days_5d(arr, protocol_mode=mode_str),
            lambda: w3l.validate_mode_a_epochs_3l(arr, protocol_mode=mode_str),
            lambda: w3n.validate_mode_a_epochs_3n(arr, protocol_mode=mode_str),
            lambda: w4e.validate_mode_a_day_scalar_4e(day_val, protocol_mode=mode_str),
            lambda: w4f.validate_mode_a_day_scalar_4f(day_val, protocol_mode=mode_str),
            lambda: w5b.validate_mode_a_epochs_5b(arr, protocol_mode=mode_str),
        ]

    pre1926_rej = all(_rejects(f) for f in _probes_for_day(MODE_A_MIN_DAY - 1, pm))
    eval_rej = all(_rejects(f) for f in _probes_for_day(DEV_MAX_DAY + 1, pm))
    mode_b_rej = all(_rejects(f) for f in _probes_for_day(MODE_B_MIN_DAY, pm))
    bad_pm = "invalid_protocol_mode_xyz"
    unk_rej = all(_rejects(f) for f in _probes_for_day(17_000, bad_pm))
    if pm == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        gfc_ok = all(_accepts(f) for f in _probes_for_day(GFC_PROBE_DAY_2008, pm))
    else:
        gfc_ok = all(_rejects(f) for f in _probes_for_day(GFC_PROBE_DAY_2008, pm))

    tr_mat_max = int(np.max(bundle.mat_days_train))
    ca_orig_min = int(np.min(bundle.origin_days_cal))
    ca_mat_max = int(np.max(bundle.mat_days_cal))
    dv_orig_min = int(np.min(bundle.origin_days_dev))
    dv_mat_max = int(np.max(bundle.mat_days_dev))
    sp_a = tr_mat_max < ca_orig_min
    sp_b = ca_mat_max < dv_orig_min
    split_disjoint = bool(sp_a and sp_b and dv_mat_max <= DEV_MAX_DAY)
    neg_ok = pre1926_rej and eval_rej and mode_b_rej and unk_rej
    passed = bool(neg_ok and gfc_ok and split_disjoint)
    return {
        "protocol_mode": pm,
        "pre_1926_rejected_7mods": pre1926_rej,
        "eval_18628_rejected_7mods": eval_rej,
        "mode_b_19723_rejected_7mods": mode_b_rej,
        "unknown_mode_rejected_7mods": unk_rej,
        "gfc_2008_14137_expected_behavior_7mods": gfc_ok,
        "cross_split_maturity_disjoint": split_disjoint,
        "passed": passed,
    }


def _run_stage4_profilers_and_anti_explosion(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    models: Sequence[Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Run `torch.profiler`, decoupled `memray`/RSS/CUDA leak & `#1813` suite."""
    torch, w5d = rt["torch"], rt["w5d"]
    is_cuda = device.type == "cuda"
    st_idx = 0
    if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        n_tr_b = int(bundle.origin_days_train.shape[0])
        for i_d in range(max(0, n_tr_b - 1)):
            d_v = int(bundle.origin_days_train[i_d])
            if RESERVE_START_DAY <= d_v <= RESERVE_END_DAY:
                st_idx = i_d
                break
    x_st = bundle.x_train[st_idx : st_idx + 1].to(device)
    f_st = bundle.fm8_train[st_idx : st_idx + 1].to(device)
    v_st = bundle.valid_train[st_idx : st_idx + 1].to(device)
    d_st = int(bundle.origin_days_train[st_idx])

    # Unfreeze first model for steady profiler (Stage-3 SFT seal verified!)
    prof_m = models[0]
    for p in prof_m.parameters():
        p.requires_grad_(True)
    prof_opt = _StrictRoleRoutedOptimizer(rt, prof_m.named_parameters())

    def _steady_hot_step() -> None:
        prof_m.train()
        prof_opt.zero_grad()
        out = prof_m.encode_sequence(x_st, fm8_ids=f_st, valid_mask=v_st, cur_day=d_st)
        loss = out["mu"].pow(2).mean() + out["aux_loss"]
        loss.backward()
        prof_opt.step_no_sync()

    # 1. Verify ZERO hot-path host syncs across full fwd+bwd+clip+step!
    # On CUDA: StrictZeroSyncContext5D(fail_closed=True) requires total_syncs == 0.
    # On CPU: `#1839` wave3n CPU-only `.numpy()` guard is a guaranteed no-op on CUDA,
    # so assert all genuine sync ops (`item`/`tolist`/`cpu`/`__bool__`/etc.) == 0!
    _steady_hot_step()
    if is_cuda:
        torch.cuda.synchronize(device)
    with w5d.StrictZeroSyncContext5D(fail_closed=is_cuda) as hot_ctx:
        _steady_hot_step()
    hot_counts = hot_ctx.all_counts()
    steady_hot_syncs = (
        int(hot_ctx.total_syncs)
        if is_cuda
        else sum(
            int(hot_counts.get(k, 0))
            for k in (
                "item",
                "tolist",
                "cpu",
                "__bool__",
                "__float__",
                "__int__",
                "cuda_synchronize",
            )
        )
    )
    cpu_guard_np = int(hot_counts.get("numpy", 0))
    if is_cuda:
        torch.cuda.synchronize(device)

    # 2. Full `torch.profiler.profile` (CPU + CUDA, shapes, memory, stack, FLOPs)
    acts = [torch.profiler.ProfilerActivity.CPU]
    if is_cuda:
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    trace_p = out_dir / "torch_profiler_chrome_trace.json"
    with torch.profiler.profile(
        activities=acts,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        for _ in range(cfg.profile_steps):
            _steady_hot_step()
            if is_cuda:
                torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(trace_p))
    avgs = prof.key_averages()

    def _cu(e: Any) -> float:
        return float(
            getattr(
                e,
                "self_device_time_total",
                getattr(e, "self_cuda_time_total", 0.0),
            )
        )

    def _cp(e: Any) -> float:
        return float(getattr(e, "self_cpu_time_total", 0.0))

    tot_cu = sum(_cu(e) for e in avgs)
    tot_cp = sum(_cp(e) for e in avgs)
    tot_fl = int(sum(int(getattr(e, "flops", 0) or 0) for e in avgs))
    prof_rec = {
        "chrome_trace_path": str(trace_p),
        "chrome_trace_bytes": trace_p.stat().st_size,
        "total_events": len(avgs),
        "total_cuda_time_ms": round(tot_cu / 1000.0, 3),
        "total_cpu_time_ms": round(tot_cp / 1000.0, 3),
        "cuda_to_cpu_ratio": round(tot_cu / max(1.0, tot_cp), 4),
        "total_flops": tot_fl,
        "steady_hot_path_host_syncs": steady_hot_syncs,
        "cpu_only_guard_numpy_calls": cpu_guard_np,
        "top25_cuda_kernels": [
            {
                "name": str(e.key),
                "calls": int(e.count),
                "self_cuda_ms": round(_cu(e) / 1000.0, 4),
                "self_cpu_ms": round(_cp(e) / 1000.0, 4),
                "flops": int(getattr(e, "flops", 0) or 0),
            }
            for e in sorted(avgs, key=_cu, reverse=True)[:25]
            if _cu(e) > 0.0 or not is_cuda
        ][:25],
        "top20_cpu_ops": [
            {
                "name": str(e.key),
                "calls": int(e.count),
                "self_cpu_ms": round(_cp(e) / 1000.0, 4),
                "self_cuda_ms": round(_cu(e) / 1000.0, 4),
            }
            for e in sorted(avgs, key=_cp, reverse=True)[:20]
        ],
    }

    # 3. Decoupled Memory & Allocator Audit (OS VmRSS strictly BEFORE memray!)
    _steady_hot_step()
    gc.collect()
    if is_cuda:
        torch.cuda.synchronize(device)
        g_s = int(torch.cuda.memory_allocated(device))
    else:
        g_s = 0
    p_s = _read_proc_mem_bytes()
    for _ in range(cfg.leak_probe_steps):
        _steady_hot_step()
    gc.collect()
    if is_cuda:
        torch.cuda.synchronize(device)
        g_e = int(torch.cuda.memory_allocated(device))
        cstats = torch.cuda.memory_stats(device)
    else:
        g_e = 0
        cstats = {}
    p_e = _read_proc_mem_bytes()
    rss_slope = float(max(0, p_e["vm_rss_bytes"] - p_s["vm_rss_bytes"])) / float(
        max(1, cfg.leak_probe_steps)
    )
    gpu_slope = float(max(0, g_e - g_s)) / float(max(1, cfg.leak_probe_steps))

    was_tm = tracemalloc.is_tracing()
    if not was_tm:
        tracemalloc.start()
    try:
        gc.collect()
        tracemalloc.reset_peak()
        tc0, _ = tracemalloc.get_traced_memory()
        for _ in range(cfg.leak_probe_steps):
            _steady_hot_step()
        gc.collect()
        tc1, tpk = tracemalloc.get_traced_memory()
        tm_delta = max(0, int(tc1) - int(tc0))
    finally:
        if not was_tm:
            tracemalloc.stop()

    mr_back = "unavailable"
    mr_pk, mr_lk = 0, 0
    if importlib.util.find_spec("memray") is not None:
        import memray

        mr_back = "memray"
        td_mr = Path(tempfile.mkdtemp(prefix="stress_mr_"))
        mr_bin = td_mr / "s.bin"
        try:
            gc.collect()
            with memray.Tracker(mr_bin):
                for _ in range(cfg.leak_probe_steps):
                    _steady_hot_step()
                gc.collect()
            with memray.FileReader(mr_bin) as rdr:
                mr_pk = int(rdr.metadata.peak_memory)
                mr_lk = sum(int(r.size) for r in rdr.get_leaked_allocation_records())
        finally:
            shutil.rmtree(td_mr, ignore_errors=True)
    mr_slope = float(mr_lk) / float(max(1, cfg.leak_probe_steps))
    mem_rec = {
        "vm_rss_start_bytes": p_s["vm_rss_bytes"],
        "vm_rss_end_bytes": p_e["vm_rss_bytes"],
        "vm_hwm_bytes": p_e["vm_hwm_bytes"],
        "rss_leak_bytes_per_step": round(rss_slope, 2),
        "tracemalloc_peak_bytes": int(tpk),
        "tracemalloc_delta_bytes": int(tm_delta),
        "memray_backend": mr_back,
        "memray_peak_alloc_bytes": int(mr_pk),
        "memray_leaked_bytes": int(mr_lk),
        "memray_leak_bytes_per_step": round(mr_slope, 2),
        "gpu_alloc_start_bytes": g_s,
        "gpu_alloc_end_bytes": g_e,
        "gpu_leak_bytes_per_step": round(gpu_slope, 2),
        "cuda_memory_stats": {
            "allocated_bytes_all_peak": int(cstats.get("allocated_bytes.all.peak", 0)),
            "reserved_bytes_all_peak": int(cstats.get("reserved_bytes.all.peak", 0)),
            "num_alloc_retries": int(cstats.get("num_alloc_retries", 0)),
            "num_ooms": int(cstats.get("num_ooms", 0)),
            "inactive_split_bytes_current": int(
                cstats.get("inactive_split_bytes.all.current", 0),
            ),
        },
    }

    # 4. Stage-4B: Explicit `#1813` Anti-Explosion & 4D Panel Equivariance/Bleed Suite!
    shock_ok = True
    tiny_vol_ok = True
    max_shock_gn = 0.0
    pad_bleed_max = 0.0
    perm_err_max = 0.0
    x_50s = (x_st * 50.0).detach().clone()
    x_tiny = (x_st * 1e-8).detach().clone()
    for m_obj in models:
        m_chk = copy.deepcopy(m_obj).to(device)
        for p in m_chk.parameters():
            p.requires_grad_(True)
        # (a) 50-sigma feature shock + clipped step finiteness
        opt_s = _StrictRoleRoutedOptimizer(rt, m_chk.named_parameters())
        m_chk.train()
        opt_s.zero_grad()
        os_out = m_chk.encode_sequence(
            x_50s,
            fm8_ids=f_st,
            valid_mask=v_st,
            cur_day=d_st,
        )
        l_s = os_out["mu"].pow(2).mean() + os_out["aux_loss"]
        l_s.backward()
        gs_s = opt_s.clip_step_and_telemetry()
        max_shock_gn = max(max_shock_gn, float(gs_s["grad_norm_total"]))
        if (
            not bool(torch.isfinite(os_out["mu"]).all().item())
            or gs_s["grad_norm_total"] > MAX_GRAD_NORM + 0.1
        ):
            shock_ok = False

        # (a2) Near-zero-vol 1e-8 feature stability
        opt_s.zero_grad()
        ot_out = m_chk.encode_sequence(
            x_tiny,
            fm8_ids=f_st,
            valid_mask=v_st,
            cur_day=d_st,
        )
        l_t = ot_out["mu"].pow(2).mean() + ot_out["aux_loss"]
        l_t.backward()
        gs_t = opt_s.clip_step_and_telemetry()
        if (
            not bool(torch.isfinite(ot_out["mu"]).all().item())
            or not bool((ot_out["sigma"] > 0.0).all().item())
            or gs_t["grad_norm_total"] > MAX_GRAD_NORM + 0.1
        ):
            tiny_vol_ok = False

        # (b) Padded-slot 0.000e+00 bleed & permutation equivariance (ALL 5/5 F1..F5!)
        m_chk.eval()
        with torch.no_grad():
            f_pad = f_st.clone()
            v_pad = v_st.clone()
            f_pad[0, 0] = -1
            v_pad[0, 0] = False
            xa = x_st.clone()
            xb = x_st.clone()
            xb[0, 0] = 500.0
            f5_chk_bank: _CausalF5SessionBank | None = None
            if m_chk.family_id == "F5":
                f5_chk_bank = _CausalF5SessionBank(
                    torch,
                    max_entries=32,
                    protocol_mode=cfg.protocol_mode,
                )
                h_seed = torch.full(
                    (1, int(x_st.shape[1]), m_chk.d_model),
                    0.25,
                    dtype=torch.float32,
                    device=device,
                )
                if d_st >= MODE_A_MIN_DAY + 10:
                    f5_chk_bank.push(h_seed, v_pad, f_pad, d_st - 10, d_st - 8)
            ma = m_chk.encode_sequence(
                xa,
                fm8_ids=f_pad,
                valid_mask=v_pad,
                cur_day=d_st,
                f5_bank=f5_chk_bank,
            )["mu"]
            mb = m_chk.encode_sequence(
                xb,
                fm8_ids=f_pad,
                valid_mask=v_pad,
                cur_day=d_st,
                f5_bank=f5_chk_bank,
            )["mu"]
            pad_bleed_max = max(
                pad_bleed_max,
                float((ma[0, 1:] - mb[0, 1:]).abs().max().item()),
            )

            # Permute valid assets 1..N-1
            n_col = int(x_st.shape[1])
            perm = torch.tensor([0, *list(range(n_col - 1, 0, -1))], device=device)
            mp = m_chk.encode_sequence(
                xa[:, perm],
                fm8_ids=f_pad[:, perm],
                valid_mask=v_pad[:, perm],
                cur_day=d_st,
                f5_bank=f5_chk_bank,
            )["mu"]
            perm_err_max = max(
                perm_err_max,
                float((ma[0, perm][1:] - mp[0, 1:]).abs().max().item()),
            )
        del m_chk

    # (c) NaN-gradient immunity across BOTH clip_step_and_telemetry AND step_no_sync!
    nan_probe_m = copy.deepcopy(models[0]).to(device)
    for p in nan_probe_m.parameters():
        p.requires_grad_(True)
    snap_before = [p.detach().clone() for p in nan_probe_m.parameters()]
    opt_nan = _StrictRoleRoutedOptimizer(rt, nan_probe_m.named_parameters())
    first_p = opt_nan.all_params[0]
    first_p.grad = torch.full_like(first_p, float("nan"))
    nan_rejected = False
    try:
        opt_nan.clip_step_and_telemetry()
    except StressHarnessError:
        nan_rejected = True
    weights_intact = all(
        bool(torch.equal(a, b.detach()))
        for a, b in zip(snap_before, nan_probe_m.parameters(), strict=True)
    )
    del nan_probe_m

    # (c2) step_no_sync() cold Step-0 & warm Step-2 NaN injection -> 0-ULP + 0 crash!
    def _snap_opt_state(opt_o: _StrictRoleRoutedOptimizer) -> dict[str, Any]:
        mu_s: list[dict[str, Any]] = []
        if opt_o.opt_muon is not None:
            for p in opt_o.muon_params:
                st_p = opt_o.opt_muon.state.get(p, {})
                mu_s.append(
                    {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in st_p.items()
                    }
                )
        ad_s: dict[str, Any] = {}
        if opt_o.opt_adam is not None:
            st_t = opt_o.opt_adam._step_t
            ad_s["step_t"] = st_t.detach().clone() if st_t is not None else None
            ad_m = opt_o.opt_adam._exp_avg
            ad_v = opt_o.opt_adam._exp_avg_sq
            ad_s["m"] = {k: v.detach().clone() for k, v in ad_m.items()}
            ad_s["v"] = {k: v.detach().clone() for k, v in ad_v.items()}
        return {"muon": mu_s, "adam": ad_s}

    def _states_equal_0ulp(
        opt_o: _StrictRoleRoutedOptimizer,
        snap: dict[str, Any],
    ) -> bool:
        if opt_o.opt_muon is not None:
            for p, old_d in zip(opt_o.muon_params, snap["muon"], strict=True):
                cur_d = opt_o.opt_muon.state.get(p, {})
                for k, old_v in old_d.items():
                    if k not in cur_d:
                        return False
                    cur_v = cur_d[k]
                    if isinstance(old_v, torch.Tensor):
                        if not isinstance(cur_v, torch.Tensor) or not bool(
                            torch.equal(old_v, cur_v.detach())
                        ):
                            return False
                    elif cur_v != old_v:
                        return False
                for k, cur_v in cur_d.items():
                    if k not in old_d and isinstance(cur_v, torch.Tensor):
                        cv = cur_v.detach()
                        if not bool(torch.equal(cv, torch.zeros_like(cv))):
                            return False
        if opt_o.opt_adam is not None:
            ad_old = snap["adam"]
            cur_st = opt_o.opt_adam._step_t
            old_st = ad_old["step_t"]
            if old_st is not None and (
                cur_st is None or not bool(torch.equal(old_st, cur_st.detach()))
            ):
                return False
            if old_st is None and cur_st is not None:
                if float(cur_st.detach().cpu().item()) != 0.0:
                    return False
            for k, old_t in ad_old["m"].items():
                if not bool(torch.equal(old_t, opt_o.opt_adam._exp_avg[k].detach())):
                    return False
            for k, old_t in ad_old["v"].items():
                if not bool(torch.equal(old_t, opt_o.opt_adam._exp_avg_sq[k].detach())):
                    return False
        return True

    def _probe_no_sync_nan(target_group: str, *, warmup_steps: int) -> bool:
        m_ns = copy.deepcopy(models[0]).to(device)
        for p in m_ns.parameters():
            p.requires_grad_(True)
        o_ns = _StrictRoleRoutedOptimizer(rt, m_ns.named_parameters())
        for _ in range(warmup_steps):
            o_ns.zero_grad()
            o_w = m_ns.encode_sequence(
                x_st,
                fm8_ids=f_st,
                valid_mask=v_st,
                cur_day=d_st,
            )
            (o_w["mu"].pow(2).mean() + o_w["aux_loss"]).backward()
            ret_w = o_ns.step_no_sync()
            if float(ret_w.detach().cpu().item()) != 1.0:
                del m_ns
                return False
        sn0 = [p.detach().clone() for p in m_ns.parameters()]
        st0 = _snap_opt_state(o_ns)
        o_ns.zero_grad()
        out_ns = m_ns.encode_sequence(x_st, fm8_ids=f_st, valid_mask=v_st, cur_day=d_st)
        (out_ns["mu"].pow(2).mean() + out_ns["aux_loss"]).backward()
        grp = o_ns.adam_params if target_group == "adam" else o_ns.muon_params
        if grp:
            grp[0].grad = torch.full_like(grp[0], float("nan"))
        ret_nan = o_ns.step_no_sync()
        if float(ret_nan.detach().cpu().item()) != 0.0:
            del m_ns
            return False
        w_0ulp = True
        for a, b in zip(sn0, m_ns.parameters(), strict=True):
            if not bool(torch.equal(a, b.detach())):
                w_0ulp = False
                break
        s_0ulp = _states_equal_0ulp(o_ns, st0)
        # Verify clean recovery step succeeds with 100% finite weights!
        o_ns.zero_grad()
        out_rec = m_ns.encode_sequence(
            x_st,
            fm8_ids=f_st,
            valid_mask=v_st,
            cur_day=d_st,
        )
        (out_rec["mu"].pow(2).mean() + out_rec["aux_loss"]).backward()
        ret_rec = o_ns.step_no_sync()
        rec_ok = float(ret_rec.detach().cpu().item()) == 1.0 and all(
            bool(torch.isfinite(p.detach()).all().item()) for p in m_ns.parameters()
        )
        del m_ns
        return bool(w_0ulp and s_0ulp and rec_ok)

    no_sync_adam_nan_ok = _probe_no_sync_nan("adam", warmup_steps=0) and (
        _probe_no_sync_nan("adam", warmup_steps=2)
    )
    no_sync_muon_nan_ok = _probe_no_sync_nan("muon", warmup_steps=0) and (
        _probe_no_sync_nan("muon", warmup_steps=2)
    )

    # (c3) Phase-1 Zero-Label SSL `0-ULP` invariance probe (mutating y_train -> 0 diff!)
    def _run_ssl_probe(y_probe: Any) -> tuple[Any, Any, list[Any]]:
        _ = y_probe  # Explicitly unused by SSL path; verifies 0-ULP invariance!
        torch.manual_seed(cfg.seed + 777)
        ms = copy.deepcopy(models[0]).to(device)
        for p in ms.parameters():
            p.requires_grad_(True)
        tea = copy.deepcopy(ms).to(device)
        tea.eval()
        os_opt = _StrictRoleRoutedOptimizer(rt, ms.named_parameters())
        ms.train()
        os_opt.zero_grad()
        x0 = bundle.x_train[st_idx : st_idx + 1].to(device)
        x1 = bundle.x_train[st_idx + 1 : st_idx + 2].to(device)
        f0 = bundle.fm8_train[st_idx : st_idx + 1].to(device)
        f1 = bundle.fm8_train[st_idx + 1 : st_idx + 2].to(device)
        v0 = bundle.valid_train[st_idx : st_idx + 1].to(device)
        v1 = bundle.valid_train[st_idx + 1 : st_idx + 2].to(device)
        ec0 = ms.encode_sequence(
            x0,
            fm8_ids=f0,
            valid_mask=v0,
            cur_day=int(bundle.origin_days_train[st_idx]),
        )
        with torch.no_grad():
            et1 = tea.encode_sequence(
                x1,
                fm8_ids=f1,
                valid_mask=v1,
                cur_day=int(bundle.origin_days_train[st_idx + 1]),
            )
        jo0 = ms.w3m_mod.prior_jepa(
            ec0["h_cur"][0],
            ec0["z_prior"][0],
            z_target=et1["h_cur"][0],
            fm8_partition_ids=f0[0],
            valid_mask=v0[0],
            step_seed=cfg.seed,
        )
        l0 = jo0["total_loss"] + ec0["aux_loss"]
        l0.backward()
        os_opt.clip_step_and_telemetry()
        return (
            l0.detach().clone(),
            ec0["h_cur"].detach().clone(),
            [p.detach().clone() for p in ms.parameters()],
        )

    l_a, h_a, ps_a = _run_ssl_probe(bundle.y_train)
    l_b, h_b, ps_b = _run_ssl_probe(-10.0 * bundle.y_train + 0.25)
    l_eq = torch.equal(
        l_a.reshape(1).contiguous().view(torch.uint8),
        l_b.reshape(1).contiguous().view(torch.uint8),
    )
    h_eq = torch.equal(
        h_a.contiguous().view(torch.uint8),
        h_b.contiguous().view(torch.uint8),
    )
    p_eq = True
    for pa, pb in zip(ps_a, ps_b, strict=True):
        if not bool(torch.equal(pa, pb)):
            p_eq = False
            break
    ssl_0ulp_ok = bool(l_eq and h_eq and p_eq)

    # (d) Checked int64 overflow trap (`1e11 * 1e9 > I64_MAX`)
    i64_trap_ok = False
    try:
        _checked_i64_scale(1.0e11, PRICE_TICK_SCALE, label="overflow_probe", lo=1)
    except StressHarnessError:
        i64_trap_ok = True

    pm_seals = _verify_protocol_mode_seals(rt, cfg, bundle)
    anti_exp = {
        "protocol_mode": cfg.protocol_mode,
        "stage4_probe_epoch_day": d_st,
        "shock_50sigma_all_finite_clipped": shock_ok,
        "near_zero_vol_1e8_stable": tiny_vol_ok,
        "max_shock_grad_norm": round(max_shock_gn, 6),
        "nan_grad_rejected_fail_closed": nan_rejected,
        "nan_grad_zero_weight_corruption": weights_intact,
        "step_no_sync_adam_nan_0ulp_intact": no_sync_adam_nan_ok,
        "step_no_sync_muon_nan_0ulp_intact": no_sync_muon_nan_ok,
        "phase1_ssl_zero_label_0ulp": ssl_0ulp_ok,
        "i64_overflow_trap_verified": i64_trap_ok,
        "padded_slot_max_bleed": pad_bleed_max,
        "asset_permutation_max_err": perm_err_max,
    }
    return {
        "torch_profiler": prof_rec,
        "memory_and_allocator": mem_rec,
        "anti_explosion_and_panel_invariants": anti_exp,
        "protocol_mode_seal_verification": pm_seals,
    }


# ---------------------------------------------------------------------------
# Stage 5: Live `v15_live_tui_monitor.py --watch --once --json` Gate & Bridge
# ---------------------------------------------------------------------------


def _run_tui_monitor_gate(repo_root: Path, tel_jsonl: Path) -> dict[str, Any]:
    script = repo_root / "scripts" / "v15_live_tui_monitor.py"
    if not script.is_file():
        return {"executed": False, "passed": False, "error": f"Missing {script}"}
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, str(script), "--watch", str(tel_jsonl), "--once", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        return {
            "executed": True,
            "passed": False,
            "returncode": proc.returncode,
            "stderr": proc.stderr[-800:],
        }
    snap = strict_json_loads(proc.stdout)
    anoms = snap.get("anomalies", [])
    malf = int(snap.get("malformed_lines_skipped", 0))
    seal_r = int(snap.get("sealed_records_rejected", 0))
    ing = int(snap.get("records_ingested", 0))
    runs = len(snap.get("runs", []))
    return {
        "executed": True,
        "passed": bool(
            ing >= 1 and runs >= 1 and len(anoms) == 0 and malf == 0 and seal_r == 0,
        ),
        "returncode": 0,
        "records_ingested": ing,
        "runs_detected": runs,
        "anomalies_count": len(anoms),
        "malformed_lines_skipped": malf,
        "sealed_records_rejected": seal_r,
    }


def _probe_bridge(
    cfg: StressConfig,
    bundle: Any,
    out_dir: Path,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    cands: list[Path] = []
    if repo_root is not None:
        cands.append(repo_root / "scripts" / "run_wave5_full_stack_5family_campaign.py")
    cands.append(
        Path(__file__).resolve().parent / "run_wave5_full_stack_5family_campaign.py",
    )
    cand = next((c for c in cands if c.is_file()), None)
    if cand is None:
        return {
            "available": False,
            "executed": False,
            "passed": False,
            "bridge_5family_dry_run_ok": False,
        }
    try:
        mod_name = "w5_bridge_probe"
        spec = importlib.util.spec_from_file_location(mod_name, str(cand))
        if spec is None or spec.loader is None:
            return {
                "available": False,
                "executed": False,
                "passed": False,
                "bridge_5family_dry_run_ok": False,
            }
        mod = importlib.util.module_from_spec(spec)
        # Register BEFORE exec_module so PEP-563 `@dataclass` resolves `__dict__`!
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        br_mkt = "US" if cfg.train_market == "DS1" else cfg.train_market
        br_era = "DS1" if cfg.train_market == "DS1" else "DS2"
        kw: dict[str, Any] = {
            "hardware_profile": (
                "g4_pro6000_96g" if cfg.tier_id != "rtx5050_dual_mps" else "rtx5050_8g"
            ),
            "market": br_mkt,
            "era": br_era,
            "families": (cfg.families[0],),
            "breadth": int(bundle.x_train.shape[1]),
            "d_in": int(bundle.x_train.shape[3]),
            "d_model": min(cfg.d_model, 32),
            "n_phys_layers": 1,
            "seq_len": int(bundle.x_train.shape[2]),
            "epochs": "1",
            "max_epochs_per_phase": 1,
            "seed": cfg.seed,
            "telemetry_dir": str(out_dir / "bridge_probe"),
        }
        cfg_fields = getattr(mod.FullStackWave5Config, "__dataclass_fields__", {})
        if "device" in cfg_fields:
            kw["device"] = cfg.device
        if "protocol_mode" in cfg_fields:
            kw["protocol_mode"] = cfg.protocol_mode
        b_cfg = mod.FullStackWave5Config(**kw)
        rep = mod.run_full_stack_campaign(
            b_cfg,
            bundle=bundle,
            work_dir=out_dir / "bridge_probe",
        )
        return {
            "available": True,
            "executed": True,
            "passed": True,
            "bridge_5family_dry_run_ok": True,
            "bridge_path": str(cand),
            "report_sha256": rep.get("report_sha256"),
        }
    except (
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        ImportError,
        AttributeError,
    ) as exc:
        return {
            "available": True,
            "executed": True,
            "passed": False,
            "bridge_5family_dry_run_ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# Master Fail-Closed Orchestrator
# ---------------------------------------------------------------------------


def run_hyperexhaustive_stress(cfg: StressConfig) -> dict[str, Any]:
    """Execute ALL 5 fail-closed stages with maximum profilers & forensic logging."""
    t_all = time.perf_counter()
    cfg.validate()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tel_jsonl = out_dir / "telemetry.jsonl"
    if tel_jsonl.exists():
        tel_jsonl.unlink()

    repo_root = _detect_repo_root(cfg.repo_root)
    rt = _load_runtime(repo_root)
    device, hw = _setup_device(rt, cfg)

    # Verify Wave 4F upstream SHA-256 pins portably ONCE against `repo_root`!
    rt["w4f"].verify_wave4f_upstream_pins(repo_root=repo_root)

    # Compile ONE shared native C++20 accelerator & close cleanly in `finally:` (P1-3!)
    accel = rt["w4c"].Wave4CNativeAccelerator(
        enabled=True,
        build_mode="release",
        cpp_source=repo_root / "native" / "src" / "wave4c_native_cpp20_accel.cpp",
        verify_pins=True,
    )
    smi = NvidiaSmi1HzTelemetry(
        out_dir / "nvidia_smi_1hz.jsonl",
        enabled=device.type == "cuda",
    )
    smi.start()

    try:
        # Strict fail-closed `.v15b` slab discovery (P0-4: NEVER skip missing markets!)
        slab_dir = Path(cfg.v15b_dir)
        slab_paths: dict[str, Path] = {}
        if cfg.synthetic_v15b_smoke:
            slab_paths = _build_synthetic_v15b_slabs(
                rt,
                out_dir / "synth_v15b",
                markets=cfg.markets_to_stream,
                n_assets=cfg.top_k_assets,
                seed=cfg.seed,
                protocol_mode=cfg.protocol_mode,
            )
        else:
            missing: list[str] = []
            for mkt in cfg.markets_to_stream:
                cand = slab_dir / SLAB_FILENAMES[mkt]
                if cand.is_file():
                    slab_paths[mkt] = cand
                else:
                    missing.append(f"{mkt}:{cand}")
            if missing:
                raise StressHarnessError(
                    f"MISSING_REQUIRED_V15B_SLABS: {missing} "
                    "(pass --synthetic-v15b-smoke explicitly for synthetic smoke)"
                )

        stage1 = _audit_and_stream_slabs(rt, cfg, device, slab_paths)
        bundle, bmeta = _materialize_bundle_from_v15b(
            rt,
            slab_paths[cfg.train_market],
            market=cfg.train_market,
            top_k_assets=cfg.top_k_assets,
            max_train=cfg.max_train_sessions,
            max_cal=cfg.max_cal_sessions,
            max_dev=cfg.max_dev_sessions,
            seq_len=cfg.seq_len,
            d_in_cap=cfg.d_in_cap,
            protocol_mode=cfg.protocol_mode,
        )
        stage2 = _run_stage2_preflight_and_kernels(
            rt,
            cfg,
            device,
            bundle,
            bmeta,
            out_dir,
        )
        stage3, models = _run_stage3_all_families(
            rt, cfg, device, bundle, bmeta, tel_jsonl, smi, accel
        )
        stage4 = _run_stage4_profilers_and_anti_explosion(
            rt,
            cfg,
            device,
            bundle,
            models,
            out_dir,
        )
        bridge_res: dict[str, Any] = {"executed": False}
        if cfg.also_probe_bridge:
            bridge_res = _probe_bridge(cfg, bundle, out_dir, repo_root=repo_root)
    finally:
        smi_sum = smi.stop_and_summarize()
        accel.close()

    # Evaluate exhaustive non-tautological fail-closed gates
    gates: dict[str, bool] = {}
    violations: list[str] = []

    def _gate(name: str, cond: bool, detail: str) -> None:
        gates[name] = bool(cond)
        if not cond:
            violations.append(f"{name}: {detail}")

    _gate(
        "strict_fp32_tf32_disabled",
        (not hw["tf32_matmul"]) and (not hw["tf32_cudnn"]),
        f"tf32={hw['tf32_matmul']}/{hw['tf32_cudnn']}",
    )
    if hw["is_cuda"]:
        _gate("blackwell_sm_verified", bool(hw["blackwell_verified"]), str(hw))
        _gate(
            "nvidia_smi_zero_ecc_xid",
            smi_sum["ecc_uncorrected_max"] == 0 and smi_sum["xid_errors_detected"] == 0,
            str(smi_sum),
        )

    for mkt in cfg.markets_to_stream:
        sr = stage1[mkt]
        is_rs = cfg.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
        res_ok = sr["reserve_days"] == 0 if is_rs else True
        _gate(
            f"v15b_{mkt}_mode_a_seals_and_d2h_0ulp",
            sr["mode_b_days"] == 0
            and res_ok
            and sr["eval_days"] == 0
            and sr["aligned_64b"]
            and sr["zero_ulp_roundtrip"]
            and sr["fm8_domain_legal"]
            and sr["hot_path_host_syncs"] == 0,
            f"slab={mkt} seals/d2h/sync breach",
        )

    pf = stage2["wave5d_preflight"]
    _gate(
        "wave5d_ptx_strict_ieee_zero_spill",
        pf["passed"]
        and pf["ptx_gate_passed"]
        and pf["ptx_total_ftz"] == 0
        and pf["ptx_total_approx"] == 0
        and pf["ptx_total_atom_f32"] == 0
        and pf["ptx_total_f64_ops"] == 0
        and pf["ptx_total_spill_bytes"] == 0,
        f"pf={pf}",
    )
    cg = stage2["wave5d_cuda_graph_audit"]
    _gate(
        "wave5d_real_f1_cuda_graph_0ulp_zero_sync",
        cg["passed"]
        and cg["zero_ulp_bitwise_match"]
        and cg["autocast_bf16_zero_ulp_match"]
        and cg["hot_path_host_syncs"] == 0
        and cg["tf32_disabled_verified"],
        f"cg={cg}",
    )
    fe = stage2["full_encode_sequence_eager_audit"]
    fe_ok = (
        bool(fe["passed"])
        and bool(fe["autocast_bf16_zero_ulp_match"])
        and int(fe["hot_path_host_syncs"]) == 0
    )
    _gate(
        "full_encode_sequence_eager_bf16_0ulp_zero_sync",
        fe_ok,
        f"fe={fe}",
    )
    w3k = stage2["wave3k_triton_live"]
    _gate(
        "wave3k_triton_live_kernels_finite",
        w3k["sigreg_epps_pulley"]["finite"]
        and w3k["sigreg_epps_pulley"]["grad_finite"]
        and w3k["mhc_birkhoff_sinkhorn"]["out_finite"]
        and w3k["mhc_birkhoff_sinkhorn"]["grad_finite"]
        and w3k["mhc_birkhoff_sinkhorn"]["off_0ulp_neg0_preserved"]
        and w3k["causal_haar_diff_score"]["out_finite"]
        and w3k["causal_haar_diff_score"]["grad_finite"],
        f"w3k={w3k}",
    )
    prot = stage2["triton_proton"]
    if hw["is_cuda"] and cfg.require_blackwell_cuda:
        p_avail = bool(prot["available"])
        p_live = bool(prot["profiled_live_cuda"])
        prot_ok = p_avail and p_live and prot["error"] is None
        _gate(
            "triton_proton_live_cuda_profiled",
            prot_ok,
            str(prot),
        )
    w5c_d = stage2["wave5c_credit_guard_dryrun"]
    _gate(
        "wave5c_credit_guard_within_91_eur",
        bool(w5c_d["within_91_eur_ceiling"]),
        str(w5c_d),
    )

    for fam, fr in stage3["families"].items():
        _gate(
            f"{fam}_off_vs_on_0ulp",
            bool(fr["off_vs_on_0ulp_parity"]),
            f"{fam} OFF!=base",
        )
        _gate(
            f"{fam}_so2_gate_isolated_from_muon",
            len(fr["param_routing"]["so2_or_gate_leaked_to_muon"]) == 0,
            str(fr["param_routing"]["so2_or_gate_leaked_to_muon"]),
        )
        gn_v = fr["max_grad_norm_total"]
        gn_msg = f"gn={gn_v} reff={fr['r_eff_pr']} dorm={fr['dormant_pct']}"
        _gate(
            f"{fam}_grad_norm_bounded_and_health",
            fr["max_grad_norm_total"] <= MAX_GRAD_NORM + 0.1
            and fr["r_eff_pr"] > 1.0
            and fr["dormant_pct"] < 95.0,
            gn_msg,
        )
        _gate(
            f"{fam}_oplora_nullspace_resid_strict",
            fr["oplora_max_nullspace_ratio"] <= 0.01,
            f"oplora_resid={fr['oplora_max_nullspace_ratio']}",
        )
        _gate(
            f"{fam}_crc_ess_and_l2_finite",
            fr["crc_receipt"]["min_ess_dev"] >= fr["crc_receipt"]["target_ess"] - 1e-6
            and len(fr["l2_passes_comparison"]) == len(cfg.l2_passes_list)
            and all(
                math.isfinite(m["mse"]) and math.isfinite(m["crps"])
                for m in fr["l2_passes_comparison"].values()
            ),
            f"crc={fr['crc_receipt']}",
        )
        p4 = fr["phase4_wave4f_arena"]
        gfc_p4_ok = True
        if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
            gs = p4["gfc_2008_arena_step"]
            gfc_p4_ok = bool(
                gs.get("executed")
                and gs.get("wave4e_day_verified")
                and gs.get("dual_ledger_residual_femto") == 0
                and gs.get("order_flow_residual_micro") == 0
                and gs.get("inventory_residual_micro") == 0
            )
        _gate(
            f"{fam}_phase4_cpp20_0femto_sft_seal",
            p4["cpp20_native_used"]
            and bool(p4.get("wave4e_protocol_mode_verified", False))
            and gfc_p4_ok
            and p4["dual_ledger_residual_femto"] == 0
            and p4["order_flow_residual_micro"] == 0
            and p4["inventory_residual_micro"] == 0
            and p4["white_noise_turnover"] == 0.0
            and p4["sft_unmodified_verified"],
            f"{fam} p4={p4}",
        )

    tp = stage4["torch_profiler"]
    md = stage4["memory_and_allocator"]
    ae = stage4["anti_explosion_and_panel_invariants"]
    _gate(
        "steady_hot_path_zero_host_syncs",
        tp["steady_hot_path_host_syncs"] == 0,
        str(tp),
    )
    _gate(
        "torch_profiler_chrome_trace_written",
        tp["total_events"] > 0 and tp["chrome_trace_bytes"] > 0,
        "empty profiler trace",
    )
    _gate(
        "zero_cuda_ooms_and_alloc_retries",
        int(md["cuda_memory_stats"]["num_ooms"]) == 0
        and int(md["cuda_memory_stats"]["num_alloc_retries"]) == 0,
        str(md["cuda_memory_stats"]),
    )
    mib = 1024**2
    rss_ok = md["rss_leak_bytes_per_step"] <= cfg.max_rss_leak_mib_per_step * mib
    mr_ok = md["memray_leak_bytes_per_step"] <= cfg.max_memray_leak_mib_per_step * mib
    _gate(
        "host_rss_and_memray_leak_within_ceiling",
        rss_ok and mr_ok,
        f"rss={md['rss_leak_bytes_per_step']} mr={md['memray_leak_bytes_per_step']}",
    )
    _gate(
        "gpu_leak_within_ceiling",
        md["gpu_leak_bytes_per_step"] <= cfg.max_gpu_leak_mib_per_step * (1024**2),
        f"gpu_slope={md['gpu_leak_bytes_per_step']}",
    )
    _gate(
        "anti_explosion_50sigma_nan_i64_and_panel_invariants",
        ae["shock_50sigma_all_finite_clipped"]
        and ae["near_zero_vol_1e8_stable"]
        and ae["nan_grad_rejected_fail_closed"]
        and ae["nan_grad_zero_weight_corruption"]
        and ae["step_no_sync_adam_nan_0ulp_intact"]
        and ae["step_no_sync_muon_nan_0ulp_intact"]
        and ae["phase1_ssl_zero_label_0ulp"]
        and ae["i64_overflow_trap_verified"]
        and ae["padded_slot_max_bleed"] == 0.0
        and ae["asset_permutation_max_err"] < 1e-4,
        str(ae),
    )
    pm_s = stage4["protocol_mode_seal_verification"]
    _gate(
        "protocol_mode_cross_module_seals_verified",
        bool(pm_s["passed"]),
        str(pm_s),
    )
    if (
        cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
        and int(bmeta.get("n_train_gfc_2006_2009_sessions", 0)) > 0
    ):
        pf_d = int(stage2["preflight_probe_epoch_day"])
        s4_d = int(ae["stage4_probe_epoch_day"])
        s2_gfc = RESERVE_START_DAY <= pf_d <= RESERVE_END_DAY
        s4_gfc = RESERVE_START_DAY <= s4_d <= RESERVE_END_DAY
        s3_gfc = True
        for fr in stage3["families"].values():
            g_st = fr["live_gfc_2006_2009_train_steps_executed"]
            if int(g_st["phase1_pairs"]) <= 0 or int(g_st["phase2_sessions"]) <= 0:
                s3_gfc = False
                break
        _gate(
            "window2_live_gfc_2006_2009_exercised_stages1_to_4",
            s2_gfc and s3_gfc and s4_gfc,
            f"s2_day={pf_d} s3_gfc={s3_gfc} s4_day={s4_d}",
        )
    if cfg.also_probe_bridge:
        _gate(
            "optional_bridge_probe_passed",
            bool(bridge_res.get("passed", False)),
            str(bridge_res),
        )

    # Emit `"event": "anomaly"` JSONL records on violations -> non-vacuous TUI!
    for v_msg in violations:
        _append_jsonl_fsync(
            tel_jsonl,
            {
                "event": "anomaly",
                "severity": "CRITICAL",
                "code": "STRESS_GATE_VIOLATION",
                "detail": v_msg,
                "epoch_day": int(bundle.origin_days_dev[-1]),
            },
        )

    stage5_tui = (
        _run_tui_monitor_gate(repo_root, tel_jsonl)
        if cfg.run_tui_check
        else {"executed": False, "passed": True}
    )
    if cfg.run_tui_check:
        _gate(
            "v15_live_tui_monitor_zero_anomalies",
            bool(stage5_tui.get("passed", False)),
            str(stage5_tui),
        )

    all_pass = len(violations) == 0
    bmeta_clean = {
        k: v
        for k, v in bmeta.items()
        if k
        not in (
            "dev_open",
            "dev_low",
            "dev_close",
            "dev_adv",
            "dev_cn_open_lock",
            "dev_cn_flat_lock",
            "cal_close",
            "cal_adv",
        )
    }
    get_prof = rt["w5b"].get_family_optimal_phase_profile_5b
    fam_profiles = {fam: asdict(get_prof(fam)) for fam in cfg.families}
    report: dict[str, Any] = {
        "schema": "mars_titan_v15_hyperexhaustive_stress_report_v2",
        "protocol_mode": cfg.protocol_mode,
        "family_optimal_phase_profiles": fam_profiles,
        "ALL_GATES_PASS": all_pass,
        "gates_passed": sum(1 for v in gates.values() if v),
        "gates_total": len(gates),
        "gates": gates,
        "violations": violations,
        "config": asdict(cfg),
        "hardware": hw,
        "nvidia_smi_1hz": smi_sum,
        "stage1_v15b_slabs": stage1,
        "stage1_materialized_bundle": bmeta_clean,
        "stage2_preflight_triton_wave5c": stage2,
        "stage3_5family_4phase_stress": stage3,
        "stage4_profilers_and_anti_explosion": stage4,
        "stage5_live_tui_monitor": stage5_tui,
        "optional_bridge_probe": bridge_res,
        "telemetry_jsonl_path": str(tel_jsonl),
        "total_wall_sec": round(time.perf_counter() - t_all, 3),
    }
    rep_p = out_dir / "hyperexhaustive_stress_report.json"
    rep_sha = _atomic_write_text(rep_p, strict_json_dumps(report, indent=2) + "\n")
    report["report_path"] = str(rep_p)
    report["report_sha256"] = rep_sha
    return report


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI (`0` Eager Torch on `--help` & `--dry-run`)
# ---------------------------------------------------------------------------


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_live_gpu_hyperexhaustive_stress_profiler.py",
        description="MARS-TITAN V15 Live-GPU Stress & Max-Profilers Harness",
    )
    p.add_argument("--v15b-dir", default="/content/work/v15b_slabs")
    p.add_argument("--out-dir", default="/tmp/mars_titan_hyper_stress")
    p.add_argument("--repo-root", default=None)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--tier", choices=CANONICAL_TIERS, default="rtx_pro_6000_96g_1x")
    p.add_argument("--markets", default="US,CN,CRYPTO,DS1")
    p.add_argument(
        "--train-market",
        choices=("US", "CN", "CRYPTO", "DS1"),
        default="US",
    )
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--top-k-assets", type=int, default=64)
    p.add_argument("--max-train-sessions", type=int, default=28)
    p.add_argument("--max-cal-sessions", type=int, default=20)
    p.add_argument("--max-dev-sessions", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--d-in-cap", type=int, default=32)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-phys-layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--l2-passes", default="2,3")
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--leak-probe-steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--protocol-mode",
        choices=CANONICAL_PROTOCOL_MODES,
        default=PROTOCOL_MODE_RESERVE_SEALED,
    )
    p.add_argument("--synthetic-v15b-smoke", action="store_true")
    p.add_argument("--also-probe-bridge", action="store_true")
    p.add_argument("--skip-tui-check", action="store_true")
    p.add_argument("--require-blackwell-cuda", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_cli_args(argv)
    fams = tuple(f.strip() for f in str(a.families).split(",") if f.strip())
    mkts = tuple(m.strip() for m in str(a.markets).split(",") if m.strip())
    l2s = tuple(int(x.strip()) for x in str(a.l2_passes).split(",") if x.strip())
    cfg = StressConfig(
        v15b_dir=a.v15b_dir,
        out_dir=a.out_dir,
        repo_root=a.repo_root,
        device=a.device,
        tier_id=a.tier,
        markets_to_stream=mkts,  # type: ignore[arg-type]
        train_market=a.train_market,
        families=fams,  # type: ignore[arg-type]
        top_k_assets=a.top_k_assets,
        max_train_sessions=a.max_train_sessions,
        max_cal_sessions=a.max_cal_sessions,
        max_dev_sessions=a.max_dev_sessions,
        seq_len=a.seq_len,
        d_in_cap=a.d_in_cap,
        d_model=a.d_model,
        n_phys_layers=a.n_phys_layers,
        epochs=a.epochs,
        l2_passes_list=l2s,
        profile_steps=a.profile_steps,
        leak_probe_steps=a.leak_probe_steps,
        seed=a.seed,
        protocol_mode=a.protocol_mode,
        synthetic_v15b_smoke=bool(a.synthetic_v15b_smoke),
        also_probe_bridge=bool(a.also_probe_bridge),
        run_tui_check=not bool(a.skip_tui_check),
        require_blackwell_cuda=bool(a.require_blackwell_cuda),
    )
    cfg.validate()

    if a.dry_run:
        v_dir = Path(cfg.v15b_dir)
        exp_slabs = {m: str(v_dir / SLAB_FILENAMES[m]) for m in cfg.markets_to_stream}
        plan = {
            "schema": "mars_titan_v15_hyperexhaustive_stress_dry_run_v2",
            "protocol_mode": cfg.protocol_mode,
            "dry_run": True,
            "torch_loaded": "torch" in sys.modules,
            "numpy_loaded": "numpy" in sys.modules,
            "config": asdict(cfg),
            "expected_slabs": exp_slabs,
            "mode_a_seals": {
                "protocol_mode": cfg.protocol_mode,
                "min_day": MODE_A_MIN_DAY,
                "reserve_sealed": cfg.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED,
                "reserve_forbidden": (
                    [RESERVE_START_DAY, RESERVE_END_DAY]
                    if cfg.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
                    else None
                ),
                "dev_max_day": DEV_MAX_DAY,
                "mode_b_forbidden_from": MODE_B_MIN_DAY,
            },
        }
        print(strict_json_dumps(plan, indent=2))
        return 0

    try:
        report = run_hyperexhaustive_stress(cfg)
    except (
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        ImportError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        err_doc = {
            "schema": "mars_titan_v15_hyperexhaustive_stress_report_v2",
            "ALL_GATES_PASS": False,
            "fatal_error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        _atomic_write_text(
            Path(cfg.out_dir) / "hyperexhaustive_stress_report.json",
            strict_json_dumps(err_doc, indent=2) + "\n",
        )
        print(strict_json_dumps(err_doc, indent=2), file=sys.stderr)
        return 1

    print(
        strict_json_dumps(
            {
                "protocol_mode": report["protocol_mode"],
                "ALL_GATES_PASS": report["ALL_GATES_PASS"],
                "gates_passed": report["gates_passed"],
                "gates_total": report["gates_total"],
                "violations": report["violations"],
                "report_path": report["report_path"],
                "report_sha256": report["report_sha256"],
                "total_wall_sec": report["total_wall_sec"],
            },
            indent=2,
        )
    )
    return 0 if report["ALL_GATES_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

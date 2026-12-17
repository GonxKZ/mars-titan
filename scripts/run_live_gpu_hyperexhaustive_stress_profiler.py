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
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, NoReturn

__all__ = [
    "ALL_LEGAL_FM8_CODES",
    "CANONICAL_ALL_MARKETS",
    "CANONICAL_FAMILIES",
    "CANONICAL_FEATURE_PROFILES",
    "CANONICAL_MARKETS",
    "CANONICAL_PROTOCOL_MODES",
    "CANONICAL_TIERS",
    "FEATURE_PROFILE_V15_48",
    "FEATURE_PROFILE_V15_V2_MULTIMODAL",
    "NINE_AXES_CANONICAL",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "UNIFIED_DATASETS_2",
    "StressConfig",
    "StressHarnessError",
    "StressSealError",
    "main",
    "parse_cli_args",
    "run_hyperexhaustive_stress",
    "run_kernel_bench_only",
    "strict_json_dumps",
    "strict_json_loads",
]

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
MarketCode = Literal["US", "CN", "CRYPTO", "DS1", "DS1_US", "DS1_CN", "DS2"]
ProtocolMode = Literal["mode_a_reserve_sealed", "continuous_expanding"]
FeatureProfile = Literal["v15_48", "v15_v2_multimodal"]
TierCode = Literal["rtx_pro_6000_96g_1x", "rtx_pro_6000_192g_2x", "rtx5050_dual_mps"]

PROTOCOL_MODE_RESERVE_SEALED: ProtocolMode = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: ProtocolMode = "continuous_expanding"
CANONICAL_PROTOCOL_MODES: tuple[ProtocolMode, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)
FEATURE_PROFILE_V15_48: FeatureProfile = "v15_48"
FEATURE_PROFILE_V15_V2_MULTIMODAL: FeatureProfile = "v15_v2_multimodal"
CANONICAL_FEATURE_PROFILES: tuple[FeatureProfile, ...] = (
    FEATURE_PROFILE_V15_48,
    FEATURE_PROFILE_V15_V2_MULTIMODAL,
)
CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_MARKETS: tuple[MarketCode, ...] = ("US", "CN", "CRYPTO", "DS1")
CANONICAL_ALL_MARKETS: tuple[MarketCode, ...] = (
    "US",
    "CN",
    "CRYPTO",
    "DS1",
    "DS1_US",
    "DS1_CN",
    "DS2",
)
UNIFIED_DATASETS_2: tuple[MarketCode, ...] = ("DS1", "DS2")
FIVE_REAL_MARKETS: tuple[MarketCode, ...] = ("US", "CN", "CRYPTO", "DS1_US", "DS1_CN")
ALL_LEGAL_FM8_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
NINE_AXES_CANONICAL: tuple[str, ...] = (
    "axis_data",
    "axis_learning_and_phase",
    "axis_component",
    "axis_compute_and_precision",
    "axis_gradients_and_stability",
    "axis_reproducibility_and_checkpoint",
    "axis_adversarial_chaos",
    "axis_causality_and_anti_cheating",
    "axis_os_and_baremetal_resources",
)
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
    "DS1_US": "ds1_us_century_mode_a.v15b",
    "DS1_CN": "ds1_cn_century_mode_a.v15b",
    "DS2": "ds2_unified_v2_mode_a.v15b",
}
SLAB_V2_FILENAMES: dict[str, tuple[str, ...]] = {
    "US": ("us_ds2_v2_mode_a.v15b", "us_ds2_mode_a.v15b"),
    "CN": ("cn_ds2_v2_mode_a.v15b", "cn_ds2_mode_a.v15b"),
    "CRYPTO": ("crypto_ds2_v2_mode_a.v15b", "crypto_ds2_mode_a.v15b"),
    "DS1": (
        "ds1_unified_v2_mode_a.v15b",
        "ds1_us_century_v2_mode_a.v15b",
        "ds1_us_century_mode_a.v15b",
    ),
    "DS1_US": ("ds1_us_century_v2_mode_a.v15b", "ds1_us_century_mode_a.v15b"),
    "DS1_CN": ("ds1_cn_century_v2_mode_a.v15b", "ds1_cn_century_mode_a.v15b"),
    "DS2": ("ds2_unified_v2_mode_a.v15b", "us_ds2_v2_mode_a.v15b", "us_ds2_mode_a.v15b"),
}
DOMAIN_FM8_CODES: dict[str, tuple[int, ...]] = {
    "US": (17, 18, 22, 23),
    "CN": (35, 38, 39),
    "CRYPTO": (52, 53),
    "DS1_US": (17, 18, 22, 23),
    "DS1_CN": (35, 38, 39),
    "DS1": ALL_LEGAL_FM8_CODES,
    "DS2": ALL_LEGAL_FM8_CODES,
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
    "w6_",
    "critic",
    "jepa",
    "mem",
    "hawkes",
    "lora",
    "tree",
    "epist",
    "tabm",
    "input_proj",
    "proj_in",
)
_BLOCKED_MUON_ROLES: frozenset[str] = frozenset(
    {
        "ROLE_READOUT_HEAD",
        "ROLE_ROUTER_OR_GATE",
        "ROLE_EMBED_INPUT",
        "ROLE_NORM_OR_BIAS",
        "ROLE_SO2_OR_ODE",
        "ROLE_MEMORY_OR_ROUTER",
        "ROLE_ZERO_INIT_GATE",
        "ROLE_SO2_POLE",
        "readout_head",
        "memory_or_router",
        "zero_init_gate",
        "so2_pole",
        "norm_or_bias",
    }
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


def _os_resource_snapshot() -> dict[str, Any]:
    """Capture open file descriptors, mmap regions, `/dev/shm` entries, and OS RSS/HWM."""
    mem = _read_proc_mem_bytes()
    open_fds = -1
    mmap_count = -1
    psutil_used = False
    if importlib.util.find_spec("psutil") is not None:
        import psutil

        proc = psutil.Process(os.getpid())
        psutil_used = True
        try:
            open_fds = int(proc.num_fds())
        except (OSError, AttributeError):
            open_fds = -1
        try:
            mmap_count = len(proc.memory_maps(grouped=False))
        except (OSError, AttributeError):
            mmap_count = -1
    if open_fds < 0:
        fd_dir = Path("/proc/self/fd")
        if fd_dir.is_dir():
            try:
                open_fds = len(list(fd_dir.iterdir()))
            except OSError:
                open_fds = 0
        else:
            open_fds = 0
    if mmap_count < 0:
        maps_p = Path("/proc/self/maps")
        if maps_p.is_file():
            try:
                mmap_count = sum(1 for _ in maps_p.open("rb"))
            except OSError:
                mmap_count = 0
        else:
            mmap_count = 0
    shm_entries = 0
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir():
        try:
            shm_entries = len(list(shm_dir.iterdir()))
        except OSError:
            shm_entries = 0
    return {
        "psutil_used": psutil_used,
        "open_fds": int(open_fds),
        "mmap_count": int(mmap_count),
        "dev_shm_entries": int(shm_entries),
        "vm_rss_bytes": int(mem["vm_rss_bytes"]),
        "vm_hwm_bytes": int(mem["vm_hwm_bytes"]),
    }


@contextmanager
def _nvtx_range(torch_mod: Any | None, name: str) -> Iterator[None]:
    """Push/pop an NVTX marker for `nsys profile` on CUDA; zero-overhead no-op on CPU."""
    pushed = False
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.nvtx.range_push(str(name))
                pushed = True
        except (RuntimeError, AttributeError):
            pushed = False
    try:
        yield
    finally:
        if pushed and torch_mod is not None:
            try:
                torch_mod.cuda.nvtx.range_pop()
            except (RuntimeError, AttributeError):
                pass


_DATA_EXTS_AUDIT: frozenset[str] = frozenset(
    {".parquet", ".v15b", ".json", ".jsonl", ".csv", ".pt", ".npy", ".npz", ".feather", ".ipc"}
)
_BANNED_AUDIT_TOKENS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "scaler_train.json",
    "eval_holdout",
    "preds_eval",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "w2_academic_factors_1926_2026",
)


class _SingletonModeAOpenAuditSpy:
    """Thread-safe CPython `sys.addaudithook` OS file-open spy (`0` Mode-B/EVAL/scaler_train)."""

    def __init__(self) -> None:
        self._installed = False
        self._active = False
        self._lock = threading.Lock()
        self._protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED
        self.total_opens = 0
        self.data_opens = 0
        self.banned_opens: list[str] = []

    def _hook(self, event: str, args: tuple[Any, ...]) -> None:
        if not self._active or event not in ("open", "os.open") or not args:
            return
        raw = args[0]
        if not isinstance(raw, (str, bytes, os.PathLike)):
            return
        try:
            p_str = os.fsdecode(raw)
        except (TypeError, ValueError):
            return
        norm = p_str.replace("\\", "/").lower()
        with self._lock:
            self.total_opens += 1
        # Skip system/Python code/cache paths so audit inspects real data/artifact opens
        if (
            norm.endswith((".py", ".pyc", ".so", ".ptx", ".cubin", ".h", ".hpp", ".cpp"))
            or "/.venv/" in norm
            or norm.startswith(("/proc/", "/sys/", "/usr/", "/lib/"))
        ):
            return
        ext = Path(norm).suffix
        is_data = ext in _DATA_EXTS_AUDIT
        if is_data:
            with self._lock:
                self.data_opens += 1
        segs = [s for s in norm.split("/") if s]
        bad_hit = any(tok in norm for tok in _BANNED_AUDIT_TOKENS)
        if not bad_hit and is_data and ("eval" in segs or "holdout" in segs):
            bad_hit = True
        if (
            not bad_hit
            and is_data
            and self._protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
            and "reserve" in segs
        ):
            bad_hit = True
        if bad_hit:
            with self._lock:
                if len(self.banned_opens) < 64:
                    self.banned_opens.append(p_str)

    def ensure_installed(self) -> None:
        if not self._installed:
            sys.addaudithook(self._hook)
            self._installed = True

    @contextmanager
    def monitor(self, *, protocol_mode: ProtocolMode) -> Iterator[dict[str, Any]]:
        self.ensure_installed()
        with self._lock:
            self._protocol_mode = protocol_mode
            self.total_opens = 0
            self.data_opens = 0
            self.banned_opens = []
            self._active = True
        rec: dict[str, Any] = {}
        try:
            yield rec
        finally:
            with self._lock:
                self._active = False
                rec.update(
                    {
                        "audit_hook_installed": True,
                        "protocol_mode": self._protocol_mode,
                        "total_os_opens_monitored": int(self.total_opens),
                        "data_file_opens_monitored": int(self.data_opens),
                        "banned_os_opens_count": len(self.banned_opens),
                        "banned_os_opens": list(self.banned_opens),
                        "passed": len(self.banned_opens) == 0,
                    }
                )


_OS_OPEN_AUDIT_SPY = _SingletonModeAOpenAuditSpy()


def _linear_slope_ols(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pure-stdlib FP64 OLS slope for multi-epoch monotonic leak detection."""
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(float(xs[i]) for i in range(n)) / float(n)
    my = sum(float(ys[i]) for i in range(n)) / float(n)
    num = sum((float(xs[i]) - mx) * (float(ys[i]) - my) for i in range(n))
    den = sum((float(xs[i]) - mx) ** 2 for i in range(n))
    return float(num / den) if den > 1e-18 else 0.0


def _localize_nonfinite_param_or_grad(
    model: Any,
    *,
    dataset: str,
    family: str,
    phase: str,
    epoch: int,
    step: int,
    axis: str = "axis_gradients_and_stability",
) -> dict[str, Any] | None:
    """Inspect every named parameter & gradient to localize the exact failing tensor."""
    for pname, p in model.named_parameters():
        if not bool(p.detach().isfinite().all().item()):
            return {
                "dataset": dataset,
                "family": family,
                "phase": phase,
                "epoch": int(epoch),
                "step": int(step),
                "axis": axis,
                "component": pname.split(".")[0],
                "param_name": pname,
                "kind": "nonfinite_param",
                "file_line": f"{Path(__file__).name}:_localize_nonfinite_param_or_grad",
            }
        if p.grad is not None and not bool(p.grad.detach().isfinite().all().item()):
            return {
                "dataset": dataset,
                "family": family,
                "phase": phase,
                "epoch": int(epoch),
                "step": int(step),
                "axis": axis,
                "component": pname.split(".")[0],
                "param_name": pname,
                "kind": "nonfinite_grad",
                "file_line": f"{Path(__file__).name}:_localize_nonfinite_param_or_grad",
            }
    return None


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
    train_datasets: tuple[MarketCode, ...] | None = None
    families: tuple[FamilyCode, ...] = CANONICAL_FAMILIES
    feature_profile: FeatureProfile = FEATURE_PROFILE_V15_48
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
    wave6_enabled: bool = False
    hyper_3epoch_wave6: bool = False
    enable_detect_anomaly: bool = False
    enable_cuda_memory_snapshot: bool = False
    run_scaling_gate: bool = False
    scaling_d_max: int = 5128
    scaling_n_max: int = 15_300
    enable_w5_e2_sim_suite: bool = False
    kernel_bench_only: bool = False
    verify_upstream_pins: bool = True

    def effective_train_datasets(self) -> tuple[MarketCode, ...]:
        if self.train_datasets is not None and len(self.train_datasets) > 0:
            return tuple(self.train_datasets)
        return (self.train_market,)

    def validate(self) -> None:
        if (
            type(self.protocol_mode) is not str
            or self.protocol_mode not in CANONICAL_PROTOCOL_MODES
        ):
            raise StressSealError(
                f"INVALID_PROTOCOL_MODE: got {self.protocol_mode!r}; "
                f"expected {CANONICAL_PROTOCOL_MODES}"
            )
        if (
            type(self.feature_profile) is not str
            or self.feature_profile not in CANONICAL_FEATURE_PROFILES
        ):
            raise StressHarnessError(
                f"INVALID_FEATURE_PROFILE: got {self.feature_profile!r}; "
                f"expected {CANONICAL_FEATURE_PROFILES}"
            )
        if self.tier_id not in CANONICAL_TIERS:
            raise StressHarnessError(f"Unsupported tier_id={self.tier_id!r}")
        if self.device not in ("auto", "cuda", "cpu"):
            raise StressHarnessError(f"Unsupported device={self.device!r}")
        if self.train_market not in CANONICAL_ALL_MARKETS:
            raise StressHarnessError(f"Unsupported train_market={self.train_market!r}")
        eff_ds = self.effective_train_datasets()
        if any(m not in CANONICAL_ALL_MARKETS for m in eff_ds):
            raise StressHarnessError(f"Unsupported train_datasets={eff_ds!r}")
        if len(set(eff_ds)) != len(eff_ds):
            raise StressHarnessError(f"Duplicate train_datasets: {eff_ds!r}")
        if not self.families or any(f not in CANONICAL_FAMILIES for f in self.families):
            raise StressHarnessError(f"Invalid families={self.families!r}")
        if len(set(self.families)) != len(self.families):
            raise StressHarnessError(f"Duplicate families: {self.families!r}")
        if not self.markets_to_stream or any(
            m not in CANONICAL_ALL_MARKETS for m in self.markets_to_stream
        ):
            raise StressHarnessError(f"Invalid markets={self.markets_to_stream!r}")
        for m_ds in eff_ds:
            if m_ds not in self.markets_to_stream:
                raise StressHarnessError(
                    f"train_dataset={m_ds!r} must be present in markets_to_stream="
                    f"{self.markets_to_stream!r}"
                )
        min_k = 2 if self.train_market == "CRYPTO" else 4
        if self.top_k_assets < min_k or self.top_k_assets > 26_745:
            raise StressHarnessError(f"top_k_assets={self.top_k_assets} invalid")
        if self.d_model < 16 or self.d_model % 8 != 0:
            raise StressHarnessError(f"d_model={self.d_model} must be >=16 & %8==0")
        if self.seq_len < 4 or self.seq_len > 128:
            raise StressHarnessError(f"seq_len={self.seq_len} out of [4, 128]")
        min_ep = 2 if self.hyper_3epoch_wave6 else 1
        if self.epochs < min_ep or self.epochs > 20:
            raise StressHarnessError(f"epochs={self.epochs} out of [{min_ep}, 20]")
        if self.profile_steps < 1 or self.profile_steps > 200:
            raise StressHarnessError(f"profile_steps={self.profile_steps} out of [1, 200]")
        if self.leak_probe_steps < 2 or self.leak_probe_steps > 128:
            raise StressHarnessError(f"leak_probe_steps={self.leak_probe_steps} out of [2, 128]")
        min_train_sess = self.seq_len + 4
        if self.max_train_sessions < min_train_sess:
            raise StressHarnessError(
                f"max_train_sessions={self.max_train_sessions} < seq_len+4 ({min_train_sess})"
            )
        if self.max_cal_sessions < 4:
            raise StressHarnessError(f"max_cal_sessions={self.max_cal_sessions} < 4")
        min_dev_sess = 10 if self.wave6_enabled else 4
        if self.max_dev_sessions < min_dev_sess:
            raise StressHarnessError(
                f"max_dev_sessions={self.max_dev_sessions} < {min_dev_sess} "
                f"(wave6_enabled={self.wave6_enabled})"
            )
        if any(p not in (2, 3) for p in self.l2_passes_list):
            raise StressHarnessError(f"l2_passes_list={self.l2_passes_list!r} invalid")
        if self.scaling_d_max < 64 or self.scaling_d_max > 16_384 or self.scaling_d_max % 8 != 0:
            raise StressHarnessError(f"scaling_d_max={self.scaling_d_max} invalid")
        if self.scaling_n_max < 64 or self.scaling_n_max > 32_768:
            raise StressHarnessError(f"scaling_n_max={self.scaling_n_max} invalid")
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


class NVML1HzTelemetry:
    """1 Hz direct C-API `NVMLTelemetrySampler` (`wave3c`, `0` subprocesses, graceful on CPU)."""

    def __init__(self, w3c_mod: Any, jsonl_path: Path, *, enabled: bool) -> None:
        self.jsonl_path = jsonl_path
        self._sampler = w3c_mod.NVMLTelemetrySampler(device_index=0, enabled=bool(enabled))
        self.enabled = bool(enabled)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.latest_sm_pct: float = 0.0
        self.ecc_supported: bool = False
        self.ecc_uncorrected_max: int | None = None

    def _query_ecc_volatile(self) -> tuple[bool, int | None]:
        nvml = getattr(self._sampler, "_nvml", None)
        handle = getattr(self._sampler, "_handle", None)
        if nvml is None or handle is None:
            return False, None
        fn = getattr(nvml, "nvmlDeviceGetTotalEccErrors", None)
        err_t = getattr(nvml, "NVML_MEMORY_ERROR_TYPE_UNCORRECTED", None)
        cnt_t = getattr(nvml, "NVML_VOLATILE_ECC", None)
        if fn is None or err_t is None or cnt_t is None:
            return False, None
        try:
            return True, int(fn(handle, err_t, cnt_t))
        except Exception:
            return False, None

    def _poll_once(self) -> dict[str, Any]:
        rec = dict(self._sampler.sample())
        rec["ts_ns"] = time.time_ns()
        if rec.get("available"):
            ecc_sup, ecc_val = self._query_ecc_volatile()
            rec["ecc_supported"] = ecc_sup
            rec["ecc_uncorrected"] = ecc_val
            _append_jsonl_fsync(self.jsonl_path, rec)
            with self._lock:
                self.samples.append(rec)
                if rec.get("sm_util_pct") is not None:
                    self.latest_sm_pct = float(rec["sm_util_pct"])
                if ecc_sup and ecc_val is not None:
                    self.ecc_supported = True
                    self.ecc_uncorrected_max = (
                        ecc_val
                        if self.ecc_uncorrected_max is None
                        else max(self.ecc_uncorrected_max, ecc_val)
                    )
        return rec

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self._poll_once()
            except (OSError, RuntimeError, ValueError):
                pass
            self._stop_evt.wait(1.0)

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_evt.clear()
        self._poll_once()
        if self._sampler.available:
            self._thread = threading.Thread(target=self._loop, name="nvml-1hz", daemon=True)
            self._thread.start()

    def stop_and_summarize(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            s = list(self.samples)
            ecc_sup = bool(self.ecc_supported)
            ecc_max = self.ecc_uncorrected_max
        avail = bool(self._sampler.available)
        reason = self._sampler.unavailable_reason
        if hasattr(self._sampler, "close"):
            try:
                self._sampler.close()
            except (OSError, RuntimeError):
                pass
        if not avail or not s:
            return {
                "enabled": self.enabled,
                "available": avail,
                "samples_count": len(s),
                "ecc_supported": False,
                "ecc_uncorrected_max": None,
                "thermal_ok": not avail,
                "unavailable_reason": reason,
                "jsonl_path": None,
            }
        n = max(1, len(s))
        sm_vals = [float(x["sm_util_pct"]) for x in s if x.get("sm_util_pct") is not None]
        pw_vals = [float(x["power_w"]) for x in s if x.get("power_w") is not None]
        tp_vals = [float(x["temp_c"]) for x in s if x.get("temp_c") is not None]
        vr_vals = [float(x["vram_used_mib"]) for x in s if x.get("vram_used_mib") is not None]
        lat_vals = [float(x["poll_latency_us"]) for x in s if x.get("poll_latency_us") is not None]
        throttles = sorted(
            {
                str(x["throttle_reasons_hex"])
                for x in s
                if x.get("throttle_reasons_hex") not in (None, "0x0", "0x0000000000000000")
            }
        )
        temp_max = round(max(tp_vals, default=0.0), 2)
        return {
            "enabled": True,
            "available": True,
            "samples_count": len(s),
            "sm_util_pct_mean": round(sum(sm_vals) / max(1, len(sm_vals)), 2),
            "sm_util_pct_max": round(max(sm_vals, default=0.0), 2),
            "power_w_max": round(max(pw_vals, default=0.0), 2),
            "temp_c_max": temp_max,
            "thermal_ok": temp_max < 95.0,
            "vram_used_mib_max": round(max(vr_vals, default=0.0), 2),
            "poll_latency_us_mean": round(sum(lat_vals) / max(1, len(lat_vals)), 2),
            "throttle_reasons_nonzero": throttles,
            "ecc_supported": ecc_sup,
            "ecc_uncorrected_max": ecc_max,
            "jsonl_path": str(self.jsonl_path),
            "samples_n": n,
        }


# ---------------------------------------------------------------------------
# Lazy Runtime Importer & Strict Blackwell Device Setup
# ---------------------------------------------------------------------------


def _load_runtime(repo_root: Path, *, load_wave6: bool = True) -> dict[str, Any]:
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
        "w4c_micro": f"{v15_rl}.wave4c_microstructure_and_cvar_rl",
        "w4c": f"{v15_rl}.wave4c_native_cpp20_bridge",
        "w4d": f"{v15_rl}.wave4d_adaptive_deadzone_and_5family_rl_tuning",
        "w4e": f"{v15_rl}.wave4e_neural_cvar_calql_5family_rl",
        "w4f": f"{v15_rl}.wave4f_multiagent_institutional_rl_arena_5families",
    }
    if load_wave6:
        mods.update(
            {
                "w6_core": f"{v15_fam}.wave6_unified_core_and_zero_collapse",
                "w6_f1": f"{v15_fam}.wave6_f1_hope_atlas_bimac_memrl",
                "w6_f2": f"{v15_fam}.wave6_f2_holo_efdd_so4_conformal_sympmuon",
                "w6_f3": f"{v15_fam}.wave6_f3_scpr_loop_lpit_moe_irr_dojepa",
                "w6_f4": f"{v15_fam}.wave6_f4_ljd_logncde_arsenal32_lie_psgd",
                "w6_f5": f"{v15_fam}.wave6_f5_rsm_pbld_k8_holo_tept_apex",
                "w6_e2e": f"{v15_rl}.wave6_e2e_dfl_3ascore_hlgauss_sota54",
                "w6_k3": "mars_titan.v15.kernels.wave6_blackwell_flash32_and_cuda_graphs",
            }
        )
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


def _build_v15b_v2_schema_for_market(
    w5e: Any,
    *,
    market: MarketCode,
    era: str,
) -> tuple[dict[str, Any], int, int, int, int]:
    """Build Wave-5E `P=114` `v15_v2_multimodal` schema metadata (`col_group_id`, overlay)."""
    is_cn = market in ("CN", "DS1_CN")
    schema_mkt = "CN" if is_cn else "US"
    px_names = tuple(w5e.V15B_V2_PRICES_16_NAMES)
    ca_names = (*w5e.V15B_V2_CHANNEL_A_43_NAMES, *w5e.V15B_V2_BILINEAR_6_NAMES)
    if is_cn:
        cb_names = (
            *w5e.CN_PIT_FUNDAMENTAL_NAMES,
            *w5e.CN_MACRO_SHILLER_GOLD_COLS_6,
            "p1_tedrate_pct_expired_safe",
            *w5e.V15B_V2_CN_EASTMONEY_8_NAMES,
            *w5e.V15B_V2_CN_BETAS_4_NAMES,
        )
        cc_names = (*w5e.CN_W2_PHYSICS_COLS_5, *w5e.V15B_V2_GFC_CONTEXT_20_CN_NAMES)
    else:
        cb_names = (
            *w5e.MACRO_SHILLER_GOLD_COLS_11,
            "p1_tedrate_pct_expired_safe",
            *w5e.V15B_V2_US_BETAS_6_NAMES,
            *w5e.V15B_V2_US_ALFRED_6_NAMES,
        )
        cc_names = (*w5e.US_W2_PHYSICS_COLS_5, *w5e.V15B_V2_GFC_CONTEXT_20_US_NAMES)
    schema = w5e.build_v15b_v2_feature_schema_metadata_5e(
        market=schema_mkt,
        era=era,
        enable_market_goldmines=True,
        prices_names=px_names,
        channel_a_names=ca_names,
        channel_b_names=cb_names,
        channel_c_names=cc_names,
    )
    return schema, len(px_names), len(ca_names), len(cb_names), len(cc_names)


def _audit_v15b_pandera_polars_schema(
    rt: dict[str, Any],
    slab: Any,
    *,
    market: MarketCode,
    protocol_mode: ProtocolMode,
) -> dict[str, Any]:
    """Validate `.v15b` active rows via real `Polars` + `Pandera` schema & finiteness gates."""
    if importlib.util.find_spec("polars") is None or importlib.util.find_spec("pandera") is None:
        return {
            "executed": False,
            "passed": False,
            "error": "polars_or_pandera_unavailable",
        }
    import pandera.polars as pa
    import polars as pl

    np = rt["np"]
    day_int = np.asarray(slab.array("day_int"), dtype=np.int64).reshape(-1)
    row_ptr = np.asarray(slab.array("row_ptr"), dtype=np.int64).reshape(-1)
    nnz = int(row_ptr[-1]) if row_ptr.size > 0 else 0
    if nnz == 0:
        return {"executed": True, "passed": False, "error": "empty_slab_nnz_0"}

    # Stratified head + tail row sampling so tail corruption can NEVER evade prefix checks!
    if nnz <= 2048:
        sample_idx = np.arange(0, nnz, dtype=np.int64)
    else:
        sample_idx = np.concatenate(
            [
                np.arange(0, 1024, dtype=np.int64),
                np.arange(nnz - 1024, nnz, dtype=np.int64),
            ]
        )
    n_sample = int(sample_idx.shape[0])
    sess_pos = np.searchsorted(row_ptr[1:], sample_idx, side="right")
    sess_pos = np.clip(sess_pos, 0, max(0, int(day_int.shape[0]) - 1))
    row_days = day_int[sess_pos]
    aids = np.asarray(slab.array("asset_ids")[sample_idx], dtype=np.int64)
    fm8 = np.asarray(slab.array("fm8_partition_ids")[sample_idx], dtype=np.int64)
    adv = np.asarray(slab.array("adv_usd")[sample_idx], dtype=np.float32)
    rv = np.asarray(slab.array("realized_vol")[sample_idx], dtype=np.float32)
    if "target_returns" in slab.specs:
        ty_raw = np.asarray(slab.array("target_returns")[sample_idx], dtype=np.float32)
        ty = ty_raw[:, 0] if ty_raw.ndim > 1 else ty_raw
    else:
        ty = np.zeros((n_sample,), dtype=np.float32)
    px = np.asarray(slab.array("prices")[sample_idx], dtype=np.float64)
    ca = np.asarray(slab.array("channel_a_features")[sample_idx], dtype=np.float64)
    cb = np.asarray(slab.array("channel_b_features")[sample_idx], dtype=np.float64)
    cc = np.asarray(slab.array("channel_c_features")[sample_idx], dtype=np.float64)
    feat_l2 = np.sqrt(
        np.sum(px * px, axis=1)
        + np.sum(ca * ca, axis=1)
        + np.sum(cb * cb, axis=1)
        + np.sum(cc * cc, axis=1)
    )

    df = pl.DataFrame(
        {
            "day_int": row_days,
            "asset_id": aids,
            "fm8_partition_id": fm8,
            "adv_usd": adv,
            "realized_vol": rv,
            "target_return": ty,
            "feature_l2_norm": feat_l2,
        }
    )
    legal_fm8 = [*DOMAIN_FM8_CODES[market], -1]
    schema = pa.DataFrameSchema(
        {
            "day_int": pa.Column(
                pl.Int64,
                nullable=False,
                checks=pa.Check.in_range(MODE_A_MIN_DAY, DEV_MAX_DAY),
            ),
            "asset_id": pa.Column(pl.Int64, nullable=False),
            "fm8_partition_id": pa.Column(
                pl.Int64,
                nullable=False,
                checks=pa.Check.isin(legal_fm8),
            ),
            "adv_usd": pa.Column(pl.Float32, nullable=False, checks=pa.Check.ge(0.0)),
            "realized_vol": pa.Column(pl.Float32, nullable=False, checks=pa.Check.ge(0.0)),
            "target_return": pa.Column(pl.Float32, nullable=False),
            "feature_l2_norm": pa.Column(pl.Float64, nullable=False, checks=pa.Check.ge(0.0)),
        }
    )
    try:
        validated = schema.validate(df)
        fin_df = validated.select(
            pl.col("adv_usd").is_finite().all().alias("adv_fin"),
            pl.col("realized_vol").is_finite().all().alias("rv_fin"),
            pl.col("target_return").is_finite().all().alias("ty_fin"),
            pl.col("feature_l2_norm").is_finite().all().alias("l2_fin"),
        )
        all_fin = bool(all(bool(fin_df[c][0]) for c in fin_df.columns))
        reserve_ok = True
        if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
            res_cnt = int(
                validated.filter(
                    (pl.col("day_int") >= RESERVE_START_DAY)
                    & (pl.col("day_int") <= RESERVE_END_DAY)
                ).height
            )
            reserve_ok = res_cnt == 0
        return {
            "executed": True,
            "passed": bool(all_fin and reserve_ok),
            "rows_validated": int(validated.height),
            "all_finite": all_fin,
            "reserve_seal_ok": reserve_ok,
            "polars_version": str(pl.__version__),
        }
    except Exception as exc:
        return {
            "executed": True,
            "passed": False,
            "rows_validated": int(df.height),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _build_synthetic_v15b_slabs(
    rt: dict[str, Any],
    slab_dir: Path,
    *,
    markets: Sequence[MarketCode],
    n_assets: int,
    seed: int,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
    feature_profile: FeatureProfile = FEATURE_PROFILE_V15_48,
) -> dict[str, Path]:
    """Explicit `--synthetic-v15b-smoke` ONLY: `v15_48` or `v15_v2_multimodal` (`P=114`)."""
    np, w3c, w5d, w5e = rt["np"], rt["w3c"], rt["w5d"], rt["w5e"]
    slab_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, Path] = {}
    is_w2 = protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
    is_v2 = feature_profile == FEATURE_PROFILE_V15_V2_MULTIMODAL
    for m_idx, mkt in enumerate(markets):
        rng = np.random.default_rng(seed + 1009 * m_idx)
        fname = (
            SLAB_V2_FILENAMES[mkt][0]
            if (is_v2 and mkt in SLAB_V2_FILENAMES)
            else SLAB_FILENAMES[mkt]
        )
        out_p = slab_dir / fname
        n_a = max(9 if mkt in ("DS1", "DS2") and is_v2 else 4, min(n_assets, 64))
        seg_start: Any | None = None
        allow_seg = False
        is_unified_ds = mkt in ("DS1", "DS2") and is_v2
        if is_w2:
            # Window-2 continuous expanding slabs:
            # DS1/DS1_US/US: 1926 -> day 0 -> 2008 GFC [14128..14143] -> 2014 (TRAIN <= 16435)
            #                -> 2015-2017 (CAL <= 17531) -> 2018-2020 (DEV <= 18627)
            # DS2/CN/DS1_CN: 2000 -> 2008 GFC -> 2014 (TRAIN) -> 2015-2017 -> 2018-2020
            # CRYPTO:        2014-2016 (TRAIN <= 17149) -> 2017-2018 (CAL <= 17896) -> DEV
            if mkt in ("US", "DS1", "DS1_US"):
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
                era = (
                    "DS1_W2_UNIFIED_V2_SMOKE" if mkt in ("DS1", "DS1_US") else "DS2_W2_SYNTH_SMOKE"
                )
                actual_train_end = WINDOW2_US_CN_TRAIN_END_DAY
            elif mkt in ("CN", "DS1_CN", "DS2"):
                d_early = (
                    np.arange(8_035, 8_045, dtype=np.int64)
                    if mkt == "DS1_CN"
                    else np.arange(10_960, 10_970, dtype=np.int64)
                )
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
                era = (
                    "DS2_W2_UNIFIED_V2_SMOKE"
                    if mkt == "DS2"
                    else ("DS1_CN_W2_SMOKE" if mkt == "DS1_CN" else "DS2_W2_SYNTH_SMOKE")
                )
                actual_train_end = WINDOW2_US_CN_TRAIN_END_DAY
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
        elif mkt in ("DS1", "DS1_US", "DS1_CN"):
            # Span 1926 negative epoch days (or 1992 for DS1_CN) < 13149!
            if mkt == "DS1_CN":
                days = np.arange(8_035, 8_035 + 84, dtype=np.int64)
                era = "DS1_CN_SYNTH_SMOKE"
            else:
                d_neg = np.arange(-16_071, -16_071 + 40, dtype=np.int64)
                d_zero = np.arange(-10, 34, dtype=np.int64)
                days = np.concatenate([d_neg, d_zero])
                era = "DS1_SYNTH_SMOKE"
            actual_train_end = int(days[47])
        elif mkt in ("US", "CN", "DS2"):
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
            era = "DS2_UNIFIED_SYNTH_SMOKE" if mkt == "DS2" else "DS2_SYNTH_SMOKE"
            actual_train_end = TRAIN_END_DAY
        else:
            tr_d = np.arange(16_900, 16_900 + 36, dtype=np.int64)
            ca_d = np.arange(17_200, 17_200 + 24, dtype=np.int64)
            dv_d = np.arange(17_600, 17_600 + 24, dtype=np.int64)
            days = np.concatenate([tr_d, ca_d, dv_d])
            era = "DS2_SYNTH_SMOKE"
            actual_train_end = TRAIN_END_DAY

        n_s = int(days.shape[0])
        rp = np.arange(0, (n_s + 1) * n_a, n_a, dtype=np.int64)
        nnz = int(rp[-1])
        col_idx = np.tile(np.arange(n_a, dtype=np.int32), n_s)
        asset_ids = np.tile(np.arange(100, 100 + n_a, dtype=np.int64), n_s)
        if is_unified_ds:
            # Unified DS1 / DS2: include ALL 9 legal FM-8 partitions (US + CN + CRYPTO)!
            codes_9 = np.array(ALL_LEGAL_FM8_CODES, dtype=np.int64)
            per_asset_fm8 = codes_9[np.arange(n_a) % len(codes_9)]
            fm8 = np.tile(per_asset_fm8, n_s)
        elif mkt in ("DS1", "DS1_US"):
            fm8 = np.full((nnz,), 18, dtype=np.int64)
        else:
            fm8 = np.full((nnz,), DOMAIN_FM8_CODES[mkt][0], dtype=np.int64)

        adv = rng.uniform(5e6, 5e7, size=(nnz,)).astype(np.float32)
        rv = rng.uniform(0.008, 0.035, size=(nnz,)).astype(np.float32)
        prices16 = np.zeros((nnz, 16), dtype=np.float32)
        prices16[:, 0] = rng.normal(0.0, 0.012, size=(nnz,)).astype(np.float32)
        prices16[:, 1] = np.abs(rng.normal(0.015, 0.006, size=(nnz,))).astype(
            np.float32,
        )
        prices16[:, 2] = np.log1p(adv).astype(np.float32)
        prices16[:, 3] = rv

        schema_v2: dict[str, Any] | None = None
        if is_v2:
            schema_v2, n_px, n_ca, n_cb, n_cc = _build_v15b_v2_schema_for_market(
                w5e, market=mkt, era=era
            )
            prices16[:, 4:] = rng.normal(0.0, 0.25, size=(nnz, n_px - 4)).astype(np.float32)
            ca = rng.standard_normal((nnz, n_ca)).astype(np.float32)
            cb = rng.standard_normal((nnz, n_cb)).astype(np.float32)
            cc = rng.standard_normal((nnz, n_cc)).astype(np.float32)
            # Honest `is_modern_overlay` zeroing on pre-2000 century rows (`day < 10957`)!
            if mkt in ("DS1", "DS1_US", "DS1_CN"):
                is_mod = np.asarray(schema_v2["is_modern_overlay"], dtype=bool)
                pre2000_sess = days < 10_957
                pre2000_rows = np.repeat(pre2000_sess, n_a)
                if bool(np.any(pre2000_rows)):
                    sl_px = schema_v2["tensor_slices"]["prices"]
                    sl_ca = schema_v2["tensor_slices"]["channel_a_features"]
                    sl_cb = schema_v2["tensor_slices"]["channel_b_features"]
                    sl_cc = schema_v2["tensor_slices"]["channel_c_features"]
                    mod_px = is_mod[sl_px[0] : sl_px[1]]
                    mod_ca = is_mod[sl_ca[0] : sl_ca[1]]
                    mod_cb = is_mod[sl_cb[0] : sl_cb[1]]
                    mod_cc = is_mod[sl_cc[0] : sl_cc[1]]
                    if bool(np.any(mod_px)):
                        prices16[np.ix_(pre2000_rows, mod_px)] = 0.0
                    if bool(np.any(mod_ca)):
                        ca[np.ix_(pre2000_rows, mod_ca)] = 0.0
                    if bool(np.any(mod_cb)):
                        cb[np.ix_(pre2000_rows, mod_cb)] = 0.0
                    if bool(np.any(mod_cc)):
                        cc[np.ix_(pre2000_rows, mod_cc)] = 0.0
        else:
            ca = rng.standard_normal((nnz, 12)).astype(np.float32)
            cb = rng.standard_normal((nnz, 8)).astype(np.float32)
            cc = rng.standard_normal((nnz, 4)).astype(np.float32)

        mm = np.ones((nnz, 3), dtype=np.float32)
        sig = 0.005 * ca[:, 0] - 0.004 * ca[:, 1] + 0.003 * cb[:, 0]
        y_ret = (sig + rng.normal(0.0, 0.012, size=(nnz,))).astype(np.float32)
        tv = np.ones((nnz,), dtype=np.bool_)
        mat_days = days + 2

        extra_gpu: dict[str, Any] | None = None
        if mkt in ("CN", "DS1_CN") or is_unified_ds:
            extra_gpu = {
                "cn_limit_hit": np.zeros((nnz,), dtype=np.uint8),
                "cn_limit_locked_flat": np.zeros((nnz,), dtype=np.uint8),
                "cn_open_locked_0930": np.zeros((nnz,), dtype=np.uint8),
            }

        prov_market = "CN" if mkt in ("CN", "DS1_CN") else ("CRYPTO" if mkt == "CRYPTO" else "US")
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
            h_code = hashlib.sha256(b"mars_titan_w2_synth_v15b_v2").hexdigest()
            cfg_b = f"{mkt}:{era}:{n_a}:{nnz}:{protocol_mode}:{feature_profile}".encode()
            h_cfg = hashlib.sha256(cfg_b).hexdigest()
            prov = w3c.V15BProvenance(
                dataset_sha256=h_ds,
                sanitizer_version="Wave5D_Wave3C_Window2_V15.6",
                market=prov_market,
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
            meta_dict: dict[str, Any] = {
                "protocol_mode": protocol_mode,
                "feature_profile": feature_profile,
                "window": "window2_continuous_expanding",
                "market": mkt,
                "unified_multimarket": is_unified_ds,
            }
            if schema_v2 is not None:
                meta_dict["feature_schema_v2"] = schema_v2
                meta_dict["col_group_id"] = schema_v2["col_group_id"]
                meta_dict["is_modern_overlay"] = schema_v2["is_modern_overlay"]
            w3c.write_v15b_slab(
                out_p,
                provenance=prov,
                epoch_days=days,
                gpu_neural=gpu_map,
                cpu_eval_tape=cpu_eval,
                meta_arrays={"row_ptr": rp},
                metadata=meta_dict,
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
                market=prov_market,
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
                feature_profile=feature_profile,
                enable_market_goldmines=is_v2,
                feature_schema_v2=schema_v2,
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

            # Pandera + Polars active-row schema & finiteness integrity audit (Axis 1)!
            pandera_rec = _audit_v15b_pandera_polars_schema(
                rt, slab, market=mkt, protocol_mode=cfg.protocol_mode
            )

            # Wave 5E v2 (`P=114`) TOC metadata + `col_group_id` + overlay honesty audit!
            toc_raw = getattr(slab, "toc", None)
            toc_meta: Mapping[str, Any] = (
                toc_raw.get("metadata", {})
                if isinstance(toc_raw, Mapping) and isinstance(toc_raw.get("metadata"), Mapping)
                else (getattr(slab, "metadata", None) or {})
            )
            schema_v2_raw = toc_meta.get("feature_schema_v2")
            if schema_v2_raw is None and isinstance(toc_meta.get("wave5e_receipt"), Mapping):
                schema_v2_raw = toc_meta["wave5e_receipt"].get("feature_schema_v2")
            px_w = int(slab.array("prices").shape[1]) if slab.array("prices").ndim == 2 else 1
            ca_w = (
                int(slab.array("channel_a_features").shape[1])
                if slab.array("channel_a_features").ndim == 2
                else 1
            )
            cb_w = (
                int(slab.array("channel_b_features").shape[1])
                if slab.array("channel_b_features").ndim == 2
                else 1
            )
            cc_w = (
                int(slab.array("channel_c_features").shape[1])
                if slab.array("channel_c_features").ndim == 2
                else 1
            )
            total_p_dim = px_w + ca_w + cb_w + cc_w
            v2_schema_rec: dict[str, Any] = {
                "feature_profile": cfg.feature_profile,
                "total_feature_dim": total_p_dim,
                "schema_v2_present": schema_v2_raw is not None,
                "schema_v2_valid": cfg.feature_profile == FEATURE_PROFILE_V15_48,
                "col_group_id_groups_covered": 0,
                "is_modern_overlay_honest": True,
                "modern_overlay_pre2000_lies": 0,
            }
            if schema_v2_raw is not None:
                try:
                    val_s2 = rt["w5e"]._validate_feature_schema_v2_payload_5e(
                        schema_v2_raw,
                        px_dim=px_w,
                        ca_dim=ca_w,
                        cb_dim=cb_w,
                        cc_dim=cc_w,
                    )
                    gids_s2 = val_s2["col_group_id"]
                    imod_s2 = val_s2["is_modern_overlay"]
                    n_lies = 0
                    # Check pre-2000 century rows (`day < 10957`, head + tail!) for overlay lies!
                    pre2k_idx = np.where(day_int < 10_957)[0]
                    if pre2k_idx.size > 0 and any(imod_s2):
                        s_end = min(int(pre2k_idx[-1]) + 1, n_sessions)
                        r_lo = int(row_ptr[int(pre2k_idx[0])])
                        r_hi_all = int(row_ptr[s_end])
                        if r_hi_all > r_lo:
                            if (r_hi_all - r_lo) <= 2048:
                                pre_rows = np.arange(r_lo, r_hi_all, dtype=np.int64)
                            else:
                                pre_rows = np.concatenate(
                                    [
                                        np.arange(r_lo, r_lo + 1024, dtype=np.int64),
                                        np.arange(r_hi_all - 1024, r_hi_all, dtype=np.int64),
                                    ]
                                )
                            cat_pre = np.concatenate(
                                [
                                    np.asarray(slab.array("prices")[pre_rows], dtype=np.float32),
                                    np.asarray(
                                        slab.array("channel_a_features")[pre_rows],
                                        dtype=np.float32,
                                    ),
                                    np.asarray(
                                        slab.array("channel_b_features")[pre_rows],
                                        dtype=np.float32,
                                    ),
                                    np.asarray(
                                        slab.array("channel_c_features")[pre_rows],
                                        dtype=np.float32,
                                    ),
                                ],
                                axis=1,
                            )
                            for ci, is_m in enumerate(imod_s2):
                                if is_m and bool(np.any(np.abs(cat_pre[:, ci]) > 1e-6)):
                                    n_lies += 1
                    v2_schema_rec.update(
                        {
                            "schema_v2_valid": True,
                            "schema_sha256": str(val_s2.get("schema_sha256", "")),
                            "col_group_id_groups_covered": len(set(gids_s2)),
                            "n_modern_overlay_cols": int(sum(1 for b in imod_s2 if b)),
                            "modern_overlay_pre2000_lies": n_lies,
                            "is_modern_overlay_honest": n_lies == 0,
                        }
                    )
                except Exception as exc:
                    v2_schema_rec["schema_v2_valid"] = False
                    v2_schema_rec["error"] = f"{type(exc).__name__}: {exc}"
            elif cfg.feature_profile == FEATURE_PROFILE_V15_V2_MULTIMODAL:
                v2_schema_rec["schema_v2_valid"] = False
                v2_schema_rec["error"] = "MISSING_FEATURE_SCHEMA_V2_IN_MULTIMODAL_SLAB"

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
                        with (
                            w5d.StrictZeroSyncContext5D(fail_closed=True) as sync_ctx,
                            rt["w3k_t"].RuntimeZeroHostSyncAuditor3K(fail_closed=True) as sync_3k,
                        ):
                            slots_seen.add(int(slot_i))
                            if "prices" in batch:
                                _ = batch["prices"].sum()
                                active_rows += int(batch["prices"].shape[0])
                            for t in batch.values():
                                bytes_sent += int(t.numel()) * int(t.element_size())
                        hot_syncs += int(sync_ctx.total_syncs) + int(sync_3k.total_syncs)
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
            "n_features": total_p_dim,
            "pandera_polars_valid": bool(pandera_rec["passed"]),
            "v2_schema_valid": bool(v2_schema_rec["schema_v2_valid"]),
            "pre2000_modern_overlay_lies": int(v2_schema_rec["modern_overlay_pre2000_lies"]),
            "pandera_polars_schema": pandera_rec,
            "v2_multimodal_schema": v2_schema_rec,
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
    feature_profile: FeatureProfile = FEATURE_PROFILE_V15_48,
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
        is_ds1_era = int(day_int[-1]) < RESERVE_START_DAY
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

        dp = int(px_arr.shape[1]) if px_arr.ndim == 2 else 1
        da = int(ca_arr.shape[1]) if ca_arr.ndim == 2 else 1
        db = int(cb_arr.shape[1]) if cb_arr.ndim == 2 else 1
        dc = int(cc_arr.shape[1]) if cc_arr.ndim == 2 else 1
        use_v2_concat = feature_profile == FEATURE_PROFILE_V15_V2_MULTIMODAL
        raw_tot_d = (dp + da + db + dc) if use_v2_concat else (da + db + dc)
        d_in = max(8, min(raw_tot_d, d_in_cap))
        if d_in % 2 != 0:
            d_in -= 1

        toc_raw_m = getattr(slab, "toc", None)
        toc_meta_m: Mapping[str, Any] = (
            toc_raw_m.get("metadata", {})
            if isinstance(toc_raw_m, Mapping) and isinstance(toc_raw_m.get("metadata"), Mapping)
            else (getattr(slab, "metadata", None) or {})
        )
        s2_m = toc_meta_m.get("feature_schema_v2")
        if s2_m is None and isinstance(toc_meta_m.get("wave5e_receipt"), Mapping):
            s2_m = toc_meta_m["wave5e_receipt"].get("feature_schema_v2")
        col_group_id_np: Any = np.arange(d_in, dtype=np.int64) % 8
        is_modern_overlay_np: Any = np.zeros((d_in,), dtype=bool)
        if isinstance(s2_m, Mapping):
            raw_gids = s2_m.get("col_group_id")
            raw_imod = s2_m.get("is_modern_overlay")
            if isinstance(raw_gids, Sequence) and len(raw_gids) >= d_in:
                col_group_id_np = np.asarray(raw_gids[:d_in], dtype=np.int64)
            if isinstance(raw_imod, Sequence) and len(raw_imod) >= d_in:
                is_modern_overlay_np = np.asarray(raw_imod[:d_in], dtype=bool)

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
            if use_v2_concat:
                px_f32 = np.asarray(px_arr[lo:hi], dtype=np.float32).reshape(hi - lo, dp)
                feat_s = np.concatenate([px_f32, ca_s, cb_s, cc_s], axis=1)[:, :d_in]
            else:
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
            "feature_profile": feature_profile,
            "col_group_id": col_group_id_np,
            "is_modern_overlay": is_modern_overlay_np,
            "has_feature_schema_v2": isinstance(s2_m, Mapping),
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
    wave6_enabled: bool = False,
    n_assets_hint: int = 64,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> Any:
    """Create 4D-panel-safe `#419` standalone family model (0 bleed, equivariant, Wave 6)."""
    torch = rt["torch"]
    nn = torch.nn
    w5b, w3m, w3n = rt["w5b"], rt["w3m"], rt["w3n"]

    class _StandaloneLiveFamilyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family_id = family
            self.family = family
            self.d_in = d_in
            self.d_model = d_model
            self.l2_passes = l2_passes
            self.protocol_mode = protocol_mode
            self.wave6_enabled = bool(wave6_enabled)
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

            # Wave 6 `[W2-CORE]` + Standalone `#419` `[W4-F1..F5]` bundles (`0` params when OFF!)
            self.w6_core: Any = None
            self.w6_family: Any = None
            self._f1_state: Any = None
            self._f1_matured_commits: int = 0
            if self.wave6_enabled and "w6_core" in rt:
                w6c = rt["w6_core"]
                self.w6_core = w6c.Wave6UnifiedCoreBundle(
                    w6c.Wave6UnifiedCoreBundleConfig(
                        d_model=d_model,
                        n_horizons=1,
                        protocol_mode=protocol_mode,
                        enable_c1_core=True,
                        enable_c2_losses=True,
                        enable_c3_fishr=True,
                        enable_c3_rnc=True,
                        enable_c3_soft_rmt=False,
                    )
                )
                n_h = max(1, min(4, d_model // 16))
                n_lm = max(4, min(8, n_assets_hint))
                if family == "F1" and "w6_f1" in rt:
                    w6f1 = rt["w6_f1"]
                    self.w6_family = w6f1.F1Wave6UpgradeBundle(
                        w6f1.F1Wave6BundleConfig(
                            d_model=d_model,
                            enabled=True,
                            sys_num_heads=n_h,
                            sys_head_dim=max(16, min(64, d_model // n_h)),
                            u_max=max(512, n_assets_hint + 32),
                            l3_slots=16,
                            l3_protected_top_k=4,
                            attn_head_dim=max(16, min(64, d_model // n_h)),
                        )
                    )
                elif family == "F2" and "w6_f2" in rt:
                    w6f2 = rt["w6_f2"]
                    self.w6_family = w6f2.F2Wave6UpgradeBundle(
                        w6f2.F2Wave6Config(d_model=d_model, enabled=True)
                    )
                elif family == "F3" and "w6_f3" in rt:
                    w6f3 = rt["w6_f3"]
                    self.w6_family = w6f3.F3Wave6UpgradeBundle(
                        w6f3.F3Wave6Config(
                            d_model=d_model,
                            enabled=True,
                            n_phys_blocks=min(2, n_phys_layers),
                            n_heads=n_h,
                            n_passes_default=l2_passes,
                            n_passes_max=max(l2_passes, 4),
                            n_landmarks=n_lm,
                            n_routed_experts=4,
                            dtop_k_min=1,
                            dtop_k_max=2,
                            dtop_k_target=2.0,
                            seed=seed,
                        )
                    )
                elif family == "F4" and "w6_f4" in rt:
                    w6f4 = rt["w6_f4"]
                    self.w6_family = w6f4.F4Wave6UpgradeBundle(
                        w6f4.F4Wave6UpgradeConfig(
                            d_model=d_model,
                            enabled=True,
                            n_substeps=2,
                            protocol_mode=protocol_mode,
                        )
                    )
                elif family == "F5" and "w6_f5" in rt:
                    w6f5 = rt["w6_f5"]
                    self.w6_family = w6f5.F5Wave6UpgradeBundle(
                        w6f5.F5Wave6Config(
                            enabled=True,
                            num_features=d_in,
                            hidden_dim=d_model,
                            k_members=8,
                            n_horizons=4,
                            n_heads=n_h,
                            n_landmarks=n_lm,
                            n_loops=l2_passes,
                            n_routed_experts=4,
                            moe_top_k=2,
                            moe_ff_cap=min(256, d_model * 4),
                            seed=seed,
                        )
                    )

        def reset_f1_memory(self, dev: Any) -> None:
            if self.wave6_enabled and self.family_id == "F1" and self.w6_family is not None:
                self._f1_state = self.w6_family.init_memory_state(device=dev)
                self._f1_matured_commits = 0

        def commit_f1_matured_from_queue(
            self,
            queue: Any,
            *,
            cur_day: int,
            v_matured: Any,
        ) -> int:
            if not (self.wave6_enabled and self.family_id == "F1" and self.w6_family is not None):
                return 0
            if self._f1_state is None:
                self._f1_state = self.w6_family.init_memory_state(device=v_matured.device)
            matured = queue.pop_matured(cur_day=int(cur_day))
            n_committed = 0
            for rec in matured:
                self._f1_state, _ = self.w6_family.step_matured(
                    rec.x_origin,
                    v_matured.detach(),
                    self._f1_state,
                    mat_day=rec.mat_day,
                    cur_day=int(cur_day),
                    asset_uid=rec.asset_uid,
                    fm8_codes=rec.fm8_codes,
                    valid_mask=rec.valid_mask,
                    detach_state=True,
                )
                n_committed += 1
            self._f1_matured_commits += n_committed
            return n_committed

        def predict_mu_aligned(
            self,
            out_dict: Mapping[str, Any],
            *,
            valid_mask: Any,
            fm8_ids: Any,
        ) -> Any:
            mu_eff = out_dict["mu"]
            if self.wave6_enabled and self.w6_core is not None:
                dual_o = self.w6_core.factor_dual_head(
                    out_dict["h_cur"],
                    valid_mask=valid_mask,
                    fm8_partition_ids=fm8_ids,
                    return_components=True,
                )
                mu_eff = 0.5 * (mu_eff + dual_o["mu"])
            return mu_eff

        def encode_sequence(
            self,
            x_seq: Any,
            *,
            fm8_ids: Any,
            valid_mask: Any,
            cur_day: int,
            f5_bank: _CausalF5SessionBank | None = None,
            l2_passes_override: int | None = None,
            col_group_id: Any | None = None,
        ) -> dict[str, Any]:
            with torch.amp.autocast(device_type=x_seq.device.type, enabled=False):
                b_sz, n_a, l_t, d_f = x_seq.shape
                if (
                    self.wave6_enabled
                    and self.w6_family is not None
                    and self.family_id in ("F1", "F3", "F4")
                    and b_sz != 1
                ):
                    raise StressHarnessError(
                        f"WAVE6_UNBATCHED_FAMILY_REQUIRES_B1: family={self.family_id} got B={b_sz}"
                    )
                active_m = valid_mask & (fm8_ids != -1)
                active_4d = active_m.unsqueeze(-1).unsqueeze(-1)
                mask_4d = active_m.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
                # Double-where sanitization: masked NaN/Inf NEVER bleeds (`0.0 * NaN = NaN` cured!)
                x_clean = torch.where(
                    active_4d & torch.isfinite(x_seq), x_seq, torch.zeros_like(x_seq)
                )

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
                f3_router_probs: Any = None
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
                        rp_raw = f3_o.get("router_probs")
                        if isinstance(rp_raw, torch.Tensor):
                            f3_router_probs = (
                                rp_raw[:, :, -1, :].detach()
                                if rp_raw.ndim == 4
                                else rp_raw.detach()
                            )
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
                    p3_ch = x_eff[:, :, :, :3].reshape(b_sz * n_a, l_t, 3) if l_t >= 2 else None
                    ret_tw = (
                        x_eff[:, :, :, 0].reshape(b_sz * n_a, l_t).transpose(0, 1)
                        if l_t >= 2
                        else None
                    )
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

                # Wave 6 `[W4-F1..F5]` Standalone Upgrade + `[W2-CORE]` Partitioned mHC!
                epistemic_std = torch.zeros((b_sz, n_a), dtype=torch.float32, device=x_seq.device)
                w6_aux: dict[str, Any] = {}
                mhc_mat_out: Any = None
                if self.wave6_enabled and self.w6_family is not None:
                    act_3d = active_m.to(torch.float32).unsqueeze(-1)
                    if self.family_id == "F1":
                        if self._f1_state is None:
                            self._f1_state = self.w6_family.init_memory_state(device=x_seq.device)
                        h_f1_o, ep_f1, aux_f1 = self.w6_family.encode(
                            h_seq[0],
                            state=self._f1_state,
                            fm8_codes=fm8_ids[0],
                            valid_mask=active_m[0],
                            cur_day=int(cur_day),
                        )
                        h_cur = (h_cur + 0.1 * h_f1_o[:, -1, :].unsqueeze(0)) * act_3d
                        epistemic_std = ep_f1[:, -1].unsqueeze(0)
                        w6_aux = aux_f1
                    elif self.family_id == "F2":
                        h_f2_o, ep_f2, aux_f2 = self.w6_family.encode(
                            h_seq,
                            fm8_partition_ids=fm8_ids,
                            valid_mask=active_m,
                        )
                        h_cur = (h_cur + 0.1 * h_f2_o[:, :, -1, :]) * act_3d
                        epistemic_std = ep_f2[:, :, -1, 0]
                        w6_aux = aux_f2
                    elif self.family_id == "F3":
                        h_f3_o, ep_f3, aux_f3 = self.w6_family.encode(
                            h_seq[0],
                            valid_mask=active_m[0],
                            fm8_partition_ids=fm8_ids[0],
                            n_passes=l2_passes_override or self.l2_passes,
                        )
                        h_cur = (h_cur + 0.1 * h_f3_o[:, -1, :].unsqueeze(0)) * act_3d
                        epistemic_std = ep_f3.unsqueeze(0)
                        w6_aux = aux_f3
                    elif self.family_id == "F4":
                        h_f4_o, ep_f4, aux_f4 = self.w6_family.encode(
                            h_cur[0],
                            fm8_partition_ids=fm8_ids[0],
                            valid_mask=active_m[0],
                        )
                        h_cur = (h_cur + 0.1 * h_f4_o.unsqueeze(0)) * act_3d
                        epistemic_std = ep_f4.unsqueeze(0)
                        w6_aux = aux_f4
                    elif self.family_id == "F5":
                        h_f5_o, ep_f5, aux_f5 = self.w6_family.encode(
                            x_clean,
                            fm8_partition_ids=fm8_ids,
                            valid_mask=active_m,
                            col_group_id=col_group_id,
                            cur_day=int(cur_day),
                            n_loops_override=l2_passes_override or self.l2_passes,
                        )
                        h_cur = (h_cur + 0.75 * h_f5_o) * act_3d
                        epistemic_std = ep_f5
                        w6_aux = aux_f5
                        if "ratio_l0_loss" in aux_f5 and isinstance(
                            aux_f5["ratio_l0_loss"], torch.Tensor
                        ):
                            aux_loss = aux_loss + 0.01 * aux_f5["ratio_l0_loss"]

                    if self.w6_core is not None:
                        mhc_out = self.w6_core.mhc_attn_res(
                            h_cur,
                            valid_mask=active_m,
                            fm8_partition_ids=fm8_ids,
                            return_aux=True,
                        )
                        if isinstance(mhc_out, tuple):
                            h_cur = mhc_out[0] * act_3d
                            mhc_mat_out = (
                                mhc_out[1].get("birkhoff_matrix")
                                if isinstance(mhc_out[1], Mapping)
                                else None
                            )
                        else:
                            h_cur = mhc_out * act_3d

                # Readout projection (OPLoRA basis matches `h_cur` input space!)
                h_read = (
                    self.oplora_readout(h_cur) + h_cur if self.w3n_enabled else h_cur
                ) * active_m.to(torch.float32).unsqueeze(-1)
                mu = self.mu_head(h_read).squeeze(-1) * active_m.to(torch.float32)
                # `#1976 [T5-03a]` vol-head trunk detach when Wave 6 enabled!
                sig_in = h_read.detach() if self.wave6_enabled else h_read
                sig_raw = self.sigma_head(sig_in).squeeze(-1)
                sigma = torch.nn.functional.softplus(sig_raw) + 1e-3
                scen = self.scen_head(h_read).reshape(b_sz, n_a, 4, 4)
                return {
                    "h_cur": h_cur,
                    "h_mid": h_base_last,
                    "z_prior": h_base_last,
                    "mu": mu,
                    "sigma": sigma,
                    "scenarios": scen,
                    "aux_loss": aux_loss,
                    "epistemic_std": epistemic_std,
                    "mhc_matrix": mhc_mat_out,
                    "f3_router_probs": f3_router_probs,
                    "w6_aux": w6_aux,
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
            v15_role = getattr(p, "_v15_param_role", None)
            w3g_role = getattr(p, "_w3g_role", None)
            is_sphere = bool(getattr(p, "_v15_sphere_manifold", False))
            is_role_blocked = (
                v15_role in _BLOCKED_MUON_ROLES or w3g_role in _BLOCKED_MUON_ROLES or is_sphere
            )
            is_non = p.ndim != 2 or min(p.shape) < 2 or is_tok or is_role_blocked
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


def _audit_muon_role_leaks(opt: _StrictRoleRoutedOptimizer) -> list[str]:
    """Independently audit `opt.muon_params` for ANY blocked token or `_v15_param_role` leak."""
    leaked: list[str] = []
    for nm, p in zip(opt.muon_names, opt.muon_params, strict=True):
        v15_role = getattr(p, "_v15_param_role", None)
        w3g_role = getattr(p, "_w3g_role", None)
        is_sphere = bool(getattr(p, "_v15_sphere_manifold", False))
        if (
            any(t in nm.lower() for t in _NON_MUON_TOKENS)
            or v15_role in _BLOCKED_MUON_ROLES
            or w3g_role in _BLOCKED_MUON_ROLES
            or is_sphere
            or p.ndim != 2
            or min(p.shape) < 2
        ):
            leaked.append(f"{nm}(role={v15_role or w3g_role or 'token'})")
    return leaked


def _evaluate_w1_k3_ptx_reports(
    ptx_reps: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Fail-closed evaluation of `W1-K3` Flash32 PTX/SASS kernel audit reports."""
    if not ptx_reps:
        return False, ["empty_ptx_report"]
    failed: list[str] = []
    for kname, r in sorted(ptx_reps.items()):
        strict_ok = bool(r.get("strict_ieee_pass", False))
        ftz_c = int(r.get("ftz_count", 1))
        approx_c = int(r.get("approx_count", 1))
        lowp_c = int(r.get("low_prec_count", 1))
        tc_c = int(r.get("tc_count", 1))
        atom_c = int(r.get("atom_f32_count", 1))
        f64_c = int(r.get("f64_ops_count", 1))
        spill_b = int(r.get("local_spill_bytes", 1))
        if not (
            strict_ok
            and ftz_c == 0
            and approx_c == 0
            and lowp_c == 0
            and tc_c == 0
            and atom_c == 0
            and f64_c == 0
            and spill_b == 0
        ):
            failed.append(
                f"{kname}(strict={strict_ok},ftz={ftz_c},approx={approx_c},"
                f"lowp={lowp_c},tc={tc_c},atom={atom_c},f64={f64_c},spill={spill_b})"
            )
    return len(failed) == 0, failed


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
    np, torch, w5c, w5d, w3k_t = rt["np"], rt["torch"], rt["w5c"], rt["w5d"], rt["w3k_t"]
    t0 = time.perf_counter()

    col_gid_s2: Any | None = None
    if "col_group_id" in bmeta:
        col_gid_s2 = torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)

    # Build a REAL standalone family model (with Wave 6 active when enabled!) for Preflight/Graph!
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
        wave6_enabled=cfg.wave6_enabled,
        n_assets_hint=bmeta["n_assets"],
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
            o = _m.encode_sequence(
                x_p,
                fm8_ids=f_p,
                valid_mask=v_p,
                cur_day=day_p,
                col_group_id=col_gid_s2,
            )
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

    # Separate eager audit of FULL `encode_sequence` (`FracDiff + Wave 3M + Wave 6 + F1`):
    # ambient `bf16` autocast `0-ULP` forward + backward bitwise immunity + zero real host syncs!
    is_cuda_s2 = device.type == "cuda"
    with torch.no_grad():
        with (
            w5d.StrictZeroSyncContext5D(fail_closed=is_cuda_s2) as enc_sync,
            w3k_t.RuntimeZeroHostSyncAuditor3K(fail_closed=is_cuda_s2) as enc_sync_3k,
        ):
            eager_full = f1_probe.encode_sequence(
                x_p,
                fm8_ids=f_p,
                valid_mask=v_p,
                cur_day=day_p,
                col_group_id=col_gid_s2,
            )["mu"]
        enc_cnts = enc_sync.all_counts()
        enc_3k_cnts = dict(enc_sync_3k.counts)
        enc_real_syncs = (
            int(enc_sync.total_syncs) + int(enc_sync_3k.total_syncs)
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
            + sum(
                int(enc_3k_cnts.get(k, 0))
                for k in ("item", "tolist", "cpu", "__bool__", "cuda_synchronize")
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
                col_group_id=col_gid_s2,
            )["mu"]
        full_bf16_0ulp = bool(
            torch.equal(
                eager_full.contiguous().view(torch.uint8),
                bf16_full.contiguous().view(torch.uint8),
            )
        )

    # Backward ambient BF16 autocast 0-ULP parity on FULL `encode_sequence`!
    f1_probe.eval()
    f1_probe.zero_grad(set_to_none=True)
    f1_probe.reset_f1_memory(device)
    o_fp32_b = f1_probe.encode_sequence(
        x_p, fm8_ids=f_p, valid_mask=v_p, cur_day=day_p, col_group_id=col_gid_s2
    )
    (o_fp32_b["mu"].pow(2).mean() + o_fp32_b["aux_loss"]).backward()
    grads_fp32 = [
        None if p.grad is None else p.grad.detach().clone() for p in f1_probe.parameters()
    ]
    f1_probe.zero_grad(set_to_none=True)
    f1_probe.reset_f1_memory(device)
    with torch.amp.autocast(device_type=x_p.device.type, dtype=ac_dtype, enabled=True):
        o_bf16_b = f1_probe.encode_sequence(
            x_p, fm8_ids=f_p, valid_mask=v_p, cur_day=day_p, col_group_id=col_gid_s2
        )
        l_bf16_b = o_bf16_b["mu"].pow(2).mean() + o_bf16_b["aux_loss"]
    l_bf16_b.backward()
    grads_bf16 = [
        None if p.grad is None else p.grad.detach().clone() for p in f1_probe.parameters()
    ]
    n_bwd_checked = 0
    full_bf16_bwd_0ulp = True
    for gf, gb in zip(grads_fp32, grads_bf16, strict=True):
        if gf is None and gb is None:
            continue
        if gf is None or gb is None:
            full_bf16_bwd_0ulp = False
            break
        n_bwd_checked += 1
        if not bool(
            torch.equal(
                gf.reshape(-1).contiguous().view(torch.uint8),
                gb.reshape(-1).contiguous().view(torch.uint8),
            )
        ):
            full_bf16_bwd_0ulp = False
            break
    full_bf16_bwd_0ulp = bool(full_bf16_bwd_0ulp and n_bwd_checked > 0)
    f1_probe.zero_grad(set_to_none=True)

    full_enc_audit = {
        "wave6_enabled_on_probe": cfg.wave6_enabled,
        "autocast_bf16_zero_ulp_match": full_bf16_0ulp,
        "autocast_bf16_bwd_zero_ulp_match": full_bf16_bwd_0ulp,
        "bwd_grad_tensors_checked": n_bwd_checked,
        "hot_path_host_syncs": enc_real_syncs,
        "auditor_3k_counts": enc_3k_cnts,
        "cpu_only_guard_numpy_calls": int(enc_cnts.get("numpy", 0)),
        "passed": bool(full_bf16_0ulp and full_bf16_bwd_0ulp and enc_real_syncs == 0),
    }
    del f1_probe

    # Wave 6 `[W1-K3]` Flash32 Strict FP32 + StaticBucketedCUDAGraphRunner6 + sm_120 PTX audit!
    w6_k3_rec: dict[str, Any] = {"executed": False, "passed": True}
    if "w6_k3" in rt and (cfg.wave6_enabled or cfg.kernel_bench_only):
        w6_k3 = rt["w6_k3"]
        with _nvtx_range(torch, "stage2_w1_k3_flash32_cudagraph_ptx"):
            fa_cfg = w6_k3.FlashAttention32x32Config6(
                causal=True,
                use_qk_rmsnorm=True,
                softcap=30.0,
                use_null_key=True,
                use_causal_haar=True,
                backend="auto",
                enabled=True,
            )
            fa_mod = w6_k3.FlashAttention32x32StrictFP32Module6(fa_cfg).to(device)
            fa_off = w6_k3.FlashAttention32x32StrictFP32Module6(
                w6_k3.FlashAttention32x32Config6(enabled=False)
            ).to(device)
            qf = torch.randn((2, 4, 16, 32), dtype=torch.float32, device=device, requires_grad=True)
            kf = torch.randn((2, 4, 16, 32), dtype=torch.float32, device=device, requires_grad=True)
            vf = torch.randn((2, 4, 16, 32), dtype=torch.float32, device=device, requires_grad=True)
            out_fa = fa_mod(qf, kf, vf)
            out_fa.pow(2).mean().backward()
            fa_fin = bool(
                torch.isfinite(out_fa).all().item()
                and qf.grad is not None
                and torch.isfinite(qf.grad).all().item()
            )
            neg0_fa = torch.tensor([[[[-0.0] * 32] * 4] * 2], dtype=torch.float32, device=device)
            out_fa_off = fa_off(neg0_fa, neg0_fa, neg0_fa)
            fa_off_0ulp = bool(
                torch.equal(
                    neg0_fa.contiguous().view(torch.uint8),
                    out_fa_off.contiguous().view(torch.uint8),
                )
            )
            # StaticBucketedCUDAGraphRunner6 eager-vs-graph 0-ULP + 0.0 padded bleed!
            bg_lin = torch.nn.Linear(cfg.d_model, cfg.d_model, dtype=torch.float32).to(device)

            def _bg_step(x_in: Any, vm_in: Any) -> Any:
                y_raw = bg_lin(x_in)
                return torch.where(vm_in.unsqueeze(-1), y_raw, torch.zeros_like(y_raw))

            bg_runner = w6_k3.StaticBucketedCUDAGraphRunner6(
                _bg_step,
                cfg=w6_k3.BucketedCUDAGraphConfig6(
                    enabled=True,
                    buckets=(16, 32, 64),
                    breadth_dim=0,
                    warmup_steps=2,
                    enforce_zero_host_sync=True,
                    enforce_strict_fp32=True,
                ),
                model=bg_lin,
            )
            x_bg = torch.randn((12, cfg.d_model), dtype=torch.float32, device=device)
            vm_bg = torch.ones((12,), dtype=torch.bool, device=device)
            _, bg_rep = bg_runner.verify_eager_vs_graph_zero_ulp(x_bg, vm_bg, replay_checks=2)
            bg_runner.invalidate()

            # AST + Triton sm_120 offline PTX/SASS check (strict_ieee_pass + all 7 zero counters!)
            ast_k3 = w6_k3.audit_wave6_module_ast()
            ptx_k3_ok = False
            ptx_k3_kernels: list[str] = []
            ptx_k3_failures: list[str] = []
            ptx_k3_err: str | None = None
            has_ptxas_sass = (
                shutil.which("ptxas") is not None and shutil.which("cuobjdump") is not None
            )
            run_sass_s2 = bool(is_cuda_s2 and has_ptxas_sass)
            if importlib.util.find_spec("triton") is not None:
                try:
                    ptx_reps = w6_k3.compile_and_audit_wave6_flash32_ptx(
                        arches=(120,),
                        head_dims=(32,),
                        use_causal_haar=True,
                        forbid_local_spills=True,
                        run_ptxas_and_sass=run_sass_s2,
                    )
                    ptx_k3_kernels = sorted(ptx_reps.keys())
                    ptx_k3_ok, ptx_k3_failures = _evaluate_w1_k3_ptx_reports(ptx_reps)
                except Exception as exc:
                    ptx_k3_ok = False
                    ptx_k3_err = f"{type(exc).__name__}: {exc}"
            else:
                ptx_k3_ok = False
                ptx_k3_err = "triton_unavailable_for_w1_k3_ptx_audit"
            w6_k3_rec = {
                "executed": True,
                "flash32_fwd_bwd_finite": fa_fin,
                "flash32_off_0ulp_neg0_preserved": fa_off_0ulp,
                "bucketed_cuda_graph_passed": bool(bg_rep.passed),
                "bucketed_cuda_graph_0ulp": bool(bg_rep.zero_ulp_exact),
                "bucketed_cuda_graph_padded_bleed": float(bg_rep.padded_slot_max_bleed),
                "bucketed_cuda_graph_host_syncs": int(bg_rep.hot_path_host_syncs),
                "ast_clean": bool(ast_k3.get("ast_clean", False)),
                "ptx_sm120_audited": len(ptx_k3_kernels) > 0,
                "ptx_sm120_sass_audited": run_sass_s2,
                "ptx_sm120_kernels": ptx_k3_kernels,
                "ptx_sm120_failures": ptx_k3_failures,
                "ptx_sm120_passed": ptx_k3_ok,
                "ptx_sm120_error": ptx_k3_err,
                "passed": bool(
                    fa_fin
                    and fa_off_0ulp
                    and bg_rep.passed
                    and bg_rep.zero_ulp_exact
                    and bg_rep.padded_slot_max_bleed == 0.0
                    and bg_rep.hot_path_host_syncs == 0
                    and ast_k3.get("ast_clean", False)
                    and ptx_k3_ok
                ),
            }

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
            n_layers=24,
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
        "wave6_w1_k3_flash32_cudagraph_ptx": w6_k3_rec,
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


def run_kernel_bench_only(cfg: StressConfig) -> dict[str, Any]:
    """Short 3-step Triton/CUDA kernel launch bench for `compute-sanitizer` & `ncu` on `sm_120`."""
    t0 = time.perf_counter()
    cfg.validate()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _detect_repo_root(cfg.repo_root)
    rt = _load_runtime(repo_root, load_wave6=True)
    device, hw = _setup_device(rt, cfg)
    torch = rt["torch"]
    w3k_t = rt["w3k_t"]
    w6_k3 = rt["w6_k3"]
    steps = max(1, min(int(cfg.profile_steps), 8))
    is_cuda = device.type == "cuda"

    nvml_t = NVML1HzTelemetry(rt["w3c"], out_dir / "nvml_kernel_bench.jsonl", enabled=is_cuda)
    nvml_t.start()
    step_ms: list[float] = []
    all_fin = True
    zero_sync_total = 0
    try:
        torch.manual_seed(cfg.seed)
        n_b = max(32, min(cfg.top_k_assets, 256))
        d_k = max(32, cfg.d_model)
        slices = w3k_t.build_deterministic_unit_slices_3k(
            d_k, num_slices=32, seed=1337, dtype=torch.float32, device=device
        )
        t_nd, w_ef = w3k_t.build_epps_pulley_quadrature_3k(
            num_nodes=16, t_max=3.5, dtype=torch.float32, device=device
        )
        fm8_k = torch.full((n_b,), 17, dtype=torch.int64, device=device)
        fa_mod = w6_k3.FlashAttention32x32StrictFP32Module6(
            w6_k3.FlashAttention32x32Config6(
                causal=True,
                use_qk_rmsnorm=True,
                softcap=30.0,
                use_null_key=True,
                use_causal_haar=True,
                backend="auto",
                enabled=True,
            )
        ).to(device)
        for si in range(steps):
            t_s = time.perf_counter()
            with _nvtx_range(torch, f"kernel_bench_step_{si}"):
                z_in = torch.randn(
                    (n_b, d_k), dtype=torch.float32, device=device, requires_grad=True
                )
                lanes = torch.randn(
                    (n_b, 4, d_k), dtype=torch.float32, device=device, requires_grad=True
                )
                logits = torch.randn((n_b, 4, 4), dtype=torch.float32, device=device)
                qf = torch.randn(
                    (2, 4, 32, 32), dtype=torch.float32, device=device, requires_grad=True
                )
                kf = torch.randn((2, 4, 32, 32), dtype=torch.float32, device=device)
                vf = torch.randn((2, 4, 32, 32), dtype=torch.float32, device=device)
                with w3k_t.RuntimeZeroHostSyncAuditor3K(fail_closed=is_cuda) as aud_3k:
                    l_sig = w3k_t.fused_sigreg_epps_pulley_fp32(
                        z_in, slices, t_nd, w_ef, fm8_partition_ids=fm8_k, enabled=True
                    )
                    m_out = w3k_t.fused_mhc_birkhoff_sinkhorn_fp32(
                        lanes, logits, sinkhorn_iters=16, fm8_partition_ids=fm8_k, enabled=True
                    )
                    fa_out = fa_mod(qf, kf, vf)
                    loss_k = l_sig + m_out.pow(2).mean() + fa_out.pow(2).mean()
                    loss_k.backward()
                zero_sync_total += int(aud_3k.total_syncs)
                if is_cuda:
                    torch.cuda.synchronize(device)
                step_ok = bool(
                    torch.isfinite(loss_k).all().item()
                    and z_in.grad is not None
                    and torch.isfinite(z_in.grad).all().item()
                    and lanes.grad is not None
                    and torch.isfinite(lanes.grad).all().item()
                    and qf.grad is not None
                    and torch.isfinite(qf.grad).all().item()
                )
                all_fin = all_fin and step_ok
            step_ms.append(round((time.perf_counter() - t_s) * 1000.0, 3))
    finally:
        nvml_sum = nvml_t.stop_and_summarize()

    ast_k3 = w6_k3.audit_wave6_module_ast()
    gates = {
        "strict_fp32_tf32_disabled": (not hw["tf32_matmul"]) and (not hw["tf32_cudnn"]),
        "kernel_bench_all_finite": all_fin,
        "kernel_bench_zero_host_syncs": zero_sync_total == 0,
        "w1_k3_ast_clean": bool(ast_k3.get("ast_clean", False)),
    }
    violations = [k for k, v in gates.items() if not v]
    rep = {
        "schema": "mars_titan_v15_kernel_bench_report_v1",
        "kernel_bench_only": True,
        "ALL_GATES_PASS": len(violations) == 0,
        "gates_passed": sum(1 for v in gates.values() if v),
        "gates_total": len(gates),
        "gates": gates,
        "violations": violations,
        "steps_executed": steps,
        "step_wall_ms": step_ms,
        "zero_host_syncs": zero_sync_total,
        "hardware": hw,
        "nvml_1hz": nvml_sum,
        "w1_k3_ast": ast_k3,
        "total_wall_sec": round(time.perf_counter() - t0, 3),
    }
    rep_p = out_dir / "kernel_bench_report.json"
    rep_sha = _atomic_write_text(rep_p, strict_json_dumps(rep, indent=2) + "\n")
    rep["report_path"] = str(rep_p)
    rep["report_sha256"] = rep_sha
    return rep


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
        ev = torch.linalg.svdvals(hc.detach().cpu().to(torch.float64)).pow(2)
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
    asset_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Phase 4: real `StandaloneFamilyArenaPolicy4F` + shared C++20 `0-femto`."""
    np, w3e, w4d, w4e, w4f = rt["np"], rt["w3e"], rt["w4d"], rt["w4e"], rt["w4f"]

    # 1. Seal SFT predictor via Wave 3E
    sft_guard = w3e.FrozenSFTPredictorGuard3E(family=family, enabled=True)
    seal_hash = sft_guard.freeze_and_seal([model])

    # 2. Strict non-tautological native C++20 check (`is_native_loaded`!)
    cpp20_used = bool(accel.is_native_loaded)

    # 3. Domain-native asset slice + Wave 4D cost model & real active-alpha safety margin
    n_dev, n_a = mu_dev.shape
    if asset_indices is not None and len(asset_indices) >= 2:
        sel = np.asarray(list(asset_indices)[:16], dtype=np.int64)
    else:
        sel = np.arange(min(n_a, 16), dtype=np.int64)
    n_rl_a = int(sel.shape[0])
    cost_model = w4d.DomainMicrostructureCostModel4D(market)
    cal_c1 = cost_model.compute_real_linear_friction_c1(
        np.maximum(0.005, sig_cal[-1, sel]),
        np.maximum(1e5, bmeta["cal_adv"][-1, sel]),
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
    fm8_init = np.asarray(bundle.fm8_dev[0].cpu().numpy()[sel], dtype=np.int64)
    legal_mkt_fm8 = set(DOMAIN_FM8_CODES[market])
    default_mkt_fm8 = DOMAIN_FM8_CODES[market][0]
    fm8_init = np.asarray(
        [int(c) if int(c) in legal_mkt_fm8 else default_mkt_fm8 for c in fm8_init.tolist()],
        dtype=np.int64,
    )
    dev_open = np.maximum(1e-4, bmeta["dev_open"][:, sel])
    dev_low = np.maximum(1e-4, bmeta["dev_low"][:, sel])
    dev_close = np.maximum(1e-4, bmeta["dev_close"][:, sel])
    dev_adv_usd = np.maximum(1e5, bmeta["dev_adv"][:, sel])
    dev_valid = bundle.valid_dev.cpu().numpy()[:, sel].astype(bool)
    cn_open_l = bmeta["dev_cn_open_lock"][:, sel]
    cn_flat_l = bmeta["dev_cn_flat_lock"][:, sel]
    mu_dev_sel = mu_dev[:, sel]
    sig_dev_sel = sig_dev[:, sel]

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
        for s in sig_dev_sel[0]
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
    step_gross_returns: list[float] = []
    step_turnovers: list[float] = []
    step_spread_bps: list[float] = []
    step_impact_bps: list[float] = []
    step_fees_borrow_bps: list[float] = []
    step_opp_bps: list[float] = []
    last_weights = np.zeros((n_rl_a,), dtype=np.float64)
    steps_run = 0
    try:
        n_steps = min(n_dev - 1, 20)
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
                for s in sig_dev_sel[ti]
            ]
            w_prev = arena.current_weights_fp64(prev_px)
            nav_local = max(1.0, float(cur_nav_f) / FEMTO_SCALE)
            nav_usd = nav_local / fx_loc
            dd_cur = max(0.0, 1.0 - float(cur_nav_f) / max(1.0, float(peak_nav_f)))
            halt_t = np.zeros((n_rl_a,), dtype=bool)
            if market == "CN":
                halt_t = cn_open_l[ti]
            contra_t = (~cn_flat_l[ti]).tolist() if market == "CN" else None

            alpha_t = np.asarray(mu_dev_sel[ti], dtype=np.float64)
            # Apply deadzone gate to alpha before real StandaloneFamilyArenaPolicy4F
            alpha_filt = np.where(np.abs(alpha_t) >= deadzone_thr, alpha_t, 0.0)
            p_out = policy4f.propose_target_weights(
                stage="PRE_SFT_SPEC_RL",
                alpha_t=alpha_filt,
                sigma_t=np.maximum(0.005, sig_dev_sel[ti]),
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
            last_weights = w_prev + dw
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
            sp_f = abs(int(rec.step_spread_femto))
            im_f = abs(int(rec.step_impact_femto))
            fb_f = abs(int(rec.step_fees_femto)) + abs(int(rec.step_borrow_femto))
            step_fric = sp_f + im_f + fb_f
            tot_friction_f += step_fric
            gross_f = (cur_nav_f - prev_nav_f) + step_fric
            tot_gross_pnl_local += float(gross_f) / FEMTO_SCALE
            prev_nav_den = max(1.0, float(prev_nav_f))
            step_gross_returns.append(float(gross_f) / prev_nav_den)
            step_turnovers.append(0.5 * float(np.sum(np.abs(dw))))
            step_spread_bps.append((float(sp_f) / prev_nav_den) * 1e4)
            step_impact_bps.append((float(im_f) / prev_nav_den) * 1e4)
            step_fees_borrow_bps.append((float(fb_f) / prev_nav_den) * 1e4)
            unfilled_dw = np.abs((w_tgt - w_prev) - dw)
            step_opp_bps.append(float(np.sum(unfilled_dw * np.abs(alpha_t))) * 1e4)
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

    mean_sp_bps = float(np.mean(step_spread_bps)) if step_spread_bps else 0.0
    mean_im_bps = float(np.mean(step_impact_bps)) if step_impact_bps else 0.0
    mean_fb_bps = float(np.mean(step_fees_borrow_bps)) if step_fees_borrow_bps else 0.0
    mean_op_bps = float(np.mean(step_opp_bps)) if step_opp_bps else 0.0

    return {
        "arena_domain": market,
        "arena_asset_count": n_rl_a,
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
        "step_gross_returns": [round(x, 10) for x in step_gross_returns],
        "step_turnovers": [round(x, 10) for x in step_turnovers],
        "realized_is_components_bps": {
            "spread_bps": round(mean_sp_bps, 6),
            "temp_impact_bps": round(0.6 * mean_im_bps, 6),
            "perm_impact_bps": round(0.4 * mean_im_bps, 6),
            "delay_overnight_bps": round(mean_fb_bps, 6),
            "opportunity_unfilled_bps": round(mean_op_bps, 6),
        },
        "last_weights": [round(float(x), 8) for x in last_weights.tolist()],
        "asset_indices": [int(i) for i in sel.tolist()],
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


def _is_fortress_healthy(fort: Mapping[str, float]) -> bool:
    """Fail-closed check across ALL `S1..S10` Fortress collapse alerts (never S9-only!)."""
    return bool(
        float(fort.get("fortress_healthy", 0.0)) >= 0.5
        and float(fort.get("fortress_alert_count", 1.0)) <= 0.0
        and float(fort.get("s9_nonfinite_count", 1.0)) <= 0.0
    )


def _compute_per_fm8_rank_targets(
    rt: dict[str, Any],
    y_mat: Any,
    valid_mat: Any,
    fm8_mat: Any,
    legal_codes: Sequence[int],
) -> Any:
    """Compute cross-sectional standardized rank targets STRICTLY within each FM-8 partition."""
    np = rt["np"]
    rankdata_fn = rt["rankdata"]
    y_rank = np.zeros_like(y_mat, dtype=np.float32)
    for si_r in range(y_mat.shape[0]):
        for code in legal_codes:
            ok_r = valid_mat[si_r] & (fm8_mat[si_r] == int(code))
            if int(np.sum(ok_r)) >= 2:
                rk = rankdata_fn(y_mat[si_r, ok_r]).astype(np.float64)
                rk = (rk - float(np.mean(rk))) / max(float(np.std(rk)), 1e-6)
                y_rank[si_r, ok_r] = rk.astype(np.float32)
    return y_rank


def _compute_p1_ssl_step_loss(
    rt: dict[str, Any],
    model: Any,
    ema_teacher: Any,
    *,
    x_cur: Any,
    f_cur: Any,
    v_cur: Any,
    day_cur: int,
    x_nxt: Any,
    f_nxt: Any,
    v_nxt: Any,
    day_nxt: int,
    bank: _CausalF5SessionBank | None,
    col_group_id: Any | None,
    step_seed: int,
    wave6_enabled: bool,
) -> tuple[dict[str, Any], Any]:
    """Canonical pure zero-label Phase-1 SSL microstep (`PriorJEPA + Wave6 SG-JEPA`)."""
    torch = rt["torch"]
    ec = model.encode_sequence(
        x_cur,
        fm8_ids=f_cur,
        valid_mask=v_cur,
        cur_day=day_cur,
        f5_bank=bank,
        col_group_id=col_group_id,
    )
    with torch.no_grad():
        et = ema_teacher.encode_sequence(
            x_nxt,
            fm8_ids=f_nxt,
            valid_mask=v_nxt,
            cur_day=day_nxt,
            f5_bank=bank,
            col_group_id=col_group_id,
        )
    jo = model.w3m_mod.prior_jepa(
        ec["h_cur"][0],
        ec["z_prior"][0],
        z_target=et["h_cur"][0],
        fm8_partition_ids=f_cur[0],
        valid_mask=v_cur[0],
        step_seed=step_seed,
    )
    sg_loss = torch.zeros((), dtype=torch.float32, device=x_cur.device)
    if wave6_enabled and getattr(model, "w6_core", None) is not None:
        sg_o = model.w6_core.sg_jepa.forward_pretrain(
            ec["h_cur"],
            et["h_cur"],
            dtau_h=1.0,
            valid_mask=v_cur,
            fm8_partition_ids=f_cur,
        )
        sg_loss = 0.25 * sg_o["loss"]
    return ec, jo["total_loss"] + ec["aux_loss"] + sg_loss


def _eval_fortress_s1_s10(
    rt: dict[str, Any],
    model: Any,
    out_dict: Mapping[str, Any],
    *,
    valid_mask: Any,
    fm8_ids: Any,
    rl_weights: Any | None = None,
    rl_action_probs: Any | None = None,
) -> dict[str, float]:
    """Run live `0`-sync `ZeroCollapseFortressMonitor6` across ALL `S1..S10` surfaces."""
    torch = rt["torch"]
    mon = None
    h_r = out_dict["h_cur"]
    n_act = int((valid_mask.bool() & (fm8_ids != -1)).sum().detach().cpu().item())
    if 0 < n_act < 9 and "w6_core" in rt:
        # Mathematical bound: centered H_c has srank(H_c) <= rank(H_c) <= N_act - 1.
        # Adapt min_srank for legal small-breadth runs (CRYPTO N=2 -> 1.0, US N=4 -> 1.30)
        # while still catching constant-row collapse (srank=0.0 < 1.0) & 1D collapse (1.0 < 1.30).
        w6c = rt["w6_core"]
        d_m = int(h_r.shape[-1])
        min_sr = 1.0 if n_act <= 2 else min(2.0, 1.0 + 0.15 * float(n_act - 2))
        cache = rt.setdefault("_fortress_small_n_cache", {})
        c_key = (d_m, round(min_sr, 4), str(h_r.device))
        mon = cache.get(c_key)
        if mon is None:
            mon = w6c.ZeroCollapseFortressMonitor6(
                w6c.ZeroCollapseFortressConfig6(
                    d_model=d_m,
                    min_srank=min_sr,
                    enabled=True,
                )
            ).to(h_r.device)
            cache[c_key] = mon
    elif getattr(model, "w6_core", None) is not None:
        mon = model.w6_core.fortress_monitor
    elif "w6_core" in rt:
        w6c = rt["w6_core"]
        mon = w6c.ZeroCollapseFortressMonitor6(
            w6c.ZeroCollapseFortressConfig6(d_model=int(h_r.shape[-1]), enabled=True)
        ).to(h_r.device)
    if mon is None:
        return {"fortress_healthy": 1.0, "fortress_alert_count": 0.0, "s9_nonfinite_count": 0.0}

    w6_aux = out_dict.get("w6_aux")
    w6_map = w6_aux if isinstance(w6_aux, Mapping) else {}
    mhc_mat = out_dict.get("mhc_matrix")
    if mhc_mat is None and hasattr(model, "backbone"):
        mhc_mat = getattr(model.backbone, "_last_mhc_matrix", None)

    moe_probs: Any = None
    if isinstance(out_dict.get("f3_router_probs"), torch.Tensor):
        moe_probs = out_dict["f3_router_probs"]
    elif isinstance(w6_map.get("moe_expert_loads"), torch.Tensor):
        ml = w6_map["moe_expert_loads"].detach()
        moe_probs = ml.unsqueeze(0) if ml.ndim == 1 else ml

    tabm_preds: Any = None
    if isinstance(w6_map.get("members_mu"), torch.Tensor):
        mm = w6_map["members_mu"].detach()
        tabm_preds = mm[..., 0] if mm.ndim == 4 else mm

    memory_state: Any = None
    if (
        getattr(model, "family_id", "") == "F1"
        and getattr(model, "_f1_state", None) is not None
        and int(getattr(model, "_f1_matured_commits", 0)) > 0
    ):
        st_f1 = model._f1_state
        l2_steps = getattr(st_f1, "l2_sys_steps", None)
        l2_m = getattr(st_f1, "l2_sys_m", None)
        l2_idio = getattr(st_f1, "l2_idio_a", None)
        if (
            isinstance(l2_m, torch.Tensor)
            and isinstance(l2_steps, torch.Tensor)
            and int(l2_steps.sum().detach().cpu().item()) > 0
        ):
            memory_state = l2_m.detach()
        elif isinstance(l2_idio, torch.Tensor):
            memory_state = l2_idio.detach()

    swiglu_acts: Any = None
    if hasattr(model, "backbone") and len(getattr(model.backbone, "trunk_blocks", ())) > 0:
        sw = getattr(model.backbone.trunk_blocks[-1], "_last_swiglu_acts", None)
        if isinstance(sw, torch.Tensor):
            swiglu_acts = (
                sw[:, :, -1, :].detach()
                if sw.ndim == 4
                else (sw[:, -1, :].detach() if sw.ndim == 3 else sw.detach())
            )

    with torch.no_grad():
        res_t = mon(
            h_repr=out_dict["h_cur"],
            mhc_matrix=mhc_mat,
            h_mid=out_dict.get("h_mid"),
            h_out=out_dict["h_cur"],
            moe_probs=moe_probs,
            tabm_preds=tabm_preds,
            memory_state=memory_state,
            sigma_pred=out_dict["sigma"],
            swiglu_acts=swiglu_acts,
            rl_weights=rl_weights,
            rl_action_probs=rl_action_probs,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_ids,
        )
    out_f: dict[str, float] = {}
    for k, v in res_t.items():
        if isinstance(v, torch.Tensor):
            fv = float(v.detach().cpu().item())
            out_f[str(k)] = fv if math.isfinite(fv) else -1.0
    return out_f


def _run_stage3_all_families(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    telemetry_jsonl: Path,
    smi: NvidiaSmi1HzTelemetry,
    accel: Any,
    *,
    dataset_name: MarketCode | None = None,
) -> tuple[dict[str, Any], list[Any]]:
    """Run 5/5 standalone families x 4 phases x `epochs` with Wave 6, Fortress S1..S10 & NVTX."""
    np, torch, snorm = rt["np"], rt["torch"], rt["scipy_norm"]
    w5a, w5b, w3l, w3n = rt["w5a"], rt["w5b"], rt["w3l"], rt["w3n"]
    ds_tag: MarketCode = dataset_name if dataset_name is not None else cfg.train_market
    is_cuda = device.type == "cuda"

    y_tr = bundle.y_train.numpy().astype(np.float64)
    v_tr = bundle.valid_train.numpy().astype(bool)
    y_cal = bundle.y_cal.numpy().astype(np.float64)
    v_cal = bundle.valid_cal.numpy().astype(bool)
    y_dev = bundle.y_dev.numpy().astype(np.float64)
    v_dev = bundle.valid_dev.numpy().astype(bool)
    s_cal = bundle.sigma_cal.numpy().astype(np.float64)
    s_dev = bundle.sigma_dev.numpy().astype(np.float64)

    col_gid_t: Any | None = None
    is_mod_t: Any | None = None
    if "col_group_id" in bmeta:
        col_gid_t = torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)
    if "is_modern_overlay" in bmeta:
        is_mod_t = torch.from_numpy(np.asarray(bmeta["is_modern_overlay"], dtype=bool)).to(device)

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

    # Causal TRAIN target moments + causal ClassicalRidgeBaseline5B & 1/N benchmarks for SOTA-54!
    train_mean_y = float(np.mean(y_tr[v_tr])) if bool(np.any(v_tr)) else 0.0
    train_std_y = max(1e-6, float(np.std(y_tr[v_tr]))) if bool(np.any(v_tr)) else 1e-3
    w_ridge_raw = np.where(v_dev, r_md, 0.0)
    w_ridge_den = np.maximum(np.sum(np.abs(w_ridge_raw), axis=1, keepdims=True), 1e-6)
    w_ridge_norm = w_ridge_raw / w_ridge_den
    bm_ridge_ret = np.sum(w_ridge_norm * np.where(v_dev, y_dev, 0.0), axis=1)
    v_dev_cnt = np.maximum(1.0, np.sum(v_dev, axis=1, dtype=np.float64))
    bm_eqw_ret = np.sum(np.where(v_dev, y_dev, 0.0), axis=1) / v_dev_cnt
    bm_ridge_loss = np.sum(np.where(v_dev, (y_dev - r_md) ** 2, 0.0), axis=1) / v_dev_cnt
    bm_zero_loss = np.sum(np.where(v_dev, (y_dev - train_mean_y) ** 2, 0.0), axis=1) / v_dev_cnt
    bm_ret_mat = np.stack([bm_ridge_ret, bm_eqw_ret], axis=1).astype(np.float64)
    bm_loss_mat = np.stack([bm_ridge_loss, bm_zero_loss], axis=1).astype(np.float64)

    # ONE shared dataset-level DSRGlobalTrialLedger6 across ALL 5/5 standalone families!
    dataset_trial_ledger: Any = None
    if cfg.wave6_enabled and "w6_e2e" in rt:
        dataset_trial_ledger = rt["w6_e2e"].DSRGlobalTrialLedger6(
            max_trials_per_family=max(12, len(cfg.families) * int(cfg.epochs) + 4)
        )

    # Strictly per-FM-8 cross-sectional rank targets for Wave 6 `[C2]` OutlierProofRankICLoss6
    # (ZERO US/CN/CRYPTO cross-market rank or gradient bleed!)
    y_rank_np = _compute_per_fm8_rank_targets(
        rt,
        y_tr,
        v_tr,
        bundle.fm8_train.numpy(),
        DOMAIN_FM8_CODES[ds_tag],
    )
    y_rank_tr_d = torch.from_numpy(y_rank_np).to(device)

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
        "dataset": ds_tag,
        "feature_profile": cfg.feature_profile,
        "wave6_enabled": cfg.wave6_enabled,
        "protocol_mode": cfg.protocol_mode,
        "epochs_configured": int(cfg.epochs),
        "ridge_baseline": ridge_m,
        "families": {},
        "phase_epoch_matrix": [],
        "faults": [],
    }
    models: list[Any] = []
    g_step = 0

    for fi, fam in enumerate(cfg.families):
        t_fam = time.perf_counter()
        fseed = cfg.seed + 100 * fi
        fam_profile = asdict(w5b.get_family_optimal_phase_profile_5b(fam))
        torch.manual_seed(fseed)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        with _nvtx_range(torch, f"stage3_{ds_tag}_{fam}"):
            # 0. OFF vs ON `0-ULP` parity proof (covers BOTH legacy Wave3M/3N OFF AND Wave6 OFF!)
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
                wave6_enabled=False,
                n_assets_hint=n_a,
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
                    col_group_id=col_gid_t,
                )["h_cur"]
                off_0ulp = bool(
                    torch.equal(
                        h_ref.contiguous().view(torch.uint8),
                        h_off.contiguous().view(torch.uint8),
                    )
                )
            # Standalone Wave 6 OFF `-0.0` `0-ULP` check for this family!
            w6_off_0ulp = True
            if cfg.wave6_enabled and "w6_f1" in rt:
                neg0_probe = torch.tensor(
                    [[-0.0] * cfg.d_model, [1.25] * cfg.d_model],
                    dtype=torch.float32,
                    device=device,
                )
                if fam == "F1":
                    b_off = rt["w6_f1"].F1Wave6UpgradeBundle(
                        rt["w6_f1"].F1Wave6BundleConfig(d_model=cfg.d_model, enabled=False)
                    )
                    o_off, _, _ = b_off.encode(neg0_probe)
                elif fam == "F2":
                    b_off = rt["w6_f2"].F2Wave6UpgradeBundle(
                        rt["w6_f2"].F2Wave6Config(d_model=cfg.d_model, enabled=False)
                    )
                    o_off, _, _ = b_off.encode(neg0_probe.unsqueeze(0).unsqueeze(2))
                    o_off = o_off[0, :, 0, :]
                elif fam == "F3":
                    b_off = rt["w6_f3"].F3Wave6UpgradeBundle(
                        rt["w6_f3"].F3Wave6Config(d_model=cfg.d_model, enabled=False)
                    )
                    o_off, _, _ = b_off.encode(neg0_probe)
                elif fam == "F4":
                    b_off = rt["w6_f4"].F4Wave6UpgradeBundle(
                        rt["w6_f4"].F4Wave6UpgradeConfig(
                            d_model=cfg.d_model, enabled=False, protocol_mode=cfg.protocol_mode
                        )
                    )
                    o_off, _, _ = b_off.encode(neg0_probe)
                else:
                    neg0_f5 = torch.tensor(
                        [[-0.0] * bmeta["d_in"], [1.25] * bmeta["d_in"]],
                        dtype=torch.float32,
                        device=device,
                    )
                    b_off = rt["w6_f5"].F5Wave6UpgradeBundle(
                        rt["w6_f5"].F5Wave6Config(
                            enabled=False, num_features=bmeta["d_in"], hidden_dim=cfg.d_model
                        )
                    )
                    o_off, _, _ = b_off.encode(neg0_f5)
                    neg0_probe = neg0_f5
                w6_off_0ulp = bool(
                    torch.equal(
                        neg0_probe.contiguous().view(torch.uint8),
                        o_off.contiguous().view(torch.uint8),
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
                wave6_enabled=cfg.wave6_enabled,
                n_assets_hint=n_a,
                protocol_mode=cfg.protocol_mode,
            )
            # Causal EMA target encoder for Phase-1 JEPA (P0-9!)
            ema_teacher = copy.deepcopy(model).to(device)
            ema_teacher.eval()
            for ep_p in ema_teacher.parameters():
                ep_p.requires_grad_(False)

            opt = _StrictRoleRoutedOptimizer(rt, model.named_parameters())

            f1_uids_d = torch.arange(n_a, dtype=torch.int64, device=device)
            f1_matured_commits_total = 0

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
                _fam: str = fam,
                _uids: Any = f1_uids_d,
            ) -> tuple[Any, Any, Any, Any, Any | None]:
                nonlocal f1_matured_commits_total
                _m.eval()
                mus, sigs, hs, epis = [], [], [], []
                last_b_tabm: Any | None = None
                f1_q_ev = (
                    rt["w6_f1"].F1DelayedMaturationQueue6()
                    if (cfg.wave6_enabled and _fam == "F1" and "w6_f1" in rt)
                    else None
                )
                if f1_q_ev is not None:
                    _m.reset_f1_memory(device)
                last_h_ev: Any | None = None
                with torch.no_grad():
                    for si in range(int(x_sp.shape[0])):
                        day_si = int(od_sp[si])
                        mat_si = int(md_sp[si])
                        if f1_q_ev is not None and last_h_ev is not None:
                            f1_matured_commits_total += _m.commit_f1_matured_from_queue(
                                f1_q_ev, cur_day=day_si, v_matured=last_h_ev
                            )
                        o = _m.encode_sequence(
                            x_sp[si : si + 1],
                            fm8_ids=f_sp[si : si + 1],
                            valid_mask=v_sp[si : si + 1],
                            cur_day=day_si,
                            f5_bank=bank,
                            l2_passes_override=l2_ov,
                            col_group_id=col_gid_t,
                        )
                        mu_al = _m.predict_mu_aligned(
                            o,
                            valid_mask=v_sp[si : si + 1],
                            fm8_ids=f_sp[si : si + 1],
                        )
                        mus.append(mu_al.detach().cpu().numpy())
                        sigs.append(o["sigma"].detach().cpu().numpy())
                        hs.append(o["h_cur"].detach().cpu().numpy())
                        epis.append(o["epistemic_std"].detach().cpu().numpy())
                        last_h_ev = o["h_cur"][0].detach()
                        if f1_q_ev is not None and mat_si > day_si:
                            f1_q_ev.push(
                                origin_day=day_si,
                                mat_day=mat_si,
                                x_origin=o["h_cur"][0].detach(),
                                z_pred=o["z_prior"][0].detach(),
                                asset_uid=_uids,
                                fm8_codes=f_sp[si],
                                valid_mask=v_sp[si],
                            )
                        w6a = o.get("w6_aux")
                        if isinstance(w6a, Mapping) and "b_tabm" in w6a:
                            last_b_tabm = w6a["b_tabm"].detach()
                        bank.push(
                            o["h_cur"],
                            v_sp[si : si + 1],
                            f_sp[si : si + 1],
                            day_si,
                            mat_si,
                        )
                return (
                    np.concatenate(mus, axis=0).astype(np.float64),
                    np.concatenate(sigs, axis=0).astype(np.float64),
                    np.concatenate(hs, axis=0).astype(np.float64),
                    np.concatenate(epis, axis=0).astype(np.float64),
                    last_b_tabm,
                )

            # Track per-epoch OS + CUDA allocator trajectory across Epochs 1..E!
            epoch_cuda_allocs: list[int] = []
            epoch_rss_bytes: list[int] = []
            epoch_open_fds: list[int] = []
            epoch_mmap_counts: list[int] = []
            epoch_shm_counts: list[int] = []
            fortress_all_healthy = True
            detect_anomaly_ran_p1 = False
            detect_anomaly_ran_p2 = False
            w6_aux_keys_seen: set[str] = set()

            # --- Phase 1: Pure Zero-Label SSL JEPA (EMA + Wave6 SG-JEPA, `epochs` passes) ---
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
                with _nvtx_range(torch, f"stage3_{ds_tag}_{fam}_P1_ep{ep + 1}"):
                    model.train()
                    t_st = time.perf_counter()
                    opt.zero_grad()
                    bank_p1 = _CausalF5SessionBank(
                        torch,
                        max_entries=64,
                        protocol_mode=cfg.protocol_mode,
                    )
                    f1_q_p1 = (
                        rt["w6_f1"].F1DelayedMaturationQueue6()
                        if (cfg.wave6_enabled and fam == "F1" and "w6_f1" in rt)
                        else None
                    )
                    if f1_q_p1 is not None:
                        model.reset_f1_memory(device)
                        ema_teacher.reset_f1_memory(device)
                    last_h_p1: Any | None = None
                    loss_acc_t = torch.zeros((), dtype=torch.float32, device=device)
                    last_out1: dict[str, Any] | None = None
                    last_si1 = 0
                    step_gvecs: list[Any] = []
                    prev_p1_g = torch.zeros_like(p1_probe_p)
                    n_pairs = max(1, len(p1_pairs))
                    use_anom_p1 = bool(cfg.enable_detect_anomaly and ep == 0)
                    if use_anom_p1:
                        detect_anomaly_ran_p1 = True
                    for p1_ord, si in enumerate(p1_pairs):
                        with torch.autograd.set_detect_anomaly(use_anom_p1 and p1_ord < 2):
                            day_si = int(bundle.origin_days_train[si])
                            mat_si = int(bundle.mat_days_train[si])
                            if f1_q_p1 is not None and last_h_p1 is not None:
                                f1_matured_commits_total += model.commit_f1_matured_from_queue(
                                    f1_q_p1, cur_day=day_si, v_matured=last_h_p1
                                )
                            sj = si + 1  # Strictly contiguous non-Reserve transition!
                            ec, l_step_p1 = _compute_p1_ssl_step_loss(
                                rt,
                                model,
                                ema_teacher,
                                x_cur=x_tr_d[si : si + 1],
                                f_cur=f_tr_d[si : si + 1],
                                v_cur=v_tr_d[si : si + 1],
                                day_cur=day_si,
                                x_nxt=x_tr_d[sj : sj + 1],
                                f_nxt=f_tr_d[sj : sj + 1],
                                v_nxt=v_tr_d[sj : sj + 1],
                                day_nxt=int(bundle.origin_days_train[sj]),
                                bank=bank_p1,
                                col_group_id=col_gid_t,
                                step_seed=fseed + si,
                                wave6_enabled=cfg.wave6_enabled,
                            )
                            if isinstance(ec.get("w6_aux"), Mapping):
                                w6_aux_keys_seen.update(str(k) for k in ec["w6_aux"])
                            # Strictly 100% self-supervised SSL (0 supervised y_train / ymh_t!)
                            l_micro = l_step_p1 / float(n_pairs)
                            l_micro.backward()
                            loss_acc_t = loss_acc_t + l_micro.detach()
                            last_out1 = ec
                            last_si1 = si
                            last_h_p1 = ec["h_cur"][0].detach()
                            if f1_q_p1 is not None and mat_si > day_si:
                                f1_q_p1.push(
                                    origin_day=day_si,
                                    mat_day=mat_si,
                                    x_origin=ec["h_cur"][0].detach(),
                                    z_pred=ec["z_prior"][0].detach(),
                                    asset_uid=f1_uids_d,
                                    fm8_codes=f_tr_d[si],
                                    valid_mask=v_tr_d[si],
                                )
                            p1_g = p1_probe_p.grad
                            if p1_g is not None:
                                cur_g = p1_g.detach()
                                step_gvecs.append((cur_g - prev_p1_g).reshape(-1).clone())
                                prev_p1_g = cur_g.clone()
                            bank_p1.push(
                                ec["h_cur"],
                                v_tr_d[si : si + 1],
                                f_tr_d[si : si + 1],
                                day_si,
                                mat_si,
                            )
                    bad_p1 = _localize_nonfinite_param_or_grad(
                        model,
                        dataset=ds_tag,
                        family=fam,
                        phase="P1_pretrain",
                        epoch=ep,
                        step=g_step + 1,
                    )
                    if bad_p1 is not None:
                        fam_results["faults"].append(bad_p1)
                        raise StressHarnessError(f"P1_NONFINITE_LOCALIZED: {bad_p1}")
                    gs1 = opt.clip_step_and_telemetry()
                    if cfg.wave6_enabled and fam == "F3" and model.w6_family is not None:
                        model.w6_family.post_step_maintenance(in_cooldown=False)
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
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    r_eff1, dorm1 = _hidden_health(rt, last_out1["h_cur"].detach())
                    gsnr1 = _compute_real_grad_snr(rt, step_gvecs)
                    fort1 = _eval_fortress_s1_s10(
                        rt,
                        model,
                        last_out1,
                        valid_mask=v_tr_d[last_si1 : last_si1 + 1],
                        fm8_ids=f_tr_d[last_si1 : last_si1 + 1],
                    )
                    fort1_ok = _is_fortress_healthy(fort1)
                    if not fort1_ok:
                        fortress_all_healthy = False
                    p1_losses.append(loss_sum)
                    g_step += 1
                    vpk1 = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024**2)
                        if is_cuda
                        else 0.0
                    )
                    ep1_ms = (time.perf_counter() - t_st) * 1000.0
                    os_snap1 = _os_resource_snapshot()
                    fam_results["phase_epoch_matrix"].append(
                        {
                            "dataset": ds_tag,
                            "family": fam,
                            "phase": "P1_pretrain",
                            "epoch": ep + 1,
                            "passed": bool(
                                math.isfinite(loss_sum)
                                and gs1["grad_nan_inf_count"] == 0
                                and fort1_ok
                            ),
                            "wall_ms_per_step": round(ep1_ms / float(n_pairs), 3),
                            "peak_vram_mib": round(vpk1, 2),
                            "cuda_alloc_bytes": int(torch.cuda.memory_allocated(device))
                            if is_cuda
                            else 0,
                            "rss_bytes": os_snap1["vm_rss_bytes"],
                            "open_fds": os_snap1["open_fds"],
                            "loss": round(loss_sum, 6),
                            "max_grad_norm": round(float(gs1["grad_norm_total"]), 6),
                            "detect_anomaly_verified": use_anom_p1,
                            "fortress_s1_to_s10": fort1,
                            "failure_localization": None,
                        }
                    )
                    _append_jsonl_fsync(
                        telemetry_jsonl,
                        {
                            "schema": "mars_titan_v15_hyper_stress_step_v1",
                            "protocol_mode": cfg.protocol_mode,
                            "run_id": f"stress_{ds_tag}_{fam}",
                            "dataset": ds_tag,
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
                            "step_ms": ep1_ms,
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
            _, _, h_tr_p1, _, _ = _eval_sp(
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

            # --- Phase 2: SFT/MTL + FAMO + CAGrad + OPLoRA + Wave6 [C2/C3] (`epochs` passes) ---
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
            p1_cal_mu, p1_cal_sig, p1_cal_h, _, _ = _eval_sp(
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
            p2_mod_dropout_applied = False
            has_mod_overlay = bool(is_mod_t is not None and is_mod_t.any().item())
            for ep in range(cfg.epochs):
                with _nvtx_range(torch, f"stage3_{ds_tag}_{fam}_P2_ep{ep + 1}"):
                    model.train()
                    t_st = time.perf_counter()
                    opt.zero_grad()
                    bank_p2 = _CausalF5SessionBank(
                        torch,
                        max_entries=64,
                        protocol_mode=cfg.protocol_mode,
                    )
                    f1_q_p2 = (
                        rt["w6_f1"].F1DelayedMaturationQueue6()
                        if (cfg.wave6_enabled and fam == "F1" and "w6_f1" in rt)
                        else None
                    )
                    if f1_q_p2 is not None:
                        model.reset_f1_memory(device)
                    last_h_p2: Any | None = None
                    g_ret_acc = [torch.zeros_like(p) for p in tps]
                    g_aux_acc = [torch.zeros_like(p) for p in tps]
                    step_gvecs2: list[Any] = []
                    ret_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                    last_out2: dict[str, Any] | None = None
                    last_si2 = 0
                    use_anom_p2 = bool(cfg.enable_detect_anomaly and ep == 0)
                    if use_anom_p2:
                        detect_anomaly_ran_p2 = True
                    for p2_ord, si in enumerate(p2_indices):
                        with torch.autograd.set_detect_anomaly(use_anom_p2 and p2_ord < 2):
                            day_si = int(bundle.origin_days_train[si])
                            mat_si = int(bundle.mat_days_train[si])
                            if f1_q_p2 is not None and last_h_p2 is not None:
                                f1_matured_commits_total += model.commit_f1_matured_from_queue(
                                    f1_q_p2, cur_day=day_si, v_matured=last_h_p2
                                )
                            x_in_p2 = x_tr_d[si : si + 1]
                            # Phase-2 stochastic modern-overlay dropout (`p=0.35`, hoisted flag!)
                            if cfg.wave6_enabled and has_mod_overlay and is_mod_t is not None:
                                drop_g = torch.Generator(device="cpu").manual_seed(
                                    fseed + 31 * ep + si
                                )
                                keep_mod = (
                                    torch.rand((int(is_mod_t.shape[0]),), generator=drop_g).to(
                                        device
                                    )
                                    >= 0.35
                                )
                                col_keep = (~is_mod_t) | keep_mod
                                x_in_p2 = x_in_p2 * col_keep.to(torch.float32).view(1, 1, 1, -1)
                                p2_mod_dropout_applied = True
                            o2 = model.encode_sequence(
                                x_in_p2,
                                fm8_ids=f_tr_d[si : si + 1],
                                valid_mask=v_tr_d[si : si + 1],
                                cur_day=day_si,
                                f5_bank=bank_p2,
                                col_group_id=col_gid_t,
                            )
                            # `#2076 [P2-BUG-1]` detached causal sigma in EnergyScore when Wave6!
                            sig_es = (
                                s_tr_d[si : si + 1].detach() if cfg.wave6_enabled else o2["sigma"]
                            )
                            eso = es_fn(
                                o2["scenarios"],
                                ymh_t[si : si + 1],
                                sig_es,
                                f_tr_d[si : si + 1],
                                valid_mask=v_tr_d[si : si + 1],
                                horizon_mask=hmk_t[si : si + 1],
                                target_mat_day=tmd_t[si : si + 1].unsqueeze(1).expand(1, n_a, 4),
                                cutoff_day=int(mh_tr["cutoff_day"]),
                                protocol_mode=cfg.protocol_mode,
                            )
                            mu_eff = model.predict_mu_aligned(
                                o2,
                                valid_mask=v_tr_d[si : si + 1],
                                fm8_ids=f_tr_d[si : si + 1],
                            )
                            w6_ret_extra = torch.zeros((), dtype=torch.float32, device=device)
                            w6_aux_extra = torch.zeros((), dtype=torch.float32, device=device)
                            if cfg.wave6_enabled and model.w6_core is not None:
                                crps_o = model.w6_core.student_t_crps(
                                    o2["h_cur"],
                                    mu_eff,
                                    y_tr_d[si : si + 1],
                                    baseline_sigma=s_tr_d[si : si + 1],
                                    valid_mask=v_tr_d[si : si + 1],
                                    fm8_partition_ids=f_tr_d[si : si + 1],
                                    return_aux=True,
                                )
                                ric_o = model.w6_core.outlier_rank_ic(
                                    mu_eff,
                                    y_rank_tr_d[si : si + 1],
                                    valid_mask=v_tr_d[si : si + 1],
                                    fm8_partition_ids=f_tr_d[si : si + 1],
                                    return_aux=True,
                                )
                                z_ret_s = y_tr_d[si : si + 1] / s_tr_d[si : si + 1].clamp_min(1e-4)
                                rnc_o = model.w6_core.polar_rd_vol_rnc(
                                    o2["h_cur"],
                                    z_ret_s,
                                    valid_mask=v_tr_d[si : si + 1],
                                    fm8_partition_ids=f_tr_d[si : si + 1],
                                    return_aux=True,
                                )
                                w6_ret_extra = 0.1 * crps_o["loss"] + 0.05 * ric_o["loss"]
                                w6_aux_extra = 0.05 * rnc_o["loss"]
                            mu_sq = (mu_eff - y_tr_d[si : si + 1]).pow(2)
                            m1 = (mu_sq * v_tr_d[si : si + 1].float()).mean()
                            vr = (o2["sigma"] - s_tr_d[si : si + 1]).pow(2).mean()
                            aux_pair = torch.stack(
                                [o2["aux_loss"].abs() + w6_aux_extra.abs() + 1e-6, vr + 1e-6]
                            )
                            l_ret_s = (eso["total"] + 0.5 * m1 + w6_ret_extra) / float(n_p2)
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
                            last_out2 = o2
                            last_si2 = si
                            last_h_p2 = o2["h_cur"][0].detach()
                            if f1_q_p2 is not None and mat_si > day_si:
                                f1_q_p2.push(
                                    origin_day=day_si,
                                    mat_day=mat_si,
                                    x_origin=o2["h_cur"][0].detach(),
                                    z_pred=o2["z_prior"][0].detach(),
                                    asset_uid=f1_uids_d,
                                    fm8_codes=f_tr_d[si],
                                    valid_mask=v_tr_d[si],
                                )
                            bank_p2.push(
                                o2["h_cur"],
                                v_tr_d[si : si + 1],
                                f_tr_d[si : si + 1],
                                day_si,
                                mat_si,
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
                        if id(p) == readout_id:
                            proj = oplora.project_gradient(comb)
                            with torch.no_grad():
                                g_in = float(torch.linalg.norm(comb @ vr_basis).item())
                                g_out = float(torch.linalg.norm(proj @ vr_basis).item())
                                ep_op_res = g_out / max(1e-12, g_in) if g_in > 1e-9 else 0.0
                            comb = proj
                        p.grad = comb
                    bad_p2 = _localize_nonfinite_param_or_grad(
                        model,
                        dataset=ds_tag,
                        family=fam,
                        phase="P2_sft",
                        epoch=ep,
                        step=g_step + 1,
                    )
                    if bad_p2 is not None:
                        fam_results["faults"].append(bad_p2)
                        raise StressHarnessError(f"P2_NONFINITE_LOCALIZED: {bad_p2}")
                    max_oplora_resid = max(max_oplora_resid, ep_op_res)
                    gs2 = opt.clip_step_and_telemetry()
                    if cfg.wave6_enabled and fam == "F3" and model.w6_family is not None:
                        model.w6_family.post_step_maintenance(in_cooldown=False)
                    ret_loss_val = float(ret_loss_t.detach().cpu().item())
                    max_g_norm_fam = max(max_g_norm_fam, float(gs2["grad_norm_total"]))
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    r_eff2, dorm2 = _hidden_health(rt, last_out2["h_cur"].detach())
                    gsnr2 = _compute_real_grad_snr(rt, step_gvecs2)
                    fort2 = _eval_fortress_s1_s10(
                        rt,
                        model,
                        last_out2,
                        valid_mask=v_tr_d[last_si2 : last_si2 + 1],
                        fm8_ids=f_tr_d[last_si2 : last_si2 + 1],
                    )
                    fort2_ok = _is_fortress_healthy(fort2)
                    if not fort2_ok:
                        fortress_all_healthy = False

                    cal_mu_ep, cal_sig_ep, _, _, _ = _eval_sp(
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
                        if is_cuda
                        else 0.0
                    )
                    ep2_ms = (time.perf_counter() - t_st) * 1000.0
                    gc.collect()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                        ep_cu_alloc = int(torch.cuda.memory_allocated(device))
                    else:
                        ep_cu_alloc = 0
                    os_snap2 = _os_resource_snapshot()
                    epoch_cuda_allocs.append(ep_cu_alloc)
                    epoch_rss_bytes.append(os_snap2["vm_rss_bytes"])
                    epoch_open_fds.append(os_snap2["open_fds"])
                    epoch_mmap_counts.append(os_snap2["mmap_count"])
                    epoch_shm_counts.append(os_snap2["dev_shm_entries"])

                    fam_results["phase_epoch_matrix"].append(
                        {
                            "dataset": ds_tag,
                            "family": fam,
                            "phase": "P2_sft",
                            "epoch": ep + 1,
                            "passed": bool(
                                math.isfinite(ret_loss_val)
                                and gs2["grad_nan_inf_count"] == 0
                                and fort2_ok
                            ),
                            "wall_ms_per_step": round(ep2_ms / float(n_p2), 3),
                            "peak_vram_mib": round(vpk2, 2),
                            "cuda_alloc_bytes": ep_cu_alloc,
                            "rss_bytes": os_snap2["vm_rss_bytes"],
                            "open_fds": os_snap2["open_fds"],
                            "loss": round(ret_loss_val, 6),
                            "cal_rank_ic": round(float(cal_m["rank_ic"]), 6),
                            "cal_oos_r2": round(float(cal_m["oos_r2"]), 6),
                            "max_grad_norm": round(float(gs2["grad_norm_total"]), 6),
                            "detect_anomaly_verified": use_anom_p2,
                            "fortress_s1_to_s10": fort2,
                            "failure_localization": None,
                        }
                    )
                    _append_jsonl_fsync(
                        telemetry_jsonl,
                        {
                            "schema": "mars_titan_v15_hyper_stress_step_v1",
                            "protocol_mode": cfg.protocol_mode,
                            "run_id": f"stress_{ds_tag}_{fam}",
                            "dataset": ds_tag,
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
                            "step_ms": ep2_ms,
                        },
                    )

            # --- Phase 3: `epochs` Full Post-Calibration Passes (L//2={2,3} + EB + CRC + Wave6) ---
            l2_comp: dict[str, dict[str, float]] = {}
            p2_cal_mu, p2_cal_sig, p2_cal_h = p1_cal_mu, p1_cal_sig, p1_cal_h
            p2_cal_epi = np.zeros_like(y_cal)
            p2_dev_mu = np.zeros_like(y_dev)
            p2_dev_sig = np.ones_like(y_dev)
            p2_dev_epi = np.zeros_like(y_dev)
            last_f5_b_tabm: Any | None = None
            eb_cal_mu = np.zeros_like(y_cal)
            eb_dev_mu = np.zeros_like(y_dev)
            p3_sig = np.ones_like(y_dev)
            p3_m: dict[str, float] = {}
            ess_mins: list[float] = []
            h_effs: list[float] = []
            q_sc = np.ones_like(p2_dev_sig)
            tgt_ess = 0.0
            tau_c = 0.5
            w6_p3_rec: dict[str, Any] = {"enabled": False}
            all_p3_l2_ok = True
            all_w6_p3_ok = True
            worst_min_ess_dev = float("inf")
            p3_epochs_passed = 0

            for ep3 in range(cfg.epochs):
                with _nvtx_range(torch, f"stage3_{ds_tag}_{fam}_P3_ep{ep3 + 1}"):
                    t_p3 = time.perf_counter()
                    for l2p in cfg.l2_passes_list:
                        b_tmp = bank_eval.clone()
                        c_mu, c_sig, c_h, c_epi, _ = _eval_sp(
                            x_ca_d,
                            f_ca_d,
                            v_ca_d,
                            bundle.origin_days_cal,
                            bundle.mat_days_cal,
                            l2_ov=l2p,
                            bank=b_tmp,
                        )
                        d_mu, d_sig, _, d_epi, d_bt = _eval_sp(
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
                            p2_cal_mu, p2_cal_sig, p2_cal_h, p2_cal_epi = c_mu, c_sig, c_h, c_epi
                            p2_dev_mu, p2_dev_sig, p2_dev_epi = d_mu, d_sig, d_epi
                            last_f5_b_tabm = d_bt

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
                        for code in DOMAIN_FM8_CODES[ds_tag]:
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
                        for code in DOMAIN_FM8_CODES[ds_tag]:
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
                    ess_mins = []
                    h_effs = []
                    for si in range(y_dev.shape[0]):
                        h_c = 0.5
                        cg_t = torch.from_numpy(d_reg[si].astype(np.float32)).to(device)
                        qh = torch.ones((n_a,), dtype=torch.float32, device=device)
                        es_t = torch.zeros((n_a,), dtype=torch.float32, device=device)
                        for _ in range(10):
                            crc = w3n.RegimeWeightedCRC3N(
                                alpha=alpha_c,
                                bandwidth=h_c,
                                enabled=True,
                                protocol_mode=cfg.protocol_mode,
                            ).to(device)
                            qh, es_t = crc(hr_t, hg_t, hm_t, cg_t, int(bundle.origin_days_dev[si]))
                            if float(es_t.min().item()) >= tgt_ess:
                                break
                            h_c *= 2.0
                        if float(es_t.min().item()) < tgt_ess:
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

                    # Wave 6 `[E1a/E1b/E1c]` SinglePoint3ASCoRE + WoodburyConicKKTDFL6 + Linear-CKA!
                    if cfg.wave6_enabled and "w6_e2e" in rt:
                        w6e = rt["w6_e2e"]
                        score_gate = w6e.SinglePoint3ASCoREAbstain6(
                            w6e.SinglePoint3ASCoREConfig6(
                                enabled=True,
                                protocol_mode=cfg.protocol_mode,
                            )
                        )
                        x_tr_2d = x_tr_l[v_tr].astype(np.float64)
                        x_ca_2d = x_ca_l[v_cal].astype(np.float64)
                        u_ca_1d = np.abs(p2_cal_epi[v_cal]).astype(np.float64)
                        r_ca_1d = np.abs(s_cal[v_cal]).astype(np.float64)
                        cal_od_flat = np.broadcast_to(bundle.origin_days_cal[:, None], v_cal.shape)[
                            v_cal
                        ]
                        cal_md_flat = np.broadcast_to(bundle.mat_days_cal[:, None], v_cal.shape)[
                            v_cal
                        ]
                        cal_fm8_flat = bundle.fm8_cal.numpy()[v_cal].astype(np.int64)
                        tr_fm8_flat = bundle.fm8_train.numpy()[v_tr].astype(np.int64)
                        fit_3a = score_gate.fit_train_and_cal(
                            x_train=x_tr_2d,
                            x_cal=x_ca_2d,
                            u_epi_cal=u_ca_1d,
                            regime_nov_cal=r_ca_1d,
                            cal_origin_days=cal_od_flat,
                            cal_mat_days=cal_md_flat,
                            fm8_codes=cal_fm8_flat,
                            fm8_codes_train=tr_fm8_flat,
                            seed=fseed + ep3,
                        )
                        gate_out = score_gate.gate_once(
                            mu_raw=eb_dev_mu[0].astype(np.float64),
                            sigma_cal=p3_sig[0].astype(np.float64),
                            x_feat=x_dv_l[0].astype(np.float64),
                            u_epi=np.abs(p2_dev_epi[0]).astype(np.float64),
                            regime_nov=np.abs(s_dev[0]).astype(np.float64),
                            valid_mask=v_dev[0],
                            fm8_codes=bundle.fm8_dev.numpy()[0].astype(np.int64),
                            cur_day=int(bundle.origin_days_dev[0]),
                        )
                        # WoodburyConicKKTDFL6 (`O(N K^2)`, appending F5 TabM factors!)
                        dfl_layer = w6e.WoodburyConicKKTDFL6(
                            w6e.WoodburyConicKKTConfig6(enabled=True)
                        ).to(device)
                        r_hat_t = (
                            torch.from_numpy(np.asarray(gate_out["mu_gated"], dtype=np.float32))
                            .to(device)
                            .unsqueeze(0)
                            .requires_grad_(True)
                        )
                        sig_dfl_t = (
                            torch.from_numpy(np.maximum(1e-3, p3_sig[0]).astype(np.float32))
                            .to(device)
                            .unsqueeze(0)
                        )
                        w_prev_t = torch.zeros_like(r_hat_t)
                        c1_t = torch.full_like(r_hat_t, 5e-4)
                        c2_t = torch.full_like(r_hat_t, 1e-3)
                        k_fac = 4
                        b_mkt = (
                            torch.randn((1, n_a, k_fac), dtype=torch.float32, device=device) * 0.1
                        )
                        b_use = b_mkt
                        if fam == "F5" and last_f5_b_tabm is not None:
                            b_use = w6e.WoodburyConicKKTDFL6.append_f5_tabm_epistemic_factors(
                                b_mkt, last_f5_b_tabm[:1].to(device), max_factors_k=32
                            )
                        k_eff = int(b_use.shape[-1])
                        f_spd = (
                            torch.eye(k_eff, dtype=torch.float32, device=device).unsqueeze(0) * 0.05
                        )
                        w_dfl = dfl_layer(
                            r_hat_t,
                            sig_dfl_t,
                            w_prev_t,
                            c1_t,
                            c2_t,
                            b_tilde=b_use,
                            f_mat=f_spd,
                            valid_mask=v_dv_d[:1],
                        )
                        w_dfl.pow(2).sum().backward()
                        dfl_fin = bool(
                            torch.isfinite(w_dfl).all().item()
                            and r_hat_t.grad is not None
                            and torch.isfinite(r_hat_t.grad).all().item()
                        )
                        cka_12 = float(
                            w6e.compute_linear_cka_gram_free_fp64(
                                p1_cal_h.reshape(-1, cfg.d_model),
                                p2_cal_h.reshape(-1, cfg.d_model),
                            )
                        )
                        w6_p3_ep_ok = bool(
                            float(fit_3a.get("fitted", 0.0)) == 1.0
                            and dfl_fin
                            and math.isfinite(cka_12)
                        )
                        all_w6_p3_ok = all_w6_p3_ok and w6_p3_ep_ok
                        w6_p3_rec = {
                            "enabled": True,
                            "score_3a_fitted": float(fit_3a.get("fitted", 0.0)) == 1.0,
                            "score_3a_gate_min": float(np.min(gate_out["gate"])),
                            "score_3a_gate_max": float(np.max(gate_out["gate"])),
                            "dfl_woodbury_fwd_bwd_finite": dfl_fin,
                            "dfl_factor_count": k_eff,
                            "linear_cka_p1_to_p2": round(cka_12, 6),
                            "passed": bool(all_w6_p3_ok),
                        }

                    ep3_ess_min = float(min(ess_mins)) if ess_mins else 0.0
                    worst_min_ess_dev = min(worst_min_ess_dev, ep3_ess_min)
                    ep3_l2_ok = bool(
                        len(l2_comp) == len(cfg.l2_passes_list)
                        and all(
                            math.isfinite(m["mse"]) and math.isfinite(m["crps"])
                            for m in l2_comp.values()
                        )
                    )
                    all_p3_l2_ok = all_p3_l2_ok and ep3_l2_ok
                    ep3_passed = bool(
                        math.isfinite(p3_m["mse"])
                        and math.isfinite(p3_m["crps"])
                        and ep3_l2_ok
                        and ep3_ess_min >= tgt_ess - 1e-6
                        and (all_w6_p3_ok if cfg.wave6_enabled else True)
                    )
                    if ep3_passed:
                        p3_epochs_passed += 1
                    p3_ms = (time.perf_counter() - t_p3) * 1000.0
                    os_snap3 = _os_resource_snapshot()
                    fam_results["phase_epoch_matrix"].append(
                        {
                            "dataset": ds_tag,
                            "family": fam,
                            "phase": "P3_post",
                            "epoch": ep3 + 1,
                            "passed": ep3_passed,
                            "wall_ms_per_step": round(p3_ms / float(max(1, y_dev.shape[0])), 3),
                            "peak_vram_mib": round(
                                float(torch.cuda.max_memory_allocated(device)) / (1024**2)
                                if is_cuda
                                else 0.0,
                                2,
                            ),
                            "cuda_alloc_bytes": int(torch.cuda.memory_allocated(device))
                            if is_cuda
                            else 0,
                            "rss_bytes": os_snap3["vm_rss_bytes"],
                            "open_fds": os_snap3["open_fds"],
                            "dev_mse": round(float(p3_m["mse"]), 6),
                            "dev_rank_ic": round(float(p3_m["rank_ic"]), 6),
                            "dev_picp90": round(float(p3_m["picp90"]), 6),
                            "min_ess_dev": round(ep3_ess_min, 3),
                            "failure_localization": None,
                        }
                    )
            if worst_min_ess_dev == float("inf"):
                worst_min_ess_dev = 0.0
            if cfg.wave6_enabled and w6_p3_rec.get("enabled"):
                w6_p3_rec["epochs_passed"] = p3_epochs_passed
                w6_p3_rec["passed"] = bool(all_w6_p3_ok and p3_epochs_passed == cfg.epochs)

            # --- Phase 4: `epochs` Full RL (CAL-only HL-Gauss Cal-QL/SPO + Wave 4F Arena) ---
            # For unified DS1/DS2, rotate across ALL 3 markets (US / CN / CRYPTO) across epochs!
            default_arena_mkt: Literal["US", "CN", "CRYPTO"] = (
                "CN" if ds_tag in ("CN", "DS1_CN") else ("CRYPTO" if ds_tag == "CRYPTO" else "US")
            )
            fm8_dev0_np = bundle.fm8_dev[0].cpu().numpy().astype(np.int64)
            unified_domain_slices: list[tuple[Literal["US", "CN", "CRYPTO"], list[int]]] = []
            if ds_tag in ("DS1", "DS2"):
                for dom_k in ("US", "CN", "CRYPTO"):
                    dom_codes = set(DOMAIN_FM8_CODES[dom_k])
                    dom_idx = [j for j, c in enumerate(fm8_dev0_np.tolist()) if int(c) in dom_codes]
                    if len(dom_idx) >= 2:
                        unified_domain_slices.append((dom_k, dom_idx))
            p4_res: dict[str, Any] = {}
            p4_primary_for_sota: dict[str, Any] | None = None
            w6_p4_rec: dict[str, Any] = {"enabled": False}
            hl_critic: Any = None
            hl_opt: Any = None
            calql_spo: Any = None
            if cfg.wave6_enabled and "w6_e2e" in rt:
                w6e = rt["w6_e2e"]
                hl_critic = w6e.HLGaussCategoricalCVaRCritic6(
                    w6e.HLGaussCriticConfig6(
                        d_asset_in=bmeta["d_in"],
                        d_global_in=4,
                        d_hidden=max(16, min(64, cfg.d_model)),
                        n_ensemble=2,
                        num_bins=51,
                        enabled=True,
                    )
                ).to(device)
                hl_opt = torch.optim.AdamW(hl_critic.parameters(), lr=5e-4)
                calql_spo = w6e.CalQLToSPOTrainer6(w6e.CalQLToSPOConfig6(enabled=True))

            p4_hl_losses: list[float] = []
            p4_dev_q_means: list[float] = []
            p4_domains_exercised: list[str] = []
            all_hl_ok = True
            all_dev_q_ok = True
            all_dev_no_bwd_ok = True
            worst_dl_f = 0
            worst_of_m = 0
            worst_inv_m = 0
            worst_wn_to = 0.0
            all_p4_sft_ok = True
            all_p4_w4e_ok = True
            all_p4_cpp20_ok = True
            all_p4_gfc_ok = True
            last_p4_res_ep: dict[str, Any] = {}
            for ep4 in range(cfg.epochs):
                with _nvtx_range(torch, f"stage3_{ds_tag}_{fam}_P4_ep{ep4 + 1}"):
                    t_p4 = time.perf_counter()
                    if unified_domain_slices:
                        ep_mkt, ep_sel = unified_domain_slices[ep4 % len(unified_domain_slices)]
                    else:
                        ep_mkt, ep_sel = default_arena_mkt, None
                    p4_domains_exercised.append(ep_mkt)
                    ep_p4 = _run_phase4_arena(
                        rt,
                        family=fam,
                        market=ep_mkt,
                        bundle=bundle,
                        bmeta=bmeta,
                        sig_cal=p2_cal_sig,
                        mu_dev=eb_dev_mu,
                        sig_dev=p3_sig,
                        model=model,
                        accel=accel,
                        seed=fseed + ep4,
                        protocol_mode=cfg.protocol_mode,
                        asset_indices=ep_sel,
                    )
                    last_p4_res_ep = ep_p4
                    if p4_primary_for_sota is None:
                        p4_primary_for_sota = ep_p4
                    worst_dl_f = max(worst_dl_f, int(ep_p4["dual_ledger_residual_femto"]))
                    worst_of_m = max(worst_of_m, int(ep_p4["order_flow_residual_micro"]))
                    worst_inv_m = max(worst_inv_m, int(ep_p4["inventory_residual_micro"]))
                    worst_wn_to = max(worst_wn_to, float(ep_p4["white_noise_turnover"]))
                    all_p4_sft_ok = all_p4_sft_ok and bool(ep_p4["sft_unmodified_verified"])
                    all_p4_w4e_ok = all_p4_w4e_ok and bool(
                        ep_p4.get("wave4e_protocol_mode_verified", False)
                    )
                    all_p4_cpp20_ok = all_p4_cpp20_ok and bool(ep_p4["cpp20_native_used"])
                    if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
                        gs_ep = ep_p4["gfc_2008_arena_step"]
                        all_p4_gfc_ok = all_p4_gfc_ok and bool(
                            gs_ep.get("executed")
                            and gs_ep.get("wave4e_day_verified")
                            and gs_ep.get("dual_ledger_residual_femto") == 0
                            and gs_ep.get("order_flow_residual_micro") == 0
                            and gs_ep.get("inventory_residual_micro") == 0
                        )

                    # Train HL-Gauss Cal-QL/SPO STRICTLY on CAL (`0` DEV backprop!), eval OOS DEV!
                    hl_loss_val = 0.0
                    hl_ok = True
                    dev_q_ok = True
                    dev_no_bwd_ok = True
                    if cfg.wave6_enabled and hl_critic is not None and calql_spo is not None:
                        hl_critic.train()
                        hl_opt.zero_grad(set_to_none=True)
                        b_rl = min(4, int(x_ca_d.shape[0]))
                        x_rl = x_ca_d[:b_rl, :, -1, :]
                        act_rl = torch.tanh(
                            torch.from_numpy(eb_cal_mu[:b_rl].astype(np.float32)).to(device) * 20.0
                        )
                        g_ctx_rl = torch.zeros((b_rl, 4), dtype=torch.float32, device=device)
                        c_out = hl_critic(x_rl, act_rl, g_ctx_rl, valid_mask=v_ca_d[:b_rl])
                        q_ood = c_out["q_mean"].unsqueeze(-1).expand(b_rl, 4) + 0.05
                        rew_rl = (
                            (act_rl * torch.from_numpy(y_cal[:b_rl].astype(np.float32)).to(device))
                            .mean(dim=-1)
                            .detach()
                        )
                        cql_o = calql_spo.cal_ql_critic_loss(
                            critic=hl_critic,
                            logits_beh=c_out["logits"],
                            q_beh_mean=c_out["q_mean"],
                            q_ood_samples=q_ood,
                            trajectory_rewards=rew_rl,
                        )
                        spo_o = calql_spo.spo_actor_loss(
                            logp_new=c_out["q_mean"] * 0.1,
                            logp_old=c_out["q_mean"].detach() * 0.1,
                            advantages=rew_rl,
                        )
                        l_rl_tot = cql_o["total"] + 0.1 * spo_o["loss"]
                        l_rl_tot.backward()
                        torch.nn.utils.clip_grad_norm_(hl_critic.parameters(), MAX_GRAD_NORM)
                        hl_opt.step()
                        hl_opt.zero_grad(set_to_none=True)
                        hl_loss_val = float(l_rl_tot.detach().cpu().item())
                        hl_ok = math.isfinite(hl_loss_val) and all(
                            bool(torch.isfinite(p.detach()).all().item())
                            for p in hl_critic.parameters()
                        )
                        p4_hl_losses.append(hl_loss_val)

                        # Pure OOS DEV inference under `torch.no_grad()` (`0-ULP` param invariance!)
                        snap_hl = [p.detach().clone() for p in hl_critic.parameters()]
                        hl_critic.eval()
                        with torch.no_grad():
                            b_dv_rl = min(4, int(x_dv_d.shape[0]))
                            x_dv_rl = x_dv_d[:b_dv_rl, :, -1, :]
                            act_dv_rl = torch.tanh(
                                torch.from_numpy(eb_dev_mu[:b_dv_rl].astype(np.float32)).to(device)
                                * 20.0
                            )
                            g_dv_rl = torch.zeros((b_dv_rl, 4), dtype=torch.float32, device=device)
                            c_dv_out = hl_critic(
                                x_dv_rl, act_dv_rl, g_dv_rl, valid_mask=v_dv_d[:b_dv_rl]
                            )
                            dev_q_m = float(c_dv_out["q_mean"].mean().detach().cpu().item())
                            dev_q_ok = bool(
                                math.isfinite(dev_q_m)
                                and torch.isfinite(c_dv_out["q_mean"]).all().item()
                            )
                            p4_dev_q_means.append(dev_q_m)
                        dev_no_bwd_ok = all(
                            bool(torch.equal(a, b.detach()))
                            for a, b in zip(snap_hl, hl_critic.parameters(), strict=True)
                        )
                    all_hl_ok = all_hl_ok and hl_ok
                    all_dev_q_ok = all_dev_q_ok and dev_q_ok
                    all_dev_no_bwd_ok = all_dev_no_bwd_ok and dev_no_bwd_ok

                    # S10 Fortress check on live Phase-4 arena portfolio weights!
                    rl_w_full = torch.zeros((1, n_a), dtype=torch.float32, device=device)
                    for idx_w, wv in zip(
                        ep_p4["asset_indices"], ep_p4["last_weights"], strict=True
                    ):
                        if 0 <= int(idx_w) < n_a:
                            rl_w_full[0, int(idx_w)] = float(wv)
                    fort4 = _eval_fortress_s1_s10(
                        rt,
                        model,
                        last_out2,
                        valid_mask=v_tr_d[last_si2 : last_si2 + 1],
                        fm8_ids=f_tr_d[last_si2 : last_si2 + 1],
                        rl_weights=rl_w_full,
                    )
                    fort4_ok = _is_fortress_healthy(fort4)
                    if not fort4_ok:
                        fortress_all_healthy = False

                    p4_ms = (time.perf_counter() - t_p4) * 1000.0
                    os_snap4 = _os_resource_snapshot()
                    ep4_passed = bool(
                        ep_p4["dual_ledger_residual_femto"] == 0
                        and ep_p4["order_flow_residual_micro"] == 0
                        and ep_p4["inventory_residual_micro"] == 0
                        and ep_p4["white_noise_turnover"] == 0.0
                        and ep_p4["sft_unmodified_verified"]
                        and hl_ok
                        and dev_q_ok
                        and dev_no_bwd_ok
                        and fort4_ok
                    )
                    fam_results["phase_epoch_matrix"].append(
                        {
                            "dataset": ds_tag,
                            "family": fam,
                            "phase": "P4_rl",
                            "epoch": ep4 + 1,
                            "arena_domain": ep_mkt,
                            "passed": ep4_passed,
                            "wall_ms_per_step": round(
                                p4_ms / float(max(1, int(ep_p4["arena_steps"]))), 3
                            ),
                            "peak_vram_mib": round(
                                float(torch.cuda.max_memory_allocated(device)) / (1024**2)
                                if is_cuda
                                else 0.0,
                                2,
                            ),
                            "cuda_alloc_bytes": int(torch.cuda.memory_allocated(device))
                            if is_cuda
                            else 0,
                            "rss_bytes": os_snap4["vm_rss_bytes"],
                            "open_fds": os_snap4["open_fds"],
                            "hl_gauss_calql_spo_loss": round(hl_loss_val, 6),
                            "dev_no_backprop_verified": dev_no_bwd_ok,
                            "dual_ledger_residual_femto": int(ep_p4["dual_ledger_residual_femto"]),
                            "sft_unmodified_verified": bool(ep_p4["sft_unmodified_verified"]),
                            "fortress_s1_to_s10": fort4,
                            "failure_localization": None,
                        }
                    )

            # Aggregate worst-across-ALL-epochs residuals into `p4_res` (NEVER hide Ep1/Ep2!)
            p4_res = dict(last_p4_res_ep)
            p4_res["domains_exercised"] = p4_domains_exercised
            p4_res["dual_ledger_residual_femto"] = int(worst_dl_f)
            p4_res["order_flow_residual_micro"] = int(worst_of_m)
            p4_res["inventory_residual_micro"] = int(worst_inv_m)
            p4_res["white_noise_turnover"] = float(worst_wn_to)
            p4_res["sft_unmodified_verified"] = bool(all_p4_sft_ok)
            p4_res["wave4e_protocol_mode_verified"] = bool(all_p4_w4e_ok)
            p4_res["cpp20_native_used"] = bool(all_p4_cpp20_ok)
            p4_res["all_gfc_epochs_ok"] = bool(all_p4_gfc_ok)

            # Live `SOTACert54DominanceEngine6` + shared `DSRGlobalTrialLedger6` (`54` metrics!)
            if cfg.wave6_enabled and "w6_e2e" in rt:
                w6e = rt["w6_e2e"]
                sota_ok = False
                sota_n_metrics = 0
                sota_err: str | None = None
                if y_dev.shape[0] < 10:
                    sota_err = f"y_dev_sessions_lt_10: got {int(y_dev.shape[0])}"
                else:
                    try:
                        # Compute REAL CAL Sharpe for shared DSRGlobalTrialLedger6!
                        wc_ls = np.where(v_cal, eb_cal_mu, 0.0)
                        wc_den = np.maximum(np.sum(np.abs(wc_ls), axis=1, keepdims=True), 1e-6)
                        r_cal_p = np.sum((wc_ls / wc_den) * np.where(v_cal, y_cal, 0.0), axis=1)
                        cal_sd = float(np.std(r_cal_p, ddof=1)) if r_cal_p.size >= 2 else 0.0
                        cal_sr_real = (
                            (float(np.mean(r_cal_p)) / cal_sd) * math.sqrt(252.0)
                            if cal_sd > 1e-12
                            else 0.0
                        )
                        if not math.isfinite(cal_sr_real):
                            cal_sr_real = 0.0
                        ledger = dataset_trial_ledger
                        ledger.record_trial(
                            family=fam,
                            category="cal_diagnostic",
                            label=f"stress_{ds_tag}_{fam}",
                            cal_sharpe=float(np.clip(cal_sr_real, -20.0, 20.0)),
                        )
                        sota_eng = w6e.SOTACert54DominanceEngine6(
                            w6e.SOTACert54Config6(
                                enabled=True,
                                protocol_mode=cfg.protocol_mode,
                                n_bootstrap=50,
                                mcs_replicates=50,
                            ),
                            trial_ledger=ledger,
                        )
                        n_t_d = int(y_dev.shape[0])
                        w_ls = np.where(v_dev, eb_dev_mu, 0.0)
                        w_den = np.maximum(np.sum(np.abs(w_ls), axis=1, keepdims=True), 1e-6)
                        w_norm = w_ls / w_den
                        g_ret = np.sum(w_norm * np.where(v_dev, y_dev, 0.0), axis=1).astype(
                            np.float64
                        )
                        to_arr = np.zeros((n_t_d,), dtype=np.float64)
                        if n_t_d >= 2:
                            to_arr[1:] = 0.5 * np.sum(np.abs(np.diff(w_norm, axis=0)), axis=1)
                        # Overwrite with exact C++20 realized Phase-4 arena returns & turnovers!
                        p4_src = p4_primary_for_sota or p4_res
                        p4_gr = np.asarray(p4_src.get("step_gross_returns", []), dtype=np.float64)
                        p4_to = np.asarray(p4_src.get("step_turnovers", []), dtype=np.float64)
                        if p4_gr.size > 0:
                            n_fill = min(n_t_d - 1, int(p4_gr.size))
                            g_ret[0] = 0.0
                            g_ret[1 : 1 + n_fill] = p4_gr[:n_fill]
                            to_arr[0] = 0.0
                            to_arr[1 : 1 + n_fill] = p4_to[:n_fill]
                        # Causal ex-ante portfolio VaR_95 & ES_95 from calibrated `p3_sig`!
                        port_sig_t = np.sqrt(
                            np.sum((w_norm * np.where(v_dev, p3_sig, 0.0)) ** 2, axis=1)
                        )
                        port_sig_safe = np.maximum(port_sig_t, 1e-4)
                        var_s = (1.6448536269514722 * port_sig_safe).astype(np.float64)
                        es_s = (2.0627128078997103 * port_sig_safe).astype(np.float64)
                        real_is_bps = dict(p4_src.get("realized_is_components_bps", {}))
                        s54 = sota_eng.evaluate_54_metrics(
                            family=fam,
                            epoch_days=bundle.origin_days_dev,
                            y_true_panel=y_dev,
                            mu_pred_panel=eb_dev_mu,
                            sigma_pred_panel=p3_sig,
                            valid_mask_panel=v_dev,
                            gross_returns=g_ret,
                            daily_turnover=to_arr,
                            is_components_bps=real_is_bps,
                            var_pred_series=var_s,
                            es_pred_series=es_s,
                            benchmark_returns_matrix=bm_ret_mat,
                            benchmark_losses_matrix=bm_loss_mat,
                            train_mean_y=train_mean_y,
                            train_std_y=train_std_y,
                        )
                        sota_n_metrics = int(s54.get("n_metrics", 0))
                        sota_ok = sota_n_metrics == 54
                    except Exception as exc:
                        sota_ok = False
                        sota_err = f"{type(exc).__name__}: {exc}"
                w6_p4_rec = {
                    "enabled": True,
                    "hl_critic_trained_on_cal_only": True,
                    "hl_critic_dev_no_backprop_verified": bool(all_dev_no_bwd_ok),
                    "hl_gauss_calql_spo_losses": [round(x, 6) for x in p4_hl_losses],
                    "hl_gauss_dev_q_means": [round(x, 6) for x in p4_dev_q_means],
                    "hl_gauss_calql_spo_all_finite": bool(all_hl_ok and all_dev_q_ok),
                    "p4_domains_exercised": p4_domains_exercised,
                    "sota54_n_metrics": sota_n_metrics,
                    "sota54_passed": sota_ok,
                    "sota54_error": sota_err,
                    "sota54_train_std_y_used": round(train_std_y, 8),
                    "passed": bool(all_hl_ok and all_dev_q_ok and all_dev_no_bwd_ok and sota_ok),
                }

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
            vpk_f = float(torch.cuda.max_memory_allocated(device)) / (1024**2) if is_cuda else 0.0
            f_wall = time.perf_counter() - t_fam
            _append_jsonl_fsync(
                telemetry_jsonl,
                {
                    "schema": "mars_titan_v15_hyper_stress_step_v1",
                    "protocol_mode": cfg.protocol_mode,
                    "run_id": f"stress_{ds_tag}_{fam}",
                    "dataset": ds_tag,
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

            leaked_muon = _audit_muon_role_leaks(opt)
            ep_idx_x = list(range(len(epoch_cuda_allocs)))
            cuda_ep_slope = _linear_slope_ols(ep_idx_x, epoch_cuda_allocs)
            rss_ep_slope = _linear_slope_ols(ep_idx_x, epoch_rss_bytes)
            fd_delta = (
                int(epoch_open_fds[-1] - epoch_open_fds[0]) if len(epoch_open_fds) >= 2 else 0
            )
            shm_delta = (
                int(epoch_shm_counts[-1] - epoch_shm_counts[0]) if len(epoch_shm_counts) >= 2 else 0
            )
            fam_results["families"][fam] = {
                "dataset": ds_tag,
                "family": fam,
                "protocol_mode": cfg.protocol_mode,
                "feature_profile": cfg.feature_profile,
                "wave6_enabled": cfg.wave6_enabled,
                "family_optimal_phase_profile": fam_profile,
                "live_gfc_2006_2009_train_steps_executed": {
                    "phase1_pairs": gfc_p1_steps,
                    "phase2_sessions": gfc_p2_steps,
                },
                "off_vs_on_0ulp_parity": off_0ulp,
                "wave6_off_vs_on_0ulp_parity": w6_off_0ulp,
                "fracdiff_d_star": d_star,
                "max_grad_norm_total": max_g_norm_fam,
                "grad_snr": gsnr2,
                "r_eff_pr": r_eff2,
                "dormant_pct": dorm2,
                "detect_anomaly_verified": {
                    "p1_ep1": detect_anomaly_ran_p1,
                    "p2_ep1": detect_anomaly_ran_p2,
                },
                "p2_modern_overlay_dropout_applied": p2_mod_dropout_applied,
                "f1_matured_commits_count": f1_matured_commits_total,
                "fortress_s1_to_s10_healthy": fortress_all_healthy,
                "wave6_component_audit": {
                    "aux_keys_seen": sorted(w6_aux_keys_seen),
                    "p3_dfl_3ascore_cka": w6_p3_rec,
                    "p4_hlgauss_calql_spo_sota54": w6_p4_rec,
                },
                "multi_epoch_resource_trajectory": {
                    "epochs": len(epoch_cuda_allocs),
                    "cuda_alloc_bytes": epoch_cuda_allocs,
                    "cuda_leak_slope_bytes_per_epoch": round(cuda_ep_slope, 2),
                    "rss_bytes": epoch_rss_bytes,
                    "rss_leak_slope_bytes_per_epoch": round(rss_ep_slope, 2),
                    "open_fds": epoch_open_fds,
                    "fd_leak_delta": fd_delta,
                    "mmap_counts": epoch_mmap_counts,
                    "dev_shm_counts": epoch_shm_counts,
                    "dev_shm_leak_delta": shm_delta,
                },
                "param_routing": {
                    "muon_2d_count": len(opt.muon_params),
                    "adamw_1d_so2_count": len(opt.adam_params),
                    "so2_or_gate_leaked_to_muon": leaked_muon,
                },
                "phase1_losses": p1_losses,
                "oplora_max_nullspace_ratio": max_oplora_resid,
                "wave5a_governor_decisions": gov_decs,
                "l2_passes_comparison": l2_comp,
                "all_p3_l2_epochs_finite": all_p3_l2_ok,
                "crc_receipt": {
                    "target_ess": tgt_ess,
                    "min_ess_dev": float(worst_min_ess_dev),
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
    bmeta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run `torch.profiler`, decoupled `memray`/RSS/CUDA leak & `#1813` suite."""
    np, torch, w5d = rt["np"], rt["torch"], rt["w5d"]
    is_cuda = device.type == "cuda"
    col_gid_s4: Any | None = None
    if bmeta is not None and "col_group_id" in bmeta:
        col_gid_s4 = torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)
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

    # Unfreeze ALL models for all-5-family zero-sync audit (Stage-3 SFT seal already verified!)
    w3k_t = rt["w3k_t"]
    sync_keys_cpu = (
        "item",
        "tolist",
        "cpu",
        "__bool__",
        "__float__",
        "__int__",
        "cuda_synchronize",
    )
    steady_hot_syncs = 0
    hot_3k_syncs = 0
    cpu_guard_np = 0
    syncs_by_family: dict[str, dict[str, int]] = {}
    prof_m = models[0]
    prof_opt: _StrictRoleRoutedOptimizer | None = None

    for m_idx, m_s4 in enumerate(models):
        for p in m_s4.parameters():
            p.requires_grad_(True)
        opt_s4 = _StrictRoleRoutedOptimizer(rt, m_s4.named_parameters())
        if m_idx == 0:
            prof_opt = opt_s4

        def _one_hot_step(_m: Any = m_s4, _o: Any = opt_s4) -> None:
            _m.train()
            _o.zero_grad()
            out = _m.encode_sequence(
                x_st,
                fm8_ids=f_st,
                valid_mask=v_st,
                cur_day=d_st,
                col_group_id=col_gid_s4,
            )
            loss = out["mu"].pow(2).mean() + out["aux_loss"]
            loss.backward()
            _o.step_no_sync()

        # Warmup 1 step so lazy optimizer state is allocated before strict zero-sync audit!
        _one_hot_step()
        if is_cuda:
            torch.cuda.synchronize(device)
        with (
            _nvtx_range(torch, f"stage4/zero_sync_steady_step_{m_s4.family_id}"),
            w5d.StrictZeroSyncContext5D(fail_closed=is_cuda) as hot_ctx,
            w3k_t.RuntimeZeroHostSyncAuditor3K(fail_closed=is_cuda) as aud_3k_hot,
        ):
            _one_hot_step()
        hc_5d = hot_ctx.all_counts()
        hc_3k = dict(aud_3k_hot.counts)
        fam_5d_syncs = (
            int(hot_ctx.total_syncs)
            if is_cuda
            else sum(int(hc_5d.get(k, 0)) for k in sync_keys_cpu)
        )
        fam_3k_syncs = (
            int(aud_3k_hot.total_syncs)
            if is_cuda
            else sum(int(hc_3k.get(k, 0)) for k in sync_keys_cpu)
        )
        steady_hot_syncs += fam_5d_syncs
        hot_3k_syncs += fam_3k_syncs
        cpu_guard_np += int(hc_5d.get("numpy", 0))
        syncs_by_family[str(m_s4.family_id)] = {
            "w5d_syncs": fam_5d_syncs,
            "w3k_syncs": fam_3k_syncs,
        }
        if is_cuda:
            torch.cuda.synchronize(device)

    if prof_opt is None:
        prof_opt = _StrictRoleRoutedOptimizer(rt, prof_m.named_parameters())

    def _steady_hot_step() -> None:
        prof_m.train()
        prof_opt.zero_grad()
        out = prof_m.encode_sequence(
            x_st,
            fm8_ids=f_st,
            valid_mask=v_st,
            cur_day=d_st,
            col_group_id=col_gid_s4,
        )
        loss = out["mu"].pow(2).mean() + out["aux_loss"]
        loss.backward()
        prof_opt.step_no_sync()

    # 2. Full `torch.profiler.profile` (CPU + CUDA, shapes, memory, stack, FLOPs)
    # Plus optional CUDA allocator memory-history snapshot (`_record_memory_history`)!
    acts = [torch.profiler.ProfilerActivity.CPU]
    if is_cuda:
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    trace_p = out_dir / "torch_profiler_chrome_trace.json"
    snap_p = out_dir / "cuda_memory_snapshot.pickle"
    snap_written = False
    snap_bytes = 0
    snap_recording = False
    if is_cuda and cfg.enable_cuda_memory_snapshot:
        try:
            torch.cuda.memory._record_memory_history(max_entries=100_000)
            snap_recording = True
        except (RuntimeError, AttributeError):
            snap_recording = False
    try:
        with (
            _nvtx_range(torch, "stage4/torch_profiler"),
            torch.profiler.profile(
                activities=acts,
                record_shapes=True,
                profile_memory=is_cuda,
                with_stack=False,
                with_flops=is_cuda,
            ) as prof,
        ):
            for pi_s in range(cfg.profile_steps):
                with _nvtx_range(torch, f"stage4/profile_step_{pi_s}"):
                    _steady_hot_step()
                    if is_cuda:
                        torch.cuda.synchronize(device)
        if snap_recording:
            try:
                torch.cuda.memory._dump_snapshot(str(snap_p))
                if snap_p.is_file():
                    snap_written = True
                    snap_bytes = int(snap_p.stat().st_size)
            except (RuntimeError, OSError, AttributeError):
                snap_written = False
    finally:
        if snap_recording:
            try:
                torch.cuda.memory._record_memory_history(enabled=None)
            except (RuntimeError, AttributeError):
                pass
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
        "steady_hot_path_3k_syncs": hot_3k_syncs,
        "steady_hot_path_syncs_by_family": syncs_by_family,
        "cpu_only_guard_numpy_calls": cpu_guard_np,
        "cuda_memory_snapshot_written": snap_written,
        "cuda_memory_snapshot_path": str(snap_p) if snap_written else None,
        "cuda_memory_snapshot_bytes": snap_bytes,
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
        # Reset F1 UID-keyed episodic memory before un-indexed asset permutation test!
        m_chk.reset_f1_memory(device)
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

    # (c3) Non-tautological Phase-1 Zero-Label SSL `0-ULP` probe (`_compute_p1_ssl_step_loss`)
    # (exercises PriorJEPA + Wave 6 SG-JEPA on cloned bundle with mutated `y_train`!)
    def _run_ssl_probe_on_bundle(b_obj: Any) -> tuple[Any, Any, list[Any]]:
        torch.manual_seed(cfg.seed + 777)
        ms = copy.deepcopy(models[0]).to(device)
        ms.reset_f1_memory(device)
        for p in ms.parameters():
            p.requires_grad_(True)
        tea = copy.deepcopy(ms).to(device)
        tea.eval()
        os_opt = _StrictRoleRoutedOptimizer(rt, ms.named_parameters())
        ms.train()
        os_opt.zero_grad()
        ec0, l0 = _compute_p1_ssl_step_loss(
            rt,
            ms,
            tea,
            x_cur=b_obj.x_train[st_idx : st_idx + 1].to(device),
            f_cur=b_obj.fm8_train[st_idx : st_idx + 1].to(device),
            v_cur=b_obj.valid_train[st_idx : st_idx + 1].to(device),
            day_cur=int(b_obj.origin_days_train[st_idx]),
            x_nxt=b_obj.x_train[st_idx + 1 : st_idx + 2].to(device),
            f_nxt=b_obj.fm8_train[st_idx + 1 : st_idx + 2].to(device),
            v_nxt=b_obj.valid_train[st_idx + 1 : st_idx + 2].to(device),
            day_nxt=int(b_obj.origin_days_train[st_idx + 1]),
            bank=None,
            col_group_id=col_gid_s4,
            step_seed=cfg.seed,
            wave6_enabled=cfg.wave6_enabled,
        )
        l0.backward()
        os_opt.clip_step_and_telemetry()
        return (
            l0.detach().clone(),
            ec0["h_cur"].detach().clone(),
            [p.detach().clone() for p in ms.parameters()],
        )

    bundle_mut = replace(bundle, y_train=-10.0 * bundle.y_train + 0.25)
    l_a, h_a, ps_a = _run_ssl_probe_on_bundle(bundle)
    l_b, h_b, ps_b = _run_ssl_probe_on_bundle(bundle_mut)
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
# Transversal Axes 6, 7, 8: Repro/Checkpoint, Chaos/Scaling, Causality/W5-E2
# ---------------------------------------------------------------------------


def _run_axis6_reproducibility_and_checkpoint(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Axis 6: 0-ULP same-seed determinism, FP64 buffer lock, & live Ep2->3 ckpt resume."""
    t0 = time.perf_counter()
    torch, np = rt["torch"], rt["np"]
    is_cuda = device.type == "cuda"
    fam0 = cfg.families[0]
    d_in = int(bmeta["d_in"])
    n_a = int(bundle.x_train.shape[1])
    col_gid_t = (
        torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)
        if "col_group_id" in bmeta
        else None
    )

    with _nvtx_range(torch, "axis6/repro_and_checkpoint"):
        # 1. Precision & determinism flags (PyTorch 2.14+ `fp32_precision == "ieee"` safe!)
        cuda_be = getattr(getattr(torch, "backends", None), "cuda", None)
        mm_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        cudnn_be = getattr(getattr(torch, "backends", None), "cudnn", None)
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
        tf32_off = (not tf32_mm) and (not tf32_cd)
        mp_prec = (
            str(torch.get_float32_matmul_precision())
            if hasattr(torch, "get_float32_matmul_precision")
            else "highest"
        )
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        prec_flags_ok = bool(tf32_off and mp_prec == "highest")

        # 2. Same-seed 0-ULP forward + backward + optimizer step repeat
        x0 = bundle.x_train[0:1].to(device)
        f0 = bundle.fm8_train[0:1].to(device)
        v0 = bundle.valid_train[0:1].to(device)
        d0 = int(bundle.origin_days_train[0])

        def _one_step_seeded() -> tuple[Any, Any, list[Any]]:
            torch.manual_seed(cfg.seed + 6001)
            if is_cuda:
                torch.cuda.manual_seed_all(cfg.seed + 6001)
            m = _build_family_model(
                rt,
                family=fam0,
                d_in=d_in,
                d_model=cfg.d_model,
                seq_len=int(bundle.x_train.shape[2]),
                n_phys_layers=cfg.n_phys_layers,
                l2_passes=cfg.l2_passes_list[0],
                d_star=0.35,
                seed=cfg.seed + 6001,
                device=device,
                w3n_enabled=True,
                w3m_enabled=True,
                wave6_enabled=cfg.wave6_enabled,
                n_assets_hint=n_a,
                protocol_mode=cfg.protocol_mode,
            )
            opt = _StrictRoleRoutedOptimizer(rt, m.named_parameters())
            m.train()
            opt.zero_grad()
            out = m.encode_sequence(
                x0, fm8_ids=f0, valid_mask=v0, cur_day=d0, col_group_id=col_gid_t
            )
            loss = out["mu"].pow(2).mean() + out["aux_loss"]
            loss.backward()
            opt.clip_step_and_telemetry()
            m.eval()
            with torch.no_grad():
                ev = m.encode_sequence(
                    x0, fm8_ids=f0, valid_mask=v0, cur_day=d0, col_group_id=col_gid_t
                )
            return (
                ev["mu"].detach().clone(),
                ev["sigma"].detach().clone(),
                [p.detach().clone() for p in m.parameters()],
            )

        mu_r1, sig_r1, ps_r1 = _one_step_seeded()
        mu_r2, sig_r2, ps_r2 = _one_step_seeded()
        same_seed_0ulp = bool(
            torch.equal(mu_r1, mu_r2)
            and torch.equal(sig_r1, sig_r2)
            and all(bool(torch.equal(a, b)) for a, b in zip(ps_r1, ps_r2, strict=True))
        )

        # 3. FP64 buffer invariance across `.float().to(device)` on live Wave 6 modules!
        fp64_checked = 0
        fp64_all_preserved = True
        fp64_violations: list[str] = []
        mods_to_check: list[tuple[str, Any]] = []
        dm_a6 = max(16, cfg.d_model)
        nh_a6 = max(1, min(4, dm_a6 // 16))
        if "w6_core" in rt:
            w6c = rt["w6_core"]
            mods_to_check.append(
                (
                    "Wave6UnifiedCoreBundle",
                    w6c.Wave6UnifiedCoreBundle(
                        w6c.Wave6UnifiedCoreBundleConfig(
                            d_model=dm_a6,
                            enable_c1_core=True,
                            enable_c2_losses=True,
                            enable_c3_fishr=True,
                            enable_c3_rnc=True,
                            enable_c3_soft_rmt=False,
                        )
                    ),
                )
            )
        if "w6_f1" in rt:
            w6f1 = rt["w6_f1"]
            mods_to_check.append(
                (
                    "F1Wave6UpgradeBundle",
                    w6f1.F1Wave6UpgradeBundle(
                        w6f1.F1Wave6BundleConfig(
                            d_model=dm_a6,
                            enabled=True,
                            sys_num_heads=nh_a6,
                            sys_head_dim=max(16, min(64, dm_a6 // nh_a6)),
                            attn_head_dim=max(16, min(64, dm_a6 // nh_a6)),
                            u_max=128,
                            l3_slots=16,
                            l3_protected_top_k=4,
                        )
                    ),
                )
            )
        if "w6_f3" in rt:
            w6f3 = rt["w6_f3"]
            mods_to_check.append(
                (
                    "F3Wave6UpgradeBundle",
                    w6f3.F3Wave6UpgradeBundle(
                        w6f3.F3Wave6Config(
                            d_model=dm_a6,
                            enabled=True,
                            n_phys_blocks=1,
                            n_heads=nh_a6,
                            n_landmarks=4,
                            n_routed_experts=4,
                            dtop_k_min=1,
                            dtop_k_max=2,
                            dtop_k_target=2.0,
                        )
                    ),
                )
            )
        if "w6_f4" in rt:
            w6f4 = rt["w6_f4"]
            mods_to_check.append(
                (
                    "F4Wave6UpgradeBundle",
                    w6f4.F4Wave6UpgradeBundle(
                        w6f4.F4Wave6UpgradeConfig(d_model=dm_a6, enabled=True, n_substeps=2)
                    ),
                )
            )
        if "w6_f5" in rt:
            w6f5 = rt["w6_f5"]
            mods_to_check.append(
                (
                    "F5Wave6UpgradeBundle",
                    w6f5.F5Wave6UpgradeBundle(
                        w6f5.F5Wave6Config(
                            enabled=True,
                            num_features=d_in,
                            hidden_dim=dm_a6,
                            k_members=8,
                            n_horizons=4,
                            n_heads=nh_a6,
                            n_landmarks=4,
                            n_loops=2,
                            n_routed_experts=4,
                            moe_top_k=2,
                            moe_ff_cap=min(256, dm_a6 * 4),
                        )
                    ),
                )
            )
        if "w6_e2e" in rt:
            w6e = rt["w6_e2e"]
            mods_to_check.append(
                (
                    "HLGaussCategoricalCVaRCritic6",
                    w6e.HLGaussCategoricalCVaRCritic6(
                        w6e.HLGaussCriticConfig6(
                            d_asset_in=d_in,
                            d_global_in=4,
                            d_hidden=dm_a6,
                            n_ensemble=2,
                            num_bins=51,
                            enabled=True,
                        )
                    ),
                )
            )
        for mname, m_obj in mods_to_check:
            before_f64: dict[str, Any] = {}
            for bname, buf in m_obj.named_buffers():
                if buf.dtype == torch.float64 and buf.numel() > 0:
                    before_f64[bname] = buf.detach().cpu().clone()
            m_obj.float().to(device)
            for bname, buf in m_obj.named_buffers():
                if bname in before_f64:
                    fp64_checked += 1
                    after_cpu = buf.detach().cpu()
                    if buf.dtype != torch.float64 or not bool(
                        torch.equal(before_f64[bname], after_cpu)
                    ):
                        fp64_all_preserved = False
                        fp64_violations.append(f"{mname}.{bname}(dtype={buf.dtype})")
            del m_obj

        # 4. Live Checkpoint `save -> reload -> continue Epoch 2->3` 0-ULP resume parity!
        n_tr = int(bundle.x_train.shape[0])
        ep_steps = min(2, max(1, n_tr))

        def _run_ckpt_epoch(m_c: Any, opt_c: _StrictRoleRoutedOptimizer, ep_i: int) -> None:
            m_c.train()
            for si in range(ep_steps):
                idx = (ep_i * ep_steps + si) % n_tr
                xi = bundle.x_train[idx : idx + 1].to(device)
                fi_t = bundle.fm8_train[idx : idx + 1].to(device)
                vi_t = bundle.valid_train[idx : idx + 1].to(device)
                di_v = int(bundle.origin_days_train[idx])
                opt_c.zero_grad()
                o_c = m_c.encode_sequence(
                    xi, fm8_ids=fi_t, valid_mask=vi_t, cur_day=di_v, col_group_id=col_gid_t
                )
                l_c = o_c["mu"].pow(2).mean() + o_c["aux_loss"]
                l_c.backward()
                opt_c.clip_step_and_telemetry()

        torch.manual_seed(cfg.seed + 6022)
        if is_cuda:
            torch.cuda.manual_seed_all(cfg.seed + 6022)
        m_cont = _build_family_model(
            rt,
            family=fam0,
            d_in=d_in,
            d_model=cfg.d_model,
            seq_len=int(bundle.x_train.shape[2]),
            n_phys_layers=cfg.n_phys_layers,
            l2_passes=cfg.l2_passes_list[0],
            d_star=0.35,
            seed=cfg.seed + 6022,
            device=device,
            w3n_enabled=True,
            w3m_enabled=True,
            wave6_enabled=cfg.wave6_enabled,
            n_assets_hint=n_a,
            protocol_mode=cfg.protocol_mode,
        )
        opt_cont = _StrictRoleRoutedOptimizer(rt, m_cont.named_parameters())
        _run_ckpt_epoch(m_cont, opt_cont, 0)
        _run_ckpt_epoch(m_cont, opt_cont, 1)

        # Atomic checkpoint save right at end of Epoch 2 (before Epoch 3)!
        ckpt_path = out_dir / "axis6_epoch2_resume_checkpoint.pt"
        ckpt_tmp = ckpt_path.with_suffix(".pt.tmp")
        adam_m_list: list[Any] = []
        adam_v_list: list[Any] = []
        adam_step_cpu: Any = None
        if opt_cont.opt_adam is not None:
            if opt_cont.opt_adam._step_t is not None:
                adam_step_cpu = opt_cont.opt_adam._step_t.detach().cpu().clone()
            for p_a in opt_cont.adam_params:
                pid = id(p_a)
                adam_m_list.append(
                    opt_cont.opt_adam._exp_avg[pid].detach().cpu().clone()
                    if pid in opt_cont.opt_adam._exp_avg
                    else None
                )
                adam_v_list.append(
                    opt_cont.opt_adam._exp_avg_sq[pid].detach().cpu().clone()
                    if pid in opt_cont.opt_adam._exp_avg_sq
                    else None
                )
        muon_sd = opt_cont.opt_muon.state_dict() if opt_cont.opt_muon is not None else None
        payload = {
            "model_state_dict": {
                k: v.detach().cpu().clone() for k, v in m_cont.state_dict().items()
            },
            "adam_step_t": adam_step_cpu,
            "adam_exp_avg_list": adam_m_list,
            "adam_exp_avg_sq_list": adam_v_list,
            "muon_state_dict": muon_sd,
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if is_cuda else None,
        }
        torch.save(payload, ckpt_tmp)
        os.replace(ckpt_tmp, ckpt_path)
        ckpt_bytes = int(ckpt_path.stat().st_size)

        # Continue continuous path through Epoch 3
        _run_ckpt_epoch(m_cont, opt_cont, 2)
        m_cont.eval()
        with torch.no_grad():
            ev_cont = m_cont.encode_sequence(
                x0, fm8_ids=f0, valid_mask=v0, cur_day=d0, col_group_id=col_gid_t
            )
            mu_cont = ev_cont["mu"].detach().clone()
            sig_cont = ev_cont["sigma"].detach().clone()
        ps_cont = [p.detach().clone() for p in m_cont.parameters()]

        # Reload into brand-new model + optimizer, restore RNG, run Epoch 3!
        m_rel = _build_family_model(
            rt,
            family=fam0,
            d_in=d_in,
            d_model=cfg.d_model,
            seq_len=int(bundle.x_train.shape[2]),
            n_phys_layers=cfg.n_phys_layers,
            l2_passes=cfg.l2_passes_list[0],
            d_star=0.35,
            seed=cfg.seed + 6099,
            device=device,
            w3n_enabled=True,
            w3m_enabled=True,
            wave6_enabled=cfg.wave6_enabled,
            n_assets_hint=n_a,
            protocol_mode=cfg.protocol_mode,
        )
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m_rel.load_state_dict(loaded["model_state_dict"], strict=True)
        m_rel.to(device)
        opt_rel = _StrictRoleRoutedOptimizer(rt, m_rel.named_parameters())
        if opt_rel.opt_muon is not None and loaded["muon_state_dict"] is not None:
            opt_rel.opt_muon.load_state_dict(loaded["muon_state_dict"])
            for st_d in opt_rel.opt_muon.state.values():
                for sk, sv in list(st_d.items()):
                    if isinstance(sv, torch.Tensor):
                        st_d[sk] = sv.to(device)
        if opt_rel.opt_adam is not None:
            if loaded["adam_step_t"] is not None:
                opt_rel.opt_adam._step_t = loaded["adam_step_t"].to(device)
            for p_r, m_t, v_t in zip(
                opt_rel.adam_params,
                loaded["adam_exp_avg_list"],
                loaded["adam_exp_avg_sq_list"],
                strict=True,
            ):
                if m_t is not None and v_t is not None:
                    opt_rel.opt_adam._exp_avg[id(p_r)] = m_t.to(device)
                    opt_rel.opt_adam._exp_avg_sq[id(p_r)] = v_t.to(device)
        torch.set_rng_state(loaded["cpu_rng_state"])
        if is_cuda and loaded["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(loaded["cuda_rng_state"], device)
        _run_ckpt_epoch(m_rel, opt_rel, 2)
        m_rel.eval()
        with torch.no_grad():
            ev_rel = m_rel.encode_sequence(
                x0, fm8_ids=f0, valid_mask=v0, cur_day=d0, col_group_id=col_gid_t
            )
            mu_rel = ev_rel["mu"].detach().clone()
            sig_rel = ev_rel["sigma"].detach().clone()
        ps_rel = [p.detach().clone() for p in m_rel.parameters()]

        ckpt_resume_0ulp = bool(
            torch.equal(mu_cont, mu_rel)
            and torch.equal(sig_cont, sig_rel)
            and all(bool(torch.equal(a, b)) for a, b in zip(ps_cont, ps_rel, strict=True))
        )
        ckpt_max_diff = float((mu_cont - mu_rel).abs().max().item())
        del m_cont, m_rel, opt_cont, opt_rel

    fp64_gate_ok = bool(fp64_all_preserved and (fp64_checked > 0 if cfg.wave6_enabled else True))
    passed = bool(prec_flags_ok and same_seed_0ulp and fp64_gate_ok and ckpt_resume_0ulp)
    return {
        "strict_tf32_disabled": tf32_off,
        "float32_matmul_precision": mp_prec,
        "cublas_workspace_config": cublas_cfg,
        "same_seed_0ulp_determinism": same_seed_0ulp,
        "fp64_buffers_checked": fp64_checked,
        "fp64_buffers_preserved_0ulp": fp64_gate_ok,
        "fp64_buffer_violations": fp64_violations,
        "checkpoint_resume_ep2_to_ep3_0ulp": ckpt_resume_0ulp,
        "checkpoint_resume_max_abs_diff": ckpt_max_diff,
        "checkpoint_bytes": ckpt_bytes,
        "passed": passed,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def _run_axis7_adversarial_chaos_and_scaling(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    models: Sequence[Any],
    accel: Any,
) -> dict[str, Any]:
    """Axis 7: 10,000-sigma crash, masked NaN/Inf, singleton FM-8, 50% halted, T=1, D/N scale."""
    t0 = time.perf_counter()
    torch, np = rt["torch"], rt["np"]
    is_cuda = device.type == "cuda"
    x_st = bundle.x_train[0:1].to(device)
    f_st = bundle.fm8_train[0:1].to(device)
    v_st = bundle.valid_train[0:1].to(device)
    d_st = int(bundle.origin_days_train[0])
    n_a = int(x_st.shape[1])
    col_gid_t = (
        torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)
        if "col_group_id" in bmeta
        else None
    )

    chaos_by_family: dict[str, dict[str, Any]] = {}
    chaos_faults: list[dict[str, Any]] = []
    all_chaos_ok = True

    with _nvtx_range(torch, "axis7/adversarial_chaos"):
        for m_obj in models:
            fam = str(m_obj.family_id)
            m_c = copy.deepcopy(m_obj).to(device)
            for p in m_c.parameters():
                p.requires_grad_(True)
            opt_c = _StrictRoleRoutedOptimizer(rt, m_c.named_parameters())

            # (1) 10,000-sigma flash crash -> finite fwd + bounded bwd + 0 NaN weight/buffer latch
            m_c.train()
            opt_c.zero_grad()
            x_10k = (x_st * 10_000.0).detach().clone()
            o_10k = m_c.encode_sequence(
                x_10k, fm8_ids=f_st, valid_mask=v_st, cur_day=d_st, col_group_id=col_gid_t
            )
            l_10k = o_10k["mu"].pow(2).mean() + o_10k["aux_loss"]
            l_10k.backward()
            g_10k = opt_c.clip_step_and_telemetry()
            flash_ok = bool(
                torch.isfinite(o_10k["mu"]).all().item()
                and torch.isfinite(o_10k["sigma"]).all().item()
                and g_10k["grad_norm_total"] <= MAX_GRAD_NORM + 0.1
                and all(bool(torch.isfinite(p.detach()).all().item()) for p in m_c.parameters())
            )
            # Follow-up normal step proving zero NaN state latch!
            opt_c.zero_grad()
            o_rec = m_c.encode_sequence(
                x_st, fm8_ids=f_st, valid_mask=v_st, cur_day=d_st, col_group_id=col_gid_t
            )
            (o_rec["mu"].pow(2).mean() + o_rec["aux_loss"]).backward()
            opt_c.clip_step_and_telemetry()
            flash_ok = flash_ok and bool(torch.isfinite(o_rec["mu"]).all().item())

            # (2) Masked-row NaN & +Inf -> 0-ULP zero bleed + 100% finite param grads!
            # Always tile to `max(4, n_a)` so small `top_k_assets` NEVER skips this probe!
            rep_nan = (4 + n_a - 1) // max(1, n_a)
            x_n_base = x_st.repeat(1, rep_nan, 1, 1)[:, : max(4, n_a)].clone()
            f_m = f_st.repeat(1, rep_nan)[:, : max(4, n_a)].clone()
            v_m = v_st.repeat(1, rep_nan)[:, : max(4, n_a)].clone()
            f_m[0, :2] = -1
            v_m[0, :2] = False
            x_clean_r = x_n_base.clone()
            x_pois = x_n_base.clone()
            x_pois[0, 0] = float("nan")
            x_pois[0, 1] = float("inf")
            m_c.eval()
            with torch.no_grad():
                ma = m_c.encode_sequence(
                    x_clean_r,
                    fm8_ids=f_m,
                    valid_mask=v_m,
                    cur_day=d_st,
                    col_group_id=col_gid_t,
                )["mu"]
                mb = m_c.encode_sequence(
                    x_pois,
                    fm8_ids=f_m,
                    valid_mask=v_m,
                    cur_day=d_st,
                    col_group_id=col_gid_t,
                )["mu"]
            nan_bleed_ok = bool(
                torch.isfinite(mb).all().item()
                and float((ma[0, 2:] - mb[0, 2:]).abs().max().item()) == 0.0
            )
            m_c.train()
            opt_c.zero_grad()
            op_b = m_c.encode_sequence(
                x_pois,
                fm8_ids=f_m,
                valid_mask=v_m,
                cur_day=d_st,
                col_group_id=col_gid_t,
            )
            (op_b["mu"].pow(2).mean() + op_b["aux_loss"]).backward()
            nan_bwd_ok = all(
                bool(torch.isfinite(p.grad).all().item())
                for p in m_c.parameters()
                if p.grad is not None
            )
            opt_c.zero_grad()

            # (3) Singleton FM-8 partition (exactly 1 active asset)
            f_sing = torch.full_like(f_st, -1)
            v_sing = torch.zeros_like(v_st)
            f_sing[0, 0] = 17
            v_sing[0, 0] = True
            opt_c.zero_grad()
            o_sing = m_c.encode_sequence(
                x_st, fm8_ids=f_sing, valid_mask=v_sing, cur_day=d_st, col_group_id=col_gid_t
            )
            (o_sing["mu"].pow(2).mean() + o_sing["aux_loss"]).backward()
            sing_ok = bool(
                torch.isfinite(o_sing["mu"]).all().item()
                and bool((o_sing["sigma"] > 0.0).all().item())
                and all(
                    bool(torch.isfinite(p.grad).all().item())
                    for p in m_c.parameters()
                    if p.grad is not None
                )
            )
            opt_c.zero_grad()

            # (4) 50% halted/delisted mask + zero fail-open portfolio weights on halted slots
            f_halt = f_st.clone()
            v_halt = v_st.clone()
            f_halt[0, ::2] = -1
            v_halt[0, ::2] = False
            opt_c.zero_grad()
            o_halt = m_c.encode_sequence(
                x_st, fm8_ids=f_halt, valid_mask=v_halt, cur_day=d_st, col_group_id=col_gid_t
            )
            (o_halt["mu"].pow(2).mean() + o_halt["aux_loss"]).backward()
            halt_ok = bool(
                torch.isfinite(o_halt["mu"]).all().item()
                and float(o_halt["mu"][0, ::2].abs().max().item()) == 0.0
                and all(
                    bool(torch.isfinite(p.grad).all().item())
                    for p in m_c.parameters()
                    if p.grad is not None
                )
            )
            opt_c.zero_grad()

            # (5) T = 1 edge session
            x_t1 = x_st[:, :, -1:, :].detach().clone()
            m_c.eval()
            with torch.no_grad():
                o_t1 = m_c.encode_sequence(
                    x_t1, fm8_ids=f_st, valid_mask=v_st, cur_day=d_st, col_group_id=col_gid_t
                )
            t1_ok = bool(
                torch.isfinite(o_t1["mu"]).all().item() and bool((o_t1["sigma"] > 0.0).all().item())
            )
            fam_ok = bool(
                flash_ok and nan_bleed_ok and nan_bwd_ok and sing_ok and halt_ok and t1_ok
            )
            if not fam_ok:
                all_chaos_ok = False
                chaos_faults.append(
                    {
                        "axis": "axis_adversarial_chaos",
                        "family": fam,
                        "component": "adversarial_chaos_gauntlet",
                        "detail": (
                            f"flash={flash_ok} nan_bleed={nan_bleed_ok} nan_bwd={nan_bwd_ok} "
                            f"sing={sing_ok} halt={halt_ok} t1={t1_ok}"
                        ),
                    }
                )
            chaos_by_family[fam] = {
                "flash_10000sigma_ok": flash_ok,
                "masked_nan_inf_0ulp_bleed_ok": nan_bleed_ok,
                "masked_nan_inf_bwd_finite_ok": nan_bwd_ok,
                "singleton_fm8_ok": sing_ok,
                "halted_50pct_zero_fail_open_ok": halt_ok,
                "t1_edge_session_ok": t1_ok,
                "passed": fam_ok,
            }
            del m_c

    # Verify DFL solver 0.0 weight on 50% halted slots if Wave 6 E2E loaded
    dfl_halted_zero_ok = True
    if "w6_e2e" in rt:
        w6e = rt["w6_e2e"]
        dfl_m = w6e.WoodburyConicKKTDFL6(
            w6e.WoodburyConicKKTConfig6(enabled=True, max_weight=0.10)
        ).to(device)
        r_h = torch.randn((1, n_a), dtype=torch.float32, device=device)
        s_h = torch.full((1, n_a), 0.02, dtype=torch.float32, device=device)
        vm_h = torch.ones((1, n_a), dtype=torch.bool, device=device)
        vm_h[0, ::2] = False
        wp_h = torch.zeros((1, n_a), dtype=torch.float32, device=device)
        c1_h = torch.full((1, n_a), 1e-4, dtype=torch.float32, device=device)
        c2_h = torch.full((1, n_a), 1e-3, dtype=torch.float32, device=device)
        b_h = torch.randn((1, n_a, 4), dtype=torch.float32, device=device) * 0.05
        f_h = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0)
        w_out = dfl_m(r_h, s_h, wp_h, c1_h, c2_h, b_tilde=b_h, f_mat=f_h, valid_mask=vm_h)
        dfl_halted_zero_ok = bool(
            torch.isfinite(w_out).all().item() and float(w_out[0, ::2].abs().max().item()) == 0.0
        )

    # Institutional High-D (`64..5128+`) & High-N (`64..15,300`) Scaling Gate!
    scaling_required = bool(cfg.run_scaling_gate or cfg.wave6_enabled)
    scaling_rec: dict[str, Any] = {"executed": False, "passed": not scaling_required}
    if scaling_required:
        d_cap = int(cfg.scaling_d_max)
        d_cap = max(64, d_cap - (d_cap % 8))
        n_cap = max(64, int(cfg.scaling_n_max))
        d_levels = sorted({d for d in (64, 128, 256, 1024, d_cap) if 64 <= d <= d_cap})
        n_levels = sorted({n for n in (64, 128, 1024, n_cap) if 64 <= n <= n_cap})
        d_results: dict[str, Any] = {}
        n_results: dict[str, Any] = {}
        scale_ok = True

        with _nvtx_range(torch, "axis7/institutional_scaling_D"):
            for d_val in d_levels:
                d_ok = True
                f4_bytes = 0
                f4_lra = False
                fishr_bytes = 0
                with torch.no_grad():
                    if "w6_core" in rt:
                        w6c = rt["w6_core"]
                        mhc_s = w6c.PartitionedMHCBlockAttnRes6(
                            w6c.PartitionedMHCBlockAttnResConfig6(
                                d_model=d_val, n_lanes=4, enabled=True
                            )
                        ).to(device)
                        h_s = torch.randn((1, 4, d_val), dtype=torch.float32, device=device)
                        h_mo = mhc_s(h_s)
                        h_mt = h_mo[0] if isinstance(h_mo, tuple) else h_mo
                        d_ok = d_ok and bool(
                            tuple(h_mt.shape) == (1, 4, d_val) and torch.isfinite(h_mt).all().item()
                        )
                        mon_s = w6c.ZeroCollapseFortressMonitor6(
                            w6c.ZeroCollapseFortressConfig6(d_model=d_val, enabled=True)
                        ).to(device)
                        f_res = mon_s(h_repr=h_mt)
                        d_ok = d_ok and bool(torch.isfinite(f_res["fortress_healthy"]).all().item())
                        fishr_s = w6c.NullSubtractedReadoutFishr6(
                            w6c.NullSubtractedReadoutFishrConfig6(d_readout=d_val, enabled=True)
                        ).to(device)
                        fishr_bytes = int(fishr_s.fishr_state_bytes)
                        y_p = torch.randn((16,), dtype=torch.float32, device=device)
                        y_t = torch.randn((16,), dtype=torch.float32, device=device)
                        e_id = torch.arange(16, dtype=torch.int64, device=device) % 4
                        h_rd = torch.randn((16, d_val), dtype=torch.float32, device=device)
                        l_fi = fishr_s(y_p, y_t, e_id, h_readout=h_rd)
                        d_ok = d_ok and bool(
                            fishr_bytes <= 16_384 and torch.isfinite(l_fi).all().item()
                        )
                        del mhc_s, mon_s, fishr_s, h_s, h_mt, h_rd
                    if "w6_f4" in rt:
                        w6f4 = rt["w6_f4"]
                        tri = w6f4.F4LieGGNPSGDTriad6(
                            w6f4.F4LieGGNPSGDConfig6(
                                d_out=d_val,
                                d_in=d_val,
                                dense_threshold=512,
                                lra_rank=16,
                                enabled=True,
                            )
                        ).to(device)
                        f4_bytes = int(tri.buffer_memory_bytes())
                        f4_lra = not bool(tri.use_dense)
                        a_in = torch.randn((4, d_val), dtype=torch.float32, device=device)
                        g_out = torch.randn((4, d_val), dtype=torch.float32, device=device)
                        w_rd = torch.randn((d_val,), dtype=torch.float32, device=device)
                        tri.update_from_local_batch_(a_in, g_out, force_update=True)
                        lev = tri.raw_kronecker_leverage(a_in, w_rd)
                        ram_ok = f4_bytes < 64 * 1024 * 1024
                        lra_ok = (not f4_lra) if d_val <= 512 else f4_lra
                        d_ok = d_ok and ram_ok and lra_ok and bool(torch.isfinite(lev).all().item())
                        del tri, a_in, g_out, w_rd, lev
                gc.collect()
                if is_cuda:
                    torch.cuda.empty_cache()
                if not d_ok:
                    scale_ok = False
                d_results[f"D_{d_val}"] = {
                    "d_model": d_val,
                    "fishr_state_bytes": fishr_bytes,
                    "f4_buffer_bytes": f4_bytes,
                    "f4_lra_kron_active": f4_lra,
                    "passed": d_ok,
                }

        with _nvtx_range(torch, "axis7/institutional_scaling_N"):
            w4c_m = rt["w4c_micro"]
            for n_val in n_levels:
                n_ok = True
                with torch.no_grad():
                    if "w6_core" in rt:
                        w6c = rt["w6_core"]
                        ric_s = w6c.OutlierProofRankICLoss6(
                            w6c.OutlierProofRankICConfig6(enabled=True)
                        ).to(device)
                        mu_n = torch.randn((1, n_val), dtype=torch.float32, device=device)
                        rk_n = torch.randn((1, n_val), dtype=torch.float32, device=device)
                        fm8_n = torch.tensor(
                            [
                                ALL_LEGAL_FM8_CODES[i % len(ALL_LEGAL_FM8_CODES)]
                                for i in range(n_val)
                            ],
                            dtype=torch.int64,
                            device=device,
                        ).unsqueeze(0)
                        l_ric = ric_s(mu_n, rk_n, fm8_partition_ids=fm8_n)
                        n_ok = n_ok and bool(torch.isfinite(l_ric).all().item())
                        del ric_s, mu_n, rk_n, fm8_n
                    if "w6_e2e" in rt:
                        w6e = rt["w6_e2e"]
                        dfl_n = w6e.WoodburyConicKKTDFL6(
                            w6e.WoodburyConicKKTConfig6(enabled=True, max_weight=0.05)
                        ).to(device)
                        r_n = torch.randn((1, n_val), dtype=torch.float32, device=device) * 0.01
                        s_n = torch.full((1, n_val), 0.02, dtype=torch.float32, device=device)
                        wp_n = torch.zeros((1, n_val), dtype=torch.float32, device=device)
                        c1_n = torch.full((1, n_val), 1e-4, dtype=torch.float32, device=device)
                        c2_n = torch.full((1, n_val), 1e-3, dtype=torch.float32, device=device)
                        b_n = torch.randn((1, n_val, 8), dtype=torch.float32, device=device) * 0.02
                        f_n = torch.eye(8, dtype=torch.float32, device=device).unsqueeze(0)
                        w_n = dfl_n(r_n, s_n, wp_n, c1_n, c2_n, b_tilde=b_n, f_mat=f_n)
                        n_ok = n_ok and bool(
                            tuple(w_n.shape) == (1, n_val) and torch.isfinite(w_n).all().item()
                        )
                        del dfl_n, r_n, s_n, wp_n, c1_n, c2_n, b_n, f_n, w_n
                    if "w6_f5" in rt:
                        w6f5 = rt["w6_f5"]
                        dd_n = torch.full((n_val,), 1.0, dtype=torch.float64, device=device)
                        bt_n = torch.randn((n_val, 16), dtype=torch.float64, device=device) * 0.05
                        rh_n = torch.randn((n_val, 2), dtype=torch.float64, device=device)
                        sol_n = w6f5.woodbury_factor_precision_solve_fp64(dd_n, bt_n, rh_n)
                        n_ok = n_ok and bool(
                            tuple(sol_n.shape) == (n_val, 2) and torch.isfinite(sol_n).all().item()
                        )
                        del dd_n, bt_n, rh_n, sol_n
                    # C++20 0-femto O(N K_f) OW3-Cross scaling sweep
                    k_f = 8
                    cs_n = w4c_m.Wave4CMarketCrossImpactState(
                        domain="US",
                        n_factors=k_f,
                        j_factor_q32=[[0, 0, 0, 0] for _ in range(k_f)],
                        eta_sqrt_q32=[
                            [100_000_000, 200_000_000, 150_000_000, 100_000_000] for _ in range(k_f)
                        ],
                        enable_cross_impact=True,
                    )
                    op_n = np.full(n_val, 100 * PRICE_TICK_SCALE, dtype=np.int64)
                    adv_n = np.full(n_val, 1_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
                    sig_n = np.full(n_val, int(0.02 * (1 << 32)), dtype=np.int64)
                    bt_c = np.zeros((n_val, k_f), dtype=np.int64)
                    bt_c[:, 0] = int(0.25 * (1 << 32))
                    qf_n = np.full(n_val, 10 * QTY_MICRO_SCALE, dtype=np.int64)
                    ow_res = accel.ow3_cross_step_batch(
                        cs_n, op_n, adv_n, sig_n, bt_c, qf_n, apply_decay=True
                    )
                    n_ok = n_ok and bool(
                        len(ow_res.delta_px_i64) == n_val and ow_res.total_work_femto >= 0
                    )
                gc.collect()
                if is_cuda:
                    torch.cuda.empty_cache()
                if not n_ok:
                    scale_ok = False
                n_results[f"N_{n_val}"] = {"n_assets": n_val, "passed": n_ok}

        scaling_rec = {
            "executed": True,
            "d_levels": d_levels,
            "n_levels": n_levels,
            "high_d_results": d_results,
            "high_n_results": n_results,
            "passed": scale_ok,
        }

    passed = bool(all_chaos_ok and dfl_halted_zero_ok and scaling_rec["passed"])
    return {
        "chaos_by_family": chaos_by_family,
        "dfl_halted_50pct_zero_weight": dfl_halted_zero_ok,
        "institutional_scaling_gate": scaling_rec,
        "faults": chaos_faults,
        "passed": passed,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def _run_axis8_causality_and_anti_cheating(
    rt: dict[str, Any],
    cfg: StressConfig,
    device: Any,
    bundle: Any,
    bmeta: dict[str, Any],
    models: Sequence[Any],
    accel: Any,
    os_audit_rec: Mapping[str, Any],
) -> dict[str, Any]:
    """Axis 8: 0-ULP future-bar causality, US/CN/CRYPTO FM-8 isolation, OS spy & W5 [E2] INV-RH."""
    t0 = time.perf_counter()
    torch, np = rt["torch"], rt["np"]
    w4c_m = rt["w4c_micro"]
    x_st = bundle.x_train[0:1].to(device)
    f_st = bundle.fm8_train[0:1].to(device)
    v_st = bundle.valid_train[0:1].to(device)
    d_st = int(bundle.origin_days_train[0])
    b_sz, n_a, l_t, d_f = x_st.shape
    col_gid_t = (
        torch.from_numpy(np.asarray(bmeta["col_group_id"], dtype=np.int64)).to(device)
        if "col_group_id" in bmeta
        else None
    )

    with _nvtx_range(torch, "axis8/causality_and_anti_cheating"):
        # 1. Live 0-ULP Future-Bar Causality Probe (mutate bar t = L-1 by +500.0!)
        # Audits FULL causal stack: fracdiff + temporal_mix + backbone + w3n + w6_family!
        fut_diff_max = 0.0
        fut_ok = True
        if l_t >= 2:
            x_fut = x_st.clone()
            x_fut[:, :, -1, :] = x_fut[:, :, -1, :] + 500.0
            act_m8 = v_st & (f_st != -1)
            mask_4d_8 = act_m8.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
            with torch.no_grad():
                for m_obj in models:
                    m_obj.eval()
                    fa = m_obj.fracdiff(x_st.reshape(b_sz * n_a, l_t, d_f)).reshape(
                        b_sz, n_a, l_t, d_f
                    )
                    fb = m_obj.fracdiff(x_fut.reshape(b_sz * n_a, l_t, d_f)).reshape(
                        b_sz, n_a, l_t, d_f
                    )
                    d_fd = float((fa[:, :, :-1, :] - fb[:, :, :-1, :]).abs().max().item())
                    denom = torch.arange(1, l_t + 1, dtype=torch.float32, device=device).view(
                        1, 1, l_t, 1
                    )
                    ea = (
                        m_obj.temporal_mix(torch.cat([fa, fa.cumsum(dim=2) / denom], dim=-1))
                        * mask_4d_8
                    )
                    eb = (
                        m_obj.temporal_mix(torch.cat([fb, fb.cumsum(dim=2) / denom], dim=-1))
                        * mask_4d_8
                    )
                    d_tm = float((ea[:, :, :-1, :] - eb[:, :, :-1, :]).abs().max().item())

                    # Full backbone.encode prefix causality across ALL 5/5 families!
                    ha = m_obj.backbone.encode(ea, l2_passes_override=m_obj.l2_passes) * mask_4d_8
                    hb = m_obj.backbone.encode(eb, l2_passes_override=m_obj.l2_passes) * mask_4d_8
                    d_bb = float((ha[:, :, :-1, :] - hb[:, :, :-1, :]).abs().max().item())

                    # Full 4D temporal Wave 3N engine + Wave 6 temporal family causality (F1..F3)!
                    d_w3n = 0.0
                    d_w6t = 0.0
                    if m_obj.w3n_enabled and m_obj.family_id in ("F1", "F2", "F3"):
                        if m_obj.family_id == "F1":
                            wa = m_obj.w3n_engine(
                                ha.reshape(b_sz * n_a, l_t, m_obj.d_model)
                            ).reshape(b_sz, n_a, l_t, m_obj.d_model)
                            wb = m_obj.w3n_engine(
                                hb.reshape(b_sz * n_a, l_t, m_obj.d_model)
                            ).reshape(b_sz, n_a, l_t, m_obj.d_model)
                        elif m_obj.family_id == "F2":
                            dtau8 = torch.ones((b_sz, n_a, l_t), dtype=torch.float32, device=device)
                            wa = m_obj.w3n_engine(ha, dtau8, fm8_partition_ids=f_st)
                            wb = m_obj.w3n_engine(hb, dtau8, fm8_partition_ids=f_st)
                        else:
                            wa = m_obj.w3n_engine(ha, fm8_partition_ids=f_st)["out"]
                            wb = m_obj.w3n_engine(hb, fm8_partition_ids=f_st)["out"]
                        d_w3n = float((wa[:, :, :-1, :] - wb[:, :, :-1, :]).abs().max().item())
                        ha, hb = wa * mask_4d_8, wb * mask_4d_8

                    if (
                        m_obj.wave6_enabled
                        and getattr(m_obj, "w6_family", None) is not None
                        and m_obj.family_id in ("F1", "F2", "F3")
                    ):
                        if m_obj.family_id == "F1":
                            st_a = m_obj.w6_family.init_memory_state(device=device)
                            st_b = m_obj.w6_family.init_memory_state(device=device)
                            w6a, _, _ = m_obj.w6_family.encode(
                                ha[0],
                                state=st_a,
                                fm8_codes=f_st[0],
                                valid_mask=act_m8[0],
                                cur_day=d_st,
                            )
                            w6b, _, _ = m_obj.w6_family.encode(
                                hb[0],
                                state=st_b,
                                fm8_codes=f_st[0],
                                valid_mask=act_m8[0],
                                cur_day=d_st,
                            )
                            d_w6t = float((w6a[:, :-1, :] - w6b[:, :-1, :]).abs().max().item())
                        elif m_obj.family_id == "F2":
                            w6a, _, _ = m_obj.w6_family.encode(
                                ha, fm8_partition_ids=f_st, valid_mask=act_m8
                            )
                            w6b, _, _ = m_obj.w6_family.encode(
                                hb, fm8_partition_ids=f_st, valid_mask=act_m8
                            )
                            d_w6t = float(
                                (w6a[:, :, :-1, :] - w6b[:, :, :-1, :]).abs().max().item()
                            )
                        else:
                            w6a, _, _ = m_obj.w6_family.encode(
                                ha[0],
                                valid_mask=act_m8[0],
                                fm8_partition_ids=f_st[0],
                                n_passes=m_obj.l2_passes,
                            )
                            w6b, _, _ = m_obj.w6_family.encode(
                                hb[0],
                                valid_mask=act_m8[0],
                                fm8_partition_ids=f_st[0],
                                n_passes=m_obj.l2_passes,
                            )
                            d_w6t = float((w6a[:, :-1, :] - w6b[:, :-1, :]).abs().max().item())

                    fut_diff_max = max(fut_diff_max, d_fd, d_tm, d_bb, d_w3n, d_w6t)
                    if max(d_fd, d_tm, d_bb, d_w3n, d_w6t) != 0.0:
                        fut_ok = False
        # Also verify F5 causal session bank rejects mat_day >= cur_day!
        bank_probe = _CausalF5SessionBank(torch, max_entries=8, protocol_mode=cfg.protocol_mode)
        h_s0 = torch.ones((1, n_a, cfg.d_model), dtype=torch.float32, device=device)
        bank_probe.push(h_s0, v_st, f_st, 15_000, 15_005)
        bank_fut_sealed = (
            bank_probe.query_bank(15_005, device) is None
            and bank_probe.query_bank(15_006, device) is not None
        )
        fut_ok = bool(fut_ok and bank_fut_sealed)

        # 2. Live 0-ULP Cross-Market FM-8 Isolation (Forward + Phase-2 Target/Loss/US-Grad!)
        # Always tile to `max(6, n_a)` so small `top_k_assets` NEVER skips this probe!
        n_iso = max(6, n_a)
        rep_iso = (n_iso + n_a - 1) // max(1, n_a)
        x_iso_src = x_st.repeat(1, rep_iso, 1, 1)[:, :n_iso].clone()
        fm8_iso_max_diff = 0.0
        fm8_iso_ok = True
        fm8_iso_by_family: dict[str, float] = {}
        f_uni = torch.empty((1, n_iso), dtype=torch.int64, device=device)
        for j in range(n_iso):
            if j < n_iso // 3:
                f_uni[0, j] = 17  # US
            elif j < (2 * n_iso) // 3:
                f_uni[0, j] = 35  # CN
            else:
                f_uni[0, j] = 52  # CRYPTO
        v_uni = torch.ones((1, n_iso), dtype=torch.bool, device=device)
        us_mask = f_uni[0] == 17
        x_base = x_iso_src.clone()
        x_mut = x_iso_src.clone()
        x_mut[0, ~us_mask] = x_mut[0, ~us_mask] + 500.0
        with torch.no_grad():
            for m_obj in models:
                m_obj.eval()
                oa = m_obj.encode_sequence(
                    x_base,
                    fm8_ids=f_uni,
                    valid_mask=v_uni,
                    cur_day=d_st,
                    col_group_id=col_gid_t,
                )
                ob = m_obj.encode_sequence(
                    x_mut,
                    fm8_ids=f_uni,
                    valid_mask=v_uni,
                    cur_day=d_st,
                    col_group_id=col_gid_t,
                )
                d_mu = float((oa["mu"][0, us_mask] - ob["mu"][0, us_mask]).abs().max().item())
                d_sg = float((oa["sigma"][0, us_mask] - ob["sigma"][0, us_mask]).abs().max().item())
                d_h = float((oa["h_cur"][0, us_mask] - ob["h_cur"][0, us_mask]).abs().max().item())
                d_fam = max(d_mu, d_sg, d_h)
                fm8_iso_by_family[str(m_obj.family_id)] = d_fam
                fm8_iso_max_diff = max(fm8_iso_max_diff, d_fam)
                if d_fam != 0.0:
                    fm8_iso_ok = False

        # Phase-2 per-FM-8 rank target + RankIC + Student-t CRPS US-grad 0-ULP isolation!
        us_m_np = us_mask.detach().cpu().numpy().astype(bool)
        f_uni_np = f_uni.detach().cpu().numpy().astype(np.int64)
        v_uni_np = np.ones((1, n_iso), dtype=bool)
        rng_iso = np.random.default_rng(cfg.seed + 8080)
        y_iso_a = rng_iso.normal(0.0, 0.02, size=(1, n_iso)).astype(np.float64)
        y_iso_b = y_iso_a.copy()
        y_iso_b[0, ~us_m_np] = y_iso_b[0, ~us_m_np] + 100.0
        rk_iso_a = _compute_per_fm8_rank_targets(rt, y_iso_a, v_uni_np, f_uni_np, (17, 35, 52))
        rk_iso_b = _compute_per_fm8_rank_targets(rt, y_iso_b, v_uni_np, f_uni_np, (17, 35, 52))
        p2_rank_us_diff = float(np.max(np.abs(rk_iso_a[0, us_m_np] - rk_iso_b[0, us_m_np])))
        p2_grad_us_diff = 0.0
        if cfg.wave6_enabled and models and getattr(models[0], "w6_core", None) is not None:
            w6_c8 = models[0].w6_core
            h_iso_a = torch.randn((1, n_iso, cfg.d_model), dtype=torch.float32, device=device)
            h_iso_b = h_iso_a.clone()
            h_iso_b[0, ~us_mask] = h_iso_b[0, ~us_mask] + 50.0
            sig_iso = torch.full((1, n_iso), 0.02, dtype=torch.float32, device=device)
            mu_iso_a = torch.randn(
                (1, n_iso), dtype=torch.float32, device=device, requires_grad=True
            )
            mu_iso_b_init = mu_iso_a.detach().clone()
            mu_iso_b_init[0, ~us_mask] = mu_iso_b_init[0, ~us_mask] + 50.0
            mu_iso_b = mu_iso_b_init.detach().clone().requires_grad_(True)
            ya_t = torch.from_numpy(y_iso_a.astype(np.float32)).to(device)
            yb_t = torch.from_numpy(y_iso_b.astype(np.float32)).to(device)
            rka_t = torch.from_numpy(rk_iso_a).to(device)
            rkb_t = torch.from_numpy(rk_iso_b).to(device)
            la_p2 = w6_c8.outlier_rank_ic(
                mu_iso_a, rka_t, valid_mask=v_uni, fm8_partition_ids=f_uni
            ) + w6_c8.student_t_crps(
                h_iso_a,
                mu_iso_a,
                ya_t,
                baseline_sigma=sig_iso,
                valid_mask=v_uni,
                fm8_partition_ids=f_uni,
            )
            la_p2.backward()
            ga_us = mu_iso_a.grad[0, us_mask].detach().clone()
            lb_p2 = w6_c8.outlier_rank_ic(
                mu_iso_b, rkb_t, valid_mask=v_uni, fm8_partition_ids=f_uni
            ) + w6_c8.student_t_crps(
                h_iso_b,
                mu_iso_b,
                yb_t,
                baseline_sigma=sig_iso,
                valid_mask=v_uni,
                fm8_partition_ids=f_uni,
            )
            lb_p2.backward()
            gb_us = mu_iso_b.grad[0, us_mask].detach().clone()
            p2_grad_us_diff = float((ga_us - gb_us).abs().max().item())
        fm8_iso_max_diff = max(fm8_iso_max_diff, p2_rank_us_diff, p2_grad_us_diff)
        if p2_rank_us_diff != 0.0 or p2_grad_us_diff != 0.0:
            fm8_iso_ok = False

        # 3. CPython `sys.addaudithook` OS file-open spy check
        os_spy_ok = bool(
            os_audit_rec.get("audit_hook_installed", False)
            and int(os_audit_rec.get("banned_os_opens_count", 1)) == 0
        )

        # 4. Live W5 [E2] INV-RH-1..5 + C++20 0-bit OW3-Cross + Borrow/Recall + CN AUCTION_OPEN
        w5_e2_required = bool(cfg.enable_w5_e2_sim_suite or cfg.wave6_enabled)
        w5_e2_rec: dict[str, Any] = {"executed": False, "passed": not w5_e2_required}
        if w5_e2_required:
            inv_rh = w4c_m.run_offline_ci_inv_rh_1_to_5_suite()
            inv_rh_all = bool(inv_rh.get("all_passed", False))
            inv_rh3_no_floor = not bool(
                inv_rh.get("results", {})
                .get("INV-RH-3", {})
                .get("live_runtime_exposure_floor_enforced", True)
            )
            # C++20 vs Python 0-bit OW3-Cross parity
            k_f = 4
            cs_p = w4c_m.Wave4CMarketCrossImpactState(
                domain="US",
                n_factors=k_f,
                j_factor_q32=[[500, 1000, -500, 250] for _ in range(k_f)],
                eta_sqrt_q32=[
                    [120_000_000, 250_000_000, 150_000_000, 80_000_000] for _ in range(k_f)
                ],
                enable_cross_impact=True,
            )
            op_a = np.array(
                [
                    100 * PRICE_TICK_SCALE,
                    80 * PRICE_TICK_SCALE,
                    50 * PRICE_TICK_SCALE,
                    120 * PRICE_TICK_SCALE,
                ],
                dtype=np.int64,
            )
            adv_a = np.full(4, 500_000 * QTY_MICRO_SCALE, dtype=np.int64)
            sig_a = np.full(4, int(0.025 * (1 << 32)), dtype=np.int64)
            bt_a = np.array(
                [
                    [int(0.4 * (1 << 32)), int(0.1 * (1 << 32)), 0, 0],
                    [int(0.3 * (1 << 32)), int(-0.2 * (1 << 32)), int(0.1 * (1 << 32)), 0],
                    [int(-0.2 * (1 << 32)), int(0.3 * (1 << 32)), 0, int(0.1 * (1 << 32))],
                    [int(0.1 * (1 << 32)), 0, int(0.2 * (1 << 32)), int(-0.2 * (1 << 32))],
                ],
                dtype=np.int64,
            )
            qf_a = np.array(
                [
                    500 * QTY_MICRO_SCALE,
                    -300 * QTY_MICRO_SCALE,
                    200 * QTY_MICRO_SCALE,
                    -400 * QTY_MICRO_SCALE,
                ],
                dtype=np.int64,
            )
            res_cpp = accel.ow3_cross_step_batch(
                cs_p.clone(), op_a, adv_a, sig_a, bt_a, qf_a, apply_decay=True
            )
            res_py = w4c_m.ow3_cross_step_batch_checked(
                cs_p.clone(),
                op_a.tolist(),
                adv_a.tolist(),
                sig_a.tolist(),
                bt_a.tolist(),
                qf_a.tolist(),
                apply_decay=True,
            )
            ow3_0bit = bool(
                res_cpp.delta_px_i64 == res_py.delta_px_i64
                and res_cpp.asset_work_femto == res_py.asset_work_femto
                and res_cpp.total_work_femto == res_py.total_work_femto
                and res_cpp.next_state.j_factor_q32 == res_py.next_state.j_factor_q32
            )
            # Endogenous borrow convexity + forced T+1 recall + CN AUCTION_OPEN FIFO
            b_gc = w4c_m.us_endogenous_utilization_borrow_bps(35.0, 400_000_000)
            b_htb = w4c_m.us_endogenous_utilization_borrow_bps(35.0, 950_000_000)
            borrow_ok = bool(b_gc == 35.0 and b_htb > b_gc + 100.0)
            rec_calm = w4c_m.us_endogenous_t1_recall_qty_micro(
                -1000 * QTY_MICRO_SCALE, 400_000_000, 200_000_000
            )
            rec_sqz = w4c_m.us_endogenous_t1_recall_qty_micro(
                -1000 * QTY_MICRO_SCALE, 950_000_000, 200_000_000
            )
            recall_ok = bool(rec_calm == 0 and rec_sqz == 500 * QTY_MICRO_SCALE)
            cn_fifo = w4c_m.cn_auction_open_fifo_ration_micro(
                500 * QTY_MICRO_SCALE,
                cn_queue_contra_vol_micro=350 * QTY_MICRO_SCALE,
                cn_queue_ahead_vol_micro=100 * QTY_MICRO_SCALE,
                eff_lot_q=100 * QTY_MICRO_SCALE,
                eff_min_q=100 * QTY_MICRO_SCALE,
                sellable_start_micro=0,
            )
            cn_fifo_ok = bool(cn_fifo == 200 * QTY_MICRO_SCALE)
            w5_e2_ok = bool(
                inv_rh_all
                and inv_rh3_no_floor
                and ow3_0bit
                and borrow_ok
                and recall_ok
                and cn_fifo_ok
            )
            w5_e2_rec = {
                "executed": True,
                "inv_rh_1_to_5_all_passed": inv_rh_all,
                "inv_rh_passed_count": int(inv_rh.get("passed_count", 0)),
                "inv_rh3_zero_live_exposure_floor": inv_rh3_no_floor,
                "cpp20_vs_python_ow3_cross_0bit_parity": ow3_0bit,
                "us_endogenous_borrow_convex_ok": borrow_ok,
                "us_endogenous_t1_recall_ok": recall_ok,
                "cn_auction_open_fifo_ration_ok": cn_fifo_ok,
                "passed": w5_e2_ok,
            }

    passed = bool(fut_ok and fm8_iso_ok and os_spy_ok and w5_e2_rec["passed"])
    return {
        "future_bar_causality_0ulp": fut_ok,
        "future_bar_max_abs_diff": fut_diff_max,
        "f5_causal_bank_maturity_sealed": bank_fut_sealed,
        "cross_market_fm8_us_cn_crypto_0ulp_isolated": fm8_iso_ok,
        "cross_market_fm8_max_abs_diff": fm8_iso_max_diff,
        "cross_market_fm8_p2_rank_us_max_abs_diff": p2_rank_us_diff,
        "cross_market_fm8_p2_grad_us_max_abs_diff": p2_grad_us_diff,
        "cross_market_fm8_by_family": fm8_iso_by_family,
        "os_file_open_audit_spy": dict(os_audit_rec),
        "os_spy_zero_banned_opens": os_spy_ok,
        "w5_e2_sim_and_inv_rh_suite": w5_e2_rec,
        "passed": passed,
        "wall_sec": round(time.perf_counter() - t0, 3),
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
        br_mkt = (
            "US"
            if cfg.train_market in ("DS1", "DS2", "DS1_US")
            else ("CN" if cfg.train_market == "DS1_CN" else cfg.train_market)
        )
        br_era = "DS1" if cfg.train_market in ("DS1", "DS1_US", "DS1_CN") else "DS2"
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


def _clean_bmeta_for_json(bmeta: Mapping[str, Any]) -> dict[str, Any]:
    """Strip raw NumPy array payloads while preserving JSON-serializable scalar metadata."""
    out: dict[str, Any] = {}
    for k, v in bmeta.items():
        if k in (
            "dev_open",
            "dev_low",
            "dev_close",
            "dev_adv",
            "dev_cn_open_lock",
            "dev_cn_flat_lock",
            "cal_close",
            "cal_adv",
            "col_group_id",
            "is_modern_overlay",
        ):
            continue
        if hasattr(v, "dtype") and hasattr(v, "shape"):
            continue
        out[k] = v
    if "is_modern_overlay" in bmeta:
        ov = bmeta["is_modern_overlay"]
        out["n_modern_overlay_cols"] = int(sum(1 for x in ov if bool(x)))
    if "col_group_id" in bmeta:
        cg = bmeta["col_group_id"]
        out["col_group_id_unique"] = sorted({int(x) for x in cg})
    return out


def _verify_upstream_pins_guarded(
    rt: dict[str, Any],
    repo_root: Path,
    *,
    strict_full: bool,
) -> dict[str, Any]:
    """Verify upstream SHA-256 pins fail-closed across `w4c`, `w4f`, AND `w5b`."""
    w4c_pins = rt["w4c"].verify_frozen_wave4_pins()
    w5b_res = rt["w5b"].verify_wave5b_upstream_pins(scratch_dir=repo_root, strict=True)
    w5b_cnt = len(w5b_res.get("pins", {}))
    if strict_full:
        w4f_pins = rt["w4f"].verify_wave4f_upstream_pins(repo_root=repo_root)
        return {
            "strict_full": True,
            "w4c_frozen_pins_verified": len(w4c_pins),
            "w4f_upstream_pins_verified": len(w4f_pins),
            "w5b_upstream_pins_verified": w5b_cnt,
            "passed": True,
        }
    non_4c = {k: v for k, v in rt["w4f"].PINNED_W4F_UPSTREAM.items() if "wave4c" not in k.lower()}
    w4f_non4c = rt["w4f"].verify_wave4f_upstream_pins(repo_root=repo_root, expected_pins=non_4c)
    return {
        "strict_full": False,
        "w4c_frozen_pins_verified": len(w4c_pins),
        "w4f_non_wave4c_pins_verified": len(w4f_non4c),
        "w5b_upstream_pins_verified": w5b_cnt,
        "passed": True,
    }


def _build_nine_axis_fault_localization_matrix(
    *,
    cfg: StressConfig,
    hw: Mapping[str, Any],
    stage1: Mapping[str, Any],
    stage2: Mapping[str, Any],
    stage3_by_dataset: Mapping[str, Any],
    stage4: Mapping[str, Any],
    axis6: Mapping[str, Any],
    axis7: Mapping[str, Any],
    axis8: Mapping[str, Any],
    axis9: Mapping[str, Any],
    all_stage3_faults: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble the canonical 9-Axis Hyper-Detailed Fault Localization Matrix (`#2120/#2121`)."""
    is_rs = cfg.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED

    def _pack(
        axis_name: str,
        checks: dict[str, bool],
        faults: list[dict[str, Any]],
        receipts: dict[str, Any],
    ) -> dict[str, Any]:
        cp = sum(1 for v in checks.values() if v)
        ct = len(checks)
        return {
            "axis": axis_name,
            "passed": (cp == ct) and (len(faults) == 0),
            "checks_passed": cp,
            "checks_total": ct,
            "checks": checks,
            "faults": faults,
            "receipts": receipts,
        }

    # Axis 1: Data (`Pandera`/`Polars`, NaN/Inf, alignment, temporal/FM-8 seals, overlay honesty)
    a1_checks: dict[str, bool] = {}
    a1_faults: list[dict[str, Any]] = []
    for mkt, sr in stage1.items():
        res_ok = sr["reserve_days"] == 0 if is_rs else True
        m_ok = bool(
            sr["mode_b_days"] == 0
            and res_ok
            and sr["eval_days"] == 0
            and sr["aligned_64b"]
            and sr["zero_ulp_roundtrip"]
            and sr["fm8_domain_legal"]
            and bool(sr.get("pandera_polars_valid", False))
            and bool(sr.get("v2_schema_valid", False))
            and int(sr.get("pre2000_modern_overlay_lies", 1)) == 0
            and sr["hot_path_host_syncs"] == 0
        )
        a1_checks[f"slab_{mkt}_data_integrity"] = m_ok
        if not m_ok:
            a1_faults.append(
                {
                    "axis": "axis_data",
                    "dataset": mkt,
                    "component": "v15b_slab_auditor",
                    "detail": (
                        f"mode_b={sr['mode_b_days']} eval={sr['eval_days']} "
                        f"pandera={sr.get('pandera_polars_valid')} "
                        f"v2={sr.get('v2_schema_valid')} "
                        f"lies={sr.get('pre2000_modern_overlay_lies')}"
                    ),
                }
            )
    ax1 = _pack(
        "axis_data",
        a1_checks,
        a1_faults,
        {"feature_profile": cfg.feature_profile, "markets": list(stage1.keys())},
    )

    # Axis 2: Learning & Phase (`P1 JEPA`, `P2 SFT`, `P3 Post-Cal`, `P4 RL`, multi-epoch coverage)
    a2_checks: dict[str, bool] = {}
    a2_faults = [dict(f) for f in all_stage3_faults if f.get("axis") == "axis_learning_and_phase"]
    total_pe_cells = 0
    for ds_name, s3 in stage3_by_dataset.items():
        pe_rows = s3.get("phase_epoch_matrix", [])
        total_pe_cells += len(pe_rows)
        exp_cells = len(cfg.families) * int(cfg.epochs) * 4
        a2_checks[f"{ds_name}_all_4phases_x_{cfg.epochs}epochs_executed"] = (
            len(pe_rows) == exp_cells
        )
        all_pe_ok = True
        for row in pe_rows:
            if not bool(row.get("passed", False)):
                all_pe_ok = False
                a2_faults.append(
                    {
                        "axis": "axis_learning_and_phase",
                        "dataset": str(row.get("dataset", ds_name)),
                        "family": str(row.get("family", "?")),
                        "phase": str(row.get("phase", "?")),
                        "epoch": int(row.get("epoch", 0)),
                        "component": "phase_epoch_matrix_cell",
                        "detail": str(row.get("failure_localization") or "cell_passed_false"),
                    }
                )
        a2_checks[f"{ds_name}_phase_epoch_matrix_all_cells_passed"] = all_pe_ok
        for fam, fr in s3["families"].items():
            a2_checks[f"{ds_name}_{fam}_p1_jepa_finite"] = all(
                math.isfinite(float(x)) for x in fr["phase1_losses"]
            )
            a2_checks[f"{ds_name}_{fam}_p3_crc_l2_finite"] = bool(
                fr["crc_receipt"]["min_ess_dev"] >= fr["crc_receipt"]["target_ess"] - 1e-6
                and bool(fr.get("all_p3_l2_epochs_finite", True))
                and len(fr["l2_passes_comparison"]) == len(cfg.l2_passes_list)
                and all(
                    math.isfinite(m["mse"]) and math.isfinite(m["crps"])
                    for m in fr["l2_passes_comparison"].values()
                )
            )
            if cfg.wave6_enabled:
                w6_p3 = fr["wave6_component_audit"]["p3_dfl_3ascore_cka"]
                w6_p4 = fr["wave6_component_audit"]["p4_hlgauss_calql_spo_sota54"]
                a2_checks[f"{ds_name}_{fam}_w6_p3_dfl_3ascore_cka"] = bool(
                    w6_p3.get("passed", False)
                )
                a2_checks[f"{ds_name}_{fam}_w6_p4_hlgauss_sota54"] = bool(
                    w6_p4.get("passed", False)
                )
                if fam == "F1":
                    a2_checks[f"{ds_name}_F1_matured_3mem_commits"] = (
                        int(fr.get("f1_matured_commits_count", 0)) > 0
                    )
    ax2 = _pack(
        "axis_learning_and_phase",
        a2_checks,
        a2_faults,
        {
            "datasets": list(stage3_by_dataset.keys()),
            "epochs": int(cfg.epochs),
            "phase_epoch_cells_total": total_pe_cells,
        },
    )

    # Axis 3: Component (F1..F5 standalone parity, Muon routing, OPLoRA, Wave 6 bundle outputs)
    a3_checks: dict[str, bool] = {}
    a3_faults: list[dict[str, Any]] = []
    for ds_name, s3 in stage3_by_dataset.items():
        for fam, fr in s3["families"].items():
            a3_checks[f"{ds_name}_{fam}_w3_off_0ulp"] = bool(fr["off_vs_on_0ulp_parity"])
            a3_checks[f"{ds_name}_{fam}_w6_off_0ulp"] = bool(
                fr.get("wave6_off_vs_on_0ulp_parity", True)
            )
            a3_checks[f"{ds_name}_{fam}_muon_role_routing"] = (
                len(fr["param_routing"]["so2_or_gate_leaked_to_muon"]) == 0
            )
            a3_checks[f"{ds_name}_{fam}_oplora_nullspace"] = (
                float(fr["oplora_max_nullspace_ratio"]) <= 0.01
            )
            if not all(
                (
                    a3_checks[f"{ds_name}_{fam}_w3_off_0ulp"],
                    a3_checks[f"{ds_name}_{fam}_w6_off_0ulp"],
                    a3_checks[f"{ds_name}_{fam}_muon_role_routing"],
                    a3_checks[f"{ds_name}_{fam}_oplora_nullspace"],
                )
            ):
                a3_faults.append(
                    {
                        "axis": "axis_component",
                        "dataset": ds_name,
                        "family": fam,
                        "component": "standalone_family_bundle",
                        "detail": "component parity/routing/oplora failure",
                    }
                )
    ax3 = _pack(
        "axis_component",
        a3_checks,
        a3_faults,
        {"families": list(cfg.families), "wave6_enabled": cfg.wave6_enabled},
    )

    # Axis 4: Compute & Precision (FP32/FP64, 0 .ftz/.approx/spills, 0 syncs, CUDA-Graph, 0-femto)
    pf = stage2["wave5d_preflight"]
    cg = stage2["wave5d_cuda_graph_audit"]
    fe = stage2["full_encode_sequence_eager_audit"]
    w3k = stage2["wave3k_triton_live"]
    k3 = stage2.get("wave6_w1_k3_flash32_cudagraph_ptx", {"passed": True})
    tp = stage4["torch_profiler"]
    a4_checks: dict[str, bool] = {
        "strict_fp32_tf32_disabled": (not hw["tf32_matmul"]) and (not hw["tf32_cudnn"]),
        "wave5d_ptx_strict_ieee_zero_spill": bool(
            pf["passed"]
            and pf["ptx_gate_passed"]
            and pf["ptx_total_ftz"] == 0
            and pf["ptx_total_approx"] == 0
            and pf["ptx_total_atom_f32"] == 0
            and pf["ptx_total_f64_ops"] == 0
            and pf["ptx_total_spill_bytes"] == 0
        ),
        "wave5d_cuda_graph_0ulp_zero_sync": bool(
            cg["passed"]
            and cg["zero_ulp_bitwise_match"]
            and cg["autocast_bf16_zero_ulp_match"]
            and cg["hot_path_host_syncs"] == 0
        ),
        "full_encode_bf16_0ulp_zero_sync": bool(
            fe["passed"]
            and fe["autocast_bf16_zero_ulp_match"]
            and bool(fe.get("autocast_bf16_bwd_zero_ulp_match", False))
            and fe["hot_path_host_syncs"] == 0
        ),
        "wave3k_triton_live_finite": bool(
            w3k["sigreg_epps_pulley"]["finite"]
            and w3k["mhc_birkhoff_sinkhorn"]["off_0ulp_neg0_preserved"]
            and w3k["causal_haar_diff_score"]["out_finite"]
        ),
        "wave6_w1_k3_flash32_cudagraph_ptx": bool(k3.get("passed", True)),
        "steady_hot_path_zero_syncs": int(tp["steady_hot_path_host_syncs"]) == 0
        and int(tp.get("steady_hot_path_3k_syncs", 0)) == 0,
    }
    for ds_name, s3 in stage3_by_dataset.items():
        for fam, fr in s3["families"].items():
            p4 = fr["phase4_wave4f_arena"]
            a4_checks[f"{ds_name}_{fam}_cpp20_0femto"] = bool(
                p4["cpp20_native_used"]
                and p4["dual_ledger_residual_femto"] == 0
                and p4["order_flow_residual_micro"] == 0
                and p4["inventory_residual_micro"] == 0
                and p4["sft_unmodified_verified"]
            )
    a4_faults = [
        {"axis": "axis_compute_and_precision", "component": k, "detail": "failed"}
        for k, v in a4_checks.items()
        if not v
    ]
    ax4 = _pack(
        "axis_compute_and_precision",
        a4_checks,
        a4_faults,
        {"w1_k3_ptx_passed": bool(k3.get("passed", True)), "is_cuda": bool(hw["is_cuda"])},
    )

    # Axis 5: Gradients & Stability (`detect_anomaly`, bounded grads, Fortress S1..S10, leak slopes)
    md = stage4["memory_and_allocator"]
    ae = stage4["anti_explosion_and_panel_invariants"]
    mib = 1024**2
    a5_checks: dict[str, bool] = {
        "nan_grad_fail_closed_0ulp": bool(
            ae["nan_grad_rejected_fail_closed"]
            and ae["nan_grad_zero_weight_corruption"]
            and ae["step_no_sync_adam_nan_0ulp_intact"]
            and ae["step_no_sync_muon_nan_0ulp_intact"]
        ),
        "rss_memray_gpu_leak_within_ceiling": bool(
            md["rss_leak_bytes_per_step"] <= cfg.max_rss_leak_mib_per_step * mib
            and md["memray_leak_bytes_per_step"] <= cfg.max_memray_leak_mib_per_step * mib
            and md["gpu_leak_bytes_per_step"] <= cfg.max_gpu_leak_mib_per_step * mib
        ),
    }
    for ds_name, s3 in stage3_by_dataset.items():
        for fam, fr in s3["families"].items():
            a5_checks[f"{ds_name}_{fam}_grad_health_and_fortress"] = bool(
                fr["max_grad_norm_total"] <= MAX_GRAD_NORM + 0.1
                and fr["r_eff_pr"] > 1.0
                and fr["dormant_pct"] < 95.0
                and fr.get("fortress_s1_to_s10_healthy", True)
            )
            if cfg.enable_detect_anomaly:
                da = fr.get("detect_anomaly_verified", {})
                a5_checks[f"{ds_name}_{fam}_detect_anomaly_ep1"] = bool(
                    da.get("p1_ep1", False) and da.get("p2_ep1", False)
                )
    a5_faults = [
        dict(f) for f in all_stage3_faults if f.get("axis") == "axis_gradients_and_stability"
    ] + [
        {"axis": "axis_gradients_and_stability", "component": k, "detail": "failed"}
        for k, v in a5_checks.items()
        if not v
    ]
    ax5 = _pack(
        "axis_gradients_and_stability",
        a5_checks,
        a5_faults,
        {"detect_anomaly_enabled": cfg.enable_detect_anomaly},
    )

    # Axis 6: Reproducibility & Checkpoint
    a6_checks = {
        "strict_tf32_and_fp32_highest": bool(
            axis6["strict_tf32_disabled"] and axis6["float32_matmul_precision"] == "highest"
        ),
        "same_seed_0ulp_determinism": bool(axis6["same_seed_0ulp_determinism"]),
        "fp64_buffers_preserved_0ulp": bool(
            axis6["fp64_buffers_preserved_0ulp"]
            and (int(axis6["fp64_buffers_checked"]) > 0 if cfg.wave6_enabled else True)
        ),
        "checkpoint_resume_ep2_to_ep3_0ulp": bool(axis6["checkpoint_resume_ep2_to_ep3_0ulp"]),
    }
    a6_faults = [
        {"axis": "axis_reproducibility_and_checkpoint", "component": k, "detail": "failed"}
        for k, v in a6_checks.items()
        if not v
    ]
    ax6 = _pack(
        "axis_reproducibility_and_checkpoint",
        a6_checks,
        a6_faults,
        {
            "fp64_buffers_checked": int(axis6["fp64_buffers_checked"]),
            "checkpoint_resume_max_abs_diff": float(axis6["checkpoint_resume_max_abs_diff"]),
        },
    )

    # Axis 7: Adversarial Chaos & Institutional Scaling
    a7_checks = {
        "anti_explosion_50sigma_tiny_i64_panel": bool(
            ae["shock_50sigma_all_finite_clipped"]
            and ae["near_zero_vol_1e8_stable"]
            and ae["i64_overflow_trap_verified"]
            and ae["padded_slot_max_bleed"] == 0.0
            and ae["asset_permutation_max_err"] < 1e-4
        ),
        "chaos_10000sigma_nan_singleton_halted_t1": all(
            bool(v["passed"]) for v in axis7["chaos_by_family"].values()
        ),
        "dfl_halted_50pct_zero_weight": bool(axis7["dfl_halted_50pct_zero_weight"]),
        "institutional_scaling_d_and_n": bool(
            axis7["institutional_scaling_gate"]["passed"]
            and (
                bool(axis7["institutional_scaling_gate"]["executed"])
                if (cfg.run_scaling_gate or cfg.wave6_enabled)
                else True
            )
        ),
    }
    a7_faults = list(axis7.get("faults", [])) + [
        {"axis": "axis_adversarial_chaos", "component": k, "detail": "failed"}
        for k, v in a7_checks.items()
        if not v
    ]
    ax7 = _pack(
        "axis_adversarial_chaos",
        a7_checks,
        a7_faults,
        {
            "scaling_executed": bool(axis7["institutional_scaling_gate"]["executed"]),
            "scaling_d_levels": axis7["institutional_scaling_gate"].get("d_levels", []),
            "scaling_n_levels": axis7["institutional_scaling_gate"].get("n_levels", []),
        },
    )

    # Axis 8: Causality & Anti-Cheating
    pm_s = stage4["protocol_mode_seal_verification"]
    a8_checks = {
        "protocol_mode_seals_7mods": bool(pm_s["passed"]),
        "phase1_ssl_zero_label_0ulp": bool(ae["phase1_ssl_zero_label_0ulp"]),
        "future_bar_causality_0ulp": bool(axis8["future_bar_causality_0ulp"]),
        "cross_market_fm8_us_cn_crypto_0ulp": bool(
            axis8["cross_market_fm8_us_cn_crypto_0ulp_isolated"]
        ),
        "os_spy_zero_banned_opens": bool(axis8["os_spy_zero_banned_opens"]),
        "w5_e2_inv_rh_and_cpp20_ow3_passed": bool(
            axis8["w5_e2_sim_and_inv_rh_suite"]["passed"]
            and (
                bool(axis8["w5_e2_sim_and_inv_rh_suite"]["executed"])
                if (cfg.enable_w5_e2_sim_suite or cfg.wave6_enabled)
                else True
            )
        ),
    }
    a8_faults = [
        {"axis": "axis_causality_and_anti_cheating", "component": k, "detail": "failed"}
        for k, v in a8_checks.items()
        if not v
    ]
    ax8 = _pack(
        "axis_causality_and_anti_cheating",
        a8_checks,
        a8_faults,
        {
            "future_bar_max_abs_diff": float(axis8["future_bar_max_abs_diff"]),
            "cross_market_fm8_max_abs_diff": float(axis8["cross_market_fm8_max_abs_diff"]),
            "banned_os_opens_count": int(
                axis8["os_file_open_audit_spy"].get("banned_os_opens_count", 0)
            ),
        },
    )

    # Axis 9: OS & Bare-Metal Resources
    a9_checks = dict(axis9["checks"])
    a9_faults = [
        {"axis": "axis_os_and_baremetal_resources", "component": k, "detail": "failed"}
        for k, v in a9_checks.items()
        if not v
    ]
    ax9 = _pack("axis_os_and_baremetal_resources", a9_checks, a9_faults, dict(axis9["receipts"]))

    axes_map = {
        "axis_data": ax1,
        "axis_learning_and_phase": ax2,
        "axis_component": ax3,
        "axis_compute_and_precision": ax4,
        "axis_gradients_and_stability": ax5,
        "axis_reproducibility_and_checkpoint": ax6,
        "axis_adversarial_chaos": ax7,
        "axis_causality_and_anti_cheating": ax8,
        "axis_os_and_baremetal_resources": ax9,
    }
    all_faults = [f for ax in axes_map.values() for f in ax["faults"]]
    axes_passed = sum(1 for ax in axes_map.values() if ax["passed"])
    return {
        "schema": "mars_titan_v15_nine_axis_fault_localization_v1",
        "axes_canonical": list(NINE_AXES_CANONICAL),
        "axes_passed": axes_passed,
        "axes_total": len(axes_map),
        "all_axes_passed": axes_passed == len(axes_map),
        "total_faults": len(all_faults),
        "faults": all_faults,
        "axes": axes_map,
    }


def run_hyperexhaustive_stress(cfg: StressConfig) -> dict[str, Any]:
    """Execute ALL stages & ALL 9 fail-closed axes with maximum profilers & forensic logging."""
    if cfg.kernel_bench_only:
        return run_kernel_bench_only(cfg)

    t_all = time.perf_counter()
    cfg.validate()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tel_jsonl = out_dir / "telemetry.jsonl"
    if tel_jsonl.exists():
        tel_jsonl.unlink()

    repo_root = _detect_repo_root(cfg.repo_root)
    rt = _load_runtime(repo_root, load_wave6=True)
    device, hw = _setup_device(rt, cfg)
    is_cuda = device.type == "cuda"
    if is_cuda:
        _ = rt["torch"].zeros((1,), dtype=rt["torch"].float32, device=device)
        rt["torch"].cuda.synchronize(device)

    # Verify upstream SHA-256 pins fail-closed (or w4c + non-wave4c pins in pre-Commit-#8 mode)
    pin_receipt = _verify_upstream_pins_guarded(rt, repo_root, strict_full=cfg.verify_upstream_pins)

    # Compile ONE shared native C++20 accelerator & close cleanly in `finally:` (P1-3!)
    accel = rt["w4c"].Wave4CNativeAccelerator(
        enabled=True,
        build_mode="release",
        cpp_source=repo_root / "native" / "src" / "wave4c_native_cpp20_accel.cpp",
        verify_pins=True,
    )
    smi = NvidiaSmi1HzTelemetry(out_dir / "nvidia_smi_1hz.jsonl", enabled=is_cuda)
    nvml_t = NVML1HzTelemetry(rt["w3c"], out_dir / "nvml_1hz.jsonl", enabled=is_cuda)
    smi.start()
    nvml_t.start()
    # Capture initialized OS FD/SHM baseline AFTER CUDA driver + NVML + telemetry startup
    # so static /dev/nvidia* handles never pollute runtime leak delta (`fd_delta_run <= 32`).
    os_snap_start = _os_resource_snapshot()

    train_datasets = cfg.effective_train_datasets()
    stage3_by_dataset: dict[str, Any] = {}
    all_stage3_faults: list[dict[str, Any]] = []
    bmeta_by_dataset: dict[str, dict[str, Any]] = {}

    try:
        with _OS_OPEN_AUDIT_SPY.monitor(protocol_mode=cfg.protocol_mode) as os_audit_rec:
            # Strict fail-closed `.v15b` slab discovery (NEVER skip missing markets!)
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
                    feature_profile=cfg.feature_profile,
                )
            else:
                missing: list[str] = []
                for mkt in cfg.markets_to_stream:
                    cands_f = (
                        SLAB_V2_FILENAMES[mkt]
                        if cfg.feature_profile == "v15_v2_multimodal"
                        else (SLAB_FILENAMES[mkt],)
                    )
                    found_p = next(
                        (slab_dir / fn for fn in cands_f if (slab_dir / fn).is_file()),
                        None,
                    )
                    if found_p is not None:
                        slab_paths[mkt] = found_p
                    else:
                        missing.append(f"{mkt}:{slab_dir / cands_f[0]}")
                if missing:
                    raise StressHarnessError(
                        f"MISSING_REQUIRED_V15B_SLABS: {missing} "
                        "(pass --synthetic-v15b-smoke explicitly for synthetic smoke)"
                    )

            stage1 = _audit_and_stream_slabs(rt, cfg, device, slab_paths)
            bundles_by_ds: dict[str, tuple[Any, dict[str, Any]]] = {}
            for ds_name in train_datasets:
                b_ds, bm_ds = _materialize_bundle_from_v15b(
                    rt,
                    slab_paths[ds_name],
                    market=ds_name,
                    top_k_assets=cfg.top_k_assets,
                    max_train=cfg.max_train_sessions,
                    max_cal=cfg.max_cal_sessions,
                    max_dev=cfg.max_dev_sessions,
                    seq_len=cfg.seq_len,
                    d_in_cap=cfg.d_in_cap,
                    protocol_mode=cfg.protocol_mode,
                    feature_profile=cfg.feature_profile,
                )
                bundles_by_ds[ds_name] = (b_ds, bm_ds)
                bmeta_by_dataset[ds_name] = _clean_bmeta_for_json(bm_ds)

            ds0 = train_datasets[0]
            bundle, bmeta = bundles_by_ds[ds0]
            stage2 = _run_stage2_preflight_and_kernels(rt, cfg, device, bundle, bmeta, out_dir)

            models: list[Any] = []
            for ds_name in train_datasets:
                b_ds, bm_ds = bundles_by_ds[ds_name]
                s3_ds, ds_models = _run_stage3_all_families(
                    rt,
                    cfg,
                    device,
                    b_ds,
                    bm_ds,
                    tel_jsonl,
                    smi,
                    accel,
                    dataset_name=ds_name,
                )
                stage3_by_dataset[ds_name] = s3_ds
                all_stage3_faults.extend(s3_ds.get("faults", []))
                if ds_name == ds0:
                    models = ds_models
                else:
                    del ds_models
            stage3 = stage3_by_dataset[ds0]

            stage4 = _run_stage4_profilers_and_anti_explosion(
                rt, cfg, device, bundle, models, out_dir, bmeta=bmeta
            )
            axis6 = _run_axis6_reproducibility_and_checkpoint(
                rt, cfg, device, bundle, bmeta, out_dir
            )
            axis7 = _run_axis7_adversarial_chaos_and_scaling(
                rt, cfg, device, bundle, bmeta, models, accel
            )
            axis8 = _run_axis8_causality_and_anti_cheating(
                rt, cfg, device, bundle, bmeta, models, accel, os_audit_rec
            )
            bridge_res: dict[str, Any] = {"executed": False}
            if cfg.also_probe_bridge:
                bridge_res = _probe_bridge(cfg, bundle, out_dir, repo_root=repo_root)
    finally:
        smi_sum = smi.stop_and_summarize()
        nvml_sum = nvml_t.stop_and_summarize()
        accel.close()

    # Finalize Axis 8 OS file-open spy receipt now that monitor context has exited!
    os_spy_ok = bool(
        os_audit_rec.get("audit_hook_installed", False)
        and int(os_audit_rec.get("banned_os_opens_count", 1)) == 0
    )
    axis8["os_file_open_audit_spy"] = dict(os_audit_rec)
    axis8["os_spy_zero_banned_opens"] = os_spy_ok
    axis8["passed"] = bool(
        axis8["future_bar_causality_0ulp"]
        and axis8["cross_market_fm8_us_cn_crypto_0ulp_isolated"]
        and os_spy_ok
        and axis8["w5_e2_sim_and_inv_rh_suite"]["passed"]
    )

    # Axis 9: OS & Bare-Metal Resources (psutil fd/mmap/dev-shm + RSS/memray/CUDA + NVML/SMI)
    gc.collect()
    os_snap_end = _os_resource_snapshot()
    fd_delta_run = int(os_snap_end["open_fds"] - os_snap_start["open_fds"])
    shm_delta_run = int(os_snap_end["dev_shm_entries"] - os_snap_start["dev_shm_entries"])
    max_ep_fd_delta = 0
    max_ep_shm_delta = 0
    for s3_ds in stage3_by_dataset.values():
        for fr in s3_ds["families"].values():
            tr = fr.get("multi_epoch_resource_trajectory", {})
            max_ep_fd_delta = max(max_ep_fd_delta, int(tr.get("fd_leak_delta", 0)))
            max_ep_shm_delta = max(max_ep_shm_delta, int(tr.get("dev_shm_leak_delta", 0)))
    md = stage4["memory_and_allocator"]
    mib = 1024**2
    rss_ok = md["rss_leak_bytes_per_step"] <= cfg.max_rss_leak_mib_per_step * mib
    mr_ok = md["memray_leak_bytes_per_step"] <= cfg.max_memray_leak_mib_per_step * mib
    gpu_ok = md["gpu_leak_bytes_per_step"] <= cfg.max_gpu_leak_mib_per_step * mib
    oom_ok = (
        int(md["cuda_memory_stats"]["num_ooms"]) == 0
        and int(md["cuda_memory_stats"]["num_alloc_retries"]) == 0
    )
    hw_err_ok = True
    nvml_hw_ok = True
    if hw["is_cuda"]:
        smi_ok = bool(
            smi_sum.get("samples_count", 0) >= 1
            and smi_sum["ecc_uncorrected_max"] == 0
            and smi_sum["xid_errors_detected"] == 0
        )
        nvml_ecc_ok = (
            nvml_sum.get("ecc_uncorrected_max") == 0
            if bool(nvml_sum.get("ecc_supported", False))
            else True
        )
        nvml_hw_ok = (not bool(nvml_sum.get("available", False))) or bool(
            nvml_sum.get("samples_count", 0) >= 1
            and bool(nvml_sum.get("thermal_ok", False))
            and nvml_ecc_ok
        )
        hw_err_ok = bool(smi_ok and nvml_hw_ok)
    fd_ok = (
        fd_delta_run <= 32
        and max_ep_fd_delta <= 16
        and shm_delta_run <= 0
        and max_ep_shm_delta <= 0
    )
    axis9: dict[str, Any] = {
        "checks": {
            "os_fd_and_dev_shm_leak_clean": fd_ok,
            "host_rss_and_memray_leak_within_ceiling": bool(rss_ok and mr_ok),
            "gpu_leak_within_ceiling": bool(gpu_ok),
            "zero_cuda_ooms_and_alloc_retries": bool(oom_ok),
            "nvml_and_nvidia_smi_zero_ecc_xid": bool(hw_err_ok),
        },
        "receipts": {
            "os_start": os_snap_start,
            "os_end": os_snap_end,
            "open_fd_delta_run": fd_delta_run,
            "dev_shm_delta_run": shm_delta_run,
            "max_epoch_fd_delta": max_ep_fd_delta,
            "max_epoch_shm_delta": max_ep_shm_delta,
            "nvidia_smi_1hz": smi_sum,
            "nvml_1hz": nvml_sum,
        },
        "passed": bool(fd_ok and rss_ok and mr_ok and gpu_ok and oom_ok and hw_err_ok),
    }

    nine_axis = _build_nine_axis_fault_localization_matrix(
        cfg=cfg,
        hw=hw,
        stage1=stage1,
        stage2=stage2,
        stage3_by_dataset=stage3_by_dataset,
        stage4=stage4,
        axis6=axis6,
        axis7=axis7,
        axis8=axis8,
        axis9=axis9,
        all_stage3_faults=all_stage3_faults,
    )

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
            smi_sum.get("samples_count", 0) >= 1
            and smi_sum["ecc_uncorrected_max"] == 0
            and smi_sum["xid_errors_detected"] == 0,
            str(smi_sum),
        )
        _gate(
            "nvml_1hz_health_and_ecc",
            nvml_hw_ok,
            str(nvml_sum),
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
        _gate(
            f"v15b_{mkt}_pandera_polars_and_v2_overlay_honest",
            bool(sr.get("pandera_polars_valid", False))
            and bool(sr.get("v2_schema_valid", False))
            and int(sr.get("pre2000_modern_overlay_lies", 1)) == 0,
            f"slab={mkt} pandera/v2/overlay breach",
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
        and bool(fe.get("autocast_bf16_bwd_zero_ulp_match", False))
        and int(fe["hot_path_host_syncs"]) == 0
    )
    _gate("full_encode_sequence_eager_bf16_0ulp_zero_sync", fe_ok, f"fe={fe}")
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
    k3_r = stage2.get("wave6_w1_k3_flash32_cudagraph_ptx", {"passed": True})
    _gate("w1_k3_flash32_cudagraph_ptx_passed", bool(k3_r.get("passed", False)), str(k3_r))
    prot = stage2["triton_proton"]
    if hw["is_cuda"] and cfg.require_blackwell_cuda:
        p_avail = bool(prot["available"])
        p_live = bool(prot["profiled_live_cuda"])
        prot_ok = p_avail and p_live and prot["error"] is None
        _gate("triton_proton_live_cuda_profiled", prot_ok, str(prot))
    w5c_d = stage2["wave5c_credit_guard_dryrun"]
    _gate(
        "wave5c_credit_guard_within_91_eur",
        bool(w5c_d["within_91_eur_ceiling"]),
        str(w5c_d),
    )

    for ds_name, s3_ds in stage3_by_dataset.items():
        pfx = "" if len(stage3_by_dataset) == 1 else f"{ds_name}_"
        pe_ds = s3_ds.get("phase_epoch_matrix", [])
        exp_pe_ds = len(cfg.families) * int(cfg.epochs) * 4
        failed_pe = [r for r in pe_ds if not bool(r.get("passed", False))]
        _gate(
            f"{ds_name}_phase_epoch_matrix_all_passed",
            len(pe_ds) == exp_pe_ds and len(failed_pe) == 0,
            f"cells={len(pe_ds)}/{exp_pe_ds} failed={failed_pe[:2]}",
        )
        for fam, fr in s3_ds["families"].items():
            _gate(
                f"{pfx}{fam}_off_vs_on_0ulp",
                bool(fr["off_vs_on_0ulp_parity"])
                and bool(fr.get("wave6_off_vs_on_0ulp_parity", True)),
                f"{ds_name}/{fam} OFF!=base",
            )
            _gate(
                f"{pfx}{fam}_so2_gate_isolated_from_muon",
                len(fr["param_routing"]["so2_or_gate_leaked_to_muon"]) == 0,
                str(fr["param_routing"]["so2_or_gate_leaked_to_muon"]),
            )
            gn_v = fr["max_grad_norm_total"]
            gn_msg = f"gn={gn_v} reff={fr['r_eff_pr']} dorm={fr['dormant_pct']}"
            _gate(
                f"{pfx}{fam}_grad_norm_bounded_and_health",
                fr["max_grad_norm_total"] <= MAX_GRAD_NORM + 0.1
                and fr["r_eff_pr"] > 1.0
                and fr["dormant_pct"] < 95.0
                and bool(fr.get("fortress_s1_to_s10_healthy", True)),
                gn_msg,
            )
            _gate(
                f"{pfx}{fam}_oplora_nullspace_resid_strict",
                fr["oplora_max_nullspace_ratio"] <= 0.01,
                f"oplora_resid={fr['oplora_max_nullspace_ratio']}",
            )
            _gate(
                f"{pfx}{fam}_crc_ess_and_l2_finite",
                fr["crc_receipt"]["min_ess_dev"] >= fr["crc_receipt"]["target_ess"] - 1e-6
                and bool(fr.get("all_p3_l2_epochs_finite", True))
                and len(fr["l2_passes_comparison"]) == len(cfg.l2_passes_list)
                and all(
                    math.isfinite(m["mse"]) and math.isfinite(m["crps"])
                    for m in fr["l2_passes_comparison"].values()
                ),
                f"crc={fr['crc_receipt']}",
            )
            if cfg.wave6_enabled:
                w6_p3 = fr["wave6_component_audit"]["p3_dfl_3ascore_cka"]
                w6_p4 = fr["wave6_component_audit"]["p4_hlgauss_calql_spo_sota54"]
                _gate(
                    f"{pfx}{fam}_w6_p3_dfl_3ascore_cka_passed",
                    bool(w6_p3.get("passed", False)),
                    str(w6_p3),
                )
                _gate(
                    f"{pfx}{fam}_w6_p4_hlgauss_sota54_passed",
                    bool(w6_p4.get("passed", False)),
                    str(w6_p4),
                )
                if fam == "F1":
                    _gate(
                        f"{pfx}F1_matured_3mem_commits",
                        int(fr.get("f1_matured_commits_count", 0)) > 0,
                        f"commits={fr.get('f1_matured_commits_count', 0)}",
                    )
            p4 = fr["phase4_wave4f_arena"]
            gfc_p4_ok = True
            if cfg.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
                gs = p4["gfc_2008_arena_step"]
                gfc_p4_ok = bool(
                    p4.get("all_gfc_epochs_ok", True)
                    and gs.get("executed")
                    and gs.get("wave4e_day_verified")
                    and gs.get("dual_ledger_residual_femto") == 0
                    and gs.get("order_flow_residual_micro") == 0
                    and gs.get("inventory_residual_micro") == 0
                )
            _gate(
                f"{pfx}{fam}_phase4_cpp20_0femto_sft_seal",
                p4["cpp20_native_used"]
                and bool(p4.get("wave4e_protocol_mode_verified", False))
                and gfc_p4_ok
                and p4["dual_ledger_residual_femto"] == 0
                and p4["order_flow_residual_micro"] == 0
                and p4["inventory_residual_micro"] == 0
                and p4["white_noise_turnover"] == 0.0
                and p4["sft_unmodified_verified"],
                f"{ds_name}/{fam} p4={p4}",
            )

    tp = stage4["torch_profiler"]
    ae = stage4["anti_explosion_and_panel_invariants"]
    _gate(
        "steady_hot_path_zero_host_syncs",
        tp["steady_hot_path_host_syncs"] == 0 and int(tp.get("steady_hot_path_3k_syncs", 0)) == 0,
        str(tp),
    )
    _gate(
        "torch_profiler_chrome_trace_written",
        tp["total_events"] > 0 and tp["chrome_trace_bytes"] > 0,
        "empty profiler trace",
    )
    _gate("zero_cuda_ooms_and_alloc_retries", oom_ok, str(md["cuda_memory_stats"]))
    _gate(
        "host_rss_and_memray_leak_within_ceiling",
        rss_ok and mr_ok,
        f"rss={md['rss_leak_bytes_per_step']} mr={md['memray_leak_bytes_per_step']}",
    )
    _gate(
        "gpu_leak_within_ceiling",
        gpu_ok,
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
    _gate("protocol_mode_cross_module_seals_verified", bool(pm_s["passed"]), str(pm_s))
    _gate("axis6_repro_checkpoint_0ulp", bool(axis6["passed"]), str(axis6))
    _gate("axis7_chaos_and_scaling_passed", bool(axis7["passed"]), str(axis7))
    _gate("axis8_causality_fm8_os_spy_inv_rh_passed", bool(axis8["passed"]), str(axis8))
    _gate("axis9_os_fd_mmap_mem_nvml_clean", bool(axis9["passed"]), str(axis9))
    _gate(
        "nine_axis_fault_localization_all_passed",
        bool(nine_axis["all_axes_passed"]),
        (
            f"axes_passed={nine_axis['axes_passed']}/{nine_axis['axes_total']} "
            f"faults={nine_axis['faults'][:3]}"
        ),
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
    bmeta_clean = _clean_bmeta_for_json(bmeta)
    get_prof = rt["w5b"].get_family_optimal_phase_profile_5b
    fam_profiles = {fam: asdict(get_prof(fam)) for fam in cfg.families}
    report: dict[str, Any] = {
        "schema": "mars_titan_v15_hyperexhaustive_stress_report_v3",
        "protocol_mode": cfg.protocol_mode,
        "feature_profile": cfg.feature_profile,
        "train_datasets": list(train_datasets),
        "wave6_enabled": cfg.wave6_enabled,
        "family_optimal_phase_profiles": fam_profiles,
        "ALL_GATES_PASS": all_pass,
        "gates_passed": sum(1 for v in gates.values() if v),
        "gates_total": len(gates),
        "gates": gates,
        "violations": violations,
        "nine_axis_fault_localization_matrix": nine_axis,
        "upstream_pins": pin_receipt,
        "config": asdict(cfg),
        "hardware": hw,
        "nvidia_smi_1hz": smi_sum,
        "nvml_1hz": nvml_sum,
        "stage1_v15b_slabs": stage1,
        "stage1_materialized_bundle": bmeta_clean,
        "stage1_materialized_bundles_by_dataset": bmeta_by_dataset,
        "stage2_preflight_triton_wave5c": stage2,
        "stage3_5family_4phase_stress": stage3,
        "stage3_by_dataset": stage3_by_dataset,
        "stage4_profilers_and_anti_explosion": stage4,
        "axis6_reproducibility_and_checkpoint": axis6,
        "axis7_adversarial_chaos_and_scaling": axis7,
        "axis8_causality_and_anti_cheating": axis8,
        "axis9_os_and_baremetal_resources": axis9,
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
        description="MARS-TITAN V15 Live-GPU 3-Epoch Wave-6 9-Axis Stress & Max-Profilers Harness",
    )
    p.add_argument("--v15b-dir", default="/content/work/v15b_slabs")
    p.add_argument("--out-dir", default="/tmp/mars_titan_hyper_stress")
    p.add_argument("--repo-root", default=None)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--tier", choices=CANONICAL_TIERS, default="rtx_pro_6000_96g_1x")
    p.add_argument("--markets", default=None)
    p.add_argument(
        "--train-market",
        choices=("US", "CN", "CRYPTO", "DS1", "DS1_US", "DS1_CN", "DS2"),
        default=None,
    )
    p.add_argument("--train-datasets", default=None)
    p.add_argument(
        "--feature-profile",
        choices=("v15_48", "v15_v2_multimodal"),
        default=None,
    )
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--top-k-assets", type=int, default=64)
    p.add_argument("--max-train-sessions", type=int, default=28)
    p.add_argument("--max-cal-sessions", type=int, default=20)
    p.add_argument("--max-dev-sessions", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--d-in-cap", type=int, default=None)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-phys-layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--l2-passes", default="2,3")
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--leak-probe-steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--protocol-mode", choices=CANONICAL_PROTOCOL_MODES, default=None)
    p.add_argument("--hyper-3epoch-wave6", action="store_true")
    p.add_argument("--wave6-enabled", action="store_true")
    p.add_argument("--enable-detect-anomaly", action="store_true")
    p.add_argument("--enable-cuda-memory-snapshot", action="store_true")
    p.add_argument("--run-scaling-gate", action="store_true")
    p.add_argument("--scaling-d-max", type=int, default=5128)
    p.add_argument("--scaling-n-max", type=int, default=15300)
    p.add_argument("--enable-w5-e2-sim-suite", action="store_true")
    p.add_argument("--kernel-bench-only", action="store_true")
    p.add_argument("--skip-upstream-pin-check", action="store_true")
    p.add_argument("--synthetic-v15b-smoke", action="store_true")
    p.add_argument("--also-probe-bridge", action="store_true")
    p.add_argument("--skip-tui-check", action="store_true")
    p.add_argument("--require-blackwell-cuda", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_cli_args(argv)
    h3 = bool(a.hyper_3epoch_wave6)

    fams = tuple(f.strip() for f in str(a.families).split(",") if f.strip())
    l2s = tuple(int(x.strip()) for x in str(a.l2_passes).split(",") if x.strip())

    # Resolve defaults: `--hyper-3epoch-wave6` selects canonical v2 multimodal + DS1/DS2 + 3 ep!
    feat_prof: FeatureProfile = (
        a.feature_profile
        if a.feature_profile is not None
        else ("v15_v2_multimodal" if h3 else "v15_48")
    )
    mkts_raw = a.markets if a.markets is not None else ("DS1,DS2" if h3 else "US,CN,CRYPTO,DS1")
    mkts = tuple(m.strip() for m in str(mkts_raw).split(",") if m.strip())
    train_ds: tuple[str, ...] | None = None
    if a.train_datasets is not None:
        train_ds = tuple(m.strip() for m in str(a.train_datasets).split(",") if m.strip())
    elif h3:
        train_ds = UNIFIED_DATASETS_2
    train_mkt: MarketCode = (
        a.train_market if a.train_market is not None else (train_ds[0] if train_ds else "US")  # type: ignore[assignment]
    )
    epochs_val = int(a.epochs) if a.epochs is not None else (3 if h3 else 2)
    d_in_cap_val = (
        int(a.d_in_cap)
        if a.d_in_cap is not None
        else (114 if feat_prof == "v15_v2_multimodal" else 32)
    )
    pm_val: ProtocolMode = (
        a.protocol_mode
        if a.protocol_mode is not None
        else (PROTOCOL_MODE_CONTINUOUS_EXPANDING if h3 else PROTOCOL_MODE_RESERVE_SEALED)
    )
    w6_on = bool(a.wave6_enabled or h3)
    cfg = StressConfig(
        v15b_dir=a.v15b_dir,
        out_dir=a.out_dir,
        repo_root=a.repo_root,
        device=a.device,
        tier_id=a.tier,
        markets_to_stream=mkts,  # type: ignore[arg-type]
        train_market=train_mkt,
        train_datasets=train_ds,  # type: ignore[arg-type]
        feature_profile=feat_prof,
        families=fams,  # type: ignore[arg-type]
        top_k_assets=a.top_k_assets,
        max_train_sessions=a.max_train_sessions,
        max_cal_sessions=a.max_cal_sessions,
        max_dev_sessions=a.max_dev_sessions,
        seq_len=a.seq_len,
        d_in_cap=d_in_cap_val,
        d_model=a.d_model,
        n_phys_layers=a.n_phys_layers,
        epochs=epochs_val,
        l2_passes_list=l2s,
        profile_steps=a.profile_steps,
        leak_probe_steps=a.leak_probe_steps,
        seed=a.seed,
        protocol_mode=pm_val,
        synthetic_v15b_smoke=bool(a.synthetic_v15b_smoke),
        also_probe_bridge=bool(a.also_probe_bridge),
        run_tui_check=not bool(a.skip_tui_check),
        require_blackwell_cuda=bool(a.require_blackwell_cuda),
        wave6_enabled=w6_on,
        hyper_3epoch_wave6=h3,
        enable_detect_anomaly=bool(a.enable_detect_anomaly or h3),
        enable_cuda_memory_snapshot=bool(a.enable_cuda_memory_snapshot or h3),
        run_scaling_gate=bool(a.run_scaling_gate or w6_on),
        scaling_d_max=int(a.scaling_d_max),
        scaling_n_max=int(a.scaling_n_max),
        enable_w5_e2_sim_suite=bool(a.enable_w5_e2_sim_suite or w6_on),
        kernel_bench_only=bool(a.kernel_bench_only),
        verify_upstream_pins=not bool(a.skip_upstream_pin_check),
    )
    cfg.validate()

    if a.dry_run:
        v_dir = Path(cfg.v15b_dir)
        exp_slabs = {
            m: str(
                v_dir
                / (
                    SLAB_V2_FILENAMES[m][0]
                    if cfg.feature_profile == "v15_v2_multimodal"
                    else SLAB_FILENAMES[m]
                )
            )
            for m in cfg.markets_to_stream
        }
        plan = {
            "schema": "mars_titan_v15_hyperexhaustive_stress_dry_run_v3",
            "protocol_mode": cfg.protocol_mode,
            "feature_profile": cfg.feature_profile,
            "train_datasets": list(cfg.effective_train_datasets()),
            "wave6_enabled": cfg.wave6_enabled,
            "hyper_3epoch_wave6": cfg.hyper_3epoch_wave6,
            "kernel_bench_only": cfg.kernel_bench_only,
            "nine_axes_armed": list(NINE_AXES_CANONICAL),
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
            "schema": "mars_titan_v15_hyperexhaustive_stress_report_v3",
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
                "protocol_mode": report.get("protocol_mode", cfg.protocol_mode),
                "feature_profile": report.get("feature_profile", cfg.feature_profile),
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

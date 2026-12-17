"""Shared pieces of the V13 rivals: 2024 seal, strict FP32, rank IC, atomic files, telemetry."""

from __future__ import annotations

import contextlib
import json
import math
import os
import resource
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

PRE_2024_EPOCH_DAY = 19723  # 2024-01-01 as days since 1970-01-01: every session must be earlier
SEALED_NAME = "holdout_2024"
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "cal", "eval")
# Normal quantiles the reference evaluation uses when a model has no quantile head.
Z9_FALLBACK: tuple[float, ...] = (-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33)
PRECISION_TAG = "fp32_strict"

Clock = Callable[[], float]


class SealViolationError(RuntimeError):
    """A date on or after 2024-01-01 reached a computation: the run stops."""


def refuse_sealed_paths(*paths: Any) -> None:
    """Fail closed when any path (or symlink target) matches a sealed Mode B / raw harvest token."""
    from mars_titan.data.crypto_context_v13 import SEALED_MODE_B_PATH_TOKENS

    for raw in paths:
        if raw is None:
            continue
        p = Path(str(raw))
        candidates = (str(p),)
        try:
            resolved = str(p.resolve(strict=False))
            if resolved != candidates[0]:
                candidates = (candidates[0], resolved)
        except OSError:
            pass
        for cand in candidates:
            low = cand.lower().replace("\\", "/")
            for tok in SEALED_MODE_B_PATH_TOKENS:
                if tok in low:
                    raise SealViolationError(
                        f"the path {str(raw)!r} matches sealed Mode B token {tok!r}: refused"
                    )


def assert_days_sealed(days: Any, *, where: str) -> None:
    arr = np.asarray(days, dtype=np.int64).reshape(-1)
    if arr.size and int(arr.max()) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(
            f"SEAL VIOLATION in {where}: day_int={int(arr.max())} >= {PRE_2024_EPOCH_DAY}"
        )


# ---------------------------------------------------------------------------
# Strict FP32
# ---------------------------------------------------------------------------


def strict_fp32_flags() -> dict[str, Any]:
    return dict(
        allow_tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        allow_tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        float32_matmul_precision=str(torch.get_float32_matmul_precision()),
        default_dtype=str(torch.get_default_dtype()),
        autocast_cpu=bool(torch.is_autocast_enabled("cpu")),
    )


def enforce_strict_fp32(device: torch.device, *, hardware: str = "dgx_gb10") -> dict[str, Any]:
    """Same strict FP32 runtime as our campaign worker; fails closed if TF32 stays enabled."""
    from mars_titan.ops.blackwell_fp32_profile import (
        apply_blackwell_fp32_profile,
        build_blackwell_profile,
    )

    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    profile = build_blackwell_profile(
        "cpu" if device.type == "cpu" else hardware, precision="fp32_strict"
    )
    apply_blackwell_fp32_profile(profile, device=device)
    flags = strict_fp32_flags()
    if (
        flags["allow_tf32_matmul"]
        or flags["allow_tf32_cudnn"]
        or flags["float32_matmul_precision"] != "highest"
        or flags["default_dtype"] != "torch.float32"
    ):
        raise RuntimeError(f"strict FP32 violated after applying the profile: {flags}")
    return flags


def assert_fp32_module(module: torch.nn.Module, *, name: str = "model") -> None:
    """Every floating parameter and buffer must be float32."""
    for kind, items in (
        ("parameter", module.named_parameters()),
        ("buffer", module.named_buffers()),
    ):
        for key, tensor in items:
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise RuntimeError(f"FP32 VIOLATION: {name} {kind} {key} is {tensor.dtype}")


def assert_no_autocast(device: torch.device) -> None:
    if torch.is_autocast_enabled(device.type):
        raise RuntimeError("strict FP32 violated: autocast is enabled")


def count_parameters(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def seed_everything(seed: int) -> None:
    import random

    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))


def rng_snapshot(device: torch.device) -> dict[str, Any]:
    """State of the PyTorch generators (CPU, and the device when it is a GPU)."""
    state: dict[str, Any] = dict(cpu=torch.get_rng_state())
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def rng_restore(state: Mapping[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


# ---------------------------------------------------------------------------
# Validation metric: mean per-session Spearman rank IC
# ---------------------------------------------------------------------------


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Mid-ranks (ties share their average rank), so the IC does not depend on row order."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = v.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    change = np.empty(n + 1, dtype=bool)
    change[0] = change[-1] = True
    change[1:-1] = sv[1:] != sv[:-1]
    idx = np.nonzero(change)[0]
    mid = 0.5 * (idx[:-1] + idx[1:] - 1).astype(np.float64)
    out = np.empty(n, dtype=np.float64)
    out[order] = np.repeat(mid, np.diff(idx))
    return out


def rank_ic(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Spearman correlation of one session; NaN when fewer than 3 usable rows."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    ok = np.isfinite(p) & np.isfinite(y)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool).reshape(-1)
    if int(ok.sum()) < 3:
        return float("nan")
    p, y = p[ok], y[ok]
    if float(np.std(p)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    rp, ry = average_ranks(p), average_ranks(y)
    rp -= rp.mean()
    ry -= ry.mean()
    den = math.sqrt(float(np.dot(rp, rp)) * float(np.dot(ry, ry)))
    return float(np.dot(rp, ry) / den) if den > 1e-12 else 0.0


def summarize_ics(ics: Sequence[float]) -> dict[str, Any]:
    """Mean, dispersion and count of the finite per-session ICs."""
    arr = np.asarray([x for x in ics if math.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return dict(ic=float("nan"), ic_std=float("nan"), icir=float("nan"), sessions=0)
    sd = float(arr.std()) if arr.size > 1 else float("nan")
    icir = float(arr.mean() / sd) if arr.size > 1 and sd > 1e-12 else float("nan")
    return dict(ic=float(arr.mean()), ic_std=sd, icir=icir, sessions=int(arr.size))


# ---------------------------------------------------------------------------
# Atomic files and JSONL telemetry
# ---------------------------------------------------------------------------


def _fsync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path: Path, writer: Callable[[Any], None], *, mode: str = "wb") -> None:
    """Write to a sibling temporary file, fsync and rename: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, mode) as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
    _fsync_dir(path.parent)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(json_safe(payload), indent=1, sort_keys=True, default=str)
    atomic_write(Path(path), lambda fh: fh.write(text), mode="w")


def read_json(path: Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class JsonlTelemetry:
    """Append-only JSON lines, flushed and synced record by record."""

    def __init__(self, path: Path, *, base: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._base = dict(base or {})

    def write(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = dict(self._base, ts=time.time(), kind=kind, **fields)
        line = json.dumps(json_safe(record), sort_keys=True, default=str) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return record


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def memory_snapshot(device: torch.device | None = None) -> dict[str, float]:
    """Resident memory now and at its peak (GB), plus CUDA allocations when on GPU."""
    out: dict[str, float] = {}
    with contextlib.suppress(OSError, ValueError):
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        out["rss_gb"] = pages * os.sysconf("SC_PAGE_SIZE") / 1e9
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    if device is not None and device.type == "cuda":
        out["cuda_alloc_gb"] = torch.cuda.memory_allocated(device) / 1e9
        out["cuda_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    return out

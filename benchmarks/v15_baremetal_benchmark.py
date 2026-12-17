"""V15 Tier A Bare-Metal Performance, Precision & Static QA Benchmark Harness.

CPU-only reproducible benchmark suite (`CUDA_VISIBLE_DEVICES=""`, strict IEEE FP32/FP64)
measuring real wall-clock latency (`perf_counter_ns`), memory (`tracemalloc`, `ru_maxrss`,
`/proc/self/status` `VmHWM`), exact numerical accuracy, literal 0-bit C++20 <-> Python
SHA-256 parity, and zero-stub static code quality across ALL V15 Tier A subsystems:

1. C++20 `libv15_world_sim_core.so` vs Python exact mirror across `N in {64, 512, 2048, 10370}`
2. Exhaustive `exp_neg_q32` 100,000-point stratified precision sweep (`max_ulp <= 1`, `Mops/sec`)
3. `CrossAssetAttention` patched tiled path at `N = 10,370` + `N <= 2048` `0.00e+00` regression
4. `T-SSA` & `CS-SSA` latency, memory (`N=10,370` standalone RSS), and `<= 1e-6` FP64 parity
5. `CausalDerivedIndices` FP64 on real read-only `dataset_v14_complete`/`v15_clean_data_layer`
   + `StatCertificationEngineV15` (`DSR-EO`, `SPA`, `RC`, `StepM`, `WWZ26`, `FZ0`) + `Fredholm` KKT
6. `intraday_1m_rescue` strictly causal FP64 `1m` extractor throughput (`1m bars/sec`)
7. `MultiScaleContextRouter` (12 horizons, Hawkes `O(T)`) & `ZeroNoisePurifier` (`RMT`/`FFD`)

Emits `/tmp/v15_tier_a_bench.json` AND `reports/v15_tier_a_benchmark_and_qa_report.md`.
"""

from __future__ import annotations

import argparse
import ast
import ctypes as ct
import gc
import hashlib
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.v15.contracts.paths import resolve_sublayer_root  # noqa: E402

V15_SRC_DIR = REPO_ROOT / "src" / "mars_titan" / "v15"
NATIVE_INCLUDE_DIR = REPO_ROOT / "native" / "include"
NATIVE_EXACT_HPP = NATIVE_INCLUDE_DIR / "v15_exact_math.hpp"
NATIVE_CORE_CPP = REPO_ROOT / "native" / "src" / "v15_world_sim_core.cpp"
NATIVE_TEST_CPP = REPO_ROOT / "native" / "tests" / "test_v15_world_sim_core.cpp"
TIER_A_PYTHON_RELPATHS: tuple[str, ...] = (
    "__init__.py",
    "contracts/__init__.py",
    "contracts/asset_uid.py",
    "contracts/corporate_actions.py",
    "contracts/fredholm_kkt.py",
    "contracts/horizon_labels.py",
    "contracts/indifference.py",
    "contracts/mt15_tlv.py",
    "contracts/types.py",
    "data_pipeline/__init__.py",
    "data_pipeline/causal_derived_indices.py",
    "data_pipeline/causal_intraday_prefix.py",
    "data_pipeline/eastmoney_allowlist.py",
    "data_pipeline/full_dataset_streaming_auditor.py",
    "data_pipeline/intraday_1m_rescue.py",
    "data_pipeline/multiscale_phd_context.py",
    "data_pipeline/public_harvesters.py",
    "data_pipeline/quantmind_causal_v15.py",
    "data_pipeline/zero_noise_purifier.py",
    "families/__init__.py",
    "families/adapter_registry.py",
    "families/dataset_era_adapter.py",
    "families/dual_ssa_bridge.py",
    "families/unified_horizon_head.py",
    "kernels/__init__.py",
    "kernels/exact_numerics.py",
    "kernels/ssa_cross_sectional.py",
    "kernels/ssa_temporal.py",
    "rl_worlds/__init__.py",
    "rl_worlds/cheater_mutation_suite.py",
    "rl_worlds/exact_math_py.py",
    "rl_worlds/exchange_laws.py",
    "rl_worlds/world_stepper_v3.py",
    "stats/__init__.py",
    "stats/certification_v15.py",
    "stats/purged_scaler_v15.py",
    "stats/selective_conformal.py",
)
TIER_A_NATIVE_CPP_FILES: tuple[Path, ...] = (
    NATIVE_EXACT_HPP,
    NATIVE_CORE_CPP,
    NATIVE_TEST_CPP,
)
NATIVE_BUILD_DIR = Path("/tmp/v15_native_build")
DEFAULT_JSON_OUT = Path("/tmp/v15_tier_a_bench.json")
DEFAULT_REPORT_OUT = REPO_ROOT / "reports" / "v15_tier_a_benchmark_and_qa_report.md"
DATASET_V14_DIR = resolve_sublayer_root("dataset_v14_complete")
V15_CLEAN_DATA_DIR = resolve_sublayer_root("v15_clean_data_layer")

LN2_Q32 = 0xB17217F8
EXP_NEG_Q32_GOLDEN_VECTORS: tuple[tuple[int, int, str], ...] = (
    (0x40000000, 0x0C75F7CF6, "0.25"),
    (0x80000000, 0x09B4597E4, "0.50"),
    (0xB17217F8, 0x080000000, "ln(2)"),
    (0x100000000, 0x05E2D58D9, "1.00"),
    (0x280000000, 0x0150385C1, "2.50"),
    (0x1700000000, 0x000000000, "23.00"),
)

BANNED_MARKER_RE = re.compile(
    r"\b(TODO|FIXME|placeholder|dummy)\b",
    re.IGNORECASE,
)
CPP_STUB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("banned_marker", BANNED_MARKER_RE),
    ("not_implemented", re.compile(r"not[\s_]+implemented", re.IGNORECASE)),
)
CPP_LOW_PREC_RE = re.compile(r"\b(__fp16|_Float16|float16_t|bfloat16_t|__bf16|__nv_bfloat16)\b")
LOW_PREC_DTYPE_ATTRS = frozenset(
    {
        "float16",
        "half",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    }
)


@dataclass(frozen=True)
class StaticAuditViolation:
    """Single static zero-stub, zero-arch, or #1934 precision finding."""

    file: str
    line: int
    kind: str
    detail: str


@dataclass(frozen=True)
class StaticAuditSummary:
    """Aggregate result of Tier A static zero-stub, zero-arch, and #1934 precision audit."""

    python_files_scanned: int
    cpp_files_scanned: int
    total_lines_scanned: int
    violations: list[StaticAuditViolation]
    arch_import_violations: list[StaticAuditViolation]
    precision_policy_violations: list[StaticAuditViolation]

    @property
    def passed(self) -> bool:
        return (
            len(self.violations) == 0
            and len(self.arch_import_violations) == 0
            and len(self.precision_policy_violations) == 0
        )


def configure_cpu_strict_fp32() -> dict[str, Any]:
    """Enforce CPU-only strict IEEE FP32/FP64 execution and return host metadata."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    omp_threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    torch.set_num_threads(omp_threads)
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    git_sha = "unknown"
    git_branch = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hostname": platform.node(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": omp_threads,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "git_branch": git_branch,
        "git_sha": git_sha,
    }


def read_proc_memory_mib() -> dict[str, float]:
    """Read current VmRSS, VmHWM (peak RSS), and ru_maxrss in MiB on Linux."""
    vm_rss_kib = 0.0
    vm_hwm_kib = 0.0
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                vm_rss_kib = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                vm_hwm_kib = float(line.split()[1])
    ru_maxrss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "vm_rss_mib": vm_rss_kib / 1024.0,
        "vm_hwm_mib": vm_hwm_kib / 1024.0,
        "ru_maxrss_mib": ru_maxrss_kib / 1024.0,
    }


def measure_wall_and_memory(
    fn: Any,
    *,
    warmup: int = 2,
    repeats: int = 5,
) -> tuple[Any, dict[str, float]]:
    """Run warmup iterations then measure exact perf_counter_ns and memory."""
    last_out = None
    for _ in range(warmup):
        last_out = fn()
    gc.collect()
    rss_before = read_proc_memory_mib()
    tracemalloc.start()
    times_ns: list[int] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        last_out = fn()
        t1 = time.perf_counter_ns()
        times_ns.append(t1 - t0)
    _, tm_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = read_proc_memory_mib()

    times_ms = np.asarray(times_ns, dtype=np.float64) / 1e6
    return last_out, {
        "repeats": float(repeats),
        "min_ms": float(np.min(times_ms)),
        "median_ms": float(np.median(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "max_ms": float(np.max(times_ms)),
        "tracemalloc_peak_mib": float(tm_peak_bytes) / (1024.0 * 1024.0),
        "rss_before_mib": rss_before["vm_rss_mib"],
        "rss_after_mib": rss_after["vm_rss_mib"],
        "rss_delta_mib": max(0.0, rss_after["vm_rss_mib"] - rss_before["vm_rss_mib"]),
        "vm_hwm_mib": rss_after["vm_hwm_mib"],
        "ru_maxrss_mib": rss_after["ru_maxrss_mib"],
    }


def run_isolated_subbench(tag: str) -> dict[str, Any]:
    """Run a high-memory benchmark in a clean subprocess for exact standalone Peak RSS."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--isolated", tag],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Static Zero-Stub / Zero-Shortcut & Zero-arch Audit Scanner
# ---------------------------------------------------------------------------


def _is_protocol_or_abc(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in {"Protocol", "ABC"}:
            return True
        if isinstance(base, ast.Attribute) and base.attr in {"Protocol", "ABC"}:
            return True
    return False


def _has_abstract_or_overload_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in {"abstractmethod", "overload"}:
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in {"abstractmethod", "overload"}:
            return True
    return False


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_empty_stub_body(body: list[ast.stmt]) -> bool:
    executable = [s for s in body if not _is_docstring_stmt(s)]
    if not executable:
        return True
    if len(executable) == 1:
        only = executable[0]
        if isinstance(only, ast.Pass):
            return True
        if (
            isinstance(only, ast.Expr)
            and isinstance(only.value, ast.Constant)
            and only.value.value is Ellipsis
        ):
            return True
    return False


def _is_low_prec_dtype_expr(node: ast.expr) -> str | None:
    """Return dtype name if AST expression references a forbidden low-precision dtype (#1934)."""
    if isinstance(node, ast.Attribute) and node.attr in LOW_PREC_DTYPE_ATTRS:
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        low = node.value.lower().strip()
        if low in {"float16", "fp16", "half", "bfloat16", "bf16", "fp8", "float8"}:
            return low
    return None


def _audit_precision_policy_ast(tree: ast.AST, rel: str) -> list[StaticAuditViolation]:
    """Audit Python AST for #1934 pure FP32/FP64 policy (zero BF16/FP16/FP8/TF32/autocast)."""
    findings: list[StaticAuditViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            attr_name = fn.attr if isinstance(fn, ast.Attribute) else ""
            id_name = fn.id if isinstance(fn, ast.Name) else ""
            callee = attr_name or id_name

            if callee == "autocast":
                findings.append(
                    StaticAuditViolation(
                        file=rel,
                        line=node.lineno,
                        kind="precision_autocast_forbidden",
                        detail="Forbidden autocast() violates #1934 pure FP32/FP64 policy",
                    )
                )
            elif attr_name in {"half", "bfloat16"} and not node.args and not node.keywords:
                findings.append(
                    StaticAuditViolation(
                        file=rel,
                        line=node.lineno,
                        kind="precision_downcast_method",
                        detail=f"Forbidden .{attr_name}() downcast violates #1934 FP32/FP64 policy",
                    )
                )
            elif callee == "set_float32_matmul_precision":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value != "highest"
                ):
                    bad_prec = node.args[0].value
                    findings.append(
                        StaticAuditViolation(
                            file=rel,
                            line=node.lineno,
                            kind="precision_tf32_matmul",
                            detail=f"set_float32_matmul_precision({bad_prec!r}) != 'highest'",
                        )
                    )

            for kw in node.keywords:
                if kw.arg == "dtype":
                    bad = _is_low_prec_dtype_expr(kw.value)
                    if bad is not None:
                        findings.append(
                            StaticAuditViolation(
                                file=rel,
                                line=node.lineno,
                                kind="precision_low_dtype_kwarg",
                                detail=f"Forbidden dtype={bad} in call violates #1934 policy",
                            )
                        )
            if attr_name in {"to", "type"}:
                for arg in node.args:
                    bad = _is_low_prec_dtype_expr(arg)
                    if bad is not None:
                        findings.append(
                            StaticAuditViolation(
                                file=rel,
                                line=node.lineno,
                                kind="precision_low_dtype_cast",
                                detail=f"Forbidden .{attr_name}({bad}) violates #1934 policy",
                            )
                        )

        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "allow_tf32":
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        findings.append(
                            StaticAuditViolation(
                                file=rel,
                                line=node.lineno,
                                kind="precision_allow_tf32_true",
                                detail="Setting allow_tf32 = True violates #1934 pure FP32 policy",
                            )
                        )
    return findings


def run_static_zero_stub_audit(
    v15_root: Path = V15_SRC_DIR,
    cpp_files: tuple[Path, ...] = TIER_A_NATIVE_CPP_FILES,
    *,
    include_tier_b: bool = False,
) -> StaticAuditSummary:
    """Scan Tier A V15 Python & C++20 sources for stubs, arch imports, and #1934 policy."""
    violations: list[StaticAuditViolation] = []
    arch_violations: list[StaticAuditViolation] = []
    precision_violations: list[StaticAuditViolation] = []
    if include_tier_b:
        py_files = sorted(v15_root.rglob("*.py")) if v15_root.exists() else []
    else:
        py_files = [v15_root / rel_p for rel_p in TIER_A_PYTHON_RELPATHS]
    total_lines = 0

    for py_path in py_files:
        if not py_path.exists():
            violations.append(
                StaticAuditViolation(
                    file=str(py_path.relative_to(REPO_ROOT)),
                    line=1,
                    kind="missing_python_file",
                    detail="Required Tier A V15 Python module is missing",
                )
            )
            continue
        rel = str(py_path.relative_to(REPO_ROOT))
        src = py_path.read_text(encoding="utf-8")
        lines = src.splitlines()
        total_lines += len(lines)

        for lineno, line in enumerate(lines, start=1):
            match = BANNED_MARKER_RE.search(line)
            if match:
                violations.append(
                    StaticAuditViolation(
                        file=rel,
                        line=lineno,
                        kind="banned_marker",
                        detail=f"Matched banned marker '{match.group(0)}' in line: {line.strip()}",
                    )
                )

        tree = ast.parse(src, filename=rel)
        precision_violations.extend(_audit_precision_policy_ast(tree, rel))
        parent_class: dict[ast.AST, ast.ClassDef] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    parent_class[child] = node

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "arch" or alias.name.startswith("arch."):
                        arch_violations.append(
                            StaticAuditViolation(
                                file=rel,
                                line=node.lineno,
                                kind="banned_arch_import",
                                detail=f"Forbidden import '{alias.name}'",
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "arch" or mod.startswith("arch."):
                    arch_violations.append(
                        StaticAuditViolation(
                            file=rel,
                            line=node.lineno,
                            kind="banned_arch_import",
                            detail=f"Forbidden from-import '{mod}'",
                        )
                    )

            if isinstance(node, ast.Raise) and node.exc is not None:
                exc_name = ""
                if isinstance(node.exc, ast.Name):
                    exc_name = node.exc.id
                elif isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                    exc_name = node.exc.func.id
                if exc_name == "NotImplementedError":
                    violations.append(
                        StaticAuditViolation(
                            file=rel,
                            line=node.lineno,
                            kind="not_implemented_error",
                            detail="Production code raises NotImplementedError",
                        )
                    )

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing = parent_class.get(node)
                is_protocol_method = enclosing is not None and _is_protocol_or_abc(enclosing)
                if not is_protocol_method and not _has_abstract_or_overload_decorator(node):
                    if _is_empty_stub_body(node.body):
                        violations.append(
                            StaticAuditViolation(
                                file=rel,
                                line=node.lineno,
                                kind="empty_stub_body",
                                detail=f"Function '{node.name}' has an empty/pass/... stub body",
                            )
                        )

    cpp_scanned = 0
    for cpp_path in cpp_files:
        if not cpp_path.exists():
            violations.append(
                StaticAuditViolation(
                    file=str(cpp_path.relative_to(REPO_ROOT)),
                    line=1,
                    kind="missing_native_file",
                    detail="Required C++20 native file is missing",
                )
            )
            continue
        cpp_scanned += 1
        rel = str(cpp_path.relative_to(REPO_ROOT))
        lines = cpp_path.read_text(encoding="utf-8").splitlines()
        total_lines += len(lines)
        for lineno, line in enumerate(lines, start=1):
            for kind, pat in CPP_STUB_PATTERNS:
                m = pat.search(line)
                if m:
                    violations.append(
                        StaticAuditViolation(
                            file=rel,
                            line=lineno,
                            kind=f"cpp_{kind}",
                            detail=f"Matched '{m.group(0)}' in C++20 line: {line.strip()}",
                        )
                    )
            m_lp = CPP_LOW_PREC_RE.search(line)
            if m_lp:
                precision_violations.append(
                    StaticAuditViolation(
                        file=rel,
                        line=lineno,
                        kind="cpp_low_precision_type",
                        detail=f"Matched '{m_lp.group(0)}' in C++20 line: {line.strip()}",
                    )
                )

    return StaticAuditSummary(
        python_files_scanned=len(py_files),
        cpp_files_scanned=cpp_scanned,
        total_lines_scanned=total_lines,
        violations=violations,
        arch_import_violations=arch_violations,
        precision_policy_violations=precision_violations,
    )


# ---------------------------------------------------------------------------
# Benchmark 1: C++20 libv15_world_sim_core.so vs Python Exact Mirror
# ---------------------------------------------------------------------------


def _build_world_sim_workload(
    n_assets: int,
) -> tuple[Any, list[Any], list[Any], Any]:
    """Build deterministic multi-market (US/CN/Crypto) pre-1970 workload of size N."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        FEMTO_SCALE,
        LN2_Q32,
        PRICE_TICK_SCALE,
        Q32_ONE,
        QTY_MICRO_SCALE,
        TRAD_BIT_BUY_EXEC,
        TRAD_BIT_SELL_EXEC,
        TRAD_BIT_SHORTABLE,
        TRAD_BIT_TRADED,
        V15_CN_BOARD_CHINEXT,
        V15_CN_BOARD_MAIN,
        V15_MARKET_CN_A,
        V15_MARKET_CRYPTO_24X7,
        V15_MARKET_US_EQ,
        AccountStateV3Py,
        AssetStateV3Py,
        BarInputV3Py,
        StepConfigV3Py,
    )

    trad_all = TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
    markets = (V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7)

    assets: list[AssetStateV3Py] = []
    bars: list[BarInputV3Py] = []
    for i in range(n_assets):
        mkt = markets[i % 3]
        lot = 100 * QTY_MICRO_SCALE if mkt == V15_MARKET_CN_A else QTY_MICRO_SCALE
        board = (
            V15_CN_BOARD_CHINEXT if (mkt == V15_MARKET_CN_A and (i % 6 == 1)) else V15_CN_BOARD_MAIN
        )
        init_qty = (200 if mkt == V15_MARKET_CN_A else 50) * QTY_MICRO_SCALE
        assets.append(
            AssetStateV3Py(
                asset_uid=10_000_000 + i,
                qty_micro=init_qty,
                locked_buy_qty_micro=0,
                sellable_start_micro=init_qty,
                ow_trans_q32=Q32_ONE // 200,
                ow_perm_q32=Q32_ONE // 500,
                lot_size_micro=lot,
                min_order_micro=lot,
                tradability_bits=trad_all,
                market_id=mkt,
                board_type=board,
                odd_lot_exit=1 if mkt == V15_MARKET_CN_A else 0,
                ssr_countdown=0,
            )
        )
        px_base = (20 + (i % 180)) * PRICE_TICK_SCALE
        open_px = px_base + ((i % 11) - 5) * (PRICE_TICK_SCALE // 100)
        close_px = open_px + ((i % 7) - 3) * (PRICE_TICK_SCALE // 50)
        delta_sign = 1 if (i % 2 == 0) else -1
        delta_qty = delta_sign * (100 if mkt == V15_MARKET_CN_A else 10) * QTY_MICRO_SCALE
        bars.append(
            BarInputV3Py(
                prev_close_px_i64=px_base,
                open_px_i64=open_px,
                close_px_i64=close_px,
                adv_micro=500_000 * QTY_MICRO_SCALE,
                sigma_q32=Q32_ONE // 50,
                dividend_px_i64=(PRICE_TICK_SCALE // 10) if (i % 40 == 0) else 0,
                pay_dividend_px_i64=(PRICE_TICK_SCALE // 10) if (i % 40 == 5) else 0,
                delist_recovery_px_i64=0,
                borrow_rate_ppb=15_000 if mkt == V15_MARKET_US_EQ else 0,
                funding_rate_ppb=100_000 if mkt == V15_MARKET_CRYPTO_24X7 else 0,
                buy_tax_ppb=0,
                sell_tax_ppb=500_000 if mkt == V15_MARKET_CN_A else 10_000,
                commission_ppb=50_000,
                target_delta_qty_micro=delta_qty,
                max_part_qty_micro=50_000 * QTY_MICRO_SCALE,
                bar_tradability_bits=trad_all,
                uptick_flag=1,
                new_session_day=1,
                has_book_l2=0,
            )
        )

    # Pre-1970 negative UTC timestamp (1929-10-29 Black Tuesday) to stress signed int64 clocks
    decision_ts = -1_267_833_600_000_000_000
    cfg = StepConfigV3Py(
        decision_ts_ns=decision_ts,
        open_ts_ns=decision_ts + 60_000_000_000,
        close_ts_ns=decision_ts + 23_400_000_000_000,
        world_seed=20261203,
        env_id=7,
        step_idx=1,
        rho_ow_step_q32=LN2_Q32,
        rho_refill_q32=Q32_ONE // 10,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 16,
        strict_depl_overflow=0,
    )
    account = AccountStateV3Py(
        cash_femto=100_000_000 * FEMTO_SCALE,
        receivable_femto=0,
        fees_femto=0,
        turnover_femto=0,
        nav_femto=100_000_000 * FEMTO_SCALE,
        realized_impact_femto=0,
    )
    return cfg, assets, bars, account


def verify_canonical_10step_golden_sha256(bridge: Any) -> dict[str, Any]:
    """Verify C++20 <-> Python 0-bit match against D4 canonical 10-step golden SHA-256."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256,
        FEMTO_SCALE,
        LN2_Q32,
        PRICE_TICK_SCALE,
        Q32_ONE,
        QTY_MICRO_SCALE,
        TRAD_BITS_DEFAULT_OPEN,
        V15_CN_BOARD_MAIN,
        V15_MARKET_CN_A,
        V15_MARKET_CRYPTO_24X7,
        V15_MARKET_US_EQ,
        V15_SIM_OK,
        AccountStateV3Py,
        AssetStateV3Py,
        BarInputV3Py,
        FlatBookL2Py,
        StepConfigV3Py,
        sha256_state_digest_py,
        step_world_v3_py,
    )

    state_py = [
        AssetStateV3Py(
            asset_uid=0x062692A32FC91F0E,
            lot_size_micro=QTY_MICRO_SCALE,
            market_id=V15_MARKET_US_EQ,
        ),
        AssetStateV3Py(
            asset_uid=0x21038F169B17844F,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            odd_lot_exit=1,
        ),
        AssetStateV3Py(
            asset_uid=0x3F0E9D856D9BD15C,
            lot_size_micro=1,
            market_id=V15_MARKET_CRYPTO_24X7,
        ),
    ]
    books_py = [FlatBookL2Py(), FlatBookL2Py(), FlatBookL2Py()]
    acc_py = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE)

    state_cc = [a.clone() for a in state_py]
    books_cc = [b.clone() for b in books_py]
    acc_cc = acc_py.clone()

    h_py = hashlib.sha256()
    h_cc = hashlib.sha256()

    for step in range(10):
        dec_ts = 1_700_000_000_000_000_000 + step * 86_400_000_000_000
        cfg = StepConfigV3Py(
            decision_ts_ns=dec_ts,
            open_ts_ns=dec_ts + 1_000_000_000,
            close_ts_ns=dec_ts + 1_000_000_000 + 23_400_000_000_000,
            world_seed=42,
            env_id=3,
            step_idx=step,
            rho_ow_step_q32=LN2_Q32,
            rho_refill_q32=Q32_ONE // 100,
            ow_lambda_trans_q32=Q32_ONE // 2,
            ow_lambda_perm_q32=Q32_ONE // 4,
        )
        bars = []
        for i in range(3):
            prev_px = (50 + i * 20 + step) * PRICE_TICK_SCALE
            op_px = prev_px + 100_000_000
            cl_px = op_px + (250_000_000 if step % 2 == 0 else -150_000_000)
            bars.append(
                BarInputV3Py(
                    prev_close_px_i64=prev_px,
                    open_px_i64=op_px,
                    close_px_i64=cl_px,
                    adv_micro=5_000_000 * QTY_MICRO_SCALE,
                    sigma_q32=Q32_ONE // 40,
                    commission_ppb=200_000,
                    sell_tax_ppb=500_000 if i == 1 else 0,
                    borrow_rate_ppb=100_000 if i == 0 else 0,
                    funding_rate_ppb=100_000 if i == 2 else 0,
                    dividend_px_i64=500_000_000 if (i == 0 and step == 2) else 0,
                    ex_corp_event_id=7701 if (i == 0 and step == 2) else 0,
                    pay_dividend_px_i64=500_000_000 if (i == 0 and step == 5) else 0,
                    pay_corp_event_id=7701 if (i == 0 and step == 5) else 0,
                    target_delta_qty_micro=(200 if step % 2 == 0 else -100) * QTY_MICRO_SCALE,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                    has_book_l2=1,
                )
            )
            for bk in (books_py[i], books_cc[i]):
                bk.bid_px_i64[0] = op_px - 10_000_000
                bk.bid_qty_i64[0] = 500 * QTY_MICRO_SCALE
                bk.ask_px_i64[0] = op_px + 10_000_000
                bk.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
                bk.last_ts_ns = cfg.open_ts_ns

        st_p, state_py, acc_py, tr_py = step_world_v3_py(cfg, state_py, bars, acc_py, books_py)
        st_c, state_cc, acc_cc, tr_cc, dig_cc = bridge.step_world_v3(
            cfg, state_cc, bars, acc_cc, books_cc
        )
        assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
        dig_py = sha256_state_digest_py(state_py, acc_py, tr_py, books_py)
        assert dig_py == dig_cc, f"Step {step} digest mismatch!"
        h_py.update(dig_py)
        h_cc.update(dig_cc)

    py_hex = h_py.hexdigest()
    cc_hex = h_cc.hexdigest()
    assert py_hex == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256
    assert cc_hex == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256
    return {
        "expected_sha256": CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256,
        "cpp20_sha256": cc_hex,
        "python_sha256": py_hex,
        "exact_match": True,
    }


def benchmark_world_sim_core(
    sizes: tuple[int, ...] = (64, 512, 2048, 10370),
) -> dict[str, Any]:
    """Benchmark C++20 libv15_world_sim_core.so vs Python mirror + 0-bit SHA-256 parity."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15_SIM_OK,
        CTypesAccountStateV3,
        CTypesAssetStateV3,
        CTypesBarInputV3,
        CTypesStepConfigV3,
        CTypesTradeOutputV3,
        V15NativeWorldSimBridge,
        _py_account_to_ct,
        _py_asset_to_ct,
        _py_bar_to_ct,
        sha256_state_digest_py,
        step_world_v3_py,
    )

    bridge = V15NativeWorldSimBridge()
    rows: list[dict[str, Any]] = []

    for n in sizes:
        cfg, assets, bars, account = _build_world_sim_workload(n)

        st_cpp, next_a_cpp, next_acc_cpp, trades_cpp, digest_cpp = bridge.step_world_v3(
            cfg, assets, bars, account, None
        )
        st_py, next_a_py, next_acc_py, trades_py = step_world_v3_py(
            cfg, assets, bars, account, None
        )
        digest_py = sha256_state_digest_py(next_a_py, next_acc_py, trades_py)
        assert st_cpp == V15_SIM_OK and st_py == V15_SIM_OK, f"Status mismatch: {st_cpp}/{st_py}"
        assert digest_cpp == digest_py, (
            f"SHA-256 parity mismatch at N={n}: cpp={digest_cpp.hex()} != py={digest_py.hex()}"
        )
        assert next_acc_cpp.cash_femto == next_acc_py.cash_femto
        assert next_acc_cpp.nav_femto == next_acc_py.nav_femto

        c_cfg = CTypesStepConfigV3(
            decision_ts_ns=cfg.decision_ts_ns,
            open_ts_ns=cfg.open_ts_ns,
            close_ts_ns=cfg.close_ts_ns,
            world_seed=cfg.world_seed,
            env_id=cfg.env_id,
            step_idx=cfg.step_idx,
            n_assets=n,
            rho_ow_step_q32=cfg.rho_ow_step_q32,
            rho_refill_q32=cfg.rho_refill_q32,
            ow_lambda_trans_q32=cfg.ow_lambda_trans_q32,
            ow_lambda_perm_q32=cfg.ow_lambda_perm_q32,
            strict_depl_overflow=cfg.strict_depl_overflow,
        )
        c_prev = (CTypesAssetStateV3 * n)(*(_py_asset_to_ct(a) for a in assets))
        c_bars = (CTypesBarInputV3 * n)(*(_py_bar_to_ct(b) for b in bars))
        c_prev_acc = _py_account_to_ct(account)
        c_next = (CTypesAssetStateV3 * n)()
        c_next_acc = CTypesAccountStateV3()
        c_trades = (CTypesTradeOutputV3 * n)()
        c_digest = (ct.c_uint8 * 32)()

        def _call_cpp_baremetal(
            _cfg: Any = c_cfg,
            _prev: Any = c_prev,
            _bars: Any = c_bars,
            _pacc: Any = c_prev_acc,
            _next: Any = c_next,
            _nacc: Any = c_next_acc,
            _tr: Any = c_trades,
        ) -> int:
            return int(
                bridge.lib.v15_step_world_v3(
                    ct.byref(_cfg),
                    _prev,
                    _bars,
                    ct.byref(_pacc),
                    None,
                    _next,
                    ct.byref(_nacc),
                    _tr,
                )
            )

        cpp_repeats = 200 if n <= 512 else (40 if n <= 2048 else 20)
        py_repeats = 20 if n <= 512 else (5 if n <= 2048 else 3)

        _, cpp_stats = measure_wall_and_memory(_call_cpp_baremetal, warmup=5, repeats=cpp_repeats)
        bridge.lib.v15_sha256_state_digest(n, c_next, ct.byref(c_next_acc), c_trades, c_digest)
        assert bytes(c_digest) == digest_py

        _, py_stats = measure_wall_and_memory(
            lambda _cfg=cfg, _a=assets, _b=bars, _acc=account: step_world_v3_py(
                _cfg, _a, _b, _acc, None
            ),
            warmup=1,
            repeats=py_repeats,
        )

        cpp_ms = cpp_stats["median_ms"]
        py_ms = py_stats["median_ms"]
        rows.append(
            {
                "n_assets": n,
                "cpp_median_ms": cpp_ms,
                "cpp_min_ms": cpp_stats["min_ms"],
                "cpp_steps_per_sec": 1000.0 / cpp_ms,
                "cpp_ns_per_asset_step": (cpp_ms * 1e6) / float(n),
                "py_median_ms": py_ms,
                "py_steps_per_sec": 1000.0 / py_ms,
                "py_ns_per_asset_step": (py_ms * 1e6) / float(n),
                "speedup_cpp_over_py": py_ms / cpp_ms,
                "cpp_tracemalloc_peak_mib": cpp_stats["tracemalloc_peak_mib"],
                "py_tracemalloc_peak_mib": py_stats["tracemalloc_peak_mib"],
                "vm_hwm_mib": max(cpp_stats["vm_hwm_mib"], py_stats["vm_hwm_mib"]),
                "zero_bit_parity": True,
                "sha256_digest": digest_cpp.hex(),
            }
        )

    golden_10step = verify_canonical_10step_golden_sha256(bridge)
    return {
        "so_path": str(bridge.so_path),
        "sizes": list(sizes),
        "results": rows,
        "all_zero_bit_parity": all(r["zero_bit_parity"] for r in rows),
        "canonical_10step_golden": golden_10step,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Exhaustive exp_neg_q32 100,000-Point Stratified Sweep
# ---------------------------------------------------------------------------


def build_exp_neg_q32_stratified_grid(total_points: int = 100_000) -> np.ndarray:
    """Build deterministic 100,000-point stratified Q32.32 input sweep for exp_neg_q32."""
    rng = np.random.default_rng(20261203)
    max_active = 33 * LN2_Q32
    chunks: list[np.ndarray] = []

    specials: list[int] = [
        0,
        1,
        2,
        3,
        0xB165AB35,
        0xB165AB36,  # Astra Pass 1B worst-case reduced-domain boundary point
        0xB165AB37,
        max_active - 1,
        max_active,
        max_active + 1,
        1 << 38,
    ]
    for x_val, _, _ in EXP_NEG_Q32_GOLDEN_VECTORS:
        specials.extend([max(0, x_val - 1), x_val, x_val + 1])
    for k in range(1, 35):
        base = k * LN2_Q32
        specials.extend([max(0, base - 2), max(0, base - 1), base, base + 1, base + 2])
    special_arr = np.unique(np.asarray(specials, dtype=np.uint64))
    chunks.append(special_arr)

    rem = total_points - len(special_arr)
    n1 = int(rem * 0.30)
    n2 = int(rem * 0.25)
    n3 = int(rem * 0.25)
    n4 = int(rem * 0.15)
    n5 = rem - (n1 + n2 + n3 + n4)

    chunks.append(np.linspace(0, LN2_Q32 - 1, n1, dtype=np.uint64))
    chunks.append(rng.integers(LN2_Q32, 4 * LN2_Q32, size=n2, dtype=np.uint64))
    chunks.append(rng.integers(4 * LN2_Q32, 16 * LN2_Q32, size=n3, dtype=np.uint64))
    chunks.append(rng.integers(16 * LN2_Q32, max_active, size=n4, dtype=np.uint64))
    chunks.append(rng.integers(max_active, max_active + (1 << 34), size=n5, dtype=np.uint64))

    grid = np.concatenate(chunks)
    assert len(grid) == total_points, f"Expected {total_points}, got {len(grid)}"
    return grid


def exact_exp_neg_q32_decimal(x_q32: int) -> int:
    """Compute exact round-to-nearest-even Q32.32 exp(-x / 2^32) at 60 decimal digits."""
    if x_q32 <= 0:
        return 1 << 32
    scale = Decimal(1 << 32)
    with localcontext() as ctx:
        ctx.prec = 60
        exact = (-Decimal(int(x_q32)) / scale).exp() * scale
        return int(exact.to_integral_value(rounding=ROUND_HALF_EVEN))


def verify_exp_neg_q32_ulp(xs: np.ndarray, ys: np.ndarray) -> dict[str, Any]:
    """Verify exact ULP errors against IEEE FP64 + 60-digit Decimal confirmation."""
    scale = float(1 << 32)
    x_f64 = xs.astype(np.float64) / scale
    exact_f64 = np.where(xs <= 0, scale, np.exp(-x_f64) * scale)
    ref_round = np.rint(exact_f64).astype(np.int64)
    diff_fast = np.abs(ys.astype(np.int64) - ref_round)

    frac_dist = np.abs(exact_f64 - np.floor(exact_f64) - 0.5)
    check_idx = np.nonzero((diff_fast >= 1) | (frac_dist < 1e-4))[0]

    max_ulp = int(np.max(diff_fast)) if len(diff_fast) else 0
    worst_pos = int(np.argmax(diff_fast)) if len(diff_fast) else 0
    worst_x = int(xs[worst_pos]) if len(diff_fast) else 0
    worst_y = int(ys[worst_pos]) if len(diff_fast) else 0
    worst_ref = int(ref_round[worst_pos]) if len(diff_fast) else 0

    ulp_gt_1_exact = 0
    if len(check_idx) > 0:
        max_ulp = 0
        for idx in check_idx:
            xi = int(xs[idx])
            yi = int(ys[idx])
            ref_i = exact_exp_neg_q32_decimal(xi)
            ulp_i = abs(yi - ref_i)
            if ulp_i > 1:
                ulp_gt_1_exact += 1
            if ulp_i > max_ulp:
                max_ulp = ulp_i
                worst_x = xi
                worst_y = yi
                worst_ref = ref_i

    return {
        "n_points": int(len(xs)),
        "max_ulp": int(max_ulp),
        "ulp_0_count": int(np.sum(diff_fast == 0)),
        "ulp_1_count": int(np.sum(diff_fast == 1)),
        "ulp_gt_1_count": int(ulp_gt_1_exact),
        "decimal_confirmed_points": int(len(check_idx)),
        "worst_x_hex": hex(worst_x),
        "worst_y_hex": hex(worst_y),
        "worst_ref_hex": hex(worst_ref),
    }


def _compile_and_run_cpp_exp_neg_q32_sweep(
    xs: np.ndarray, *, repeats: int = 200
) -> tuple[np.ndarray, dict[str, float]]:
    """Compile a minimal C++20 bench binary in /tmp/v15_native_build/ for true C++20 Mops/sec."""
    NATIVE_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_path = NATIVE_BUILD_DIR / "bench_exp_neg_q32_runner.cpp"
    bin_path = NATIVE_BUILD_DIR / "bench_exp_neg_q32_runner"
    in_path = NATIVE_BUILD_DIR / "exp_neg_q32_inputs_100k.bin"
    out_path = NATIVE_BUILD_DIR / "exp_neg_q32_outputs_100k.bin"

    xs_u64 = np.ascontiguousarray(xs, dtype=np.uint64)
    in_path.write_bytes(xs_u64.tobytes())

    cpp_code = r"""#include "v15_exact_math.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const char* in_file = argv[1];
    const char* out_file = argv[2];
    const int repeats = std::atoi(argv[3]);

    std::ifstream ifs(in_file, std::ios::binary | std::ios::ate);
    if (!ifs) return 3;
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    const std::size_t n = sz / sizeof(uint64_t);
    ifs.seekg(0);
    std::vector<uint64_t> xs(n), ys(n);
    ifs.read(reinterpret_cast<char*>(xs.data()), static_cast<std::streamsize>(sz));

    volatile uint64_t sink = 0;
    for (std::size_t i = 0; i < n; ++i) {
        ys[i] = mars_titan::v15::exp_neg_q32(xs[i]);
        sink ^= ys[i];
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    for (int r = 0; r < repeats; ++r) {
        uint64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc ^= mars_titan::v15::exp_neg_q32(xs[i]);
        }
        checksum ^= acc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink ^= checksum;

    std::ofstream ofs(out_file, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(ys.data()),
              static_cast<std::streamsize>(n * sizeof(uint64_t)));

    const double elapsed_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    );
    const double total_ops = static_cast<double>(n) * static_cast<double>(repeats);
    const double mops_sec = (total_ops / elapsed_ns) * 1e3;
    std::printf(
        "{\"n\": %zu, \"repeats\": %d, \"elapsed_ms\": %.6f, \"mops_sec\": %.6f, "
        "\"ns_per_op\": %.6f, \"checksum\": %llu}\n",
        n, repeats, elapsed_ns / 1e6, mops_sec, elapsed_ns / total_ops,
        static_cast<unsigned long long>(checksum)
    );
    return 0;
}
"""
    needs_build = (
        not src_path.exists()
        or src_path.read_text(encoding="utf-8") != cpp_code
        or not bin_path.exists()
        or NATIVE_EXACT_HPP.stat().st_mtime > bin_path.stat().st_mtime
    )
    if needs_build:
        src_path.write_text(cpp_code, encoding="utf-8")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++20",
                "-march=native",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE_INCLUDE_DIR}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    proc = subprocess.run(
        [str(bin_path), str(in_path), str(out_path), str(repeats)],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(proc.stdout.strip())
    ys = np.frombuffer(out_path.read_bytes(), dtype=np.uint64).copy()
    return ys, metrics


def benchmark_exp_neg_q32(total_points: int = 100_000) -> dict[str, Any]:
    """Run exhaustive 100,000-point exp_neg_q32 precision + C++20 Mops/sec benchmark."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15NativeWorldSimBridge,
        exp_neg_q32_py,
    )

    xs = build_exp_neg_q32_stratified_grid(total_points=total_points)
    bridge = V15NativeWorldSimBridge()

    golden_checks: list[dict[str, Any]] = []
    for x_hex, expected_hex, label in EXP_NEG_Q32_GOLDEN_VECTORS:
        got_cpp = bridge.exp_neg_q32(x_hex)
        got_py = exp_neg_q32_py(x_hex)
        assert got_cpp == expected_hex, f"C++ golden mismatch for {label}: {hex(got_cpp)}"
        assert got_py == expected_hex, f"Py golden mismatch for {label}: {hex(got_py)}"
        golden_checks.append(
            {
                "label": label,
                "x_hex": hex(x_hex),
                "expected_hex": hex(expected_hex),
                "cpp_hex": hex(got_cpp),
                "py_hex": hex(got_py),
                "exact_match": True,
            }
        )

    ys_cpp_native, cpp_native_metrics = _compile_and_run_cpp_exp_neg_q32_sweep(xs, repeats=200)

    c_fn = bridge.lib.v15_exp_neg_q32
    t0 = time.perf_counter_ns()
    ys_ctypes = np.fromiter((c_fn(int(x)) for x in xs), dtype=np.uint64, count=len(xs))
    t1 = time.perf_counter_ns()
    ctypes_mops_sec = (len(xs) / float(t1 - t0)) * 1e3
    assert np.array_equal(ys_cpp_native, ys_ctypes), (
        "C++20 standalone binary vs libv15_world_sim_core.so mismatch!"
    )

    t2 = time.perf_counter_ns()
    ys_py = np.fromiter((exp_neg_q32_py(int(x)) for x in xs), dtype=np.uint64, count=len(xs))
    t3 = time.perf_counter_ns()
    py_mops_sec = (len(xs) / float(t3 - t2)) * 1e3
    assert np.array_equal(ys_cpp_native, ys_py), "C++20 vs Python exp_neg_q32_py 0-bit mismatch!"

    ulp_audit = verify_exp_neg_q32_ulp(xs, ys_cpp_native)
    assert ulp_audit["max_ulp"] <= 1, f"max_ulp={ulp_audit['max_ulp']} > 1!"
    assert ulp_audit["ulp_gt_1_count"] == 0

    return {
        "golden_vectors": golden_checks,
        "ulp_audit": ulp_audit,
        "cpp20_native_mops_sec": float(cpp_native_metrics["mops_sec"]),
        "cpp20_native_ns_per_op": float(cpp_native_metrics["ns_per_op"]),
        "cpp20_native_repeats": int(cpp_native_metrics["repeats"]),
        "ctypes_bridge_mops_sec": float(ctypes_mops_sec),
        "python_mirror_mops_sec": float(py_mops_sec),
        "cpp_vs_py_speedup": float(cpp_native_metrics["mops_sec"]) / float(py_mops_sec),
        "zero_bit_cpp_vs_python_100k": True,
    }


# ---------------------------------------------------------------------------
# Benchmark 3: CrossAssetAttention Patched Tiled Path (N=10,370 + N<=2048)
# ---------------------------------------------------------------------------


def dense_cross_asset_attention_fp32_ref(
    module: torch.nn.Module,
    encoded: torch.Tensor,
    markets: list[str],
    prediction_at: list[int],
) -> torch.Tensor:
    """Independent standalone FP32 dense reference for CrossAssetAttention."""
    rows = len(encoded)
    heads = module.config.heads
    width = module.head_dim
    qkv = module.qkv(module.norm(encoded)).view(rows, 3, heads, width).permute(1, 2, 0, 3)
    q, k, v = qkv[0], qkv[1], qkv[2]
    mixed = torch.zeros_like(encoded)
    for members in module.groups(markets, prediction_at):
        idx = torch.tensor(members, dtype=torch.int64, device=encoded.device)
        size = len(members)
        allowed = (
            torch.ones(size, size, dtype=torch.bool, device=encoded.device)
            if module.config.mode == "same_session"
            else torch.eye(size, dtype=torch.bool, device=encoded.device)
        )
        qi = q.index_select(1, idx)
        ki = k.index_select(1, idx)
        vi = v.index_select(1, idx)
        logits = qi @ ki.transpose(-1, -2) / math.sqrt(width)
        weights = torch.softmax(logits.masked_fill(~allowed, -math.inf), dim=-1)
        part = (weights @ vi).transpose(0, 1).reshape(size, module.hidden_size)
        mixed = mixed.index_copy(0, idx, part)
    return encoded + module.out(mixed)


def _isolated_cross_asset_10370() -> dict[str, Any]:
    """Standalone subprocess measurement of CrossAssetAttention at N=10,370 (H=4, D=256)."""
    configure_cpu_strict_fp32()
    from mars_titan.models.titans.cross_asset_attention import (
        CrossAssetAttention,
        CrossAssetAttentionConfig,
    )

    n_assets = 10_370
    hidden_size = 256
    heads = 4
    cfg = CrossAssetAttentionConfig(heads=heads, mode="same_session")
    mod = CrossAssetAttention(hidden_size, cfg, seed=17, dtype=torch.float32)
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(1701)
        mod.out.weight.normal_(0.0, 0.05, generator=gen)
        x = torch.randn(n_assets, hidden_size, dtype=torch.float32, generator=gen)
    markets = ["US"] * n_assets
    pred_at = [19720] * n_assets

    with torch.no_grad():
        out, stats = measure_wall_and_memory(lambda: mod(x, markets, pred_at), warmup=1, repeats=3)
    assert out.shape == (n_assets, hidden_size)
    assert torch.isfinite(out).all()

    dense_logits_and_weights_mib = (2 * heads * n_assets * n_assets * 4) / (1024.0 * 1024.0)
    return {
        "n_assets": n_assets,
        "hidden_size": hidden_size,
        "heads": heads,
        "legacy_dense_logits_weights_mib": dense_logits_and_weights_mib,
        "patched_tiled_median_ms": stats["median_ms"],
        "patched_tiled_min_ms": stats["min_ms"],
        "patched_tiled_rss_delta_mib": stats["rss_delta_mib"],
        "patched_tiled_standalone_vm_hwm_mib": stats["vm_hwm_mib"],
        "patched_tiled_standalone_ru_maxrss_mib": stats["ru_maxrss_mib"],
        "patched_tiled_tracemalloc_peak_mib": stats["tracemalloc_peak_mib"],
        "oom_eliminated": stats["vm_hwm_mib"] < dense_logits_and_weights_mib,
    }


def benchmark_cross_asset_attention() -> dict[str, Any]:
    """Benchmark CrossAssetAttention N=10,370 tiled path + N<=2048 0.00e+00 regression check."""
    from mars_titan.models.titans.cross_asset_attention import (
        CrossAssetAttention,
        CrossAssetAttentionConfig,
    )

    cfg = CrossAssetAttentionConfig(heads=4, mode="same_session")
    mod = CrossAssetAttention(128, cfg, seed=42, dtype=torch.float32)
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(4201)
        mod.out.weight.normal_(0.0, 0.05, generator=gen)

    regression_checks: list[dict[str, Any]] = []
    with torch.no_grad():
        for n in (1, 17, 64, 512, 2048):
            x = torch.randn(n, 128, dtype=torch.float32, generator=gen)
            markets = ["US"] * n
            pred_at = [19000] * n
            out_mod = mod(x, markets, pred_at)
            out_ref = dense_cross_asset_attention_fp32_ref(mod, x, markets, pred_at)
            max_diff = float(torch.max(torch.abs(out_mod - out_ref)).item())
            exact_bytes = out_mod.numpy().tobytes() == out_ref.numpy().tobytes()
            assert max_diff == 0.0 and exact_bytes, (
                f"CrossAssetAttention N={n} regression drift: {max_diff}"
            )
            regression_checks.append(
                {
                    "n_assets": n,
                    "max_abs_diff": max_diff,
                    "bit_exact": exact_bytes,
                }
            )

        x_2049 = torch.randn(2049, 128, dtype=torch.float32, generator=gen)
        out_2049 = mod(x_2049, ["US"] * 2049, [19000] * 2049)
        ref_2049 = dense_cross_asset_attention_fp32_ref(mod, x_2049, ["US"] * 2049, [19000] * 2049)
        tiled_2049_max_err = float(torch.max(torch.abs(out_2049 - ref_2049)).item())
        assert tiled_2049_max_err <= 1e-5, f"Tiled N=2049 err {tiled_2049_max_err} > 1e-5"

    peak_10370 = run_isolated_subbench("cross_asset_10370")
    return {
        "n_le_2048_regression": regression_checks,
        "all_n_le_2048_bit_exact": all(r["bit_exact"] for r in regression_checks),
        "tiled_n2049_partial_tile_max_abs_err": tiled_2049_max_err,
        "peak_10370": peak_10370,
    }


# ---------------------------------------------------------------------------
# Benchmark 4: T-SSA & CS-SSA Latency, Memory, and FP64 Reference Parity
# ---------------------------------------------------------------------------


def _isolated_cs_ssa_10370() -> dict[str, Any]:
    """Standalone subprocess measurement of CrossSectionalSSA at N=10,370 (D=256, H=4)."""
    configure_cpu_strict_fp32()
    from mars_titan.v15.kernels.ssa_cross_sectional import CrossSectionalSSA

    n_assets = 10_370
    d_model = 256
    gen = torch.Generator(device="cpu").manual_seed(9001)
    mod = CrossSectionalSSA(
        d_model=d_model,
        n_heads=4,
        n_landmarks=64,
        k_peer=32,
        k_lead=32,
        d_idx=16,
        block_size=64,
        n_select_blocks=8,
        dense_threshold=512,
        enabled=True,
    )
    with torch.no_grad():
        mod.w_out.weight.normal_(0.0, 0.05, generator=gen)
        x = torch.randn(n_assets, d_model, dtype=torch.float32, generator=gen)
        uids = torch.arange(1_000_000, 1_000_000 + n_assets, dtype=torch.int64)
        mkt = torch.ones(n_assets, dtype=torch.int64)
        inst = torch.ones(n_assets, dtype=torch.int64)
        sectors = torch.arange(n_assets, dtype=torch.int64) % 11
        liq = torch.rand(n_assets, dtype=torch.float32, generator=gen) + 0.1

        out, stats = measure_wall_and_memory(
            lambda: mod(
                x,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                sector_id=sectors,
                liquidity_weight=liq,
            ),
            warmup=1,
            repeats=3,
        )
    assert out.shape == (n_assets, d_model)
    assert torch.isfinite(out).all()
    return {
        "n_assets": n_assets,
        "d_model": d_model,
        "n_heads": 4,
        "median_ms": stats["median_ms"],
        "min_ms": stats["min_ms"],
        "rss_delta_mib": stats["rss_delta_mib"],
        "standalone_vm_hwm_mib": stats["vm_hwm_mib"],
        "standalone_ru_maxrss_mib": stats["ru_maxrss_mib"],
        "tracemalloc_peak_mib": stats["tracemalloc_peak_mib"],
    }


def benchmark_dual_axis_ssa() -> dict[str, Any]:
    """Benchmark T-SSA and CS-SSA latency, memory, and max_abs_err <= 1e-6 vs FP64 ref."""
    from mars_titan.v15.kernels.ssa_cross_sectional import (
        CrossSectionalSSA,
        cross_sectional_ssa_fp64_reference,
    )
    from mars_titan.v15.kernels.ssa_temporal import (
        TemporalSSA,
        temporal_ssa_fp64_reference,
    )

    gen = torch.Generator(device="cpu").manual_seed(20261203)
    t_ssa_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for seq_len, force_sparse, check_fp64 in (
            (129, False, True),
            (385, True, True),
            (2048, True, False),
        ):
            mod_t = TemporalSSA(
                d_model=128,
                n_heads=4,
                n_kv_heads=2,
                block_size=32 if seq_len < 1024 else 64,
                top_k_blocks=4 if seq_len < 1024 else 8,
                window_size=64 if seq_len < 1024 else 256,
                dense_threshold=1024,
                enabled=True,
            )
            x_raw = torch.randn(1, seq_len, 128, dtype=torch.float32, generator=gen)
            x = x_raw / torch.max(torch.abs(x_raw)).clamp(min=1.0)
            ts = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0) * 60_000_000_000
            out_zero = mod_t(
                x,
                ts_avail_ns=ts,
                decision_ts_ns=ts,
                force_sparse=force_sparse,
                force_dense=not force_sparse,
            )
            single_zero_diff = float(torch.max(torch.abs(out_zero - x)).item())
            assert single_zero_diff == 0.0

            mod_t.w_out.weight.normal_(0.0, 0.05, generator=gen)
            _, stats_t = measure_wall_and_memory(
                lambda _m=mod_t, _x=x, _ts=ts, _fs=force_sparse: _m(
                    _x,
                    ts_avail_ns=_ts,
                    decision_ts_ns=_ts,
                    force_sparse=_fs,
                    force_dense=not _fs,
                ),
                warmup=1,
                repeats=3,
            )

            max_abs_err: float | None = None
            max_rel_err: float | None = None
            if check_fp64:
                out_t_tr, trace_t = mod_t(
                    x,
                    ts_avail_ns=ts,
                    decision_ts_ns=ts,
                    force_sparse=force_sparse,
                    force_dense=not force_sparse,
                    return_trace=True,
                )
                ref_t = temporal_ssa_fp64_reference(
                    mod_t,
                    x,
                    ts_avail_ns=ts,
                    decision_ts_ns=ts,
                    force_sparse=force_sparse,
                    force_dense=not force_sparse,
                    fixed_trace=trace_t,
                )
                max_abs_err = float(torch.max(torch.abs(out_t_tr.to(torch.float64) - ref_t)).item())
                ref_inf = max(1.0, float(torch.max(torch.abs(ref_t)).item()))
                max_rel_err = max_abs_err / ref_inf
                assert max_abs_err <= 1e-6, f"T-SSA T={seq_len} err {max_abs_err} > 1e-6"

            mod_t.enabled = False
            out_off = mod_t(
                x,
                ts_avail_ns=ts,
                decision_ts_ns=ts,
                force_sparse=force_sparse,
                force_dense=not force_sparse,
            )
            off_diff = float(torch.max(torch.abs(out_off - x)).item())
            assert off_diff == 0.0

            t_ssa_rows.append(
                {
                    "seq_len": seq_len,
                    "mode": "sparse" if (force_sparse or seq_len > 1024) else "dense",
                    "d_model": 128,
                    "median_ms": stats_t["median_ms"],
                    "tracemalloc_peak_mib": stats_t["tracemalloc_peak_mib"],
                    "rss_delta_mib": stats_t["rss_delta_mib"],
                    "single_zero_init_diff": single_zero_diff,
                    "off_switch_diff": off_diff,
                    "max_abs_err_vs_fp64": max_abs_err,
                    "max_rel_err_vs_fp64": max_rel_err,
                }
            )

        cs_ssa_rows: list[dict[str, Any]] = []
        for n_assets, force_sparse in ((97, False), (513, True)):
            mod_cs = CrossSectionalSSA(
                d_model=128,
                n_heads=4,
                n_landmarks=32,
                k_peer=16,
                k_lead=16,
                d_idx=16,
                block_size=32,
                n_select_blocks=4,
                dense_threshold=256,
                enabled=True,
            )
            x_cs_raw = torch.randn(n_assets, 128, dtype=torch.float32, generator=gen)
            x_cs = x_cs_raw / torch.max(torch.abs(x_cs_raw)).clamp(min=1.0)
            uids = torch.arange(50_000, 50_000 + n_assets, dtype=torch.int64)
            mkt = torch.where(
                torch.arange(n_assets) % 2 == 0,
                torch.ones(n_assets, dtype=torch.int64),
                torch.full((n_assets,), 2, dtype=torch.int64),
            )
            inst = torch.where(mkt == 1, torch.ones_like(mkt), torch.full_like(mkt, 3))
            sectors = torch.arange(n_assets, dtype=torch.int64) % 11

            out_z = mod_cs(
                x_cs,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                sector_id=sectors,
                force_sparse=force_sparse,
            )
            sz_diff = float(torch.max(torch.abs(out_z - x_cs)).item())
            assert sz_diff == 0.0

            mod_cs.w_out.weight.normal_(0.0, 0.05, generator=gen)

            def _run_cs(
                _m: Any = mod_cs,
                _x: Any = x_cs,
                _u: Any = uids,
                _mk: Any = mkt,
                _in: Any = inst,
                _s: Any = sectors,
                _fs: bool = force_sparse,
            ) -> Any:
                return _m(
                    _x,
                    asset_uid=_u,
                    market_id=_mk,
                    instrument_type=_in,
                    sector_id=_s,
                    force_sparse=_fs,
                )

            _, stats_cs = measure_wall_and_memory(_run_cs, warmup=1, repeats=3)
            out_cs, trace_cs = mod_cs(
                x_cs,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                sector_id=sectors,
                force_sparse=force_sparse,
                return_trace=True,
            )
            ref_cs = cross_sectional_ssa_fp64_reference(
                mod_cs,
                x_cs,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                sector_id=sectors,
                force_sparse=force_sparse,
                fixed_trace=trace_cs,
            )
            err_cs = float(torch.max(torch.abs(out_cs.to(torch.float64) - ref_cs)).item())
            rel_cs = err_cs / max(1.0, float(torch.max(torch.abs(ref_cs)).item()))
            assert err_cs <= 1e-6, f"CS-SSA N={n_assets} err {err_cs} > 1e-6"

            mod_cs.enabled = False
            off_cs = float(torch.max(torch.abs(_run_cs() - x_cs)).item())
            assert off_cs == 0.0

            cs_ssa_rows.append(
                {
                    "n_assets": n_assets,
                    "mode": "sparse" if force_sparse else "dense",
                    "d_model": 128,
                    "median_ms": stats_cs["median_ms"],
                    "tracemalloc_peak_mib": stats_cs["tracemalloc_peak_mib"],
                    "rss_delta_mib": stats_cs["rss_delta_mib"],
                    "single_zero_init_diff": sz_diff,
                    "off_switch_diff": off_cs,
                    "max_abs_err_vs_fp64": err_cs,
                    "max_rel_err_vs_fp64": rel_cs,
                }
            )

    cs_10370 = run_isolated_subbench("cs_ssa_10370")
    return {
        "t_ssa": t_ssa_rows,
        "cs_ssa": cs_ssa_rows,
        "cs_ssa_peak_10370": cs_10370,
    }


# ---------------------------------------------------------------------------
# Benchmark 5: CausalDerivedIndices (Real Read-Only Slice) + StatCertificationV15
# ---------------------------------------------------------------------------


def benchmark_causal_derived_indices_real_slice() -> dict[str, Any]:
    """Benchmark FP64 CausalDerivedIndices on a real read-only US panel slice (<2024)."""
    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        compute_abdi_ranaldo_spread,
        compute_amihud_illiquidity,
        compute_corwin_schultz_spread,
        compute_fast_mean_pairwise_corr,
        compute_loo_return_and_vol_panel,
        compute_mahalanobis_turbulence,
        compute_market_breadth,
        compute_rmt_and_absorption,
        compute_rough_vol_hurst,
        compute_volatility_suite,
    )

    us_panel_dir = DATASET_V14_DIR / "panels" / "US"
    assert us_panel_dir.exists(), f"Missing read-only US panel dir: {us_panel_dir}"

    close_mm = np.load(us_panel_dir / "close_adj.npy", mmap_mode="r")
    open_mm = np.load(us_panel_dir / "open_adj.npy", mmap_mode="r")
    high_mm = np.load(us_panel_dir / "high_adj.npy", mmap_mode="r")
    low_mm = np.load(us_panel_dir / "low_adj.npy", mmap_mode="r")
    dvol_mm = np.load(us_panel_dir / "dollar_vol_raw.npy", mmap_mode="r")
    traded_mm = np.load(us_panel_dir / "traded_mask.npy", mmap_mode="r")
    epochs_mm = np.load(us_panel_dir / "session_epochs.npy", mmap_mode="r")

    t_slice = 256
    n_slice = 512
    # Select last 256 pre-2024 sessions and top-512 most-active assets inside that window
    t0_idx = int(close_mm.shape[0]) - t_slice
    assert int(epochs_mm[-1]) < 19_723, "US panel slice must be strictly < 2024-01-01!"
    traded_tail = np.asarray(traded_mm[t0_idx:], dtype=bool)
    active_counts = traded_tail.sum(axis=0)
    top_cols = np.argsort(active_counts)[-n_slice:]
    top_cols.sort()

    close_s = np.asarray(close_mm[t0_idx:, top_cols], dtype=np.float64)
    open_s = np.asarray(open_mm[t0_idx:, top_cols], dtype=np.float64)
    high_s = np.asarray(high_mm[t0_idx:, top_cols], dtype=np.float64)
    low_s = np.asarray(low_mm[t0_idx:, top_cols], dtype=np.float64)
    dvol_s = np.asarray(dvol_mm[t0_idx:, top_cols], dtype=np.float64)
    traded_s = traded_tail[:, top_cols]

    # Compute causal simple returns & lagged dollar-volume weights
    rets_s = np.full_like(close_s, np.nan)
    valid_pair = (
        traded_s[1:]
        & traded_s[:-1]
        & np.isfinite(close_s[1:])
        & np.isfinite(close_s[:-1])
        & (close_s[:-1] > 0.0)
    )
    rets_s[1:] = np.where(
        valid_pair, (close_s[1:] / np.where(valid_pair, close_s[:-1], 1.0)) - 1.0, np.nan
    )
    weights_lag = np.ones_like(close_s)
    weights_lag[1:] = np.where(np.isfinite(dvol_s[:-1]) & (dvol_s[:-1] > 0.0), dvol_s[:-1], 1.0)

    def _run_full_derived_suite() -> dict[str, Any]:
        loo_ret, loo_vol, _ = compute_loo_return_and_vol_panel(rets_s, weights_lag, traded_s)
        breadth = compute_market_breadth(rets_s, close_s, traded_s)
        amihud = compute_amihud_illiquidity(rets_s, dvol_s, traded_s, window=21)
        cs = compute_corwin_schultz_spread(high_s, low_s, close_s, traded_mask=traded_s, window=21)
        ar = compute_abdi_ranaldo_spread(high_s, low_s, close_s, traded_mask=traded_s, window=21)
        win_r = np.nan_to_num(rets_s[-63:, :128], nan=0.0)
        rho_bar = compute_fast_mean_pairwise_corr(win_r)
        rmt = compute_rmt_and_absorption(win_r)
        port_r = np.nan_to_num(rets_s[:, :16], nan=0.0)
        turb, _ = compute_mahalanobis_turbulence(port_r, window=126, min_obs=42)
        ew_o = np.nanmedian(np.where(traded_s, open_s, np.nan), axis=1)
        ew_h = np.nanmedian(np.where(traded_s, high_s, np.nan), axis=1)
        ew_l = np.nanmedian(np.where(traded_s, low_s, np.nan), axis=1)
        ew_c = np.nanmedian(np.where(traded_s, close_s, np.nan), axis=1)
        vsuite = compute_volatility_suite(ew_o, ew_h, ew_l, ew_c, window=21)
        hurst = compute_rough_vol_hurst(vsuite["yz_ann"], window=128)
        return {
            "loo_ret": loo_ret,
            "loo_vol": loo_vol,
            "breadth": breadth,
            "amihud": amihud,
            "cs": cs,
            "ar": ar,
            "rho_bar": rho_bar,
            "rmt": rmt,
            "turb": turb,
            "hurst": hurst,
        }

    out_suite, suite_stats = measure_wall_and_memory(_run_full_derived_suite, warmup=1, repeats=3)
    asset_sessions = t_slice * n_slice

    # Verify literal 0.000e+00 LOO self-leakage on this REAL market slice
    rets_mut = rets_s.copy()
    rets_mut[-1, 0] = 999.0
    loo_mut, _, _ = compute_loo_return_and_vol_panel(rets_mut[-1:], weights_lag[-1:], traded_s[-1:])
    loo_self_drift = abs(float(loo_mut[0, 0]) - float(out_suite["loo_ret"][-1, 0]))
    assert loo_self_drift == 0.0, f"LOO self-leakage on real US slice: {loo_self_drift}"

    # Verify real harvested v15_clean_data_layer derived_indices presence
    derived_dir = V15_CLEAN_DATA_DIR / "modeA_pre2024" / "derived_indices"
    harvested_parquets = (
        sorted(p.name for p in derived_dir.glob("*.parquet")) if derived_dir.exists() else []
    )

    return {
        "source_panel": str(us_panel_dir),
        "t_sessions": t_slice,
        "n_assets": n_slice,
        "asset_sessions": asset_sessions,
        "median_ms": suite_stats["median_ms"],
        "asset_sessions_per_sec": (asset_sessions / suite_stats["median_ms"]) * 1000.0,
        "tracemalloc_peak_mib": suite_stats["tracemalloc_peak_mib"],
        "loo_self_leakage_drift": loo_self_drift,
        "rho_bar_63d": float(out_suite["rho_bar"]),
        "rmt_absorption_ratio_k20": float(out_suite["rmt"].get("absorption_ratio_k20", 0.0)),
        "harvested_derived_parquets": harvested_parquets,
    }


def benchmark_stat_certification_and_fredholm() -> dict[str, Any]:
    """Benchmark StatCertificationEngineV15 + RCPS/LTT + Fredholm joint KKT solver."""
    from mars_titan.v15.contracts.fredholm_kkt import (
        FredholmProblem,
        FredholmStatus,
        solve_fredholm_joint_kkt,
    )
    from mars_titan.v15.stats.certification_v15 import StatCertificationEngineV15
    from mars_titan.v15.stats.selective_conformal import LTTCalibrator, RCPSCalibrator

    rng = np.random.default_rng(20261203)
    t_len = 1_000
    n_models = 16
    rets = rng.normal(0.0005, 0.012, size=t_len)
    loss_diffs = rng.normal(0.0003, 0.01, size=(t_len, n_models))
    loss_diffs[:, 0] += 0.0018
    losses = -rets
    var_loss = np.full(t_len, float(np.quantile(losses, 0.95)), dtype=np.float64)
    es_loss = var_loss + 0.008

    eng = StatCertificationEngineV15(default_block_length=5.0, default_n_bootstrap=1000, seed=42)

    lo_res, lo_stats = measure_wall_and_memory(lambda: eng.lo_sharpe(rets, q=252), repeats=10)
    dsr_eo_res, dsr_eo_stats = measure_wall_and_memory(
        lambda: eng.dsr_eo(
            observed_sr=float(lo_res.sr_per_period),
            n_trials=100,
            sr_se=1.0 / math.sqrt(t_len),
            discrete_atoms=[(0.0, 0.10)],
        ),
        repeats=20,
    )
    spa_res, spa_stats = measure_wall_and_memory(
        lambda: eng.hansen_spa(loss_diffs, n_bootstrap=1000, seed=42), warmup=1, repeats=3
    )
    rc_res, rc_stats = measure_wall_and_memory(
        lambda: eng.white_rc(loss_diffs, n_bootstrap=1000, seed=42), warmup=1, repeats=3
    )
    stepm_res, stepm_stats = measure_wall_and_memory(
        lambda: eng.romano_wolf_stepm(loss_diffs, alpha=0.05, n_bootstrap=1000, seed=42),
        warmup=1,
        repeats=3,
    )
    wwz_start_ns = (
        int(np.datetime64("2020-01-01T14:30:00", "ns").astype(np.int64))
        + np.arange(t_len, dtype=np.int64) * 86_400_000_000_000
    )
    wwz_matured_ns = wwz_start_ns + 6 * 3600 * 1_000_000_000
    wwz_res, wwz_stats = measure_wall_and_memory(
        lambda: eng.wwz26_backtest(
            losses,
            var_loss,
            es_loss,
            p_tail=0.05,
            gammas=0.3,
            start_ts_ns=wwz_start_ns,
            matured_ts_ns=wwz_matured_ns,
            gamma_decided_ts_ns=wwz_start_ns,
        ),
        repeats=10,
    )
    fz0_res, fz0_stats = measure_wall_and_memory(
        lambda: eng.fz0(var_loss, es_loss, losses, p_tail=0.05, l_min=-10.0),
        repeats=20,
    )

    conf_scores = rng.uniform(0.0, 1.0, size=600)
    err_flags = (rng.uniform(0.0, 1.0, size=600) > (0.65 + 0.32 * conf_scores)).astype(np.float64)
    conf_sessions = np.arange(600, dtype=np.int64)
    grid = np.linspace(0.1, 0.9, 17)
    attestation = "M_DEPENDENT_EMBARGOED_BLOCKS_V15_BENCH_H1_GAP5"
    rcps_cal = RCPSCalibrator(
        alpha=0.10,
        delta=0.05,
        block_size=10,
        embargo_gap=5,
        independence_assumption_attestation=attestation,
    )
    ltt_cal = LTTCalibrator(
        alpha=0.10,
        delta=0.05,
        block_size=10,
        embargo_gap=5,
        risk_mode="selective",
        max_block_rows=10,
        independence_assumption_attestation=attestation,
    )
    assert rcps_cal.certification_valid is True
    assert ltt_cal.certification_valid is True
    rcps_res, rcps_stats = measure_wall_and_memory(
        lambda: rcps_cal.calibrate(
            conf_scores,
            err_flags,
            grid,
            session_ids=conf_sessions,
            effective_horizon_sessions=1,
        ),
        warmup=1,
        repeats=5,
    )
    ltt_res, ltt_stats = measure_wall_and_memory(
        lambda: ltt_cal.calibrate(
            conf_scores,
            err_flags,
            grid,
            session_ids=conf_sessions,
            effective_horizon_sessions=1,
        ),
        warmup=1,
        repeats=5,
    )

    # Fredholm joint KKT portfolio solver benchmark (H=3, N=12, M=40 CVaR scenarios)
    h_p, n_p, m_s = 3, 12, 40
    a_cov = rng.normal(0.0, 0.08, size=(n_p, n_p))
    sigma_p = a_cov @ a_cov.T + 0.02 * np.eye(n_p)
    mu_p = rng.normal(0.0, 0.03, size=(h_p, n_p))
    w0_p = np.zeros(n_p, dtype=np.float64)
    u_min_p = np.full((h_p, n_p), -0.25, dtype=np.float64)
    u_max_p = np.full((h_p, n_p), 0.25, dtype=np.float64)
    scen_p = rng.normal(0.0, 0.02, size=(m_s, n_p))
    prob = FredholmProblem(
        mu_hat=mu_p,
        w0=w0_p,
        u_min=u_min_p,
        u_max=u_max_p,
        sigma=sigma_p,
        lambda_risk=2.0,
        c_l1=np.full((h_p, n_p), 0.001, dtype=np.float64),
        gamma_l2=np.full((h_p, n_p), 0.05, dtype=np.float64),
        enforce_neutrality=True,
        gross_l1_max=1.5,
        scenarios=scen_p,
        p_tail=0.10,
        a_cvar=0.25,
        cvar_max=0.05,
    )
    fk_sol, fk_stats = measure_wall_and_memory(
        lambda: solve_fredholm_joint_kkt(prob), warmup=1, repeats=5
    )
    assert fk_sol.status == FredholmStatus.OPTIMAL
    assert fk_sol.residuals is not None and fk_sol.residuals.max_residual <= 1e-12

    assert "arch" not in sys.modules, "Zero-arch invariant violated!"
    return {
        "n_obs": t_len,
        "n_models": n_models,
        "n_bootstrap": 1000,
        "zero_arch_in_sys_modules": "arch" not in sys.modules,
        "lo_2002": {
            "median_ms": lo_stats["median_ms"],
            "sharpe_lo": float(lo_res.sharpe_lo),
            "eta_lo": float(lo_res.eta_lo),
        },
        "dsr_eo": {
            "median_ms": dsr_eo_stats["median_ms"],
            "dsr_eo": float(dsr_eo_res.dsr_eo),
            "p_value": float(dsr_eo_res.p_value),
        },
        "hansen_spa": {
            "median_ms": spa_stats["median_ms"],
            "p_lower": float(spa_res.p_lower),
            "p_consistent": float(spa_res.p_consistent),
            "p_upper": float(spa_res.p_upper),
        },
        "white_rc": {
            "median_ms": rc_stats["median_ms"],
            "p_value": float(rc_res.p_value),
        },
        "romano_wolf_stepm": {
            "median_ms": stepm_stats["median_ms"],
            "n_rejected": int(np.sum(stepm_res.rejected)),
        },
        "wwz26": {
            "median_ms": wwz_stats["median_ms"],
            "max_wealth": float(wwz_res.max_wealth),
            "rejected_h0": bool(wwz_res.rejected),
        },
        "fz0": {
            "median_ms": fz0_stats["median_ms"],
            "mean_loss": float(fz0_res.mean_loss),
            "shift_c0": float(fz0_res.shift_c0),
            "min_shifted_es": float(fz0_res.min_shifted_es),
        },
        "rcps": {
            "median_ms": rcps_stats["median_ms"],
            "feasible": bool(rcps_res.feasible),
            "certification_valid": bool(rcps_cal.certification_valid),
            "threshold": (
                None if not math.isfinite(rcps_res.threshold) else float(rcps_res.threshold)
            ),
        },
        "ltt": {
            "median_ms": ltt_stats["median_ms"],
            "feasible": bool(ltt_res.feasible),
            "certification_valid": bool(ltt_cal.certification_valid),
            "n_valid_thresholds": int(len(ltt_res.valid_thresholds)),
        },
        "fredholm_kkt": {
            "h_periods": h_p,
            "n_assets": n_p,
            "m_scenarios": m_s,
            "median_ms": fk_stats["median_ms"],
            "max_kkt_residual": float(fk_sol.residuals.max_residual),
            "n_iter": int(fk_sol.n_iter),
        },
    }


# ---------------------------------------------------------------------------
# Benchmark 6: intraday_1m_rescue Throughput (1m bars/sec)
# ---------------------------------------------------------------------------


def benchmark_intraday_1m_rescue() -> dict[str, Any]:
    """Benchmark strictly causal FP64 1-minute intraday feature extraction (1m bars/sec)."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        DEFAULT_RESCUE_OUT_ROOT,
        extract_causal_1m_session_features,
    )

    rng = np.random.default_rng(20261203)
    n_sessions = 25
    bars_per_session = 390
    total_bars = n_sessions * bars_per_session

    # 2023-06-15 09:30 EDT = 13:30 UTC
    base_ts = int(np.datetime64("2023-06-15T13:30:00", "ns").astype(np.int64))
    ts_ns = base_ts + np.arange(bars_per_session, dtype=np.int64) * 60_000_000_000

    sessions_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _ in range(n_sessions):
        log_r = rng.normal(0.0, 0.0012, size=bars_per_session)
        close_p = 100.0 * np.exp(np.cumsum(log_r))
        open_p = np.concatenate(([100.0], close_p[:-1]))
        spread = np.abs(rng.normal(0.0, 0.05, size=bars_per_session)) + 0.01
        high_p = np.maximum(open_p, close_p) + spread
        low_p = np.maximum(0.01, np.minimum(open_p, close_p) - spread)
        vol = rng.lognormal(mean=9.0, sigma=0.6, size=bars_per_session)
        sessions_data.append((open_p, high_p, low_p, close_p, vol))

    def _run_25_sessions() -> Any:
        last = None
        for o, h, lo, c, v in sessions_data:
            last = extract_causal_1m_session_features(
                market="US",
                session_date="2023-06-15",
                ts_ns=ts_ns,
                open_p=o,
                high_p=h,
                low_p=lo,
                close_p=c,
                volume=v,
                prev_session_close=100.0,
                enforce_mode_a_seal=True,
            )
        return last

    last_out, stats = measure_wall_and_memory(_run_25_sessions, warmup=1, repeats=3)
    bars_per_sec = (total_bars / stats["median_ms"]) * 1000.0

    # Verify exact RS+ + RS- == RV_1m identity & 0.000e+00 afternoon-mutation invariance
    o0, h0, lo0, c0, v0 = sessions_data[0]
    ref_out = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_ns,
        open_p=o0,
        high_p=h0,
        low_p=lo0,
        close_p=c0,
        volume=v0,
        prev_session_close=100.0,
        enforce_mode_a_seal=True,
    )
    c0_mut = c0.copy()
    v0_mut = v0.copy()
    c0_mut[180:] *= 1.35
    v0_mut[180:] *= 50.0
    h0_mut = np.maximum(h0, c0_mut)
    lo0_mut = np.minimum(lo0, c0_mut)
    mut_out = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_ns,
        open_p=o0,
        high_p=h0_mut,
        low_p=lo0_mut,
        close_p=c0_mut,
        volume=v0_mut,
        prev_session_close=100.0,
        enforce_mode_a_seal=True,
    )
    prefix_drift = float(
        np.max(
            np.abs(
                np.nan_to_num(ref_out.features[:180], nan=0.0)
                - np.nan_to_num(mut_out.features[:180], nan=0.0)
            )
        )
    )
    assert prefix_drift == 0.0, f"1m causal prefix drift: {prefix_drift}"

    manifest_summary: dict[str, Any] = {}
    manifest_1m = DEFAULT_RESCUE_OUT_ROOT / "manifest_1m_sha256.json"
    if manifest_1m.exists():
        raw_m = json.loads(manifest_1m.read_text(encoding="utf-8"))
        cat_s = raw_m.get("catalog_summary", {}) if isinstance(raw_m, dict) else {}
        disk_b = raw_m.get("disk_budget", {}) if isinstance(raw_m, dict) else {}
        n_clean = int(raw_m.get("total_1m_bars_clean", 0)) if isinstance(raw_m, dict) else 0
        n_quar = int(raw_m.get("total_1m_bars_quarantined", 0)) if isinstance(raw_m, dict) else 0
        n_excl = (
            int(raw_m.get("total_1m_bars_mode_a_boundary_excluded", 0))
            if isinstance(raw_m, dict)
            else 0
        )
        n_total = int(cat_s.get("unique_1m_total_rows", 0))
        manifest_summary = {
            "manifest_exists": True,
            "unique_1m_files": int(cat_s.get("unique_1m_count", 0)),
            "unique_1m_total_rows": n_total,
            "total_1m_bars_clean": n_clean,
            "total_1m_bars_quarantined": n_quar,
            "total_1m_bars_mode_a_boundary_excluded": n_excl,
            "bar_conservation_exact": (n_clean + n_quar + n_excl) == n_total and n_total > 0,
            "n_artifact_hashes": len(raw_m.get("all_artifact_hashes", {}))
            if isinstance(raw_m, dict)
            else 0,
            "total_written_bytes": int(disk_b.get("total_written_bytes", 0)),
            "total_written_mib": float(disk_b.get("total_written_mib", 0.0)),
            "elapsed_seconds": float(raw_m.get("elapsed_seconds", 0.0))
            if isinstance(raw_m, dict)
            else 0.0,
        }

    return {
        "n_sessions": n_sessions,
        "bars_per_session": bars_per_session,
        "total_1m_bars": total_bars,
        "n_features_per_bar": int(last_out.features.shape[1]),
        "median_ms": stats["median_ms"],
        "bars_per_sec": bars_per_sec,
        "tracemalloc_peak_mib": stats["tracemalloc_peak_mib"],
        "causal_prefix_drift": prefix_drift,
        "disk_rescue_manifest": manifest_summary,
    }


# ---------------------------------------------------------------------------
# Benchmark 7: MultiScaleContextRouter (12 Horizons) & ZeroNoisePurifier
# ---------------------------------------------------------------------------


def benchmark_multiscale_ctx_and_purifier() -> dict[str, Any]:
    """Benchmark Hawkes O(T), 12-horizon MultiScaleContextRouter, and RMT/FFD purifier."""
    from mars_titan.v15.contracts.types import DataMode, MarketId
    from mars_titan.v15.data_pipeline.multiscale_phd_context import (
        MultiScaleContextRouter,
        MultiScaleContextStreams,
        hawkes_causal_intensity_fp64,
    )
    from mars_titan.v15.data_pipeline.zero_noise_purifier import (
        causal_hampel_mad_filter_fp64,
        fracdiff_ffd_causal_fp64,
        rmt_mp_denoise_causal_fp64,
    )

    rng = np.random.default_rng(20261203)
    n_events = 10_000
    dt_ns = rng.integers(1_000_000_000, 60_000_000_000, size=n_events, dtype=np.int64)
    ev_ts = 1_672_531_200_000_000_000 + np.cumsum(dt_ns)
    ev_marks = rng.exponential(1.0, size=n_events)
    _, hk_stats = measure_wall_and_memory(
        lambda: hawkes_causal_intensity_fp64(ev_ts, ev_marks, times_are_ns=True),
        warmup=1,
        repeats=5,
    )

    dec_ns = int(ev_ts[250])
    daily_ts = dec_ns - np.arange(80, 0, -1, dtype=np.int64) * 86_400_000_000_000
    daily_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=80)))
    daily_o = daily_c * np.exp(rng.normal(0.0, 0.003, size=80))
    streams = MultiScaleContextStreams(
        hawkes_event_ts_ns=ev_ts[:250],
        hawkes_marks=ev_marks[:250],
        daily_avail_ts_ns=daily_ts,
        daily_open_avail_ts_ns=daily_ts - 6 * 3600 * 1_000_000_000,
        daily_close_avail_ts_ns=daily_ts,
        daily_open=daily_o,
        daily_close=daily_c,
        vol_avail_ts_ns=daily_ts,
        vix=18.0 + rng.normal(0.0, 1.5, size=80),
        rv_21d_ann=15.0 + rng.normal(0.0, 1.0, size=80),
        vix3m=20.0 + rng.normal(0.0, 1.2, size=80),
    )
    router = MultiScaleContextRouter()
    ctx_out, ctx_stats = measure_wall_and_memory(
        lambda: router.route(
            streams,
            decision_ts_ns=dec_ns,
            market_id=MarketId.US_EQ,
            data_mode=DataMode.MODE_A_PRE2024,
        ),
        warmup=2,
        repeats=10,
    )
    assert ctx_out.tensor.shape == (12, 36)
    assert np.isfinite(ctx_out.tensor).all()

    # RMT MP full-rank denoiser (T=500, N=64) + FFD (T=2000) + Causal Hampel (T=2000, F=16)
    x_rmt = rng.normal(0.0, 1.0, size=(500, 64))
    rmt_res, rmt_stats = measure_wall_and_memory(
        lambda: rmt_mp_denoise_causal_fp64(x_rmt, method="constant_residual"),
        warmup=1,
        repeats=5,
    )
    price_2k = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=2000)))
    _, ffd_stats = measure_wall_and_memory(
        lambda: fracdiff_ffd_causal_fp64(price_2k, d=0.35, thresh=1e-4, max_width=128),
        warmup=1,
        repeats=10,
    )
    x_hampel = rng.normal(0.0, 1.0, size=(2000, 16))
    _, hampel_stats = measure_wall_and_memory(
        lambda: causal_hampel_mad_filter_fp64(x_hampel, window=21),
        warmup=1,
        repeats=5,
    )

    return {
        "hawkes_10k_events_median_ms": hk_stats["median_ms"],
        "hawkes_events_per_sec": (n_events / hk_stats["median_ms"]) * 1000.0,
        "multiscale_router_12h_median_ms": ctx_stats["median_ms"],
        "multiscale_router_shape": list(ctx_out.tensor.shape),
        "rmt_mp_500x64_median_ms": rmt_stats["median_ms"],
        "rmt_mp_trace_err": float(rmt_res.trace_cov_abs_error),
        "ffd_2k_median_ms": ffd_stats["median_ms"],
        "causal_hampel_2kx16_median_ms": hampel_stats["median_ms"],
    }


# ---------------------------------------------------------------------------
# Report Generation (JSON + Markdown)
# ---------------------------------------------------------------------------


def render_markdown_report(
    payload: dict[str, Any],
    e2e_summary: dict[str, Any] | None = None,
) -> str:
    """Render 100% real measured benchmark & QA report to Markdown."""
    host = payload["host"]
    audit = payload["static_audit"]
    ws = payload["world_sim_core"]
    exp_b = payload["exp_neg_q32"]
    ca = payload["cross_asset_attention"]
    ssa = payload["dual_axis_ssa"]
    cdi = payload["causal_derived_indices"]
    stat = payload["stat_certification"]
    m1 = payload["intraday_1m_rescue"]
    ms = payload["multiscale_ctx_and_purifier"]

    lines: list[str] = [
        "# MARS-TITAN V15 Tier A — Bare-Metal Performance, Precision & Static QA Report",
        "",
        f"- **Generated (UTC):** `{host['timestamp_utc']}`",
        f"- **Git Branch / SHA:** `{host['git_branch']}` @ `{host['git_sha']}`",
        f"- **Host / Architecture:** `{host['hostname']}` (`{host['machine']}`, "
        f"`{host['cpu_count']}` logical CPUs, `OMP_NUM_THREADS={host['omp_num_threads']}`, "
        f'`CUDA_VISIBLE_DEVICES="{host["cuda_visible_devices"]}"`)',
        f"- **Runtime Stack:** Python `{host['python_version']}`, NumPy `{host['numpy_version']}`, "
        f"PyTorch `{host['torch_version']}` (strict IEEE FP32/FP64, TF32/autocast disabled)",
        "",
        "---",
        "",
        "## 1. Bare-Metal C++20 `libv15_world_sim_core.so` vs Python Exact Mirror (`0-Bit` Parity)",
        "",
        "| `N` Assets | C++20 Median (ms) | C++20 `steps/sec` | C++20 `ns/asset-step` | "
        "Python Median (ms) | Python `ns/asset-step` | Speedup (C++20 / Py) | "
        "`0-Bit` SHA-256 Parity |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in ws["results"]:
        lines.append(
            f"| `{r['n_assets']:,}` | `{r['cpp_median_ms']:.4f}` | "
            f"`{r['cpp_steps_per_sec']:,.1f}` | "
            f"`{r['cpp_ns_per_asset_step']:.1f}` | `{r['py_median_ms']:.3f}` | "
            f"`{r['py_ns_per_asset_step']:,.1f}` | **`{r['speedup_cpp_over_py']:.1f}x`** | "
            f"`PASS` (`{r['sha256_digest'][:16]}...`) |"
        )
    g10 = ws.get("canonical_10step_golden", {})
    if g10:
        lines.extend(
            [
                "",
                f"- **Canonical 10-Step 3-Market L2-Book + Corp-Action Golden SHA-256 "
                f"(C++20 == Python):** `{g10['cpp20_sha256']}` (`EXACT={g10['exact_match']}`)",
            ]
        )

    ulp = exp_b["ulp_audit"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Exhaustive `exp_neg_q32` 100,000-Point Stratified Sweep (`max_ulp <= 1`)",
            "",
            f"- **Points Evaluated:** `{ulp['n_points']:,}` stratified across "
            "`[0, 33*ln(2)]` + overflow",
            f"- **Max ULP Error (IEEE FP64 + 60-digit `Decimal` confirmed):** "
            f"**`{ulp['max_ulp']}`** "
            f"(`0-ULP`: `{ulp['ulp_0_count']:,}`, `1-ULP`: `{ulp['ulp_1_count']:,}`, "
            f"`>1-ULP`: `{ulp['ulp_gt_1_count']}`, "
            f"`Decimal-60` confirmed: `{ulp['decimal_confirmed_points']:,}`)",
            f"- **C++20 Bare-Metal Throughput:** "
            f"**`{exp_b['cpp20_native_mops_sec']:.2f} Mops/sec`** "
            f"(`{exp_b['cpp20_native_ns_per_op']:.2f} ns/op`, "
            f"`{exp_b['cpp20_native_repeats']}x` sweep)",
            f"- **`ctypes` Bridge / Python Mirror Throughput:** "
            f"`{exp_b['ctypes_bridge_mops_sec']:.2f}` / "
            f"`{exp_b['python_mirror_mops_sec']:.2f} Mops/sec` "
            f"(**`{exp_b['cpp_vs_py_speedup']:.1f}x`** C++20 native speedup; "
            "100,000/100,000 `0-bit` match)",
            "",
            "| Vector | Input Hex | Expected Hex | C++20 Hex | Python Hex | Match |",
            "|---|---|---|---|---|---|",
        ]
    )
    for g in exp_b["golden_vectors"]:
        lines.append(
            f"| `{g['label']}` | `{g['x_hex']}` | `{g['expected_hex']}` | `{g['cpp_hex']}` | "
            f"`{g['py_hex']}` | `EXACT` |"
        )

    p10 = ca["peak_10370"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. `CrossAssetAttention` Patched Tiled Path "
            "(`N = 10,370` OOM Elimination & `N <= 2048` Regression)",
            "",
            f"- **Legacy Dense `N=10,370` (`H=4`, logits + weights FP32):** "
            f"`{p10['legacy_dense_logits_weights_mib']:,.2f} MiB` (`3.205 GiB`)",
            f"- **Patched Tiled `N=10,370` (`H=4, D=256`) Standalone Peak RSS (`VmHWM`):** "
            f"**`{p10['patched_tiled_standalone_vm_hwm_mib']:.2f} MiB`** "
            f"(`ru_maxrss={p10['patched_tiled_standalone_ru_maxrss_mib']:.2f} MiB`, "
            f"RSS delta=`{p10['patched_tiled_rss_delta_mib']:.2f} MiB`, "
            f"`tracemalloc` peak=`{p10['patched_tiled_tracemalloc_peak_mib']:.3f} MiB`)",
            f"- **Patched Tiled `N=10,370` Median Latency:** "
            f"**`{p10['patched_tiled_median_ms']:.2f} ms`** "
            f"(OOM eliminated: `{p10['oom_eliminated']}`)",
            f"- **Partial-Tile `N=2,049` Max Abs Err vs Dense FP32 Reference:** "
            f"`{ca['tiled_n2049_partial_tile_max_abs_err']:.3e}` (`<= 1e-5` PASS)",
            f"- **`N <= 2048` Regression (`N in {{1, 17, 64, 512, 2048}}`):** "
            f"**`0.00e+00`** bit-exact (`all_bit_exact={ca['all_n_le_2048_bit_exact']}`)",
            "",
            "---",
            "",
            "## 4. Dual-Axis SSA (`T-SSA` & `CS-SSA`) Latency, Memory & FP64 Parity (`<= 1e-6`)",
            "",
            "| Kernel | Shape | Mode | Median (ms) | `tracemalloc` (MiB) | "
            "`max_abs_err` vs FP64 | `W_out=0` / `enabled=False` |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for r in ssa["t_ssa"]:
        err_s = (
            "N/A (perf)"
            if r["max_abs_err_vs_fp64"] is None
            else f"`{r['max_abs_err_vs_fp64']:.3e}`"
        )
        lines.append(
            f"| `T-SSA` | `B=1, T={r['seq_len']}, D={r['d_model']}` | `{r['mode']}` | "
            f"`{r['median_ms']:.2f}` | `{r['tracemalloc_peak_mib']:.3f}` | {err_s} | "
            f"`{r['single_zero_init_diff']:.1e}` / `{r['off_switch_diff']:.1e}` |"
        )
    for r in ssa["cs_ssa"]:
        lines.append(
            f"| `CS-SSA` | `N={r['n_assets']}, D={r['d_model']}` | `{r['mode']}` | "
            f"`{r['median_ms']:.2f}` | `{r['tracemalloc_peak_mib']:.3f}` | "
            f"`{r['max_abs_err_vs_fp64']:.3e}` | "
            f"`{r['single_zero_init_diff']:.1e}` / `{r['off_switch_diff']:.1e}` |"
        )
    cs10 = ssa["cs_ssa_peak_10370"]
    lines.append(
        f"| `CS-SSA` (Peak Isolated) | "
        f"`N={cs10['n_assets']:,}, D={cs10['d_model']}, H={cs10['n_heads']}` | "
        f"`sparse` | **`{cs10['median_ms']:.2f}`** | `{cs10['tracemalloc_peak_mib']:.3f}` "
        f"(Standalone `VmHWM={cs10['standalone_vm_hwm_mib']:.2f} MiB`) | `OOM-free` | `PASS` |"
    )

    fk = stat["fredholm_kkt"]
    spa = stat["hansen_spa"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. `CausalDerivedIndices` (Real Read-Only Slice), "
            "`StatCertificationEngineV15` & `Fredholm` KKT",
            "",
            f"- **Real Read-Only US Panel Slice "
            f"(`{cdi['t_sessions']} sessions x {cdi['n_assets']} assets` = "
            f"`{cdi['asset_sessions']:,}` asset-sessions, strictly `< 2024-01-01`):** "
            f"**`{cdi['median_ms']:.2f} ms`** "
            f"(**`{cdi['asset_sessions_per_sec']:,.0f}` asset-sessions/sec**, "
            f"`tracemalloc` peak=`{cdi['tracemalloc_peak_mib']:.2f} MiB`, "
            f"LOO self-leakage=`{cdi['loo_self_leakage_drift']:.1e}`)",
            f"- **Zero-`arch` Proof (`StatCertificationEngineV15`):** "
            f"`'arch' not in sys.modules == {stat['zero_arch_in_sys_modules']}`",
            "",
            "| Engine / Estimator | Workload | Median (ms) | Key Output / Invariant |",
            "|---|---|---:|---|",
            f"| `Lo-2002` Sharpe | `T={stat['n_obs']}, q=252` | "
            f"`{stat['lo_2002']['median_ms']:.3f}` | "
            f"`SR_lo={stat['lo_2002']['sharpe_lo']:.3f}`, "
            f"`eta={stat['lo_2002']['eta_lo']:.2f}` |",
            f"| `DSR-EO` (Exact Atom) | `M=100` trials + atom | "
            f"`{stat['dsr_eo']['median_ms']:.3f}` | "
            f"`DSR={stat['dsr_eo']['dsr_eo']:.4e}`, `p={stat['dsr_eo']['p_value']:.4f}` |",
            f"| `Hansen SPA` | `T={stat['n_obs']}, K={stat['n_models']}, "
            f"B={stat['n_bootstrap']}` | `{spa['median_ms']:.2f}` | "
            f"`p_l/p_c/p_u={spa['p_lower']:.4f}/{spa['p_consistent']:.4f}/"
            f"{spa['p_upper']:.4f}` |",
            f"| `White RC` | `T={stat['n_obs']}, K={stat['n_models']}, "
            f"B={stat['n_bootstrap']}` | `{stat['white_rc']['median_ms']:.2f}` | "
            f"`p={stat['white_rc']['p_value']:.4f}` |",
            f"| `Romano-Wolf StepM` | `T={stat['n_obs']}, K={stat['n_models']}, "
            f"B={stat['n_bootstrap']}` | `{stat['romano_wolf_stepm']['median_ms']:.2f}` | "
            f"`rejected={stat['romano_wolf_stepm']['n_rejected']}` |",
            f"| `WWZ26` E-Backtest | `T={stat['n_obs']}, p_tail=0.05` | "
            f"`{stat['wwz26']['median_ms']:.3f}` | "
            f"`max_wealth={stat['wwz26']['max_wealth']:.4f}`, "
            f"`rejected={stat['wwz26']['rejected_h0']}` |",
            f"| `FZ0` Joint `(VaR, ES)` | `T={stat['n_obs']}, L_min=-10` | "
            f"`{stat['fz0']['median_ms']:.3f}` | "
            f"`c0={stat['fz0']['shift_c0']:.1f}`, "
            f"`min_ES_shift={stat['fz0']['min_shifted_es']:.3f} >= 1.0` |",
            f"| `RCPS` / `LTT` | `600` obs, `17` grid | `{stat['rcps']['median_ms']:.3f}` / "
            f"`{stat['ltt']['median_ms']:.3f}` | Embargoed block Empirical-Bernstein |",
            f"| `Fredholm` Joint KKT | `H={fk['h_periods']}, "
            f"N={fk['n_assets']}, M={fk['m_scenarios']}` | "
            f"`{fk['median_ms']:.2f}` | "
            f"`max_kkt_res={fk['max_kkt_residual']:.2e} <= 1e-12` |",
            "",
            "---",
            "",
            "## 6. `intraday_1m_rescue`, `MultiScaleContextRouter` (12 Horizons) "
            "& `ZeroNoisePurifier`",
            "",
            f"- **`intraday_1m_rescue` Causal FP64 Extractor "
            f"(`{m1['n_sessions']} x {m1['bars_per_session']}` = "
            f"`{m1['total_1m_bars']:,}` 1m bars, `{m1['n_features_per_bar']}` features/bar):** "
            f"**`{m1['bars_per_sec']:,.1f}` `1m` bars/sec** (`{m1['median_ms']:.2f} ms`, "
            f"causal prefix afternoon-mutation drift=`{m1['causal_prefix_drift']:.1e}`)",
            f"- **`Hawkes` `O(T)` Intensity (`10,000` events):** "
            f"`{ms['hawkes_10k_events_median_ms']:.2f} ms` "
            f"(**`{ms['hawkes_events_per_sec']:,.0f}` events/sec**)",
            f"- **`MultiScaleContextRouter` (`12` horizons x `36` channels):** "
            f"`{ms['multiscale_router_12h_median_ms']:.3f} ms`",
            f"- **`ZeroNoisePurifier`:** `RMT MP (500x64)` = "
            f"`{ms['rmt_mp_500x64_median_ms']:.2f} ms` "
            f"(`tr_err={ms['rmt_mp_trace_err']:.1e}`), "
            f"`FFD (2,000)` = `{ms['ffd_2k_median_ms']:.3f} ms`, "
            f"`Causal Hampel (2,000x16)` = `{ms['causal_hampel_2kx16_median_ms']:.2f} ms`",
            "",
            "---",
            "",
            "## 7. Static Zero-Stub, Zero-`arch`, `#1934` Precision & Transversal E2E QA Summary",
            "",
            f"- **Tier A Static Audit (excluding `tier_b/`):** `{audit['python_files_scanned']}` "
            f"Python files + `{audit['cpp_files_scanned']}` C++20 files "
            f"(`{audit['total_lines_scanned']:,}` lines scanned) -> "
            f"**`{len(audit['violations'])}` stub/marker violations**, "
            f"**`{len(audit['arch_import_violations'])}` `arch` import violations**, "
            f"**`{len(audit['precision_policy_violations'])}` `#1934` low-precision violations** "
            f"(`PASSED={audit['passed']}`)",
        ]
    )

    if m1.get("disk_rescue_manifest", {}).get("manifest_exists"):
        dm = m1["disk_rescue_manifest"]
        lines.append(
            f"- **`intraday_1m_rescue` Full-Disk Rescue Manifest:** "
            f"`{dm.get('unique_1m_total_rows', 0):,}` raw `1m` bars across "
            f"`{dm.get('unique_1m_files', 0)}` archives (`bar_conservation_exact="
            f"{dm.get('bar_conservation_exact', False)}`, "
            f"`{dm.get('n_artifact_hashes', 0)}` non-master SHA-256 artifacts) rescued in "
            f"`{dm.get('elapsed_seconds', 0.0):.1f}s` (`{dm.get('total_written_bytes', 0):,}` B / "
            f"`{dm.get('total_written_mib', 0.0):.3f} MiB`)"
        )

    if e2e_summary:
        lines.append(
            f"- **Transversal E2E Suite (`tests/v15/test_transversal_e2e_invariants.py`):** "
            f"`{e2e_summary.get('summary', 'executed')}`"
        )
    lines.append("")
    return "\n".join(lines)


def _run_e2e_pytest_summary() -> dict[str, Any]:
    """Execute the real transversal E2E suite in a clean subprocess (-W error)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-n",
        "8",
        "--dist=worksteal",
        "-W",
        "error",
        "-q",
        "tests/v15/test_transversal_e2e_invariants.py",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    summary_line = lines[-1] if lines else f"exit_code={proc.returncode}"
    if proc.returncode != 0:
        raise RuntimeError(
            f"Transversal E2E suite failed (exit={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return {
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "elapsed_sec": round(elapsed_s, 3),
        "summary": summary_line,
    }


def run_all_benchmarks(
    json_out: Path,
    report_out: Path,
    *,
    run_e2e: bool = False,
    e2e_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the full CPU bare-metal benchmark suite and emit JSON + Markdown report."""
    host = configure_cpu_strict_fp32()
    audit = run_static_zero_stub_audit()
    assert audit.passed, (
        f"Tier A static audit failed: stubs={len(audit.violations)}, "
        f"arch={len(audit.arch_import_violations)}, "
        f"precision={len(audit.precision_policy_violations)}"
    )

    payload: dict[str, Any] = {
        "host": host,
        "static_audit": {
            "python_files_scanned": audit.python_files_scanned,
            "cpp_files_scanned": audit.cpp_files_scanned,
            "total_lines_scanned": audit.total_lines_scanned,
            "passed": audit.passed,
            "violations": [asdict(v) for v in audit.violations],
            "arch_import_violations": [asdict(v) for v in audit.arch_import_violations],
            "precision_policy_violations": [asdict(v) for v in audit.precision_policy_violations],
        },
        "world_sim_core": benchmark_world_sim_core(),
        "exp_neg_q32": benchmark_exp_neg_q32(),
        "cross_asset_attention": benchmark_cross_asset_attention(),
        "dual_axis_ssa": benchmark_dual_axis_ssa(),
        "causal_derived_indices": benchmark_causal_derived_indices_real_slice(),
        "stat_certification": benchmark_stat_certification_and_fredholm(),
        "intraday_1m_rescue": benchmark_intraday_1m_rescue(),
        "multiscale_ctx_and_purifier": benchmark_multiscale_ctx_and_purifier(),
    }

    e2e_res = _run_e2e_pytest_summary() if run_e2e else e2e_summary
    if e2e_res is not None:
        payload["transversal_e2e"] = e2e_res

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = render_markdown_report(payload, e2e_summary=e2e_res)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(md, encoding="utf-8")
    return payload


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V15 Tier A Bare-Metal Benchmark Suite")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--run-e2e", action="store_true")
    parser.add_argument("--e2e-summary", type=str, default=None)
    parser.add_argument(
        "--isolated",
        choices=("cross_asset_10370", "cs_ssa_10370"),
        default=None,
    )
    args = parser.parse_args(argv)

    if args.isolated == "cross_asset_10370":
        print(json.dumps(_isolated_cross_asset_10370()))
        return 0
    if args.isolated == "cs_ssa_10370":
        print(json.dumps(_isolated_cs_ssa_10370()))
        return 0

    if args.static_only:
        host = configure_cpu_strict_fp32()
        audit = run_static_zero_stub_audit()
        out = {
            "host": host,
            "static_audit": {
                "python_files_scanned": audit.python_files_scanned,
                "cpp_files_scanned": audit.cpp_files_scanned,
                "total_lines_scanned": audit.total_lines_scanned,
                "passed": audit.passed,
                "violations": [asdict(v) for v in audit.violations],
                "arch_import_violations": [asdict(v) for v in audit.arch_import_violations],
                "precision_policy_violations": [
                    asdict(v) for v in audit.precision_policy_violations
                ],
            },
        }
        print(json.dumps(out["static_audit"], indent=2))
        return 0 if audit.passed else 1

    e2e_arg = {"summary": args.e2e_summary} if args.e2e_summary else None
    payload = run_all_benchmarks(
        args.json_out,
        args.report_out,
        run_e2e=bool(args.run_e2e),
        e2e_summary=e2e_arg,
    )
    print(
        f"V15 Tier A bare-metal benchmark complete: JSON={args.json_out}, "
        f"report={args.report_out}, static_passed={payload['static_audit']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

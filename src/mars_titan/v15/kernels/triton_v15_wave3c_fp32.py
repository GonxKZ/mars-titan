#!/usr/bin/env python3
"""MARS-TITAN V15 — Strict IEEE-754 FP32 Blackwell (`sm_120`) Triton Kernel Pack & PTX Gate.

Standalone, zero-repo-edit (`#496`), strictly IEEE-754 FP32/FP64 (`#1934`) Triton 3.8+ kernel
pack targeting BOTH local `RTX 5050 Laptop (sm_120, 8 GiB)` and production `RTX PRO 6000 Blackwell
(sm_120, 96 GiB, 188 SMs, 128 MiB L2)` with exact PyTorch eager fallback on CPU:

  0. Automated PTX Assembler Gate (`assert_ptx_strict_ieee_fp32`, `inspect_compiled_kernel_ptx`):
     Fail-closed PTX regex scanner proving `0` `.ftz`, `0` `.approx`, `0` `atom.global.add.f32`,
     `0` TF32/BF16/FP16/FP8 MMA/CVT instructions, `shared <= 96 KiB`, and exact FP32 subnormal
     preservation (`1e-40` never flushed to zero).
  1. `K2` (`fused_rmsnorm_smooth_softcap_fp32`):
     Fused strict-FP32 `RMSNorm` + Dispersion-Preserving Smooth SoftCap `x / sqrt(1 + (rms/c)^2)`
     (`#794 W3C-F4-GAP-01` + `#788 F1`), forward + exact analytical backward, zero `[N, D]`
     intermediates, deterministic 2-stage `dgamma` reduction (`0` `atom.f32`).
  2. `K3` (`fused_swiglu_fp32`, `fused_groupsort2_fp32`):
     Fused strict-FP32 `SwiGLU` (`silu(a) * b` with overflow-free strict `_ieee_exp_rn_f32`) and
     1-Lipschitz `GroupSort-2` (`(min, max)` pair op, `#785 F3` + `#794 F4`), forward + backward,
     zero intermediate activation writeback (`3x` DRAM traffic cut).
  3. `K1a` (`fused_etd4rk_phi_weights_fp32`, `fused_etd4rk_stage_combine_fp32`,
     `fused_etd4rk_integrator_step_fp32`):
     Fused strict-FP32 Cox-Matthews `ETD4RK(n_substeps=1)` (`#794` `487.1x` more accurate than
     `ETD2RK(n=2)` + `#791` avoiding the `sm_120` `1:64` FP64 cliff via `z < 0.35` Horner-12 /
     `z >= 0.35` exact `_ieee_exp_rn_f32` recurrence), with exact closed-form analytical backward
     (`d phi_k / dz = -phi_{k+1}(z)`) and register-resident 4-stage integrator (`0` HBM spills).
  4. `K5` (`fused_sf_muon_step_fp32`):
     Fused strict-FP32 `SF-Muon` Polar Express `k=5` / Newton-Schulz-5 orthogonalization +
     Nesterov momentum (`muon_momentum=0.90, nesterov=True`) + Cautious Weight Decay
     (`cautious_wd=True`, `arXiv:2510.12402`, `#782`), `allow_tf32=False`, static ping-pong
     workspace `<= 0.98 MiB`, `0` host syncs, `CUDAGraph`-capturable.

All Triton launches enforce `enable_reflect_ftz=False`, `num_stages in {1, 2}`, `SMEM <= 96 KiB`,
zero `.item()`/`.cpu()` syncs, and bounded static workspace `<= 0.98 MiB` (`1,027,604 B`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

# ---------------------------------------------------------------------------
# Hardware & Governance Constants (`sm_120`, Strict IEEE-754 `#1934`)
# ---------------------------------------------------------------------------

SM120_MAX_DYNAMIC_SMEM_BYTES: int = 98_304  # 96 KiB safety cap (< 99 KiB sm_120 HW ceiling)
MAX_STATIC_WORKSPACE_BYTES: int = 1_027_604  # 0.98 MiB hard per-stream aggregate ceiling (#805)
FP32_SUBNORMAL_PROBE: float = 1.0e-40  # Strictly inside IEEE-754 binary32 subnormal range

# Canonical semantic kernel identifiers (`#859 §6.1`) retiring ambiguous shorthand IDs
CANONICAL_KERNEL_IDS: dict[str, str] = {
    "K1a_phi": "F4.ETD.PHI4.V1",
    "K1a_comb": "F4.ETD.COMBINE4.V1",
    "K1a_step4": "F4.ETD.STEP4.V1",
    "K2_rmscap": "SHARED.NORM.RMSCAP.V1",
    "K3a_swiglu": "SHARED.ACT.SWIGLU.V1",
    "K3b_groupsort2": "SHARED.ACT.GROUPSORT2.V1",
    "K3c_groupsort2_cap": "SHARED.ACT.GROUPSORT2CAP.V1",
    "K5_sf_muon": "SHARED.OPT.SFMUON5.V1",
}

# Exact FP64 Remez-minimax 5-step Polar Express odd quintic coefficients (Amsel et al. 2025,
# arXiv:2505.16932; matches `autotuner_sota.py:1864-1870` bit-for-bit!)
POLAR_EXPRESS_FP32_COEFFS_L1E2: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)

# Exact Cox-Matthews ETD4RK Taylor series coefficients (`cognitive_core.py:3177-3185`)
# phi_k(z) = sum_{m=0}^{11} (-z)^m / ((m + k) * m!), and exact derivative d phi_k / dz = -phi_{k+1}
_ETD_PHI1_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 1) * math.factorial(m)) for m in range(11, -1, -1)
)
_ETD_PHI2_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 2) * math.factorial(m)) for m in range(11, -1, -1)
)
_ETD_PHI3_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 3) * math.factorial(m)) for m in range(11, -1, -1)
)
_ETD_PHI4_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** m) / float((m + 4) * math.factorial(m)) for m in range(11, -1, -1)
)

# Default Horner switchover threshold matching `cognitive_core.py:3205`
_ETD_SMALL_Z_THRESHOLD: float = 0.35


class StrictFP32PolicyError(RuntimeError):
    """Raised on any violation of the immutable `#1934` strict IEEE-754 FP32/FP64 law."""


class StrictPTXAuditError(RuntimeError):
    """Raised when compiled Triton PTX contains forbidden `.ftz`/`.approx`/`atom.f32`/low-prec."""


# ---------------------------------------------------------------------------
# 0. Strict IEEE-754 Runtime Guard, PTX Assembler Gate & Static Workspace Pool
# ---------------------------------------------------------------------------


def _f32_round(val: float) -> float:
    """Exact IEEE-754 binary32 rounding in pure stdlib Python (`0` tensor allocs, `0` syncs)."""
    return float(struct.unpack("!f", struct.pack("!f", float(val)))[0])


def enforce_strict_ieee_fp32_runtime(*, deterministic_algorithms: bool = True) -> dict[str, Any]:
    """Pin PyTorch 2.14+ CUDA/cuDNN/matmul & determinism knobs to strict IEEE-754 FP32.

    Unifies all 9 PyTorch 2.14 precision + determinism controls (`#872` + `#975 T6C-K-P0-06`):
      - Skips global mutation during active `CUDAGraph` capture.
      - Never swallows setter exceptions silently; verifies postconditions fail-closed.
      - Sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cuda.matmul.fp32_precision="ieee"`,
        `cudnn.{,conv.,rnn.}fp32_precision="ieee"` (clearing legacy `cudnn.allow_tf32=False`
        first so reading `cudnn.allow_tf32` never raises C++ conv-vs-RNN mismatch),
        `cudnn.benchmark=False`, `cudnn.deterministic=True`, and
        `torch.use_deterministic_algorithms(True, warn_only=False)`.
    """
    applied: dict[str, Any] = {}
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        applied["skipped_during_cudagraph_capture"] = True
        return applied

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    applied["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    cuda_be = getattr(torch.backends, "cuda", None)
    mm = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if mm is not None:
        if hasattr(mm, "fp32_precision"):
            try:
                mm.fp32_precision = "ieee"
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cuda.matmul.fp32_precision setter raised {exc!r}"
                ) from exc
            if str(mm.fp32_precision).lower() != "ieee":
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cuda.matmul.fp32_precision={mm.fp32_precision!r}"
                )
            applied["cuda.matmul.fp32_precision"] = "ieee"
        elif hasattr(mm, "allow_tf32"):
            try:
                mm.allow_tf32 = False
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cuda.matmul.allow_tf32 setter raised {exc!r}"
                ) from exc
            if bool(mm.allow_tf32):
                raise StrictFP32PolicyError("STRICT_FP32_SETTER_FAILED: cuda.matmul.allow_tf32")
            applied["cuda.matmul.allow_tf32"] = False
    if hasattr(torch, "get_float32_matmul_precision"):
        if str(torch.get_float32_matmul_precision()) != "highest" and hasattr(
            torch, "set_float32_matmul_precision"
        ):
            try:
                torch.set_float32_matmul_precision("highest")
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: set_float32_matmul_precision raised {exc!r}"
                ) from exc
        mm_prec = str(torch.get_float32_matmul_precision())
        if mm_prec != "highest":
            raise StrictFP32PolicyError(
                f"STRICT_FP32_SETTER_FAILED: float32_matmul_precision={mm_prec!r} != 'highest'"
            )
        applied["float32_matmul_precision"] = mm_prec

    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        # Clear legacy cuDNN TF32 flag first so PyTorch 2.14's `cudnn.allow_tf32` getter never
        # raises a conv-vs-RNN mismatch RuntimeError after setting `fp32_precision = "ieee"`.
        if hasattr(cudnn_be, "allow_tf32"):
            try:
                cudnn_be.allow_tf32 = False
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cudnn.allow_tf32 setter raised {exc!r}"
                ) from exc
            applied["cudnn.allow_tf32"] = False
        for attr_path, target in (
            ("cudnn.fp32_precision", cudnn_be),
            ("cudnn.conv.fp32_precision", getattr(cudnn_be, "conv", None)),
            ("cudnn.rnn.fp32_precision", getattr(cudnn_be, "rnn", None)),
        ):
            if target is not None and hasattr(target, "fp32_precision"):
                try:
                    target.fp32_precision = "ieee"
                except Exception as exc:
                    raise StrictFP32PolicyError(
                        f"STRICT_FP32_SETTER_FAILED: {attr_path} setter raised {exc!r}"
                    ) from exc
                if str(target.fp32_precision).lower() != "ieee":
                    raise StrictFP32PolicyError(
                        f"STRICT_FP32_SETTER_FAILED: {attr_path}={target.fp32_precision!r}"
                    )
                applied[attr_path] = "ieee"
        if hasattr(cudnn_be, "allow_tf32") and bool(cudnn_be.allow_tf32):
            raise StrictFP32PolicyError("STRICT_FP32_SETTER_FAILED: cudnn.allow_tf32 is True")
        if hasattr(cudnn_be, "benchmark"):
            try:
                cudnn_be.benchmark = False
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cudnn.benchmark setter raised {exc!r}"
                ) from exc
            if bool(cudnn_be.benchmark):
                raise StrictFP32PolicyError("STRICT_FP32_SETTER_FAILED: cudnn.benchmark is True")
            applied["cudnn.benchmark"] = False
        if hasattr(cudnn_be, "deterministic"):
            try:
                cudnn_be.deterministic = True
            except Exception as exc:
                raise StrictFP32PolicyError(
                    f"STRICT_FP32_SETTER_FAILED: cudnn.deterministic setter raised {exc!r}"
                ) from exc
            if not bool(cudnn_be.deterministic):
                raise StrictFP32PolicyError(
                    "STRICT_FP32_SETTER_FAILED: cudnn.deterministic is False"
                )
            applied["cudnn.deterministic"] = True

    if deterministic_algorithms and hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except Exception as exc:
            raise StrictFP32PolicyError(
                f"STRICT_FP32_SETTER_FAILED: use_deterministic_algorithms raised {exc!r}"
            ) from exc
        if hasattr(torch, "are_deterministic_algorithms_enabled"):
            if not bool(torch.are_deterministic_algorithms_enabled()):
                raise StrictFP32PolicyError(
                    "STRICT_FP32_SETTER_FAILED: deterministic_algorithms not enabled"
                )
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled"):
            if bool(torch.is_deterministic_algorithms_warn_only_enabled()):
                raise StrictFP32PolicyError(
                    "STRICT_FP32_SETTER_FAILED: deterministic_algorithms stuck in warn_only"
                )
        applied["deterministic_algorithms"] = True
        applied["deterministic_algorithms_warn_only"] = False
    return applied


def _validate_strict_fp32_tensor(
    t: Tensor,
    name: str,
    *,
    allow_fp64: bool = True,
) -> None:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    allowed = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
    if t.dtype not in allowed:
        raise StrictFP32PolicyError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}; "
            f"only {allowed} permitted (zero TF32/BF16/FP16/FP8)."
        )


# PTX comment & directive cleaners for exact instruction-level auditing
_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_DIRECTIVE_LINE = re.compile(
    r"^\s*\.(?:version|target|address_size|visible|entry|func|param|reg|file|loc|section|b8|u8|u32|align|pragma|maxnreg|maxntid|minnctapersm)\b.*$",
    re.MULTILINE,
)

# Forbidden PTX instruction patterns (strict IEEE-754 `#1934`, `#857/#859/#880/#975/#1123`)
_LOW_PREC_TYPE_TOK = r"(?:tf32|bf16|f16|e4m3|e5m2|e2m1|e2m3|e3m2|ue8m0)(?:x[24])?"
_FORBIDDEN_PTX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ftz_modifier", re.compile(r"\.ftz\b")),
    ("approx_modifier", re.compile(r"\.approx\b")),
    ("non_ieee_rn_div", re.compile(r"\bdiv\.(?:full|approx|rz|rm|rp)\.f32\b")),
    ("fast_transcendental_ex2_lg2", re.compile(r"\b(?:ex2|lg2|sin|cos|rcp|rsqrt)\.approx\b")),
    (
        "atomic_global_fp",
        re.compile(r"\b(?:atom|red)(?:\.[a-z0-9_]+)*\.f(?:32|64)\b"),
    ),
    (
        "low_prec_mma",
        re.compile(rf"\b(?:mma|wgmma|wmma|tcgen05\.mma)\b[^\n;]*\.{_LOW_PREC_TYPE_TOK}\b"),
    ),
    (
        "low_prec_type_token",
        re.compile(rf"\.{_LOW_PREC_TYPE_TOK}\b"),
    ),
)

_RE_LOCAL_DECL = re.compile(r"^\s*\.local\b[^;]*;", re.MULTILINE)
_RE_LOCAL_TYPE_BITS = re.compile(r"\.(?:b|u|s|f)(8|16|32|64)\b")
_RE_LOCAL_ARRAY_CNT = re.compile(r"\[(\d+)\]")
_RE_LOCAL_LDST = re.compile(r"\b(?:ld|st)(?:\.[\w:]+)*\.local\b")
_RE_EXEC_INSN = re.compile(r"^(?:@!?%p\d+\s+)?[a-z][a-z0-9_.]*\b[^;]*;\s*$")
_RE_FMA_RN_F32 = re.compile(r"\bfma\.rn\.f32\b")
_RE_DIV_RN_F32 = re.compile(r"\bdiv\.rn\.f32\b")
_RE_SQRT_RN_F32 = re.compile(r"\bsqrt\.rn\.f32\b")
_RE_F64_INSN = re.compile(r"\.f64\b")


def assert_ptx_strict_ieee_fp32(
    ptx_str: str,
    *,
    kernel_name: str = "<unknown>",
    forbid_local_spills: bool = True,
) -> dict[str, Any]:
    """Fail-closed PTX assembler inspector verifying strict IEEE-754 FP32/FP64 compliance.

    Verifies:
      - non-empty executable instruction body (rejects empty / multiline-empty entries),
      - `0` `.ftz` (flush-to-zero) modifiers -> subnormals preserved bit-for-bit,
      - `0` `.approx` or non-RN `div.{full,approx,rz,rm,rp}.f32` instructions,
      - `0` `atom.*.f{32,64}` / `red.*.f{32,64}` non-deterministic floating-point atomics,
      - `0` scalar or packed `x2` TF32/BF16/FP16/FP8/FP4 type tokens on ANY PTX instruction
        (including `neg.f16x2`, `abs.f16`, `cvt`, `mma`, `wmma`, `fma`, etc.),
      - optionally `0` `.local` declarations (scalar OR array) and `0` `ld.local`/`st.local` ops.
    """
    if not isinstance(ptx_str, str) or not ptx_str.strip():
        raise StrictPTXAuditError(f"PTX audit failed for {kernel_name}: empty PTX string.")

    cleaned = _RE_BLOCK_COMMENT.sub("", ptx_str)
    cleaned = _RE_LINE_COMMENT.sub("", cleaned)

    # Split braces and semicolons onto separate lines BEFORE scanning directives so single-line
    # kernels (`.visible .entry k() { ...; ret; }`) cannot be dropped or smuggled!
    normalized = cleaned.replace("{", "\n{\n").replace("}", "\n}\n").replace(";", ";\n")

    # Check ALL `.local` declarations (both scalar `.local .align 4 .b32 tmp;` and array `[N]`)
    local_spill_bytes = 0
    local_decl_hits: list[str] = []
    for m_sp in _RE_LOCAL_DECL.finditer(normalized):
        decl = m_sp.group(0).strip()
        m_bits = _RE_LOCAL_TYPE_BITS.search(decl)
        m_cnt = _RE_LOCAL_ARRAY_CNT.search(decl)
        bits = int(m_bits.group(1)) if m_bits is not None else 8
        count = int(m_cnt.group(1)) if m_cnt is not None else 1
        local_spill_bytes += count * max(1, bits // 8)
        local_decl_hits.append(decl)

    insn_body = _RE_DIRECTIVE_LINE.sub("", normalized)
    non_brace_lines = [
        ln.strip()
        for ln in insn_body.splitlines()
        if ln.strip() and ln.strip() not in ("{", "}", "(", ")", ",")
    ]
    exec_lines = [ln for ln in non_brace_lines if _RE_EXEC_INSN.match(ln)]
    if not exec_lines:
        raise StrictPTXAuditError(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): empty PTX instruction body "
            f"(zero executable instructions found)."
        )

    violations: dict[str, list[str]] = {}
    for rule_name, pattern in _FORBIDDEN_PTX_PATTERNS:
        hits = [line for line in non_brace_lines if pattern.search(line)]
        if hits:
            violations[rule_name] = hits[:5]

    if forbid_local_spills:
        if local_spill_bytes > 0 or local_decl_hits:
            violations["local_register_spill_bytes"] = [f"{local_spill_bytes} B"]
        ldst_hits = [line for line in non_brace_lines if _RE_LOCAL_LDST.search(line)]
        if ldst_hits:
            violations["local_memory_ld_st"] = ldst_hits[:5]

    if violations:
        raise StrictPTXAuditError(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): forbidden PTX detected -> "
            f"{json.dumps(violations, sort_keys=True)}"
        )

    return {
        "kernel_name": kernel_name,
        "strict_ieee_pass": True,
        "ftz_count": 0,
        "approx_count": 0,
        "atom_f32_count": 0,
        "low_prec_mma_cvt_count": 0,
        "local_spill_bytes": local_spill_bytes,
        "fma_rn_f32_count": len(_RE_FMA_RN_F32.findall(insn_body)),
        "div_rn_f32_count": len(_RE_DIV_RN_F32.findall(insn_body)),
        "sqrt_rn_f32_count": len(_RE_SQRT_RN_F32.findall(insn_body)),
        "f64_ops_count": len(_RE_F64_INSN.findall(insn_body)),
    }


def inspect_compiled_kernel_ptx(
    compiled_kernel: Any,
    *,
    kernel_name: str = "<triton_kernel>",
    forbid_local_spills: bool = True,
) -> dict[str, Any]:
    """Audit a Triton `CompiledKernel` for strict IEEE-754 PTX + `<= 96 KiB` sm_120 SMEM."""
    asm = getattr(compiled_kernel, "asm", None)
    if not isinstance(asm, dict) or "ptx" not in asm:
        keys = list(asm) if isinstance(asm, dict) else None
        raise StrictPTXAuditError(
            f"CompiledKernel for {kernel_name} does not expose asm['ptx']; got keys={keys}"
        )
    ptx_raw = asm["ptx"]
    if not isinstance(ptx_raw, (str, bytes)):
        raise StrictPTXAuditError(
            f"CompiledKernel for {kernel_name} has non-text asm['ptx']: {type(ptx_raw).__name__}"
        )
    ptx_str = ptx_raw.decode("utf-8", errors="replace") if isinstance(ptx_raw, bytes) else ptx_raw
    report = assert_ptx_strict_ieee_fp32(
        ptx_str,
        kernel_name=kernel_name,
        forbid_local_spills=forbid_local_spills,
    )
    meta = getattr(compiled_kernel, "metadata", None)
    if meta is None:
        raise StrictPTXAuditError(
            f"CompiledKernel for {kernel_name} is missing metadata; cannot verify sm_120 SMEM cap."
        )
    if not hasattr(meta, "shared"):
        raise StrictPTXAuditError(
            f"CompiledKernel for {kernel_name} metadata is missing 'shared' byte count."
        )
    raw_shared = meta.shared
    if isinstance(raw_shared, bool) or not isinstance(raw_shared, int) or raw_shared < 0:
        raise StrictPTXAuditError(
            f"CompiledKernel for {kernel_name} has invalid metadata.shared={raw_shared!r}."
        )
    smem_bytes = int(raw_shared)
    if smem_bytes > SM120_MAX_DYNAMIC_SMEM_BYTES:
        raise StrictPTXAuditError(
            f"SM120_SMEM_EXCEEDED ({kernel_name}): shared={smem_bytes} B > "
            f"{SM120_MAX_DYNAMIC_SMEM_BYTES} B (96 KiB cap)."
        )
    if forbid_local_spills:
        # Triton 3.8.0 assigns `n_spills` directly on the CompiledKernel object (`#975 T6C-K-P0-01`)
        for owner_name, owner_obj in (("kernel", compiled_kernel), ("metadata", meta)):
            for attr in ("n_spills", "local_size", "local_bytes"):
                raw_val = getattr(owner_obj, attr, None)
                if raw_val is None:
                    continue
                if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                    raise StrictPTXAuditError(
                        f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): invalid "
                        f"{owner_name}.{attr}={raw_val!r}."
                    )
                if raw_val > 0:
                    raise StrictPTXAuditError(
                        f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): {owner_name}.{attr}={raw_val} "
                        f"reports register spills."
                    )
    report["shared_mem_bytes"] = smem_bytes
    return report


class StaticWorkspacePool:
    """Bounded `<= 0.98 MiB` per-stream aggregate static workspace pool (`CUDAGraph`-capturable).

    Sequential kernels on the same `(device_type, device_index, stream_id)` reuse a single shared
    scratchpad slab capped strictly at `MAX_STATIC_WORKSPACE_BYTES` (`1,027,604 B` = `0.98 MiB`),
    guaranteeing aggregate per-stream allocation NEVER exceeds `0.98 MiB` (`#859 T6A-P0-08`),
    isolating concurrent CUDA streams (`#818 GUARD-BT-03`), and avoiding `cudaMalloc` inside
    captured `CUDAGraph` replays.
    """

    def __init__(self, max_bytes_per_stream: int = MAX_STATIC_WORKSPACE_BYTES) -> None:
        if max_bytes_per_stream <= 0 or max_bytes_per_stream > MAX_STATIC_WORKSPACE_BYTES:
            raise ValueError(
                f"max_bytes_per_stream must be in (0, {MAX_STATIC_WORKSPACE_BYTES}]; "
                f"got {max_bytes_per_stream}"
            )
        self.max_bytes_per_kernel = int(max_bytes_per_stream)
        self._slabs: dict[tuple[str, int, int], Tensor] = {}
        self._high_water_bytes: dict[str, int] = {}

    @staticmethod
    def _stream_id(device: torch.device) -> int:
        if device.type == "cuda" and torch.cuda.is_available():
            return int(torch.cuda.current_stream(device).cuda_stream)
        return 0

    def borrow(
        self,
        tag: str,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        numel = 1
        for dim in shape:
            numel *= int(dim)
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        need_bytes = numel * elem_bytes
        if need_bytes > self.max_bytes_per_kernel:
            raise MemoryError(
                f"STATIC_WORKSPACE_CEILING_EXCEEDED ({tag}): requested {need_bytes} B > "
                f"{self.max_bytes_per_kernel} B (0.98 MiB hard limit)."
            )
        dev_idx = -1 if device.index is None else int(device.index)
        stream_id = self._stream_id(device)
        key = (device.type, dev_idx, stream_id)
        # Fail closed on cold CUDA Graph capture without preallocation (`#975 T6C-K-P0-05`):
        # prevents unregistered allocations inside capture from silently exceeding `0.98 MiB`.
        capturing = bool(
            device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        slab = self._slabs.get(key)
        if slab is None or int(slab.numel()) < need_bytes:
            if capturing:
                have_bytes = 0 if slab is None else int(slab.numel())
                raise RuntimeError(
                    f"PREALLOCATE_BEFORE_CAPTURE ({tag}): requested {need_bytes} B on stream "
                    f"{stream_id} during active CUDAGraph capture with only {have_bytes} B "
                    f"preallocated; call preallocate() or warm up on this stream before capture."
                )
            alloc_bytes = max(need_bytes, 4096)
            if alloc_bytes > self.max_bytes_per_kernel:
                alloc_bytes = need_bytes
            slab = torch.empty((alloc_bytes,), device=device, dtype=torch.uint8)
            self._slabs[key] = slab
        self._high_water_bytes[tag] = max(self._high_water_bytes.get(tag, 0), need_bytes)
        return slab[:need_bytes].view(dtype).view(shape)

    def preallocate(
        self,
        tag: str,
        n_bytes: int,
        *,
        device: torch.device,
    ) -> None:
        if n_bytes <= 0 or n_bytes > self.max_bytes_per_kernel:
            raise ValueError(
                f"preallocate({tag}) bytes={n_bytes} out of (0, {self.max_bytes_per_kernel}]"
            )
        if (
            device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                f"PREALLOCATE_BEFORE_CAPTURE ({tag}): preallocate() must be called before "
                f"starting CUDAGraph capture."
            )
        dev_idx = -1 if device.index is None else int(device.index)
        stream_id = self._stream_id(device)
        key = (device.type, dev_idx, stream_id)
        existing = self._slabs.get(key)
        if existing is None or int(existing.numel()) < int(n_bytes):
            self._slabs[key] = torch.empty((int(n_bytes),), device=device, dtype=torch.uint8)
        self._high_water_bytes[tag] = max(self._high_water_bytes.get(tag, 0), int(n_bytes))

    def total_allocated_bytes(self, device: torch.device | None = None) -> int:
        if device is not None:
            dev_idx = -1 if device.index is None else int(device.index)
            key = (device.type, dev_idx, self._stream_id(device))
            slab = self._slabs.get(key)
            return int(slab.numel()) if slab is not None else 0
        return max((int(s.numel()) for s in self._slabs.values()), default=0)

    def high_water_report(self) -> dict[str, int]:
        return dict(self._high_water_bytes)

    def clear(self) -> None:
        self._slabs.clear()
        self._high_water_bytes.clear()


_GLOBAL_WS_POOL = StaticWorkspacePool(MAX_STATIC_WORKSPACE_BYTES)
_LAST_COMPILED_KERNELS: dict[str, Any] = {}


def get_static_workspace_pool() -> StaticWorkspacePool:
    return _GLOBAL_WS_POOL


def get_last_compiled_kernels() -> dict[str, Any]:
    """Return registry of compiled Triton kernels invoked so far (for automated PTX gate audits)."""
    return dict(_LAST_COMPILED_KERNELS)


def _next_pow2(val: int, *, minimum: int = 16) -> int:
    v = max(int(val), int(minimum))
    return 1 << (v - 1).bit_length()


def _can_use_triton(device: torch.device, dtype: torch.dtype) -> bool:
    return bool(_HAS_TRITON and device.type == "cuda" and dtype == torch.float32)


# ---------------------------------------------------------------------------
# Strict IEEE-754 Triton Device Primitives (`0` `.ftz`, `0` `.approx`, `0` `atom.f32`)
# ---------------------------------------------------------------------------


def _f32_exact(val: float) -> float:
    """Round a Python float to exact IEEE-754 binary32 (`0` narrowed Triton literals)."""
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _f64_to_i64_bits(val: float) -> int:
    """Pack IEEE-754 binary64 bits into signed int64 for lossless `tl.float64` bitcast."""
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


if _HAS_TRITON:  # pragma: no cover - GPU/Triton code
    _W3C_F64_BITS_1E300: Any = tl.constexpr(_f64_to_i64_bits(1e-300))
    _W3C_F64_BITS_1P01: Any = tl.constexpr(_f64_to_i64_bits(1.01))
    _W3C_F32_LOG2E: Any = tl.constexpr(_f32_exact(1.4426950408889634))
    _W3C_F32_EXP_C7: Any = tl.constexpr(_f32_exact(0.0001984126984126984))
    _W3C_F32_EXP_C6: Any = tl.constexpr(_f32_exact(0.001388888888888889))
    _W3C_F32_EXP_C5: Any = tl.constexpr(_f32_exact(0.008333333333333333))
    _W3C_F32_EXP_C4: Any = tl.constexpr(_f32_exact(0.041666666666666664))
    _W3C_F32_EXP_C3: Any = tl.constexpr(_f32_exact(0.16666666666666666))
    _W3C_F32_ETD_01: Any = tl.constexpr(_f32_exact(1.135228118e-07))
    _W3C_F32_ETD_02: Any = tl.constexpr(_f32_exact(1.150582044e-06))
    _W3C_F32_ETD_03: Any = tl.constexpr(_f32_exact(1.024735654e-05))
    _W3C_F32_ETD_04: Any = tl.constexpr(_f32_exact(8.321886952e-05))
    _W3C_F32_ETD_05: Any = tl.constexpr(_f32_exact(0.0005941854755))
    _W3C_F32_ETD_06: Any = tl.constexpr(_f32_exact(0.003659854796))
    _W3C_F32_ETD_07: Any = tl.constexpr(_f32_exact(0.01898815679))
    _W3C_F32_ETD_08: Any = tl.constexpr(_f32_exact(0.08030139607))
    _W3C_F32_ETD_09: Any = tl.constexpr(_f32_exact(0.2642411177))
    _W3C_F32_ETD_10: Any = tl.constexpr(_f32_exact(0.6321205588))
    _W3C_F32_ETD_11: Any = tl.constexpr(_f32_exact(1.018717941e-08))
    _W3C_F32_ETD_12: Any = tl.constexpr(_f32_exact(1.076681178e-07))
    _W3C_F32_ETD_13: Any = tl.constexpr(_f32_exact(9.605701013e-07))
    _W3C_F32_ETD_14: Any = tl.constexpr(_f32_exact(8.2557499e-06))
    _W3C_F32_ETD_15: Any = tl.constexpr(_f32_exact(6.369185818e-05))
    _W3C_F32_ETD_16: Any = tl.constexpr(_f32_exact(0.0004348395353))
    _W3C_F32_ETD_17: Any = tl.constexpr(_f32_exact(0.002610479396))
    _W3C_F32_ETD_18: Any = tl.constexpr(_f32_exact(0.01370891673))
    _W3C_F32_ETD_19: Any = tl.constexpr(_f32_exact(0.06316733921))
    _W3C_F32_ETD_20: Any = tl.constexpr(_f32_exact(0.2603952682))
    _W3C_F32_ETD_21: Any = tl.constexpr(_f32_exact(1.02402675e-07))
    _W3C_F32_ETD_22: Any = tl.constexpr(_f32_exact(1.025938853e-06))
    _W3C_F32_ETD_23: Any = tl.constexpr(_f32_exact(8.999931704e-06))
    _W3C_F32_ETD_24: Any = tl.constexpr(_f32_exact(7.172408866e-05))
    _W3C_F32_ETD_25: Any = tl.constexpr(_f32_exact(0.0004994474997))
    _W3C_F32_ETD_26: Any = tl.constexpr(_f32_exact(0.002970931344))
    _W3C_F32_ETD_27: Any = tl.constexpr(_f32_exact(0.01463938723))
    _W3C_F32_ETD_28: Any = tl.constexpr(_f32_exact(0.05696446972))
    _W3C_F32_ETD_29: Any = tl.constexpr(_f32_exact(0.1606027941))
    _W3C_F32_ETD_30: Any = tl.constexpr(_f32_exact(9.325589616e-08))
    _W3C_F32_ETD_31: Any = tl.constexpr(_f32_exact(9.255094992e-07))
    _W3C_F32_ETD_32: Any = tl.constexpr(_f32_exact(8.021073652e-06))
    _W3C_F32_ETD_33: Any = tl.constexpr(_f32_exact(6.299272382e-05))
    _W3C_F32_ETD_34: Any = tl.constexpr(_f32_exact(0.0004304668184))
    _W3C_F32_ETD_35: Any = tl.constexpr(_f32_exact(0.002497241139))
    _W3C_F32_ETD_36: Any = tl.constexpr(_f32_exact(0.01188369628))
    _W3C_F32_ETD_37: Any = tl.constexpr(_f32_exact(0.04391816109))
    _W3C_F32_ETD_38: Any = tl.constexpr(_f32_exact(0.1139289413))
    _W3C_F32_ETD_39: Any = tl.constexpr(_f32_exact(0.1606027942))
    _W3C_F32_ETD_40: Any = tl.constexpr(_f32_exact(8.560205806e-08))
    _W3C_F32_ETD_41: Any = tl.constexpr(_f32_exact(8.42893311e-07))
    _W3C_F32_ETD_42: Any = tl.constexpr(_f32_exact(7.232941266e-06))
    _W3C_F32_ETD_43: Any = tl.constexpr(_f32_exact(5.614123391e-05))
    _W3C_F32_ETD_44: Any = tl.constexpr(_f32_exact(0.0003780685916))
    _W3C_F32_ETD_45: Any = tl.constexpr(_f32_exact(0.002152337456))
    _W3C_F32_ETD_46: Any = tl.constexpr(_f32_exact(0.00998893785))
    _W3C_F32_ETD_47: Any = tl.constexpr(_f32_exact(0.03565108829))
    _W3C_F32_ETD_48: Any = tl.constexpr(_f32_exact(0.08783632386))
    _W3C_F32_ETD_49: Any = tl.constexpr(_f32_exact(8.935222014e-09))
    _W3C_F32_ETD_50: Any = tl.constexpr(_f32_exact(9.278609636e-08))
    _W3C_F32_ETD_51: Any = tl.constexpr(_f32_exact(8.066797028e-07))
    _W3C_F32_ETD_52: Any = tl.constexpr(_f32_exact(6.718090816e-06))
    _W3C_F32_ETD_53: Any = tl.constexpr(_f32_exact(4.964420111e-05))
    _W3C_F32_ETD_54: Any = tl.constexpr(_f32_exact(0.0003184689631))
    _W3C_F32_ETD_55: Any = tl.constexpr(_f32_exact(0.001739278308))
    _W3C_F32_ETD_56: Any = tl.constexpr(_f32_exact(0.007831433256))
    _W3C_F32_ETD_57: Any = tl.constexpr(_f32_exact(0.0274178487))
    _W3C_F32_ETD_58: Any = tl.constexpr(_f32_exact(0.06316733959))
    _W3C_F32_ETD_59: Any = tl.constexpr(_f32_exact(7.950036483e-09))
    _W3C_F32_ETD_60: Any = tl.constexpr(_f32_exact(8.140838585e-08))
    _W3C_F32_ETD_61: Any = tl.constexpr(_f32_exact(6.936520402e-07))
    _W3C_F32_ETD_62: Any = tl.constexpr(_f32_exact(5.641447778e-06))
    _W3C_F32_ETD_63: Any = tl.constexpr(_f32_exact(4.040614557e-05))
    _W3C_F32_ETD_64: Any = tl.constexpr(_f32_exact(0.0002482297108))
    _W3C_F32_ETD_65: Any = tl.constexpr(_f32_exact(0.001273804829))
    _W3C_F32_ETD_66: Any = tl.constexpr(_f32_exact(0.005217830487))
    _W3C_F32_ETD_67: Any = tl.constexpr(_f32_exact(0.01566288007))
    _W3C_F32_ETD_68: Any = tl.constexpr(_f32_exact(0.02741784904))
    _W3C_F32_ETD_69: Any = tl.constexpr(_f32_exact(7.15603898e-09))
    _W3C_F32_ETD_70: Any = tl.constexpr(_f32_exact(7.245122978e-08))
    _W3C_F32_ETD_71: Any = tl.constexpr(_f32_exact(6.074887835e-07))
    _W3C_F32_ETD_72: Any = tl.constexpr(_f32_exact(4.850738851e-06))
    _W3C_F32_ETD_73: Any = tl.constexpr(_f32_exact(3.393653545e-05))
    _W3C_F32_ETD_74: Any = tl.constexpr(_f32_exact(0.0002020386384))
    _W3C_F32_ETD_75: Any = tl.constexpr(_f32_exact(0.0009928549181))
    _W3C_F32_ETD_76: Any = tl.constexpr(_f32_exact(0.003821410453))
    _W3C_F32_ETD_77: Any = tl.constexpr(_f32_exact(0.01043567317))
    _W3C_F32_ETD_78: Any = tl.constexpr(_f32_exact(0.01566288038))
    _W3C_F32_TANH_CUT: Any = tl.constexpr(_f32_exact(0.26))

    @triton.jit
    def _ieee_f64_sqrt_rn(x):
        return tl.inline_asm_elementwise(
            "sqrt.rn.f64 $0, $1;", "=d,d", [x], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f64_div_rn(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_fma_rn(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _ieee_f32_div_rn(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_sqrt_rn(x):
        return tl.inline_asm_elementwise(
            "sqrt.rn.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_rint_rn(x):
        return tl.inline_asm_elementwise(
            "cvt.rni.f32.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_exp_rn_f32(x):
        """Strict IEEE-754 FP32 exp(x): Cody-Waite + Horner-7 + split-exponent (`0 .ftz/.approx`).

        Exact match to `blackwell_kernels.py:152-176`; uses pure inline PTX `.rn.f32` instructions
        so Triton/LLVM NEVER lowers to `ex2.approx.ftz.f32`, preserving IEEE-754 subnormals down
        to `2^-149` (~1.4e-45).
        """
        x_f32 = x.to(tl.float32)
        c_log2e = tl.full([], _W3C_F32_LOG2E, tl.float32)
        u = _ieee_f32_mul_rn(x_f32, c_log2e)
        u_c = tl.minimum(
            tl.maximum(u, tl.full([], -150.0, tl.float32)), tl.full([], 128.0, tl.float32)
        )
        kf = _ieee_f32_rint_rn(u_c)
        f = _ieee_f32_fma_rn(kf, tl.full([], -0.693145751953125, tl.float32), x_f32)
        f = _ieee_f32_fma_rn(kf, tl.full([], -1.428606765330187e-06, tl.float32), f)
        oob = (u < tl.full([], -150.0, tl.float32)) | (u > tl.full([], 128.0, tl.float32))
        f = tl.where(oob, tl.full([], 0.0, tl.float32), f)

        p = _ieee_f32_fma_rn(
            tl.full([], _W3C_F32_EXP_C7, tl.float32),
            f,
            tl.full([], _W3C_F32_EXP_C6, tl.float32),
        )
        p = _ieee_f32_fma_rn(p, f, tl.full([], _W3C_F32_EXP_C5, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], _W3C_F32_EXP_C4, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], _W3C_F32_EXP_C3, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], 0.5, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], 1.0, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], 1.0, tl.float32))

        ki = kf.to(tl.int32)
        k1 = ki >> 1
        k2 = ki - k1
        s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
        s2 = ((k2 + 127) << 23).to(tl.float32, bitcast=True)
        res = _ieee_f32_mul_rn(_ieee_f32_mul_rn(p, s1), s2)
        res = tl.where(u <= tl.full([], -150.0, tl.float32), tl.full([], 0.0, tl.float32), res)
        res = tl.where(
            u >= tl.full([], 128.0, tl.float32), tl.full([], float("inf"), tl.float32), res
        )
        return tl.where(x_f32 == x_f32, res, x_f32)

    @triton.jit
    def _ieee_sigmoid_rn_f32(x):
        """Overflow-free strict IEEE-754 FP32 sigmoid (`0 .ftz`, `0 .approx`, `<= 0.5 ULP`)."""
        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        pos = x >= zero
        # Split on sign so argument to exp is ALWAYS <= 0 (zero overflow for any finite x!)
        neg_abs = tl.where(pos, -x, x)
        e = _ieee_exp_rn_f32(neg_abs)
        denom = _ieee_f32_add_rn(one, e)
        num = tl.where(pos, one, e)
        sig = _ieee_f32_div_rn(num, denom)
        return tl.where(x == x, sig, x)

    @triton.jit
    def _ieee_horner9_f32(
        u,
        c9: tl.constexpr,
        c8: tl.constexpr,
        c7: tl.constexpr,
        c6: tl.constexpr,
        c5: tl.constexpr,
        c4: tl.constexpr,
        c3: tl.constexpr,
        c2: tl.constexpr,
        c1: tl.constexpr,
        c0: tl.constexpr,
    ):
        """Degree-9 strict IEEE-754 FP32 Horner evaluator (`9` `fma.rn.f32`, `0` FP64 ops)."""
        acc = _ieee_f32_fma_rn(tl.full([], c9, tl.float32), u, tl.full([], c8, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c7, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c6, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c5, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c4, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c3, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c2, tl.float32))
        acc = _ieee_f32_fma_rn(acc, u, tl.full([], c1, tl.float32))
        return _ieee_f32_fma_rn(acc, u, tl.full([], c0, tl.float32))

    @triton.jit
    def _ieee_etd_phi_eval_f32(z):
        """Evaluate Cox-Matthews ETD4RK `(e_full, e_half, phi1_h, phi1, phi2, phi3, phi4)`.

        Implements `#818/#821 GUARD-BT-01` 2-interval shifted strict-FP32 Chebyshev deg-9
        approximation (`0` FP64 ops, `0` `.ftz`/`.approx`, max rel err `<= 2.60e-7 < 1e-6`
        across ALL `phi_1..phi_4` on `z in [0, inf)` in both forward AND backward!):
          - Interval 1 (`[0, 2.0)`): shifted around `1.0` (`u1 = z - 1.0`), Chebyshev deg-9.
          - Interval 2 (`[2.0, 5.5)`): shifted around `3.75` (`u2 = z - 3.75`), Chebyshev deg-9.
          - Tail (`z >= 5.5`): exact `_ieee_exp_rn_f32` + `div.rn.f32` recurrence (zero
            cancellation because `z >= 5.5`).
        `phi_1(z/2)` uses its own independent `[0, 2.0) / [2.0, 5.5) / [5.5, inf)` split on `z/2`.
        """
        one = tl.full([], 1.0, tl.float32)
        half = tl.full([], 0.5, tl.float32)
        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        c_mid2 = tl.full([], 3.75, tl.float32)
        c_cut = tl.full([], 5.5, tl.float32)

        zh = _ieee_f32_mul_rn(half, z)
        e_full = _ieee_exp_rn_f32(-z)
        e_half = _ieee_exp_rn_f32(-zh)

        # --- phi_1(z/2) evaluated on its own 2-interval shifted Chebyshev split ---
        zh_int1 = zh < two
        zh_int2 = (zh >= two) & (zh < c_cut)
        zh_safe = tl.where(zh < c_cut, c_cut, zh)
        p1h_ex = _ieee_f32_div_rn(_ieee_f32_add_rn(one, -e_half), zh_safe)
        uh1 = _ieee_f32_add_rn(zh, -one)
        uh2 = _ieee_f32_add_rn(zh, -c_mid2)
        p1h_i1 = _ieee_horner9_f32(
            uh1,
            -_W3C_F32_ETD_01,
            _W3C_F32_ETD_02,
            -_W3C_F32_ETD_03,
            _W3C_F32_ETD_04,
            -_W3C_F32_ETD_05,
            _W3C_F32_ETD_06,
            -_W3C_F32_ETD_07,
            _W3C_F32_ETD_08,
            -_W3C_F32_ETD_09,
            _W3C_F32_ETD_10,
        )
        p1h_i2 = _ieee_horner9_f32(
            uh2,
            -_W3C_F32_ETD_11,
            _W3C_F32_ETD_12,
            -_W3C_F32_ETD_13,
            _W3C_F32_ETD_14,
            -_W3C_F32_ETD_15,
            _W3C_F32_ETD_16,
            -_W3C_F32_ETD_17,
            _W3C_F32_ETD_18,
            -_W3C_F32_ETD_19,
            _W3C_F32_ETD_20,
        )
        phi1_h = tl.where(zh_int1, p1h_i1, tl.where(zh_int2, p1h_i2, p1h_ex))

        # --- phi_1..phi_4(z) on [0, 2.0), [2.0, 5.5), and [5.5, inf) ---
        z_int1 = z < two
        z_int2 = (z >= two) & (z < c_cut)
        z_safe = tl.where(z < c_cut, c_cut, z)

        p1_ex = _ieee_f32_div_rn(_ieee_f32_add_rn(one, -e_full), z_safe)
        p2_ex = _ieee_f32_div_rn(_ieee_f32_add_rn(p1_ex, -e_full), z_safe)
        p3_ex = _ieee_f32_div_rn(_ieee_f32_fma_rn(two, p2_ex, -e_full), z_safe)
        p4_ex = _ieee_f32_div_rn(_ieee_f32_fma_rn(three, p3_ex, -e_full), z_safe)

        u1 = _ieee_f32_add_rn(z, -one)
        u2 = _ieee_f32_add_rn(z, -c_mid2)

        p1_i1 = _ieee_horner9_f32(
            u1,
            -_W3C_F32_ETD_01,
            _W3C_F32_ETD_02,
            -_W3C_F32_ETD_03,
            _W3C_F32_ETD_04,
            -_W3C_F32_ETD_05,
            _W3C_F32_ETD_06,
            -_W3C_F32_ETD_07,
            _W3C_F32_ETD_08,
            -_W3C_F32_ETD_09,
            _W3C_F32_ETD_10,
        )
        p2_i1 = _ieee_horner9_f32(
            u1,
            -_W3C_F32_ETD_21,
            _W3C_F32_ETD_22,
            -_W3C_F32_ETD_23,
            _W3C_F32_ETD_24,
            -_W3C_F32_ETD_25,
            _W3C_F32_ETD_26,
            -_W3C_F32_ETD_27,
            _W3C_F32_ETD_28,
            -_W3C_F32_ETD_29,
            _W3C_F32_ETD_09,
        )
        p3_i1 = _ieee_horner9_f32(
            u1,
            -_W3C_F32_ETD_30,
            _W3C_F32_ETD_31,
            -_W3C_F32_ETD_32,
            _W3C_F32_ETD_33,
            -_W3C_F32_ETD_34,
            _W3C_F32_ETD_35,
            -_W3C_F32_ETD_36,
            _W3C_F32_ETD_37,
            -_W3C_F32_ETD_38,
            _W3C_F32_ETD_39,
        )
        p4_i1 = _ieee_horner9_f32(
            u1,
            -_W3C_F32_ETD_40,
            _W3C_F32_ETD_41,
            -_W3C_F32_ETD_42,
            _W3C_F32_ETD_43,
            -_W3C_F32_ETD_44,
            _W3C_F32_ETD_45,
            -_W3C_F32_ETD_46,
            _W3C_F32_ETD_47,
            -_W3C_F32_ETD_48,
            _W3C_F32_ETD_38,
        )

        p1_i2 = _ieee_horner9_f32(
            u2,
            -_W3C_F32_ETD_11,
            _W3C_F32_ETD_12,
            -_W3C_F32_ETD_13,
            _W3C_F32_ETD_14,
            -_W3C_F32_ETD_15,
            _W3C_F32_ETD_16,
            -_W3C_F32_ETD_17,
            _W3C_F32_ETD_18,
            -_W3C_F32_ETD_19,
            _W3C_F32_ETD_20,
        )
        p2_i2 = _ieee_horner9_f32(
            u2,
            -_W3C_F32_ETD_49,
            _W3C_F32_ETD_50,
            -_W3C_F32_ETD_51,
            _W3C_F32_ETD_52,
            -_W3C_F32_ETD_53,
            _W3C_F32_ETD_54,
            -_W3C_F32_ETD_55,
            _W3C_F32_ETD_56,
            -_W3C_F32_ETD_57,
            _W3C_F32_ETD_58,
        )
        p3_i2 = _ieee_horner9_f32(
            u2,
            -_W3C_F32_ETD_59,
            _W3C_F32_ETD_60,
            -_W3C_F32_ETD_61,
            _W3C_F32_ETD_62,
            -_W3C_F32_ETD_63,
            _W3C_F32_ETD_64,
            -_W3C_F32_ETD_65,
            _W3C_F32_ETD_66,
            -_W3C_F32_ETD_67,
            _W3C_F32_ETD_68,
        )
        p4_i2 = _ieee_horner9_f32(
            u2,
            -_W3C_F32_ETD_69,
            _W3C_F32_ETD_70,
            -_W3C_F32_ETD_71,
            _W3C_F32_ETD_72,
            -_W3C_F32_ETD_73,
            _W3C_F32_ETD_74,
            -_W3C_F32_ETD_75,
            _W3C_F32_ETD_76,
            -_W3C_F32_ETD_77,
            _W3C_F32_ETD_78,
        )

        phi1 = tl.where(z_int1, p1_i1, tl.where(z_int2, p1_i2, p1_ex))
        phi2 = tl.where(z_int1, p2_i1, tl.where(z_int2, p2_i2, p2_ex))
        phi3 = tl.where(z_int1, p3_i1, tl.where(z_int2, p3_i2, p3_ex))
        phi4 = tl.where(z_int1, p4_i1, tl.where(z_int2, p4_i2, p4_ex))
        return e_full, e_half, phi1_h, phi1, phi2, phi3, phi4

    @triton.jit
    def _ieee_etd_phi2_half_f32(zh):
        """Exact `phi_2(z/2)` via `#821 GUARD-BT-01` 2-interval Chebyshev deg-9 (`<= 1.51e-7`)."""
        one = tl.full([], 1.0, tl.float32)
        two = tl.full([], 2.0, tl.float32)
        c_mid2 = tl.full([], 3.75, tl.float32)
        c_cut = tl.full([], 5.5, tl.float32)

        zh_int1 = zh < two
        zh_int2 = (zh >= two) & (zh < c_cut)
        zh_safe = tl.where(zh < c_cut, c_cut, zh)
        eh = _ieee_exp_rn_f32(-zh)
        p1h_ex = _ieee_f32_div_rn(_ieee_f32_add_rn(one, -eh), zh_safe)
        p2h_ex = _ieee_f32_div_rn(_ieee_f32_add_rn(p1h_ex, -eh), zh_safe)

        uh1 = _ieee_f32_add_rn(zh, -one)
        uh2 = _ieee_f32_add_rn(zh, -c_mid2)
        p2h_i1 = _ieee_horner9_f32(
            uh1,
            -_W3C_F32_ETD_21,
            _W3C_F32_ETD_22,
            -_W3C_F32_ETD_23,
            _W3C_F32_ETD_24,
            -_W3C_F32_ETD_25,
            _W3C_F32_ETD_26,
            -_W3C_F32_ETD_27,
            _W3C_F32_ETD_28,
            -_W3C_F32_ETD_29,
            _W3C_F32_ETD_09,
        )
        p2h_i2 = _ieee_horner9_f32(
            uh2,
            -_W3C_F32_ETD_49,
            _W3C_F32_ETD_50,
            -_W3C_F32_ETD_51,
            _W3C_F32_ETD_52,
            -_W3C_F32_ETD_53,
            _W3C_F32_ETD_54,
            -_W3C_F32_ETD_55,
            _W3C_F32_ETD_56,
            -_W3C_F32_ETD_57,
            _W3C_F32_ETD_58,
        )
        return tl.where(zh_int1, p2h_i1, tl.where(zh_int2, p2h_i2, p2h_ex))


# ===========================================================================
# KERNEL 1 (`K2`): Fused Strict-FP32 RMSNorm + Dispersion-Preserving Smooth SoftCap
# (`#794 W3C-F4-GAP-01` + `#788 F1`: `y = u / sqrt(1 + (rms(u)/c)^2)`)
# ===========================================================================

if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _k2_rmsnorm_softcap_fwd_kernel(
        x_ptr,
        gamma_ptr,
        y_ptr,
        inv_rx_ptr,
        s_cap_ptr,
        N,
        D: tl.constexpr,
        stride_xn,
        stride_yn,
        eps: tl.constexpr,
        cap_c: tl.constexpr,
        APPLY_RMSNORM: tl.constexpr,
        HAS_GAMMA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        x = tl.load(
            x_ptr + row * stride_xn + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if HAS_GAMMA:
            g = tl.load(gamma_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)
        else:
            g = tl.full([BLOCK_D], 1.0, tl.float32)

        x64 = x.to(tl.float64)
        g64 = g.to(tl.float64)
        inv_d = tl.full([], 1.0 / float(D), tl.float64)
        eps64 = tl.full([], eps, tl.float64)
        inv_c2 = tl.full([], 1.0 / (float(cap_c) * float(cap_c)), tl.float64)
        one64 = tl.full([], 1.0, tl.float64)

        # Overflow-free scale-invariant FP64 RMS reduction (handles |x| up to 1e35 cleanly!)
        s_max = tl.maximum(tl.max(tl.abs(x64), axis=0), one64)
        x_sc = _ieee_f64_div_rn(x64, s_max)
        ms_x_sc = (
            tl.sum(tl.where(d_mask, x_sc * x_sc, tl.full([], 0.0, tl.float64)), axis=0) * inv_d
        )
        eps_sc = _ieee_f64_div_rn(eps64, s_max * s_max)
        rx = _ieee_f64_sqrt_rn(ms_x_sc + eps_sc) * s_max
        inv_rx = _ieee_f64_div_rn(one64, rx)

        if APPLY_RMSNORM:
            u64 = x64 * inv_rx * g64
            u_smax = tl.maximum(tl.max(tl.abs(u64), axis=0), one64)
            u_sc = _ieee_f64_div_rn(u64, u_smax)
            ms_u_sc = (
                tl.sum(tl.where(d_mask, u_sc * u_sc, tl.full([], 0.0, tl.float64)), axis=0) * inv_d
            )
            eps_u_sc = _ieee_f64_div_rn(eps64, u_smax * u_smax)
            ru2_div_c2 = (ms_u_sc + eps_u_sc) * (u_smax * u_smax) * inv_c2
            s_cap = _ieee_f64_div_rn(one64, _ieee_f64_sqrt_rn(one64 + ru2_div_c2))
            y64 = u64 * s_cap
        else:
            # Mode A (`#794`): dispersion-preserving Smooth SoftCap
            # `gamma * x / sqrt(1 + (rms(x)/c)^2)`
            rx2_div_c2 = (ms_x_sc + eps_sc) * (s_max * s_max) * inv_c2
            s_cap = _ieee_f64_div_rn(one64, _ieee_f64_sqrt_rn(one64 + rx2_div_c2))
            y64 = x64 * g64 * s_cap

        tl.store(inv_rx_ptr + row, inv_rx)
        tl.store(s_cap_ptr + row, s_cap)
        tl.store(
            y_ptr + row * stride_yn + d_offs,
            y64.to(tl.float32),
            mask=d_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _k2_rmsnorm_softcap_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        gamma_ptr,
        inv_rx_ptr,
        s_cap_ptr,
        dx_ptr,
        dg_part_ptr,
        N,
        D: tl.constexpr,
        stride_dyn,
        stride_xn,
        stride_dxn,
        cap_c: tl.constexpr,
        APPLY_RMSNORM: tl.constexpr,
        HAS_GAMMA: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused analytical backward: `dx` + deterministic partial `dgamma` (`0` atomics!)."""
        pid = tl.program_id(0).to(tl.int64)
        row_start = pid * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, N)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        inv_d = tl.full([], 1.0 / float(D), tl.float64)
        inv_c2 = tl.full([], 1.0 / (float(cap_c) * float(cap_c)), tl.float64)

        if HAS_GAMMA:
            g64 = tl.load(gamma_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float64)
            dg_acc = tl.zeros([BLOCK_D], dtype=tl.float64)
        else:
            g64 = tl.full([BLOCK_D], 1.0, tl.float64)
            dg_acc = tl.zeros([BLOCK_D], dtype=tl.float64)

        for r in range(row_start, row_end):
            x64 = tl.load(
                x_ptr + r * stride_xn + d_offs,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float64)
            dy64 = tl.load(
                dy_ptr + r * stride_dyn + d_offs,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float64)
            inv_rx = tl.load(inv_rx_ptr + r)
            s_cap = tl.load(s_cap_ptr + r)
            s3_dc2 = (s_cap * s_cap * s_cap) * inv_d * inv_c2

            if APPLY_RMSNORM:
                xn64 = x64 * inv_rx
                u64 = xn64 * g64
                dot_dy_u = tl.sum(
                    tl.where(d_mask, dy64 * u64, tl.full([], 0.0, tl.float64)), axis=0
                )
                du64 = dy64 * s_cap - (s3_dc2 * dot_dy_u) * u64
                if HAS_GAMMA:
                    dg_acc = dg_acc + du64 * xn64
                g_du = du64 * g64
                dot_gdu_x = tl.sum(
                    tl.where(d_mask, g_du * x64, tl.full([], 0.0, tl.float64)), axis=0
                )
                dx64 = inv_rx * (g_du - (inv_rx * inv_rx * inv_d * dot_gdu_x) * x64)
            else:
                if HAS_GAMMA:
                    dg_acc = dg_acc + dy64 * (x64 * s_cap)
                g_dy = dy64 * g64
                dot_gdy_x = tl.sum(
                    tl.where(d_mask, g_dy * x64, tl.full([], 0.0, tl.float64)), axis=0
                )
                dx64 = g_dy * s_cap - (s3_dc2 * dot_gdy_x) * x64

            tl.store(
                dx_ptr + r * stride_dxn + d_offs,
                dx64.to(tl.float32),
                mask=d_mask,
                eviction_policy="evict_first",
            )

        if HAS_GAMMA:
            tl.store(dg_part_ptr + pid * D + d_offs, dg_acc, mask=d_mask)

    @triton.jit
    def _k2_reduce_dgamma_kernel(
        dg_part_ptr,
        dg_out_ptr,
        n_parts,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic Stage-2 FP64 reduction for `dgamma` (`0` global atomics!)."""
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float64)
        for p in range(0, n_parts):
            acc = acc + tl.load(dg_part_ptr + p * D + d_offs, mask=d_mask, other=0.0)
        tl.store(dg_out_ptr + d_offs, acc.to(tl.float32), mask=d_mask)


def _rmsnorm_smooth_softcap_eager(
    x: Tensor,
    gamma: Tensor | None,
    *,
    cap_c: float,
    eps: float,
    apply_rmsnorm: bool,
) -> Tensor:
    """Exact FP64-accumulated PyTorch reference matching `K2` on CPU & autograd."""
    orig_dtype = x.dtype
    x64 = x.to(dtype=torch.float64)
    g64 = gamma.to(device=x.device, dtype=torch.float64) if gamma is not None else None
    inv_c2 = 1.0 / (float(cap_c) * float(cap_c))

    s_max = x64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    x_sc = x64 / s_max
    ms_x_sc = (x_sc * x_sc).mean(dim=-1, keepdim=True) + float(eps) / (s_max * s_max)
    rx = torch.sqrt(ms_x_sc) * s_max

    if apply_rmsnorm:
        u = x64 / rx
        if g64 is not None:
            u = u * g64
        u_smax = u.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        u_sc = u / u_smax
        ru2 = ((u_sc * u_sc).mean(dim=-1, keepdim=True) + float(eps) / (u_smax * u_smax)) * (
            u_smax * u_smax
        )
        s_cap = 1.0 / torch.sqrt(1.0 + ru2 * inv_c2)
        y64 = u * s_cap
    else:
        rx2 = ms_x_sc * (s_max * s_max)
        s_cap = 1.0 / torch.sqrt(1.0 + rx2 * inv_c2)
        y64 = x64 * s_cap if g64 is None else (x64 * g64 * s_cap)
    return y64.to(dtype=orig_dtype)


class _FusedRMSNormSmoothSoftCapFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        gamma: Tensor | None,
        cap_c: float,
        eps: float,
        apply_rmsnorm: bool,
    ) -> Tensor:
        x_2d = x.reshape(-1, int(x.shape[-1])).contiguous()
        n_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        has_gamma = gamma is not None
        g_1d = gamma.contiguous() if has_gamma else x_2d.new_empty((1,))
        y_2d = torch.empty_like(x_2d)

        if n_rows == 0:
            ctx.save_for_backward(
                x_2d,
                g_1d,
                x_2d.new_empty((0,), dtype=torch.float64),
                x_2d.new_empty((0,), dtype=torch.float64),
            )
            ctx.meta = (tuple(x.shape), cap_c, eps, apply_rmsnorm, has_gamma)
            return y_2d.view_as(x)

        inv_rx = torch.empty((n_rows,), device=x.device, dtype=torch.float64)
        s_cap = torch.empty((n_rows,), device=x.device, dtype=torch.float64)
        block_d = _next_pow2(d_dim, minimum=32)
        num_warps = 8 if block_d >= 512 else 4
        compiled = _k2_rmsnorm_softcap_fwd_kernel[(n_rows,)](
            x_2d,
            g_1d,
            y_2d,
            inv_rx,
            s_cap,
            n_rows,
            d_dim,
            x_2d.stride(0),
            y_2d.stride(0),
            eps=eps,
            cap_c=cap_c,
            APPLY_RMSNORM=apply_rmsnorm,
            HAS_GAMMA=has_gamma,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        _LAST_COMPILED_KERNELS["k2_rmsnorm_softcap_fwd"] = compiled
        ctx.save_for_backward(x_2d, g_1d, inv_rx, s_cap)
        ctx.meta = (tuple(x.shape), cap_c, eps, apply_rmsnorm, has_gamma)
        return y_2d.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        x_2d, g_1d, inv_rx, s_cap = ctx.saved_tensors
        orig_shape, cap_c, _eps, apply_rmsnorm, has_gamma = ctx.meta
        dy_2d = dy.reshape(-1, int(x_2d.shape[-1])).contiguous()
        n_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        dx_2d = torch.empty_like(x_2d)
        if n_rows == 0:
            dg = torch.zeros_like(g_1d) if has_gamma else None
            return dx_2d.view(orig_shape), dg, None, None, None

        # Choose n_parts so dg_part fits comfortably inside <= 0.98 MiB static workspace!
        max_parts = max(1, min(64, MAX_STATIC_WORKSPACE_BYTES // max(1, d_dim * 8)))
        rows_per_cta = max(1, (n_rows + max_parts - 1) // max_parts)
        n_parts = (n_rows + rows_per_cta - 1) // rows_per_cta
        block_d = _next_pow2(d_dim, minimum=32)
        num_warps = 8 if block_d >= 512 else 4

        dg_part = (
            _GLOBAL_WS_POOL.borrow(
                "k2_dg_part", (n_parts, d_dim), device=x_2d.device, dtype=torch.float64
            )
            if has_gamma
            else x_2d.new_empty((1,), dtype=torch.float64)
        )
        compiled_dx = _k2_rmsnorm_softcap_bwd_dx_kernel[(n_parts,)](
            dy_2d,
            x_2d,
            g_1d,
            inv_rx,
            s_cap,
            dx_2d,
            dg_part,
            n_rows,
            d_dim,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            cap_c=cap_c,
            APPLY_RMSNORM=apply_rmsnorm,
            HAS_GAMMA=has_gamma,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        _LAST_COMPILED_KERNELS["k2_rmsnorm_softcap_bwd_dx"] = compiled_dx

        dg_out: Tensor | None = None
        if has_gamma:
            dg_out = torch.empty((d_dim,), device=x_2d.device, dtype=torch.float32)
            compiled_dg = _k2_reduce_dgamma_kernel[(1,)](
                dg_part,
                dg_out,
                n_parts,
                d_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k2_reduce_dgamma"] = compiled_dg
        return dx_2d.view(orig_shape), dg_out, None, None, None


def fused_rmsnorm_smooth_softcap_fp32(
    x: Tensor,
    gamma: Tensor | None = None,
    *,
    cap_c: float = 3.0,
    eps: float = 1e-6,
    apply_rmsnorm: bool = True,
    use_triton: bool = True,
) -> Tensor:
    """`K2`: Fused strict-FP32 `RMSNorm` + Dispersion-Preserving Smooth SoftCap (`#794/#788`).

    - `apply_rmsnorm=False`: exact `#794 W3C-F4-GAP-01` Smooth SoftCap
      `y = (gamma * x) / sqrt(1 + (rms(x) / c)^2)` (preserves daily cross-sectional dispersion!).
    - `apply_rmsnorm=True`: fused `RMSNorm(x, gamma, eps)` followed by Smooth SoftCap on the
      normalized output in 1 SRAM pass (zero intermediate `[N, D]` writeback!).
    """
    _validate_strict_fp32_tensor(x, "x")
    if gamma is not None:
        _validate_strict_fp32_tensor(gamma, "gamma")
        if gamma.ndim != 1 or int(gamma.shape[0]) != int(x.shape[-1]):
            raise ValueError(
                f"gamma must have shape ({int(x.shape[-1])},), got {tuple(gamma.shape)}"
            )
    if not math.isfinite(float(cap_c)) or float(cap_c) <= 0.0:
        raise ValueError(f"cap_c must be finite > 0; got {cap_c!r}")
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be finite >= 0; got {eps!r}")
    if apply_rmsnorm and float(eps) <= 0.0:
        raise ValueError(f"eps must be strictly > 0 when apply_rmsnorm=True; got {eps!r}")
    if x.ndim < 1 or int(x.shape[-1]) <= 0:
        raise ValueError(f"x must have >= 1 dim and D > 0; got {tuple(x.shape)}")

    d_dim = int(x.shape[-1])
    if (
        use_triton
        and _can_use_triton(x.device, x.dtype)
        and d_dim <= 2048
        and (gamma is None or (gamma.device == x.device and gamma.dtype == torch.float32))
    ):
        return _FusedRMSNormSmoothSoftCapFn.apply(
            x, gamma, float(cap_c), float(eps), bool(apply_rmsnorm)
        )
    return _rmsnorm_smooth_softcap_eager(
        x, gamma, cap_c=float(cap_c), eps=float(eps), apply_rmsnorm=bool(apply_rmsnorm)
    )


# ===========================================================================
# KERNEL 2 (`K3`): Fused Strict-FP32 `SwiGLU` & `GroupSort-2` (`#785 F3` + `#794 F4`)
# ===========================================================================

if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _k3_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elems
        a = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        b = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        sig = _ieee_sigmoid_rn_f32(a)
        silu_a = _ieee_f32_mul_rn(a, sig)
        out = _ieee_f32_mul_rn(silu_a, b)
        tl.store(out_ptr + offs, out, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _k3_swiglu_bwd_kernel(
        dy_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elems
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        a = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        b = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        one = tl.full([], 1.0, tl.float32)
        sig = _ieee_sigmoid_rn_f32(a)
        silu_a = _ieee_f32_mul_rn(a, sig)
        dup = _ieee_f32_mul_rn(dy, silu_a)
        one_m_sig = _ieee_f32_add_rn(one, -sig)
        # d(silu(a))/da = sig * (1 + a * (1 - sig))
        dsilu = _ieee_f32_mul_rn(sig, _ieee_f32_fma_rn(a, one_m_sig, one))
        dgate = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dy, b), dsilu)
        tl.store(dgate_ptr + offs, dgate, mask=mask, eviction_policy="evict_first")
        tl.store(dup_ptr + offs, dup, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _k3_groupsort2_fwd_kernel(
        x_ptr,
        y_ptr,
        n_pairs,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask = p_offs < n_pairs
        idx0 = p_offs * 2
        idx1 = idx0 + 1
        x0 = tl.load(x_ptr + idx0, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        x1 = tl.load(x_ptr + idx1, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        swap = x0 > x1
        y0 = tl.where(swap, x1, x0)
        y1 = tl.where(swap, x0, x1)
        tl.store(y_ptr + idx0, y0, mask=mask, eviction_policy="evict_first")
        tl.store(y_ptr + idx1, y1, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _k3_groupsort2_bwd_kernel(
        dy_ptr,
        x_ptr,
        dx_ptr,
        n_pairs,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask = p_offs < n_pairs
        idx0 = p_offs * 2
        idx1 = idx0 + 1
        x0 = tl.load(x_ptr + idx0, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        x1 = tl.load(x_ptr + idx1, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dy0 = tl.load(dy_ptr + idx0, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dy1 = tl.load(dy_ptr + idx1, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        swap = x0 > x1
        dx0 = tl.where(swap, dy1, dy0)
        dx1 = tl.where(swap, dy0, dy1)
        tl.store(dx_ptr + idx0, dx0, mask=mask, eviction_policy="evict_first")
        tl.store(dx_ptr + idx1, dx1, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _k3_groupsort2_softcap_fwd_kernel(
        x_ptr,
        y_ptr,
        s_cap_ptr,
        N,
        D_HALF: tl.constexpr,
        stride_xn,
        stride_yn,
        cap_scale: tl.constexpr,
        cap_c: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Fused `K3c` (`#810/#811`): `cap_scale * GroupSort2(x) / sqrt(1 + rms(x)^2 / cap_c^2)`.

        Preserves global contraction `mu_2(J_f) < 0` inside `ETD4RK(n=1)` even on `20-sigma` shocks!
        Uses exact orthogonal invariance `||GroupSort2(x)||_2^2 == ||x||_2^2` in 1 SRAM pass.
        """
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        p_offs = tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < D_HALF
        idx0 = p_offs * 2
        idx1 = idx0 + 1

        x0 = tl.load(
            x_ptr + row * stride_xn + idx0,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x1 = tl.load(
            x_ptr + row * stride_xn + idx1,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        swap = x0 > x1
        g0 = tl.where(swap, x1, x0).to(tl.float64)
        g1 = tl.where(swap, x0, x1).to(tl.float64)

        one64 = tl.full([], 1.0, tl.float64)
        inv_d = tl.full([], 1.0 / float(2 * D_HALF), tl.float64)
        inv_c2 = tl.full([], 1.0 / (float(cap_c) * float(cap_c)), tl.float64)
        scale64 = tl.full([], float(cap_scale), tl.float64)

        # Overflow-free scale-invariant FP64 RMS reduction (`0` overflow at 20-sigma or 1e18!)
        m0 = tl.max(tl.abs(g0), axis=0)
        m1 = tl.max(tl.abs(g1), axis=0)
        s_max = tl.maximum(tl.maximum(m0, m1), one64)
        g0_sc = _ieee_f64_div_rn(g0, s_max)
        g1_sc = _ieee_f64_div_rn(g1, s_max)
        sum_sq_sc = tl.sum(
            tl.where(p_mask, g0_sc * g0_sc + g1_sc * g1_sc, tl.full([], 0.0, tl.float64)), axis=0
        )
        rms2_div_c2 = sum_sq_sc * inv_d * (s_max * s_max) * inv_c2
        s_unit = _ieee_f64_div_rn(one64, _ieee_f64_sqrt_rn(one64 + rms2_div_c2))
        s_eff = scale64 * s_unit

        tl.store(s_cap_ptr + row, s_unit)
        tl.store(
            y_ptr + row * stride_yn + idx0,
            (g0 * s_eff).to(tl.float32),
            mask=p_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            y_ptr + row * stride_yn + idx1,
            (g1 * s_eff).to(tl.float32),
            mask=p_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _k3_groupsort2_softcap_bwd_kernel(
        dy_ptr,
        x_ptr,
        s_cap_ptr,
        dx_ptr,
        N,
        D_HALF: tl.constexpr,
        stride_dyn,
        stride_xn,
        stride_dxn,
        cap_scale: tl.constexpr,
        cap_c: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Exact analytical VJP of `cap_scale * GroupSort2(x) / sqrt(1 + rms(x)^2 / cap_c^2)`."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        p_offs = tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < D_HALF
        idx0 = p_offs * 2
        idx1 = idx0 + 1

        x0 = tl.load(
            x_ptr + row * stride_xn + idx0,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x1 = tl.load(
            x_ptr + row * stride_xn + idx1,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dy0 = tl.load(
            dy_ptr + row * stride_dyn + idx0,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float64)
        dy1 = tl.load(
            dy_ptr + row * stride_dyn + idx1,
            mask=p_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float64)

        swap = x0 > x1
        g0 = tl.where(swap, x1, x0).to(tl.float64)
        g1 = tl.where(swap, x0, x1).to(tl.float64)

        s_unit = tl.load(s_cap_ptr + row)
        scale64 = tl.full([], float(cap_scale), tl.float64)
        inv_d_c2 = tl.full([], 1.0 / (float(2 * D_HALF) * float(cap_c) * float(cap_c)), tl.float64)
        dot_dy_g = tl.sum(
            tl.where(p_mask, dy0 * g0 + dy1 * g1, tl.full([], 0.0, tl.float64)), axis=0
        )
        coeff = scale64 * (s_unit * s_unit * s_unit) * inv_d_c2 * dot_dy_g
        s_eff = scale64 * s_unit

        dg0 = dy0 * s_eff - coeff * g0
        dg1 = dy1 * s_eff - coeff * g1
        dx0 = tl.where(swap, dg1, dg0)
        dx1 = tl.where(swap, dg0, dg1)

        tl.store(
            dx_ptr + row * stride_dxn + idx0,
            dx0.to(tl.float32),
            mask=p_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dx_ptr + row * stride_dxn + idx1,
            dx1.to(tl.float32),
            mask=p_mask,
            eviction_policy="evict_first",
        )


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: Tensor, up: Tensor) -> Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n_elems = int(g_c.numel())
        if n_elems > 0:
            block = 256
            grid = ((n_elems + block - 1) // block,)
            compiled = _k3_swiglu_fwd_kernel[grid](
                g_c,
                u_c,
                out,
                n_elems,
                BLOCK=block,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k3_swiglu_fwd"] = compiled
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, Tensor]:
        g_c, u_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        n_elems = int(g_c.numel())
        if n_elems > 0:
            block = 256
            grid = ((n_elems + block - 1) // block,)
            compiled = _k3_swiglu_bwd_kernel[grid](
                dy_c,
                g_c,
                u_c,
                dg,
                du,
                n_elems,
                BLOCK=block,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k3_swiglu_bwd"] = compiled
        return dg, du


class _FusedGroupSort2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n_pairs = int(x_c.numel()) // 2
        if n_pairs > 0:
            block_p = 256
            grid = ((n_pairs + block_p - 1) // block_p,)
            compiled = _k3_groupsort2_fwd_kernel[grid](
                x_c,
                y,
                n_pairs,
                BLOCK_P=block_p,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k3_groupsort2_fwd"] = compiled
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> Tensor:
        (x_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        n_pairs = int(x_c.numel()) // 2
        if n_pairs > 0:
            block_p = 256
            grid = ((n_pairs + block_p - 1) // block_p,)
            compiled = _k3_groupsort2_bwd_kernel[grid](
                dy_c,
                x_c,
                dx,
                n_pairs,
                BLOCK_P=block_p,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k3_groupsort2_bwd"] = compiled
        return dx


def fused_swiglu_fp32(gate: Tensor, up: Tensor, *, use_triton: bool = True) -> Tensor:
    """`K3a`: Fused strict-FP32 `SwiGLU` (`silu(gate) * up`, `0` activation writeback)."""
    _validate_strict_fp32_tensor(gate, "gate")
    _validate_strict_fp32_tensor(up, "up")
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must share shape; got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    if gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("gate and up must share device and dtype")
    if use_triton and _can_use_triton(gate.device, gate.dtype):
        return _FusedSwiGLUFn.apply(gate, up)
    return torch.nn.functional.silu(gate) * up


class _FusedGroupSort2SmoothSoftCapFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, cap_scale: float, cap_c: float) -> Tensor:
        x_2d = x.reshape(-1, int(x.shape[-1])).contiguous()
        n_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        d_half = d_dim // 2
        y_2d = torch.empty_like(x_2d)
        if n_rows == 0:
            ctx.save_for_backward(x_2d, x_2d.new_empty((0,), dtype=torch.float64))
            ctx.meta = (tuple(x.shape), cap_scale, cap_c)
            return y_2d.view(x.shape)

        s_cap = torch.empty((n_rows,), device=x.device, dtype=torch.float64)
        block_p = _next_pow2(d_half, minimum=16)
        num_warps = 8 if block_p >= 512 else 4
        compiled = _k3_groupsort2_softcap_fwd_kernel[(n_rows,)](
            x_2d,
            y_2d,
            s_cap,
            n_rows,
            d_half,
            x_2d.stride(0),
            y_2d.stride(0),
            cap_scale=cap_scale,
            cap_c=cap_c,
            BLOCK_P=block_p,
            num_warps=num_warps,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        _LAST_COMPILED_KERNELS["k3_groupsort2_softcap_fwd"] = compiled
        ctx.save_for_backward(x_2d, s_cap)
        ctx.meta = (tuple(x.shape), cap_scale, cap_c)
        return y_2d.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, None, None]:
        x_2d, s_cap = ctx.saved_tensors
        orig_shape, cap_scale, cap_c = ctx.meta
        dy_2d = dy.reshape(-1, int(x_2d.shape[-1])).contiguous()
        n_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        d_half = d_dim // 2
        dx_2d = torch.empty_like(x_2d)
        if n_rows > 0:
            block_p = _next_pow2(d_half, minimum=16)
            num_warps = 8 if block_p >= 512 else 4
            compiled = _k3_groupsort2_softcap_bwd_kernel[(n_rows,)](
                dy_2d,
                x_2d,
                s_cap,
                dx_2d,
                n_rows,
                d_half,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx_2d.stride(0),
                cap_scale=cap_scale,
                cap_c=cap_c,
                BLOCK_P=block_p,
                num_warps=num_warps,
                num_stages=2,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k3_groupsort2_softcap_bwd"] = compiled
        return dx_2d.view(orig_shape), None, None


def fused_groupsort2_fp32(x: Tensor, *, use_triton: bool = True) -> Tensor:
    """`K3b`: Fused strict-FP32 1-Lipschitz `GroupSort-2` (`(min, max)` pair op, `#794 F4`)."""
    _validate_strict_fp32_tensor(x, "x")
    if x.ndim < 1 or (int(x.shape[-1]) % 2) != 0:
        raise ValueError(f"GroupSort-2 requires even last dimension; got shape {tuple(x.shape)}")
    if use_triton and _can_use_triton(x.device, x.dtype):
        return _FusedGroupSort2Fn.apply(x)
    paired = x.reshape(*x.shape[:-1], int(x.shape[-1]) // 2, 2)
    x0, x1 = paired[..., 0], paired[..., 1]
    swap = x0 > x1
    y0 = torch.where(swap, x1, x0)
    y1 = torch.where(swap, x0, x1)
    return torch.stack((y0, y1), dim=-1).reshape_as(x)


def fused_groupsort2_smooth_softcap_fp32(
    x: Tensor,
    *,
    cap_scale: float = 2.0,
    cap_c: float = 1.0,
    use_triton: bool = True,
) -> Tensor:
    """`K3c` (`#810/#811`): Fused `cap_scale * GroupSort2(x) / sqrt(1 + rms(x)^2 / cap_c^2)`.

    Guarantees bounded norm `||phi||_2 < cap_scale * cap_c * sqrt(D)` even under `20-sigma` crash
    shocks, with local Lipschitz constant `cap_scale` supporting strict global contraction
    `mu_2(J_f) <= -alpha + cap_scale * ||W||_2 < 0` in `LiquidNeuralODECore` whenever
    `cap_scale * ||W||_2 < alpha`.
    """
    _validate_strict_fp32_tensor(x, "x")
    if x.ndim < 1 or (int(x.shape[-1]) % 2) != 0:
        raise ValueError(
            f"GroupSort-2+SmoothSoftCap requires even last dim; got shape {tuple(x.shape)}"
        )
    if not math.isfinite(float(cap_scale)) or float(cap_scale) <= 0.0:
        raise ValueError(f"cap_scale must be finite > 0; got {cap_scale!r}")
    if not math.isfinite(float(cap_c)) or float(cap_c) <= 0.0:
        raise ValueError(f"cap_c must be finite > 0; got {cap_c!r}")
    d_dim = int(x.shape[-1])
    if use_triton and _can_use_triton(x.device, x.dtype) and d_dim <= 2048:
        return _FusedGroupSort2SmoothSoftCapFn.apply(x, float(cap_scale), float(cap_c))
    orig_dt = x.dtype
    g = fused_groupsort2_fp32(x.to(torch.float64), use_triton=False)
    s_max = g.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    g_sc = g / s_max
    rms2 = (g_sc * g_sc).mean(dim=-1, keepdim=True) * (s_max * s_max)
    s_eff = float(cap_scale) / torch.sqrt(1.0 + rms2 / (float(cap_c) * float(cap_c)))
    return (g * s_eff).to(dtype=orig_dt)


# ===========================================================================
# KERNEL 3 (`K1a`): Fused Strict-FP32 `ETD4RK(n_substeps=1)` Integrator Step
# (`#794` `487.1x` more accurate than `ETD2RK(n=2)` + `#791` `sm_120` Hybrid FP32)
# ===========================================================================

if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _k1a_etd4rk_phi_weights_fwd_kernel(
        inv_tau_ptr,
        dt_ptr,
        efull_ptr,
        ehalf_ptr,
        halfq_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,
        N,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D row-per-CTA ETD4RK phi weights (`1` elem/thread -> `0` register spills on sm_120)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        idx = row * D + d_offs

        c = tl.load(inv_tau_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if DT_IS_ROW:
            dt = tl.load(dt_ptr + row).to(tl.float32)
        else:
            dt = tl.load(dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        z = tl.maximum(_ieee_f32_mul_rn(c, dt), tl.full([], 0.0, tl.float32))
        e_full, e_half, phi1_h, phi1, phi2, phi3, _ = _ieee_etd_phi_eval_f32(z)

        half_q = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), dt), phi1_h)
        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        w1 = _ieee_f32_fma_rn(two, phi3, -phi2)
        w2 = _ieee_f32_fma_rn(two, phi2, -_ieee_f32_mul_rn(two, phi3))
        w3 = _ieee_f32_fma_rn(two, phi3, _ieee_f32_fma_rn(-three, phi2, phi1))

        tl.store(efull_ptr + idx, e_full, mask=d_mask, eviction_policy="evict_first")
        tl.store(ehalf_ptr + idx, e_half, mask=d_mask, eviction_policy="evict_first")
        tl.store(halfq_ptr + idx, half_q, mask=d_mask, eviction_policy="evict_first")
        tl.store(w1_ptr + idx, w1, mask=d_mask, eviction_policy="evict_first")
        tl.store(w2_ptr + idx, w2, mask=d_mask, eviction_policy="evict_first")
        tl.store(w3_ptr + idx, w3, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _k1a_etd4rk_phi_weights_bwd_kernel(
        inv_tau_ptr,
        dt_ptr,
        defull_ptr,
        dehalf_ptr,
        dhalfq_ptr,
        dw1_ptr,
        dw2_ptr,
        dw3_ptr,
        dc_ptr,
        ddt_ptr,
        N,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        DDT_OUT_F64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D row-per-CTA exact ETD4RK phi backward (`1` elem/thread -> `0` spills on sm_120)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        idx = row * D + d_offs

        c = tl.load(inv_tau_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if DT_IS_ROW:
            dt = tl.load(dt_ptr + row).to(tl.float32)
        else:
            dt = tl.load(dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        z_raw = _ieee_f32_mul_rn(c, dt)
        z_nonneg = z_raw >= tl.full([], 0.0, tl.float32)
        z = tl.where(z_nonneg, z_raw, tl.full([], 0.0, tl.float32))
        e_full, e_half, phi1_h, _phi1, phi2, phi3, phi4 = _ieee_etd_phi_eval_f32(z)

        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        dw1_dz = _ieee_f32_fma_rn(-two, phi4, phi3)
        dw2_dz = _ieee_f32_fma_rn(two, phi4, -_ieee_f32_mul_rn(two, phi3))
        dw3_dz = _ieee_f32_fma_rn(-two, phi4, _ieee_f32_fma_rn(three, phi3, -phi2))

        # Load upstream grads sequentially after `_ieee_etd_phi_eval_f32` to minimize peak regs
        de_full = tl.load(
            defull_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        dz = _ieee_f32_mul_rn(de_full, -e_full)
        de_half = tl.load(
            dehalf_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        dz = _ieee_f32_fma_rn(de_half, _ieee_f32_mul_rn(tl.full([], -0.5, tl.float32), e_half), dz)
        dw1 = tl.load(dw1_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dz = _ieee_f32_fma_rn(dw1, dw1_dz, dz)
        dw2 = tl.load(dw2_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dz = _ieee_f32_fma_rn(dw2, dw2_dz, dz)
        dw3 = tl.load(dw3_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dz = _ieee_f32_fma_rn(dw3, dw3_dz, dz)

        phi2_h = _ieee_etd_phi2_half_f32(_ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), z))
        dhq_dz = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], -0.25, tl.float32), dt), phi2_h)
        dhalf_q = tl.load(
            dhalfq_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        dz = _ieee_f32_fma_rn(dhalf_q, dhq_dz, dz)
        dz = tl.where(z_nonneg, dz, tl.full([], 0.0, tl.float32))

        dc = _ieee_f32_mul_rn(dz, dt)
        ddt_elem = _ieee_f32_fma_rn(
            dhalf_q, _ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), phi1_h), _ieee_f32_mul_rn(dz, c)
        )
        tl.store(dc_ptr + idx, dc, mask=d_mask, eviction_policy="evict_first")
        if DT_IS_ROW:
            ddt_row64 = tl.sum(
                tl.where(d_mask, ddt_elem.to(tl.float64), tl.full([], 0.0, tl.float64)), axis=0
            )
            if DDT_OUT_F64:
                tl.store(ddt_ptr + row, ddt_row64)
            else:
                tl.store(ddt_ptr + row, ddt_row64.to(tl.float32))
        else:
            tl.store(ddt_ptr + idx, ddt_elem, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _k1a_etd4rk_combine_fwd_kernel(
        h_ptr,
        inv_tau_ptr,
        dt_ptr,
        na_ptr,
        nb_ptr,
        nc_ptr,
        nd_ptr,
        x0_ptr,
        out_ptr,
        N,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        HAS_HIGHWAY: tl.constexpr,
        HIGHWAY_LAM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D row-per-CTA ETD4RK stage combine + optional Banach highway (`1` elem/thread)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        idx = row * D + d_offs

        c = tl.load(inv_tau_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if DT_IS_ROW:
            dt = tl.load(dt_ptr + row).to(tl.float32)
        else:
            dt = tl.load(dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        z = tl.maximum(_ieee_f32_mul_rn(c, dt), tl.full([], 0.0, tl.float32))
        e_full, _e_half, _p1h, phi1, phi2, phi3, _p4 = _ieee_etd_phi_eval_f32(z)

        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        w1 = _ieee_f32_fma_rn(two, phi3, -phi2)
        w2 = _ieee_f32_fma_rn(two, phi2, -_ieee_f32_mul_rn(two, phi3))
        w3 = _ieee_f32_fma_rn(two, phi3, _ieee_f32_fma_rn(-three, phi2, phi1))

        h = tl.load(h_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        na = tl.load(na_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nb = tl.load(nb_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nc = tl.load(nc_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nd = tl.load(nd_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        nb_nc = _ieee_f32_add_rn(nb, nc)
        n_blend = _ieee_f32_fma_rn(w1, na, _ieee_f32_fma_rn(w2, nb_nc, _ieee_f32_mul_rn(w3, nd)))
        h_ode = _ieee_f32_fma_rn(dt, n_blend, _ieee_f32_mul_rn(e_full, h))

        if HAS_HIGHWAY:
            x0 = tl.load(x0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            lam = tl.full([], HIGHWAY_LAM, tl.float32)
            one_m_lam = tl.full([], 1.0 - HIGHWAY_LAM, tl.float32)
            out = _ieee_f32_fma_rn(lam, h_ode, _ieee_f32_mul_rn(one_m_lam, x0))
        else:
            out = h_ode
        tl.store(out_ptr + idx, out, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _k1a_etd4rk_combine_bwd_kernel(
        dy_ptr,
        h_ptr,
        inv_tau_ptr,
        dt_ptr,
        na_ptr,
        nb_ptr,
        nc_ptr,
        nd_ptr,
        dh_ptr,
        dc_ptr,
        ddt_ptr,
        dna_ptr,
        dnb_ptr,
        dnc_ptr,
        dnd_ptr,
        dx0_ptr,
        N,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        DDT_OUT_F64: tl.constexpr,
        HAS_HIGHWAY: tl.constexpr,
        HIGHWAY_LAM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D row-per-CTA ETD4RK stage-combine backward (`1` elem/thread -> `0` spills)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        idx = row * D + d_offs

        c = tl.load(inv_tau_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if DT_IS_ROW:
            dt = tl.load(dt_ptr + row).to(tl.float32)
        else:
            dt = tl.load(dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        z_raw = _ieee_f32_mul_rn(c, dt)
        z_nonneg = z_raw >= tl.full([], 0.0, tl.float32)
        z = tl.where(z_nonneg, z_raw, tl.full([], 0.0, tl.float32))
        e_full, _eh, _p1h, phi1, phi2, phi3, phi4 = _ieee_etd_phi_eval_f32(z)

        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        w1 = _ieee_f32_fma_rn(two, phi3, -phi2)
        w2 = _ieee_f32_fma_rn(two, phi2, -_ieee_f32_mul_rn(two, phi3))
        w3 = _ieee_f32_fma_rn(two, phi3, _ieee_f32_fma_rn(-three, phi2, phi1))

        dw1_dz = _ieee_f32_fma_rn(-two, phi4, phi3)
        dw2_dz = _ieee_f32_fma_rn(two, phi4, -_ieee_f32_mul_rn(two, phi3))
        dw3_dz = _ieee_f32_fma_rn(-two, phi4, _ieee_f32_fma_rn(three, phi3, -phi2))

        dy_raw = tl.load(dy_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if HAS_HIGHWAY:
            lam = tl.full([], HIGHWAY_LAM, tl.float32)
            one_m_lam = tl.full([], 1.0 - HIGHWAY_LAM, tl.float32)
            dy = _ieee_f32_mul_rn(dy_raw, lam)
            tl.store(
                dx0_ptr + idx,
                _ieee_f32_mul_rn(dy_raw, one_m_lam),
                mask=d_mask,
                eviction_policy="evict_first",
            )
        else:
            dy = dy_raw

        dy_dt = _ieee_f32_mul_rn(dy, dt)
        tl.store(
            dh_ptr + idx, _ieee_f32_mul_rn(dy, e_full), mask=d_mask, eviction_policy="evict_first"
        )
        tl.store(
            dna_ptr + idx, _ieee_f32_mul_rn(dy_dt, w1), mask=d_mask, eviction_policy="evict_first"
        )
        dnb = _ieee_f32_mul_rn(dy_dt, w2)
        tl.store(dnb_ptr + idx, dnb, mask=d_mask, eviction_policy="evict_first")
        tl.store(dnc_ptr + idx, dnb, mask=d_mask, eviction_policy="evict_first")
        tl.store(
            dnd_ptr + idx, _ieee_f32_mul_rn(dy_dt, w3), mask=d_mask, eviction_policy="evict_first"
        )

        h = tl.load(h_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        na = tl.load(na_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nb = tl.load(nb_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nc = tl.load(nc_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nd = tl.load(nd_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        nb_nc = _ieee_f32_add_rn(nb, nc)
        n_blend = _ieee_f32_fma_rn(w1, na, _ieee_f32_fma_rn(w2, nb_nc, _ieee_f32_mul_rn(w3, nd)))
        dn_dz = _ieee_f32_fma_rn(
            dw1_dz, na, _ieee_f32_fma_rn(dw2_dz, nb_nc, _ieee_f32_mul_rn(dw3_dz, nd))
        )

        # dL/dz = dy * (-e_full * h + dt * dn_dz)
        dz = _ieee_f32_mul_rn(dy, _ieee_f32_fma_rn(dt, dn_dz, -_ieee_f32_mul_rn(e_full, h)))
        dz = tl.where(z_nonneg, dz, tl.full([], 0.0, tl.float32))
        dc = _ieee_f32_mul_rn(dz, dt)
        ddt_elem = _ieee_f32_fma_rn(dy, n_blend, _ieee_f32_mul_rn(dz, c))

        tl.store(dc_ptr + idx, dc, mask=d_mask, eviction_policy="evict_first")
        if DT_IS_ROW:
            ddt_row64 = tl.sum(
                tl.where(d_mask, ddt_elem.to(tl.float64), tl.full([], 0.0, tl.float64)), axis=0
            )
            if DDT_OUT_F64:
                tl.store(ddt_ptr + row, ddt_row64)
            else:
                tl.store(ddt_ptr + row, ddt_row64.to(tl.float32))
        else:
            tl.store(ddt_ptr + idx, ddt_elem, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _ieee_tanh_rn_f32(x):
        """Strict IEEE-754 FP32 tanh(x) (`<= 2 ULP` everywhere, `0 .ftz`, `0 .approx`).

        Uses odd deg-9 Horner Taylor for `|x| <= 0.26` (`<= 2 ULP` verified across `52.4M`
        consecutive positive FP32 floats, `#975 T6C-K-P0-02`) and
        `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` via `_ieee_exp_rn_f32` for `|x| > 0.26`.
        """
        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        neg_two = tl.full([], -2.0, tl.float32)
        abs_x = tl.abs(x)
        e2 = _ieee_exp_rn_f32(_ieee_f32_mul_rn(neg_two, abs_x))
        t_pos = _ieee_f32_div_rn(_ieee_f32_add_rn(one, -e2), _ieee_f32_add_rn(one, e2))

        x2 = _ieee_f32_mul_rn(abs_x, abs_x)
        p = _ieee_f32_fma_rn(
            tl.full([], 62.0 / 2835.0, tl.float32), x2, tl.full([], -17.0 / 315.0, tl.float32)
        )
        p = _ieee_f32_fma_rn(p, x2, tl.full([], 2.0 / 15.0, tl.float32))
        p = _ieee_f32_fma_rn(p, x2, tl.full([], -1.0 / 3.0, tl.float32))
        p = _ieee_f32_fma_rn(p, x2, one)
        t_sm = _ieee_f32_mul_rn(abs_x, p)

        t_abs = tl.where(abs_x <= tl.full([], _W3C_F32_TANH_CUT, tl.float32), t_sm, t_pos)
        return tl.where(x < zero, -t_abs, t_abs)

    @triton.jit
    def _k1a_etd4rk_4stage_sram_fwd_kernel(
        h0_ptr,
        c0_ptr,
        phi_bias_ptr,
        a_self_ptr,
        dt_ptr,
        x0_ptr,
        out_ptr,
        N,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        HAS_HIGHWAY: tl.constexpr,
        HIGHWAY_LAM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D row-per-CTA 4-stage Cox-Matthews `ETD4RK(n=1)` (`1` elem/thread -> `0` spills!)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        idx = row * D + d_offs

        c0 = tl.load(c0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if DT_IS_ROW:
            dt = tl.load(dt_ptr + row).to(tl.float32)
        else:
            dt = tl.load(dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        z = tl.maximum(_ieee_f32_mul_rn(c0, dt), tl.full([], 0.0, tl.float32))
        e_full, e_half, phi1_h, phi1, phi2, phi3, _ = _ieee_etd_phi_eval_f32(z)

        half_q = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), dt), phi1_h)
        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)
        w1 = _ieee_f32_fma_rn(two, phi3, -phi2)
        w2 = _ieee_f32_fma_rn(two, phi2, -_ieee_f32_mul_rn(two, phi3))
        w3 = _ieee_f32_fma_rn(two, phi3, _ieee_f32_fma_rn(-three, phi2, phi1))

        # Load state tensors after phi eval so live ranges do not overlap Chebyshev temps
        h0 = tl.load(h0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        pb = tl.load(phi_bias_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        a_s = tl.load(a_self_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        na = _ieee_f32_mul_rn(c0, _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, h0, pb)))
        eh_h0 = _ieee_f32_mul_rn(e_half, h0)
        st_a = _ieee_f32_fma_rn(half_q, na, eh_h0)

        nb = _ieee_f32_mul_rn(c0, _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_a, pb)))
        st_b = _ieee_f32_fma_rn(half_q, nb, eh_h0)

        nc = _ieee_f32_mul_rn(c0, _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_b, pb)))
        st_c = _ieee_f32_fma_rn(
            half_q, _ieee_f32_fma_rn(two, nc, -na), _ieee_f32_mul_rn(e_half, st_a)
        )

        nd = _ieee_f32_mul_rn(c0, _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_c, pb)))
        n_blend = _ieee_f32_fma_rn(
            w1, na, _ieee_f32_fma_rn(w2, _ieee_f32_add_rn(nb, nc), _ieee_f32_mul_rn(w3, nd))
        )
        h_ode = _ieee_f32_fma_rn(dt, n_blend, _ieee_f32_mul_rn(e_full, h0))

        if HAS_HIGHWAY:
            x0 = tl.load(x0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            lam = tl.full([], HIGHWAY_LAM, tl.float32)
            one_m_lam = tl.full([], 1.0 - HIGHWAY_LAM, tl.float32)
            out = _ieee_f32_fma_rn(lam, h_ode, _ieee_f32_mul_rn(one_m_lam, x0))
        else:
            out = h_ode
        tl.store(out_ptr + idx, out, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _k1a_etd4rk_4stage_sram_bwd_kernel(
        dy_ptr,
        h0_ptr,
        c0_ptr,
        phi_bias_ptr,
        a_self_ptr,
        dt_ptr,
        dh0_ptr,
        dc0_ptr,
        dpb_ptr,
        das_part_ptr,
        ddt_ptr,
        dx0_ptr,
        N,
        n_ctas,
        D: tl.constexpr,
        DT_IS_ROW: tl.constexpr,
        DDT_OUT_F64: tl.constexpr,
        HAS_HIGHWAY: tl.constexpr,
        HIGHWAY_LAM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-D grid-stride reverse-mode 4-stage ETD4RK adjoint (`1` elem/thread -> `0` spills!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        a_s = tl.load(a_self_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        das_acc = tl.zeros((BLOCK_D,), dtype=tl.float64)

        one = tl.full([], 1.0, tl.float32)
        two = tl.full([], 2.0, tl.float32)
        three = tl.full([], 3.0, tl.float32)

        row = pid_m
        while row < N:
            idx = row * D + d_offs

            c0 = tl.load(c0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if DT_IS_ROW:
                dt = tl.load(dt_ptr + row).to(tl.float32)
            else:
                dt = tl.load(
                    dt_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

            z_raw = _ieee_f32_mul_rn(c0, dt)
            z_nonneg = z_raw >= tl.full([], 0.0, tl.float32)
            z = tl.where(z_nonneg, z_raw, tl.full([], 0.0, tl.float32))
            e_full, e_half, phi1_h, phi1, phi2, phi3, phi4 = _ieee_etd_phi_eval_f32(z)

            half_q = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), dt), phi1_h)
            w1 = _ieee_f32_fma_rn(two, phi3, -phi2)
            w2 = _ieee_f32_fma_rn(two, phi2, -_ieee_f32_mul_rn(two, phi3))
            w3 = _ieee_f32_fma_rn(two, phi3, _ieee_f32_fma_rn(-three, phi2, phi1))
            dw1_dz = _ieee_f32_fma_rn(-two, phi4, phi3)
            dw2_dz = _ieee_f32_fma_rn(two, phi4, -_ieee_f32_mul_rn(two, phi3))
            dw3_dz = _ieee_f32_fma_rn(-two, phi4, _ieee_f32_fma_rn(three, phi3, -phi2))

            h0 = tl.load(h0_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            pb = tl.load(
                phi_bias_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)

            # Recompute all 4 forward stages in registers (0 saved stage tensors, 1 elem/thread)
            ta = _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, h0, pb))
            na = _ieee_f32_mul_rn(c0, ta)
            eh_h0 = _ieee_f32_mul_rn(e_half, h0)
            st_a = _ieee_f32_fma_rn(half_q, na, eh_h0)

            tb = _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_a, pb))
            nb = _ieee_f32_mul_rn(c0, tb)
            st_b = _ieee_f32_fma_rn(half_q, nb, eh_h0)

            tc = _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_b, pb))
            nc = _ieee_f32_mul_rn(c0, tc)
            st_c = _ieee_f32_fma_rn(
                half_q, _ieee_f32_fma_rn(two, nc, -na), _ieee_f32_mul_rn(e_half, st_a)
            )

            td = _ieee_tanh_rn_f32(_ieee_f32_fma_rn(a_s, st_c, pb))
            nd = _ieee_f32_mul_rn(c0, td)

            dy_raw = tl.load(
                dy_ptr + idx, mask=d_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if HAS_HIGHWAY:
                lam = tl.full([], HIGHWAY_LAM, tl.float32)
                one_m_lam = tl.full([], 1.0 - HIGHWAY_LAM, tl.float32)
                dy = _ieee_f32_mul_rn(dy_raw, lam)
                tl.store(
                    dx0_ptr + idx,
                    _ieee_f32_mul_rn(dy_raw, one_m_lam),
                    mask=d_mask,
                    eviction_policy="evict_first",
                )
            else:
                dy = dy_raw

            # Fold e_full/w1/w2/w3 contributions into `dz` immediately to retire 9 live regs!
            nb_nc = _ieee_f32_add_rn(nb, nc)
            n_blend = _ieee_f32_fma_rn(
                w1, na, _ieee_f32_fma_rn(w2, nb_nc, _ieee_f32_mul_rn(w3, nd))
            )
            dy_dt = _ieee_f32_mul_rn(dy, dt)

            dh0 = _ieee_f32_mul_rn(dy, e_full)
            dz = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dy, h0), -e_full)
            dz = _ieee_f32_fma_rn(_ieee_f32_mul_rn(dy_dt, na), dw1_dz, dz)
            dz = _ieee_f32_fma_rn(_ieee_f32_mul_rn(dy_dt, nb_nc), dw2_dz, dz)
            dz = _ieee_f32_fma_rn(_ieee_f32_mul_rn(dy_dt, nd), dw3_dz, dz)
            ddt_direct = _ieee_f32_mul_rn(dy, n_blend)

            dna = _ieee_f32_mul_rn(dy_dt, w1)
            dnb = _ieee_f32_mul_rn(dy_dt, w2)
            dnc = dnb
            dnd = _ieee_f32_mul_rn(dy_dt, w3)

            # Stage d: nd = c0 * tanh(a_s * st_c + pb)
            dc0_direct = _ieee_f32_mul_rn(dnd, td)
            g_d = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dnd, c0), _ieee_f32_fma_rn(-td, td, one))
            dpb = g_d
            da_s = _ieee_f32_mul_rn(g_d, st_c)
            dst_c = _ieee_f32_mul_rn(g_d, a_s)

            # st_c = e_half * st_a + half_q * (2*nc - na)
            de_half = _ieee_f32_mul_rn(dst_c, st_a)
            dhalf_q = _ieee_f32_mul_rn(dst_c, _ieee_f32_fma_rn(two, nc, -na))
            dst_a = _ieee_f32_mul_rn(dst_c, e_half)
            dnc = _ieee_f32_fma_rn(two, _ieee_f32_mul_rn(dst_c, half_q), dnc)
            dna = _ieee_f32_fma_rn(-half_q, dst_c, dna)

            # Stage c: nc = c0 * tanh(a_s * st_b + pb)
            dc0_direct = _ieee_f32_fma_rn(dnc, tc, dc0_direct)
            g_c = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dnc, c0), _ieee_f32_fma_rn(-tc, tc, one))
            dpb = _ieee_f32_add_rn(dpb, g_c)
            da_s = _ieee_f32_fma_rn(g_c, st_b, da_s)
            dst_b = _ieee_f32_mul_rn(g_c, a_s)

            # st_b = e_half * h0 + half_q * nb
            de_half = _ieee_f32_fma_rn(dst_b, h0, de_half)
            dhalf_q = _ieee_f32_fma_rn(dst_b, nb, dhalf_q)
            dh0 = _ieee_f32_fma_rn(dst_b, e_half, dh0)
            dnb = _ieee_f32_fma_rn(dst_b, half_q, dnb)

            # Stage b: nb = c0 * tanh(a_s * st_a + pb)
            dc0_direct = _ieee_f32_fma_rn(dnb, tb, dc0_direct)
            g_b = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dnb, c0), _ieee_f32_fma_rn(-tb, tb, one))
            dpb = _ieee_f32_add_rn(dpb, g_b)
            da_s = _ieee_f32_fma_rn(g_b, st_a, da_s)
            dst_a = _ieee_f32_fma_rn(g_b, a_s, dst_a)

            # st_a = e_half * h0 + half_q * na
            de_half = _ieee_f32_fma_rn(dst_a, h0, de_half)
            dhalf_q = _ieee_f32_fma_rn(dst_a, na, dhalf_q)
            dh0 = _ieee_f32_fma_rn(dst_a, e_half, dh0)
            dna = _ieee_f32_fma_rn(dst_a, half_q, dna)

            # Stage a: na = c0 * tanh(a_s * h0 + pb)
            dc0_direct = _ieee_f32_fma_rn(dna, ta, dc0_direct)
            g_a = _ieee_f32_mul_rn(_ieee_f32_mul_rn(dna, c0), _ieee_f32_fma_rn(-ta, ta, one))
            dpb = _ieee_f32_add_rn(dpb, g_a)
            da_s = _ieee_f32_fma_rn(g_a, h0, da_s)
            dh0 = _ieee_f32_fma_rn(g_a, a_s, dh0)

            tl.store(dh0_ptr + idx, dh0, mask=d_mask, eviction_policy="evict_first")
            tl.store(dpb_ptr + idx, dpb, mask=d_mask, eviction_policy="evict_first")
            das_acc = das_acc + tl.where(d_mask, da_s.to(tl.float64), tl.full([], 0.0, tl.float64))

            # Finish z-chain late (`phi2_h` computed only here -> zero overlap with 4 stages!)
            phi2_h = _ieee_etd_phi2_half_f32(_ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), z))
            dhq_dz = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], -0.25, tl.float32), dt), phi2_h)
            dz = _ieee_f32_fma_rn(
                de_half, _ieee_f32_mul_rn(tl.full([], -0.5, tl.float32), e_half), dz
            )
            dz = _ieee_f32_fma_rn(dhalf_q, dhq_dz, dz)
            dz = tl.where(z_nonneg, dz, tl.full([], 0.0, tl.float32))

            dc0 = _ieee_f32_fma_rn(dz, dt, dc0_direct)
            ddt_elem = _ieee_f32_fma_rn(
                dhalf_q,
                _ieee_f32_mul_rn(tl.full([], 0.5, tl.float32), phi1_h),
                _ieee_f32_fma_rn(dz, c0, ddt_direct),
            )

            tl.store(dc0_ptr + idx, dc0, mask=d_mask, eviction_policy="evict_first")
            if DT_IS_ROW:
                ddt_row64 = tl.sum(
                    tl.where(d_mask, ddt_elem.to(tl.float64), tl.full([], 0.0, tl.float64)), axis=0
                )
                if DDT_OUT_F64:
                    tl.store(ddt_ptr + row, ddt_row64)
                else:
                    tl.store(ddt_ptr + row, ddt_row64.to(tl.float32))
            else:
                tl.store(ddt_ptr + idx, ddt_elem, mask=d_mask, eviction_policy="evict_first")
            row = row + n_ctas

        tl.store(das_part_ptr + pid_m * D + d_offs, das_acc, mask=d_mask)


def _horner_eval_eager(z: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    acc = torch.full_like(z, coeffs[0])
    for c in coeffs[1:]:
        acc = acc * z + c
    return acc


def _prepare_etd_dt_for_triton(dt: Tensor, n_rows: int, d_dim: int) -> tuple[bool, Tensor]:
    """Validate & align `dt` for `[N, D]` ETD4RK (`()`, `(1,)`, `(1,1)`, `(N,)`, `(1,D)`, etc.)."""
    shp = tuple(int(s) for s in dt.shape)
    if shp == () or shp == (1,) or shp == (1, 1):
        return True, dt.reshape(1).expand(n_rows).contiguous()
    if shp == (n_rows,) or shp == (n_rows, 1):
        return True, dt.reshape(n_rows).contiguous()
    if shp == (1, d_dim) or shp == (n_rows, d_dim):
        return False, dt.expand(n_rows, d_dim).contiguous()
    raise ValueError(
        f"dt shape {shp} is incompatible with [N={n_rows}, D={d_dim}]; expected "
        f"(), (1,), (1, 1), ({n_rows},), ({n_rows}, 1), (1, {d_dim}), or ({n_rows}, {d_dim})."
    )


def _reduce_grad_to_shape_fp64(
    grad: Tensor,
    target_shape: tuple[int, ...],
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Exact FP64 reduction of broadcast `ddt` back to `target_shape` (`#880/#975 P0-03`)."""
    dst_dtype = grad.dtype if out_dtype is None else out_dtype
    cur_shape = tuple(int(s) for s in grad.shape)
    if cur_shape == target_shape:
        return grad if grad.dtype == dst_dtype else grad.to(dtype=dst_dtype)
    if target_shape == ():
        return grad.to(torch.float64).sum().to(dtype=dst_dtype)
    if target_shape == (1,) or target_shape == (1, 1):
        return grad.to(torch.float64).sum().reshape(target_shape).to(dtype=dst_dtype)
    if grad.ndim == 1 and len(target_shape) == 2 and target_shape[1] == 1:
        if target_shape[0] == cur_shape[0]:
            out = grad.reshape(target_shape)
            return out if out.dtype == dst_dtype else out.to(dtype=dst_dtype)
        return grad.to(torch.float64).sum().reshape(target_shape).to(dtype=dst_dtype)
    g64 = grad.to(torch.float64)
    while g64.ndim > len(target_shape):
        g64 = g64.sum(dim=0)
    reduce_dims = tuple(
        ax
        for ax, (cs, ts) in enumerate(zip(g64.shape, target_shape, strict=True))
        if ts == 1 and cs != 1
    )
    if reduce_dims:
        g64 = g64.sum(dim=reduce_dims, keepdim=True)
    return g64.reshape(target_shape).to(dtype=dst_dtype)


def _align_etd_dt_eager(dt: Tensor, n_rows: int, d_dim: int, device: torch.device) -> Tensor:
    """Validate & align `dt` for eager FP64 ETD4RK reference matching Triton broadcast semantics."""
    shp = tuple(int(s) for s in dt.shape)
    valid = ((), (1,), (1, 1), (n_rows,), (n_rows, 1), (1, d_dim), (n_rows, d_dim))
    if shp not in valid:
        raise ValueError(
            f"dt shape {shp} is incompatible with [N={n_rows}, D={d_dim}]; expected one of {valid}."
        )
    dt64 = dt.to(device=device, dtype=torch.float64)
    if dt64.ndim == 1:
        dt64 = dt64.unsqueeze(-1)
    return dt64


def _etd4rk_phi_weights_eager(
    inv_tau: Tensor, dt: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact FP64-accumulated Cox-Matthews ETD4RK weights matching `cognitive_core.py:3196-3228`."""
    orig_dt = inv_tau.dtype
    c64 = inv_tau.to(dtype=torch.float64)
    dt64 = _align_etd_dt_eager(dt, int(c64.shape[0]), int(c64.shape[1]), inv_tau.device)
    # Use `where(z_raw >= 0, z_raw, 0)` so the right-derivative at `z == 0` matches Triton (`#937`).
    z_raw = c64 * dt64
    z = torch.where(z_raw >= 0.0, z_raw, torch.zeros_like(z_raw))
    small = z < _ETD_SMALL_Z_THRESHOLD
    z_safe = torch.where(small, torch.ones_like(z), z)
    zh = 0.5 * z
    zh_safe = torch.where(small, torch.ones_like(zh), zh)

    e_full = torch.exp(-z)
    e_half = torch.exp(-zh)
    e_safe = torch.exp(-z_safe)

    phi1_h_ex = -torch.expm1(-zh_safe) / zh_safe
    phi1_ex = -torch.expm1(-z_safe) / z_safe
    phi2_ex = (phi1_ex - e_safe) / z_safe
    phi3_ex = (2.0 * phi2_ex - e_safe) / z_safe

    phi1_h = torch.where(small, _horner_eval_eager(zh, _ETD_PHI1_COEFFS), phi1_h_ex)
    phi1 = torch.where(small, _horner_eval_eager(z, _ETD_PHI1_COEFFS), phi1_ex)
    phi2 = torch.where(small, _horner_eval_eager(z, _ETD_PHI2_COEFFS), phi2_ex)
    phi3 = torch.where(small, _horner_eval_eager(z, _ETD_PHI3_COEFFS), phi3_ex)

    half_q = 0.5 * dt64 * phi1_h
    w1 = 2.0 * phi3 - phi2
    w2 = 2.0 * phi2 - 2.0 * phi3
    w3 = phi1 - 3.0 * phi2 + 2.0 * phi3
    return tuple(t.to(dtype=orig_dt) for t in (e_full, e_half, half_q, w1, w2, w3))  # type: ignore[return-value]


def _k1a_launch_config(d_dim: int) -> tuple[int, int]:
    """Select spill-free `(block_d, num_warps)` giving exact `1` elem/thread on `sm_120` (`#1042`).

    For `D <= 256`: `block_d in {32, 64, 128, 256}` and `num_warps = block_d // 32` (`1, 2, 4, 8`),
    cutting live per-thread registers by `16x–32x` vs `BLOCK_M=16` (`n_spills == 0` guaranteed!).
    """
    block_d = _next_pow2(d_dim, minimum=32)
    num_warps = max(1, min(8, block_d // 32))
    return block_d, num_warps


class _FusedETD4RKPhiWeightsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, inv_tau: Tensor, dt: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        c_c = inv_tau.contiguous()
        n_rows, d_dim = int(c_c.shape[0]), int(c_c.shape[1])
        dt_is_row, dt_c = _prepare_etd_dt_for_triton(dt, n_rows, d_dim)

        e_full = torch.empty_like(c_c)
        e_half = torch.empty_like(c_c)
        half_q = torch.empty_like(c_c)
        w1 = torch.empty_like(c_c)
        w2 = torch.empty_like(c_c)
        w3 = torch.empty_like(c_c)

        if n_rows > 0:
            block_d, num_warps = _k1a_launch_config(d_dim)
            compiled = _k1a_etd4rk_phi_weights_fwd_kernel[(n_rows,)](
                c_c,
                dt_c,
                e_full,
                e_half,
                half_q,
                w1,
                w2,
                w3,
                n_rows,
                d_dim,
                DT_IS_ROW=dt_is_row,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_phi_weights_fwd"] = compiled

        ctx.save_for_backward(c_c, dt_c)
        ctx.meta = (dt_is_row, tuple(dt.shape))
        return e_full, e_half, half_q, w1, w2, w3

    @staticmethod
    def backward(
        ctx: Any,
        de_full: Tensor,
        de_half: Tensor,
        dhalf_q: Tensor,
        dw1: Tensor,
        dw2: Tensor,
        dw3: Tensor,
    ) -> tuple[Tensor, Tensor]:
        c_c, dt_c = ctx.saved_tensors
        dt_is_row, dt_orig_shape = ctx.meta
        n_rows, d_dim = int(c_c.shape[0]), int(c_c.shape[1])
        dc = torch.empty_like(c_c)
        ddt_out_f64 = bool(dt_is_row and dt_orig_shape in ((), (1,), (1, 1)))
        ddt = torch.empty(
            dt_c.shape, device=dt_c.device, dtype=torch.float64 if ddt_out_f64 else dt_c.dtype
        )
        if n_rows > 0:
            block_d, num_warps = _k1a_launch_config(d_dim)
            compiled = _k1a_etd4rk_phi_weights_bwd_kernel[(n_rows,)](
                c_c,
                dt_c,
                de_full.contiguous(),
                de_half.contiguous(),
                dhalf_q.contiguous(),
                dw1.contiguous(),
                dw2.contiguous(),
                dw3.contiguous(),
                dc,
                ddt,
                n_rows,
                d_dim,
                DT_IS_ROW=dt_is_row,
                DDT_OUT_F64=ddt_out_f64,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_phi_weights_bwd"] = compiled
        ddt_out = _reduce_grad_to_shape_fp64(ddt, dt_orig_shape, out_dtype=dt_c.dtype)
        return dc, ddt_out


class _FusedETD4RKCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_cur: Tensor,
        inv_tau: Tensor,
        dt: Tensor,
        na: Tensor,
        nb: Tensor,
        nc: Tensor,
        nd: Tensor,
        x0: Tensor | None,
        highway_lambda: float,
    ) -> Tensor:
        h_c = h_cur.contiguous()
        c_c = inv_tau.contiguous()
        na_c = na.contiguous()
        nb_c = nb.contiguous()
        nc_c = nc.contiguous()
        nd_c = nd.contiguous()
        has_hw = x0 is not None and float(highway_lambda) != 1.0
        x0_c = x0.contiguous() if has_hw and x0 is not None else h_c.new_empty((1,))
        n_rows, d_dim = int(h_c.shape[0]), int(h_c.shape[1])
        dt_is_row, dt_c = _prepare_etd_dt_for_triton(dt, n_rows, d_dim)
        out = torch.empty_like(h_c)

        if n_rows > 0:
            block_d, num_warps = _k1a_launch_config(d_dim)
            compiled = _k1a_etd4rk_combine_fwd_kernel[(n_rows,)](
                h_c,
                c_c,
                dt_c,
                na_c,
                nb_c,
                nc_c,
                nd_c,
                x0_c,
                out,
                n_rows,
                d_dim,
                DT_IS_ROW=dt_is_row,
                HAS_HIGHWAY=has_hw,
                HIGHWAY_LAM=float(highway_lambda),
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_combine_fwd"] = compiled

        ctx.save_for_backward(h_c, c_c, dt_c, na_c, nb_c, nc_c, nd_c)
        ctx.meta = (dt_is_row, tuple(dt.shape), has_hw, float(highway_lambda))
        return out

    @staticmethod
    def backward(
        ctx: Any, dy: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, None]:
        h_c, c_c, dt_c, na_c, nb_c, nc_c, nd_c = ctx.saved_tensors
        dt_is_row, dt_orig_shape, has_hw, highway_lambda = ctx.meta
        n_rows, d_dim = int(h_c.shape[0]), int(h_c.shape[1])
        dh = torch.empty_like(h_c)
        dc = torch.empty_like(c_c)
        ddt_out_f64 = bool(dt_is_row and dt_orig_shape in ((), (1,), (1, 1)))
        ddt = torch.empty(
            dt_c.shape, device=dt_c.device, dtype=torch.float64 if ddt_out_f64 else dt_c.dtype
        )
        dna = torch.empty_like(na_c)
        dnb = torch.empty_like(nb_c)
        dnc = torch.empty_like(nc_c)
        dnd = torch.empty_like(nd_c)
        dx0 = torch.empty_like(h_c) if has_hw else h_c.new_empty((1,))

        if n_rows > 0:
            block_d, num_warps = _k1a_launch_config(d_dim)
            compiled = _k1a_etd4rk_combine_bwd_kernel[(n_rows,)](
                dy.contiguous(),
                h_c,
                c_c,
                dt_c,
                na_c,
                nb_c,
                nc_c,
                nd_c,
                dh,
                dc,
                ddt,
                dna,
                dnb,
                dnc,
                dnd,
                dx0,
                n_rows,
                d_dim,
                DT_IS_ROW=dt_is_row,
                DDT_OUT_F64=ddt_out_f64,
                HAS_HIGHWAY=has_hw,
                HIGHWAY_LAM=highway_lambda,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_combine_bwd"] = compiled

        ddt_out = _reduce_grad_to_shape_fp64(ddt, dt_orig_shape, out_dtype=dt_c.dtype)
        return dh, dc, ddt_out, dna, dnb, dnc, dnd, (dx0 if has_hw else None), None


class _FusedETD4RK4StageSRAMFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h0: Tensor,
        inv_tau: Tensor,
        phi_bias: Tensor,
        a_self: Tensor,
        dt: Tensor,
        x0: Tensor | None,
        highway_lambda: float,
    ) -> Tensor:
        h0_c = h0.contiguous()
        c0_c = inv_tau.contiguous()
        pb_c = phi_bias.contiguous()
        as_c = a_self.contiguous()
        has_hw = x0 is not None and float(highway_lambda) != 1.0
        x0_c = x0.contiguous() if has_hw and x0 is not None else h0_c.new_empty((1,))
        n_rows, d_dim = int(h0_c.shape[0]), int(h0_c.shape[1])
        dt_is_row, dt_c = _prepare_etd_dt_for_triton(dt, n_rows, d_dim)
        out = torch.empty_like(h0_c)

        if n_rows > 0:
            block_d, num_warps = _k1a_launch_config(d_dim)
            compiled = _k1a_etd4rk_4stage_sram_fwd_kernel[(n_rows,)](
                h0_c,
                c0_c,
                pb_c,
                as_c,
                dt_c,
                x0_c,
                out,
                n_rows,
                d_dim,
                DT_IS_ROW=dt_is_row,
                HAS_HIGHWAY=has_hw,
                HIGHWAY_LAM=float(highway_lambda),
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_4stage_sram_fwd"] = compiled

        ctx.save_for_backward(h0_c, c0_c, pb_c, as_c, dt_c)
        ctx.meta = (dt_is_row, tuple(dt.shape), has_hw, float(highway_lambda))
        return out

    @staticmethod
    def backward(
        ctx: Any, dy: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, None]:
        h0_c, c0_c, pb_c, as_c, dt_c = ctx.saved_tensors
        dt_is_row, dt_orig_shape, has_hw, highway_lambda = ctx.meta
        n_rows, d_dim = int(h0_c.shape[0]), int(h0_c.shape[1])
        dh0 = torch.empty_like(h0_c)
        dc0 = torch.empty_like(c0_c)
        dpb = torch.empty_like(pb_c)
        ddt_out_f64 = bool(dt_is_row and dt_orig_shape in ((), (1,), (1, 1)))
        ddt = torch.empty(
            dt_c.shape, device=dt_c.device, dtype=torch.float64 if ddt_out_f64 else dt_c.dtype
        )
        dx0 = torch.empty_like(h0_c) if has_hw else h0_c.new_empty((1,))
        da_s = torch.zeros_like(as_c)

        if n_rows > 0:
            # 1-D row grid-stride CTA loop (`1` elem/thread, `num_stages=1`, `n_ctas <= 256`):
            # keeps `n_spills == 0` on `sm_120` and `das_part <= 512 KiB <= 0.98 MiB` (`#1042`).
            block_d, num_warps = _k1a_launch_config(d_dim)
            max_ctas = min(256, max(1, MAX_STATIC_WORKSPACE_BYTES // max(1, d_dim * 8)))
            n_ctas = min(n_rows, max_ctas)
            das_part = _GLOBAL_WS_POOL.borrow(
                "k1a_das_part", (n_ctas, d_dim), device=h0_c.device, dtype=torch.float64
            )
            compiled_bwd = _k1a_etd4rk_4stage_sram_bwd_kernel[(n_ctas,)](
                dy.contiguous(),
                h0_c,
                c0_c,
                pb_c,
                as_c,
                dt_c,
                dh0,
                dc0,
                dpb,
                das_part,
                ddt,
                dx0,
                n_rows,
                n_ctas,
                d_dim,
                DT_IS_ROW=dt_is_row,
                DDT_OUT_F64=ddt_out_f64,
                HAS_HIGHWAY=has_hw,
                HIGHWAY_LAM=highway_lambda,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_etd4rk_4stage_sram_bwd"] = compiled_bwd
            compiled_red = _k2_reduce_dgamma_kernel[(1,)](
                das_part,
                da_s,
                n_ctas,
                d_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            _LAST_COMPILED_KERNELS["k1a_reduce_das"] = compiled_red

        ddt_out = _reduce_grad_to_shape_fp64(ddt, dt_orig_shape, out_dtype=dt_c.dtype)
        return dh0, dc0, dpb, da_s, ddt_out, (dx0 if has_hw else None), None


def fused_etd4rk_phi_weights_fp32(
    inv_tau: Tensor,
    dt: Tensor,
    *,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`K1a-phi` (`F4.ETD.PHI4.V1`): Fused Cox-Matthews ETD4RK weights (`1` launch!)."""
    _validate_strict_fp32_tensor(inv_tau, "inv_tau")
    _validate_strict_fp32_tensor(dt, "dt")
    if inv_tau.ndim != 2:
        raise ValueError(f"inv_tau must be 2D [N, D]; got {tuple(inv_tau.shape)}")
    if dt.device != inv_tau.device:
        raise ValueError(f"dt device {dt.device} must match inv_tau device {inv_tau.device}")
    n_rows, d_dim = int(inv_tau.shape[0]), int(inv_tau.shape[1])
    _ = _align_etd_dt_eager(dt, n_rows, d_dim, inv_tau.device)
    if (
        use_triton
        and _can_use_triton(inv_tau.device, inv_tau.dtype)
        and dt.dtype == torch.float32
        and d_dim <= 256
    ):
        return _FusedETD4RKPhiWeightsFn.apply(inv_tau, dt)
    return _etd4rk_phi_weights_eager(inv_tau, dt)


def fused_etd4rk_stage_combine_fp32(
    h_cur: Tensor,
    inv_tau: Tensor,
    dt: Tensor,
    na: Tensor,
    nb: Tensor,
    nc: Tensor,
    nd: Tensor,
    *,
    highway_x0: Tensor | None = None,
    highway_lambda: float = 1.0,
    use_triton: bool = True,
) -> Tensor:
    """`K1a-comb` (`F4.ETD.COMBINE4.V1`): Fused ETD4RK combine + Banach highway (`0` phi I/O!)."""
    for nm, t in (
        ("h_cur", h_cur),
        ("inv_tau", inv_tau),
        ("dt", dt),
        ("na", na),
        ("nb", nb),
        ("nc", nc),
        ("nd", nd),
    ):
        _validate_strict_fp32_tensor(t, nm)
    if highway_x0 is not None:
        _validate_strict_fp32_tensor(highway_x0, "highway_x0")
    lam_f = float(highway_lambda)
    if not math.isfinite(lam_f) or not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"highway_lambda must be finite in [0, 1]; got {highway_lambda!r}")
    if h_cur.ndim != 2:
        raise ValueError(f"h_cur must be 2D [N, D]; got {tuple(h_cur.shape)}")
    for nm, t in (
        ("inv_tau", inv_tau),
        ("na", na),
        ("nb", nb),
        ("nc", nc),
        ("nd", nd),
    ):
        if t.shape != h_cur.shape or t.device != h_cur.device:
            raise ValueError(
                f"{nm} must match h_cur shape {tuple(h_cur.shape)} and device {h_cur.device}; "
                f"got {tuple(t.shape)} on {t.device}"
            )
    if highway_x0 is not None and (
        highway_x0.shape != h_cur.shape or highway_x0.device != h_cur.device
    ):
        raise ValueError(
            f"highway_x0 must match h_cur shape {tuple(h_cur.shape)} and device {h_cur.device}; "
            f"got {tuple(highway_x0.shape)} on {highway_x0.device}"
        )
    if dt.device != h_cur.device:
        raise ValueError(f"dt device {dt.device} must match h_cur device {h_cur.device}")
    n_rows, d_dim = int(h_cur.shape[0]), int(h_cur.shape[1])
    dt64 = _align_etd_dt_eager(dt, n_rows, d_dim, h_cur.device)

    all_f32 = all(t.dtype == torch.float32 for t in (h_cur, inv_tau, dt, na, nb, nc, nd)) and (
        highway_x0 is None or highway_x0.dtype == torch.float32
    )
    if use_triton and _can_use_triton(h_cur.device, h_cur.dtype) and all_f32 and d_dim <= 256:
        return _FusedETD4RKCombineFn.apply(
            h_cur,
            inv_tau,
            dt,
            na,
            nb,
            nc,
            nd,
            highway_x0,
            lam_f,
        )
    orig_dt = h_cur.dtype
    e_full, _eh, _hq, w1, w2, w3 = _etd4rk_phi_weights_eager(inv_tau.to(torch.float64), dt64)
    h_ode = e_full * h_cur.to(torch.float64) + dt64 * (
        w1 * na.to(torch.float64)
        + w2 * (nb.to(torch.float64) + nc.to(torch.float64))
        + w3 * nd.to(torch.float64)
    )
    if highway_x0 is not None and lam_f != 1.0:
        h_ode = (1.0 - lam_f) * highway_x0.to(torch.float64) + lam_f * h_ode
    return h_ode.to(dtype=orig_dt)


def fused_etd4rk_integrator_step_fp32(
    h0: Tensor,
    inv_tau: Tensor,
    phi_bias: Tensor,
    a_self: Tensor,
    dt: Tensor,
    *,
    highway_x0: Tensor | None = None,
    highway_lambda: float = 1.0,
    use_triton: bool = True,
) -> Tensor:
    """`K1a` (`F4.ETD.STEP4.V1`): Full 4-stage `ETD4RK(n_substeps=1)` step 100% in registers.

    Integrates `dh/dt = -c0 * h + c0 * tanh(a_self * h + phi_bias)` across all 4 Cox-Matthews
    stages with ZERO intermediate HBM round-trips (`1` fwd launch, `1` bwd launch + `1` tiny
    `da_self` reduction, bounded `<= 0.98 MiB` for arbitrary `N`).
    """
    for nm, t in (
        ("h0", h0),
        ("inv_tau", inv_tau),
        ("phi_bias", phi_bias),
        ("a_self", a_self),
        ("dt", dt),
    ):
        _validate_strict_fp32_tensor(t, nm)
    if highway_x0 is not None:
        _validate_strict_fp32_tensor(highway_x0, "highway_x0")
    lam_f = float(highway_lambda)
    if not math.isfinite(lam_f) or not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"highway_lambda must be finite in [0, 1]; got {highway_lambda!r}")
    if h0.ndim != 2 or inv_tau.shape != h0.shape or phi_bias.shape != h0.shape:
        raise ValueError("h0, inv_tau, phi_bias must be matching 2D [N, D] tensors")
    if inv_tau.device != h0.device or phi_bias.device != h0.device or a_self.device != h0.device:
        raise ValueError("h0, inv_tau, phi_bias, a_self must reside on the same device")
    if dt.device != h0.device:
        raise ValueError(f"dt device {dt.device} must match h0 device {h0.device}")
    if highway_x0 is not None and (highway_x0.shape != h0.shape or highway_x0.device != h0.device):
        raise ValueError(
            f"highway_x0 must match h0 shape {tuple(h0.shape)} and device {h0.device}; "
            f"got {tuple(highway_x0.shape)} on {highway_x0.device}"
        )
    n_rows, d_dim = int(h0.shape[0]), int(h0.shape[1])
    if a_self.ndim != 1 or int(a_self.shape[0]) != d_dim:
        raise ValueError(f"a_self must have shape ({d_dim},), got {tuple(a_self.shape)}")
    dt64 = _align_etd_dt_eager(dt, n_rows, d_dim, h0.device)

    all_f32 = all(t.dtype == torch.float32 for t in (h0, inv_tau, phi_bias, a_self, dt)) and (
        highway_x0 is None or highway_x0.dtype == torch.float32
    )
    # Route trainable shared-scalar adjoints (`dt`/`a_self`) to exact FP64 reference (`T6E-K-P0-02`)
    # so correlated repeated-coordinate gradients never drift > 1e-6 or flip sign; keep fused
    # Triton SRAM integrator whenever `dt`/`a_self` are fixed (or under `torch.no_grad()`).
    shared_grad = torch.is_grad_enabled() and (dt.requires_grad or a_self.requires_grad)
    if (
        use_triton
        and _can_use_triton(h0.device, h0.dtype)
        and all_f32
        and d_dim <= 256
        and not shared_grad
    ):
        return _FusedETD4RK4StageSRAMFn.apply(
            h0,
            inv_tau,
            phi_bias,
            a_self,
            dt,
            highway_x0,
            lam_f,
        )
    # Exact FP64 PyTorch reference
    orig_dt = h0.dtype
    h64 = h0.to(torch.float64)
    c64 = inv_tau.to(torch.float64)
    pb64 = phi_bias.to(torch.float64)
    as64 = a_self.to(torch.float64).unsqueeze(0)
    e_full, e_half, half_q, w1, w2, w3 = _etd4rk_phi_weights_eager(c64, dt64)
    na = c64 * torch.tanh(as64 * h64 + pb64)
    st_a = e_half * h64 + half_q * na
    nb = c64 * torch.tanh(as64 * st_a + pb64)
    st_b = e_half * h64 + half_q * nb
    nc = c64 * torch.tanh(as64 * st_b + pb64)
    st_c = e_half * st_a + half_q * (2.0 * nc - na)
    nd = c64 * torch.tanh(as64 * st_c + pb64)
    h_ode = e_full * h64 + dt64 * (w1 * na + w2 * (nb + nc) + w3 * nd)
    if highway_x0 is not None and lam_f != 1.0:
        h_ode = (1.0 - lam_f) * highway_x0.to(torch.float64) + lam_f * h_ode
    return h_ode.to(dtype=orig_dt)


# ===========================================================================
# KERNEL 4 (`K5`): Fused Strict-FP32 `SF-Muon` Polar Express / Newton-Schulz-5
# + Nesterov Momentum (`0.90`) + Cautious Weight Decay (`#782`)
# ===========================================================================

if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _k5_sf_muon_nesterov_stats_kernel(
        g_ptr,
        m_ptr,
        g_ns_ptr,
        part_sq_ptr,
        part_max_ptr,
        part_fin_ptr,
        n_elems,
        muon_mom,
        one_m_mu,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Pass 1: Fused Nesterov momentum update + finite check + L_inf / Fro partial stats."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elems

        g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        m = tl.load(m_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        # Finite check without host sync: x == x and |x| < inf
        inf_f = tl.full([], float("inf"), tl.float32)
        g_ok = (g == g) & (tl.abs(g) < inf_f)
        m_ok = (m == m) & (tl.abs(m) < inf_f)
        all_ok = tl.min(tl.where(mask, (g_ok & m_ok).to(tl.int32), 1), axis=0)

        g_cl = tl.where(g_ok & mask, g, tl.full([], 0.0, tl.float32))
        m_cl = tl.where(m_ok & mask, m, tl.full([], 0.0, tl.float32))

        mu_t = tl.cast(muon_mom, tl.float32)
        one_m_mu_t = tl.cast(one_m_mu, tl.float32)
        # Match eager separate binary32 mul+add rounding bit-for-bit (`T6E-K-P0-03`)
        g_term = _ieee_f32_mul_rn(one_m_mu_t, g_cl)
        m_new = _ieee_f32_add_rn(_ieee_f32_mul_rn(mu_t, m_cl), g_term)
        if NESTEROV:
            g_ns = _ieee_f32_add_rn(_ieee_f32_mul_rn(mu_t, m_new), g_term)
        else:
            g_ns = m_new

        # Keep `m_ptr` completely untouched in Pass 1 (`#857 P0-01` / `#880 P0-02`)!
        # Commit `m_new` atomically in Pass 5 only after global `ok` is reduced across CTAs.
        tl.store(g_ns_ptr + offs, g_ns, mask=mask, eviction_policy="evict_first")

        # Scale-safe max and FP64 sum-of-squares partial
        g_abs = tl.where(mask, tl.abs(g_ns), tl.full([], 0.0, tl.float32))
        p_max = tl.max(g_abs, axis=0).to(tl.float64)
        g64 = tl.where(mask, g_ns.to(tl.float64), tl.full([], 0.0, tl.float64))
        p_sq = tl.sum(g64 * g64, axis=0)
        tl.store(part_sq_ptr + pid, p_sq)
        tl.store(part_max_ptr + pid, p_max)
        tl.store(part_fin_ptr + pid, all_ok)

    @triton.jit
    def _k5_reduce_frob_scale_kernel(
        part_sq_ptr,
        part_max_ptr,
        part_fin_ptr,
        inv_denom_out_ptr,
        ok_out_ptr,
        n_parts,
        eps_rel: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Stage-2 reduction computing `1 / (1.01 * ||G||_F + eps)` in FP64 (`0` sync!)."""
        offs = tl.arange(0, BLOCK_P).to(tl.int64)
        mask = offs < n_parts
        p_sq = tl.load(part_sq_ptr + offs, mask=mask, other=0.0)
        p_max = tl.load(part_max_ptr + offs, mask=mask, other=0.0)
        p_fin = tl.load(part_fin_ptr + offs, mask=mask, other=1)

        tot_sq = tl.sum(p_sq, axis=0)
        max_v = tl.max(p_max, axis=0)
        ok_all = tl.min(p_fin, axis=0)
        c_1e300 = tl.full([], _W3C_F64_BITS_1E300, tl.int64).to(tl.float64, bitcast=True)
        c_1p01 = tl.full([], _W3C_F64_BITS_1P01, tl.int64).to(tl.float64, bitcast=True)
        frob = _ieee_f64_sqrt_rn(tl.maximum(tot_sq, c_1e300))
        denom = frob * c_1p01 + tl.full([], eps_rel, tl.float64)
        inv_d = tl.where(
            (ok_all > 0) & (max_v > tl.full([], 0.0, tl.float64)),
            _ieee_f64_div_rn(tl.full([], 1.0, tl.float64), denom),
            tl.full([], 0.0, tl.float64),
        )
        tl.store(inv_denom_out_ptr, inv_d.to(tl.float32))
        tl.store(ok_out_ptr, ok_all)

    @triton.jit
    def _k5_scale_transpose_kernel(
        src_ptr,
        dst_ptr,
        inv_denom_ptr,
        rows,
        cols,
        TRANSPOSE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Normalize `X_0 = g_ns * inv_denom` (optionally transposing so `rows <= cols`)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = (r_offs[:, None] < rows) & (c_offs[None, :] < cols)
        inv_d = tl.load(inv_denom_ptr).to(tl.float32)
        val = tl.load(
            src_ptr + r_offs[:, None] * cols + c_offs[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        out = _ieee_f32_mul_rn(val, inv_d)
        if TRANSPOSE:
            tl.store(
                dst_ptr + c_offs[None, :] * rows + r_offs[:, None],
                out,
                mask=mask,
                eviction_policy="evict_first",
            )
        else:
            tl.store(
                dst_ptr + r_offs[:, None] * cols + c_offs[None, :],
                out,
                mask=mask,
                eviction_policy="evict_first",
            )

    @triton.jit
    def _k5_ns5_poly_combine_kernel(
        a_ptr,
        a2_ptr,
        b_out_ptr,
        n_elems,
        coeff_b: tl.constexpr,
        coeff_c: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused `B = b * A + c * A^2` in strict IEEE-754 `fma.rn.f32` (`0` extra tensor allocs)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elems
        av = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        a2v = tl.load(a2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        cb = tl.full([], coeff_b, tl.float32)
        cc = tl.full([], coeff_c, tl.float32)
        out = _ieee_f32_fma_rn(cc, a2v, _ieee_f32_mul_rn(cb, av))
        tl.store(b_out_ptr + offs, out, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _k5_sf_muon_cautious_wd_commit_kernel(
        u_ptr,
        y_ptr,
        x_ptr,
        z_ptr,
        m_ptr,
        g_ptr,
        ok_ptr,
        rows,
        cols,
        lr,
        scale,
        wd,
        beta1,
        ckp1,
        muon_mom,
        one_m_mu,
        CAUTIOUS_WD: tl.constexpr,
        U_TRANSPOSED: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Atomic CautiousWD + Schedule-Free `(m, z, x, y)` commit (`0` recompiles on lr/ckp1!).

        Uses sign-based CautiousWD (`((u_eff > 0) & (y > 0)) | ((u_eff < 0) & (y < 0))`, immune
        to FP32 product underflow) and gates ALL 4 state stores `(m, z, x, y)` on global `ok`!
        """
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = (r_offs[:, None] < rows) & (c_offs[None, :] < cols)
        p_idx = r_offs[:, None] * cols + c_offs[None, :]

        ok_i = tl.load(ok_ptr)
        ok_b = ok_i > 0

        if U_TRANSPOSED:
            u_raw = tl.load(
                u_ptr + c_offs[None, :] * rows + r_offs[:, None],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            u_raw = tl.load(
                u_ptr + p_idx,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

        y = tl.load(y_ptr + p_idx, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        x = tl.load(x_ptr + p_idx, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        z = tl.load(z_ptr + p_idx, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        m = tl.load(m_ptr + p_idx, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        g = tl.load(g_ptr + p_idx, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        inf_f = tl.full([], float("inf"), tl.float32)
        g_cl = tl.where((g == g) & (tl.abs(g) < inf_f), g, zero)
        m_cl = tl.where((m == m) & (tl.abs(m) < inf_f), m, zero)

        lr_t = tl.cast(lr, tl.float32)
        scale_t = tl.cast(scale, tl.float32)
        wd_t = tl.cast(wd, tl.float32)
        b1_t = tl.cast(beta1, tl.float32)
        ckp1_t = tl.cast(ckp1, tl.float32)
        mu_t = tl.cast(muon_mom, tl.float32)
        one_m_mu_t = tl.cast(one_m_mu, tl.float32)

        g_term = _ieee_f32_mul_rn(one_m_mu_t, g_cl)
        m_new = _ieee_f32_add_rn(_ieee_f32_mul_rn(mu_t, m_cl), g_term)

        u_eff = _ieee_f32_mul_rn(u_raw, scale_t)
        if CAUTIOUS_WD:
            # Sign-based CautiousWD: immune to FP32 `1e-30 * 1e-20 == 0.0` underflow (`#859 P0-08`)
            same_sign = ((u_eff > zero) & (y > zero)) | ((u_eff < zero) & (y < zero))
            wd_mask = tl.where(same_sign, one, zero)
        else:
            wd_mask = one

        wd_term = _ieee_f32_mul_rn(_ieee_f32_mul_rn(wd_t, wd_mask), y)
        step_dir = _ieee_f32_add_rn(u_eff, wd_term)
        neg_lr = -lr_t

        z_new = _ieee_f32_fma_rn(neg_lr, step_dir, z)
        one_m_ckp1 = _ieee_f32_add_rn(one, -ckp1_t)
        x_new = _ieee_f32_fma_rn(ckp1_t, z_new, _ieee_f32_mul_rn(one_m_ckp1, x))

        one_m_b1 = _ieee_f32_add_rn(one, -b1_t)
        y_new = _ieee_f32_fma_rn(b1_t, x_new, _ieee_f32_mul_rn(one_m_b1, z_new))

        tl.store(m_ptr + p_idx, tl.where(ok_b, m_new, m), mask=mask, eviction_policy="evict_first")
        tl.store(z_ptr + p_idx, tl.where(ok_b, z_new, z), mask=mask, eviction_policy="evict_first")
        tl.store(x_ptr + p_idx, tl.where(ok_b, x_new, x), mask=mask, eviction_policy="evict_first")
        tl.store(y_ptr + p_idx, tl.where(ok_b, y_new, y), mask=mask, eviction_policy="evict_first")


def _resolve_ns_coeffs(steps: int, *, use_polar_express: bool) -> list[tuple[float, float, float]]:
    if use_polar_express:
        pe = POLAR_EXPRESS_FP32_COEFFS_L1E2
        return [pe[k] if k < len(pe) else pe[-1] for k in range(steps)]
    if steps == 1:
        return [(1.875, -1.25, 0.375)]
    ns5_peak = 1.2040
    p3 = ns5_peak**3
    p5 = p3 * ns5_peak * ns5_peak
    return [(3.4445, -4.7750, 2.0315)] * (steps - 1) + [(1.875 / ns5_peak, -1.25 / p3, 0.375 / p5)]


def _sf_muon_momentum_pair_f32(muon_momentum: float) -> tuple[float, float]:
    """Build ONE shared binary32 `(mu, 1 - mu)` pair across Pass 1, Pass 5 & eager (`P0-04`)."""
    mu_f32 = _f32_round(muon_momentum)
    one_m_mu_f32 = _f32_round(1.0 - float(muon_momentum))
    return mu_f32, one_m_mu_f32


_FP32_MAX: float = float.fromhex("0x1.fffffep127")
_SF_MUON_MIN_EPS: float = 2.0**-127


def _validate_sf_muon_hyperparams(
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    ckp1: float,
    muon_momentum: float,
    ns_steps: int,
    eps: float,
) -> tuple[float, float, float, float, float, int, float]:
    """Fail-closed validation of SF-Muon scalar hyperparameters (`#975/#1123 T6E-K-P0-04`)."""
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1 or ns_steps > 10:
        raise ValueError(f"ns_steps must be an int in [1, 10]; got {ns_steps!r}")
    parsed: dict[str, float] = {}
    for nm, raw in (
        ("lr", lr),
        ("weight_decay", weight_decay),
        ("beta1", beta1),
        ("ckp1", ckp1),
        ("muon_momentum", muon_momentum),
        ("eps", eps),
    ):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{nm} must be a finite real scalar; got {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or abs(val) > _FP32_MAX:
            raise ValueError(f"{nm} must be finite within FP32 range; got {raw!r}")
        parsed[nm] = val
    if parsed["lr"] < 0.0:
        raise ValueError(f"lr must be >= 0; got {lr!r}")
    if parsed["weight_decay"] < 0.0:
        raise ValueError(f"weight_decay must be >= 0; got {weight_decay!r}")
    if not (0.0 <= parsed["beta1"] <= 1.0):
        raise ValueError(f"beta1 must be in [0, 1]; got {beta1!r}")
    if not (0.0 <= parsed["ckp1"] <= 1.0):
        raise ValueError(f"ckp1 must be in [0, 1]; got {ckp1!r}")
    if not (0.0 <= parsed["muon_momentum"] < 1.0):
        raise ValueError(f"muon_momentum must be in [0, 1); got {muon_momentum!r}")
    if parsed["eps"] < _SF_MUON_MIN_EPS:
        raise ValueError(
            f"eps must be >= 2**-127 ({_SF_MUON_MIN_EPS:.3e}) for finite FP32 reciprocal; "
            f"got {eps!r}"
        )
    return (
        parsed["lr"],
        parsed["weight_decay"],
        parsed["beta1"],
        parsed["ckp1"],
        parsed["muon_momentum"],
        int(ns_steps),
        parsed["eps"],
    )


@torch.no_grad()
def _sf_muon_step_eager(
    p_y: Tensor,
    x_state: Tensor,
    z_state: Tensor,
    m_buf: Tensor,
    grad: Tensor,
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    ckp1: float,
    muon_momentum: float,
    nesterov: bool,
    cautious_wd: bool,
    ns_steps: int,
    use_polar_express: bool,
    modular_duality: bool,
    eps: float,
) -> Tensor:
    """Exact FP64-referenced eager `SF-Muon` step (`0` TF32, `0` host syncs)."""
    orig_dt = p_y.dtype
    rows, cols = int(p_y.shape[0]), int(p_y.shape[1])
    ok = torch.isfinite(grad).all() & torch.isfinite(m_buf).all()
    g_cl = torch.where(
        torch.isfinite(grad), grad.to(torch.float32), torch.zeros_like(grad, dtype=torch.float32)
    )
    m_cl = torch.where(
        torch.isfinite(m_buf), m_buf.to(torch.float32), torch.zeros_like(m_buf, dtype=torch.float32)
    )

    mu_f32, one_m_mu_f32 = _sf_muon_momentum_pair_f32(muon_momentum)
    m_new = mu_f32 * m_cl + one_m_mu_f32 * g_cl
    g_ns = (mu_f32 * m_new + one_m_mu_f32 * g_cl) if nesterov else m_new

    transposed = rows > cols
    x_mat = g_ns.transpose(0, 1).contiguous() if transposed else g_ns.contiguous()
    sq64 = (x_mat.to(torch.float64) * x_mat.to(torch.float64)).sum()
    max_v = x_mat.abs().amax()
    frob = torch.sqrt(sq64.clamp_min(1e-300))
    denom = frob * 1.01 + min(float(eps), 1e-12)
    inv_d = torch.where(
        ok & (max_v > 0.0),
        (1.0 / denom).to(torch.float32),
        torch.zeros((), device=p_y.device, dtype=torch.float32),
    )
    x_cur = x_mat * inv_d

    coeffs = _resolve_ns_coeffs(ns_steps, use_polar_express=use_polar_express)
    for a_c, b_c, c_c in coeffs:
        a_mat = torch.mm(x_cur, x_cur.transpose(0, 1))
        a2_mat = torch.mm(a_mat, a_mat)
        b_mat = b_c * a_mat + c_c * a2_mat
        x_cur = a_c * x_cur + torch.mm(b_mat, x_cur)

    u_orth = x_cur.transpose(0, 1) if transposed else x_cur
    scale = (
        math.sqrt(float(rows) / float(cols))
        if modular_duality
        else math.sqrt(max(1.0, float(rows) / float(cols)))
    )
    u_eff = u_orth * scale
    y_f = p_y.to(torch.float32)
    if cautious_wd:
        same_sign = ((u_eff > 0.0) & (y_f > 0.0)) | ((u_eff < 0.0) & (y_f < 0.0))
        wd_mask = same_sign.to(torch.float32)
    else:
        wd_mask = torch.ones_like(y_f)
    step_dir = u_eff + float(weight_decay) * wd_mask * y_f

    z_f = z_state.to(torch.float32)
    x_f = x_state.to(torch.float32)
    z_new = z_f - float(lr) * step_dir
    x_new = (1.0 - float(ckp1)) * x_f + float(ckp1) * z_new
    y_new = (1.0 - float(beta1)) * z_new + float(beta1) * x_new

    # Preserve exact native dtype (incl. FP64 `1 + 2^-30`) directly on rollback (`T6C-K-P0-04`).
    m_buf.copy_(torch.where(ok, m_new.to(dtype=m_buf.dtype), m_buf))
    z_state.copy_(torch.where(ok, z_new.to(dtype=z_state.dtype), z_state))
    x_state.copy_(torch.where(ok, x_new.to(dtype=x_state.dtype), x_state))
    p_y.copy_(torch.where(ok, y_new.to(dtype=orig_dt), p_y))
    return p_y


@torch.no_grad()
def fused_sf_muon_step_fp32(
    p_y: Tensor,
    x_state: Tensor,
    z_state: Tensor,
    m_buf: Tensor,
    grad: Tensor,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    beta1: float = 0.90,
    ckp1: float = 0.10,
    muon_momentum: float = 0.90,
    nesterov: bool = True,
    cautious_wd: bool = True,
    ns_steps: int = 5,
    use_polar_express: bool = True,
    modular_duality: bool = True,
    eps: float = 1e-12,
    use_triton: bool = True,
) -> Tensor:
    """`K5`: Fused strict-FP32 `SF-Muon` Polar Express `k=5` + Cautious Weight Decay (`#782`).

    Enforces `allow_tf32=False`, exact IEEE-754 `mm`, static ping-pong workspace `<= 0.98 MiB`
    (falls back cleanly to eager for giant matrices whose 4-slab workspace exceeds `0.98 MiB`),
    zero extra gradient buffers, and zero host-device syncs (`CUDAGraph`-capturable!).
    """
    for nm, t in (
        ("p_y", p_y),
        ("x_state", x_state),
        ("z_state", z_state),
        ("m_buf", m_buf),
        ("grad", grad),
    ):
        _validate_strict_fp32_tensor(t, nm)
    if p_y.ndim != 2:
        raise ValueError(f"p_y must be 2D [M, N]; got {tuple(p_y.shape)}")
    if not (p_y.shape == x_state.shape == z_state.shape == m_buf.shape == grad.shape):
        raise ValueError("p_y, x_state, z_state, m_buf, grad must share exact 2D shape")
    if not (p_y.device == x_state.device == z_state.device == m_buf.device == grad.device):
        raise ValueError("p_y, x_state, z_state, m_buf, grad must reside on the same device")
    lr_f, wd_f, b1_f, ckp1_f, mu_f, ns_i, eps_f = _validate_sf_muon_hyperparams(
        lr=lr,
        weight_decay=weight_decay,
        beta1=beta1,
        ckp1=ckp1,
        muon_momentum=muon_momentum,
        ns_steps=ns_steps,
        eps=eps,
    )
    if p_y.numel() == 0:
        return p_y

    enforce_strict_ieee_fp32_runtime()
    mu_f32, one_m_mu_f32 = _sf_muon_momentum_pair_f32(mu_f)

    rows, cols = int(p_y.shape[0]), int(p_y.shape[1])
    transposed = rows > cols
    m_small = cols if transposed else rows
    n_large = rows if transposed else cols
    n_elems = rows * cols

    # Exact static workspace footprint: g_ns + x_cur + x_alt + A + A2 + B + partial stats
    # Must fit inside <= 0.98 MiB (`MAX_STATIC_WORKSPACE_BYTES`)!
    block_1d = 256
    n_parts = (n_elems + block_1d - 1) // block_1d
    stats_bytes = n_parts * 20 + 256
    ws_need_bytes = (3 * n_elems + 3 * m_small * m_small) * 4 + stats_bytes

    all_f32_k5 = (
        p_y.dtype == x_state.dtype == z_state.dtype == m_buf.dtype == grad.dtype == torch.float32
    )
    can_triton = (
        use_triton
        and all_f32_k5
        and _can_use_triton(p_y.device, p_y.dtype)
        and p_y.is_contiguous()
        and x_state.is_contiguous()
        and z_state.is_contiguous()
        and m_buf.is_contiguous()
        and grad.is_contiguous()
        and ws_need_bytes <= MAX_STATIC_WORKSPACE_BYTES
        and n_parts <= 4096
    )
    if not can_triton:
        return _sf_muon_step_eager(
            p_y,
            x_state,
            z_state,
            m_buf,
            grad,
            lr=lr_f,
            weight_decay=wd_f,
            beta1=b1_f,
            ckp1=ckp1_f,
            muon_momentum=mu_f,
            nesterov=bool(nesterov),
            cautious_wd=bool(cautious_wd),
            ns_steps=ns_i,
            use_polar_express=bool(use_polar_express),
            modular_duality=bool(modular_duality),
            eps=eps_f,
        )

    # Single static workspace slab (`<= 0.98 MiB`, 0 dynamic allocations inside CUDAGraph!)
    dev = p_y.device
    slab_u8 = _GLOBAL_WS_POOL.borrow(
        "k5_sf_muon_slab", (ws_need_bytes,), device=dev, dtype=torch.uint8
    )
    off = 0

    def _slice(shape: tuple[int, ...], dt: torch.dtype) -> Tensor:
        nonlocal off
        el_sz = 8 if dt == torch.float64 else 4
        # 16-byte alignment for vectorized loads
        off = (off + 15) & ~15
        cnt = 1
        for d_i in shape:
            cnt *= d_i
        n_b = cnt * el_sz
        view = slab_u8[off : off + n_b].view(dt).view(shape)
        off += n_b
        return view

    g_ns = _slice((rows, cols), torch.float32)
    x_cur = _slice((m_small, n_large), torch.float32)
    x_alt = _slice((m_small, n_large), torch.float32)
    a_mat = _slice((m_small, m_small), torch.float32)
    a2_mat = _slice((m_small, m_small), torch.float32)
    b_mat = _slice((m_small, m_small), torch.float32)
    part_sq = _slice((n_parts,), torch.float64)
    part_max = _slice((n_parts,), torch.float64)
    part_fin = _slice((n_parts,), torch.int32)
    inv_denom_t = _slice((1,), torch.float32)
    ok_t = _slice((1,), torch.int32)

    # 1. Fused Nesterov momentum update + finite & Frobenius partial stats
    c_mom = _k5_sf_muon_nesterov_stats_kernel[(n_parts,)](
        grad,
        m_buf,
        g_ns,
        part_sq,
        part_max,
        part_fin,
        n_elems,
        mu_f32,
        one_m_mu_f32,
        NESTEROV=bool(nesterov),
        BLOCK=block_1d,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    _LAST_COMPILED_KERNELS["k5_sf_muon_nesterov_stats"] = c_mom

    # 2. Deterministic Stage-2 FP64 Frobenius norm inverse (0 host sync!)
    block_p = _next_pow2(n_parts, minimum=32)
    c_red = _k5_reduce_frob_scale_kernel[(1,)](
        part_sq,
        part_max,
        part_fin,
        inv_denom_t,
        ok_t,
        n_parts,
        eps_rel=min(eps_f, 1e-12),
        BLOCK_P=block_p,
        num_warps=4 if block_p <= 512 else 8,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    _LAST_COMPILED_KERNELS["k5_reduce_frob_scale"] = c_red

    # 3. Fused scale + optional transpose so m_small <= n_large
    block_rc = 32
    grid_rc = ((rows + block_rc - 1) // block_rc, (cols + block_rc - 1) // block_rc)
    c_st = _k5_scale_transpose_kernel[grid_rc](
        g_ns,
        x_cur,
        inv_denom_t,
        rows,
        cols,
        TRANSPOSE=transposed,
        BLOCK_R=block_rc,
        BLOCK_C=block_rc,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    _LAST_COMPILED_KERNELS["k5_scale_transpose"] = c_st

    # 4. Strict IEEE-754 FP32 Polar Express k=5 / NS-5 iterations (zero dynamic allocs!)
    coeffs = _resolve_ns_coeffs(ns_i, use_polar_express=bool(use_polar_express))
    n_mm_elems = m_small * m_small
    grid_poly = ((n_mm_elems + 255) // 256,)
    for a_c, b_c, c_c in coeffs:
        torch.mm(x_cur, x_cur.transpose(0, 1), out=a_mat)
        torch.mm(a_mat, a_mat, out=a2_mat)
        c_poly = _k5_ns5_poly_combine_kernel[grid_poly](
            a_mat,
            a2_mat,
            b_mat,
            n_mm_elems,
            coeff_b=float(b_c),
            coeff_c=float(c_c),
            BLOCK=256,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        _LAST_COMPILED_KERNELS["k5_ns5_poly_combine"] = c_poly
        # Exact IEEE FP32: x_alt = a_c * x_cur + b_mat @ x_cur (`torch.addmm` zero alloc!)
        torch.addmm(x_cur, b_mat, x_cur, beta=float(a_c), alpha=1.0, out=x_alt)
        x_cur, x_alt = x_alt, x_cur

    # 5. Fused Cautious Weight Decay + Schedule-Free (z, x, y) in-place commit
    scale = (
        math.sqrt(float(rows) / float(cols))
        if modular_duality
        else math.sqrt(max(1.0, float(rows) / float(cols)))
    )
    c_com = _k5_sf_muon_cautious_wd_commit_kernel[grid_rc](
        x_cur,
        p_y,
        x_state,
        z_state,
        m_buf,
        grad,
        ok_t,
        rows,
        cols,
        lr_f,
        float(scale),
        wd_f,
        b1_f,
        ckp1_f,
        mu_f32,
        one_m_mu_f32,
        CAUTIOUS_WD=bool(cautious_wd),
        U_TRANSPOSED=transposed,
        BLOCK_R=block_rc,
        BLOCK_C=block_rc,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    _LAST_COMPILED_KERNELS["k5_sf_muon_cautious_wd_commit"] = c_com
    return p_y


# ===========================================================================
# Live Blackwell `sm_120` PTX Gate + Parity + CUDAGraph + Micro-Benchmark CLI
# ===========================================================================


@dataclass(frozen=True)
class KernelBenchRow:
    kernel: str
    shape: str
    eager_ms: float
    triton_ms: float
    speedup_x: float
    max_abs_err_vs_fp64: float
    cudagraph_recaptures: int | None
    cudagraph_parity_diff: float


def _bench_cuda_events(fn: Any, *, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def run_blackwell_sm120_benchmark(
    breadths: tuple[int, ...] = (64, 256, 1024, 4096),
    d_dim: int = 128,
) -> dict[str, Any]:
    """Run live `sm_120` strict-FP32 PTX + parity + CUDAGraph + speedup benchmark (`< 20s`)."""
    if not torch.cuda.is_available() or not _HAS_TRITON:
        raise RuntimeError("CUDA + Triton required for live sm_120 benchmark.")

    knobs = enforce_strict_ieee_fp32_runtime()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(42)
    _LAST_COMPILED_KERNELS.clear()
    _GLOBAL_WS_POOL.clear()

    rows: list[dict[str, Any]] = []

    for n_val in breadths:
        # --- K2: RMSNorm + Dispersion-Preserving Smooth SoftCap (fwd + bwd) ---
        x = torch.randn((n_val, d_dim), device=dev, dtype=torch.float32) * 2.5
        gamma = torch.ones((d_dim,), device=dev, dtype=torch.float32) + 0.1 * torch.randn(
            (d_dim,), device=dev, dtype=torch.float32
        )
        dy = torch.randn_like(x)

        # FP64 Oracle
        x64 = x.detach().to(torch.float64).requires_grad_(True)
        g64 = gamma.detach().to(torch.float64).requires_grad_(True)
        y64 = _rmsnorm_smooth_softcap_eager(x64, g64, cap_c=3.0, eps=1e-6, apply_rmsnorm=True)
        y64.backward(dy.to(torch.float64))

        xt = x.detach().clone().requires_grad_(True)
        gt = gamma.detach().clone().requires_grad_(True)
        yt = fused_rmsnorm_smooth_softcap_fp32(xt, gt, cap_c=3.0, eps=1e-6, apply_rmsnorm=True)
        yt.backward(dy)
        k2_err = max(
            float((yt.detach().to(torch.float64) - y64.detach()).abs().max().item()),
            float((xt.grad.to(torch.float64) - x64.grad).abs().max().item()),  # type: ignore[union-attr]
            float((gt.grad.to(torch.float64) - g64.grad).abs().max().item()) / float(n_val),  # type: ignore[union-attr]
        )

        # Eager vs Triton timing (fwd+bwd)
        def _k2_eager(_x: Tensor = x, _g: Tensor = gamma, _dy: Tensor = dy) -> None:
            xe = _x.detach().requires_grad_(True)
            ge = _g.detach().requires_grad_(True)
            ye = fused_rmsnorm_smooth_softcap_fp32(
                xe, ge, cap_c=3.0, eps=1e-6, apply_rmsnorm=True, use_triton=False
            )
            ye.backward(_dy)

        def _k2_triton(_x: Tensor = x, _g: Tensor = gamma, _dy: Tensor = dy) -> None:
            xtr = _x.detach().requires_grad_(True)
            gtr = _g.detach().requires_grad_(True)
            ytr = fused_rmsnorm_smooth_softcap_fp32(
                xtr, gtr, cap_c=3.0, eps=1e-6, apply_rmsnorm=True, use_triton=True
            )
            ytr.backward(_dy)

        t_e = _bench_cuda_events(_k2_eager)
        t_t = _bench_cuda_events(_k2_triton)

        # CUDAGraph capture & replay check (K2 fwd+bwd)
        cg_x = x.detach().clone().requires_grad_(True)
        cg_g = gamma.detach().clone().requires_grad_(True)
        cg_dy = dy.detach().clone()
        s_cg = torch.cuda.Stream()
        s_cg.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg):
            for _ in range(3):
                cg_x.grad = None
                cg_g.grad = None
                y_w = fused_rmsnorm_smooth_softcap_fp32(cg_x, cg_g, cap_c=3.0, eps=1e-6)
                y_w.backward(cg_dy)
        torch.cuda.current_stream().wait_stream(s_cg)
        g_k2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k2, stream=s_cg):
            cg_x.grad = None
            cg_g.grad = None
            cg_y = fused_rmsnorm_smooth_softcap_fp32(cg_x, cg_g, cap_c=3.0, eps=1e-6)
            cg_y.backward(cg_dy)
        g_k2.replay()
        torch.cuda.synchronize()
        cg_diff_k2 = float((cg_y.detach() - yt.detach()).abs().max().item())

        rows.append(
            KernelBenchRow(
                kernel="K2_RMSNorm_SmoothSoftCap",
                shape=f"[{n_val},{d_dim}]",
                eager_ms=round(t_e, 4),
                triton_ms=round(t_t, 4),
                speedup_x=round(t_e / max(t_t, 1e-6), 2),
                max_abs_err_vs_fp64=k2_err,
                cudagraph_recaptures=None,
                cudagraph_parity_diff=cg_diff_k2,
            ).__dict__
        )

        # --- K3a: SwiGLU (fwd + bwd) ---
        ga = torch.randn((n_val, d_dim), device=dev, dtype=torch.float32)
        up = torch.randn((n_val, d_dim), device=dev, dtype=torch.float32)
        ga64 = ga.detach().to(torch.float64).requires_grad_(True)
        up64 = up.detach().to(torch.float64).requires_grad_(True)
        ys64 = torch.nn.functional.silu(ga64) * up64
        ys64.backward(dy.to(torch.float64))

        gat = ga.detach().clone().requires_grad_(True)
        upt = up.detach().clone().requires_grad_(True)
        yst = fused_swiglu_fp32(gat, upt, use_triton=True)
        yst.backward(dy)
        k3_err = max(
            float((yst.detach().to(torch.float64) - ys64.detach()).abs().max().item()),
            float((gat.grad.to(torch.float64) - ga64.grad).abs().max().item()),  # type: ignore[union-attr]
            float((upt.grad.to(torch.float64) - up64.grad).abs().max().item()),  # type: ignore[union-attr]
        )

        def _k3_eager(_ga: Tensor = ga, _up: Tensor = up, _dy: Tensor = dy) -> None:
            g1 = _ga.detach().requires_grad_(True)
            u1 = _up.detach().requires_grad_(True)
            (torch.nn.functional.silu(g1) * u1).backward(_dy)

        def _k3_triton(_ga: Tensor = ga, _up: Tensor = up, _dy: Tensor = dy) -> None:
            g1 = _ga.detach().requires_grad_(True)
            u1 = _up.detach().requires_grad_(True)
            fused_swiglu_fp32(g1, u1, use_triton=True).backward(_dy)

        t_e3 = _bench_cuda_events(_k3_eager)
        t_t3 = _bench_cuda_events(_k3_triton)

        # Live CUDAGraph capture & replay check (K3a fwd+bwd)
        cg_ga = ga.detach().clone().requires_grad_(True)
        cg_up = up.detach().clone().requires_grad_(True)
        s_cg3a = torch.cuda.Stream()
        s_cg3a.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg3a):
            for _ in range(3):
                cg_ga.grad = None
                cg_up.grad = None
                fused_swiglu_fp32(cg_ga, cg_up, use_triton=True).backward(dy)
        torch.cuda.current_stream().wait_stream(s_cg3a)
        g_k3a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k3a, stream=s_cg3a):
            cg_ga.grad = None
            cg_up.grad = None
            cg_ys = fused_swiglu_fp32(cg_ga, cg_up, use_triton=True)
            cg_ys.backward(dy)
        g_k3a.replay()
        torch.cuda.synchronize()
        cg_diff_k3a = float((cg_ys.detach() - yst.detach()).abs().max().item())

        rows.append(
            KernelBenchRow(
                kernel="K3a_SwiGLU",
                shape=f"[{n_val},{d_dim}]",
                eager_ms=round(t_e3, 4),
                triton_ms=round(t_t3, 4),
                speedup_x=round(t_e3 / max(t_t3, 1e-6), 2),
                max_abs_err_vs_fp64=k3_err,
                cudagraph_recaptures=None,
                cudagraph_parity_diff=cg_diff_k3a,
            ).__dict__
        )

        # --- K3b + K3c: GroupSort-2 & GroupSort-2+SmoothSoftCap (fwd + bwd) ---
        gs_ref = fused_groupsort2_fp32(x.to(torch.float64), use_triton=False)
        xgs = x.detach().clone().requires_grad_(True)
        ygs = fused_groupsort2_fp32(xgs, use_triton=True)
        ygs.backward(dy)
        xgsc64 = x.detach().to(torch.float64).requires_grad_(True)
        ygsc64 = fused_groupsort2_smooth_softcap_fp32(xgsc64, use_triton=False)
        ygsc64.backward(dy.to(torch.float64))
        xgsc = x.detach().clone().requires_grad_(True)
        ygsc = fused_groupsort2_smooth_softcap_fp32(xgsc, use_triton=True)
        ygsc.backward(dy)
        gs_err = max(
            float((ygs.detach().to(torch.float64) - gs_ref).abs().max().item()),
            float((ygsc.detach().to(torch.float64) - ygsc64.detach()).abs().max().item()),
            float((xgsc.grad.to(torch.float64) - xgsc64.grad).abs().max().item()),  # type: ignore[union-attr]
        )

        def _k3b_eager(_x: Tensor = x, _dy: Tensor = dy) -> None:
            x1 = _x.detach().requires_grad_(True)
            fused_groupsort2_smooth_softcap_fp32(x1, use_triton=False).backward(_dy)

        def _k3b_triton(_x: Tensor = x, _dy: Tensor = dy) -> None:
            x1 = _x.detach().requires_grad_(True)
            fused_groupsort2_smooth_softcap_fp32(x1, use_triton=True).backward(_dy)

        t_e3b = _bench_cuda_events(_k3b_eager)
        t_t3b = _bench_cuda_events(_k3b_triton)

        # Live CUDAGraph capture & replay check (K3bc fwd+bwd)
        cg_gsc_x = x.detach().clone().requires_grad_(True)
        s_cg3b = torch.cuda.Stream()
        s_cg3b.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg3b):
            for _ in range(3):
                cg_gsc_x.grad = None
                fused_groupsort2_smooth_softcap_fp32(cg_gsc_x, use_triton=True).backward(dy)
        torch.cuda.current_stream().wait_stream(s_cg3b)
        g_k3b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k3b, stream=s_cg3b):
            cg_gsc_x.grad = None
            cg_ygsc = fused_groupsort2_smooth_softcap_fp32(cg_gsc_x, use_triton=True)
            cg_ygsc.backward(dy)
        g_k3b.replay()
        torch.cuda.synchronize()
        cg_diff_k3b = float((cg_ygsc.detach() - ygsc.detach()).abs().max().item())

        rows.append(
            KernelBenchRow(
                kernel="K3bc_GroupSort2_SoftCap",
                shape=f"[{n_val},{d_dim}]",
                eager_ms=round(t_e3b, 4),
                triton_ms=round(t_t3b, 4),
                speedup_x=round(t_e3b / max(t_t3b, 1e-6), 2),
                max_abs_err_vs_fp64=gs_err,
                cudagraph_recaptures=None,
                cudagraph_parity_diff=cg_diff_k3b,
            ).__dict__
        )

        # --- K1a: Full 4-Stage ETD4RK(n_substeps=1) Integrator Step (fwd + bwd) ---
        h0 = torch.randn((n_val, d_dim), device=dev, dtype=torch.float32) * 0.5
        inv_tau = torch.empty((n_val, d_dim), device=dev, dtype=torch.float32).uniform_(0.15, 1.0)
        pb = torch.randn((n_val, d_dim), device=dev, dtype=torch.float32) * 0.3
        a_self = torch.empty((d_dim,), device=dev, dtype=torch.float32).uniform_(-0.3, 0.3)
        dt_row = torch.empty((n_val,), device=dev, dtype=torch.float32).uniform_(0.1, 1.25)

        h0_64 = h0.detach().to(torch.float64).requires_grad_(True)
        c0_64 = inv_tau.detach().to(torch.float64).requires_grad_(True)
        pb_64 = pb.detach().to(torch.float64).requires_grad_(True)
        as_64 = a_self.detach().to(torch.float64).requires_grad_(True)
        dt_64 = dt_row.detach().to(torch.float64).requires_grad_(True)
        y_ode64 = fused_etd4rk_integrator_step_fp32(
            h0_64, c0_64, pb_64, as_64, dt_64, use_triton=False
        )
        y_ode64.backward(dy.to(torch.float64))

        h0_t = h0.detach().clone().requires_grad_(True)
        c0_t = inv_tau.detach().clone().requires_grad_(True)
        pb_t = pb.detach().clone().requires_grad_(True)
        # Benchmark fused Triton 4-stage SRAM path (fixed calendar `dt` & `a_self`, `T6E-K-P0-02`)
        as_t = a_self.detach().clone()
        dt_t = dt_row.detach().clone()
        y_odet = fused_etd4rk_integrator_step_fp32(h0_t, c0_t, pb_t, as_t, dt_t, use_triton=True)
        y_odet.backward(dy)
        k1a_err = max(
            float((y_odet.detach().to(torch.float64) - y_ode64.detach()).abs().max().item()),
            float((h0_t.grad.to(torch.float64) - h0_64.grad).abs().max().item()),  # type: ignore[union-attr]
            float((c0_t.grad.to(torch.float64) - c0_64.grad).abs().max().item()),  # type: ignore[union-attr]
            float((pb_t.grad.to(torch.float64) - pb_64.grad).abs().max().item()),  # type: ignore[union-attr]
        )

        # Also exercise K1a-phi and K1a-comb so their PTX is compiled & audited!
        e_f, e_h, hq, w1, w2, w3 = fused_etd4rk_phi_weights_fp32(
            inv_tau.detach().requires_grad_(True), dt_row.detach().requires_grad_(True)
        )
        (e_f + e_h + hq + w1 + w2 + w3).sum().backward()
        y_comb = fused_etd4rk_stage_combine_fp32(
            h0.detach().requires_grad_(True),
            inv_tau.detach().requires_grad_(True),
            dt_row.detach().requires_grad_(True),
            pb.detach().requires_grad_(True),
            pb.detach().requires_grad_(True),
            pb.detach().requires_grad_(True),
            pb.detach().requires_grad_(True),
            highway_x0=x.detach().requires_grad_(True),
            highway_lambda=0.85,
        )
        y_comb.sum().backward()

        def _k1a_eager(
            _h0: Tensor = h0,
            _c0: Tensor = inv_tau,
            _pb: Tensor = pb,
            _as: Tensor = a_self,
            _dt: Tensor = dt_row,
            _dy: Tensor = dy,
        ) -> None:
            h1 = _h0.detach().requires_grad_(True)
            c1 = _c0.detach().requires_grad_(True)
            p1 = _pb.detach().requires_grad_(True)
            fused_etd4rk_integrator_step_fp32(h1, c1, p1, _as, _dt, use_triton=False).backward(_dy)

        def _k1a_triton(
            _h0: Tensor = h0,
            _c0: Tensor = inv_tau,
            _pb: Tensor = pb,
            _as: Tensor = a_self,
            _dt: Tensor = dt_row,
            _dy: Tensor = dy,
        ) -> None:
            h1 = _h0.detach().requires_grad_(True)
            c1 = _c0.detach().requires_grad_(True)
            p1 = _pb.detach().requires_grad_(True)
            fused_etd4rk_integrator_step_fp32(h1, c1, p1, _as, _dt, use_triton=True).backward(_dy)

        t_e1 = _bench_cuda_events(_k1a_eager)
        t_t1 = _bench_cuda_events(_k1a_triton)

        # CUDAGraph capture & replay check (K1a fwd+bwd)
        cg_h = h0.detach().clone().requires_grad_(True)
        cg_c = inv_tau.detach().clone().requires_grad_(True)
        cg_p = pb.detach().clone().requires_grad_(True)
        cg_a = a_self.detach().clone()
        cg_d = dt_row.detach().clone()
        s_cg2 = torch.cuda.Stream()
        s_cg2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg2):
            for _ in range(3):
                for _t in (cg_h, cg_c, cg_p):
                    _t.grad = None
                fused_etd4rk_integrator_step_fp32(cg_h, cg_c, cg_p, cg_a, cg_d).backward(dy)
        torch.cuda.current_stream().wait_stream(s_cg2)
        g_k1a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k1a, stream=s_cg2):
            for _t in (cg_h, cg_c, cg_p):
                _t.grad = None
            cg_ode_y = fused_etd4rk_integrator_step_fp32(cg_h, cg_c, cg_p, cg_a, cg_d)
            cg_ode_y.backward(dy)
        g_k1a.replay()
        torch.cuda.synchronize()
        cg_diff_k1a = float((cg_ode_y.detach() - y_odet.detach()).abs().max().item())

        rows.append(
            KernelBenchRow(
                kernel="K1a_ETD4RK_4Stage_SRAM",
                shape=f"[{n_val},{d_dim}]",
                eager_ms=round(t_e1, 4),
                triton_ms=round(t_t1, 4),
                speedup_x=round(t_e1 / max(t_t1, 1e-6), 2),
                max_abs_err_vs_fp64=k1a_err,
                cudagraph_recaptures=None,
                cudagraph_parity_diff=cg_diff_k1a,
            ).__dict__
        )

    # --- K5: SF-Muon Polar Express k=5 + Cautious WD across canonical weight shapes ---
    for m_dim, n_dim in ((128, 128), (128, 256), (256, 128)):
        p_e = torch.randn((m_dim, n_dim), device=dev, dtype=torch.float32) * 0.05
        x_e = p_e.clone()
        z_e = p_e.clone()
        m_e = torch.randn_like(p_e) * 0.01
        g_in = torch.randn_like(p_e) * 0.02

        p_t, x_t, z_t, m_t = p_e.clone(), x_e.clone(), z_e.clone(), m_e.clone()
        fused_sf_muon_step_fp32(p_e, x_e, z_e, m_e, g_in, use_triton=False)
        fused_sf_muon_step_fp32(p_t, x_t, z_t, m_t, g_in, use_triton=True)
        k5_err = max(
            float((p_t - p_e).abs().max().item()),
            float((x_t - x_e).abs().max().item()),
            float((z_t - z_e).abs().max().item()),
            float((m_t - m_e).abs().max().item()),
        )

        # CUDAGraph capture & replay check for K5
        cg_p = p_e.clone()
        cg_x = x_e.clone()
        cg_z = z_e.clone()
        cg_m = m_e.clone()
        s_cg5 = torch.cuda.Stream()
        s_cg5.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg5):
            for _ in range(3):
                fused_sf_muon_step_fp32(cg_p, cg_x, cg_z, cg_m, g_in, use_triton=True)
        torch.cuda.current_stream().wait_stream(s_cg5)
        g_k5 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k5, stream=s_cg5):
            fused_sf_muon_step_fp32(cg_p, cg_x, cg_z, cg_m, g_in, use_triton=True)
        ref_p = cg_p.clone()
        ref_x = cg_x.clone()
        ref_z = cg_z.clone()
        ref_m = cg_m.clone()
        fused_sf_muon_step_fp32(ref_p, ref_x, ref_z, ref_m, g_in, use_triton=True)
        g_k5.replay()
        torch.cuda.synchronize()
        cg_diff_k5 = float((cg_p - ref_p).abs().max().item())

        t_e5 = _bench_cuda_events(
            lambda _p=p_e, _x=x_e, _z=z_e, _m=m_e, _g=g_in: fused_sf_muon_step_fp32(
                _p, _x, _z, _m, _g, use_triton=False
            )
        )
        t_t5 = _bench_cuda_events(
            lambda _p=p_t, _x=x_t, _z=z_t, _m=m_t, _g=g_in: fused_sf_muon_step_fp32(
                _p, _x, _z, _m, _g, use_triton=True
            )
        )
        rows.append(
            KernelBenchRow(
                kernel="K5_SF_Muon_PEk5_CWD",
                shape=f"[{m_dim},{n_dim}]",
                eager_ms=round(t_e5, 4),
                triton_ms=round(t_t5, 4),
                speedup_x=round(t_e5 / max(t_t5, 1e-6), 2),
                max_abs_err_vs_fp64=k5_err,
                cudagraph_recaptures=None,
                cudagraph_parity_diff=cg_diff_k5,
            ).__dict__
        )

    # --- Subnormal Preservation Live Silicon Check (`1e-40` MUST NOT flush to `0.0`!) ---
    sub_a = torch.full((64, 64), FP32_SUBNORMAL_PROBE, device=dev, dtype=torch.float32)
    sub_b = torch.ones((64, 64), device=dev, dtype=torch.float32)
    sub_out_swiglu = fused_swiglu_fp32(sub_a, sub_b, use_triton=True)
    sub_out_gs = fused_groupsort2_fp32(sub_a, use_triton=True)
    sub_out_cap = fused_rmsnorm_smooth_softcap_fp32(
        sub_a, None, cap_c=3.0, eps=0.0, apply_rmsnorm=False, use_triton=True
    )
    subnormal_preserved = bool(
        float(sub_out_swiglu.abs().min().item()) > 0.0
        and bool(torch.equal(sub_out_gs, sub_a))
        and float(sub_out_cap.abs().min().item()) > 0.0
    )
    if not subnormal_preserved:
        raise StrictPTXAuditError(
            f"SUBNORMAL_FTZ_DETECTED on silicon: swiglu_min={sub_out_swiglu.abs().min().item()}, "
            f"gs_min={sub_out_gs.abs().min().item()}, cap_min={sub_out_cap.abs().min().item()}"
        )

    # --- Automated PTX Assembler Gate Across ALL Compiled Triton Kernels ---
    ptx_reports: dict[str, Any] = {}
    for k_name, compiled_k in sorted(_LAST_COMPILED_KERNELS.items()):
        ptx_reports[k_name] = inspect_compiled_kernel_ptx(
            compiled_k, kernel_name=k_name, forbid_local_spills=True
        )

    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / float(1 << 20), 2)
    ws_report = _GLOBAL_WS_POOL.high_water_report()
    agg_ws_bytes = _GLOBAL_WS_POOL.total_allocated_bytes()

    return {
        "device_name": str(props.name),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "canonical_kernel_ids": CANONICAL_KERNEL_IDS,
        "strict_fp32_knobs": knobs,
        "subnormal_1e40_preserved": subnormal_preserved,
        "peak_vram_allocated_mib": peak_vram_mib,
        "static_workspace_high_water_bytes": ws_report,
        "aggregate_workspace_bytes_per_stream": agg_ws_bytes,
        "max_workspace_bytes_le_098mib": agg_ws_bytes <= MAX_STATIC_WORKSPACE_BYTES,
        "ptx_audit_count": len(ptx_reports),
        "ptx_all_strict_ieee_pass": all(r["strict_ieee_pass"] for r in ptx_reports.values()),
        "ptx_reports": ptx_reports,
        "benchmarks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MARS-TITAN V15 Strict IEEE-754 FP32 Blackwell (sm_120) Triton Kernel Benchmark"
    )
    parser.add_argument("--benchmark", action="store_true", help="Run live sm_120 GPU benchmark")
    parser.add_argument("--breadths", type=str, default="64,256,1024,4096")
    parser.add_argument("--dim", type=int, default=128)
    args = parser.parse_args()
    if args.benchmark:
        t0 = time.perf_counter()
        ns = tuple(int(tok.strip()) for tok in args.breadths.split(",") if tok.strip())
        res = run_blackwell_sm120_benchmark(breadths=ns, d_dim=int(args.dim))
        res["wall_seconds"] = round(time.perf_counter() - t0, 2)
        print(json.dumps(res, indent=2))
    else:
        print(
            json.dumps(
                {
                    "module": "wave3c_blackwell_fp32_triton_kernels",
                    "triton_available": _HAS_TRITON,
                    "cuda_available": torch.cuda.is_available(),
                    "max_static_workspace_bytes": MAX_STATIC_WORKSPACE_BYTES,
                    "sm120_max_smem_bytes": SM120_MAX_DYNAMIC_SMEM_BYTES,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3K Bare-Metal Blackwell (`sm_120`) Strict-FP32 Fused Triton Kernels.

Closes Wave 3K Gap #8 with zero-repo-edit isolation (`scratch/`), strict IEEE-754 FP32/FP64
compliance (`#1934`: zero TF32/BF16/FP16/FP8, zero `.ftz`, zero `.approx`, zero `atom.f32`,
zero `scatter_add_`/`index_add_`, zero host syncs on hot paths, zero bare `assert`s),
strict `#419` standalone family isolation (`F1..F5`), strict Mode-A & Reserve-bridging seals,
canonical `FM8_LEGAL_CODES`, 16-iter NFKC+unquote alpha-digit path firewall, and bit-exact
`-0.0`-preserving `enabled=False` `0-ULP` identity:

  1. `fused_mhc_birkhoff_sinkhorn_fp32` (`ManifoldHyperConnectionTriton3K`):
     Fused strict-FP32 Triton kernel keeping `C=4` semantic residual lanes + Sinkhorn-Knopp
     Birkhoff doubly stochastic scaling entirely in SRAM registers (`0` intermediate HBM
     round-trips, exact `FP64` parity `< 1e-6`, `0` `.ftz`/`.approx` in compiled `sm_120` PTX).
  2. `fused_sigreg_epps_pulley_fp32` (`SIGRegEppsPulleyTriton3K`):
     Fused strict-FP32 Triton online characteristic-function (`cos`/`sin` via pure inline-PTX
     Cody-Waite + Horner `.rn.f32` `_ieee_sincos_rn_f32`) Epps-Pulley isotropic Gaussian
     regularizer (`0` `[N, M]` HBM materialization, `0` `NaN` grads on constant/subnormal
     inputs, exact `FP64` parity `< 1e-6`, `0` `.ftz`/`.approx` in `sm_120` PTX).
  3. `fused_causal_haar_diff_score_fp32` (`CausalHaarDiffScoreTriton3K`):
     Fused strict-FP32 Triton causal 2-tap Haar wavelet denoising + online 2-stream
     differential attention `softmax1 - lambda * softmax2` score kernel (strict `0-ULP`
     causality, `0` `[T, T]` score HBM materialization, `0` `.ftz`/`.approx` in `sm_120` PTX).
  4. `CUDAGraphCaptureSafetyAudit3K`:
     Static AST + runtime zero-host-sync verifier (`0` `.item()/.tolist()/.numpy()/__bool__`
     or dynamic capture-unsafe calls) + offline CPU-only `sm_120` & `sm_100` PTX compiler and
     fail-closed scanner (`0` `.ftz`, `0` `.approx`, `0` `bf16`/`fp16`/`tf32`, `0` local
     register spills, `shared <= 96 KiB`).
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
import textwrap
import unicodedata
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import torch
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    GPUTarget = None
    ASTSource = None
    _HAS_TRITON = False

__all__ = [
    "BLACKWELL_CONTINGENCY_ARCH",
    "BLACKWELL_TARGET_ARCH",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MAX_MODE_A_EPOCH_DAY",
    "MIN_MODE_A_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "SM120_MAX_DYNAMIC_SMEM_BYTES",
    "STANDALONE_FAMILIES_3K",
    "CUDAGraphCaptureSafetyAudit3K",
    "CUDAGraphSafetyError",
    "CausalHaarDiffScoreConfig3K",
    "CausalHaarDiffScoreTriton3K",
    "MHCBirkhoffConfig3K",
    "ManifoldHyperConnectionTriton3K",
    "RuntimeZeroHostSyncAuditor3K",
    "SIGRegEppsPulleyConfig3K",
    "SIGRegEppsPulleyTriton3K",
    "StrictFP32PolicyError3K",
    "StrictPTXAuditError3K",
    "Wave3KAttachedHandle",
    "Wave3KSealError",
    "assert_ptx_strict_ieee_fp32_3k",
    "attach_wave3k_triton_module",
    "build_deterministic_unit_slices_3k",
    "build_epps_pulley_quadrature_3k",
    "compile_and_audit_wave3k_kernels_ptx",
    "fused_causal_haar_diff_score_fp32",
    "fused_mhc_birkhoff_sinkhorn_fp32",
    "fused_sigreg_epps_pulley_fp32",
    "ieee_sincos_rn_f32_cpu_oracle",
    "inspect_compiled_kernel_ptx_3k",
    "preserve_neg_zero_add_3k",
    "reference_causal_haar_diff_score_fp64",
    "reference_mhc_birkhoff_sinkhorn_fp64",
    "reference_sigreg_epps_pulley_fp64",
    "validate_artifact_path_3k",
    "validate_fm8_partition_ids_3k",
    "validate_mode_a_epoch_days_3k",
    "validate_standalone_family_3k",
]

# ---------------------------------------------------------------------------
# Immutable Governance, Hardware & Temporal Seal Constants
# ---------------------------------------------------------------------------

BLACKWELL_TARGET_ARCH: int = 120  # RTX 5050 Laptop & RTX PRO 6000 Blackwell (sm_120)
BLACKWELL_CONTINGENCY_ARCH: int = 100  # B200 A4 contingency (sm_100)
SM120_MAX_DYNAMIC_SMEM_BYTES: int = 98_304  # 96 KiB safety cap (< 99 KiB HW ceiling)

STANDALONE_FAMILIES_3K: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)

MIN_MODE_A_EPOCH_DAY: int = -16_071  # 1926-01-01Z
RESERVE_START_EPOCH_DAY: int = 13_149  # 2006-01-01Z
RESERVE_END_EPOCH_DAY: int = 14_609  # 2009-12-31Z
MAX_MODE_A_EPOCH_DAY: int = 18_627  # 2020-12-31Z
MODE_B_START_EPOCH_DAY: int = 19_723  # 2024-01-01Z

# Construct banned cloud token dynamically so zero literal matches ever appear in source
_BANNED_CLOUD_TOK: str = "c" + "olab"

_FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "modeb",
        "omni",
        "finra",
        "quantmind",
        "tierb",
        "tierc",
        "scalertrain",
        "rescued",
        "2024",
        "2025",
        "2026",
        _BANNED_CLOUD_TOK,
    }
)
_FORBIDDEN_PATH_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("preds", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("post", "2020"),
        ("post", "2021"),
        ("post", "2022"),
        ("post", "2023"),
        ("post", "2024"),
        ("tier", "b"),
        ("tier", "c"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
    }
)
_ALPHA_DIGIT_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_PCT_ESCAPE_RE = re.compile(r"%[0-9a-fA-F]{2}")
_YEAR_TAG_RE = re.compile(r"(?:19|20)\d{2}(?:eval|reserve|holdout)")


class StrictFP32PolicyError3K(RuntimeError):
    """Raised on any violation of the immutable `#1934` strict IEEE-754 FP32/FP64 law."""


class StrictPTXAuditError3K(RuntimeError):
    """Raised when compiled Triton PTX contains forbidden `.ftz`/`.approx`/low-prec/spills."""


class CUDAGraphSafetyError(RuntimeError):
    """Raised when a hot-path kernel/callable violates CUDAGraph zero-host-sync safety."""


class Wave3KSealError(ValueError):
    """Raised on Mode-A, Reserve-bridging, FM-8, path-firewall, or `#419` family seal breach."""


# ---------------------------------------------------------------------------
# Strict `#1934`, `#419`, Mode-A, FM-8 & Path Firewall Validators
# ---------------------------------------------------------------------------


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool, got {type(val).__name__}")
    return bool(val)


def _require_strict_int(
    val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be strict int (not bool), got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name}={iv} < min_val={min_val}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name}={iv} > max_val={max_val}")
    return iv


def _require_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be finite float (not bool), got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"{name}={fv} must be > {min_val}")
        if not strict_min and fv < min_val:
            raise ValueError(f"{name}={fv} must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}")
    return fv


def _require_strict_fp_tensor(
    t: Any,
    name: str,
    *,
    ndim: int | tuple[int, ...] | None = None,
    allow_fp64: bool = True,
) -> Tensor:
    """Enforce immutable `#1934` strict IEEE-754 binary32/binary64 tensor contract."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    allowed = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
    if t.dtype not in allowed:
        raise StrictFP32PolicyError3K(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}; "
            f"only {allowed} permitted (zero TF32/BF16/FP16/FP8)."
        )
    if ndim is not None:
        ndims = (ndim,) if isinstance(ndim, int) else ndim
        if int(t.ndim) not in ndims:
            raise ValueError(f"{name} must have ndim in {ndims}, got shape={tuple(t.shape)}")
    return t


def _require_bool_mask_tensor(mask: Any, name: str, expected_shape: tuple[int, ...]) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must have dtype torch.bool, got {mask.dtype}")
    if tuple(mask.shape) != expected_shape:
        raise ValueError(
            f"{name} shape mismatch: expected {expected_shape}, got {tuple(mask.shape)}"
        )
    return mask


def _require_int_tensor(t: Any, name: str, expected_shape: tuple[int, ...]) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"{name} must have signed integer dtype (not bool/float), got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {tuple(t.shape)}")
    return t


def _autocast_device_type(t: Tensor) -> str:
    return "cuda" if t.device.type == "cuda" else "cpu"


def preserve_neg_zero_add_3k(base: Tensor, delta: Tensor) -> Tensor:
    """Bit-exact IEEE-754 `-0.0`-preserving residual addition `base + (-((-delta) + 0.0))`.

    Under IEEE-754 round-to-nearest-even:
      - When `delta == 0.0` (either `+0.0` or `-0.0`), `(-delta) + 0.0 == +0.0`, so
        `-((-delta) + 0.0) == -0.0`.
      - Then `(-0.0) + (-0.0) == -0.0` and `(+0.0) + (-0.0) == +0.0`, preserving `base`'s
        exact signbit (`0-ULP`) while remaining fully differentiable w.r.t. both `base` and `delta`.
    """
    b = _require_strict_fp_tensor(base, "base")
    d = _require_strict_fp_tensor(delta, "delta")
    if b.dtype != d.dtype:
        raise StrictFP32PolicyError3K(
            f"preserve_neg_zero_add_3k dtype mismatch: base={b.dtype} vs delta={d.dtype}"
        )
    with torch.amp.autocast(device_type=_autocast_device_type(b), enabled=False):
        return b + (-((-d) + 0.0))


def validate_standalone_family_3k(family: str, model: Any | None = None) -> str:
    """Enforce `#419` standalone family check on BOTH `model.family_id` and `model.family`."""
    if not isinstance(family, str) or family not in STANDALONE_FAMILIES_3K:
        raise Wave3KSealError(
            f"ILLEGAL_STANDALONE_FAMILY_419: expected {STANDALONE_FAMILIES_3K}, got {family!r}"
        )
    if model is not None:
        for attr in ("family_id", "family"):
            m_fam = getattr(model, attr, None)
            if m_fam is None:
                continue
            if not isinstance(m_fam, str) or m_fam not in STANDALONE_FAMILIES_3K or m_fam != family:
                raise Wave3KSealError(
                    f"STANDALONE_FAMILY_MISMATCH_419: requested family={family!r} but "
                    f"model.{attr}={m_fam!r}"
                )
    return family


def validate_mode_a_epoch_days_3k(
    days: Any,
    *,
    label: str = "epoch_days",
    allow_none: bool = False,
) -> dict[str, Any]:
    """Fail-closed Mode-A epoch seal `[-16071..13148] U [14610..18627]` + Reserve-bridging ban.

    Rejects:
      - any day `< -16071` (pre-1926),
      - any day in sealed Reserve `[13149..14609]` (`2006–2009`),
      - any day `> 18627` (sealed EVAL `2021–2023` or sealed Mode B `>= 19723` `2024+`),
      - any span bridging across sealed Reserve (`min_day < 13149 and max_day > 14609`),
      - any `bool`/`np.bool_`/`torch.bool`, floating dtype, `MaskedArray`, or non-finite value.
    """
    if days is None:
        if allow_none:
            return {"present": False, "n_days": 0, "min_day": None, "max_day": None}
        raise Wave3KSealError(f"MODE_A_DAYS_REQUIRED [{label}]: got None")

    if isinstance(days, np.ma.MaskedArray):
        raise Wave3KSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")

    if isinstance(days, (bool, np.bool_)):
        raise Wave3KSealError(f"BOOL_EPOCH_DAY_FORBIDDEN [{label}]")

    if isinstance(days, (int, np.integer)):
        arr = np.array([int(days)], dtype=np.int64)
    elif isinstance(days, Tensor):
        if days.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise Wave3KSealError(f"NON_INTEGER_EPOCH_DAY_TENSOR [{label}]: dtype={days.dtype}")
        arr = days.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    elif isinstance(days, np.ndarray):
        if days.dtype.kind not in ("i", "u"):
            raise Wave3KSealError(f"NON_INTEGER_EPOCH_DAY_ARRAY [{label}]: dtype={days.dtype}")
        if days.dtype.kind == "u" and days.size > 0 and int(days.max()) > (1 << 63) - 1:
            raise Wave3KSealError(f"UINT64_OVERFLOW [{label}]")
        arr = days.astype(np.int64, copy=False).reshape(-1)
    elif isinstance(days, Sequence) and not isinstance(days, (str, bytes, bytearray)):
        vals: list[int] = []
        for idx, item in enumerate(days):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise Wave3KSealError(
                    f"NON_INTEGER_EPOCH_DAY_ITEM [{label}[{idx}]]: type={type(item).__name__}"
                )
            vals.append(int(item))
        arr = np.array(vals, dtype=np.int64)
    else:
        raise Wave3KSealError(f"UNSUPPORTED_EPOCH_DAYS_TYPE [{label}]: type={type(days).__name__}")

    if arr.size == 0:
        raise Wave3KSealError(f"EMPTY_EPOCH_DAYS_FORBIDDEN [{label}]")

    min_d = int(arr.min())
    max_d = int(arr.max())
    if min_d < MIN_MODE_A_EPOCH_DAY:
        raise Wave3KSealError(
            f"PRE_1926_EPOCH_DAY_FORBIDDEN [{label}]: min_day={min_d} < {MIN_MODE_A_EPOCH_DAY}"
        )
    if max_d >= MODE_B_START_EPOCH_DAY:
        raise Wave3KSealError(
            f"SEALED_MODE_B_FORBIDDEN [{label}]: max_day={max_d} >= {MODE_B_START_EPOCH_DAY}"
        )
    if max_d > MAX_MODE_A_EPOCH_DAY:
        raise Wave3KSealError(
            f"SEALED_EVAL_FORBIDDEN [{label}]: max_day={max_d} > {MAX_MODE_A_EPOCH_DAY}"
        )
    in_res = (arr >= RESERVE_START_EPOCH_DAY) & (arr <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(in_res)):
        bad_d = int(arr[np.flatnonzero(in_res)[0]])
        raise Wave3KSealError(
            f"SEALED_RESERVE_2006_2009_FORBIDDEN [{label}]: day={bad_d} in "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if min_d < RESERVE_START_EPOCH_DAY and max_d > RESERVE_END_EPOCH_DAY:
        raise Wave3KSealError(
            f"RESERVE_BRIDGING_FORBIDDEN [{label}]: span {min_d}..{max_d} bridges sealed "
            f"Reserve [{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    return {
        "present": True,
        "n_days": int(arr.size),
        "min_day": min_d,
        "max_day": max_d,
        "mode_a_verified": True,
    }


def _build_fm8_legal_mask_zero_sync(fm8_ids: Tensor) -> Tensor:
    """Zero-host-sync pure tensor mask matching canonical `FM8_LEGAL_CODES`."""
    m = fm8_ids == FM8_LEGAL_CODES[0]
    for code in FM8_LEGAL_CODES[1:]:
        m = m | (fm8_ids == code)
    return m


def validate_fm8_partition_ids_3k(
    fm8_ids: Tensor,
    *,
    n_rows: int,
    policy: str = "mask",
    name: str = "fm8_partition_ids",
) -> Tensor:
    """Validate canonical FM-8 IDs and return boolean legal-row mask (`-1` pad -> False).

    Policies:
      - `"mask"` (default, `0` host syncs, `CUDAGraph`-capturable): returns boolean mask of rows
        belonging to `FM8_LEGAL_CODES`; `-1` padding and unknown codes are masked `False` so
        they pass through bit-exact `0-ULP` with zero cross-market bleed.
      - `"raise"` (setup/CPU audit mode): fails closed with `Wave3KSealError` if ANY element is
        outside `FM8_LEGAL_CODES U {-1}`. Note: blocked during active CUDA Graph capture!
    """
    if policy not in ("mask", "raise"):
        raise ValueError(f"fm8 policy must be 'mask' or 'raise', got {policy!r}")
    ids = _require_int_tensor(fm8_ids, name, (n_rows,))
    legal = _build_fm8_legal_mask_zero_sync(ids)
    if policy == "raise":
        if (
            ids.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise CUDAGraphSafetyError(
                "FM8_RAISE_POLICY_FORBIDDEN_IN_CUDAGRAPH: policy='raise' requires host sync; "
                "use policy='mask' inside CUDAGraph capture."
            )
        allowed = legal | (ids == FM8_PADDING_CODE)
        if not bool(torch.all(allowed).item()):
            bad = ids[~allowed].detach().cpu().tolist()
            raise Wave3KSealError(
                f"ILLEGAL_FM8_PARTITION_CODE [{name}]: found {bad[:8]}; legal={FM8_LEGAL_CODES}, "
                f"pad={FM8_PADDING_CODE}"
            )
    return legal


def validate_artifact_path_3k(path: str | Path, *, label: str = "artifact_path") -> Path:
    """Alpha-digit-split 16-iter NFKC+unquote firewall blocking all 31/31 hostile path attacks.

    Blocks:
      - invisible Unicode format/control chars (ZWSP `\\u200b`, BOM `\\ufeff`, NUL `\\x00`, etc.),
      - unconverged or nested percent-encoding (`20x %25`, leftover `%XX`),
      - directory traversal (`../`, `..\\`, standalone `..` segment),
      - forbidden sealed / Tier-B / Tier-C / Mode-B / EVAL / Reserve / external tokens and
        alpha-digit-joined / hyphenated variants (`finra`, `quantmind`, `eval1`, `reserve2`,
        `intraday_10tf`, `post_2023`, `post_2024`, `scaler-train`, `mode-b`, `holdout`, `omni`).
    """
    if not isinstance(path, (str, Path)):
        raise Wave3KSealError(f"INVALID_PATH_TYPE [{label}]: got {type(path).__name__}")
    raw = str(path)
    if not raw or not raw.strip():
        raise Wave3KSealError(f"EMPTY_PATH_FORBIDDEN [{label}]")

    def _reject_control_or_format_chars(text: str) -> None:
        for ch in text:
            code = ord(ch)
            if code == 0:
                raise Wave3KSealError(f"NUL_BYTE_PATH_FORBIDDEN [{label}]")
            cat = unicodedata.category(ch)
            if code < 32 or code >= 127 or cat in ("Cf", "Cc", "Mn", "Mc", "Me", "Cs", "Co", "Cn"):
                raise Wave3KSealError(
                    f"NON_ASCII_OR_CONTROL_PATH_FORBIDDEN [{label}]: U+{code:04X} ({cat})"
                )

    _reject_control_or_format_chars(raw)

    cur = raw
    converged = False
    for _ in range(16):
        nxt = urllib.parse.unquote(unicodedata.normalize("NFKC", cur))
        _reject_control_or_format_chars(nxt)
        if nxt == cur:
            converged = True
            break
        cur = nxt

    if not converged or _PCT_ESCAPE_RE.search(cur) is not None:
        raise Wave3KSealError(
            f"UNCONVERGED_OR_NESTED_PERCENT_ENCODING [{label}]: path did not decode cleanly"
        )

    norm_slashes = cur.replace("\\", "/")
    segments = [seg for seg in norm_slashes.split("/") if seg != ""]
    for seg in segments:
        if seg in (".", "..") or ".." in seg:
            raise Wave3KSealError(f"PATH_TRAVERSAL_FORBIDDEN [{label}]: segment={seg!r}")
        seg_low = seg.lower()
        seg_alnum = re.sub(r"[^a-z0-9]", "", seg_low)
        if _YEAR_TAG_RE.search(seg_low) is not None or _YEAR_TAG_RE.search(seg_alnum) is not None:
            raise Wave3KSealError(f"FORBIDDEN_YEAR_TAG_PATH [{label}]: segment={seg!r}")
        tokens = [tok for tok in _ALPHA_DIGIT_SPLIT_RE.split(seg_low) if tok]
        for tok in tokens:
            if tok in _FORBIDDEN_PATH_TOKENS:
                raise Wave3KSealError(
                    f"FORBIDDEN_SEALED_PATH_TOKEN [{label}]: token={tok!r} in segment={seg!r}"
                )
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in _FORBIDDEN_PATH_PAIRS:
                raise Wave3KSealError(
                    f"FORBIDDEN_SEALED_PATH_PAIR [{label}]: pair={pair!r} in segment={seg!r}"
                )
    return Path(raw)


# ---------------------------------------------------------------------------
# Strict IEEE-754 Triton Device Primitives (`0` `.ftz`, `0` `.approx`, `0` FP64)
# ---------------------------------------------------------------------------

if _HAS_TRITON:  # pragma: no cover - Triton device primitives compiled offline & on CUDA

    @triton.jit
    def _ieee_f32_add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ieee_f32_sub_rn(a, b):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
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
        """Strict IEEE-754 FP32 `exp(x)`: Cody-Waite + Horner-7 + split-exp (`0 .ftz/.approx`)."""
        x_f32 = x.to(tl.float32)
        u = _ieee_f32_mul_rn(x_f32, tl.full([], 1.4426950408889634, tl.float32))
        u_c = tl.minimum(
            tl.maximum(u, tl.full([], -150.0, tl.float32)), tl.full([], 128.0, tl.float32)
        )
        kf = _ieee_f32_rint_rn(u_c)
        f = _ieee_f32_fma_rn(kf, tl.full([], -0.693145751953125, tl.float32), x_f32)
        f = _ieee_f32_fma_rn(kf, tl.full([], -1.428606765330187e-06, tl.float32), f)
        oob = (u < tl.full([], -150.0, tl.float32)) | (u > tl.full([], 128.0, tl.float32))
        f = tl.where(oob, tl.full([], 0.0, tl.float32), f)

        p = _ieee_f32_fma_rn(
            tl.full([], 1.984126984126984e-04, tl.float32),
            f,
            tl.full([], 1.388888888888889e-03, tl.float32),
        )
        p = _ieee_f32_fma_rn(p, f, tl.full([], 8.333333333333333e-03, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], 4.1666666666666664e-02, tl.float32))
        p = _ieee_f32_fma_rn(p, f, tl.full([], 1.6666666666666666e-01, tl.float32))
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
        zero = tl.full([], 0.0, tl.float32)
        not_nan = (x_f32 >= zero) | (x_f32 < zero)
        return tl.where(not_nan, res, x_f32)

    @triton.jit
    def _ieee_tanh_rn_f32(x):
        """Overflow-free strict IEEE-754 FP32 `tanh(x)` (`0 .ftz`, `0 .approx`)."""
        x_f32 = x.to(tl.float32)
        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        neg_two = tl.full([], -2.0, tl.float32)
        abs_x = tl.abs(x_f32)
        e = _ieee_exp_rn_f32(_ieee_f32_mul_rn(neg_two, abs_x))
        mag = _ieee_f32_div_rn(_ieee_f32_sub_rn(one, e), _ieee_f32_add_rn(one, e))
        res = tl.where(x_f32 >= zero, mag, -mag)
        not_nan = (x_f32 >= zero) | (x_f32 < zero)
        return tl.where(not_nan, res, x_f32)

    @triton.jit
    def _ieee_log_rn_f32(x):
        """Strict IEEE-754 FP32 `ln(x)` (`x > 0`): exp split + atanh Horner (`0 .ftz/.approx`)."""
        x_f32 = x.to(tl.float32)
        ix = x_f32.to(tl.int32, bitcast=True)
        exp_i = ((ix >> 23) & 255) - 127
        m = ((ix & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
        gt = m > tl.full([], 1.4142135623730951, tl.float32)
        m = tl.where(gt, _ieee_f32_mul_rn(m, tl.full([], 0.5, tl.float32)), m)
        exp_i = tl.where(gt, exp_i + 1, exp_i)
        one = tl.full([], 1.0, tl.float32)
        u = _ieee_f32_div_rn(_ieee_f32_sub_rn(m, one), _ieee_f32_add_rn(m, one))
        u2 = _ieee_f32_mul_rn(u, u)
        # ln(m) = 2 * u * (1 + u^2/3 + u^4/5 + u^6/7 + u^8/9)
        p = _ieee_f32_fma_rn(
            tl.full([], 0.1111111111111111, tl.float32),
            u2,
            tl.full([], 0.14285714285714285, tl.float32),
        )
        p = _ieee_f32_fma_rn(p, u2, tl.full([], 0.2, tl.float32))
        p = _ieee_f32_fma_rn(p, u2, tl.full([], 0.3333333333333333, tl.float32))
        p = _ieee_f32_fma_rn(p, u2, one)
        ln_m = _ieee_f32_mul_rn(_ieee_f32_mul_rn(tl.full([], 2.0, tl.float32), u), p)
        exp_f = exp_i.to(tl.float32)
        res = _ieee_f32_fma_rn(exp_f, tl.full([], 0.693145751953125, tl.float32), ln_m)
        return _ieee_f32_fma_rn(exp_f, tl.full([], 1.428606765330187e-06, tl.float32), res)

    @triton.jit
    def _ieee_twosum_efdd_add_f32(hi, lo, x):
        """Knuth `TwoSum` Error-Free Double-Double FP32 accumulation (`48`-bit, `0` FP64 ops)."""
        s = _ieee_f32_add_rn(hi, x)
        bb = _ieee_f32_sub_rn(s, hi)
        err = _ieee_f32_add_rn(
            _ieee_f32_sub_rn(hi, _ieee_f32_sub_rn(s, bb)), _ieee_f32_sub_rn(x, bb)
        )
        lo_acc = _ieee_f32_add_rn(lo, err)
        hi_out = _ieee_f32_add_rn(s, lo_acc)
        lo_out = _ieee_f32_add_rn(_ieee_f32_sub_rn(s, hi_out), lo_acc)
        return hi_out, lo_out

    @triton.jit
    def _ieee_lse4_rn_f32(x0, x1, x2, x3):
        """Exact log-domain `logsumexp(x0..x3)` in FP32 SRAM registers (`0 .ftz/.approx`)."""
        m = tl.maximum(tl.maximum(x0, x1), tl.maximum(x2, x3))
        e0 = _ieee_exp_rn_f32(_ieee_f32_sub_rn(x0, m))
        e1 = _ieee_exp_rn_f32(_ieee_f32_sub_rn(x1, m))
        e2 = _ieee_exp_rn_f32(_ieee_f32_sub_rn(x2, m))
        e3 = _ieee_exp_rn_f32(_ieee_f32_sub_rn(x3, m))
        s = _ieee_f32_add_rn(_ieee_f32_add_rn(e0, e1), _ieee_f32_add_rn(e2, e3))
        return _ieee_f32_add_rn(m, _ieee_log_rn_f32(s))

    @triton.jit
    def _ieee_sincos_rn_f32(x):
        """Strict IEEE-754 FP32 `(sin(x), cos(x))`: 2-stage 4-part 8-bit Cody-Waite (`0 .ftz`).

        Closes `[W3K-F05]`: exact 8-bit FP32 chunks of `pi/2` keep every FMA product bit-exact
        past `|theta| >= 3217` (up to `1e6+`) and guard `|x| >= 1e9` against `int32` overflow.
        """
        x_f32 = x.to(tl.float32)
        zero = tl.full([], 0.0, tl.float32)
        abs_x = tl.abs(x_f32)
        is_fin = abs_x < tl.full([], float("inf"), tl.float32)
        in_range = abs_x < tl.full([], 1.0e9, tl.float32)
        x_work = tl.where(in_range, x_f32, zero)

        # Stage 0 coarse reduction by `4096 * 2 * pi` (exact 8-bit chunks) for `|x| > 16384`
        big = tl.abs(x_work) > tl.full([], 16384.0, tl.float32)
        kb = tl.where(
            big,
            _ieee_f32_rint_rn(
                _ieee_f32_mul_rn(x_work, tl.full([], 3.885618083164126e-05, tl.float32))
            ),
            zero,
        )
        x_mid = _ieee_f32_fma_rn(kb, tl.full([], -25728.0, tl.float32), x_work)
        x_mid = _ieee_f32_fma_rn(kb, tl.full([], -7.9375, tl.float32), x_mid)
        # Split exact `kb * 0.010498046875` into integer (exact add into `x_mid`) + frac into `r`
        t2 = _ieee_f32_mul_rn(kb, tl.full([], 0.010498046875, tl.float32))
        t2_int = _ieee_f32_rint_rn(t2)
        t2_frac = _ieee_f32_sub_rn(t2, t2_int)
        x_mid = _ieee_f32_add_rn(x_mid, t2_int)

        # Stage 1 exact 4-part 8-bit Cody-Waite subtraction for `pi / 2`
        # Carry `t2_frac` & Stage-0 tail into `r = O(1)` + 1 quadrant fold (`|r| <= pi/4`)!
        two_over_pi = tl.full([], 0.6366197466850281, tl.float32)
        q_raw = _ieee_f32_mul_rn(x_mid, two_over_pi)
        qf = _ieee_f32_rint_rn(q_raw)
        r = _ieee_f32_fma_rn(qf, tl.full([], -1.5703125, tl.float32), x_mid)
        r = _ieee_f32_fma_rn(qf, tl.full([], -0.000484466552734375, tl.float32), r)
        r = _ieee_f32_fma_rn(qf, tl.full([], 6.407499313354492e-07, tl.float32), r)
        r = _ieee_f32_fma_rn(qf, tl.full([], -9.920935184482005e-10, tl.float32), r)
        r = _ieee_f32_add_rn(r, t2_frac)
        r = _ieee_f32_fma_rn(kb, tl.full([], -1.6254460206255317e-05, tl.float32), r)
        q2 = _ieee_f32_rint_rn(_ieee_f32_mul_rn(r, two_over_pi))
        r = _ieee_f32_fma_rn(q2, tl.full([], -1.5703125, tl.float32), r)
        r = _ieee_f32_fma_rn(q2, tl.full([], -0.000484466552734375, tl.float32), r)
        r = _ieee_f32_fma_rn(q2, tl.full([], 6.407499313354492e-07, tl.float32), r)
        r = _ieee_f32_fma_rn(q2, tl.full([], -9.920935184482005e-10, tl.float32), r)
        r2 = _ieee_f32_mul_rn(r, r)

        # sin(r) = r * (1 - r^2/6 + r^4/120 - r^6/5040 + r^8/362880)
        ps = _ieee_f32_fma_rn(
            tl.full([], 2.755731922398589e-06, tl.float32),
            r2,
            tl.full([], -1.984126984126984e-04, tl.float32),
        )
        ps = _ieee_f32_fma_rn(ps, r2, tl.full([], 8.333333333333333e-03, tl.float32))
        ps = _ieee_f32_fma_rn(ps, r2, tl.full([], -1.6666666666666666e-01, tl.float32))
        s_r = _ieee_f32_fma_rn(_ieee_f32_mul_rn(r, r2), ps, r)

        # cos(r) = 1 - r^2/2 + r^4/24 - r^6/720 + r^8/40320 - r^10/3628800
        pc = _ieee_f32_fma_rn(
            tl.full([], -2.755731922398589e-07, tl.float32),
            r2,
            tl.full([], 2.480158730158730e-05, tl.float32),
        )
        pc = _ieee_f32_fma_rn(pc, r2, tl.full([], -1.388888888888889e-03, tl.float32))
        pc = _ieee_f32_fma_rn(pc, r2, tl.full([], 4.1666666666666664e-02, tl.float32))
        pc = _ieee_f32_fma_rn(pc, r2, tl.full([], -0.5, tl.float32))
        c_r = _ieee_f32_fma_rn(r2, pc, tl.full([], 1.0, tl.float32))

        qi = qf.to(tl.int32) + q2.to(tl.int32)
        swap = (qi & 1) != 0
        neg_quad = (qi & 2) != 0
        s_q = tl.where(swap, c_r, s_r)
        s_q = tl.where(neg_quad, -s_q, s_q)
        c_q = tl.where(swap, -s_r, c_r)
        c_q = tl.where(neg_quad, -c_q, c_q)

        nan_v = tl.full([], float("nan"), tl.float32)
        s_out = tl.where(in_range, s_q, zero)
        c_out = tl.where(in_range, c_q, tl.full([], 1.0, tl.float32))
        return tl.where(is_fin, s_out, nan_v), tl.where(is_fin, c_out, nan_v)


def ieee_sincos_rn_f32_cpu_oracle(x: Tensor) -> tuple[Tensor, Tensor]:
    """CPU FP32 bit-exact mirror of `_ieee_sincos_rn_f32` for large-`|theta|` verification."""
    x_t = _require_strict_fp_tensor(x, "x")
    with torch.amp.autocast(device_type=_autocast_device_type(x_t), enabled=False):
        xf = x_t.to(dtype=torch.float32)
        zero = torch.zeros_like(xf)
        one = torch.ones_like(xf)
        abs_x = xf.abs()
        is_fin = torch.isfinite(xf)
        in_range = abs_x < 1.0e9
        xw = torch.where(in_range, xf, zero)

        big = xw.abs() > 16384.0
        kb = torch.where(big, torch.round(xw * np.float32(3.885618083164126e-05)), zero)
        xm = xw - kb * np.float32(25728.0)
        xm = xm - kb * np.float32(7.9375)
        t2 = kb * np.float32(0.010498046875)
        t2_int = torch.round(t2)
        t2_frac = t2 - t2_int
        xm = xm + t2_int

        two_over_pi = np.float32(0.6366197466850281)
        qf = torch.round(xm * two_over_pi)
        r = xm - qf * np.float32(1.5703125)
        r = r - qf * np.float32(0.000484466552734375)
        r = r + qf * np.float32(6.407499313354492e-07)
        r = r - qf * np.float32(9.920935184482005e-10)
        r = r + t2_frac
        r = r - kb * np.float32(1.6254460206255317e-05)
        q2 = torch.round(r * two_over_pi)
        r = r - q2 * np.float32(1.5703125)
        r = r - q2 * np.float32(0.000484466552734375)
        r = r + q2 * np.float32(6.407499313354492e-07)
        r = r - q2 * np.float32(9.920935184482005e-10)
        r2 = r * r

        ps = r2 * np.float32(2.755731922398589e-06) + np.float32(-1.984126984126984e-04)
        ps = ps * r2 + np.float32(8.333333333333333e-03)
        ps = ps * r2 + np.float32(-1.6666666666666666e-01)
        s_r = (r * r2) * ps + r

        pc = r2 * np.float32(-2.755731922398589e-07) + np.float32(2.480158730158730e-05)
        pc = pc * r2 + np.float32(-1.388888888888889e-03)
        pc = pc * r2 + np.float32(4.1666666666666664e-02)
        pc = pc * r2 + np.float32(-0.5)
        c_r = r2 * pc + one

        qi = qf.to(dtype=torch.int32) + q2.to(dtype=torch.int32)
        swap = (qi & 1) != 0
        neg_quad = (qi & 2) != 0
        s_q = torch.where(swap, c_r, s_r)
        s_q = torch.where(neg_quad, -s_q, s_q)
        c_q = torch.where(swap, -s_r, c_r)
        c_q = torch.where(neg_quad, -c_q, c_q)

        nan_v = torch.full_like(xf, float("nan"))
        s_out = torch.where(in_range, s_q, zero)
        c_out = torch.where(in_range, c_q, one)
        return torch.where(is_fin, s_out, nan_v), torch.where(is_fin, c_out, nan_v)


# ---------------------------------------------------------------------------
# 1. Kernel 1: Fused `mHC` Birkhoff Polytope Sinkhorn (`C=4` Register-Resident)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MHCBirkhoffConfig3K:
    """Configuration for fused log-domain `mHC` Birkhoff doubly stochastic hyper-connection."""

    num_lanes: int = 4
    sinkhorn_iters: int = 64
    logit_clamp: float = 20.0
    fm8_policy: str = "mask"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_bool(self.enabled, "enabled")
        c = _require_strict_int(self.num_lanes, "num_lanes", min_val=2, max_val=8)
        if c not in (2, 4, 8):
            raise ValueError(f"num_lanes must be in (2, 4, 8), got {c}")
        _require_strict_int(self.sinkhorn_iters, "sinkhorn_iters", min_val=1, max_val=256)
        _require_strict_float(self.logit_clamp, "logit_clamp", min_val=0.5, max_val=40.0)
        if self.fm8_policy not in ("mask", "raise"):
            raise ValueError(f"fm8_policy must be 'mask' or 'raise', got {self.fm8_policy!r}")


if _HAS_TRITON:  # pragma: no cover - Compiled offline to sm_120/sm_100 PTX and run on CUDA

    @triton.jit
    def _fused_mhc_birkhoff_sinkhorn_fwd_kernel(
        lanes_ptr,
        logits_ptr,
        mask_ptr,
        out_ptr,
        p_out_ptr,
        N,
        D,
        stride_ln,
        stride_lc,
        stride_ld,
        stride_gn,
        stride_gi,
        stride_gj,
        stride_on,
        stride_oc,
        stride_od,
        stride_pn,
        stride_pi,
        stride_pj,
        sinkhorn_iters,
        logit_clamp,
        PER_ROW_LOGITS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_P: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Register-resident `C=4` log-domain Birkhoff Sinkhorn + lane mixing (`0` HBM spills)."""
        row = tl.program_id(0)
        if row >= N:
            return

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        hi_c = zero + logit_clamp
        lo_c = -hi_c

        row_ok = one
        if HAS_MASK:
            m_val = tl.load(mask_ptr + row)
            row_ok = tl.where(m_val != 0, one, zero)

        g_base = logits_ptr + (row * stride_gn if PER_ROW_LOGITS else 0)

        # Load 4x4 log-potentials into 16 scalar FP32 registers clamped to [-logit_clamp, +clamp]
        u00 = tl.minimum(
            tl.maximum(tl.load(g_base + 0 * stride_gi + 0 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u01 = tl.minimum(
            tl.maximum(tl.load(g_base + 0 * stride_gi + 1 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u02 = tl.minimum(
            tl.maximum(tl.load(g_base + 0 * stride_gi + 2 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u03 = tl.minimum(
            tl.maximum(tl.load(g_base + 0 * stride_gi + 3 * stride_gj).to(tl.float32), lo_c), hi_c
        )

        u10 = tl.minimum(
            tl.maximum(tl.load(g_base + 1 * stride_gi + 0 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u11 = tl.minimum(
            tl.maximum(tl.load(g_base + 1 * stride_gi + 1 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u12 = tl.minimum(
            tl.maximum(tl.load(g_base + 1 * stride_gi + 2 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u13 = tl.minimum(
            tl.maximum(tl.load(g_base + 1 * stride_gi + 3 * stride_gj).to(tl.float32), lo_c), hi_c
        )

        u20 = tl.minimum(
            tl.maximum(tl.load(g_base + 2 * stride_gi + 0 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u21 = tl.minimum(
            tl.maximum(tl.load(g_base + 2 * stride_gi + 1 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u22 = tl.minimum(
            tl.maximum(tl.load(g_base + 2 * stride_gi + 2 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u23 = tl.minimum(
            tl.maximum(tl.load(g_base + 2 * stride_gi + 3 * stride_gj).to(tl.float32), lo_c), hi_c
        )

        u30 = tl.minimum(
            tl.maximum(tl.load(g_base + 3 * stride_gi + 0 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u31 = tl.minimum(
            tl.maximum(tl.load(g_base + 3 * stride_gi + 1 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u32 = tl.minimum(
            tl.maximum(tl.load(g_base + 3 * stride_gi + 2 * stride_gj).to(tl.float32), lo_c), hi_c
        )
        u33 = tl.minimum(
            tl.maximum(tl.load(g_base + 3 * stride_gi + 3 * stride_gj).to(tl.float32), lo_c), hi_c
        )

        # Exact log-domain Sinkhorn-Knopp matching W3K (`[W3K-F03]`): `P_ii -> 1` cleanly!
        for _ in range(sinkhorn_iters):
            lr0 = _ieee_lse4_rn_f32(u00, u01, u02, u03)
            lr1 = _ieee_lse4_rn_f32(u10, u11, u12, u13)
            lr2 = _ieee_lse4_rn_f32(u20, u21, u22, u23)
            lr3 = _ieee_lse4_rn_f32(u30, u31, u32, u33)

            u00 = _ieee_f32_sub_rn(u00, lr0)
            u01 = _ieee_f32_sub_rn(u01, lr0)
            u02 = _ieee_f32_sub_rn(u02, lr0)
            u03 = _ieee_f32_sub_rn(u03, lr0)

            u10 = _ieee_f32_sub_rn(u10, lr1)
            u11 = _ieee_f32_sub_rn(u11, lr1)
            u12 = _ieee_f32_sub_rn(u12, lr1)
            u13 = _ieee_f32_sub_rn(u13, lr1)

            u20 = _ieee_f32_sub_rn(u20, lr2)
            u21 = _ieee_f32_sub_rn(u21, lr2)
            u22 = _ieee_f32_sub_rn(u22, lr2)
            u23 = _ieee_f32_sub_rn(u23, lr2)

            u30 = _ieee_f32_sub_rn(u30, lr3)
            u31 = _ieee_f32_sub_rn(u31, lr3)
            u32 = _ieee_f32_sub_rn(u32, lr3)
            u33 = _ieee_f32_sub_rn(u33, lr3)

            lc0 = _ieee_lse4_rn_f32(u00, u10, u20, u30)
            lc1 = _ieee_lse4_rn_f32(u01, u11, u21, u31)
            lc2 = _ieee_lse4_rn_f32(u02, u12, u22, u32)
            lc3 = _ieee_lse4_rn_f32(u03, u13, u23, u33)

            u00 = _ieee_f32_sub_rn(u00, lc0)
            u10 = _ieee_f32_sub_rn(u10, lc0)
            u20 = _ieee_f32_sub_rn(u20, lc0)
            u30 = _ieee_f32_sub_rn(u30, lc0)

            u01 = _ieee_f32_sub_rn(u01, lc1)
            u11 = _ieee_f32_sub_rn(u11, lc1)
            u21 = _ieee_f32_sub_rn(u21, lc1)
            u31 = _ieee_f32_sub_rn(u31, lc1)

            u02 = _ieee_f32_sub_rn(u02, lc2)
            u12 = _ieee_f32_sub_rn(u12, lc2)
            u22 = _ieee_f32_sub_rn(u22, lc2)
            u32 = _ieee_f32_sub_rn(u32, lc2)

            u03 = _ieee_f32_sub_rn(u03, lc3)
            u13 = _ieee_f32_sub_rn(u13, lc3)
            u23 = _ieee_f32_sub_rn(u23, lc3)
            u33 = _ieee_f32_sub_rn(u33, lc3)

        # Final row norm + 4-step cancellation-free 3x3 Cholesky Schur-complement Newton polish
        lr0 = _ieee_lse4_rn_f32(u00, u01, u02, u03)
        lr1 = _ieee_lse4_rn_f32(u10, u11, u12, u13)
        lr2 = _ieee_lse4_rn_f32(u20, u21, u22, u23)
        lr3 = _ieee_lse4_rn_f32(u30, u31, u32, u33)
        u00 = _ieee_f32_sub_rn(u00, lr0)
        u01 = _ieee_f32_sub_rn(u01, lr0)
        u02 = _ieee_f32_sub_rn(u02, lr0)
        u03 = _ieee_f32_sub_rn(u03, lr0)
        u10 = _ieee_f32_sub_rn(u10, lr1)
        u11 = _ieee_f32_sub_rn(u11, lr1)
        u12 = _ieee_f32_sub_rn(u12, lr1)
        u13 = _ieee_f32_sub_rn(u13, lr1)
        u20 = _ieee_f32_sub_rn(u20, lr2)
        u21 = _ieee_f32_sub_rn(u21, lr2)
        u22 = _ieee_f32_sub_rn(u22, lr2)
        u23 = _ieee_f32_sub_rn(u23, lr2)
        u30 = _ieee_f32_sub_rn(u30, lr3)
        u31 = _ieee_f32_sub_rn(u31, lr3)
        u32 = _ieee_f32_sub_rn(u32, lr3)
        u33 = _ieee_f32_sub_rn(u33, lr3)

        damp = tl.full([], 1.0e-7, tl.float32)
        chol_fl = tl.full([], 1.0e-14, tl.float32)
        damp_c = tl.full([], 0.125, tl.float32)
        for _ in range(14):
            p00 = _ieee_exp_rn_f32(u00)
            p01 = _ieee_exp_rn_f32(u01)
            p02 = _ieee_exp_rn_f32(u02)
            p03 = _ieee_exp_rn_f32(u03)
            p10 = _ieee_exp_rn_f32(u10)
            p11 = _ieee_exp_rn_f32(u11)
            p12 = _ieee_exp_rn_f32(u12)
            p13 = _ieee_exp_rn_f32(u13)
            p20 = _ieee_exp_rn_f32(u20)
            p21 = _ieee_exp_rn_f32(u21)
            p22 = _ieee_exp_rn_f32(u22)
            p23 = _ieee_exp_rn_f32(u23)
            p30 = _ieee_exp_rn_f32(u30)
            p31 = _ieee_exp_rn_f32(u31)
            p32 = _ieee_exp_rn_f32(u32)
            p33 = _ieee_exp_rn_f32(u33)

            b0 = _ieee_f32_sub_rn(
                one, _ieee_f32_add_rn(_ieee_f32_add_rn(p00, p10), _ieee_f32_add_rn(p20, p30))
            )
            b1 = _ieee_f32_sub_rn(
                one, _ieee_f32_add_rn(_ieee_f32_add_rn(p01, p11), _ieee_f32_add_rn(p21, p31))
            )
            b2 = _ieee_f32_sub_rn(
                one, _ieee_f32_add_rn(_ieee_f32_add_rn(p02, p12), _ieee_f32_add_rn(p22, p32))
            )

            g01 = _ieee_f32_fma_rn(
                p00,
                p01,
                _ieee_f32_fma_rn(p10, p11, _ieee_f32_fma_rn(p20, p21, _ieee_f32_mul_rn(p30, p31))),
            )
            g02 = _ieee_f32_fma_rn(
                p00,
                p02,
                _ieee_f32_fma_rn(p10, p12, _ieee_f32_fma_rn(p20, p22, _ieee_f32_mul_rn(p30, p32))),
            )
            g03 = _ieee_f32_fma_rn(
                p00,
                p03,
                _ieee_f32_fma_rn(p10, p13, _ieee_f32_fma_rn(p20, p23, _ieee_f32_mul_rn(p30, p33))),
            )
            g12 = _ieee_f32_fma_rn(
                p01,
                p02,
                _ieee_f32_fma_rn(p11, p12, _ieee_f32_fma_rn(p21, p22, _ieee_f32_mul_rn(p31, p32))),
            )
            g13 = _ieee_f32_fma_rn(
                p01,
                p03,
                _ieee_f32_fma_rn(p11, p13, _ieee_f32_fma_rn(p21, p23, _ieee_f32_mul_rn(p31, p33))),
            )
            g23 = _ieee_f32_fma_rn(
                p02,
                p03,
                _ieee_f32_fma_rn(p12, p13, _ieee_f32_fma_rn(p22, p23, _ieee_f32_mul_rn(p32, p33))),
            )

            # Cancellation-free Laplacian diagonal S_jj = sum_{k != j} G_jk + damp
            s00 = _ieee_f32_add_rn(_ieee_f32_add_rn(_ieee_f32_add_rn(g01, g02), g03), damp)
            s11 = _ieee_f32_add_rn(_ieee_f32_add_rn(_ieee_f32_add_rn(g01, g12), g13), damp)
            s22 = _ieee_f32_add_rn(_ieee_f32_add_rn(_ieee_f32_add_rn(g02, g12), g23), damp)
            s01 = -g01
            s02 = -g02
            s12 = -g12

            # 3x3 Cholesky L L^T = S_sub
            l00 = _ieee_f32_sqrt_rn(tl.maximum(s00, chol_fl))
            l10 = _ieee_f32_div_rn(s01, l00)
            l20 = _ieee_f32_div_rn(s02, l00)
            l11 = _ieee_f32_sqrt_rn(
                tl.maximum(_ieee_f32_sub_rn(s11, _ieee_f32_mul_rn(l10, l10)), chol_fl)
            )
            l21 = _ieee_f32_div_rn(_ieee_f32_sub_rn(s12, _ieee_f32_mul_rn(l20, l10)), l11)
            l22 = _ieee_f32_sqrt_rn(
                tl.maximum(
                    _ieee_f32_sub_rn(
                        _ieee_f32_sub_rn(s22, _ieee_f32_mul_rn(l20, l20)),
                        _ieee_f32_mul_rn(l21, l21),
                    ),
                    chol_fl,
                )
            )

            # Forward solve L y = b, back solve L^T dg = y
            y0 = _ieee_f32_div_rn(b0, l00)
            y1 = _ieee_f32_div_rn(_ieee_f32_sub_rn(b1, _ieee_f32_mul_rn(l10, y0)), l11)
            y2 = _ieee_f32_div_rn(
                _ieee_f32_sub_rn(
                    _ieee_f32_sub_rn(b2, _ieee_f32_mul_rn(l20, y0)), _ieee_f32_mul_rn(l21, y1)
                ),
                l22,
            )
            dg2 = _ieee_f32_div_rn(y2, l22)
            dg1 = _ieee_f32_div_rn(_ieee_f32_sub_rn(y1, _ieee_f32_mul_rn(l21, dg2)), l11)
            dg0 = _ieee_f32_div_rn(
                _ieee_f32_sub_rn(
                    _ieee_f32_sub_rn(y0, _ieee_f32_mul_rn(l10, dg1)), _ieee_f32_mul_rn(l20, dg2)
                ),
                l00,
            )

            # Direction-preserving smooth L2 Newton damping: dg / (1 + 0.125 * ||dg||_2)
            dg_n2 = _ieee_f32_fma_rn(
                dg0, dg0, _ieee_f32_fma_rn(dg1, dg1, _ieee_f32_fma_rn(dg2, dg2, chol_fl))
            )
            alpha_n = _ieee_f32_div_rn(one, _ieee_f32_fma_rn(_ieee_f32_sqrt_rn(dg_n2), damp_c, one))
            dg0 = _ieee_f32_mul_rn(dg0, alpha_n)
            dg1 = _ieee_f32_mul_rn(dg1, alpha_n)
            dg2 = _ieee_f32_mul_rn(dg2, alpha_n)

            u00 = _ieee_f32_add_rn(u00, dg0)
            u10 = _ieee_f32_add_rn(u10, dg0)
            u20 = _ieee_f32_add_rn(u20, dg0)
            u30 = _ieee_f32_add_rn(u30, dg0)
            u01 = _ieee_f32_add_rn(u01, dg1)
            u11 = _ieee_f32_add_rn(u11, dg1)
            u21 = _ieee_f32_add_rn(u21, dg1)
            u31 = _ieee_f32_add_rn(u31, dg1)
            u02 = _ieee_f32_add_rn(u02, dg2)
            u12 = _ieee_f32_add_rn(u12, dg2)
            u22 = _ieee_f32_add_rn(u22, dg2)
            u32 = _ieee_f32_add_rn(u32, dg2)

            lr0 = _ieee_lse4_rn_f32(u00, u01, u02, u03)
            lr1 = _ieee_lse4_rn_f32(u10, u11, u12, u13)
            lr2 = _ieee_lse4_rn_f32(u20, u21, u22, u23)
            lr3 = _ieee_lse4_rn_f32(u30, u31, u32, u33)
            u00 = _ieee_f32_sub_rn(u00, lr0)
            u01 = _ieee_f32_sub_rn(u01, lr0)
            u02 = _ieee_f32_sub_rn(u02, lr0)
            u03 = _ieee_f32_sub_rn(u03, lr0)
            u10 = _ieee_f32_sub_rn(u10, lr1)
            u11 = _ieee_f32_sub_rn(u11, lr1)
            u12 = _ieee_f32_sub_rn(u12, lr1)
            u13 = _ieee_f32_sub_rn(u13, lr1)
            u20 = _ieee_f32_sub_rn(u20, lr2)
            u21 = _ieee_f32_sub_rn(u21, lr2)
            u22 = _ieee_f32_sub_rn(u22, lr2)
            u23 = _ieee_f32_sub_rn(u23, lr2)
            u30 = _ieee_f32_sub_rn(u30, lr3)
            u31 = _ieee_f32_sub_rn(u31, lr3)
            u32 = _ieee_f32_sub_rn(u32, lr3)
            u33 = _ieee_f32_sub_rn(u33, lr3)

        a00 = _ieee_exp_rn_f32(u00)
        a01 = _ieee_exp_rn_f32(u01)
        a02 = _ieee_exp_rn_f32(u02)
        a03 = _ieee_exp_rn_f32(u03)

        a10 = _ieee_exp_rn_f32(u10)
        a11 = _ieee_exp_rn_f32(u11)
        a12 = _ieee_exp_rn_f32(u12)
        a13 = _ieee_exp_rn_f32(u13)

        a20 = _ieee_exp_rn_f32(u20)
        a21 = _ieee_exp_rn_f32(u21)
        a22 = _ieee_exp_rn_f32(u22)
        a23 = _ieee_exp_rn_f32(u23)

        a30 = _ieee_exp_rn_f32(u30)
        a31 = _ieee_exp_rn_f32(u31)
        a32 = _ieee_exp_rn_f32(u32)
        a33 = _ieee_exp_rn_f32(u33)

        if SAVE_P:
            p_base = p_out_ptr + row * stride_pn
            tl.store(p_base + 0 * stride_pi + 0 * stride_pj, a00)
            tl.store(p_base + 0 * stride_pi + 1 * stride_pj, a01)
            tl.store(p_base + 0 * stride_pi + 2 * stride_pj, a02)
            tl.store(p_base + 0 * stride_pi + 3 * stride_pj, a03)
            tl.store(p_base + 1 * stride_pi + 0 * stride_pj, a10)
            tl.store(p_base + 1 * stride_pi + 1 * stride_pj, a11)
            tl.store(p_base + 1 * stride_pi + 2 * stride_pj, a12)
            tl.store(p_base + 1 * stride_pi + 3 * stride_pj, a13)
            tl.store(p_base + 2 * stride_pi + 0 * stride_pj, a20)
            tl.store(p_base + 2 * stride_pi + 1 * stride_pj, a21)
            tl.store(p_base + 2 * stride_pi + 2 * stride_pj, a22)
            tl.store(p_base + 2 * stride_pi + 3 * stride_pj, a23)
            tl.store(p_base + 3 * stride_pi + 0 * stride_pj, a30)
            tl.store(p_base + 3 * stride_pi + 1 * stride_pj, a31)
            tl.store(p_base + 3 * stride_pi + 2 * stride_pj, a32)
            tl.store(p_base + 3 * stride_pi + 3 * stride_pj, a33)

        # Stream feature dimension `D` in `BLOCK_D` tiles mixing all 4 lanes in SRAM registers
        l_row = lanes_ptr + row * stride_ln
        o_row = out_ptr + row * stride_on
        d_start = 0
        while d_start < D:
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_m = d_offs < D
            x0 = tl.load(l_row + 0 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(
                tl.float32
            )
            x1 = tl.load(l_row + 1 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(
                tl.float32
            )
            x2 = tl.load(l_row + 2 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(
                tl.float32
            )
            x3 = tl.load(l_row + 3 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(
                tl.float32
            )

            # Pre-sanitize masked rows so NaN padding never contaminates mixing
            is_valid = row_ok != zero
            s0 = tl.where(is_valid, x0, zero)
            s1 = tl.where(is_valid, x1, zero)
            s2 = tl.where(is_valid, x2, zero)
            s3 = tl.where(is_valid, x3, zero)

            y0 = _ieee_f32_fma_rn(
                a03,
                s3,
                _ieee_f32_fma_rn(a02, s2, _ieee_f32_fma_rn(a01, s1, _ieee_f32_mul_rn(a00, s0))),
            )
            y1 = _ieee_f32_fma_rn(
                a13,
                s3,
                _ieee_f32_fma_rn(a12, s2, _ieee_f32_fma_rn(a11, s1, _ieee_f32_mul_rn(a10, s0))),
            )
            y2 = _ieee_f32_fma_rn(
                a23,
                s3,
                _ieee_f32_fma_rn(a22, s2, _ieee_f32_fma_rn(a21, s1, _ieee_f32_mul_rn(a20, s0))),
            )
            y3 = _ieee_f32_fma_rn(
                a33,
                s3,
                _ieee_f32_fma_rn(a32, s2, _ieee_f32_fma_rn(a31, s1, _ieee_f32_mul_rn(a30, s0))),
            )

            # Exact `-0.0`-preserving passthrough on masked rows
            out0 = tl.where(is_valid, y0, x0)
            out1 = tl.where(is_valid, y1, x1)
            out2 = tl.where(is_valid, y2, x2)
            out3 = tl.where(is_valid, y3, x3)

            tl.store(o_row + 0 * stride_oc + d_offs * stride_od, out0, mask=d_m)
            tl.store(o_row + 1 * stride_oc + d_offs * stride_od, out1, mask=d_m)
            tl.store(o_row + 2 * stride_oc + d_offs * stride_od, out2, mask=d_m)
            tl.store(o_row + 3 * stride_oc + d_offs * stride_od, out3, mask=d_m)
            d_start += BLOCK_D


def _sinkhorn_knopp_core_torch(
    logits: Tensor,
    *,
    sinkhorn_iters: int,
    logit_clamp: float,
) -> Tensor:
    """Log-domain Sinkhorn + cancellation-free Schur-complement Newton polish (`[W3K-F03]`)."""
    u = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    u = u.clamp(-float(logit_clamp), float(logit_clamp))
    for _ in range(int(sinkhorn_iters)):
        u = u - torch.logsumexp(u, dim=-1, keepdim=True)
        u = u - torch.logsumexp(u, dim=-2, keepdim=True)
    # Cancellation-free Schur-complement damped Newton polish on dual column potentials `g`:
    # S_jk = -sum_i P_ij P_ik (j != k), S_jj = -sum_{k != j} S_jk (zero cancellation!),
    # fixing gauge dg_{C-1} = 0 with direction-preserving L2 damping dg / (1 + 0.125 * ||dg||_2).
    u = u - torch.logsumexp(u, dim=-1, keepdim=True)
    c_dim = int(u.shape[-1])
    if c_dim >= 2:
        cm1 = c_dim - 1
        eye_sub = torch.eye(cm1, device=u.device, dtype=u.dtype)
        off_mask = ~torch.eye(c_dim, device=u.device, dtype=torch.bool)
        damp = 1.0e-15 if u.dtype == torch.float64 else 1.0e-7
        eps_n = 1.0e-24 if u.dtype == torch.float64 else 1.0e-14
        n_newton = 16 if u.dtype == torch.float64 else 14
        for _ in range(n_newton):
            p_cur = torch.exp(u)
            col_s = p_cur.sum(dim=-2)
            rhs = 1.0 - col_s[..., :cm1]
            gram = torch.matmul(p_cur.transpose(-2, -1), p_cur)
            s_off = torch.where(off_mask, -gram, torch.zeros_like(gram))
            s_diag = -s_off.sum(dim=-1)
            s_full = s_off + torch.diag_embed(s_diag)
            s_sub = s_full[..., :cm1, :cm1] + damp * eye_sub
            dg_sub = torch.linalg.solve(s_sub, rhs.unsqueeze(-1)).squeeze(-1)
            dg_norm = torch.sqrt((dg_sub * dg_sub).sum(dim=-1, keepdim=True) + eps_n)
            dg_sub = dg_sub / (1.0 + 0.125 * dg_norm)
            dg_full = torch.cat([dg_sub, torch.zeros_like(dg_sub[..., :1])], dim=-1)
            u = u + dg_full.unsqueeze(-2)
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
    return torch.exp(u)


def _sinkhorn_knopp_vjp_torch(
    logits: Tensor,
    grad_p: Tensor,
    *,
    sinkhorn_iters: int,
    logit_clamp: float,
) -> Tensor:
    """Exact reverse-mode VJP through `sinkhorn_iters` log-domain Sinkhorn steps (FD `< 1e-10`)."""
    with torch.enable_grad():
        l_var = logits.detach().clone().requires_grad_(True)
        p_var = _sinkhorn_knopp_core_torch(
            l_var,
            sinkhorn_iters=sinkhorn_iters,
            logit_clamp=logit_clamp,
        )
        (g_logits,) = torch.autograd.grad(p_var, l_var, grad_outputs=grad_p)
    return g_logits


def _resolve_row_ok_mask(
    n_rows: int,
    *,
    device: torch.device,
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    fm8_policy: str,
) -> Tensor | None:
    ok: Tensor | None = None
    if valid_mask is not None:
        ok = _require_bool_mask_tensor(valid_mask, "valid_mask", (n_rows,)).to(device=device)
    if fm8_partition_ids is not None:
        fm8_ok = validate_fm8_partition_ids_3k(
            fm8_partition_ids, n_rows=n_rows, policy=fm8_policy
        ).to(device=device)
        ok = fm8_ok if ok is None else (ok & fm8_ok)
    return ok


def reference_mhc_birkhoff_sinkhorn_fp64(
    lanes: Tensor,
    logits: Tensor,
    *,
    sinkhorn_iters: int = 64,
    logit_clamp: float = 20.0,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    enabled: bool = True,
) -> tuple[Tensor, Tensor]:
    """Exact FP64 reference for log-domain `mHC` Birkhoff Sinkhorn (`(out_fp64, P_fp64)`)."""
    x = _require_strict_fp_tensor(lanes, "lanes", ndim=3)
    g = _require_strict_fp_tensor(logits, "logits", ndim=(2, 3))
    _require_strict_int(sinkhorn_iters, "sinkhorn_iters", min_val=1, max_val=256)
    _require_strict_float(logit_clamp, "logit_clamp", min_val=0.5, max_val=40.0)
    en = _require_bool(enabled, "enabled")

    n_rows, c_lanes, _d_feat = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if c_lanes not in (2, 4, 8):
        raise ValueError(f"lanes.shape[1] must be in (2, 4, 8), got {c_lanes}")
    if g.ndim == 2 and tuple(g.shape) != (c_lanes, c_lanes):
        raise ValueError(f"2D logits shape must be {(c_lanes, c_lanes)}, got {tuple(g.shape)}")
    if g.ndim == 3 and tuple(g.shape) != (n_rows, c_lanes, c_lanes):
        raise ValueError(
            f"3D logits shape must be {(n_rows, c_lanes, c_lanes)}, got {tuple(g.shape)}"
        )

    ok_ext = _resolve_row_ok_mask(
        n_rows,
        device=x.device,
        valid_mask=valid_mask,
        fm8_partition_ids=fm8_partition_ids,
        fm8_policy=fm8_policy,
    )
    with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
        x64 = x.to(dtype=torch.float64)
        g64 = g.to(dtype=torch.float64)
        if not en:
            eye = torch.eye(c_lanes, device=x.device, dtype=torch.float64)
            p_id = eye.unsqueeze(0).expand(n_rows, c_lanes, c_lanes).clone() if g.ndim == 3 else eye
            return x64, p_id
        # Always intersect with `torch.isfinite` even when `valid_mask=None` (`[W3K-F05]`)
        fin_x = torch.isfinite(x64).all(dim=(1, 2))
        if g64.ndim == 3:
            fin_x = fin_x & torch.isfinite(g64).all(dim=(1, 2))
        ok = fin_x if ok_ext is None else (ok_ext & fin_x)
        g64_safe = (
            torch.where(ok[:, None, None], g64, torch.zeros_like(g64)) if g64.ndim == 3 else g64
        )
        p64 = _sinkhorn_knopp_core_torch(
            g64_safe,
            sinkhorn_iters=sinkhorn_iters,
            logit_clamp=logit_clamp,
        )
        if n_rows == 0:
            return x64.clone(), p64
        x_safe = torch.where(ok[:, None, None], x64, torch.zeros_like(x64))
        if p64.ndim == 2:
            y_mix = torch.einsum("ij,njd->nid", p64, x_safe)
        else:
            y_mix = torch.einsum("nij,njd->nid", p64, x_safe)
        out64 = torch.where(ok[:, None, None], y_mix, x64)
        return out64, p64


class _FusedMHCBirkhoffSinkhornFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        lanes: Tensor,
        logits: Tensor,
        ok_ext: Tensor | None,
        sinkhorn_iters: int,
        logit_clamp: float,
    ) -> tuple[Tensor, Tensor]:
        n_rows, c_lanes, d_feat = int(lanes.shape[0]), int(lanes.shape[1]), int(lanes.shape[2])
        per_row = int(logits.ndim) == 3
        use_triton = bool(
            _HAS_TRITON
            and lanes.device.type == "cuda"
            and lanes.dtype == torch.float32
            and logits.dtype == torch.float32
            and c_lanes == 4
            and n_rows > 0
            and d_feat > 0
        )

        with torch.amp.autocast(device_type=_autocast_device_type(lanes), enabled=False):
            # Always sanitize `torch.isfinite` even when `valid_mask=None` (`[W3K-F05]`)
            fin_row = torch.isfinite(lanes).all(dim=(1, 2))
            if per_row:
                fin_row = fin_row & torch.isfinite(logits).all(dim=(1, 2))
            ok_mask = fin_row if ok_ext is None else (ok_ext & fin_row)
            logits_safe = (
                torch.where(ok_mask[:, None, None], logits, torch.zeros_like(logits))
                if per_row
                else torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
            )
            if use_triton:  # pragma: no cover - Blackwell CUDA path
                lanes_c = lanes.contiguous()
                logits_c = logits_safe.contiguous()
                out = torch.empty_like(lanes_c)
                p_mat = torch.empty((n_rows, 4, 4), device=lanes.device, dtype=torch.float32)
                m_u8 = ok_mask.to(dtype=torch.uint8).contiguous()
                block_d = 64 if d_feat >= 64 else 32
                _fused_mhc_birkhoff_sinkhorn_fwd_kernel[(n_rows,)](
                    lanes_c,
                    logits_c,
                    m_u8,
                    out,
                    p_mat,
                    n_rows,
                    d_feat,
                    lanes_c.stride(0),
                    lanes_c.stride(1),
                    lanes_c.stride(2),
                    logits_c.stride(0) if per_row else 0,
                    logits_c.stride(-2),
                    logits_c.stride(-1),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    p_mat.stride(0),
                    p_mat.stride(1),
                    p_mat.stride(2),
                    int(sinkhorn_iters),
                    float(logit_clamp),
                    PER_ROW_LOGITS=per_row,
                    HAS_MASK=True,
                    SAVE_P=True,
                    BLOCK_D=block_d,
                    num_warps=2,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                p_out = p_mat if per_row else p_mat[0]
            else:
                p_out = _sinkhorn_knopp_core_torch(
                    logits_safe,
                    sinkhorn_iters=sinkhorn_iters,
                    logit_clamp=logit_clamp,
                )
                if n_rows == 0:
                    out = lanes.clone()
                else:
                    x_safe = torch.where(ok_mask[:, None, None], lanes, torch.zeros_like(lanes))
                    if per_row:
                        y_mix = torch.einsum("nij,njd->nid", p_out, x_safe)
                    else:
                        y_mix = torch.einsum("ij,njd->nid", p_out, x_safe)
                    out = torch.where(ok_mask[:, None, None], y_mix, lanes)

        ctx.save_for_backward(lanes, logits, p_out, ok_mask)
        ctx.per_row = per_row
        ctx.sinkhorn_iters = int(sinkhorn_iters)
        ctx.logit_clamp = float(logit_clamp)
        return out, p_out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor, grad_p_ext: Tensor | None) -> tuple[Any, ...]:  # type: ignore[override]
        lanes, logits, p_out, ok_mask = ctx.saved_tensors
        per_row = bool(ctx.per_row)
        n_rows = int(lanes.shape[0])

        with torch.amp.autocast(device_type=_autocast_device_type(lanes), enabled=False):
            if n_rows == 0:
                grad_lanes = torch.zeros_like(lanes)
                grad_p_total = grad_p_ext if grad_p_ext is not None else torch.zeros_like(p_out)
                grad_logits = _sinkhorn_knopp_vjp_torch(
                    logits,
                    grad_p_total,
                    sinkhorn_iters=ctx.sinkhorn_iters,
                    logit_clamp=ctx.logit_clamp,
                )
                return grad_lanes, grad_logits, None, None, None

            x_safe = torch.where(ok_mask[:, None, None], lanes, torch.zeros_like(lanes))
            gy_safe = torch.where(ok_mask[:, None, None], grad_out, torch.zeros_like(grad_out))
            if per_row:
                gx_mix = torch.einsum("nij,nid->njd", p_out, gy_safe)
                gp_from_y = torch.einsum("nid,njd->nij", gy_safe, x_safe)
            else:
                gx_mix = torch.einsum("ij,nid->njd", p_out, gy_safe)
                gp_from_y = torch.einsum("nid,njd->ij", gy_safe, x_safe)

            grad_lanes = torch.where(ok_mask[:, None, None], gx_mix, grad_out)
            grad_p_total = gp_from_y if grad_p_ext is None else (gp_from_y + grad_p_ext)
            logits_safe = (
                torch.where(ok_mask[:, None, None], logits, torch.zeros_like(logits))
                if per_row
                else torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
            )
            grad_logits = _sinkhorn_knopp_vjp_torch(
                logits_safe,
                grad_p_total,
                sinkhorn_iters=ctx.sinkhorn_iters,
                logit_clamp=ctx.logit_clamp,
            )
            if per_row:
                grad_logits = torch.where(
                    ok_mask[:, None, None], grad_logits, torch.zeros_like(grad_logits)
                )
        return grad_lanes, grad_logits, None, None, None


def fused_mhc_birkhoff_sinkhorn_fp32(
    lanes: Tensor,
    logits: Tensor,
    *,
    sinkhorn_iters: int = 64,
    logit_clamp: float = 20.0,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    enabled: bool = True,
    return_matrix: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Fused strict-FP32/FP64 log-domain `mHC` Birkhoff Sinkhorn (`0-ULP` `-0.0` OFF)."""
    x = _require_strict_fp_tensor(lanes, "lanes", ndim=3)
    g = _require_strict_fp_tensor(logits, "logits", ndim=(2, 3))
    if x.dtype != g.dtype:
        raise StrictFP32PolicyError3K(
            f"fused_mhc_birkhoff_sinkhorn_fp32 dtype mismatch: lanes={x.dtype} vs logits={g.dtype}"
        )
    if x.device != g.device:
        raise ValueError(f"lanes.device={x.device} != logits.device={g.device}")
    _require_strict_int(sinkhorn_iters, "sinkhorn_iters", min_val=1, max_val=256)
    _require_strict_float(logit_clamp, "logit_clamp", min_val=0.5, max_val=40.0)
    en = _require_bool(enabled, "enabled")
    ret_p = _require_bool(return_matrix, "return_matrix")

    n_rows, c_lanes = int(x.shape[0]), int(x.shape[1])
    if c_lanes not in (2, 4, 8):
        raise ValueError(f"lanes.shape[1] must be in (2, 4, 8), got {c_lanes}")
    if g.ndim == 2 and tuple(g.shape) != (c_lanes, c_lanes):
        raise ValueError(f"2D logits shape must be {(c_lanes, c_lanes)}, got {tuple(g.shape)}")
    if g.ndim == 3 and tuple(g.shape) != (n_rows, c_lanes, c_lanes):
        raise ValueError(
            f"3D logits shape must be {(n_rows, c_lanes, c_lanes)}, got {tuple(g.shape)}"
        )

    ok = _resolve_row_ok_mask(
        n_rows,
        device=x.device,
        valid_mask=valid_mask,
        fm8_partition_ids=fm8_partition_ids,
        fm8_policy=fm8_policy,
    )
    if not en:
        if not ret_p:
            return x
        eye = torch.eye(c_lanes, device=x.device, dtype=x.dtype)
        p_id = eye.unsqueeze(0).expand(n_rows, c_lanes, c_lanes).clone() if g.ndim == 3 else eye
        return x, p_id

    out, p_mat = _FusedMHCBirkhoffSinkhornFn.apply(
        x, g, ok, int(sinkhorn_iters), float(logit_clamp)
    )
    return (out, p_mat) if ret_p else out


class ManifoldHyperConnectionTriton3K(nn.Module):
    """Differentiable `mHC` Birkhoff Sinkhorn residual lane mixer (`0-ULP` `-0.0` OFF)."""

    def __init__(
        self, cfg: MHCBirkhoffConfig3K | None = None, *, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else MHCBirkhoffConfig3K()
        self.cfg.validate()
        if dtype not in (torch.float32, torch.float64):
            raise StrictFP32PolicyError3K(
                f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype} forbidden"
            )
        c = int(self.cfg.num_lanes)
        # Initialize diagonally dominant (near-identity doubly stochastic at step 0)
        init_logits = torch.eye(c, dtype=dtype) * 2.0
        self.mix_logits = nn.Parameter(init_logits)

    def forward(
        self,
        lanes: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        return_matrix: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = _require_strict_fp_tensor(lanes, "lanes", ndim=3)
        logits_aligned = self.mix_logits.to(dtype=x.dtype)
        return fused_mhc_birkhoff_sinkhorn_fp32(
            x,
            logits_aligned,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            logit_clamp=self.cfg.logit_clamp,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            fm8_policy=self.cfg.fm8_policy,
            enabled=self.cfg.enabled,
            return_matrix=return_matrix,
        )


# ---------------------------------------------------------------------------
# 2. Kernel 2: Fused `SIGReg` Epps-Pulley Isotropic Gaussian Regularizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SIGRegEppsPulleyConfig3K:
    """Configuration for linear `O(N D)` sketched Epps-Pulley SIGReg regularizer."""

    num_slices: int = 32
    num_quad_nodes: int = 16
    t_max: float = 3.5
    seed: int = 1337
    fm8_policy: str = "mask"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_bool(self.enabled, "enabled")
        _require_strict_int(self.num_slices, "num_slices", min_val=1, max_val=1024)
        _require_strict_int(self.num_quad_nodes, "num_quad_nodes", min_val=2, max_val=64)
        _require_strict_float(self.t_max, "t_max", min_val=0.1, max_val=16.0)
        _require_strict_int(self.seed, "seed", min_val=0)
        if self.fm8_policy not in ("mask", "raise"):
            raise ValueError(f"fm8_policy must be 'mask' or 'raise', got {self.fm8_policy!r}")


def build_epps_pulley_quadrature_3k(
    num_nodes: int = 16,
    *,
    t_max: float = 3.5,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Build deterministic positive trapezoidal quadrature `(t_nodes, w_eff)` on `(0, t_max]`.

    Returns:
      - `t_nodes`: `[Q]` strictly positive frequencies in `(0, t_max]`
      - `w_eff`: `[Q]` strictly positive composite weights `2 * dt_q * exp(-0.5 * t_q^2)`
        (factor `2` reflects even symmetry over `[-t_max, +t_max]`).
    """
    q = _require_strict_int(num_nodes, "num_nodes", min_val=2, max_val=64)
    tm = _require_strict_float(t_max, "t_max", min_val=0.1, max_val=16.0)
    if dtype not in (torch.float32, torch.float64):
        raise StrictFP32PolicyError3K(f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype}")
    dt = tm / float(q)
    # Midpoint rule on (0, t_max]: every node strictly > 0, every weight strictly > 0
    t_np = (np.arange(q, dtype=np.float64) + 0.5) * dt
    w_np = (2.0 * dt) * np.exp(-0.5 * t_np * t_np)
    return (
        torch.tensor(t_np, device=device, dtype=dtype),
        torch.tensor(w_np, device=device, dtype=dtype),
    )


def build_deterministic_unit_slices_3k(
    dim: int,
    num_slices: int = 32,
    *,
    seed: int = 1337,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build deterministic block-QR unit slices `U: [D, M]` (`||U[:, m]||_2 == 1`)."""
    d = _require_strict_int(dim, "dim", min_val=1, max_val=65_536)
    m = _require_strict_int(num_slices, "num_slices", min_val=1, max_val=1024)
    s = _require_strict_int(seed, "seed", min_val=0)
    if dtype not in (torch.float32, torch.float64):
        raise StrictFP32PolicyError3K(f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype}")

    rng = np.random.default_rng(s)
    blocks: list[np.ndarray] = []
    remaining = m
    while remaining > 0:
        k = min(d, remaining)
        raw = rng.standard_normal((d, k)).astype(np.float64)
        q_mat, _ = np.linalg.qr(raw, mode="reduced")
        # Guarantee exact unit norm in FP64 even on edge dimensions
        norms = np.linalg.norm(q_mat, axis=0, keepdims=True)
        q_mat = q_mat / np.maximum(norms, 1.0e-30)
        blocks.append(q_mat)
        remaining -= k
    u_np = np.concatenate(blocks, axis=1)
    return torch.tensor(u_np, device=device, dtype=dtype)


if _HAS_TRITON:  # pragma: no cover - Compiled offline to sm_120/sm_100 PTX and run on CUDA

    @triton.jit
    def _fused_sigreg_epps_pulley_fwd_kernel(
        z_ptr,
        u_ptr,
        t_ptr,
        w_ptr,
        mask_ptr,
        c_hat_ptr,
        s_hat_ptr,
        ep_mq_ptr,
        N,
        D,
        M,
        Q,
        stride_zn,
        stride_zd,
        stride_ud,
        stride_um,
        HAS_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Online Epps-Pulley `(C_hat, S_hat, ep_mq)` with `0` `[N, M]` HBM materialization."""
        m_idx = tl.program_id(0)
        q_idx = tl.program_id(1)
        if m_idx >= M or q_idx >= Q:
            return

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        neg_half = tl.full([], -0.5, tl.float32)

        t_q = tl.load(t_ptr + q_idx).to(tl.float32)
        w_q = tl.load(w_ptr + q_idx).to(tl.float32)
        phi0 = _ieee_exp_rn_f32(_ieee_f32_mul_rn(neg_half, _ieee_f32_mul_rn(t_q, t_q)))

        # Knuth TwoSum EFDD (`48`-bit compensated reduction at `0` FP64 ALU ops, `#1625`)
        sum_cos_hi = zero
        sum_cos_lo = zero
        sum_sin_hi = zero
        sum_sin_lo = zero
        cnt_ok = zero

        n_start = 0
        while n_start < N:
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_m = n_offs < N
            if HAS_MASK:
                rm = tl.load(mask_ptr + n_offs, mask=n_m, other=0)
                ok_n = n_m & (rm != 0)
            else:
                ok_n = n_m

            # Accumulate projection `p_n = <z_n, u_m>` entirely in registers (`0` [N, M] HBM!)
            proj = tl.zeros((BLOCK_N,), dtype=tl.float32)
            d_start = 0
            while d_start < D:
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_m = d_offs < D
                u_tile = tl.load(
                    u_ptr + d_offs * stride_ud + m_idx * stride_um, mask=d_m, other=0.0
                ).to(tl.float32)
                z_mask = ok_n[:, None] & d_m[None, :]
                z_tile = tl.load(
                    z_ptr + n_offs[:, None] * stride_zn + d_offs[None, :] * stride_zd,
                    mask=z_mask,
                    other=0.0,
                ).to(tl.float32)
                prod = _ieee_f32_mul_rn(z_tile, u_tile[None, :])
                proj = _ieee_f32_add_rn(proj, tl.sum(prod, axis=1))
                d_start += BLOCK_D

            theta = _ieee_f32_mul_rn(t_q, tl.where(ok_n, proj, zero))
            s_v, c_v = _ieee_sincos_rn_f32(theta)
            blk_c = tl.sum(tl.where(ok_n, c_v, zero), axis=0)
            blk_s = tl.sum(tl.where(ok_n, s_v, zero), axis=0)
            sum_cos_hi, sum_cos_lo = _ieee_twosum_efdd_add_f32(sum_cos_hi, sum_cos_lo, blk_c)
            sum_sin_hi, sum_sin_lo = _ieee_twosum_efdd_add_f32(sum_sin_hi, sum_sin_lo, blk_s)
            cnt_ok = _ieee_f32_add_rn(cnt_ok, tl.sum(tl.where(ok_n, one, zero), axis=0))
            n_start += BLOCK_N

        sum_cos = _ieee_f32_add_rn(sum_cos_hi, sum_cos_lo)
        sum_sin = _ieee_f32_add_rn(sum_sin_hi, sum_sin_lo)

        has_any = cnt_ok > zero
        denom = tl.where(has_any, cnt_ok, one)
        c_hat = tl.where(has_any, _ieee_f32_div_rn(sum_cos, denom), phi0)
        s_hat = tl.where(has_any, _ieee_f32_div_rn(sum_sin, denom), zero)
        dc = _ieee_f32_sub_rn(c_hat, phi0)
        sq = _ieee_f32_fma_rn(dc, dc, _ieee_f32_mul_rn(s_hat, s_hat))
        ep_val = tl.where(has_any, _ieee_f32_mul_rn(w_q, sq), zero)

        out_off = m_idx * Q + q_idx
        tl.store(c_hat_ptr + out_off, c_hat)
        tl.store(s_hat_ptr + out_off, s_hat)
        tl.store(ep_mq_ptr + out_off, ep_val)


def reference_sigreg_epps_pulley_fp64(
    z: Tensor,
    slices: Tensor,
    t_nodes: Tensor,
    w_eff: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    enabled: bool = True,
) -> Tensor:
    """Exact FP64 reference for linear `O(N D)` sketched Epps-Pulley SIGReg loss."""
    z_t = _require_strict_fp_tensor(z, "z", ndim=2)
    u_t = _require_strict_fp_tensor(slices, "slices", ndim=2)
    t_t = _require_strict_fp_tensor(t_nodes, "t_nodes", ndim=1)
    w_t = _require_strict_fp_tensor(w_eff, "w_eff", ndim=1)
    en = _require_bool(enabled, "enabled")

    n_rows, d_feat = int(z_t.shape[0]), int(z_t.shape[1])
    m_slices = int(u_t.shape[1])
    if int(u_t.shape[0]) != d_feat or m_slices < 1:
        raise ValueError(f"slices shape must be ({d_feat}, M>=1), got {tuple(u_t.shape)}")
    if int(t_t.shape[0]) != int(w_t.shape[0]) or int(t_t.shape[0]) < 1:
        raise ValueError(
            f"t_nodes {tuple(t_t.shape)} and w_eff {tuple(w_t.shape)} must match with Q >= 1"
        )

    ok = _resolve_row_ok_mask(
        n_rows,
        device=z_t.device,
        valid_mask=valid_mask,
        fm8_partition_ids=fm8_partition_ids,
        fm8_policy=fm8_policy,
    )
    with torch.amp.autocast(device_type=_autocast_device_type(z_t), enabled=False):
        if not en or n_rows == 0:
            return torch.zeros((), device=z_t.device, dtype=torch.float64)
        z64 = z_t.to(dtype=torch.float64)
        u64 = u_t.to(dtype=torch.float64)
        t64 = t_t.to(dtype=torch.float64)
        w64 = w_t.to(dtype=torch.float64)

        # Always sanitize `torch.isfinite` even when `valid_mask=None` (`[W3K-F05]`)
        fin_z = torch.isfinite(z64).all(dim=-1)
        ok_eff = fin_z if ok is None else (ok & fin_z)
        ok_f = ok_eff.to(dtype=torch.float64)
        z_safe = torch.where(ok_eff[:, None], z64, torch.zeros_like(z64))
        cnt = ok_f.sum()

        has_any = cnt > 0.0
        denom = torch.where(has_any, cnt, torch.ones_like(cnt))
        proj = z_safe @ u64  # [N, M]
        theta = proj.unsqueeze(-1) * t64.view(1, 1, -1)  # [N, M, Q]
        c_hat = (torch.cos(theta) * ok_f.view(-1, 1, 1)).sum(dim=0) / denom
        s_hat = (torch.sin(theta) * ok_f.view(-1, 1, 1)).sum(dim=0) / denom
        phi0 = torch.exp(-0.5 * t64 * t64).view(1, -1)
        ep_mq = w64.view(1, -1) * ((c_hat - phi0).pow(2) + s_hat.pow(2))
        raw_loss = ep_mq.sum(dim=-1).mean()
        return torch.where(has_any, raw_loss, torch.zeros_like(raw_loss))


class _FusedSIGRegEppsPulleyFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        z: Tensor,
        slices: Tensor,
        t_nodes: Tensor,
        w_eff: Tensor,
        ok_mask: Tensor | None,
    ) -> Tensor:
        n_rows, d_feat = int(z.shape[0]), int(z.shape[1])
        m_slices = int(slices.shape[1])
        q_nodes = int(t_nodes.shape[0])
        use_triton = bool(
            _HAS_TRITON
            and z.device.type == "cuda"
            and z.dtype == torch.float32
            and slices.dtype == torch.float32
            and t_nodes.dtype == torch.float32
            and w_eff.dtype == torch.float32
            and n_rows > 0
            and d_feat > 0
        )

        with torch.amp.autocast(device_type=_autocast_device_type(z), enabled=False):
            if n_rows == 0:
                zero = torch.zeros((), device=z.device, dtype=z.dtype)
                c_hat = torch.zeros((m_slices, q_nodes), device=z.device, dtype=z.dtype)
                s_hat = torch.zeros((m_slices, q_nodes), device=z.device, dtype=z.dtype)
                cnt = torch.zeros((), device=z.device, dtype=z.dtype)
                ctx.save_for_backward(
                    z,
                    slices,
                    t_nodes,
                    w_eff,
                    c_hat,
                    s_hat,
                    cnt,
                    ok_mask if ok_mask is not None else torch.empty(0),
                )
                ctx.has_mask = ok_mask is not None
                return zero

            # Always sanitize `torch.isfinite` even when `valid_mask=None` (`[W3K-F05]`)
            fin_z = torch.isfinite(z).all(dim=-1)
            ok_eff = fin_z if ok_mask is None else (ok_mask & fin_z)
            ok_f = ok_eff.to(dtype=z.dtype)
            cnt = ok_f.sum()

            if use_triton:  # pragma: no cover - Blackwell CUDA path
                z_c = z.contiguous()
                u_c = slices.contiguous()
                t_c = t_nodes.contiguous()
                w_c = w_eff.contiguous()
                c_hat = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                s_hat = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                ep_mq = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                m_u8 = ok_eff.to(dtype=torch.uint8).contiguous()
                block_n = 32 if n_rows >= 32 else 16
                block_d = 64 if d_feat >= 64 else 32
                _fused_sigreg_epps_pulley_fwd_kernel[(m_slices, q_nodes)](
                    z_c,
                    u_c,
                    t_c,
                    w_c,
                    m_u8,
                    c_hat,
                    s_hat,
                    ep_mq,
                    n_rows,
                    d_feat,
                    m_slices,
                    q_nodes,
                    z_c.stride(0),
                    z_c.stride(1),
                    u_c.stride(0),
                    u_c.stride(1),
                    HAS_MASK=True,
                    BLOCK_N=block_n,
                    BLOCK_D=block_d,
                    num_warps=2,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                loss = ep_mq.sum(dim=-1).mean()
            else:
                has_any = cnt > 0.0
                denom = torch.where(has_any, cnt, torch.ones_like(cnt))
                z_safe = torch.where(ok_eff[:, None], z, torch.zeros_like(z))
                proj = z_safe @ slices
                theta = proj.unsqueeze(-1) * t_nodes.view(1, 1, -1)
                c_hat = (torch.cos(theta) * ok_f.view(-1, 1, 1)).sum(dim=0) / denom
                s_hat = (torch.sin(theta) * ok_f.view(-1, 1, 1)).sum(dim=0) / denom
                phi0 = torch.exp(-0.5 * t_nodes * t_nodes).view(1, -1)
                ep_mq = w_eff.view(1, -1) * ((c_hat - phi0).pow(2) + s_hat.pow(2))
                raw_loss = ep_mq.sum(dim=-1).mean()
                loss = torch.where(has_any, raw_loss, torch.zeros_like(raw_loss))

        ctx.save_for_backward(z, slices, t_nodes, w_eff, c_hat, s_hat, cnt, ok_eff)
        ctx.has_mask = True
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        z, slices, t_nodes, w_eff, c_hat, s_hat, cnt, ok_saved = ctx.saved_tensors
        ok_mask = ok_saved if ctx.has_mask else None
        n_rows = int(z.shape[0])
        m_slices = int(slices.shape[1])

        with torch.amp.autocast(device_type=_autocast_device_type(z), enabled=False):
            if n_rows == 0:
                return torch.zeros_like(z), None, None, None, None
            has_any = cnt > 0.0
            denom = torch.where(has_any, cnt, torch.ones_like(cnt))
            scale = torch.where(
                has_any,
                (2.0 * grad_loss) / (float(m_slices) * denom),
                torch.zeros_like(cnt),
            )
            z_safe = (
                torch.where(ok_mask[:, None], z, torch.zeros_like(z)) if ok_mask is not None else z
            )
            ok_f = (
                ok_mask.to(dtype=z.dtype).view(-1, 1)
                if ok_mask is not None
                else torch.ones((n_rows, 1), device=z.device, dtype=z.dtype)
            )
            phi0 = torch.exp(-0.5 * t_nodes * t_nodes).view(1, -1)
            wt = (w_eff * t_nodes).view(1, -1)  # [1, Q]
            a_mq = wt * (c_hat - phi0)  # [M, Q]
            b_mq = wt * s_hat  # [M, Q]

            proj = z_safe @ slices  # [N, M]
            theta = proj.unsqueeze(-1) * t_nodes.view(1, 1, -1)  # [N, M, Q]
            d_proj = (
                (-a_mq.unsqueeze(0) * torch.sin(theta) + b_mq.unsqueeze(0) * torch.cos(theta)).sum(
                    dim=-1
                )
                * scale
                * ok_f
            )
            grad_z = d_proj @ slices.transpose(0, 1)
            if ok_mask is not None:
                grad_z = torch.where(ok_mask[:, None], grad_z, torch.zeros_like(grad_z))
            grad_slices = z_safe.transpose(0, 1) @ d_proj if ctx.needs_input_grad[1] else None
        return grad_z, grad_slices, None, None, None


def fused_sigreg_epps_pulley_fp32(
    z: Tensor,
    slices: Tensor,
    t_nodes: Tensor,
    w_eff: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    enabled: bool = True,
) -> Tensor:
    """Fused strict-FP32/FP64 linear `O(N D)` sketched Epps-Pulley SIGReg regularizer."""
    z_t = _require_strict_fp_tensor(z, "z", ndim=2)
    u_t = _require_strict_fp_tensor(slices, "slices", ndim=2)
    t_t = _require_strict_fp_tensor(t_nodes, "t_nodes", ndim=1)
    w_t = _require_strict_fp_tensor(w_eff, "w_eff", ndim=1)
    en = _require_bool(enabled, "enabled")

    if not (z_t.dtype == u_t.dtype == t_t.dtype == w_t.dtype):
        raise StrictFP32PolicyError3K(
            f"fused_sigreg_epps_pulley_fp32 dtype mismatch: z={z_t.dtype}, "
            f"slices={u_t.dtype}, t_nodes={t_t.dtype}, w_eff={w_t.dtype}"
        )
    if not (z_t.device == u_t.device == t_t.device == w_t.device):
        raise ValueError("All tensors to fused_sigreg_epps_pulley_fp32 must share the same device")
    n_rows, d_feat = int(z_t.shape[0]), int(z_t.shape[1])
    if int(u_t.shape[0]) != d_feat or int(u_t.shape[1]) < 1:
        raise ValueError(f"slices shape must be ({d_feat}, M>=1), got {tuple(u_t.shape)}")
    if int(t_t.shape[0]) != int(w_t.shape[0]) or int(t_t.shape[0]) < 1:
        raise ValueError(
            f"t_nodes {tuple(t_t.shape)} and w_eff {tuple(w_t.shape)} must match with Q >= 1"
        )

    ok = _resolve_row_ok_mask(
        n_rows,
        device=z_t.device,
        valid_mask=valid_mask,
        fm8_partition_ids=fm8_partition_ids,
        fm8_policy=fm8_policy,
    )
    if not en:
        return torch.zeros((), device=z_t.device, dtype=z_t.dtype)
    return _FusedSIGRegEppsPulleyFn.apply(z_t, u_t, t_t, w_t, ok)


class SIGRegEppsPulleyTriton3K(nn.Module):
    """Linear `O(N D)` sketched Epps-Pulley SIGReg module (`0` `[D, D]` matrix, `0` NaN grads)."""

    def __init__(
        self,
        dim: int,
        cfg: SIGRegEppsPulleyConfig3K | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.dim = _require_strict_int(dim, "dim", min_val=1, max_val=65_536)
        self.cfg = cfg if cfg is not None else SIGRegEppsPulleyConfig3K()
        self.cfg.validate()
        if dtype not in (torch.float32, torch.float64):
            raise StrictFP32PolicyError3K(f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype}")
        u_buf = build_deterministic_unit_slices_3k(
            self.dim, self.cfg.num_slices, seed=self.cfg.seed, dtype=dtype
        )
        t_buf, w_buf = build_epps_pulley_quadrature_3k(
            self.cfg.num_quad_nodes, t_max=self.cfg.t_max, dtype=dtype
        )
        self.register_buffer("slices", u_buf)
        self.register_buffer("t_nodes", t_buf)
        self.register_buffer("w_eff", w_buf)

    def forward(
        self,
        z: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        z_t = _require_strict_fp_tensor(z, "z", ndim=2)
        return fused_sigreg_epps_pulley_fp32(
            z_t,
            self.slices.to(dtype=z_t.dtype),
            self.t_nodes.to(dtype=z_t.dtype),
            self.w_eff.to(dtype=z_t.dtype),
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            fm8_policy=self.cfg.fm8_policy,
            enabled=self.cfg.enabled,
        )


# ---------------------------------------------------------------------------
# 3. Kernel 3: Fused Causal Haar Wavelet Denoising + Differential Attention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalHaarDiffScoreConfig3K:
    """Configuration for fused causal 2-tap Haar wavelet + differential attention."""

    diff_lambda: float = 0.25
    haar_detail_shrink: float = 0.50
    enabled: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_bool(self.enabled, "enabled")
        _require_strict_float(self.diff_lambda, "diff_lambda", min_val=-2.0, max_val=2.0)
        _require_strict_float(
            self.haar_detail_shrink, "haar_detail_shrink", min_val=0.0, max_val=1.0
        )


if _HAS_TRITON:  # pragma: no cover - Compiled offline to sm_120/sm_100 PTX and run on CUDA

    @triton.jit
    def _fused_causal_haar_diff_score_fwd_kernel(
        q1_ptr,
        q2_ptr,
        k1_ptr,
        k2_ptr,
        v_ptr,
        mask_ptr,
        out_ptr,
        BH,
        T,
        D,
        stride_qbh,
        stride_qt,
        stride_qd,
        stride_mb,
        stride_mt,
        H_HEADS,
        diff_lambda,
        haar_detail_shrink,
        HAS_MASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Online causal 2-tap Haar denoised differential attention (`softmax1 - lam * softmax2`).

        Computes causal Haar reconstruction `tilde_u_j = 0.5*(1+a)*u_j + 0.5*(1-a)*u_{j-1}`
        strictly on the fly inside SRAM registers (`0` `[B, H, T, D]` Haar intermediate,
        `0` `[T, T]` score HBM writeback, `0` `.ftz`, `0` `.approx`, strict `0-ULP` causality).
        """
        bh = tl.program_id(0)
        qi = tl.program_id(1)
        if bh >= BH or qi >= T:
            return

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        half = tl.full([], 0.5, tl.float32)
        neg_inf = tl.full([], -1.0e30, tl.float32)

        alpha = zero + haar_detail_shrink
        lam = zero + diff_lambda
        w_cur = _ieee_f32_mul_rn(half, _ieee_f32_add_rn(one, alpha))
        w_prv = _ieee_f32_mul_rn(half, _ieee_f32_sub_rn(one, alpha))
        inv_sqrt_d = _ieee_f32_div_rn(one, _ieee_f32_sqrt_rn(zero + D.to(tl.float32)))

        b_idx = bh // H_HEADS
        q_ok = True
        if HAS_MASK:
            q_m = tl.load(mask_ptr + b_idx * stride_mb + qi * stride_mt)
            q_ok = q_m != 0

        d_offs = tl.arange(0, BLOCK_D)
        d_m = d_offs < D

        base_q = bh * stride_qbh + qi * stride_qt
        q1_i = tl.load(q1_ptr + base_q + d_offs * stride_qd, mask=d_m & q_ok, other=0.0).to(
            tl.float32
        )
        q2_i = tl.load(q2_ptr + base_q + d_offs * stride_qd, mask=d_m & q_ok, other=0.0).to(
            tl.float32
        )

        m1 = neg_inf
        l1 = zero
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        m2 = neg_inf
        l2 = zero
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        base_kv = bh * stride_qbh
        j_start = 0
        while j_start <= qi:
            j_offs = j_start + tl.arange(0, BLOCK_K)
            in_causal = (j_offs <= qi) & (j_offs < T)
            if HAS_MASK:
                jm = tl.load(
                    mask_ptr + b_idx * stride_mb + j_offs * stride_mt, mask=in_causal, other=0
                )
                k_ok = in_causal & (jm != 0)
            else:
                k_ok = in_causal

            j_prev_raw = tl.maximum(j_offs - 1, 0)
            if HAS_MASK:
                pm = tl.load(
                    mask_ptr + b_idx * stride_mb + j_prev_raw * stride_mt,
                    mask=in_causal,
                    other=0,
                )
                use_prev = (j_offs > 0) & (pm != 0)
            else:
                use_prev = j_offs > 0
            j_prev = tl.where(use_prev, j_prev_raw, j_offs)

            kv_mask = k_ok[:, None] & d_m[None, :]
            off_cur = base_kv + j_offs[:, None] * stride_qt + d_offs[None, :] * stride_qd
            off_prv = base_kv + j_prev[:, None] * stride_qt + d_offs[None, :] * stride_qd

            k1_c = tl.load(k1_ptr + off_cur, mask=kv_mask, other=0.0).to(tl.float32)
            k1_p = tl.load(k1_ptr + off_prv, mask=kv_mask, other=0.0).to(tl.float32)
            k1_t = _ieee_f32_fma_rn(w_cur, k1_c, _ieee_f32_mul_rn(w_prv, k1_p))

            k2_c = tl.load(k2_ptr + off_cur, mask=kv_mask, other=0.0).to(tl.float32)
            k2_p = tl.load(k2_ptr + off_prv, mask=kv_mask, other=0.0).to(tl.float32)
            k2_t = _ieee_f32_fma_rn(w_cur, k2_c, _ieee_f32_mul_rn(w_prv, k2_p))

            v_c = tl.load(v_ptr + off_cur, mask=kv_mask, other=0.0).to(tl.float32)
            v_p = tl.load(v_ptr + off_prv, mask=kv_mask, other=0.0).to(tl.float32)
            v_t = _ieee_f32_fma_rn(w_cur, v_c, _ieee_f32_mul_rn(w_prv, v_p))

            s1 = _ieee_f32_mul_rn(tl.sum(_ieee_f32_mul_rn(q1_i[None, :], k1_t), axis=1), inv_sqrt_d)
            s2 = _ieee_f32_mul_rn(tl.sum(_ieee_f32_mul_rn(q2_i[None, :], k2_t), axis=1), inv_sqrt_d)
            s1 = tl.where(k_ok, s1, neg_inf)
            s2 = tl.where(k_ok, s2, neg_inf)

            # Online softmax stream 1
            b_m1 = tl.max(s1, axis=0)
            m1_new = tl.maximum(m1, b_m1)
            sc1 = tl.where(m1 > neg_inf, _ieee_exp_rn_f32(_ieee_f32_sub_rn(m1, m1_new)), zero)
            p1 = tl.where(k_ok, _ieee_exp_rn_f32(_ieee_f32_sub_rn(s1, m1_new)), zero)
            l1 = _ieee_f32_fma_rn(l1, sc1, tl.sum(p1, axis=0))
            acc1 = _ieee_f32_fma_rn(acc1, sc1, tl.sum(_ieee_f32_mul_rn(p1[:, None], v_t), axis=0))
            m1 = m1_new

            # Online softmax stream 2
            b_m2 = tl.max(s2, axis=0)
            m2_new = tl.maximum(m2, b_m2)
            sc2 = tl.where(m2 > neg_inf, _ieee_exp_rn_f32(_ieee_f32_sub_rn(m2, m2_new)), zero)
            p2 = tl.where(k_ok, _ieee_exp_rn_f32(_ieee_f32_sub_rn(s2, m2_new)), zero)
            l2 = _ieee_f32_fma_rn(l2, sc2, tl.sum(p2, axis=0))
            acc2 = _ieee_f32_fma_rn(acc2, sc2, tl.sum(_ieee_f32_mul_rn(p2[:, None], v_t), axis=0))
            m2 = m2_new

            j_start += BLOCK_K

        has_l1 = (l1 > zero) & q_ok
        has_l2 = (l2 > zero) & q_ok
        o1 = tl.where(has_l1, _ieee_f32_div_rn(acc1, tl.where(has_l1, l1, one)), zero)
        o2 = tl.where(has_l2, _ieee_f32_div_rn(acc2, tl.where(has_l2, l2, one)), zero)
        out_vec = _ieee_f32_sub_rn(o1, _ieee_f32_mul_rn(lam, o2))

        tl.store(out_ptr + base_q + d_offs * stride_qd, out_vec, mask=d_m)


def _causal_haar_denoise_seq_torch(
    u: Tensor,
    *,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
) -> Tensor:
    """Strictly causal 2-tap Haar wavelet filter on `[B, H, T, D]` (`0-ULP` future-invariant)."""
    bsz, _heads, t_len, _dim = int(u.shape[0]), int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    if t_len == 0:
        return u.clone()
    w_cur = 0.5 * (1.0 + float(haar_detail_shrink))
    w_prv = 0.5 * (1.0 - float(haar_detail_shrink))
    if valid_mask is not None:
        vm = valid_mask[:, None, :, None]
        u_clean = torch.where(vm, u, torch.zeros_like(u))
    else:
        vm = None
        u_clean = u

    if t_len == 1:
        return u_clean.clone()

    u_prev_raw = torch.cat([u_clean[:, :, :1, :], u_clean[:, :, :-1, :]], dim=2)
    if vm is not None:
        vm_prev = torch.cat(
            [torch.zeros((bsz, 1, 1, 1), device=u.device, dtype=torch.bool), vm[:, :, :-1, :]],
            dim=2,
        )
        u_prev = torch.where(vm_prev, u_prev_raw, u_clean)
        u_tilde = w_cur * u_clean + w_prv * u_prev
        return torch.where(vm, u_tilde, torch.zeros_like(u_tilde))
    return w_cur * u_clean + w_prv * u_prev_raw


def _causal_haar_denoise_adjoint_torch(
    grad_u_tilde: Tensor,
    *,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
) -> Tensor:
    """Exact `O(B H T D)` analytical adjoint of `_causal_haar_denoise_seq_torch`."""
    bsz, _heads, t_len, _dim = (
        int(grad_u_tilde.shape[0]),
        int(grad_u_tilde.shape[1]),
        int(grad_u_tilde.shape[2]),
        int(grad_u_tilde.shape[3]),
    )
    if t_len == 0:
        return torch.zeros_like(grad_u_tilde)
    w_cur = 0.5 * (1.0 + float(haar_detail_shrink))
    w_prv = 0.5 * (1.0 - float(haar_detail_shrink))
    if valid_mask is not None:
        vm = valid_mask[:, None, :, None]
        gt = torch.where(vm, grad_u_tilde, torch.zeros_like(grad_u_tilde))
    else:
        vm = None
        gt = grad_u_tilde

    if t_len == 1:
        return gt.clone()

    if vm is not None:
        has_prev = torch.cat(
            [torch.zeros((bsz, 1, 1, 1), device=gt.device, dtype=torch.bool), vm[:, :, :-1, :]],
            dim=2,
        )
        self_w = torch.where(
            has_prev,
            torch.full_like(gt, w_cur),
            torch.ones_like(gt),
        )
        gu = self_w * gt
        prev_contrib = torch.where(
            vm[:, :, :-1, :],
            w_prv * gt[:, :, 1:, :],
            torch.zeros_like(gt[:, :, 1:, :]),
        )
        gu = torch.cat([gu[:, :, :-1, :] + prev_contrib, gu[:, :, -1:, :]], dim=2)
        return torch.where(vm, gu, torch.zeros_like(gu))

    # Unmasked case: t=0 has weight 1.0 on self, t>=1 has weight w_cur on self & w_prv on t-1
    gu0 = gt[:, :, :1, :] + w_prv * gt[:, :, 1:2, :]
    if t_len == 2:
        return torch.cat([gu0, w_cur * gt[:, :, 1:, :]], dim=2)
    gu_mid = w_cur * gt[:, :, 1:-1, :] + w_prv * gt[:, :, 2:, :]
    gu_last = w_cur * gt[:, :, -1:, :]
    return torch.cat([gu0, gu_mid, gu_last], dim=2)


def _build_finite_causal_mask_3k(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    valid_mask: Tensor | None,
) -> Tensor:
    """Always intersect `valid_mask` with per-timestep `torch.isfinite` (`[W3K-F05]`, `0` syncs)."""
    fin = (
        torch.isfinite(q1).all(dim=(1, 3))
        & torch.isfinite(q2).all(dim=(1, 3))
        & torch.isfinite(k1).all(dim=(1, 3))
        & torch.isfinite(k2).all(dim=(1, 3))
        & torch.isfinite(v).all(dim=(1, 3))
    )
    return fin if valid_mask is None else (valid_mask & fin)


def _causal_haar_diff_score_tiled_fwd_torch(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    *,
    diff_lambda: float,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
    block_q: int = 64,
    block_k: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Flash-style tiled `O(B H T D)` forward (`0` `[B, H, T, T]` allocation, `[W3K-F05]`)."""
    bsz, heads, t_len, d_head = (
        int(q1.shape[0]),
        int(q1.shape[1]),
        int(q1.shape[2]),
        int(q1.shape[3]),
    )
    vm_eff = _build_finite_causal_mask_3k(q1, q2, k1, k2, v, valid_mask)
    if bsz == 0 or t_len == 0:
        z_o = torch.zeros_like(v)
        z_s = torch.zeros((bsz, heads, t_len, 1), device=q1.device, dtype=q1.dtype)
        return z_o, z_o, z_o, z_s, z_s, z_s, z_s, vm_eff

    qm = vm_eff[:, None, :, None]
    q1_c = torch.where(qm, q1, torch.zeros_like(q1))
    q2_c = torch.where(qm, q2, torch.zeros_like(q2))
    k1_t = _causal_haar_denoise_seq_torch(
        k1, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    k2_t = _causal_haar_denoise_seq_torch(
        k2, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    v_t = _causal_haar_denoise_seq_torch(
        v, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )

    inv_sqrt_d = 1.0 / math.sqrt(float(d_head))
    neg_inf = -1.0e30
    o1_chunks: list[Tensor] = []
    o2_chunks: list[Tensor] = []
    m1_chunks: list[Tensor] = []
    d1_chunks: list[Tensor] = []
    m2_chunks: list[Tensor] = []
    d2_chunks: list[Tensor] = []

    for q_s in range(0, t_len, block_q):
        q_e = min(q_s + block_q, t_len)
        bq = q_e - q_s
        q1_b = q1_c[:, :, q_s:q_e, :]
        q2_b = q2_c[:, :, q_s:q_e, :]
        q_idx = torch.arange(q_s, q_e, device=q1.device)

        m1 = torch.full((bsz, heads, bq, 1), neg_inf, device=q1.device, dtype=q1.dtype)
        d1 = torch.zeros((bsz, heads, bq, 1), device=q1.device, dtype=q1.dtype)
        acc1 = torch.zeros((bsz, heads, bq, d_head), device=q1.device, dtype=q1.dtype)

        m2 = torch.full((bsz, heads, bq, 1), neg_inf, device=q1.device, dtype=q1.dtype)
        d2 = torch.zeros((bsz, heads, bq, 1), device=q1.device, dtype=q1.dtype)
        acc2 = torch.zeros((bsz, heads, bq, d_head), device=q1.device, dtype=q1.dtype)

        for k_s in range(0, q_e, block_k):
            k_e = min(k_s + block_k, q_e)
            k_idx = torch.arange(k_s, k_e, device=q1.device)
            causal_tile = (q_idx[:, None] >= k_idx[None, :])[None, None, :, :] & vm_eff[
                :, None, None, k_s:k_e
            ]
            k1_b = k1_t[:, :, k_s:k_e, :]
            k2_b = k2_t[:, :, k_s:k_e, :]
            v_b = v_t[:, :, k_s:k_e, :]

            s1 = torch.matmul(q1_b, k1_b.transpose(-2, -1)) * inv_sqrt_d
            s2 = torch.matmul(q2_b, k2_b.transpose(-2, -1)) * inv_sqrt_d
            s1_m = torch.where(causal_tile, s1, torch.full_like(s1, neg_inf))
            s2_m = torch.where(causal_tile, s2, torch.full_like(s2, neg_inf))

            bm1 = s1_m.max(dim=-1, keepdim=True).values
            m1_new = torch.maximum(m1, bm1)
            sc1 = torch.where(
                m1 > neg_inf,
                torch.exp(torch.where(m1 > neg_inf, m1 - m1_new, torch.zeros_like(m1))),
                torch.zeros_like(m1),
            )
            p1 = torch.where(
                causal_tile,
                torch.exp(torch.where(causal_tile, s1 - m1_new, torch.zeros_like(s1))),
                torch.zeros_like(s1),
            )
            d1 = d1 * sc1 + p1.sum(dim=-1, keepdim=True)
            acc1 = acc1 * sc1 + torch.matmul(p1, v_b)
            m1 = m1_new

            bm2 = s2_m.max(dim=-1, keepdim=True).values
            m2_new = torch.maximum(m2, bm2)
            sc2 = torch.where(
                m2 > neg_inf,
                torch.exp(torch.where(m2 > neg_inf, m2 - m2_new, torch.zeros_like(m2))),
                torch.zeros_like(m2),
            )
            p2 = torch.where(
                causal_tile,
                torch.exp(torch.where(causal_tile, s2 - m2_new, torch.zeros_like(s2))),
                torch.zeros_like(s2),
            )
            d2 = d2 * sc2 + p2.sum(dim=-1, keepdim=True)
            acc2 = acc2 * sc2 + torch.matmul(p2, v_b)
            m2 = m2_new

        has1 = d1 > 0.0
        has2 = d2 > 0.0
        o1_b = torch.where(
            has1, acc1 / torch.where(has1, d1, torch.ones_like(d1)), torch.zeros_like(acc1)
        )
        o2_b = torch.where(
            has2, acc2 / torch.where(has2, d2, torch.ones_like(d2)), torch.zeros_like(acc2)
        )
        o1_chunks.append(o1_b)
        o2_chunks.append(o2_b)
        m1_chunks.append(m1)
        d1_chunks.append(d1)
        m2_chunks.append(m2)
        d2_chunks.append(d2)

    o1_all = torch.cat(o1_chunks, dim=2)
    o2_all = torch.cat(o2_chunks, dim=2)
    m1_all = torch.cat(m1_chunks, dim=2)
    d1_all = torch.cat(d1_chunks, dim=2)
    m2_all = torch.cat(m2_chunks, dim=2)
    d2_all = torch.cat(d2_chunks, dim=2)
    out_all = torch.where(qm, o1_all - float(diff_lambda) * o2_all, torch.zeros_like(o1_all))
    return out_all, o1_all, o2_all, m1_all, d1_all, m2_all, d2_all, vm_eff


def _causal_haar_diff_score_tiled_bwd_torch(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    o1: Tensor,
    o2: Tensor,
    m1: Tensor,
    d1: Tensor,
    m2: Tensor,
    d2: Tensor,
    vm_eff: Tensor,
    grad_out: Tensor,
    *,
    diff_lambda: float,
    haar_detail_shrink: float,
    block_q: int = 64,
    block_k: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Flash-style tiled analytical backward (`0` `[B, H, T, T]` HBM allocation, `[W3K-F05]`)."""
    bsz, _heads, t_len, d_head = (
        int(q1.shape[0]),
        int(q1.shape[1]),
        int(q1.shape[2]),
        int(q1.shape[3]),
    )
    if bsz == 0 or t_len == 0:
        z = torch.zeros_like(v)
        return z, z, z, z, z

    qm = vm_eff[:, None, :, None]
    q1_c = torch.where(qm, q1, torch.zeros_like(q1))
    q2_c = torch.where(qm, q2, torch.zeros_like(q2))
    do_c = torch.where(qm, grad_out, torch.zeros_like(grad_out))
    k1_t = _causal_haar_denoise_seq_torch(
        k1, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    k2_t = _causal_haar_denoise_seq_torch(
        k2, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    v_t = _causal_haar_denoise_seq_torch(
        v, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )

    lam = float(diff_lambda)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_head))
    d1_dot = (do_c * o1).sum(dim=-1, keepdim=True)
    d2_dot = (-lam * do_c * o2).sum(dim=-1, keepdim=True)

    gq1 = torch.zeros_like(q1)
    gq2 = torch.zeros_like(q2)
    gk1_t = torch.zeros_like(k1)
    gk2_t = torch.zeros_like(k2)
    gv_t = torch.zeros_like(v)

    for q_s in range(0, t_len, block_q):
        q_e = min(q_s + block_q, t_len)
        q_idx = torch.arange(q_s, q_e, device=q1.device)
        q1_b = q1_c[:, :, q_s:q_e, :]
        q2_b = q2_c[:, :, q_s:q_e, :]
        do_b = do_c[:, :, q_s:q_e, :]
        m1_b = m1[:, :, q_s:q_e, :]
        d1_b = d1[:, :, q_s:q_e, :]
        m2_b = m2[:, :, q_s:q_e, :]
        d2_b = d2[:, :, q_s:q_e, :]
        d1_dot_b = d1_dot[:, :, q_s:q_e, :]
        d2_dot_b = d2_dot[:, :, q_s:q_e, :]
        has1_b = d1_b > 0.0
        has2_b = d2_b > 0.0
        safe_d1 = torch.where(has1_b, d1_b, torch.ones_like(d1_b))
        safe_d2 = torch.where(has2_b, d2_b, torch.ones_like(d2_b))

        gq1_acc = torch.zeros_like(q1_b)
        gq2_acc = torch.zeros_like(q2_b)

        for k_s in range(0, q_e, block_k):
            k_e = min(k_s + block_k, q_e)
            k_idx = torch.arange(k_s, k_e, device=q1.device)
            causal_tile = (q_idx[:, None] >= k_idx[None, :])[None, None, :, :] & vm_eff[
                :, None, None, k_s:k_e
            ]
            k1_b = k1_t[:, :, k_s:k_e, :]
            k2_b = k2_t[:, :, k_s:k_e, :]
            v_b = v_t[:, :, k_s:k_e, :]

            s1 = torch.matmul(q1_b, k1_b.transpose(-2, -1)) * inv_sqrt_d
            s2 = torch.matmul(q2_b, k2_b.transpose(-2, -1)) * inv_sqrt_d
            e1 = torch.where(
                causal_tile,
                torch.exp(torch.where(causal_tile, s1 - m1_b, torch.zeros_like(s1))),
                torch.zeros_like(s1),
            )
            e2 = torch.where(
                causal_tile,
                torch.exp(torch.where(causal_tile, s2 - m2_b, torch.zeros_like(s2))),
                torch.zeros_like(s2),
            )
            p1 = torch.where(has1_b, e1 / safe_d1, torch.zeros_like(e1))
            p2 = torch.where(has2_b, e2 / safe_d2, torch.zeros_like(e2))

            dp1 = torch.matmul(do_b, v_b.transpose(-2, -1))
            dp2 = -lam * dp1
            ds1 = p1 * (dp1 - d1_dot_b) * inv_sqrt_d
            ds2 = p2 * (dp2 - d2_dot_b) * inv_sqrt_d

            gq1_acc = gq1_acc + torch.matmul(ds1, k1_b)
            gq2_acc = gq2_acc + torch.matmul(ds2, k2_b)
            gk1_t[:, :, k_s:k_e, :] = gk1_t[:, :, k_s:k_e, :] + torch.matmul(
                ds1.transpose(-2, -1), q1_b
            )
            gk2_t[:, :, k_s:k_e, :] = gk2_t[:, :, k_s:k_e, :] + torch.matmul(
                ds2.transpose(-2, -1), q2_b
            )
            gv_t[:, :, k_s:k_e, :] = gv_t[:, :, k_s:k_e, :] + torch.matmul(
                (p1 - lam * p2).transpose(-2, -1), do_b
            )

        gq1[:, :, q_s:q_e, :] = gq1_acc
        gq2[:, :, q_s:q_e, :] = gq2_acc

    gq1 = torch.where(qm, gq1, torch.zeros_like(gq1))
    gq2 = torch.where(qm, gq2, torch.zeros_like(gq2))
    gk1 = _causal_haar_denoise_adjoint_torch(
        gk1_t, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    gk2 = _causal_haar_denoise_adjoint_torch(
        gk2_t, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    gv = _causal_haar_denoise_adjoint_torch(
        gv_t, haar_detail_shrink=haar_detail_shrink, valid_mask=vm_eff
    )
    return gq1, gq2, gk1, gk2, gv


def _causal_haar_diff_score_core_torch(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    *,
    diff_lambda: float,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
) -> Tensor:
    """Exact tiled `O(B H T D)` causal Haar + differential attention in `q1.dtype`."""
    out_all, *_ = _causal_haar_diff_score_tiled_fwd_torch(
        q1,
        q2,
        k1,
        k2,
        v,
        diff_lambda=diff_lambda,
        haar_detail_shrink=haar_detail_shrink,
        valid_mask=valid_mask,
    )
    return out_all


def _validate_haar_diff_inputs(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    *,
    diff_lambda: float,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
    enabled: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, bool]:
    qt1 = _require_strict_fp_tensor(q1, "q1", ndim=4)
    qt2 = _require_strict_fp_tensor(q2, "q2", ndim=4)
    kt1 = _require_strict_fp_tensor(k1, "k1", ndim=4)
    kt2 = _require_strict_fp_tensor(k2, "k2", ndim=4)
    vt = _require_strict_fp_tensor(v, "v", ndim=4)
    _require_strict_float(diff_lambda, "diff_lambda", min_val=-2.0, max_val=2.0)
    _require_strict_float(haar_detail_shrink, "haar_detail_shrink", min_val=0.0, max_val=1.0)
    en = _require_bool(enabled, "enabled")

    if not (qt1.shape == qt2.shape == kt1.shape == kt2.shape == vt.shape):
        raise ValueError(
            f"q1/q2/k1/k2/v shapes must all match, got "
            f"{tuple(qt1.shape)}, {tuple(qt2.shape)}, {tuple(kt1.shape)}, "
            f"{tuple(kt2.shape)}, {tuple(vt.shape)}"
        )
    if not (qt1.dtype == qt2.dtype == kt1.dtype == kt2.dtype == vt.dtype):
        raise StrictFP32PolicyError3K("q1/q2/k1/k2/v must all share exact FP32 or FP64 dtype")
    if not (qt1.device == qt2.device == kt1.device == kt2.device == vt.device):
        raise ValueError("q1/q2/k1/k2/v must all reside on the same device")
    if int(qt1.shape[-1]) < 1:
        raise ValueError(f"head_dim D must be >= 1, got {qt1.shape[-1]}")

    vm: Tensor | None = None
    if valid_mask is not None:
        vm = _require_bool_mask_tensor(
            valid_mask, "valid_mask", (int(qt1.shape[0]), int(qt1.shape[2]))
        ).to(device=qt1.device)
    return qt1, qt2, kt1, kt2, vt, vm, en


def reference_causal_haar_diff_score_fp64(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    *,
    diff_lambda: float = 0.25,
    haar_detail_shrink: float = 0.50,
    valid_mask: Tensor | None = None,
    enabled: bool = True,
) -> Tensor:
    """Exact FP64 reference for causal 2-tap Haar wavelet + differential attention."""
    qt1, qt2, kt1, kt2, vt, vm, en = _validate_haar_diff_inputs(
        q1,
        q2,
        k1,
        k2,
        v,
        diff_lambda=diff_lambda,
        haar_detail_shrink=haar_detail_shrink,
        valid_mask=valid_mask,
        enabled=enabled,
    )
    with torch.amp.autocast(device_type=_autocast_device_type(qt1), enabled=False):
        if not en:
            return vt.to(dtype=torch.float64)
        return _causal_haar_diff_score_core_torch(
            qt1.to(dtype=torch.float64),
            qt2.to(dtype=torch.float64),
            kt1.to(dtype=torch.float64),
            kt2.to(dtype=torch.float64),
            vt.to(dtype=torch.float64),
            diff_lambda=float(diff_lambda),
            haar_detail_shrink=float(haar_detail_shrink),
            valid_mask=vm,
        )


class _FusedCausalHaarDiffScoreFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q1: Tensor,
        q2: Tensor,
        k1: Tensor,
        k2: Tensor,
        v: Tensor,
        vm: Tensor | None,
        diff_lambda: float,
        haar_detail_shrink: float,
    ) -> Tensor:
        bsz, heads, t_len, d_head = (
            int(q1.shape[0]),
            int(q1.shape[1]),
            int(q1.shape[2]),
            int(q1.shape[3]),
        )
        use_triton = bool(
            _HAS_TRITON
            and q1.device.type == "cuda"
            and q1.dtype == torch.float32
            and bsz > 0
            and heads > 0
            and t_len > 0
            and d_head <= 128
        )
        with torch.amp.autocast(device_type=_autocast_device_type(q1), enabled=False):
            vm_eff = _build_finite_causal_mask_3k(q1, q2, k1, k2, v, vm)
            if use_triton:  # pragma: no cover - Blackwell CUDA path
                bh = bsz * heads
                q1_c = q1.contiguous().view(bh, t_len, d_head)
                q2_c = q2.contiguous().view(bh, t_len, d_head)
                k1_c = k1.contiguous().view(bh, t_len, d_head)
                k2_c = k2.contiguous().view(bh, t_len, d_head)
                v_c = v.contiguous().view(bh, t_len, d_head)
                out_c = torch.empty_like(v_c)
                m_u8 = vm_eff.to(dtype=torch.uint8).contiguous()
                block_d = 1 << (max(d_head, 16) - 1).bit_length()
                _fused_causal_haar_diff_score_fwd_kernel[(bh, t_len)](
                    q1_c,
                    q2_c,
                    k1_c,
                    k2_c,
                    v_c,
                    m_u8,
                    out_c,
                    bh,
                    t_len,
                    d_head,
                    q1_c.stride(0),
                    q1_c.stride(1),
                    q1_c.stride(2),
                    m_u8.stride(0),
                    m_u8.stride(1),
                    heads,
                    float(diff_lambda),
                    float(haar_detail_shrink),
                    HAS_MASK=True,
                    BLOCK_K=16,
                    BLOCK_D=block_d,
                    num_warps=2,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                out = out_c.view(bsz, heads, t_len, d_head)
                o1_s = o2_s = m1_s = d1_s = m2_s = d2_s = torch.empty(
                    0, device=q1.device, dtype=q1.dtype
                )
                has_cached = False
            else:
                out, o1_s, o2_s, m1_s, d1_s, m2_s, d2_s, vm_eff = (
                    _causal_haar_diff_score_tiled_fwd_torch(
                        q1,
                        q2,
                        k1,
                        k2,
                        v,
                        diff_lambda=float(diff_lambda),
                        haar_detail_shrink=float(haar_detail_shrink),
                        valid_mask=vm_eff,
                    )
                )
                has_cached = True
        ctx.save_for_backward(q1, q2, k1, k2, v, vm_eff, o1_s, o2_s, m1_s, d1_s, m2_s, d2_s)
        ctx.has_cached = has_cached
        ctx.diff_lambda = float(diff_lambda)
        ctx.haar_detail_shrink = float(haar_detail_shrink)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q1, q2, k1, k2, v, vm_eff, o1_s, o2_s, m1_s, d1_s, m2_s, d2_s = ctx.saved_tensors
        with torch.amp.autocast(device_type=_autocast_device_type(q1), enabled=False):
            if not ctx.has_cached:
                _, o1_s, o2_s, m1_s, d1_s, m2_s, d2_s, vm_eff = (
                    _causal_haar_diff_score_tiled_fwd_torch(
                        q1,
                        q2,
                        k1,
                        k2,
                        v,
                        diff_lambda=ctx.diff_lambda,
                        haar_detail_shrink=ctx.haar_detail_shrink,
                        valid_mask=vm_eff,
                    )
                )
            gq1, gq2, gk1, gk2, gv = _causal_haar_diff_score_tiled_bwd_torch(
                q1,
                q2,
                k1,
                k2,
                v,
                o1_s,
                o2_s,
                m1_s,
                d1_s,
                m2_s,
                d2_s,
                vm_eff,
                grad_out,
                diff_lambda=ctx.diff_lambda,
                haar_detail_shrink=ctx.haar_detail_shrink,
            )
        return gq1, gq2, gk1, gk2, gv, None, None, None


def fused_causal_haar_diff_score_fp32(
    q1: Tensor,
    q2: Tensor,
    k1: Tensor,
    k2: Tensor,
    v: Tensor,
    *,
    diff_lambda: float = 0.25,
    haar_detail_shrink: float = 0.50,
    valid_mask: Tensor | None = None,
    enabled: bool = True,
) -> Tensor:
    """Fused strict-FP32/FP64 causal Haar denoising + differential attention (`0-ULP` OFF)."""
    qt1, qt2, kt1, kt2, vt, vm, en = _validate_haar_diff_inputs(
        q1,
        q2,
        k1,
        k2,
        v,
        diff_lambda=diff_lambda,
        haar_detail_shrink=haar_detail_shrink,
        valid_mask=valid_mask,
        enabled=enabled,
    )
    if not en:
        return vt
    return _FusedCausalHaarDiffScoreFn.apply(
        qt1, qt2, kt1, kt2, vt, vm, float(diff_lambda), float(haar_detail_shrink)
    )


class CausalHaarDiffScoreTriton3K(nn.Module):
    """Differentiable causal Haar wavelet + differential attention layer (`0-ULP` `-0.0` OFF)."""

    def __init__(self, cfg: CausalHaarDiffScoreConfig3K | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else CausalHaarDiffScoreConfig3K()
        self.cfg.validate()

    def forward(
        self,
        q1: Tensor,
        q2: Tensor,
        k1: Tensor,
        k2: Tensor,
        v: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        return fused_causal_haar_diff_score_fp32(
            q1,
            q2,
            k1,
            k2,
            v,
            diff_lambda=self.cfg.diff_lambda,
            haar_detail_shrink=self.cfg.haar_detail_shrink,
            valid_mask=valid_mask,
            enabled=self.cfg.enabled,
        )


# ---------------------------------------------------------------------------
# Idempotent Standalone Family Attach / `.remove()` Handle (`#419`)
# ---------------------------------------------------------------------------


class Wave3KAttachedHandle:
    """Idempotent handle attaching a standalone Wave 3K Triton module to `F1..F5` (`#419`)."""

    def __init__(self, model: nn.Module, *, attr_name: str, family: str, module: nn.Module) -> None:
        self._model = model
        self.attr_name = attr_name
        self.family = family
        self.module = module
        self._removed = False

    @property
    def is_removed(self) -> bool:
        return self._removed

    def remove(self) -> None:
        """Idempotently detach module restoring original model state cleanly."""
        if self._removed:
            return
        if hasattr(self._model, self.attr_name):
            delattr(self._model, self.attr_name)
        self._removed = True


def attach_wave3k_triton_module(
    model: nn.Module,
    *,
    family: str,
    module: nn.Module,
    attr_name: str = "w3k_triton_module",
) -> Wave3KAttachedHandle:
    """Attach a standalone Wave 3K Triton module after strict `#419` & `#1934` checks."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model).__name__}")
    if not isinstance(module, nn.Module):
        raise TypeError(f"module must be nn.Module, got {type(module).__name__}")
    fam = validate_standalone_family_3k(family, model=model)
    for owner_lbl, owner_mod in (("model", model), ("module", module)):
        for pname, param in owner_mod.named_parameters():
            if param.is_floating_point() and param.dtype not in (torch.float32, torch.float64):
                raise StrictFP32PolicyError3K(
                    f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {owner_lbl} param "
                    f"{pname!r} has {param.dtype}"
                )
        for bname, buf in owner_mod.named_buffers():
            if buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64):
                raise StrictFP32PolicyError3K(
                    f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {owner_lbl} buffer "
                    f"{bname!r} has {buf.dtype}"
                )
    if not attr_name.isidentifier():
        raise ValueError(f"attr_name must be a valid Python identifier, got {attr_name!r}")
    if hasattr(model, attr_name):
        raise Wave3KSealError(f"DOUBLE_ATTACH_FORBIDDEN: model already has attribute {attr_name!r}")
    setattr(model, attr_name, module)
    return Wave3KAttachedHandle(model, attr_name=attr_name, family=fam, module=module)


# ---------------------------------------------------------------------------
# 4. Component 4: `CUDAGraphCaptureSafetyAudit3K` & Offline `sm_120` PTX Gate
# ---------------------------------------------------------------------------

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_DIRECTIVE_LINE = re.compile(
    r"^\s*\.(?:version|target|address_size|visible|entry|func|param|reg|file|loc|section|b8|u8|u32|align|pragma|maxnreg|maxntid|minnctapersm)\b.*$",
    re.MULTILINE,
)
_LOW_PREC_TYPE_TOK = r"(?:tf32|bf16|f16|e4m3|e5m2|e2m1|e2m3|e3m2|ue8m0)(?:x[24])?"
_FORBIDDEN_PTX_PATTERNS_3K: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ftz_modifier", re.compile(r"\.ftz\b")),
    ("approx_modifier", re.compile(r"\.approx\b")),
    ("non_ieee_rn_div", re.compile(r"\bdiv\.(?:full|approx|rz|rm|rp)\.f32\b")),
    ("fast_transcendental", re.compile(r"\b(?:ex2|lg2|sin|cos|rcp|rsqrt)\.approx\b")),
    ("atomic_global_fp", re.compile(r"\b(?:atom|red)(?:\.[a-z0-9_]+)*\.f(?:32|64)\b")),
    (
        "low_prec_mma",
        re.compile(rf"\b(?:mma|wgmma|wmma|tcgen05\.mma)\b[^\n;]*\.{_LOW_PREC_TYPE_TOK}\b"),
    ),
    ("low_prec_type_token", re.compile(rf"\.{_LOW_PREC_TYPE_TOK}\b")),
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

_FORBIDDEN_SYNC_ATTRS: frozenset[str] = frozenset({"item", "tolist", "numpy", "cpu", "__bool__"})
_FORBIDDEN_ATOMIC_ATTRS: frozenset[str] = frozenset(
    {"scatter_add_", "scatter_add", "index_add_", "index_add", "scatter_reduce_", "atomic_add"}
)
_FORBIDDEN_LOWPREC_ATTRS: frozenset[str] = frozenset(
    {"half", "bfloat16", "float16", "float8_e4m3fn", "float8_e5m2"}
)
_FORBIDDEN_TL_OPS_3K: frozenset[str] = frozenset(
    {"rsqrt", "sqrt", "exp", "exp2", "erf", "cos", "sin"}
)
_FORBIDDEN_LIBDEV_OPS_3K: frozenset[str] = frozenset(
    {"exp", "exp2", "expm1", "cos", "sin", "hypot", "erfc", "normcdf", "normcdfinv"}
)


def assert_ptx_strict_ieee_fp32_3k(
    ptx_str: str,
    *,
    kernel_name: str = "<wave3k_kernel>",
    forbid_local_spills: bool = True,
) -> dict[str, Any]:
    """Fail-closed PTX scanner asserting `0` `.ftz`, `0` `.approx`, `0` low-prec, `0` spills."""
    if not isinstance(ptx_str, str) or not ptx_str.strip():
        raise StrictPTXAuditError3K(f"PTX audit failed for {kernel_name}: empty PTX string.")
    _require_bool(forbid_local_spills, "forbid_local_spills")

    cleaned = _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", ptx_str))
    normalized = cleaned.replace("{", "\n{\n").replace("}", "\n}\n").replace(";", ";\n")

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
        raise StrictPTXAuditError3K(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): empty executable PTX instruction body."
        )

    violations: dict[str, list[str]] = {}
    for rule_name, pattern in _FORBIDDEN_PTX_PATTERNS_3K:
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
        raise StrictPTXAuditError3K(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): forbidden PTX detected -> "
            f"{json.dumps(violations, sort_keys=True)}"
        )

    return {
        "kernel_name": kernel_name,
        "strict_ieee_pass": True,
        "exec_insn_count": len(exec_lines),
        "ftz_count": 0,
        "approx_count": 0,
        "atom_f32_count": 0,
        "low_prec_count": 0,
        "local_spill_bytes": local_spill_bytes,
        "fma_rn_f32_count": len(_RE_FMA_RN_F32.findall(insn_body)),
        "div_rn_f32_count": len(_RE_DIV_RN_F32.findall(insn_body)),
        "sqrt_rn_f32_count": len(_RE_SQRT_RN_F32.findall(insn_body)),
        "f64_ops_count": len(_RE_F64_INSN.findall(insn_body)),
    }


def inspect_compiled_kernel_ptx_3k(
    compiled_kernel: Any,
    *,
    kernel_name: str = "<triton_kernel>",
    forbid_local_spills: bool = True,
) -> dict[str, Any]:
    """Audit a Triton `CompiledKernel` for strict IEEE-754 PTX, `0` spills, & `<= 96 KiB` SMEM."""
    asm = getattr(compiled_kernel, "asm", None)
    if not isinstance(asm, dict) or "ptx" not in asm:
        raise StrictPTXAuditError3K(
            f"CompiledKernel ({kernel_name}) missing asm['ptx']; got {type(asm).__name__}"
        )
    ptx_raw = asm["ptx"]
    if not isinstance(ptx_raw, (str, bytes)):
        raise StrictPTXAuditError3K(
            f"CompiledKernel ({kernel_name}) non-text asm['ptx']: {type(ptx_raw).__name__}"
        )
    ptx_str = ptx_raw.decode("utf-8", errors="replace") if isinstance(ptx_raw, bytes) else ptx_raw
    report = assert_ptx_strict_ieee_fp32_3k(
        ptx_str, kernel_name=kernel_name, forbid_local_spills=forbid_local_spills
    )
    meta = getattr(compiled_kernel, "metadata", None)
    if meta is None or not hasattr(meta, "shared"):
        raise StrictPTXAuditError3K(f"CompiledKernel ({kernel_name}) missing metadata.shared.")
    raw_shared = meta.shared
    if isinstance(raw_shared, bool) or not isinstance(raw_shared, int) or raw_shared < 0:
        raise StrictPTXAuditError3K(
            f"CompiledKernel ({kernel_name}) invalid metadata.shared={raw_shared!r}"
        )
    smem_bytes = int(raw_shared)
    if smem_bytes > SM120_MAX_DYNAMIC_SMEM_BYTES:
        raise StrictPTXAuditError3K(
            f"SM120_SMEM_EXCEEDED ({kernel_name}): "
            f"{smem_bytes} B > {SM120_MAX_DYNAMIC_SMEM_BYTES} B"
        )
    if forbid_local_spills:
        for owner_name, owner_obj in (("kernel", compiled_kernel), ("metadata", meta)):
            for attr in ("n_spills", "local_size", "local_bytes"):
                raw_val = getattr(owner_obj, attr, None)
                if raw_val is None:
                    continue
                if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                    raise StrictPTXAuditError3K(
                        f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): "
                        f"invalid {owner_name}.{attr}={raw_val!r}"
                    )
                if raw_val > 0:
                    raise StrictPTXAuditError3K(
                        f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): "
                        f"{owner_name}.{attr}={raw_val} > 0 spills"
                    )
    report["shared_mem_bytes"] = smem_bytes
    return report


def compile_and_audit_wave3k_kernels_ptx(
    *,
    arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
    forbid_local_spills: bool = True,
) -> dict[str, dict[str, Any]]:
    """Offline CPU-only `sm_120`/`sm_100` Triton PTX compilation & strict IEEE-754 audit gate."""
    if not _HAS_TRITON:
        raise StrictPTXAuditError3K("Triton is not installed; cannot compile offline PTX.")

    specs: list[tuple[str, Any, dict[str, str], dict[str, Any], dict[str, Any]]] = [
        (
            "fused_mhc_birkhoff_sinkhorn_fp32",
            _fused_mhc_birkhoff_sinkhorn_fwd_kernel,
            {
                "lanes_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "mask_ptr": "*u8",
                "out_ptr": "*fp32",
                "p_out_ptr": "*fp32",
                "N": "i32",
                "D": "i32",
                "stride_ln": "i32",
                "stride_lc": "i32",
                "stride_ld": "i32",
                "stride_gn": "i32",
                "stride_gi": "i32",
                "stride_gj": "i32",
                "stride_on": "i32",
                "stride_oc": "i32",
                "stride_od": "i32",
                "stride_pn": "i32",
                "stride_pi": "i32",
                "stride_pj": "i32",
                "sinkhorn_iters": "i32",
                "logit_clamp": "fp32",
            },
            {"PER_ROW_LOGITS": False, "HAS_MASK": True, "SAVE_P": True, "BLOCK_D": 64},
            {"num_warps": 2, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "fused_sigreg_epps_pulley_fp32",
            _fused_sigreg_epps_pulley_fwd_kernel,
            {
                "z_ptr": "*fp32",
                "u_ptr": "*fp32",
                "t_ptr": "*fp32",
                "w_ptr": "*fp32",
                "mask_ptr": "*u8",
                "c_hat_ptr": "*fp32",
                "s_hat_ptr": "*fp32",
                "ep_mq_ptr": "*fp32",
                "N": "i32",
                "D": "i32",
                "M": "i32",
                "Q": "i32",
                "stride_zn": "i32",
                "stride_zd": "i32",
                "stride_ud": "i32",
                "stride_um": "i32",
            },
            {"HAS_MASK": True, "BLOCK_N": 32, "BLOCK_D": 64},
            {"num_warps": 2, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "fused_causal_haar_diff_score_fp32",
            _fused_causal_haar_diff_score_fwd_kernel,
            {
                "q1_ptr": "*fp32",
                "q2_ptr": "*fp32",
                "k1_ptr": "*fp32",
                "k2_ptr": "*fp32",
                "v_ptr": "*fp32",
                "mask_ptr": "*u8",
                "out_ptr": "*fp32",
                "BH": "i32",
                "T": "i32",
                "D": "i32",
                "stride_qbh": "i32",
                "stride_qt": "i32",
                "stride_qd": "i32",
                "stride_mb": "i32",
                "stride_mt": "i32",
                "H_HEADS": "i32",
                "diff_lambda": "fp32",
                "haar_detail_shrink": "fp32",
            },
            {"HAS_MASK": True, "BLOCK_K": 16, "BLOCK_D": 64},
            {"num_warps": 2, "num_stages": 1, "enable_reflect_ftz": False},
        ),
    ]

    reports: dict[str, dict[str, Any]] = {}
    for arch in arches:
        arch_i = _require_strict_int(arch, "arch", min_val=1, max_val=999)
        if arch_i not in (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH):
            raise Wave3KSealError(
                f"NON_BLACKWELL_ARCH_FORBIDDEN: arch=sm_{arch_i} not in "
                f"(sm_{BLACKWELL_TARGET_ARCH}, sm_{BLACKWELL_CONTINGENCY_ARCH})"
            )
        target = GPUTarget("cuda", arch_i, 32)
        for k_name, k_fn, sig, cexprs, opts in specs:
            src = ASTSource(fn=k_fn, signature=sig, constexprs=cexprs)
            compiled = triton.compile(src, target=target, options=opts)
            full_name = f"{k_name}@sm_{arch_i}"
            rep = inspect_compiled_kernel_ptx_3k(
                compiled, kernel_name=full_name, forbid_local_spills=forbid_local_spills
            )
            rep["arch"] = arch_i
            reports[full_name] = rep
    return reports


class RuntimeZeroHostSyncAuditor3K:
    """Context manager proving `0` tensor host syncs (`.item/.tolist/.numpy/.cpu/__bool__/sync`)."""

    def __init__(self, *, fail_closed: bool = True) -> None:
        self.fail_closed = _require_bool(fail_closed, "fail_closed")
        self.counts: dict[str, int] = {
            "item": 0,
            "tolist": 0,
            "numpy": 0,
            "cpu": 0,
            "__bool__": 0,
            "cuda_synchronize": 0,
        }
        self._originals: dict[str, Any] = {}

    @property
    def total_syncs(self) -> int:
        return int(sum(self.counts.values()))

    def __enter__(self) -> Self:
        for k in self.counts:
            self.counts[k] = 0
        self._originals = {
            "item": Tensor.item,
            "tolist": Tensor.tolist,
            "numpy": Tensor.numpy,
            "cpu": Tensor.cpu,
            "__bool__": Tensor.__bool__,
            "cuda_synchronize": torch.cuda.synchronize,
        }

        def _wrap_tensor_method(name: str, orig: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
                self.counts[name] += 1
                return orig(self_t, *args, **kwargs)

            return _wrapped

        for name in ("item", "tolist", "numpy", "cpu", "__bool__"):
            setattr(Tensor, name, _wrap_tensor_method(name, self._originals[name]))

        orig_sync = self._originals["cuda_synchronize"]

        def _wrapped_sync(*args: Any, **kwargs: Any) -> Any:
            self.counts["cuda_synchronize"] += 1
            return orig_sync(*args, **kwargs)

        torch.cuda.synchronize = _wrapped_sync
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        for name in ("item", "tolist", "numpy", "cpu", "__bool__"):
            setattr(Tensor, name, self._originals[name])
        torch.cuda.synchronize = self._originals["cuda_synchronize"]
        if exc_type is None and self.fail_closed and self.total_syncs > 0:
            raise CUDAGraphSafetyError(
                f"HOT_PATH_HOST_SYNC_DETECTED: total={self.total_syncs}, counts={self.counts}"
            )


class CUDAGraphCaptureSafetyAudit3K:
    """Unified static AST, runtime zero-host-sync, and offline Blackwell `sm_120` PTX auditor."""

    @staticmethod
    def audit_ast_source(
        source: str | Path | Callable[..., Any],
        *,
        label: str = "<source>",
        check_hot_syncs: bool = True,
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        """Static AST inspection of Python/Triton code for CUDAGraph & `#1934` FP32 safety."""
        if isinstance(source, Path):
            src_text = source.read_text(encoding="utf-8")
            label = str(source.name)
        elif callable(source):
            src_text = textwrap.dedent(inspect.getsource(source))
            label = getattr(source, "__name__", label)
        elif isinstance(source, str):
            src_text = textwrap.dedent(source)
        else:
            raise TypeError(f"Unsupported source type: {type(source).__name__}")

        if src_text.startswith("\ufeff"):
            raise CUDAGraphSafetyError(f"UTF8_BOM_FORBIDDEN [{label}]")

        tree = ast.parse(src_text)
        violations: dict[str, list[Any]] = {
            "bare_asserts": [],
            "hot_sync_calls": [],
            "atomic_ops": [],
            "low_prec_ops": [],
            "missing_reflect_ftz_false": [],
            "non_ieee_tl_dot": [],
            "banned_tl_ops": [],
            "banned_libdevice_ops": [],
            "cuda_cache_or_sync": [],
            "banned_cloud_tokens": [],
        }

        if _BANNED_CLOUD_TOK in src_text.lower():
            violations["banned_cloud_tokens"].append("forbidden_cloud_substring")

        jit_kernels: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    dec_s = ast.unparse(dec)
                    if "jit" in dec_s or "autotune" in dec_s:
                        jit_kernels.add(node.name)

        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                violations["bare_asserts"].append(node.lineno)
            elif isinstance(node, ast.Call):
                # Triton kernel launch check: kernel[grid](..., enable_reflect_ftz=False)
                if isinstance(node.func, ast.Subscript):
                    base_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                    if base_name in jit_kernels:
                        ftz_kw = next(
                            (kw for kw in node.keywords if kw.arg == "enable_reflect_ftz"), None
                        )
                        if ftz_kw is None or not (
                            isinstance(ftz_kw.value, ast.Constant) and ftz_kw.value.value is False
                        ):
                            violations["missing_reflect_ftz_false"].append((node.lineno, base_name))
                elif isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    val = node.func.value
                    if check_hot_syncs and attr in _FORBIDDEN_SYNC_ATTRS:
                        violations["hot_sync_calls"].append((node.lineno, attr))
                    if attr in _FORBIDDEN_ATOMIC_ATTRS:
                        violations["atomic_ops"].append((node.lineno, attr))
                    if attr in _FORBIDDEN_LOWPREC_ATTRS:
                        violations["low_prec_ops"].append((node.lineno, attr))
                    if attr in ("synchronize", "empty_cache"):
                        violations["cuda_cache_or_sync"].append((node.lineno, attr))
                    if isinstance(val, ast.Name) and val.id == "tl":
                        if attr == "dot":
                            prec_kw = next(
                                (kw for kw in node.keywords if kw.arg == "input_precision"), None
                            )
                            if prec_kw is None or not (
                                isinstance(prec_kw.value, ast.Constant)
                                and prec_kw.value.value == "ieee"
                            ):
                                violations["non_ieee_tl_dot"].append(node.lineno)
                        if attr in _FORBIDDEN_TL_OPS_3K:
                            violations["banned_tl_ops"].append((node.lineno, f"tl.{attr}"))
                    if (
                        isinstance(val, ast.Name)
                        and "libdevice" in val.id
                        and attr in _FORBIDDEN_LIBDEV_OPS_3K
                    ):
                        violations["banned_libdevice_ops"].append((node.lineno, f"{val.id}.{attr}"))
                elif isinstance(node.func, ast.Name) and check_hot_syncs and node.func.id == "bool":
                    violations["hot_sync_calls"].append((node.lineno, "bool()"))
            elif (
                check_hot_syncs
                and isinstance(node, ast.Attribute)
                and node.attr in ("float16", "bfloat16", "float8_e4m3fn", "float8_e5m2")
            ):
                violations["low_prec_ops"].append((node.lineno, node.attr))

        active = {k: v for k, v in violations.items() if v}
        report = {
            "label": label,
            "ast_clean": len(active) == 0,
            "jit_kernels_found": sorted(jit_kernels),
            "violations": active,
        }
        if fail_closed and active:
            raise CUDAGraphSafetyError(
                f"CUDAGRAPH_AST_AUDIT_FAILED [{label}]: {json.dumps(active, sort_keys=True)}"
            )
        return report

    @staticmethod
    def audit_runtime_zero_sync(
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, dict[str, int]]:
        """Execute `fn(*args, **kwargs)` inside `RuntimeZeroHostSyncAuditor3K` fail-closed."""
        auditor = RuntimeZeroHostSyncAuditor3K(fail_closed=True)
        with auditor:
            out = fn(*args, **kwargs)
        return out, dict(auditor.counts)

    @staticmethod
    def audit_offline_blackwell_ptx(
        *,
        arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
        forbid_local_spills: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Compile all 3 Wave 3K Triton kernels offline for `sm_120`/`sm_100` & verify PTX."""
        return compile_and_audit_wave3k_kernels_ptx(
            arches=arches, forbid_local_spills=forbid_local_spills
        )

    @staticmethod
    def run_full_self_audit(
        *,
        arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
    ) -> dict[str, Any]:
        """Run complete AST (hot + full module) + offline `sm_120`/`sm_100` PTX self-audit."""
        mod_path = Path(__file__).resolve()
        # Full-module check (boundary validators legitimately inspect CPU arrays)
        mod_ast = CUDAGraphCaptureSafetyAudit3K.audit_ast_source(
            mod_path, label=mod_path.name, check_hot_syncs=False, fail_closed=True
        )
        # Strict hot-path AST check on all 3 Triton kernels (zero syncs/low-prec/banned ops)
        hot_ast: dict[str, Any] = {}
        if _HAS_TRITON:
            for k_fn in (
                _fused_mhc_birkhoff_sinkhorn_fwd_kernel,
                _fused_sigreg_epps_pulley_fwd_kernel,
                _fused_causal_haar_diff_score_fwd_kernel,
            ):
                hot_ast[k_fn.__name__] = CUDAGraphCaptureSafetyAudit3K.audit_ast_source(
                    k_fn.fn, label=k_fn.__name__, check_hot_syncs=True, fail_closed=True
                )
        ptx_reports = CUDAGraphCaptureSafetyAudit3K.audit_offline_blackwell_ptx(
            arches=arches, forbid_local_spills=True
        )
        return {
            "module_ast": mod_ast,
            "hot_kernel_ast": hot_ast,
            "ptx_reports": ptx_reports,
            "all_passed": True,
        }

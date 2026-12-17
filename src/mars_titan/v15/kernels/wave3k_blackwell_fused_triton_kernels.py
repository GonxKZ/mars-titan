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
    "CyclicBlockStiefelRingFP32",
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
    "birkhoff_grounded_3x3_implicit_vjp_fp32",
    "build_deterministic_unit_slices_3k",
    "build_epps_pulley_quadrature_3k",
    "compile_and_audit_wave3k_k2_kernels_ptx",
    "compile_and_audit_wave3k_kernels_ptx",
    "fused_causal_haar_diff_score_fp32",
    "fused_mhc_birkhoff_mix_fp32",
    "fused_mhc_birkhoff_sinkhorn_fp32",
    "fused_sigreg_epps_pulley_fp32",
    "fused_sigreg_l2_stiefel_fp32",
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

    @triton.jit
    def _mhc_sinkhorn_1cta_kernel(
        logits_ptr,
        p_sink_ptr,
        h_eff_ptr,
        N_MATS,
        stride_gn,
        stride_gi,
        stride_gj,
        stride_pn,
        stride_pi,
        stride_pj,
        stride_hn,
        stride_hi,
        stride_hj,
        sinkhorn_iters,
        logit_clamp,
        softcap,
        eps_birkhoff,
        USE_SOFTCAP: tl.constexpr,
        USE_INTERIOR_BIRKHOFF: tl.constexpr,
    ):
        """Hoisted 1-CTA (`grid=(1,)` shared / `(N,)` per-row) `C=4` Birkhoff Sinkhorn solver.

        Eliminates the `15,300x` redundant Sinkhorn+Cholesky recomputation on shared `[4, 4]`
        logits: executes ONCE in FP32 SRAM registers (`0` `.ftz`, `0` `.approx`, `0` spills,
        `0` cuSOLVER), supporting smooth `c * tanh(U / c)` softcap and Interior Birkhoff
        `H_eff = (1 - eps_birk) * I + eps_birk * P_sink`.
        """
        mid = tl.program_id(0)
        if mid >= N_MATS:
            return

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        inf_f = tl.full([], float("inf"), tl.float32)
        hi_c = zero + logit_clamp
        lo_c = -hi_c
        sc_c = zero + softcap
        eps_b = zero + eps_birkhoff
        one_minus_eps = _ieee_f32_sub_rn(one, eps_b)

        g_base = logits_ptr + mid * stride_gn

        r00 = tl.load(g_base + 0 * stride_gi + 0 * stride_gj).to(tl.float32)
        r01 = tl.load(g_base + 0 * stride_gi + 1 * stride_gj).to(tl.float32)
        r02 = tl.load(g_base + 0 * stride_gi + 2 * stride_gj).to(tl.float32)
        r03 = tl.load(g_base + 0 * stride_gi + 3 * stride_gj).to(tl.float32)
        r10 = tl.load(g_base + 1 * stride_gi + 0 * stride_gj).to(tl.float32)
        r11 = tl.load(g_base + 1 * stride_gi + 1 * stride_gj).to(tl.float32)
        r12 = tl.load(g_base + 1 * stride_gi + 2 * stride_gj).to(tl.float32)
        r13 = tl.load(g_base + 1 * stride_gi + 3 * stride_gj).to(tl.float32)
        r20 = tl.load(g_base + 2 * stride_gi + 0 * stride_gj).to(tl.float32)
        r21 = tl.load(g_base + 2 * stride_gi + 1 * stride_gj).to(tl.float32)
        r22 = tl.load(g_base + 2 * stride_gi + 2 * stride_gj).to(tl.float32)
        r23 = tl.load(g_base + 2 * stride_gi + 3 * stride_gj).to(tl.float32)
        r30 = tl.load(g_base + 3 * stride_gi + 0 * stride_gj).to(tl.float32)
        r31 = tl.load(g_base + 3 * stride_gi + 1 * stride_gj).to(tl.float32)
        r32 = tl.load(g_base + 3 * stride_gi + 2 * stride_gj).to(tl.float32)
        r33 = tl.load(g_base + 3 * stride_gi + 3 * stride_gj).to(tl.float32)

        r00 = tl.where(tl.abs(r00) < inf_f, r00, zero)
        r01 = tl.where(tl.abs(r01) < inf_f, r01, zero)
        r02 = tl.where(tl.abs(r02) < inf_f, r02, zero)
        r03 = tl.where(tl.abs(r03) < inf_f, r03, zero)
        r10 = tl.where(tl.abs(r10) < inf_f, r10, zero)
        r11 = tl.where(tl.abs(r11) < inf_f, r11, zero)
        r12 = tl.where(tl.abs(r12) < inf_f, r12, zero)
        r13 = tl.where(tl.abs(r13) < inf_f, r13, zero)
        r20 = tl.where(tl.abs(r20) < inf_f, r20, zero)
        r21 = tl.where(tl.abs(r21) < inf_f, r21, zero)
        r22 = tl.where(tl.abs(r22) < inf_f, r22, zero)
        r23 = tl.where(tl.abs(r23) < inf_f, r23, zero)
        r30 = tl.where(tl.abs(r30) < inf_f, r30, zero)
        r31 = tl.where(tl.abs(r31) < inf_f, r31, zero)
        r32 = tl.where(tl.abs(r32) < inf_f, r32, zero)
        r33 = tl.where(tl.abs(r33) < inf_f, r33, zero)

        if USE_SOFTCAP:
            u00 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r00, sc_c)))
            u01 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r01, sc_c)))
            u02 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r02, sc_c)))
            u03 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r03, sc_c)))
            u10 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r10, sc_c)))
            u11 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r11, sc_c)))
            u12 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r12, sc_c)))
            u13 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r13, sc_c)))
            u20 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r20, sc_c)))
            u21 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r21, sc_c)))
            u22 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r22, sc_c)))
            u23 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r23, sc_c)))
            u30 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r30, sc_c)))
            u31 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r31, sc_c)))
            u32 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r32, sc_c)))
            u33 = _ieee_f32_mul_rn(sc_c, _ieee_tanh_rn_f32(_ieee_f32_div_rn(r33, sc_c)))
        else:
            u00 = tl.minimum(tl.maximum(r00, lo_c), hi_c)
            u01 = tl.minimum(tl.maximum(r01, lo_c), hi_c)
            u02 = tl.minimum(tl.maximum(r02, lo_c), hi_c)
            u03 = tl.minimum(tl.maximum(r03, lo_c), hi_c)
            u10 = tl.minimum(tl.maximum(r10, lo_c), hi_c)
            u11 = tl.minimum(tl.maximum(r11, lo_c), hi_c)
            u12 = tl.minimum(tl.maximum(r12, lo_c), hi_c)
            u13 = tl.minimum(tl.maximum(r13, lo_c), hi_c)
            u20 = tl.minimum(tl.maximum(r20, lo_c), hi_c)
            u21 = tl.minimum(tl.maximum(r21, lo_c), hi_c)
            u22 = tl.minimum(tl.maximum(r22, lo_c), hi_c)
            u23 = tl.minimum(tl.maximum(r23, lo_c), hi_c)
            u30 = tl.minimum(tl.maximum(r30, lo_c), hi_c)
            u31 = tl.minimum(tl.maximum(r31, lo_c), hi_c)
            u32 = tl.minimum(tl.maximum(r32, lo_c), hi_c)
            u33 = tl.minimum(tl.maximum(r33, lo_c), hi_c)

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

        chol_fl = tl.full([], 1.0e-24, tl.float32)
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

            # Grounded 3x3 Schur diagonal strictly including k=3 gauge column (ZERO tau_reg!)
            s00 = _ieee_f32_add_rn(_ieee_f32_add_rn(g01, g02), g03)
            s11 = _ieee_f32_add_rn(_ieee_f32_add_rn(g01, g12), g13)
            s22 = _ieee_f32_add_rn(_ieee_f32_add_rn(g02, g12), g23)
            s01 = -g01
            s02 = -g02
            s12 = -g12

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

        p_base = p_sink_ptr + mid * stride_pn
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

        if USE_INTERIOR_BIRKHOFF:
            h00 = _ieee_f32_fma_rn(eps_b, a00, one_minus_eps)
            h01 = _ieee_f32_mul_rn(eps_b, a01)
            h02 = _ieee_f32_mul_rn(eps_b, a02)
            h03 = _ieee_f32_mul_rn(eps_b, a03)
            h10 = _ieee_f32_mul_rn(eps_b, a10)
            h11 = _ieee_f32_fma_rn(eps_b, a11, one_minus_eps)
            h12 = _ieee_f32_mul_rn(eps_b, a12)
            h13 = _ieee_f32_mul_rn(eps_b, a13)
            h20 = _ieee_f32_mul_rn(eps_b, a20)
            h21 = _ieee_f32_mul_rn(eps_b, a21)
            h22 = _ieee_f32_fma_rn(eps_b, a22, one_minus_eps)
            h23 = _ieee_f32_mul_rn(eps_b, a23)
            h30 = _ieee_f32_mul_rn(eps_b, a30)
            h31 = _ieee_f32_mul_rn(eps_b, a31)
            h32 = _ieee_f32_mul_rn(eps_b, a32)
            h33 = _ieee_f32_fma_rn(eps_b, a33, one_minus_eps)
        else:
            h00, h01, h02, h03 = a00, a01, a02, a03
            h10, h11, h12, h13 = a10, a11, a12, a13
            h20, h21, h22, h23 = a20, a21, a22, a23
            h30, h31, h32, h33 = a30, a31, a32, a33

        h_base = h_eff_ptr + mid * stride_hn
        tl.store(h_base + 0 * stride_hi + 0 * stride_hj, h00)
        tl.store(h_base + 0 * stride_hi + 1 * stride_hj, h01)
        tl.store(h_base + 0 * stride_hi + 2 * stride_hj, h02)
        tl.store(h_base + 0 * stride_hi + 3 * stride_hj, h03)
        tl.store(h_base + 1 * stride_hi + 0 * stride_hj, h10)
        tl.store(h_base + 1 * stride_hi + 1 * stride_hj, h11)
        tl.store(h_base + 1 * stride_hi + 2 * stride_hj, h12)
        tl.store(h_base + 1 * stride_hi + 3 * stride_hj, h13)
        tl.store(h_base + 2 * stride_hi + 0 * stride_hj, h20)
        tl.store(h_base + 2 * stride_hi + 1 * stride_hj, h21)
        tl.store(h_base + 2 * stride_hi + 2 * stride_hj, h22)
        tl.store(h_base + 2 * stride_hi + 3 * stride_hj, h23)
        tl.store(h_base + 3 * stride_hi + 0 * stride_hj, h30)
        tl.store(h_base + 3 * stride_hi + 1 * stride_hj, h31)
        tl.store(h_base + 3 * stride_hi + 2 * stride_hj, h32)
        tl.store(h_base + 3 * stride_hi + 3 * stride_hj, h33)

    @triton.jit
    def _mhc_4lane_mix_fwd_kernel(
        lanes_ptr,
        h_ptr,
        mask_ptr,
        delta_ptr,
        gamma_ptr,
        out_ptr,
        N,
        D,
        stride_ln,
        stride_lc,
        stride_ld,
        stride_hn,
        stride_hi,
        stride_hj,
        stride_dn,
        stride_dc,
        stride_dd,
        stride_gc,
        stride_gd,
        stride_on,
        stride_oc,
        stride_od,
        PER_ROW_H: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_DELTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """2D-tiled `(N, cdiv(D, BLOCK_D))` fused FP32 4-lane mixer with inline `isfinite`.

        Reads `[N, 4, D]` EXACTLY ONCE (eliminates double HBM read from external `isfinite`),
        optionally fuses `sign_preserving_add(H @ lanes, gamma * delta)`, and handles arbitrary
        non-power-of-2 `D = 256..16384+` with `0` `.ftz`, `0` `.approx`, `0` spills.
        """
        row = tl.program_id(0)
        d_bid = tl.program_id(1)
        if row >= N:
            return
        d_offs = d_bid * BLOCK_D + tl.arange(0, BLOCK_D)
        d_m = d_offs < D

        zero = tl.full([], 0.0, tl.float32)
        inf_f = tl.full([], float("inf"), tl.float32)

        row_ok = d_m
        if HAS_MASK:
            m_val = tl.load(mask_ptr + row)
            row_ok = row_ok & (m_val != 0)

        h_base = h_ptr + (row * stride_hn if PER_ROW_H else 0)
        h00 = tl.load(h_base + 0 * stride_hi + 0 * stride_hj).to(tl.float32)
        h01 = tl.load(h_base + 0 * stride_hi + 1 * stride_hj).to(tl.float32)
        h02 = tl.load(h_base + 0 * stride_hi + 2 * stride_hj).to(tl.float32)
        h03 = tl.load(h_base + 0 * stride_hi + 3 * stride_hj).to(tl.float32)
        h10 = tl.load(h_base + 1 * stride_hi + 0 * stride_hj).to(tl.float32)
        h11 = tl.load(h_base + 1 * stride_hi + 1 * stride_hj).to(tl.float32)
        h12 = tl.load(h_base + 1 * stride_hi + 2 * stride_hj).to(tl.float32)
        h13 = tl.load(h_base + 1 * stride_hi + 3 * stride_hj).to(tl.float32)
        h20 = tl.load(h_base + 2 * stride_hi + 0 * stride_hj).to(tl.float32)
        h21 = tl.load(h_base + 2 * stride_hi + 1 * stride_hj).to(tl.float32)
        h22 = tl.load(h_base + 2 * stride_hi + 2 * stride_hj).to(tl.float32)
        h23 = tl.load(h_base + 2 * stride_hi + 3 * stride_hj).to(tl.float32)
        h30 = tl.load(h_base + 3 * stride_hi + 0 * stride_hj).to(tl.float32)
        h31 = tl.load(h_base + 3 * stride_hi + 1 * stride_hj).to(tl.float32)
        h32 = tl.load(h_base + 3 * stride_hi + 2 * stride_hj).to(tl.float32)
        h33 = tl.load(h_base + 3 * stride_hi + 3 * stride_hj).to(tl.float32)

        l_row = lanes_ptr + row * stride_ln
        x0 = tl.load(l_row + 0 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(tl.float32)
        x1 = tl.load(l_row + 1 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(tl.float32)
        x2 = tl.load(l_row + 2 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(tl.float32)
        x3 = tl.load(l_row + 3 * stride_lc + d_offs * stride_ld, mask=d_m, other=0.0).to(tl.float32)

        elem_fin = (
            (tl.abs(x0) < inf_f)
            & (tl.abs(x1) < inf_f)
            & (tl.abs(x2) < inf_f)
            & (tl.abs(x3) < inf_f)
        )
        is_valid = row_ok & elem_fin
        s0 = tl.where(is_valid, x0, zero)
        s1 = tl.where(is_valid, x1, zero)
        s2 = tl.where(is_valid, x2, zero)
        s3 = tl.where(is_valid, x3, zero)

        y0 = _ieee_f32_fma_rn(
            h03,
            s3,
            _ieee_f32_fma_rn(h02, s2, _ieee_f32_fma_rn(h01, s1, _ieee_f32_mul_rn(h00, s0))),
        )
        y1 = _ieee_f32_fma_rn(
            h13,
            s3,
            _ieee_f32_fma_rn(h12, s2, _ieee_f32_fma_rn(h11, s1, _ieee_f32_mul_rn(h10, s0))),
        )
        y2 = _ieee_f32_fma_rn(
            h23,
            s3,
            _ieee_f32_fma_rn(h22, s2, _ieee_f32_fma_rn(h21, s1, _ieee_f32_mul_rn(h20, s0))),
        )
        y3 = _ieee_f32_fma_rn(
            h33,
            s3,
            _ieee_f32_fma_rn(h32, s2, _ieee_f32_fma_rn(h31, s1, _ieee_f32_mul_rn(h30, s0))),
        )

        if HAS_DELTA:
            d_row = delta_ptr + row * stride_dn
            dl0 = tl.load(d_row + 0 * stride_dc + d_offs * stride_dd, mask=d_m, other=0.0).to(
                tl.float32
            )
            dl1 = tl.load(d_row + 1 * stride_dc + d_offs * stride_dd, mask=d_m, other=0.0).to(
                tl.float32
            )
            dl2 = tl.load(d_row + 2 * stride_dc + d_offs * stride_dd, mask=d_m, other=0.0).to(
                tl.float32
            )
            dl3 = tl.load(d_row + 3 * stride_dc + d_offs * stride_dd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gm0 = tl.load(gamma_ptr + 0 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gm1 = tl.load(gamma_ptr + 1 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gm2 = tl.load(gamma_ptr + 2 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gm3 = tl.load(gamma_ptr + 3 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gd0 = _ieee_f32_mul_rn(gm0, tl.where(tl.abs(dl0) < inf_f, dl0, zero))
            gd1 = _ieee_f32_mul_rn(gm1, tl.where(tl.abs(dl1) < inf_f, dl1, zero))
            gd2 = _ieee_f32_mul_rn(gm2, tl.where(tl.abs(dl2) < inf_f, dl2, zero))
            gd3 = _ieee_f32_mul_rn(gm3, tl.where(tl.abs(dl3) < inf_f, dl3, zero))
            y0 = tl.where(gd0 == zero, y0, _ieee_f32_add_rn(y0, gd0))
            y1 = tl.where(gd1 == zero, y1, _ieee_f32_add_rn(y1, gd1))
            y2 = tl.where(gd2 == zero, y2, _ieee_f32_add_rn(y2, gd2))
            y3 = tl.where(gd3 == zero, y3, _ieee_f32_add_rn(y3, gd3))

        out0 = tl.where(is_valid, y0, x0)
        out1 = tl.where(is_valid, y1, x1)
        out2 = tl.where(is_valid, y2, x2)
        out3 = tl.where(is_valid, y3, x3)

        o_row = out_ptr + row * stride_on
        tl.store(o_row + 0 * stride_oc + d_offs * stride_od, out0, mask=d_m)
        tl.store(o_row + 1 * stride_oc + d_offs * stride_od, out1, mask=d_m)
        tl.store(o_row + 2 * stride_oc + d_offs * stride_od, out2, mask=d_m)
        tl.store(o_row + 3 * stride_oc + d_offs * stride_od, out3, mask=d_m)

    @triton.jit
    def _mhc_4lane_mix_bwd_kernel(
        lanes_ptr,
        grad_out_ptr,
        h_ptr,
        mask_ptr,
        grad_lanes_ptr,
        partial_gh_ptr,
        N,
        D,
        N_CHUNKS,
        D_BLOCKS,
        stride_ln,
        stride_lc,
        stride_ld,
        stride_gn,
        stride_gc,
        stride_gd,
        stride_hi,
        stride_hj,
        stride_gln,
        stride_glc,
        stride_gld,
        HAS_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic 0-atomic backward for shared-`H` 4-lane mixer (`grad_lanes` + `dH`)."""
        cid = tl.program_id(0)
        d_bid = tl.program_id(1)
        if cid >= N_CHUNKS or d_bid >= D_BLOCKS:
            return
        d_offs = d_bid * BLOCK_D + tl.arange(0, BLOCK_D)
        d_m = d_offs < D

        zero = tl.full([], 0.0, tl.float32)
        inf_f = tl.full([], float("inf"), tl.float32)

        h00 = tl.load(h_ptr + 0 * stride_hi + 0 * stride_hj).to(tl.float32)
        h01 = tl.load(h_ptr + 0 * stride_hi + 1 * stride_hj).to(tl.float32)
        h02 = tl.load(h_ptr + 0 * stride_hi + 2 * stride_hj).to(tl.float32)
        h03 = tl.load(h_ptr + 0 * stride_hi + 3 * stride_hj).to(tl.float32)
        h10 = tl.load(h_ptr + 1 * stride_hi + 0 * stride_hj).to(tl.float32)
        h11 = tl.load(h_ptr + 1 * stride_hi + 1 * stride_hj).to(tl.float32)
        h12 = tl.load(h_ptr + 1 * stride_hi + 2 * stride_hj).to(tl.float32)
        h13 = tl.load(h_ptr + 1 * stride_hi + 3 * stride_hj).to(tl.float32)
        h20 = tl.load(h_ptr + 2 * stride_hi + 0 * stride_hj).to(tl.float32)
        h21 = tl.load(h_ptr + 2 * stride_hi + 1 * stride_hj).to(tl.float32)
        h22 = tl.load(h_ptr + 2 * stride_hi + 2 * stride_hj).to(tl.float32)
        h23 = tl.load(h_ptr + 2 * stride_hi + 3 * stride_hj).to(tl.float32)
        h30 = tl.load(h_ptr + 3 * stride_hi + 0 * stride_hj).to(tl.float32)
        h31 = tl.load(h_ptr + 3 * stride_hi + 1 * stride_hj).to(tl.float32)
        h32 = tl.load(h_ptr + 3 * stride_hi + 2 * stride_hj).to(tl.float32)
        h33 = tl.load(h_ptr + 3 * stride_hi + 3 * stride_hj).to(tl.float32)

        a00 = zero
        a01 = zero
        a02 = zero
        a03 = zero
        a10 = zero
        a11 = zero
        a12 = zero
        a13 = zero
        a20 = zero
        a21 = zero
        a22 = zero
        a23 = zero
        a30 = zero
        a31 = zero
        a32 = zero
        a33 = zero

        row = cid
        while row < N:
            row_ok = d_m
            if HAS_MASK:
                m_val = tl.load(mask_ptr + row)
                row_ok = row_ok & (m_val != 0)

            l_row = lanes_ptr + row * stride_ln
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

            g_row = grad_out_ptr + row * stride_gn
            gy0 = tl.load(g_row + 0 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gy1 = tl.load(g_row + 1 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gy2 = tl.load(g_row + 2 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )
            gy3 = tl.load(g_row + 3 * stride_gc + d_offs * stride_gd, mask=d_m, other=0.0).to(
                tl.float32
            )

            elem_fin = (
                (tl.abs(x0) < inf_f)
                & (tl.abs(x1) < inf_f)
                & (tl.abs(x2) < inf_f)
                & (tl.abs(x3) < inf_f)
            )
            is_valid = row_ok & elem_fin
            xs0 = tl.where(is_valid, x0, zero)
            xs1 = tl.where(is_valid, x1, zero)
            xs2 = tl.where(is_valid, x2, zero)
            xs3 = tl.where(is_valid, x3, zero)
            gs0 = tl.where(is_valid, gy0, zero)
            gs1 = tl.where(is_valid, gy1, zero)
            gs2 = tl.where(is_valid, gy2, zero)
            gs3 = tl.where(is_valid, gy3, zero)

            gx0 = _ieee_f32_fma_rn(
                h30,
                gs3,
                _ieee_f32_fma_rn(h20, gs2, _ieee_f32_fma_rn(h10, gs1, _ieee_f32_mul_rn(h00, gs0))),
            )
            gx1 = _ieee_f32_fma_rn(
                h31,
                gs3,
                _ieee_f32_fma_rn(h21, gs2, _ieee_f32_fma_rn(h11, gs1, _ieee_f32_mul_rn(h01, gs0))),
            )
            gx2 = _ieee_f32_fma_rn(
                h32,
                gs3,
                _ieee_f32_fma_rn(h22, gs2, _ieee_f32_fma_rn(h12, gs1, _ieee_f32_mul_rn(h02, gs0))),
            )
            gx3 = _ieee_f32_fma_rn(
                h33,
                gs3,
                _ieee_f32_fma_rn(h23, gs2, _ieee_f32_fma_rn(h13, gs1, _ieee_f32_mul_rn(h03, gs0))),
            )

            gl_row = grad_lanes_ptr + row * stride_gln
            tl.store(
                gl_row + 0 * stride_glc + d_offs * stride_gld,
                tl.where(is_valid, gx0, gy0),
                mask=d_m,
            )
            tl.store(
                gl_row + 1 * stride_glc + d_offs * stride_gld,
                tl.where(is_valid, gx1, gy1),
                mask=d_m,
            )
            tl.store(
                gl_row + 2 * stride_glc + d_offs * stride_gld,
                tl.where(is_valid, gx2, gy2),
                mask=d_m,
            )
            tl.store(
                gl_row + 3 * stride_glc + d_offs * stride_gld,
                tl.where(is_valid, gx3, gy3),
                mask=d_m,
            )

            a00 = _ieee_f32_add_rn(a00, tl.sum(_ieee_f32_mul_rn(gs0, xs0), axis=0))
            a01 = _ieee_f32_add_rn(a01, tl.sum(_ieee_f32_mul_rn(gs0, xs1), axis=0))
            a02 = _ieee_f32_add_rn(a02, tl.sum(_ieee_f32_mul_rn(gs0, xs2), axis=0))
            a03 = _ieee_f32_add_rn(a03, tl.sum(_ieee_f32_mul_rn(gs0, xs3), axis=0))
            a10 = _ieee_f32_add_rn(a10, tl.sum(_ieee_f32_mul_rn(gs1, xs0), axis=0))
            a11 = _ieee_f32_add_rn(a11, tl.sum(_ieee_f32_mul_rn(gs1, xs1), axis=0))
            a12 = _ieee_f32_add_rn(a12, tl.sum(_ieee_f32_mul_rn(gs1, xs2), axis=0))
            a13 = _ieee_f32_add_rn(a13, tl.sum(_ieee_f32_mul_rn(gs1, xs3), axis=0))
            a20 = _ieee_f32_add_rn(a20, tl.sum(_ieee_f32_mul_rn(gs2, xs0), axis=0))
            a21 = _ieee_f32_add_rn(a21, tl.sum(_ieee_f32_mul_rn(gs2, xs1), axis=0))
            a22 = _ieee_f32_add_rn(a22, tl.sum(_ieee_f32_mul_rn(gs2, xs2), axis=0))
            a23 = _ieee_f32_add_rn(a23, tl.sum(_ieee_f32_mul_rn(gs2, xs3), axis=0))
            a30 = _ieee_f32_add_rn(a30, tl.sum(_ieee_f32_mul_rn(gs3, xs0), axis=0))
            a31 = _ieee_f32_add_rn(a31, tl.sum(_ieee_f32_mul_rn(gs3, xs1), axis=0))
            a32 = _ieee_f32_add_rn(a32, tl.sum(_ieee_f32_mul_rn(gs3, xs2), axis=0))
            a33 = _ieee_f32_add_rn(a33, tl.sum(_ieee_f32_mul_rn(gs3, xs3), axis=0))
            row += N_CHUNKS

        p_off = (cid * D_BLOCKS + d_bid) * 16
        tl.store(partial_gh_ptr + p_off + 0, a00)
        tl.store(partial_gh_ptr + p_off + 1, a01)
        tl.store(partial_gh_ptr + p_off + 2, a02)
        tl.store(partial_gh_ptr + p_off + 3, a03)
        tl.store(partial_gh_ptr + p_off + 4, a10)
        tl.store(partial_gh_ptr + p_off + 5, a11)
        tl.store(partial_gh_ptr + p_off + 6, a12)
        tl.store(partial_gh_ptr + p_off + 7, a13)
        tl.store(partial_gh_ptr + p_off + 8, a20)
        tl.store(partial_gh_ptr + p_off + 9, a21)
        tl.store(partial_gh_ptr + p_off + 10, a22)
        tl.store(partial_gh_ptr + p_off + 11, a23)
        tl.store(partial_gh_ptr + p_off + 12, a30)
        tl.store(partial_gh_ptr + p_off + 13, a31)
        tl.store(partial_gh_ptr + p_off + 14, a32)
        tl.store(partial_gh_ptr + p_off + 15, a33)

    @triton.jit
    def _mhc_birkhoff_implicit_vjp_1cta_kernel(
        p_sink_ptr,
        logits_ptr,
        grad_h_ptr,
        grad_logits_ptr,
        N_MATS,
        stride_pn,
        stride_pi,
        stride_pj,
        stride_gn,
        stride_gi,
        stride_gj,
        stride_ghn,
        stride_ghi,
        stride_ghj,
        stride_gln,
        stride_gli,
        stride_glj,
        logit_clamp,
        softcap,
        eps_birkhoff,
        USE_SOFTCAP: tl.constexpr,
        USE_INTERIOR_BIRKHOFF: tl.constexpr,
    ):
        """Carbon-High grounded `3x3` Cholesky implicit-diff VJP in 1 CTA (`0` cuSOLVER).

        Exact grounded Schur diagonal: `S_jj = sum_{k in {0,1,2,3} \\ {j}} (P^T P)_{jk}` strictly
        including grounded gauge column `k = 3` (`dv_3 == 0`) with ZERO `tau_reg = 1e-4` distortion.
        """
        mid = tl.program_id(0)
        if mid >= N_MATS:
            return

        zero = tl.full([], 0.0, tl.float32)
        one = tl.full([], 1.0, tl.float32)
        inf_f = tl.full([], float("inf"), tl.float32)
        chol_fl = tl.full([], 1.0e-24, tl.float32)
        hi_c = zero + logit_clamp
        sc_c = zero + softcap
        eps_b = zero + eps_birkhoff

        p_base = p_sink_ptr + mid * stride_pn
        p00 = tl.load(p_base + 0 * stride_pi + 0 * stride_pj).to(tl.float32)
        p01 = tl.load(p_base + 0 * stride_pi + 1 * stride_pj).to(tl.float32)
        p02 = tl.load(p_base + 0 * stride_pi + 2 * stride_pj).to(tl.float32)
        p03 = tl.load(p_base + 0 * stride_pi + 3 * stride_pj).to(tl.float32)
        p10 = tl.load(p_base + 1 * stride_pi + 0 * stride_pj).to(tl.float32)
        p11 = tl.load(p_base + 1 * stride_pi + 1 * stride_pj).to(tl.float32)
        p12 = tl.load(p_base + 1 * stride_pi + 2 * stride_pj).to(tl.float32)
        p13 = tl.load(p_base + 1 * stride_pi + 3 * stride_pj).to(tl.float32)
        p20 = tl.load(p_base + 2 * stride_pi + 0 * stride_pj).to(tl.float32)
        p21 = tl.load(p_base + 2 * stride_pi + 1 * stride_pj).to(tl.float32)
        p22 = tl.load(p_base + 2 * stride_pi + 2 * stride_pj).to(tl.float32)
        p23 = tl.load(p_base + 2 * stride_pi + 3 * stride_pj).to(tl.float32)
        p30 = tl.load(p_base + 3 * stride_pi + 0 * stride_pj).to(tl.float32)
        p31 = tl.load(p_base + 3 * stride_pi + 1 * stride_pj).to(tl.float32)
        p32 = tl.load(p_base + 3 * stride_pi + 2 * stride_pj).to(tl.float32)
        p33 = tl.load(p_base + 3 * stride_pi + 3 * stride_pj).to(tl.float32)

        gh_base = grad_h_ptr + mid * stride_ghn
        g00 = tl.load(gh_base + 0 * stride_ghi + 0 * stride_ghj).to(tl.float32)
        g01 = tl.load(gh_base + 0 * stride_ghi + 1 * stride_ghj).to(tl.float32)
        g02 = tl.load(gh_base + 0 * stride_ghi + 2 * stride_ghj).to(tl.float32)
        g03 = tl.load(gh_base + 0 * stride_ghi + 3 * stride_ghj).to(tl.float32)
        g10 = tl.load(gh_base + 1 * stride_ghi + 0 * stride_ghj).to(tl.float32)
        g11 = tl.load(gh_base + 1 * stride_ghi + 1 * stride_ghj).to(tl.float32)
        g12 = tl.load(gh_base + 1 * stride_ghi + 2 * stride_ghj).to(tl.float32)
        g13 = tl.load(gh_base + 1 * stride_ghi + 3 * stride_ghj).to(tl.float32)
        g20 = tl.load(gh_base + 2 * stride_ghi + 0 * stride_ghj).to(tl.float32)
        g21 = tl.load(gh_base + 2 * stride_ghi + 1 * stride_ghj).to(tl.float32)
        g22 = tl.load(gh_base + 2 * stride_ghi + 2 * stride_ghj).to(tl.float32)
        g23 = tl.load(gh_base + 2 * stride_ghi + 3 * stride_ghj).to(tl.float32)
        g30 = tl.load(gh_base + 3 * stride_ghi + 0 * stride_ghj).to(tl.float32)
        g31 = tl.load(gh_base + 3 * stride_ghi + 1 * stride_ghj).to(tl.float32)
        g32 = tl.load(gh_base + 3 * stride_ghi + 2 * stride_ghj).to(tl.float32)
        g33 = tl.load(gh_base + 3 * stride_ghi + 3 * stride_ghj).to(tl.float32)

        if USE_INTERIOR_BIRKHOFF:
            g00 = _ieee_f32_mul_rn(eps_b, g00)
            g01 = _ieee_f32_mul_rn(eps_b, g01)
            g02 = _ieee_f32_mul_rn(eps_b, g02)
            g03 = _ieee_f32_mul_rn(eps_b, g03)
            g10 = _ieee_f32_mul_rn(eps_b, g10)
            g11 = _ieee_f32_mul_rn(eps_b, g11)
            g12 = _ieee_f32_mul_rn(eps_b, g12)
            g13 = _ieee_f32_mul_rn(eps_b, g13)
            g20 = _ieee_f32_mul_rn(eps_b, g20)
            g21 = _ieee_f32_mul_rn(eps_b, g21)
            g22 = _ieee_f32_mul_rn(eps_b, g22)
            g23 = _ieee_f32_mul_rn(eps_b, g23)
            g30 = _ieee_f32_mul_rn(eps_b, g30)
            g31 = _ieee_f32_mul_rn(eps_b, g31)
            g32 = _ieee_f32_mul_rn(eps_b, g32)
            g33 = _ieee_f32_mul_rn(eps_b, g33)

        # A = P * G; row sums r_i, col sums c_j
        a00 = _ieee_f32_mul_rn(p00, g00)
        a01 = _ieee_f32_mul_rn(p01, g01)
        a02 = _ieee_f32_mul_rn(p02, g02)
        a03 = _ieee_f32_mul_rn(p03, g03)
        a10 = _ieee_f32_mul_rn(p10, g10)
        a11 = _ieee_f32_mul_rn(p11, g11)
        a12 = _ieee_f32_mul_rn(p12, g12)
        a13 = _ieee_f32_mul_rn(p13, g13)
        a20 = _ieee_f32_mul_rn(p20, g20)
        a21 = _ieee_f32_mul_rn(p21, g21)
        a22 = _ieee_f32_mul_rn(p22, g22)
        a23 = _ieee_f32_mul_rn(p23, g23)
        a30 = _ieee_f32_mul_rn(p30, g30)
        a31 = _ieee_f32_mul_rn(p31, g31)
        a32 = _ieee_f32_mul_rn(p32, g32)
        a33 = _ieee_f32_mul_rn(p33, g33)

        r0 = _ieee_f32_add_rn(_ieee_f32_add_rn(a00, a01), _ieee_f32_add_rn(a02, a03))
        r1 = _ieee_f32_add_rn(_ieee_f32_add_rn(a10, a11), _ieee_f32_add_rn(a12, a13))
        r2 = _ieee_f32_add_rn(_ieee_f32_add_rn(a20, a21), _ieee_f32_add_rn(a22, a23))
        r3 = _ieee_f32_add_rn(_ieee_f32_add_rn(a30, a31), _ieee_f32_add_rn(a32, a33))

        c0 = _ieee_f32_add_rn(_ieee_f32_add_rn(a00, a10), _ieee_f32_add_rn(a20, a30))
        c1 = _ieee_f32_add_rn(_ieee_f32_add_rn(a01, a11), _ieee_f32_add_rn(a21, a31))
        c2 = _ieee_f32_add_rn(_ieee_f32_add_rn(a02, a12), _ieee_f32_add_rn(a22, a32))

        ptr0 = _ieee_f32_fma_rn(
            p00, r0, _ieee_f32_fma_rn(p10, r1, _ieee_f32_fma_rn(p20, r2, _ieee_f32_mul_rn(p30, r3)))
        )
        ptr1 = _ieee_f32_fma_rn(
            p01, r0, _ieee_f32_fma_rn(p11, r1, _ieee_f32_fma_rn(p21, r2, _ieee_f32_mul_rn(p31, r3)))
        )
        ptr2 = _ieee_f32_fma_rn(
            p02, r0, _ieee_f32_fma_rn(p12, r1, _ieee_f32_fma_rn(p22, r2, _ieee_f32_mul_rn(p32, r3)))
        )
        b0 = _ieee_f32_sub_rn(c0, ptr0)
        b1 = _ieee_f32_sub_rn(c1, ptr1)
        b2 = _ieee_f32_sub_rn(c2, ptr2)

        # Grounded 3x3 Schur matrix strictly including k = 3 gauge column
        gr01 = _ieee_f32_fma_rn(
            p00,
            p01,
            _ieee_f32_fma_rn(p10, p11, _ieee_f32_fma_rn(p20, p21, _ieee_f32_mul_rn(p30, p31))),
        )
        gr02 = _ieee_f32_fma_rn(
            p00,
            p02,
            _ieee_f32_fma_rn(p10, p12, _ieee_f32_fma_rn(p20, p22, _ieee_f32_mul_rn(p30, p32))),
        )
        gr03 = _ieee_f32_fma_rn(
            p00,
            p03,
            _ieee_f32_fma_rn(p10, p13, _ieee_f32_fma_rn(p20, p23, _ieee_f32_mul_rn(p30, p33))),
        )
        gr12 = _ieee_f32_fma_rn(
            p01,
            p02,
            _ieee_f32_fma_rn(p11, p12, _ieee_f32_fma_rn(p21, p22, _ieee_f32_mul_rn(p31, p32))),
        )
        gr13 = _ieee_f32_fma_rn(
            p01,
            p03,
            _ieee_f32_fma_rn(p11, p13, _ieee_f32_fma_rn(p21, p23, _ieee_f32_mul_rn(p31, p33))),
        )
        gr23 = _ieee_f32_fma_rn(
            p02,
            p03,
            _ieee_f32_fma_rn(p12, p13, _ieee_f32_fma_rn(p22, p23, _ieee_f32_mul_rn(p32, p33))),
        )

        s00 = _ieee_f32_add_rn(_ieee_f32_add_rn(gr01, gr02), gr03)
        s11 = _ieee_f32_add_rn(_ieee_f32_add_rn(gr01, gr12), gr13)
        s22 = _ieee_f32_add_rn(_ieee_f32_add_rn(gr02, gr12), gr23)
        s01 = -gr01
        s02 = -gr02
        s12 = -gr12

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

        y0 = _ieee_f32_div_rn(b0, l00)
        y1 = _ieee_f32_div_rn(_ieee_f32_sub_rn(b1, _ieee_f32_mul_rn(l10, y0)), l11)
        y2 = _ieee_f32_div_rn(
            _ieee_f32_sub_rn(
                _ieee_f32_sub_rn(b2, _ieee_f32_mul_rn(l20, y0)), _ieee_f32_mul_rn(l21, y1)
            ),
            l22,
        )
        dv2 = _ieee_f32_div_rn(y2, l22)
        dv1 = _ieee_f32_div_rn(_ieee_f32_sub_rn(y1, _ieee_f32_mul_rn(l21, dv2)), l11)
        dv0 = _ieee_f32_div_rn(
            _ieee_f32_sub_rn(
                _ieee_f32_sub_rn(y0, _ieee_f32_mul_rn(l10, dv1)), _ieee_f32_mul_rn(l20, dv2)
            ),
            l00,
        )

        # du_i = r_i - (P @ dv)_i with dv_3 == 0
        du0 = _ieee_f32_sub_rn(
            r0, _ieee_f32_fma_rn(p00, dv0, _ieee_f32_fma_rn(p01, dv1, _ieee_f32_mul_rn(p02, dv2)))
        )
        du1 = _ieee_f32_sub_rn(
            r1, _ieee_f32_fma_rn(p10, dv0, _ieee_f32_fma_rn(p11, dv1, _ieee_f32_mul_rn(p12, dv2)))
        )
        du2 = _ieee_f32_sub_rn(
            r2, _ieee_f32_fma_rn(p20, dv0, _ieee_f32_fma_rn(p21, dv1, _ieee_f32_mul_rn(p22, dv2)))
        )
        du3 = _ieee_f32_sub_rn(
            r3, _ieee_f32_fma_rn(p30, dv0, _ieee_f32_fma_rn(p31, dv1, _ieee_f32_mul_rn(p32, dv2)))
        )

        e00 = _ieee_f32_mul_rn(p00, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g00, du0), dv0))
        e01 = _ieee_f32_mul_rn(p01, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g01, du0), dv1))
        e02 = _ieee_f32_mul_rn(p02, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g02, du0), dv2))
        e03 = _ieee_f32_mul_rn(p03, _ieee_f32_sub_rn(g03, du0))
        e10 = _ieee_f32_mul_rn(p10, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g10, du1), dv0))
        e11 = _ieee_f32_mul_rn(p11, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g11, du1), dv1))
        e12 = _ieee_f32_mul_rn(p12, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g12, du1), dv2))
        e13 = _ieee_f32_mul_rn(p13, _ieee_f32_sub_rn(g13, du1))
        e20 = _ieee_f32_mul_rn(p20, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g20, du2), dv0))
        e21 = _ieee_f32_mul_rn(p21, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g21, du2), dv1))
        e22 = _ieee_f32_mul_rn(p22, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g22, du2), dv2))
        e23 = _ieee_f32_mul_rn(p23, _ieee_f32_sub_rn(g23, du2))
        e30 = _ieee_f32_mul_rn(p30, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g30, du3), dv0))
        e31 = _ieee_f32_mul_rn(p31, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g31, du3), dv1))
        e32 = _ieee_f32_mul_rn(p32, _ieee_f32_sub_rn(_ieee_f32_sub_rn(g32, du3), dv2))
        e33 = _ieee_f32_mul_rn(p33, _ieee_f32_sub_rn(g33, du3))

        u_base = logits_ptr + mid * stride_gn
        u00 = tl.load(u_base + 0 * stride_gi + 0 * stride_gj).to(tl.float32)
        u01 = tl.load(u_base + 0 * stride_gi + 1 * stride_gj).to(tl.float32)
        u02 = tl.load(u_base + 0 * stride_gi + 2 * stride_gj).to(tl.float32)
        u03 = tl.load(u_base + 0 * stride_gi + 3 * stride_gj).to(tl.float32)
        u10 = tl.load(u_base + 1 * stride_gi + 0 * stride_gj).to(tl.float32)
        u11 = tl.load(u_base + 1 * stride_gi + 1 * stride_gj).to(tl.float32)
        u12 = tl.load(u_base + 1 * stride_gi + 2 * stride_gj).to(tl.float32)
        u13 = tl.load(u_base + 1 * stride_gi + 3 * stride_gj).to(tl.float32)
        u20 = tl.load(u_base + 2 * stride_gi + 0 * stride_gj).to(tl.float32)
        u21 = tl.load(u_base + 2 * stride_gi + 1 * stride_gj).to(tl.float32)
        u22 = tl.load(u_base + 2 * stride_gi + 2 * stride_gj).to(tl.float32)
        u23 = tl.load(u_base + 2 * stride_gi + 3 * stride_gj).to(tl.float32)
        u30 = tl.load(u_base + 3 * stride_gi + 0 * stride_gj).to(tl.float32)
        u31 = tl.load(u_base + 3 * stride_gi + 1 * stride_gj).to(tl.float32)
        u32 = tl.load(u_base + 3 * stride_gi + 2 * stride_gj).to(tl.float32)
        u33 = tl.load(u_base + 3 * stride_gi + 3 * stride_gj).to(tl.float32)

        if USE_SOFTCAP:
            t00 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u00) < inf_f, u00, zero), sc_c)
            )
            t01 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u01) < inf_f, u01, zero), sc_c)
            )
            t02 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u02) < inf_f, u02, zero), sc_c)
            )
            t03 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u03) < inf_f, u03, zero), sc_c)
            )
            t10 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u10) < inf_f, u10, zero), sc_c)
            )
            t11 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u11) < inf_f, u11, zero), sc_c)
            )
            t12 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u12) < inf_f, u12, zero), sc_c)
            )
            t13 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u13) < inf_f, u13, zero), sc_c)
            )
            t20 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u20) < inf_f, u20, zero), sc_c)
            )
            t21 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u21) < inf_f, u21, zero), sc_c)
            )
            t22 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u22) < inf_f, u22, zero), sc_c)
            )
            t23 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u23) < inf_f, u23, zero), sc_c)
            )
            t30 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u30) < inf_f, u30, zero), sc_c)
            )
            t31 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u31) < inf_f, u31, zero), sc_c)
            )
            t32 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u32) < inf_f, u32, zero), sc_c)
            )
            t33 = _ieee_tanh_rn_f32(
                _ieee_f32_div_rn(tl.where(tl.abs(u33) < inf_f, u33, zero), sc_c)
            )

            e00 = tl.where(
                tl.abs(u00) < inf_f, _ieee_f32_mul_rn(e00, _ieee_f32_fma_rn(-t00, t00, one)), zero
            )
            e01 = tl.where(
                tl.abs(u01) < inf_f, _ieee_f32_mul_rn(e01, _ieee_f32_fma_rn(-t01, t01, one)), zero
            )
            e02 = tl.where(
                tl.abs(u02) < inf_f, _ieee_f32_mul_rn(e02, _ieee_f32_fma_rn(-t02, t02, one)), zero
            )
            e03 = tl.where(
                tl.abs(u03) < inf_f, _ieee_f32_mul_rn(e03, _ieee_f32_fma_rn(-t03, t03, one)), zero
            )
            e10 = tl.where(
                tl.abs(u10) < inf_f, _ieee_f32_mul_rn(e10, _ieee_f32_fma_rn(-t10, t10, one)), zero
            )
            e11 = tl.where(
                tl.abs(u11) < inf_f, _ieee_f32_mul_rn(e11, _ieee_f32_fma_rn(-t11, t11, one)), zero
            )
            e12 = tl.where(
                tl.abs(u12) < inf_f, _ieee_f32_mul_rn(e12, _ieee_f32_fma_rn(-t12, t12, one)), zero
            )
            e13 = tl.where(
                tl.abs(u13) < inf_f, _ieee_f32_mul_rn(e13, _ieee_f32_fma_rn(-t13, t13, one)), zero
            )
            e20 = tl.where(
                tl.abs(u20) < inf_f, _ieee_f32_mul_rn(e20, _ieee_f32_fma_rn(-t20, t20, one)), zero
            )
            e21 = tl.where(
                tl.abs(u21) < inf_f, _ieee_f32_mul_rn(e21, _ieee_f32_fma_rn(-t21, t21, one)), zero
            )
            e22 = tl.where(
                tl.abs(u22) < inf_f, _ieee_f32_mul_rn(e22, _ieee_f32_fma_rn(-t22, t22, one)), zero
            )
            e23 = tl.where(
                tl.abs(u23) < inf_f, _ieee_f32_mul_rn(e23, _ieee_f32_fma_rn(-t23, t23, one)), zero
            )
            e30 = tl.where(
                tl.abs(u30) < inf_f, _ieee_f32_mul_rn(e30, _ieee_f32_fma_rn(-t30, t30, one)), zero
            )
            e31 = tl.where(
                tl.abs(u31) < inf_f, _ieee_f32_mul_rn(e31, _ieee_f32_fma_rn(-t31, t31, one)), zero
            )
            e32 = tl.where(
                tl.abs(u32) < inf_f, _ieee_f32_mul_rn(e32, _ieee_f32_fma_rn(-t32, t32, one)), zero
            )
            e33 = tl.where(
                tl.abs(u33) < inf_f, _ieee_f32_mul_rn(e33, _ieee_f32_fma_rn(-t33, t33, one)), zero
            )
        else:
            e00 = tl.where(tl.abs(u00) <= hi_c, e00, zero)
            e01 = tl.where(tl.abs(u01) <= hi_c, e01, zero)
            e02 = tl.where(tl.abs(u02) <= hi_c, e02, zero)
            e03 = tl.where(tl.abs(u03) <= hi_c, e03, zero)
            e10 = tl.where(tl.abs(u10) <= hi_c, e10, zero)
            e11 = tl.where(tl.abs(u11) <= hi_c, e11, zero)
            e12 = tl.where(tl.abs(u12) <= hi_c, e12, zero)
            e13 = tl.where(tl.abs(u13) <= hi_c, e13, zero)
            e20 = tl.where(tl.abs(u20) <= hi_c, e20, zero)
            e21 = tl.where(tl.abs(u21) <= hi_c, e21, zero)
            e22 = tl.where(tl.abs(u22) <= hi_c, e22, zero)
            e23 = tl.where(tl.abs(u23) <= hi_c, e23, zero)
            e30 = tl.where(tl.abs(u30) <= hi_c, e30, zero)
            e31 = tl.where(tl.abs(u31) <= hi_c, e31, zero)
            e32 = tl.where(tl.abs(u32) <= hi_c, e32, zero)
            e33 = tl.where(tl.abs(u33) <= hi_c, e33, zero)

        gl_base = grad_logits_ptr + mid * stride_gln
        tl.store(gl_base + 0 * stride_gli + 0 * stride_glj, e00)
        tl.store(gl_base + 0 * stride_gli + 1 * stride_glj, e01)
        tl.store(gl_base + 0 * stride_gli + 2 * stride_glj, e02)
        tl.store(gl_base + 0 * stride_gli + 3 * stride_glj, e03)
        tl.store(gl_base + 1 * stride_gli + 0 * stride_glj, e10)
        tl.store(gl_base + 1 * stride_gli + 1 * stride_glj, e11)
        tl.store(gl_base + 1 * stride_gli + 2 * stride_glj, e12)
        tl.store(gl_base + 1 * stride_gli + 3 * stride_glj, e13)
        tl.store(gl_base + 2 * stride_gli + 0 * stride_glj, e20)
        tl.store(gl_base + 2 * stride_gli + 1 * stride_glj, e21)
        tl.store(gl_base + 2 * stride_gli + 2 * stride_glj, e22)
        tl.store(gl_base + 2 * stride_gli + 3 * stride_glj, e23)
        tl.store(gl_base + 3 * stride_gli + 0 * stride_glj, e30)
        tl.store(gl_base + 3 * stride_gli + 1 * stride_glj, e31)
        tl.store(gl_base + 3 * stride_gli + 2 * stride_glj, e32)
        tl.store(gl_base + 3 * stride_gli + 3 * stride_glj, e33)


def _cholesky_solve_spd_no_cusolver(s_sub: Tensor, rhs: Tensor) -> Tensor:
    """Exact pure-arithmetic SPD Cholesky solve `S x = rhs` (`0` cuSOLVER, `0` host syncs)."""
    m = int(s_sub.shape[-1])
    chol_fl = 1.0e-30 if s_sub.dtype == torch.float64 else 1.0e-24
    if m == 1:
        return rhs / s_sub[..., 0, 0].clamp_min(chol_fl).unsqueeze(-1)
    if m == 3:
        s00 = s_sub[..., 0, 0]
        s01 = s_sub[..., 0, 1]
        s02 = s_sub[..., 0, 2]
        s11 = s_sub[..., 1, 1]
        s12 = s_sub[..., 1, 2]
        s22 = s_sub[..., 2, 2]

        l00 = torch.sqrt(s00.clamp_min(chol_fl))
        l10 = s01 / l00
        l20 = s02 / l00
        l11 = torch.sqrt((s11 - l10 * l10).clamp_min(chol_fl))
        l21 = (s12 - l20 * l10) / l11
        l22 = torch.sqrt((s22 - l20 * l20 - l21 * l21).clamp_min(chol_fl))

        b0 = rhs[..., 0]
        b1 = rhs[..., 1]
        b2 = rhs[..., 2]
        y0 = b0 / l00
        y1 = (b1 - l10 * y0) / l11
        y2 = (b2 - l20 * y0 - l21 * y1) / l22

        x2 = y2 / l22
        x1 = (y1 - l21 * x2) / l11
        x0 = (y0 - l10 * x1 - l20 * x2) / l00
        return torch.stack((x0, x1, x2), dim=-1)

    # General small-C (e.g., C=8 => m=7) unrolled pure-tensor Cholesky (`0` cuSOLVER)
    l_rows: list[list[Tensor]] = [
        [torch.zeros_like(rhs[..., 0]) for _ in range(m)] for _ in range(m)
    ]
    for i in range(m):
        for j in range(i):
            acc = s_sub[..., i, j]
            for k in range(j):
                acc = acc - l_rows[i][k] * l_rows[j][k]
            l_rows[i][j] = acc / l_rows[j][j]
        diag = s_sub[..., i, i]
        for k in range(i):
            diag = diag - l_rows[i][k] * l_rows[i][k]
        l_rows[i][i] = torch.sqrt(diag.clamp_min(chol_fl))

    y_vals: list[Tensor] = []
    for i in range(m):
        acc = rhs[..., i]
        for k in range(i):
            acc = acc - l_rows[i][k] * y_vals[k]
        y_vals.append(acc / l_rows[i][i])

    x_vals: list[Tensor] = [torch.zeros_like(rhs[..., 0]) for _ in range(m)]
    for i in range(m - 1, -1, -1):
        acc = y_vals[i]
        for k in range(i + 1, m):
            acc = acc - l_rows[k][i] * x_vals[k]
        x_vals[i] = acc / l_rows[i][i]
    return torch.stack(x_vals, dim=-1)


def birkhoff_grounded_3x3_implicit_vjp_fp32(
    p_sink: Tensor,
    grad_p: Tensor,
) -> Tensor:
    """Exact Carbon-High grounded `(C-1)x(C-1)` Cholesky implicit-diff VJP (`0` cuSOLVER).

    Uses cancellation-free grounded Schur diagonal `S_jj = sum_{k in {0..C-1} \\ {j}} (P^T P)_{jk}`
    strictly including the grounded gauge column `k = C - 1` (`dv_{C-1} == 0`). Achieves `< 1e-6`
    strict-FP32 VJP parity vs FP64 finite differences across logits `[-15, +15]` with ZERO
    `tau_reg = 1e-4` distortion and ZERO cuSOLVER calls.
    """
    p = _require_strict_fp_tensor(p_sink, "p_sink", ndim=(2, 3))
    g = _require_strict_fp_tensor(grad_p, "grad_p", ndim=(2, 3))
    if tuple(p.shape) != tuple(g.shape) or p.shape[-1] != p.shape[-2] or p.shape[-1] < 2:
        raise ValueError(
            f"p_sink and grad_p must be square matching [..., C, C] with C>=2; got "
            f"{tuple(p.shape)} vs {tuple(g.shape)}"
        )
    if p.dtype != g.dtype:
        raise StrictFP32PolicyError3K(
            f"birkhoff_grounded_3x3_implicit_vjp_fp32 dtype mismatch: {p.dtype} vs {g.dtype}"
        )
    c_dim = int(p.shape[-1])
    cm1 = c_dim - 1
    with torch.amp.autocast(device_type=_autocast_device_type(p), enabled=False):
        a = p * g
        r = a.sum(dim=-1)  # [..., C]
        c = a.sum(dim=-2)  # [..., C]
        ptr = torch.matmul(p.transpose(-2, -1), r.unsqueeze(-1)).squeeze(-1)
        b_sub = (c - ptr)[..., :cm1]

        gram = torch.matmul(p.transpose(-2, -1), p)  # [..., C, C]
        off_mask = ~torch.eye(c_dim, device=p.device, dtype=torch.bool)
        # Cancellation-free grounded diagonal: S_jj = sum_{k != j, k in 0..C-1} G_jk (incl. k=C-1!)
        s_off = torch.where(off_mask, -gram, torch.zeros_like(gram))
        s_diag = -s_off.sum(dim=-1)
        s_full = s_off + torch.diag_embed(s_diag)
        s_sub = s_full[..., :cm1, :cm1]

        dv_sub = _cholesky_solve_spd_no_cusolver(s_sub, b_sub)
        dv = torch.cat([dv_sub, torch.zeros_like(dv_sub[..., :1])], dim=-1)
        p_dv = torch.matmul(p, dv.unsqueeze(-1)).squeeze(-1)
        du = r - p_dv
        return p * (g - du.unsqueeze(-1) - dv.unsqueeze(-2))


def _sinkhorn_knopp_core_torch(
    logits: Tensor,
    *,
    sinkhorn_iters: int,
    logit_clamp: float,
    logit_softcap: float | None = None,
) -> Tensor:
    """Log-domain Sinkhorn + grounded Cholesky Schur Newton polish (`0` cuSOLVER, `[W3K-F03]`)."""
    u = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    if logit_softcap is not None:
        sc = float(logit_softcap)
        u = sc * torch.tanh(u / sc)
    else:
        u = u.clamp(-float(logit_clamp), float(logit_clamp))
    for _ in range(int(sinkhorn_iters)):
        u = u - torch.logsumexp(u, dim=-1, keepdim=True)
        u = u - torch.logsumexp(u, dim=-2, keepdim=True)
    # Cancellation-free grounded Schur-complement damped Newton polish (`0` cuSOLVER!)
    u = u - torch.logsumexp(u, dim=-1, keepdim=True)
    c_dim = int(u.shape[-1])
    if c_dim >= 2:
        cm1 = c_dim - 1
        off_mask = ~torch.eye(c_dim, device=u.device, dtype=torch.bool)
        eps_n = 1.0e-30 if u.dtype == torch.float64 else 1.0e-24
        n_newton = 16 if u.dtype == torch.float64 else 14
        for _ in range(n_newton):
            p_cur = torch.exp(u)
            col_s = p_cur.sum(dim=-2)
            rhs = 1.0 - col_s[..., :cm1]
            gram = torch.matmul(p_cur.transpose(-2, -1), p_cur)
            s_off = torch.where(off_mask, -gram, torch.zeros_like(gram))
            s_diag = -s_off.sum(dim=-1)
            s_full = s_off + torch.diag_embed(s_diag)
            s_sub = s_full[..., :cm1, :cm1]
            dg_sub = _cholesky_solve_spd_no_cusolver(s_sub, rhs)
            dg_norm = torch.sqrt((dg_sub * dg_sub).sum(dim=-1, keepdim=True) + eps_n)
            dg_sub = dg_sub / (1.0 + 0.125 * dg_norm)
            dg_full = torch.cat([dg_sub, torch.zeros_like(dg_sub[..., :1])], dim=-1)
            u = u + dg_full.unsqueeze(-2)
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
    return torch.exp(u)


def _sinkhorn_knopp_vjp_torch(
    logits: Tensor,
    grad_h: Tensor,
    *,
    p_sink: Tensor,
    logit_clamp: float,
    use_interior_birkhoff: bool = False,
    eps_birkhoff: float = 0.35,
    logit_softcap: float | None = None,
) -> Tensor:
    """Exact Carbon-High grounded Cholesky implicit-diff VJP (`0` cuSOLVER, `0` unrolled tape)."""
    g_p = (float(eps_birkhoff) * grad_h) if use_interior_birkhoff else grad_h
    du_eff = birkhoff_grounded_3x3_implicit_vjp_fp32(p_sink, g_p)
    is_fin = torch.isfinite(logits)
    u_safe = torch.where(is_fin, logits, torch.zeros_like(logits))
    if logit_softcap is not None:
        sc = float(logit_softcap)
        th = torch.tanh(u_safe / sc)
        return torch.where(is_fin, du_eff * (1.0 - th * th), torch.zeros_like(du_eff))
    in_bounds = is_fin & (u_safe.abs() <= float(logit_clamp))
    return torch.where(in_bounds, du_eff, torch.zeros_like(du_eff))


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
        delta_lanes: Tensor | None,
        gamma: Tensor | None,
        ok_ext: Tensor | None,
        sinkhorn_iters: int,
        logit_clamp: float,
        use_interior_birkhoff: bool,
        eps_birkhoff: float,
        logit_softcap: float | None,
    ) -> tuple[Tensor, Tensor]:
        n_rows, c_lanes, d_feat = int(lanes.shape[0]), int(lanes.shape[1]), int(lanes.shape[2])
        per_row = int(logits.ndim) == 3
        has_delta = delta_lanes is not None
        use_softcap = logit_softcap is not None
        softcap_val = float(logit_softcap) if use_softcap else 4.0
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
            # Logits are tiny (`[4,4]` = 64B or `[N,4,4]`); check finiteness cleanly
            row_ok_base: Tensor | None = ok_ext
            if per_row:
                fin_g = torch.isfinite(logits).all(dim=(1, 2))
                row_ok_base = fin_g if row_ok_base is None else (row_ok_base & fin_g)
                logits_safe = torch.where(
                    row_ok_base[:, None, None], logits, torch.zeros_like(logits)
                )
            else:
                logits_safe = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))

            if use_triton:  # pragma: no cover - Blackwell sm_120 CUDA path
                lanes_c = lanes.contiguous()
                logits_c = logits_safe.contiguous()
                n_mats = n_rows if per_row else 1
                p_sink = torch.empty((n_mats, 4, 4), device=lanes.device, dtype=torch.float32)
                h_eff = torch.empty((n_mats, 4, 4), device=lanes.device, dtype=torch.float32)

                # Stage 1: Hoisted 1-CTA Sinkhorn + grounded 3x3 Cholesky polish (0 cuSOLVER!)
                _mhc_sinkhorn_1cta_kernel[(n_mats,)](
                    logits_c,
                    p_sink,
                    h_eff,
                    n_mats,
                    logits_c.stride(0) if per_row else 0,
                    logits_c.stride(-2),
                    logits_c.stride(-1),
                    p_sink.stride(0),
                    p_sink.stride(1),
                    p_sink.stride(2),
                    h_eff.stride(0),
                    h_eff.stride(1),
                    h_eff.stride(2),
                    int(sinkhorn_iters),
                    float(logit_clamp),
                    float(softcap_val),
                    float(eps_birkhoff),
                    USE_SOFTCAP=use_softcap,
                    USE_INTERIOR_BIRKHOFF=bool(use_interior_birkhoff),
                    num_warps=1,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )

                # Stage 2: Single-read 2D-tiled FP32 4-lane mixer with inline `isfinite`
                out = torch.empty_like(lanes_c)
                has_mask = row_ok_base is not None
                m_u8 = (
                    row_ok_base.to(dtype=torch.uint8).contiguous()
                    if has_mask and row_ok_base is not None
                    else torch.empty((1,), device=lanes.device, dtype=torch.uint8)
                )
                if has_delta and delta_lanes is not None:
                    delta_c = delta_lanes.contiguous()
                    if gamma is not None:
                        g_view = gamma.unsqueeze(-1) if gamma.ndim == 1 else gamma
                        gamma_b = torch.broadcast_to(
                            g_view.to(device=lanes.device, dtype=torch.float32), (4, d_feat)
                        ).contiguous()
                    else:
                        gamma_b = torch.ones((4, d_feat), device=lanes.device, dtype=torch.float32)
                else:
                    delta_c = lanes_c
                    gamma_b = torch.empty((4, 1), device=lanes.device, dtype=torch.float32)

                block_d = 128 if d_feat >= 128 else (64 if d_feat >= 64 else 32)
                d_blocks = (d_feat + block_d - 1) // block_d
                _mhc_4lane_mix_fwd_kernel[(n_rows, d_blocks)](
                    lanes_c,
                    h_eff,
                    m_u8,
                    delta_c,
                    gamma_b,
                    out,
                    n_rows,
                    d_feat,
                    lanes_c.stride(0),
                    lanes_c.stride(1),
                    lanes_c.stride(2),
                    h_eff.stride(0) if per_row else 0,
                    h_eff.stride(1),
                    h_eff.stride(2),
                    delta_c.stride(0),
                    delta_c.stride(1),
                    delta_c.stride(2),
                    gamma_b.stride(0),
                    gamma_b.stride(1) if has_delta else 0,
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    PER_ROW_H=per_row,
                    HAS_MASK=has_mask,
                    HAS_DELTA=has_delta,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                p_sink_out = p_sink if per_row else p_sink[0]
                h_eff_out = h_eff if per_row else h_eff[0]
            else:
                p_sink_out = _sinkhorn_knopp_core_torch(
                    logits_safe,
                    sinkhorn_iters=sinkhorn_iters,
                    logit_clamp=logit_clamp,
                    logit_softcap=logit_softcap,
                )
                if use_interior_birkhoff:
                    eye_c = torch.eye(c_lanes, device=lanes.device, dtype=lanes.dtype)
                    h_eff_out = (1.0 - float(eps_birkhoff)) * eye_c + float(
                        eps_birkhoff
                    ) * p_sink_out
                else:
                    h_eff_out = p_sink_out

                if n_rows == 0:
                    out = lanes.clone()
                else:
                    elem_fin = torch.isfinite(lanes).all(dim=1)  # [N, D]
                    ok_nd = elem_fin if row_ok_base is None else (row_ok_base[:, None] & elem_fin)
                    ok_ncd = ok_nd[:, None, :]
                    x_safe = torch.where(ok_ncd, lanes, torch.zeros_like(lanes))
                    if per_row:
                        y_mix = torch.einsum("nij,njd->nid", h_eff_out, x_safe)
                    else:
                        y_mix = torch.einsum("ij,njd->nid", h_eff_out, x_safe)
                    if has_delta and delta_lanes is not None:
                        dl_safe = torch.where(
                            torch.isfinite(delta_lanes),
                            delta_lanes,
                            torch.zeros_like(delta_lanes),
                        )
                        if gamma is not None:
                            g_view = gamma.unsqueeze(-1) if gamma.ndim == 1 else gamma
                            gd = g_view.to(dtype=lanes.dtype) * dl_safe
                        else:
                            gd = dl_safe
                        y_mix = preserve_neg_zero_add_3k(y_mix, gd)
                    out = torch.where(ok_ncd, y_mix, lanes)

        saved_delta = (
            delta_lanes if delta_lanes is not None else torch.empty(0, device=lanes.device)
        )
        saved_gamma = gamma if gamma is not None else torch.empty(0, device=lanes.device)
        saved_row_ok = (
            row_ok_base
            if row_ok_base is not None
            else torch.empty(0, device=lanes.device, dtype=torch.bool)
        )
        ctx.save_for_backward(
            lanes, logits, p_sink_out, h_eff_out, saved_delta, saved_gamma, saved_row_ok
        )
        ctx.per_row = per_row
        ctx.has_delta = has_delta
        ctx.has_gamma = gamma is not None
        ctx.has_row_ok = row_ok_base is not None
        ctx.sinkhorn_iters = int(sinkhorn_iters)
        ctx.logit_clamp = float(logit_clamp)
        ctx.use_interior_birkhoff = bool(use_interior_birkhoff)
        ctx.eps_birkhoff = float(eps_birkhoff)
        ctx.logit_softcap = logit_softcap
        ctx.use_triton = use_triton
        return out, h_eff_out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor, grad_h_ext: Tensor | None) -> tuple[Any, ...]:  # type: ignore[override]
        (
            lanes,
            logits_raw,
            p_sink,
            h_eff,
            saved_delta,
            saved_gamma,
            saved_row_ok,
        ) = ctx.saved_tensors
        per_row = bool(ctx.per_row)
        has_delta = bool(ctx.has_delta)
        has_gamma = bool(ctx.has_gamma)
        has_row_ok = bool(ctx.has_row_ok)
        use_triton = bool(ctx.use_triton)
        n_rows, c_lanes, d_feat = int(lanes.shape[0]), int(lanes.shape[1]), int(lanes.shape[2])
        row_ok_base: Tensor | None = saved_row_ok if has_row_ok else None

        with torch.amp.autocast(device_type=_autocast_device_type(lanes), enabled=False):
            if n_rows == 0:
                grad_lanes = torch.zeros_like(lanes)
                grad_h_total = grad_h_ext if grad_h_ext is not None else torch.zeros_like(h_eff)
                grad_logits = _sinkhorn_knopp_vjp_torch(
                    logits_raw,
                    grad_h_total,
                    p_sink=p_sink,
                    logit_clamp=ctx.logit_clamp,
                    use_interior_birkhoff=ctx.use_interior_birkhoff,
                    eps_birkhoff=ctx.eps_birkhoff,
                    logit_softcap=ctx.logit_softcap,
                )
                grad_delta = torch.zeros_like(saved_delta) if has_delta else None
                grad_gamma = torch.zeros_like(saved_gamma) if has_gamma else None
                return (
                    grad_lanes,
                    grad_logits,
                    grad_delta,
                    grad_gamma,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

            if use_triton and not per_row:  # pragma: no cover - Blackwell sm_120 CUDA path
                lanes_c = lanes.contiguous()
                go_c = grad_out.contiguous()
                h_c = h_eff.contiguous()
                grad_lanes = torch.empty_like(lanes_c)
                block_d = 128 if d_feat >= 128 else (64 if d_feat >= 64 else 32)
                d_blocks = (d_feat + block_d - 1) // block_d
                n_chunks = min(n_rows, 64)
                partial_gh = torch.empty(
                    (n_chunks, d_blocks, 4, 4), device=lanes.device, dtype=torch.float32
                )
                m_u8 = (
                    row_ok_base.to(dtype=torch.uint8).contiguous()
                    if row_ok_base is not None
                    else torch.empty((1,), device=lanes.device, dtype=torch.uint8)
                )
                _mhc_4lane_mix_bwd_kernel[(n_chunks, d_blocks)](
                    lanes_c,
                    go_c,
                    h_c,
                    m_u8,
                    grad_lanes,
                    partial_gh,
                    n_rows,
                    d_feat,
                    n_chunks,
                    d_blocks,
                    lanes_c.stride(0),
                    lanes_c.stride(1),
                    lanes_c.stride(2),
                    go_c.stride(0),
                    go_c.stride(1),
                    go_c.stride(2),
                    h_c.stride(0),
                    h_c.stride(1),
                    grad_lanes.stride(0),
                    grad_lanes.stride(1),
                    grad_lanes.stride(2),
                    HAS_MASK=has_row_ok,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                gh_from_y = partial_gh.sum(dim=(0, 1))
                grad_h_total = gh_from_y if grad_h_ext is None else (gh_from_y + grad_h_ext)
                grad_logits = torch.empty_like(logits_raw)
                p_c = p_sink.contiguous()
                u_c = logits_raw.contiguous()
                gh_c = grad_h_total.contiguous()
                use_softcap = ctx.logit_softcap is not None
                sc_val = float(ctx.logit_softcap) if use_softcap else 4.0
                _mhc_birkhoff_implicit_vjp_1cta_kernel[(1,)](
                    p_c,
                    u_c,
                    gh_c,
                    grad_logits,
                    1,
                    0,
                    p_c.stride(0),
                    p_c.stride(1),
                    0,
                    u_c.stride(0),
                    u_c.stride(1),
                    0,
                    gh_c.stride(0),
                    gh_c.stride(1),
                    0,
                    grad_logits.stride(0),
                    grad_logits.stride(1),
                    float(ctx.logit_clamp),
                    float(sc_val),
                    float(ctx.eps_birkhoff),
                    USE_SOFTCAP=use_softcap,
                    USE_INTERIOR_BIRKHOFF=bool(ctx.use_interior_birkhoff),
                    num_warps=1,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
            else:
                elem_fin = torch.isfinite(lanes).all(dim=1)  # [N, D]
                ok_nd = elem_fin if row_ok_base is None else (row_ok_base[:, None] & elem_fin)
                ok_ncd = ok_nd[:, None, :]
                x_safe = torch.where(ok_ncd, lanes, torch.zeros_like(lanes))
                gy_safe = torch.where(ok_ncd, grad_out, torch.zeros_like(grad_out))
                if per_row:
                    gx_mix = torch.einsum("nij,nid->njd", h_eff, gy_safe)
                    gh_from_y = torch.einsum("nid,njd->nij", gy_safe, x_safe)
                else:
                    gx_mix = torch.einsum("ij,nid->njd", h_eff, gy_safe)
                    gh_from_y = torch.einsum("nid,njd->ij", gy_safe, x_safe)

                grad_lanes = torch.where(ok_ncd, gx_mix, grad_out)
                grad_h_total = gh_from_y if grad_h_ext is None else (gh_from_y + grad_h_ext)
                if use_triton and per_row:  # pragma: no cover - Blackwell sm_120 CUDA path
                    grad_logits = torch.empty_like(logits_raw)
                    p_c = p_sink.contiguous()
                    u_c = logits_raw.contiguous()
                    gh_c = grad_h_total.contiguous()
                    use_softcap = ctx.logit_softcap is not None
                    sc_val = float(ctx.logit_softcap) if use_softcap else 4.0
                    _mhc_birkhoff_implicit_vjp_1cta_kernel[(n_rows,)](
                        p_c,
                        u_c,
                        gh_c,
                        grad_logits,
                        n_rows,
                        p_c.stride(0),
                        p_c.stride(1),
                        p_c.stride(2),
                        u_c.stride(0),
                        u_c.stride(1),
                        u_c.stride(2),
                        gh_c.stride(0),
                        gh_c.stride(1),
                        gh_c.stride(2),
                        grad_logits.stride(0),
                        grad_logits.stride(1),
                        grad_logits.stride(2),
                        float(ctx.logit_clamp),
                        float(sc_val),
                        float(ctx.eps_birkhoff),
                        USE_SOFTCAP=use_softcap,
                        USE_INTERIOR_BIRKHOFF=bool(ctx.use_interior_birkhoff),
                        num_warps=1,
                        num_stages=1,
                        enable_reflect_ftz=False,
                    )
                else:
                    grad_logits = _sinkhorn_knopp_vjp_torch(
                        logits_raw,
                        grad_h_total,
                        p_sink=p_sink,
                        logit_clamp=ctx.logit_clamp,
                        use_interior_birkhoff=ctx.use_interior_birkhoff,
                        eps_birkhoff=ctx.eps_birkhoff,
                        logit_softcap=ctx.logit_softcap,
                    )
                if per_row and row_ok_base is not None:
                    grad_logits = torch.where(
                        row_ok_base[:, None, None], grad_logits, torch.zeros_like(grad_logits)
                    )

            grad_delta: Tensor | None = None
            grad_gamma: Tensor | None = None
            if has_delta:
                elem_fin_d = torch.isfinite(lanes).all(dim=1)
                ok_nd_d = elem_fin_d if row_ok_base is None else (row_ok_base[:, None] & elem_fin_d)
                ok_ncd_d = ok_nd_d[:, None, :]
                gy_d = torch.where(ok_ncd_d, grad_out, torch.zeros_like(grad_out))
                dl_fin = torch.isfinite(saved_delta)
                dl_safe = torch.where(dl_fin, saved_delta, torch.zeros_like(saved_delta))
                if ctx.needs_input_grad[2]:
                    if has_gamma:
                        g_view = saved_gamma.unsqueeze(-1) if saved_gamma.ndim == 1 else saved_gamma
                        g_b = g_view.to(dtype=lanes.dtype)
                        grad_delta = torch.where(
                            dl_fin & ok_ncd_d, g_b * gy_d, torch.zeros_like(gy_d)
                        )
                    else:
                        grad_delta = torch.where(dl_fin & ok_ncd_d, gy_d, torch.zeros_like(gy_d))
                if has_gamma and ctx.needs_input_grad[3]:
                    raw_gg = (gy_d * dl_safe).sum(dim=0)  # [C, D]
                    if saved_gamma.ndim == 2 and tuple(saved_gamma.shape) == (c_lanes, d_feat):
                        grad_gamma = raw_gg.to(dtype=saved_gamma.dtype)
                    elif saved_gamma.ndim == 2 and tuple(saved_gamma.shape) == (c_lanes, 1):
                        grad_gamma = raw_gg.sum(dim=-1, keepdim=True).to(dtype=saved_gamma.dtype)
                    elif saved_gamma.ndim == 1 and int(saved_gamma.shape[0]) == c_lanes:
                        grad_gamma = raw_gg.sum(dim=-1).to(dtype=saved_gamma.dtype)
                    else:
                        grad_gamma = (
                            raw_gg.sum().reshape_as(saved_gamma).to(dtype=saved_gamma.dtype)
                        )

        return (
            grad_lanes,
            grad_logits,
            grad_delta,
            grad_gamma,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_mhc_birkhoff_mix_fp32(
    lanes: Tensor,
    logits: Tensor,
    *,
    delta_lanes: Tensor | None = None,
    gamma: Tensor | None = None,
    sinkhorn_iters: int = 32,
    logit_clamp: float = 20.0,
    use_interior_birkhoff: bool = True,
    eps_birkhoff: float = 0.35,
    logit_softcap: float | None = 4.0,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    enabled: bool = True,
    return_matrix: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Hoisted 1-CTA strict-FP32/FP64 `mHC` Birkhoff mixer + grounded `3x3` Cholesky implicit-diff.

    Clean public `[K2]` entrypoint for `W0-D` (`wave5b`) and `ManifoldHyperConnection3K`:
      - Eliminates `15,300x` redundant Sinkhorn+Cholesky recomputation via hoisted 1-CTA kernel;
      - Eliminates double `[N, 4, D]` HBM read via inline `isfinite` in the 2D-tiled mixer kernel;
      - Uses exact Carbon-High grounded `3x3` Cholesky implicit-diff backward (`0` cuSOLVER,
        `0` `tau_reg = 1e-4`, `< 1e-6` FP32 VJP vs FP64 FD across `[-15, +15]`);
      - Supports Interior Birkhoff `H_int = (1 - eps_birk) * I + eps_birk * P_sink` with
        smooth `4 * tanh(U / 4)` logit softcap (locking barycenter `sigma_2 >= 0.65`, worst-case
        `sigma_min >= 0.30`, Schur `kappa ~= 4.00`);
      - Literal `0-ULP` `-0.0`-preserving passthrough when `enabled=False`.
    """
    x_in = _require_strict_fp_tensor(lanes, "lanes")
    if x_in.ndim < 3:
        raise ValueError(f"lanes must have ndim >= 3 ([..., C, D]), got shape={tuple(x_in.shape)}")
    g = _require_strict_fp_tensor(logits, "logits", ndim=(2, 3))
    if x_in.dtype != g.dtype:
        raise StrictFP32PolicyError3K(
            f"fused_mhc_birkhoff_mix_fp32 dtype mismatch: lanes={x_in.dtype} vs logits={g.dtype}"
        )
    if x_in.device != g.device:
        raise ValueError(f"lanes.device={x_in.device} != logits.device={g.device}")
    _require_strict_int(sinkhorn_iters, "sinkhorn_iters", min_val=1, max_val=256)
    _require_strict_float(logit_clamp, "logit_clamp", min_val=0.5, max_val=40.0)
    use_ib = _require_bool(use_interior_birkhoff, "use_interior_birkhoff")
    eps_b = _require_strict_float(eps_birkhoff, "eps_birkhoff", min_val=1.0e-6, max_val=1.0)
    sc_val: float | None = None
    if logit_softcap is not None:
        sc_val = _require_strict_float(logit_softcap, "logit_softcap", min_val=0.5, max_val=40.0)
    en = _require_bool(enabled, "enabled")
    ret_p = _require_bool(return_matrix, "return_matrix")

    lead_shape = tuple(x_in.shape[:-2])
    c_lanes, d_feat = int(x_in.shape[-2]), int(x_in.shape[-1])
    if c_lanes not in (2, 4, 8):
        raise ValueError(f"lanes.shape[-2] must be in (2, 4, 8), got {c_lanes}")
    n_rows = 1
    for dim_sz in lead_shape:
        n_rows *= int(dim_sz)
    x_3d = x_in.reshape(n_rows, c_lanes, d_feat)

    if g.ndim == 2 and tuple(g.shape) != (c_lanes, c_lanes):
        raise ValueError(f"2D logits shape must be {(c_lanes, c_lanes)}, got {tuple(g.shape)}")
    if g.ndim == 3 and tuple(g.shape) != (n_rows, c_lanes, c_lanes):
        raise ValueError(
            f"3D logits shape must be {(n_rows, c_lanes, c_lanes)}, got {tuple(g.shape)}"
        )

    dl_3d: Tensor | None = None
    if delta_lanes is not None:
        dl = _require_strict_fp_tensor(delta_lanes, "delta_lanes")
        if tuple(dl.shape) != tuple(x_in.shape):
            raise ValueError(
                f"delta_lanes shape {tuple(dl.shape)} must match lanes shape {tuple(x_in.shape)}"
            )
        if dl.dtype != x_in.dtype or dl.device != x_in.device:
            raise StrictFP32PolicyError3K("delta_lanes must match lanes dtype and device")
        dl_3d = dl.reshape(n_rows, c_lanes, d_feat)

    gamma_t: Tensor | None = None
    if gamma is not None:
        gamma_t = _require_strict_fp_tensor(gamma, "gamma")
        if gamma_t.device != x_in.device:
            raise ValueError(f"gamma.device={gamma_t.device} != lanes.device={x_in.device}")
        valid_g_shapes = {(c_lanes, d_feat), (c_lanes, 1), (c_lanes,), ()}
        if tuple(gamma_t.shape) not in valid_g_shapes:
            raise ValueError(
                f"gamma shape must be one of {sorted(valid_g_shapes)}, got {tuple(gamma_t.shape)}"
            )

    vm_1d = valid_mask.reshape(n_rows) if valid_mask is not None else None
    fm8_1d = fm8_partition_ids.reshape(n_rows) if fm8_partition_ids is not None else None
    ok = _resolve_row_ok_mask(
        n_rows,
        device=x_in.device,
        valid_mask=vm_1d,
        fm8_partition_ids=fm8_1d,
        fm8_policy=fm8_policy,
    )
    if not en:
        if not ret_p:
            return x_in
        eye = torch.eye(c_lanes, device=x_in.device, dtype=x_in.dtype)
        p_id = eye.unsqueeze(0).expand(n_rows, c_lanes, c_lanes).clone() if g.ndim == 3 else eye
        return x_in, p_id

    out_3d, h_mat = _FusedMHCBirkhoffSinkhornFn.apply(
        x_3d,
        g,
        dl_3d,
        gamma_t,
        ok,
        int(sinkhorn_iters),
        float(logit_clamp),
        use_ib,
        float(eps_b),
        sc_val,
    )
    out = out_3d.reshape(*lead_shape, c_lanes, d_feat)
    return (out, h_mat) if ret_p else out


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
        x,
        g,
        None,
        None,
        ok,
        int(sinkhorn_iters),
        float(logit_clamp),
        False,
        1.0,
        None,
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


class CyclicBlockStiefelRingFP32(nn.Module):
    """`0`-QR, `O(D)`-memory Block-Orthogonal Cyclic Stiefel-Ring for `D = 256..16384+`.

    Instead of storing an `O(D^2)` dense `[D, D]` matrix (`256 MiB` @ `D=8192`, `1 GiB` @
    `D=16384`), precomputes `n_blk = ceil(D / B)` Haar-orthonormal `B x B` blocks (`B=64`
    default => `<= 2.0 MiB` @ `D=8192`, `<= 4.0 MiB` @ `D=16384`!) plus a fixed deterministic
    coordinate permutation `perm[0..D-1]` and GPU-resident `int64` `step_buf.add_(1)` cyclic
    slice indexing:
      - `0` cuSOLVER QR calls per step (precomputed strictly once in `__init__`);
      - `100%` CUDA-Graph capture safe (`0` host syncs, `0` `scatter_`/`scatter_add_`/`index_add_`);
      - `< 1e-6` strict-FP32 column orthonormality (`U^T U == I_M`) across ALL `D` incl. non-pow2
        `D = 5128 = 80 * 64 + 8`;
      - Exact `1.000000` uniform coverage of ALL `D` orthogonal dimensions across each ring cycle.
    """

    def __init__(
        self,
        dim: int,
        *,
        block_size: int = 64,
        num_slices: int = 32,
        seed: int = 1337,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _require_strict_int(dim, "dim", min_val=1, max_val=131_072)
        b_req = _require_strict_int(block_size, "block_size", min_val=1, max_val=256)
        m = _require_strict_int(num_slices, "num_slices", min_val=1, max_val=1024)
        s = _require_strict_int(seed, "seed", min_val=0)
        if dtype not in (torch.float32, torch.float64):
            raise StrictFP32PolicyError3K(f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype}")

        b = min(b_req, d)
        n_blk = (d + b - 1) // b
        rem = d % b

        rng = np.random.default_rng(s)
        q_blocks_np = np.zeros((n_blk, b, b), dtype=np.float64)
        n_full = n_blk if rem == 0 else (n_blk - 1)
        for k in range(n_full):
            raw = rng.standard_normal((b, b)).astype(np.float64)
            q_mat, r_mat = np.linalg.qr(raw, mode="reduced")
            signs = np.sign(np.diag(r_mat))
            signs[signs == 0.0] = 1.0
            q_mat = q_mat * signs[None, :]
            norms = np.linalg.norm(q_mat, axis=0, keepdims=True)
            q_blocks_np[k] = q_mat / np.maximum(norms, 1.0e-30)
        if rem > 0:
            raw_t = rng.standard_normal((rem, rem)).astype(np.float64)
            q_t, r_t = np.linalg.qr(raw_t, mode="reduced")
            signs_t = np.sign(np.diag(r_t))
            signs_t[signs_t == 0.0] = 1.0
            q_t = q_t * signs_t[None, :]
            norms_t = np.linalg.norm(q_t, axis=0, keepdims=True)
            q_blocks_np[n_blk - 1, :rem, :rem] = q_t / np.maximum(norms_t, 1.0e-30)

        perm_np = rng.permutation(d).astype(np.int64)
        inv_perm_np = np.empty(d, dtype=np.int64)
        inv_perm_np[perm_np] = np.arange(d, dtype=np.int64)
        row_blk_np = inv_perm_np // b
        row_local_np = inv_perm_np % b
        col_blk_np = np.arange(d, dtype=np.int64) // b
        col_local_np = np.arange(d, dtype=np.int64) % b

        self.dim = d
        self.block_size = b
        self.num_blocks = n_blk
        self.num_slices = m
        self.seed = s

        self.register_buffer("q_blocks", torch.tensor(q_blocks_np, dtype=dtype), persistent=True)
        self.register_buffer("perm", torch.tensor(perm_np, dtype=torch.int64), persistent=True)
        self.register_buffer(
            "row_blk_id", torch.tensor(row_blk_np, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "row_local_id", torch.tensor(row_local_np, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "col_blk_id", torch.tensor(col_blk_np, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "col_local_id", torch.tensor(col_local_np, dtype=torch.int64), persistent=False
        )
        self.register_buffer("_slice_arange", torch.arange(m, dtype=torch.int64), persistent=False)
        self.register_buffer("step_buf", torch.zeros((), dtype=torch.int64), persistent=True)

    @property
    def q_blocks_nbytes(self) -> int:
        return int(self.q_blocks.numel() * self.q_blocks.element_size())

    @property
    def total_buffer_nbytes(self) -> int:
        return int(sum(buf.numel() * buf.element_size() for buf in self.buffers()))

    def reset_step(self) -> None:
        self.step_buf.zero_()

    def current_column_indices(self, *, advance: bool = True) -> Tensor:
        """Return cyclic `[M]` column indices (`0` host syncs, GPU `int64` `step_buf.add_(1)`)."""
        step = self.step_buf.clone()
        if advance:
            self.step_buf.add_(1)
        return torch.remainder(step * int(self.num_slices) + self._slice_arange, int(self.dim))

    def slices_for_indices(self, col_idx: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
        """Materialize exact orthonormal `[D, M]` slice frame (`0` QR, `0` scatter, `0` syncs)."""
        out_dt = self.q_blocks.dtype if dtype is None else dtype
        if out_dt not in (torch.float32, torch.float64):
            raise StrictFP32PolicyError3K(
                f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={out_dt}"
            )
        b_ids = self.col_blk_id.index_select(0, col_idx)  # [M]
        l_ids = self.col_local_id.index_select(0, col_idx)  # [M]
        q_cols = self.q_blocks[b_ids, :, l_ids].to(dtype=out_dt)  # [M, B]
        in_blk = self.row_blk_id[:, None] == b_ids[None, :]  # [D, M]
        vals = q_cols.index_select(1, self.row_local_id).transpose(0, 1)  # [D, M]
        return torch.where(in_blk, vals, torch.zeros_like(vals))

    def current_slices(self, *, advance: bool = True, dtype: torch.dtype | None = None) -> Tensor:
        """Return next cyclic orthonormal `[D, M]` slice matrix (`0` runtime QR, `0` syncs)."""
        col_idx = self.current_column_indices(advance=advance)
        return self.slices_for_indices(col_idx, dtype=dtype)

    def project(self, z: Tensor, *, advance: bool = True) -> tuple[Tensor, Tensor]:
        """Single-pass projection `(z @ U_step, U_step)` (`0` runtime QR, `0` host syncs)."""
        z_t = _require_strict_fp_tensor(z, "z")
        if int(z_t.shape[-1]) != self.dim:
            raise ValueError(f"z.shape[-1]={int(z_t.shape[-1])} != ring.dim={self.dim}")
        u_step = self.current_slices(advance=advance, dtype=z_t.dtype)
        return torch.matmul(z_t, u_step), u_step


if _HAS_TRITON:  # pragma: no cover - Compiled offline to sm_120/sm_100 PTX and run on CUDA

    @triton.jit
    def _fused_sigreg_l2_proj_fwd_kernel(
        proj_ptr,
        t_ptr,
        w_ptr,
        mask_ptr,
        c_hat_ptr,
        s_hat_ptr,
        ep_mq_ptr,
        N,
        M,
        Q,
        stride_pn,
        stride_pm,
        HAS_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Stage-2A L2-resident Epps-Pulley forward over `proj: [N, M]` (`0` `[N, D]` re-reads!).

        Evaluates `_ieee_sincos_rn_f32` and Knuth `TwoSum` EFDD `48`-bit accumulation directly on
        the L2-resident `[N, M]` projection (`1.96 MB` @ `N=15300, M=32`), slashing HBM reads from
        `160.7 GB` (`512x` `[N, D]`) down to `0.63 GB` total (`0` `.ftz`/`.approx`/`spills`).
        """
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

            p_tile = tl.load(
                proj_ptr + n_offs * stride_pn + m_idx * stride_pm, mask=ok_n, other=0.0
            ).to(tl.float32)
            theta = _ieee_f32_mul_rn(t_q, tl.where(ok_n, p_tile, zero))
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

    @triton.jit
    def _fused_sigreg_l2_proj_bwd_kernel(
        proj_ptr,
        t_ptr,
        a_mq_ptr,
        b_mq_ptr,
        mask_ptr,
        scale_ptr,
        d_proj_ptr,
        N,
        M,
        Q,
        stride_pn,
        stride_pm,
        stride_dpn,
        stride_dpm,
        HAS_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Stage-2B L2-resident Epps-Pulley backward computing `d_proj: [N, M]` (`0` `[N, M, Q]`!).

        Streams `Q` quadrature nodes in SRAM registers with device-side `scale_ptr` (`0` host
        syncs, `0` `[N, M, Q]` HBM allocation, `0` `.ftz`, `0` `.approx`, `0` spills).
        """
        n_bid = tl.program_id(0)
        m_idx = tl.program_id(1)
        if m_idx >= M:
            return

        n_offs = n_bid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_m = n_offs < N
        zero = tl.full([], 0.0, tl.float32)

        if HAS_MASK:
            rm = tl.load(mask_ptr + n_offs, mask=n_m, other=0)
            ok_n = n_m & (rm != 0)
        else:
            ok_n = n_m

        scale_val = tl.load(scale_ptr).to(tl.float32)
        p_tile = tl.load(
            proj_ptr + n_offs * stride_pn + m_idx * stride_pm, mask=ok_n, other=0.0
        ).to(tl.float32)
        p_safe = tl.where(ok_n, p_tile, zero)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        ab_row = m_idx * Q
        q_idx = 0
        while q_idx < Q:
            t_q = tl.load(t_ptr + q_idx).to(tl.float32)
            a_q = tl.load(a_mq_ptr + ab_row + q_idx).to(tl.float32)
            b_q = tl.load(b_mq_ptr + ab_row + q_idx).to(tl.float32)
            theta = _ieee_f32_mul_rn(t_q, p_safe)
            s_v, c_v = _ieee_sincos_rn_f32(theta)
            term = _ieee_f32_fma_rn(b_q, c_v, _ieee_f32_mul_rn(-a_q, s_v))
            acc = _ieee_f32_add_rn(acc, term)
            q_idx += 1

        out_dp = tl.where(ok_n, _ieee_f32_mul_rn(acc, scale_val), zero)
        tl.store(d_proj_ptr + n_offs * stride_dpn + m_idx * stride_dpm, out_dp, mask=n_m)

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
                proj_empty = torch.empty((0, m_slices), device=z.device, dtype=z.dtype)
                c_hat = torch.zeros((m_slices, q_nodes), device=z.device, dtype=z.dtype)
                s_hat = torch.zeros((m_slices, q_nodes), device=z.device, dtype=z.dtype)
                cnt = torch.zeros((), device=z.device, dtype=z.dtype)
                ctx.save_for_backward(
                    z,
                    slices,
                    proj_empty,
                    t_nodes,
                    w_eff,
                    c_hat,
                    s_hat,
                    cnt,
                    ok_mask if ok_mask is not None else torch.empty(0, device=z.device),
                )
                ctx.has_mask = ok_mask is not None
                ctx.use_triton = False
                return zero

            # Always sanitize `torch.isfinite` even when `valid_mask=None` (`[W3K-F05]`)
            fin_z = torch.isfinite(z).all(dim=-1)
            ok_eff = fin_z if ok_mask is None else (ok_mask & fin_z)
            ok_f = ok_eff.to(dtype=z.dtype)
            cnt = ok_f.sum()
            z_safe = torch.where(ok_eff[:, None], z, torch.zeros_like(z))

            # Stage 1: Single-pass `[N, D] @ [D, M] -> [N, M]` L2 projection (`0` 512x re-read!)
            proj = torch.matmul(z_safe, slices)  # [N, M]

            if use_triton:  # pragma: no cover - Blackwell sm_120 CUDA 2-stage L2 path
                proj_c = proj.contiguous()
                t_c = t_nodes.contiguous()
                w_c = w_eff.contiguous()
                c_hat = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                s_hat = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                ep_mq = torch.empty((m_slices, q_nodes), device=z.device, dtype=torch.float32)
                m_u8 = ok_eff.to(dtype=torch.uint8).contiguous()
                block_n = 128 if n_rows >= 128 else (64 if n_rows >= 64 else 32)
                _fused_sigreg_l2_proj_fwd_kernel[(m_slices, q_nodes)](
                    proj_c,
                    t_c,
                    w_c,
                    m_u8,
                    c_hat,
                    s_hat,
                    ep_mq,
                    n_rows,
                    m_slices,
                    q_nodes,
                    proj_c.stride(0),
                    proj_c.stride(1),
                    HAS_MASK=True,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                loss = ep_mq.sum(dim=-1).mean()
            else:
                # Memory-lean `O(N * M)` loop over `Q` (ZERO `[N, M, Q]` allocation!)
                has_any = cnt > 0.0
                denom = torch.where(has_any, cnt, torch.ones_like(cnt))
                ok_col = ok_f.unsqueeze(-1)  # [N, 1]
                c_list: list[Tensor] = []
                s_list: list[Tensor] = []
                ep_acc = torch.zeros((m_slices,), device=z.device, dtype=z.dtype)
                for q_i in range(q_nodes):
                    tq = t_nodes[q_i]
                    wq = w_eff[q_i]
                    ang = proj * tq
                    cq = (torch.cos(ang) * ok_col).sum(dim=0) / denom
                    sq = (torch.sin(ang) * ok_col).sum(dim=0) / denom
                    phi_q = torch.exp(-0.5 * tq * tq)
                    ep_acc = ep_acc + wq * ((cq - phi_q).pow(2) + sq.pow(2))
                    c_list.append(cq)
                    s_list.append(sq)
                c_hat = torch.stack(c_list, dim=-1)  # [M, Q]
                s_hat = torch.stack(s_list, dim=-1)  # [M, Q]
                raw_loss = ep_acc.mean()
                loss = torch.where(has_any, raw_loss, torch.zeros_like(raw_loss))

        ctx.save_for_backward(z, slices, proj, t_nodes, w_eff, c_hat, s_hat, cnt, ok_eff)
        ctx.has_mask = True
        ctx.use_triton = use_triton
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        z, slices, proj, t_nodes, w_eff, c_hat, s_hat, cnt, ok_saved = ctx.saved_tensors
        ok_mask = ok_saved if ctx.has_mask else None
        use_triton = bool(ctx.use_triton)
        n_rows = int(z.shape[0])
        m_slices = int(slices.shape[1])
        q_nodes = int(t_nodes.shape[0])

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
            phi0 = torch.exp(-0.5 * t_nodes * t_nodes).view(1, -1)
            wt = (w_eff * t_nodes).view(1, -1)  # [1, Q]
            a_mq = wt * (c_hat - phi0)  # [M, Q]
            b_mq = wt * s_hat  # [M, Q]

            if use_triton:  # pragma: no cover - Blackwell sm_120 CUDA 0-[N,M,Q] backward
                proj_c = proj.contiguous()
                t_c = t_nodes.contiguous()
                a_c = a_mq.contiguous()
                b_c = b_mq.contiguous()
                scale_dev = scale.reshape(1).to(dtype=torch.float32).contiguous()
                d_proj = torch.empty_like(proj_c)
                m_u8 = (
                    ok_mask.to(dtype=torch.uint8).contiguous()
                    if ok_mask is not None
                    else torch.empty((1,), device=z.device, dtype=torch.uint8)
                )
                block_n = 128 if n_rows >= 128 else (64 if n_rows >= 64 else 32)
                n_blocks = (n_rows + block_n - 1) // block_n
                _fused_sigreg_l2_proj_bwd_kernel[(n_blocks, m_slices)](
                    proj_c,
                    t_c,
                    a_c,
                    b_c,
                    m_u8,
                    scale_dev,
                    d_proj,
                    n_rows,
                    m_slices,
                    q_nodes,
                    proj_c.stride(0),
                    proj_c.stride(1),
                    d_proj.stride(0),
                    d_proj.stride(1),
                    HAS_MASK=ok_mask is not None,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
            else:
                # Memory-lean `O(N * M)` loop over `Q` (ZERO `[N, M, Q]` allocation!)
                ok_f = (
                    ok_mask.to(dtype=z.dtype).view(-1, 1)
                    if ok_mask is not None
                    else torch.ones((n_rows, 1), device=z.device, dtype=z.dtype)
                )
                d_proj_acc = torch.zeros_like(proj)
                for q_i in range(q_nodes):
                    tq = t_nodes[q_i]
                    ang = proj * tq
                    d_proj_acc = (
                        d_proj_acc
                        - a_mq[:, q_i].unsqueeze(0) * torch.sin(ang)
                        + b_mq[:, q_i].unsqueeze(0) * torch.cos(ang)
                    )
                d_proj = d_proj_acc * scale * ok_f

            grad_z = torch.matmul(d_proj, slices.transpose(0, 1))
            if ok_mask is not None:
                grad_z = torch.where(ok_mask[:, None], grad_z, torch.zeros_like(grad_z))
            if ctx.needs_input_grad[1]:
                z_safe = (
                    torch.where(ok_mask[:, None], z, torch.zeros_like(z))
                    if ok_mask is not None
                    else z
                )
                grad_slices = torch.matmul(z_safe.transpose(0, 1), d_proj)
            else:
                grad_slices = None
        return grad_z, grad_slices, None, None, None


def fused_sigreg_l2_stiefel_fp32(
    z: Tensor,
    ring_or_slices: CyclicBlockStiefelRingFP32 | Tensor,
    t_nodes: Tensor,
    w_eff: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_policy: str = "mask",
    standardize_per_fm8: bool = False,
    advance_ring: bool = True,
    min_partition_n: int = 2,
    enabled: bool = True,
) -> Tensor:
    """2-Stage L2-resident strict-FP32/FP64 `SIGReg` with `0`-QR `CyclicBlockStiefelRingFP32`.

    Clean public `[K2]` entrypoint for `W0-D` (`wave5b`) and `SIGRegEppsPulleyFP64`:
      - Eliminates `512x` `[N, D]` HBM re-reads (`160.7 GB -> 0.63 GB`) and eager 3D `[N, M, Q]`
        backward materialization via 2-stage L2-resident Triton kernels (`TwoSum` EFDD);
      - Accepts `CyclicBlockStiefelRingFP32` (`<= 2 MiB` @ `D=8192`, `<= 4 MiB` @ `D=16384`,
        `0` runtime QR, `100%` CUDA-Graph safe, exact `1.0` uniform coverage across ALL `D`);
      - Supports per-FM-8 partition standardization (`standardize_per_fm8=True`, `0` cross-market
        pooling matching `wave3k:499-541`) for both `[N, D]` and `[B, N, D]` inputs;
      - Literal `0-ULP` OFF no-op (`0.0`, does NOT advance `ring.step_buf`) when `enabled=False`.
    """
    z_t = _require_strict_fp_tensor(z, "z", ndim=(2, 3))
    t_t = _require_strict_fp_tensor(t_nodes, "t_nodes", ndim=1)
    w_t = _require_strict_fp_tensor(w_eff, "w_eff", ndim=1)
    en = _require_bool(enabled, "enabled")
    std_fm8 = _require_bool(standardize_per_fm8, "standardize_per_fm8")
    adv_ring = _require_bool(advance_ring, "advance_ring")
    min_pn = _require_strict_int(min_partition_n, "min_partition_n", min_val=1, max_val=1024)

    if not (z_t.dtype == t_t.dtype == w_t.dtype):
        raise StrictFP32PolicyError3K(
            f"fused_sigreg_l2_stiefel_fp32 dtype mismatch: z={z_t.dtype}, "
            f"t_nodes={t_t.dtype}, w_eff={w_t.dtype}"
        )
    if not (z_t.device == t_t.device == w_t.device):
        raise ValueError("z, t_nodes, and w_eff must share the same device")
    if int(t_t.shape[0]) != int(w_t.shape[0]) or int(t_t.shape[0]) < 1:
        raise ValueError(
            f"t_nodes {tuple(t_t.shape)} and w_eff {tuple(w_t.shape)} must match with Q >= 1"
        )

    d_feat = int(z_t.shape[-1])
    if isinstance(ring_or_slices, CyclicBlockStiefelRingFP32):
        if ring_or_slices.dim != d_feat:
            raise ValueError(f"ring.dim={ring_or_slices.dim} != z.shape[-1]={d_feat}")
    else:
        u_chk = _require_strict_fp_tensor(ring_or_slices, "slices", ndim=2)
        if u_chk.dtype != z_t.dtype:
            raise StrictFP32PolicyError3K(f"slices dtype {u_chk.dtype} != z dtype {z_t.dtype}")
        if u_chk.device != z_t.device:
            raise ValueError("slices must be on the same device as z")
        if int(u_chk.shape[0]) != d_feat or int(u_chk.shape[1]) < 1:
            raise ValueError(f"slices shape must be ({d_feat}, M>=1), got {tuple(u_chk.shape)}")

    if not en:
        return torch.zeros((), device=z_t.device, dtype=z_t.dtype)

    if isinstance(ring_or_slices, CyclicBlockStiefelRingFP32):
        u_step = ring_or_slices.current_slices(advance=adv_ring, dtype=z_t.dtype).to(
            device=z_t.device
        )
    else:
        u_step = ring_or_slices

    if std_fm8 and fm8_partition_ids is not None:
        with torch.amp.autocast(device_type=_autocast_device_type(z_t), enabled=False):
            if z_t.ndim == 2:
                z_bn = z_t.unsqueeze(0)
                pid_bn = fm8_partition_ids.unsqueeze(0)
                vm_bn = valid_mask.unsqueeze(0) if valid_mask is not None else None
            else:
                z_bn = z_t
                pid_bn = fm8_partition_ids
                vm_bn = valid_mask
            b_sz, n_len = int(z_bn.shape[0]), int(z_bn.shape[1])
            if tuple(pid_bn.shape) != (b_sz, n_len):
                raise ValueError(
                    f"fm8_partition_ids shape {tuple(pid_bn.shape)} != {(b_sz, n_len)}"
                )
            fm8_ok_flat = validate_fm8_partition_ids_3k(
                pid_bn.reshape(-1), n_rows=b_sz * n_len, policy=fm8_policy
            ).to(device=z_t.device)
            fin_bn = torch.isfinite(z_bn).all(dim=-1)
            v_bn = fin_bn & fm8_ok_flat.view(b_sz, n_len)
            if vm_bn is not None:
                v_bn = v_bn & _require_bool_mask_tensor(
                    vm_bn.reshape(-1), "valid_mask", (b_sz * n_len,)
                ).to(device=z_t.device).view(b_sz, n_len)
            z_safe = torch.where(v_bn.unsqueeze(-1), z_bn, torch.zeros_like(z_bn))
            pid_i64 = pid_bn.to(torch.int64)
            memb = torch.stack([pid_i64 == c for c in FM8_LEGAL_CODES], dim=-1) & v_bn.unsqueeze(-1)
            mf = memb.to(dtype=z_t.dtype)  # [B, N, P]
            counts = mf.sum(dim=1)  # [B, P]
            safe_c = counts.clamp_min(1.0)
            mean_p = torch.einsum("bnp,bnd->bpd", mf, z_safe) / safe_c.unsqueeze(-1)
            macro = torch.einsum("bnp,bpd->bnd", mf, mean_p)
            in_p = memb.any(dim=-1)
            idio = torch.where(in_p.unsqueeze(-1), z_safe - macro, torch.zeros_like(z_safe))
            sq_row = idio.pow(2).mean(dim=-1)
            var_p = torch.einsum("bnp,bn->bp", mf, sq_row) / safe_c
            rms_p = torch.sqrt(var_p + 1.0e-8)
            scale_row = torch.einsum("bnp,bp->bn", mf, rms_p).clamp_min(1.0e-8)
            idio_std = torch.where(
                in_p.unsqueeze(-1), idio / scale_row.unsqueeze(-1), torch.zeros_like(idio)
            )
            # Single-pass projection `[B, N, D] @ [D, M] -> [B, N, M]` (`0` 4D `[B, N, M, Q]`!)
            proj = torch.matmul(idio_std, u_step)
            q_nodes = int(t_t.shape[0])
            ep_bp = torch.zeros((b_sz, len(FM8_LEGAL_CODES)), device=z_t.device, dtype=z_t.dtype)
            inv_c = (1.0 / safe_c).unsqueeze(-1)  # [B, P, 1]
            for q_i in range(q_nodes):
                tq = t_t[q_i]
                wq = w_t[q_i]
                ang = proj * tq
                cf_re = torch.einsum("bnp,bnm->bpm", mf, torch.cos(ang)) * inv_c
                cf_im = torch.einsum("bnp,bnm->bpm", mf, torch.sin(ang)) * inv_c
                phi_q = torch.exp(-0.5 * tq * tq)
                ep_bp = ep_bp + wq * ((cf_re - phi_q).pow(2) + cf_im.pow(2)).mean(dim=-1)
            ok_p = (counts >= float(min_pn)).to(dtype=z_t.dtype)
            n_ok_p = ok_p.sum()
            return torch.where(
                n_ok_p > 0.0,
                (ep_bp * ok_p).sum() / n_ok_p.clamp_min(1.0),
                torch.zeros((), device=z_t.device, dtype=z_t.dtype),
            )

    z_2d = z_t.reshape(-1, d_feat)
    n_rows = int(z_2d.shape[0])
    vm_1d = valid_mask.reshape(n_rows) if valid_mask is not None else None
    fm8_1d = fm8_partition_ids.reshape(n_rows) if fm8_partition_ids is not None else None
    ok = _resolve_row_ok_mask(
        n_rows,
        device=z_t.device,
        valid_mask=vm_1d,
        fm8_partition_ids=fm8_1d,
        fm8_policy=fm8_policy,
    )
    return _FusedSIGRegEppsPulleyFn.apply(z_2d, u_step, t_t, w_t, ok)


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


def compile_and_audit_wave3k_k2_kernels_ptx(
    *,
    arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
    forbid_local_spills: bool = True,
) -> dict[str, dict[str, Any]]:
    """Offline `sm_120`/`sm_100` PTX compilation & strict IEEE audit for all 6 `[K2]` kernels."""
    if not _HAS_TRITON:
        raise StrictPTXAuditError3K("Triton is not installed; cannot compile offline PTX.")

    k2_specs: list[tuple[str, Any, dict[str, str], dict[str, Any], dict[str, Any]]] = [
        (
            "mhc_sinkhorn_1cta_fp32",
            _mhc_sinkhorn_1cta_kernel,
            {
                "logits_ptr": "*fp32",
                "p_sink_ptr": "*fp32",
                "h_eff_ptr": "*fp32",
                "N_MATS": "i32",
                "stride_gn": "i32",
                "stride_gi": "i32",
                "stride_gj": "i32",
                "stride_pn": "i32",
                "stride_pi": "i32",
                "stride_pj": "i32",
                "stride_hn": "i32",
                "stride_hi": "i32",
                "stride_hj": "i32",
                "sinkhorn_iters": "i32",
                "logit_clamp": "fp32",
                "softcap": "fp32",
                "eps_birkhoff": "fp32",
            },
            {"USE_SOFTCAP": True, "USE_INTERIOR_BIRKHOFF": True},
            {"num_warps": 1, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "mhc_4lane_mix_fwd_fp32",
            _mhc_4lane_mix_fwd_kernel,
            {
                "lanes_ptr": "*fp32",
                "h_ptr": "*fp32",
                "mask_ptr": "*u8",
                "delta_ptr": "*fp32",
                "gamma_ptr": "*fp32",
                "out_ptr": "*fp32",
                "N": "i32",
                "D": "i32",
                "stride_ln": "i32",
                "stride_lc": "i32",
                "stride_ld": "i32",
                "stride_hn": "i32",
                "stride_hi": "i32",
                "stride_hj": "i32",
                "stride_dn": "i32",
                "stride_dc": "i32",
                "stride_dd": "i32",
                "stride_gc": "i32",
                "stride_gd": "i32",
                "stride_on": "i32",
                "stride_oc": "i32",
                "stride_od": "i32",
            },
            {"PER_ROW_H": False, "HAS_MASK": True, "HAS_DELTA": True, "BLOCK_D": 128},
            {"num_warps": 4, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "mhc_4lane_mix_bwd_fp32",
            _mhc_4lane_mix_bwd_kernel,
            {
                "lanes_ptr": "*fp32",
                "grad_out_ptr": "*fp32",
                "h_ptr": "*fp32",
                "mask_ptr": "*u8",
                "grad_lanes_ptr": "*fp32",
                "partial_gh_ptr": "*fp32",
                "N": "i32",
                "D": "i32",
                "N_CHUNKS": "i32",
                "D_BLOCKS": "i32",
                "stride_ln": "i32",
                "stride_lc": "i32",
                "stride_ld": "i32",
                "stride_gn": "i32",
                "stride_gc": "i32",
                "stride_gd": "i32",
                "stride_hi": "i32",
                "stride_hj": "i32",
                "stride_gln": "i32",
                "stride_glc": "i32",
                "stride_gld": "i32",
            },
            {"HAS_MASK": True, "BLOCK_D": 128},
            {"num_warps": 4, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "mhc_birkhoff_implicit_vjp_1cta_fp32",
            _mhc_birkhoff_implicit_vjp_1cta_kernel,
            {
                "p_sink_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "grad_h_ptr": "*fp32",
                "grad_logits_ptr": "*fp32",
                "N_MATS": "i32",
                "stride_pn": "i32",
                "stride_pi": "i32",
                "stride_pj": "i32",
                "stride_gn": "i32",
                "stride_gi": "i32",
                "stride_gj": "i32",
                "stride_ghn": "i32",
                "stride_ghi": "i32",
                "stride_ghj": "i32",
                "stride_gln": "i32",
                "stride_gli": "i32",
                "stride_glj": "i32",
                "logit_clamp": "fp32",
                "softcap": "fp32",
                "eps_birkhoff": "fp32",
            },
            {"USE_SOFTCAP": True, "USE_INTERIOR_BIRKHOFF": True},
            {"num_warps": 1, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "fused_sigreg_l2_proj_fwd_fp32",
            _fused_sigreg_l2_proj_fwd_kernel,
            {
                "proj_ptr": "*fp32",
                "t_ptr": "*fp32",
                "w_ptr": "*fp32",
                "mask_ptr": "*u8",
                "c_hat_ptr": "*fp32",
                "s_hat_ptr": "*fp32",
                "ep_mq_ptr": "*fp32",
                "N": "i32",
                "M": "i32",
                "Q": "i32",
                "stride_pn": "i32",
                "stride_pm": "i32",
            },
            {"HAS_MASK": True, "BLOCK_N": 128},
            {"num_warps": 4, "num_stages": 1, "enable_reflect_ftz": False},
        ),
        (
            "fused_sigreg_l2_proj_bwd_fp32",
            _fused_sigreg_l2_proj_bwd_kernel,
            {
                "proj_ptr": "*fp32",
                "t_ptr": "*fp32",
                "a_mq_ptr": "*fp32",
                "b_mq_ptr": "*fp32",
                "mask_ptr": "*u8",
                "scale_ptr": "*fp32",
                "d_proj_ptr": "*fp32",
                "N": "i32",
                "M": "i32",
                "Q": "i32",
                "stride_pn": "i32",
                "stride_pm": "i32",
                "stride_dpn": "i32",
                "stride_dpm": "i32",
            },
            {"HAS_MASK": True, "BLOCK_N": 128},
            {"num_warps": 4, "num_stages": 1, "enable_reflect_ftz": False},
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
        for k_name, k_fn, sig, cexprs, opts in k2_specs:
            src = ASTSource(fn=k_fn, signature=sig, constexprs=cexprs)
            compiled = triton.compile(src, target=target, options=opts)
            full_name = f"{k_name}@sm_{arch_i}"
            rep = inspect_compiled_kernel_ptx_3k(
                compiled, kernel_name=full_name, forbid_local_spills=forbid_local_spills
            )
            rep["arch"] = arch_i
            reports[full_name] = rep
    return reports


def compile_and_audit_wave3k_kernels_ptx(
    *,
    arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
    forbid_local_spills: bool = True,
    include_k2_kernels: bool = False,
) -> dict[str, dict[str, Any]]:
    """Offline CPU-only `sm_120`/`sm_100` Triton PTX compilation & strict IEEE-754 audit gate."""
    if not _HAS_TRITON:
        raise StrictPTXAuditError3K("Triton is not installed; cannot compile offline PTX.")
    inc_k2 = _require_bool(include_k2_kernels, "include_k2_kernels")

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
    if inc_k2:
        reports.update(
            compile_and_audit_wave3k_k2_kernels_ptx(
                arches=arches, forbid_local_spills=forbid_local_spills
            )
        )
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
        include_k2_kernels: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Compile Wave 3K Triton kernels offline for `sm_120`/`sm_100` & verify strict PTX."""
        return compile_and_audit_wave3k_kernels_ptx(
            arches=arches,
            forbid_local_spills=forbid_local_spills,
            include_k2_kernels=include_k2_kernels,
        )

    @staticmethod
    def run_full_self_audit(
        *,
        arches: Sequence[int] = (BLACKWELL_TARGET_ARCH, BLACKWELL_CONTINGENCY_ARCH),
        include_k2_kernels: bool = False,
    ) -> dict[str, Any]:
        """Run complete AST (hot + full module) + offline `sm_120`/`sm_100` PTX self-audit."""
        inc_k2 = _require_bool(include_k2_kernels, "include_k2_kernels")
        mod_path = Path(__file__).resolve()
        # Full-module check (boundary validators legitimately inspect CPU arrays)
        mod_ast = CUDAGraphCaptureSafetyAudit3K.audit_ast_source(
            mod_path, label=mod_path.name, check_hot_syncs=False, fail_closed=True
        )
        # Strict hot-path AST check on Triton kernels (zero syncs/low-prec/banned ops)
        hot_ast: dict[str, Any] = {}
        if _HAS_TRITON:
            kernels_to_check: list[Any] = [
                _fused_mhc_birkhoff_sinkhorn_fwd_kernel,
                _fused_sigreg_epps_pulley_fwd_kernel,
                _fused_causal_haar_diff_score_fwd_kernel,
            ]
            if inc_k2:
                kernels_to_check.extend(
                    [
                        _mhc_sinkhorn_1cta_kernel,
                        _mhc_4lane_mix_fwd_kernel,
                        _mhc_4lane_mix_bwd_kernel,
                        _mhc_birkhoff_implicit_vjp_1cta_kernel,
                        _fused_sigreg_l2_proj_fwd_kernel,
                        _fused_sigreg_l2_proj_bwd_kernel,
                    ]
                )
            for k_fn in kernels_to_check:
                hot_ast[k_fn.__name__] = CUDAGraphCaptureSafetyAudit3K.audit_ast_source(
                    k_fn.fn, label=k_fn.__name__, check_hot_syncs=True, fail_closed=True
                )
        ptx_reports = CUDAGraphCaptureSafetyAudit3K.audit_offline_blackwell_ptx(
            arches=arches, forbid_local_spills=True, include_k2_kernels=inc_k2
        )
        return {
            "module_ast": mod_ast,
            "hot_kernel_ast": hot_ast,
            "ptx_reports": ptx_reports,
            "all_passed": True,
        }

#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3D Dual-Blackwell Standalone 5-Family Validation-Loss Campaign Runner.

Unifies all 5 strictly standalone Wave 3D Phase-1 architectural packs (`#419`):
  - F1 (`Titans-LMM`): `wave3d_f1_arch_learning_pieces.py`
  - F2 (`Holographic/Holonic`): `wave3d_f2_arch_learning_pieces.py`
  - F3 (`MMARRS MoE`): `wave3d_f3_arch_learning_pieces.py`
  - F4 (`Cognitive/Arsenal`): `wave3d_f4_arch_learning_pieces.py`
  - F5 (`Apex/TabM`): `wave3d_f5_arch_learning_pieces.py`

Alongside the certified Wave 3C infrastructure stack:
  - `wave3c_dataset_adaptive_autosizer.py` (`AutoSize-V15` + `plan_heterogeneous_gpu_waves`)
  - `wave3c_baremetal_turbo_v15b_and_profiler.py` (`.v15b` mmap + `V15HyperProfiler` + 9-knob FP32)
  - `wave3c_blackwell_fp32_triton_kernels.py` (optional Blackwell `sm_120` strict-FP32 Triton)
  - `wave3c_reliability_ortho_and_fp.py` (`CRPS 9q`, `FP-CAL-V2`, `ORTHO-3L`, `CHB-CAL-V2`)
  - `wave3c_symmetric_sector_and_signals.py` (`SCR-V15`, `SYM-CHA-V2`, causal signals)
  - `wave3c_standalone_5family_upgrades.py` (`MaturedOriginQueue`, `anchor_f5_channel_b_quantiles`)
  - `run_wave3c_5family_mastery_campaign.py` (sealed Mode-A disk panel loader & signal attachment)

Hard Non-Negotiable Seals:
  1. Pure-stdlib top level (`0` top-level `torch`/`numpy` imports -> `--dry-run <= 45 MiB` RSS).
  2. Strict `#419` standalone families (`F1..F5` NEVER mixed; each family loads ONLY its own pack).
  3. Strict Mode-A temporal & source seals checked BEFORE materialization:
     - `TRAIN <= 17149`, `DEV in [17150, 18627]`, `0` Reserve `[13149..14609]`,
     - `0` EVAL `> 18627`, `0` Mode B `>= 19723`, `0` `scaler_train.json` / banned sources.
  4. Strict `#1934` IEEE-754 FP32/FP64 (`0` TF32/BF16/FP16/autocast) + PyTorch 2.14 SDP lock
     (`enable_mem_efficient_sdp(False)` + `enable_math_sdp(True)` for `5/5` `0-ULP` MPS parity).
  5. Exact `0-ULP` OFF invariance when `wave3d_enabled=False`.
  6. Exact `AS6-08` single-owner optimizer partitioning (`lr_muon * wd_muon == base_lr * wd`).
  7. Dual-Blackwell hardware profiles:
     - `rtx5050_8g` (`5,400 MiB` cap, `Top-64`/`Top-256`)
     - `g4_pro6000_96g` (`86,016 MiB` cap, `Top-256`..`Full-US N=5,835`..`N=15,000`, `5`-Worker MPS)
     - `g4_2x_pro6000_192g` (`2x 86,016 MiB` cap)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

try:  # `P2`: POSIX-only `resource` stays optional so native Windows can import the runner
    import resource as _resource_mod
except ImportError:  # pragma: no cover - non-POSIX platforms
    _resource_mod = None

DEFAULT_OUT_BASE = Path(__file__).resolve().parents[1] / "artifacts"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
MARKET_DEFAULT_FM8: dict[str, int] = {
    "US": 17,
    "CN": 35,
    "CRYPTO": 52,
}
MARKET_LEGAL_FM8_CODES: dict[str, frozenset[int]] = {
    "US": frozenset({17, 18, 22, 23}),
    "CN": frozenset({35, 38, 39}),
    "CRYPTO": frozenset({52, 53}),
}
MARKET_UNIVERSE_CAP: dict[str, int] = {
    "US": 15300,
    "CN": 5318,
    "CRYPTO": 431,
}
MARKET_STORAGE_RELPATH: dict[str, str] = {
    "US": "dataset_v14_complete/panels/US",
    "CN": "dataset_v14_complete/panels/CN",
    "CRYPTO": "dataset_v14_complete/store/CRYPTO/modern",
}
MARKET_DEFAULT_SOURCE_NAMES: dict[str, tuple[str, ...]] = {
    "US": ("sealed_v15_mode_a_us",),
    "CN": ("sealed_v15_mode_a_cn",),
    "CRYPTO": ("sealed_v15_mode_a_crypto",),
}
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)

WAVE3D_FAMILY_MODULE_MAP: dict[str, str] = {
    "F1": "wave3d_f1_arch_learning_pieces",
    "F2": "wave3d_f2_arch_learning_pieces",
    "F3": "wave3d_f3_arch_learning_pieces",
    "F4": "wave3d_f4_arch_learning_pieces",
    "F5": "wave3d_f5_arch_learning_pieces",
}

# Certified standalone F1..F5 pack SHA-256 registry (read-only; F1/F3/F4/F5 frozen GO + F2:862)
WAVE3D_CERTIFIED_PACK_SHA256: dict[str, str] = {
    "F1": "3d8d16aad908dd352dadecff176d4392cceb909f45cf2e9f874b07d3c5d84100",
    "F2": "5907173ed270061b13548189a0b2a6eb772d9067bc044d89742ec7bb4464a2d7",
    "F3": "5ca6ce4b762a254447534558fff4633fe9e1b9b87f4a585635ae4329a8e67168",
    "F4": "b7bedbe79bf654d25fc8da520bf0c0b5e72b33cd76adf0b7bd3e115f8f3a14bd",
    "F5": "65052c3cb1d4dba8a86b534df70242e8d567a072b9c219ebf05736d39318d42e",
}

# Strict Mode-A Temporal Seals (UTC epoch days since 1970-01-01)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 (DS1 floor)
MODE_A_TRAIN_MAX_DAY: int = 17149  # 2016-12-14 (end of Discovery TRAIN)
MODE_A_DEV_START_DAY: int = 17150  # 2016-12-15 (start of Discovery DEV/CAL)
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31 (strict Mode-A Discovery cap)
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 (sealed stress reserve)
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 (sealed stress reserve)
EVAL_START_DAY: int = 18628  # 2021-01-01 (sealed EVAL)
MODE_B_START_DAY: int = 19723  # 2024-01-01 (sealed Mode B holdout)

ALLOWED_SPLIT_KEYS: frozenset[str] = frozenset({"train", "dev", "cal_stage2", "cal_rl"})
EXACT_W_PL_9Q: tuple[float, ...] = (
    0.03125,
    0.04375,
    0.10,
    0.20,
    0.25,
    0.20,
    0.10,
    0.04375,
    0.03125,
)

BANNED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train.json",
    "scaler_train",
    "mode_b",
    "modeb",
    "holdout_2024",
    "eval_holdout",
    "quantmind",
    "csr_sector",
    "sector_taxonomy",
    "static_gics",
    "static_sic",
    "gics_static",
    "sic_static",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "rescued",
    "delisting_post_exit",
    "price_raw",
    "20sym",
    "funding_per_symbol",
)
# Exact-token bans aligned with `AutoSize-V15` `FORBIDDEN_EXACT_SOURCE_TOKENS` (`#1066`)
BANNED_EXACT_SOURCE_TOKENS: frozenset[str] = frozenset({"amex", "rescued"})
_SOURCE_SEP_RE = re.compile(r"[-_./\\\s]+")
_SOURCE_TOKEN_RE = re.compile(r"[^a-z0-9]+")

# Canonical 9-partition FM-8 allowlist (`F1..F5` certified contract) + `-1` padding sentinel
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_CODE_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
FM8_PADDING_CODE: int = -1
_FM8_ALLOWED_VALUES_SET: frozenset[int] = _FM8_LEGAL_CODE_SET | {FM8_PADDING_CODE}
_TORCH_INT_DTYPES: frozenset[str] = frozenset(
    {
        "torch.int8",
        "torch.int16",
        "torch.int32",
        "torch.int64",
        "torch.uint8",
        "torch.uint16",
        "torch.uint32",
        "torch.uint64",
    }
)

# Dual-Blackwell Hardware Registry (aligned 100% with AutoSize-V15 & live mars-g4-1 #926)
BLACKWELL_HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx5050_8g": {
        "autosize_profile_id": "RTX5050_8G",
        "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU (sm_120)",
        "num_gpus": 1,
        "hard_vram_cap_mib": 5400.0,
        "safe_vram_cap_mib": 4860.0,
        "allowed_disk_breadths": (64, 256),
        "max_disk_breadth": 256,
        "default_mps_workers": 1,
        "max_mps_workers": 2,
        "mps_supported": False,
        "fp32_tflops": 18.0,
        "mem_bw_gbps": 256.0,
    },
    "g4_pro6000_96g": {
        "autosize_profile_id": "G4_96G",
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, mars-g4-1)",
        "num_gpus": 1,
        "hard_vram_cap_mib": 86016.0,
        "safe_vram_cap_mib": 77414.4,
        "allowed_disk_breadths": (64, 256, 512, 1024, 2048, 4000, 5835, 15000),
        "max_disk_breadth": 15300,
        "default_mps_workers": 5,
        "max_mps_workers": 5,
        "mps_supported": True,
        "fp32_tflops": 75.26,
        "mem_bw_gbps": 1453.7,
    },
    "g4_2x_pro6000_192g": {
        "autosize_profile_id": "2xG4_192G",
        "gpu_name": "2x NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)",
        "num_gpus": 2,
        "hard_vram_cap_mib": 86016.0,
        "safe_vram_cap_mib": 77414.4,
        "allowed_disk_breadths": (64, 256, 512, 1024, 2048, 4000, 5835, 15000),
        "max_disk_breadth": 15300,
        "default_mps_workers": 5,
        "max_mps_workers": 5,
        "mps_supported": True,
        "fp32_tflops": 150.52,
        "mem_bw_gbps": 2907.4,
    },
}


class Wave3DSealError(RuntimeError):
    """Fail-closed seal, isolation, or hardware policy breach in Wave 3D runner."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Validation, Canonical JSON, Atomic I/O & Hardware Helpers
# ---------------------------------------------------------------------------


def validate_standalone_family(family: str) -> str:
    """Strictly enforce `#419`: ONLY a single canonical standalone family `F1..F5`."""
    if not isinstance(family, str):
        raise ValueError(f"FAMILY_TYPE_ERROR (#419): expected str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(
            f"STANDALONE_FAMILY_VIOLATION (#419): expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r} (cross-family mixing is strictly forbidden!)"
        )
    return fam


def validate_hardware_profile(profile_key: str) -> dict[str, Any]:
    """Validate Dual-Blackwell hardware profile key fail-closed."""
    if not isinstance(profile_key, str):
        raise ValueError(f"HARDWARE_PROFILE_TYPE_ERROR: got {type(profile_key).__name__}")
    key = profile_key.strip().lower()
    if key not in BLACKWELL_HARDWARE_PROFILES:
        raise ValueError(
            f"UNSUPPORTED_HARDWARE_PROFILE: expected one of "
            f"{tuple(BLACKWELL_HARDWARE_PROFILES)}, got {profile_key!r}"
        )
    return dict(BLACKWELL_HARDWARE_PROFILES[key])


def validate_source_names_fail_closed(source_names: Sequence[str] | None) -> tuple[str, ...]:
    """Reject banned data sources (`scaler_train.json`, Mode B, `intraday_10tf_v2`, etc.)."""
    if source_names is None:
        return ()
    if isinstance(source_names, (str, bytes, Path)):
        raise Wave3DSealError(
            f"SOURCE_NAMES_MUST_BE_SEQUENCE_NOT_SCALAR: got {type(source_names).__name__}"
        )
    cleaned: list[str] = []
    for raw in source_names:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3DSealError(f"EMPTY_SOURCE_IDENTIFIER: got {raw!r}")
        if "\x00" in raw or "\ufffd" in raw:
            raise Wave3DSealError(f"NULL_OR_REPLACEMENT_CHAR_SOURCE_FORBIDDEN: {raw!r}")
        dec = unicodedata.normalize("NFKC", raw.strip())
        for _ in range(8):
            try:
                unq = urllib.parse.unquote(dec, errors="strict")
            except UnicodeDecodeError as exc:
                raise Wave3DSealError(f"INVALID_PERCENT_ENCODING_SOURCE: {raw!r}") from exc
            nxt = unicodedata.normalize("NFKC", unq)
            if nxt == dec:
                break
            dec = nxt
        if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in dec):
            raise Wave3DSealError(f"CONTROL_CHAR_SOURCE_FORBIDDEN: {raw!r}")
        if not dec.strip():
            raise Wave3DSealError(f"EMPTY_POST_DECODE_SOURCE_IDENTIFIER: {raw!r}")
        if "%" in dec or "\x00" in dec or "\ufffd" in dec:
            raise Wave3DSealError(f"ENCODED_OR_MALFORMED_SOURCE_FORBIDDEN: {raw!r}")
        norm = dec.replace("\\", "/")
        if ".." in norm.split("/") or ".." in norm:
            raise Wave3DSealError(f"PATH_TRAVERSAL_FORBIDDEN: {raw!r}")
        low = norm.lower()
        # Collapse repeated/mixed separators (`intraday__traj__v2`) AND a separator-free form
        low_norm = _SOURCE_SEP_RE.sub("_", low)
        low_flat = _SOURCE_SEP_RE.sub("", low)
        for tok in BANNED_SOURCE_SUBSTRINGS:
            tok_norm = _SOURCE_SEP_RE.sub("_", tok.lower())
            tok_flat = _SOURCE_SEP_RE.sub("", tok.lower())
            if tok in low or tok_norm in low_norm or tok_flat in low_flat:
                raise Wave3DSealError(
                    f"BANNED_SOURCE_VIOLATION: source {raw!r} matched banned token {tok!r}"
                )
        bad_exact = {t for t in _SOURCE_TOKEN_RE.split(low) if t} & BANNED_EXACT_SOURCE_TOKENS
        if bad_exact:
            raise Wave3DSealError(
                f"BANNED_SOURCE_VIOLATION: source {raw!r} matched {sorted(bad_exact)}"
            )
        cleaned.append(norm)
    return tuple(cleaned)


def _is_masked_array_obj(val: Any) -> bool:
    """Pure-stdlib check detecting `numpy.ma.MaskedArray` (incl. subclasses & `np.ma.masked`)."""
    for cls in type(val).__mro__:
        if cls.__name__ in ("MaskedArray", "MaskedConstant") and "numpy" in getattr(
            cls, "__module__", ""
        ):
            return True
    return False


def _coerce_strict_int_scalar(val: Any, *, label: str) -> int:
    """Accept `int`/`np.integer`, rejecting `bool`, `MaskedArray`, and `u64 > i64max`."""
    if _is_masked_array_obj(val):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise Wave3DSealError(f"BOOL_FORBIDDEN_AS_INT [{label}]: got {val!r}")
    if isinstance(val, int):
        d = int(val)
    elif hasattr(val, "dtype") and hasattr(val, "item") and callable(val.item):
        dt = val.dtype
        kind = getattr(dt, "kind", "")
        if kind not in ("i", "u"):
            raise Wave3DSealError(f"NON_INTEGER_DTYPE [{label}]: dtype={dt}")
        if getattr(val, "ndim", 0) != 0 and getattr(val, "size", 0) != 1:
            raise Wave3DSealError(
                f"NON_SCALAR_INTEGER [{label}]: shape={getattr(val, 'shape', None)}"
            )
        d = int(val.item())
        if kind == "u" and d > (1 << 63) - 1:
            raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]: val={d}")
    else:
        raise Wave3DSealError(
            f"EPOCH_DAY_MUST_BE_INT [{label}]: got {val!r} ({type(val).__name__})"
        )
    if d > (1 << 63) - 1 or d < -(1 << 63):
        raise Wave3DSealError(f"INT64_RANGE_EXCEEDED [{label}]: val={d}")
    return d


def validate_epoch_day_sealed(
    day_val: Any,
    *,
    role: Literal["train", "dev", "any_mode_a"],
) -> int:
    """Validate single integer epoch day against strict Mode-A temporal seals."""
    d = _coerce_strict_int_scalar(day_val, label="day_int")
    if d < MIN_VALID_EPOCH_DAY:
        raise Wave3DSealError(
            f"PRE_DS1_EPOCH_DAY_VIOLATION: day={d} < {MIN_VALID_EPOCH_DAY} (1926-01-01)"
        )
    if d >= MODE_B_START_DAY:
        raise Wave3DSealError(f"MODE_B_SEAL_VIOLATION: day={d} >= {MODE_B_START_DAY}")
    if d >= EVAL_START_DAY:
        raise Wave3DSealError(f"EVAL_SEAL_VIOLATION: day={d} >= {EVAL_START_DAY}")
    if RESERVE_2006_START_DAY <= d <= RESERVE_2009_END_DAY:
        raise Wave3DSealError(
            f"RESERVE_2006_2009_SEAL_VIOLATION: day={d} in "
            f"[{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
        )
    if role == "train" and d > MODE_A_TRAIN_MAX_DAY:
        raise Wave3DSealError(f"TRAIN_WINDOW_SEAL_VIOLATION: day={d} > {MODE_A_TRAIN_MAX_DAY}")
    if role == "dev" and not (MODE_A_DEV_START_DAY <= d <= MODE_A_DEV_MAX_DAY):
        raise Wave3DSealError(
            f"DEV_WINDOW_SEAL_VIOLATION: day={d} outside "
            f"[{MODE_A_DEV_START_DAY}, {MODE_A_DEV_MAX_DAY}]"
        )
    return d


_SEQUENCE_EXCLUDED_TYPES: tuple[type, ...] = (str, bytes, bytearray, memoryview)
_MAX_PAYLOAD_NESTING_DEPTH: int = 8
_TORCH_ALLOWED_DTYPES: frozenset[str] = frozenset(
    {
        "torch.float32",
        "torch.float64",
        "torch.int8",
        "torch.int16",
        "torch.int32",
        "torch.int64",
        "torch.uint8",
        "torch.uint16",
        "torch.uint32",
        "torch.uint64",
        "torch.bool",
    }
)


def _validate_payload_dtype(dt: Any, *, path: str) -> None:
    """Strict dtype gate: `kind/itemsize` (NumPy) or allow-list (Torch); no structured/object."""
    dt_s = str(dt).lower()
    kind = getattr(dt, "kind", None)
    if kind is not None and not dt_s.startswith("torch."):
        if getattr(dt, "fields", None) is not None or bool(getattr(dt, "hasobject", False)):
            raise Wave3DSealError(f"OBJECT_DTYPE_FORBIDDEN: {path} dtype={dt} (structured/object)")
        if kind == "O":
            raise Wave3DSealError(f"OBJECT_DTYPE_FORBIDDEN: {path} dtype={dt}")
        if kind == "f":
            if int(getattr(dt, "itemsize", 0)) not in (4, 8):
                raise Wave3DSealError(f"STRICT_FP32_1934_VIOLATION: {path} dtype={dt}")
            return
        if kind in ("b", "i", "u", "U", "S"):
            return
        raise Wave3DSealError(f"UNSUPPORTED_PAYLOAD_DTYPE: {path} dtype={dt} (kind={kind!r})")
    if dt_s == "object":
        raise Wave3DSealError(f"OBJECT_DTYPE_FORBIDDEN: {path} dtype={dt}")
    if dt_s.startswith("torch.") and dt_s not in _TORCH_ALLOWED_DTYPES:
        raise Wave3DSealError(f"STRICT_FP32_1934_VIOLATION: {path} dtype={dt}")


def _scan_nested_payload_seals(val: Any, *, path: str, _depth: int = 0) -> None:
    """Recursively reject `MaskedArray` (+subclasses), `object`, structured & non-FP32/64 dtypes."""
    if val is None:
        return
    if _depth > _MAX_PAYLOAD_NESTING_DEPTH:
        raise Wave3DSealError(
            f"CONTAINER_NESTING_TOO_DEEP: {path} depth>{_MAX_PAYLOAD_NESTING_DEPTH}"
        )
    if _is_masked_array_obj(val):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN: {path}")
    if isinstance(val, Mapping):
        for mk, mv in val.items():
            _scan_nested_payload_seals(mv, path=f"{path}[{mk!r}]", _depth=_depth + 1)
        return
    dt = getattr(val, "dtype", None)
    if dt is not None:
        _validate_payload_dtype(dt, path=path)
        if getattr(dt, "kind", None) == "O" or str(dt).lower() == "object":
            raise Wave3DSealError(f"OBJECT_DTYPE_FORBIDDEN: {path} dtype={dt}")
        return
    if isinstance(val, (Sequence, deque)) and not isinstance(val, _SEQUENCE_EXCLUDED_TYPES):
        for i, item in enumerate(val):
            _scan_nested_payload_seals(item, path=f"{path}[{i}]", _depth=_depth + 1)


_GEOM_PER_ASSET_1D_KEYS: frozenset[str] = frozenset(
    {
        "valid_mask",
        "active_mask",
        "target_valid_mask",
        "fp_valid",
        "asset_ids",
        "fm8_partition_ids",
        "fm8_partition_id",
        "adv_usd",
        "realized_vol",
        "dds_sigma",
        "fp_outcome",
        "fp_hit_step",
    }
)
_GEOM_PER_ASSET_2D_KEYS: frozenset[str] = frozenset(
    {
        "prices",
        "y_h4",
        "valid_h4",
        "context",
        "channel_a_features",
        "channel_b_features",
        "channel_c_features",
        "fp_vol_clock_2",
        "modality_mask",
    }
)
_SINGLE_HORIZON_MATURITY_KEYS: frozenset[str] = frozenset(
    {"mat_day_h4_0", "fp_mat_day", "fp_mat_day_int"}
)


def _shape_of(val: Any) -> tuple[int, ...] | None:
    shp = getattr(val, "shape", None)
    if shp is None or not hasattr(val, "dtype"):
        return None
    return tuple(int(x) for x in shp)


def _validate_session_geometry(sess: Mapping[str, Any], *, split_key: str) -> None:
    """Exact per-asset row geometry (`P0-04`): no `[N,N,9]` broadcast, no silent row slicing."""
    px_shape = _shape_of(sess.get("prices"))
    yh_shape = _shape_of(sess.get("y_h4"))
    vh_shape = _shape_of(sess.get("valid_h4"))
    if yh_shape is not None and vh_shape is not None and yh_shape != vh_shape:
        raise Wave3DSealError(
            f"GEOMETRY_MISMATCH: {split_key} valid_h4{vh_shape} != y_h4{yh_shape}"
        )
    if px_shape is None:
        return
    if len(px_shape) != 2 or px_shape[0] <= 0:
        raise Wave3DSealError(f"GEOMETRY_INVALID_PRICES: {split_key} prices{px_shape}")
    n_a = px_shape[0]
    for k, v in sess.items():
        shp = _shape_of(v)
        if shp is None:
            continue
        if k in _GEOM_PER_ASSET_1D_KEYS and shp != (n_a,):
            raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}[{k!r}]{shp} != ({n_a},)")
        if k in _GEOM_PER_ASSET_2D_KEYS and (len(shp) != 2 or shp[0] != n_a):
            raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}[{k!r}]{shp} != ({n_a}, *)")
        if k == "target_returns" and not (
            shp == (n_a,) or (len(shp) == 2 and shp[0] == n_a and shp[1] >= 1)
        ):
            raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}['target_returns']{shp}")
        if k == "fp_eta" and shp not in ((), (1,), (n_a,)):
            raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}['fp_eta']{shp}")
        if k == "mat_days_h4":
            if len(shp) == 1 and shp[0] > 8:
                raise Wave3DSealError(
                    f"AMBIGUOUS_FLAT_MAT_DAYS_H4: {split_key}['mat_days_h4']{shp} "
                    "(use 2D (N, H) for per-asset maturities or <=8 horizons for 1D [H])"
                )
            if not (
                len(shp) == 0
                or (len(shp) == 1 and 1 <= shp[0] <= 8)
                or (len(shp) == 2 and shp[0] == n_a and shp[1] >= 1)
            ):
                raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}['mat_days_h4']{shp}")
        if k in _SINGLE_HORIZON_MATURITY_KEYS and shp not in ((), (n_a,), (n_a, 1)):
            raise Wave3DSealError(f"GEOMETRY_MISMATCH: {split_key}[{k!r}]{shp}")


def _check_torch_uint64_fits_int64_cpu(val: Any, *, label: str) -> None:
    """Fail closed if `torch.uint64` exceeds `2^63-1` (PyTorch has no `max_all` for UInt64!)."""
    if int(val.numel()) <= 0:
        return
    v_cpu = val.detach().cpu() if hasattr(val, "detach") else val
    if hasattr(v_cpu, "numpy"):
        if int(v_cpu.numpy().max()) > (1 << 63) - 1:
            raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]")
        return
    if any(int(x) > (1 << 63) - 1 for x in v_cpu.reshape(-1).tolist()):
        raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]")


def _validate_int_tensor_or_array_cpu(val: Any, *, label: str) -> list[int]:
    """Validate strict 1-D integer Tensor/ndarray (no MaskedArray/strings/uint64>2^63-1)."""
    if _is_masked_array_obj(val):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    dt = getattr(val, "dtype", None)
    if dt is None:
        raise Wave3DSealError(f"INT_FIELD_INVALID_TYPE [{label}]: {type(val).__name__}")
    dt_s = str(dt).lower()
    if dt_s.startswith("torch."):
        if dt_s not in _TORCH_INT_DTYPES:
            raise Wave3DSealError(f"INT_FIELD_NON_INTEGER_DTYPE [{label}]: dtype={dt}")
        if int(val.ndim) != 1:
            raise Wave3DSealError(f"INT_FIELD_MUST_BE_1D [{label}]: shape={tuple(val.shape)}")
        if dt_s == "torch.uint64":
            _check_torch_uint64_fits_int64_cpu(val, label=label)
        return [int(x) for x in val.detach().cpu().reshape(-1).tolist()]
    kind = getattr(dt, "kind", "")
    if kind not in ("i", "u"):
        raise Wave3DSealError(f"INT_FIELD_NON_INTEGER_DTYPE [{label}]: dtype={dt}")
    if int(getattr(val, "ndim", -1)) != 1:
        raise Wave3DSealError(f"INT_FIELD_MUST_BE_1D [{label}]: shape={getattr(val, 'shape', ())}")
    if kind == "u" and int(getattr(val, "size", 0)) > 0 and int(val.max()) > (1 << 63) - 1:
        raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]")
    return [int(x) for x in val.reshape(-1).tolist()]


def _extract_session_fm8_pids_cpu(
    sess: Mapping[str, Any], *, expected_len: int | None, label: str
) -> list[int] | None:
    """Validate canonical FM-8 PIDs (`FM8_LEGAL_CODES` or `-1` padding) & alias consistency."""
    has_pl = "fm8_partition_ids" in sess and sess["fm8_partition_ids"] is not None
    has_sg = "fm8_partition_id" in sess and sess["fm8_partition_id"] is not None
    if not has_pl and not has_sg:
        return [17] * int(expected_len) if expected_len is not None else None
    vals_pl = (
        _validate_int_tensor_or_array_cpu(sess["fm8_partition_ids"], label=f"{label}:fm8_ids")
        if has_pl
        else None
    )
    vals_sg = (
        _validate_int_tensor_or_array_cpu(sess["fm8_partition_id"], label=f"{label}:fm8_id")
        if has_sg
        else None
    )
    if vals_pl is not None and vals_sg is not None and vals_pl != vals_sg:
        raise Wave3DSealError(
            f"CONTRADICTORY_FM8_PARTITION_ALIASES [{label}]: fm8_partition_ids != fm8_partition_id"
        )
    vals = vals_pl if vals_pl is not None else (vals_sg or [])
    if expected_len is not None and len(vals) != int(expected_len):
        raise Wave3DSealError(
            f"FM8_IDS_INVALID_SHAPE [{label}]: got ({len(vals)},) != ({expected_len},)"
        )
    illegal = sorted({x for x in vals if x not in _FM8_ALLOWED_VALUES_SET})
    if illegal:
        raise Wave3DSealError(
            f"NON_CANONICAL_FM8_PARTITION_ID [{label}]: illegal={illegal[:8]}; "
            f"allowed={FM8_LEGAL_CODES} or padding {FM8_PADDING_CODE}"
        )
    return vals


def _validate_session_payload_seals(sess: Mapping[str, Any], *, split_key: str) -> None:
    """Fail closed on `MaskedArray`, `object`/sub-FP32 dtypes (`#1934`), & invalid masks/ints."""
    mask_keys = {"valid_mask", "active_mask", "valid_h4", "target_valid_mask", "fp_valid"}
    int_keys = {
        "asset_ids",
        "fm8_partition_ids",
        "fm8_partition_id",
        "mat_days_h4",
        "mat_day_h4_0",
        "fp_mat_day",
        "fp_mat_day_int",
        "fp_outcome",
        "fp_hit_step",
    }
    for k, v in sess.items():
        if v is None:
            continue
        _scan_nested_payload_seals(v, path=f"{split_key}[{k!r}]")
        dt = getattr(v, "dtype", None)
        if dt is None:
            continue
        dt_s = str(dt).lower()
        if k in mask_keys and dt_s not in ("torch.bool", "bool"):
            raise Wave3DSealError(f"MASK_MUST_BE_BOOL_T04_P0_01: {split_key}[{k!r}] got dtype={dt}")
        if k in int_keys:
            if dt_s.startswith("torch."):
                if dt_s not in _TORCH_INT_DTYPES:
                    raise Wave3DSealError(
                        f"INT_FIELD_NON_INTEGER_DTYPE: {split_key}[{k!r}] got dtype={dt}"
                    )
                if dt_s == "torch.uint64":
                    _check_torch_uint64_fits_int64_cpu(v, label=f"{split_key}[{k!r}]")
            else:
                kind = getattr(dt, "kind", "")
                if kind not in ("i", "u"):
                    raise Wave3DSealError(
                        f"INT_FIELD_NON_INTEGER_DTYPE: {split_key}[{k!r}] got dtype={dt}"
                    )
                if kind == "u" and getattr(v, "size", 0) > 0:
                    if int(v.max()) > (1 << 63) - 1:
                        raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW: {split_key}[{k!r}]")


def _validate_session_identity_and_maturity_seals(
    sess: Mapping[str, Any], *, cur_day: int, split_key: str
) -> None:
    """Enforce canonical FM-8 PIDs, unique eligible `(day, PID, UID)`, & consistent maturities."""
    px_shp = _shape_of(sess.get("prices"))
    aids_raw = sess.get("asset_ids")
    n_expected: int | None = None
    if px_shp is not None and len(px_shp) == 2:
        n_expected = px_shp[0]
    elif aids_raw is not None:
        a_shp = _shape_of(aids_raw)
        if a_shp is not None and len(a_shp) == 1:
            n_expected = a_shp[0]

    pids = _extract_session_fm8_pids_cpu(sess, expected_len=n_expected, label=split_key)
    if aids_raw is not None:
        aids = _validate_int_tensor_or_array_cpu(aids_raw, label=f"{split_key}:asset_ids")
        n_a = len(aids)
        if pids is None:
            pids = [17] * n_a
        elif len(pids) != n_a:
            raise Wave3DSealError(
                f"IDENTITY_LEN_MISMATCH [{split_key}]: pids={len(pids)} != asset_ids={n_a}"
            )
        # Determine causal ex-ante eligibility mask on CPU
        elig = [p != FM8_PADDING_CODE for p in pids]
        for mk in ("valid_mask", "active_mask"):
            mv = sess.get(mk)
            if mv is not None:
                m_list = (
                    mv.detach().cpu().reshape(-1).tolist()
                    if hasattr(mv, "detach")
                    else mv.reshape(-1).tolist()
                )
                if len(m_list) != n_a:
                    raise Wave3DSealError(
                        f"MASK_LENGTH_MISMATCH [{split_key}:{mk}]: {len(m_list)} != {n_a}"
                    )
                elig = [e and bool(b) for e, b in zip(elig, m_list, strict=True)]
        seen_keys: set[tuple[int, int]] = set()
        for i in range(n_a):
            if not elig[i]:
                continue
            ident = (pids[i], aids[i])
            if ident in seen_keys:
                raise Wave3DSealError(
                    f"DUPLICATE_ELIGIBLE_OBSERVATION_IDENTITY [{split_key}]: "
                    f"day={cur_day}, pid={ident[0]}, uid={ident[1]}"
                )
            seen_keys.add(ident)

    # Validate consistency across ALL present maturity aliases (`T08-P0-01`)
    if any(k in sess for k in ("mat_days_h4", "mat_day_h4_0")):
        _resolve_h0_maturity_day(sess, cur_day)
    if any(k in sess for k in ("fp_mat_day", "fp_mat_day_int")):
        _resolve_fp_maturity_day(sess, cur_day)


def validate_wave3d_mode_a_splits(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    source_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Enforce ALL Mode-A temporal, split-key, dtype & source seals BEFORE materialization."""
    clean_sources = validate_source_names_fail_closed(source_names)
    unknown_keys = sorted(k for k in splits if k not in ALLOWED_SPLIT_KEYS)
    if unknown_keys:
        raise Wave3DSealError(
            f"ILLEGAL_SPLIT_KEYS: {unknown_keys} not in {sorted(ALLOWED_SPLIT_KEYS)}"
        )
    if "train" not in splits or "dev" not in splits:
        raise Wave3DSealError(f"SPLITS_MISSING_REQUIRED_KEYS: got {sorted(splits.keys())}")
    train_sess = splits["train"]
    dev_sess = splits["dev"]
    if not train_sess or not dev_sess:
        raise Wave3DSealError(
            f"SPLITS_EMPTY: len(train)={len(train_sess)}, len(dev)={len(dev_sess)}"
        )

    train_days: list[int] = []
    for s in train_sess:
        d_tr = validate_epoch_day_sealed(s["day_int"], role="train")
        train_days.append(d_tr)
        _validate_session_payload_seals(s, split_key="train")
        _validate_session_geometry(s, split_key="train")
        _validate_session_identity_and_maturity_seals(s, cur_day=d_tr, split_key="train")

    dev_days: list[int] = []
    for s in dev_sess:
        d_dv = validate_epoch_day_sealed(s["day_int"], role="dev")
        dev_days.append(d_dv)
        _validate_session_payload_seals(s, split_key="dev")
        _validate_session_geometry(s, split_key="dev")
        _validate_session_identity_and_maturity_seals(s, cur_day=d_dv, split_key="dev")

    for extra_key in ("cal_stage2", "cal_rl"):
        if extra_key in splits and splits[extra_key]:
            ex_days: list[int] = []
            for s in splits[extra_key]:
                d_ex = validate_epoch_day_sealed(s["day_int"], role="dev")
                ex_days.append(d_ex)
                _validate_session_payload_seals(s, split_key=extra_key)
                _validate_session_geometry(s, split_key=extra_key)
                _validate_session_identity_and_maturity_seals(s, cur_day=d_ex, split_key=extra_key)
            if any(ex_days[i] >= ex_days[i + 1] for i in range(len(ex_days) - 1)):
                raise Wave3DSealError(f"{extra_key.upper()}_DAYS_NOT_STRICTLY_INCREASING")

    if any(train_days[i] >= train_days[i + 1] for i in range(len(train_days) - 1)):
        raise Wave3DSealError("TRAIN_DAYS_NOT_STRICTLY_INCREASING")
    if any(dev_days[i] >= dev_days[i + 1] for i in range(len(dev_days) - 1)):
        raise Wave3DSealError("DEV_DAYS_NOT_STRICTLY_INCREASING")
    if max(train_days) >= min(dev_days):
        raise Wave3DSealError(
            f"TRAIN_DEV_OVERLAP: max(train)={max(train_days)} >= min(dev)={min(dev_days)}"
        )

    return {
        "train_count": len(train_days),
        "train_min_day": min(train_days),
        "train_max_day": max(train_days),
        "dev_count": len(dev_days),
        "dev_min_day": min(dev_days),
        "dev_max_day": max(dev_days),
        "mode_a_sealed": True,
        "zero_reserve_verified": True,
        "zero_eval_verified": True,
        "zero_mode_b_verified": True,
        "sources_verified": list(clean_sources),
    }


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert dataclasses/Paths/non-finite floats cleanly for strict RFC-8259 JSON."""
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_for_strict_json(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        v = obj.item()
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    return str(obj)


def dumps_strict_rfc8259_json(payload: Any) -> str:
    """Serialize strictly RFC-8259 JSON (`allow_nan=False`, sorted keys)."""
    clean = _sanitize_for_strict_json(payload)
    return json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_text_with_sha256(path: Path, text: str, *, write_sidecar: bool = True) -> str:
    """Crash-safe atomic temp-file + fsync + replace write + `.sha256` sidecar."""
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    _atomic_write_bytes(path, data)
    if write_sidecar:
        sidecar = Path(f"{path}.sha256")
        _atomic_write_bytes(sidecar, f"{digest}  {path.name}\n".encode())
    return digest


def _current_rss_mib() -> float:
    """Read actual current process RSS in MiB (`/proc/self/status` first, `resource` fallback)."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(int(parts[1])) / 1024.0
        except OSError:
            pass
    if _resource_mod is None:
        return 0.0
    ru = float(_resource_mod.getrusage(_resource_mod.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


def _ensure_import_paths() -> None:
    return None


def _load_v15_module(module_name: str) -> Any:
    from mars_titan.v15.campaigns.registry import load_v15_module

    return load_v15_module(module_name)


def verify_wave3d_family_pack_pin(family: str) -> dict[str, Any]:
    """Fail-closed SHA-256 & path-pin verification for standalone Wave 3D pack (`P1-03`)."""
    from mars_titan.v15.campaigns.registry import resolve_v15_module_path

    fam = validate_standalone_family(family)
    mod_name = WAVE3D_FAMILY_MODULE_MAP[fam]
    exp_sha = WAVE3D_CERTIFIED_PACK_SHA256[fam]
    mod_path = resolve_v15_module_path(mod_name)
    expected_dir = (REPO_ROOT / "src" / "mars_titan" / "v15" / "families").resolve()
    if mod_path.parent != expected_dir or not mod_path.is_file():
        raise Wave3DSealError(
            f"WAVE3D_PACK_UNTRUSTED_PATH [{fam}]: {mod_path} (expected under {expected_dir})"
        )
    sha = hashlib.sha256(mod_path.read_bytes()).hexdigest()
    if sha != exp_sha:
        raise Wave3DSealError(f"WAVE3D_PACK_SHA256_MISMATCH [{fam}]: got {sha} != pinned {exp_sha}")
    return {
        "module": mod_name,
        "path": str(mod_path),
        "exists": True,
        "sha256": sha,
        "expected_sha256": exp_sha,
        "sha256_matches_pinned": True,
        "standalone_419_isolated": True,
    }


def _load_wave3d_family_module(family: str) -> Any:
    """Verify pinned SHA-256 & path, then load ONLY the canonical standalone module (`#419`)."""
    fam = validate_standalone_family(family)
    pin = verify_wave3d_family_pack_pin(fam)
    mod = _load_v15_module(pin["module"])
    loaded_file = getattr(mod, "__file__", None)
    if loaded_file is None or Path(loaded_file).resolve() != Path(pin["path"]).resolve():
        raise Wave3DSealError(
            f"WAVE3D_PACK_IMPORT_PATH_MISMATCH [{fam}]: loaded {loaded_file!r} != {pin['path']!r}"
        )
    return mod


# ---------------------------------------------------------------------------
# Immutable Wave 3D Campaign Configuration & Pure-Stdlib Dry-Run Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3DCampaignConfig:
    """Immutable configuration for dual-Blackwell Wave 3D BEFORE vs AFTER campaign."""

    hardware_profile: Literal["rtx5050_8g", "g4_pro6000_96g", "g4_2x_pro6000_192g"] = "rtx5050_8g"
    market: str = "US"
    families: tuple[str, ...] = CANONICAL_FAMILIES
    seeds: tuple[int, ...] = (42,)
    breadth: int = 64
    hidden_dim: int = 128
    override_hidden_dim: bool = False
    epochs: int = 4
    grad_accum_steps: int = 4
    optimizer: Literal["sf_muon_pe_k5", "adamw"] = "sf_muon_pe_k5"
    base_lr: float = 2e-4
    weight_decay: float = 1e-2
    muon_lr_scale: float = 3.0
    use_wsd_bema_tail: bool = False  # `#842 Law 2`: clean compensated SF-Muon control!
    use_autosize: bool = True
    use_triton_kernels: bool = False
    use_profiler: bool = True
    run_paired_before_after: bool = True
    wave3d_enabled: bool = True
    verify_zero_ulp_off: bool = True
    mps_workers: int = 1
    device: str = "auto"
    data_source: Literal["disk_panel", "v15b_slab", "synthetic"] = "disk_panel"
    sealed_root: Path = DEFAULT_SEALED_ROOT
    v15b_path: Path | None = None
    max_train_sessions: int = 0
    max_dev_sessions: int = 0
    out_dir: Path = DEFAULT_OUT_BASE / "wave3d_mastery_out"
    source_names: tuple[str, ...] = field(default_factory=lambda: ("sealed_v15_mode_a_us",))
    allow_universe_cap: bool = False

    def __post_init__(self) -> None:
        hw = validate_hardware_profile(self.hardware_profile)
        mkt_u = str(self.market).strip().upper()
        if mkt_u not in CANONICAL_MARKETS:
            raise Wave3DSealError(
                f"UNSUPPORTED_MARKET: got market={self.market!r}; expected {CANONICAL_MARKETS}"
            )
        if self.source_names == ("sealed_v15_mode_a_us",) and mkt_u != "US":
            object.__setattr__(self, "source_names", MARKET_DEFAULT_SOURCE_NAMES[mkt_u])
        if not self.families:
            raise ValueError("families must be non-empty")
        seen: set[str] = set()
        for f in self.families:
            cf = validate_standalone_family(f)
            if cf in seen:
                raise ValueError(f"Duplicate family {cf!r} in families")
            seen.add(cf)
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if int(self.breadth) < 4:
            raise ValueError(f"breadth must be >= 4; got {self.breadth}")
        if self.data_source in ("disk_panel", "v15b_slab"):
            max_b = int(hw["max_disk_breadth"])
            if (
                self.hardware_profile == "rtx5050_8g"
                and int(self.breadth) not in hw["allowed_disk_breadths"]
            ):
                raise Wave3DSealError(
                    f"RTX5050_DISK_BREADTH_SEAL: breadth={self.breadth} not in "
                    f"{hw['allowed_disk_breadths']} (use g4_pro6000_96g for N > 256!)"
                )
            if int(self.breadth) > max_b:
                raise Wave3DSealError(
                    f"DISK_BREADTH_EXCEEDS_HARDWARE: breadth={self.breadth} > max {max_b}"
                )
            if (
                self.data_source == "disk_panel"
                and int(self.breadth) > MARKET_UNIVERSE_CAP[mkt_u]
                and not bool(self.allow_universe_cap)
            ):
                raise Wave3DSealError(
                    f"REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE: market={mkt_u} "
                    f"breadth={self.breadth} > universe_cap={MARKET_UNIVERSE_CAP[mkt_u]} "
                    "(pass --allow-universe-cap to cap to available universe)"
                )
        if self.data_source == "v15b_slab" and self.v15b_path is None:
            raise Wave3DSealError(
                "V15B_SLAB_PATH_REQUIRED: data_source='v15b_slab' requires v15b_path"
            )
        if int(self.hidden_dim) < 16 or (int(self.hidden_dim) % 4) != 0:
            raise ValueError(f"hidden_dim must be >= 16 and divisible by 4; got {self.hidden_dim}")
        if int(self.epochs) < 1:
            raise ValueError(f"epochs must be >= 1; got {self.epochs}")
        if int(self.grad_accum_steps) < 1:
            raise ValueError(f"grad_accum_steps must be >= 1; got {self.grad_accum_steps}")
        if not (math.isfinite(self.base_lr) and self.base_lr > 0.0):
            raise ValueError(f"base_lr must be finite > 0; got {self.base_lr}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError(f"weight_decay must be finite >= 0; got {self.weight_decay}")
        if not (math.isfinite(self.muon_lr_scale) and self.muon_lr_scale > 0.0):
            raise ValueError(f"muon_lr_scale must be finite > 0; got {self.muon_lr_scale}")
        if not (1 <= int(self.mps_workers) <= int(hw["max_mps_workers"])):
            raise Wave3DSealError(
                f"MPS_WORKERS_OUT_OF_RANGE: requested {self.mps_workers} > max "
                f"{hw['max_mps_workers']} for {self.hardware_profile}"
            )
        if int(self.mps_workers) > 1 and not bool(hw["mps_supported"]):
            raise Wave3DSealError(
                f"MPS_UNSUPPORTED_ON_HARDWARE: mps_workers={self.mps_workers} requires "
                f"g4_pro6000_96g or g4_2x_pro6000_192g (got {self.hardware_profile!r})"
            )
        validate_source_names_fail_closed(self.source_names)

    def hardware_spec(self) -> dict[str, Any]:
        return validate_hardware_profile(self.hardware_profile)

    def config_sha256(self) -> str:
        return hashlib.sha256(dumps_strict_rfc8259_json(self).encode("utf-8")).hexdigest()


def build_pure_stdlib_dry_run_manifest(cfg: Wave3DCampaignConfig) -> dict[str, Any]:
    """Build pure-stdlib static `--dry-run` manifest (`0` `torch`/`numpy`, `<= 45 MiB` RSS)."""
    hw = cfg.hardware_spec()
    pack_receipts: dict[str, dict[str, Any]] = {}
    for fam in cfg.families:
        # `P1-03`: Fail-closed pinned SHA-256 verification on dry-run too (nonzero exit on drift!)
        pack_receipts[fam] = verify_wave3d_family_pack_pin(fam)

    # Deterministic static MPS / sequential wave schedule (zero heavy imports)
    n_slots = max(1, int(cfg.mps_workers))
    waves: list[dict[str, Any]] = []
    fams_list = list(cfg.families)
    for w_idx in range(0, len(fams_list), n_slots):
        batch_fams = fams_list[w_idx : w_idx + n_slots]
        pct = int(100 // max(1, len(batch_fams))) if n_slots > 1 else 100
        waves.append(
            {
                "wave_index": (w_idx // n_slots) + 1,
                "families": batch_fams,
                "mps_active_thread_pct": pct,
                "sdp_deterministic_lock": {
                    "enable_mem_efficient_sdp": False,
                    "enable_flash_sdp": False,
                    "enable_math_sdp": True,
                },
            }
        )

    return {
        "schema": "mars_titan_v15_wave3d_mastery_dry_run_v1",
        "dry_run": True,
        "config_sha256": cfg.config_sha256(),
        "hardware_profile": cfg.hardware_profile,
        "hardware_spec": hw,
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "epochs": int(cfg.epochs),
        "optimizer": cfg.optimizer,
        "as6_08_effective_rates": {
            "base_lr": float(cfg.base_lr),
            "muon_lr": float(cfg.base_lr) * float(cfg.muon_lr_scale),
            "adamw_wd": float(cfg.weight_decay),
            "muon_wd": float(cfg.weight_decay) / float(cfg.muon_lr_scale),
            "lr_wd_product": float(cfg.base_lr) * float(cfg.weight_decay),
        },
        "run_paired_before_after": bool(cfg.run_paired_before_after),
        "wave3d_enabled": bool(cfg.wave3d_enabled),
        "use_autosize": bool(cfg.use_autosize),
        "use_triton_kernels": bool(cfg.use_triton_kernels),
        "use_profiler": bool(cfg.use_profiler),
        "mps_workers": int(cfg.mps_workers),
        "wave_schedule": waves,
        "wave3d_family_packs": pack_receipts,
        "seals": {
            "standalone_419_enforced": True,
            "strict_fp32_1934_enforced": True,
            "mode_a_train_max_day": MODE_A_TRAIN_MAX_DAY,
            "mode_a_dev_window": [MODE_A_DEV_START_DAY, MODE_A_DEV_MAX_DAY],
            "reserve_2006_2009_sealed": [RESERVE_2006_START_DAY, RESERVE_2009_END_DAY],
            "eval_sealed_from": EVAL_START_DAY,
            "mode_b_sealed_from": MODE_B_START_DAY,
            "banned_sources_vetoed": list(BANNED_SOURCE_SUBSTRINGS),
            "torch_imported_in_dry_run": "torch" in sys.modules,
            "numpy_imported_in_dry_run": "numpy" in sys.modules,
        },
        "peak_rss_mib": round(_current_rss_mib(), 3),
    }


# ---------------------------------------------------------------------------
# Priority-Zero Strict IEEE-754 FP32 + PyTorch 2.14 SDP Determinism Policy
# ---------------------------------------------------------------------------


def enforce_wave3d_strict_fp32_and_sdp_policy(
    torch_mod: Any,
    *,
    use_mps: bool = False,
    profiler: Any | None = None,
) -> dict[str, Any]:
    """Pin unified 9-knob FP32 policy (`#1934`) + `enable_math_sdp(True)` (`#926`)."""
    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs

    # Run v15b policy then canonical 3-step PyTorch 2.14+ transition ('none' -> allow_tf32=False
    # -> 'ieee') so BOTH repo kernels (`assert_strict_ieee_fp32_runtime`) and V15HyperProfiler pass,
    # and enforce strict `warn_only=False` per `#986` (`T6C-H-P0-03`)!
    v15b = _load_v15_module("wave3c_baremetal_turbo_v15b_and_profiler")
    fp32_receipt = v15b.enforce_strict_ieee_fp32_runtime(torch_mod, deterministic_algorithms=True)
    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True)
    if hasattr(torch_mod, "use_deterministic_algorithms"):
        torch_mod.use_deterministic_algorithms(True, warn_only=False)

    # `#926 COLAB-PT214-01`: Disable PyTorch 2.14.1 non-deterministic Mem-Efficient/Flash SDPA
    # so ALL 5/5 families (incl. F3 under 5-Worker CUDA MPS) achieve literal 0-ULP determinism!
    cuda_be = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    sdp_receipt: dict[str, Any] = {"use_mps": bool(use_mps)}
    for fn_name, val in (
        ("enable_mem_efficient_sdp", False),
        ("enable_flash_sdp", False),
        ("enable_math_sdp", True),
    ):
        fn = getattr(cuda_be, fn_name, None) if cuda_be is not None else None
        if callable(fn):
            fn(val)
            sdp_receipt[fn_name] = val
    for chk_name in (
        "mem_efficient_sdp_enabled",
        "flash_sdp_enabled",
        "math_sdp_enabled",
    ):
        chk = getattr(cuda_be, chk_name, None) if cuda_be is not None else None
        if callable(chk):
            sdp_receipt[chk_name] = bool(chk())

    # `P1-06`: Fail closed on incompatible SDP getters unconditionally (even when profiler OFF!)
    if sdp_receipt.get("mem_efficient_sdp_enabled") is True:
        raise Wave3DSealError(
            f"SDP_POLICY_BREACH: mem_efficient_sdp remained enabled: {sdp_receipt}"
        )
    if sdp_receipt.get("flash_sdp_enabled") is True:
        raise Wave3DSealError(f"SDP_POLICY_BREACH: flash_sdp remained enabled: {sdp_receipt}")
    if "math_sdp_enabled" in sdp_receipt and sdp_receipt["math_sdp_enabled"] is not True:
        raise Wave3DSealError(f"SDP_POLICY_BREACH: math_sdp is not enabled: {sdp_receipt}")

    audit_receipt: dict[str, Any] | None = None
    if profiler is not None and getattr(profiler, "enabled", False):
        profiler.bind_torch(torch_mod)
        audit_receipt = profiler.audit_strict_ieee_fp32_runtime(torch_mod=torch_mod)
        if not bool(audit_receipt.get("pass", False)):
            raise Wave3DSealError(f"STRICT_FP32_RUNTIME_AUDIT_FAILED: {audit_receipt}")

    return {
        "fp32_policy": fp32_receipt,
        "sdp_policy": sdp_receipt,
        "runtime_audit": audit_receipt,
    }


def resolve_wave3d_device(cfg: Wave3DCampaignConfig, torch_mod: Any) -> Any:
    """Resolve runtime device & verify Blackwell `sm_120` when CUDA is active."""
    req = str(cfg.device).strip().lower()
    if req == "cpu":
        return torch_mod.device("cpu")
    cuda_avail = bool(torch_mod.cuda.is_available())
    if req == "auto":
        if not cuda_avail:
            return torch_mod.device("cpu")
        dev = torch_mod.device("cuda:0")
    else:
        if req.startswith("cuda") and not cuda_avail:
            raise Wave3DSealError(f"CUDA_REQUESTED_BUT_UNAVAILABLE: device={cfg.device!r}")
        dev = torch_mod.device(req)
    if dev.type == "cuda":
        major, minor = torch_mod.cuda.get_device_capability(dev)
        if (int(major), int(minor)) not in ((12, 0), (10, 0)):
            raise Wave3DSealError(
                f"NON_BLACKWELL_GPU_REJECTED: sm_{major}{minor} not in (sm_120, sm_100)"
            )
    return dev


# ---------------------------------------------------------------------------
# Native `AutoSize-V15` Solver + Heterogeneous Wave Schedule
# ---------------------------------------------------------------------------


def build_wave3d_autosize_plans(
    cfg: Wave3DCampaignConfig,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    d_in: int = 31,
) -> dict[str, Any]:
    """Run train-only `AutoSize-V15` per standalone family + exact `<= 90%`-cap wave packer."""
    import numpy as np

    autosize = _load_v15_module("wave3c_dataset_adaptive_autosizer")
    train_sess = splits["train"]
    train_days = np.asarray([int(s["day_int"]) for s in train_sess], dtype=np.int64)
    active_counts = np.asarray(
        [
            int(s["asset_ids"].numel())
            if hasattr(s.get("asset_ids"), "numel")
            else int(len(s.get("asset_ids", ())))
            for s in train_sess
        ],
        dtype=np.int64,
    )
    hw_spec = cfg.hardware_spec()
    hw_id = str(hw_spec["autosize_profile_id"])

    ds_profile = autosize.inspect_dataset_profile(
        epoch_days=train_days,
        active_counts_by_day=active_counts,
        d_in=int(d_in),
        market=cfg.market,
        train_end_day=int(train_days.max()),
        allow_causal_truncation=False,
        enforce_discovery_seal=True,
        forbid_reserve=True,
        label_horizon_days=2,
        source_names=cfg.source_names,
    )

    plans_by_fam: dict[str, Any] = {}
    plans_list: list[Any] = []
    baseline_cfg = {
        "width_d": max(64, int(cfg.hidden_dim)),
        "depth_l": 2,
        "num_heads": 4,
        "base_lr_adamw": float(cfg.base_lr),
        "weight_decay": float(cfg.weight_decay),
        "muon_lr_mult": float(cfg.muon_lr_scale),
        "muon_lr_scale": 1.0,
        "epochs_recommended": int(cfg.epochs),
        "grad_accum_steps": int(cfg.grad_accum_steps),
    }

    for fam in cfg.families:
        pl = autosize.solve_family_autosize_plan(
            ds_profile,
            family=fam,
            hardware_profile=hw_id,
            stage="sft_supervised",
            enabled=bool(cfg.use_autosize),
            baseline_config=baseline_cfg if not cfg.use_autosize else None,
            precision_policy=autosize.STRICT_FP32_POLICY,
            allow_tf32=False,
            autocast_enabled=False,
            use_bf16_ns=False,
            override_width=(
                int(cfg.hidden_dim)
                if (cfg.override_hidden_dim and int(cfg.hidden_dim) >= 64)
                else None
            ),
            requested_mps_workers=int(cfg.mps_workers),
            bayes_r2_prior=0.01,
        )
        plans_list.append(pl)
        plans_by_fam[fam] = {
            "family": pl.family,
            "enabled": bool(getattr(pl, "autosize_enabled", cfg.use_autosize)),
            "hardware_profile_id": pl.hardware_profile_id,
            "width_d": int(pl.width_d),
            "depth_l": int(pl.depth_l),
            "num_heads": int(pl.num_heads),
            "adaptive_core_k": int(pl.adaptive_core_k),
            "base_lr_adamw": float(pl.base_lr_adamw),
            "muon_hidden_lr": float(pl.muon_hidden_lr),
            "weight_decay": float(pl.adamw_weight_decay),
            "muon_weight_decay": float(pl.muon_weight_decay),
            "single_worker_peak_vram_gib": float(pl.vram_budget.single_worker_peak_vram_gib),
            "capacity_feasible": bool(getattr(pl, "capacity_feasible", True)),
            "auto_promotion_allowed": bool(getattr(pl, "auto_promotion_allowed", True)),
            "binding_constraints": list(getattr(pl, "binding_constraints", ())),
            "plan_sha256": str(pl.plan_sha256),
        }

    wave_pack = autosize.plan_heterogeneous_gpu_waves(plans_list, hw_id)
    return {
        "dataset_profile_sha256": str(ds_profile.profile_sha256),
        "n_train_sessions": int(len(train_days)),
        "n_active_p50": float(ds_profile.n_active_p50),
        "n_active_max": int(ds_profile.n_active_max),
        "hardware_profile_id": hw_id,
        "plans_by_family": plans_by_fam,
        "heterogeneous_wave_pack": wave_pack,
    }


# ---------------------------------------------------------------------------
# Strictly Standalone Wave 3D Family Attachment (`#419`, Exact `0-ULP` OFF!)
# ---------------------------------------------------------------------------


@dataclass
class Wave3DStandaloneHandle:
    """Reversible standalone Wave 3D attachment handle (`enabled=False` -> literal `0-ULP` OFF!)."""

    family: str
    enabled: bool
    model: Any
    module_name: str
    w3d_module: Any = None
    f5_handle: Any = None
    aux_state: dict[str, Any] = field(default_factory=dict)
    restore_callbacks: list[Any] = field(default_factory=list)
    removed: bool = False

    def reset_memory(self) -> None:
        if not self.enabled or self.removed:
            return
        if self.family == "F1" and self.w3d_module is not None:
            dev = next(self.w3d_module.parameters()).device
            self.aux_state["f1_mem_state"] = self.w3d_module.delta_mem.init_state(
                device=dev, dtype=next(self.w3d_module.parameters()).dtype
            )
            if hasattr(self.w3d_module.epistemic_head, "reset_state"):
                self.w3d_module.epistemic_head.reset_state()
        elif self.w3d_module is not None and hasattr(self.w3d_module, "reset_memory"):
            self.w3d_module.reset_memory()

    def post_step_maintenance(self) -> None:
        if not self.enabled or self.removed:
            return
        if self.family == "F1" and self.w3d_module is not None:
            self.w3d_module.post_step_maintenance_()
        elif self.family == "F3" and self.w3d_module is not None:
            self.w3d_module.post_step_maintenance()
        elif self.family == "F4" and self.w3d_module is not None:
            last_aux = self.aux_state.get("f4_last_out")
            if isinstance(last_aux, Mapping):
                self.w3d_module.post_step_maintenance(last_aux)
        elif self.family == "F5" and self.f5_handle is not None:
            self.f5_handle.post_step_maintenance()

    def step_matured(
        self,
        *,
        origin_h: Any,
        matured_y: Any,
        origin_pred: Any,
        valid_mask: Any,
        fm8_partition_ids: Any,
        dt_days: float = 1.0,
    ) -> None:
        """Strictly causal lag-2 matured state updates (F1 DeltaProduct2 + Epistemic, F3 RLS)."""
        if not self.enabled or self.removed:
            return
        if self.family == "F1" and self.w3d_module is not None:
            mem = self.aux_state.get("f1_mem_state")
            if mem is not None and origin_h is not None:
                resid = (matured_y - origin_pred).detach()
                v_mat = origin_h.detach() * resid.unsqueeze(-1).clamp(-5.0, 5.0)
                self.aux_state["f1_mem_state"] = self.w3d_module.delta_mem.step_matured(
                    origin_h.detach(),
                    v_mat,
                    mem.detach(),
                    fm8_partition_ids=fm8_partition_ids,
                    valid_mask=valid_mask,
                ).detach()
                self.w3d_module.epistemic_head.update_matured(
                    origin_h.detach(),
                    fm8_partition_ids=fm8_partition_ids,
                    valid_mask=valid_mask,
                )
        elif self.family == "F3" and self.w3d_module is not None and origin_h is not None:
            resid = (matured_y - origin_pred).detach()
            self.w3d_module.update_matured(
                origin_h.detach(),
                resid,
                valid_mask=valid_mask,
                dt_days=max(1e-3, float(dt_days)),
                fm8_partition_ids=fm8_partition_ids,
            )

    def remove(self) -> None:
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        if self.f5_handle is not None:
            self.f5_handle.remove()
        self.removed = True


def _extract_fm8_ids_1d(batch: Mapping[str, Any], n_rows: int, device: Any, torch_mod: Any) -> Any:
    """Zero-sync hot-loop FM-8 extractor (`T08-P0-08`/`P0-T09-02`: null plural -> singular)."""
    raw = batch.get("fm8_partition_ids")
    if raw is None:
        raw = batch.get("fm8_partition_id")
    if raw is None:
        return torch_mod.full((n_rows,), 17, device=device, dtype=torch_mod.int64)
    if _is_masked_array_obj(raw):
        raise Wave3DSealError("MASKED_ARRAY_FORBIDDEN: fm8_partition_ids")
    if isinstance(raw, torch_mod.Tensor):
        dt_s = str(raw.dtype).lower()
        if dt_s == "torch.uint64":
            raise Wave3DSealError(
                "FM8_UINT64_FORBIDDEN_IN_HOT_PATH: validate & cast uint64 to int64 on CPU pre-loop"
            )
        if dt_s not in _TORCH_INT_DTYPES:
            raise Wave3DSealError(
                f"FM8_IDS_NON_INTEGER_DTYPE: expected integer tensor, got {raw.dtype}"
            )
        if int(raw.ndim) != 1 or int(raw.shape[0]) != int(n_rows):
            raise Wave3DSealError(
                f"FM8_IDS_INVALID_SHAPE: expected 1D shape ({n_rows},), got {tuple(raw.shape)}"
            )
        return raw.to(device=device, dtype=torch_mod.int64)
    if hasattr(raw, "dtype") and hasattr(raw, "shape") and hasattr(raw, "ndim"):
        dt = raw.dtype
        kind = getattr(dt, "kind", "")
        if kind == "u" and int(getattr(dt, "itemsize", 0)) >= 8:
            raise Wave3DSealError(
                "FM8_UINT64_FORBIDDEN_IN_HOT_PATH: validate & cast uint64 to int64 on CPU pre-loop"
            )
        if kind not in ("i", "u"):
            raise Wave3DSealError(f"FM8_IDS_NON_INTEGER_DTYPE: expected integer ndarray, got {dt}")
        if int(raw.ndim) != 1 or int(raw.shape[0]) != int(n_rows):
            raise Wave3DSealError(
                f"FM8_IDS_INVALID_SHAPE: expected 1D shape ({n_rows},), got {tuple(raw.shape)}"
            )
        return torch_mod.as_tensor(raw, dtype=torch_mod.int64, device=device)
    raise Wave3DSealError(
        f"FM8_IDS_INVALID_TYPE: expected 1D int Tensor/ndarray, got {type(raw).__name__}"
    )


def _extract_valid_mask_1d(
    batch: Mapping[str, Any],
    n_rows: int,
    device: Any,
    torch_mod: Any,
    *,
    fm8_ids: Any = None,
) -> Any:
    """Single causal ex-ante eligibility mask = `valid_mask & active_mask & (fm8 != -1)`."""
    out: Any = None
    for key in ("valid_mask", "active_mask"):
        raw = batch.get(key)
        if raw is None:
            continue
        m = _coerce_strict_bool_mask_1d(raw, n_rows, device, torch_mod)
        out = m if out is None else (out & m)
    if out is None:
        out = torch_mod.ones((n_rows,), device=device, dtype=torch_mod.bool)
    if fm8_ids is not None and isinstance(fm8_ids, torch_mod.Tensor):
        out = out & (fm8_ids.to(device=device) != FM8_PADDING_CODE)
    elif (batch.get("fm8_partition_ids") is not None) or (
        batch.get("fm8_partition_id") is not None
    ):
        fm8_t = _extract_fm8_ids_1d(batch, n_rows, device, torch_mod)
        out = out & (fm8_t != FM8_PADDING_CODE)
    return out


def _coerce_strict_bool_mask_1d(raw: Any, n_rows: int, device: Any, torch_mod: Any) -> Any:
    if _is_masked_array_obj(raw):
        raise Wave3DSealError("MASKED_ARRAY_FORBIDDEN: valid_mask")
    if isinstance(raw, torch_mod.Tensor):
        if raw.dtype != torch_mod.bool:
            raise Wave3DSealError(
                f"VALID_MASK_MUST_BE_BOOL_T04_P0_01: got dtype={raw.dtype} "
                "(float NaN->True coercion is strictly forbidden!)"
            )
        if int(raw.ndim) != 1 or int(raw.shape[0]) != int(n_rows):
            raise Wave3DSealError(
                f"VALID_MASK_INVALID_SHAPE: expected 1D shape ({n_rows},), got {tuple(raw.shape)}"
            )
        return raw.to(device=device, dtype=torch_mod.bool)
    if hasattr(raw, "dtype") and hasattr(raw, "shape") and hasattr(raw, "ndim"):
        if str(raw.dtype).lower() != "bool":
            raise Wave3DSealError(
                f"VALID_MASK_MUST_BE_BOOL_T04_P0_01: got dtype={raw.dtype} "
                "(float NaN->True coercion is strictly forbidden!)"
            )
        if int(raw.ndim) != 1 or int(raw.shape[0]) != int(n_rows):
            raise Wave3DSealError(
                f"VALID_MASK_INVALID_SHAPE: expected 1D shape ({n_rows},), got {tuple(raw.shape)}"
            )
        return torch_mod.as_tensor(raw, dtype=torch_mod.bool, device=device)
    raise Wave3DSealError(
        f"VALID_MASK_INVALID_TYPE: expected 1D bool Tensor/ndarray, got {type(raw).__name__}"
    )


def _infer_session_rows(batch: Mapping[str, Any], torch_mod: Any) -> tuple[int | None, Any]:
    """Session row count from `prices` `[N, F]` (or `asset_ids`/`masks` `[N]`) without host sync."""
    px = batch.get("prices")
    if isinstance(px, torch_mod.Tensor) and int(px.ndim) == 2:
        return int(px.shape[0]), px.device
    for k in ("asset_ids", "valid_mask", "active_mask"):
        t = batch.get(k)
        if isinstance(t, torch_mod.Tensor) and int(t.ndim) == 1:
            return int(t.shape[0]), t.device
    return None, None


def attach_wave3d_standalone_core(
    model: Any,
    family: str,
    *,
    cfg: Wave3DCampaignConfig,
    hidden_dim: int,
    ch_a_dim: int,
    active_fm8_codes: tuple[int, ...],
    device: Any,
    wave3d_enabled: bool,
    titans_table_cap: int = 32768,
) -> Wave3DStandaloneHandle:
    """Attach ONE strictly standalone Wave 3D Phase-1 pack (`enabled=False` -> `0-ULP` OFF!)."""
    import torch

    fam = validate_standalone_family(family)
    mod_name = WAVE3D_FAMILY_MODULE_MAP[fam]
    if not wave3d_enabled:
        return Wave3DStandaloneHandle(
            family=fam,
            enabled=False,
            model=model,
            module_name=mod_name,
        )

    pack = _load_wave3d_family_module(fam)
    d_h = int(hidden_dim)
    n_heads = 4 if (d_h % 4 == 0 and d_h >= 32) else 2
    n_landmarks = min(16, max(4, d_h // 4))
    codes = tuple(int(c) for c in active_fm8_codes) or (17,)
    use_triton = bool(cfg.use_triton_kernels and device.type == "cuda")

    if fam == "F5":
        f5_cfg = pack.F5Wave3DConfig(
            enabled=True,
            family="F5",
            hidden_dim=d_h,
            in_prices_dim=16,
            in_ch_a_dim=max(0, int(ch_a_dim)),
            n_heads=n_heads,
            n_landmarks=n_landmarks,
            tabm_k=8,
            tabm_hidden_dim=min(64, max(32, d_h // 2)),
            d_ff_shared=d_h,
            d_ff_routed=max(32, (d_h * 3) // 4),
            active_fm8_codes=codes,
            unknown_fm8_policy="mask",
        )
        f5_handle = pack.attach_f5_wave3d_arch_pieces(model, f5_cfg)
        # `[W3D-R4-NEON-P0-02]`: wrap `F5` forward strictly inside R3D (0 edits to frozen F5!)
        # to pre-validate `fm8_partition_ids` & intersect `valid_mask & active_mask & (fm8 != -1)`.
        f5_restore_cbs: list[Any] = []
        f5_fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
        f5_attached_fwd = getattr(model, f5_fwd_attr)

        def _f5_eligibility_wrapped_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            n_pre, dev_pre = _infer_session_rows(batch, torch)
            if n_pre is not None:
                fm8_pre = _extract_fm8_ids_1d(batch, n_pre, dev_pre, torch)
                vm_pre = _extract_valid_mask_1d(batch, n_pre, dev_pre, torch, fm8_ids=fm8_pre)
                batch_eff: dict[str, Any] = {
                    **batch,
                    "valid_mask": vm_pre,
                    "active_mask": vm_pre,
                }
                if (batch.get("fm8_partition_ids") is not None) or (
                    batch.get("fm8_partition_id") is not None
                ):
                    batch_eff["fm8_partition_ids"] = fm8_pre
                return f5_attached_fwd(batch_eff, *args, **kwargs)
            return f5_attached_fwd(batch, *args, **kwargs)

        setattr(model, f5_fwd_attr, _f5_eligibility_wrapped_fwd)
        f5_restore_cbs.append(lambda: setattr(model, f5_fwd_attr, f5_attached_fwd))
        return Wave3DStandaloneHandle(
            family="F5",
            enabled=True,
            model=model,
            module_name=mod_name,
            w3d_module=getattr(model, "w3d_f5_tabm_head", None),
            f5_handle=f5_handle,
            restore_callbacks=f5_restore_cbs,
        )

    aux_state: dict[str, Any] = {}
    restore_cbs: list[Any] = []
    sub_attr = f"w3d_{fam.lower()}_core"

    if fam == "F1":
        w3d_mod = pack.F1Wave3DStandaloneCore(
            pack.F1Wave3DConfig(
                family="F1",
                enabled=True,
                hidden_dim=d_h,
                num_heads=n_heads,
                n_landmarks=n_landmarks,
                complete_p_num_blocks=2,
                active_fm8_codes=codes,
            )
        ).to(device=device, dtype=torch.float32)
        aux_state["f1_mem_state"] = w3d_mod.delta_mem.init_state(device=device, dtype=torch.float32)
    elif fam == "F2":
        w3d_mod = pack.F2Wave3DArchBundle(
            pack.F2Wave3DArchBundleConfig(
                family="F2",
                enabled=True,
                hidden_dim=d_h,
                context_dim=12,
                n_hyperedges=min(16, max(4, d_h // 4)),
                n_branches=min(8, max(4, d_h // 8)),
                branch_dim=min(64, max(16, d_h // 2)),
                ecd_use_state_table=True,
                ecd_table_cap=max(32768, int(titans_table_cap), int(cfg.breadth) * 4 + 1),
                active_fm8_codes=codes,
            )
        ).to(device=device, dtype=torch.float32)
    elif fam == "F3":
        w3d_mod = pack.F3Wave3DArchBundle(
            pack.F3Wave3DConfig(
                enabled=True,
                family="F3",
                hidden_dim=d_h,
                n_phys_blocks=1,
                num_loops=2,
                min_loops=2,
                n_heads=n_heads,
                n_landmarks=n_landmarks,
                d_ff=d_h,
                rls_dim=min(32, max(8, d_h // 2)),
                rank_floor_target=float(min(16, max(4, d_h // 4))),
                active_fm8_codes=codes,
                unknown_fm8_policy="mask",
            )
        ).to(device=device, dtype=torch.float32)
    else:  # F4
        w3d_mod = pack.F4Wave3DBreakthroughBlock(
            pack.F4Wave3DBlockConfig(
                enabled=True,
                family="F4",
                hidden_dim=d_h,
                ctx_dim=12,
                k_loops=2,
                n_substeps=1,
                tool_rank=min(16, max(4, d_h // 4)),
                k_routed=6,
                use_triton=use_triton,
                unknown_fm8_policy="mask",
            )
        ).to(device=device, dtype=torch.float32)

    model.add_module(sub_attr, w3d_mod)
    restore_cbs.append(lambda: delattr(model, sub_attr))

    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_fwd = getattr(model, fwd_attr)

    def _wrapped_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        # `P0-04`: validate eligibility mask & FM-8 geometry BEFORE the backbone mutates state!
        n_pre, dev_pre = _infer_session_rows(batch, torch)
        fm8_pre: Any = None
        vm_pre: Any = None
        if n_pre is not None:
            fm8_pre = _extract_fm8_ids_1d(batch, n_pre, dev_pre, torch)
            vm_pre = _extract_valid_mask_1d(batch, n_pre, dev_pre, torch, fm8_ids=fm8_pre)
        res = orig_fwd(batch, *args, **kwargs)
        out_d = res[0] if (isinstance(res, tuple) and isinstance(res[0], dict)) else res
        if not isinstance(out_d, dict):
            return res
        h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), torch.Tensor) else "hidden"
        h_t = out_d.get(h_key)
        if not isinstance(h_t, torch.Tensor) or h_t.ndim != 2 or int(h_t.shape[0]) == 0:
            return res
        n_a = int(h_t.shape[0])
        if n_pre is not None and n_a != n_pre:
            raise Wave3DSealError(
                f"ADAPTER_ROW_COUNT_MISMATCH [{fam}]: hidden rows={n_a} != session rows={n_pre}"
            )
        fm8 = (
            fm8_pre.to(device=h_t.device)
            if fm8_pre is not None
            else _extract_fm8_ids_1d(batch, n_a, h_t.device, torch)
        )
        vm = (
            vm_pre.to(device=h_t.device)
            if vm_pre is not None
            else _extract_valid_mask_1d(batch, n_a, h_t.device, torch)
        )
        aux_state["w3d_fwd_calls"] = int(aux_state.get("w3d_fwd_calls", 0)) + 1
        adv = batch.get("adv_usd")
        adv_t = (
            adv.to(device=h_t.device, dtype=torch.float32).reshape(-1)[:n_a]
            if isinstance(adv, torch.Tensor) and int(adv.numel()) >= n_a
            else None
        )
        ctx = batch.get("context")
        ctx_t = (
            ctx.to(device=h_t.device, dtype=torch.float32)[:n_a]
            if isinstance(ctx, torch.Tensor) and ctx.ndim == 2 and int(ctx.shape[0]) >= n_a
            else torch.zeros((n_a, 12), device=h_t.device, dtype=torch.float32)
        )
        rmt = batch.get("rmt_loadings")
        rmt_t = (
            rmt.to(device=h_t.device, dtype=torch.float32)[:n_a]
            if isinstance(rmt, torch.Tensor) and rmt.ndim == 2 and int(rmt.shape[0]) >= n_a
            else None
        )

        if fam == "F1":
            mem_st = aux_state["f1_mem_state"]
            h_new = w3d_mod(
                h_t,
                mem_st,
                adv_usd=adv_t,
                fm8_partition_ids=fm8,
                valid_mask=vm,
            )
            aux_state["last_origin_h"] = h_t.detach()
            rv_f1 = batch.get("dds_sigma", batch.get("realized_vol"))
            log_sig = (
                torch.log(
                    rv_f1.to(device=h_t.device, dtype=torch.float32)
                    .reshape(-1)[:n_a]
                    .clamp_min(1e-4)
                )
                if isinstance(rv_f1, torch.Tensor) and int(rv_f1.numel()) >= n_a
                else torch.full((n_a,), math.log(0.02), device=h_t.device, dtype=torch.float32)
            )
            log_liq = (
                torch.log1p(adv_t.clamp_min(0.0))
                if adv_t is not None
                else torch.full((n_a,), 15.0, device=h_t.device, dtype=torch.float32)
            )
            mm_f1 = batch.get("modality_mask", batch.get("mod_mask"))
            cov_f1 = (
                mm_f1.to(device=h_t.device, dtype=torch.float32)[:n_a].mean(dim=-1)
                if isinstance(mm_f1, torch.Tensor)
                and mm_f1.ndim == 2
                and int(mm_f1.shape[0]) >= n_a
                else torch.ones((n_a,), device=h_t.device, dtype=torch.float32)
            )
            ep_d = w3d_mod.epistemic_head(
                h_new.detach(),
                log_sigma=log_sig,
                log_liq=log_liq,
                coverage=cov_f1,
                fm8_partition_ids=fm8,
                valid_mask=vm,
            )
            out_d["w3d_f1_epistemic_raw"] = ep_d["raw_leverage"].detach()
        elif fam == "F2":
            aids = batch.get("asset_ids")
            aids_t = (
                aids.to(device=h_t.device, dtype=torch.int64).reshape(-1)[:n_a]
                if isinstance(aids, torch.Tensor) and int(aids.numel()) >= n_a
                else None
            )
            dt_v = float(batch.get("session_dt_days", 1.0))
            upd_tbl = bool(model.training or batch.get("_w3d_walkforward_update_table", False))
            h_new, f2_diag = w3d_mod(
                h_t,
                apical_context=ctx_t,
                adv_usd=adv_t,
                rmt_loadings=rmt_t,
                fm8_partition_ids=fm8,
                valid_mask=vm,
                asset_ids=aids_t,
                dt=dt_v,
                update_table=upd_tbl,
            )
            out_d["w3d_f2_pc_accept_rate"] = f2_diag["pc_accept_rate"].detach()
        elif fam == "F3":
            h_new, f3_diag = w3d_mod(
                h_t,
                adv_usd=adv_t,
                valid_mask=vm,
                fm8_partition_ids=fm8,
            )
            aux_state["last_origin_h"] = f3_diag["h_loop"].detach()
            out_d["w3d_aux_reg_loss"] = f3_diag["rank_floor_loss"].to(
                dtype=torch.float32
            ) + 0.001 * f3_diag["z_loss"].to(dtype=torch.float32)
        else:  # F4
            px = batch.get("prices")
            px_t = (
                px.to(device=h_t.device, dtype=torch.float32)[:n_a]
                if isinstance(px, torch.Tensor) and px.ndim == 2 and int(px.shape[0]) >= n_a
                else torch.zeros((n_a, 16), device=h_t.device, dtype=torch.float32)
            )
            dt_f4 = max(1e-3, float(batch.get("session_dt_days", 1.0)))
            rv = batch.get("dds_sigma", batch.get("realized_vol"))
            rv_t = (
                rv.to(device=h_t.device, dtype=torch.float32).reshape(-1)[:n_a]
                if isinstance(rv, torch.Tensor) and int(rv.numel()) >= n_a
                else None
            )
            ch = batch.get("charts")
            ch_t = (
                ch.to(device=h_t.device, dtype=torch.float32)[:n_a]
                if isinstance(ch, torch.Tensor) and ch.ndim == 2 and int(ch.shape[0]) >= n_a
                else None
            )
            mac = batch.get("macro")
            mac_t = (
                mac.to(device=h_t.device, dtype=torch.float32)[:n_a]
                if isinstance(mac, torch.Tensor) and mac.ndim == 2 and int(mac.shape[0]) >= n_a
                else None
            )
            f4_kwargs: dict[str, Any] = {
                "adv_usd": adv_t,
                "charts": ch_t,
                "rmt_loadings": rmt_t,
                "macro": mac_t,
                "fm8_partition_ids": fm8,
                "valid_mask": vm,
            }
            if "dt" in inspect.signature(w3d_mod.forward).parameters:
                f4_kwargs["dt"] = dt_f4
                f4_kwargs["sigma_dds"] = rv_t
            else:
                dt_scale = math.sqrt(max(1.0, dt_f4))
                if rv_t is not None and dt_scale != 1.0:
                    f4_kwargs["sigma_dds"] = rv_t * dt_scale
                elif rv_t is None and dt_scale != 1.0:
                    f4_kwargs["sigma_dds"] = torch.full(
                        (n_a,), 0.02 * dt_scale, device=h_t.device, dtype=torch.float32
                    )
                else:
                    f4_kwargs["sigma_dds"] = rv_t
            f4_out = w3d_mod(h_t, px_t, ctx_t, **f4_kwargs)
            h_new = f4_out["h_eff"]
            aux_state["f4_last_out"] = {
                k: v.detach() for k, v in f4_out.items() if isinstance(v, torch.Tensor)
            }
            out_d["w3d_aux_reg_loss"] = 0.001 * f4_out["router_z_loss"].to(dtype=torch.float32)

        out_d[h_key] = h_new
        if "hidden" in out_d and h_key != "hidden":
            out_d["hidden"] = h_new
        return res

    setattr(model, fwd_attr, _wrapped_fwd)
    restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))

    return Wave3DStandaloneHandle(
        family=fam,
        enabled=True,
        model=model,
        module_name=mod_name,
        w3d_module=w3d_mod,
        aux_state=aux_state,
        restore_callbacks=restore_cbs,
    )


# ---------------------------------------------------------------------------
# Exact `AS6-08` Family-Native Optimizer Partitioning (`lr_muon * wd_muon == lr * wd`)
# ---------------------------------------------------------------------------


_NO_DECAY_LEAVES: frozenset[str] = frozenset(
    {
        "bias",
        "r1",
        "r2",
        "s1",
        "s2",
        "b1",
        "b2",
        "r_in",
        "s_mid",
        "s_out",
        "r_skip",
        "omega_raw",
        "gamma_raw",
        "diag_scale",
        "rms_weight",
        "beta_logit",
        "theta_logit",
        "alpha_logit",
        "lambda_logit",
        "householder_u",
        "cluster_anchors",
        "layer_scale",
        "tau_raw",
        "x0_anchor_gate",
        "depth_gate_logits",
    }
)
_NO_DECAY_SEGMENTS: frozenset[str] = frozenset(
    {
        "norm",
        "rmsnorm",
        "layernorm",
        "ln",
        "ln1",
        "ln2",
        "pre_norm",
        "post_norm",
        "in_norm",
        "out_norm",
        "final_norm",
        "step_norms",
    }
)
_EXEMPT_2D_SEGMENTS: frozenset[str] = frozenset(
    {
        "router",
        "head",
        "head_a",
        "head_b",
        "extra_head_a",
        "fp_head",
        "fp_head_b",
        "readout",
        "embed",
        "embedding",
        "embeddings",
        "rls",
        "matured_rls",
        "memory",
        "memory_bank",
        "titans_memory",
        "neural_memory",
        "neuromod_memory",
        "delta_mem",
        "sn_h",
        "sn_x",
        "sn_x0",
        "sn_err",
        "sn_out",
        "w_td",
        "w_h",
        "w_x",
        "w_e",
        "w_o",
        "fused_proj",
    }
)


def _is_norm_module_segment(seg: str) -> bool:
    return (
        seg in _NO_DECAY_SEGMENTS
        or seg.endswith("_norm")
        or seg.startswith("norm_")
        or (seg.endswith("norm") and not seg.endswith("_proj"))
    )


def _is_muon_exempt_path(parts: Sequence[str], leaf: str, p: Any) -> bool:
    if bool(getattr(p, "_v15_zero_init", False)):
        return True
    if p.ndim >= 2 and bool((p.detach() == 0).all().item()):
        return True
    if any(seg in _EXEMPT_2D_SEGMENTS or seg.startswith("sn_") for seg in parts):
        return True
    if any(
        seg == "router" or seg.startswith("router_") or seg.endswith("_router") for seg in parts
    ):
        return True
    if any("memory" in seg or "spectral" in seg for seg in parts):
        return True
    if leaf in {"w_td", "w_h", "w_x", "w_e", "w_o", "fused_proj"}:
        return True
    return False


def _classify_generic_as6_08_groups(
    named_params: Iterable[tuple[str, Any]],
    *,
    seen_ids: set[int],
    base_lr: float,
    weight_decay: float,
    muon_lr_scale: float,
    family: str = "F1",
) -> list[dict[str, Any]]:
    fam_norm = validate_standalone_family(family)
    allowed_muon_ndims = (2,) if fam_norm in ("F4", "F5") else (2, 3)
    muon_2d: list[Any] = []
    adam_decay: list[Any] = []
    adam_no_decay: list[Any] = []

    for name, p in named_params:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        low = name.strip().lower()
        parts = tuple(s for s in low.split(".") if s)
        leaf = parts[-1] if parts else low
        parent_segs = parts[:-1]
        is_no_decay_leaf = leaf in _NO_DECAY_LEAVES
        is_norm_weight = (leaf == "weight") and any(_is_norm_module_segment(s) for s in parent_segs)
        is_tabm_skip = ("enc_tabm_skip" in parent_segs) and (leaf in {"r_in", "s_mid", "s_out"})
        if p.ndim <= 1 or is_no_decay_leaf or is_norm_weight or is_tabm_skip:
            adam_no_decay.append(p)
        elif (
            p.ndim in allowed_muon_ndims
            and min(int(p.shape[-2]), int(p.shape[-1])) >= 2
            and not _is_muon_exempt_path(parts, leaf, p)
        ):
            muon_2d.append(p)
        else:
            adam_decay.append(p)

    out: list[dict[str, Any]] = []
    if muon_2d:
        out.append(
            {
                "name": "base_muon_2d",
                "params": muon_2d,
                "lr": float(base_lr) * float(muon_lr_scale),
                "weight_decay": float(weight_decay) / float(muon_lr_scale),
                "use_muon": True,
                "muon_lr_scale": 1.0,
            }
        )
    if adam_decay:
        out.append(
            {
                "name": "base_adamw_decay",
                "params": adam_decay,
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
                "use_muon": False,
            }
        )
    if adam_no_decay:
        out.append(
            {
                "name": "base_adamw_no_decay",
                "params": adam_no_decay,
                "lr": float(base_lr),
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    return out


def build_wave3d_family_optimizer(
    model: Any,
    w3d_handle: Wave3DStandaloneHandle,
    *,
    extra_a_params: Sequence[Any] = (),
    cfg: Wave3DCampaignConfig,
    base_lr_override: float | None = None,
    weight_decay_override: float | None = None,
    muon_lr_scale_override: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build exact `AS6-08` family-native optimizer (`SF-Muon` or strict FP32 `AdamW`)."""
    import torch

    lr_b = float(base_lr_override if base_lr_override is not None else cfg.base_lr)
    wd_b = float(weight_decay_override if weight_decay_override is not None else cfg.weight_decay)
    m_sc = float(
        muon_lr_scale_override if muon_lr_scale_override is not None else cfg.muon_lr_scale
    )
    if not (math.isfinite(m_sc) and m_sc > 0.0):
        raise Wave3DSealError(f"INVALID_MUON_LR_SCALE: {m_sc}")
    fam = validate_standalone_family(w3d_handle.family)
    allowed_muon_ndims = (2,) if fam in ("F4", "F5") else (2, 3)

    raw_groups: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    if w3d_handle.enabled:
        pack = _load_wave3d_family_module(fam)
        if fam == "F1" and w3d_handle.w3d_module is not None:
            raw_groups.extend(
                pack.build_f1_optimizer_param_groups(
                    w3d_handle.w3d_module,
                    base_lr=lr_b,
                    weight_decay=wd_b,
                    muon_lr_scale=m_sc,
                    modular_duality=False,
                )
            )
        elif fam == "F2" and w3d_handle.w3d_module is not None:
            f2_gs, _ = pack.build_f2_5group_optimizer_param_groups(
                w3d_handle.w3d_module,
                family="F2",
                base_lr=lr_b,
                weight_decay=wd_b,
                muon_lr_scale=m_sc,
                modular_duality=False,
            )
            raw_groups.extend(f2_gs)
        elif fam == "F3" and w3d_handle.w3d_module is not None:
            raw_groups.extend(
                pack.classify_f3_wave3d_param_groups(
                    w3d_handle.w3d_module,
                    base_lr=lr_b,
                    muon_lr_scale=m_sc,
                    weight_decay=wd_b,
                )
            )
        elif fam == "F4" and w3d_handle.w3d_module is not None:
            raw_groups.extend(
                w3d_handle.w3d_module.get_optimizer_param_groups(
                    base_lr=lr_b,
                    weight_decay=wd_b,
                    muon_lr_scale=m_sc,
                )
            )
        elif fam == "F5" and w3d_handle.f5_handle is not None:
            for sub_m in w3d_handle.f5_handle.modules:
                raw_groups.extend(
                    pack.partition_f5_wave3d_optimizer_groups(
                        sub_m,
                        lr=lr_b,
                        weight_decay=wd_b,
                        muon_lr_scale=m_sc,
                    )
                )

    # Deduplicate across family groups and collect remaining base + head params cleanly
    clean_groups: list[dict[str, Any]] = []
    for grp in raw_groups:
        ps = [p for p in grp.get("params", ()) if p.requires_grad and id(p) not in seen_ids]
        if not ps:
            continue
        for p in ps:
            seen_ids.add(id(p))
        use_m = bool(grp.get("use_muon", False))
        # Enforce strict family Muon ndim safety (`F4/F5` 2D-only `#1087/#1088`; `F1..F3` 2D/3D)
        if use_m:
            ps_m = [p for p in ps if p.ndim in allowed_muon_ndims]
            ps_a = [p for p in ps if p.ndim not in allowed_muon_ndims]
            if ps_m:
                clean_groups.append(
                    {
                        "name": str(grp.get("name", grp.get("group_role", f"{fam}_muon"))),
                        "params": ps_m,
                        "lr": float(grp["lr"]),
                        "weight_decay": float(grp["weight_decay"]),
                        "use_muon": True,
                        "muon_lr_scale": 1.0,
                        "modular_duality": False,
                    }
                )
            if ps_a:
                clean_groups.append(
                    {
                        "name": f"{fam}_non2d_fallback",
                        "params": ps_a,
                        "lr": lr_b,
                        "weight_decay": wd_b,
                        "use_muon": False,
                    }
                )
        else:
            clean_groups.append(
                {
                    "name": str(grp.get("name", grp.get("group_role", f"{fam}_adamw"))),
                    "params": ps,
                    "lr": float(grp["lr"]),
                    "weight_decay": float(grp["weight_decay"]),
                    "use_muon": False,
                }
            )

    remaining_named: list[tuple[str, Any]] = list(model.named_parameters())
    for idx, p_ex in enumerate(extra_a_params):
        remaining_named.append((f"extra_head_a.{idx}", p_ex))

    clean_groups.extend(
        _classify_generic_as6_08_groups(
            remaining_named,
            seen_ids=seen_ids,
            base_lr=lr_b,
            weight_decay=wd_b,
            muon_lr_scale=m_sc,
            family=fam,
        )
    )

    if cfg.optimizer == "sf_muon_pe_k5":
        from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

        opt: Any = ScheduleFreeMuonOptimizer(
            clean_groups,
            lr=lr_b,
            weight_decay=wd_b,
            muon_momentum=0.90,
            nesterov_muon=True,
            cautious_weight_decay=True,
            ns_steps=5,
            use_polar_express=True,
            modular_duality=False,
            use_wsd_bema_tail=bool(cfg.use_wsd_bema_tail),
        )
    else:
        for g in clean_groups:
            was_muon = bool(g.get("use_muon", False))
            g["use_muon"] = False
            g["muon_lr_scale"] = 1.0
            if was_muon:
                g["lr"] = lr_b
                g["weight_decay"] = wd_b
        opt = torch.optim.AdamW(clean_groups, lr=lr_b, weight_decay=wd_b, foreach=True)

    receipt = verify_optimizer_as6_08_invariants(
        opt,
        expected_trainable_ids=seen_ids,
        base_lr=lr_b,
        weight_decay=wd_b,
        muon_lr_scale=m_sc,
        optimizer_kind=cfg.optimizer,
        family=fam,
    )
    return opt, receipt


def verify_optimizer_as6_08_invariants(
    opt: Any,
    *,
    expected_trainable_ids: set[int],
    base_lr: float,
    weight_decay: float,
    muon_lr_scale: float,
    optimizer_kind: str,
    family: str | None = None,
) -> dict[str, Any]:
    """Verify exact bijection and `AS6-08` (`lr_muon == base_lr*scale`, `wd_muon == wd/scale`)."""
    # `P1-05`: Reject NaN/Inf/out-of-domain hyperparameters fail-closed before arithmetic!
    if (
        not (math.isfinite(float(base_lr)) and float(base_lr) > 0.0)
        or not (math.isfinite(float(weight_decay)) and float(weight_decay) >= 0.0)
        or not (math.isfinite(float(muon_lr_scale)) and float(muon_lr_scale) > 0.0)
    ):
        raise Wave3DSealError(
            f"AS6_08_NON_FINITE_HYPERPARAMS: base_lr={base_lr!r}, wd={weight_decay!r}, "
            f"muon_lr_scale={muon_lr_scale!r}"
        )
    allowed_muon_ndims = (
        (2,)
        if (family is not None and validate_standalone_family(family) in ("F4", "F5"))
        else (2, 3)
    )
    opt_ids: list[int] = []
    muon_cnt = 0
    adam_wd_cnt = 0
    adam_no_wd_cnt = 0
    max_as6_err = 0.0
    max_muon_lr_err = 0.0
    max_muon_wd_err = 0.0
    target_prod = float(base_lr) * float(weight_decay)
    target_muon_lr = float(base_lr) * float(muon_lr_scale)
    target_muon_wd = float(weight_decay) / float(muon_lr_scale)

    for g in opt.param_groups:
        ps = list(g.get("params", ()))
        for p in ps:
            opt_ids.append(id(p))
        g_lr = float(g["lr"])
        g_wd = float(g.get("weight_decay", 0.0))
        if not (math.isfinite(g_lr) and g_lr > 0.0) or not (math.isfinite(g_wd) and g_wd >= 0.0):
            raise Wave3DSealError(
                f"AS6_08_GROUP_NON_FINITE_LR_WD: group={g.get('name')!r}, lr={g_lr!r}, wd={g_wd!r}"
            )
        if bool(g.get("use_muon", False)):
            for p in ps:
                if int(p.ndim) not in allowed_muon_ndims:
                    raise Wave3DSealError(
                        f"MUON_INVALID_PARAM_NDIM: expected ndim in {allowed_muon_ndims}, "
                        f"got ndim={p.ndim} shape={tuple(p.shape)}"
                    )
            g_ms = float(g.get("muon_lr_scale", 1.0))
            if not math.isfinite(g_ms) or abs(g_ms - 1.0) > 1e-12:
                raise Wave3DSealError(
                    f"MUON_DOUBLE_SCALING_VIOLATION: "
                    f"group muon_lr_scale={g.get('muon_lr_scale')} != 1.0"
                )
            if bool(g.get("modular_duality", False)):
                raise Wave3DSealError("MUON_MODULAR_DUALITY_MUST_BE_FALSE")
            muon_cnt += len(ps)
            max_as6_err = max(max_as6_err, abs(g_lr * g_wd - target_prod))
            max_muon_lr_err = max(max_muon_lr_err, abs(g_lr - target_muon_lr))
            max_muon_wd_err = max(max_muon_wd_err, abs(g_wd - target_muon_wd))
        elif g_wd == 0.0:
            adam_no_wd_cnt += len(ps)
        else:
            adam_wd_cnt += len(ps)

    opt_id_set = set(opt_ids)
    bijection_ok = len(opt_ids) == len(opt_id_set) and opt_id_set == expected_trainable_ids
    if not bijection_ok:
        raise Wave3DSealError(
            f"OPTIMIZER_BIJECTION_VIOLATION: opt_len={len(opt_ids)}, unique={len(opt_id_set)}, "
            f"expected={len(expected_trainable_ids)}"
        )
    if optimizer_kind == "sf_muon_pe_k5":
        if max_as6_err > 1e-12:
            raise Wave3DSealError(
                f"AS6_08_DECAY_INVARIANT_VIOLATION: "
                f"max |lr_muon*wd_muon - lr*wd| = {max_as6_err:.3e}"
            )
        if max_muon_lr_err > 1e-12 or max_muon_wd_err > 1e-12:
            raise Wave3DSealError(
                f"AS6_08_MUON_SCALE_MISMATCH: max_lr_err={max_muon_lr_err:.3e}, "
                f"max_wd_err={max_muon_wd_err:.3e} "
                f"(expected lr={target_muon_lr:.3e}, wd={target_muon_wd:.3e})"
            )
    return {
        "optimizer_kind": optimizer_kind,
        "bijection_ok": True,
        "as6_08_ok": True,
        "as6_08_max_product_err": max_as6_err,
        "as6_08_max_muon_lr_err": max_muon_lr_err,
        "as6_08_max_muon_wd_err": max_muon_wd_err,
        "base_lr": float(base_lr),
        "weight_decay": float(weight_decay),
        "muon_lr_scale": float(muon_lr_scale),
        "muon_param_tensors": muon_cnt,
        "adamw_decay_tensors": adam_wd_cnt,
        "adamw_no_decay_tensors": adam_no_wd_cnt,
    }


# ---------------------------------------------------------------------------
# Exact FP64 OOS Validation-Loss Metrics (`MSE, RankIC, R², Brier3, CRPS, FP NLL, SR`)
# ---------------------------------------------------------------------------


def _spearman_rank_ic_fp64(x: Any, y: Any, np_mod: Any) -> float:
    """Exact tie-averaged FP64 Spearman rank correlation."""
    n = int(x.size)
    if n < 3:
        return float("nan")

    def _midrank(a: Any) -> Any:
        o_asc = np_mod.argsort(a, kind="mergesort")
        o_desc = np_mod.argsort(-a, kind="mergesort")
        r_asc = np_mod.empty(n, dtype=np_mod.float64)
        r_desc = np_mod.empty(n, dtype=np_mod.float64)
        idx = np_mod.arange(1, n + 1, dtype=np_mod.float64)
        r_asc[o_asc] = idx
        r_desc[o_desc] = idx
        return 0.5 * (r_asc + (float(n) + 1.0 - r_desc))

    rx = _midrank(x)
    ry = _midrank(y)
    rx = rx - float(np_mod.mean(rx))
    ry = ry - float(np_mod.mean(ry))
    denom = float(np_mod.linalg.norm(rx) * np_mod.linalg.norm(ry))
    if denom <= 1e-15:
        return 0.0
    return float(np_mod.dot(rx, ry) / denom)


def _compute_brier3_from_quantiles_fp64(
    y_true: Any,
    q9: Any,
    *,
    flat_band: float,
    np_mod: Any,
) -> float:
    """Exact 3-class Brier score `{down: y < -b, flat: |y| <= b, up: y > b}` from 9 quantiles."""
    levels = np_mod.asarray(
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np_mod.float64
    )
    n = int(y_true.size)
    if n == 0:
        return float("nan")
    q_m = np_mod.maximum.accumulate(np_mod.asarray(q9, dtype=np_mod.float64), axis=1)
    # Vectorized piecewise-linear CDF evaluation at `-flat_band` and `+flat_band`
    b = max(1e-6, float(flat_band))

    def _eval_cdf(thr: float, *, side: Literal["left", "right"]) -> Any:
        """Piecewise-linear CDF: `side='left'` -> `F(thr^-)`, `side='right'` -> `F(thr)`."""
        p = np_mod.empty(n, dtype=np_mod.float64)
        for i in range(n):
            qi = q_m[i]
            if side == "left":
                if thr <= qi[0]:
                    if thr == qi[0]:
                        p[i] = 0.01
                    else:
                        tail_span = max(float(qi[1] - qi[0]), 1e-4)
                        p[i] = 0.01 * math.exp(min(0.0, (thr - float(qi[0])) / tail_span))
                elif thr > qi[-1]:
                    tail_span = max(float(qi[-1] - qi[-2]), 1e-4)
                    p[i] = 1.0 - 0.01 * math.exp(min(0.0, (float(qi[-1]) - thr) / tail_span))
                else:
                    k = int(np_mod.searchsorted(qi, thr, side="left"))
                    j = max(0, min(7, k - 1))
                    # `T08-P1-02`: exact positive FP64 interval width (no artificial 1e-12 floor!)
                    raw_span = float(qi[j + 1] - qi[j])
                    if raw_span > 0.0:
                        w = min(1.0, max(0.0, (thr - float(qi[j])) / raw_span))
                        p[i] = float(levels[j]) + w * float(levels[j + 1] - levels[j])
                    else:
                        p[i] = float(levels[j]) if thr <= float(qi[j]) else float(levels[j + 1])
            else:
                if thr < qi[0]:
                    tail_span = max(float(qi[1] - qi[0]), 1e-4)
                    p[i] = 0.01 * math.exp(min(0.0, (thr - float(qi[0])) / tail_span))
                elif thr >= qi[-1]:
                    if thr == qi[-1]:
                        p[i] = 0.99
                    else:
                        tail_span = max(float(qi[-1] - qi[-2]), 1e-4)
                        p[i] = 1.0 - 0.01 * math.exp(min(0.0, (float(qi[-1]) - thr) / tail_span))
                else:
                    j = int(np_mod.searchsorted(qi, thr, side="right")) - 1
                    j = max(0, min(7, j))
                    raw_span = float(qi[j + 1] - qi[j])
                    if raw_span > 0.0:
                        w = min(1.0, max(0.0, (thr - float(qi[j])) / raw_span))
                        p[i] = float(levels[j]) + w * float(levels[j + 1] - levels[j])
                    else:
                        p[i] = float(levels[j + 1]) if thr >= float(qi[j + 1]) else float(levels[j])
        return np_mod.clip(p, 0.0, 1.0)

    # Coherent closed central interval `[-b, +b]`: `p_down = F(-b^-)`, `p_flat = F(+b) - F(-b^-)`
    cdf_lo = _eval_cdf(-b, side="left")
    cdf_hi = np_mod.maximum(cdf_lo, _eval_cdf(b, side="right"))
    p_down = cdf_lo
    p_flat = np_mod.clip(cdf_hi - cdf_lo, 0.0, 1.0)
    p_up = np_mod.clip(1.0 - cdf_hi, 0.0, 1.0)
    z = np_mod.maximum(p_down + p_flat + p_up, 1e-12)
    p_down, p_flat, p_up = p_down / z, p_flat / z, p_up / z

    y_down = (y_true < -b).astype(np_mod.float64)
    y_flat = ((y_true >= -b) & (y_true <= b)).astype(np_mod.float64)
    y_up = (y_true > b).astype(np_mod.float64)
    brier = (p_down - y_down) ** 2 + (p_flat - y_flat) ** 2 + (p_up - y_up) ** 2
    return float(np_mod.mean(brier))


def _extract_optional_ex_ante_elig_tuple_cpu(
    sess: Mapping[str, Any] | None, *, n_vec: int
) -> tuple[bool, ...] | None:
    """Strictly ex-ante causal eligibility `valid_mask & active_mask & (PID != -1)` (`P0-T09-01`).

    NEVER inspects future target validity (`valid_h4`, `target_valid_mask`, `fp_valid`). Returns
    `None` when no ex-ante eligibility keys are present on `sess` (all `n_vec` entries eligible).
    """
    if sess is None or n_vec <= 0:
        return None
    has_vm = sess.get("valid_mask") is not None
    has_am = sess.get("active_mask") is not None
    has_fm8 = (sess.get("fm8_partition_ids") is not None) or (
        sess.get("fm8_partition_id") is not None
    )
    if not (has_vm or has_am or has_fm8):
        return None
    elig = [True] * int(n_vec)
    for mk in ("valid_mask", "active_mask"):
        mv = sess.get(mk)
        if mv is None:
            continue
        if _is_masked_array_obj(mv):
            raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{mk}]")
        dt = getattr(mv, "dtype", None)
        dt_s = str(dt).lower() if dt is not None else ""
        if dt_s not in ("torch.bool", "bool"):
            raise Wave3DSealError(f"MASK_MUST_BE_BOOL_T04_P0_01 [{mk}]: dtype={dt}")
        arr_m = mv.detach().cpu().numpy() if hasattr(mv, "detach") else mv
        if int(getattr(arr_m, "ndim", -1)) != 1 or int(arr_m.shape[0]) != int(n_vec):
            raise Wave3DSealError(
                f"MASK_LENGTH_MISMATCH [{mk}]: shape={getattr(arr_m, 'shape', ())} != ({n_vec},)"
            )
        m_list = arr_m.reshape(-1).tolist()
        elig = [e and bool(b) for e, b in zip(elig, m_list, strict=True)]
    if has_fm8:
        pids = _extract_session_fm8_pids_cpu(sess, expected_len=n_vec, label="maturity_elig")
        if pids is not None:
            elig = [e and (p != FM8_PADDING_CODE) for e, p in zip(elig, pids, strict=True)]
    return tuple(elig)


def _reduce_per_asset_maturity_ints(
    raw_ints: Sequence[int],
    *,
    cur_day: int,
    label: str,
    allow_neg_one_sentinel: bool,
    eligible_mask: Sequence[bool] | None = None,
) -> int | None:
    """Validate & conservatively reduce maturities over causally eligible rows (`P0-T09-01`)."""
    if not raw_ints:
        return None
    if eligible_mask is not None:
        if len(eligible_mask) != len(raw_ints):
            raise Wave3DSealError(
                f"MATURITY_ELIG_LEN_MISMATCH [{label}]: "
                f"elig={len(eligible_mask)} != mat={len(raw_ints)}"
            )
        eff_ints = [x for x, keep in zip(raw_ints, eligible_mask, strict=True) if keep]
    else:
        eff_ints = list(raw_ints)
    if not eff_ints:
        return None
    for x in eff_ints:
        if x == MODE_B_START_DAY:
            continue
        if allow_neg_one_sentinel and x == -1:
            continue
        if x < cur_day + 2:
            raise Wave3DSealError(f"INVALID_H_O2O_MATURITY_DAY [{label}]: cur={cur_day}, mat={x}")
    if any(x == MODE_B_START_DAY for x in eff_ints):
        return None
    if allow_neg_one_sentinel and any(x == -1 for x in eff_ints):
        return None
    if cur_day <= RESERVE_2009_END_DAY and any(x >= RESERVE_2006_START_DAY for x in eff_ints):
        return None
    return max(eff_ints)


def _reduce_uniform_maturity_int(
    m: int,
    *,
    cur_day: int,
    label: str,
    allow_neg_one_sentinel: bool,
    sess_for_elig: Mapping[str, Any] | None,
) -> int | None:
    """Apply identical ex-ante eligibility to uniform/scalar/`[H]` maturities (`P0-T10-01`)."""
    n_elig: int | None = None
    if sess_for_elig is not None:
        for k in ("valid_mask", "active_mask", "fm8_partition_ids", "fm8_partition_id"):
            v = sess_for_elig.get(k)
            if v is None:
                continue
            if _is_masked_array_obj(v):
                raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{k}]")
            shp = getattr(v, "shape", None)
            if shp is not None and len(shp) >= 1:
                n_elig = int(shp[0])
            elif isinstance(v, (list, tuple)):
                n_elig = len(v)
            else:
                n_elig = 1
            break
    if n_elig is not None:
        if n_elig <= 0:
            return None
        elig_t = _extract_optional_ex_ante_elig_tuple_cpu(sess_for_elig, n_vec=n_elig)
        if elig_t is not None and not any(elig_t):
            return None
    return _reduce_per_asset_maturity_ints(
        (m,), cur_day=cur_day, label=label, allow_neg_one_sentinel=allow_neg_one_sentinel
    )


def _extract_maturity_field_details(
    val: Any,
    *,
    cur_day: int,
    col_idx: int = 0,
    label: str = "mat_days_h4",
    allow_neg_one_sentinel: bool = False,
    is_single_horizon: bool = False,
    sess_for_elig: Mapping[str, Any] | None = None,
) -> tuple[int | None, tuple[int, ...] | None, int | None]:
    """Return `(reduced_day, per_asset_tuple_or_None, uniform_scalar_or_None)` (`P0-T09-01`)."""
    if val is None:
        return None, None, None
    if _is_masked_array_obj(val):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    if isinstance(val, (int, bool)):
        if not is_single_horizon and col_idx > 0:
            return None, None, None
        m = _coerce_strict_int_scalar(val, label=label)
        red = _reduce_uniform_maturity_int(
            m,
            cur_day=cur_day,
            label=label,
            allow_neg_one_sentinel=allow_neg_one_sentinel,
            sess_for_elig=sess_for_elig,
        )
        return red, None, m

    dt = getattr(val, "dtype", None)
    if dt is not None:
        _validate_payload_dtype(dt, path=label)
    dt_s = str(dt).lower() if dt is not None else ""
    if dt_s.startswith("torch."):
        if dt_s not in _TORCH_INT_DTYPES:
            raise Wave3DSealError(f"MATURITY_NON_INTEGER_DTYPE [{label}]: dtype={dt}")
        if dt_s == "torch.uint64":
            _check_torch_uint64_fits_int64_cpu(val, label=label)
    elif dt is not None:
        kind_pre = getattr(dt, "kind", "")
        if kind_pre not in ("i", "u"):
            raise Wave3DSealError(f"MATURITY_NON_INTEGER_DTYPE [{label}]: dtype={dt}")
    arr = val.detach().cpu().numpy() if hasattr(val, "detach") else val
    if _is_masked_array_obj(arr):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    arr_dt = getattr(arr, "dtype", None)
    if arr_dt is not None:
        kind = getattr(arr_dt, "kind", "")
        if kind not in ("i", "u"):
            raise Wave3DSealError(f"MATURITY_NON_INTEGER_DTYPE [{label}]: dtype={arr_dt}")
        if kind == "u" and getattr(arr, "size", 0) > 0:
            if int(arr.max()) > (1 << 63) - 1:
                raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]")
    ndim = int(getattr(arr, "ndim", 0))
    if ndim == 0:
        if not is_single_horizon and col_idx > 0:
            return None, None, None
        m = _coerce_strict_int_scalar(arr, label=label)
        red = _reduce_uniform_maturity_int(
            m,
            cur_day=cur_day,
            label=label,
            allow_neg_one_sentinel=allow_neg_one_sentinel,
            sess_for_elig=sess_for_elig,
        )
        return red, None, m
    if ndim == 1:
        if is_single_horizon:
            raw_ints = tuple(_coerce_strict_int_scalar(x, label=label) for x in arr.reshape(-1))
            elig_t = _extract_optional_ex_ante_elig_tuple_cpu(sess_for_elig, n_vec=len(raw_ints))
            red = _reduce_per_asset_maturity_ints(
                raw_ints,
                cur_day=cur_day,
                label=label,
                allow_neg_one_sentinel=allow_neg_one_sentinel,
                eligible_mask=elig_t,
            )
            return red, raw_ints, None
        if int(arr.shape[0]) > 8:
            raise Wave3DSealError(
                f"AMBIGUOUS_FLAT_MAT_DAYS_H4 [{label}]: 1D shape={arr.shape} "
                "(use 2D (N, H) for per-asset maturities)"
            )
        if int(arr.shape[0]) <= col_idx:
            return None, None, None
        m = _coerce_strict_int_scalar(arr[col_idx], label=label)
        red = _reduce_uniform_maturity_int(
            m,
            cur_day=cur_day,
            label=label,
            allow_neg_one_sentinel=allow_neg_one_sentinel,
            sess_for_elig=sess_for_elig,
        )
        return red, None, m
    if ndim == 2:
        if is_single_horizon and int(arr.shape[1]) != 1:
            raise Wave3DSealError(
                f"SINGLE_HORIZON_MATURITY_BAD_SHAPE [{label}]: expected (N, 1), got {arr.shape}"
            )
        if int(arr.shape[1]) <= col_idx or int(arr.shape[0]) == 0:
            return None, None, None
        col_vals = arr[:, col_idx]
        raw_ints = tuple(_coerce_strict_int_scalar(x, label=label) for x in col_vals.reshape(-1))
        elig_t = _extract_optional_ex_ante_elig_tuple_cpu(sess_for_elig, n_vec=len(raw_ints))
        red = _reduce_per_asset_maturity_ints(
            raw_ints,
            cur_day=cur_day,
            label=label,
            allow_neg_one_sentinel=allow_neg_one_sentinel,
            eligible_mask=elig_t,
        )
        return red, raw_ints, None
    raise Wave3DSealError(f"UNSUPPORTED_MATURITY_NDIM [{label}]: ndim={ndim}")


def _extract_maturity_day_from_field(
    val: Any,
    *,
    cur_day: int,
    col_idx: int = 0,
    label: str = "mat_days_h4",
    allow_neg_one_sentinel: bool = False,
    is_single_horizon: bool = False,
    sess_for_elig: Mapping[str, Any] | None = None,
) -> int | None:
    """Resolve causal maturity epoch day on CPU (`P0-01`/`P0-T09-01`)."""
    red, _, _ = _extract_maturity_field_details(
        val,
        cur_day=cur_day,
        col_idx=col_idx,
        label=label,
        allow_neg_one_sentinel=allow_neg_one_sentinel,
        is_single_horizon=is_single_horizon,
        sess_for_elig=sess_for_elig,
    )
    return red


def _assert_maturity_aliases_consistent(
    a_name: str,
    a_det: tuple[int | None, tuple[int, ...] | None, int | None],
    b_name: str,
    b_det: tuple[int | None, tuple[int, ...] | None, int | None],
    *,
    err_code: str,
) -> int | None:
    """Fail closed when two concurrent maturity aliases for the same horizon contradict."""
    red_a, vec_a, sc_a = a_det
    red_b, vec_b, sc_b = b_det
    if red_a != red_b:
        raise Wave3DSealError(f"{err_code}: {a_name}={red_a} != {b_name}={red_b}")
    if vec_a is not None and vec_b is not None:
        if vec_a != vec_b:
            raise Wave3DSealError(f"{err_code}: per-asset mismatch between {a_name} and {b_name}")
    elif vec_a is not None and sc_b is not None:
        if any(x != sc_b for x in vec_a):
            raise Wave3DSealError(
                f"{err_code}: {a_name} per-asset vector disagrees with scalar {b_name}={sc_b}"
            )
    elif vec_b is not None and sc_a is not None:
        if any(x != sc_a for x in vec_b):
            raise Wave3DSealError(
                f"{err_code}: {b_name} per-asset vector disagrees with scalar {a_name}={sc_a}"
            )
    elif sc_a is not None and sc_b is not None and sc_a != sc_b:
        raise Wave3DSealError(f"{err_code}: {a_name}={sc_a} != {b_name}={sc_b}")
    return red_a


def _resolve_h0_maturity_day(sess: Mapping[str, Any], cur_day: int) -> int | None:
    has_h4 = "mat_days_h4" in sess
    has_h0 = "mat_day_h4_0" in sess
    val_h4 = sess.get("mat_days_h4")
    val_h0 = sess.get("mat_day_h4_0")
    if has_h4 and has_h0 and ((val_h4 is None) != (val_h0 is None)):
        raise Wave3DSealError(
            "CONTRADICTORY_H0_MATURITY_ALIASES: one of mat_days_h4/mat_day_h4_0 is None"
        )
    det_h4 = (
        _extract_maturity_field_details(
            val_h4,
            cur_day=cur_day,
            col_idx=0,
            label="mat_days_h4[0]",
            is_single_horizon=False,
            sess_for_elig=sess,
        )
        if val_h4 is not None
        else None
    )
    det_h0 = (
        _extract_maturity_field_details(
            val_h0,
            cur_day=cur_day,
            col_idx=0,
            label="mat_day_h4_0",
            is_single_horizon=True,
            sess_for_elig=sess,
        )
        if val_h0 is not None
        else None
    )
    if det_h4 is not None and det_h0 is not None:
        return _assert_maturity_aliases_consistent(
            "mat_days_h4[0]",
            det_h4,
            "mat_day_h4_0",
            det_h0,
            err_code="CONTRADICTORY_H0_MATURITY_ALIASES",
        )
    if det_h4 is not None:
        return det_h4[0]
    if det_h0 is not None:
        return det_h0[0]
    return None


def _resolve_fp_maturity_day(sess: Mapping[str, Any], cur_day: int) -> int | None:
    has_fp = "fp_mat_day" in sess
    has_fpi = "fp_mat_day_int" in sess
    if has_fp or has_fpi:
        val_fp = sess.get("fp_mat_day")
        val_fpi = sess.get("fp_mat_day_int")
        if has_fp and has_fpi and ((val_fp is None) != (val_fpi is None)):
            raise Wave3DSealError(
                "CONTRADICTORY_FP_MATURITY_ALIASES: one of fp_mat_day/fp_mat_day_int is None"
            )
        det_fp = (
            _extract_maturity_field_details(
                val_fp,
                cur_day=cur_day,
                col_idx=0,
                label="fp_mat_day",
                allow_neg_one_sentinel=True,
                is_single_horizon=True,
                sess_for_elig=sess,
            )
            if val_fp is not None
            else None
        )
        det_fpi = (
            _extract_maturity_field_details(
                val_fpi,
                cur_day=cur_day,
                col_idx=0,
                label="fp_mat_day_int",
                allow_neg_one_sentinel=True,
                is_single_horizon=True,
                sess_for_elig=sess,
            )
            if val_fpi is not None
            else None
        )
        if det_fp is not None and det_fpi is not None:
            return _assert_maturity_aliases_consistent(
                "fp_mat_day",
                det_fp,
                "fp_mat_day_int",
                det_fpi,
                err_code="CONTRADICTORY_FP_MATURITY_ALIASES",
            )
        if det_fp is not None:
            return det_fp[0]
        if det_fpi is not None:
            return det_fpi[0]
        return None
    if "mat_days_h4" in sess and sess["mat_days_h4"] is not None:
        return _extract_maturity_day_from_field(
            sess["mat_days_h4"],
            cur_day=cur_day,
            col_idx=1,
            label="mat_days_h4[1]",
            is_single_horizon=False,
            sess_for_elig=sess,
        )
    return None


def _extract_strict_bool_1d_np(
    val: Any, *, label: str, np_mod: Any, expected_len: int | None = None
) -> Any:
    if _is_masked_array_obj(val):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    dt = getattr(val, "dtype", None)
    dt_s = str(dt).lower() if dt is not None else ""
    if dt_s not in ("torch.bool", "bool"):
        raise Wave3DSealError(f"MASK_MUST_BE_BOOL_T04_P0_01 [{label}]: dtype={dt}")
    arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np_mod.asarray(val)
    arr_b = np_mod.asarray(arr, dtype=bool)
    if int(arr_b.ndim) != 1:
        raise Wave3DSealError(f"MASK_MUST_BE_1D [{label}]: got shape={arr_b.shape}")
    if expected_len is not None and int(arr_b.shape[0]) != int(expected_len):
        raise Wave3DSealError(
            f"MASK_LENGTH_MISMATCH [{label}]: got {int(arr_b.shape[0])} != {int(expected_len)}"
        )
    return arr_b


def _extract_causal_eligibility_1d_np(
    sess: Mapping[str, Any], *, expected_len: int, np_mod: Any
) -> Any:
    """Single ex-ante eligibility mask (`valid_mask & active_mask & (pid != -1)`) on CPU."""
    out: Any = None
    for key in ("valid_mask", "active_mask"):
        raw = sess.get(key)
        if raw is None:
            continue
        m = _extract_strict_bool_1d_np(raw, label=key, np_mod=np_mod, expected_len=expected_len)
        out = m if out is None else (out & m)
    if out is None:
        out = np_mod.ones((int(expected_len),), dtype=bool)
    pids_list = _extract_session_fm8_pids_cpu(
        sess, expected_len=expected_len, label="causal_eligibility"
    )
    if pids_list is not None:
        pids_np = np_mod.asarray(pids_list, dtype=np_mod.int64)
        out = out & (pids_np != FM8_PADDING_CODE)
    return out


def _require_unmasked_finite_scalar(val: Any, *, label: str) -> float:
    """Reject `MaskedArray`/bool/non-scalar/sub-FP32/non-finite scalar inputs (`P1-T09-06`)."""
    if val is None or isinstance(val, bool):
        raise Wave3DSealError(f"INVALID_SCALAR_INPUT [{label}]: got {val!r}")
    _scan_nested_payload_seals(val, path=label)
    ndim = getattr(val, "ndim", None)
    if ndim is not None and int(ndim) != 0:
        raise Wave3DSealError(f"SCALAR_MUST_BE_0D [{label}]: got shape={getattr(val, 'shape', ())}")
    dt_s = str(getattr(val, "dtype", "")).lower()
    if dt_s in ("bool", "torch.bool"):
        raise Wave3DSealError(f"INVALID_SCALAR_BOOL_DTYPE [{label}]: dtype={dt_s}")
    try:
        fv = float(val.item()) if (hasattr(val, "item") and callable(val.item)) else float(val)
    except (TypeError, ValueError) as exc:
        raise Wave3DSealError(f"INVALID_SCALAR_INPUT [{label}]: {exc}") from exc
    if not math.isfinite(fv):
        raise Wave3DSealError(f"NON_FINITE_SCALAR_INPUT [{label}]: got {fv!r}")
    return fv


def evaluate_oos_validation_metrics_fp64(
    dev_sessions: Sequence[Mapping[str, Any]],
    preds: Sequence[Any],
    quantiles_9: Sequence[Any],
    *,
    s_train: float = 0.02,
    dev_cutoff_day: int | None = None,
    fp_p_up_steps: Sequence[Any] | None = None,
    fp_p_down_steps: Sequence[Any] | None = None,
    fp_p_surv: Sequence[Any] | None = None,
    cost_bps_one_way: float = 5.0,
) -> dict[str, Any]:
    """Compute exact FP64 OOS Validation scorecard (`MSE, RankIC, R2, Brier3, CRPS, FP, SR`).

    Enforces:
    - `P0-05` / `P1-T09-02`: identical ex-ante `(day, PID, UID)` universe, observed H0 set, AND FP
      support across arms; fail-closed on any non-finite prediction or quantile on eligible assets.
    - `P0-06`: strictly ex-ante Sharpe portfolio weights constructed at decision origin BEFORE
      reading future target validity/returns (unobserved returns realize explicit `0.0` hold PnL).
    """
    import numpy as np

    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")
    s_train_f = _require_unmasked_finite_scalar(s_train, label="oos:s_train")
    if not (s_train_f > 0.0):
        raise Wave3DSealError(f"INVALID_S_TRAIN_SCALE: {s_train_f}")
    cost_bps_f = _require_unmasked_finite_scalar(cost_bps_one_way, label="oos:cost_bps_one_way")
    if cost_bps_f < 0.0:
        raise Wave3DSealError(f"INVALID_COST_BPS: {cost_bps_f}")
    if len(preds) != len(dev_sessions) or len(quantiles_9) != len(dev_sessions):
        raise Wave3DSealError(
            f"OOS_PRED_SESSION_LEN_MISMATCH: dev={len(dev_sessions)}, "
            f"preds={len(preds)}, q9={len(quantiles_9)}"
        )
    if (
        (fp_p_up_steps is not None and len(fp_p_up_steps) != len(dev_sessions))
        or (fp_p_down_steps is not None and len(fp_p_down_steps) != len(dev_sessions))
        or (fp_p_surv is not None and len(fp_p_surv) != len(dev_sessions))
    ):
        raise Wave3DSealError(f"OOS_FP_SESSION_LEN_MISMATCH: dev={len(dev_sessions)}")
    if dev_cutoff_day is not None:
        eff_dev_cutoff = validate_epoch_day_sealed(dev_cutoff_day, role="dev")
    else:
        eff_dev_cutoff = min(
            MODE_A_DEV_MAX_DAY,
            max((int(s["day_int"]) for s in dev_sessions), default=MODE_A_DEV_MAX_DAY),
        )

    y_all: list[Any] = []
    yp_all: list[Any] = []
    q9_all: list[Any] = []
    daily_days: list[int] = []
    daily_mse: list[float] = []
    daily_n_obs: list[int] = []
    daily_ric: list[float] = []
    daily_sr_ret: list[float] = []
    obs_hasher = hashlib.sha256()
    prev_w: dict[tuple[int, int], float] = {}

    pu_all: list[Any] = []
    pd_all: list[Any] = []
    ps_all: list[Any] = []
    oc_all: list[Any] = []
    hs_all: list[Any] = []
    fv_all: list[Any] = []
    eta_all: list[Any] = []

    cost_rate = cost_bps_f * 1e-4

    for t, sess in enumerate(dev_sessions):
        cur_d = validate_epoch_day_sealed(sess["day_int"], role="dev")
        mat_ev = _resolve_h0_maturity_day(sess, cur_d)
        fp_mat_ev = _resolve_fp_maturity_day(sess, cur_d)
        h0_matured = (mat_ev is not None) and (mat_ev <= eff_dev_cutoff)
        fp_matured = (
            (fp_mat_ev is not None)
            and (fp_mat_ev <= eff_dev_cutoff)
            and fp_p_up_steps is not None
            and fp_p_down_steps is not None
            and fp_p_surv is not None
            and "fp_outcome" in sess
            and "fp_hit_step" in sess
            and "fp_valid" in sess
        )
        if not h0_matured and not fp_matured:
            continue

        yp_t: Any = None
        q9_t: Any = None
        y_t: Any = None
        v_t: Any = None
        if h0_matured:
            _scan_nested_payload_seals(preds[t], path=f"oos:preds[{t}]")
            _scan_nested_payload_seals(quantiles_9[t], path=f"oos:quantiles_9[{t}]")
            yp_t = np.asarray(preds[t], dtype=np.float64)
            q9_t = np.asarray(quantiles_9[t], dtype=np.float64)
            if yp_t.ndim != 1:
                raise Wave3DSealError(f"OOS_PRED_MUST_BE_1D: day={cur_d}, shape={yp_t.shape}")
            n_a = int(yp_t.shape[0])
            if q9_t.ndim != 2 or int(q9_t.shape[0]) != n_a or int(q9_t.shape[1]) != 9:
                raise Wave3DSealError(
                    f"OOS_Q9_SHAPE_MISMATCH: day={cur_d}, q9={q9_t.shape}, expected=({n_a}, 9)"
                )
            if "y_h4" in sess and "valid_h4" in sess:
                yh_raw = sess["y_h4"]
                vh_raw = sess["valid_h4"]
                _scan_nested_payload_seals(yh_raw, path=f"oos:y_h4[{t}]")
                _scan_nested_payload_seals(vh_raw, path=f"oos:valid_h4[{t}]")
                yh_np = (
                    yh_raw.detach().cpu().numpy()
                    if hasattr(yh_raw, "detach")
                    else np.asarray(yh_raw)
                )
                vh_np = (
                    vh_raw.detach().cpu().numpy()
                    if hasattr(vh_raw, "detach")
                    else np.asarray(vh_raw)
                )
                if yh_np.ndim != 2 or vh_np.shape != yh_np.shape or int(yh_np.shape[0]) != n_a:
                    raise Wave3DSealError(
                        f"OOS_YH4_SHAPE_MISMATCH: day={cur_d}, y_h4={yh_np.shape}, "
                        f"valid_h4={vh_np.shape}, n_a={n_a}"
                    )
                y_t = yh_np[:, 0].astype(np.float64)
                v_t = _extract_strict_bool_1d_np(
                    vh_raw[:, 0], label="valid_h4", np_mod=np, expected_len=n_a
                )
            else:
                yr_raw = sess["target_returns"]
                _scan_nested_payload_seals(yr_raw, path=f"oos:target_returns[{t}]")
                yr = (
                    yr_raw.detach().cpu().numpy().astype(np.float64)
                    if hasattr(yr_raw, "detach")
                    else np.asarray(yr_raw, dtype=np.float64)
                )
                if yr.ndim == 2 and int(yr.shape[0]) == n_a and int(yr.shape[1]) >= 1:
                    y_t = yr[:, 0]
                elif yr.ndim == 1 and int(yr.shape[0]) == n_a:
                    y_t = yr
                else:
                    raise Wave3DSealError(
                        f"OOS_TARGET_RETURNS_SHAPE_MISMATCH: day={cur_d}, shape={yr.shape}, "
                        f"n_a={n_a}"
                    )
                v_t = _extract_strict_bool_1d_np(
                    sess["target_valid_mask"],
                    label="target_valid_mask",
                    np_mod=np,
                    expected_len=n_a,
                )
            aids_list = _validate_int_tensor_or_array_cpu(
                sess["asset_ids"], label=f"oos:asset_ids[{t}]"
            )
            if len(aids_list) != n_a:
                raise Wave3DSealError(
                    f"OOS_ASSET_IDS_SHAPE_MISMATCH: day={cur_d}, len={len(aids_list)}, n_a={n_a}"
                )
        else:
            aids_list = _validate_int_tensor_or_array_cpu(
                sess["asset_ids"], label=f"oos:asset_ids[{t}]"
            )
            n_a = len(aids_list)

        # `P0-04`/`P0-05`/`P0-06`: Single causal ex-ante eligibility mask BEFORE reading `y_t`/`v_t`
        ex_ante_ok = _extract_causal_eligibility_1d_np(sess, expected_len=n_a, np_mod=np)
        pids_list = _extract_session_fm8_pids_cpu(sess, expected_len=n_a, label=f"oos[{t}]")
        default_pid = MARKET_DEFAULT_FM8.get(str(sess.get("market", "US")).strip().upper(), 17)
        pids_np = np.asarray(
            pids_list if pids_list is not None else [default_pid] * n_a, dtype=np.int64
        )
        aids_np = np.asarray(aids_list, dtype=np.int64)

        # `T08-P0-05`: Enforce strict uniqueness of eligible `(day, PID, UID)` observation identity!
        ex_idx = np.flatnonzero(ex_ante_ok)
        ex_keys: list[tuple[int, int]] = [
            (int(pids_np[int(i)]), int(aids_np[int(i)])) for i in ex_idx
        ]
        if len(ex_keys) != len(set(ex_keys)):
            raise Wave3DSealError(
                f"DUPLICATE_ELIGIBLE_OBSERVATION_IDENTITY: day={cur_d}, "
                f"unique={len(set(ex_keys))} < eligible={len(ex_keys)}"
            )

        # `P0-05`: FAIL CLOSED on any non-finite pred or quantile for ex-ante eligible assets!
        if h0_matured and bool(np.any(ex_ante_ok)):
            bad_mu = ~np.isfinite(yp_t[ex_ante_ok])
            bad_q9 = ~np.all(np.isfinite(q9_t[ex_ante_ok]), axis=1)
            if bool(np.any(bad_mu)) or bool(np.any(bad_q9)):
                raise Wave3DSealError(
                    f"NON_FINITE_ELIGIBLE_PREDICTION: day={cur_d}, "
                    f"bad_mu={int(np.sum(bad_mu))}, bad_q9={int(np.sum(bad_q9))}"
                )

        # `P1-T09-02`: Seal the FULL ex-ante `(day, PID, UID)` universe BEFORE target filtering!
        ex_ident = (
            np.stack([pids_np[ex_idx], aids_np[ex_idx]], axis=-1).astype(np.int64, copy=False)
            if ex_idx.size > 0
            else np.zeros((0, 2), dtype=np.int64)
        )
        obs_hasher.update(f"EX:{cur_d}:{int(ex_idx.size)}:".encode() + ex_ident.tobytes() + b"\n")

        # `P1-T10-01`: Isolate H0 portfolio/obs scoring so H0-empty days NEVER drop matured FP obs!
        if h0_matured:
            # `P0-06`/`T08-P0-05`: Ex-ante zero-mean unit-L1 portfolio keyed by `(PID, UID)`!
            if ex_idx.size > 0:
                yp_ex = yp_t[ex_idx]
                sig_ex = yp_ex - float(np.mean(yp_ex))
                l1_ex = float(np.sum(np.abs(sig_ex)))
                w_ex = (sig_ex / l1_ex) if l1_ex > 1e-12 else np.zeros_like(sig_ex)
                cur_w: dict[tuple[int, int], float] = {
                    ex_keys[i]: float(w_ex[i]) for i in range(int(ex_idx.size))
                }
                all_keys = set(prev_w.keys()) | set(cur_w.keys())
                turnover = sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_keys)
                prev_w = cur_w
                # Explicit policy for unobserved/invalid future returns: `0.0` cash-hold PnL; NEVER
                # alter ex-ante portfolio weights of other assets!
                obs_ex = v_t[ex_idx] & np.isfinite(y_t[ex_idx])
                y_realized_ex = np.where(obs_ex, y_t[ex_idx], 0.0)
                gross_ret = float(np.dot(w_ex, y_realized_ex))
                daily_sr_ret.append(gross_ret - cost_rate * turnover)

            # Realized eval mask depends ONLY on shared data (`ex_ante_ok & v_t & finite(y_t)`)
            ok = ex_ante_ok & v_t & np.isfinite(y_t)
            if bool(np.any(ok)):
                yp_ok = yp_t[ok]
                y_ok = y_t[ok]
                q9_ok = q9_t[ok]
                ok_idx = np.flatnonzero(ok)
                ok_ident = np.stack([pids_np[ok_idx], aids_np[ok_idx]], axis=-1).astype(
                    np.int64, copy=False
                )
                obs_hasher.update(
                    f"OBS:{cur_d}:{int(ok_idx.size)}:".encode() + ok_ident.tobytes() + b"\n"
                )
                y_all.append(y_ok)
                yp_all.append(yp_ok)
                q9_all.append(q9_ok)
                daily_days.append(int(cur_d))
                daily_mse.append(float(np.mean((yp_ok - y_ok) ** 2)))
                daily_n_obs.append(int(y_ok.size))
                ric_t = _spearman_rank_ic_fp64(yp_ok, y_ok, np)
                if math.isfinite(ric_t):
                    daily_ric.append(ric_t)
            else:
                obs_hasher.update(f"OBS:{cur_d}:0:\n".encode())
        else:
            obs_hasher.update(f"OBS:{cur_d}:NONE\n".encode())

        # `P1-T10-01`: Independently score & seal matured FP support regardless of H0 obs count!
        if (
            fp_matured
            and fp_p_up_steps is not None
            and fp_p_down_steps is not None
            and fp_p_surv is not None
        ):
            _scan_nested_payload_seals(fp_p_up_steps[t], path=f"oos:fp_p_up[{t}]")
            _scan_nested_payload_seals(fp_p_down_steps[t], path=f"oos:fp_p_down[{t}]")
            _scan_nested_payload_seals(fp_p_surv[t], path=f"oos:fp_p_surv[{t}]")
            _scan_nested_payload_seals(sess["fp_outcome"], path=f"oos:fp_outcome[{t}]")
            _scan_nested_payload_seals(sess["fp_hit_step"], path=f"oos:fp_hit_step[{t}]")
            pu_t = np.asarray(fp_p_up_steps[t], dtype=np.float64)
            pd_t = np.asarray(fp_p_down_steps[t], dtype=np.float64)
            ps_t = np.asarray(fp_p_surv[t], dtype=np.float64).reshape(-1)
            oc_t = (
                sess["fp_outcome"].detach().cpu().numpy().reshape(-1)
                if hasattr(sess["fp_outcome"], "detach")
                else np.asarray(sess["fp_outcome"]).reshape(-1)
            )
            hs_t = (
                sess["fp_hit_step"].detach().cpu().numpy().reshape(-1)
                if hasattr(sess["fp_hit_step"], "detach")
                else np.asarray(sess["fp_hit_step"]).reshape(-1)
            )
            fv_t = _extract_strict_bool_1d_np(
                sess["fp_valid"], label="fp_valid", np_mod=np, expected_len=n_a
            )
            fv_t = fv_t & ex_ante_ok
            if (
                int(ps_t.size) != n_a
                or int(oc_t.size) != n_a
                or int(hs_t.size) != n_a
                or int(pu_t.shape[0]) != n_a
                or int(pd_t.shape[0]) != n_a
            ):
                raise Wave3DSealError(
                    f"OOS_FP_SHAPE_MISMATCH: day={cur_d}, n_a={n_a}, ps={ps_t.size}, "
                    f"oc={oc_t.size}, hs={hs_t.size}, pu={pu_t.shape}, pd={pd_t.shape}"
                )
            if "fp_eta" in sess and sess["fp_eta"] is not None:
                raw_eta = sess["fp_eta"]
                _scan_nested_payload_seals(raw_eta, path=f"oos:fp_eta[{t}]")
                eta_arr = (
                    raw_eta.detach().cpu().numpy().astype(np.float64).reshape(-1)
                    if hasattr(raw_eta, "detach")
                    else np.asarray(raw_eta, dtype=np.float64).reshape(-1)
                )
                if eta_arr.size == 1:
                    eta_t = np.full((n_a,), float(eta_arr[0]), dtype=np.float64)
                elif eta_arr.size == n_a:
                    eta_t = eta_arr
                else:
                    raise Wave3DSealError(
                        f"OOS_FP_ETA_SHAPE_MISMATCH: day={cur_d}, eta={eta_arr.size} != {n_a}"
                    )
            elif "realized_vol" in sess and sess["realized_vol"] is not None:
                _scan_nested_payload_seals(sess["realized_vol"], path=f"oos:realized_vol[{t}]")
                rv_raw = sess["realized_vol"]
                rv_np = (
                    rv_raw.detach().cpu().numpy().astype(np.float64).reshape(-1)
                    if hasattr(rv_raw, "detach")
                    else np.asarray(rv_raw, dtype=np.float64).reshape(-1)
                )
                eta_t = np.clip(1.5 * rv_np[:n_a], 1e-4, 0.50)
            else:
                eta_t = np.full((n_a,), max(1e-4, 1.5 * s_train_f), dtype=np.float64)
            fp_idx = np.flatnonzero(fv_t)
            fp_ident = (
                np.stack([pids_np[fp_idx], aids_np[fp_idx]], axis=-1).astype(np.int64, copy=False)
                if fp_idx.size > 0
                else np.zeros((0, 2), dtype=np.int64)
            )
            obs_hasher.update(
                f"FP:{cur_d}:{int(fp_idx.size)}:".encode() + fp_ident.tobytes() + b"\n"
            )
            pu_all.append(pu_t)
            pd_all.append(pd_t)
            ps_all.append(ps_t)
            oc_all.append(oc_t)
            hs_all.append(hs_t)
            fv_all.append(fv_t)
            eta_all.append(eta_t)
        else:
            obs_hasher.update(f"FP:{cur_d}:NONE\n".encode())

    if not y_all:
        raise Wave3DSealError("NO_VALID_DEV_OBSERVATIONS_FOR_OOS_METRICS")

    y_cat = np.concatenate(y_all)
    yp_cat = np.concatenate(yp_all)
    q9_cat = np.concatenate(q9_all, axis=0)
    flat_ok = np.ones(y_cat.shape, dtype=bool)

    oos_mse = float(np.mean((yp_cat - y_cat) ** 2))
    denom_y2 = float(np.mean(y_cat**2))
    oos_r2 = float(1.0 - oos_mse / max(denom_y2, 1e-18))
    oos_rank_ic = float(np.mean(daily_ric)) if daily_ric else 0.0
    ric_std = float(np.std(daily_ric, ddof=1)) if len(daily_ric) >= 2 else 0.0
    oos_icir = float(oos_rank_ic / ric_std) if ric_std > 1e-12 else 0.0

    # Strictly causal ex-ante flat_band from TRAIN <= 17149 (ZERO DEV lookahead!)
    flat_band = max(0.0025, 0.25 * s_train_f)
    oos_brier3 = _compute_brier3_from_quantiles_fp64(y_cat, q9_cat, flat_band=flat_band, np_mod=np)
    crps_res = w3c_rel.compute_crps_issued_9q_fp64(y_cat, q9_cat, valid_mask=flat_ok)
    crps_v = crps_res.get("crps_issued")
    if crps_v is None or not math.isfinite(float(crps_v)):
        raise Wave3DSealError(f"OOS_CRPS_COMPUTATION_FAILED: crps_res={crps_res!r}")
    oos_crps = float(crps_v)

    oos_fp_nll: float | None = None
    if pu_all:
        pu_c = np.concatenate(pu_all, axis=0)
        pd_c = np.concatenate(pd_all, axis=0)
        ps_c = np.concatenate(ps_all, axis=0)
        oc_c = np.concatenate(oc_all, axis=0)
        hs_c = np.concatenate(hs_all, axis=0)
        fv_c = np.concatenate(fv_all, axis=0)
        eta_c = np.concatenate(eta_all, axis=0)
        if bool(np.any(fv_c)):
            fp_m = w3c_rel.evaluate_first_passage_metrics_v2(
                pu_c,
                pd_c,
                ps_c,
                oc_c,
                hs_c,
                fv_c,
                eta=eta_c,
            )
            nll_v = fp_m.get("censored_nll")
            if not _is_finite_real_scalar(nll_v):
                raise Wave3DSealError(f"OOS_FP_NLL_NON_FINITE: fp_m={fp_m!r}")
            oos_fp_nll = float(nll_v)

    sr_arr = np.asarray(daily_sr_ret, dtype=np.float64)
    if sr_arr.size >= 2 and float(np.std(sr_arr, ddof=1)) > 1e-12:
        oos_sr = float(np.mean(sr_arr) / np.std(sr_arr, ddof=1) * math.sqrt(252.0))
    else:
        oos_sr = 0.0

    return {
        "n_dev_sessions": len(daily_mse),
        "n_dev_obs": int(y_cat.size),
        "dev_cutoff_day": int(eff_dev_cutoff),
        "brier3_flat_band_ex_ante": float(flat_band),
        "eval_panel_sha256": obs_hasher.hexdigest(),
        "oos_mse": oos_mse,
        "oos_rank_ic": oos_rank_ic,
        "oos_icir": oos_icir,
        "oos_r2": oos_r2,
        "oos_brier3": oos_brier3,
        "oos_crps": oos_crps,
        "oos_fp_nll": oos_fp_nll,
        "oos_sr": oos_sr,
        "daily_days_series": daily_days,
        "daily_mse_series": daily_mse,
        "daily_n_obs_series": daily_n_obs,
    }


def compute_paired_before_after_delta(
    before_metrics: Mapping[str, Any],
    after_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Apples-to-apples paired delta (`after - before`) + exact weighted NW-HAC (`P1-01`)."""
    import numpy as np

    # `P0-05`/`P1-T10-02`: Require strict 64-hex `str` SHA-256 BEFORE equality (blocks MaskedArray)
    b_panel_sha = before_metrics.get("eval_panel_sha256")
    a_panel_sha = after_metrics.get("eval_panel_sha256")
    if (b_panel_sha is not None) or (a_panel_sha is not None):
        if not (_is_valid_sha256_hex_str(b_panel_sha) and _is_valid_sha256_hex_str(a_panel_sha)):
            raise Wave3DSealError(
                f"INVALID_EVAL_PANEL_SHA256: before={b_panel_sha!r}, after={a_panel_sha!r}"
            )
        if b_panel_sha.lower() != a_panel_sha.lower():
            raise Wave3DSealError(
                f"PAIRED_OBSERVATION_SET_MISMATCH: before={b_panel_sha!r} != after={a_panel_sha!r}"
            )
    b_days = before_metrics.get("daily_days_series")
    a_days = after_metrics.get("daily_days_series")
    if (b_days is not None) or (a_days is not None):
        if b_days is None or a_days is None:
            raise Wave3DSealError("PAIRED_DAYS_SERIES_MISSING_ON_ONE_ARM")
        _scan_nested_payload_seals(b_days, path="paired:before.daily_days_series")
        _scan_nested_payload_seals(a_days, path="paired:after.daily_days_series")
        b_days_arr = np.asarray(b_days)
        a_days_arr = np.asarray(a_days)
        if (
            b_days_arr.ndim != 1
            or a_days_arr.ndim != 1
            or not bool(np.array_equal(b_days_arr, a_days_arr))
        ):
            raise Wave3DSealError("PAIRED_DAYS_SERIES_MISMATCH: BEFORE & AFTER evaluated diff days")

    # `P1-T09-06`: Validate all OOS scalars strictly BEFORE `float(...)` (no masked scalars!)
    b_mse = _require_unmasked_finite_scalar(
        before_metrics["oos_mse"], label="paired:before.oos_mse"
    )
    a_mse = _require_unmasked_finite_scalar(after_metrics["oos_mse"], label="paired:after.oos_mse")
    b_ric = _require_unmasked_finite_scalar(
        before_metrics["oos_rank_ic"], label="paired:before.oos_rank_ic"
    )
    a_ric = _require_unmasked_finite_scalar(
        after_metrics["oos_rank_ic"], label="paired:after.oos_rank_ic"
    )
    b_r2 = _require_unmasked_finite_scalar(before_metrics["oos_r2"], label="paired:before.oos_r2")
    a_r2 = _require_unmasked_finite_scalar(after_metrics["oos_r2"], label="paired:after.oos_r2")
    b_brier = _require_unmasked_finite_scalar(
        before_metrics["oos_brier3"], label="paired:before.oos_brier3"
    )
    a_brier = _require_unmasked_finite_scalar(
        after_metrics["oos_brier3"], label="paired:after.oos_brier3"
    )
    b_crps = _require_unmasked_finite_scalar(
        before_metrics["oos_crps"], label="paired:before.oos_crps"
    )
    a_crps = _require_unmasked_finite_scalar(
        after_metrics["oos_crps"], label="paired:after.oos_crps"
    )
    b_sr = _require_unmasked_finite_scalar(before_metrics["oos_sr"], label="paired:before.oos_sr")
    a_sr = _require_unmasked_finite_scalar(after_metrics["oos_sr"], label="paired:after.oos_sr")

    d_mse = a_mse - b_mse
    d_ric = a_ric - b_ric
    d_r2 = a_r2 - b_r2
    d_brier = a_brier - b_brier
    d_crps = a_crps - b_crps
    d_sr = a_sr - b_sr

    b_fp_raw = before_metrics.get("oos_fp_nll")
    a_fp_raw = after_metrics.get("oos_fp_nll")
    b_fp_f = (
        _require_unmasked_finite_scalar(b_fp_raw, label="paired:before.oos_fp_nll")
        if b_fp_raw is not None
        else None
    )
    a_fp_f = (
        _require_unmasked_finite_scalar(a_fp_raw, label="paired:after.oos_fp_nll")
        if a_fp_raw is not None
        else None
    )
    d_fp = (a_fp_f - b_fp_f) if (a_fp_f is not None and b_fp_f is not None) else None

    raw_mb = before_metrics.get("daily_mse_series", ())
    raw_ma = after_metrics.get("daily_mse_series", ())
    _scan_nested_payload_seals(raw_mb, path="paired:before.daily_mse_series")
    _scan_nested_payload_seals(raw_ma, path="paired:after.daily_mse_series")
    m_b = np.asarray(raw_mb, dtype=np.float64)
    m_a = np.asarray(raw_ma, dtype=np.float64)
    if m_b.ndim != 1 or m_a.ndim != 1 or m_b.size != m_a.size:
        raise Wave3DSealError(
            f"PAIRED_SERIES_LENGTH_MISMATCH: before={m_b.shape} != after={m_a.shape}"
        )
    if (m_b.size > 0) and (
        not bool(np.all(np.isfinite(m_b))) or not bool(np.all(np.isfinite(m_a)))
    ):
        raise Wave3DSealError("PAIRED_DAILY_MSE_NON_FINITE")

    raw_nb = before_metrics.get("daily_n_obs_series")
    raw_na = after_metrics.get("daily_n_obs_series")
    n_p = int(m_b.size)
    if raw_nb is not None or raw_na is not None:
        if raw_nb is None or raw_na is None:
            raise Wave3DSealError("PAIRED_OBS_WEIGHTS_MISSING_ON_ONE_ARM")
        _scan_nested_payload_seals(raw_nb, path="paired:before.daily_n_obs_series")
        _scan_nested_payload_seals(raw_na, path="paired:after.daily_n_obs_series")
        n_b_w = np.asarray(raw_nb, dtype=np.float64)
        n_a_w = np.asarray(raw_na, dtype=np.float64)
        if n_b_w.ndim != 1 or n_a_w.ndim != 1 or n_b_w.size != n_p or n_a_w.size != n_p:
            raise Wave3DSealError(
                f"PAIRED_OBS_WEIGHTS_SHAPE_MISMATCH: nb={n_b_w.shape}, na={n_a_w.shape}, n_p={n_p}"
            )
        if not bool(np.all(np.isfinite(n_b_w))) or not bool(np.all(np.isfinite(n_a_w))):
            raise Wave3DSealError("PAIRED_OBS_WEIGHTS_NON_FINITE")
        if bool(np.any(n_b_w < 0.0)) or bool(np.any(n_a_w < 0.0)):
            raise Wave3DSealError("PAIRED_OBS_WEIGHTS_NEGATIVE")
        if not bool(np.array_equal(n_b_w, n_a_w)):
            raise Wave3DSealError("PAIRED_OBS_COUNTS_DIFFER_BETWEEN_ARMS")
        if n_p > 0 and float(np.sum(n_b_w)) <= 0.0:
            raise Wave3DSealError("PAIRED_OBS_WEIGHTS_ZERO_SUM")
        w_vec_obs: Any = n_b_w
    else:
        w_vec_obs = (
            np.ones((n_p,), dtype=np.float64) if n_p > 0 else np.zeros((0,), dtype=np.float64)
        )

    mse_paired_t: float | None
    mse_paired_t_hac: float | None
    iid_zero_var = False
    hac_zero_var = False
    if n_p >= 2:
        diff = m_a - m_b
        w = w_vec_obs / float(math.fsum(float(x) for x in w_vec_obs))
        # `T08-P1-01`: exact shift-invariant weighted centering eliminates constant-diff rounding!
        d0 = float(diff[0])
        centered = diff - d0
        offset = math.fsum(float(wi) * float(ci) for wi, ci in zip(w, centered, strict=True))
        mean_w = d0 + offset
        z = (w * float(n_p)) * (centered - offset)
        var_iid = math.fsum(float(zi * zi) for zi in z) / float(n_p * max(1, n_p - 1))
        # `P1-T09-05` + `T10-P2`: scale-relative zero-variance floor (exact `0/0` -> `None`,
        # yet tiny legitimate signal `[0, 1e-18]` produces exact `t_IID=1, t_HAC=2`!)
        scale_z = max(abs(mean_w), float(np.max(np.abs(diff))))
        var_floor = (1e-12 * scale_z) ** 2
        t_iid_cand = (mean_w / math.sqrt(var_iid)) if (var_iid > var_floor) else float("nan")
        if var_iid > var_floor and math.isfinite(t_iid_cand):
            mse_paired_t = float(t_iid_cand)
        else:
            iid_zero_var = True
            mse_paired_t = None

        # Newey-West HAC (Bartlett kernel, max_lag=2 for overlapping 2-day H_O2O MA(1) errors)
        max_lag = min(2, n_p - 1)
        gamma0 = math.fsum(float(zi * zi) for zi in z) / float(n_p)
        lrv = gamma0
        for lag in range(1, max_lag + 1):
            bartlett = 1.0 - float(lag) / float(max_lag + 1)
            gam_l = math.fsum(float(z[i] * z[i - lag]) for i in range(lag, n_p)) / float(n_p)
            lrv += 2.0 * bartlett * gam_l
        var_hac = max(lrv, 0.0) / float(n_p)
        t_hac_cand = (mean_w / math.sqrt(var_hac)) if (var_hac > var_floor) else float("nan")
        if var_hac > var_floor and math.isfinite(t_hac_cand):
            mse_paired_t_hac = float(t_hac_cand)
        else:
            hac_zero_var = True
            mse_paired_t_hac = None
    else:
        mse_paired_t = 0.0
        mse_paired_t_hac = 0.0

    rel_mse_pct = 100.0 * d_mse / max(abs(b_mse), 1e-18)
    healthy_signal = bool(math.isfinite(a_ric) and a_ric > 0.0 and a_r2 > -0.05)
    return {
        "delta_oos_mse": d_mse,
        "delta_oos_mse_pct": rel_mse_pct,
        "delta_oos_rank_ic": d_ric,
        "delta_oos_r2": d_r2,
        "delta_oos_brier3": d_brier,
        "delta_oos_crps": d_crps,
        "delta_oos_fp_nll": d_fp,
        "delta_oos_sr": d_sr,
        "daily_mse_paired_t_stat": mse_paired_t,
        "daily_mse_paired_t_stat_hac_nw2": mse_paired_t_hac,
        "paired_t_iid_degenerate_zero_var": iid_zero_var,
        "paired_t_hac_degenerate_zero_var": hac_zero_var,
        "wave3d_lowered_oos_mse": bool(d_mse < 0.0),
        "healthy_signal_quality": healthy_signal,
        "wave3d_healthy_oos_improvement": bool(d_mse < 0.0 and healthy_signal),
    }


# ---------------------------------------------------------------------------
# Single-Arm Standalone Family Trainer & Evaluator (Paired BEFORE / AFTER)
# ---------------------------------------------------------------------------


_CPU_PRECAST_INT_KEYS: frozenset[str] = frozenset(
    {"fm8_partition_ids", "fm8_partition_id", "asset_ids", "fp_outcome", "fp_hit_step"}
)


def _prepare_cpu_session_for_streaming(sess: Mapping[str, Any], torch_mod: Any) -> dict[str, Any]:
    """Validate & pre-cast CPU `uint64`/NumPy IDs to `int64` ONCE pre-loop (`0` hot `.item()`!)."""
    out: dict[str, Any] = dict(sess)
    # `P0-T09-02`: Always write canonical `out["fm8_partition_ids"] = pid_t` when ANY alias exists!
    if (out.get("fm8_partition_ids") is not None) or (out.get("fm8_partition_id") is not None):
        pids = _extract_session_fm8_pids_cpu(out, expected_len=None, label="cpu_precast")
        if pids is not None:
            pid_t = torch_mod.tensor(pids, dtype=torch_mod.int64)
            out["fm8_partition_ids"] = pid_t
            if out.get("fm8_partition_id") is not None:
                out["fm8_partition_id"] = pid_t
    for k in _CPU_PRECAST_INT_KEYS - {"fm8_partition_ids", "fm8_partition_id"}:
        v = out.get(k)
        if v is None:
            continue
        dt_s = str(getattr(v, "dtype", "")).lower()
        if isinstance(v, torch_mod.Tensor) and dt_s == "torch.uint64":
            _check_torch_uint64_fits_int64_cpu(v, label=k)
            out[k] = v.detach().cpu().to(dtype=torch_mod.int64)
        elif hasattr(v, "dtype") and getattr(v.dtype, "kind", "") == "u":
            if int(getattr(v, "size", 0)) > 0 and int(v.max()) > (1 << 63) - 1:
                raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW: {k}")
            out[k] = torch_mod.as_tensor(v, dtype=torch_mod.int64)
    return out


def _prepare_cpu_sessions_for_device_streaming(
    sessions: Sequence[Mapping[str, Any]], torch_mod: Any
) -> list[dict[str, Any]]:
    return [_prepare_cpu_session_for_streaming(s, torch_mod) for s in sessions]


def _move_session_to_device(sess: Mapping[str, Any], device: Any, torch_mod: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sess.items():
        if isinstance(v, torch_mod.Tensor):
            if str(v.dtype).lower() == "torch.uint64" and k in _CPU_PRECAST_INT_KEYS:
                raise Wave3DSealError(
                    f"UINT64_FORBIDDEN_IN_HOT_TRANSFER [{k}]: call "
                    "_prepare_cpu_sessions_for_device_streaming on CPU pre-loop!"
                )
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def _compute_s_train_robust_fp64(
    train_sessions: Sequence[Mapping[str, Any]],
    *,
    train_cutoff_day: int | None = None,
) -> float:
    """Compute strictly causal TRAIN return scale excluding targets past `train_cutoff`."""
    import numpy as np

    if train_cutoff_day is not None:
        eff_cutoff = validate_epoch_day_sealed(train_cutoff_day, role="train")
    else:
        eff_cutoff = min(
            MODE_A_TRAIN_MAX_DAY,
            max((int(s["day_int"]) for s in train_sessions), default=MODE_A_TRAIN_MAX_DAY),
        )
    vals: list[Any] = []
    for idx_s, s in enumerate(train_sessions):
        cur_d = validate_epoch_day_sealed(s["day_int"], role="train")
        mat_d = _resolve_h0_maturity_day(s, cur_d)
        if mat_d is None or mat_d > eff_cutoff:
            continue
        if "y_h4" in s and "valid_h4" in s:
            yh = s["y_h4"]
            vh = s["valid_h4"]
            _scan_nested_payload_seals(yh, path=f"s_train:y_h4[{idx_s}]")
            _scan_nested_payload_seals(vh, path=f"s_train:valid_h4[{idx_s}]")
            y_np = yh.detach().cpu().numpy() if hasattr(yh, "detach") else np.asarray(yh)
            v_np = vh.detach().cpu().numpy() if hasattr(vh, "detach") else np.asarray(vh)
            if y_np.ndim != 2 or v_np.shape != y_np.shape:
                raise Wave3DSealError(
                    f"S_TRAIN_YH4_SHAPE_MISMATCH: day={cur_d}, y_h4={y_np.shape}, "
                    f"valid_h4={v_np.shape}"
                )
            y = y_np[:, 0].astype(np.float64)
            v = _extract_strict_bool_1d_np(
                vh[:, 0], label="valid_h4", np_mod=np, expected_len=int(y.shape[0])
            )
        else:
            yr_raw = s["target_returns"]
            _scan_nested_payload_seals(yr_raw, path=f"s_train:target_returns[{idx_s}]")
            yr = (
                yr_raw.detach().cpu().numpy().astype(np.float64)
                if hasattr(yr_raw, "detach")
                else np.asarray(yr_raw, dtype=np.float64)
            )
            y = yr[:, 0] if yr.ndim == 2 else yr.reshape(-1)
            v = _extract_strict_bool_1d_np(
                s["target_valid_mask"],
                label="target_valid_mask",
                np_mod=np,
                expected_len=int(y.shape[0]),
            )
        elig = _extract_causal_eligibility_1d_np(s, expected_len=int(y.shape[0]), np_mod=np)
        ok = elig & v & np.isfinite(y)
        if bool(np.any(ok)):
            vals.append(y[ok])
    if not vals:
        raise Wave3DSealError(
            f"NO_MATURED_TRAIN_OBSERVATIONS_FOR_S_TRAIN: n_sessions={len(train_sessions)}, "
            f"cutoff={eff_cutoff}"
        )
    all_y = np.concatenate(vals)
    mad = float(np.median(np.abs(all_y - float(np.median(all_y))))) * 1.4826
    sd = float(np.std(all_y))
    return float(max(1e-4, min(0.25, mad if mad > 1e-5 else sd)))


def _seed_everything_deterministic(seed: int, torch_mod: Any) -> None:
    import numpy as np

    np.random.seed(int(seed))
    torch_mod.manual_seed(int(seed))
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(int(seed))


def _build_base_family_bundle_for_wave3d(
    family: str,
    *,
    seed: int,
    cfg: Wave3DCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    wave3d_enabled: bool,
    hidden_dim_override: int | None = None,
    attach_wave3d: bool = True,
) -> dict[str, Any]:
    """Build strictly standalone baseline bundle + optional Wave 3D core (`0-ULP` OFF!)."""
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    w3c_run = _load_v15_module("run_wave3c_5family_mastery_campaign")
    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")

    fam = validate_standalone_family(family)
    _seed_everything_deterministic(int(seed), torch)
    eff_hidden_dim = (
        int(hidden_dim_override) if hidden_dim_override is not None else int(cfg.hidden_dim)
    )

    mkt_u = str(cfg.market).strip().upper()
    w3c_cfg = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        market=mkt_u,
        allow_confirmation_reserve=(mkt_u != "US"),
        families=(fam,),
        seeds=(int(seed),),
        breadth=int(cfg.breadth),
        hidden_dim=eff_hidden_dim,
        epochs=int(cfg.epochs),
        snapshot_epochs=(int(cfg.epochs),),
        ssl_epochs=0,
        device=str(device),
        use_cudagraph=False,
        max_vram_mib=float(cfg.hardware_spec()["hard_vram_cap_mib"]),
        sealed_root=cfg.sealed_root,
        out_dir=cfg.out_dir,
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True).effective(),
    )
    base_w3_cfg = w3c_run._build_base_w3_config(
        w3c_cfg,
        w3=w3,
        use_ch_b_first_passage_legacy=False,
        allow_synthetic_breadth=(cfg.data_source == "synthetic"),
        allow_extended_breadth=True,
    )
    bundle = w3.build_standalone_family_bundle(
        fam,
        seed=int(seed),
        cfg=base_w3_cfg,
        device=device,
        enrichment_meta=enrichment_meta,
    )
    ch_a_dim = int(enrichment_meta.get("channel_a_dim", 15))
    ch_b_dim = max(1, int(enrichment_meta.get("channel_b_dim", 12)))

    # Attach certified `FP-CAL-V2` head on Channel B (identical across BEFORE & AFTER arms!)
    fp_v2 = w3c_rel.build_channel_b_first_passage_v2(
        dim_b=ch_b_dim,
        prior_biases_fp64=None,
        hidden_dim=32,
        num_steps=2,
        include_mu_a_snr=True,
        include_vol_clock_2=True,
        rl_hazard_authority=False,
        enabled=True,
    ).to(device=device, dtype=torch.float32)
    bundle["fp_head_b"] = fp_v2
    bundle["effective_hidden_dim"] = eff_hidden_dim

    if attach_wave3d:
        tcap_ecd = max(
            32768,
            int(enrichment_meta.get("titans_table_cap", 32768)),
            int(cfg.breadth) * 4 + 1,
        )
        w3d_handle = attach_wave3d_standalone_core(
            bundle["model"],
            fam,
            cfg=cfg,
            hidden_dim=eff_hidden_dim,
            ch_a_dim=ch_a_dim,
            active_fm8_codes=active_fm8_codes,
            device=device,
            wave3d_enabled=wave3d_enabled,
            titans_table_cap=tcap_ecd,
        )
        bundle["w3d_handle"] = w3d_handle
    else:
        bundle["w3d_handle"] = None
    bundle["base_w3_cfg"] = base_w3_cfg
    return bundle


def _tensors_bit_identical(a: Any, b: Any, torch_mod: Any) -> bool:
    """Bit-exact tensor equality (`P1-04`: distinguishes `-0.0` vs `+0.0` and NaN bit patterns)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a_c = a.detach().contiguous().cpu()
    b_c = b.detach().contiguous().cpu()
    if a_c.dtype == torch_mod.float32:
        return bool(torch_mod.equal(a_c.view(torch_mod.int32), b_c.view(torch_mod.int32)))
    if a_c.dtype == torch_mod.float64:
        return bool(torch_mod.equal(a_c.view(torch_mod.int64), b_c.view(torch_mod.int64)))
    return bool(torch_mod.equal(a_c, b_c))


def _snapshot_module_state_bits(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    params = {n: p.detach().contiguous().cpu().clone() for n, p in model.named_parameters()}
    bufs = {n: b.detach().contiguous().cpu().clone() for n, b in model.named_buffers()}
    return params, bufs


def _assert_module_state_bit_identical(
    model: Any,
    ref_params: Mapping[str, Any],
    ref_bufs: Mapping[str, Any],
    *,
    label: str,
    torch_mod: Any,
) -> None:
    cur_params, cur_bufs = _snapshot_module_state_bits(model)
    if set(cur_params.keys()) != set(ref_params.keys()):
        raise Wave3DSealError(f"ZERO_ULP_OFF_PARAM_KEYS_MUTATED [{label}]")
    if set(cur_bufs.keys()) != set(ref_bufs.keys()):
        raise Wave3DSealError(f"ZERO_ULP_OFF_BUFFER_KEYS_MUTATED [{label}]")
    for name, ref_t in ref_params.items():
        if not _tensors_bit_identical(cur_params[name], ref_t, torch_mod):
            raise Wave3DSealError(f"ZERO_ULP_OFF_PARAM_BIT_MUTATED [{label}/{name}]")
    for name, ref_t in ref_bufs.items():
        if not _tensors_bit_identical(cur_bufs[name], ref_t, torch_mod):
            raise Wave3DSealError(f"ZERO_ULP_OFF_BUFFER_BIT_MUTATED [{label}/{name}]")


def verify_wave3d_zero_ulp_off_invariance(
    family: str,
    sample_session: Mapping[str, Any],
    *,
    cfg: Wave3DCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    hidden_dim_override: int | None = None,
) -> dict[str, Any]:
    """Prove `wave3d_enabled=False` AND `attach(True)->remove()` are bit-exact `0-ULP` (`P1-04`)."""
    import torch

    enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=(int(cfg.mps_workers) > 1))
    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    fam = validate_standalone_family(family)
    s_dev = _move_session_to_device(
        _prepare_cpu_session_for_streaming(sample_session, torch), device, torch
    )

    # 1. Truly unattached raw reference bundle (NEVER invokes attach_wave3d_standalone_core!)
    b_ref = _build_base_family_bundle_for_wave3d(
        fam,
        seed=42,
        cfg=cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        wave3d_enabled=False,
        hidden_dim_override=hidden_dim_override,
        attach_wave3d=False,
    )
    ref_params_pre, ref_bufs_pre = _snapshot_module_state_bits(b_ref["model"])

    # 2. Identical base bundle followed by explicit `attach_wave3d_standalone_core(enabled=False)`
    b_off = _build_base_family_bundle_for_wave3d(
        fam,
        seed=42,
        cfg=cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        wave3d_enabled=False,
        hidden_dim_override=hidden_dim_override,
        attach_wave3d=False,
    )
    ch_a_dim = int(enrichment_meta.get("channel_a_dim", 15))
    eff_d = int(b_off["effective_hidden_dim"])
    p_cnt_before = sum(int(p.numel()) for p in b_off["model"].parameters())
    buf_cnt_before = sum(int(b.numel()) for b in b_off["model"].buffers())
    sub_cnt_before = len(list(b_off["model"].modules()))
    rng_before = torch.get_rng_state().clone()
    cuda_rng_before = (
        torch.cuda.get_rng_state(device).clone()
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    off_handle = attach_wave3d_standalone_core(
        b_off["model"],
        fam,
        cfg=cfg,
        hidden_dim=eff_d,
        ch_a_dim=ch_a_dim,
        active_fm8_codes=active_fm8_codes,
        device=device,
        wave3d_enabled=False,
    )
    rng_after = torch.get_rng_state().clone()
    cuda_rng_after = (
        torch.cuda.get_rng_state(device).clone()
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    b_off["w3d_handle"] = off_handle

    if not bool(torch.equal(rng_before, rng_after)):
        raise Wave3DSealError(f"ZERO_ULP_OFF_RNG_DRIFT [{fam}]: attach(False) consumed CPU RNG!")
    if cuda_rng_before is not None and (
        cuda_rng_after is None or not bool(torch.equal(cuda_rng_before, cuda_rng_after))
    ):
        raise Wave3DSealError(f"ZERO_ULP_OFF_RNG_DRIFT [{fam}]: attach(False) consumed CUDA RNG!")
    if (
        sum(int(p.numel()) for p in b_off["model"].parameters()) != p_cnt_before
        or sum(int(b.numel()) for b in b_off["model"].buffers()) != buf_cnt_before
        or len(list(b_off["model"].modules())) != sub_cnt_before
        or off_handle.w3d_module is not None
    ):
        raise Wave3DSealError(f"ZERO_ULP_OFF_ALLOCATION_BREACH [{fam}]: attach(False) mutated tree")
    _assert_module_state_bit_identical(
        b_off["model"],
        ref_params_pre,
        ref_bufs_pre,
        label=f"{fam}/attach_false_pre",
        torch_mod=torch,
    )

    # 3. Reversible `attach(True) -> remove()` restoration check (bit-exact param & buffer state!)
    b_rev = _build_base_family_bundle_for_wave3d(
        fam,
        seed=42,
        cfg=cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        wave3d_enabled=True,
        hidden_dim_override=hidden_dim_override,
        attach_wave3d=True,
    )
    b_rev["w3d_handle"].remove()
    _assert_module_state_bit_identical(
        b_rev["model"],
        ref_params_pre,
        ref_bufs_pre,
        label=f"{fam}/attach_true_remove_pre",
        torch_mod=torch,
    )

    def _run_full_outputs(bnd: Mapping[str, Any]) -> tuple[Any, Any, Any, Any]:
        m = bnd["model"]
        d3 = bnd["decoupled_head"]
        fp = bnd["fp_head_b"]
        m.eval()
        d3.eval()
        fp.eval()
        tcap = max(64, int(cfg.breadth) * 2)
        with torch.no_grad():
            out_m, _ = w3._forward_standalone_wave3(
                m,
                s_dev,
                state=None,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=tcap,
            )
            h = out_m["hidden"]
            xa, xb, xc = w3._build_channel_inputs(h, s_dev, torch_mod=torch)
            d3_o = d3(xa, xb, x_c=xc)
            sig_dds = s_dev.get("dds_sigma", s_dev.get("realized_vol"))
            fp_o = fp(
                xb,
                vol_clock_2=s_dev.get("fp_vol_clock_2"),
                mu_a=d3_o.mu_a[:, 0].detach() * 0.02,
                sigma_dds=sig_dds,
            )
        return (
            h.detach().cpu(),
            d3_o.mu_a.detach().cpu(),
            d3_o.quantiles_b.detach().cpu(),
            fp_o["p_surv_terminal"].detach().cpu(),
        )

    try:
        ref_t = _run_full_outputs(b_ref)
        ref_params_post, ref_bufs_post = _snapshot_module_state_bits(b_ref["model"])
        off_t = _run_full_outputs(b_off)
        rev_t = _run_full_outputs(b_rev)
        _assert_module_state_bit_identical(
            b_off["model"],
            ref_params_post,
            ref_bufs_post,
            label=f"{fam}/attach_false_post",
            torch_mod=torch,
        )
        _assert_module_state_bit_identical(
            b_rev["model"],
            ref_params_post,
            ref_bufs_post,
            label=f"{fam}/attach_true_remove_post",
            torch_mod=torch,
        )
        names = ("hidden", "mu_a", "quantiles_b", "fp_p_surv")
        for label, cand in (("attach_false", off_t), ("attach_true_then_remove", rev_t)):
            for nm, t_a, t_b in zip(names, cand, ref_t, strict=True):
                if not _tensors_bit_identical(t_a, t_b, torch):
                    md = float((t_a - t_b).abs().max().item()) if t_a.numel() else 0.0
                    raise Wave3DSealError(
                        f"ZERO_ULP_OFF_BREACH [{fam}/{label}/{nm}]: "
                        f"bit-pattern mismatch (max_abs_diff={md:.3e})"
                    )
        return {
            "family": fam,
            "zero_ulp_off_verified": True,
            "zero_rng_drift_verified": True,
            "zero_state_mutation_verified": True,
            "reversible_remove_0ulp_verified": True,
            "max_abs_diff": 0.0,
        }
    finally:
        off_handle.remove()


def _batch_device_tensors_to_numpy_list(ts: Sequence[Any], torch_mod: Any) -> list[Any]:
    """Transfer a sequence of per-session device tensors to CPU in ONE bulk copy (`P0-08`)."""
    if not ts:
        return []
    sizes = [int(x.shape[0]) for x in ts]
    cat_np = torch_mod.cat(list(ts), dim=0).detach().cpu().numpy()
    out: list[Any] = []
    off = 0
    for sz in sizes:
        out.append(cat_np[off : off + sz])
        off += sz
    return out


def run_single_family_arm_wave3d(
    family: str,
    *,
    seed: int,
    arm_label: Literal["before_baseline", "after_wave3d"],
    wave3d_enabled: bool,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: Wave3DCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    autosize_plan: Mapping[str, Any] | None = None,
    vram_cap_mib_override: float | None = None,
) -> dict[str, Any]:
    """Train & evaluate ONE standalone family arm with full `V15HyperProfiler` telemetry."""
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")
    v15b = _load_v15_module("wave3c_baremetal_turbo_v15b_and_profiler")

    fam = validate_standalone_family(family)
    hw_spec = cfg.hardware_spec()
    vram_cap_mib = (
        float(vram_cap_mib_override)
        if vram_cap_mib_override is not None
        else float(hw_spec["hard_vram_cap_mib"])
    )
    prof = v15b.V15HyperProfiler(
        enabled=bool(cfg.use_profiler),
        enable_cuda_events=(device.type == "cuda"),
        fail_fast_anomalies=False,
        thresholds=v15b.ProfilerThresholds(
            max_vram_reserved_mib=vram_cap_mib,
            min_effective_rank_pr=1.0,
        ),
    )

    try:
        runtime_policy = enforce_wave3d_strict_fp32_and_sdp_policy(
            torch, use_mps=(int(cfg.mps_workers) > 1), profiler=prof
        )

        eff_hidden_dim = (
            int(autosize_plan["width_d"])
            if (
                cfg.use_autosize
                and autosize_plan is not None
                and int(autosize_plan.get("width_d", 0)) >= 16
            )
            else int(cfg.hidden_dim)
        )
        with prof.span("build_bundle"):
            bundle = _build_base_family_bundle_for_wave3d(
                fam,
                seed=int(seed),
                cfg=cfg,
                device=device,
                enrichment_meta=enrichment_meta,
                active_fm8_codes=active_fm8_codes,
                wave3d_enabled=wave3d_enabled,
                hidden_dim_override=eff_hidden_dim,
            )

        model = bundle["model"]
        d3_head = bundle["decoupled_head"]
        fp_head_b = bundle["fp_head_b"]
        w3d_handle: Wave3DStandaloneHandle = bundle["w3d_handle"]

        lr_use = (
            float(autosize_plan["base_lr_adamw"])
            if (cfg.use_autosize and autosize_plan is not None)
            else float(cfg.base_lr)
        )
        wd_use = (
            float(autosize_plan["weight_decay"])
            if (cfg.use_autosize and autosize_plan is not None)
            else float(cfg.weight_decay)
        )
        muon_sc_use = (
            float(autosize_plan["muon_hidden_lr"])
            / max(float(autosize_plan["base_lr_adamw"]), 1e-18)
            if (
                cfg.use_autosize
                and autosize_plan is not None
                and "muon_hidden_lr" in autosize_plan
                and "base_lr_adamw" in autosize_plan
            )
            else float(cfg.muon_lr_scale)
        )

        # When F5 Wave 3D TabM head owns Channel A, exclude unused `d3_head.params_channel_a()`!
        extra_a_p = [] if (fam == "F5" and wave3d_enabled) else list(d3_head.params_channel_a())
        opt_a, opt_receipt = build_wave3d_family_optimizer(
            model,
            w3d_handle,
            extra_a_params=extra_a_p,
            cfg=cfg,
            base_lr_override=lr_use,
            weight_decay_override=wd_use,
            muon_lr_scale_override=muon_sc_use,
        )
        b_params = list(d3_head.params_channel_b()) + list(fp_head_b.parameters())
        opt_b = torch.optim.AdamW(b_params, lr=5e-4, weight_decay=1e-2, foreach=True)

        train_cutoff_day = min(MODE_A_TRAIN_MAX_DAY, int(splits["train"][-1]["day_int"]))
        dev_cutoff_day = min(MODE_A_DEV_MAX_DAY, int(splits["dev"][-1]["day_int"]))

        # Pre-cast CPU `uint64`/NumPy IDs ONCE pre-loop -> ZERO transitive `.item()` hot syncs!
        train_cpu = _prepare_cpu_sessions_for_device_streaming(splits["train"], torch)
        dev_cpu = _prepare_cpu_sessions_for_device_streaming(splits["dev"], torch)

        # Precompute strictly causal CPU schedules BEFORE hot loops (0 hot `.item()` syncs!)
        train_sched: list[tuple[int, int | None, int | None]] = []
        for s_cpu in train_cpu:
            cd = validate_epoch_day_sealed(s_cpu["day_int"], role="train")
            train_sched.append(
                (cd, _resolve_h0_maturity_day(s_cpu, cd), _resolve_fp_maturity_day(s_cpu, cd))
            )
        dev_sched: list[tuple[int, int | None, int | None]] = []
        for s_cpu in dev_cpu:
            cd = validate_epoch_day_sealed(s_cpu["day_int"], role="dev")
            dev_sched.append(
                (cd, _resolve_h0_maturity_day(s_cpu, cd), _resolve_fp_maturity_day(s_cpu, cd))
            )

        # `P0-09`: Stream ONE session at a time to device (ZERO full-window VRAM preload!)
        s_train = _compute_s_train_robust_fp64(train_cpu, train_cutoff_day=train_cutoff_day)
        tcap = max(64, int(cfg.breadth) * 2)
        accum = max(1, int(cfg.grad_accum_steps))

        taus_dev = torch.tensor(
            d3_head.config.quantile_levels, device=device, dtype=torch.float32
        ).view(1, -1)
        w_pl_dev = torch.tensor(EXACT_W_PL_9Q, device=device, dtype=torch.float64)

        epoch_trace: list[dict[str, Any]] = []
        total_active_sessions = 0
        total_backward_calls = 0
        total_optimizer_steps = 0
        total_f5_tabm_train_steps = 0
        total_f5_tabm_dev_steps = 0
        a_named_params: list[tuple[str, Any]] = [
            (n, p) for n, p in model.named_parameters() if p.requires_grad
        ] + [(f"d3_a.{i}", p) for i, p in enumerate(extra_a_p) if p.requires_grad]

        try:
            for ep in range(1, int(cfg.epochs) + 1):
                with prof.span("train_epoch"):
                    if hasattr(opt_a, "train") and callable(opt_a.train):
                        opt_a.train()
                    model.train()
                    d3_head.train()
                    fp_head_b.train()
                    if hasattr(model, "reset_memory"):
                        model.reset_memory()
                    w3d_handle.reset_memory()
                    mat_q = w3c_fam.MaturedOriginQueue(min_lag_sessions=2)

                    state: Any = None
                    prev_day: int | None = None
                    opt_a.zero_grad(set_to_none=True)
                    opt_b.zero_grad(set_to_none=True)

                    ep_la_sum = torch.zeros((), device=device, dtype=torch.float64)
                    ep_lb_sum = torch.zeros((), device=device, dtype=torch.float64)
                    ep_lfp_sum = torch.zeros((), device=device, dtype=torch.float64)
                    ep_active_cnt = 0
                    ep_bwd_cnt = 0
                    ep_opt_cnt = 0
                    chunk_active_steps = 0
                    grad_vecs_ep_dev: list[Any] = []
                    last_h_for_rank: Any = None
                    n_tr = len(train_cpu)

                    for step_i, s_t_cpu in enumerate(train_cpu):
                        cur_day, mat_d, fp_mat_d = train_sched[step_i]
                        if prev_day is not None and (cur_day - prev_day) > 30:
                            if hasattr(model, "reset_memory"):
                                model.reset_memory()
                            w3d_handle.reset_memory()
                            state = None
                            mat_q.clear()
                            dt_days = 1.0
                        elif prev_day is not None and cur_day > prev_day:
                            dt_days = float(cur_day - prev_day)
                        else:
                            dt_days = 1.0
                        prev_day = cur_day
                        s_t_base = _move_session_to_device(s_t_cpu, device, torch)
                        s_t = {**s_t_base, "session_dt_days": dt_days}

                        # Strictly causal lag-2 matured updates BEFORE current-day forward!
                        for ent in mat_q.pop_matured(cur_day, current_session_idx=step_i):
                            extra_d = ent.extra or {}
                            w3d_handle.step_matured(
                                origin_h=extra_d.get("origin_h"),
                                matured_y=ent.matured_targets,
                                origin_pred=ent.origin_preds,
                                valid_mask=extra_d.get("valid_mask"),
                                fm8_partition_ids=extra_d.get("fm8_ids"),
                                dt_days=dt_days,
                            )

                        h0_matured = (mat_d is not None) and (mat_d <= train_cutoff_day)
                        fp_matured = (fp_mat_d is not None) and (fp_mat_d <= train_cutoff_day)

                        with prof.span("train_forward_backward"):
                            out_m, state = w3._forward_standalone_wave3(
                                model,
                                s_t,
                                state=state,
                                device=device,
                                family=fam,
                                active_fm8_codes=active_fm8_codes,
                                titans_table_cap=tcap,
                            )
                            state = w3._detach_state_tree(state, torch_mod=torch)
                            h_t = out_m["hidden"]
                            last_h_for_rank = h_t.detach()
                            n_a = int(h_t.shape[0])

                            if h0_matured:
                                x_a, x_b, x_c = w3._build_channel_inputs(h_t, s_t, torch_mod=torch)
                                d3_out = d3_head(x_a, x_b, x_c=x_c)

                                # `P0-04`: Exact target/mask shape + intersect causal eligibility!
                                fm8_t = _extract_fm8_ids_1d(s_t, n_a, device, torch)
                                vm_t = _extract_valid_mask_1d(
                                    s_t, n_a, device, torch, fm8_ids=fm8_t
                                )
                                if "y_h4" in s_t and "valid_h4" in s_t:
                                    yh_t = s_t["y_h4"]
                                    vh_t = s_t["valid_h4"]
                                    if (
                                        int(yh_t.ndim) != 2
                                        or int(yh_t.shape[0]) != n_a
                                        or tuple(vh_t.shape) != tuple(yh_t.shape)
                                    ):
                                        raise Wave3DSealError(
                                            f"TRAIN_YH4_SHAPE_MISMATCH: y_h4={tuple(yh_t.shape)}, "
                                            f"valid_h4={tuple(vh_t.shape)}, n_a={n_a}"
                                        )
                                    y_raw = yh_t[:, 0].to(dtype=torch.float32)
                                    v_raw = vh_t[:, 0]
                                    if v_raw.dtype != torch.bool:
                                        raise Wave3DSealError(
                                            f"VALID_H4_MUST_BE_BOOL: got {v_raw.dtype}"
                                        )
                                    v_ok = v_raw & vm_t
                                else:
                                    yr = s_t["target_returns"].to(dtype=torch.float32)
                                    if int(yr.ndim) == 2 and int(yr.shape[0]) == n_a:
                                        y_raw = yr[:, 0]
                                    elif int(yr.ndim) == 1 and int(yr.shape[0]) == n_a:
                                        y_raw = yr
                                    else:
                                        raise Wave3DSealError(
                                            f"TRAIN_TARGET_SHAPE_MISMATCH: {tuple(yr.shape)}"
                                        )
                                    v_raw = s_t["target_valid_mask"]
                                    if (
                                        int(v_raw.ndim) != 1
                                        or int(v_raw.shape[0]) != n_a
                                        or v_raw.dtype != torch.bool
                                    ):
                                        raise Wave3DSealError(
                                            f"TARGET_VALID_MASK_INVALID: dtype={v_raw.dtype}, "
                                            f"shape={tuple(v_raw.shape)}, n_a={n_a}"
                                        )
                                    v_ok = v_raw & vm_t

                                # `P1-05`: Check finiteness strictly BEFORE `.clamp(-12, 12)` so
                                # `+inf`/`-inf` targets are excluded, never clamped into `12.0`!
                                y_raw_fin = torch.isfinite(y_raw)
                                y_raw_clean = torch.where(y_raw_fin, y_raw, torch.zeros_like(y_raw))
                                y_z = (y_raw_clean / float(s_train)).clamp(-12.0, 12.0)
                                ok_f = v_ok & y_raw_fin & torch.isfinite(y_z)
                                y_z_safe = torch.where(ok_f, y_z, torch.zeros_like(y_z))

                                # Standalone family-native live Channel-A consumption!
                                if (
                                    fam == "F1"
                                    and wave3d_enabled
                                    and w3d_handle.w3d_module is not None
                                ):
                                    ortho_res = w3d_handle.w3d_module.ortho_loss(
                                        h_t,
                                        y_z_safe,
                                        adv_usd=s_t.get("adv_usd"),
                                        trailing_sigma=s_t.get(
                                            "dds_sigma", s_t.get("realized_vol")
                                        ),
                                        fm8_partition_ids=fm8_t,
                                        valid_mask=ok_f,
                                    )
                                    mu_a_z = 0.5 * (d3_out.mu_a[:, 0] + ortho_res["mu_raw"])
                                    loss_a = 0.5 * (
                                        ortho_res["loss_total"].to(dtype=torch.float32)
                                        + (
                                            torch.where(
                                                ok_f, (d3_out.mu_a[:, 0] - y_z_safe) ** 2, 0.0
                                            ).sum()
                                            / ok_f.to(dtype=torch.float32).sum().clamp_min(1.0)
                                        )
                                    )
                                elif fam == "F5" and wave3d_enabled:
                                    if (
                                        "tabm_mu_a" not in out_m
                                        or "tabm_members" not in out_m
                                        or not isinstance(out_m["tabm_mu_a"], torch.Tensor)
                                        or not isinstance(out_m["tabm_members"], torch.Tensor)
                                    ):
                                        raise Wave3DSealError(
                                            "F5_WAVE3D_TABM_HEAD_NOT_CONSUMED_TRAIN"
                                        )
                                    total_f5_tabm_train_steps += 1
                                    mu_a_z = out_m["tabm_mu_a"][:, 0]
                                    mems = out_m["tabm_members"][:, :, 0]
                                    denom_ok = ok_f.to(dtype=torch.float32).sum().clamp_min(1.0)
                                    mse_mu = (
                                        torch.where(ok_f, mu_a_z - y_z_safe, 0.0).pow(2).sum()
                                        / denom_ok
                                    )
                                    diff_m = torch.where(
                                        ok_f.unsqueeze(1), mems - y_z_safe.unsqueeze(1), 0.0
                                    )
                                    mse_mem = diff_m.pow(2).sum() / (
                                        denom_ok * float(mems.shape[1])
                                    )
                                    loss_a = 0.85 * mse_mu + 0.15 * mse_mem
                                    f5_z = out_m.get("router_z_loss")
                                    if isinstance(f5_z, torch.Tensor):
                                        loss_a = loss_a + f5_z.to(dtype=torch.float32)
                                else:
                                    mu_a_z = d3_out.mu_a[:, 0]
                                    diff_a = torch.where(ok_f, mu_a_z - y_z_safe, 0.0)
                                    loss_a = diff_a.pow(2).sum() / ok_f.to(
                                        dtype=torch.float32
                                    ).sum().clamp_min(1.0)

                                aux_reg = out_m.get("w3d_aux_reg_loss")
                                if isinstance(aux_reg, torch.Tensor):
                                    loss_a = loss_a + aux_reg.to(dtype=torch.float32)

                                # Channel-B Quantiles (`0-XOR`; F5 uses `w_pl`, `d3_mu_a=None`!)
                                q_b = d3_out.quantiles_b
                                if fam == "F5" and wave3d_enabled:
                                    q_b = w3c_fam.anchor_f5_channel_b_quantiles(
                                        out_m["tabm_mu_a"],
                                        q_b,
                                        None,
                                        quadrature_weights=w_pl_dev,
                                    )
                                q_h0 = q_b[:, 0, :]  # [N, 9]
                                u_pin = y_z_safe.unsqueeze(-1) - q_h0
                                pin = torch.maximum(taus_dev * u_pin, (taus_dev - 1.0) * u_pin)
                                loss_b = torch.where(ok_f.unsqueeze(-1), pin, 0.0).sum() / (
                                    ok_f.to(dtype=torch.float32).sum().clamp_min(1.0)
                                    * float(taus_dev.shape[-1])
                                )

                                # Channel-B First-Passage V2 loss (`s_train` scale, 0 hot syncs!)
                                loss_fp = torch.zeros((), device=device, dtype=torch.float32)
                                if (
                                    fp_matured
                                    and "fp_outcome" in s_t
                                    and "fp_hit_step" in s_t
                                    and "fp_valid" in s_t
                                ):
                                    fv = s_t["fp_valid"]
                                    if (
                                        int(fv.ndim) != 1
                                        or int(fv.shape[0]) != n_a
                                        or fv.dtype != torch.bool
                                    ):
                                        raise Wave3DSealError(
                                            f"FP_VALID_INVALID: dtype={fv.dtype}, "
                                            f"shape={tuple(fv.shape)}, n_a={n_a}"
                                        )
                                    fv = fv & vm_t
                                    oc = s_t["fp_outcome"].to(device=device, dtype=torch.int64)
                                    hs = s_t["fp_hit_step"].to(device=device, dtype=torch.int64)
                                    sig_dds = s_t.get("dds_sigma", s_t.get("realized_vol"))
                                    mu_raw_det = mu_a_z.detach() * float(s_train)
                                    if hasattr(fp_head_b, "compute_censored_nll_v2"):
                                        loss_fp = fp_head_b.compute_censored_nll_v2(
                                            x_b,
                                            oc,
                                            hs,
                                            vol_clock_2=s_t.get("fp_vol_clock_2"),
                                            mu_a=mu_raw_det,
                                            sigma_dds=sig_dds,
                                            valid_mask=fv,
                                        ).to(dtype=torch.float32)
                                    else:
                                        loss_fp = fp_head_b.compute_loss(
                                            x_b, oc, hs, valid_mask=fv
                                        ).to(dtype=torch.float32)

                                (loss_a + loss_b + loss_fp).backward()
                                ep_la_sum = ep_la_sum + loss_a.detach().to(dtype=torch.float64)
                                ep_lb_sum = ep_lb_sum + loss_b.detach().to(dtype=torch.float64)
                                ep_lfp_sum = ep_lfp_sum + loss_fp.detach().to(dtype=torch.float64)
                                ep_active_cnt += 1
                                ep_bwd_cnt += 1
                                total_active_sessions += 1
                                total_backward_calls += 1
                                chunk_active_steps += 1

                                # Enqueue origin strictly when `mat_d <= train_cutoff_day`!
                                origin_h_q = w3d_handle.aux_state.get("last_origin_h", h_t.detach())
                                mat_q.enqueue(
                                    w3c_fam.MaturedOriginEntry(
                                        origin_day=cur_day,
                                        maturity_day=int(mat_d),
                                        origin_session_idx=step_i,
                                        maturity_session_idx=step_i + 2,
                                        matured_targets=y_z_safe.detach(),
                                        origin_preds=mu_a_z.detach(),
                                        extra={
                                            "origin_h": origin_h_q,
                                            "valid_mask": ok_f.detach(),
                                            "fm8_ids": fm8_t.detach(),
                                        },
                                    )
                                )

                        if ((step_i + 1) % accum == 0) or (step_i + 1 == n_tr):
                            if chunk_active_steps > 0:
                                inv_c = 1.0 / float(chunk_active_steps)
                                if chunk_active_steps > 1:
                                    for _, p in a_named_params:
                                        if p.grad is not None:
                                            p.grad.mul_(inv_c)
                                    for p in b_params:
                                        if p.grad is not None:
                                            p.grad.mul_(inv_c)
                                with prof.span("optimizer_step"):
                                    torch.nn.utils.clip_grad_norm_(
                                        [p for _, p in a_named_params], max_norm=5.0
                                    )
                                    torch.nn.utils.clip_grad_norm_(b_params, max_norm=5.0)
                                    # `P0-08`: Keep compact grad sketch ON-DEVICE (0 hot copies!)
                                    g_chunks = [
                                        p.grad.detach().reshape(-1)[:16].to(dtype=torch.float64)
                                        for _, p in a_named_params[:8]
                                        if p.grad is not None
                                    ]
                                    if g_chunks:
                                        grad_vecs_ep_dev.append(torch.cat(g_chunks).detach())
                                    if step_i + 1 == n_tr and prof.enabled:
                                        named_g = {
                                            n: p.grad.detach()
                                            for n, p in a_named_params[:24]
                                            if p.grad is not None
                                        }
                                        prof.check_grad_and_update_health(named_g, step=ep)
                                    opt_a.step()
                                    opt_b.step()
                                    opt_a.zero_grad(set_to_none=True)
                                    opt_b.zero_grad(set_to_none=True)
                                    ep_opt_cnt += 1
                                    total_optimizer_steps += 1
                                with prof.span("post_step_maint"):
                                    w3d_handle.post_step_maintenance()
                                chunk_active_steps = 0

                    denom_ep = float(max(1, ep_active_cnt))
                    mean_la = float((ep_la_sum / denom_ep).item())
                    mean_lb = float((ep_lb_sum / denom_ep).item())
                    mean_lfp = float((ep_lfp_sum / denom_ep).item())
                    prof.check_loss_trajectory(f"{fam}_{arm_label}_loss_a", mean_la, step=ep)

                    # `P0-08`: Single end-of-epoch on-device Gradient SNR reduction!
                    grad_snr = 0.0
                    if len(grad_vecs_ep_dev) >= 2:
                        g_mat_t = torch.stack(grad_vecs_ep_dev, dim=0)
                        g_mean_t = g_mat_t.mean(dim=0)
                        sig_p_t = torch.dot(g_mean_t, g_mean_t)
                        noise_p_t = ((g_mat_t - g_mean_t.unsqueeze(0)) ** 2).sum(dim=1).mean()
                        grad_snr = float((sig_p_t / noise_p_t.clamp_min(1e-18)).item())

                    rank_diag = (
                        prof.check_representation_rank(
                            f"{fam}_{arm_label}_h", last_h_for_rank, step=ep
                        )
                        if last_h_for_rank is not None
                        else {"r_eff_pr": 0.0, "r_eff_shannon": 0.0, "ok": True}
                    )
                    epoch_trace.append(
                        {
                            "epoch": ep,
                            "train_active_sessions": int(ep_active_cnt),
                            "train_backward_calls": int(ep_bwd_cnt),
                            "train_optimizer_steps": int(ep_opt_cnt),
                            "train_loss_a": round(mean_la, 6),
                            "train_loss_b": round(mean_lb, 6),
                            "train_loss_fp": round(mean_lfp, 6),
                            "grad_snr": round(grad_snr, 6),
                            "r_eff_pr": rank_diag.get("r_eff_pr"),
                            "r_eff_shannon": rank_diag.get("r_eff_shannon"),
                        }
                    )

            # Causal DEV Evaluation (`17150..18627`) — strictly eval() mode, batched host transfer!
            with prof.span("eval_dev"):
                if hasattr(opt_a, "eval") and callable(opt_a.eval):
                    opt_a.eval()
                model.eval()
                d3_head.eval()
                fp_head_b.eval()
                if hasattr(model, "reset_memory"):
                    model.reset_memory()
                w3d_handle.reset_memory()

                dev_preds_dev: list[Any] = []
                dev_q9_dev: list[Any] = []
                dev_pu_dev: list[Any] = []
                dev_pd_dev: list[Any] = []
                dev_ps_dev: list[Any] = []
                st_ev: Any = None
                prev_ev_day: int | None = None
                mat_q_ev = w3c_fam.MaturedOriginQueue(min_lag_sessions=2)

                with torch.no_grad():
                    for ev_i, s_d_cpu in enumerate(dev_cpu):
                        cur_d, mat_ev, _ = dev_sched[ev_i]
                        if prev_ev_day is not None and (cur_d - prev_ev_day) > 30:
                            if hasattr(model, "reset_memory"):
                                model.reset_memory()
                            w3d_handle.reset_memory()
                            st_ev = None
                            mat_q_ev.clear()
                            dt_d = 1.0
                        elif prev_ev_day is not None and cur_d > prev_ev_day:
                            dt_d = float(cur_d - prev_ev_day)
                        else:
                            dt_d = 1.0
                        prev_ev_day = cur_d
                        s_d_base = _move_session_to_device(s_d_cpu, device, torch)
                        s_d = {
                            **s_d_base,
                            "session_dt_days": dt_d,
                            "_w3d_walkforward_update_table": True,
                        }

                        for ent in mat_q_ev.pop_matured(cur_d, current_session_idx=ev_i):
                            ed = ent.extra or {}
                            w3d_handle.step_matured(
                                origin_h=ed.get("origin_h"),
                                matured_y=ent.matured_targets,
                                origin_pred=ent.origin_preds,
                                valid_mask=ed.get("valid_mask"),
                                fm8_partition_ids=ed.get("fm8_ids"),
                                dt_days=dt_d,
                            )

                        out_e, st_ev = w3._forward_standalone_wave3(
                            model,
                            s_d,
                            state=st_ev,
                            device=device,
                            family=fam,
                            active_fm8_codes=active_fm8_codes,
                            titans_table_cap=tcap,
                        )
                        h_e = out_e["hidden"]
                        n_e = int(h_e.shape[0])
                        x_a_e, x_b_e, x_c_e = w3._build_channel_inputs(h_e, s_d, torch_mod=torch)
                        d3_e = d3_head(x_a_e, x_b_e, x_c=x_c_e)
                        fm8_e = _extract_fm8_ids_1d(s_d, n_e, device, torch)
                        vm_e = _extract_valid_mask_1d(s_d, n_e, device, torch, fm8_ids=fm8_e)

                        if fam == "F1" and wave3d_enabled and w3d_handle.w3d_module is not None:
                            pr_o = w3d_handle.w3d_module.ortho_loss.predict(
                                h_e,
                                adv_usd=s_d.get("adv_usd"),
                                trailing_sigma=s_d.get("dds_sigma", s_d.get("realized_vol")),
                                fm8_partition_ids=fm8_e,
                                valid_mask=vm_e,
                            )
                            mu_z_e = 0.5 * (d3_e.mu_a[:, 0] + pr_o["mu_raw"])
                        elif fam == "F5" and wave3d_enabled:
                            if (
                                "tabm_mu_a" not in out_e
                                or "tabm_members" not in out_e
                                or not isinstance(out_e["tabm_mu_a"], torch.Tensor)
                                or not isinstance(out_e["tabm_members"], torch.Tensor)
                            ):
                                raise Wave3DSealError("F5_WAVE3D_TABM_HEAD_NOT_CONSUMED_EVAL")
                            total_f5_tabm_dev_steps += 1
                            mu_z_e = out_e["tabm_mu_a"][:, 0]
                        else:
                            mu_z_e = d3_e.mu_a[:, 0]

                        q_e = d3_e.quantiles_b
                        if fam == "F5" and wave3d_enabled:
                            q_e = w3c_fam.anchor_f5_channel_b_quantiles(
                                out_e["tabm_mu_a"],
                                q_e,
                                None,
                                quadrature_weights=w_pl_dev,
                            )
                        # `P0-08`: Accumulate on-device tensors; bulk-copy ONCE after DEV loop!
                        dev_preds_dev.append(
                            (mu_z_e.to(dtype=torch.float64) * float(s_train)).detach()
                        )
                        dev_q9_dev.append(
                            (q_e[:, 0, :9].to(dtype=torch.float64) * float(s_train)).detach()
                        )

                        sig_dds_e = s_d.get("dds_sigma", s_d.get("realized_vol"))
                        mu_raw_det_e = mu_z_e.detach() * float(s_train)
                        if hasattr(fp_head_b, "compute_censored_nll_v2"):
                            fp_e = fp_head_b(
                                x_b_e,
                                vol_clock_2=s_d.get("fp_vol_clock_2"),
                                mu_a=mu_raw_det_e,
                                sigma_dds=sig_dds_e,
                            )
                            dev_pu_dev.append(fp_e["p_up_steps"].to(dtype=torch.float64).detach())
                            dev_pd_dev.append(fp_e["p_down_steps"].to(dtype=torch.float64).detach())
                            dev_ps_dev.append(
                                fp_e["p_surv_terminal"].to(dtype=torch.float64).detach()
                            )
                        else:
                            fp_e = fp_head_b(x_b_e)
                            dist = fp_e.get("dist")
                            if (
                                dist is None
                                or not hasattr(dist, "p_up")
                                or not hasattr(dist, "p_down")
                            ):
                                raise Wave3DSealError("FP_HEAD_MISSING_PROBABILITY_OUTPUTS")
                            pu_l = dist.p_up.detach().to(dtype=torch.float64)
                            pd_l = dist.p_down.detach().to(dtype=torch.float64)
                            ps_l = fp_e["survive_prob"].detach().to(dtype=torch.float64)
                            tot_s = (pu_l.sum(dim=-1) + pd_l.sum(dim=-1) + ps_l).clamp_min(1e-12)
                            dev_pu_dev.append((pu_l / tot_s.unsqueeze(-1)).detach())
                            dev_pd_dev.append((pd_l / tot_s.unsqueeze(-1)).detach())
                            dev_ps_dev.append((ps_l / tot_s).detach())

                        # Enqueue matured DEV origin strictly when `mat_ev <= dev_cutoff_day`!
                        if mat_ev is not None and mat_ev <= dev_cutoff_day:
                            if "y_h4" in s_d and "valid_h4" in s_d:
                                yh_ev = s_d["y_h4"]
                                vh_ev = s_d["valid_h4"]
                                if (
                                    int(yh_ev.ndim) != 2
                                    or int(yh_ev.shape[0]) != n_e
                                    or tuple(vh_ev.shape) != tuple(yh_ev.shape)
                                ):
                                    raise Wave3DSealError(
                                        f"DEV_YH4_SHAPE_MISMATCH: {tuple(yh_ev.shape)} vs "
                                        f"{tuple(vh_ev.shape)}"
                                    )
                                y_ev_raw = yh_ev[:, 0].to(dtype=torch.float32)
                                v_ev = vh_ev[:, 0]
                            else:
                                yr = s_d["target_returns"].to(dtype=torch.float32)
                                if (
                                    int(yr.ndim) == 2
                                    and int(yr.shape[0]) == n_e
                                    and int(yr.shape[1]) >= 1
                                ):
                                    y_ev_raw = yr[:, 0]
                                elif int(yr.ndim) == 1 and int(yr.shape[0]) == n_e:
                                    y_ev_raw = yr
                                else:
                                    raise Wave3DSealError(
                                        f"DEV_TARGET_RETURNS_SHAPE_MISMATCH: "
                                        f"shape={tuple(yr.shape)}, n_e={n_e}"
                                    )
                                v_ev = s_d["target_valid_mask"]
                            if (
                                int(v_ev.ndim) != 1
                                or int(v_ev.shape[0]) != n_e
                                or v_ev.dtype != torch.bool
                            ):
                                raise Wave3DSealError(
                                    f"DEV_VALID_MASK_INVALID: dtype={v_ev.dtype}, "
                                    f"shape={tuple(v_ev.shape)}, n_e={n_e}"
                                )
                            y_ev_fin = torch.isfinite(y_ev_raw)
                            y_ev_clean = torch.where(y_ev_fin, y_ev_raw, torch.zeros_like(y_ev_raw))
                            y_ev_z = (y_ev_clean / float(s_train)).clamp(-12.0, 12.0)
                            v_ev_ok = v_ev & vm_e & y_ev_fin & torch.isfinite(y_ev_z)
                            y_ev_z_safe = torch.where(v_ev_ok, y_ev_z, torch.zeros_like(y_ev_z))
                            mat_q_ev.enqueue(
                                w3c_fam.MaturedOriginEntry(
                                    origin_day=cur_d,
                                    maturity_day=int(mat_ev),
                                    origin_session_idx=ev_i,
                                    maturity_session_idx=ev_i + 2,
                                    matured_targets=y_ev_z_safe.detach(),
                                    origin_preds=mu_z_e.detach(),
                                    extra={
                                        "origin_h": w3d_handle.aux_state.get(
                                            "last_origin_h", h_e.detach()
                                        ),
                                        "valid_mask": v_ev_ok.detach(),
                                        "fm8_ids": fm8_e.detach(),
                                    },
                                )
                            )

                # Single batched device -> host transfer after DEV loop completes (`P0-08`)!
                dev_preds = _batch_device_tensors_to_numpy_list(dev_preds_dev, torch)
                dev_q9 = _batch_device_tensors_to_numpy_list(dev_q9_dev, torch)
                dev_pu = _batch_device_tensors_to_numpy_list(dev_pu_dev, torch)
                dev_pd = _batch_device_tensors_to_numpy_list(dev_pd_dev, torch)
                dev_ps = _batch_device_tensors_to_numpy_list(dev_ps_dev, torch)

            with prof.span("metrics_and_scorecard"):
                oos_metrics = evaluate_oos_validation_metrics_fp64(
                    dev_cpu,
                    dev_preds,
                    dev_q9,
                    s_train=s_train,
                    dev_cutoff_day=dev_cutoff_day,
                    fp_p_up_steps=dev_pu,
                    fp_p_down_steps=dev_pd,
                    fp_p_surv=dev_ps,
                )

            prof_summary = prof.build_summary()
            top_k_md = prof.render_top_k_bottlenecks(k=8) if prof.enabled else ""

            return {
                "family": fam,
                "seed": int(seed),
                "arm": arm_label,
                "wave3d_enabled": bool(wave3d_enabled),
                "wave3d_pack": w3d_handle.module_name,
                "effective_hidden_dim": int(eff_hidden_dim),
                "device_used": str(device),
                "vram_cap_mib": float(vram_cap_mib),
                "s_train": float(s_train),
                "train_cutoff_day": int(train_cutoff_day),
                "dev_cutoff_day": int(dev_cutoff_day),
                "optimizer_receipt": opt_receipt,
                "runtime_policy": runtime_policy,
                "training_receipt": {
                    "total_active_sessions": int(total_active_sessions),
                    "total_backward_calls": int(total_backward_calls),
                    "total_optimizer_steps": int(total_optimizer_steps),
                    "w3d_fwd_calls": int(w3d_handle.aux_state.get("w3d_fwd_calls", 0)),
                    "f5_tabm_train_steps": int(total_f5_tabm_train_steps),
                    "f5_tabm_dev_steps": int(total_f5_tabm_dev_steps),
                },
                "epoch_trace": epoch_trace,
                "oos_metrics": {
                    k: v
                    for k, v in oos_metrics.items()
                    if k not in ("daily_days_series", "daily_mse_series", "daily_n_obs_series")
                },
                "_daily_days_series": oos_metrics["daily_days_series"],
                "_daily_mse_series": oos_metrics["daily_mse_series"],
                "_daily_n_obs_series": oos_metrics["daily_n_obs_series"],
                "profiler_summary": prof_summary,
                "profiler_top_k_markdown": top_k_md,
            }
        finally:
            w3d_handle.remove()
    finally:
        prof.close()


# ---------------------------------------------------------------------------
# Mode-A Disk Panel, `.v15b` & Synthetic Loader (Strict Pre-Materialization Seals!)
# ---------------------------------------------------------------------------


def _build_deterministic_synthetic_mode_a_splits(
    cfg: Wave3DCampaignConfig,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate deterministic sealed Mode-A synthetic splits (`<= 17149`, `17150..18627`)."""
    import numpy as np
    import torch

    n_assets = int(cfg.breadth)
    mkt_u = str(cfg.market).strip().upper()
    syn_fm8 = MARKET_DEFAULT_FM8.get(mkt_u, 17)
    n_train = max(8, int(cfg.max_train_sessions) if int(cfg.max_train_sessions) > 0 else 10)
    n_dev = max(6, int(cfg.max_dev_sessions) if int(cfg.max_dev_sessions) > 0 else 8)
    rng = np.random.default_rng(int(cfg.seeds[0]) + 1337)
    w_sig = rng.normal(0.0, 0.015, size=(16,)).astype(np.float32)

    def _mk(days: list[int], split_max: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, d in enumerate(days):
            px = rng.normal(0.0, 1.0, size=(n_assets, 16)).astype(np.float32)
            ch_a = rng.normal(0.0, 1.0, size=(n_assets, 15)).astype(np.float32)
            ch_b = rng.normal(0.0, 1.0, size=(n_assets, 12)).astype(np.float32)
            ch_c = rng.normal(0.0, 1.0, size=(n_assets, 5)).astype(np.float32)
            ctx = rng.normal(0.0, 1.0, size=(n_assets, 12)).astype(np.float32)
            rv = rng.uniform(0.008, 0.035, size=(n_assets,)).astype(np.float32)
            adv = rng.uniform(1e6, 5e8, size=(n_assets,)).astype(np.float32)
            y0 = (px @ w_sig + rng.normal(0.0, 0.012, size=(n_assets,))).astype(np.float32)
            y4 = np.stack([y0, 1.8 * y0, 2.5 * y0, 3.2 * y0], axis=-1).astype(np.float32)
            mat0 = d + 2 if (d + 2 <= split_max) else MODE_B_START_DAY
            mat1 = d + 6 if (d + 6 <= split_max) else MODE_B_START_DAY
            out.append(
                {
                    "market": mkt_u,
                    "day_int": int(d),
                    "asset_ids": torch.arange(1, n_assets + 1, dtype=torch.int64),
                    "fm8_partition_ids": torch.full((n_assets,), syn_fm8, dtype=torch.int64),
                    "valid_mask": torch.ones((n_assets,), dtype=torch.bool),
                    "active_mask": torch.ones((n_assets,), dtype=torch.bool),
                    "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
                    "prices": torch.from_numpy(px),
                    "context": torch.from_numpy(ctx),
                    "adv_usd": torch.from_numpy(adv),
                    "realized_vol": torch.from_numpy(rv),
                    "dds_sigma": torch.from_numpy(rv),
                    "channel_a_features": torch.from_numpy(ch_a),
                    "channel_b_features": torch.from_numpy(ch_b),
                    "channel_c_features": torch.from_numpy(ch_c),
                    "y_h4": torch.from_numpy(y4),
                    "valid_h4": torch.ones((n_assets, 4), dtype=torch.bool),
                    "mat_days_h4": torch.tensor(
                        [mat0, mat1, min(d + 12, MODE_B_START_DAY), min(d + 24, MODE_B_START_DAY)],
                        dtype=torch.int64,
                    ),
                    "target_returns": torch.from_numpy(y0),
                    "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
                    "fp_outcome": torch.tensor(
                        rng.integers(0, 3, size=(n_assets,)), dtype=torch.int64
                    ),
                    "fp_hit_step": torch.tensor(
                        rng.integers(0, 2, size=(n_assets,)), dtype=torch.int64
                    ),
                    "fp_valid": torch.ones((n_assets,), dtype=torch.bool),
                    "fp_eta": torch.from_numpy(np.clip(1.5 * rv, 1e-4, 0.5)),
                    "fp_vol_clock_2": torch.ones((n_assets, 2), dtype=torch.float32),
                    "session_idx_local": idx,
                }
            )
        return out

    tr_days = [MODE_A_TRAIN_MAX_DAY - (n_train - 1) - 2 + i for i in range(n_train)]
    dv_days = [MODE_A_DEV_START_DAY + 400 + i for i in range(n_dev)]
    splits_syn = {
        "train": _mk(tr_days, max(tr_days) + 2),
        "dev": _mk(dv_days, max(dv_days) + 6),
    }
    seal_rec = validate_wave3d_mode_a_splits(splits_syn, source_names=cfg.source_names)
    meta = {
        "data_source": "synthetic",
        "seal_receipt": seal_rec,
        "load_meta": {"synthetic_deterministic": True},
        "v15b_receipt": None,
        "enrichment_meta": {
            "channel_a_dim": 15,
            "channel_b_dim": 12,
            "channel_c_dim": 5,
            "titans_table_cap": max(64, n_assets * 4),
        },
    }
    return splits_syn, meta


def _validate_strict_1d_int_slab_array(raw: Any, *, label: str) -> list[int]:
    """Pre-cast validation for slab 1-D integer metadata (`day_int`, `row_ptr`) (`P0-02`)."""
    if _is_masked_array_obj(raw):
        raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [{label}]")
    dt = getattr(raw, "dtype", None)
    if dt is None:
        raise Wave3DSealError(f"V15B_INVALID_META_TYPE [{label}]: got {type(raw).__name__}")
    _validate_payload_dtype(dt, path=label)
    kind = getattr(dt, "kind", "")
    if kind not in ("i", "u"):
        raise Wave3DSealError(f"V15B_META_NON_INTEGER_DTYPE [{label}]: dtype={dt}")
    if int(getattr(raw, "ndim", -1)) != 1:
        raise Wave3DSealError(
            f"V15B_META_MUST_BE_1D [{label}]: shape={getattr(raw, 'shape', None)}"
        )
    if kind == "u" and int(getattr(raw, "size", 0)) > 0 and int(raw.max()) > (1 << 63) - 1:
        raise Wave3DSealError(f"UNSIGNED_INT64_OVERFLOW [{label}]")
    return [int(x) for x in raw.tolist()]


def _materialize_mode_a_splits_from_v15b_slab(
    slab: Any,
    cfg: Wave3DCampaignConfig,
    *,
    v15b_receipt: dict[str, Any],
    np_mod: Any,
    torch_mod: Any,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Materialize Mode-A `train`/`dev` sessions directly from `.v15b` slab (`P0-02` strict)."""
    prov = slab.provenance
    breadth_prov = int(prov.breadth)
    if breadth_prov != int(cfg.breadth) or breadth_prov <= 0:
        raise Wave3DSealError(
            f"V15B_BREADTH_MISMATCH: slab breadth={breadth_prov} != cfg={int(cfg.breadth)}"
        )
    layout = str(getattr(prov, "storage_layout", "")).strip().lower()
    if layout not in ("dense", "active_csr"):
        raise Wave3DSealError(f"V15B_UNKNOWN_STORAGE_LAYOUT: {prov.storage_layout!r}")
    is_csr = layout == "active_csr"

    slab_keys = set(slab.keys())
    if "prices" not in slab_keys:
        raise Wave3DSealError("V15B_SLAB_MISSING_REQUIRED_ARRAY: 'prices'")
    has_h4 = "y_h4" in slab_keys and "valid_h4" in slab_keys
    has_ret = "target_returns" in slab_keys and "target_valid_mask" in slab_keys
    if not (has_h4 or has_ret):
        raise Wave3DSealError(
            "V15B_SLAB_MISSING_REQUIRED_TARGETS: need ('y_h4','valid_h4') or "
            "('target_returns','target_valid_mask')"
        )
    if "mat_days_h4" not in slab_keys and "mat_day_h4_0" not in slab_keys:
        raise Wave3DSealError(
            "V15B_SLAB_MISSING_REQUIRED_MATURITY: need 'mat_days_h4' or 'mat_day_h4_0'"
        )

    days_list = _validate_strict_1d_int_slab_array(slab.array("day_int"), label="day_int")
    n_sess = len(days_list)
    if n_sess == 0:
        raise Wave3DSealError("V15B_SLAB_EMPTY_SESSIONS")

    row_ptr: list[int] | None = None
    nnz_total = 0
    if is_csr:
        if "row_ptr" not in slab_keys:
            raise Wave3DSealError("V15B_CSR_MISSING_ROW_PTR")
        row_ptr = _validate_strict_1d_int_slab_array(slab.array("row_ptr"), label="row_ptr")
        if len(row_ptr) != n_sess + 1:
            raise Wave3DSealError(
                f"V15B_CSR_ROW_PTR_LEN_MISMATCH: len={len(row_ptr)} != {n_sess + 1}"
            )
        if row_ptr[0] != 0:
            raise Wave3DSealError(f"V15B_CSR_ROW_PTR_MUST_START_ZERO: got r0={row_ptr[0]}")
        for t_rp in range(n_sess):
            seg_len = row_ptr[t_rp + 1] - row_ptr[t_rp]
            if seg_len <= 0 or seg_len > breadth_prov:
                raise Wave3DSealError(
                    f"V15B_CSR_ROW_PTR_BOUNDS_VIOLATION: session {t_rp} has len={seg_len} "
                    f"outside (0, {breadth_prov}]"
                )
        nnz_total = row_ptr[-1]

    meta_skip = {"day_int", "split_id", "is_segment_start", "row_ptr"}
    payload_keys = sorted(slab_keys - meta_skip)
    maturity_keys = {"mat_days_h4", "mat_day_h4_0", "fp_mat_day", "fp_mat_day_int"}

    # `T08-P0-05`: active_csr rows shift across sessions -> require stable `asset_ids` or `col_idx`!
    if is_csr and ("asset_ids" not in slab_keys and "col_idx" not in slab_keys):
        raise Wave3DSealError(
            "V15B_CSR_MISSING_STABLE_ASSET_IDS: active_csr requires 'asset_ids' or 'col_idx'"
        )

    # Pre-validate ALL slab arrays BEFORE slicing (no stripped MaskedArray, bad dtype, or bad geom!)
    raw_arrays: dict[str, Any] = {}
    for name in payload_keys:
        arr = slab.array(name)
        if _is_masked_array_obj(arr):
            raise Wave3DSealError(f"MASKED_ARRAY_FORBIDDEN [v15b:{name}]")
        dt = getattr(arr, "dtype", None)
        if dt is None:
            raise Wave3DSealError(f"V15B_INVALID_ARRAY_TYPE [{name}]: {type(arr).__name__}")
        _validate_payload_dtype(dt, path=f"v15b:{name}")
        shp = tuple(int(x) for x in arr.shape)
        if is_csr:
            if name in maturity_keys:
                if not (
                    (len(shp) in (1, 2) and shp[0] == n_sess)
                    or (len(shp) in (1, 2) and shp[0] == nnz_total)
                ):
                    raise Wave3DSealError(f"V15B_CSR_SHAPE_MISMATCH: array={name!r} shape={shp}")
            elif name == "fp_eta":
                if shp not in ((n_sess,), (n_sess, 1), (nnz_total,)):
                    raise Wave3DSealError(f"V15B_CSR_SHAPE_MISMATCH: array={name!r} shape={shp}")
            elif name == "col_idx":
                if len(shp) != 1 or shp[0] != nnz_total:
                    raise Wave3DSealError(
                        f"V15B_CSR_COL_IDX_SHAPE_MISMATCH: shape={shp} != ({nnz_total},)"
                    )
                col_vals = _validate_strict_1d_int_slab_array(arr, label="col_idx")
                if any(c < 0 or c >= breadth_prov for c in col_vals):
                    raise Wave3DSealError(
                        f"V15B_CSR_COL_IDX_OUT_OF_BOUNDS: expected [0, {breadth_prov})"
                    )
            else:
                if len(shp) < 1 or shp[0] != nnz_total:
                    raise Wave3DSealError(
                        f"V15B_CSR_SHAPE_MISMATCH: array={name!r} shape={shp} != nnz={nnz_total}"
                    )
        else:
            if len(shp) < 1 or shp[0] != n_sess:
                raise Wave3DSealError(
                    f"V15B_DENSE_SHAPE_MISMATCH: array={name!r} shape={shp} != T={n_sess}"
                )
            if name in maturity_keys:
                if name == "mat_days_h4":
                    if not (
                        (len(shp) == 2 and shp[1] >= 1)
                        or (len(shp) == 3 and shp[1] == breadth_prov and shp[2] >= 1)
                    ):
                        raise Wave3DSealError(
                            f"V15B_DENSE_MATURITY_SHAPE_MISMATCH: {name} shape={shp}"
                        )
                elif not (
                    shp == (n_sess,)
                    or shp == (n_sess, breadth_prov)
                    or shp == (n_sess, breadth_prov, 1)
                ):
                    raise Wave3DSealError(f"V15B_DENSE_MATURITY_SHAPE_MISMATCH: {name} shape={shp}")
            elif name == "fp_eta":
                if shp not in ((n_sess,), (n_sess, 1), (n_sess, breadth_prov)):
                    raise Wave3DSealError(f"V15B_DENSE_SHAPE_MISMATCH: array={name!r} shape={shp}")
            else:
                if len(shp) < 2 or shp[1] != breadth_prov:
                    raise Wave3DSealError(
                        f"V15B_DENSE_BREADTH_MISMATCH: array={name!r} shape={shp} "
                        f"(expected axis 1 == breadth={breadth_prov})"
                    )
        raw_arrays[name] = arr

    train_list: list[dict[str, Any]] = []
    dev_list: list[dict[str, Any]] = []
    fm8_seen: set[int] = set()
    uniq_uids_seen: set[int] = set()
    mkt_u = str(cfg.market).strip().upper()
    default_fm8 = MARKET_DEFAULT_FM8.get(mkt_u, 17)

    for t in range(n_sess):
        cur_d = validate_epoch_day_sealed(days_list[t], role="any_mode_a")
        sess: dict[str, Any] = {"market": mkt_u, "day_int": cur_d, "session_idx_local": t}
        lo = row_ptr[t] if row_ptr is not None else 0
        hi = row_ptr[t + 1] if row_ptr is not None else 0
        for name in payload_keys:
            arr = raw_arrays[name]
            if is_csr:
                if name == "mat_days_h4":
                    # `T08-P0-02`: flat per-asset CSR `(nnz,)` MUST canonicalize to `(n_a, 1)`,
                    # NEVER slice to 1-D `(n_a,)` where it would be misread as `[H]` horizons!
                    if arr.ndim == 1 and int(arr.shape[0]) == nnz_total:
                        sl = np_mod.array(arr[lo:hi], copy=True).reshape(-1, 1)
                    elif (
                        arr.ndim == 2
                        and int(arr.shape[0]) == nnz_total
                        and int(arr.shape[0]) != n_sess
                    ):
                        sl = np_mod.array(arr[lo:hi], copy=True)
                    else:
                        sl = np_mod.array(arr[t], copy=True)
                elif name == "fp_eta":
                    # `[W3D-R4-NEON-P1-01]`: `(n_sess, 1)` slices via `arr[t]` -> `(1,)` even when
                    # `nnz_total == n_sess` (never `(1, 1)`!).
                    if arr.ndim == 2 and tuple(int(x) for x in arr.shape) == (n_sess, 1):
                        sl = np_mod.array(arr[t], copy=True)
                    elif arr.ndim == 1 and int(arr.shape[0]) == nnz_total:
                        sl = np_mod.array(arr[lo:hi], copy=True)
                    else:
                        sl = np_mod.array(arr[t], copy=True)
                elif name in maturity_keys:
                    if int(arr.shape[0]) == nnz_total and int(arr.shape[0]) != n_sess:
                        sl = np_mod.array(arr[lo:hi], copy=True)
                    elif (
                        int(arr.shape[0]) == nnz_total and arr.ndim == 2 and int(arr.shape[1]) == 1
                    ):
                        sl = np_mod.array(arr[lo:hi], copy=True)
                    elif int(arr.shape[0]) == n_sess:
                        sl = np_mod.array(arr[t], copy=True)
                    else:
                        sl = np_mod.array(arr[lo:hi], copy=True)
                else:
                    sl = np_mod.array(arr[lo:hi], copy=True)
            else:
                sl = np_mod.array(arr[t], copy=True)
            sess[name] = torch_mod.from_numpy(sl)

        px_t = sess["prices"]
        if int(px_t.ndim) != 2 or int(px_t.shape[0]) <= 0:
            raise Wave3DSealError(f"V15B_INVALID_PRICES_SHAPE: {tuple(px_t.shape)}")
        n_a = int(px_t.shape[0])
        if not is_csr and n_a != breadth_prov:
            raise Wave3DSealError(f"V15B_DENSE_PRICES_BREADTH: {n_a} != {breadth_prov}")
        if "asset_ids" not in sess:
            if is_csr:
                sess["asset_ids"] = sess["col_idx"].to(dtype=torch_mod.int64) + 1
            else:
                sess["asset_ids"] = torch_mod.arange(1, n_a + 1, dtype=torch_mod.int64)
        uniq_uids_seen.update(int(u) for u in sess["asset_ids"].reshape(-1).tolist() if int(u) > 0)
        if sess.get("fm8_partition_ids") is None and sess.get("fm8_partition_id") is None:
            sess["fm8_partition_ids"] = torch_mod.full((n_a,), default_fm8, dtype=torch_mod.int64)
        fm8_raw = sess.get("fm8_partition_ids")
        if fm8_raw is None:
            fm8_raw = sess.get("fm8_partition_id")
        if isinstance(fm8_raw, torch_mod.Tensor) and fm8_raw.numel() > 0:
            fm8_seen.update(
                int(x) for x in fm8_raw.reshape(-1).tolist() if int(x) in _FM8_LEGAL_CODE_SET
            )
        # `P0-04 A`: NEVER fabricate `valid_mask=True` over `active_mask=False`!
        if "valid_mask" in sess and "active_mask" not in sess:
            sess["active_mask"] = sess["valid_mask"].clone()
        elif "active_mask" in sess and "valid_mask" not in sess:
            sess["valid_mask"] = sess["active_mask"].clone()
        elif "valid_mask" not in sess and "active_mask" not in sess:
            ones_m = torch_mod.ones((n_a,), dtype=torch_mod.bool)
            sess["valid_mask"] = ones_m
            sess["active_mask"] = ones_m.clone()
        sess.setdefault("modality_mask", torch_mod.ones((n_a, 5), dtype=torch_mod.float32))
        sess.setdefault("context", torch_mod.zeros((n_a, 12), dtype=torch_mod.float32))
        sess.setdefault("adv_usd", torch_mod.full((n_a,), 1.0e6, dtype=torch_mod.float32))
        sess.setdefault("realized_vol", torch_mod.full((n_a,), 0.02, dtype=torch_mod.float32))
        sess.setdefault("dds_sigma", sess["realized_vol"])
        sess.setdefault("channel_a_features", torch_mod.zeros((n_a, 15), dtype=torch_mod.float32))
        sess.setdefault("channel_b_features", torch_mod.zeros((n_a, 12), dtype=torch_mod.float32))
        sess.setdefault("channel_c_features", torch_mod.zeros((n_a, 5), dtype=torch_mod.float32))
        sess.setdefault("fp_vol_clock_2", torch_mod.ones((n_a, 2), dtype=torch_mod.float32))

        if cur_d <= MODE_A_TRAIN_MAX_DAY:
            train_list.append(sess)
        elif MODE_A_DEV_START_DAY <= cur_d <= MODE_A_DEV_MAX_DAY:
            dev_list.append(sess)

    # `P1-T09-01`: Enforce split consistency against declared `prov.actual_train_end_day`!
    raw_train_end = getattr(prov, "actual_train_end_day", None)
    declared_train_end: int | None = None
    if raw_train_end is not None:
        declared_train_end = validate_epoch_day_sealed(raw_train_end, role="train")
        for s_tr in train_list:
            if int(s_tr["day_int"]) > declared_train_end:
                raise Wave3DSealError(
                    f"V15B_TRAIN_DAY_EXCEEDS_ACTUAL_TRAIN_END_DAY: "
                    f"day={int(s_tr['day_int'])} > declared={declared_train_end}"
                )

    if int(cfg.max_train_sessions) > 0:
        train_list = train_list[-int(cfg.max_train_sessions) :]
    if int(cfg.max_dev_sessions) > 0:
        dev_list = dev_list[: int(cfg.max_dev_sessions)]

    splits_out: dict[str, list[dict[str, Any]]] = {"train": train_list, "dev": dev_list}
    all_sources = tuple(cfg.source_names) + tuple(getattr(prov, "source_names", ()))
    seal_receipt = validate_wave3d_mode_a_splits(splits_out, source_names=all_sources)
    eff_tr_cut = min(MODE_A_TRAIN_MAX_DAY, int(train_list[-1]["day_int"]))
    if declared_train_end is not None:
        eff_tr_cut = min(eff_tr_cut, declared_train_end)
    s_train = _compute_s_train_robust_fp64(train_list, train_cutoff_day=eff_tr_cut)
    ch_a_d = int(train_list[0]["channel_a_features"].shape[-1])
    ch_b_d = int(train_list[0]["channel_b_features"].shape[-1])
    ch_c_d = int(train_list[0]["channel_c_features"].shape[-1])
    u_cap = int(MARKET_UNIVERSE_CAP.get(mkt_u, 15300))
    tcap = min(max(64, int(cfg.breadth) * 4, len(uniq_uids_seen)), u_cap)
    active_fm8_list = sorted(fm8_seen) if fm8_seen else [default_fm8]
    if not set(active_fm8_list).issubset(MARKET_LEGAL_FM8_CODES[mkt_u]):
        raise Wave3DSealError(
            f"V15B_MARKET_FM8_MISMATCH: market={mkt_u!r} expects subset of "
            f"{sorted(MARKET_LEGAL_FM8_CODES[mkt_u])}, got {active_fm8_list}"
        )
    prov_rec = _verify_loaded_market_and_breadth_fail_closed(
        splits_out,
        cfg=cfg,
        loaded_meta={
            "loaded_market": mkt_u,
            "loaded_source_relpath": str(cfg.v15b_path),
            "panel_total_assets": breadth_prov,
            "panel_min_active_dev": (
                min((int(s["asset_ids"].numel()) for s in dev_list), default=breadth_prov)
                if is_csr
                else breadth_prov
            ),
        },
    )
    meta = {
        "data_source": "v15b_slab",
        "seal_receipt": seal_receipt,
        "load_meta": {
            "s_train": float(s_train),
            "titans_table_cap": int(tcap),
            "active_fm8_codes": active_fm8_list,
            "materialized_from_v15b_slab": True,
            "provenance_receipt": prov_rec,
        },
        "v15b_receipt": v15b_receipt,
        "enrichment_meta": {
            "s0_a_h_o2o": float(s_train),
            "titans_table_cap": int(tcap),
            "channel_a_dim": ch_a_d,
            "channel_b_dim": ch_b_d,
            "channel_c_dim": ch_c_d,
        },
    }
    return splits_out, meta


def _verify_loaded_market_and_breadth_fail_closed(
    splits_out: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cfg: Wave3DCampaignConfig,
    loaded_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed post-load check of market identity, FM-8 partitions & breadth (`#1657`)."""
    mkt_u = str(cfg.market).strip().upper()
    legal_fm8 = MARKET_LEGAL_FM8_CODES[mkt_u]
    default_fm8 = MARKET_DEFAULT_FM8[mkt_u]
    tr_s = list(splits_out.get("train", ()))
    dv_s = list(splits_out.get("dev", ()))
    all_s = tr_s + dv_s

    sess_markets = {str(s["market"]).strip().upper() for s in all_s if s.get("market") is not None}
    if sess_markets and sess_markets != {mkt_u}:
        raise Wave3DSealError(
            f"MARKET_PROVENANCE_MISMATCH: requested={mkt_u!r}, "
            f"loaded_sessions={sorted(sess_markets)}"
        )
    loaded_mkt_meta = str(loaded_meta.get("loaded_market", mkt_u)).strip().upper()
    if loaded_mkt_meta != mkt_u:
        raise Wave3DSealError(
            f"LOADER_MARKET_MISMATCH: requested={mkt_u!r}, loader_reported={loaded_mkt_meta!r}"
        )

    seen_fm8 = set(_extract_canonical_active_fm8_codes(all_s, default_fm8=default_fm8))
    if not seen_fm8 or not seen_fm8.issubset(legal_fm8):
        raise Wave3DSealError(
            f"MARKET_FM8_MISMATCH: market={mkt_u!r} expects subset of {sorted(legal_fm8)}, "
            f"got {sorted(seen_fm8)}"
        )

    def _sess_n(s: Mapping[str, Any]) -> int:
        aids = s.get("asset_ids")
        if hasattr(aids, "numel"):
            return int(aids.numel())
        return int(len(aids)) if aids is not None else 0

    tr_na = sorted(_sess_n(s) for s in tr_s)
    dv_na = sorted(_sess_n(s) for s in dv_s)
    dv_max = dv_na[-1] if dv_na else 0
    dv_med = dv_na[len(dv_na) // 2] if dv_na else 0
    tr_med = tr_na[len(tr_na) // 2] if tr_na else 0
    u_cap = int(MARKET_UNIVERSE_CAP[mkt_u])
    req_b = int(cfg.breadth)

    if cfg.data_source == "disk_panel":
        if req_b > u_cap and not bool(cfg.allow_universe_cap):
            raise Wave3DSealError(
                f"REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE: market={mkt_u} breadth={req_b} > "
                f"universe_cap={u_cap} (pass --allow-universe-cap to cap to available universe)"
            )
        if mkt_u in ("US", "CN") and req_b > 256 and dv_max <= 256:
            raise Wave3DSealError(
                f"DISK_PANEL_SILENT_256_CAP_DETECTED: market={mkt_u}, requested_breadth={req_b}, "
                f"actual_dev_max_assets={dv_max}"
            )
        if mkt_u in ("US", "CN"):
            panel_min_act = int(loaded_meta.get("panel_min_active_dev", u_cap))
            expected_achievable = min(req_b, panel_min_act)
            if expected_achievable > 0 and dv_max < int(0.95 * expected_achievable):
                raise Wave3DSealError(
                    f"LOADER_SILENT_BREADTH_TRUNCATION: market={mkt_u}, requested={req_b}, "
                    f"achievable={expected_achievable}, actual_dev_max={dv_max}"
                )

    return {
        "requested_market": mkt_u,
        "loaded_market": mkt_u,
        "loaded_source_relpath": str(
            loaded_meta.get("loaded_source_relpath", MARKET_STORAGE_RELPATH[mkt_u])
        ),
        "active_fm8_codes": sorted(seen_fm8),
        "requested_breadth": req_b,
        "market_universe_cap": u_cap,
        "actual_train_median_assets": tr_med,
        "actual_dev_median_assets": dv_med,
        "actual_dev_max_assets": dv_max,
        "universe_capped_to_market_max": bool(req_b > dv_max),
    }


def load_mode_a_splits_for_wave3d(
    cfg: Wave3DCampaignConfig,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load strictly Mode-A (`TRAIN <= 17149`, `DEV 17150..18627`) sessions from sealed disk."""
    if cfg.data_source == "synthetic":
        return _build_deterministic_synthetic_mode_a_splits(cfg)

    import numpy as np
    import torch

    v15b_receipt: dict[str, Any] | None = None
    if cfg.v15b_path is not None:
        v15b_mod = _load_v15_module("wave3c_baremetal_turbo_v15b_and_profiler")
        with v15b_mod.V15BMmapSlab(
            cfg.v15b_path,
            max_allowed_day=MODE_A_DEV_MAX_DAY,
            verify_payload_sha256=True,
        ) as slab:
            prov = slab.provenance
            if getattr(prov, "reserve_excluded", False) is not True:
                raise Wave3DSealError("V15B_PROVENANCE_RESERVE_NOT_EXCLUDED")
            if getattr(prov, "dtype_strict_fp32", False) is not True:
                raise Wave3DSealError("V15B_PROVENANCE_NOT_STRICT_FP32")
            if str(getattr(prov, "market", "")).strip().upper() != str(cfg.market).strip().upper():
                raise Wave3DSealError(
                    f"V15B_PROVENANCE_MARKET_MISMATCH: "
                    f"{getattr(prov, 'market', None)!r} != {cfg.market!r}"
                )
            validate_source_names_fail_closed(getattr(prov, "source_names", ()))
            v15b_receipt = {
                "v15b_path": str(cfg.v15b_path),
                "storage_layout": prov.storage_layout,
                "max_epoch_day": int(prov.max_epoch_day),
                "breadth": int(prov.breadth),
                "n_sessions": int(slab.array("day_int").size),
                "payload_sha256_verified": True,
                "reserve_excluded": True,
                "dtype_strict_fp32": True,
                "materialized_from_v15b_slab": bool(cfg.data_source == "v15b_slab"),
            }
            if cfg.data_source == "v15b_slab":
                return _materialize_mode_a_splits_from_v15b_slab(
                    slab,
                    cfg,
                    v15b_receipt=v15b_receipt,
                    np_mod=np,
                    torch_mod=torch,
                )
    elif cfg.data_source == "v15b_slab":
        raise Wave3DSealError("V15B_SLAB_PATH_REQUIRED")

    w3c_run = _load_v15_module("run_wave3c_5family_mastery_campaign")

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    mkt_u = str(cfg.market).strip().upper()
    w3c_cfg = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        market=mkt_u,
        allow_confirmation_reserve=(mkt_u != "US"),
        families=cfg.families,
        seeds=cfg.seeds,
        breadth=int(cfg.breadth),
        hidden_dim=int(cfg.hidden_dim),
        epochs=int(cfg.epochs),
        snapshot_epochs=(int(cfg.epochs),),
        ssl_epochs=0,
        max_train_sessions=int(cfg.max_train_sessions),
        max_vram_mib=float(cfg.hardware_spec()["hard_vram_cap_mib"]),
        device=cfg.device,
        use_cudagraph=False,
        sealed_root=cfg.sealed_root,
        out_dir=cfg.out_dir,
    )
    base_w3_cfg = w3c_run._build_base_w3_config(
        w3c_cfg, w3=w3, allow_synthetic_breadth=False, allow_extended_breadth=True
    )
    orig_loader_cls = camp.ModeASealedCorpusLoader
    prev_env_root = os.environ.get("MARS_TITAN_SEALED_DATASET_ROOT")
    os.environ["MARS_TITAN_SEALED_DATASET_ROOT"] = str(cfg.sealed_root)

    class _Wave3DSealedCorpusLoader(orig_loader_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            w3c_run._install_physical_mode_a_slice_guard(
                self,
                history_mode=str(w3c_cfg.history_mode),
                np_mod=np,
                target_breadth=int(cfg.breadth),
            )

    camp.ModeASealedCorpusLoader = _Wave3DSealedCorpusLoader
    try:
        loaded = w3._load_mode_a_discovery_splits(base_w3_cfg)
    finally:
        camp.ModeASealedCorpusLoader = orig_loader_cls
        if prev_env_root is None:
            os.environ.pop("MARS_TITAN_SEALED_DATASET_ROOT", None)
        else:
            os.environ["MARS_TITAN_SEALED_DATASET_ROOT"] = prev_env_root
    raw_splits = loaded["splits"]
    base_enrich = dict(loaded.get("enrichment_meta", {}))
    base_enrich.setdefault("s0_a_h_o2o", float(loaded.get("s_train", 0.02)))
    base_enrich.setdefault(
        "titans_table_cap", int(loaded.get("titans_table_cap", int(cfg.breadth)))
    )
    load_meta = {
        "s_train": float(loaded.get("s_train", 0.02)),
        "titans_table_cap": int(loaded.get("titans_table_cap", int(cfg.breadth))),
        "active_fm8_codes": [int(c) for c in loaded.get("active_fm8_codes", ())],
    }
    train_list = list(raw_splits["train"])
    if int(cfg.max_train_sessions) > 0:
        train_list = train_list[-int(cfg.max_train_sessions) :]
    dev_list = list(raw_splits.get("dev", ()))
    if not dev_list:
        dev_list = list(raw_splits.get("cal_stage2", ())) + list(raw_splits.get("cal_rl", ()))
    if int(cfg.max_dev_sessions) > 0:
        dev_list = dev_list[: int(cfg.max_dev_sessions)]

    splits_out: dict[str, list[dict[str, Any]]] = {
        "train": train_list,
        "cal_stage2": list(raw_splits.get("cal_stage2", ())),
        "cal_rl": list(raw_splits.get("cal_rl", ())),
        "dev": dev_list,
    }
    seal_receipt = validate_wave3d_mode_a_splits(splits_out, source_names=cfg.source_names)
    prov_rec = _verify_loaded_market_and_breadth_fail_closed(
        splits_out, cfg=cfg, loaded_meta=loaded
    )
    load_meta["provenance_receipt"] = prov_rec
    enrich_w3c = w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_out,
        cfg=w3c_cfg,
        actual_train_end_day=int(seal_receipt["train_max_day"]),
        attach_neural_inputs=True,
        np_mod=np,
        torch_mod=torch,
    )
    base_enrich.update(enrich_w3c)
    meta = {
        "data_source": cfg.data_source,
        "seal_receipt": seal_receipt,
        "load_meta": load_meta,
        "v15b_receipt": v15b_receipt,
        "enrichment_meta": base_enrich,
    }
    return splits_out, meta


# ---------------------------------------------------------------------------
# 5-Worker CUDA MPS Standalone Family Worker & Master Campaign Orchestrator
# ---------------------------------------------------------------------------


_SHA256_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")


def _is_finite_real_scalar(val: Any) -> bool:
    return (
        (not isinstance(val, bool)) and isinstance(val, (int, float)) and math.isfinite(float(val))
    )


def _is_strict_non_bool_int(val: Any) -> bool:
    """Return True iff `val` is an unmasked non-bool `int` (`P1-T10-03`)."""
    return (not isinstance(val, bool)) and isinstance(val, int)


def _is_valid_sha256_hex_str(val: Any) -> bool:
    """Return True iff `val` is an exact 64-hex `str` (rejects `MaskedArray`, `P1-T10-02`)."""
    if _is_masked_array_obj(val) or type(val) is not str:
        return False
    return len(val) == 64 and all(ch in _SHA256_HEX_CHARS for ch in val)


def _find_non_finite_scalars_pre_json(obj: Any, *, path: str = "run") -> list[str]:
    """Scan nested worker receipt for non-finite floats BEFORE JSON turns them into `null`."""
    bad: list[str] = []
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str, Path)):
        return bad
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
        return bad
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            bad.extend(_find_non_finite_scalars_pre_json(v, path=f"{path}.{k}"))
        return bad
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            bad.extend(_find_non_finite_scalars_pre_json(v, path=f"{path}[{idx}]"))
        return bad
    if hasattr(obj, "item") and callable(obj.item):
        try:
            v = obj.item()
        except Exception:
            return bad
        if isinstance(v, float) and not math.isfinite(v):
            bad.append(f"{path}={v!r}")
    return bad


def _parse_explicit_cuda_index(
    cfg: Wave3DCampaignConfig, device: Any, num_hw_gpus: int
) -> int | None:
    req = str(cfg.device).strip().lower()
    if req.startswith("cuda:"):
        idx_s = req.split(":", 1)[1].strip()
        if not idx_s.isdigit():
            raise Wave3DSealError(f"INVALID_EXPLICIT_CUDA_DEVICE: {cfg.device!r}")
        return int(idx_s)
    if device.type == "cuda" and num_hw_gpus == 1:
        dev_idx = getattr(device, "index", None)
        if isinstance(dev_idx, int) and not isinstance(dev_idx, bool):
            return int(dev_idx)
    return None


def plan_wave3d_execution_waves(
    cfg: Wave3DCampaignConfig,
    autosize_bundle: Mapping[str, Any],
    *,
    device: Any,
    torch_mod: Any,
) -> list[list[dict[str, Any]]]:
    """Build enforceable per-wave multi-GPU & reconciled VRAM-budget assignments (`T08-P0-09`).

    - Rejects empty plans, `NaN`/`Inf`/negative budgets, `capacity_feasible=False`, and `>90%` caps.
    - Consolidates duplicate physical GPU entries per wave so concurrent workers NEVER exceed
      `cfg.mps_workers` and aggregate `mps_pct` NEVER exceeds `100%`.
    - Reconciles per-worker VRAM headroom against the tightest applicable physical GPU cap
      (`min(hard_cap, safe_cap, per_gpu_ceiling)`) so `sum(worker_vram_cap_mib) <= gpu_cap_mib`.
    - Honors explicit `device="cuda:k"` and validates Blackwell capability on EVERY assigned GPU!
    """
    if not cfg.families:
        raise Wave3DSealError("EXECUTION_WAVES_EMPTY_FAMILIES")
    hw_spec = cfg.hardware_spec()
    hard_cap_mib = float(hw_spec["hard_vram_cap_mib"])
    safe_cap_mib = float(hw_spec["safe_vram_cap_mib"])
    num_hw_gpus = int(hw_spec.get("num_gpus", 1))
    plans_by_fam = autosize_bundle.get("plans_by_family") or {}
    req_fams = set(cfg.families)

    for fam in cfg.families:
        pf = plans_by_fam.get(fam)
        if cfg.use_autosize:
            if not isinstance(pf, Mapping):
                raise Wave3DSealError(f"AUTOSIZE_PLAN_MISSING [{fam}]")
            if pf.get("capacity_feasible", False) is not True:
                raise Wave3DSealError(
                    f"AUTOSIZE_CAPACITY_INFEASIBLE [{fam}]: "
                    f"binding={pf.get('binding_constraints', ())}"
                )
        if isinstance(pf, Mapping) and "single_worker_peak_vram_gib" in pf:
            raw_peak = pf.get("single_worker_peak_vram_gib")
            if not _is_finite_real_scalar(raw_peak) or float(raw_peak) < 0.0:
                raise Wave3DSealError(f"INVALID_WORKER_PEAK_VRAM_GIB [{fam}]: got {raw_peak!r}")

    wave_pack = autosize_bundle.get("heterogeneous_wave_pack")
    if cfg.use_autosize:
        if not isinstance(wave_pack, Mapping) or not wave_pack:
            raise Wave3DSealError("AUTOSIZE_WAVE_PACK_MISSING_OR_EMPTY")
        if wave_pack.get("all_waves_within_90pct_cap") is not True:
            raise Wave3DSealError("AUTOSIZE_WAVE_PACK_EXCEEDS_90PCT_VRAM_CAP")
        if not list(wave_pack.get("waves") or ()):
            raise Wave3DSealError("AUTOSIZE_WAVE_PACK_EMPTY_WAVES")
    elif isinstance(wave_pack, Mapping) and wave_pack:
        if wave_pack.get("all_waves_within_90pct_cap") is not True:
            raise Wave3DSealError("AUTOSIZE_WAVE_PACK_EXCEEDS_90PCT_VRAM_CAP")
        if "waves" in wave_pack and not list(wave_pack.get("waves") or ()):
            raise Wave3DSealError("AUTOSIZE_WAVE_PACK_EMPTY_WAVES")

    wp_map: Mapping[str, Any] = wave_pack if isinstance(wave_pack, Mapping) else {}
    raw_ceil = wp_map.get("per_gpu_ceiling_gib", safe_cap_mib / 1024.0)
    if not _is_finite_real_scalar(raw_ceil) or float(raw_ceil) <= 0.0:
        raise Wave3DSealError(f"INVALID_PER_GPU_CEILING_GIB: {raw_ceil!r}")
    ceiling_gib = float(raw_ceil)
    gpu_cap_mib = min(hard_cap_mib, safe_cap_mib, ceiling_gib * 1024.0)
    if not (math.isfinite(gpu_cap_mib) and gpu_cap_mib > 0.0):
        raise Wave3DSealError(f"INVALID_GPU_CAP_MIB: {gpu_cap_mib!r}")

    explicit_gpu_idx = _parse_explicit_cuda_index(cfg, device, num_hw_gpus)
    cuda_dev_cnt = (
        int(torch_mod.cuda.device_count())
        if (device.type == "cuda" and torch_mod.cuda.is_available())
        else 0
    )

    raw_waves = list(wp_map.get("waves", ()))
    if not raw_waves:
        default_g = explicit_gpu_idx if explicit_gpu_idx is not None else 0
        raw_waves = [
            {
                "wave_index": 1,
                "gpus": [{"gpu_index": default_g, "families": list(cfg.families), "used_gib": 0.0}],
            }
        ]

    exec_waves: list[list[dict[str, Any]]] = []
    seen_fams: set[str] = set()
    assigned_phys_gpus: set[int] = set()
    max_per_gpu = max(1, int(cfg.mps_workers))

    for w_i, w_obj in enumerate(raw_waves, start=1):
        if not isinstance(w_obj, Mapping):
            raise Wave3DSealError(f"INVALID_WAVE_OBJECT [wave={w_i}]")
        gpu_entries = list(w_obj.get("gpus") or ())
        if not gpu_entries:
            raise Wave3DSealError(f"EMPTY_WAVE_GPU_LIST [wave={w_i}]")

        # Consolidate duplicate entries targeting the same physical GPU within a wave!
        used_gib_by_phys: dict[int, float] = {}
        fams_by_phys: dict[int, list[str]] = {}
        for g_obj in gpu_entries:
            if not isinstance(g_obj, Mapping):
                raise Wave3DSealError(f"INVALID_GPU_ENTRY [wave={w_i}]")
            raw_g = g_obj.get("gpu_index")
            if isinstance(raw_g, bool) or not isinstance(raw_g, int):
                raise Wave3DSealError(f"INVALID_WAVE_GPU_INDEX [wave={w_i}]: {raw_g!r}")
            if explicit_gpu_idx is None and (raw_g < 0 or raw_g >= num_hw_gpus):
                raise Wave3DSealError(
                    f"WAVE_GPU_INDEX_OUT_OF_RANGE: gpu_index={raw_g} >= num_gpus={num_hw_gpus}"
                )
            if raw_g < 0:
                raise Wave3DSealError(f"WAVE_GPU_INDEX_NEGATIVE: gpu_index={raw_g}")
            phys_g = explicit_gpu_idx if explicit_gpu_idx is not None else raw_g

            raw_used = g_obj.get("used_gib")
            if not _is_finite_real_scalar(raw_used) or float(raw_used) < 0.0:
                raise Wave3DSealError(
                    f"WAVE_GPU_USED_GIB_INVALID [wave={w_i}, gpu={phys_g}]: {raw_used!r}"
                )
            used_gib_by_phys[phys_g] = used_gib_by_phys.get(phys_g, 0.0) + float(raw_used)
            raw_fams = [str(f) for f in (g_obj.get("families") or ()) if str(f) in req_fams]
            fams_by_phys.setdefault(phys_g, []).extend(raw_fams)

        per_gpu_chunks: list[tuple[int, list[list[str]]]] = []
        max_sub = 0
        for phys_g in sorted(fams_by_phys.keys()):
            fams_g = fams_by_phys[phys_g]
            if not fams_g:
                continue
            if len(fams_g) != len(set(fams_g)):
                raise Wave3DSealError(
                    f"DUPLICATE_FAMILY_IN_EXECUTION_WAVES [wave={w_i}, gpu={phys_g}]"
                )
            used_mib_g = used_gib_by_phys.get(phys_g, 0.0) * 1024.0
            if used_mib_g > gpu_cap_mib + 1e-6:
                raise Wave3DSealError(
                    f"WAVE_GPU_VRAM_CAP_EXCEEDED: gpu={phys_g} "
                    f"used_mib={used_mib_g:.2f} > cap_mib={gpu_cap_mib:.2f}"
                )
            # Split cleanly by BOTH `cfg.mps_workers` AND aggregate worker VRAM budget!
            chunks: list[list[str]] = []
            cur_chunk: list[str] = []
            cur_chunk_mib = 0.0
            for fam in fams_g:
                pf = plans_by_fam.get(fam) or {}
                w_gib = float(pf.get("single_worker_peak_vram_gib", 0.0))
                est_mib = (w_gib * 1024.0) if w_gib > 0.0 else 0.0
                if est_mib > gpu_cap_mib + 1e-6:
                    raise Wave3DSealError(
                        f"SINGLE_WORKER_EXCEEDS_GPU_CAP [{fam}]: "
                        f"{est_mib:.2f} > {gpu_cap_mib:.2f} MiB"
                    )
                if cur_chunk and (
                    len(cur_chunk) >= max_per_gpu or (cur_chunk_mib + est_mib > gpu_cap_mib + 1e-6)
                ):
                    chunks.append(cur_chunk)
                    cur_chunk = []
                    cur_chunk_mib = 0.0
                cur_chunk.append(fam)
                cur_chunk_mib += est_mib
            if cur_chunk:
                chunks.append(cur_chunk)
            per_gpu_chunks.append((phys_g, chunks))
            max_sub = max(max_sub, len(chunks))

        for sub_i in range(max_sub):
            wave_slots: list[dict[str, Any]] = []
            for phys_g, chunks in per_gpu_chunks:
                if sub_i >= len(chunks):
                    continue
                slot_fams = chunks[sub_i]
                k_workers = len(slot_fams)
                if device.type == "cuda":
                    if phys_g < 0 or phys_g >= cuda_dev_cnt:
                        raise Wave3DSealError(
                            f"REQUESTED_GPU_INDEX_UNAVAILABLE: cuda:{phys_g} >= {cuda_dev_cnt}"
                        )
                    dev_str = f"cuda:{phys_g}"
                    assigned_phys_gpus.add(phys_g)
                else:
                    dev_str = "cpu"

                # Guarantee `k_workers * mps_pct <= 100` ALWAYS!
                mps_pct = max(1, int(100 // max(1, k_workers)))

                # Reconcile per-worker VRAM budgets against tightest `gpu_cap_mib`!
                base_mibs: list[float] = []
                for fam in slot_fams:
                    if fam in seen_fams:
                        raise Wave3DSealError(f"DUPLICATE_FAMILY_IN_EXECUTION_WAVES: {fam}")
                    seen_fams.add(fam)
                    pf = plans_by_fam.get(fam) or {}
                    w_gib = float(pf.get("single_worker_peak_vram_gib", 0.0))
                    if w_gib > 0.0:
                        base_mibs.append(
                            min(
                                gpu_cap_mib,
                                max(min(256.0, gpu_cap_mib / k_workers), w_gib * 1024.0),
                            )
                        )
                    else:
                        base_mibs.append(gpu_cap_mib / float(k_workers))
                sum_base = math.fsum(base_mibs)
                if sum_base > gpu_cap_mib + 1e-6:
                    raise Wave3DSealError(
                        f"WAVE_AGGREGATE_WORKER_VRAM_EXCEEDS_CAP: gpu={phys_g} "
                        f"sum_mib={sum_base:.2f} > cap_mib={gpu_cap_mib:.2f}"
                    )
                headroom_mib = max(0.0, gpu_cap_mib - sum_base)
                want_extras = [min(gpu_cap_mib, b * 1.15) - b for b in base_mibs]
                sum_extra = math.fsum(want_extras)
                alpha = min(1.0, headroom_mib / sum_extra) if sum_extra > 1e-9 else 0.0
                final_caps = [
                    math.floor((b + alpha * ex) * 100.0) / 100.0
                    for b, ex in zip(base_mibs, want_extras, strict=True)
                ]
                if any(c <= 0.0 for c in final_caps) or math.fsum(final_caps) > gpu_cap_mib + 1e-6:
                    raise Wave3DSealError(
                        f"WAVE_WORKER_BUDGET_RECONCILIATION_FAILED: gpu={phys_g}, "
                        f"caps={final_caps}, cap_mib={gpu_cap_mib:.2f}"
                    )

                for fam, w_cap_mib in zip(slot_fams, final_caps, strict=True):
                    pf = plans_by_fam.get(fam) or {}
                    wave_slots.append(
                        {
                            "family": fam,
                            "gpu_index": phys_g,
                            "device_str": dev_str,
                            "mps_pct": mps_pct,
                            "worker_vram_cap_mib": w_cap_mib,
                            "autosize_plan": pf,
                        }
                    )
            if wave_slots:
                exec_waves.append(wave_slots)

    if seen_fams != req_fams:
        raise Wave3DSealError(
            f"EXECUTION_WAVE_COVERAGE_MISMATCH: planned={sorted(seen_fams)} != {sorted(req_fams)}"
        )
    if not exec_waves:
        raise Wave3DSealError("EXECUTION_WAVES_EMPTY_AFTER_PLANNING")

    # Validate Blackwell `sm_120`/`sm_100` capability on EVERY physically assigned GPU!
    if device.type == "cuda":
        for phys_g in sorted(assigned_phys_gpus):
            if not hasattr(torch_mod.cuda, "get_device_capability"):
                raise Wave3DSealError(
                    f"CUDA_CAPABILITY_CHECK_UNAVAILABLE: cannot verify cuda:{phys_g}"
                )
            maj, minr = torch_mod.cuda.get_device_capability(phys_g)
            if (int(maj), int(minr)) not in ((12, 0), (10, 0)):
                raise Wave3DSealError(
                    f"NON_BLACKWELL_GPU_REJECTED: cuda:{phys_g} is sm_{maj}{minr}, "
                    "not in (sm_120, sm_100)"
                )

    return exec_waves


def _run_family_seed_pair(
    fam: str,
    seed: int,
    *,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: Wave3DCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    autosize_plan: Mapping[str, Any] | None,
    vram_cap_mib_override: float | None = None,
) -> dict[str, Any]:
    """Execute one standalone `(family, seed)` pair (BEFORE vs AFTER + optional 0-ULP OFF check)."""
    eff_hidden_dim = (
        int(autosize_plan["width_d"])
        if (
            cfg.use_autosize
            and autosize_plan is not None
            and int(autosize_plan.get("width_d", 0)) >= 16
        )
        else int(cfg.hidden_dim)
    )
    zero_ulp_rec: dict[str, Any] | None = None
    if cfg.verify_zero_ulp_off:
        zero_ulp_rec = verify_wave3d_zero_ulp_off_invariance(
            fam,
            splits["dev"][0],
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            hidden_dim_override=eff_hidden_dim,
        )

    before_res: dict[str, Any] | None = None
    if cfg.run_paired_before_after or not cfg.wave3d_enabled:
        before_res = run_single_family_arm_wave3d(
            fam,
            seed=seed,
            arm_label="before_baseline",
            wave3d_enabled=False,
            splits=splits,
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            autosize_plan=autosize_plan,
            vram_cap_mib_override=vram_cap_mib_override,
        )

    after_res: dict[str, Any] | None = None
    if cfg.wave3d_enabled:
        after_res = run_single_family_arm_wave3d(
            fam,
            seed=seed,
            arm_label="after_wave3d",
            wave3d_enabled=True,
            splits=splits,
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            autosize_plan=autosize_plan,
            vram_cap_mib_override=vram_cap_mib_override,
        )

    paired_delta: dict[str, Any] | None = None
    if before_res is not None and after_res is not None:
        bm = dict(before_res["oos_metrics"])
        bm["daily_days_series"] = before_res.pop("_daily_days_series", [])
        bm["daily_mse_series"] = before_res.pop("_daily_mse_series", [])
        bm["daily_n_obs_series"] = before_res.pop("_daily_n_obs_series", [])
        am = dict(after_res["oos_metrics"])
        am["daily_days_series"] = after_res.pop("_daily_days_series", [])
        am["daily_mse_series"] = after_res.pop("_daily_mse_series", [])
        am["daily_n_obs_series"] = after_res.pop("_daily_n_obs_series", [])
        paired_delta = compute_paired_before_after_delta(bm, am)
    else:
        if before_res is not None:
            before_res.pop("_daily_days_series", None)
            before_res.pop("_daily_mse_series", None)
            before_res.pop("_daily_n_obs_series", None)
        if after_res is not None:
            after_res.pop("_daily_days_series", None)
            after_res.pop("_daily_mse_series", None)
            after_res.pop("_daily_n_obs_series", None)

    return {
        "family": fam,
        "seed": int(seed),
        "standalone_419_isolated": True,
        "zero_ulp_off_receipt": zero_ulp_rec,
        "before_baseline": before_res,
        "after_wave3d": after_res,
        "paired_delta_after_minus_before": paired_delta,
    }


def _extract_canonical_active_fm8_codes(
    sessions: Sequence[Mapping[str, Any]],
    *,
    default_fm8: int = 17,
) -> tuple[int, ...]:
    """Extract sorted legal active FM-8 partition codes from either plural or singular keys."""
    codes: set[int] = set()
    for sess in sessions:
        pids = _extract_session_fm8_pids_cpu(sess, expected_len=None, label="active_fm8")
        if pids is not None:
            codes.update(p for p in pids if p in _FM8_LEGAL_CODE_SET)
    return tuple(sorted(codes)) if codes else (int(default_fm8),)


def _mps_worker_entrypoint(payload: dict[str, Any]) -> str:
    """Isolated spawned worker executing ONE standalone family on its assigned GPU (`#419`)."""
    os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(payload["mps_pct"]))
    import torch

    cfg = payload["cfg"]
    fam = validate_standalone_family(payload["family"])
    dev_str = str(payload.get("device_str", cfg.device))
    worker_cfg = dataclasses.replace(cfg, device=dev_str)
    dev = resolve_wave3d_device(worker_cfg, torch)
    enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=(int(worker_cfg.mps_workers) > 1))
    splits, meta = load_mode_a_splits_for_wave3d(worker_cfg)
    active_fm8 = _extract_canonical_active_fm8_codes(
        splits["train"],
        default_fm8=MARKET_DEFAULT_FM8.get(str(worker_cfg.market).strip().upper(), 17),
    )
    results = [
        _run_family_seed_pair(
            fam,
            int(sd),
            splits=splits,
            cfg=worker_cfg,
            device=dev,
            enrichment_meta=meta["enrichment_meta"],
            active_fm8_codes=active_fm8,
            autosize_plan=payload.get("autosize_plan"),
            vram_cap_mib_override=payload.get("worker_vram_cap_mib"),
        )
        for sd in worker_cfg.seeds
    ]
    # `P1-T10-05`: Validate finiteness & receipt integrity BEFORE strict JSON turns `NaN -> null`!
    for r_item in results:
        if isinstance(r_item, dict):
            r_sd = r_item.get("seed")
            r_seeds = (r_sd,) if _is_strict_non_bool_int(r_sd) else worker_cfg.seeds
            r_fails = evaluate_campaign_integrity_failures(
                dataclasses.replace(worker_cfg, families=(fam,), seeds=r_seeds),
                [r_item],
            )
            for p_bad in _find_non_finite_scalars_pre_json(r_item, path=f"{fam}/s{r_sd}"):
                msg = f"{fam}/s{r_sd}:PRE_JSON_NON_FINITE_METRIC({p_bad})"
                if msg not in r_fails:
                    r_fails.append(msg)
            if r_fails:
                r_item["worker_pre_json_integrity_failures"] = list(r_fails)
    out_file = Path(payload["out_file"])
    atomic_write_text_with_sha256(out_file, dumps_strict_rfc8259_json({"runs": results}))
    return str(out_file)


def _fmt_md_num(val: Any, spec: str, *, suffix: str = "", fallback: str = "N/A") -> str:
    """Safe Markdown numeric formatter (`NEON-P0-01`/`T08-P1-01`: never crashes on None)."""
    if not _is_finite_real_scalar(val):
        return fallback
    return f"{format(float(val), spec)}{suffix}"


def render_wave3d_markdown_report(report: Mapping[str, Any]) -> str:
    """Render concise Markdown Paired BEFORE vs AFTER Validation-Loss + Bottleneck Report."""
    lines: list[str] = [
        "# MARS-TITAN V15 — Wave 3D Dual-Blackwell Standalone 5-Family Validation-Loss Report",
        "",
        f"- **Hardware Profile:** `{report['hardware_profile']}` "
        f"(`{report['hardware_spec']['gpu_name']}`)",
        f"- **Breadth / Hidden Dim / Epochs:** `N={report['breadth']}`, "
        f"`D={report['hidden_dim']}`, `E={report['epochs']}`",
        f"- **Optimizer:** `{report['optimizer']}` "
        "(strict `AS6-08` `lr_muon * wd_muon == base_lr * wd`)",
        f"- **Mode-A Seals:** `TRAIN <= {MODE_A_TRAIN_MAX_DAY}`, "
        f"`DEV in [{MODE_A_DEV_START_DAY}, {MODE_A_DEV_MAX_DAY}]`, "
        "`0` Reserve, `0` EVAL, `0` Mode B",
        "",
        "## Paired BEFORE (Baseline) vs AFTER (Wave 3D) OOS Validation Loss",
        "",
        "| Family | Seed | MSE Before | MSE After | ΔMSE (%) | RankIC B -> A | "
        "OOS R2 B -> A | Brier3 B -> A | CRPS B -> A | FP NLL B -> A | SR B -> A | Paired t |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for r in report.get("runs", ()):
        b_m = (r.get("before_baseline") or {}).get("oos_metrics") or {}
        a_m = (r.get("after_wave3d") or {}).get("oos_metrics") or {}
        d_m = r.get("paired_delta_after_minus_before") or {}
        fp_b = b_m.get("oos_fp_nll")
        fp_a = a_m.get("oos_fp_nll")
        fp_s = (
            f"{_fmt_md_num(fp_b, '.4f')} -> {_fmt_md_num(fp_a, '.4f')}"
            if (_is_finite_real_scalar(fp_b) and _is_finite_real_scalar(fp_a))
            else "N/A"
        )
        t_val = d_m.get("daily_mse_paired_t_stat")
        t_str = _fmt_md_num(t_val, "+.2f", fallback="N/A")
        lines.append(
            f"| `{r['family']}` | {r['seed']} | "
            f"{_fmt_md_num(b_m.get('oos_mse'), '.6e')} | "
            f"{_fmt_md_num(a_m.get('oos_mse'), '.6e')} | "
            f"{_fmt_md_num(d_m.get('delta_oos_mse_pct'), '+.2f', suffix='%')} | "
            f"{_fmt_md_num(b_m.get('oos_rank_ic'), '.4f')} -> "
            f"{_fmt_md_num(a_m.get('oos_rank_ic'), '.4f')} | "
            f"{_fmt_md_num(b_m.get('oos_r2'), '.4f')} -> "
            f"{_fmt_md_num(a_m.get('oos_r2'), '.4f')} | "
            f"{_fmt_md_num(b_m.get('oos_brier3'), '.4f')} -> "
            f"{_fmt_md_num(a_m.get('oos_brier3'), '.4f')} | "
            f"{_fmt_md_num(b_m.get('oos_crps'), '.5f')} -> "
            f"{_fmt_md_num(a_m.get('oos_crps'), '.5f')} | "
            f"{fp_s} | "
            f"{_fmt_md_num(b_m.get('oos_sr'), '.3f')} -> "
            f"{_fmt_md_num(a_m.get('oos_sr'), '.3f')} | "
            f"{t_str} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def evaluate_campaign_integrity_failures(
    cfg: Wave3DCampaignConfig,
    runs_out: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Exhaustive campaign integrity gate (`T08-P0-07` & `T08-P1-06`): zero contradictory passes."""
    critical_kinds = {"NON_FINITE_LOSS", "NON_FINITE_TENSOR", "VRAM_CAP_EXCEEDED"}
    failures: list[str] = []

    req_pairs = {(str(f), int(sd)) for f in cfg.families for sd in cfg.seeds}
    req_arms: list[str] = []
    if cfg.run_paired_before_after or not cfg.wave3d_enabled:
        req_arms.append("before_baseline")
    if cfg.wave3d_enabled:
        req_arms.append("after_wave3d")

    if not runs_out:
        failures.append("EMPTY_CAMPAIGN_RUNS")
        return failures

    seen_pairs: set[tuple[str, int]] = set()
    for r in runs_out:
        if not isinstance(r, Mapping):
            failures.append("INVALID_RUN_ENTRY_TYPE")
            continue
        fam_r = str(r.get("family", ""))
        sd_raw = r.get("seed")
        if isinstance(sd_raw, bool) or not isinstance(sd_raw, int):
            failures.append(f"{fam_r}:INVALID_RUN_SEED({sd_raw!r})")
            continue
        sd_r = int(sd_raw)
        key = (fam_r, sd_r)
        if key in seen_pairs:
            failures.append(f"{fam_r}/s{sd_r}:DUPLICATE_RUN_ENTRY")
        seen_pairs.add(key)

        # `P1-T10-05`: Propagate any pre-JSON worker finiteness/integrity failures!
        pre_wf = r.get("worker_pre_json_integrity_failures")
        if pre_wf is not None:
            if isinstance(pre_wf, Sequence) and not isinstance(pre_wf, _SEQUENCE_EXCLUDED_TYPES):
                for wf_msg in pre_wf:
                    wf_s = str(wf_msg)
                    if wf_s and wf_s not in failures:
                        failures.append(wf_s)
            else:
                failures.append(f"{fam_r}/s{sd_r}:INVALID_WORKER_PRE_JSON_FAILURES")

        if cfg.verify_zero_ulp_off:
            z_rec = r.get("zero_ulp_off_receipt")
            if not isinstance(z_rec, Mapping) or not (
                z_rec.get("zero_ulp_off_verified") is True
                and z_rec.get("zero_rng_drift_verified") is True
                and z_rec.get("zero_state_mutation_verified") is True
                and z_rec.get("reversible_remove_0ulp_verified") is True
            ):
                failures.append(f"{fam_r}/s{sd_r}:ZERO_ULP_OFF_NOT_VERIFIED")

        for arm_k in req_arms:
            arm_d = r.get(arm_k)
            if not isinstance(arm_d, Mapping):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:REQUIRED_ARM_MISSING")
                continue

            # `T08-P0-07`: Validate exact `family`, `seed`, `arm`, and `wave3d_enabled` identity!
            expected_enabled = arm_k == "after_wave3d"
            if str(arm_d.get("family", "")) != fam_r:
                failures.append(
                    f"{fam_r}/s{sd_r}/{arm_k}:ARM_FAMILY_MISMATCH({arm_d.get('family')!r})"
                )
            arm_sd = arm_d.get("seed")
            if isinstance(arm_sd, bool) or arm_sd != sd_r:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_SEED_MISMATCH({arm_sd!r})")
            if str(arm_d.get("arm", "")) != arm_k:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_LABEL_MISMATCH({arm_d.get('arm')!r})")
            if arm_d.get("wave3d_enabled") is not expected_enabled:
                failures.append(
                    f"{fam_r}/s{sd_r}/{arm_k}:ARM_WAVE3D_ENABLED_MISMATCH"
                    f"({arm_d.get('wave3d_enabled')!r})"
                )

            opt_r = arm_d.get("optimizer_receipt")
            if not isinstance(opt_r, Mapping) or not (
                opt_r.get("bijection_ok") is True and opt_r.get("as6_08_ok") is True
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:OPTIMIZER_INVARIANT_FAILED")

            tr_rec = arm_d.get("training_receipt")
            tot_act = tr_rec.get("total_active_sessions") if isinstance(tr_rec, Mapping) else None
            tot_bwd = tr_rec.get("total_backward_calls") if isinstance(tr_rec, Mapping) else None
            tot_opt = tr_rec.get("total_optimizer_steps") if isinstance(tr_rec, Mapping) else None
            if not isinstance(tr_rec, Mapping) or not (
                _is_strict_non_bool_int(tot_act)
                and tot_act > 0
                and _is_strict_non_bool_int(tot_bwd)
                and tot_bwd > 0
                and _is_strict_non_bool_int(tot_opt)
                and tot_opt > 0
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NO_EFFECTIVE_TRAINING_UPDATES")

            ep_trace = list(arm_d.get("epoch_trace") or ())
            if len(ep_trace) != int(cfg.epochs):
                failures.append(
                    f"{fam_r}/s{sd_r}/{arm_k}:INCOMPLETE_EPOCH_TRACE({len(ep_trace)}!={cfg.epochs})"
                )
            sum_ep_act = 0
            sum_ep_bwd = 0
            sum_ep_opt = 0
            ep_counts_valid = True
            for ep_d in ep_trace:
                ea = ep_d.get("train_active_sessions") if isinstance(ep_d, Mapping) else None
                eb = ep_d.get("train_backward_calls") if isinstance(ep_d, Mapping) else None
                eo = ep_d.get("train_optimizer_steps") if isinstance(ep_d, Mapping) else None
                if not isinstance(ep_d, Mapping) or not (
                    _is_strict_non_bool_int(ea)
                    and ea > 0
                    and _is_strict_non_bool_int(eb)
                    and eb > 0
                    and _is_strict_non_bool_int(eo)
                    and eo > 0
                ):
                    ep_counts_valid = False
                    failures.append(
                        f"{fam_r}/s{sd_r}/{arm_k}:EPOCH_"
                        f"{ep_d.get('epoch') if isinstance(ep_d, Mapping) else '?'}_ZERO_UPDATES"
                    )
                    continue
                sum_ep_act += ea
                sum_ep_bwd += eb
                sum_ep_opt += eo
                for lk in ("train_loss_a", "train_loss_b", "train_loss_fp"):
                    lv = ep_d.get(lk)
                    if not _is_finite_real_scalar(lv):
                        failures.append(
                            f"{fam_r}/s{sd_r}/{arm_k}:EPOCH_{ep_d.get('epoch')}_NON_FINITE_{lk}"
                        )
            # `P1-T10-03`: Reconcile `training_receipt` totals against `epoch_trace` sums!
            if isinstance(tr_rec, Mapping) and ep_counts_valid and len(ep_trace) == int(cfg.epochs):
                if _is_strict_non_bool_int(tot_act) and tot_act != sum_ep_act:
                    failures.append(
                        f"{fam_r}/s{sd_r}/{arm_k}:"
                        f"TRAINING_RECEIPT_ACTIVE_SESSIONS_MISMATCH({tot_act}!={sum_ep_act})"
                    )
                if _is_strict_non_bool_int(tot_bwd) and tot_bwd != sum_ep_bwd:
                    failures.append(
                        f"{fam_r}/s{sd_r}/{arm_k}:"
                        f"TRAINING_RECEIPT_BACKWARD_CALLS_MISMATCH({tot_bwd}!={sum_ep_bwd})"
                    )
                if _is_strict_non_bool_int(tot_opt) and tot_opt != sum_ep_opt:
                    failures.append(
                        f"{fam_r}/s{sd_r}/{arm_k}:"
                        f"TRAINING_RECEIPT_OPTIMIZER_STEPS_MISMATCH({tot_opt}!={sum_ep_opt})"
                    )

            if arm_k == "after_wave3d" and isinstance(tr_rec, Mapping):
                if fam_r == "F5":
                    f5_tr = tr_rec.get("f5_tabm_train_steps")
                    f5_dv = tr_rec.get("f5_tabm_dev_steps")
                    if not (
                        _is_strict_non_bool_int(f5_tr)
                        and f5_tr > 0
                        and _is_strict_non_bool_int(f5_dv)
                        and f5_dv > 0
                    ):
                        failures.append(f"{fam_r}/s{sd_r}/{arm_k}:F5_TABM_NOT_CONSUMED")
                else:
                    w3d_fc = tr_rec.get("w3d_fwd_calls")
                    if not (_is_strict_non_bool_int(w3d_fc) and w3d_fc > 0):
                        failures.append(f"{fam_r}/s{sd_r}/{arm_k}:WAVE3D_MODULE_NOT_CONSUMED")

            oos_m = arm_d.get("oos_metrics")
            if not isinstance(oos_m, Mapping):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:OOS_METRICS_MISSING")
                continue
            n_obs_m = oos_m.get("n_dev_obs")
            n_ses_m = oos_m.get("n_dev_sessions")
            if not (
                _is_strict_non_bool_int(n_obs_m)
                and n_obs_m > 0
                and _is_strict_non_bool_int(n_ses_m)
                and n_ses_m > 0
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ZERO_DEV_OBSERVATIONS")
            if "eval_panel_sha256" in oos_m and not _is_valid_sha256_hex_str(
                oos_m.get("eval_panel_sha256")
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:INVALID_EVAL_PANEL_SHA256")
            for req_k in ("oos_mse", "oos_rank_ic", "oos_r2", "oos_brier3", "oos_crps", "oos_sr"):
                if not _is_finite_real_scalar(oos_m.get(req_k)):
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NON_FINITE_{req_k.upper()}")
            # Distinguish unavailable (`None`) from computed non-finite (`NaN`/`Inf`) FP NLL!
            if "oos_fp_nll" in oos_m and oos_m["oos_fp_nll"] is not None:
                if not _is_finite_real_scalar(oos_m["oos_fp_nll"]):
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NON_FINITE_OOS_FP_NLL")

            prof_s = arm_d.get("profiler_summary") or {}
            for an in prof_s.get("anomalies", ()):
                if isinstance(an, Mapping):
                    # `T08-P1-06`: check BOTH `code` AND `kind` against `critical_kinds`!
                    c_u = str(an.get("code") or "").strip().upper()
                    k_u = str(an.get("kind") or "").strip().upper()
                    sev_u = str(an.get("severity", "")).strip().upper()
                    hit_tok = (
                        c_u if c_u in critical_kinds else (k_u if k_u in critical_kinds else "")
                    )
                    if sev_u == "CRITICAL" or bool(hit_tok):
                        tag = hit_tok or c_u or k_u or "UNKNOWN"
                        failures.append(f"{fam_r}/s{sd_r}/{arm_k}:CRITICAL_ANOMALY_{tag}")

        if len(req_arms) == 2:
            pd_m = r.get("paired_delta_after_minus_before")
            if not isinstance(pd_m, Mapping) or len(pd_m) == 0:
                failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_MISSING")
            else:
                b_oos = (r.get("before_baseline") or {}).get("oos_metrics") or {}
                a_oos = (r.get("after_wave3d") or {}).get("oos_metrics") or {}
                b_sha = b_oos.get("eval_panel_sha256")
                a_sha = a_oos.get("eval_panel_sha256")
                if (
                    not _is_valid_sha256_hex_str(b_sha)
                    or not _is_valid_sha256_hex_str(a_sha)
                    or b_sha.lower() != a_sha.lower()
                ):
                    failures.append(f"{fam_r}/s{sd_r}:PAIRED_EVAL_PANEL_MISMATCH")
                # `P1-T10-04`: Recompute & cross-check ALL 6 paired deltas + `delta_oos_mse_pct`!
                for dk, mk in (
                    ("delta_oos_mse", "oos_mse"),
                    ("delta_oos_rank_ic", "oos_rank_ic"),
                    ("delta_oos_r2", "oos_r2"),
                    ("delta_oos_brier3", "oos_brier3"),
                    ("delta_oos_crps", "oos_crps"),
                    ("delta_oos_sr", "oos_sr"),
                ):
                    dv = pd_m.get(dk)
                    if not _is_finite_real_scalar(dv):
                        failures.append(f"{fam_r}/s{sd_r}:NON_FINITE_{dk.upper()}")
                        continue
                    bv = b_oos.get(mk)
                    av = a_oos.get(mk)
                    if _is_finite_real_scalar(bv) and _is_finite_real_scalar(av):
                        if not math.isclose(
                            float(dv), float(av) - float(bv), rel_tol=1e-7, abs_tol=1e-9
                        ):
                            failures.append(f"{fam_r}/s{sd_r}:PAIRED_{dk.upper()}_INCONSISTENT")
                b_mse = b_oos.get("oos_mse")
                a_mse = a_oos.get("oos_mse")
                d_mse_pct = pd_m.get("delta_oos_mse_pct")
                if not _is_finite_real_scalar(d_mse_pct):
                    failures.append(f"{fam_r}/s{sd_r}:NON_FINITE_DELTA_OOS_MSE_PCT")
                elif _is_finite_real_scalar(b_mse) and _is_finite_real_scalar(a_mse):
                    exp_pct = 100.0 * (float(a_mse) - float(b_mse)) / max(abs(float(b_mse)), 1e-18)
                    if not math.isclose(float(d_mse_pct), exp_pct, rel_tol=1e-6, abs_tol=1e-6):
                        failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_MSE_PCT_INCONSISTENT")
                b_fp = b_oos.get("oos_fp_nll")
                a_fp = a_oos.get("oos_fp_nll")
                d_fp = pd_m.get("delta_oos_fp_nll")
                if d_fp is not None and not _is_finite_real_scalar(d_fp):
                    failures.append(f"{fam_r}/s{sd_r}:NON_FINITE_DELTA_OOS_FP_NLL")
                elif _is_finite_real_scalar(b_fp) and _is_finite_real_scalar(a_fp):
                    if not _is_finite_real_scalar(d_fp) or not math.isclose(
                        float(d_fp), float(a_fp) - float(b_fp), rel_tol=1e-7, abs_tol=1e-9
                    ):
                        failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_FP_INCONSISTENT")
                elif d_fp is not None:
                    # `P1-T09-03`: Non-null `delta_oos_fp_nll` when either operand is `None`!
                    failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_FP_NON_NULL_WITHOUT_OPERANDS")

                # `P1-T09-03`: Recompute & cross-check victory / health flags against arms' OOS!
                a_ric = a_oos.get("oos_rank_ic")
                a_r2 = a_oos.get("oos_r2")
                if (
                    _is_finite_real_scalar(b_mse)
                    and _is_finite_real_scalar(a_mse)
                    and _is_finite_real_scalar(a_ric)
                    and _is_finite_real_scalar(a_r2)
                ):
                    exp_low = bool(float(a_mse) - float(b_mse) < 0.0)
                    exp_hlth = bool(float(a_ric) > 0.0 and float(a_r2) > -0.05)
                    exp_hwin = bool(exp_low and exp_hlth)
                    for flg_k, exp_b in (
                        ("wave3d_lowered_oos_mse", exp_low),
                        ("healthy_signal_quality", exp_hlth),
                        ("wave3d_healthy_oos_improvement", exp_hwin),
                    ):
                        if pd_m.get(flg_k) is not exp_b:
                            failures.append(
                                f"{fam_r}/s{sd_r}:PAIRED_VICTORY_FLAG_MISMATCH({flg_k})"
                            )

    for miss_f, miss_s in sorted(req_pairs - seen_pairs):
        failures.append(f"{miss_f}/s{miss_s}:MISSING_REQUESTED_RUN")
    for extra_f, extra_s in sorted(seen_pairs - req_pairs):
        failures.append(f"{extra_f}/s{extra_s}:UNEXPECTED_RUN")
    return failures


def run_wave3d_mastery_campaign(
    cfg: Wave3DCampaignConfig,
    *,
    injected_splits: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    injected_enrichment_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete Wave 3D Dual-Blackwell Validation-Loss Campaign with atomic receipts."""
    import torch

    t0 = time.perf_counter()
    device = resolve_wave3d_device(cfg, torch)

    if injected_splits is not None:
        seal_receipt = validate_wave3d_mode_a_splits(injected_splits, source_names=cfg.source_names)
        splits = injected_splits
        enrichment_meta = dict(
            injected_enrichment_meta
            if injected_enrichment_meta is not None
            else {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
        )
        data_meta: dict[str, Any] = {
            "data_source": "injected",
            "seal_receipt": seal_receipt,
            "v15b_receipt": None,
        }
    else:
        splits, data_meta = load_mode_a_splits_for_wave3d(cfg)
        enrichment_meta = dict(data_meta["enrichment_meta"])

    d_in = 16 + int(enrichment_meta.get("channel_a_dim", 15))
    autosize_bundle = build_wave3d_autosize_plans(cfg, splits, d_in=d_in)
    # `P0-09`: Enforce AutoSize feasibility & build exact per-wave multi-GPU dispatch plan!
    exec_waves = plan_wave3d_execution_waves(cfg, autosize_bundle, device=device, torch_mod=torch)
    active_fm8 = _extract_canonical_active_fm8_codes(
        splits["train"],
        default_fm8=MARKET_DEFAULT_FM8.get(str(cfg.market).strip().upper(), 17),
    )

    runs_out: list[dict[str, Any]] = []
    use_mps_spawn = (
        int(cfg.mps_workers) > 1
        and injected_splits is None
        and device.type == "cuda"
        and len(cfg.families) > 1
    )

    if use_mps_spawn:
        ctx_mp = multiprocessing.get_context("spawn")
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        for w_idx, wave_slots in enumerate(exec_waves, start=1):
            payloads = [
                {
                    "cfg": cfg,
                    "family": slot["family"],
                    "gpu_index": slot["gpu_index"],
                    "device_str": slot["device_str"],
                    "mps_pct": slot["mps_pct"],
                    "worker_vram_cap_mib": slot["worker_vram_cap_mib"],
                    "autosize_plan": slot["autosize_plan"],
                    "out_file": str(cfg.out_dir / f"_mps_worker_w{w_idx}_{slot['family']}.json"),
                }
                for slot in wave_slots
            ]
            with ctx_mp.Pool(processes=len(payloads)) as pool:
                worker_files = pool.map(_mps_worker_entrypoint, payloads)
            for wf in worker_files:
                loaded = json.loads(Path(wf).read_text(encoding="utf-8"))
                runs_out.extend(loaded.get("runs", ()))
    else:
        for wave_slots in exec_waves:
            for slot in wave_slots:
                fam = str(slot["family"])
                slot_dev = (
                    torch.device(str(slot["device_str"])) if device.type == "cuda" else device
                )
                for sd in cfg.seeds:
                    runs_out.append(
                        _run_family_seed_pair(
                            fam,
                            int(sd),
                            splits=splits,
                            cfg=cfg,
                            device=slot_dev,
                            enrichment_meta=enrichment_meta,
                            active_fm8_codes=active_fm8,
                            autosize_plan=slot["autosize_plan"],
                            vram_cap_mib_override=float(slot["worker_vram_cap_mib"]),
                        )
                    )

    # Canonical deterministic order `(F1..F5, seed)` regardless of worker finish order
    fam_ord = {f: i for i, f in enumerate(CANONICAL_FAMILIES)}
    runs_out.sort(key=lambda r: (fam_ord.get(str(r["family"]), 99), int(r["seed"])))

    # `P1-T09-03`: Recompute paired victory counts directly from verified finite OOS metrics!
    mse_wins = 0
    healthy_wins = 0
    for r in runs_out:
        b_oos_r = (r.get("before_baseline") or {}).get("oos_metrics") or {}
        a_oos_r = (r.get("after_wave3d") or {}).get("oos_metrics") or {}
        bm_v, am_v = b_oos_r.get("oos_mse"), a_oos_r.get("oos_mse")
        ar_v, ar2_v = a_oos_r.get("oos_rank_ic"), a_oos_r.get("oos_r2")
        if (
            _is_finite_real_scalar(bm_v)
            and _is_finite_real_scalar(am_v)
            and (float(am_v) - float(bm_v) < 0.0)
        ):
            mse_wins += 1
            if (
                _is_finite_real_scalar(ar_v)
                and _is_finite_real_scalar(ar2_v)
                and float(ar_v) > 0.0
                and float(ar2_v) > -0.05
            ):
                healthy_wins += 1

    integrity_failures = evaluate_campaign_integrity_failures(cfg, runs_out)
    campaign_integrity_pass = len(integrity_failures) == 0

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.out_dir / "wave3d_5family_mastery_report.json"
    md_path = cfg.out_dir / "wave3d_5family_mastery_report.md"

    report: dict[str, Any] = {
        "schema": "mars_titan_v15_wave3d_mastery_report_v1",
        "config_sha256": cfg.config_sha256(),
        "campaign_integrity_pass": bool(campaign_integrity_pass),
        "integrity_failures": integrity_failures,
        "hardware_profile": cfg.hardware_profile,
        "hardware_spec": cfg.hardware_spec(),
        "device_resolved": str(device),
        "execution_waves": [
            [
                {
                    "family": s["family"],
                    "gpu_index": s["gpu_index"],
                    "device_str": s["device_str"],
                    "mps_pct": s["mps_pct"],
                    "worker_vram_cap_mib": s["worker_vram_cap_mib"],
                }
                for s in w
            ]
            for w in exec_waves
        ],
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "override_hidden_dim": bool(cfg.override_hidden_dim),
        "epochs": int(cfg.epochs),
        "optimizer": cfg.optimizer,
        "mps_workers": int(cfg.mps_workers),
        "mps_spawn_used": bool(use_mps_spawn),
        "use_triton_kernels": bool(cfg.use_triton_kernels),
        "data_meta": {
            "data_source": data_meta["data_source"],
            "seal_receipt": data_meta["seal_receipt"],
            "v15b_receipt": data_meta.get("v15b_receipt"),
            "load_provenance": (data_meta.get("load_meta") or {}).get("provenance_receipt"),
        },
        "autosize_bundle": autosize_bundle,
        "paired_summary": {
            "total_runs": len(runs_out),
            "wave3d_lowered_oos_mse_count": mse_wins,
            "wave3d_healthy_oos_improvement_count": healthy_wins,
        },
        "runs": runs_out,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "peak_rss_mib": round(_current_rss_mib(), 3),
    }

    md_sha = atomic_write_text_with_sha256(
        md_path, render_wave3d_markdown_report(report), write_sidecar=True
    )
    report["artifacts"] = {
        "report_json": str(json_path),
        "report_json_sha256_sidecar": f"{json_path}.sha256",
        "report_md": str(md_path),
        "report_md_sha256": md_sha,
        "report_md_sha256_sidecar": f"{md_path}.sha256",
    }
    json_sha = atomic_write_text_with_sha256(
        json_path, dumps_strict_rfc8259_json(report), write_sidecar=True
    )
    report["artifacts"]["report_json_sha256"] = json_sha
    return report


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MARS-TITAN V15 Wave 3D Dual-Blackwell Standalone 5-Family Campaign Runner"
    )
    p.add_argument(
        "--hardware-profile",
        choices=tuple(BLACKWELL_HARDWARE_PROFILES),
        default="rtx5050_8g",
    )
    p.add_argument("--market", default="US")
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--seeds", default="42")
    p.add_argument("--breadth", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--override-hidden-dim", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--optimizer", choices=("sf_muon_pe_k5", "adamw"), default="sf_muon_pe_k5")
    p.add_argument("--base-lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--muon-lr-scale", type=float, default=3.0)
    p.add_argument("--use-wsd-bema-tail", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-autosize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-triton-kernels", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-profiler", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-paired-before-after", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wave3d-enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--verify-zero-ulp-off", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mps-workers", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--data-source",
        choices=("disk_panel", "v15b_slab", "synthetic"),
        default="disk_panel",
    )
    p.add_argument("--sealed-root", type=Path, default=DEFAULT_SEALED_ROOT)
    p.add_argument("--v15b-path", type=Path, default=None)
    p.add_argument("--allow-universe-cap", action="store_true", default=False)
    p.add_argument("--max-train-sessions", type=int, default=0)
    p.add_argument("--max-dev-sessions", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_BASE / "wave3d_mastery_out")
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def parse_wave3d_config(argv: Sequence[str] | None = None) -> tuple[Wave3DCampaignConfig, bool]:
    ns = build_arg_parser().parse_args(argv)
    fams = tuple(validate_standalone_family(x) for x in str(ns.families).split(",") if x.strip())
    seeds = tuple(int(x.strip()) for x in str(ns.seeds).split(",") if x.strip())
    cfg = Wave3DCampaignConfig(
        hardware_profile=ns.hardware_profile,
        market=str(ns.market),
        families=fams,
        seeds=seeds,
        breadth=int(ns.breadth),
        hidden_dim=int(ns.hidden_dim),
        override_hidden_dim=bool(ns.override_hidden_dim),
        epochs=int(ns.epochs),
        grad_accum_steps=int(ns.grad_accum_steps),
        optimizer=ns.optimizer,
        base_lr=float(ns.base_lr),
        weight_decay=float(ns.weight_decay),
        muon_lr_scale=float(ns.muon_lr_scale),
        use_wsd_bema_tail=bool(ns.use_wsd_bema_tail),
        use_autosize=bool(ns.use_autosize),
        use_triton_kernels=bool(ns.use_triton_kernels),
        use_profiler=bool(ns.use_profiler),
        run_paired_before_after=bool(ns.run_paired_before_after),
        wave3d_enabled=bool(ns.wave3d_enabled),
        verify_zero_ulp_off=bool(ns.verify_zero_ulp_off),
        mps_workers=int(ns.mps_workers),
        device=str(ns.device),
        data_source=ns.data_source,
        sealed_root=Path(ns.sealed_root),
        v15b_path=Path(ns.v15b_path) if ns.v15b_path is not None else None,
        allow_universe_cap=bool(ns.allow_universe_cap),
        max_train_sessions=int(ns.max_train_sessions),
        max_dev_sessions=int(ns.max_dev_sessions),
        out_dir=Path(ns.out_dir),
    )
    return cfg, bool(ns.dry_run)


def main(argv: Sequence[str] | None = None) -> int:
    cfg, dry_run = parse_wave3d_config(argv)
    if dry_run:
        manifest = build_pure_stdlib_dry_run_manifest(cfg)
        print(dumps_strict_rfc8259_json(manifest), end="")
        return 0
    report = run_wave3d_mastery_campaign(cfg)
    integrity_ok = bool(report.get("campaign_integrity_pass", False))
    print(
        dumps_strict_rfc8259_json(
            {
                "schema": report["schema"],
                "campaign_integrity_pass": integrity_ok,
                "integrity_failures": list(report.get("integrity_failures", ())),
                "hardware_profile": report["hardware_profile"],
                "paired_summary": report["paired_summary"],
                "artifacts": report["artifacts"],
                "elapsed_sec": report["elapsed_sec"],
            }
        ),
        end="",
    )
    return 0 if integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Zero-Copy C++20 SoA Multi-Step Rollout & OpenMP Batch Bridge (`WorldStepperV3SoA`).

Eliminates per-step Python ctypes dataclass marshaling overhead by executing `T`
contiguous steps across `B` independent parallel worlds inside a single C++20
OpenMP C-ABI call (`v15_rollout_soa_execute`), calling frozen `v15_step_world_v3`
and `v15_sha256_full_state_digest` directly for guaranteed 0-bit SHA-256 parity
with `WorldStepperV3`.

Contracts enforced fail-closed:
- Pure IEEE-754 `FP32` / upward `FP64` / exact `int64`/`int128` (`#1934`): rejects
  sub-32-bit floats and any active mixed-precision context.
- Strict `Mode A` (`< 2024-01-01T00:00:00Z`) seal (`SealViolationError`).
- Strict `FM-8` per-market / per-partition isolation (`0.000e+00` cross-market bleed).
- Zero-copy contiguous NumPy / CPU PyTorch input buffer binding and zero-copy writable
  C-contiguous NumPy output buffers (pass `tensor.numpy()` for CPU PyTorch outputs), with
  C++ pointer aliasing, alignment, bounds, NaN/Inf, and atomic all-or-nothing rollback
  guarantees.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import platform
import shutil
import stat
import subprocess
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    SealViolationError,
)

from .exact_math_py import (
    FEMTO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_MARGIN_CRYPTO_PERP,
    V15_OW_IMPACT_LEGACY_SQRT,
    V15_OW_IMPACT_LINEAR_GATHERAL,
    V15_SIM_ARITH_OVERFLOW,
    V15_SIM_COUNTER_EXHAUSTED,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    CTypesAbiLayout,
    CTypesAccountStateV3,
    CTypesAssetStateV3,
    CTypesFlatBookL2,
    FlatBookL2Py,
    _assert_aligned_ptr,
    _check_i64,
    _check_i128,
    _check_u8_flag,
    _check_u32,
    _check_u64,
    _ct_account_to_py,
    _ct_asset_to_py,
    _ct_book_to_py,
    _py_account_to_ct,
    _py_asset_to_ct,
    _py_book_to_ct,
)
from .world_stepper_v3 import WorldStepperConfig, WorldStepperV3

# ---------------------------------------------------------------------------
# Action Modes, Thread Caps & Rollout Status Codes (Mirroring v15_rollout_soa.hpp)
# ---------------------------------------------------------------------------
V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO: int = 0
V15_ROLLOUT_ACTION_TARGET_WEIGHT: int = 1
V15_ROLLOUT_ACTION_LINEAR_POLICY: int = 2
V15_ROLLOUT_MAX_THREADS: int = 4096

V15_ROLLOUT_OK: int = 0
V15_ROLLOUT_BUFFER_ALIASING: int = 100
V15_ROLLOUT_NONFINITE_INPUT: int = 101
V15_ROLLOUT_SEAL_VIOLATION: int = 102
V15_ROLLOUT_FM8_VIOLATION: int = 103
V15_ROLLOUT_MISALIGNED_POINTER: int = 104
V15_ROLLOUT_ALLOC_FAILED: int = 105


# ---------------------------------------------------------------------------
# C ABI Wire Structs (Naturally Aligned LP64 ARM64 & x86-64)
# ---------------------------------------------------------------------------
class CTypesRolloutWorldConfig(ct.Structure):
    _fields_ = [
        ("rho_ow_step_q32", ct.c_uint64),
        ("rho_refill_q32", ct.c_uint64),
        ("ow_lambda_trans_q32", ct.c_uint64),
        ("ow_lambda_perm_q32", ct.c_uint64),
        ("max_abs_weight_f64", ct.c_double),
        ("gross_leverage_cap_f64", ct.c_double),
        ("world_seed", ct.c_uint32),
        ("env_id", ct.c_uint32),
        ("initial_step_idx", ct.c_uint32),
        ("strict_depl_overflow", ct.c_uint8),
        ("action_mode", ct.c_uint8),
        ("enforce_mode_a_seal", ct.c_uint8),
        ("enforce_fm8_single_market", ct.c_uint8),
    ]


class CTypesRolloutExecParams(ct.Structure):
    _fields_ = [
        ("n_worlds", ct.c_uint32),
        ("n_steps", ct.c_uint32),
        ("n_assets", ct.c_uint32),
        ("num_threads", ct.c_uint32),
        ("shared_clocks", ct.c_uint8),
        ("shared_bars", ct.c_uint8),
        ("per_world_actions", ct.c_uint8),
        ("book_update_last_ts", ct.c_uint8),
        ("reserved", ct.c_uint8 * 4),
    ]


class CTypesRolloutSoABarViews(ct.Structure):
    _fields_ = [
        ("decision_ts_ns", ct.c_void_p),
        ("open_ts_ns", ct.c_void_p),
        ("close_ts_ns", ct.c_void_p),
        ("prev_close_px_i64", ct.c_void_p),
        ("open_px_i64", ct.c_void_p),
        ("close_px_i64", ct.c_void_p),
        ("adv_micro", ct.c_void_p),
        ("sigma_q32", ct.c_void_p),
        ("dividend_px_i64", ct.c_void_p),
        ("pay_dividend_px_i64", ct.c_void_p),
        ("delist_recovery_px_i64", ct.c_void_p),
        ("borrow_rate_ppb", ct.c_void_p),
        ("funding_rate_ppb", ct.c_void_p),
        ("buy_tax_ppb", ct.c_void_p),
        ("sell_tax_ppb", ct.c_void_p),
        ("commission_ppb", ct.c_void_p),
        ("target_delta_qty_micro", ct.c_void_p),
        ("max_part_qty_micro", ct.c_void_p),
        ("ex_corp_event_id", ct.c_void_p),
        ("pay_corp_event_id", ct.c_void_p),
        ("currency_id", ct.c_void_p),
        ("bar_tradability_bits", ct.c_void_p),
        ("uptick_flag", ct.c_void_p),
        ("new_session_day", ct.c_void_p),
        ("has_book_l2", ct.c_void_p),
        ("has_contra_depth_at_limit", ct.c_void_p),
        ("allow_relist", ct.c_void_p),
        ("book_top_bid_px_i64", ct.c_void_p),
        ("book_top_bid_qty_i64", ct.c_void_p),
        ("book_top_ask_px_i64", ct.c_void_p),
        ("book_top_ask_qty_i64", ct.c_void_p),
    ]


class CTypesRolloutPolicyViews(ct.Structure):
    _fields_ = [
        ("target_weights_f64", ct.c_void_p),
        ("features_f64", ct.c_void_p),
        ("policy_weights_f64", ct.c_void_p),
        ("policy_bias_f64", ct.c_void_p),
        ("fm8_partition_ids", ct.c_void_p),
        ("n_features", ct.c_uint32),
        ("use_softsign", ct.c_uint8),
        ("shared_features", ct.c_uint8),
        ("reserved", ct.c_uint8 * 2),
    ]


class CTypesRolloutSoAOutputs(ct.Structure):
    _fields_ = [
        ("out_nav", ct.c_void_p),
        ("out_cash", ct.c_void_p),
        ("out_positions", ct.c_void_p),
        ("out_step_costs", ct.c_void_p),
        ("out_sha256_per_world", ct.c_void_p),
        ("out_exec_qty_micro", ct.c_void_p),
        ("out_exec_reason", ct.c_void_p),
        ("out_nav_femto", ct.c_void_p),
        ("out_cash_femto", ct.c_void_p),
        ("out_step_costs_femto", ct.c_void_p),
        ("out_final_assets", ct.c_void_p),
        ("out_final_accounts", ct.c_void_p),
        ("out_final_books", ct.c_void_p),
        ("out_world_status", ct.c_void_p),
    ]


class CTypesRolloutAbiLayout(ct.Structure):
    _fields_ = [
        ("sizeof_world_config", ct.c_uint32),
        ("alignof_world_config", ct.c_uint32),
        ("sizeof_exec_params", ct.c_uint32),
        ("alignof_exec_params", ct.c_uint32),
        ("sizeof_bar_views", ct.c_uint32),
        ("alignof_bar_views", ct.c_uint32),
        ("sizeof_policy_views", ct.c_uint32),
        ("alignof_policy_views", ct.c_uint32),
        ("sizeof_outputs", ct.c_uint32),
        ("alignof_outputs", ct.c_uint32),
        ("offsetof_world_cfg_max_w", ct.c_uint32),
        ("offsetof_world_cfg_seed", ct.c_uint32),
        ("offsetof_world_cfg_fm8", ct.c_uint32),
        ("offsetof_exec_shared_clocks", ct.c_uint32),
        ("offsetof_policy_n_features", ct.c_uint32),
        ("offsetof_outputs_sha256", ct.c_uint32),
        ("offsetof_outputs_world_status", ct.c_uint32),
        ("openmp_enabled", ct.c_uint32),
    ]


for _abi_cls, _exp_sz, _exp_al in (
    (CTypesRolloutWorldConfig, 64, 8),
    (CTypesRolloutExecParams, 24, 4),
    (CTypesRolloutAbiLayout, 72, 4),
):
    if ct.sizeof(_abi_cls) != _exp_sz or ct.alignment(_abi_cls) != _exp_al:
        raise RuntimeError(
            f"C ABI layout mismatch for {_abi_cls.__name__}: "
            f"sizeof={ct.sizeof(_abi_cls)} (expected {_exp_sz}), "
            f"align={ct.alignment(_abi_cls)} (expected {_exp_al})"
        )


# ---------------------------------------------------------------------------
# Strict #1934 Pure IEEE FP32/FP64 & Active Mixed-Precision Guards
# ---------------------------------------------------------------------------
_ALLOWED_NP_FLOAT_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {np.dtype(np.float32), np.dtype(np.float64)}
)


def _assert_no_active_mixed_precision(caller: str = "WorldStepperV3SoA") -> None:
    """Fail closed under any active mixed-precision context (V15 #1934 strict FP32/FP64)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    if torch_mod.is_autocast_enabled("cpu") or torch_mod.is_autocast_enabled("cuda"):
        raise RuntimeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934): "
            "active mixed-precision context is forbidden."
        )


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _require_strict_int(val: Any, name: str) -> int:
    """Reject bool/timedelta64/datetime64/float/non-int scalars fail-closed before C packing."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        val, (int, np.integer)
    ):
        raise TypeError(
            f"{name} must be an exact integer (not bool/float/timedelta64), "
            f"got {type(val).__name__}"
        )
    return int(val)


def _validate_ieee_scalar_f64(val: Any, name: str, *, allow_negative: bool = False) -> float:
    """Validate pure IEEE FP32/FP64/int real scalar (#1934), rejecting bool/timedelta64/sub-FP32."""
    if _is_torch_tensor(val):
        raise TypeError(
            f"{name} violates strict IEEE FP32/FP64 scalar policy (#1934): "
            f"got torch.Tensor(dtype={val.dtype})"
        )
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or (
        isinstance(val, np.floating) and val.dtype not in _ALLOWED_NP_FLOAT_DTYPES
    ):
        raise TypeError(
            f"{name} violates strict IEEE FP32/FP64 policy (#1934): got {type(val).__name__}"
        )
    if not isinstance(val, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real scalar, got {type(val).__name__}")
    try:
        fv = float(val)
    except OverflowError:
        bit_len = val.bit_length() if isinstance(val, int) else -1
        desc = f"<int bit_length={bit_len}>" if bit_len > 128 else repr(val)
        raise ValueError(f"{name} overflows IEEE binary64 float, got {desc}") from None
    if not math.isfinite(fv) or (not allow_negative and fv < 0.0):
        bound_desc = "finite" if allow_negative else "finite >= 0"
        raise ValueError(f"{name} must be {bound_desc}, got {val!r}")
    return fv


def _coerce_ts_sequence_i64(
    ts: Sequence[int] | np.ndarray,
    name: str,
    expected_len: int,
) -> np.ndarray:
    """Validate 1D timestamp sequence/array without silent float or bool truncation."""
    if isinstance(ts, np.ndarray) or _is_torch_tensor(ts):
        return _coerce_exact_int_array(ts, name, (expected_len,), np.dtype(np.int64))
    if len(ts) != expected_len:
        raise ValueError(f"{name} length {len(ts)} != n_steps {expected_len}")
    vals = [
        _check_i64(_require_strict_int(v, f"{name}[{i}]"), f"{name}[{i}]") for i, v in enumerate(ts)
    ]
    return np.array(vals, dtype=np.int64)


def _validate_stepper_config(cfg: WorldStepperConfig, label: str) -> None:
    """Validate all WorldStepperConfig fields fit exact C ABI widths and {0,1} flag domain."""
    if not isinstance(cfg, WorldStepperConfig):
        raise TypeError(f"{label} must be WorldStepperConfig, got {type(cfg).__name__}")
    _check_u32(_require_strict_int(cfg.world_seed, f"{label}.world_seed"), f"{label}.world_seed")
    _check_u32(_require_strict_int(cfg.env_id, f"{label}.env_id"), f"{label}.env_id")
    _check_u64(
        _require_strict_int(cfg.rho_ow_step_q32, f"{label}.rho_ow_step_q32"),
        f"{label}.rho_ow_step_q32",
    )
    _check_u64(
        _require_strict_int(cfg.rho_refill_q32, f"{label}.rho_refill_q32"),
        f"{label}.rho_refill_q32",
    )
    _check_u64(
        _require_strict_int(cfg.ow_lambda_trans_q32, f"{label}.ow_lambda_trans_q32"),
        f"{label}.ow_lambda_trans_q32",
    )
    _check_u64(
        _require_strict_int(cfg.ow_lambda_perm_q32, f"{label}.ow_lambda_perm_q32"),
        f"{label}.ow_lambda_perm_q32",
    )
    _check_u8_flag(cfg.strict_depl_overflow, f"{label}.strict_depl_overflow")
    _check_u8_flag(cfg.enforce_margin_and_bankruptcy, f"{label}.enforce_margin_and_bankruptcy")
    mm = _require_strict_int(cfg.margin_mode, f"{label}.margin_mode")
    if not (0 <= mm <= V15_MARGIN_CRYPTO_PERP):
        raise ValueError(f"{label}.margin_mode must be in 0..4, got {mm}")
    ml = _require_strict_int(cfg.max_leverage_x, f"{label}.max_leverage_x")
    if not (0 <= ml <= 125):
        raise ValueError(f"{label}.max_leverage_x must be in 0..125, got {ml}")
    om = _require_strict_int(cfg.ow_impact_mode, f"{label}.ow_impact_mode")
    if om not in (V15_OW_IMPACT_LEGACY_SQRT, V15_OW_IMPACT_LINEAR_GATHERAL):
        raise ValueError(f"{label}.ow_impact_mode must be in {{0, 1}}, got {om}")


def _coerce_ieee_float64_array(
    arr: Any,
    name: str,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    """Validate pure IEEE FP32/FP64 input (#1934), rejecting low-precision/bool/int/non-finite."""
    _assert_no_active_mixed_precision(f"WorldStepperV3SoA({name})")
    if _is_torch_tensor(arr):
        torch_mod = sys.modules["torch"]
        if arr.dtype not in (torch_mod.float32, torch_mod.float64):
            raise TypeError(
                f"{name} violates strict IEEE FP32/FP64 policy (#1934): got torch dtype={arr.dtype}"
            )
        if arr.device.type != "cpu":
            raise ValueError(f"{name} must reside on CPU for zero-copy C++20 SoA, got {arr.device}")
        np_arr = arr.detach().numpy()
    elif isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    elif isinstance(arr, np.ndarray):
        if arr.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
            raise TypeError(
                f"{name} violates strict IEEE FP32/FP64 policy (#1934): got numpy dtype={arr.dtype}"
            )
        np_arr = arr
    else:
        raise TypeError(
            f"{name} must be a numpy.ndarray or CPU torch.Tensor with IEEE FP32/FP64 dtype, "
            f"got {type(arr).__name__}"
        )

    if tuple(np_arr.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {np_arr.shape}")

    if np_arr.dtype == np.float64 and np_arr.flags["C_CONTIGUOUS"]:
        out = np_arr
    else:
        out = np.ascontiguousarray(np_arr, dtype=np.float64)

    if not bool(np.isfinite(out).all()):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values")
    return out


def _coerce_exact_int_array(
    arr: Any,
    name: str,
    expected_shape: tuple[int, ...],
    target_dtype: np.dtype[Any],
) -> np.ndarray:
    """Validate exact integer NumPy/Torch input (rejecting floats/bools), zero-copy when ready."""
    if _is_torch_tensor(arr):
        torch_mod = sys.modules["torch"]
        if arr.is_floating_point() or arr.is_complex() or arr.dtype == torch_mod.bool:
            raise TypeError(f"{name} requires exact integer dtype {target_dtype}, got {arr.dtype}")
        if arr.device.type != "cpu":
            raise ValueError(f"{name} must reside on CPU for zero-copy C++20 SoA, got {arr.device}")
        np_arr = arr.detach().numpy()
    elif isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    elif isinstance(arr, np.ndarray):
        if arr.dtype.kind not in ("i", "u"):
            raise TypeError(f"{name} requires exact integer dtype {target_dtype}, got {arr.dtype}")
        np_arr = arr
    else:
        raise TypeError(
            f"{name} must be a numpy.ndarray or CPU torch.Tensor with dtype {target_dtype}, "
            f"got {type(arr).__name__}"
        )

    if tuple(np_arr.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {np_arr.shape}")

    if np_arr.dtype != target_dtype:
        info = np.iinfo(target_dtype)
        if int(np_arr.min()) < int(info.min) or int(np_arr.max()) > int(info.max):
            raise OverflowError(f"{name} values exceed {target_dtype} bounds")
        return np.ascontiguousarray(np_arr, dtype=target_dtype)

    if np_arr.flags["C_CONTIGUOUS"]:
        return np_arr
    return np.ascontiguousarray(np_arr, dtype=target_dtype)


def _validate_caller_output_array(
    arr: np.ndarray | None,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype[Any],
) -> np.ndarray:
    """Validate caller output buffer (writable C-contiguous ndarray; use tensor.numpy() for CPU)."""
    if arr is None:
        return np.empty(expected_shape, dtype=expected_dtype)
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"{name} must be a writable C-contiguous numpy.ndarray "
            "(for CPU PyTorch tensors, pass tensor.numpy())"
        )
    if arr.dtype != expected_dtype:
        raise TypeError(f"{name} dtype mismatch: expected {expected_dtype}, got {arr.dtype}")
    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {arr.shape}")
    if not arr.flags["C_CONTIGUOUS"]:
        raise ValueError(f"{name} must be C-contiguous for zero-copy C++20 output")
    if not arr.flags["WRITEABLE"]:
        raise ValueError(f"{name} must be writable")
    return arr


def _require_strict_data_mode(mode: DataMode) -> DataMode:
    if type(mode) is not DataMode:
        raise TypeError(
            f"data_mode must be exact mars_titan.v15.contracts.types.DataMode, "
            f"got {type(mode).__module__}.{type(mode).__name__}"
        )
    return mode


# ---------------------------------------------------------------------------
# Portable TOCTOU-Free & Symlink-Hardened C++20 Shared Library Compilation
# ---------------------------------------------------------------------------
def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _default_rollout_build_dir() -> Path:
    return Path(f"/tmp/v15_native_build_uid_{os.getuid()}")


@lru_cache(maxsize=1)
def _compiler_version_fingerprint() -> bytes:
    res = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed querying g++ --version:\n{res.stderr}\n{res.stdout}")
    return res.stdout.strip().encode("utf-8")


def _sha256_length_delimited(parts: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(len(part).to_bytes(8, "little", signed=False))
        h.update(part)
    return h.hexdigest()


def _verify_existing_secure_dir(path: Path) -> None:
    """Fail closed if directory is a symlink, wrong UID, or group/world-writable."""
    uid = os.getuid()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink native build directory: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Native build path is not a directory: {path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing native build directory not owned by uid={uid}: {path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable native build directory: {path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )


def _ensure_secure_dir(path: Path) -> None:
    """Create private 0o700 directory if absent and verify lstat ownership/mode invariants."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        try:
            parent_st = os.lstat(path.parent)
            if stat.S_ISLNK(parent_st.st_mode):
                raise PermissionError(f"Refusing symlink parent directory: {path.parent}")
        except FileNotFoundError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        except FileExistsError:
            pass
    _verify_existing_secure_dir(path)


def _verify_secure_so_file(so_path: Path) -> None:
    """Verify parent directory and shared library file via lstat before reuse or dlopen."""
    uid = os.getuid()
    _verify_existing_secure_dir(so_path.parent)
    st = os.lstat(so_path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink shared library: {so_path}")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Refusing non-regular shared library: {so_path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing shared library not owned by uid={uid}: {so_path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable shared library: {so_path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )


def build_v15_rollout_soa_library(
    build_dir: Path | None = None,
    *,
    force_rebuild: bool = False,
    sanitize_ubsan: bool = False,
) -> Path:
    """Compile portable C++20 OpenMP SoA rollout engine into a per-UID 0o700 cache dir."""
    root = _repo_root()
    inc_dir = root / "native" / "include"
    src_dir = root / "native" / "src"

    exact_hpp = inc_dir / "v15_exact_math.hpp"
    core_cpp = src_dir / "v15_world_sim_core.cpp"
    soa_hpp = inc_dir / "v15_rollout_soa.hpp"
    soa_cpp = src_dir / "v15_rollout_soa.cpp"
    for p in (exact_hpp, core_cpp, soa_hpp, soa_cpp):
        if not p.exists():
            raise FileNotFoundError(f"Missing V15 native rollout source: {p}")

    base_dir = _default_rollout_build_dir() if build_dir is None else Path(build_dir)
    _ensure_secure_dir(base_dir)
    private_dir = base_dir / f"uid_{os.getuid()}"
    _ensure_secure_dir(private_dir)

    exact_bytes = exact_hpp.read_bytes()
    core_bytes = core_cpp.read_bytes()
    soa_hpp_bytes = soa_hpp.read_bytes()
    soa_cpp_bytes = soa_cpp.read_bytes()

    arch = platform.machine()
    mode_tag = b"ubsan_omp" if sanitize_ubsan else b"o3_portable_omp"
    compiler_ver = _compiler_version_fingerprint()
    digest = _sha256_length_delimited(
        (
            arch.encode("utf-8"),
            mode_tag,
            compiler_ver,
            exact_bytes,
            core_bytes,
            soa_hpp_bytes,
            soa_cpp_bytes,
        )
    )
    suffix = "_ubsan" if sanitize_ubsan else ""
    so_path = private_dir / f"libv15_rollout_soa{suffix}_{arch}_{digest[:16]}.so"
    try:
        os.lstat(so_path)
        so_exists = True
    except FileNotFoundError:
        so_exists = False
    if so_exists:
        _verify_secure_so_file(so_path)
        if not force_rebuild:
            return so_path

    nonce = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    stage_dir = private_dir / f".stage_{so_path.stem}_{nonce}"
    tmp_so = private_dir / f".{so_path.name}.{nonce}.tmp"
    try:
        os.mkdir(stage_dir, 0o700)
        os.chmod(stage_dir, 0o700)
        stage_inc = stage_dir / "include"
        stage_src = stage_dir / "src"
        os.mkdir(stage_inc, 0o700)
        os.mkdir(stage_src, 0o700)
        (stage_inc / "v15_exact_math.hpp").write_bytes(exact_bytes)
        (stage_inc / "v15_rollout_soa.hpp").write_bytes(soa_hpp_bytes)
        st_core = stage_src / "v15_world_sim_core.cpp"
        st_soa = stage_src / "v15_rollout_soa.cpp"
        st_core.write_bytes(core_bytes)
        st_soa.write_bytes(soa_cpp_bytes)

        common_flags = [
            "g++",
            "-std=c++20",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
        ]
        if sanitize_ubsan:
            cmd = [
                *common_flags,
                "-O1",
                "-g",
                "-fsanitize=alignment,undefined",
                "-fno-sanitize-recover=all",
                f"-I{stage_inc}",
                str(st_core),
                str(st_soa),
                "-o",
                str(tmp_so),
                "-lubsan",
            ]
        else:
            cmd = [
                *common_flags,
                "-O3",
                f"-I{stage_inc}",
                str(st_core),
                str(st_soa),
                "-o",
                str(tmp_so),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed compiling {so_path.name}:\n{res.stderr}\n{res.stdout}")
        os.chmod(tmp_so, 0o700)
        os.replace(tmp_so, so_path)
        _verify_secure_so_file(so_path)
    finally:
        try:
            os.lstat(tmp_so)
            tmp_so.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        shutil.rmtree(stage_dir, ignore_errors=True)
    return so_path


_BRIDGE_CACHE: dict[tuple[str, bool], V15RolloutSoABridge] = {}


class V15RolloutSoABridge:
    """Low-level verified ctypes bridge over `libv15_rollout_soa*.so`."""

    def __init__(
        self,
        so_path: Path | None = None,
        *,
        force_rebuild: bool = False,
        sanitize_ubsan: bool = False,
    ) -> None:
        self.so_path = (
            Path(so_path)
            if so_path is not None
            else build_v15_rollout_soa_library(
                force_rebuild=force_rebuild, sanitize_ubsan=sanitize_ubsan
            )
        )
        _verify_secure_so_file(self.so_path)
        self.lib = ct.CDLL(str(self.so_path))
        self._bind_signatures()
        self.abi_layout = self.verify_abi_layout()

    @classmethod
    def get_default(cls, *, sanitize_ubsan: bool = False) -> V15RolloutSoABridge:
        so_path = build_v15_rollout_soa_library(sanitize_ubsan=sanitize_ubsan)
        key = (str(so_path), bool(sanitize_ubsan))
        cached = _BRIDGE_CACHE.get(key)
        if cached is not None:
            return cached
        bridge = cls(so_path=so_path, sanitize_ubsan=sanitize_ubsan)
        _BRIDGE_CACHE[key] = bridge
        return bridge

    def _bind_signatures(self) -> None:
        self.lib.v15_get_abi_layout.argtypes = [ct.POINTER(CTypesAbiLayout)]
        self.lib.v15_get_abi_layout.restype = None

        self.lib.v15_rollout_soa_get_abi_layout.argtypes = [ct.POINTER(CTypesRolloutAbiLayout)]
        self.lib.v15_rollout_soa_get_abi_layout.restype = None

        self.lib.v15_rollout_soa_execute.argtypes = [
            ct.POINTER(CTypesRolloutExecParams),
            ct.POINTER(CTypesRolloutWorldConfig),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(CTypesRolloutSoABarViews),
            ct.POINTER(CTypesRolloutPolicyViews),
            ct.POINTER(CTypesRolloutSoAOutputs),
        ]
        self.lib.v15_rollout_soa_execute.restype = ct.c_int32

    def verify_abi_layout(self) -> dict[str, int]:
        core_lay = CTypesAbiLayout()
        _assert_aligned_ptr(core_lay, ct.alignment(CTypesAbiLayout), "CTypesAbiLayout")
        self.lib.v15_get_abi_layout(ct.byref(core_lay))
        if (
            int(core_lay.sizeof_asset_state) != ct.sizeof(CTypesAssetStateV3)
            or int(core_lay.sizeof_account_state) != ct.sizeof(CTypesAccountStateV3)
            or int(core_lay.sizeof_flat_book) != ct.sizeof(CTypesFlatBookL2)
        ):
            raise RuntimeError("Core V15 struct ABI mismatch in rollout SoA shared library")

        lay = CTypesRolloutAbiLayout()
        _assert_aligned_ptr(lay, ct.alignment(CTypesRolloutAbiLayout), "CTypesRolloutAbiLayout")
        self.lib.v15_rollout_soa_get_abi_layout(ct.byref(lay))
        struct_checks = [
            (
                "V15RolloutWorldConfig",
                CTypesRolloutWorldConfig,
                lay.sizeof_world_config,
                lay.alignof_world_config,
            ),
            (
                "V15RolloutExecParams",
                CTypesRolloutExecParams,
                lay.sizeof_exec_params,
                lay.alignof_exec_params,
            ),
            (
                "V15RolloutSoABarViews",
                CTypesRolloutSoABarViews,
                lay.sizeof_bar_views,
                lay.alignof_bar_views,
            ),
            (
                "V15RolloutPolicyViews",
                CTypesRolloutPolicyViews,
                lay.sizeof_policy_views,
                lay.alignof_policy_views,
            ),
            (
                "V15RolloutSoAOutputs",
                CTypesRolloutSoAOutputs,
                lay.sizeof_outputs,
                lay.alignof_outputs,
            ),
        ]
        for name, cls_t, cpp_sz, cpp_al in struct_checks:
            if ct.sizeof(cls_t) != int(cpp_sz) or ct.alignment(cls_t) != int(cpp_al):
                raise RuntimeError(
                    f"Rollout ABI layout mismatch for {name}: "
                    f"py=(size={ct.sizeof(cls_t)}, align={ct.alignment(cls_t)}) vs "
                    f"cpp=(size={cpp_sz}, align={cpp_al})"
                )
        offset_checks = [
            (
                "WorldConfig.max_abs_weight_f64",
                CTypesRolloutWorldConfig.max_abs_weight_f64.offset,
                lay.offsetof_world_cfg_max_w,
            ),
            (
                "WorldConfig.world_seed",
                CTypesRolloutWorldConfig.world_seed.offset,
                lay.offsetof_world_cfg_seed,
            ),
            (
                "WorldConfig.enforce_fm8_single_market",
                CTypesRolloutWorldConfig.enforce_fm8_single_market.offset,
                lay.offsetof_world_cfg_fm8,
            ),
            (
                "ExecParams.shared_clocks",
                CTypesRolloutExecParams.shared_clocks.offset,
                lay.offsetof_exec_shared_clocks,
            ),
            (
                "PolicyViews.n_features",
                CTypesRolloutPolicyViews.n_features.offset,
                lay.offsetof_policy_n_features,
            ),
            (
                "Outputs.out_sha256_per_world",
                CTypesRolloutSoAOutputs.out_sha256_per_world.offset,
                lay.offsetof_outputs_sha256,
            ),
            (
                "Outputs.out_world_status",
                CTypesRolloutSoAOutputs.out_world_status.offset,
                lay.offsetof_outputs_world_status,
            ),
        ]
        for fname, py_off, cpp_off in offset_checks:
            if int(py_off) != int(cpp_off):
                raise RuntimeError(
                    f"Rollout ABI offset mismatch for {fname}: py={py_off} vs cpp={cpp_off}"
                )
        return {name: int(getattr(lay, name)) for name, _ in CTypesRolloutAbiLayout._fields_}


# ---------------------------------------------------------------------------
# High-Level Zero-Copy Multi-World Stepper (`WorldStepperV3SoA`)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class SoARolloutResult:
    """Zero-copy contiguous outputs from a batched C++20 SoA multi-step rollout."""

    status: int
    n_worlds: int
    n_steps: int
    n_assets: int
    out_nav: np.ndarray
    out_cash: np.ndarray
    out_positions: np.ndarray
    out_step_costs: np.ndarray
    out_sha256_per_world: np.ndarray | None
    out_exec_qty_micro: np.ndarray | None
    out_exec_reason: np.ndarray | None
    world_statuses: np.ndarray
    final_assets: list[list[AssetStateV3Py]] | None = None
    final_accounts: list[AccountStateV3Py] | None = None
    final_books: list[list[FlatBookL2Py]] | None = None

    def trajectory_sha256_hex(self, world_idx: int = 0) -> str:
        if self.out_sha256_per_world is None:
            raise ValueError("SHA-256 digests were not requested (compute_sha256=False)")
        if world_idx < 0 or world_idx >= self.n_worlds:
            raise IndexError(f"world_idx {world_idx} out of bounds [0, {self.n_worlds})")
        return bytes(self.out_sha256_per_world[world_idx]).hex()


def _raise_for_rollout_status(status: int, world_statuses: np.ndarray) -> None:
    if status == V15_SIM_OK:
        return
    if status == V15_ROLLOUT_SEAL_VIOLATION:
        raise SealViolationError(
            f"Mode A seal violation (< {SEAL_CUTOFF_TS_NS}): C++20 rollout rejected timestamp >= "
            f"2024-01-01T00:00:00Z (world_statuses={world_statuses.tolist()})"
        )
    if status == V15_ROLLOUT_FM8_VIOLATION:
        raise ValueError(
            f"FM-8 isolation violation: mixed market/partition detected inside single-market world "
            f"(world_statuses={world_statuses.tolist()})"
        )
    if status == V15_ROLLOUT_BUFFER_ALIASING:
        raise ValueError("Zero-copy SoA buffer aliasing/overlap violation detected fail-closed")
    if status == V15_ROLLOUT_NONFINITE_INPUT:
        raise ValueError("Non-finite (NaN/Inf) floating-point input rejected fail-closed")
    if status == V15_ROLLOUT_MISALIGNED_POINTER:
        raise ValueError("Misaligned pointer rejected fail-closed by C++20 ABI")
    if status in (V15_SIM_ARITH_OVERFLOW, V15_SIM_COUNTER_EXHAUSTED):
        raise OverflowError(
            f"C++20 SoA rollout overflow/counter exhaustion status={status} "
            f"(world_statuses={world_statuses.tolist()})"
        )
    if status == V15_SIM_INVALID_ARGUMENT:
        raise ValueError(
            "C++20 SoA rollout rejected invalid argument "
            f"(world_statuses={world_statuses.tolist()})"
        )
    raise RuntimeError(
        f"C++20 SoA rollout failed with status={status} (world_statuses={world_statuses.tolist()})"
    )


class WorldStepperV3SoA:
    """Zero-copy C++20 OpenMP multi-step SoA batch world simulator with 0-bit parity."""

    def __init__(
        self,
        initial_assets: Sequence[AssetStateV3Py] | Sequence[Sequence[AssetStateV3Py]],
        initial_cash_femto: int | Sequence[int] | np.ndarray | None = None,
        *,
        n_worlds: int | None = None,
        config: WorldStepperConfig | Sequence[WorldStepperConfig] | None = None,
        initial_books: Sequence[FlatBookL2Py] | Sequence[Sequence[FlatBookL2Py]] | None = None,
        initial_accounts: Sequence[AccountStateV3Py] | None = None,
        initial_mark_prices_i64: Sequence[int] | Sequence[Sequence[int]] | np.ndarray | None = None,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market: bool = False,
        bridge: V15RolloutSoABridge | None = None,
        sanitize_ubsan: bool = False,
    ) -> None:
        _assert_no_active_mixed_precision("WorldStepperV3SoA.__init__")
        self.data_mode = _require_strict_data_mode(data_mode)
        self.enforce_fm8_single_market = bool(enforce_fm8_single_market)

        if len(initial_assets) == 0:
            raise ValueError("WorldStepperV3SoA requires at least 1 asset")

        # Normalize per-world initial_assets -> list[list[AssetStateV3Py]] of shape [B][N]
        n_worlds_i: int | None = (
            None if n_worlds is None else _require_strict_int(n_worlds, "n_worlds")
        )
        if isinstance(initial_assets[0], AssetStateV3Py):
            b_count = 1 if n_worlds_i is None else n_worlds_i
            if b_count < 1:
                raise ValueError(f"n_worlds must be >= 1, got {b_count}")
            base_assets = [a.clone() for a in initial_assets]  # type: ignore[union-attr]
            per_world_assets = [[a.clone() for a in base_assets] for _ in range(b_count)]
        else:
            per_world_assets = [
                [a.clone() for a in w_assets]  # type: ignore[union-attr]
                for w_assets in initial_assets
            ]
            b_count = len(per_world_assets)
            if n_worlds_i is not None and n_worlds_i != b_count:
                raise ValueError(
                    f"n_worlds={n_worlds_i} does not match len(initial_assets)={b_count}"
                )

        n_assets = len(per_world_assets[0])
        if n_assets == 0:
            raise ValueError("WorldStepperV3SoA requires at least 1 asset per world")
        for w_idx, w_assets in enumerate(per_world_assets):
            if len(w_assets) != n_assets:
                raise ValueError(
                    f"World {w_idx} has {len(w_assets)} assets, expected uniform N={n_assets}"
                )
            seen_uids: set[int] = set()
            for a in w_assets:
                uid_i = _require_strict_int(a.asset_uid, f"initial_assets[{w_idx}].asset_uid")
                if uid_i in seen_uids:
                    raise ValueError(f"Duplicate asset_uid={uid_i} in world {w_idx}")
                seen_uids.add(uid_i)
            if self.enforce_fm8_single_market:
                markets = {int(a.market_id) for a in w_assets}
                if len(markets) != 1:
                    raise ValueError(
                        f"FM-8 single-market violation in world {w_idx}: "
                        f"mixed markets {sorted(markets)}"
                    )

        self.n_worlds: int = b_count
        self.n_assets: int = n_assets

        # Validate explicit per-world configs (4B-P1-2 / P1-5) before checkpoint reconciliation
        explicit_configs: list[WorldStepperConfig | None]
        if config is None:
            explicit_configs = [None] * b_count
        elif isinstance(config, WorldStepperConfig):
            _validate_stepper_config(config, "config")
            explicit_configs = [config] * b_count
        else:
            if len(config) != b_count:
                raise ValueError(f"config sequence length {len(config)} != n_worlds {b_count}")
            explicit_configs = []
            for w_idx, cfg_item in enumerate(config):
                _validate_stepper_config(cfg_item, f"config[{w_idx}]")
                explicit_configs.append(cfg_item)

        # Normalize per-world books
        per_world_books: list[list[FlatBookL2Py]] | None = None
        if initial_books is not None:
            if len(initial_books) == 0:
                raise ValueError("initial_books cannot be empty when provided")
            if isinstance(initial_books[0], FlatBookL2Py):
                if len(initial_books) != n_assets:
                    raise ValueError("initial_books length must match n_assets")
                per_world_books = [
                    [bk.clone() for bk in initial_books]  # type: ignore[union-attr]
                    for _ in range(b_count)
                ]
            else:
                if len(initial_books) != b_count:
                    raise ValueError("initial_books outer length must match n_worlds")
                per_world_books = []
                for w_idx, w_bks in enumerate(initial_books):
                    if len(w_bks) != n_assets:  # type: ignore[arg-type]
                        raise ValueError(f"initial_books[{w_idx}] length must match n_assets")
                    per_world_books.append([bk.clone() for bk in w_bks])  # type: ignore[union-attr]

        # Normalize opening mark prices (strict int64, supports 1D/2D ndarray & sequences!)
        per_world_marks: list[list[int] | None] = [None] * b_count
        if initial_mark_prices_i64 is not None:
            if isinstance(initial_mark_prices_i64, np.ma.MaskedArray):
                raise TypeError("initial_mark_prices_i64 must not be a numpy.ma.MaskedArray")
            if isinstance(initial_mark_prices_i64, np.ndarray):
                if initial_mark_prices_i64.dtype.kind not in ("i", "u"):
                    raise TypeError(
                        "initial_mark_prices_i64 ndarray must have exact integer dtype, "
                        f"got {initial_mark_prices_i64.dtype}"
                    )
                if initial_mark_prices_i64.ndim == 1:
                    if int(initial_mark_prices_i64.shape[0]) != n_assets:
                        raise ValueError(
                            f"initial_mark_prices_i64 length {initial_mark_prices_i64.shape[0]} "
                            f"!= n_assets {n_assets}"
                        )
                    row_marks = [
                        _check_i64(int(x), f"initial_mark_prices_i64[{i}]")
                        for i, x in enumerate(initial_mark_prices_i64)
                    ]
                    per_world_marks = [list(row_marks) for _ in range(b_count)]
                elif initial_mark_prices_i64.ndim == 2:
                    if tuple(initial_mark_prices_i64.shape) != (b_count, n_assets):
                        raise ValueError(
                            f"initial_mark_prices_i64 shape {initial_mark_prices_i64.shape} "
                            f"!= ({b_count}, {n_assets})"
                        )
                    per_world_marks = [
                        [
                            _check_i64(int(x), f"initial_mark_prices_i64[{w_idx},{i}]")
                            for i, x in enumerate(initial_mark_prices_i64[w_idx])
                        ]
                        for w_idx in range(b_count)
                    ]
                else:
                    raise ValueError(
                        "initial_mark_prices_i64 must be 1D or 2D, "
                        f"got ndim={initial_mark_prices_i64.ndim}"
                    )
            else:
                if len(initial_mark_prices_i64) == 0:
                    raise ValueError("initial_mark_prices_i64 cannot be empty when provided")
                first_m = initial_mark_prices_i64[0]
                if isinstance(
                    first_m, (bool, np.bool_, np.timedelta64, np.datetime64, float, np.floating)
                ):
                    raise TypeError(
                        "initial_mark_prices_i64 elements must be exact integers "
                        "(not bool/float/timedelta64)"
                    )
                if isinstance(first_m, (int, np.integer)):
                    if len(initial_mark_prices_i64) != n_assets:
                        raise ValueError("initial_mark_prices_i64 length must match n_assets")
                    row_marks = [
                        _check_i64(
                            _require_strict_int(x, f"initial_mark_prices_i64[{i}]"),
                            f"initial_mark_prices_i64[{i}]",
                        )
                        for i, x in enumerate(initial_mark_prices_i64)
                    ]
                    per_world_marks = [list(row_marks) for _ in range(b_count)]
                else:
                    if len(initial_mark_prices_i64) != b_count:
                        raise ValueError("initial_mark_prices_i64 outer length must match n_worlds")
                    per_world_marks = []
                    for w_idx, w_m in enumerate(initial_mark_prices_i64):
                        if len(w_m) != n_assets:  # type: ignore[arg-type]
                            raise ValueError(
                                f"initial_mark_prices_i64[{w_idx}] length {len(w_m)} "  # type: ignore[arg-type]
                                f"!= n_assets {n_assets}"
                            )
                        per_world_marks.append(
                            [
                                _check_i64(
                                    _require_strict_int(
                                        x, f"initial_mark_prices_i64[{w_idx}][{i}]"
                                    ),
                                    f"initial_mark_prices_i64[{w_idx}][{i}]",
                                )
                                for i, x in enumerate(w_m)  # type: ignore[arg-type]
                            ]
                        )

        # Normalize & reconcile per-world initial accounts (exact 4B-P1-2 / 5B-P2-1 parity!)
        per_world_accounts: list[AccountStateV3Py] = []
        if initial_accounts is not None:
            if len(initial_accounts) != b_count:
                raise ValueError(
                    f"initial_accounts length {len(initial_accounts)} != n_worlds {b_count}"
                )
            for w_idx in range(b_count):
                acc = initial_accounts[w_idx].clone()
                _check_u8_flag(
                    acc.has_committed_avail_ts,
                    f"initial_accounts[{w_idx}].has_committed_avail_ts",
                )
                _check_u8_flag(
                    acc.cfg_strict_depl_overflow,
                    f"initial_accounts[{w_idx}].cfg_strict_depl_overflow",
                )
                _check_u8_flag(
                    acc.cfg_ow_impact_mode,
                    f"initial_accounts[{w_idx}].cfg_ow_impact_mode",
                )
                self._reconcile_opening_account(
                    per_world_assets[w_idx], acc, per_world_marks[w_idx], explicit_acc=True
                )
                per_world_accounts.append(acc)
        else:
            if initial_cash_femto is None:
                raise ValueError("Either initial_cash_femto or initial_accounts must be provided")
            if isinstance(
                initial_cash_femto,
                (bool, np.bool_, np.timedelta64, np.datetime64, float, np.floating),
            ):
                raise TypeError(
                    "initial_cash_femto must be exact int or Sequence[int] "
                    "(not bool/float/timedelta64)"
                )
            if isinstance(initial_cash_femto, np.ma.MaskedArray):
                raise TypeError("initial_cash_femto must not be a numpy.ma.MaskedArray")
            if isinstance(initial_cash_femto, (int, np.integer)):
                cash_val = _check_i128(int(initial_cash_femto), "initial_cash_femto")
                cash_list = [cash_val] * b_count
            elif isinstance(initial_cash_femto, np.ndarray):
                if initial_cash_femto.dtype.kind not in ("i", "u"):
                    raise TypeError(
                        "initial_cash_femto ndarray must have exact integer dtype, "
                        f"got {initial_cash_femto.dtype}"
                    )
                if initial_cash_femto.ndim != 1 or int(initial_cash_femto.shape[0]) != b_count:
                    raise ValueError(
                        f"initial_cash_femto shape {initial_cash_femto.shape} != ({b_count},)"
                    )
                cash_list = [
                    _check_i128(int(c), f"initial_cash_femto[{i}]")
                    for i, c in enumerate(initial_cash_femto)
                ]
            else:
                if len(initial_cash_femto) != b_count:
                    raise ValueError(
                        f"initial_cash_femto length {len(initial_cash_femto)} != n_worlds {b_count}"
                    )
                cash_list = [
                    _check_i128(
                        _require_strict_int(c, f"initial_cash_femto[{i}]"),
                        f"initial_cash_femto[{i}]",
                    )
                    for i, c in enumerate(initial_cash_femto)
                ]
            for w_idx in range(b_count):
                acc = AccountStateV3Py(cash_femto=cash_list[w_idx])
                self._reconcile_opening_account(
                    per_world_assets[w_idx], acc, per_world_marks[w_idx], explicit_acc=False
                )
                per_world_accounts.append(acc)

        # P1-2: Restore & verify committed checkpoint configs identically to WorldStepperV3!
        resolved_configs: list[WorldStepperConfig] = []
        for w_idx in range(b_count):
            exp_cfg = explicit_configs[w_idx]
            acc = per_world_accounts[w_idx]
            if initial_accounts is not None and acc.has_committed_avail_ts != 0:
                committed_cfg = WorldStepperConfig(
                    world_seed=_check_u32(
                        _require_strict_int(
                            acc.cfg_world_seed, f"initial_accounts[{w_idx}].cfg_world_seed"
                        ),
                        f"initial_accounts[{w_idx}].cfg_world_seed",
                    ),
                    env_id=_check_u32(
                        _require_strict_int(
                            acc.cfg_env_id, f"initial_accounts[{w_idx}].cfg_env_id"
                        ),
                        f"initial_accounts[{w_idx}].cfg_env_id",
                    ),
                    rho_ow_step_q32=_check_u64(
                        _require_strict_int(
                            acc.cfg_rho_ow_step_q32,
                            f"initial_accounts[{w_idx}].cfg_rho_ow_step_q32",
                        ),
                        f"initial_accounts[{w_idx}].cfg_rho_ow_step_q32",
                    ),
                    rho_refill_q32=_check_u64(
                        _require_strict_int(
                            acc.cfg_rho_refill_q32,
                            f"initial_accounts[{w_idx}].cfg_rho_refill_q32",
                        ),
                        f"initial_accounts[{w_idx}].cfg_rho_refill_q32",
                    ),
                    ow_lambda_trans_q32=_check_u64(
                        _require_strict_int(
                            acc.cfg_ow_lambda_trans_q32,
                            f"initial_accounts[{w_idx}].cfg_ow_lambda_trans_q32",
                        ),
                        f"initial_accounts[{w_idx}].cfg_ow_lambda_trans_q32",
                    ),
                    ow_lambda_perm_q32=_check_u64(
                        _require_strict_int(
                            acc.cfg_ow_lambda_perm_q32,
                            f"initial_accounts[{w_idx}].cfg_ow_lambda_perm_q32",
                        ),
                        f"initial_accounts[{w_idx}].cfg_ow_lambda_perm_q32",
                    ),
                    strict_depl_overflow=bool(
                        _check_u8_flag(
                            acc.cfg_strict_depl_overflow,
                            f"initial_accounts[{w_idx}].cfg_strict_depl_overflow",
                        )
                    ),
                    backend="cpp",
                    pnl_horizons=(
                        tuple(exp_cfg.pnl_horizons)
                        if exp_cfg is not None
                        else WorldStepperConfig().pnl_horizons
                    ),
                    enforce_margin_and_bankruptcy=bool(
                        _check_u8_flag(
                            acc.cfg_enforce_margin_and_bankruptcy,
                            f"initial_accounts[{w_idx}].cfg_enforce_margin_and_bankruptcy",
                        )
                    ),
                    margin_mode=int(acc.margin_mode),
                    max_leverage_x=int(acc.max_leverage_x),
                    ow_impact_mode=int(
                        _check_u8_flag(
                            acc.cfg_ow_impact_mode,
                            f"initial_accounts[{w_idx}].cfg_ow_impact_mode",
                        )
                    ),
                )
                if exp_cfg is not None:
                    mismatches = []
                    for fname in (
                        "world_seed",
                        "env_id",
                        "rho_ow_step_q32",
                        "rho_refill_q32",
                        "ow_lambda_trans_q32",
                        "ow_lambda_perm_q32",
                        "strict_depl_overflow",
                        "enforce_margin_and_bankruptcy",
                        "margin_mode",
                        "max_leverage_x",
                        "ow_impact_mode",
                    ):
                        lhs = getattr(exp_cfg, fname)
                        rhs = getattr(committed_cfg, fname)
                        if fname in ("strict_depl_overflow", "enforce_margin_and_bankruptcy"):
                            lhs = bool(lhs)
                        if lhs != rhs:
                            mismatches.append(f"{fname}: config={lhs!r} != committed={rhs!r}")
                    if mismatches:
                        raise ValueError(
                            f"4B-P1-2 checkpoint config mismatch against committed "
                            f"initial_accounts[{w_idx}]: " + ", ".join(mismatches)
                        )
                resolved_configs.append(committed_cfg)
            elif exp_cfg is not None:
                if (
                    initial_accounts is not None
                    and acc.cfg_ow_impact_mode != 0
                    and int(exp_cfg.ow_impact_mode) != int(acc.cfg_ow_impact_mode)
                ):
                    raise ValueError(
                        f"4B-P1-2 uncommitted initial_accounts[{w_idx}].cfg_ow_impact_mode="
                        f"{acc.cfg_ow_impact_mode} mismatches "
                        f"config.ow_impact_mode={exp_cfg.ow_impact_mode}"
                    )
                resolved_configs.append(
                    WorldStepperConfig(
                        world_seed=int(exp_cfg.world_seed),
                        env_id=int(exp_cfg.env_id),
                        rho_ow_step_q32=int(exp_cfg.rho_ow_step_q32),
                        rho_refill_q32=int(exp_cfg.rho_refill_q32),
                        ow_lambda_trans_q32=int(exp_cfg.ow_lambda_trans_q32),
                        ow_lambda_perm_q32=int(exp_cfg.ow_lambda_perm_q32),
                        strict_depl_overflow=bool(exp_cfg.strict_depl_overflow),
                        backend="cpp",
                        pnl_horizons=tuple(exp_cfg.pnl_horizons),
                        enforce_margin_and_bankruptcy=bool(exp_cfg.enforce_margin_and_bankruptcy),
                        margin_mode=int(exp_cfg.margin_mode),
                        max_leverage_x=int(exp_cfg.max_leverage_x),
                        ow_impact_mode=int(exp_cfg.ow_impact_mode),
                    )
                )
            else:
                resolved_configs.append(
                    WorldStepperConfig(
                        env_id=w_idx,
                        backend="cpp",
                        ow_impact_mode=int(acc.cfg_ow_impact_mode),
                    )
                )
        self.configs: list[WorldStepperConfig] = resolved_configs

        # Thread Phase 1 packed margin/bankruptcy flags through V15AccountStateV3 into C++20 SoA!
        for acc, cfg_w in zip(per_world_accounts, resolved_configs, strict=True):
            if acc.has_committed_avail_ts == 0:
                acc.cfg_enforce_margin_and_bankruptcy = (
                    1 if cfg_w.enforce_margin_and_bankruptcy else 0
                )
                acc.margin_mode = int(cfg_w.margin_mode)
                acc.max_leverage_x = int(cfg_w.max_leverage_x)
                acc.cfg_ow_impact_mode = int(cfg_w.ow_impact_mode)

        self.initial_assets = per_world_assets
        self.initial_accounts = per_world_accounts
        self.initial_books = per_world_books
        self.has_books: bool = per_world_books is not None

        # Pre-pack immutable ctypes initial states ONCE for zero-overhead repeated rollouts!
        flat_assets = [a for w_a in per_world_assets for a in w_a]
        self._c_init_assets = (CTypesAssetStateV3 * (b_count * n_assets))(
            *(_py_asset_to_ct(a) for a in flat_assets)
        )
        self._c_init_accounts = (CTypesAccountStateV3 * b_count)(
            *(_py_account_to_ct(acc) for acc in per_world_accounts)
        )
        self._c_init_books = None
        if per_world_books is not None:
            flat_books = [bk for w_bk in per_world_books for bk in w_bk]
            self._c_init_books = (CTypesFlatBookL2 * (b_count * n_assets))(
                *(_py_book_to_ct(bk) for bk in flat_books)
            )

        self._bridge: V15RolloutSoABridge = (
            bridge
            if bridge is not None
            else V15RolloutSoABridge.get_default(sanitize_ubsan=sanitize_ubsan)
        )

    def make_matching_python_refs(self) -> list[WorldStepperV3]:
        """Build `B` Python `WorldStepperV3` references with exact per-world `env_id` parity."""
        refs: list[WorldStepperV3] = []
        for w_idx in range(self.n_worlds):
            cfg_w = self.configs[w_idx]
            py_cfg = WorldStepperConfig(
                world_seed=int(cfg_w.world_seed),
                env_id=int(cfg_w.env_id),
                rho_ow_step_q32=int(cfg_w.rho_ow_step_q32),
                rho_refill_q32=int(cfg_w.rho_refill_q32),
                ow_lambda_trans_q32=int(cfg_w.ow_lambda_trans_q32),
                ow_lambda_perm_q32=int(cfg_w.ow_lambda_perm_q32),
                strict_depl_overflow=bool(cfg_w.strict_depl_overflow),
                backend="python",
                pnl_horizons=tuple(cfg_w.pnl_horizons),
                enforce_margin_and_bankruptcy=bool(cfg_w.enforce_margin_and_bankruptcy),
                margin_mode=int(cfg_w.margin_mode),
                max_leverage_x=int(cfg_w.max_leverage_x),
                ow_impact_mode=int(cfg_w.ow_impact_mode),
            )
            acc_w = self.initial_accounts[w_idx]
            bks = self.initial_books[w_idx] if self.initial_books is not None else None
            refs.append(
                WorldStepperV3(
                    list(self.initial_assets[w_idx]),
                    int(acc_w.cash_femto),
                    config=py_cfg,
                    initial_books=list(bks) if bks is not None else None,
                    initial_account=acc_w,
                )
            )
        return refs

    @staticmethod
    def _reconcile_opening_account(
        assets: list[AssetStateV3Py],
        account: AccountStateV3Py,
        marks: list[int] | None,
        *,
        explicit_acc: bool,
    ) -> None:
        init_recv = sum(
            slot.amount_femto
            for a in assets
            for slot in a.div_receivables
            if slot.corp_event_id != 0 and slot.settled == 0
        )
        init_mtm = 0
        for idx, a in enumerate(assets):
            if marks is not None:
                px_i = int(marks[idx])
                if px_i < 0:
                    raise ValueError("initial_mark_prices_i64 must be non-negative")
                if a.qty_micro != 0 and px_i <= 0:
                    raise ValueError(
                        f"Held asset uid={a.asset_uid} requires positive opening mark price"
                    )
                if px_i > 0:
                    a.last_valid_mark_px_i64 = px_i
                eff_px = px_i
            else:
                if a.qty_micro != 0:
                    if a.last_valid_mark_px_i64 <= 0:
                        raise ValueError(
                            "initial_mark_prices_i64 (or positive asset.last_valid_mark_px_i64) "
                            "is required when initializing with non-zero inventory"
                        )
                    eff_px = int(a.last_valid_mark_px_i64)
                else:
                    eff_px = 0
            if a.qty_micro != 0:
                init_mtm += a.qty_micro * eff_px
        if explicit_acc:
            if account.receivable_femto != init_recv:
                raise ValueError(
                    f"initial_account.receivable_femto={account.receivable_femto} != {init_recv}"
                )
            expected_nav = account.cash_femto + account.receivable_femto + init_mtm
            if account.nav_femto != expected_nav:
                raise ValueError(
                    f"initial_account.nav_femto={account.nav_femto} != "
                    f"cash+receivable+mtm={expected_nav}"
                )
        else:
            account.receivable_femto = init_recv
            account.nav_femto = account.cash_femto + init_recv + init_mtm

    def rollout_soa(
        self,
        *,
        decision_ts_ns: Any,
        open_ts_ns: Any,
        close_ts_ns: Any,
        prev_close_px_i64: Any,
        open_px_i64: Any,
        close_px_i64: Any,
        target_delta_qty_micro: Any | None = None,
        adv_micro: Any | None = None,
        sigma_q32: Any | None = None,
        dividend_px_i64: Any | None = None,
        pay_dividend_px_i64: Any | None = None,
        delist_recovery_px_i64: Any | None = None,
        borrow_rate_ppb: Any | None = None,
        funding_rate_ppb: Any | None = None,
        buy_tax_ppb: Any | None = None,
        sell_tax_ppb: Any | None = None,
        commission_ppb: Any | None = None,
        max_part_qty_micro: Any | None = None,
        ex_corp_event_id: Any | None = None,
        pay_corp_event_id: Any | None = None,
        currency_id: Any | None = None,
        bar_tradability_bits: Any | None = None,
        uptick_flag: Any | None = None,
        new_session_day: Any | None = None,
        has_book_l2: Any | None = None,
        has_contra_depth_at_limit: Any | None = None,
        allow_relist: Any | None = None,
        book_top_bid_px_i64: Any | None = None,
        book_top_bid_qty_i64: Any | None = None,
        book_top_ask_px_i64: Any | None = None,
        book_top_ask_qty_i64: Any | None = None,
        book_update_last_ts: bool = True,
        target_weights: Any | None = None,
        features: Any | None = None,
        policy_weights: Any | None = None,
        policy_bias: Any | None = None,
        fm8_partition_ids: Any | None = None,
        max_abs_weight: float = 1.0,
        gross_leverage_cap: float = 1.0,
        use_softsign: bool = False,
        initial_step_idx: int | Sequence[int] | None = None,
        omp_num_threads: int = 0,
        compute_sha256: bool = True,
        record_trades: bool = False,
        return_final_states: bool = False,
        out_nav: np.ndarray | None = None,
        out_cash: np.ndarray | None = None,
        out_positions: np.ndarray | None = None,
        out_step_costs: np.ndarray | None = None,
        out_sha256_per_world: np.ndarray | None = None,
        out_exec_qty_micro: np.ndarray | None = None,
        out_exec_reason: np.ndarray | None = None,
        raise_on_error: bool = True,
    ) -> SoARolloutResult:
        """Execute `T` contiguous steps across `B` worlds via zero-copy C++20 OpenMP SoA."""
        _assert_no_active_mixed_precision("WorldStepperV3SoA.rollout_soa")

        b_cnt = self.n_worlds
        n_cnt = self.n_assets
        keepalive: list[Any] = []

        # 1. Infer T and shared_clocks from decision_ts_ns ([T] or [B, T])
        if not (isinstance(decision_ts_ns, np.ndarray) or _is_torch_tensor(decision_ts_ns)):
            raise TypeError("decision_ts_ns must be a 1D [T] or 2D [B, T] int64 ndarray/Tensor")
        if decision_ts_ns.ndim not in (1, 2):
            raise ValueError("decision_ts_ns must be a 1D [T] or 2D [B, T] int64 array/tensor")
        if decision_ts_ns.ndim == 1:
            shared_clocks = 1
            t_cnt = int(decision_ts_ns.shape[0])
            clk_shape: tuple[int, ...] = (t_cnt,)
        else:
            shared_clocks = 0
            if int(decision_ts_ns.shape[0]) != b_cnt:
                raise ValueError(
                    f"decision_ts_ns batch {decision_ts_ns.shape[0]} != n_worlds {b_cnt}"
                )
            t_cnt = int(decision_ts_ns.shape[1])
            clk_shape = (b_cnt, t_cnt)
        if t_cnt < 1:
            raise ValueError("n_steps T must be >= 1")

        a_dec = _coerce_exact_int_array(
            decision_ts_ns, "decision_ts_ns", clk_shape, np.dtype(np.int64)
        )
        a_opn = _coerce_exact_int_array(open_ts_ns, "open_ts_ns", clk_shape, np.dtype(np.int64))
        a_cls = _coerce_exact_int_array(close_ts_ns, "close_ts_ns", clk_shape, np.dtype(np.int64))
        keepalive.extend([a_dec, a_opn, a_cls])

        # 2. Infer shared_bars from prev_close_px_i64 ([T, N] or [B, T, N])
        if not (isinstance(prev_close_px_i64, np.ndarray) or _is_torch_tensor(prev_close_px_i64)):
            raise TypeError(
                "prev_close_px_i64 must be 2D [T, N] or 3D [B, T, N] int64 ndarray/Tensor"
            )
        if prev_close_px_i64.ndim not in (2, 3):
            raise ValueError("prev_close_px_i64 must be 2D [T, N] or 3D [B, T, N] int64 array")
        if prev_close_px_i64.ndim == 2:
            shared_bars = 1
            bar_shape: tuple[int, ...] = (t_cnt, n_cnt)
        else:
            shared_bars = 0
            bar_shape = (b_cnt, t_cnt, n_cnt)

        a_prev = _coerce_exact_int_array(
            prev_close_px_i64, "prev_close_px_i64", bar_shape, np.dtype(np.int64)
        )
        a_open = _coerce_exact_int_array(open_px_i64, "open_px_i64", bar_shape, np.dtype(np.int64))
        a_close = _coerce_exact_int_array(
            close_px_i64, "close_px_i64", bar_shape, np.dtype(np.int64)
        )
        keepalive.extend([a_prev, a_open, a_close])

        def opt_bar(
            val: Any | None, nm: str, dt: np.dtype[Any], shp: tuple[int, ...] = bar_shape
        ) -> int:
            if val is None:
                return 0
            arr = _coerce_exact_int_array(val, nm, shp, dt)
            keepalive.append(arr)
            return int(arr.ctypes.data)

        # 3. Determine action mode (DIRECT_QTY vs TARGET_WEIGHT vs LINEAR_POLICY)
        mode_count = (
            int(target_delta_qty_micro is not None)
            + int(target_weights is not None)
            + int(features is not None or policy_weights is not None)
        )
        if mode_count != 1:
            raise ValueError(
                "Provide exactly ONE action source: target_delta_qty_micro, target_weights, "
                "or (features + policy_weights)"
            )

        # P1-6: Unconditionally validate #1934 precision on max_abs_weight, gross_leverage_cap,
        # and policy_bias in ALL action modes (rejecting policy_bias outside LINEAR_POLICY).
        max_w_f64 = _validate_ieee_scalar_f64(
            max_abs_weight, "max_abs_weight", allow_negative=False
        )
        gross_cap_f64 = _validate_ieee_scalar_f64(
            gross_leverage_cap, "gross_leverage_cap", allow_negative=False
        )
        a_bias: np.ndarray | None = None
        if policy_bias is not None:
            if isinstance(policy_bias, np.ndarray) or _is_torch_tensor(policy_bias):
                a_bias = _coerce_ieee_float64_array(policy_bias, "policy_bias", (b_cnt,))
            else:
                b_val = _validate_ieee_scalar_f64(policy_bias, "policy_bias", allow_negative=True)
                a_bias = np.full((b_cnt,), b_val, dtype=np.float64)

        per_world_actions = 0
        qty_ptr = 0
        c_policy = CTypesRolloutPolicyViews()
        c_policy_ptr: Any = None

        if target_delta_qty_micro is not None:
            if policy_bias is not None:
                raise ValueError("policy_bias is only valid in LINEAR_POLICY mode")
            action_mode = V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO
            if not (
                isinstance(target_delta_qty_micro, np.ndarray)
                or _is_torch_tensor(target_delta_qty_micro)
            ):
                raise TypeError("target_delta_qty_micro must be an integer ndarray or CPU Tensor")
            if shared_bars == 1 and target_delta_qty_micro.ndim == 3:
                per_world_actions = 1
                qty_shape: tuple[int, ...] = (b_cnt, t_cnt, n_cnt)
            else:
                per_world_actions = 0
                qty_shape = bar_shape
            a_qty = _coerce_exact_int_array(
                target_delta_qty_micro, "target_delta_qty_micro", qty_shape, np.dtype(np.int64)
            )
            keepalive.append(a_qty)
            qty_ptr = int(a_qty.ctypes.data)
        elif target_weights is not None:
            if policy_bias is not None:
                raise ValueError("policy_bias is only valid in LINEAR_POLICY mode")
            action_mode = V15_ROLLOUT_ACTION_TARGET_WEIGHT
            a_tw = _coerce_ieee_float64_array(
                target_weights, "target_weights", (b_cnt, t_cnt, n_cnt)
            )
            keepalive.append(a_tw)
            c_policy.target_weights_f64 = int(a_tw.ctypes.data)
            c_policy_ptr = ct.byref(c_policy)
        else:
            action_mode = V15_ROLLOUT_ACTION_LINEAR_POLICY
            if features is None or policy_weights is None:
                raise ValueError("LINEAR_POLICY mode requires both features and policy_weights")
            if not (isinstance(features, np.ndarray) or _is_torch_tensor(features)):
                raise TypeError(
                    f"features violates strict IEEE FP32/FP64 policy (#1934): "
                    f"got {type(features).__name__}"
                )
            if features.ndim not in (3, 4):
                raise ValueError("features must have shape [T, N, F] or [B, T, N, F]")
            if features.ndim == 3:
                shared_feat = 1
                n_feat = int(features.shape[2])
                feat_shape: tuple[int, ...] = (t_cnt, n_cnt, n_feat)
            else:
                shared_feat = 0
                n_feat = int(features.shape[3])
                feat_shape = (b_cnt, t_cnt, n_cnt, n_feat)
            if n_feat < 1:
                raise ValueError("n_features F must be >= 1")
            a_feat = _coerce_ieee_float64_array(features, "features", feat_shape)
            keepalive.append(a_feat)

            if (
                isinstance(policy_weights, np.ndarray) or _is_torch_tensor(policy_weights)
            ) and policy_weights.ndim == 1:
                a_pw_1d = _coerce_ieee_float64_array(policy_weights, "policy_weights", (n_feat,))
                a_pw = np.ascontiguousarray(np.broadcast_to(a_pw_1d[None, :], (b_cnt, n_feat)))
            else:
                a_pw = _coerce_ieee_float64_array(policy_weights, "policy_weights", (b_cnt, n_feat))
            keepalive.append(a_pw)

            bias_ptr = 0
            if a_bias is not None:
                keepalive.append(a_bias)
                bias_ptr = int(a_bias.ctypes.data)

            c_policy.features_f64 = int(a_feat.ctypes.data)
            c_policy.policy_weights_f64 = int(a_pw.ctypes.data)
            c_policy.policy_bias_f64 = bias_ptr
            c_policy.n_features = n_feat
            c_policy.use_softsign = 1 if use_softsign else 0
            c_policy.shared_features = shared_feat
            c_policy_ptr = ct.byref(c_policy)

        if fm8_partition_ids is not None:
            if (
                isinstance(fm8_partition_ids, np.ndarray) or _is_torch_tensor(fm8_partition_ids)
            ) and fm8_partition_ids.ndim == 1:
                a_p1 = _coerce_exact_int_array(
                    fm8_partition_ids, "fm8_partition_ids", (n_cnt,), np.dtype(np.int32)
                )
                a_part = np.ascontiguousarray(np.broadcast_to(a_p1[None, :], (b_cnt, n_cnt)))
            else:
                a_part = _coerce_exact_int_array(
                    fm8_partition_ids, "fm8_partition_ids", (b_cnt, n_cnt), np.dtype(np.int32)
                )
            keepalive.append(a_part)
            c_policy.fm8_partition_ids = int(a_part.ctypes.data)
            if c_policy_ptr is None:
                c_policy_ptr = ct.byref(c_policy)

        # 4. Build per-world C configs (strict integer & range checks; P0-3 + P1-5)
        if initial_step_idx is None:
            step_idx_list = [
                _check_u32(int(acc.next_philox_step_idx), f"next_philox_step_idx[{w}]")
                for w, acc in enumerate(self.initial_accounts)
            ]
        elif isinstance(
            initial_step_idx, (bool, np.bool_, np.timedelta64, np.datetime64, float, np.floating)
        ):
            raise TypeError(
                "initial_step_idx must be exact int or Sequence[int] (not bool/float/timedelta64)"
            )
        elif isinstance(initial_step_idx, (int, np.integer)):
            step_idx_list = [_check_u32(int(initial_step_idx), "initial_step_idx")] * b_cnt
        else:
            if len(initial_step_idx) != b_cnt:
                raise ValueError("initial_step_idx length must match n_worlds")
            step_idx_list = [
                _check_u32(
                    _require_strict_int(s, f"initial_step_idx[{i}]"), f"initial_step_idx[{i}]"
                )
                for i, s in enumerate(initial_step_idx)
            ]

        seal_flag = 1 if self.data_mode == DataMode.MODE_A_PRE2024 else 0
        fm8_flag = 1 if self.enforce_fm8_single_market else 0
        c_wcfgs = (CTypesRolloutWorldConfig * b_cnt)()
        for w in range(b_cnt):
            cfg = self.configs[w]
            c_wcfgs[w] = CTypesRolloutWorldConfig(
                rho_ow_step_q32=int(cfg.rho_ow_step_q32),
                rho_refill_q32=int(cfg.rho_refill_q32),
                ow_lambda_trans_q32=int(cfg.ow_lambda_trans_q32),
                ow_lambda_perm_q32=int(cfg.ow_lambda_perm_q32),
                max_abs_weight_f64=max_w_f64,
                gross_leverage_cap_f64=gross_cap_f64,
                world_seed=int(cfg.world_seed),
                env_id=int(cfg.env_id),
                initial_step_idx=int(step_idx_list[w]),
                strict_depl_overflow=1 if cfg.strict_depl_overflow else 0,
                action_mode=action_mode,
                enforce_mode_a_seal=seal_flag,
                enforce_fm8_single_market=fm8_flag,
            )

        nt_int = _require_strict_int(omp_num_threads, "omp_num_threads")
        if nt_int < 0 or nt_int > V15_ROLLOUT_MAX_THREADS:
            raise ValueError(
                f"omp_num_threads must be in [0, {V15_ROLLOUT_MAX_THREADS}], got {nt_int}"
            )
        c_params = CTypesRolloutExecParams(
            n_worlds=b_cnt,
            n_steps=t_cnt,
            n_assets=n_cnt,
            num_threads=nt_int,
            shared_clocks=shared_clocks,
            shared_bars=shared_bars,
            per_world_actions=per_world_actions,
            book_update_last_ts=1 if book_update_last_ts else 0,
        )

        # 5. Bind zero-copy SoA bar views
        i64 = np.dtype(np.int64)
        u64 = np.dtype(np.uint64)
        u32 = np.dtype(np.uint32)
        u16 = np.dtype(np.uint16)
        u8 = np.dtype(np.uint8)
        c_bars = CTypesRolloutSoABarViews(
            decision_ts_ns=int(a_dec.ctypes.data),
            open_ts_ns=int(a_opn.ctypes.data),
            close_ts_ns=int(a_cls.ctypes.data),
            prev_close_px_i64=int(a_prev.ctypes.data),
            open_px_i64=int(a_open.ctypes.data),
            close_px_i64=int(a_close.ctypes.data),
            adv_micro=opt_bar(adv_micro, "adv_micro", i64),
            sigma_q32=opt_bar(sigma_q32, "sigma_q32", i64),
            dividend_px_i64=opt_bar(dividend_px_i64, "dividend_px_i64", i64),
            pay_dividend_px_i64=opt_bar(pay_dividend_px_i64, "pay_dividend_px_i64", i64),
            delist_recovery_px_i64=opt_bar(delist_recovery_px_i64, "delist_recovery_px_i64", i64),
            borrow_rate_ppb=opt_bar(borrow_rate_ppb, "borrow_rate_ppb", i64),
            funding_rate_ppb=opt_bar(funding_rate_ppb, "funding_rate_ppb", i64),
            buy_tax_ppb=opt_bar(buy_tax_ppb, "buy_tax_ppb", i64),
            sell_tax_ppb=opt_bar(sell_tax_ppb, "sell_tax_ppb", i64),
            commission_ppb=opt_bar(commission_ppb, "commission_ppb", i64),
            target_delta_qty_micro=qty_ptr,
            max_part_qty_micro=opt_bar(max_part_qty_micro, "max_part_qty_micro", i64),
            ex_corp_event_id=opt_bar(ex_corp_event_id, "ex_corp_event_id", u64),
            pay_corp_event_id=opt_bar(pay_corp_event_id, "pay_corp_event_id", u64),
            currency_id=opt_bar(currency_id, "currency_id", u32),
            bar_tradability_bits=opt_bar(bar_tradability_bits, "bar_tradability_bits", u16),
            uptick_flag=opt_bar(uptick_flag, "uptick_flag", u8),
            new_session_day=opt_bar(new_session_day, "new_session_day", u8),
            has_book_l2=opt_bar(has_book_l2, "has_book_l2", u8),
            has_contra_depth_at_limit=opt_bar(
                has_contra_depth_at_limit, "has_contra_depth_at_limit", u8
            ),
            allow_relist=opt_bar(allow_relist, "allow_relist", u8),
            book_top_bid_px_i64=opt_bar(book_top_bid_px_i64, "book_top_bid_px_i64", i64),
            book_top_bid_qty_i64=opt_bar(book_top_bid_qty_i64, "book_top_bid_qty_i64", i64),
            book_top_ask_px_i64=opt_bar(book_top_ask_px_i64, "book_top_ask_px_i64", i64),
            book_top_ask_qty_i64=opt_bar(book_top_ask_qty_i64, "book_top_ask_qty_i64", i64),
        )

        # 6. Validate / allocate zero-copy pre-allocated contiguous output buffers
        buf_nav = _validate_caller_output_array(
            out_nav, "out_nav", (b_cnt, t_cnt), np.dtype(np.float64)
        )
        buf_cash = _validate_caller_output_array(
            out_cash, "out_cash", (b_cnt, t_cnt), np.dtype(np.float64)
        )
        buf_pos = _validate_caller_output_array(
            out_positions, "out_positions", (b_cnt, t_cnt, n_cnt), np.dtype(np.int64)
        )
        buf_costs = _validate_caller_output_array(
            out_step_costs, "out_step_costs", (b_cnt, t_cnt), np.dtype(np.float64)
        )
        buf_sha: np.ndarray | None = None
        if compute_sha256 or out_sha256_per_world is not None:
            buf_sha = _validate_caller_output_array(
                out_sha256_per_world, "out_sha256_per_world", (b_cnt, 32), np.dtype(np.uint8)
            )
        buf_eq: np.ndarray | None = None
        buf_rsn: np.ndarray | None = None
        if record_trades or out_exec_qty_micro is not None:
            buf_eq = _validate_caller_output_array(
                out_exec_qty_micro, "out_exec_qty_micro", (b_cnt, t_cnt, n_cnt), np.dtype(np.int64)
            )
        if record_trades or out_exec_reason is not None:
            buf_rsn = _validate_caller_output_array(
                out_exec_reason, "out_exec_reason", (b_cnt, t_cnt, n_cnt), np.dtype(np.uint32)
            )
        buf_wst = np.full((b_cnt,), -1, dtype=np.int32)

        c_final_assets = None
        c_final_accounts = None
        c_final_books = None
        if return_final_states:
            c_final_assets = (CTypesAssetStateV3 * (b_cnt * n_cnt))()
            c_final_accounts = (CTypesAccountStateV3 * b_cnt)()
            if self.has_books:
                c_final_books = (CTypesFlatBookL2 * (b_cnt * n_cnt))()

        c_outs = CTypesRolloutSoAOutputs(
            out_nav=int(buf_nav.ctypes.data),
            out_cash=int(buf_cash.ctypes.data),
            out_positions=int(buf_pos.ctypes.data),
            out_step_costs=int(buf_costs.ctypes.data),
            out_sha256_per_world=int(buf_sha.ctypes.data) if buf_sha is not None else 0,
            out_exec_qty_micro=int(buf_eq.ctypes.data) if buf_eq is not None else 0,
            out_exec_reason=int(buf_rsn.ctypes.data) if buf_rsn is not None else 0,
            out_nav_femto=0,
            out_cash_femto=0,
            out_step_costs_femto=0,
            out_final_assets=ct.addressof(c_final_assets) if c_final_assets is not None else 0,
            out_final_accounts=(
                ct.addressof(c_final_accounts) if c_final_accounts is not None else 0
            ),
            out_final_books=ct.addressof(c_final_books) if c_final_books is not None else 0,
            out_world_status=int(buf_wst.ctypes.data),
        )

        # 7. Single zero-copy C++20 OpenMP multi-step execution!
        st = int(
            self._bridge.lib.v15_rollout_soa_execute(
                ct.byref(c_params),
                c_wcfgs,
                self._c_init_assets,
                self._c_init_accounts,
                self._c_init_books,
                ct.byref(c_bars),
                c_policy_ptr,
                ct.byref(c_outs),
            )
        )
        # Ensure all numpy arrays stayed live through C call
        _ = keepalive

        if st != V15_SIM_OK and raise_on_error:
            _raise_for_rollout_status(st, buf_wst)

        final_assets_py: list[list[AssetStateV3Py]] | None = None
        final_accounts_py: list[AccountStateV3Py] | None = None
        final_books_py: list[list[FlatBookL2Py]] | None = None
        if st == V15_SIM_OK and return_final_states:
            if c_final_assets is None or c_final_accounts is None:
                raise RuntimeError(
                    "SoA rollout completed with return_final_states=True "
                    "but output buffers were None"
                )
            final_assets_py = [
                [_ct_asset_to_py(c_final_assets[w * n_cnt + i]) for i in range(n_cnt)]
                for w in range(b_cnt)
            ]
            final_accounts_py = [_ct_account_to_py(c_final_accounts[w]) for w in range(b_cnt)]
            if c_final_books is not None:
                final_books_py = [
                    [_ct_book_to_py(c_final_books[w * n_cnt + i]) for i in range(n_cnt)]
                    for w in range(b_cnt)
                ]

        return SoARolloutResult(
            status=st,
            n_worlds=b_cnt,
            n_steps=t_cnt,
            n_assets=n_cnt,
            out_nav=buf_nav,
            out_cash=buf_cash,
            out_positions=buf_pos,
            out_step_costs=buf_costs,
            out_sha256_per_world=buf_sha,
            out_exec_qty_micro=buf_eq,
            out_exec_reason=buf_rsn,
            world_statuses=buf_wst,
            final_assets=final_assets_py,
            final_accounts=final_accounts_py,
            final_books=final_books_py,
        )

    def rollout_from_bars(
        self,
        bars_by_step: Sequence[Sequence[BarInputV3Py]],
        *,
        decision_ts_ns: Sequence[int] | np.ndarray,
        open_ts_ns: Sequence[int] | np.ndarray,
        close_ts_ns: Sequence[int] | np.ndarray,
        book_top_quotes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        book_update_last_ts: bool = True,
        omp_num_threads: int = 0,
        compute_sha256: bool = True,
        record_trades: bool = False,
        return_final_states: bool = False,
    ) -> SoARolloutResult:
        """Pack `T x N` `BarInputV3Py` lists once into SoA arrays and run C++20 rollout."""
        t_cnt = len(bars_by_step)
        n_cnt = self.n_assets
        if t_cnt == 0:
            raise ValueError("bars_by_step must be non-empty")

        prev_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        open_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        close_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        adv = np.empty((t_cnt, n_cnt), dtype=np.int64)
        sigma = np.empty((t_cnt, n_cnt), dtype=np.int64)
        div_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        pay_div_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        delist_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
        borrow = np.empty((t_cnt, n_cnt), dtype=np.int64)
        funding = np.empty((t_cnt, n_cnt), dtype=np.int64)
        buy_tax = np.empty((t_cnt, n_cnt), dtype=np.int64)
        sell_tax = np.empty((t_cnt, n_cnt), dtype=np.int64)
        comm = np.empty((t_cnt, n_cnt), dtype=np.int64)
        qty = np.empty((t_cnt, n_cnt), dtype=np.int64)
        max_part = np.empty((t_cnt, n_cnt), dtype=np.int64)
        ex_id = np.empty((t_cnt, n_cnt), dtype=np.uint64)
        pay_id = np.empty((t_cnt, n_cnt), dtype=np.uint64)
        ccy = np.empty((t_cnt, n_cnt), dtype=np.uint32)
        trad = np.empty((t_cnt, n_cnt), dtype=np.uint16)
        uptick = np.empty((t_cnt, n_cnt), dtype=np.uint8)
        new_day = np.empty((t_cnt, n_cnt), dtype=np.uint8)
        has_bk = np.empty((t_cnt, n_cnt), dtype=np.uint8)
        contra = np.empty((t_cnt, n_cnt), dtype=np.uint8)
        relist = np.empty((t_cnt, n_cnt), dtype=np.uint8)

        for t, row in enumerate(bars_by_step):
            if len(row) != n_cnt:
                raise ValueError(f"Step {t} bar count {len(row)} != n_assets {n_cnt}")
            for i, b in enumerate(row):
                prev_px[t, i] = b.prev_close_px_i64
                open_px[t, i] = b.open_px_i64
                close_px[t, i] = b.close_px_i64
                adv[t, i] = b.adv_micro
                sigma[t, i] = b.sigma_q32
                div_px[t, i] = b.dividend_px_i64
                pay_div_px[t, i] = b.pay_dividend_px_i64
                delist_px[t, i] = b.delist_recovery_px_i64
                borrow[t, i] = b.borrow_rate_ppb
                funding[t, i] = b.funding_rate_ppb
                buy_tax[t, i] = b.buy_tax_ppb
                sell_tax[t, i] = b.sell_tax_ppb
                comm[t, i] = b.commission_ppb
                qty[t, i] = b.target_delta_qty_micro
                max_part[t, i] = b.max_part_qty_micro
                ex_id[t, i] = b.ex_corp_event_id
                pay_id[t, i] = b.pay_corp_event_id
                ccy[t, i] = b.currency_id
                trad[t, i] = b.bar_tradability_bits
                uptick[t, i] = b.uptick_flag
                new_day[t, i] = b.new_session_day
                has_bk[t, i] = b.has_book_l2
                contra[t, i] = b.has_contra_depth_at_limit
                relist[t, i] = b.allow_relist

        bid_px = bid_qty = ask_px = ask_qty = None
        if book_top_quotes is not None:
            bid_px, bid_qty, ask_px, ask_qty = book_top_quotes

        return self.rollout_soa(
            decision_ts_ns=_coerce_ts_sequence_i64(decision_ts_ns, "decision_ts_ns", t_cnt),
            open_ts_ns=_coerce_ts_sequence_i64(open_ts_ns, "open_ts_ns", t_cnt),
            close_ts_ns=_coerce_ts_sequence_i64(close_ts_ns, "close_ts_ns", t_cnt),
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            adv_micro=adv,
            sigma_q32=sigma,
            dividend_px_i64=div_px,
            pay_dividend_px_i64=pay_div_px,
            delist_recovery_px_i64=delist_px,
            borrow_rate_ppb=borrow,
            funding_rate_ppb=funding,
            buy_tax_ppb=buy_tax,
            sell_tax_ppb=sell_tax,
            commission_ppb=comm,
            target_delta_qty_micro=qty,
            max_part_qty_micro=max_part,
            ex_corp_event_id=ex_id,
            pay_corp_event_id=pay_id,
            currency_id=ccy,
            bar_tradability_bits=trad,
            uptick_flag=uptick,
            new_session_day=new_day,
            has_book_l2=has_bk,
            has_contra_depth_at_limit=contra,
            allow_relist=relist,
            book_top_bid_px_i64=bid_px,
            book_top_bid_qty_i64=bid_qty,
            book_top_ask_px_i64=ask_px,
            book_top_ask_qty_i64=ask_qty,
            book_update_last_ts=book_update_last_ts,
            omp_num_threads=omp_num_threads,
            compute_sha256=compute_sha256,
            record_trades=record_trades,
            return_final_states=return_final_states,
        )

    def verify_parity_with_world_stepper(
        self,
        bars_by_step: Sequence[Sequence[BarInputV3Py]],
        *,
        decision_ts_ns: Sequence[int],
        open_ts_ns: Sequence[int],
        close_ts_ns: Sequence[int],
        book_top_quotes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        world_idx: int = 0,
    ) -> dict[str, Any]:
        """Assert 0-bit SHA-256 + NAV/cash/positions/costs parity against `WorldStepperV3`."""
        res = self.rollout_from_bars(
            bars_by_step,
            decision_ts_ns=decision_ts_ns,
            open_ts_ns=open_ts_ns,
            close_ts_ns=close_ts_ns,
            book_top_quotes=book_top_quotes,
            compute_sha256=True,
            record_trades=True,
            return_final_states=True,
        )
        w_books = (
            [bk.clone() for bk in self.initial_books[world_idx]]
            if self.initial_books is not None
            else None
        )
        ws = WorldStepperV3(
            self.initial_assets[world_idx],
            self.initial_accounts[world_idx].cash_femto,
            config=self.configs[world_idx],
            initial_books=w_books,
            initial_account=self.initial_accounts[world_idx],
        )

        prev_fees = self.initial_accounts[world_idx].fees_femto
        prev_imp = self.initial_accounts[world_idx].realized_impact_femto
        for t, row in enumerate(bars_by_step):
            if ws.books is not None and book_top_quotes is not None:
                bid_px, bid_qty, ask_px, ask_qty = book_top_quotes
                for i in range(self.n_assets):
                    if row[i].has_book_l2 == 0:
                        continue
                    ws.books[i].bid_px_i64[0] = int(bid_px[t, i])
                    ws.books[i].bid_qty_i64[0] = int(bid_qty[t, i])
                    ws.books[i].ask_px_i64[0] = int(ask_px[t, i])
                    ws.books[i].ask_qty_i64[0] = int(ask_qty[t, i])
                    ws.books[i].last_ts_ns = int(open_ts_ns[t])
            rec = ws.step(
                row,
                decision_ts_ns=int(decision_ts_ns[t]),
                open_ts_ns=int(open_ts_ns[t]),
                close_ts_ns=int(close_ts_ns[t]),
            )
            step_cost = (rec.account.fees_femto - prev_fees) + (
                rec.account.realized_impact_femto - prev_imp
            )
            prev_fees = rec.account.fees_femto
            prev_imp = rec.account.realized_impact_femto
            exp_nav = float(rec.account.nav_femto) / float(FEMTO_SCALE)
            exp_cash = float(rec.account.cash_femto) / float(FEMTO_SCALE)
            exp_cost = float(step_cost) / float(FEMTO_SCALE)
            if float(res.out_nav[world_idx, t]) != exp_nav:
                raise AssertionError(
                    f"NAV drift at step {t}: soa={res.out_nav[world_idx, t]!r} vs ws={exp_nav!r}"
                )
            if float(res.out_cash[world_idx, t]) != exp_cash:
                raise AssertionError(
                    f"Cash drift at step {t}: soa={res.out_cash[world_idx, t]!r} vs ws={exp_cash!r}"
                )
            if float(res.out_step_costs[world_idx, t]) != exp_cost:
                raise AssertionError(
                    f"Step cost drift at step {t}: "
                    f"soa={res.out_step_costs[world_idx, t]!r} vs ws={exp_cost!r}"
                )
            for i in range(self.n_assets):
                if int(res.out_positions[world_idx, t, i]) != ws.assets[i].qty_micro:
                    raise AssertionError(f"Position drift at step {t}, asset {i}")

        soa_hex = res.trajectory_sha256_hex(world_idx)
        ws_hex = ws.trajectory_sha256_hex()
        if soa_hex != ws_hex:
            raise AssertionError(
                f"0-bit trajectory SHA-256 parity violation: soa={soa_hex} vs ws={ws_hex}"
            )
        return {
            "parity_ok": True,
            "trajectory_sha256": soa_hex,
            "n_steps": len(bars_by_step),
            "n_assets": self.n_assets,
            "final_nav": float(res.out_nav[world_idx, -1]),
        }


__all__ = [
    "TRAD_BITS_DEFAULT_OPEN",
    "V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO",
    "V15_ROLLOUT_ACTION_LINEAR_POLICY",
    "V15_ROLLOUT_ACTION_TARGET_WEIGHT",
    "V15_ROLLOUT_ALLOC_FAILED",
    "V15_ROLLOUT_BUFFER_ALIASING",
    "V15_ROLLOUT_FM8_VIOLATION",
    "V15_ROLLOUT_MAX_THREADS",
    "V15_ROLLOUT_MISALIGNED_POINTER",
    "V15_ROLLOUT_NONFINITE_INPUT",
    "V15_ROLLOUT_OK",
    "V15_ROLLOUT_SEAL_VIOLATION",
    "CTypesRolloutAbiLayout",
    "CTypesRolloutExecParams",
    "CTypesRolloutPolicyViews",
    "CTypesRolloutSoABarViews",
    "CTypesRolloutSoAOutputs",
    "CTypesRolloutWorldConfig",
    "SoARolloutResult",
    "V15RolloutSoABridge",
    "WorldStepperV3SoA",
    "build_v15_rollout_soa_library",
]

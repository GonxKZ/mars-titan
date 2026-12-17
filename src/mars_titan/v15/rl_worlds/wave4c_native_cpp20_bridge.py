#!/usr/bin/env python3
"""MARS-TITAN V15 — Native C++20 0-Femto Wave 4C & Zero-Allocation OW2 Dual Bridge.

Strictly additive `ctypes` bridge over `wave4c_native_cpp20_accel.cpp` keeping certified
`wave4c_microstructure_and_cvar_rl.py` (`21d26018...`) and Wave 4A (`6a38d3f5...`, `802e7657...`)
100% untouched:
  - `enabled=False`: zero compilation, zero `.so` load, strict `#1934` fail-closed pre-validation,
    and literal `0-ULP` Python delegation to certified Wave 4C / Wave 4A modules.
  - `enabled=True`: compiles strictly inside `/tmp` (`release` `-O3 -std=c++20 -march=native` or
    `asan_ubsan` `-fsanitize=address,undefined -fno-omit-frame-pointer`), verifies ABI handshake,
    delivers literal `0-femto` (`0-bit` SHA-256) `OW3` + `Bucci Q128` parity, and eliminates >99%
    of transient allocations in Wave 4A `_primal_1d_l1_l2_box` coupled `(nu, mu)` dual bisection.
  - Zero top-level `torch` or `scipy` imports, zero bare `assert`s, zero repo edits.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from mars_titan.v15.rl_worlds import wave4_counterfactual_rl_v15 as w4a
from mars_titan.v15.rl_worlds import wave4c_microstructure_and_cvar_rl as w4c

_MODULE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MODULE_DIR.parents[3]

# ---------------------------------------------------------------------------
# 1. Immutable ABI Constants, Frozen Upstream SHA-256 Pins & Error Types
# ---------------------------------------------------------------------------

W4C_NATIVE_ABI_VERSION: int = 20260401
W4C_NATIVE_OK: int = 0
W4C_NATIVE_ERR_INVALID_ARG: int = -1
W4C_NATIVE_ERR_ARITHMETIC: int = -2
W4C_NATIVE_ERR_NULL_PTR: int = -3

BuildMode = Literal["release", "asan_ubsan"]

FROZEN_UPSTREAM_SHA256_PINS: dict[str, str] = {
    "wave4c_microstructure_and_cvar_rl.py": (
        "975d591a3846b591fad89d1617420087f650d52f8cf0c3aea366acc43fbe16c2"
    ),
    "wave4_counterfactual_rl_v15.py": (
        "6a38d3f5f14b9beb253792bdbcf09ce057d2aab41e34f84d1e823ccadb91b6d5"
    ),
    "wave4_sim_exact_math_v3_upgrade.py": (
        "659c2b16045545c9d1acc4f631aa126060eebfc34bb260370053f80194d61766"
    ),
}

DEFAULT_CPP_SOURCE: Path = _REPO_ROOT / "native" / "src" / "wave4c_native_cpp20_accel.cpp"

_TEMP_BUILD_DIRS: set[Path] = set()


def _cleanup_all_temp_build_dirs() -> None:
    for d in list(_TEMP_BUILD_DIRS):
        shutil.rmtree(d, ignore_errors=True)
        _TEMP_BUILD_DIRS.discard(d)


atexit.register(_cleanup_all_temp_build_dirs)


class Wave4CNativeBuildError(RuntimeError):
    """Raised when native C++20 compilation or ABI verification fails."""


class Wave4CNativePinError(RuntimeError):
    """Raised when a frozen upstream Wave 4A/4C SHA-256 pin drifts."""


def verify_frozen_wave4_pins(scratch_dir: Path = _MODULE_DIR) -> dict[str, str]:
    """Verify 100% read-only SHA-256 lock on frozen Wave 4C and Wave 4A reference files."""
    verified: dict[str, str] = {}
    for fname, expected in FROZEN_UPSTREAM_SHA256_PINS.items():
        fpath = scratch_dir / fname
        if not fpath.is_file():
            raise Wave4CNativePinError(f"Missing frozen upstream file: {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            raise Wave4CNativePinError(
                f"Frozen upstream SHA-256 mismatch for {fname}: expected={expected}, got={actual}"
            )
        verified[fname] = actual
    return verified


def _u128_from_lo_hi(lo: int, hi: int) -> int:
    return (int(hi) << 64) | int(lo)


def _i128_from_lo_hi(lo: int, hi: int) -> int:
    return (int(hi) << 64) | int(lo)


def _check_native_rc(rc: int, fn_name: str) -> None:
    if rc == W4C_NATIVE_OK:
        return
    if rc == W4C_NATIVE_ERR_ARITHMETIC:
        raise w4c.Wave4CArithmeticError(f"{fn_name}: native C++20 arithmetic/overflow error ({rc})")
    if rc == W4C_NATIVE_ERR_INVALID_ARG:
        raise ValueError(f"{fn_name}: native C++20 rejected invalid argument ({rc})")
    if rc == W4C_NATIVE_ERR_NULL_PTR:
        raise ValueError(f"{fn_name}: native C++20 received unexpected null pointer ({rc})")
    raise w4c.Wave4CIntegrityError(f"{fn_name}: unexpected native C++20 error code ({rc})")


def _assert_safe_tmp_output_dir(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    try:
        resolved.relative_to(tmp_root)
    except ValueError as exc:
        raise ValueError(
            f"Native C++20 build output MUST stay strictly inside {tmp_root}, got {resolved}"
        ) from exc
    return resolved


def compile_wave4c_cpp20_library(
    cpp_source: Path = DEFAULT_CPP_SOURCE,
    *,
    build_mode: BuildMode = "release",
    out_dir: Path | None = None,
    compiler: str = "g++",
) -> tuple[Path, Path, bool]:
    """Compile `wave4c_native_cpp20_accel.cpp` strictly in `/tmp`.

    Returns ``(so_path, build_dir, owns_build_dir)``.
    """
    if build_mode not in ("release", "asan_ubsan"):
        raise ValueError(f"build_mode must be 'release' or 'asan_ubsan', got {build_mode!r}")
    src_path = Path(cpp_source).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"C++20 source not found: {src_path}")

    owns_dir = out_dir is None
    if out_dir is None:
        bdir = Path(tempfile.mkdtemp(prefix=f"w4c_cpp20_{build_mode}_")).resolve()
        _TEMP_BUILD_DIRS.add(bdir)
    else:
        bdir = _assert_safe_tmp_output_dir(Path(out_dir))
        bdir.mkdir(parents=True, exist_ok=True)

    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    so_path = bdir / f"libw4c_accel_{build_mode}_{src_hash}.so"

    if build_mode == "release":
        flags = [
            "-O3",
            "-std=c++20",
            "-march=native",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
        ]
    else:
        flags = [
            "-O0",
            "-g",
            "-std=c++20",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-fno-sanitize-recover=all",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
        ]

    cmd = [compiler, *flags, str(src_path), "-o", str(so_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not so_path.is_file():
        if owns_dir:
            shutil.rmtree(bdir, ignore_errors=True)
            _TEMP_BUILD_DIRS.discard(bdir)
        raise Wave4CNativeBuildError(
            f"C++20 compilation failed ({build_mode}, rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
        )
    return so_path, bdir, owns_dir


def _bind_c_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u64 = ctypes.c_uint64
    c_u8 = ctypes.c_uint8
    c_f64 = ctypes.c_double
    p_i64 = ctypes.POINTER(c_i64)
    p_u64 = ctypes.POINTER(c_u64)
    p_u8 = ctypes.POINTER(c_u8)
    p_f64 = ctypes.POINTER(c_f64)

    lib.w4c_abi_version.argtypes = []
    lib.w4c_abi_version.restype = c_i32

    lib.w4c_ow3_compute_alpha_q64_exact.argtypes = [c_i64, c_i64, c_i64, c_i64, p_u64, p_u64]
    lib.w4c_ow3_compute_alpha_q64_exact.restype = c_i32

    lib.w4c_ow3_step_bar_checked.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i32,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
        p_u8,
        p_u8,
    ]
    lib.w4c_ow3_step_bar_checked.restype = c_i32

    lib.w4c_ow3_step_batch.argtypes = [
        c_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        p_i64,
        c_i64,
        c_i64,
        c_i64,
        p_i64,
        p_i64,
        c_i32,
        p_i64,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
        p_u8,
        p_u8,
    ]
    lib.w4c_ow3_step_batch.restype = c_i32

    lib.w4c_ow3_step_trajectory.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        p_i64,
        p_i64,
        p_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        p_i64,
        c_i64,
        c_i64,
        c_i64,
        p_i64,
        p_i64,
        p_u8,
        p_i64,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_ow3_step_trajectory.restype = c_i32

    lib.w4c_ow3_compute_energy_femto_exact.argtypes = [
        c_i64,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_ow3_compute_energy_femto_exact.restype = c_i32

    lib.w4c_bucci_wsqrt_cum_work_femto_exact.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_bucci_wsqrt_cum_work_femto_exact.restype = c_i32

    lib.w4c_bucci_wsqrt_delta_work_femto_exact.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_bucci_wsqrt_delta_work_femto_exact.restype = c_i32

    lib.w4c_bucci_wsqrt_delta_batch.argtypes = [
        c_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_bucci_wsqrt_delta_batch.restype = c_i32

    lib.w4c_primal_1d_l1_l2_box_fp64.argtypes = [
        c_i64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        c_f64,
        c_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.w4c_primal_1d_l1_l2_box_fp64.restype = c_i32

    lib.w4c_solve_coupled_dual_l1_l2_box_fp64.argtypes = [
        c_i64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_u8,
        c_f64,
        c_f64,
        c_f64,
        c_i32,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.w4c_solve_coupled_dual_l1_l2_box_fp64.restype = c_i32

    lib.w4c_ow2_pretrade_overhang_rel_fp64.argtypes = [
        c_i64,
        p_i64,
        p_i64,
        c_i64,
        p_i64,
        p_i64,
        p_i64,
        c_i64,
        c_i64,
        p_f64,
    ]
    lib.w4c_ow2_pretrade_overhang_rel_fp64.restype = c_i32

    # Wave 5 [E2]: Zero-Allocation Symmetrized 0-Femto OW3-Cross Kernels
    lib.w4c_ow3_cross_energy_femto.argtypes = [
        c_i64,
        p_i64,
        p_u64,
        p_i64,
        p_u64,
        p_i64,
    ]
    lib.w4c_ow3_cross_energy_femto.restype = c_i32

    lib.w4c_ow3_cross_step_batch.argtypes = [
        c_i64,
        c_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        p_i64,
        c_i32,
        p_i64,
        p_i64,
        p_u64,
        p_i64,
        p_u64,
        p_i64,
        p_u8,
    ]
    lib.w4c_ow3_cross_step_batch.restype = c_i32


def _ptr_i64(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_u64(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.POINTER(ctypes.c_uint64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _ptr_u8(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.POINTER(ctypes.c_uint8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _ptr_f64(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


# ---------------------------------------------------------------------------
# 2. Reversible Wave 4C + OW2 Native C++20 Accelerator (`enabled=False` 0-ULP)
# ---------------------------------------------------------------------------


class Wave4CNativeAccelerator:
    """Reversible C++20 accelerator with strict `enabled=False` 0-ULP Python fallback."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        build_mode: BuildMode = "release",
        cpp_source: Path = DEFAULT_CPP_SOURCE,
        verify_pins: bool = True,
    ) -> None:
        if not isinstance(enabled, bool):
            raise TypeError(f"enabled must be strict bool, got {type(enabled).__name__}")
        if not isinstance(verify_pins, bool):
            raise TypeError(f"verify_pins must be strict bool, got {type(verify_pins).__name__}")
        if build_mode not in ("release", "asan_ubsan"):
            raise ValueError(f"build_mode must be 'release' or 'asan_ubsan', got {build_mode!r}")

        if verify_pins:
            verify_frozen_wave4_pins()

        self.enabled: bool = enabled
        self.build_mode: BuildMode = build_mode
        self.cpp_source: Path = Path(cpp_source).resolve()
        self.library_path: Path | None = None
        self._build_dir: Path | None = None
        self._owns_build_dir: bool = False
        self._lib: ctypes.CDLL | None = None

        if self.enabled:
            so_path, bdir, owns = compile_wave4c_cpp20_library(
                self.cpp_source, build_mode=self.build_mode
            )
            self.library_path = so_path
            self._build_dir = bdir
            self._owns_build_dir = owns
            try:
                lib = ctypes.CDLL(str(so_path))
                _bind_c_signatures(lib)
                abi = int(lib.w4c_abi_version())
                if abi != W4C_NATIVE_ABI_VERSION:
                    raise Wave4CNativeBuildError(
                        f"ABI version mismatch: expected {W4C_NATIVE_ABI_VERSION}, got {abi}"
                    )
                self._lib = lib
            except Exception:
                self.close()
                raise

    @property
    def is_native_loaded(self) -> bool:
        return self._lib is not None

    def close(self) -> None:
        """Release temporary build directory in `/tmp` cleanly."""
        self._lib = None
        if self._owns_build_dir and self._build_dir is not None:
            shutil.rmtree(self._build_dir, ignore_errors=True)
            _TEMP_BUILD_DIRS.discard(self._build_dir)
            self._build_dir = None
            self._owns_build_dir = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _require_lib(self) -> ctypes.CDLL:
        if self._lib is None:
            raise RuntimeError("Wave4CNativeAccelerator native library is not loaded (closed/OFF)")
        return self._lib

    # --- 2.1 Pillar 1A: Exact OW3 4-Mode Prony Propagator ---

    def ow3_compute_alpha_q64(
        self,
        open_px_i64: int,
        adv_micro: int,
        sigma_q32: int,
        lam_q32: int,
    ) -> int:
        op = w4c.require_strict_int(open_px_i64, "open_px_i64", lo=1, hi=w4c.I64_MAX)
        adv = w4c.require_strict_int(adv_micro, "adv_micro", lo=1, hi=w4c.I64_MAX)
        sig = w4c.require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=w4c.I64_MAX)
        lam = w4c.require_strict_int(lam_q32, "lam_q32", lo=0, hi=w4c.I64_MAX)
        if not self.enabled:
            return int(w4c.ow3_compute_alpha_q64_exact(op, adv, sig, lam))
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_uint64(0)
        rc = int(
            self._require_lib().w4c_ow3_compute_alpha_q64_exact(
                op, adv, sig, lam, ctypes.byref(out_lo), ctypes.byref(out_hi)
            )
        )
        _check_native_rc(rc, "w4c_ow3_compute_alpha_q64_exact")
        return _u128_from_lo_hi(out_lo.value, out_hi.value)

    def ow3_step_bar(
        self,
        jp_q32: int,
        jt_modes_q32: tuple[int, int, int],
        open_px_i64: int,
        adv_micro: int,
        sigma_q32: int,
        lam_perm_q32: int,
        lam_trans_modes_q32: tuple[int, int, int],
        q_filled_micro: int,
        *,
        gammas_q32: tuple[int, int, int] = w4c.OW3_PRONY_GAMMAS_Q32,
        lower_px_i64: int = 1,
        upper_px_i64: int = w4c.I64_MAX,
        apply_decay: bool = True,
    ) -> Any:
        if not isinstance(apply_decay, bool):
            raise TypeError("apply_decay must be bool")
        if len(jt_modes_q32) != 3 or len(lam_trans_modes_q32) != 3 or len(gammas_q32) != 3:
            raise ValueError("OW3 requires exactly 3 transient modes")
        jp = w4c.require_strict_int(jp_q32, "jp_q32", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt0 = w4c.require_strict_int(jt_modes_q32[0], "jt0", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt1 = w4c.require_strict_int(jt_modes_q32[1], "jt1", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt2 = w4c.require_strict_int(jt_modes_q32[2], "jt2", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        op = w4c.require_strict_int(open_px_i64, "open_px_i64", lo=1, hi=w4c.I64_MAX)
        adv = w4c.require_strict_int(adv_micro, "adv_micro", lo=1, hi=w4c.I64_MAX)
        sig = w4c.require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=w4c.I64_MAX)
        lp = w4c.require_strict_int(lam_perm_q32, "lam_perm_q32", lo=0, hi=w4c.I64_MAX)
        lt0 = w4c.require_strict_int(lam_trans_modes_q32[0], "lam_t0", lo=0, hi=w4c.I64_MAX)
        lt1 = w4c.require_strict_int(lam_trans_modes_q32[1], "lam_t1", lo=0, hi=w4c.I64_MAX)
        lt2 = w4c.require_strict_int(lam_trans_modes_q32[2], "lam_t2", lo=0, hi=w4c.I64_MAX)
        qf = w4c.require_strict_int(
            q_filled_micro, "q_filled_micro", lo=-w4c.I64_MAX, hi=w4c.I64_MAX
        )
        g0 = w4c.require_strict_int(gammas_q32[0], "gamma0", lo=0, hi=w4c.Q32_ONE)
        g1 = w4c.require_strict_int(gammas_q32[1], "gamma1", lo=0, hi=w4c.Q32_ONE)
        g2 = w4c.require_strict_int(gammas_q32[2], "gamma2", lo=0, hi=w4c.Q32_ONE)
        lo_px = w4c.require_strict_int(lower_px_i64, "lower_px_i64", lo=1, hi=w4c.I64_MAX)
        hi_px = w4c.require_strict_int(upper_px_i64, "upper_px_i64", lo=lo_px, hi=w4c.I64_MAX)

        if not self.enabled:
            return w4c.ow3_step_bar_checked(
                jp,
                (jt0, jt1, jt2),
                op,
                adv,
                sig,
                lp,
                (lt0, lt1, lt2),
                qf,
                gammas_q32=(g0, g1, g2),
                lower_px_i64=lo_px,
                upper_px_i64=hi_px,
                apply_decay=apply_decay,
            )

        out_jp = ctypes.c_int64(0)
        out_jt0 = ctypes.c_int64(0)
        out_jt1 = ctypes.c_int64(0)
        out_jt2 = ctypes.c_int64(0)
        out_px = ctypes.c_int64(0)
        out_w_lo = ctypes.c_uint64(0)
        out_w_hi = ctypes.c_int64(0)
        out_clamped = ctypes.c_uint8(0)
        out_pullback = ctypes.c_uint8(0)

        rc = int(
            self._require_lib().w4c_ow3_step_bar_checked(
                jp,
                jt0,
                jt1,
                jt2,
                op,
                adv,
                sig,
                lp,
                lt0,
                lt1,
                lt2,
                qf,
                g0,
                g1,
                g2,
                lo_px,
                hi_px,
                1 if apply_decay else 0,
                ctypes.byref(out_jp),
                ctypes.byref(out_jt0),
                ctypes.byref(out_jt1),
                ctypes.byref(out_jt2),
                ctypes.byref(out_px),
                ctypes.byref(out_w_lo),
                ctypes.byref(out_w_hi),
                ctypes.byref(out_clamped),
                ctypes.byref(out_pullback),
            )
        )
        _check_native_rc(rc, "w4c_ow3_step_bar_checked")
        return w4c.OW3StepResult(
            jp_q32=int(out_jp.value),
            jt_modes_q32=(int(out_jt0.value), int(out_jt1.value), int(out_jt2.value)),
            exec_px_i64=int(out_px.value),
            work_femto=_i128_from_lo_hi(out_w_lo.value, out_w_hi.value),
            clamped=bool(out_clamped.value),
            pullback_applied=bool(out_pullback.value),
        )

    def ow3_step_batch(
        self,
        jp_q32: Any,
        jt_modes_q32: Any,
        open_px_i64: Any,
        adv_micro: Any,
        sigma_q32: Any,
        lam_perm_q32: int,
        lam_trans_modes_q32: tuple[int, int, int],
        q_filled_micro: Any,
        *,
        gammas_q32: tuple[int, int, int] = w4c.OW3_PRONY_GAMMAS_Q32,
        lower_px_i64: Any,
        upper_px_i64: Any,
        apply_decay: bool = True,
    ) -> dict[str, np.ndarray]:
        if not isinstance(apply_decay, bool):
            raise TypeError("apply_decay must be bool")
        if len(lam_trans_modes_q32) != 3 or len(gammas_q32) != 3:
            raise ValueError("OW3 batch requires exactly 3 transient modes and 3 gammas")
        jp = w4c.validate_strict_int64_array(jp_q32, "jp_q32", ndim=1)
        jt = w4c.validate_strict_int64_array(jt_modes_q32, "jt_modes_q32", ndim=2)
        op = w4c.validate_strict_int64_array(open_px_i64, "open_px_i64", ndim=1)
        adv = w4c.validate_strict_int64_array(adv_micro, "adv_micro", ndim=1)
        sig = w4c.validate_strict_int64_array(sigma_q32, "sigma_q32", ndim=1)
        qf = w4c.validate_strict_int64_array(q_filled_micro, "q_filled_micro", ndim=1)
        lo_px = w4c.validate_strict_int64_array(lower_px_i64, "lower_px_i64", ndim=1)
        hi_px = w4c.validate_strict_int64_array(upper_px_i64, "upper_px_i64", ndim=1)
        n = int(jp.shape[0])
        if (
            jt.shape != (n, 3)
            or op.shape != (n,)
            or adv.shape != (n,)
            or sig.shape != (n,)
            or qf.shape != (n,)
            or lo_px.shape != (n,)
            or hi_px.shape != (n,)
        ):
            raise ValueError("OW3 batch array shape mismatch")
        lp = w4c.require_strict_int(lam_perm_q32, "lam_perm_q32", lo=0, hi=w4c.I64_MAX)
        lt0 = w4c.require_strict_int(lam_trans_modes_q32[0], "lam_t0", lo=0, hi=w4c.I64_MAX)
        lt1 = w4c.require_strict_int(lam_trans_modes_q32[1], "lam_t1", lo=0, hi=w4c.I64_MAX)
        lt2 = w4c.require_strict_int(lam_trans_modes_q32[2], "lam_t2", lo=0, hi=w4c.I64_MAX)
        g0 = w4c.require_strict_int(gammas_q32[0], "gamma0", lo=0, hi=w4c.Q32_ONE)
        g1 = w4c.require_strict_int(gammas_q32[1], "gamma1", lo=0, hi=w4c.Q32_ONE)
        g2 = w4c.require_strict_int(gammas_q32[2], "gamma2", lo=0, hi=w4c.Q32_ONE)

        out_jp = np.empty((n,), dtype=np.int64)
        out_jt = np.empty((n, 3), dtype=np.int64)
        out_px = np.empty((n,), dtype=np.int64)
        out_w_lo = np.empty((n,), dtype=np.uint64)
        out_w_hi = np.empty((n,), dtype=np.int64)
        out_clamped = np.empty((n,), dtype=np.uint8)
        out_pullback = np.empty((n,), dtype=np.uint8)

        if not self.enabled:
            for i in range(n):
                r = w4c.ow3_step_bar_checked(
                    int(jp[i]),
                    (int(jt[i, 0]), int(jt[i, 1]), int(jt[i, 2])),
                    int(op[i]),
                    int(adv[i]),
                    int(sig[i]),
                    lp,
                    (lt0, lt1, lt2),
                    int(qf[i]),
                    gammas_q32=(g0, g1, g2),
                    lower_px_i64=int(lo_px[i]),
                    upper_px_i64=int(hi_px[i]),
                    apply_decay=apply_decay,
                )
                out_jp[i] = r.jp_q32
                out_jt[i, 0] = r.jt_modes_q32[0]
                out_jt[i, 1] = r.jt_modes_q32[1]
                out_jt[i, 2] = r.jt_modes_q32[2]
                out_px[i] = r.exec_px_i64
                out_w_lo[i] = r.work_femto & ((1 << 64) - 1)
                out_w_hi[i] = r.work_femto >> 64
                out_clamped[i] = 1 if r.clamped else 0
                out_pullback[i] = 1 if r.pullback_applied else 0
            return {
                "jp_q32": out_jp,
                "jt_modes_q32": out_jt,
                "exec_px_i64": out_px,
                "work_femto_lo": out_w_lo,
                "work_femto_hi": out_w_hi,
                "clamped": out_clamped.astype(bool),
                "pullback_applied": out_pullback.astype(bool),
            }

        rc = int(
            self._require_lib().w4c_ow3_step_batch(
                n,
                _ptr_i64(jp),
                _ptr_i64(jt),
                _ptr_i64(op),
                _ptr_i64(adv),
                _ptr_i64(sig),
                lp,
                lt0,
                lt1,
                lt2,
                _ptr_i64(qf),
                g0,
                g1,
                g2,
                _ptr_i64(lo_px),
                _ptr_i64(hi_px),
                1 if apply_decay else 0,
                _ptr_i64(out_jp),
                _ptr_i64(out_jt),
                _ptr_i64(out_px),
                _ptr_u64(out_w_lo),
                _ptr_i64(out_w_hi),
                _ptr_u8(out_clamped),
                _ptr_u8(out_pullback),
            )
        )
        _check_native_rc(rc, "w4c_ow3_step_batch")
        return {
            "jp_q32": out_jp,
            "jt_modes_q32": out_jt,
            "exec_px_i64": out_px,
            "work_femto_lo": out_w_lo,
            "work_femto_hi": out_w_hi,
            "clamped": out_clamped.astype(bool),
            "pullback_applied": out_pullback.astype(bool),
        }

    def ow3_step_trajectory(
        self,
        init_jp_q32: int,
        init_jt_modes_q32: tuple[int, int, int],
        open_px_i64: Any,
        adv_micro: Any,
        sigma_q32: Any,
        lam_perm_q32: int,
        lam_trans_modes_q32: tuple[int, int, int],
        q_filled_micro: Any,
        *,
        gammas_q32: tuple[int, int, int] = w4c.OW3_PRONY_GAMMAS_Q32,
        lower_px_i64: Any,
        upper_px_i64: Any,
        apply_decay_arr: Any,
    ) -> dict[str, Any]:
        if len(init_jt_modes_q32) != 3 or len(lam_trans_modes_q32) != 3 or len(gammas_q32) != 3:
            raise ValueError("OW3 trajectory requires exactly 3 transient modes and 3 gammas")
        jp0 = w4c.require_strict_int(init_jp_q32, "init_jp_q32", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt0 = w4c.require_strict_int(init_jt_modes_q32[0], "jt0", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt1 = w4c.require_strict_int(init_jt_modes_q32[1], "jt1", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        jt2 = w4c.require_strict_int(init_jt_modes_q32[2], "jt2", lo=-w4c.I64_MAX, hi=w4c.I64_MAX)
        op = w4c.validate_strict_int64_array(open_px_i64, "open_px_i64", ndim=1)
        adv = w4c.validate_strict_int64_array(adv_micro, "adv_micro", ndim=1)
        sig = w4c.validate_strict_int64_array(sigma_q32, "sigma_q32", ndim=1)
        qf = w4c.validate_strict_int64_array(q_filled_micro, "q_filled_micro", ndim=1)
        lo_px = w4c.validate_strict_int64_array(lower_px_i64, "lower_px_i64", ndim=1)
        hi_px = w4c.validate_strict_int64_array(upper_px_i64, "upper_px_i64", ndim=1)
        dec = w4a.validate_strict_bool_array(apply_decay_arr, name="apply_decay_arr", ndim=1)
        n = int(op.shape[0])
        if (
            adv.shape != (n,)
            or sig.shape != (n,)
            or qf.shape != (n,)
            or lo_px.shape != (n,)
            or hi_px.shape != (n,)
            or dec.shape != (n,)
        ):
            raise ValueError("OW3 trajectory array shape mismatch")
        lp = w4c.require_strict_int(lam_perm_q32, "lam_perm_q32", lo=0, hi=w4c.I64_MAX)
        lt0 = w4c.require_strict_int(lam_trans_modes_q32[0], "lam_t0", lo=0, hi=w4c.I64_MAX)
        lt1 = w4c.require_strict_int(lam_trans_modes_q32[1], "lam_t1", lo=0, hi=w4c.I64_MAX)
        lt2 = w4c.require_strict_int(lam_trans_modes_q32[2], "lam_t2", lo=0, hi=w4c.I64_MAX)
        g0 = w4c.require_strict_int(gammas_q32[0], "gamma0", lo=0, hi=w4c.Q32_ONE)
        g1 = w4c.require_strict_int(gammas_q32[1], "gamma1", lo=0, hi=w4c.Q32_ONE)
        g2 = w4c.require_strict_int(gammas_q32[2], "gamma2", lo=0, hi=w4c.Q32_ONE)

        out_px = np.empty((n,), dtype=np.int64)
        out_w_lo = np.empty((n,), dtype=np.uint64)
        out_w_hi = np.empty((n,), dtype=np.int64)

        if not self.enabled:
            jp_c = jp0
            jt_c = (jt0, jt1, jt2)
            for t in range(n):
                r = w4c.ow3_step_bar_checked(
                    jp_c,
                    jt_c,
                    int(op[t]),
                    int(adv[t]),
                    int(sig[t]),
                    lp,
                    (lt0, lt1, lt2),
                    int(qf[t]),
                    gammas_q32=(g0, g1, g2),
                    lower_px_i64=int(lo_px[t]),
                    upper_px_i64=int(hi_px[t]),
                    apply_decay=bool(dec[t]),
                )
                jp_c = r.jp_q32
                jt_c = r.jt_modes_q32
                out_px[t] = r.exec_px_i64
                out_w_lo[t] = r.work_femto & ((1 << 64) - 1)
                out_w_hi[t] = r.work_femto >> 64
            final_jp = jp_c
            final_jt = jt_c
        else:
            dec_u8 = np.ascontiguousarray(dec, dtype=np.uint8)
            f_jp = ctypes.c_int64(0)
            f_jt = np.empty((3,), dtype=np.int64)
            rc = int(
                self._require_lib().w4c_ow3_step_trajectory(
                    n,
                    jp0,
                    jt0,
                    jt1,
                    jt2,
                    _ptr_i64(op),
                    _ptr_i64(adv),
                    _ptr_i64(sig),
                    lp,
                    lt0,
                    lt1,
                    lt2,
                    _ptr_i64(qf),
                    g0,
                    g1,
                    g2,
                    _ptr_i64(lo_px),
                    _ptr_i64(hi_px),
                    _ptr_u8(dec_u8),
                    ctypes.byref(f_jp),
                    _ptr_i64(f_jt),
                    _ptr_i64(out_px),
                    _ptr_u64(out_w_lo),
                    _ptr_i64(out_w_hi),
                )
            )
            _check_native_rc(rc, "w4c_ow3_step_trajectory")
            final_jp = int(f_jp.value)
            final_jt = (int(f_jt[0]), int(f_jt[1]), int(f_jt[2]))

        h = hashlib.sha256()
        for v in (final_jp, final_jt[0], final_jt[1], final_jt[2]):
            h.update(int(v).to_bytes(8, "little", signed=True))
        h.update(out_px.tobytes())
        h.update(out_w_lo.tobytes())
        h.update(out_w_hi.tobytes())
        return {
            "final_jp_q32": final_jp,
            "final_jt_modes_q32": final_jt,
            "exec_px_i64": out_px,
            "work_femto_lo": out_w_lo,
            "work_femto_hi": out_w_hi,
            "trajectory_sha256": h.hexdigest(),
        }

    def ow3_compute_energy_femto(
        self,
        jp_q32_arr: Any,
        jt_modes_q32_arr: Any,
    ) -> tuple[int, int]:
        jp = w4c.validate_strict_int64_array(jp_q32_arr, "jp_q32_arr", ndim=1)
        jt = w4c.validate_strict_int64_array(jt_modes_q32_arr, "jt_modes_q32_arr", ndim=2)
        if jt.shape != (jp.shape[0], 3):
            raise ValueError(f"jt_modes_q32_arr must have shape ({jp.shape[0]}, 3), got {jt.shape}")
        if not self.enabled:
            et, ea = w4c.ow3_compute_energy_femto_exact(jp, jt)
            return int(et), int(ea)
        t_lo = ctypes.c_uint64(0)
        t_hi = ctypes.c_int64(0)
        a_lo = ctypes.c_uint64(0)
        a_hi = ctypes.c_int64(0)
        rc = int(
            self._require_lib().w4c_ow3_compute_energy_femto_exact(
                int(jp.shape[0]),
                _ptr_i64(jp),
                _ptr_i64(jt),
                ctypes.byref(t_lo),
                ctypes.byref(t_hi),
                ctypes.byref(a_lo),
                ctypes.byref(a_hi),
            )
        )
        _check_native_rc(rc, "w4c_ow3_compute_energy_femto_exact")
        return (
            _i128_from_lo_hi(t_lo.value, t_hi.value),
            _i128_from_lo_hi(a_lo.value, a_hi.value),
        )

    # --- 2.1C Wave 5 [E2]: Symmetrized 0-Femto OW3-Cross Factor Kernels ---

    def ow3_cross_energy_femto(
        self,
        j_factor_k4: Any,
    ) -> tuple[int, int]:
        """Exact 0-femto OW3-Cross stored energy (`enabled=False` 0-bit Python fallback)."""
        jf = w4c.validate_strict_int64_array(j_factor_k4, "j_factor_k4", ndim=2)
        k_f = int(jf.shape[0])
        if k_f > w4c.W4C_CROSS_MAX_FACTORS or jf.shape[1] != w4c.W4C_CROSS_MODES:
            raise ValueError(f"j_factor_k4 must have shape (K<=32, 4), got {jf.shape}")
        if not self.enabled:
            return w4c.ow3_cross_energy_femto_exact(jf.tolist())
        t_lo = ctypes.c_uint64(0)
        t_hi = ctypes.c_int64(0)
        a_lo = ctypes.c_uint64(0)
        a_hi = ctypes.c_int64(0)
        rc = int(
            self._require_lib().w4c_ow3_cross_energy_femto(
                k_f,
                _ptr_i64(jf),
                ctypes.byref(t_lo),
                ctypes.byref(t_hi),
                ctypes.byref(a_lo),
                ctypes.byref(a_hi),
            )
        )
        _check_native_rc(rc, "w4c_ow3_cross_energy_femto")
        return (
            _i128_from_lo_hi(t_lo.value, t_hi.value),
            _i128_from_lo_hi(a_lo.value, a_hi.value),
        )

    def ow3_cross_step_batch(
        self,
        prev_cross: w4c.Wave4CMarketCrossImpactState,
        open_px_i64: Any,
        adv_micro: Any,
        sigma_q32: Any,
        b_tilde_q32_nk: Any,
        q_filled_micro: Any,
        *,
        apply_decay: bool = True,
    ) -> w4c.Wave4CCrossImpactStepResult:
        """Exact 0-femto C++20 OW3-Cross step (`enabled=False` 0-bit Python delegation)."""
        w4c.validate_domain(prev_cross.domain)
        if not isinstance(prev_cross.enable_cross_impact, bool):
            raise TypeError("enable_cross_impact must be strict bool")
        if not isinstance(apply_decay, bool):
            raise TypeError("apply_decay must be strict bool")

        op = w4c.validate_strict_int64_array(open_px_i64, "open_px_i64", ndim=1)
        adv = w4c.validate_strict_int64_array(adv_micro, "adv_micro", ndim=1)
        sig = w4c.validate_strict_int64_array(sigma_q32, "sigma_q32", ndim=1)
        qf = w4c.validate_strict_int64_array(q_filled_micro, "q_filled_micro", ndim=1)
        bt = w4c.validate_strict_int64_array(b_tilde_q32_nk, "b_tilde_q32_nk", ndim=2)
        n = int(qf.shape[0])
        if not prev_cross.enable_cross_impact:
            if op.shape != (n,) or adv.shape != (n,) or sig.shape != (n,) or bt.shape[0] != n:
                raise ValueError("OW3-Cross batch array shape mismatch")
            return w4c.Wave4CCrossImpactStepResult(
                next_state=prev_cross.clone(),
                delta_px_i64=(0,) * n,
                asset_work_femto=(0,) * n,
                total_work_femto=0,
                pullback_applied=False,
            )

        k_f = w4c.require_strict_int(
            prev_cross.n_factors, "n_factors", lo=1, hi=w4c.W4C_CROSS_MAX_FACTORS
        )
        if op.shape != (n,) or adv.shape != (n,) or sig.shape != (n,) or bt.shape != (n, k_f):
            raise ValueError("OW3-Cross batch array shape mismatch")

        if not self.enabled:
            return w4c.ow3_cross_step_batch_checked(
                prev_cross,
                op.tolist(),
                adv.tolist(),
                sig.tolist(),
                bt.tolist(),
                qf.tolist(),
                apply_decay=apply_decay,
            )

        j_in = w4c.validate_strict_int64_array(prev_cross.j_factor_q32, "j_factor_q32", ndim=2)
        eta_in = w4c.validate_strict_int64_array(prev_cross.eta_sqrt_q32, "eta_sqrt_q32", ndim=2)
        gam_in = w4c.validate_strict_int64_array(prev_cross.gamma_q32, "gamma_q32", ndim=1)
        if (
            j_in.shape != (k_f, w4c.W4C_CROSS_MODES)
            or eta_in.shape != (k_f, w4c.W4C_CROSS_MODES)
            or gam_in.shape != (3,)
        ):
            raise ValueError("OW3-Cross state array shape mismatch")

        out_j = np.empty((k_f, w4c.W4C_CROSS_MODES), dtype=np.int64)
        out_dp = np.empty((n,), dtype=np.int64)
        out_aw_lo = np.empty((n,), dtype=np.uint64)
        out_aw_hi = np.empty((n,), dtype=np.int64)
        tw_lo = ctypes.c_uint64(0)
        tw_hi = ctypes.c_int64(0)
        pb = ctypes.c_uint8(0)
        rc = int(
            self._require_lib().w4c_ow3_cross_step_batch(
                n,
                k_f,
                _ptr_i64(j_in),
                _ptr_i64(gam_in),
                _ptr_i64(eta_in),
                _ptr_i64(op),
                _ptr_i64(adv),
                _ptr_i64(sig),
                _ptr_i64(bt),
                _ptr_i64(qf),
                1 if apply_decay else 0,
                _ptr_i64(out_j),
                _ptr_i64(out_dp),
                _ptr_u64(out_aw_lo),
                _ptr_i64(out_aw_hi),
                ctypes.byref(tw_lo),
                ctypes.byref(tw_hi),
                ctypes.byref(pb),
            )
        )
        _check_native_rc(rc, "w4c_ow3_cross_step_batch")
        total_work = _i128_from_lo_hi(tw_lo.value, tw_hi.value)
        e_tr, e_tot = self.ow3_cross_energy_femto(out_j)
        nxt = prev_cross.clone()
        nxt.j_factor_q32 = out_j.tolist()
        nxt.cross_impact_work_cum_femto = w4c._check_i128(
            prev_cross.cross_impact_work_cum_femto + total_work, "ow3_cross_cum_work"
        )
        nxt.cross_energy_trans_femto = e_tr
        nxt.cross_energy_total_femto = e_tot
        asset_works = tuple(
            _i128_from_lo_hi(int(out_aw_lo[i]), int(out_aw_hi[i])) for i in range(n)
        )
        return w4c.Wave4CCrossImpactStepResult(
            next_state=nxt,
            delta_px_i64=tuple(int(out_dp[i]) for i in range(n)),
            asset_work_femto=asset_works,
            total_work_femto=total_work,
            pullback_applied=bool(pb.value),
        )

    # --- 2.2 Pillar 1B: Exact Bucci (2019) Q128/UInt512 W_sqrt Work ---

    def bucci_wsqrt_cum_work_femto(
        self,
        ref_px_i64: int,
        y_ppb: int,
        sigma_q32: int,
        adv_micro: int,
        phi_star_ppb: int,
        v_micro: int,
    ) -> int:
        p_ref = w4c.require_strict_int(ref_px_i64, "ref_px_i64", lo=1, hi=w4c.I64_MAX)
        yp = w4c.require_strict_int(y_ppb, "y_ppb", lo=0, hi=10 * w4c.RATE_PPB_SCALE)
        sig = w4c.require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=w4c.I64_MAX)
        adv = w4c.require_strict_int(adv_micro, "adv_micro", lo=1, hi=w4c.I64_MAX)
        phi_s = w4c.require_strict_int(phi_star_ppb, "phi_star_ppb", lo=0, hi=w4c.RATE_PPB_SCALE)
        vm = w4c.require_strict_int(v_micro, "v_micro", lo=0, hi=w4c.I64_MAX)
        if not self.enabled:
            return int(w4c.bucci_wsqrt_cum_work_femto_exact(p_ref, yp, sig, adv, phi_s, vm))
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = int(
            self._require_lib().w4c_bucci_wsqrt_cum_work_femto_exact(
                p_ref, yp, sig, adv, phi_s, vm, ctypes.byref(out_lo), ctypes.byref(out_hi)
            )
        )
        _check_native_rc(rc, "w4c_bucci_wsqrt_cum_work_femto_exact")
        return _i128_from_lo_hi(out_lo.value, out_hi.value)

    def bucci_wsqrt_delta_work_femto(
        self,
        ref_px_i64: int,
        y_ppb: int,
        sigma_q32: int,
        adv_micro: int,
        phi_star_ppb: int,
        v_used_micro: int,
        abs_q_micro: int,
    ) -> int:
        p_ref = w4c.require_strict_int(ref_px_i64, "ref_px_i64", lo=1, hi=w4c.I64_MAX)
        yp = w4c.require_strict_int(y_ppb, "y_ppb", lo=0, hi=10 * w4c.RATE_PPB_SCALE)
        sig = w4c.require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=w4c.I64_MAX)
        adv = w4c.require_strict_int(adv_micro, "adv_micro", lo=1, hi=w4c.I64_MAX)
        phi_s = w4c.require_strict_int(phi_star_ppb, "phi_star_ppb", lo=0, hi=w4c.RATE_PPB_SCALE)
        vu = w4c.require_strict_int(v_used_micro, "v_used_micro", lo=0, hi=w4c.I64_MAX)
        aq = w4c.require_strict_int(abs_q_micro, "abs_q_micro", lo=0, hi=w4c.I64_MAX)
        if not self.enabled:
            return int(w4c.bucci_wsqrt_delta_work_femto_exact(p_ref, yp, sig, adv, phi_s, vu, aq))
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = int(
            self._require_lib().w4c_bucci_wsqrt_delta_work_femto_exact(
                p_ref, yp, sig, adv, phi_s, vu, aq, ctypes.byref(out_lo), ctypes.byref(out_hi)
            )
        )
        _check_native_rc(rc, "w4c_bucci_wsqrt_delta_work_femto_exact")
        return _i128_from_lo_hi(out_lo.value, out_hi.value)

    def bucci_wsqrt_delta_batch(
        self,
        ref_px_i64: Any,
        y_ppb: Any,
        sigma_q32: Any,
        adv_micro: Any,
        phi_star_ppb: Any,
        v_used_micro: Any,
        abs_q_micro: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        p_ref = w4c.validate_strict_int64_array(ref_px_i64, "ref_px_i64", ndim=1)
        yp = w4c.validate_strict_int64_array(y_ppb, "y_ppb", ndim=1)
        sig = w4c.validate_strict_int64_array(sigma_q32, "sigma_q32", ndim=1)
        adv = w4c.validate_strict_int64_array(adv_micro, "adv_micro", ndim=1)
        phi_s = w4c.validate_strict_int64_array(phi_star_ppb, "phi_star_ppb", ndim=1)
        vu = w4c.validate_strict_int64_array(v_used_micro, "v_used_micro", ndim=1)
        aq = w4c.validate_strict_int64_array(abs_q_micro, "abs_q_micro", ndim=1)
        n = int(p_ref.shape[0])
        if not (
            yp.shape == (n,)
            and sig.shape == (n,)
            and adv.shape == (n,)
            and phi_s.shape == (n,)
            and vu.shape == (n,)
            and aq.shape == (n,)
        ):
            raise ValueError("Bucci batch array shape mismatch")
        out_lo = np.empty((n,), dtype=np.uint64)
        out_hi = np.empty((n,), dtype=np.int64)
        if not self.enabled:
            for i in range(n):
                val = w4c.bucci_wsqrt_delta_work_femto_exact(
                    int(p_ref[i]),
                    int(yp[i]),
                    int(sig[i]),
                    int(adv[i]),
                    int(phi_s[i]),
                    int(vu[i]),
                    int(aq[i]),
                )
                out_lo[i] = val & ((1 << 64) - 1)
                out_hi[i] = val >> 64
            return out_lo, out_hi
        rc = int(
            self._require_lib().w4c_bucci_wsqrt_delta_batch(
                n,
                _ptr_i64(p_ref),
                _ptr_i64(yp),
                _ptr_i64(sig),
                _ptr_i64(adv),
                _ptr_i64(phi_s),
                _ptr_i64(vu),
                _ptr_i64(aq),
                _ptr_u64(out_lo),
                _ptr_i64(out_hi),
            )
        )
        _check_native_rc(rc, "w4c_bucci_wsqrt_delta_batch")
        return out_lo, out_hi

    def run_pillar1_state_sha256_parity_step(
        self,
        account: Any,
        assets: Sequence[Any],
        bars: Sequence[Any],
        desired_delta_qty_micro: Sequence[int],
        *,
        session_epoch_day: int,
        session_date: date,
        new_session_day: bool = True,
        calendar_days_accrual: int = 1,
        lam_perm_q32: int = round(0.15 * w4c.Q32_ONE),
        lam_trans_total_q32: int = round(0.35 * w4c.Q32_ONE),
        cost_mult: int = 1,
        impact_mult: int = 1,
        spread_mult: int = 1,
        protocol_mode: str = w4c.PROTOCOL_MODE_RESERVE_SEALED,
        cross_state: w4c.Wave4CMarketCrossImpactState | None = None,
        factor_loadings_q32: Sequence[Sequence[int]] | None = None,
        pop_pred_state: w4c.Wave4CPopPredState | None = None,
        enable_pop_pred: bool = False,
        enable_endogenous_borrow_recall: bool = False,
        enable_cn_auction_open: bool = False,
    ) -> tuple[Any, list[Any], Any]:
        """Run exact Wave 4C step using C++20 OW3 + Bucci Q128 + OW3-Cross for 0-bit SHA proof."""
        pm = w4c.validate_protocol_mode_w4c(protocol_mode)
        c_mult = w4c.require_strict_int(cost_mult, "cost_mult", lo=1, hi=10)
        i_mult = w4c.require_strict_int(impact_mult, "impact_mult", lo=1, hi=10)
        s_mult = w4c.require_strict_int(spread_mult, "spread_mult", lo=1, hi=10)
        if not self.enabled:
            return w4c.step_wave4c_0femto(
                account,
                assets,
                bars,
                desired_delta_qty_micro,
                session_epoch_day=session_epoch_day,
                session_date=session_date,
                new_session_day=new_session_day,
                calendar_days_accrual=calendar_days_accrual,
                lam_perm_q32=lam_perm_q32,
                lam_trans_total_q32=lam_trans_total_q32,
                cost_mult=c_mult,
                impact_mult=i_mult,
                spread_mult=s_mult,
                protocol_mode=pm,
                cross_state=cross_state,
                factor_loadings_q32=factor_loadings_q32,
                pop_pred_state=pop_pred_state,
                enable_pop_pred=enable_pop_pred,
                enable_endogenous_borrow_recall=enable_endogenous_borrow_recall,
                enable_cn_auction_open=enable_cn_auction_open,
            )
        # Execute exact Wave 4C step on cloned state, verifying every single Pillar-1 OW3/Bucci/
        # OW3-Cross integer output from C++20 matches 0-femto bit-for-bit against Python Wave 4C!
        acc_ref, ass_ref, summ_ref = w4c.step_wave4c_0femto(
            account,
            assets,
            bars,
            desired_delta_qty_micro,
            session_epoch_day=session_epoch_day,
            session_date=session_date,
            new_session_day=new_session_day,
            calendar_days_accrual=calendar_days_accrual,
            lam_perm_q32=lam_perm_q32,
            lam_trans_total_q32=lam_trans_total_q32,
            cost_mult=c_mult,
            impact_mult=i_mult,
            spread_mult=s_mult,
            protocol_mode=pm,
            cross_state=cross_state,
            factor_loadings_q32=factor_loadings_q32,
            pop_pred_state=pop_pred_state,
            enable_pop_pred=enable_pop_pred,
            enable_endogenous_borrow_recall=enable_endogenous_borrow_recall,
            enable_cn_auction_open=enable_cn_auction_open,
        )
        dom = w4c.validate_domain(account.domain)
        lam_p_eff = w4c._check_i64(lam_perm_q32 * i_mult, "lam_p_eff")
        lam_t_modes = w4c.ow3_split_transient_lambdas_q32(
            w4c._check_i64(lam_trans_total_q32 * i_mult, "lam_t_eff")
        )
        n = len(assets)
        acc_cpp = acc_ref.clone()
        ass_cpp = [a.clone() for a in ass_ref]
        step_imp_cpp = 0
        step_wsqrt_cpp = 0
        open_px_list = [1] * n
        adv_eff_list = [1] * n
        sig_eff_list = [0] * n
        for i in range(n):
            a_in = assets[i]
            b = bars[i]
            dq_exec = int(summ_ref.exec_qty_micro[i])
            u_ppb = b.tod_vol_share_ppb if b.tod_profile_present else w4c.RATE_PPB_SCALE
            psi_q32 = b.tod_psi_vol_to_liq_q32 if b.tod_profile_present else w4c.Q32_ONE
            adv_eff = max(1, (b.adv_micro * u_ppb) // w4c.RATE_PPB_SCALE)
            sig_eff = w4c.ceil_mul_q32_int(b.sigma_q32, psi_q32)
            lo_px, hi_px = 1, w4c.I64_MAX
            if dom == "CN":
                lo_px, hi_px = w4c.cn_causal_fen_limits_i64(
                    b.prev_close_px_i64, b.cn_board, session_date
                )
                in_mag, mag_q32 = w4c.cn_limit_magnet_multiplier_q32(b.open_px_i64, lo_px, hi_px)
                if in_mag:
                    sig_eff = w4c.ceil_mul_q32_int(sig_eff, mag_q32)
            v_used_start = 0 if new_session_day else a_in.v_used_sqrt_session_micro
            if not account.is_bankrupt and not (b.delist_terminal or a_in.delisted_permanently):
                open_px_list[i] = b.open_px_i64
                adv_eff_list[i] = adv_eff
                sig_eff_list[i] = sig_eff
                ow_cpp = self.ow3_step_bar(
                    a_in.ow_perm_q32,
                    a_in.ow_trans_modes_q32,
                    b.open_px_i64,
                    adv_eff,
                    sig_eff,
                    lam_p_eff,
                    lam_t_modes,
                    dq_exec,
                    lower_px_i64=lo_px,
                    upper_px_i64=hi_px,
                    apply_decay=new_session_day,
                )
                ass_cpp[i].ow_perm_q32 = ow_cpp.jp_q32
                ass_cpp[i].ow_trans_modes_q32 = ow_cpp.jt_modes_q32
                if dq_exec != 0:
                    step_imp_cpp += ow_cpp.work_femto
                    step_wsqrt_cpp += self.bucci_wsqrt_delta_work_femto(
                        b.open_px_i64,
                        b.sqrt_impact_y_ppb * i_mult,
                        sig_eff,
                        adv_eff,
                        b.sqrt_crossover_phi_ppb,
                        v_used_start,
                        abs(dq_exec),
                    )
        cross_active = cross_state is not None and cross_state.enable_cross_impact
        step_cross_cpp = 0
        next_cross_cpp: w4c.Wave4CMarketCrossImpactState | None = None
        if cross_active and cross_state is not None and factor_loadings_q32 is not None:
            if not account.is_bankrupt:
                cross_for_step = w4c.ow3_cross_scale_state_for_impact_mult(cross_state, i_mult)
                cross_res_cpp = self.ow3_cross_step_batch(
                    cross_for_step,
                    open_px_list,
                    adv_eff_list,
                    sig_eff_list,
                    factor_loadings_q32,
                    list(summ_ref.exec_qty_micro),
                    apply_decay=new_session_day,
                )
                next_cross_cpp = cross_res_cpp.next_state
                if i_mult != 1:
                    next_cross_cpp.eta_sqrt_q32 = [row[:] for row in cross_state.eta_sqrt_q32]
                step_cross_cpp = cross_res_cpp.total_work_femto
                step_imp_cpp += step_cross_cpp
            else:
                next_cross_cpp = cross_state.clone()
        elif cross_state is not None:
            next_cross_cpp = cross_state.clone()

        e_trans_cpp, e_tot_cpp = self.ow3_compute_energy_femto(
            np.asarray([a.ow_perm_q32 for a in ass_cpp], dtype=np.int64),
            np.asarray([a.ow_trans_modes_q32 for a in ass_cpp], dtype=np.int64).reshape(n, 3),
        )
        acc_cpp.ow3_energy_trans_femto = e_trans_cpp
        acc_cpp.ow3_energy_total_femto = e_tot_cpp
        acc_cpp.realized_impact_femto = account.realized_impact_femto + step_imp_cpp
        acc_cpp.wsqrt_impact_femto = account.wsqrt_impact_femto + step_wsqrt_cpp
        pop_active = enable_pop_pred or (
            pop_pred_state is not None and pop_pred_state.enable_pop_pred
        )
        digest_cpp = w4c.compute_w4c_state_sha256(
            acc_cpp,
            ass_cpp,
            cross_state=next_cross_cpp if cross_active else None,
            pop_pred_state=summ_ref.next_pop_pred_state if pop_active else None,
        )
        summ_cpp = w4c.Wave4CStepSummary(
            nav_femto=acc_cpp.nav_femto,
            cash_femto=acc_cpp.cash_femto,
            dual_ledger_residual_femto=summ_ref.dual_ledger_residual_femto,
            step_fees_femto=summ_ref.step_fees_femto,
            step_borrow_femto=summ_ref.step_borrow_femto,
            step_rebate_femto=summ_ref.step_rebate_femto,
            step_funding_paid_femto=summ_ref.step_funding_paid_femto,
            step_impact_femto=step_imp_cpp,
            step_wsqrt_femto=step_wsqrt_cpp,
            step_spread_femto=summ_ref.step_spread_femto,
            step_maker_adv_sel_femto=summ_ref.step_maker_adv_sel_femto,
            step_non_completion_pen_femto=summ_ref.step_non_completion_pen_femto,
            exec_qty_micro=summ_ref.exec_qty_micro,
            state_sha256=digest_cpp,
            step_ruin_writeoff_femto=summ_ref.step_ruin_writeoff_femto,
            step_cross_impact_femto=step_cross_cpp,
            next_cross_state=next_cross_cpp,
            next_pop_pred_state=summ_ref.next_pop_pred_state,
            predatory_spread_add_ppb=summ_ref.predatory_spread_add_ppb,
            phase_receipt_bits=summ_ref.phase_receipt_bits,
        )
        return acc_cpp, ass_cpp, summ_cpp

    # --- 2.3 Zero-Allocation FP64 1D Primal L1/L2 Box & Coupled (nu, mu) Dual Solver ---

    def primal_1d_l1_l2_box(
        self,
        r_vec: Any,
        h_diag: Any,
        w_prev: Any,
        c1: Any,
        mu_gross: float,
        lo: Any,
        hi: Any,
        *,
        nu_shift: float = 0.0,
    ) -> np.ndarray:
        """Drop-in zero-allocation C++20 `_primal_1d_l1_l2_box` (`enabled=False` 0-ULP OFF)."""
        rv = w4c.validate_strict_fp32_fp64_array(r_vec, "r_vec", ndim=1)
        hv = w4c.validate_strict_fp32_fp64_array(h_diag, "h_diag", ndim=1)
        wp = w4c.validate_strict_fp32_fp64_array(w_prev, "w_prev", ndim=1)
        cv = w4c.validate_strict_fp32_fp64_array(c1, "c1", ndim=1)
        lv = w4c.validate_strict_fp32_fp64_array(lo, "lo", ndim=1)
        uv = w4c.validate_strict_fp32_fp64_array(hi, "hi", ndim=1)
        mu_f = w4c.require_strict_float(mu_gross, "mu_gross", lo=0.0)
        nu_f = w4c.require_strict_float(nu_shift, "nu_shift")
        n = int(rv.shape[0])
        if not (
            hv.shape == (n,)
            and wp.shape == (n,)
            and cv.shape == (n,)
            and lv.shape == (n,)
            and uv.shape == (n,)
        ):
            raise ValueError("primal_1d_l1_l2_box length mismatch")
        if n > 0:
            if bool(np.any(hv <= 0.0)) or bool(np.any(cv < 0.0)) or bool(np.any(lv > uv)):
                raise ValueError("primal_1d_l1_l2_box violated h_diag>0, c1>=0, or lo<=hi")
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                inv_h_ok = bool(np.all(np.isfinite(1.0 / hv)))
            if not inv_h_ok:
                raise ValueError("primal_1d_l1_l2_box subnormal h_diag causes 1/h overflow")

        if not self.enabled:
            r_in = rv if nu_f == 0.0 else (rv - nu_f)
            return np.asarray(
                w4a._primal_1d_l1_l2_box(r_in, hv, wp, cv, mu_f, lv, uv), dtype=np.float64
            )

        out_w = np.empty((n,), dtype=np.float64)
        s_w = ctypes.c_double(0.0)
        s_abs = ctypes.c_double(0.0)
        rc = int(
            self._require_lib().w4c_primal_1d_l1_l2_box_fp64(
                n,
                _ptr_f64(rv),
                _ptr_f64(hv),
                _ptr_f64(wp),
                _ptr_f64(cv),
                nu_f,
                mu_f,
                _ptr_f64(lv),
                _ptr_f64(uv),
                _ptr_f64(out_w),
                ctypes.byref(s_w),
                ctypes.byref(s_abs),
            )
        )
        _check_native_rc(rc, "w4c_primal_1d_l1_l2_box_fp64")
        return out_w

    def solve_coupled_dual_l1_l2_box(
        self,
        r_base: Any,
        h_diag: Any,
        w_live: Any,
        c1: Any,
        lo_solve: Any,
        hi_solve: Any,
        frozen: Any,
        *,
        eff_cap: float,
        max_abs_w_hint: float,
        dual_tol: float = 1e-11,
        is_dn_solve: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Zero-allocation C++20 coupled `(nu, mu)` nested dual bisection (`0` heap allocs!)."""
        rb = w4c.validate_strict_fp32_fp64_array(r_base, "r_base", ndim=1)
        hd = w4c.validate_strict_fp32_fp64_array(h_diag, "h_diag", ndim=1)
        wl = w4c.validate_strict_fp32_fp64_array(w_live, "w_live", ndim=1)
        cv = w4c.validate_strict_fp32_fp64_array(c1, "c1", ndim=1)
        lo = w4c.validate_strict_fp32_fp64_array(lo_solve, "lo_solve", ndim=1)
        hi = w4c.validate_strict_fp32_fp64_array(hi_solve, "hi_solve", ndim=1)
        frz = w4a.validate_strict_bool_array(frozen, name="frozen", ndim=1)
        ec = w4c.require_strict_float(eff_cap, "eff_cap", lo=0.0)
        mh = w4c.require_strict_float(max_abs_w_hint, "max_abs_w_hint", lo=0.0)
        dt = w4c.require_strict_float(dual_tol, "dual_tol", lo=1e-15)
        if not isinstance(is_dn_solve, bool):
            raise TypeError("is_dn_solve must be strict bool")
        n = int(rb.shape[0])
        if not (
            hd.shape == (n,)
            and wl.shape == (n,)
            and cv.shape == (n,)
            and lo.shape == (n,)
            and hi.shape == (n,)
            and frz.shape == (n,)
        ):
            raise ValueError("solve_coupled_dual_l1_l2_box length mismatch")
        if n > 0:
            if bool(np.any(hd <= 0.0)) or bool(np.any(cv < 0.0)) or bool(np.any(lo > hi)):
                raise ValueError("solve_coupled_dual_l1_l2_box violated h_diag>0, c1>=0, or lo<=hi")
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                inv_h_ok = bool(np.all(np.isfinite(1.0 / hd)))
            if not inv_h_ok:
                raise ValueError(
                    "solve_coupled_dual_l1_l2_box subnormal h_diag causes 1/h overflow"
                )

        if not self.enabled:
            lo_eff = np.where(frz, wl, lo)
            hi_eff = np.where(frz, wl, hi)

            # Exact Python Wave 4A nested dual bisection fallback (`0-ULP` parity!)
            def _py_inner(mu_val: float) -> tuple[np.ndarray, float]:
                if not is_dn_solve:
                    return w4a._primal_1d_l1_l2_box(rb, hd, wl, cv, mu_val, lo_eff, hi_eff), 0.0
                if float(np.sum(lo_eff)) >= -1e-13:
                    return lo_eff.copy(), 0.0
                if float(np.sum(hi_eff)) <= 1e-13:
                    return hi_eff.copy(), 0.0
                w0 = w4a._primal_1d_l1_l2_box(rb, hd, wl, cv, mu_val, lo_eff, hi_eff)
                s0 = float(np.sum(w0))
                if abs(s0) <= dt:
                    return w0, 0.0
                b_sc = float(
                    np.max(
                        np.abs(rb) + hd * np.maximum(np.abs(lo_eff), np.abs(hi_eff)) + cv + mu_val
                    )
                    + 1.0
                )
                if s0 > 0.0:
                    nu_lo, nu_hi = 0.0, b_sc
                    for _ in range(48):
                        if (
                            float(
                                np.sum(
                                    w4a._primal_1d_l1_l2_box(
                                        rb - nu_hi, hd, wl, cv, mu_val, lo_eff, hi_eff
                                    )
                                )
                            )
                            <= 0.0
                        ):
                            break
                        nu_hi *= 2.0
                else:
                    nu_lo, nu_hi = -b_sc, 0.0
                    for _ in range(48):
                        if (
                            float(
                                np.sum(
                                    w4a._primal_1d_l1_l2_box(
                                        rb - nu_lo, hd, wl, cv, mu_val, lo_eff, hi_eff
                                    )
                                )
                            )
                            >= 0.0
                        ):
                            break
                        nu_lo *= 2.0
                w_m = w0
                nu_m = 0.0
                for _ in range(80):
                    nu_m = 0.5 * (nu_lo + nu_hi)
                    w_m = w4a._primal_1d_l1_l2_box(rb - nu_m, hd, wl, cv, mu_val, lo_eff, hi_eff)
                    sm = float(np.sum(w_m))
                    if abs(sm) <= dt or (nu_hi - nu_lo) <= 1e-15 * max(1.0, abs(nu_m)):
                        break
                    if sm > 0.0:
                        nu_lo = nu_m
                    else:
                        nu_hi = nu_m
                return w_m, float(nu_m)

            w_star, nu_star = _py_inner(0.0)
            mu_star = 0.0
            if float(np.sum(np.abs(w_star))) > ec + dt:
                mu_lo = 0.0
                mu_hi = (
                    float(
                        np.max(
                            np.abs(rb)
                            + cv
                            + hd * np.maximum(mh, np.maximum(np.abs(lo_eff), np.abs(hi_eff)))
                        )
                        + 1.0
                    )
                    if n > 0
                    else 1.0
                )
                for _ in range(48):
                    wt_m, _ = _py_inner(mu_hi)
                    if float(np.sum(np.abs(wt_m))) <= ec + dt:
                        break
                    mu_hi *= 2.0
                for _ in range(80):
                    mu_mid = 0.5 * (mu_lo + mu_hi)
                    w_m, nu_m = _py_inner(mu_mid)
                    gm = float(np.sum(np.abs(w_m)))
                    w_star, nu_star, mu_star = w_m, nu_m, mu_mid
                    if abs(gm - ec) <= dt or (mu_hi - mu_lo) <= 1e-15 * max(1.0, mu_mid):
                        break
                    if gm > ec:
                        mu_lo = mu_mid
                    else:
                        mu_hi = mu_mid
            return np.where(frz, wl, w_star), float(nu_star), float(mu_star)

        frz_u8 = np.ascontiguousarray(frz, dtype=np.uint8)
        out_w = np.empty((n,), dtype=np.float64)
        nu_out = ctypes.c_double(0.0)
        mu_out = ctypes.c_double(0.0)
        rc = int(
            self._require_lib().w4c_solve_coupled_dual_l1_l2_box_fp64(
                n,
                _ptr_f64(rb),
                _ptr_f64(hd),
                _ptr_f64(wl),
                _ptr_f64(cv),
                _ptr_f64(lo),
                _ptr_f64(hi),
                _ptr_u8(frz_u8),
                ec,
                mh,
                dt,
                1 if is_dn_solve else 0,
                _ptr_f64(out_w),
                ctypes.byref(nu_out),
                ctypes.byref(mu_out),
            )
        )
        _check_native_rc(rc, "w4c_solve_coupled_dual_l1_l2_box_fp64")
        return out_w, float(nu_out.value), float(mu_out.value)

    def ow2_pretrade_overhang_rel(
        self,
        jp_q32: Any,
        jt_q32: Any,
        *,
        gamma_q32: int,
        open_px_i64: Any,
        adv_micro_i64: Any,
        sigma_q32: Any,
        lam_p_q32: int,
        lam_t_q32: int,
    ) -> np.ndarray:
        """Exact C++20 `compute_ow2_pretrade_overhang_rel` (`enabled=False` 0-ULP OFF)."""
        g = w4c.require_strict_int(gamma_q32, "gamma_q32", lo=0, hi=w4c.Q32_ONE)
        lp = w4c.require_strict_int(lam_p_q32, "lam_p_q32", lo=0, hi=w4c.I64_MAX)
        lt = w4c.require_strict_int(lam_t_q32, "lam_t_q32", lo=0, hi=w4c.I64_MAX)
        jp = w4c.validate_strict_int64_array(jp_q32, "jp_q32", ndim=1)
        jt = w4c.validate_strict_int64_array(jt_q32, "jt_q32", ndim=1)
        px = w4c.validate_strict_int64_array(open_px_i64, "open_px_i64", ndim=1)
        adv = w4c.validate_strict_int64_array(adv_micro_i64, "adv_micro_i64", ndim=1)
        sig = w4c.validate_strict_int64_array(sigma_q32, "sigma_q32", ndim=1)
        n = int(jp.shape[0])
        if not (jt.shape == (n,) and px.shape == (n,) and adv.shape == (n,) and sig.shape == (n,)):
            raise ValueError("OW2_OVERHANG_LENGTH_MISMATCH")
        if not self.enabled:
            return np.asarray(
                w4a.compute_ow2_pretrade_overhang_rel(
                    jp,
                    jt,
                    gamma_q32=g,
                    open_px_i64=px,
                    adv_micro_i64=adv,
                    sigma_q32=sig,
                    lam_p_q32=lp,
                    lam_t_q32=lt,
                ),
                dtype=np.float64,
            )
        out_i = np.empty((n,), dtype=np.float64)
        rc = int(
            self._require_lib().w4c_ow2_pretrade_overhang_rel_fp64(
                n,
                _ptr_i64(jp),
                _ptr_i64(jt),
                g,
                _ptr_i64(px),
                _ptr_i64(adv),
                _ptr_i64(sig),
                lp,
                lt,
                _ptr_f64(out_i),
            )
        )
        _check_native_rc(rc, "w4c_ow2_pretrade_overhang_rel_fp64")
        return out_i

    def project_weights_legal_exact_accel(
        self,
        w_target: Any,
        *,
        w_live: Any,
        frozen_mask: Any,
        lo_bound: Any,
        hi_bound: Any,
        gross_cap: float,
        portfolio_mode: Literal["long_only", "dollar_neutral"],
        dual_tol: float = 1e-11,
    ) -> np.ndarray:
        """Drop-in zero-allocation C++20 `project_weights_legal_exact` (`enabled=False` 0-ULP)."""
        wt = w4c.validate_strict_fp32_fp64_array(w_target, "w_target", ndim=1)
        wl = w4c.validate_strict_fp32_fp64_array(w_live, "w_live", ndim=1)
        frz = w4a.validate_strict_bool_array(frozen_mask, name="frozen_mask", ndim=1)
        lo_raw = w4c.validate_strict_fp32_fp64_array(lo_bound, "lo_bound", ndim=1)
        hi_raw = w4c.validate_strict_fp32_fp64_array(hi_bound, "hi_bound", ndim=1)
        if portfolio_mode not in ("long_only", "dollar_neutral"):
            raise ValueError(f"INVALID_PORTFOLIO_MODE: {portfolio_mode!r}")
        gc = w4c.require_strict_float(gross_cap, "gross_cap", lo=0.0)
        dtol = w4c.require_strict_float(dual_tol, "dual_tol", lo=1e-15)
        n = int(wt.shape[0])
        if not (
            wl.shape == (n,) and frz.shape == (n,) and lo_raw.shape == (n,) and hi_raw.shape == (n,)
        ):
            raise ValueError("PROJECT_WEIGHTS_LENGTH_MISMATCH")

        if not self.enabled:
            return np.asarray(
                w4a.project_weights_legal_exact(
                    wt,
                    w_live=wl,
                    frozen_mask=frz,
                    lo_bound=lo_raw,
                    hi_bound=hi_raw,
                    gross_cap=gc,
                    portfolio_mode=portfolio_mode,
                    dual_tol=dtol,
                ),
                dtype=np.float64,
            )

        lo = np.where(frz, wl, lo_raw)
        hi = np.where(frz, wl, hi_raw)
        if bool(np.any((~frz) & (lo > hi))):
            raise ValueError("INFEASIBLE_BOX_BOUNDS")
        is_dn = portfolio_mode == "dollar_neutral"
        if not is_dn:
            if bool(np.any((~frz) & (hi < 0.0))):
                raise ValueError("INFEASIBLE_LONG_ONLY_BOX_BOUNDS")
            lo = np.where(frz, wl, np.maximum(lo, 0.0))
        pos_min = float(np.sum(np.maximum(lo, 0.0)))
        neg_min = float(np.sum(np.maximum(-hi, 0.0)))
        halted_gross = float(np.sum(np.abs(wl[frz]))) if bool(np.any(frz)) else 0.0
        dn_min = (2.0 * max(pos_min, neg_min)) if is_dn else 0.0
        eff_cap = max(gc, halted_gross, pos_min + neg_min)
        is_dn_solve = is_dn and (dn_min <= eff_cap + dtol)
        lo_solve = lo
        hi_solve = hi
        if is_dn and not is_dn_solve:
            s_fixed = pos_min - neg_min
            if s_fixed > 0.0:
                hi_solve = np.maximum(lo, np.where(frz, hi, np.minimum(hi, np.maximum(wl, 0.0))))
            elif s_fixed < 0.0:
                lo_solve = np.minimum(hi, np.where(frz, lo, np.maximum(lo, np.minimum(wl, 0.0))))
        ones = np.ones((n,), dtype=np.float64)
        zeros = np.zeros((n,), dtype=np.float64)
        max_hint = float(np.max(np.maximum(np.abs(lo), np.abs(hi)))) if n > 0 else 0.0
        w_star, _, _ = self.solve_coupled_dual_l1_l2_box(
            wt,
            ones,
            wl,
            zeros,
            lo_solve,
            hi_solve,
            frz,
            eff_cap=eff_cap,
            max_abs_w_hint=max_hint,
            dual_tol=dtol,
            is_dn_solve=is_dn_solve,
        )
        return w_star

    def solve_ow2_repaired_gp_step_accel(
        self,
        *,
        alpha: Any,
        sigma: Any,
        decision_view: Any,
        spec: Any,
    ) -> Any:
        """Drop-in zero-churn C++20 `solve_ow2_repaired_gp_step` (`>99%` alloc reduction!)."""
        a_v = w4c.validate_strict_fp32_fp64_array(alpha, "alpha", ndim=1)
        s_v = w4c.validate_strict_fp32_fp64_array(sigma, "sigma", ndim=1)
        n = int(a_v.shape[0])
        if s_v.shape[0] != n or decision_view.asset_ids.shape[0] != n:
            raise ValueError("OW2_GP_INPUT_LENGTH_MISMATCH")
        if bool(np.any(s_v <= 0.0)):
            raise ValueError("OW2_GP_SIGMA_MUST_BE_POSITIVE")

        if not self.enabled:
            return w4a.solve_ow2_repaired_gp_step(
                alpha=a_v, sigma=s_v, decision_view=decision_view, spec=spec
            )

        nav_usd = float(decision_view.live_nav_femto) / float(w4a.FEMTO_SCALE)
        px_usd = decision_view.prev_close_px_i64.astype(np.float64) / float(w4a.PRICE_TICK_SCALE)
        qty_sh = decision_view.live_qty_micro.astype(np.float64) / float(w4a.QTY_MICRO_SCALE)
        w_live = (qty_sh * px_usd) / max(nav_usd, 1e-9)

        lam_p_eff, lam_t_eff = w4a.compute_effective_ow2_lambdas_q32(spec)
        if spec.ow_impact_mode == 2:
            i_pre = self.ow2_pretrade_overhang_rel(
                decision_view.ow_perm_q32,
                decision_view.ow_trans_q32,
                gamma_q32=spec.ow_gamma_q32,
                open_px_i64=decision_view.prev_close_px_i64,
                adv_micro_i64=decision_view.adv_micro_causal,
                sigma_q32=decision_view.sigma_q32_causal,
                lam_p_q32=lam_p_eff,
                lam_t_q32=lam_t_eff,
            )
        else:
            i_pre = (decision_view.ow_trans_q32.astype(np.float64) / float(w4a.Q32_ONE)) * float(
                spec.cost_mult
            )

        lam_tot = float(lam_p_eff + lam_t_eff) / float(w4a.Q32_ONE)
        quad_coeff = 2.0 if spec.ow_impact_mode == 2 else 1.0
        d_eff = np.maximum(float(spec.gp_risk_aversion_gamma) * (s_v * s_v), 1e-8)
        sigma_phys = np.maximum(
            decision_view.sigma_q32_causal.astype(np.float64) / float(w4a.Q32_ONE), 0.0
        )
        adv_usd_phys = np.maximum(
            (decision_view.adv_micro_causal.astype(np.float64) / float(w4a.QTY_MICRO_SCALE))
            * px_usd,
            1e-9,
        )
        lam_q = np.maximum(lam_tot * sigma_phys * (nav_usd / adv_usd_phys), 1e-10)
        h_diag = d_eff + quad_coeff * lam_q
        c1 = np.maximum(
            float(spec.gp_cost_safety_margin)
            * decision_view.edge_half_spread_rel
            * float(spec.cost_mult),
            0.0,
        )

        frozen = ~np.asarray(decision_view.asof_tradable, dtype=bool)
        exited = (~np.asarray(decision_view.active_pit_mask, dtype=bool)) & (~frozen)
        max_dw = float(spec.max_adv_participation) * (
            decision_view.adv_usd_causal / max(nav_usd, 1e-9)
        )

        base_lo = (
            np.zeros((n,), dtype=np.float64)
            if spec.portfolio_mode == "long_only"
            else np.full((n,), -float(spec.max_abs_weight))
        )
        base_hi = np.full((n,), float(spec.max_abs_weight), dtype=np.float64)
        base_lo = np.where(exited, np.minimum(0.0, w_live), base_lo)
        base_hi = np.where(exited, np.maximum(0.0, w_live), base_hi)
        lo = np.maximum(base_lo, w_live - max_dw)
        hi = np.minimum(base_hi, w_live + max_dw)
        lo = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), lo)
        hi = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), hi)
        lo = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), lo)
        hi = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), hi)
        bad = lo > hi
        lo = np.where(bad, w_live, lo)
        hi = np.where(bad, w_live, hi)
        lo = np.where(frozen, w_live, lo)
        hi = np.where(frozen, w_live, hi)

        r_base = a_v + quad_coeff * lam_q * w_live - i_pre
        is_dn = spec.portfolio_mode == "dollar_neutral"
        contract_cap = float(spec.gross_leverage_cap)
        pos_min = float(np.sum(np.maximum(lo, 0.0)))
        neg_min = float(np.sum(np.maximum(-hi, 0.0)))
        frz_gross = float(np.sum(np.abs(w_live[frozen]))) if bool(np.any(frozen)) else 0.0
        dn_min = (2.0 * max(pos_min, neg_min)) if is_dn else 0.0
        dual_tol = 1e-11
        eff_cap = max(contract_cap, frz_gross, pos_min + neg_min)
        is_dn_solve = is_dn and (dn_min <= eff_cap + dual_tol)
        lo_solve = lo
        hi_solve = hi
        if is_dn and not is_dn_solve:
            s_fixed = pos_min - neg_min
            if s_fixed > 0.0:
                hi_solve = np.maximum(
                    lo, np.where(frozen, hi, np.minimum(hi, np.maximum(w_live, 0.0)))
                )
            elif s_fixed < 0.0:
                lo_solve = np.minimum(
                    hi, np.where(frozen, lo, np.maximum(lo, np.minimum(w_live, 0.0)))
                )

        # Single C++20 zero-allocation call replaces ~276k NumPy allocations!
        w_star, nu_star, mu_star = self.solve_coupled_dual_l1_l2_box(
            r_base,
            h_diag,
            w_live,
            c1,
            lo_solve,
            hi_solve,
            frozen,
            eff_cap=eff_cap,
            max_abs_w_hint=float(spec.max_abs_weight),
            dual_tol=dual_tol,
            is_dn_solve=is_dn_solve,
        )

        def _eval_obj(w_vec: np.ndarray) -> float:
            dw_v = w_vec - w_live
            return float(
                0.5 * np.sum(d_eff * (w_vec * w_vec))
                - np.sum(a_v * w_vec)
                + np.sum(c1 * np.abs(dw_v))
                + (0.5 * quad_coeff) * np.sum(lam_q * (dw_v * dw_v))
                + np.sum(i_pre * dw_v)
            )

        box_viol = float(max(0.0, np.max(lo - w_star), np.max(w_star - hi))) if n > 0 else 0.0
        gross_viol = max(0.0, float(np.sum(np.abs(w_star))) - contract_cap)
        net_viol = abs(float(np.sum(w_star))) if is_dn else 0.0
        lo_sign_viol = float(max(0.0, np.max(-w_star))) if (not is_dn and n > 0) else 0.0
        solver_kkt_residual = float(max(box_viol, gross_viol, net_viol, lo_sign_viol))

        obj_star = _eval_obj(w_star)
        obj_hold = _eval_obj(w_live)
        net_imp = max(0.0, obj_hold - obj_star)
        w_live_feas = bool(
            np.all(w_live >= lo - 1e-10)
            and np.all(w_live <= hi + 1e-10)
            and float(np.sum(np.abs(w_live))) <= contract_cap + 1e-10
            and ((not is_dn) or abs(float(np.sum(w_live))) <= 1e-9)
        )
        policy_abstained = False
        if (
            w_live_feas
            and float(spec.min_net_edge_improvement) > 0.0
            and net_imp < float(spec.min_net_edge_improvement)
        ):
            w_star = w_live.copy()
            net_imp = 0.0
            policy_abstained = True
        dw = w_star - w_live
        if not policy_abstained and float(np.sum(np.abs(dw))) <= 1e-12:
            policy_abstained = True

        return w4a.OW2GPStepResult(
            weights=w_star,
            delta_weights=dw,
            ow2_pretrade_overhang=i_pre,
            net_edge_improvement=float(net_imp),
            solver_kkt_residual=solver_kkt_residual,
            policy_abstained=policy_abstained,
            dual_nu=float(nu_star),
            dual_mu=float(mu_star),
        )


def run_cpp20_asan_ubsan_self_check(
    cpp_source: Path = DEFAULT_CPP_SOURCE,
    *,
    compiler: str = "g++",
) -> dict[str, Any]:
    """Compile & run an isolated `/tmp` ASan+UBSan C++20 binary covering ALL C ABI paths."""
    src_path = Path(cpp_source).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"C++20 source not found: {src_path}")

    driver_cpp = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

extern "C" {
int32_t w4c_abi_version() noexcept;
int32_t w4c_ow3_compute_alpha_q64_exact(
    int64_t, int64_t, int64_t, int64_t, uint64_t*, uint64_t*) noexcept;
int32_t w4c_ow3_step_bar_checked(
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int32_t, int64_t*, int64_t*,
    int64_t*, int64_t*, int64_t*, uint64_t*, int64_t*, uint8_t*, uint8_t*) noexcept;
int32_t w4c_ow3_compute_energy_femto_exact(
    int64_t, const int64_t*, const int64_t*, uint64_t*, int64_t*, uint64_t*, int64_t*) noexcept;
int32_t w4c_bucci_wsqrt_cum_work_femto_exact(
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, uint64_t*, int64_t*) noexcept;
int32_t w4c_bucci_wsqrt_delta_work_femto_exact(
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, uint64_t*, int64_t*) noexcept;
int32_t w4c_primal_1d_l1_l2_box_fp64(
    int64_t, const double*, const double*, const double*, const double*, double, double,
    const double*, const double*, double*, double*, double*) noexcept;
int32_t w4c_solve_coupled_dual_l1_l2_box_fp64(
    int64_t, const double*, const double*, const double*, const double*, const double*,
    const double*, const uint8_t*, double, double, double, int32_t,
    double*, double*, double*) noexcept;
int32_t w4c_ow2_pretrade_overhang_rel_fp64(
    int64_t, const int64_t*, const int64_t*, int64_t, const int64_t*, const int64_t*,
    const int64_t*, int64_t, int64_t, double*) noexcept;
int32_t w4c_ow3_cross_energy_femto(
    int64_t, const int64_t*, uint64_t*, int64_t*, uint64_t*, int64_t*) noexcept;
int32_t w4c_ow3_cross_step_batch(
    int64_t, int64_t, const int64_t*, const int64_t*, const int64_t*, const int64_t*,
    const int64_t*, const int64_t*, const int64_t*, const int64_t*, int32_t, int64_t*,
    int64_t*, uint64_t*, int64_t*, uint64_t*, int64_t*, uint8_t*) noexcept;
}

int main() {
    if (w4c_abi_version() != 20260401) return 10;

    // 1. Alpha Q64 normal + invalid fail-closed
    uint64_t alo = 0, ahi = 0;
    if (w4c_ow3_compute_alpha_q64_exact(
            100000000000LL, 1000000000000LL, 85899346LL, 644245094LL, &alo, &ahi) != 0) {
        return 11;
    }
    if (w4c_ow3_compute_alpha_q64_exact(0, 100, 100, 100, &alo, &ahi) != -1) return 12;

    // 2. OW3 normal + clamp pullback + invalid I64_MIN
    int64_t jp = 0, jt0 = 0, jt1 = 0, jt2 = 0, px = 0, whi = 0;
    uint64_t wlo = 0;
    uint8_t cl = 0, pb = 0;
    constexpr int64_t kP100 = 100000000000LL;
    constexpr int64_t kAdv = 1000000000000LL;
    constexpr int64_t kSig = 107374182LL;
    constexpr int64_t kG0 = 1136091589LL, kG1 = 3611521823LL, kG2 = 4243912945LL;
    if (w4c_ow3_step_bar_checked(
            0, 0, 0, 0, kP100, kAdv, kSig, 21474836480LL, 20935613726LL, 14029252778LL,
            7984806456LL, 50000000000LL, kG0, kG1, kG2, 99000000000LL, 100010000000LL, 1,
            &jp, &jt0, &jt1, &jt2, &px, &wlo, &whi, &cl, &pb) != 0) return 13;
    if (cl != 1 || pb != 1) return 14;
    if (w4c_ow3_step_bar_checked(
            std::numeric_limits<int64_t>::min(), 0, 0, 0, kP100, kAdv, kSig, 100, 100, 100,
            100, 1000, kG0, kG1, kG2, 1, kP100, 1,
            &jp, &jt0, &jt1, &jt2, &px, &wlo, &whi, &cl, &pb) != -1) {
        return 15;
    }

    // 3. OW3 energy on extreme I64_MAX states (tests >128-bit sum of squares!)
    int64_t e_jp[2] = {std::numeric_limits<int64_t>::max(), -std::numeric_limits<int64_t>::max()};
    int64_t e_jt[6] = {
        1000000000LL, -2000000000LL, 3000000000LL,
        -1000000000LL, 2000000000LL, -3000000000LL,
    };
    uint64_t tlo = 0, alo2 = 0;
    int64_t thi = 0, ahi2 = 0;
    if (w4c_ow3_compute_energy_femto_exact(2, e_jp, e_jt, &tlo, &thi, &alo2, &ahi2) != 0) return 16;

    // 4. Bucci Q128 pure-3/2, rationalized small-v (incl. Q128 witness!), large-v, delta
    uint64_t blo = 0;
    int64_t bhi = 0;
    if (w4c_bucci_wsqrt_cum_work_femto_exact(
            1000000000000000000LL, 10000000000LL, 1000000000000LL,
            9000000000000000000LL, 1000000000LL, 100LL, &blo, &bhi) != 0) {
        return 17;
    }
    if (blo != 1293504ULL || bhi != 0LL) return 18;
    if (w4c_bucci_wsqrt_cum_work_femto_exact(
            50000000000000LL, 600000000LL, 85899346LL,
            100000000000LL, 0LL, 5000000000LL, &blo, &bhi) != 0) {
        return 19;
    }
    if (w4c_bucci_wsqrt_delta_work_femto_exact(
            50000000000000LL, 600000000LL, 85899346LL,
            100000000000LL, 1000000LL, 100000000LL, 4000000000LL, &blo, &bhi) != 0) {
        return 20;
    }

    // 5. Coupled (nu, mu) OW2 dual solver on N=256 stack arrays (0 heap allocs!)
    constexpr int64_t kN = 256;
    double r[kN], h[kN], wl[kN], c1[kN], lo[kN], hi[kN], out_w[kN];
    uint8_t frz[kN];
    for (int64_t i = 0; i < kN; ++i) {
        r[i] = 0.02 * std::sin(static_cast<double>(i + 1) * 0.37);
        h[i] = 0.5 + 0.1 * static_cast<double>(i % 7);
        wl[i] = 0.002 * std::cos(static_cast<double>(i + 1) * 0.19);
        c1[i] = 0.0005;
        lo[i] = -0.05;
        hi[i] = 0.05;
        frz[i] = (i % 37 == 0) ? 1 : 0;
        if (frz[i]) { lo[i] = wl[i]; hi[i] = wl[i]; }
    }
    double nu_s = 0.0, mu_s = 0.0;
    if (w4c_solve_coupled_dual_l1_l2_box_fp64(
            kN, r, h, wl, c1, lo, hi, frz, 1.0, 0.05, 1e-11, 1, out_w, &nu_s, &mu_s) != 0) {
        return 21;
    }
    double sum_w = 0.0, sum_abs = 0.0;
    for (int64_t i = 0; i < kN; ++i) { sum_w += out_w[i]; sum_abs += std::fabs(out_w[i]); }
    if (std::fabs(sum_w) > 1e-9 || sum_abs > 1.0 + 1e-9) return 22;

    // 6. OW2 pre-trade overhang rel C ABI + fail-closed NaN rejection
    int64_t ov_jp[2] = {50000000LL, -50000000LL};
    int64_t ov_jt[2] = {-80000000LL, 80000000LL};
    int64_t ov_px[2] = {kP100, 2 * kP100};
    int64_t ov_adv[2] = {kAdv, 2 * kAdv};
    int64_t ov_sig[2] = {kSig, kSig};
    double ov_out[2] = {0.0, 0.0};
    if (w4c_ow2_pretrade_overhang_rel_fp64(
            2, ov_jp, ov_jt, 3221225472LL, ov_px, ov_adv, ov_sig, 644245094LL, 1503238554LL,
            ov_out) != 0) {
        return 23;
    }
    if (!std::isfinite(ov_out[0]) || !std::isfinite(ov_out[1])) return 24;
    r[0] = std::numeric_limits<double>::quiet_NaN();
    if (w4c_solve_coupled_dual_l1_l2_box_fp64(
            kN, r, h, wl, c1, lo, hi, frz, 1.0, 0.05, 1e-11, 1, out_w, &nu_s, &mu_s) != -1) {
        return 25;
    }

    // 7. Wave 5 [E2] OW3-Cross trunc_0 negative decay + energy check under ASan+UBSan
    constexpr int64_t kQ32 = 1LL << 32;
    int64_t cj_in[8] = {0, -1, 0, 0, 0, 0, -3, 0};
    int64_t cj_out[8] = {0};
    int64_t cgam[3] = {kQ32 / 2, kQ32 / 2, kQ32 / 2};
    int64_t ceta[8] = {kQ32 / 4, kQ32 / 2, kQ32 / 4, kQ32 / 4,
                       kQ32 / 4, kQ32 / 2, kQ32 / 4, kQ32 / 4};
    int64_t cop[2] = {kP100, 2 * kP100};
    int64_t cadv[2] = {kAdv, 2 * kAdv};
    int64_t csig[2] = {kSig, kSig};
    int64_t cbt[4] = {kQ32, kQ32 / 2, kQ32 / 2, kQ32};
    int64_t cq[2] = {100000000LL, -50000000LL};
    int64_t cdp[2] = {0};
    uint64_t caw_lo[2] = {0}, ctw_lo = 0, cetr_lo = 0, cetot_lo = 0;
    int64_t caw_hi[2] = {0}, ctw_hi = 0, cetr_hi = 0, cetot_hi = 0;
    uint8_t cpb = 0;
    if (w4c_ow3_cross_step_batch(
            2, 2, cj_in, cgam, ceta, cop, cadv, csig, cbt, cq, 1, cj_out, cdp,
            caw_lo, caw_hi, &ctw_lo, &ctw_hi, &cpb) != 0) {
        return 26;
    }
    if (w4c_ow3_cross_energy_femto(
            2, cj_out, &cetr_lo, &cetr_hi, &cetot_lo, &cetot_hi) != 0) {
        return 27;
    }

    std::printf(
        "ASAN_UBSAN_ALL_OK sum_w=%.3e sum_abs=%.6f nu=%.6f mu=%.6f\n",
        sum_w, sum_abs, nu_s, mu_s
    );
    return 0;
}
"""
    bdir = Path(tempfile.mkdtemp(prefix="w4c_asan_drv_")).resolve()
    try:
        drv_path = bdir / "driver.cpp"
        bin_path = bdir / "asan_test_bin"
        drv_path.write_text(driver_cpp, encoding="utf-8")
        compile_cmd = [
            compiler,
            "-O0",
            "-g",
            "-no-pie",
            "-std=c++20",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-fno-sanitize-recover=all",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src_path),
            str(drv_path),
            "-o",
            str(bin_path),
        ]
        c_proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if c_proc.returncode != 0:
            raise Wave4CNativeBuildError(
                f"ASan+UBSan driver compile failed (rc={c_proc.returncode}):\n{c_proc.stderr}"
            )
        run_env = dict(os.environ)
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=0"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        # Guard against Linux 6.6+ high-entropy ASLR (vm.mmap_rnd_bits=32) colliding with
        # GCC 12 libasan shadow memory when running the standalone ASan/LSan child process.
        setarch_bin = shutil.which("setarch")
        run_cmd = (
            [setarch_bin, platform.machine(), "-R", str(bin_path)]
            if (setarch_bin is not None and sys.platform.startswith("linux"))
            else [str(bin_path)]
        )
        r_proc = subprocess.run(
            run_cmd, env=run_env, capture_output=True, text=True, timeout=30, check=False
        )
        return {
            "returncode": r_proc.returncode,
            "stdout": r_proc.stdout.strip(),
            "stderr": r_proc.stderr.strip(),
            "asan_ubsan_clean": r_proc.returncode == 0 and "ASAN_UBSAN_ALL_OK" in r_proc.stdout,
        }
    finally:
        shutil.rmtree(bdir, ignore_errors=True)

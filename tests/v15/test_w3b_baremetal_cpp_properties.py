"""Wave-3B Bare-Metal C++20/17 Multi-Arch Speed & 0-ULP Precision Property Tests.

Validates BOTH Wave-3B bare-metal C++ upgrades under strict IEEE-754 precision
(`-fno-fast-math -ffp-contract=off`, `#1934`) across portable (`MARS_TITAN_NATIVE_ARCH=OFF`)
and native (`MARS_TITAN_NATIVE_ARCH=ON`, `-march=native -mtune=native`) builds:

1. `K-REPRO-EFT` (`B=256, W=8` index-anchored canonical EFT superblocks + `schedule(dynamic, 64)`):
   - 0-ULP bit-exact invariance across thread counts (`T=1` vs `T=4` vs `T=8`),
     Portable scalar vs SIMD (ARM64 NEON / x86-64 AVX2 / AVX-512), and `OFF` vs `ON` builds.
   - Exact `kappa = 5.8e17` catastrophic cancellation recovery (`0 ULP` vs naive FP64 total loss).
   - 0-ULP parity between C++20 `v15_rollout_soa.cpp` and C++17 `pareto_aligner_omp.cpp`
     (including `pinball_crps_q9_f64`, `eval_conformal_crps_q9_f64`, `fit_newton_platt_2d_f64`).
2. `Native-SoA9` (`[9, N]` zero-spill 9-register SIMD sorting network):
   - Exhaustive `2^9 = 512` Knuth 0-1 principle proof (`fixed_q50 in {0, 1}`).
   - Bit-exact (`0` bit mismatches) sorting & sanitization across `NaN`/`±Inf`/`-0.0`/subnormals,
     `v15` SoA9 vs `pareto` SoA9 vs `pareto` AoS, `T=1` vs `T=4`, Portable vs SIMD,
     `OFF` vs `ON`, and in-place vs out-of-place.
3. `SIMD8-EFT-LUT-DynOMP`:
   - Zero-`libm` bit-mask finiteness/exponent check + 8-leaf EFT dot product (`0 ULP`
     Portable==SIMD==OFF==ON, dyadic prescaling, fail-closed `NaN`/`±Inf`/`0*NaN` rejection).
   - `FM-8` 64-slot `O(N)` bucket LUT exact `0-bit` parity vs `std::sort` on canonical
     partitions `{17, 18, 22, 23, 35, 38, 39, 52, 53}` + exotic fallback (`pid < 0` / `>= 64`)
     and `0.000e+00` (`0`-bit) cross-partition bleed under `±1e12` shock.
   - `WorldStepperV3SoA` `LINEAR_POLICY` + `alignas(128)` + `schedule(dynamic, 1)` `0-bit`
     SHA-256 invariance across `T=1` vs `T=4` vs `T=8` and `0.000e+00` cross-market bleed.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.calibration import _pareto_native as pn
from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, DataMode, SealViolationError
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    PRICE_TICK_SCALE,
    QTY_MICRO_SCALE,
    V15_CN_BOARD_MAIN,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    V15_ROLLOUT_NONFINITE_INPUT,
    WorldStepperV3SoA,
    build_v15_rollout_soa_library,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_INCLUDE = REPO_ROOT / "native" / "include"
NATIVE_SRC = REPO_ROOT / "native" / "src"
PARETO_CPP = REPO_ROOT / "src" / "mars_titan" / "calibration" / "native" / "pareto_aligner_omp.cpp"
CMAKE_LISTS = REPO_ROOT / "native" / "CMakeLists.txt"

CANONICAL_FM8_PARTITIONS: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
CANONICAL_TAUS_9 = np.array(
    (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99), dtype=np.float64
)


def _f64_bits(val: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", float(val)))[0])


def _ptr_f64(arr: np.ndarray) -> ct.c_void_p:
    if arr.size == 0:
        return ct.c_void_p(0)
    return ct.c_void_p(int(arr.ctypes.data))


def _ptr_i32(arr: np.ndarray) -> ct.c_void_p:
    if arr.size == 0:
        return ct.c_void_p(0)
    return ct.c_void_p(int(arr.ctypes.data))


def _configure_v15_w3b_abi(lib: ct.CDLL) -> ct.CDLL:
    c_i32 = ct.c_int32
    c_i64 = ct.c_int64
    c_u8 = ct.c_uint8
    c_u32 = ct.c_uint32
    c_sz = ct.c_size_t
    c_f64 = ct.c_double
    c_ptr = ct.c_void_p

    lib.v15_simd8_eft_dot_checked_f64.argtypes = [
        c_f64,
        c_ptr,
        c_ptr,
        c_u32,
        c_u8,
        ct.POINTER(c_f64),
    ]
    lib.v15_simd8_eft_dot_checked_f64.restype = c_i32

    lib.v15_krepro_eft_sum_f64.argtypes = [
        c_ptr,
        c_sz,
        c_i32,
        c_u8,
        ct.POINTER(c_f64),
        ct.POINTER(c_f64),
    ]
    lib.v15_krepro_eft_sum_f64.restype = c_i32

    lib.v15_krepro_eft_dot_f64.argtypes = [
        c_ptr,
        c_ptr,
        c_sz,
        c_i32,
        c_u8,
        ct.POINTER(c_f64),
        ct.POINTER(c_f64),
    ]
    lib.v15_krepro_eft_dot_f64.restype = c_i32

    lib.v15_fm8_lut64_center_f64.argtypes = [
        c_ptr,
        c_ptr,
        c_u32,
        c_u8,
        c_ptr,
    ]
    lib.v15_fm8_lut64_center_f64.restype = c_i32

    lib.v15_native_soa9_clean_and_sort_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_i32,
        c_i32,
        c_u8,
    ]
    lib.v15_native_soa9_clean_and_sort_f64.restype = c_i32
    return lib


def _configure_pareto_w3b_abi(lib: ct.CDLL) -> ct.CDLL:
    c_i32 = ct.c_int
    c_i64 = ct.c_int64
    c_f64 = ct.c_double
    c_ptr = ct.c_void_p

    lib.pareto_has_openmp.argtypes = []
    lib.pareto_has_openmp.restype = c_i32

    lib.pareto_last_error_code.argtypes = []
    lib.pareto_last_error_code.restype = ct.c_int32

    lib.krepro_eft_sum_f64.argtypes = [c_i64, c_ptr, c_i32, c_i32]
    lib.krepro_eft_sum_f64.restype = c_f64

    lib.krepro_eft_dot_f64.argtypes = [c_i64, c_ptr, c_ptr, c_i32, c_i32]
    lib.krepro_eft_dot_f64.restype = c_f64

    lib.clean_and_sort_q9_f64.argtypes = [c_i64, c_ptr, c_ptr, c_i32, c_i32]
    lib.clean_and_sort_q9_f64.restype = None

    lib.clean_and_sort_q9_soa9_f64.argtypes = [c_i64, c_ptr, c_ptr, c_i32, c_i32, c_i32]
    lib.clean_and_sort_q9_soa9_f64.restype = None

    lib.pinball_crps_q9_f64.argtypes = [c_i64, c_ptr, c_ptr, c_ptr, c_i32, c_i32]
    lib.pinball_crps_q9_f64.restype = c_f64

    lib.eval_conformal_crps_q9_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
        c_i32,
    ]
    lib.eval_conformal_crps_q9_f64.restype = c_f64

    lib.fit_newton_platt_2d_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_i32,
        ct.POINTER(c_f64),
        ct.POINTER(c_f64),
        c_i32,
    ]
    lib.fit_newton_platt_2d_f64.restype = None
    return lib


@dataclass(frozen=True)
class _W3BNativeLibs:
    v15_bridge: ct.CDLL
    v15_off: ct.CDLL
    v15_on: ct.CDLL
    pareto_prod: ct.CDLL
    pareto_off: ct.CDLL
    pareto_on: ct.CDLL
    v15_on_path: Path
    pareto_on_path: Path


def _find_cxx_compiler() -> str:
    for cand in ("g++", "clang++", "c++"):
        found = shutil.which(cand)
        if found is not None:
            return found
    raise RuntimeError("No C++ compiler found in PATH")


def _compile_shared(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Native C++ build failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


@pytest.fixture(scope="module")
def w3b_libs(tmp_path_factory: pytest.TempPathFactory) -> _W3BNativeLibs:
    """Compile and load portable (OFF) and native (ON) C++20/17 shared libraries."""
    cxx = _find_cxx_compiler()
    out_dir = tmp_path_factory.mktemp("w3b_native_libs")

    # 1. Production rollout_soa bridge library (exact same pipeline used at runtime)
    v15_bridge_path = build_v15_rollout_soa_library()
    v15_bridge = _configure_v15_w3b_abi(ct.CDLL(str(v15_bridge_path)))

    # 2. Portable (MARS_TITAN_NATIVE_ARCH=OFF) vs Native (MARS_TITAN_NATIVE_ARCH=ON) C++20 libs
    v15_sources = [
        str(NATIVE_SRC / "v15_world_sim_core.cpp"),
        str(NATIVE_SRC / "v15_rollout_soa.cpp"),
    ]
    v15_off_so = out_dir / "libv15_w3b_off.so"
    v15_on_so = out_dir / "libv15_w3b_on.so"
    common_v15 = [
        cxx,
        "-O3",
        "-std=c++20",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        f"-I{NATIVE_INCLUDE}",
        *v15_sources,
    ]
    _compile_shared([*common_v15, "-o", str(v15_off_so)])
    _compile_shared([*common_v15, "-march=native", "-mtune=native", "-o", str(v15_on_so)])
    v15_off = _configure_v15_w3b_abi(ct.CDLL(str(v15_off_so)))
    v15_on = _configure_v15_w3b_abi(ct.CDLL(str(v15_on_so)))

    # 3. Production _pareto_native + Portable (OFF) vs Native (ON) C++17 libs
    pareto_prod_raw = pn.load_pareto_native()
    assert pareto_prod_raw is not None, "Expected native pareto_aligner_omp library to load"
    pareto_prod = _configure_pareto_w3b_abi(pareto_prod_raw)

    pareto_off_so = out_dir / "libpareto_w3b_off.so"
    pareto_on_so = out_dir / "libpareto_w3b_on.so"
    common_pareto = [
        cxx,
        "-O3",
        "-std=c++17",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(PARETO_CPP),
    ]
    _compile_shared([*common_pareto, "-o", str(pareto_off_so)])
    _compile_shared([*common_pareto, "-march=native", "-mtune=native", "-o", str(pareto_on_so)])
    pareto_off = _configure_pareto_w3b_abi(ct.CDLL(str(pareto_off_so)))
    pareto_on = _configure_pareto_w3b_abi(ct.CDLL(str(pareto_on_so)))

    return _W3BNativeLibs(
        v15_bridge=v15_bridge,
        v15_off=v15_off,
        v15_on=v15_on,
        pareto_prod=pareto_prod,
        pareto_off=pareto_off,
        pareto_on=pareto_on,
        v15_on_path=v15_on_so,
        pareto_on_path=pareto_on_so,
    )


def _v15_krepro_sum(
    lib: ct.CDLL, arr: np.ndarray, *, num_threads: int, force_portable: int
) -> tuple[float, float]:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    hi = ct.c_double(0.0)
    lo = ct.c_double(0.0)
    rc = lib.v15_krepro_eft_sum_f64(
        _ptr_f64(a),
        ct.c_size_t(a.size),
        ct.c_int32(num_threads),
        ct.c_uint8(force_portable),
        ct.byref(hi),
        ct.byref(lo),
    )
    assert rc == V15_SIM_OK
    return float(hi.value), float(lo.value)


def _v15_krepro_dot(
    lib: ct.CDLL, a_in: np.ndarray, b_in: np.ndarray, *, num_threads: int, force_portable: int
) -> tuple[float, float]:
    a = np.ascontiguousarray(a_in, dtype=np.float64)
    b = np.ascontiguousarray(b_in, dtype=np.float64)
    assert a.size == b.size
    hi = ct.c_double(0.0)
    lo = ct.c_double(0.0)
    rc = lib.v15_krepro_eft_dot_f64(
        _ptr_f64(a),
        _ptr_f64(b),
        ct.c_size_t(a.size),
        ct.c_int32(num_threads),
        ct.c_uint8(force_portable),
        ct.byref(hi),
        ct.byref(lo),
    )
    assert rc == V15_SIM_OK
    return float(hi.value), float(lo.value)


def _v15_simd8_dot(
    lib: ct.CDLL,
    bias: float,
    feat: np.ndarray,
    weights: np.ndarray,
    *,
    force_portable: int,
) -> tuple[int, float]:
    f = np.ascontiguousarray(feat, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    assert f.size == w.size
    out = ct.c_double(0.0)
    rc = int(
        lib.v15_simd8_eft_dot_checked_f64(
            ct.c_double(float(bias)),
            _ptr_f64(f),
            _ptr_f64(w),
            ct.c_uint32(f.size),
            ct.c_uint8(force_portable),
            ct.byref(out),
        )
    )
    return rc, float(out.value)


def _v15_fm8_center(
    lib: ct.CDLL, values: np.ndarray, pids: np.ndarray, *, force_sort_ref: int
) -> np.ndarray:
    v = np.ascontiguousarray(values, dtype=np.float64)
    p = np.ascontiguousarray(pids, dtype=np.int32)
    assert v.size == p.size
    out = np.empty_like(v)
    rc = int(
        lib.v15_fm8_lut64_center_f64(
            _ptr_f64(v),
            _ptr_i32(p),
            ct.c_uint32(v.size),
            ct.c_uint8(force_sort_ref),
            _ptr_f64(out),
        )
    )
    assert rc == V15_SIM_OK
    return out


def _py_ref_clean_sort_q9_soa9(q_in_soa9: np.ndarray, *, fixed_q50: int) -> np.ndarray:
    """Exact pure-Python IEEE-754 reference matching C++ `Native-SoA9` contract."""
    assert q_in_soa9.ndim == 2 and q_in_soa9.shape[0] == 9
    n_rows = int(q_in_soa9.shape[1])
    out = np.empty((9, n_rows), dtype=np.float64)
    for i in range(n_rows):
        row = []
        for k in range(9):
            v = float(q_in_soa9[k, i])
            if math.isnan(v):
                v = 0.0
            elif math.isinf(v):
                v = 0.25 if v > 0.0 else -0.25
            else:
                v = v + 0.0  # canonicalize -0.0 -> +0.0
            row.append(v)
        if fixed_q50:
            q50 = row[4]
            lo = sorted(min(row[k], q50) for k in range(4))
            hi = sorted(max(row[k], q50) for k in range(5, 9))
            ordered = [*lo, q50, *hi]
        else:
            ordered = sorted(row)
        for k in range(9):
            out[k, i] = ordered[k]
    return out


# ===========================================================================
# 1. CMake / Precision Rule #1934 Static Policy Verification
# ===========================================================================
def test_w3b_cmake_enforces_ieee_precision_rule_1934() -> None:
    """Verify native/CMakeLists.txt preserves #1934 flags, C/CXX lang guard & target linking."""
    text = CMAKE_LISTS.read_text(encoding="utf-8")
    assert "-fno-fast-math" in text
    assert "-ffp-contract=off" in text
    assert "-ffast-math" not in text
    assert "MARS_TITAN_NATIVE_ARCH" in text
    assert "v15_baremetal_w3b" in text
    assert "$<$<COMPILE_LANGUAGE:C,CXX>:-march=x86-64-v4" in text
    assert "$<$<COMPILE_LANGUAGE:C,CXX>:-mcpu=neoverse-v2" in text
    assert "target_link_libraries(v15_rollout_soa PRIVATE v15_world_sim_core)" in text


# ===========================================================================
# 2. K-REPRO-EFT: Thread-Count 0-ULP Invariance, Cross-ISA & Cross-Build
# ===========================================================================
@given(
    n=st.integers(min_value=0, max_value=1100),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    log_scale=st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_w3b_krepro_eft_sum_0ulp_thread_and_cross_isa_invariance(
    w3b_libs: _W3BNativeLibs, n: int, seed: int, log_scale: float
) -> None:
    """K-REPRO-EFT sum is 0-ULP invariant across T=1/4/8, Portable==SIMD, OFF==ON, v15==pareto."""
    rng = np.random.default_rng(seed)
    scale = 10.0**log_scale
    x = rng.standard_normal(n).astype(np.float64) * scale
    if n >= 3:
        x[0] = -0.0
        x[n // 2] = 2.0**-1030  # subnormal
        x[-1] = -x[1] if n > 2 else 0.0

    ref_hi, ref_lo = _v15_krepro_sum(w3b_libs.v15_off, x, num_threads=1, force_portable=1)
    ref_hi_bits = _f64_bits(ref_hi)
    ref_lo_bits = _f64_bits(ref_lo)
    ref_sum_bits = _f64_bits(ref_hi + ref_lo)

    for lib in (w3b_libs.v15_bridge, w3b_libs.v15_off, w3b_libs.v15_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                hi, lo = _v15_krepro_sum(
                    lib, x, num_threads=n_threads, force_portable=force_portable
                )
                assert _f64_bits(hi) == ref_hi_bits
                assert _f64_bits(lo) == ref_lo_bits

    for plib in (w3b_libs.pareto_prod, w3b_libs.pareto_off, w3b_libs.pareto_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                val = float(
                    plib.krepro_eft_sum_f64(
                        ct.c_int64(x.size),
                        _ptr_f64(x),
                        ct.c_int(n_threads),
                        ct.c_int(force_portable),
                    )
                )
                assert _f64_bits(val) == ref_sum_bits

    exact_f64 = float(sum(Fraction(float(v)) for v in x))
    if math.isfinite(exact_f64) and abs(exact_f64) > 0.0:
        ulp = math.ulp(exact_f64)
        assert abs((ref_hi + ref_lo) - exact_f64) <= 2.0 * ulp


@given(
    n=st.integers(min_value=0, max_value=1050),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=35)
def test_w3b_krepro_eft_dot_0ulp_thread_and_cross_isa_invariance(
    w3b_libs: _W3BNativeLibs, n: int, seed: int
) -> None:
    """K-REPRO-EFT dot is 0-ULP invariant across T=1/4/8, Portable==SIMD, OFF==ON, v15==pareto."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n).astype(np.float64) * 1e4
    b = rng.standard_normal(n).astype(np.float64) * 1e-2

    ref_hi, ref_lo = _v15_krepro_dot(w3b_libs.v15_off, a, b, num_threads=1, force_portable=1)
    ref_hi_bits = _f64_bits(ref_hi)
    ref_lo_bits = _f64_bits(ref_lo)
    ref_dot_bits = _f64_bits(ref_hi + ref_lo)

    for lib in (w3b_libs.v15_bridge, w3b_libs.v15_off, w3b_libs.v15_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                hi, lo = _v15_krepro_dot(
                    lib, a, b, num_threads=n_threads, force_portable=force_portable
                )
                assert _f64_bits(hi) == ref_hi_bits
                assert _f64_bits(lo) == ref_lo_bits

    for plib in (w3b_libs.pareto_prod, w3b_libs.pareto_off, w3b_libs.pareto_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                val = float(
                    plib.krepro_eft_dot_f64(
                        ct.c_int64(a.size),
                        _ptr_f64(a),
                        _ptr_f64(b),
                        ct.c_int(n_threads),
                        ct.c_int(force_portable),
                    )
                )
                assert _f64_bits(val) == ref_dot_bits


# ===========================================================================
# 3. Extreme kappa = 5.8e17 Catastrophic Cancellation Exact Recovery
# ===========================================================================
@given(
    k_blocks=st.integers(min_value=1, max_value=4),
    residue_mult=st.integers(min_value=1, max_value=16),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_w3b_krepro_eft_kappa_5p8e17_catastrophic_cancellation(
    w3b_libs: _W3BNativeLibs, k_blocks: int, residue_mult: int
) -> None:
    """Exact 0-ULP recovery under kappa >= 5.76e17 where naive FP64 sum collapses to 0.0."""
    n = 65_536 * k_blocks  # 256..1024 blocks of B=256 (crosses parallel & tree merge)
    q = n // 4
    big = math.ldexp(1.0, 43)  # 8.796e12
    tiny = math.ldexp(float(residue_mult), -16)  # exact binary float

    x = np.empty(n, dtype=np.float64)
    x[:q] = big
    x[q : 3 * q] = tiny
    x[3 * q :] = -big

    expected = float(Fraction(2 * q) * Fraction(tiny))
    l1_norm = float(2 * q) * big + expected
    kappa = l1_norm / expected
    assert kappa >= 1.0e16  # For residue_mult=1, k_blocks=4: kappa = 5.7646e17

    # Naive sequential FP64 addition totally loses all tiny terms because big + tiny == big
    naive = 0.0
    for val in (big * float(q), tiny, -big * float(q)):
        naive += val
    assert naive == 0.0

    exp_bits = _f64_bits(expected)
    for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                hi, lo = _v15_krepro_sum(
                    lib, x, num_threads=n_threads, force_portable=force_portable
                )
                assert _f64_bits(hi + lo) == exp_bits

    for plib in (w3b_libs.pareto_off, w3b_libs.pareto_on):
        for n_threads in (1, 4, 8):
            for force_portable in (0, 1):
                val = float(
                    plib.krepro_eft_sum_f64(
                        ct.c_int64(x.size),
                        _ptr_f64(x),
                        ct.c_int(n_threads),
                        ct.c_int(force_portable),
                    )
                )
                assert _f64_bits(val) == exp_bits


def test_w3b_krepro_eft_exact_kappa_5p8e17_canonical_vector(w3b_libs: _W3BNativeLibs) -> None:
    """Explicit kappa = 5.7646e17 canonical vector (N=262,144, exact sum = 2.0, naive = 0.0)."""
    n = 262_144
    q = n // 4
    big = math.ldexp(1.0, 43)
    tiny = math.ldexp(1.0, -16)

    x = np.empty(n, dtype=np.float64)
    x[:q] = big
    x[q : 3 * q] = tiny
    x[3 * q :] = -big
    ones = np.ones(n, dtype=np.float64)

    kappa = (2.0 * q * big + 2.0 * q * tiny) / 2.0
    assert 5.7e17 < kappa < 5.9e17

    exp_bits = _f64_bits(2.0)
    for n_threads in (1, 4, 8):
        for force_portable in (0, 1):
            hi_s, lo_s = _v15_krepro_sum(
                w3b_libs.v15_on, x, num_threads=n_threads, force_portable=force_portable
            )
            hi_d, lo_d = _v15_krepro_dot(
                w3b_libs.v15_on, x, ones, num_threads=n_threads, force_portable=force_portable
            )
            assert _f64_bits(hi_s + lo_s) == exp_bits
            assert _f64_bits(hi_d + lo_d) == exp_bits

            p_sum = float(
                w3b_libs.pareto_on.krepro_eft_sum_f64(
                    ct.c_int64(n), _ptr_f64(x), ct.c_int(n_threads), ct.c_int(force_portable)
                )
            )
            p_dot = float(
                w3b_libs.pareto_on.krepro_eft_dot_f64(
                    ct.c_int64(n),
                    _ptr_f64(x),
                    _ptr_f64(ones),
                    ct.c_int(n_threads),
                    ct.c_int(force_portable),
                )
            )
            assert _f64_bits(p_sum) == exp_bits
            assert _f64_bits(p_dot) == exp_bits


# ===========================================================================
# 4. SIMD8-EFT Checked Dot Product: Zero-libm Bit-Mask, Prescaling & Fail-Closed
# ===========================================================================
@given(
    n_feat=st.integers(min_value=0, max_value=515),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    bias=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_w3b_simd8_eft_dot_0ulp_cross_isa_and_cancellation(
    w3b_libs: _W3BNativeLibs, n_feat: int, seed: int, bias: float
) -> None:
    """SIMD8-EFT checked dot achieves 0-ULP Portable==SIMD==OFF==ON across all lengths."""
    rng = np.random.default_rng(seed)
    feat = rng.standard_normal(n_feat).astype(np.float64) * 1e3
    weights = rng.standard_normal(n_feat).astype(np.float64) * 1e-1

    rc_ref, val_ref = _v15_simd8_dot(w3b_libs.v15_off, bias, feat, weights, force_portable=1)
    assert rc_ref == V15_SIM_OK
    ref_bits = _f64_bits(val_ref)

    for lib in (w3b_libs.v15_bridge, w3b_libs.v15_off, w3b_libs.v15_on):
        for force_portable in (0, 1):
            rc, val = _v15_simd8_dot(lib, bias, feat, weights, force_portable=force_portable)
            assert rc == V15_SIM_OK
            assert _f64_bits(val) == ref_bits


def test_w3b_simd8_eft_dot_dyadic_prescale_and_fail_closed(w3b_libs: _W3BNativeLibs) -> None:
    """Verify dyadic prescaling avoids spurious overflow/underflow and rejects non-finite inputs."""
    # Exact cancellation in 8-leaf EFT: [1e16, 0.25, -1e16] -> 0.25 (0 ULP)
    f_cancel = np.array([1e16, 0.25, -1e16, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_cancel = np.ones(8, dtype=np.float64)
    for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
        for fp in (0, 1):
            rc, val = _v15_simd8_dot(lib, 0.0, f_cancel, w_cancel, force_portable=fp)
            assert rc == V15_SIM_OK
            assert _f64_bits(val) == _f64_bits(0.25)

    # Dyadic prescale: 2^600 * 2^-600 == 1.0 and subnormal 2^-1050 * 2^1000 == 2^-50
    f_ext = np.array([math.ldexp(1.0, 600), math.ldexp(1.0, -1050)], dtype=np.float64)
    w_ext = np.array([math.ldexp(1.0, -600), math.ldexp(1.0, 1000)], dtype=np.float64)
    expected_ext = 1.0 + math.ldexp(1.0, -50)
    for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
        for fp in (0, 1):
            rc, val = _v15_simd8_dot(lib, 0.0, f_ext, w_ext, force_portable=fp)
            assert rc == V15_SIM_OK
            assert _f64_bits(val) == _f64_bits(expected_ext)

    # True overflow product 2^700 * 2^400 -> fail-closed V15_ROLLOUT_NONFINITE_INPUT
    f_ov = np.array([math.ldexp(1.0, 700)], dtype=np.float64)
    w_ov = np.array([math.ldexp(1.0, 400)], dtype=np.float64)
    rc_ov, _ = _v15_simd8_dot(w3b_libs.v15_on, 0.0, f_ov, w_ov, force_portable=0)
    assert rc_ov == V15_ROLLOUT_NONFINITE_INPUT

    # Fail-closed non-finite rejection: NaN, +Inf, -Inf, 0.0 * NaN, NaN bias
    for bad_bias, bad_f, bad_w in (
        (float("nan"), [1.0], [1.0]),
        (float("inf"), [1.0], [1.0]),
        (0.0, [0.0, 1.0], [float("nan"), 1.0]),
        (0.0, [float("nan"), 1.0], [0.0, 1.0]),
        (0.0, [1.0, float("-inf")], [1.0, 0.0]),
    ):
        rc_bad, _ = _v15_simd8_dot(
            w3b_libs.v15_on,
            bad_bias,
            np.asarray(bad_f, dtype=np.float64),
            np.asarray(bad_w, dtype=np.float64),
            force_portable=0,
        )
        assert rc_bad == V15_ROLLOUT_NONFINITE_INPUT

    # Null out_val pointer -> fail-closed V15_SIM_INVALID_ARGUMENT
    rc_null = int(
        w3b_libs.v15_on.v15_simd8_eft_dot_checked_f64(
            ct.c_double(0.0),
            ct.c_void_p(0),
            ct.c_void_p(0),
            ct.c_uint32(0),
            ct.c_uint8(0),
            None,
        )
    )
    assert rc_null == V15_SIM_INVALID_ARGUMENT


# ===========================================================================
# 5. Native-SoA9: Exhaustive 512 0-1 Principle & Bit-Exact NaN/±Inf/Subnormals
# ===========================================================================
def test_w3b_native_soa9_exhaustive_512_zero_one_principle(w3b_libs: _W3BNativeLibs) -> None:
    """Knuth 0-1 Principle: exhaustive proof over all 2^9 = 512 binary 9-tuples."""
    q_in = np.empty((9, 512), dtype=np.float64)
    for mask in range(512):
        for k in range(9):
            q_in[k, mask] = 1.0 if ((mask >> k) & 1) else 0.0

    for fixed_q50 in (0, 1):
        ref = _py_ref_clean_sort_q9_soa9(q_in, fixed_q50=fixed_q50)
        ref_u64 = ref.view(np.uint64)

        for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
            for n_threads in (1, 4):
                for force_portable in (0, 1):
                    out = np.empty_like(q_in)
                    rc = int(
                        lib.v15_native_soa9_clean_and_sort_f64(
                            ct.c_int64(512),
                            _ptr_f64(q_in),
                            _ptr_f64(out),
                            ct.c_int32(fixed_q50),
                            ct.c_int32(n_threads),
                            ct.c_uint8(force_portable),
                        )
                    )
                    assert rc == V15_SIM_OK
                    assert np.array_equal(out.view(np.uint64), ref_u64)

        for plib in (w3b_libs.pareto_off, w3b_libs.pareto_on):
            for n_threads in (1, 4):
                for force_portable in (0, 1):
                    out_p = np.empty_like(q_in)
                    plib.clean_and_sort_q9_soa9_f64(
                        ct.c_int64(512),
                        _ptr_f64(q_in),
                        _ptr_f64(out_p),
                        ct.c_int(fixed_q50),
                        ct.c_int(n_threads),
                        ct.c_int(force_portable),
                    )
                    assert np.array_equal(out_p.view(np.uint64), ref_u64)


@given(
    n_rows=st.integers(min_value=1, max_value=257),
    fixed_q50=st.integers(min_value=0, max_value=1),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_w3b_native_soa9_bit_exact_special_values_and_cross_layout(
    w3b_libs: _W3BNativeLibs, n_rows: int, fixed_q50: int, seed: int
) -> None:
    """Bit-exact Native-SoA9 sorting across NaN/±Inf/-0.0/subnormals, AoS==SoA9, T=1/4, OFF==ON."""
    rng = np.random.default_rng(seed)
    q_in = rng.standard_normal((9, n_rows)).astype(np.float64) * 0.15

    # Inject every IEEE-754 edge case: NaN, +Inf, -Inf, -0.0, +0.0, ±subnormal
    specials = (
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.0,
        0.0,
        math.ldexp(1.0, -1040),
        -math.ldexp(1.0, -1040),
    )
    n_inject = min(q_in.size, max(7, n_rows // 3))
    flat = q_in.ravel()
    idx = rng.integers(0, flat.size, size=n_inject)
    for j, pos in enumerate(idx):
        flat[int(pos)] = specials[j % len(specials)]

    ref = _py_ref_clean_sort_q9_soa9(q_in, fixed_q50=fixed_q50)
    ref_u64 = ref.view(np.uint64)

    # 1. C++20 v15_native_soa9_clean_and_sort_f64 (OFF/ON, Portable/SIMD, T=1/T=4, in-place)
    for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
        for n_threads in (1, 4):
            for force_portable in (0, 1):
                out = np.empty_like(q_in)
                rc = int(
                    lib.v15_native_soa9_clean_and_sort_f64(
                        ct.c_int64(n_rows),
                        _ptr_f64(q_in),
                        _ptr_f64(out),
                        ct.c_int32(fixed_q50),
                        ct.c_int32(n_threads),
                        ct.c_uint8(force_portable),
                    )
                )
                assert rc == V15_SIM_OK
                assert np.array_equal(out.view(np.uint64), ref_u64)

    # In-place aliasing (q_in == q_out) must be 0-bit identical
    in_place = q_in.copy()
    rc_ip = int(
        w3b_libs.v15_on.v15_native_soa9_clean_and_sort_f64(
            ct.c_int64(n_rows),
            _ptr_f64(in_place),
            _ptr_f64(in_place),
            ct.c_int32(fixed_q50),
            ct.c_int32(4),
            ct.c_uint8(0),
        )
    )
    assert rc_ip == V15_SIM_OK
    assert np.array_equal(in_place.view(np.uint64), ref_u64)

    # 2. C++17 pareto SoA9 AND AoS must be 0-bit identical to reference & v15 SoA9
    q_aos = np.ascontiguousarray(q_in.T, dtype=np.float64)
    for plib in (w3b_libs.pareto_off, w3b_libs.pareto_on):
        for n_threads in (1, 4):
            out_soa = np.empty_like(q_in)
            plib.clean_and_sort_q9_soa9_f64(
                ct.c_int64(n_rows),
                _ptr_f64(q_in),
                _ptr_f64(out_soa),
                ct.c_int(fixed_q50),
                ct.c_int(n_threads),
                ct.c_int(0),
            )
            assert np.array_equal(out_soa.view(np.uint64), ref_u64)

            out_aos = np.empty_like(q_aos)
            plib.clean_and_sort_q9_f64(
                ct.c_int64(n_rows),
                _ptr_f64(q_aos),
                _ptr_f64(out_aos),
                ct.c_int(fixed_q50),
                ct.c_int(n_threads),
            )
            assert np.array_equal(np.ascontiguousarray(out_aos.T).view(np.uint64), ref_u64)


# ===========================================================================
# 6. FM-8 64-Slot O(N) Bucket LUT Exact Parity & 0.000e+00 Cross-Partition Bleed
# ===========================================================================
@given(
    n_assets=st.integers(min_value=1, max_value=192),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    include_exotic=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_w3b_fm8_lut64_exact_parity_and_zero_cross_partition_bleed(
    w3b_libs: _W3BNativeLibs, n_assets: int, seed: int, include_exotic: bool
) -> None:
    """FM-8 64-slot LUT matches std::sort bit-for-bit and has 0.000e+00 cross-partition bleed."""
    rng = np.random.default_rng(seed)
    pool = list(CANONICAL_FM8_PARTITIONS)
    if include_exotic:
        pool.extend((-7, 0, 63, 64, 129))
    pids = np.asarray(rng.choice(pool, size=n_assets), dtype=np.int32)
    vals = rng.standard_normal(n_assets).astype(np.float64) * 50.0

    ref_sort = _v15_fm8_center(w3b_libs.v15_off, vals, pids, force_sort_ref=1)
    ref_u64 = ref_sort.view(np.uint64)

    for lib in (w3b_libs.v15_bridge, w3b_libs.v15_off, w3b_libs.v15_on):
        out_lut = _v15_fm8_center(lib, vals, pids, force_sort_ref=0)
        assert np.array_equal(out_lut.view(np.uint64), ref_u64)

    # Zero cross-partition bleed: shock one target partition by +1e12, all other partitions 0-bit!
    unique_pids = np.unique(pids)
    if unique_pids.size >= 2:
        shock_pid = int(unique_pids[0])
        vals_shocked = vals.copy()
        mask_shock = pids == shock_pid
        vals_shocked[mask_shock] += 1.0e12
        out_shocked = _v15_fm8_center(w3b_libs.v15_on, vals_shocked, pids, force_sort_ref=0)
        mask_other = ~mask_shock
        assert np.array_equal(
            out_shocked[mask_other].view(np.uint64), ref_sort[mask_other].view(np.uint64)
        )


def test_w3b_rollout_soa_dynomp_alignas128_0bit_and_fm8_bleed() -> None:
    """WorldStepperV3SoA LINEAR_POLICY: 0-bit SHA-256 across T=1/4/8 & 0.000e+00 FM-8 bleed."""
    assets = [
        AssetStateV3Py(
            asset_uid=101,
            lot_size_micro=QTY_MICRO_SCALE,
            market_id=V15_MARKET_US_EQ,
        ),
        AssetStateV3Py(
            asset_uid=102,
            lot_size_micro=QTY_MICRO_SCALE,
            market_id=V15_MARKET_US_EQ,
        ),
        AssetStateV3Py(
            asset_uid=201,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            odd_lot_exit=1,
        ),
        AssetStateV3Py(
            asset_uid=202,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            odd_lot_exit=1,
        ),
        AssetStateV3Py(
            asset_uid=301,
            lot_size_micro=1,
            market_id=V15_MARKET_CRYPTO_24X7,
        ),
        AssetStateV3Py(
            asset_uid=302,
            lot_size_micro=1,
            market_id=V15_MARKET_CRYPTO_24X7,
        ),
    ]
    n_worlds, n_steps, n_assets, n_feat = 12, 4, len(assets), 16
    rng = np.random.default_rng(20260301)

    dec = 1_650_000_000_000_000_000 + np.arange(n_steps, dtype=np.int64) * 86_400_000_000_000
    opn = dec + 1_000_000_000
    cls = opn + 23_400_000_000_000
    px = np.full((n_steps, n_assets), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    feats = rng.standard_normal((n_steps, n_assets, n_feat)).astype(np.float64) * 0.5
    pw = rng.standard_normal((n_worlds, n_feat)).astype(np.float64) * 0.25
    pb = rng.standard_normal(n_worlds).astype(np.float64) * 0.05

    fm8_pids = np.array([17, 17, 22, 22, 52, 52], dtype=np.int32)

    def _run(n_threads: int, feat_arr: np.ndarray):
        soa = WorldStepperV3SoA(
            assets,
            1_000_000 * FEMTO_SCALE,
            n_worlds=n_worlds,
            data_mode=DataMode.MODE_A_PRE2024,
        )
        return soa.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=opn,
            close_ts_ns=cls,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            features=feat_arr,
            policy_weights=pw,
            policy_bias=pb,
            fm8_partition_ids=fm8_pids,
            max_abs_weight=0.8,
            gross_leverage_cap=0.5,
            use_softsign=True,
            omp_num_threads=n_threads,
            record_trades=True,
        )

    res_t1 = _run(1, feats)
    assert res_t1.status == V15_SIM_OK
    assert res_t1.out_sha256_per_world is not None
    for nt in (4, 8):
        res_tn = _run(nt, feats)
        assert res_tn.status == V15_SIM_OK
        assert res_tn.out_sha256_per_world is not None
        assert np.array_equal(res_tn.out_sha256_per_world, res_t1.out_sha256_per_world)
        assert np.array_equal(res_tn.out_nav, res_t1.out_nav)
        assert np.array_equal(res_tn.out_cash, res_t1.out_cash)
        assert np.array_equal(res_tn.out_positions, res_t1.out_positions)
        assert np.array_equal(res_tn.out_step_costs, res_t1.out_step_costs)
        assert res_t1.out_exec_qty_micro is not None and res_tn.out_exec_qty_micro is not None
        assert np.array_equal(res_tn.out_exec_qty_micro, res_t1.out_exec_qty_micro)

    # Zero FM-8 cross-market bleed: 1e6 shock on CRYPTO (assets 4,5) -> 0-bit impact on US_EQ (0,1)
    feats_shock = feats.copy()
    feats_shock[0, 4:, :] = 1.0e6
    res_shock = _run(4, feats_shock)
    assert res_t1.out_exec_qty_micro is not None and res_shock.out_exec_qty_micro is not None
    assert np.array_equal(
        res_t1.out_exec_qty_micro[:, 0, :2], res_shock.out_exec_qty_micro[:, 0, :2]
    )


# ===========================================================================
# 7. pareto_aligner_omp.cpp K-REPRO-EFT Consumers (Pinball, CRPS, Newton Platt)
# ===========================================================================
@given(
    n_rows=st.integers(min_value=260, max_value=1100),
    fixed_q50=st.integers(min_value=0, max_value=1),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_w3b_pareto_krepro_consumers_0ulp_across_threads_and_builds(
    w3b_libs: _W3BNativeLibs, n_rows: int, fixed_q50: int, seed: int
) -> None:
    """pinball_crps, eval_conformal_crps, and fit_newton_platt are 0-ULP across T=1/4/8 & OFF/ON."""
    rng = np.random.default_rng(seed)
    q_raw = np.sort(rng.standard_normal((n_rows, 9)).astype(np.float64) * 0.05, axis=1)
    q_raw = np.ascontiguousarray(q_raw, dtype=np.float64)
    y = rng.standard_normal(n_rows).astype(np.float64) * 0.05
    q50 = q_raw[:, 4].copy()
    scale = np.abs(rng.standard_normal(n_rows).astype(np.float64)) * 0.02 + 0.01
    c_levels = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)

    z = rng.standard_normal(n_rows).astype(np.float64) * 1.5
    y_bin = (z + rng.standard_normal(n_rows) * 0.5 > 0.0).astype(np.float64)
    weights = rng.uniform(0.5, 2.0, size=n_rows).astype(np.float64)

    def _eval_all(plib: ct.CDLL, nt: int) -> tuple[int, int, int, int]:
        pin = float(
            plib.pinball_crps_q9_f64(
                ct.c_int64(n_rows),
                _ptr_f64(q_raw),
                _ptr_f64(y),
                _ptr_f64(CANONICAL_TAUS_9),
                ct.c_int(1),
                ct.c_int(nt),
            )
        )
        crps = float(
            plib.eval_conformal_crps_q9_f64(
                ct.c_int64(n_rows),
                _ptr_f64(y),
                _ptr_f64(q50),
                _ptr_f64(q_raw),
                ct.c_double(0.3),
                _ptr_f64(scale),
                ct.c_void_p(0),
                _ptr_f64(c_levels),
                _ptr_f64(CANONICAL_TAUS_9),
                ct.c_int(fixed_q50),
                ct.c_int(nt),
            )
        )
        out_a = ct.c_double(0.0)
        out_b = ct.c_double(0.0)
        plib.fit_newton_platt_2d_f64(
            ct.c_int64(n_rows),
            _ptr_f64(z),
            _ptr_f64(y_bin),
            _ptr_f64(weights),
            ct.c_double(1e-2),
            ct.c_int(15),
            ct.byref(out_a),
            ct.byref(out_b),
            ct.c_int(nt),
        )
        return (
            _f64_bits(pin),
            _f64_bits(crps),
            _f64_bits(out_a.value),
            _f64_bits(out_b.value),
        )

    ref_bits = _eval_all(w3b_libs.pareto_off, 1)
    for plib in (w3b_libs.pareto_prod, w3b_libs.pareto_off, w3b_libs.pareto_on):
        for nt in (1, 4, 8):
            assert _eval_all(plib, nt) == ref_bits


# ===========================================================================
# 8. Fail-Closed Boundary Error Checks (Tight `match=`)
# ===========================================================================
def test_w3b_fail_closed_boundaries_raise_with_tight_match() -> None:
    """Verify Python FFI boundary validators fail closed with descriptive errors."""
    with pytest.raises(ValueError, match=r"taus must be 1-D length 9"):
        pn._validate_canonical_taus_9(np.array([0.1, 0.5, 0.9], dtype=np.float64))

    with pytest.raises(ValueError, match=r"does not match canonical QUANTILE_LEVELS_9"):
        pn._validate_canonical_taus_9(np.linspace(0.1, 0.9, 9, dtype=np.float64))

    with pytest.raises(ValueError, match=r"bounds sessions must be non-overlapping and sorted"):
        pn._validate_and_pack_bounds(np.array([[0, 5], [4, 8]], dtype=np.int64), n_rows=10)

    # Mode-A seal enforcement on WorldStepperV3SoA
    assets = [
        AssetStateV3Py(asset_uid=1, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ)
    ]
    soa = WorldStepperV3SoA(
        assets, 100_000 * FEMTO_SCALE, n_worlds=1, data_mode=DataMode.MODE_A_PRE2024
    )
    post_seal = np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64)
    px = np.full((1, 1), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    qty = np.zeros((1, 1), dtype=np.int64)
    with pytest.raises(SealViolationError, match=r"SEAL_CUTOFF_TS_NS|2024-01-01|Mode A"):
        soa.rollout_soa(
            decision_ts_ns=post_seal,
            open_ts_ns=post_seal + 1000,
            close_ts_ns=post_seal + 2000,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            target_delta_qty_micro=qty,
        )


# ===========================================================================
# 9. Pass-2 P2 Hardening: Live OpenMP Above Cutoffs + IEEE Overflow & Atomicity
# ===========================================================================
def test_w3b_live_openmp_above_thresholds_0ulp_subprocess(w3b_libs: _W3BNativeLibs) -> None:
    """F-02 / W3B-CPP-04: live multi-thread OpenMP (OMP_NUM_THREADS=1 vs 4) above cutoffs.

    Exercises N=20,000 (79 >= 64 K-REPRO-EFT superblocks) on v15 + pareto sum/dot/pinball/
    eval_crps/fit_newton_platt and N=2,000 (32 >= 16 Native-SoA9 tiles) on v15 + pareto SoA9
    inside fresh subprocesses so pytest's outer OMP_NUM_THREADS=1 never masks OpenMP paths.
    """
    worker_code = r"""
import ctypes as ct
import hashlib
import json
import math
import struct
import sys
import numpy as np

v15_so, pareto_so, nt_str = sys.argv[1], sys.argv[2], sys.argv[3]
nt = int(nt_str)

v15 = ct.CDLL(v15_so)
v15.v15_krepro_eft_sum_f64.argtypes = [
    ct.c_void_p, ct.c_size_t, ct.c_int32, ct.c_uint8,
    ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
]
v15.v15_krepro_eft_sum_f64.restype = ct.c_int32
v15.v15_krepro_eft_dot_f64.argtypes = [
    ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32, ct.c_uint8,
    ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
]
v15.v15_krepro_eft_dot_f64.restype = ct.c_int32
v15.v15_native_soa9_clean_and_sort_f64.argtypes = [
    ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_uint8,
]
v15.v15_native_soa9_clean_and_sort_f64.restype = ct.c_int32

par = ct.CDLL(pareto_so)
par.krepro_eft_sum_f64.argtypes = [ct.c_int64, ct.c_void_p, ct.c_int, ct.c_int]
par.krepro_eft_sum_f64.restype = ct.c_double
par.krepro_eft_dot_f64.argtypes = [ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
par.krepro_eft_dot_f64.restype = ct.c_double
par.pinball_crps_q9_f64.argtypes = [
    ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
]
par.pinball_crps_q9_f64.restype = ct.c_double
par.eval_conformal_crps_q9_f64.argtypes = [
    ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_double,
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
]
par.eval_conformal_crps_q9_f64.restype = ct.c_double
par.fit_newton_platt_2d_f64.argtypes = [
    ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_double,
    ct.c_int, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_int,
]
par.fit_newton_platt_2d_f64.restype = None
par.clean_and_sort_q9_soa9_f64.argtypes = [
    ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
]
par.clean_and_sort_q9_soa9_f64.restype = None

def u64(v: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(v)))[0]:016x}"

rng = np.random.default_rng(20261208)
n_big = 20_000  # 79 >= 64 K-REPRO-EFT superblocks (live OpenMP!)
x = np.ascontiguousarray(rng.standard_normal(n_big) * 1e3, dtype=np.float64)
y_dot = np.ascontiguousarray(rng.standard_normal(n_big) * 1e-1, dtype=np.float64)

hi_s, lo_s = ct.c_double(0.0), ct.c_double(0.0)
hi_d, lo_d = ct.c_double(0.0), ct.c_double(0.0)
assert v15.v15_krepro_eft_sum_f64(x.ctypes.data, n_big, nt, 0, ct.byref(hi_s), ct.byref(lo_s)) == 0
assert v15.v15_krepro_eft_dot_f64(
    x.ctypes.data, y_dot.ctypes.data, n_big, nt, 0, ct.byref(hi_d), ct.byref(lo_d)
) == 0
p_sum = float(par.krepro_eft_sum_f64(n_big, x.ctypes.data, nt, 0))
p_dot = float(par.krepro_eft_dot_f64(n_big, x.ctypes.data, y_dot.ctypes.data, nt, 0))

q_raw = np.ascontiguousarray(
    np.sort(rng.standard_normal((n_big, 9)) * 0.05, axis=1), dtype=np.float64
)
y_crps = np.ascontiguousarray(rng.standard_normal(n_big) * 0.05, dtype=np.float64)
q50 = np.ascontiguousarray(q_raw[:, 4], dtype=np.float64)
scale = np.ascontiguousarray(np.abs(rng.standard_normal(n_big)) * 0.02 + 0.01, dtype=np.float64)
taus = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64)
clev = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
pin = float(
    par.pinball_crps_q9_f64(
        n_big, q_raw.ctypes.data, y_crps.ctypes.data, taus.ctypes.data, 1, nt
    )
)
crps = float(
    par.eval_conformal_crps_q9_f64(
        n_big, y_crps.ctypes.data, q50.ctypes.data, q_raw.ctypes.data, 0.25,
        scale.ctypes.data, 0, clev.ctypes.data, taus.ctypes.data, 1, nt,
    )
)
z = np.ascontiguousarray(rng.standard_normal(n_big) * 1.5, dtype=np.float64)
yb = np.ascontiguousarray((z + rng.standard_normal(n_big) * 0.5 > 0.0).astype(np.float64))
wt = np.ascontiguousarray(rng.uniform(0.5, 2.0, size=n_big), dtype=np.float64)
pa, pb = ct.c_double(0.0), ct.c_double(0.0)
par.fit_newton_platt_2d_f64(
    n_big, z.ctypes.data, yb.ctypes.data, wt.ctypes.data, 1e-2, 15, ct.byref(pa), ct.byref(pb), nt
)

n_soa = 2_000  # 32 >= 16 Native-SoA9 tiles (live OpenMP!)
q_soa = np.ascontiguousarray(rng.standard_normal((9, n_soa)) * 0.15, dtype=np.float64)
q_soa[0, 17] = float("nan")
q_soa[4, 99] = float("inf")
q_soa[7, 131] = float("-inf")
q_soa[2, 513] = -0.0
q_soa[6, 1025] = math.ldexp(1.0, -1040)
out_v15 = np.empty_like(q_soa)
out_par = np.empty_like(q_soa)
rc_soa = v15.v15_native_soa9_clean_and_sort_f64(
    n_soa, q_soa.ctypes.data, out_v15.ctypes.data, 1, nt, 0
)
assert rc_soa == 0
par.clean_and_sort_q9_soa9_f64(n_soa, q_soa.ctypes.data, out_par.ctypes.data, 1, nt, 0)
assert np.array_equal(out_v15.view(np.uint64), out_par.view(np.uint64))

print(json.dumps({
    "v15_sum": u64(hi_s.value + lo_s.value),
    "p_sum": u64(p_sum),
    "v15_dot": u64(hi_d.value + lo_d.value),
    "p_dot": u64(p_dot),
    "pin": u64(pin),
    "crps": u64(crps),
    "pa": u64(pa.value),
    "pb": u64(pb.value),
    "soa_sha": hashlib.sha256(out_v15.tobytes()).hexdigest(),
}))
"""
    results: dict[int, dict[str, str]] = {}
    for nt in (1, 4):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(nt)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                worker_code,
                str(w3b_libs.v15_on_path),
                str(w3b_libs.pareto_on_path),
                str(nt),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess T={nt} failed:\n{proc.stderr}"
        results[nt] = json.loads(proc.stdout.strip())

    assert results[4] == results[1]
    assert results[1]["v15_sum"] == results[1]["p_sum"]
    assert results[1]["v15_dot"] == results[1]["p_dot"]

    # Also verify the N=2,000 SoA9 digest matches pure-Python IEEE-754 reference bit-for-bit!
    rng = np.random.default_rng(20261208)
    _ = rng.standard_normal(20_000)
    _ = rng.standard_normal(20_000)
    _ = rng.standard_normal((20_000, 9))
    _ = rng.standard_normal(20_000)
    _ = rng.standard_normal(20_000)
    _ = rng.standard_normal(20_000)
    _ = rng.standard_normal(20_000)
    _ = rng.uniform(0.5, 2.0, size=20_000)
    q_soa = np.ascontiguousarray(rng.standard_normal((9, 2_000)) * 0.15, dtype=np.float64)
    q_soa[0, 17] = float("nan")
    q_soa[4, 99] = float("inf")
    q_soa[7, 131] = float("-inf")
    q_soa[2, 513] = -0.0
    q_soa[6, 1025] = math.ldexp(1.0, -1040)
    ref_soa = _py_ref_clean_sort_q9_soa9(q_soa, fixed_q50=1)
    assert hashlib.sha256(ref_soa.tobytes()).hexdigest() == results[1]["soa_sha"]


def test_w3b_p2_ieee_overflow_fm8_atomicity_and_soa9_overlap(w3b_libs: _W3BNativeLibs) -> None:
    """Locks W3B-CPP-01, F-01/W3B-CPP-02, and W3B-CPP-03 edge-case regressions."""
    # 1. W3B-CPP-01: v15_krepro_eft_{sum,dot}_f64 fail-closed on overflow, exact on canceling huge
    ov_sum = np.array([1e308, 1e308], dtype=np.float64)
    hi_v, lo_v = ct.c_double(123.0), ct.c_double(456.0)
    for lib in (w3b_libs.v15_off, w3b_libs.v15_on):
        for fp in (0, 1):
            rc = int(
                lib.v15_krepro_eft_sum_f64(
                    _ptr_f64(ov_sum),
                    ct.c_size_t(ov_sum.size),
                    ct.c_int32(1),
                    ct.c_uint8(fp),
                    ct.byref(hi_v),
                    ct.byref(lo_v),
                )
            )
            assert rc == V15_ROLLOUT_NONFINITE_INPUT
            assert hi_v.value == 123.0 and lo_v.value == 456.0

    da_ov = np.array([1e155], dtype=np.float64)
    db_ov = np.array([1e155], dtype=np.float64)
    rc_dov = int(
        w3b_libs.v15_on.v15_krepro_eft_dot_f64(
            _ptr_f64(da_ov),
            _ptr_f64(db_ov),
            ct.c_size_t(1),
            ct.c_int32(1),
            ct.c_uint8(0),
            ct.byref(hi_v),
            ct.byref(lo_v),
        )
    )
    assert rc_dov == V15_ROLLOUT_NONFINITE_INPUT
    assert hi_v.value == 123.0 and lo_v.value == 456.0

    da_c = np.array([1e155, -1e155, 1e140], dtype=np.float64)
    db_c = np.array([1e155, 1e155, 1e140], dtype=np.float64)
    for fp in (0, 1):
        hi_c, lo_c = _v15_krepro_dot(w3b_libs.v15_on, da_c, db_c, num_threads=1, force_portable=fp)
        assert math.isclose(hi_c + lo_c, 1e280, rel_tol=1e-14, abs_tol=0.0)

    # W3B-CPP-01 (pareto): exact IEEE +-Inf (never NaN!) on overflow & pinball/eval_crps 1e308
    for plib in (w3b_libs.pareto_off, w3b_libs.pareto_on):
        for fp in (0, 1):
            s_pos = float(plib.krepro_eft_sum_f64(2, _ptr_f64(ov_sum), 1, fp))
            assert math.isinf(s_pos) and s_pos > 0.0
            s_neg = float(plib.krepro_eft_sum_f64(2, _ptr_f64(-ov_sum), 1, fp))
            assert math.isinf(s_neg) and s_neg < 0.0
            inf_mix = np.array([float("inf"), 1.0], dtype=np.float64)
            s_inf = float(plib.krepro_eft_sum_f64(2, _ptr_f64(inf_mix), 1, fp))
            assert math.isinf(s_inf) and s_inf > 0.0
            inf_cancel = np.array([float("inf"), float("-inf")], dtype=np.float64)
            assert math.isnan(float(plib.krepro_eft_sum_f64(2, _ptr_f64(inf_cancel), 1, fp)))
            d_pos = float(plib.krepro_eft_dot_f64(1, _ptr_f64(da_ov), _ptr_f64(db_ov), 1, fp))
            assert math.isinf(d_pos) and d_pos > 0.0
            d_rec = float(plib.krepro_eft_dot_f64(3, _ptr_f64(da_c), _ptr_f64(db_c), 1, fp))
            assert math.isclose(d_rec, 1e280, rel_tol=1e-14, abs_tol=0.0)

        q_ext = np.full((1, 9), -1e308, dtype=np.float64)
        y_ext = np.array([1e308], dtype=np.float64)
        pin_ext = float(
            plib.pinball_crps_q9_f64(
                1, _ptr_f64(q_ext), _ptr_f64(y_ext), _ptr_f64(CANONICAL_TAUS_9), 1, 1
            )
        )
        assert math.isinf(pin_ext) and pin_ext > 0.0
        q50_ext = np.array([-1e308], dtype=np.float64)
        sc_ext = np.array([1.0], dtype=np.float64)
        clev_zero = np.zeros(9, dtype=np.float64)
        crps_ext = float(
            plib.eval_conformal_crps_q9_f64(
                1,
                _ptr_f64(y_ext),
                _ptr_f64(q50_ext),
                ct.c_void_p(0),
                0.0,
                _ptr_f64(sc_ext),
                ct.c_void_p(0),
                _ptr_f64(clev_zero),
                _ptr_f64(CANONICAL_TAUS_9),
                1,
                1,
            )
        )
        assert math.isinf(crps_ext) and crps_ext > 0.0

    # 2. F-01 / W3B-CPP-02: FM-8 sort fallback & LUT64 100% atomic on mean & subtraction overflow
    vals_ov = np.array([1.0, 3.0, 1e308, 1e308], dtype=np.float64)
    for pids_arr in (
        np.array([0, 0, 1, 1], dtype=np.int32),
        np.array([0, 0, 64, 64], dtype=np.int32),
    ):
        out_s = np.full(4, 77.0, dtype=np.float64)
        rc_fm = int(
            w3b_libs.v15_on.v15_fm8_lut64_center_f64(
                _ptr_f64(vals_ov), _ptr_i32(pids_arr), 4, 0, _ptr_f64(out_s)
            )
        )
        assert rc_fm == V15_ROLLOUT_NONFINITE_INPUT
        assert np.array_equal(out_s, np.full(4, 77.0, dtype=np.float64))

        ip_arr = vals_ov.copy()
        rc_ip = int(
            w3b_libs.v15_on.v15_fm8_lut64_center_f64(
                _ptr_f64(ip_arr), _ptr_i32(pids_arr), 4, 0, _ptr_f64(ip_arr)
            )
        )
        assert rc_ip == V15_ROLLOUT_NONFINITE_INPUT
        assert np.array_equal(ip_arr, vals_ov)

    vals_sub = np.array([1.5e308, -1.5e308, -1.5e308], dtype=np.float64)
    for pids_sub in (
        np.array([0, 0, 0], dtype=np.int32),
        np.array([64, 64, 64], dtype=np.int32),
    ):
        out_sub = np.full(3, 99.0, dtype=np.float64)
        rc_sub = int(
            w3b_libs.v15_on.v15_fm8_lut64_center_f64(
                _ptr_f64(vals_sub), _ptr_i32(pids_sub), 3, 0, _ptr_f64(out_sub)
            )
        )
        assert rc_sub == V15_ROLLOUT_NONFINITE_INPUT
        assert np.array_equal(out_sub, np.full(3, 99.0, dtype=np.float64))

    # 3. W3B-CPP-03: pareto clean_and_sort_q9_soa9_f64 rejects partial overlap, allows in-place
    buf = np.arange(9 * 32 + 1, dtype=np.float64)
    orig = buf.copy()
    w3b_libs.pareto_on.clean_and_sort_q9_soa9_f64(
        32,
        ct.c_void_p(int(buf.ctypes.data)),
        ct.c_void_p(int(buf.ctypes.data) + 8),
        1,
        1,
        0,
    )
    assert int(w3b_libs.pareto_on.pareto_last_error_code()) != 0
    assert np.array_equal(buf.view(np.uint64), orig.view(np.uint64))

    rng_ip = np.random.default_rng(999)
    ip_soa = np.ascontiguousarray(rng_ip.standard_normal((9, 32)) * 0.1, dtype=np.float64)
    ref_ip = _py_ref_clean_sort_q9_soa9(ip_soa, fixed_q50=1)
    w3b_libs.pareto_on.clean_and_sort_q9_soa9_f64(32, _ptr_f64(ip_soa), _ptr_f64(ip_soa), 1, 1, 0)
    assert int(w3b_libs.pareto_on.pareto_last_error_code()) == 0
    assert np.array_equal(ip_soa.view(np.uint64), ref_ip.view(np.uint64))

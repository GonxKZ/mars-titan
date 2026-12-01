"""Portable C++17 + OpenMP ctypes loader & pure-NumPy parity bridge for V14 Pareto Aligner.

Compiles `native/pareto_aligner_omp.cpp` once into `~/.cache/mars_titan/native/`
keyed by `(machine_arch, compiler_version, sha256(cpp_source))` using strictly
portable IEEE-754 flags (`-O3 -fno-fast-math -ffp-contract=off -fopenmp -shared -fPIC -std=c++17`,
no arch-specific `-mavx2` flags). Validates input shapes and disjoint bounds at the
FFI boundary, zero-initializes masked outputs, and falls back cleanly to `None`
(pure NumPy) when no C++17 compiler is present or `MARS_TITAN_PARETO_NATIVE=0` is set.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

_CPP_PATH = Path(__file__).resolve().parent / "native" / "pareto_aligner_omp.cpp"
_LOAD_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None
_NATIVE_HAS_OPENMP = False
_CANONICAL_TAUS_9 = np.array(
    (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99), dtype=np.float64
)
_QUANTILE_LEVEL_ATOL = 1e-7


def _validate_canonical_taus_9(taus: np.ndarray) -> np.ndarray:
    """Fail-closed validation that `taus` is 1-D canonical 9-quantile grid (median at col 4)."""
    t_raw = np.asarray(taus, dtype=np.float64)
    if t_raw.ndim != 1 or t_raw.shape != (9,):
        raise ValueError(f"taus must be 1-D length 9, got shape {t_raw.shape}")
    if not bool(np.all(np.isfinite(t_raw))) or not bool(
        np.allclose(t_raw, _CANONICAL_TAUS_9, atol=_QUANTILE_LEVEL_ATOL, rtol=0.0)
    ):
        raise ValueError(
            f"taus {t_raw.tolist()} does not match canonical QUANTILE_LEVELS_9 "
            f"{_CANONICAL_TAUS_9.tolist()}"
        )
    # Return exact canonical FP64 levels so tiny 1e-8 float32 rounding never shifts exact quantiles.
    return np.ascontiguousarray(_CANONICAL_TAUS_9.copy(), dtype=np.float64)


def native_has_openmp() -> bool:
    """Return True iff the loaded C++17 native library was compiled with OpenMP enabled."""
    lib = load_pareto_native()
    if lib is None:
        return False
    return bool(_NATIVE_HAS_OPENMP)


def _cache_dir() -> Path:
    base = os.environ.get("MARS_TITAN_NATIVE_CACHE")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "mars_titan" / "native"


def default_threads(limit: int = 16) -> int:
    """Thread count respecting `MARS_TITAN_PARETO_THREADS` / `OMP_NUM_THREADS`."""
    raw = os.environ.get("MARS_TITAN_PARETO_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if raw:
        try:
            v = int(raw)
            if v >= 1:
                return min(v, limit)
        except ValueError:
            pass
    cpus = os.cpu_count() or 1
    return max(1, min(cpus, limit))


def native_enabled() -> bool:
    raw = os.environ.get("MARS_TITAN_PARETO_NATIVE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _validate_disjoint_bounds(bounds: np.ndarray, n_rows: int) -> None:
    """Fail-closed validation that session bounds are in-range, non-decreasing, and disjoint."""
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(f"bounds must have shape (S, 2), got {bounds.shape}")
    if bounds.shape[0] == 0:
        return
    los = bounds[:, 0]
    his = bounds[:, 1]
    if bool(np.any(los < 0)) or bool(np.any(his > n_rows)) or bool(np.any(his < los)):
        raise ValueError(f"bounds out of range [0, {n_rows}] or hi < lo")
    if bounds.shape[0] > 1 and bool(np.any(los[1:] < his[:-1])):
        raise ValueError("bounds sessions must be non-overlapping and sorted")


def _validate_and_pack_bounds(bounds: np.ndarray, n_rows: int) -> np.ndarray:
    """Reject non-integer or malformed bounds BEFORE int64 conversion (fail-closed)."""
    b_raw = np.asarray(bounds)
    if b_raw.ndim != 2 or b_raw.shape[1] != 2:
        raise ValueError(f"bounds must have shape (S, 2), got {b_raw.shape}")
    if b_raw.shape[0] > 0 and not np.issubdtype(b_raw.dtype, np.integer):
        raise ValueError(f"bounds must have integer dtype, got {b_raw.dtype}")
    if np.issubdtype(b_raw.dtype, np.unsignedinteger) and b_raw.size > 0:
        if int(np.max(b_raw)) > np.iinfo(np.int64).max:
            raise ValueError("unsigned bounds exceed int64 range")
    b64 = np.ascontiguousarray(b_raw, dtype=np.int64)
    _validate_disjoint_bounds(b64, n_rows)
    return b64


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i64 = ctypes.c_int64
    c_f64 = ctypes.c_double
    c_i32 = ctypes.c_int
    c_ptr = ctypes.c_void_p

    lib.pareto_has_openmp.argtypes = []
    lib.pareto_has_openmp.restype = c_i32

    lib.acklam_norm_ppf_array_f64.argtypes = [c_i64, c_ptr, c_ptr, c_i32]
    lib.acklam_norm_ppf_array_f64.restype = None

    lib.wns_geo_session_transform_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_f64,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.wns_geo_session_transform_f64.restype = None

    lib.neutralize_sessions_f64.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_f64,
        c_i32,
        c_ptr,
        c_i32,
    ]
    lib.neutralize_sessions_f64.restype = None

    lib.score_pareto_grid_batch_f64.argtypes = [
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.score_pareto_grid_batch_f64.restype = None

    lib.weighted_quantiles_batch_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.weighted_quantiles_batch_f64.restype = None

    lib.weighted_quantiles_1d_multi_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.weighted_quantiles_1d_multi_f64.restype = None

    lib.cdf_implied_prob_up_sorted_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_i32,
        c_ptr,
        c_i32,
    ]
    lib.cdf_implied_prob_up_sorted_f64.restype = None

    lib.fit_newton_platt_2d_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_i32,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.fit_newton_platt_2d_f64.restype = None

    lib.online_pid_conformal_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_f64,
        c_i32,
        c_i32,
        c_i32,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_ptr,
        c_i32,
    ]
    lib.online_pid_conformal_f64.restype = None

    lib.clean_and_sort_q9_f64.argtypes = [c_i64, c_ptr, c_ptr, c_i32, c_i32]
    lib.clean_and_sort_q9_f64.restype = None

    lib.pinball_crps_q9_f64.argtypes = [c_i64, c_ptr, c_ptr, c_ptr, c_i32, c_i32]
    lib.pinball_crps_q9_f64.restype = c_f64

    lib.weighted_quantiles_resid_q9_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_f64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.weighted_quantiles_resid_q9_f64.restype = None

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

    lib.conformal_cdf_prob_up_q9_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_f64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.conformal_cdf_prob_up_q9_f64.restype = None

    lib.build_base_and_static_q9_f64.argtypes = [
        c_i64,
        c_ptr,
        c_ptr,
        c_f64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.build_base_and_static_q9_f64.restype = None

    lib.venn_abers_predict_minimax_f64.argtypes = [
        c_i64,
        c_i64,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_i32,
    ]
    lib.venn_abers_predict_minimax_f64.restype = None


def load_pareto_native(*, force_reload: bool = False) -> ctypes.CDLL | None:
    """Compile (if needed) and load the portable C++17 + OpenMP shared library."""
    global _LIB, _LIB_LOADED, _NATIVE_HAS_OPENMP
    if not native_enabled():
        return None
    if _LIB_LOADED and not force_reload:
        return _LIB

    with _LOAD_LOCK:
        if _LIB_LOADED and not force_reload:
            return _LIB
        lib_local: ctypes.CDLL | None = None
        omp_local = False
        try:
            if not _CPP_PATH.is_file():
                return None
            compiler = shutil.which("g++") or shutil.which("clang++")
            if compiler is None:
                return None
            src_bytes = _CPP_PATH.read_bytes()
            ver = subprocess.run(
                [compiler, "--version"], capture_output=True, text=True, check=False
            )
            ver_line = (ver.stdout or "").splitlines()[0] if ver.stdout else "unknown"
            arch = platform.machine() or "unknown"
            src_hash = hashlib.sha256(src_bytes).hexdigest()
            sig = f"{arch}|{ver_line}|{src_hash}|v14_pareto_omp_3"
            key = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
            cache = _cache_dir()
            so_path = cache / f"pareto_aligner_omp_{arch}_{key}.so"
            if not so_path.is_file():
                cache.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    out_tmp = Path(tmp) / "pareto_aligner_omp.so"
                    cmd = [
                        compiler,
                        "-O3",
                        "-fno-fast-math",
                        "-ffp-contract=off",
                        "-std=c++17",
                        "-fopenmp",
                        "-shared",
                        "-fPIC",
                        str(_CPP_PATH),
                        "-lm",
                        "-o",
                        str(out_tmp),
                    ]
                    done = subprocess.run(cmd, capture_output=True, check=False)
                    if done.returncode != 0:
                        cmd_no_omp = [
                            compiler,
                            "-O3",
                            "-fno-fast-math",
                            "-ffp-contract=off",
                            "-std=c++17",
                            "-shared",
                            "-fPIC",
                            str(_CPP_PATH),
                            "-lm",
                            "-o",
                            str(out_tmp),
                        ]
                        done = subprocess.run(cmd_no_omp, capture_output=True, check=False)
                        if done.returncode != 0:
                            return None
                    os.replace(out_tmp, so_path)
            lib_local = ctypes.CDLL(str(so_path))
            _configure_signatures(lib_local)
            omp_local = bool(lib_local.pareto_has_openmp())
        except OSError:
            lib_local = None
            omp_local = False
        finally:
            # Publish _LIB and _NATIVE_HAS_OPENMP BEFORE flipping _LIB_LOADED = True!
            _LIB = lib_local
            _NATIVE_HAS_OPENMP = omp_local
            _LIB_LOADED = True
        return _LIB


def _ptr_or_null(arr: np.ndarray | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return arr.ctypes.data_as(ctypes.c_void_p)


def acklam_norm_ppf_native(p: np.ndarray, *, threads: int | None = None) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    pa = np.ascontiguousarray(p, dtype=np.float64).reshape(-1)
    out = np.empty(pa.shape[0], dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.acklam_norm_ppf_array_f64(
        ctypes.c_int64(pa.shape[0]),
        _ptr_or_null(pa),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def wns_geo_session_transform_native(
    pred: np.ndarray,
    bounds: np.ndarray,
    *,
    c_tanh: float = 3.0,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    p64 = np.ascontiguousarray(pred, dtype=np.float64).reshape(-1)
    n_rows = p64.shape[0]
    b64 = _validate_and_pack_bounds(bounds, n_rows)
    h_geo = np.zeros(n_rows, dtype=np.float64)
    z_blom = np.zeros(n_rows, dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.wns_geo_session_transform_f64(
        ctypes.c_int64(n_rows),
        ctypes.c_int64(b64.shape[0]),
        _ptr_or_null(b64),
        _ptr_or_null(p64),
        ctypes.c_double(float(c_tanh)),
        _ptr_or_null(h_geo),
        _ptr_or_null(z_blom),
        ctypes.c_int(nt),
    )
    return h_geo, z_blom


def neutralize_sessions_native(
    score: np.ndarray,
    exposures: np.ndarray,
    bounds: np.ndarray,
    *,
    ridge_lambda: float = 1.0,
    gamma: float = 1.0,
    include_intercept: bool = True,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    s64 = np.ascontiguousarray(score, dtype=np.float64).reshape(-1)
    e_raw = np.asarray(exposures, dtype=np.float64)
    if e_raw.ndim == 1:
        e64 = np.ascontiguousarray(e_raw[:, None], dtype=np.float64)
    elif e_raw.ndim == 2:
        e64 = np.ascontiguousarray(e_raw, dtype=np.float64)
    else:
        raise ValueError(f"exposures must be 1-D or 2-D, got shape {e_raw.shape}")
    if e64.shape[0] != s64.shape[0]:
        raise ValueError(f"exposures rows {e64.shape[0]} != score rows {s64.shape[0]}")
    b64 = _validate_and_pack_bounds(bounds, s64.shape[0])
    out = np.zeros(s64.shape[0], dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.neutralize_sessions_f64(
        ctypes.c_int64(s64.shape[0]),
        ctypes.c_int64(e64.shape[1]),
        ctypes.c_int64(b64.shape[0]),
        _ptr_or_null(b64),
        _ptr_or_null(s64),
        _ptr_or_null(e64),
        ctypes.c_double(float(ridge_lambda)),
        ctypes.c_double(float(gamma)),
        ctypes.c_int(1 if include_intercept else 0),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def score_pareto_grid_batch_native(
    *,
    bounds: np.ndarray,
    aid_codes: np.ndarray,
    n_unique: int,
    raw_std: np.ndarray,
    rnk_std: np.ndarray,
    neut_std: np.ndarray | None,
    neut_rnk_std: np.ndarray | None,
    v_rel: np.ndarray,
    a_rel: np.ndarray,
    y: np.ndarray,
    ly: np.ndarray,
    n_y: np.ndarray,
    inv_mask: np.ndarray | None,
    aum_over_adv: np.ndarray,
    eta_vol: np.ndarray,
    spread_arr: np.ndarray | None,
    stamp_arr: np.ndarray | None,
    locked_mask: np.ndarray | None,
    spread_scalar: float,
    stamp_scalar: float,
    lock_slip_rate: float,
    periods_per_year: float,
    ex_offsets: np.ndarray,
    ex_codes: np.ndarray,
    ex_eta_vol: np.ndarray,
    ex_aum_over_adv: np.ndarray,
    ex_spread: np.ndarray,
    ex_stamp: np.ndarray,
    cfgs: np.ndarray,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    r_std = np.ascontiguousarray(raw_std, dtype=np.float64).reshape(-1)
    n_rows = r_std.shape[0]
    b64 = _validate_and_pack_bounds(bounds, n_rows)
    ac64 = np.ascontiguousarray(aid_codes, dtype=np.int64).reshape(-1)
    n_sess = b64.shape[0]
    if int(n_unique) < 0:
        raise ValueError(f"n_unique must be >= 0, got {n_unique}")
    if ac64.shape[0] != n_rows:
        raise ValueError(f"aid_codes length {ac64.shape[0]} != {n_rows}")
    if n_rows > 0 and (
        int(n_unique) == 0 or bool(np.any(ac64 < 0)) or bool(np.any(ac64 >= int(n_unique)))
    ):
        raise ValueError(f"aid_codes out of range [0, {n_unique})")
    k_std = np.ascontiguousarray(rnk_std, dtype=np.float64).reshape(-1)
    n_std = (
        None if neut_std is None else np.ascontiguousarray(neut_std, dtype=np.float64).reshape(-1)
    )
    nk_std = (
        None
        if neut_rnk_std is None
        else np.ascontiguousarray(neut_rnk_std, dtype=np.float64).reshape(-1)
    )
    vr = np.ascontiguousarray(v_rel, dtype=np.float64).reshape(-1)
    ar = np.ascontiguousarray(a_rel, dtype=np.float64).reshape(-1)
    y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    ly64 = np.ascontiguousarray(ly, dtype=np.float64).reshape(-1)
    ny64 = np.ascontiguousarray(n_y, dtype=np.float64).reshape(-1)
    inv_u8 = (
        None if inv_mask is None else np.ascontiguousarray(inv_mask, dtype=np.uint8).reshape(-1)
    )
    aoa = np.ascontiguousarray(aum_over_adv, dtype=np.float64).reshape(-1)
    ev = np.ascontiguousarray(eta_vol, dtype=np.float64).reshape(-1)
    sp_a = (
        None
        if spread_arr is None
        else np.ascontiguousarray(spread_arr, dtype=np.float64).reshape(-1)
    )
    st_a = (
        None if stamp_arr is None else np.ascontiguousarray(stamp_arr, dtype=np.float64).reshape(-1)
    )
    lk_u8 = (
        None
        if locked_mask is None
        else np.ascontiguousarray(locked_mask, dtype=np.uint8).reshape(-1)
    )
    for arr_nm, arr_v in (
        ("rnk_std", k_std),
        ("v_rel", vr),
        ("a_rel", ar),
        ("y", y64),
        ("ly", ly64),
        ("aum_over_adv", aoa),
        ("eta_vol", ev),
    ):
        if arr_v.shape[0] != n_rows:
            raise ValueError(f"{arr_nm} length {arr_v.shape[0]} != {n_rows}")
    for arr_nm, arr_opt in (
        ("neut_std", n_std),
        ("neut_rnk_std", nk_std),
        ("inv_mask", inv_u8),
        ("spread_arr", sp_a),
        ("stamp_arr", st_a),
        ("locked_mask", lk_u8),
    ):
        if arr_opt is not None and arr_opt.shape[0] != n_rows:
            raise ValueError(f"{arr_nm} length {arr_opt.shape[0]} != {n_rows}")
    if ny64.shape[0] != n_sess:
        raise ValueError(f"n_y length {ny64.shape[0]} != n_sess {n_sess}")
    exo = np.ascontiguousarray(ex_offsets, dtype=np.int64).reshape(-1)
    exc = np.ascontiguousarray(ex_codes, dtype=np.int64).reshape(-1)
    exev = np.ascontiguousarray(ex_eta_vol, dtype=np.float64).reshape(-1)
    exaoa = np.ascontiguousarray(ex_aum_over_adv, dtype=np.float64).reshape(-1)
    exsp = np.ascontiguousarray(ex_spread, dtype=np.float64).reshape(-1)
    exst = np.ascontiguousarray(ex_stamp, dtype=np.float64).reshape(-1)
    n_ex = exc.shape[0]
    if exo.shape[0] != n_sess + 1:
        raise ValueError(f"ex_offsets length {exo.shape[0]} != n_sess + 1 ({n_sess + 1})")
    if (
        int(exo[0]) != 0
        or int(exo[-1]) != n_ex
        or bool(np.any((exo < 0) | (exo > n_ex)))
        or (exo.shape[0] > 1 and bool(np.any(exo[:-1] > exo[1:])))
    ):
        raise ValueError(
            "ex_offsets must lie in [0, len(ex_codes)], start at 0, "
            "be non-decreasing, and end at len(ex_codes)"
        )
    if n_ex > 0 and (
        int(n_unique) == 0 or bool(np.any(exc < 0)) or bool(np.any(exc >= int(n_unique)))
    ):
        raise ValueError(f"ex_codes out of range [0, {n_unique})")
    for arr_nm, arr_v in (
        ("ex_eta_vol", exev),
        ("ex_aum_over_adv", exaoa),
        ("ex_spread", exsp),
        ("ex_stamp", exst),
    ):
        if arr_v.shape[0] != n_ex:
            raise ValueError(f"{arr_nm} length {arr_v.shape[0]} != len(ex_codes) ({n_ex})")
    cfg_raw = np.asarray(cfgs, dtype=np.float64)
    if cfg_raw.ndim != 2 or cfg_raw.shape[1] != 6:
        raise ValueError(f"cfgs must have shape (G, 6), got {cfg_raw.shape}")
    cfg64 = np.ascontiguousarray(cfg_raw, dtype=np.float64)

    n_cfg = cfg64.shape[0]
    out = np.zeros((n_cfg, 4), dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.score_pareto_grid_batch_f64(
        ctypes.c_int64(n_rows),
        ctypes.c_int64(b64.shape[0]),
        ctypes.c_int64(int(n_unique)),
        ctypes.c_int64(n_cfg),
        _ptr_or_null(b64),
        _ptr_or_null(ac64),
        _ptr_or_null(r_std),
        _ptr_or_null(k_std),
        _ptr_or_null(n_std),
        _ptr_or_null(nk_std),
        _ptr_or_null(vr),
        _ptr_or_null(ar),
        _ptr_or_null(y64),
        _ptr_or_null(ly64),
        _ptr_or_null(ny64),
        _ptr_or_null(inv_u8),
        _ptr_or_null(aoa),
        _ptr_or_null(ev),
        _ptr_or_null(sp_a),
        _ptr_or_null(st_a),
        _ptr_or_null(lk_u8),
        ctypes.c_double(float(spread_scalar)),
        ctypes.c_double(float(stamp_scalar)),
        ctypes.c_double(float(lock_slip_rate)),
        ctypes.c_double(float(periods_per_year)),
        _ptr_or_null(exo),
        _ptr_or_null(exc),
        _ptr_or_null(exev),
        _ptr_or_null(exaoa),
        _ptr_or_null(exsp),
        _ptr_or_null(exst),
        _ptr_or_null(cfg64),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def weighted_quantiles_batch_native(
    vals_mat: np.ndarray,
    weights: np.ndarray,
    q_levels: np.ndarray,
    *,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    vm = np.ascontiguousarray(vals_mat, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    ql = np.ascontiguousarray(q_levels, dtype=np.float64).reshape(-1)
    if vm.ndim != 2 or vm.shape[0] != ql.shape[0] or vm.shape[1] != w.shape[0]:
        raise ValueError(
            f"weighted_quantiles_batch shape mismatch: {vm.shape}, {w.shape}, {ql.shape}"
        )
    out = np.zeros(vm.shape[0], dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.weighted_quantiles_batch_f64(
        ctypes.c_int64(vm.shape[0]),
        ctypes.c_int64(vm.shape[1]),
        _ptr_or_null(vm),
        _ptr_or_null(w),
        _ptr_or_null(ql),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def weighted_quantiles_1d_multi_native(
    vals: np.ndarray,
    weights: np.ndarray,
    q_levels: np.ndarray,
    *,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    v = np.ascontiguousarray(vals, dtype=np.float64).reshape(-1)
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    ql = np.ascontiguousarray(q_levels, dtype=np.float64).reshape(-1)
    if v.shape[0] != w.shape[0]:
        raise ValueError(f"vals length {v.shape[0]} != weights length {w.shape[0]}")
    out = np.zeros(ql.shape[0], dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.weighted_quantiles_1d_multi_f64(
        ctypes.c_int64(v.shape[0]),
        ctypes.c_int64(ql.shape[0]),
        _ptr_or_null(v),
        _ptr_or_null(w),
        _ptr_or_null(ql),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def cdf_implied_prob_up_native(
    q_mat: np.ndarray,
    taus: np.ndarray,
    *,
    already_sorted: bool = False,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    qm = np.ascontiguousarray(q_mat, dtype=np.float64)
    t_raw = np.asarray(taus, dtype=np.float64)
    if t_raw.ndim != 1 or t_raw.shape[0] < 2:
        raise ValueError(f"taus must be 1-D with length >= 2, got shape {t_raw.shape}")
    if (
        not bool(np.all(np.isfinite(t_raw)))
        or bool(np.any((t_raw <= 0.0) | (t_raw >= 1.0)))
        or bool(np.any(t_raw[:-1] >= t_raw[1:]))
    ):
        raise ValueError("taus must be strictly increasing finite values in (0, 1)")
    t64 = np.ascontiguousarray(t_raw, dtype=np.float64)
    if qm.ndim != 2 or qm.shape[1] != t64.shape[0]:
        raise ValueError(f"cdf_implied_prob_up shape mismatch: {qm.shape} vs {t64.shape}")
    out = np.full(qm.shape[0], 0.5, dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.cdf_implied_prob_up_sorted_f64(
        ctypes.c_int64(qm.shape[0]),
        ctypes.c_int64(qm.shape[1]),
        _ptr_or_null(qm),
        _ptr_or_null(t64),
        ctypes.c_int(1 if already_sorted else 0),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def fit_newton_platt_2d_native(
    z: np.ndarray,
    y_bin: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    l2_a: float = 1e-4,
    max_iter: int = 25,
    threads: int | None = None,
) -> tuple[float, float] | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    z64 = np.ascontiguousarray(z, dtype=np.float64).reshape(-1)
    y64 = np.ascontiguousarray(y_bin, dtype=np.float64).reshape(-1)
    if z64.shape[0] != y64.shape[0]:
        raise ValueError(f"z length {z64.shape[0]} != y_bin length {y64.shape[0]}")
    w64 = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    if w64 is not None and w64.shape[0] != z64.shape[0]:
        raise ValueError(f"weights length {w64.shape[0]} != z length {z64.shape[0]}")
    a_out = ctypes.c_double(0.0)
    b_out = ctypes.c_double(0.0)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.fit_newton_platt_2d_f64(
        ctypes.c_int64(z64.shape[0]),
        _ptr_or_null(z64),
        _ptr_or_null(y64),
        _ptr_or_null(w64),
        ctypes.c_double(float(l2_a)),
        ctypes.c_int(int(max_iter)),
        ctypes.byref(a_out),
        ctypes.byref(b_out),
        ctypes.c_int(nt),
    )
    return float(a_out.value), float(b_out.value)


def online_pid_conformal_native(
    *,
    bounds: np.ndarray,
    base_q: np.ndarray,
    scale: np.ndarray,
    y: np.ndarray | None,
    c_levels: np.ndarray,
    taus: np.ndarray,
    shift_mult: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    pid_kp: float = 0.08,
    pid_ki: float = 0.01,
    use_pid: bool = True,
    freeze_median_pid: bool = True,
    use_var_target: bool = False,
    var_target_r2: float = 1.0,
    var_ema_lam: float = 0.08,
    var_m_lo: float = 0.65,
    var_m_hi: float = 2.25,
    out_q: np.ndarray | None = None,
    threads: int | None = None,
) -> np.ndarray | None:
    lib = load_pareto_native()
    if lib is None:
        return None
    bq = np.ascontiguousarray(base_q, dtype=np.float64)
    sc = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    if bq.ndim != 2 or bq.shape[1] != 9 or sc.shape[0] != bq.shape[0]:
        raise ValueError(f"online_pid shape mismatch: base_q={bq.shape}, scale={sc.shape}")
    b64 = _validate_and_pack_bounds(bounds, bq.shape[0])
    y64 = None if y is None else np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    if y64 is not None and y64.shape[0] != bq.shape[0]:
        raise ValueError(f"y length {y64.shape[0]} != {bq.shape[0]}")
    cl = np.ascontiguousarray(c_levels, dtype=np.float64).reshape(-1)
    if cl.shape[0] != 9:
        raise ValueError(f"c_levels must have length 9, got {cl.shape}")
    t64 = _validate_canonical_taus_9(taus)
    sm = (
        None
        if shift_mult is None
        else np.ascontiguousarray(shift_mult, dtype=np.float64).reshape(-1)
    )
    if sm is not None and sm.shape[0] != b64.shape[0]:
        raise ValueError(f"shift_mult length {sm.shape[0]} != n_sess {b64.shape[0]}")
    am = (
        None
        if active_mask is None
        else np.ascontiguousarray(active_mask, dtype=np.uint8).reshape(-1)
    )
    if am is not None and am.shape[0] != bq.shape[0]:
        raise ValueError(f"active_mask length {am.shape[0]} != {bq.shape[0]}")
    # C++ kernel performs parallel zero-init whenever active_mask or uncovered rows exist.
    # Reject aliasing, non-FP64, non-contiguous, zero-stride, or read-only out_q fail-closed!
    if out_q is None:
        oq = np.empty_like(bq, dtype=np.float64)
    else:
        if not isinstance(out_q, np.ndarray):
            raise ValueError("out_q must be a numpy.ndarray")
        if out_q.shape != bq.shape:
            raise ValueError(f"out_q shape {out_q.shape} != {bq.shape}")
        if out_q.dtype != np.float64:
            raise ValueError(f"out_q must have dtype float64, got {out_q.dtype}")
        if not out_q.flags.writeable:
            raise ValueError("out_q must be writeable")
        has_zero_stride = any(
            st <= 0 for dim, st in zip(out_q.shape, out_q.strides, strict=True) if dim > 1
        )
        if has_zero_stride or not (out_q.flags.c_contiguous or out_q.flags.f_contiguous):
            raise ValueError("out_q must be C-contiguous or F-contiguous without self-aliasing")
        _all_inputs = (
            bounds,
            base_q,
            scale,
            y,
            c_levels,
            taus,
            shift_mult,
            active_mask,
            b64,
            bq,
            sc,
            y64,
            cl,
            t64,
            sm,
            am,
        )
        for _inp in _all_inputs:
            if _inp is not None and isinstance(_inp, np.ndarray) and np.shares_memory(out_q, _inp):
                raise ValueError("out_q must not alias any input array")
        if out_q.flags.c_contiguous and (out_q.ctypes.data % 8 == 0):
            oq = out_q
        else:
            oq = np.empty_like(bq, dtype=np.float64)
        for _inp in _all_inputs:
            if _inp is not None and isinstance(_inp, np.ndarray) and np.shares_memory(oq, _inp):
                raise ValueError("out_q must not alias any input array")
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.online_pid_conformal_f64(
        ctypes.c_int64(bq.shape[0]),
        ctypes.c_int64(b64.shape[0]),
        _ptr_or_null(b64),
        _ptr_or_null(bq),
        _ptr_or_null(sc),
        _ptr_or_null(y64),
        _ptr_or_null(cl),
        _ptr_or_null(t64),
        _ptr_or_null(sm),
        _ptr_or_null(am),
        ctypes.c_double(float(pid_kp)),
        ctypes.c_double(float(pid_ki)),
        ctypes.c_int(1 if use_pid else 0),
        ctypes.c_int(1 if freeze_median_pid else 0),
        ctypes.c_int(1 if use_var_target else 0),
        ctypes.c_double(float(var_target_r2)),
        ctypes.c_double(float(var_ema_lam)),
        ctypes.c_double(float(var_m_lo)),
        ctypes.c_double(float(var_m_hi)),
        _ptr_or_null(oq),
        ctypes.c_int(nt),
    )
    if out_q is not None and oq is not out_q:
        out_q[...] = oq
        return out_q
    return oq


def clean_and_sort_q9_native(
    q_in: np.ndarray,
    *,
    fixed_q50: bool = False,
    threads: int | None = None,
) -> np.ndarray | None:
    """Parallel nan_to_num + in-register 9-sort (or fixed-q50 monotone projection)."""
    lib = load_pareto_native()
    if lib is None:
        return None
    qi = np.ascontiguousarray(q_in, dtype=np.float64)
    if qi.ndim != 2 or qi.shape[1] != 9:
        return None
    qo = np.empty_like(qi, dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.clean_and_sort_q9_f64(
        ctypes.c_int64(qi.shape[0]),
        _ptr_or_null(qi),
        _ptr_or_null(qo),
        ctypes.c_int(1 if fixed_q50 else 0),
        ctypes.c_int(nt),
    )
    return qo


def pinball_crps_q9_native(
    q_mat: np.ndarray,
    y: np.ndarray,
    taus: np.ndarray,
    *,
    already_sorted: bool = False,
    threads: int | None = None,
) -> float | None:
    """Deterministic OpenMP discrete CRPS (`2 * mean(pinball)`)."""
    lib = load_pareto_native()
    if lib is None:
        return None
    qm = np.ascontiguousarray(q_mat, dtype=np.float64)
    y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    t64 = _validate_canonical_taus_9(taus)
    if qm.ndim != 2 or qm.shape[1] != 9 or qm.shape[0] != y64.shape[0]:
        return None
    nt = default_threads() if threads is None else max(1, int(threads))
    val = lib.pinball_crps_q9_f64(
        ctypes.c_int64(qm.shape[0]),
        _ptr_or_null(qm),
        _ptr_or_null(y64),
        _ptr_or_null(t64),
        ctypes.c_int(1 if already_sorted else 0),
        ctypes.c_int(nt),
    )
    return float(val)


def weighted_quantiles_resid_q9_native(
    *,
    y: np.ndarray,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray | None,
    weights: np.ndarray,
    taus: np.ndarray,
    threads: int | None = None,
) -> np.ndarray | None:
    """Fused zero-copy weighted residual quantiles across all 9 canonical levels."""
    lib = load_pareto_native()
    if lib is None:
        return None
    y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    q50 = np.ascontiguousarray(q50_anchor, dtype=np.float64).reshape(-1)
    sc = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    w64 = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    t64 = _validate_canonical_taus_9(taus)
    n_rows = y64.shape[0]
    if q50.shape[0] != n_rows or sc.shape[0] != n_rows or w64.shape[0] != n_rows:
        raise ValueError("weighted_quantiles_resid_q9_native shape mismatch")
    qr = None
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        qr = np.ascontiguousarray(q_raw_sorted, dtype=np.float64)
        if qr.ndim != 2 or qr.shape != (n_rows, 9):
            raise ValueError(f"q_raw_sorted shape {qr.shape} != ({n_rows}, 9)")
    sm = None if s_med is None else np.ascontiguousarray(s_med, dtype=np.float64).reshape(-1)
    if sm is not None and sm.shape[0] != n_rows:
        raise ValueError(f"s_med length {sm.shape[0]} != {n_rows}")
    out = np.zeros(9, dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.weighted_quantiles_resid_q9_f64(
        ctypes.c_int64(n_rows),
        _ptr_or_null(y64),
        _ptr_or_null(q50),
        _ptr_or_null(qr),
        ctypes.c_double(float(q_beta)),
        _ptr_or_null(sc),
        _ptr_or_null(sm),
        _ptr_or_null(w64),
        _ptr_or_null(t64),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def eval_conformal_crps_q9_native(
    *,
    y: np.ndarray,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray | None,
    c_levels: np.ndarray,
    taus: np.ndarray,
    fixed_q50: bool = False,
    threads: int | None = None,
) -> float | None:
    """Fused zero-copy deterministic discrete CRPS without allocating `[N, 9]`."""
    lib = load_pareto_native()
    if lib is None:
        return None
    y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    q50 = np.ascontiguousarray(q50_anchor, dtype=np.float64).reshape(-1)
    sc = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    cl = np.ascontiguousarray(c_levels, dtype=np.float64).reshape(-1)
    t64 = _validate_canonical_taus_9(taus)
    n_rows = y64.shape[0]
    if q50.shape[0] != n_rows or sc.shape[0] != n_rows or cl.shape[0] != 9:
        raise ValueError("eval_conformal_crps_q9_native shape mismatch")
    qr = None
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        qr = np.ascontiguousarray(q_raw_sorted, dtype=np.float64)
        if qr.ndim != 2 or qr.shape != (n_rows, 9):
            raise ValueError(f"q_raw_sorted shape {qr.shape} != ({n_rows}, 9)")
    sm = None if s_med is None else np.ascontiguousarray(s_med, dtype=np.float64).reshape(-1)
    if sm is not None and sm.shape[0] != n_rows:
        raise ValueError(f"s_med length {sm.shape[0]} != {n_rows}")
    nt = default_threads() if threads is None else max(1, int(threads))
    val = lib.eval_conformal_crps_q9_f64(
        ctypes.c_int64(n_rows),
        _ptr_or_null(y64),
        _ptr_or_null(q50),
        _ptr_or_null(qr),
        ctypes.c_double(float(q_beta)),
        _ptr_or_null(sc),
        _ptr_or_null(sm),
        _ptr_or_null(cl),
        _ptr_or_null(t64),
        ctypes.c_int(1 if fixed_q50 else 0),
        ctypes.c_int(nt),
    )
    return float(val)


def conformal_cdf_prob_up_q9_native(
    *,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray,
    c_levels: np.ndarray,
    taus: np.ndarray,
    threads: int | None = None,
) -> np.ndarray | None:
    """Fused zero-copy fixed-q50 conformal quantiles -> CDF implied P(Y > 0)."""
    lib = load_pareto_native()
    if lib is None:
        return None
    q50 = np.ascontiguousarray(q50_anchor, dtype=np.float64).reshape(-1)
    sc = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    sm = np.ascontiguousarray(s_med, dtype=np.float64).reshape(-1)
    cl = np.ascontiguousarray(c_levels, dtype=np.float64).reshape(-1)
    t64 = _validate_canonical_taus_9(taus)
    n_rows = q50.shape[0]
    if sc.shape[0] != n_rows or sm.shape[0] != n_rows or cl.shape[0] != 9:
        raise ValueError("conformal_cdf_prob_up_q9_native shape mismatch")
    qr = None
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        qr = np.ascontiguousarray(q_raw_sorted, dtype=np.float64)
        if qr.ndim != 2 or qr.shape != (n_rows, 9):
            raise ValueError(f"q_raw_sorted shape {qr.shape} != ({n_rows}, 9)")
    out = np.empty(n_rows, dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.conformal_cdf_prob_up_q9_f64(
        ctypes.c_int64(n_rows),
        _ptr_or_null(q50),
        _ptr_or_null(qr),
        ctypes.c_double(float(q_beta)),
        _ptr_or_null(sc),
        _ptr_or_null(sm),
        _ptr_or_null(cl),
        _ptr_or_null(t64),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out


def build_base_and_static_q9_native(
    *,
    q50_base: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray,
    c_levels: np.ndarray,
    need_static: bool = True,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Fused OpenMP builder for `base_q_shifted` and optional fixed-q50 `q_static`."""
    lib = load_pareto_native()
    if lib is None:
        return None
    q50 = np.ascontiguousarray(q50_base, dtype=np.float64).reshape(-1)
    sc = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    sm = np.ascontiguousarray(s_med, dtype=np.float64).reshape(-1)
    cl = np.ascontiguousarray(c_levels, dtype=np.float64).reshape(-1)
    n_rows = q50.shape[0]
    if sc.shape[0] != n_rows or sm.shape[0] != n_rows or cl.shape[0] != 9:
        raise ValueError("build_base_and_static_q9_native shape mismatch")
    qr = None
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        qr = np.ascontiguousarray(q_raw_sorted, dtype=np.float64)
        if qr.ndim != 2 or qr.shape != (n_rows, 9):
            raise ValueError(f"q_raw_sorted shape {qr.shape} != ({n_rows}, 9)")
    base_q_sh = np.empty((n_rows, 9), dtype=np.float64)
    q_static = np.empty((n_rows, 9), dtype=np.float64) if need_static else None
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.build_base_and_static_q9_f64(
        ctypes.c_int64(n_rows),
        _ptr_or_null(q50),
        _ptr_or_null(qr),
        ctypes.c_double(float(q_beta)),
        _ptr_or_null(sc),
        _ptr_or_null(sm),
        _ptr_or_null(cl),
        _ptr_or_null(base_q_sh),
        _ptr_or_null(q_static),
        ctypes.c_int(nt),
    )
    return base_q_sh, q_static


def venn_abers_predict_minimax_native(
    *,
    unique_x: np.ndarray,
    gap_p0: np.ndarray,
    gap_p1: np.ndarray,
    tie_p0: np.ndarray,
    tie_p1: np.ndarray,
    scores: np.ndarray,
    threads: int | None = None,
) -> np.ndarray | None:
    """Parallel OpenMP Inductive Venn-Abers minimax probability lookup (0.0 ULP vs NumPy)."""
    lib = load_pareto_native()
    if lib is None:
        return None
    ux = np.ascontiguousarray(unique_x, dtype=np.float64).reshape(-1)
    gp0 = np.ascontiguousarray(gap_p0, dtype=np.float64).reshape(-1)
    gp1 = np.ascontiguousarray(gap_p1, dtype=np.float64).reshape(-1)
    tp0 = np.ascontiguousarray(tie_p0, dtype=np.float64).reshape(-1)
    tp1 = np.ascontiguousarray(tie_p1, dtype=np.float64).reshape(-1)
    sc = np.ascontiguousarray(scores, dtype=np.float64).reshape(-1)
    u_cnt = ux.shape[0]
    if (
        u_cnt <= 0
        or gp0.shape[0] != u_cnt + 1
        or gp1.shape[0] != u_cnt + 1
        or tp0.shape[0] != u_cnt
        or tp1.shape[0] != u_cnt
    ):
        raise ValueError("venn_abers_predict_minimax_native shape mismatch")
    out = np.empty(sc.shape[0], dtype=np.float64)
    nt = default_threads() if threads is None else max(1, int(threads))
    lib.venn_abers_predict_minimax_f64(
        ctypes.c_int64(sc.shape[0]),
        ctypes.c_int64(u_cnt),
        _ptr_or_null(ux),
        _ptr_or_null(gp0),
        _ptr_or_null(gp1),
        _ptr_or_null(tp0),
        _ptr_or_null(tp1),
        _ptr_or_null(sc),
        _ptr_or_null(out),
        ctypes.c_int(nt),
    )
    return out

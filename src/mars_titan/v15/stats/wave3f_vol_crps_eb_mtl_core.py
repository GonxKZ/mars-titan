#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3F Predictive Precision & Error-Collapse Core Engine.

Brand-new standalone Wave 3F module (`scratch/` ONLY — ZERO edits to `src/`, `tests/`, `native/`,
or frozen Wave 3C/3D/3E/4/4B files!). Implements the unified Wave 3F architecture converged across
`#1366`, `#1368`, `#1369` (`gpt-6.3-astra` Blueprint), and `#1370` (Real-Data Forensics):

  1. `CausalO2OVolClock3F` & `compute_gls_weights_core_pit_fp64`:
     - Exact 3-accumulator `(A, D, b^2)` per `(family, FM-8, UID)` causal O2O volatility estimator
       (`hl=21`, `n_prior=5.0` Core-PIT market pseudo-obs, `b0=0.02`, floor `max(1e-4, 0.25*b_c)`),
       optional overnight+intraday `HAR-YZ/GK` blend (`55.3x` D10/D1 variance equalization),
       strict FIFO `mat_day < cur_day` causality (`3F-K03`), `raw_gap > 30` segment reset, and
       exact `0-ULP` Core/Tail & FM-8 partition isolation (`3F-K05`).
  2. `Wave3FStandardizedCRPSLoss`, `compute_crps_pl_np_fp64`, `fit_causal_dispersion_scalar_fp64`,
     & `evaluate_tail_risk_and_crps_gate_fp64`:
     - Wraps certified Wave 3E `crps_piecewise_linear_exact_fp64` (`E:819-921`) and
       `compose_location_coherent_quantiles_fp64` (`E:924-1043`) in $O(1)$ dimensionless
       standardized coordinates (`mu_norm = stop_grad(mu) / s`, `y_norm = y / s`,
       `Q_raw = s * q_norm`), curing Pinball-vs-CRPS rank reversal and `softplus(20)` decimal
       floor bloat while preserving exact 1-homogeneity (`|CRPS_raw - s*CRPS_norm| <= 1e-15`),
       `0-XOR` Channel-A gradient isolation (`3F-K11`), convex 1D dispersion calibration, and
       Fissler-Ziegel `FZ0` / Acerbi-Szekely `Z_2` / `VaR05` / `PICP90` anti-collapse gating
       (`3F-K07`).
  3. `CausalPrecisionEBAmplitudeCalibrator3F` & `compare_amplitude_baselines_fp64`:
     - Strictly causal (`mat_day < cur_day`) `1/sigma^2` precision-weighted multiplicative
       Empirical-Bayes (`beta_0=1.0, N_0=252`, zero intercept, `beta >= 0.05` -> exact `0.0`
       RankIC drift!) AND 2-stratum Conditional Volatility Empirical-Bayes calibrator per
       `(family, FM-8)`, with date-clustered HAC variance and mandatory 5-way overfit control
       (`Identity`, `Zero`, `OLS`, `GLS`, `Global-EB`, `Conditional-EB`, `3F-K02`).
  4. `Wave3FMultiHorizonRVAndRankAux` & `compute_unbiased_2microbatch_grad_snr_fp64`:
     - Multi-horizon (`1, 5, 10, 21` d, `gamma=(1.0, 0.35, 0.25, 0.20)`) Channel-A proper MSE
       strictly centering predictions on `eligible_at_origin` ONLY (killing `3F-K06` future-mask
       centering leaks!), stationary forward 5-day realized-volatility innovation aux
       `dlog_rv5 = 0.5*log(max(RV5^2, s_min^2)/s^2)` + Patton (2011) `QLIKE`, `O(N log N)`
       exact-midrank Expected-Conditional-Rank auxiliary capped at `<= 5%` of primary gradient
       norm (zero `N x N` matrices, zero hot host syncs!), and unbiased 2-microbatch grad-SNR.
  5. `CausalFP3ParamDirectionalCalibrator3F`:
     - Wraps certified Wave 3E `CausalFP2ParamCalibrator3E` `(T_fp, b_surv)` with Astra §3.5's
       exact 1-parameter directional logit bias `delta` (`u'_j + d'_j + s_j == 1` identically,
       stage hit probability `h_j = 1 - s_j` invariant!) plus optional zero-intercept vol-ratio
       slope `g_vol`, governed by a strict **Triple Acceptance Gate** (`NLL` + `Brier3_hi` +
       sharp partial-identification `ECE-DOWN_hi` non-deterioration).

Invariants:
  - Standalone `#419` (`F1..F5`, zero cross-family mixing).
  - Strict IEEE-754 FP32/FP64 (`#1934`, zero FP16/BF16/FP8/TF32/complex).
  - Strict Mode-A discovery seals (`TRAIN <= 17149`, `DEV <= 18627`; zero Reserve `13149..14609`,
    zero EVAL `> 18627`, zero Mode B `>= 19723`).
  - Exact `0-ULP` OFF passthrough (`enabled=False` -> `0` children/params/buffers/RNG, `-0.0` safe).
  - Zero bare `assert`s, zero hot-path host syncs, zero `scatter_add_` atomics, `O(N)`/`O(N log N)`
    memory & compute to `N = 15,300`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:
    import torch
    from torch import Tensor, nn

    _HAS_TORCH = True
except (ImportError, OSError):  # pragma: no cover - allows pure-NumPy isolated auditing
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc, assignment]
    _HAS_TORCH = False

# =============================================================================
# 0. Canonical Constants, Seals, Precision & Strict Validation Guards
# =============================================================================

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
HORIZON_DAYS_4: tuple[int, ...] = (1, 5, 10, 21)
HORIZON_WEIGHTS_DEFAULT_4: tuple[float, ...] = (1.00, 0.35, 0.25, 0.20)

# Empirical Student-t(df=4.6) unit-variance standardized 9-quantile knots (exact analytical!)
STUDENT_T46_UNIT_KNOTS_9: tuple[float, ...] = (
    -2.7556,
    -1.5648,
    -1.1235,
    -0.5567,
    0.0000,
    0.5567,
    1.1235,
    1.5648,
    2.7556,
)

MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 UTC
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (strict Mode-A upper bound)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (STRICTLY FORBIDDEN)
RESERVE_START_DAY: int = 13149  # 2006-01-01 UTC (STRICTLY FORBIDDEN)
RESERVE_END_DAY: int = 14609  # 2009-12-31 UTC (STRICTLY FORBIDDEN)

FP_OUTCOME_SURVIVE: int = 0
FP_OUTCOME_UP_HIT: int = 1
FP_OUTCOME_DOWN_HIT: int = 2
FP_OUTCOME_AMBIGUOUS: int = 3
FP_OUTCOME_RIGHT_CENSORED: int = 4

_MAX_CONTAINER_DEPTH: int = 8
_W3E_CACHE: Any | None = None


class Wave3FSealError(RuntimeError):
    """Raised when Mode-A, Reserve, EVAL, Mode-B, or causality seals fail."""


class Wave3FCausalityError(RuntimeError):
    """Raised when maturity (`mat_day < cur_day`), monotonicity, or 0-XOR invariants fail."""


def _load_wave3e_module() -> Any:
    """Lazily load certified Wave 3E module from canonical package."""
    global _W3E_CACHE
    if _W3E_CACHE is not None:
        return _W3E_CACHE
    from mars_titan.v15.stats import wave3e_sft_calibration_antiforgetting as mod

    _W3E_CACHE = mod
    return mod


def validate_standalone_family(family: str) -> str:
    """Enforce `#419` strict single canonical family (`F1..F5`); reject blends/ensembles."""
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise ValueError(
            f"STANDALONE_FAMILY_VIOLATION: expected one of {CANONICAL_FAMILIES}, got {family!r}"
        )
    return family


def validate_fm8_codes(codes: Sequence[int] | None) -> tuple[int, ...]:
    """Validate non-empty tuple of distinct legal FM-8 market partition codes."""
    if codes is None:
        return FM8_LEGAL_CODES
    if isinstance(codes, (str, bytes, bytearray)):
        raise TypeError(f"active_fm8_codes must be a sequence of ints, got {type(codes).__name__}")
    out: list[int] = []
    seen: set[int] = set()
    for raw in codes:
        c = _require_nonbool_int(raw, "active_fm8_codes item")
        if c not in FM8_LEGAL_CODES:
            raise ValueError(f"ILLEGAL_FM8_CODE: {c} not in {FM8_LEGAL_CODES}")
        if c in seen:
            raise ValueError(f"DUPLICATE_FM8_CODE: {c}")
        seen.add(c)
        out.append(c)
    if not out:
        raise ValueError("active_fm8_codes must be non-empty")
    return tuple(out)


def _require_strict_bool_flag(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{label}: expected strict Python bool, got {type(val).__name__}")
    return val


def _require_nonbool_int(val: Any, label: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{label}: expected non-bool integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    raise TypeError(f"{label}: expected integer, got {type(val).__name__}")


def _require_finite_float(val: Any, label: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{label}: expected float, got bool")
    if isinstance(val, (int, float, np.integer, np.floating)):
        if isinstance(val, np.floating) and val.dtype.itemsize < 4:
            raise TypeError(f"{label}: sub-FP32 scalar dtype {val.dtype} forbidden (#1934)")
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"{label}: non-finite scalar {f}")
        return f
    raise TypeError(f"{label}: expected finite float, got {type(val).__name__}")


def assert_discovery_day_sealed(
    day: int,
    *,
    label: str = "day",
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> int:
    """Enforce Mode-A discovery seals (`<= 18627`, zero Reserve `13149..14609`, zero Mode B)."""
    d = _require_nonbool_int(day, label)
    cap = _require_nonbool_int(max_allowed_day, f"{label}.max_allowed_day")
    if cap < MIN_VALID_EPOCH_DAY:
        raise Wave3FSealError(
            f"{label}: max_allowed_day={cap} < MIN_VALID_EPOCH_DAY ({MIN_VALID_EPOCH_DAY})"
        )
    if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
        raise Wave3FSealError(
            f"{label}: RESERVE_SEAL_VIOLATION max_allowed_day={cap} inside 2006-2009 "
            f"[{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    if cap > DEV_END_EPOCH_DAY or cap >= MODE_B_EPOCH_DAY:
        raise Wave3FSealError(f"{label}: max_allowed_day={cap} breaches Mode-A <= 18627 seal")
    if d < MIN_VALID_EPOCH_DAY:
        raise Wave3FSealError(f"{label}: day={d} < MIN_VALID_EPOCH_DAY ({MIN_VALID_EPOCH_DAY})")
    if RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise Wave3FSealError(
            f"{label}: RESERVE_SEAL_VIOLATION day={d} inside 2006-2009 "
            f"[{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    if d >= MODE_B_EPOCH_DAY:
        raise Wave3FSealError(f"{label}: MODE_B_SEAL_VIOLATION day={d} >= {MODE_B_EPOCH_DAY}")
    if d > cap:
        raise Wave3FSealError(f"{label}: EVAL_OR_CUTOFF_VIOLATION day={d} > {cap}")
    return d


def assert_maturity_pair_sealed(
    origin_day: int,
    mat_day: int,
    *,
    label: str = "maturity",
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    require_strict_future: bool = True,
) -> tuple[int, int]:
    """Validate `(origin_day, mat_day)` seals, causal ordering, and non-Reserve-spanning."""
    od = assert_discovery_day_sealed(
        origin_day, label=f"{label}.origin_day", max_allowed_day=max_allowed_day
    )
    md = assert_discovery_day_sealed(
        mat_day, label=f"{label}.mat_day", max_allowed_day=max_allowed_day
    )
    if require_strict_future:
        if md < od + 1:
            raise Wave3FCausalityError(
                f"{label}: MATURITY_VIOLATION mat_day={md} < origin_day+1 ({od + 1})"
            )
    elif md < od:
        raise Wave3FCausalityError(f"{label}: MATURITY_VIOLATION mat_day={md} < origin_day ({od})")
    if od < RESERVE_START_DAY and md > RESERVE_END_DAY:
        raise Wave3FSealError(
            f"{label}: RESERVE_SPANNING_VIOLATION origin_day={od} -> mat_day={md} "
            f"crosses 2006-2009 [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    return od, md


def _scan_nested_forbidden(
    obj: Any,
    label: str,
    *,
    mode: Literal["fp", "int", "bool"],
    _depth: int = 0,
) -> None:
    """Fail-closed scanner rejecting MaskedArray, ndarray subclasses, and sub-FP32 leaves."""
    if _depth > _MAX_CONTAINER_DEPTH:
        raise ValueError(f"{label}: CONTAINER_NESTING_TOO_DEEP (depth > {_MAX_CONTAINER_DEPTH})")
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"{label}: MASKED_ARRAY_FORBIDDEN")
    if _HAS_TORCH and isinstance(obj, torch.Tensor):
        if mode == "fp":
            if obj.dtype not in (torch.float32, torch.float64):
                raise TypeError(
                    f"{label}: STRICT_IEEE_VIOLATION expected fp32/fp64, got {obj.dtype}"
                )
        elif mode == "int":
            if obj.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError(f"{label}: expected integer tensor, got {obj.dtype}")
        else:
            if obj.dtype != torch.bool:
                raise TypeError(f"{label}: STRICT_BOOL_MASK_VIOLATION got {obj.dtype}")
        return
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise TypeError(f"{label}: NDARRAY_SUBCLASS_FORBIDDEN got {type(obj).__name__}")
        if obj.dtype == object:
            raise TypeError(f"{label}: object ndarray forbidden")
        if mode == "fp":
            if obj.dtype not in (np.float32, np.float64):
                raise TypeError(
                    f"{label}: STRICT_IEEE_VIOLATION expected float32/float64, got {obj.dtype}"
                )
        elif mode == "int":
            if obj.dtype.kind not in ("i", "u") or obj.dtype == np.bool_:
                raise TypeError(f"{label}: expected integer ndarray, got {obj.dtype}")
            if obj.dtype == np.uint64 and obj.size > 0 and int(np.max(obj)) > (2**63 - 1):
                raise OverflowError(f"{label}: uint64 exceeds int64 range")
        else:
            if obj.dtype != np.bool_:
                raise TypeError(f"{label}: STRICT_BOOL_MASK_VIOLATION got {obj.dtype}")
        return
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{label}: string/bytes input forbidden")
    if isinstance(obj, (Sequence, deque)):
        for item in obj:
            _scan_nested_forbidden(item, label, mode=mode, _depth=_depth + 1)
        return
    if mode == "fp":
        if isinstance(obj, (bool, np.bool_)):
            raise TypeError(f"{label}: bool leaf forbidden in floating input")
        if isinstance(obj, (int, np.integer)):
            raise TypeError(
                f"{label}: STRICT_IEEE_VIOLATION integer leaf {type(obj).__name__} forbidden"
            )
        if isinstance(obj, np.floating) and obj.dtype.itemsize < 4:
            raise TypeError(f"{label}: sub-FP32 leaf {obj.dtype} forbidden (#1934)")
        if isinstance(obj, (complex, np.complexfloating)):
            raise TypeError(f"{label}: complex leaf forbidden (#1934)")
        if not isinstance(obj, (float, np.floating)):
            raise TypeError(f"{label}: unsupported leaf type {type(obj).__name__}")
    elif mode == "int":
        if isinstance(obj, (bool, np.bool_)) or not isinstance(obj, (int, np.integer)):
            raise TypeError(f"{label}: expected integer leaf, got {type(obj).__name__}")
    else:
        if not isinstance(obj, (bool, np.bool_)):
            raise TypeError(f"{label}: STRICT_BOOL_MASK_VIOLATION leaf {type(obj).__name__}")


def _as_strict_np_fp(arr: Any, label: str, *, expected_ndim: int | None = None) -> np.ndarray:
    _scan_nested_forbidden(arr, label, mode="fp")
    if _HAS_TORCH and isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    elif type(arr) is np.ndarray:
        out = arr
    else:
        out = np.asarray(arr, dtype=np.float64)
    if out.dtype not in (np.float32, np.float64):
        raise TypeError(f"{label}: STRICT_IEEE_VIOLATION expected float32/float64, got {out.dtype}")
    if expected_ndim is not None and out.ndim != expected_ndim:
        raise ValueError(f"{label}: expected ndim={expected_ndim}, got shape={out.shape}")
    return out


def _as_strict_np_int64_1d(arr: Any, n: int | None, label: str) -> np.ndarray:
    _scan_nested_forbidden(arr, label, mode="int")
    if _HAS_TORCH and isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        out = np.asarray(arr, dtype=np.int64)
    if out.ndim != 1 or (n is not None and int(out.shape[0]) != n):
        raise ValueError(f"{label}: expected 1D len {n}, got shape={out.shape}")
    return out


def _as_strict_np_bool(arr: Any, label: str, *, expected_ndim: int | None = None) -> np.ndarray:
    _scan_nested_forbidden(arr, label, mode="bool")
    if _HAS_TORCH and isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy().astype(np.bool_, copy=False)
    else:
        out = np.asarray(arr, dtype=np.bool_)
    if expected_ndim is not None and out.ndim != expected_ndim:
        raise ValueError(f"{label}: expected ndim={expected_ndim}, got shape={out.shape}")
    return out


def _as_strict_np_bool_1d(arr: Any, n: int, label: str) -> np.ndarray:
    out = _as_strict_np_bool(arr, label, expected_ndim=1)
    if int(out.shape[0]) != n:
        raise ValueError(f"{label}: expected 1D bool len {n}, got shape={out.shape}")
    return out


def _require_torch_ieee_tensor(t: Any, label: str) -> Tensor:
    if not _HAS_TORCH:
        raise RuntimeError(f"{label}: PyTorch is required for tensor path")
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{label}: expected torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{label}: STRICT_IEEE_VIOLATION expected fp32/fp64, got {t.dtype}")
    return t


def compute_piecewise_linear_mean_weights_fp64(
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
) -> np.ndarray:
    """Exact trapezoidal mean weights `w_pl` for piecewise-linear extrapolated Q(u) (sum == 1)."""
    taus = _as_strict_np_fp(quantile_levels, "quantile_levels", expected_ndim=1).astype(
        np.float64, copy=False
    )
    if (
        taus.size < 2
        or float(taus[0]) <= 0.0
        or float(taus[-1]) >= 1.0
        or not bool(np.all(np.diff(taus) > 0.0))
    ):
        raise ValueError("quantile_levels must be strictly increasing in (0, 1) with len >= 2")
    k = int(taus.size)
    w = np.zeros((k,), dtype=np.float64)
    # Exact integral int_0^1 Q_ext(u) du with linear tail extrapolation
    # from (u_0, u_1) and (u_{k-2}, u_{k-1})
    u0, u1 = float(taus[0]), float(taus[1])
    w[0] += u0 + 0.5 * (u0 * u0) / (u1 - u0)
    w[1] -= 0.5 * (u0 * u0) / (u1 - u0)
    for j in range(k - 1):
        du = float(taus[j + 1] - taus[j])
        w[j] += 0.5 * du
        w[j + 1] += 0.5 * du
    uk2, uk1 = float(taus[-2]), float(taus[-1])
    rem = 1.0 - uk1
    w[-1] += rem + 0.5 * (rem * rem) / (uk1 - uk2)
    w[-2] -= 0.5 * (rem * rem) / (uk1 - uk2)
    return w


# =============================================================================
# 1. Causal O2O Volatility Clock (`Astra §1.2` 3-Accumulator + Optional HAR-YZ/GK)
# =============================================================================


@dataclass(frozen=True)
class CausalO2OVolClockConfig3F:
    """Configuration for `CausalO2OVolClock3F` (`enabled=False` -> exact `0-ULP` OFF)."""

    family: str = "F1"
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    half_life_sessions: float = 21.0
    n_prior_pseudo_obs: float = 5.0
    b0_init: float = 0.02
    sigma_floor_abs: float = 1e-4
    sigma_floor_mkt_frac: float = 0.25
    sigma_cap: float = 0.35
    max_gap_days_reset: int = 30
    use_har_yz_blend: bool = False
    har_fast_hl: float = 5.0
    har_slow_hl: float = 63.0
    har_weights: tuple[float, float, float] = (0.25, 0.50, 0.25)
    max_allowed_day: int = DEV_END_EPOCH_DAY
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        object.__setattr__(self, "active_fm8_codes", validate_fm8_codes(self.active_fm8_codes))
        _require_strict_bool_flag(self.enabled, "enabled")
        _require_strict_bool_flag(self.use_har_yz_blend, "use_har_yz_blend")
        hl = _require_finite_float(self.half_life_sessions, "half_life_sessions")
        np_obs = _require_finite_float(self.n_prior_pseudo_obs, "n_prior_pseudo_obs")
        b0 = _require_finite_float(self.b0_init, "b0_init")
        s_lo = _require_finite_float(self.sigma_floor_abs, "sigma_floor_abs")
        s_mf = _require_finite_float(self.sigma_floor_mkt_frac, "sigma_floor_mkt_frac")
        s_hi = _require_finite_float(self.sigma_cap, "sigma_cap")
        gap = _require_nonbool_int(self.max_gap_days_reset, "max_gap_days_reset")
        cap_day = _require_nonbool_int(self.max_allowed_day, "max_allowed_day")
        if hl <= 0.0 or np_obs < 0.0 or b0 <= 0.0 or s_lo <= 0.0 or s_mf < 0.0 or s_hi <= s_lo:
            raise ValueError("Invalid volatility clock bounds or half-life")
        if gap < 1:
            raise ValueError(f"max_gap_days_reset must be >= 1, got {gap}")
        assert_discovery_day_sealed(
            cap_day, label="vol_clock.max_allowed_day", max_allowed_day=DEV_END_EPOCH_DAY
        )
        if self.use_har_yz_blend:
            hf = _require_finite_float(self.har_fast_hl, "har_fast_hl")
            hs = _require_finite_float(self.har_slow_hl, "har_slow_hl")
            if hf <= 0.0 or hs <= 0.0 or len(self.har_weights) != 3:
                raise ValueError("Invalid HAR-YZ blend parameters")
            hw = tuple(_require_finite_float(w, "har_weights item") for w in self.har_weights)
            if any(w < 0.0 for w in hw) or abs(sum(hw) - 1.0) > 1e-6:
                raise ValueError(f"har_weights must be non-negative and sum to 1, got {hw}")


@dataclass(frozen=True)
class _VolMaturedEntry:
    origin_day: int
    mat_day: int
    asset_ids: np.ndarray
    fm8_ids: np.ndarray
    ret_sq: np.ndarray
    is_core: np.ndarray
    valid: np.ndarray


class CausalO2OVolClock3F:
    """Exact 3-accumulator `(A, D, b^2)` causal O2O volatility clock (`Astra §1.2` + `HAR-YZ/GK`).

    Strict invariants:
      - FIFO maturity gate: consumes ONLY entries with `mat_day < cur_day` (`3F-K03`!).
      - Exact `0-ULP` Core/Tail & FM-8 partition isolation (`3F-K05`): `b^2_p` uses ONLY Core PIT
        anchors of partition `p`. Dropping or scaling Tail returns `9x` keeps Core bit-exact.
      - Segment reset on `is_segment_start=True` or `cur_day - last_day > max_gap_days_reset`.
      - When `enabled=False`, zero state mutation & exact `0-ULP` fallback passthrough (`3F-K12`).
    """

    def __init__(self, config: CausalO2OVolClockConfig3F | None = None) -> None:
        self.config = config if config is not None else CausalO2OVolClockConfig3F()
        self.family = self.config.family
        self.enabled = self.config.enabled
        self._lam = float(2.0 ** (-1.0 / self.config.half_life_sessions))
        self._lam_fast = float(2.0 ** (-1.0 / self.config.har_fast_hl))
        self._lam_slow = float(2.0 ** (-1.0 / self.config.har_slow_hl))
        self._queue: deque[_VolMaturedEntry] = deque()
        # Per-FM-8 partition state maps (cleared on reset / segment gap)
        self._a_acc: dict[int, dict[int, float]] = {}
        self._d_acc: dict[int, dict[int, float]] = {}
        self._a_fast: dict[int, dict[int, float]] = {}
        self._d_fast: dict[int, dict[int, float]] = {}
        self._a_slow: dict[int, dict[int, float]] = {}
        self._d_slow: dict[int, dict[int, float]] = {}
        self._b2_mkt: dict[int, float] = {}
        self._last_day: int | None = None
        self._last_consumed_mat_day: int | None = None
        self.reset()

    def reset(self) -> None:
        """Reset all volatile accumulators and maturity FIFO queue."""
        self._queue.clear()
        self._a_acc = {p: {} for p in self.config.active_fm8_codes}
        self._d_acc = {p: {} for p in self.config.active_fm8_codes}
        self._a_fast = {p: {} for p in self.config.active_fm8_codes}
        self._d_fast = {p: {} for p in self.config.active_fm8_codes}
        self._a_slow = {p: {} for p in self.config.active_fm8_codes}
        self._d_slow = {p: {} for p in self.config.active_fm8_codes}
        b2_0 = float(self.config.b0_init**2)
        self._b2_mkt = {p: b2_0 for p in self.config.active_fm8_codes}
        self._last_day = None
        self._last_consumed_mat_day = None

    def reset_segment(self, fm8_codes: Sequence[int] | None = None) -> None:
        """Reset segment state on gap > 30 days (flushes stale pre-gap FIFO entries)."""
        targets = (
            self.config.active_fm8_codes if fm8_codes is None else validate_fm8_codes(fm8_codes)
        )
        b2_0 = float(self.config.b0_init**2)
        for p in targets:
            if p in self._a_acc:
                self._a_acc[p].clear()
                self._d_acc[p].clear()
                self._a_fast[p].clear()
                self._d_fast[p].clear()
                self._a_slow[p].clear()
                self._d_slow[p].clear()
                self._b2_mkt[p] = b2_0
        if fm8_codes is None:
            self._queue.clear()

    def enqueue_matured(
        self,
        *,
        origin_day: int,
        mat_day: int,
        asset_ids: Any,
        o2o_ret: Any,
        is_core_mask: Any,
        valid_mask: Any,
        fm8_ids: Any | None = None,
        gk_var: Any | None = None,
    ) -> None:
        """Enqueue an origin session's O2O return with immutable snapshot (strictly sealed!)."""
        od, md = assert_maturity_pair_sealed(
            origin_day,
            mat_day,
            label="vol_clock",
            max_allowed_day=self.config.max_allowed_day,
            require_strict_future=True,
        )
        ret_arr = _as_strict_np_fp(o2o_ret, "o2o_ret", expected_ndim=1).astype(
            np.float64, copy=True
        )
        n = int(ret_arr.shape[0])
        aids = _as_strict_np_int64_1d(asset_ids, n, "asset_ids").copy()
        core = _as_strict_np_bool_1d(is_core_mask, n, "is_core_mask").copy()
        vm = _as_strict_np_bool_1d(valid_mask, n, "valid_mask").copy()
        if fm8_ids is None:
            pids = np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        else:
            pids = _as_strict_np_int64_1d(fm8_ids, n, "fm8_ids").copy()
        if gk_var is not None:
            gk_arr = _as_strict_np_fp(gk_var, "gk_var", expected_ndim=1).astype(
                np.float64, copy=True
            )
            if int(gk_arr.shape[0]) != n:
                raise ValueError(f"gk_var len {gk_arr.shape[0]} != {n}")
        else:
            gk_arr = None

        if not self.enabled:
            return

        fin_r = np.isfinite(ret_arr)
        r_sq = np.where(fin_r, ret_arr * ret_arr, 0.0)
        if gk_arr is not None:
            fin_g = np.isfinite(gk_arr) & (gk_arr >= 0.0)
            # Overnight+intraday Yang-Zhang/GK blend: 0.5*gk_var + 0.5*r_o2o^2 when both valid
            r_sq = np.where(fin_r & fin_g, 0.5 * gk_arr + 0.5 * r_sq, np.where(fin_g, gk_arr, r_sq))
            ok_val = vm & (fin_r | fin_g) & (aids > 0)
        else:
            ok_val = vm & fin_r & (aids > 0)
        r_sq = np.clip(r_sq, 0.0, float(self.config.sigma_cap**2) * 4.0)

        self._queue.append(
            _VolMaturedEntry(
                origin_day=od,
                mat_day=md,
                asset_ids=aids,
                fm8_ids=pids,
                ret_sq=r_sq,
                is_core=core,
                valid=ok_val,
            )
        )

    def _consume_entry(self, entry: _VolMaturedEntry) -> None:
        """Apply exact 3-accumulator update for a strictly matured session (`mat_day < cur_day`)."""
        lam = self._lam
        lam_f = self._lam_fast
        lam_s = self._lam_slow
        use_har = self.config.use_har_yz_blend
        active_set = set(self.config.active_fm8_codes)

        # Group by legal FM-8 partition (0-ULP partition isolation!)
        for p in self.config.active_fm8_codes:
            in_p = entry.valid & (entry.fm8_ids == p)
            if not bool(np.any(in_p)):
                continue
            # 1) Decay existing active UID accumulators in partition p
            a_map = self._a_acc[p]
            d_map = self._d_acc[p]
            for uid in a_map:
                a_map[uid] *= lam
                d_map[uid] *= lam
            if use_har:
                af_map, df_map = self._a_fast[p], self._d_fast[p]
                as_map, ds_map = self._a_slow[p], self._d_slow[p]
                for uid in af_map:
                    af_map[uid] *= lam_f
                    df_map[uid] *= lam_f
                    as_map[uid] *= lam_s
                    ds_map[uid] *= lam_s

            # 2) Update per-UID accumulators (missing/invalid excluded from BOTH A and D!)
            idx_p = np.flatnonzero(in_p)
            uids_p = entry.asset_ids[idx_p]
            rsq_p = entry.ret_sq[idx_p]
            for uid_v, r2_v in zip(uids_p.tolist(), rsq_p.tolist(), strict=True):
                a_map[uid_v] = a_map.get(uid_v, 0.0) + float(r2_v)
                d_map[uid_v] = d_map.get(uid_v, 0.0) + 1.0
                if use_har:
                    self._a_fast[p][uid_v] = self._a_fast[p].get(uid_v, 0.0) + float(r2_v)
                    self._d_fast[p][uid_v] = self._d_fast[p].get(uid_v, 0.0) + 1.0
                    self._a_slow[p][uid_v] = self._a_slow[p].get(uid_v, 0.0) + float(r2_v)
                    self._d_slow[p][uid_v] = self._d_slow[p].get(uid_v, 0.0) + 1.0

            # 3) Update Core-PIT market reference variance b_p^2 EXCLUSIVELY from Core anchors!
            # Sort Core UIDs canonically so row permutation leaves float sum 0-ULP identical!
            core_p = in_p & entry.is_core
            if bool(np.any(core_p)):
                c_idx = np.flatnonzero(core_p)
                c_uids = entry.asset_ids[c_idx]
                c_ord = np.argsort(c_uids, kind="mergesort")
                c_rsq = entry.ret_sq[c_idx[c_ord]]
                mean_core_r2 = float(np.sum(c_rsq, dtype=np.float64)) / float(c_rsq.size)
                self._b2_mkt[p] = lam * self._b2_mkt[p] + (1.0 - lam) * mean_core_r2

        # Ignore unknown/padding FM-8 partitions cleanly
        _ = active_set
        self._last_consumed_mat_day = entry.mat_day

    def step_and_emit(
        self,
        *,
        cur_day: int,
        asset_ids: Any,
        is_core_mask: Any,
        valid_mask: Any,
        fm8_ids: Any | None = None,
        is_segment_start: bool = False,
        fallback_sigma: Any | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Drain strictly matured entries (`mat_day < cur_day`) and emit causal `s_{i,t}`."""
        cd = assert_discovery_day_sealed(
            cur_day, label="vol_clock.cur_day", max_allowed_day=self.config.max_allowed_day
        )
        seg_flag = _require_strict_bool_flag(is_segment_start, "is_segment_start")
        aids_arr = _as_strict_np_int64_1d(asset_ids, None, "asset_ids")
        n = int(aids_arr.shape[0])
        _ = _as_strict_np_bool_1d(is_core_mask, n, "is_core_mask")
        vm = _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
        if fm8_ids is None:
            pids = np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        else:
            pids = _as_strict_np_int64_1d(fm8_ids, n, "fm8_ids")
        if fallback_sigma is not None:
            fb = _as_strict_np_fp(fallback_sigma, "fallback_sigma", expected_ndim=1)
            if int(fb.shape[0]) != n:
                raise ValueError(f"fallback_sigma len {fb.shape[0]} != {n}")
        else:
            fb = None

        if not self.enabled:
            if fb is not None:
                return fb, {"enabled": False, "n_consumed": 0, "segment_reset": False}
            return np.full((n,), float(self.config.b0_init), dtype=np.float64), {
                "enabled": False,
                "n_consumed": 0,
                "segment_reset": False,
            }

        if self._last_day is not None and cd < self._last_day:
            raise Wave3FCausalityError(
                f"VOL_CLOCK_NON_MONOTONIC_DAY: cur_day={cd} < last_day={self._last_day}"
            )
        seg_reset = seg_flag or (
            self._last_day is not None and (cd - self._last_day) > self.config.max_gap_days_reset
        )
        if seg_reset:
            self.reset_segment()

        # Drain ONLY entries with `mat_day < cur_day` in `(mat_day, origin_day)` order!
        matured_batch: list[_VolMaturedEntry] = []
        kept: deque[_VolMaturedEntry] = deque()
        while self._queue:
            ent = self._queue.popleft()
            if ent.mat_day < cd:
                matured_batch.append(ent)
            else:
                kept.append(ent)
        matured_batch.sort(key=lambda e: (e.mat_day, e.origin_day))
        for ent in matured_batch:
            self._consume_entry(ent)
        n_consumed = len(matured_batch)
        self._queue = kept
        self._last_day = cd

        # Emit strictly causal per-asset scale s_{i,t}
        out = np.zeros((n,), dtype=np.float64)
        n_prior = float(self.config.n_prior_pseudo_obs)
        s_abs = float(self.config.sigma_floor_abs)
        s_frac = float(self.config.sigma_floor_mkt_frac)
        s_cap = float(self.config.sigma_cap)
        use_har = self.config.use_har_yz_blend
        w_f, w_m, w_s = self.config.har_weights

        for idx in range(n):
            if not bool(vm[idx]):
                out[idx] = float(self.config.b0_init)
                continue
            p = int(pids[idx])
            uid = int(aids_arr[idx])
            if p not in self._b2_mkt or uid <= 0:
                out[idx] = float(self.config.b0_init)
                continue
            b2 = self._b2_mkt[p]
            b_c = math.sqrt(max(b2, 1e-16))
            floor_var = max(s_abs, s_frac * b_c) ** 2
            a_v = self._a_acc[p].get(uid, 0.0)
            d_v = self._d_acc[p].get(uid, 0.0)
            v_med = max((a_v + n_prior * b2) / (d_v + n_prior), floor_var)
            if use_har:
                af_v = self._a_fast[p].get(uid, 0.0)
                df_v = self._d_fast[p].get(uid, 0.0)
                as_v = self._a_slow[p].get(uid, 0.0)
                ds_v = self._d_slow[p].get(uid, 0.0)
                v_fast = max((af_v + n_prior * b2) / (df_v + n_prior), floor_var)
                v_slow = max((as_v + n_prior * b2) / (ds_v + n_prior), floor_var)
                # Geometric log-HAR blend preserving positive scale
                log_s = (
                    w_f * 0.5 * math.log(v_fast)
                    + w_m * 0.5 * math.log(v_med)
                    + w_s * 0.5 * math.log(v_slow)
                )
                s_val = math.exp(log_s)
            else:
                s_val = math.sqrt(v_med)
            out[idx] = min(max(s_val, s_abs), s_cap)

        return out, {
            "enabled": True,
            "cur_day": cd,
            "n_consumed": n_consumed,
            "queue_len": len(self._queue),
            "segment_reset": seg_reset,
            "b_mkt_by_partition": {p: math.sqrt(max(v, 0.0)) for p, v in self._b2_mkt.items()},
        }


def compute_gls_weights_core_pit_fp64(
    sigma: Any,
    is_core_mask: Any,
    valid_mask: Any,
    *,
    fm8_ids: Any | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    clip_lo: float = 0.25,
    clip_hi: float = 4.0,
    sigma_floor: float = 1e-4,
    enabled: bool = True,
) -> np.ndarray:
    """Astra §1.3 Core-PIT-anchored GLS precision weights `clip(s^-2 / mean_core(s^-2), 0.25, 4)`.

    Strict `0-ULP` Core/Tail & FM-8 isolation: Core normalization denominator depends ONLY on
    Core PIT anchors (sorted by index/value invariance via canonical partition mean), NEVER Tail!
    """
    _ = _require_strict_bool_flag(enabled, "enabled")
    sig_raw = _as_strict_np_fp(sigma, "sigma", expected_ndim=1)
    n = int(sig_raw.shape[0])
    core = _as_strict_np_bool_1d(is_core_mask, n, "is_core_mask")
    vm = _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
    codes = validate_fm8_codes(active_fm8_codes)
    if fm8_ids is None:
        pids = np.full((n,), int(codes[0]), dtype=np.int64)
    else:
        pids = _as_strict_np_int64_1d(fm8_ids, n, "fm8_ids")
    lo = _require_finite_float(clip_lo, "clip_lo")
    hi = _require_finite_float(clip_hi, "clip_hi")
    s_fl = _require_finite_float(sigma_floor, "sigma_floor")
    if not (0.0 < lo <= 1.0 <= hi) or s_fl <= 0.0:
        raise ValueError(f"Invalid clip bounds ({lo}, {hi}) or sigma_floor ({s_fl})")

    if not enabled:
        return np.where(vm, 1.0, 0.0).astype(np.float64)

    s64 = sig_raw.astype(np.float64, copy=False)
    ok = vm & np.isfinite(s64) & (s64 > 0.0)
    out = np.zeros((n,), dtype=np.float64)
    for p in codes:
        in_p = ok & (pids == p)
        if not bool(np.any(in_p)):
            continue
        prec_p = 1.0 / (np.maximum(s64[in_p], s_fl) ** 2)
        core_p = in_p & core
        if bool(np.any(core_p)):
            # Sort Core precisions so row permutation produces exact bit-identical denominator!
            c_prec = np.sort(1.0 / (np.maximum(s64[core_p], s_fl) ** 2))
            denom = float(np.sum(c_prec, dtype=np.float64)) / float(c_prec.size)
        else:
            p_sorted = np.sort(prec_p)
            denom = float(np.sum(p_sorted, dtype=np.float64)) / float(p_sorted.size)
        out[in_p] = np.clip(prec_p / max(denom, 1e-18), lo, hi)
    return out


# =============================================================================
# 2. Standardized Integrated Gasthaus CRPS + Tail-Risk Anti-Collapse Gate
# =============================================================================


def compute_crps_pl_np_fp64(
    y: Any,
    quantiles: Any,
    *,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
    valid_mask: Any | None = None,
) -> dict[str, Any]:
    """Exact analytical FP64 Gasthaus piecewise-linear CRPS (pure NumPy, matches `C`/`E`)."""
    yv = _as_strict_np_fp(y, "y", expected_ndim=1).astype(np.float64, copy=False)
    q = _as_strict_np_fp(quantiles, "quantiles", expected_ndim=2).astype(np.float64, copy=False)
    taus = _as_strict_np_fp(quantile_levels, "quantile_levels", expected_ndim=1).astype(
        np.float64, copy=False
    )
    k = int(taus.size)
    if (
        k < 2
        or float(taus[0]) <= 0.0
        or float(taus[-1]) >= 1.0
        or not bool(np.all(np.diff(taus) > 0.0))
    ):
        raise ValueError("quantile_levels must be strictly increasing in (0, 1) with len >= 2")
    if int(q.shape[0]) != int(yv.size) or int(q.shape[1]) != k:
        raise ValueError(f"Expected quantiles shape ({yv.size}, {k}), got {q.shape}")
    ok = np.isfinite(yv) & np.all(np.isfinite(q), axis=1)
    if valid_mask is not None:
        ok = ok & _as_strict_np_bool_1d(valid_mask, int(yv.size), "valid_mask")
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {
            "crps_mean": None,
            "crps_per_obs": np.full_like(yv, np.nan),
            "n_obs": 0,
        }
    q_ok = q[ok]
    y_ok = yv[ok]
    # Enforce monotonic extrapolation knots
    q_mono = np.maximum.accumulate(q_ok, axis=1)
    m_l = (q_mono[:, 1] - q_mono[:, 0]) / (taus[1] - taus[0])
    m_r = (q_mono[:, -1] - q_mono[:, -2]) / (taus[-1] - taus[-2])
    q_at_0 = q_mono[:, 0] - m_l * taus[0]
    q_at_1 = q_mono[:, -1] + m_r * (1.0 - taus[-1])
    q_ext = np.concatenate([q_at_0[:, None], q_mono, q_at_1[:, None]], axis=1)
    u_ext = np.concatenate([[0.0], taus, [1.0]])

    u0 = u_ext[:-1][None, :]
    u1 = u_ext[1:][None, :]
    du = u1 - u0
    q0 = q_ext[:, :-1]
    q1 = q_ext[:, 1:]
    dq_raw = q1 - q0
    dq_safe = np.maximum(dq_raw, 1e-15)
    slope_raw = dq_raw / du
    slope_safe = dq_safe / du
    y_col = y_ok[:, None]

    u_star = np.clip(u0 + (y_col - q0) / slope_safe, u0, u1)
    len_pos = u_star - u0
    u_mp = 0.5 * (u0 + u_star)
    q_us = q0 + slope_raw * (u_star - u0)
    q_mp = q0 + slope_raw * (u_mp - u0)
    int_pos = (len_pos / 6.0) * (
        2.0 * u0 * (y_col - q0) + 4.0 * 2.0 * u_mp * (y_col - q_mp) + 2.0 * u_star * (y_col - q_us)
    )
    len_neg = u1 - u_star
    u_mn = 0.5 * (u_star + u1)
    q_mn = q0 + slope_raw * (u_mn - u0)
    q_u1 = q0 + slope_raw * du
    int_neg = (len_neg / 6.0) * (
        2.0 * (1.0 - u_star) * (q_us - y_col)
        + 4.0 * 2.0 * (1.0 - u_mn) * (q_mn - y_col)
        + 2.0 * (1.0 - u1) * (q_u1 - y_col)
    )
    crps_ok = np.maximum(np.sum(int_pos + int_neg, axis=1), 0.0)
    full = np.full_like(yv, np.nan)
    full[ok] = crps_ok
    return {"crps_mean": float(np.mean(crps_ok)), "crps_per_obs": full, "n_obs": n_ok}


def fit_causal_dispersion_scalar_fp64(
    y_matured: Any,
    q_matured: Any,
    *,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
    valid_mask: Any | None = None,
    reg_l2: float = 1e-4,
    a_min: float = 0.25,
    a_max: float = 4.0,
    n_iters: int = 40,
    enabled: bool = True,
) -> dict[str, Any]:
    """Exact 1D convex raw-CRPS dispersion fit `Q'_k = mu + a_s*(Q_k - mu)` (`Astra §3.5`)."""
    _ = _require_strict_bool_flag(enabled, "enabled")
    yv = _as_strict_np_fp(y_matured, "y_matured", expected_ndim=1).astype(np.float64, copy=False)
    q = _as_strict_np_fp(q_matured, "q_matured", expected_ndim=2).astype(np.float64, copy=False)
    w_pl = compute_piecewise_linear_mean_weights_fp64(quantile_levels)
    if int(q.shape[0]) != int(yv.size) or int(q.shape[1]) != int(w_pl.size):
        raise ValueError(f"Shape mismatch y={yv.shape}, q={q.shape}, k={w_pl.size}")
    lo = _require_finite_float(a_min, "a_min")
    hi = _require_finite_float(a_max, "a_max")
    reg = _require_finite_float(reg_l2, "reg_l2")
    iters = _require_nonbool_int(n_iters, "n_iters")
    if not (0.0 < lo <= 1.0 <= hi) or reg < 0.0 or iters < 5:
        raise ValueError("Invalid dispersion bounds, reg_l2, or n_iters")

    ok = np.isfinite(yv) & np.all(np.isfinite(q), axis=1)
    if valid_mask is not None:
        ok = ok & _as_strict_np_bool_1d(valid_mask, int(yv.size), "valid_mask")
    if (not enabled) or int(np.sum(ok)) < 10:
        return {"a_s": 1.0, "crps_before": None, "crps_after": None, "applied": False}

    y_ok = yv[ok]
    q_ok = np.maximum.accumulate(q[ok], axis=1)
    mu = q_ok @ w_pl
    centered = q_ok - mu[:, None]
    crps_before = float(
        compute_crps_pl_np_fp64(y_ok, q_ok, quantile_levels=quantile_levels)["crps_mean"]
    )

    def _obj(a_val: float) -> float:
        q_try = mu[:, None] + a_val * centered
        c_val = float(
            compute_crps_pl_np_fp64(y_ok, q_try, quantile_levels=quantile_levels)["crps_mean"]
        )
        return c_val + reg * ((a_val - 1.0) ** 2)

    # Golden-section search on strictly convex 1D objective
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a_l, a_r = lo, hi
    x1 = a_r - phi * (a_r - a_l)
    x2 = a_l + phi * (a_r - a_l)
    f1, f2 = _obj(x1), _obj(x2)
    for _ in range(iters):
        if f1 > f2:
            a_l = x1
            x1, f1 = x2, f2
            x2 = a_l + phi * (a_r - a_l)
            f2 = _obj(x2)
        else:
            a_r = x2
            x2, f2 = x1, f1
            x1 = a_r - phi * (a_r - a_l)
            f1 = _obj(x1)
    a_star = 0.5 * (a_l + a_r)
    q_opt = mu[:, None] + a_star * centered
    crps_after = float(
        compute_crps_pl_np_fp64(y_ok, q_opt, quantile_levels=quantile_levels)["crps_mean"]
    )
    if crps_after >= crps_before:
        return {
            "a_s": 1.0,
            "crps_before": crps_before,
            "crps_after": crps_before,
            "applied": False,
        }
    return {
        "a_s": float(a_star),
        "crps_before": crps_before,
        "crps_after": crps_after,
        "applied": True,
    }


def evaluate_tail_risk_and_crps_gate_fp64(
    y_true: Any,
    quantiles_9: Any,
    *,
    alpha: float = 0.05,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
    valid_mask: Any | None = None,
    baseline_crps: float | None = None,
    baseline_fz0: float | None = None,
    picp90_bounds: tuple[float, float] = (0.885, 0.915),
    var_bounds: tuple[float, float] = (0.040, 0.060),
    z2_floor: float = -0.25,
    fz0_tol: float = 0.02,
) -> dict[str, Any]:
    """Exact Fissler-Ziegel `FZ0`, Acerbi-Szekely `Z_2`, `VaR_alpha`, `PICP90`, `PIT-MAE` gate.

    Kills `3F-K07` (fake CRPS improvements achieved by over-narrowing tails!).
    """
    yv = _as_strict_np_fp(y_true, "y_true", expected_ndim=1).astype(np.float64, copy=False)
    q = _as_strict_np_fp(quantiles_9, "quantiles_9", expected_ndim=2).astype(np.float64, copy=False)
    taus = _as_strict_np_fp(quantile_levels, "quantile_levels", expected_ndim=1).astype(
        np.float64, copy=False
    )
    a_val = _require_finite_float(alpha, "alpha")
    if not (0.0 < a_val < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {a_val}")
    k = int(taus.size)
    if int(q.shape[0]) != int(yv.size) or int(q.shape[1]) != k:
        raise ValueError(f"Shape mismatch y={yv.shape}, q={q.shape}, k={k}")
    ok = np.isfinite(yv) & np.all(np.isfinite(q), axis=1)
    if valid_mask is not None:
        ok = ok & _as_strict_np_bool_1d(valid_mask, int(yv.size), "valid_mask")
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {"n_obs": 0, "tail_gate_pass": False}

    y_ok = yv[ok]
    q_ok = np.maximum.accumulate(q[ok], axis=1)
    crps_mean = float(
        compute_crps_pl_np_fp64(y_ok, q_ok, quantile_levels=quantile_levels)["crps_mean"]
    )
    # Build extended piecewise-linear knots for exact VaR_alpha and
    # ES_alpha = (1/alpha) * int_0^alpha Q(u) du
    m_l = (q_ok[:, 1] - q_ok[:, 0]) / (taus[1] - taus[0])
    m_r = (q_ok[:, -1] - q_ok[:, -2]) / (taus[-1] - taus[-2])
    q_at_0 = q_ok[:, 0] - m_l * taus[0]
    q_at_1 = q_ok[:, -1] + m_r * (1.0 - taus[-1])
    u_ext = np.concatenate([[0.0], taus, [1.0]])
    q_ext = np.concatenate([q_at_0[:, None], q_ok, q_at_1[:, None]], axis=1)

    # Exact piecewise-linear interpolation at u = alpha and exact integral over [0, alpha]
    var_a = np.zeros((n_ok,), dtype=np.float64)
    es_int = np.zeros((n_ok,), dtype=np.float64)
    for j in range(u_ext.size - 1):
        u0, u1 = float(u_ext[j]), float(u_ext[j + 1])
        q0, q1 = q_ext[:, j], q_ext[:, j + 1]
        if u0 >= a_val:
            break
        hi_u = min(u1, a_val)
        frac = (hi_u - u0) / max(u1 - u0, 1e-15)
        q_hi = q0 + frac * (q1 - q0)
        es_int += 0.5 * (q0 + q_hi) * (hi_u - u0)
        if u0 <= a_val <= u1:
            var_a = q_hi
    es_a = es_int / a_val

    breach = y_ok <= var_a
    var_rate = float(np.mean(breach))
    # FZ0 valid strictly where es_a < 0 and es_a <= var_a (return convention, Astra §4.2)
    es_valid = np.isfinite(es_a) & (es_a < -1e-12) & (es_a <= var_a + 1e-12)
    n_es_invalid = int(np.sum(~es_valid))
    if int(np.sum(es_valid)) > 0:
        yv_e = y_ok[es_valid]
        va_e = var_a[es_valid]
        es_e = es_a[es_valid]
        br_e = breach[es_valid].astype(np.float64)
        fz0_arr = -br_e * (va_e - yv_e) / (a_val * es_e) + (va_e / es_e) + np.log(-es_e) - 1.0
        fz0_mean = float(np.mean(fz0_arr))
        # Acerbi-Szekely Z_2 = sum(I{Y <= VaR} * Y / (N * alpha * ES)) + 1
        # (0 ideal; < 0 under-estimates tail). Under Y < 0 and ES < 0:
        # Y / ES > 0 -> Z_2 = 1 - mean(I * Y / (alpha * ES))
        z2_val = float(1.0 - np.mean(br_e * yv_e / (a_val * es_e)))
    else:
        fz0_mean = float("nan")
        z2_val = float("nan")

    # PICP90 (0.05..0.95), PICP50 (0.25..0.75), PIT-MAE
    idx_05 = int(np.argmin(np.abs(taus - 0.05)))
    idx_95 = int(np.argmin(np.abs(taus - 0.95)))
    idx_25 = int(np.argmin(np.abs(taus - 0.25)))
    idx_75 = int(np.argmin(np.abs(taus - 0.75)))
    picp90 = float(np.mean((y_ok >= q_ok[:, idx_05]) & (y_ok <= q_ok[:, idx_95])))
    picp50 = float(np.mean((y_ok >= q_ok[:, idx_25]) & (y_ok <= q_ok[:, idx_75])))
    emp_u = np.array([float(np.mean(y_ok <= q_ok[:, j])) for j in range(k)], dtype=np.float64)
    pit_mae = float(np.mean(np.abs(emp_u - taus)))
    pit_max = float(np.max(np.abs(emp_u - taus)))

    picp_ok = picp90_bounds[0] <= picp90 <= picp90_bounds[1]
    var_ok = var_bounds[0] <= var_rate <= var_bounds[1]
    z2_ok = math.isfinite(z2_val) and (z2_val >= z2_floor)
    fz0_ok = math.isfinite(fz0_mean) and (
        baseline_fz0 is None or fz0_mean <= float(baseline_fz0) + fz0_tol
    )
    crps_ok = baseline_crps is None or crps_mean <= float(baseline_crps)
    gate_pass = bool(picp_ok and var_ok and z2_ok and fz0_ok and crps_ok and n_es_invalid == 0)

    return {
        "n_obs": n_ok,
        "n_es_invalid": n_es_invalid,
        "crps_mean": crps_mean,
        "var_breach_rate": var_rate,
        "fz0_mean": fz0_mean,
        "acerbi_z2": z2_val,
        "picp90": picp90,
        "picp50": picp50,
        "pit_mae": pit_mae,
        "pit_max": pit_max,
        "picp_ok": picp_ok,
        "var_ok": var_ok,
        "z2_ok": z2_ok,
        "fz0_ok": fz0_ok,
        "tail_gate_pass": gate_pass,
    }


@dataclass(frozen=True)
class Wave3FStandardizedCRPSConfig:
    """Config for `Wave3FStandardizedCRPSLoss` (`enabled=False` -> `0` params/buffers/`0-ULP`)."""

    family: str = "F1"
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_9
    horizon_weights: tuple[float, ...] = HORIZON_WEIGHTS_DEFAULT_4
    loss_mode: Literal["raw_risk_horizon_norm", "standardized"] = "raw_risk_horizon_norm"
    sigma_floor: float = 1e-4
    sigma_cap: float = 0.50
    sigma_norm_min: float = 0.05
    sigma_norm_max: float = 10.0
    min_gap: float = 1e-4
    cross_horizon_scale_floor: float = 0.70
    detach_mu_a: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        _require_strict_bool_flag(self.detach_mu_a, "detach_mu_a")
        _require_strict_bool_flag(self.enabled, "enabled")
        if self.loss_mode not in ("raw_risk_horizon_norm", "standardized"):
            raise ValueError(f"Unsupported loss_mode={self.loss_mode!r}")
        _ = compute_piecewise_linear_mean_weights_fp64(self.quantile_levels)
        if not self.horizon_weights or any(
            _require_finite_float(w, "horizon_weights") < 0.0 for w in self.horizon_weights
        ):
            raise ValueError("horizon_weights must be non-empty non-negative finite floats")
        s_lo = _require_finite_float(self.sigma_floor, "sigma_floor")
        s_hi = _require_finite_float(self.sigma_cap, "sigma_cap")
        sn_lo = _require_finite_float(self.sigma_norm_min, "sigma_norm_min")
        sn_hi = _require_finite_float(self.sigma_norm_max, "sigma_norm_max")
        if not (0.0 < s_lo < s_hi) or not (0.0 < sn_lo < sn_hi):
            raise ValueError("Invalid sigma_floor/cap or sigma_norm_min/max")
        if not (0.0 <= _require_finite_float(self.cross_horizon_scale_floor, "floor") < 1.0):
            raise ValueError("cross_horizon_scale_floor must be in [0, 1)")


if _HAS_TORCH:

    class Wave3FStandardizedCRPSLoss(nn.Module):
        """Standardized Integrated Gasthaus CRPS wrapping certified Wave 3E FP64 kernels.

        Fixes BOTH Pinball-vs-CRPS rank reversal (`run_wave3d:4270-4285`) AND `softplus(20)`
        decimal-scale floor bloat (`E:1017-1025`) by running `E.compose_location_coherent_quantiles`
        in $O(1)$ standardized coordinates (`mu_norm = stop_grad(mu) / s`, `y_norm = y / s`) and
        rescaling `Q_raw = s * q_norm`. Zero host syncs, `0-XOR` Channel-A isolation (`3F-K11`),
        `0-ULP` OFF parity (`3F-K12`).
        """

        def __init__(self, config: Wave3FStandardizedCRPSConfig | None = None) -> None:
            super().__init__()
            self.config = config if config is not None else Wave3FStandardizedCRPSConfig()
            self.family = self.config.family
            self.enabled = self.config.enabled
            if not self.enabled:
                return
            self._w3e = _load_wave3e_module()
            self.register_buffer(
                "_default_hw_f64",
                torch.tensor(self.config.horizon_weights, dtype=torch.float64),
                persistent=False,
            )

        def forward(
            self,
            mu_a_raw: Tensor,
            raw_gaps: Tensor,
            raw_log_sigma_norm: Tensor,
            y_raw: Tensor,
            sigma_scale: Tensor,
            *,
            valid_mask: Tensor | None = None,
            horizon_weights: Sequence[float] | Tensor | None = None,
            s_ref_h: Sequence[float] | Tensor | None = None,
            sample_weights: Tensor | None = None,
        ) -> dict[str, Tensor]:
            """Compute exact standardized + raw-coherent Gasthaus CRPS loss (`0` hot syncs!)."""
            mu_t = _require_torch_ieee_tensor(mu_a_raw, "mu_a_raw")
            gaps_t = _require_torch_ieee_tensor(raw_gaps, "raw_gaps")
            ls_t = _require_torch_ieee_tensor(raw_log_sigma_norm, "raw_log_sigma_norm")
            y_t = _require_torch_ieee_tensor(y_raw, "y_raw")
            sig_t = _require_torch_ieee_tensor(sigma_scale, "sigma_scale")

            squeeze_h = False
            if mu_t.ndim == 1:
                squeeze_h = True
                mu_2d = mu_t.unsqueeze(1)
                ls_2d = ls_t.unsqueeze(1) if ls_t.ndim == 1 else ls_t
                y_2d = y_t.unsqueeze(1) if y_t.ndim == 1 else y_t
                sig_2d = sig_t.unsqueeze(1) if sig_t.ndim == 1 else sig_t
                gaps_3d = gaps_t.unsqueeze(1) if gaps_t.ndim == 2 else gaps_t
            elif mu_t.ndim == 2:
                mu_2d, ls_2d, y_2d, sig_2d, gaps_3d = mu_t, ls_t, y_t, sig_t, gaps_t
            else:
                raise ValueError(f"mu_a_raw must be 1D or 2D, got shape={tuple(mu_t.shape)}")

            n_rows, n_h = int(mu_2d.shape[0]), int(mu_2d.shape[1])
            k_q = len(self.config.quantile_levels)
            if (
                tuple(ls_2d.shape) != (n_rows, n_h)
                or tuple(y_2d.shape) != (n_rows, n_h)
                or tuple(sig_2d.shape) != (n_rows, n_h)
                or tuple(gaps_3d.shape) != (n_rows, n_h, k_q - 1)
            ):
                raise ValueError(
                    f"W3F_CRPS_SHAPE_MISMATCH: mu={tuple(mu_2d.shape)}, ls={tuple(ls_2d.shape)}, "
                    f"y={tuple(y_2d.shape)}, sig={tuple(sig_2d.shape)}, gaps={tuple(gaps_3d.shape)}"
                )
            dev = mu_t.device
            if valid_mask is not None:
                if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                    raise TypeError("valid_mask: STRICT_BOOL_MASK_VIOLATION expected torch.bool")
                vm_d = valid_mask.to(device=dev)
                if vm_d.ndim == 1 and int(vm_d.shape[0]) == n_rows:
                    vm_nh = vm_d.unsqueeze(1).expand(n_rows, n_h)
                elif vm_d.ndim == 2 and tuple(vm_d.shape) == (n_rows, n_h):
                    vm_nh = vm_d
                else:
                    raise ValueError(f"valid_mask shape {tuple(vm_d.shape)} != ({n_rows}, {n_h})")
            else:
                vm_nh = torch.ones((n_rows, n_h), device=dev, dtype=torch.bool)

            if sample_weights is not None:
                sw_t = _require_torch_ieee_tensor(sample_weights, "sample_weights").to(device=dev)
                if sw_t.ndim == 1 and int(sw_t.shape[0]) == n_rows:
                    sw_nh = sw_t.unsqueeze(1).expand(n_rows, n_h)
                elif sw_t.ndim == 2 and tuple(sw_t.shape) == (n_rows, n_h):
                    sw_nh = sw_t
                else:
                    raise ValueError(
                        f"sample_weights shape {tuple(sw_t.shape)} != ({n_rows}, {n_h})"
                    )
            else:
                sw_nh = None

            if not self.enabled:
                q_pass = mu_2d.unsqueeze(-1).expand(n_rows, n_h, k_q)
                zero_s = torch.zeros((), device=dev, dtype=mu_t.dtype)
                return {
                    "loss_crps": zero_s,
                    "quantiles_raw": q_pass[:, 0, :] if squeeze_h else q_pass,
                    "quantiles_raw_f64": (q_pass[:, 0, :] if squeeze_h else q_pass).to(
                        dtype=torch.float64
                    ),
                    "quantiles_norm_f64": (q_pass[:, 0, :] if squeeze_h else q_pass).to(
                        dtype=torch.float64
                    ),
                    "crps_raw_mean": zero_s.to(dtype=torch.float64),
                    "crps_norm_mean": zero_s.to(dtype=torch.float64),
                    "sigma_norm": torch.ones_like(mu_t),
                    "mu_a_passthrough": mu_a_raw,
                    "valid_nh": vm_nh[:, 0] if squeeze_h else vm_nh,
                }

            w3e = self._w3e
            out_dtype = mu_t.dtype
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                # CRITICAL: Detach scale `s_det` so model can NEVER game scale inflation!
                s64_in = sig_2d.detach().to(device=dev, dtype=torch.float64)
                y64_in = y_2d.to(device=dev, dtype=torch.float64)
                mu64_in = (mu_2d.detach() if self.config.detach_mu_a else mu_2d).to(
                    device=dev, dtype=torch.float64
                )
                s_ok = torch.isfinite(s64_in) & (s64_in > 0.0)
                ok_q = vm_nh & s_ok & torch.isfinite(mu64_in)
                ok_loss = ok_q & torch.isfinite(y64_in)

                s_det = torch.where(
                    s_ok,
                    s64_in.clamp(min=self.config.sigma_floor, max=self.config.sigma_cap),
                    torch.full_like(s64_in, max(0.02, self.config.sigma_floor)),
                )
                mu_norm = torch.where(ok_q, mu64_in / s_det, torch.zeros_like(mu64_in))
                y_norm = torch.where(ok_loss, y64_in / s_det, torch.zeros_like(y64_in))

                # Compose strictly non-crossing quantiles in O(1) standardized units via Wave 3E!
                q_comp = w3e.compose_location_coherent_quantiles_fp64(
                    mu_norm,
                    gaps_3d.to(device=dev, dtype=torch.float64),
                    ls_2d.to(device=dev, dtype=torch.float64),
                    valid_mask=ok_q,
                    quantile_levels=self.config.quantile_levels,
                    min_gap=self.config.min_gap,
                    sigma_min=self.config.sigma_norm_min,
                    sigma_max=self.config.sigma_norm_max,
                    cross_horizon_scale_floor=self.config.cross_horizon_scale_floor,
                    detach_mu_a=self.config.detach_mu_a,
                    enabled=True,
                )
                q_norm_f64 = q_comp["quantiles_f64"]  # [N, H, K]
                sigma_norm_f64 = q_comp["sigma"]  # [N, H]

                # Exact Gasthaus CRPS in standardized units -> scale back via exact 1-homogeneity!
                crps_norm = w3e.crps_piecewise_linear_exact_fp64(
                    q_norm_f64,
                    y_norm,
                    quantile_levels=self.config.quantile_levels,
                    valid_mask=ok_loss,
                )  # [N, H]
                crps_raw = s_det * crps_norm  # Exact: |CRPS(s*q, y) - s*CRPS(q, y/s)| <= 1e-15!

                # Reconstruct exact raw-return quantiles (`-0.0`-preserving on invalid rows!)
                q_raw_scaled = q_norm_f64 * s_det.unsqueeze(-1)
                mu_orig_exp = mu64_in.unsqueeze(-1).expand(n_rows, n_h, k_q)
                q_raw_f64 = torch.where(ok_q.unsqueeze(-1), q_raw_scaled, mu_orig_exp)

                # Horizon weights + s_ref_h normalization (`Astra §1.3`, 0 hot H2D on defaults!)
                if horizon_weights is None:
                    hw_buf: Tensor = self._default_hw_f64.to(device=dev)
                    if int(hw_buf.shape[0]) >= n_h:
                        hw_t = hw_buf[:n_h]
                    else:
                        pad = hw_buf[-1:].expand(n_h - int(hw_buf.shape[0]))
                        hw_t = torch.cat([hw_buf, pad], dim=0)
                elif isinstance(horizon_weights, torch.Tensor):
                    hw_t = _require_torch_ieee_tensor(horizon_weights, "horizon_weights").to(
                        device=dev, dtype=torch.float64
                    )
                    if hw_t.ndim != 1 or int(hw_t.shape[0]) != n_h:
                        raise ValueError(f"horizon_weights shape {tuple(hw_t.shape)} != ({n_h},)")
                else:
                    hw_np = _as_strict_np_fp(
                        horizon_weights, "horizon_weights", expected_ndim=1
                    ).astype(np.float64, copy=False)
                    if int(hw_np.shape[0]) != n_h:
                        raise ValueError(f"horizon_weights len {hw_np.shape[0]} != {n_h}")
                    hw_t = torch.tensor(hw_np, device=dev, dtype=torch.float64)

                if s_ref_h is None:
                    s_ref_t = torch.ones((n_h,), device=dev, dtype=torch.float64)
                elif isinstance(s_ref_h, torch.Tensor):
                    s_ref_t = (
                        _require_torch_ieee_tensor(s_ref_h, "s_ref_h")
                        .to(device=dev, dtype=torch.float64)
                        .clamp_min(self.config.sigma_floor)
                    )
                    if s_ref_t.ndim != 1 or int(s_ref_t.shape[0]) != n_h:
                        raise ValueError(f"s_ref_h shape {tuple(s_ref_t.shape)} != ({n_h},)")
                else:
                    sr_np = _as_strict_np_fp(s_ref_h, "s_ref_h", expected_ndim=1).astype(
                        np.float64, copy=False
                    )
                    if int(sr_np.shape[0]) != n_h:
                        raise ValueError(f"s_ref_h len {sr_np.shape[0]} != {n_h}")
                    s_ref_t = torch.tensor(
                        np.maximum(sr_np, self.config.sigma_floor), device=dev, dtype=torch.float64
                    )

                if self.config.loss_mode == "raw_risk_horizon_norm":
                    term_nh = (s_det / s_ref_t.view(1, n_h)) * crps_norm
                else:
                    term_nh = crps_norm

                w_base = torch.ones((n_rows, n_h), device=dev, dtype=torch.float64)
                if sw_nh is not None:
                    sw64 = sw_nh.detach().to(device=dev, dtype=torch.float64)
                    sw_ok = torch.isfinite(sw64) & (sw64 >= 0.0)
                    w_base = torch.where(ok_loss & sw_ok, sw64, torch.zeros_like(sw64))
                else:
                    w_base = torch.where(ok_loss, w_base, torch.zeros_like(w_base))

                w_sum_h = w_base.sum(dim=0)  # [H]
                has_h = (w_sum_h > 0.0) & (hw_t > 0.0)
                loss_h = torch.where(
                    has_h,
                    (w_base * term_nh).sum(dim=0) / w_sum_h.clamp_min(1e-18),
                    torch.zeros_like(w_sum_h),
                )
                hw_eff = torch.where(has_h, hw_t, torch.zeros_like(hw_t))
                loss_total = (hw_eff * loss_h).sum() / hw_eff.sum().clamp_min(1e-18)

                ok_cnt = ok_loss.to(dtype=torch.float64).sum().clamp_min(1.0)
                crps_raw_mean = (
                    torch.where(ok_loss, crps_raw, torch.zeros_like(crps_raw)).sum() / ok_cnt
                )
                crps_norm_mean = (
                    torch.where(ok_loss, crps_norm, torch.zeros_like(crps_norm)).sum() / ok_cnt
                )

                q_raw_out = (
                    q_raw_f64 if out_dtype == torch.float64 else q_raw_f64.to(dtype=out_dtype)
                )
                loss_out = (
                    loss_total if out_dtype == torch.float64 else loss_total.to(dtype=out_dtype)
                )
                sig_out = (
                    sigma_norm_f64
                    if out_dtype == torch.float64
                    else sigma_norm_f64.to(dtype=out_dtype)
                )

            return {
                "loss_crps": loss_out,
                "quantiles_raw": q_raw_out[:, 0, :] if squeeze_h else q_raw_out,
                "quantiles_raw_f64": q_raw_f64[:, 0, :] if squeeze_h else q_raw_f64,
                "quantiles_norm_f64": q_norm_f64[:, 0, :] if squeeze_h else q_norm_f64,
                "crps_raw_mean": crps_raw_mean,
                "crps_norm_mean": crps_norm_mean,
                "sigma_norm": sig_out[:, 0] if squeeze_h else sig_out,
                "mu_a_passthrough": mu_a_raw,
                "valid_nh": ok_loss[:, 0] if squeeze_h else ok_loss,
            }


# =============================================================================
# 3. Strictly Causal `1/sigma^2` Global & Conditional Empirical-Bayes Shrinkage
# =============================================================================


@dataclass(frozen=True)
class CausalPrecisionEBConfig3F:
    """Config for `CausalPrecisionEBAmplitudeCalibrator3F` (`enabled=False` -> `0-ULP` OFF)."""

    family: str = "F1"
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    mode: Literal["global_eb", "conditional_eb"] = "global_eb"
    beta_prior: float = 1.0
    prior_n_sessions: float = 252.0
    prior_tau: float = 0.75  # Conditional EB prior std tau (Astra §3.3)
    half_life_sessions: float | None = None  # None = expanding (`#1370`), 63.0 = Astra §3.3
    min_matured_sessions: int = 20
    beta_min: float = 0.05  # Strictly > 0 guarantees exact 0.0 RankIC drift in global_eb!
    beta_max: float = 5.0
    vol_split_quantile: float = 0.80  # 80/20 low-vol / high-vol Core-PIT threshold (Astra §3.4)
    sigma_floor: float = 1e-4
    max_gap_days_reset: int = 30
    max_allowed_day: int = DEV_END_EPOCH_DAY
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        object.__setattr__(self, "active_fm8_codes", validate_fm8_codes(self.active_fm8_codes))
        _require_strict_bool_flag(self.enabled, "enabled")
        if self.mode not in ("global_eb", "conditional_eb"):
            raise ValueError(f"Unsupported EB mode={self.mode!r}")
        b0 = _require_finite_float(self.beta_prior, "beta_prior")
        n0 = _require_finite_float(self.prior_n_sessions, "prior_n_sessions")
        tau = _require_finite_float(self.prior_tau, "prior_tau")
        b_lo = _require_finite_float(self.beta_min, "beta_min")
        b_hi = _require_finite_float(self.beta_max, "beta_max")
        vq = _require_finite_float(self.vol_split_quantile, "vol_split_quantile")
        s_fl = _require_finite_float(self.sigma_floor, "sigma_floor")
        min_m = _require_nonbool_int(self.min_matured_sessions, "min_matured_sessions")
        gap = _require_nonbool_int(self.max_gap_days_reset, "max_gap_days_reset")
        cap_d = _require_nonbool_int(self.max_allowed_day, "max_allowed_day")
        if n0 < 0.0 or tau <= 0.0 or b_lo <= 0.0 or b_hi < b_lo or not (0.05 <= vq <= 0.95):
            raise ValueError("Invalid EB bounds, tau, prior_n_sessions, or vol_split_quantile")
        if not (b_lo <= b0 <= b_hi) or s_fl <= 0.0 or min_m < 1 or gap < 1:
            raise ValueError("Invalid beta_prior / sigma_floor / min_matured_sessions")
        if self.half_life_sessions is not None:
            hl = _require_finite_float(self.half_life_sessions, "half_life_sessions")
            if hl <= 0.0:
                raise ValueError(f"half_life_sessions must be > 0, got {hl}")
        assert_discovery_day_sealed(
            cap_d, label="eb_cal.max_allowed_day", max_allowed_day=DEV_END_EPOCH_DAY
        )


@dataclass(frozen=True)
class _EBMaturedEntry:
    origin_day: int
    mat_day: int
    alpha: np.ndarray
    y_true: np.ndarray
    sigma: np.ndarray
    fm8_ids: np.ndarray
    is_core: np.ndarray
    valid: np.ndarray


class CausalPrecisionEBAmplitudeCalibrator3F:
    """Strictly causal (`mat_day < cur_day`) `1/sigma^2` Empirical-Bayes amplitude calibrator.

    - `mode="global_eb"` (`#1370` Part b): single positive slope `beta_p in [beta_min, beta_max]`
      per FM-8 partition (`Delta RankIC == 0.000000` within every partition!).
    - `mode="conditional_eb"` (`Astra §3.3-3.4`): 2-stratum (low-vol vs high-vol anchored on
      strictly causal Core-PIT volatility quantile) heteroscedastic Empirical-Bayes shrinkage
      with date-clustered HAC variance diagnostics.
    - `enabled=False`: exact `0-ULP` passthrough preserving `-0.0`, zero state mutation (`3F-K12`).
    """

    def __init__(self, config: CausalPrecisionEBConfig3F | None = None) -> None:
        self.config = config if config is not None else CausalPrecisionEBConfig3F()
        self.family = self.config.family
        self.enabled = self.config.enabled
        self._lam_dec = (
            float(2.0 ** (-1.0 / self.config.half_life_sessions))
            if self.config.half_life_sessions is not None
            else 1.0
        )
        self._queue: deque[_EBMaturedEntry] = deque()
        self._a_g: dict[int, np.ndarray] = {}
        self._b_g: dict[int, np.ndarray] = {}
        self._n_sess: dict[int, float] = {}
        self._vol_hist_core: dict[int, deque[float]] = {}
        self._u_scores: dict[int, list[np.ndarray]] = {}
        self._a_hist: dict[int, list[np.ndarray]] = {}
        self._b_hist: dict[int, list[np.ndarray]] = {}
        self._last_day: int | None = None
        self.reset()

    def reset(self) -> None:
        self._queue.clear()
        self._a_g = {p: np.zeros((2,), dtype=np.float64) for p in self.config.active_fm8_codes}
        self._b_g = {p: np.zeros((2,), dtype=np.float64) for p in self.config.active_fm8_codes}
        self._n_sess = {p: 0.0 for p in self.config.active_fm8_codes}
        self._vol_hist_core = {p: deque(maxlen=50000) for p in self.config.active_fm8_codes}
        self._u_scores = {p: [] for p in self.config.active_fm8_codes}
        self._a_hist = {p: [] for p in self.config.active_fm8_codes}
        self._b_hist = {p: [] for p in self.config.active_fm8_codes}
        self._last_day = None

    def _vol_threshold(self, p: int) -> float:
        hist = self._vol_hist_core[p]
        if len(hist) < 20:
            return 0.03
        return float(
            np.quantile(np.asarray(hist, dtype=np.float64), self.config.vol_split_quantile)
        )

    def enqueue_matured(
        self,
        *,
        origin_day: int,
        mat_day: int,
        alpha: Any,
        y_true: Any,
        sigma: Any,
        valid_mask: Any,
        is_core_mask: Any | None = None,
        fm8_ids: Any | None = None,
    ) -> None:
        """Enqueue a matured session with immutable copy (strictly `mat_day >= origin_day + 1`)."""
        od, md = assert_maturity_pair_sealed(
            origin_day,
            mat_day,
            label="eb_cal",
            max_allowed_day=self.config.max_allowed_day,
            require_strict_future=True,
        )
        a_arr = _as_strict_np_fp(alpha, "alpha", expected_ndim=1).astype(np.float64, copy=True)
        n = int(a_arr.shape[0])
        y_arr = _as_strict_np_fp(y_true, "y_true", expected_ndim=1).astype(np.float64, copy=True)
        s_arr = _as_strict_np_fp(sigma, "sigma", expected_ndim=1).astype(np.float64, copy=True)
        if int(y_arr.shape[0]) != n or int(s_arr.shape[0]) != n:
            raise ValueError(f"EB shape mismatch alpha={n}, y={y_arr.shape}, sigma={s_arr.shape}")
        vm = _as_strict_np_bool_1d(valid_mask, n, "valid_mask").copy()
        core = (
            _as_strict_np_bool_1d(is_core_mask, n, "is_core_mask").copy()
            if is_core_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        pids = (
            _as_strict_np_int64_1d(fm8_ids, n, "fm8_ids").copy()
            if fm8_ids is not None
            else np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        )
        if not self.enabled:
            return
        ok = vm & np.isfinite(a_arr) & np.isfinite(y_arr) & np.isfinite(s_arr) & (s_arr > 0.0)
        self._queue.append(
            _EBMaturedEntry(
                origin_day=od,
                mat_day=md,
                alpha=a_arr,
                y_true=y_arr,
                sigma=np.maximum(s_arr, self.config.sigma_floor),
                fm8_ids=pids,
                is_core=core,
                valid=ok,
            )
        )

    def update_matured(
        self,
        mu_raw_orig: Any,
        y_raw_orig: Any,
        sigma_orig: Any,
        valid_mask: Any,
        *,
        origin_day: int,
        mat_day: int,
        is_core_mask: Any | None = None,
        fm8_ids: Any | None = None,
    ) -> None:
        """Runner-friendly alias for `enqueue_matured` (`#1374`)."""
        self.enqueue_matured(
            origin_day=origin_day,
            mat_day=mat_day,
            alpha=mu_raw_orig,
            y_true=y_raw_orig,
            sigma=sigma_orig,
            valid_mask=valid_mask,
            is_core_mask=is_core_mask,
            fm8_ids=fm8_ids,
        )

    def _consume_entry(self, entry: _EBMaturedEntry) -> None:
        lam = self._lam_dec
        for p in self.config.active_fm8_codes:
            in_p = entry.valid & (entry.fm8_ids == p)
            if not bool(np.any(in_p)):
                continue
            # Threshold strictly from prior Core-PIT volatility history BEFORE adding today's Core!
            tau_v = self._vol_threshold(p)
            a_p = entry.alpha[in_p]
            y_p = entry.y_true[in_p]
            s_p = entry.sigma[in_p]
            w_p = 1.0 / (s_p * s_p)

            self._a_g[p] *= lam
            self._b_g[p] *= lam
            self._n_sess[p] = self._n_sess[p] * lam + 1.0

            if self.config.mode == "global_eb":
                s_xx = float(np.sum(w_p * a_p * a_p, dtype=np.float64))
                s_xy = float(np.sum(w_p * a_p * y_p, dtype=np.float64))
                self._a_g[p][0] += s_xx
                self._b_g[p][0] += s_xy
                b_cur = self._current_betas(p)[0]
                u_d = np.array([float(np.sum(w_p * a_p * (y_p - b_cur * a_p))), 0.0])
                self._u_scores[p].append(u_d)
                self._a_hist[p].append(np.array([s_xx, 0.0], dtype=np.float64))
                self._b_hist[p].append(np.array([s_xy, 0.0], dtype=np.float64))
            else:
                g_hi = s_p > tau_v
                g_lo = ~g_hi
                u_d = np.zeros((2,), dtype=np.float64)
                a_d = np.zeros((2,), dtype=np.float64)
                b_d = np.zeros((2,), dtype=np.float64)
                betas_cur = self._current_betas(p)
                for g_idx, g_m in ((0, g_lo), (1, g_hi)):
                    if bool(np.any(g_m)):
                        ag = a_p[g_m]
                        yg = y_p[g_m]
                        wg = w_p[g_m]
                        s_xx_g = float(np.sum(wg * ag * ag, dtype=np.float64))
                        s_xy_g = float(np.sum(wg * ag * yg, dtype=np.float64))
                        self._a_g[p][g_idx] += s_xx_g
                        self._b_g[p][g_idx] += s_xy_g
                        a_d[g_idx] = s_xx_g
                        b_d[g_idx] = s_xy_g
                        u_d[g_idx] = float(np.sum(wg * ag * (yg - betas_cur[g_idx] * ag)))
                self._u_scores[p].append(u_d)
                self._a_hist[p].append(a_d)
                self._b_hist[p].append(b_d)

            # Append strictly Core-PIT sigmas to threshold buffer (0-ULP Tail invariance!)
            core_p = in_p & entry.is_core
            if bool(np.any(core_p)):
                c_s = np.sort(entry.sigma[core_p])
                self._vol_hist_core[p].extend(c_s.tolist())

    def _current_betas(self, p: int) -> np.ndarray:
        b0 = float(self.config.beta_prior)
        b_lo = float(self.config.beta_min)
        b_hi = float(self.config.beta_max)
        n_eff = self._n_sess[p]
        if n_eff < float(self.config.min_matured_sessions):
            return np.full((2,), b0, dtype=np.float64)
        out = np.full((2,), b0, dtype=np.float64)
        if self.config.mode == "global_eb":
            a_tot = float(self._a_g[p][0])
            b_tot = float(self._b_g[p][0])
            lam_eb = float(self.config.prior_n_sessions) * (a_tot / max(n_eff, 1.0))
            bh = (b_tot + lam_eb * b0) / max(a_tot + lam_eb, 1e-18)
            out[:] = min(max(bh, b_lo), b_hi)
        else:
            inv_tau2 = 1.0 / (float(self.config.prior_tau) ** 2)
            # Global pooled estimate is the hierarchical shrinkage target when prior_n_sessions > 0
            a_all = float(np.sum(self._a_g[p]))
            b_all = float(np.sum(self._b_g[p]))
            lam_glob = float(self.config.prior_n_sessions) * (a_all / max(n_eff, 1.0))
            b_hier = (b_all + lam_glob * b0) / max(a_all + lam_glob, 1e-18)
            for g_idx in (0, 1):
                ag = float(self._a_g[p][g_idx])
                bg = float(self._b_g[p][g_idx])
                bh = (bg + inv_tau2 * b_hier) / max(ag + inv_tau2, 1e-18)
                out[g_idx] = min(max(bh, b_lo), b_hi)
        return out

    def predict(
        self,
        alpha: Any,
        sigma: Any,
        *,
        cur_day: int,
        valid_mask: Any | None = None,
        is_core_mask: Any | None = None,
        fm8_ids: Any | None = None,
        is_segment_start: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Drain matured sessions (`mat_day < cur_day`) and emit calibrated predictions."""
        cd = assert_discovery_day_sealed(
            cur_day, label="eb_cal.cur_day", max_allowed_day=self.config.max_allowed_day
        )
        seg_flag = _require_strict_bool_flag(is_segment_start, "is_segment_start")
        a_in = _as_strict_np_fp(alpha, "alpha", expected_ndim=1)
        n = int(a_in.shape[0])
        s_in = _as_strict_np_fp(sigma, "sigma", expected_ndim=1)
        if int(s_in.shape[0]) != n:
            raise ValueError(f"sigma len {s_in.shape[0]} != alpha len {n}")
        vm = (
            _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        if is_core_mask is not None:
            _ = _as_strict_np_bool_1d(is_core_mask, n, "is_core_mask")
        pids = (
            _as_strict_np_int64_1d(fm8_ids, n, "fm8_ids")
            if fm8_ids is not None
            else np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        )
        if not self.enabled:
            return a_in, {"enabled": False, "betas_by_partition": {}, "n_consumed": 0}

        if self._last_day is not None and cd < self._last_day:
            raise Wave3FCausalityError(
                f"EB_NON_MONOTONIC_DAY: cur_day={cd} < last_day={self._last_day}"
            )
        if seg_flag or (
            self._last_day is not None and (cd - self._last_day) > self.config.max_gap_days_reset
        ):
            self.reset()

        matured_batch: list[_EBMaturedEntry] = []
        kept: deque[_EBMaturedEntry] = deque()
        while self._queue:
            ent = self._queue.popleft()
            if ent.mat_day < cd:
                matured_batch.append(ent)
            else:
                kept.append(ent)
        matured_batch.sort(key=lambda e: (e.mat_day, e.origin_day))
        for ent in matured_batch:
            self._consume_entry(ent)
        n_consumed = len(matured_batch)
        self._queue = kept
        self._last_day = cd

        a64 = a_in.astype(np.float64, copy=False)
        s64 = s_in.astype(np.float64, copy=False)
        out = a64.copy()
        betas_diag: dict[int, list[float]] = {}
        for p in self.config.active_fm8_codes:
            betas = self._current_betas(p)
            betas_diag[p] = [float(betas[0]), float(betas[1])]
            in_p = vm & (pids == p) & np.isfinite(a64)
            if not bool(np.any(in_p)):
                continue
            if self.config.mode == "global_eb":
                out[in_p] = betas[0] * a64[in_p]
            else:
                tau_v = self._vol_threshold(p)
                hi_m = in_p & (s64 > tau_v)
                lo_m = in_p & (~(s64 > tau_v))
                if bool(np.any(lo_m)):
                    out[lo_m] = betas[0] * a64[lo_m]
                if bool(np.any(hi_m)):
                    out[hi_m] = betas[1] * a64[hi_m]

        out_cast = out if a_in.dtype == np.float64 else out.astype(a_in.dtype)
        # Preserve exact -0.0 / original values on invalid rows!
        out_final = np.where(vm, out_cast, a_in)
        return out_final, {
            "enabled": True,
            "cur_day": cd,
            "n_consumed": n_consumed,
            "betas_by_partition": betas_diag,
            "n_sess_by_partition": {p: float(v) for p, v in self._n_sess.items()},
        }

    def get_hac_beta_se(self, fm8_code: int, *, lags: int = 5) -> np.ndarray:
        """Date-clustered EWMA-weighted Newey-West HAC SE for `beta_g` (`Astra §3.3`)."""
        p = _require_nonbool_int(fm8_code, "fm8_code")
        lags_i = _require_nonbool_int(lags, "lags")
        if lags_i < 0:
            raise ValueError(f"lags must be >= 0, got {lags_i}")
        if p not in self._a_hist:
            raise ValueError(f"Unknown FM-8 partition {p}")
        a_list = self._a_hist[p]
        b_list = self._b_hist[p]
        t_cnt = len(a_list)
        if t_cnt < 5:
            return np.full((2,), float("nan"), dtype=np.float64)
        a_mat = np.stack(a_list, axis=0)  # [T, 2]
        b_mat = np.stack(b_list, axis=0)  # [T, 2]
        lam = self._lam_dec
        se = np.zeros((2,), dtype=np.float64)
        for g in (0, 1):
            a_col = a_mat[:, g]
            b_col = b_mat[:, g]
            nz_idx = np.flatnonzero(a_col > 0.0)
            if int(nz_idx.size) < 2:
                se[g] = float("nan")
                continue
            t_last = int(nz_idx[-1])
            # Shift EWMA exponents to t_last so lam^(T-1-t_last) cancels analytically
            # between numerator and denominator (zero underflow / zero dry-up blowup!).
            a_sub = a_col[: t_last + 1]
            b_sub = b_col[: t_last + 1]
            if lam == 1.0:
                w_rel = np.ones((t_last + 1,), dtype=np.float64)
            else:
                w_rel = np.power(lam, np.arange(t_last, -1, -1, dtype=np.float64))
            a_tot = float(np.dot(w_rel, a_sub))
            if a_tot <= 1e-18:
                se[g] = float("nan")
                continue
            beta_wls = float(np.dot(w_rel, b_sub)) / a_tot
            # Weighted score satisfies sum_t s_t == 0 identically (exact WLS FOC)!
            s_vec = w_rel * (b_sub - beta_wls * a_sub)
            s_lr = float(np.dot(s_vec, s_vec))
            max_lag = min(lags_i, t_last)
            for k in range(1, max_lag + 1):
                w_k = 1.0 - k / float(max_lag + 1)
                s_lr += 2.0 * w_k * float(np.dot(s_vec[k:], s_vec[:-k]))
            se[g] = math.sqrt(max(s_lr, 0.0)) / a_tot
        return se


def compare_amplitude_baselines_fp64(
    *,
    family: str,
    days: Any,
    mat_days: Any,
    alpha: Any,
    y_true: Any,
    sigma: Any,
    valid_mask: Any,
    eval_start_day: int,
    is_core_mask: Any | None = None,
    fm8_ids: Any | None = None,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> dict[str, dict[str, float]]:
    """Mandatory Astra §3.3 / `3F-K02` 6-way causal comparator (`Zero`, `Id`, `OLS`, `GLS`, `EB`).

    Evaluates strictly OOS on `days >= eval_start_day` (using ONLY matured `mat_day < cur_day`).
    """
    validate_standalone_family(family)
    cap_d = assert_discovery_day_sealed(
        max_allowed_day, label="compare_eb.max_allowed_day", max_allowed_day=DEV_END_EPOCH_DAY
    )
    d_arr = _as_strict_np_int64_1d(days, None, "days")
    t_len = int(d_arr.shape[0])
    m_arr = _as_strict_np_int64_1d(mat_days, t_len, "mat_days")
    for idx in range(t_len):
        assert_maturity_pair_sealed(
            int(d_arr[idx]),
            int(m_arr[idx]),
            label="compare_eb",
            max_allowed_day=cap_d,
            require_strict_future=False,
        )
    a2 = _as_strict_np_fp(alpha, "alpha", expected_ndim=2).astype(np.float64, copy=False)
    y2 = _as_strict_np_fp(y_true, "y_true", expected_ndim=2).astype(np.float64, copy=False)
    s2 = _as_strict_np_fp(sigma, "sigma", expected_ndim=2).astype(np.float64, copy=False)
    vm2 = _as_strict_np_bool(valid_mask, "valid_mask", expected_ndim=2)
    if (
        a2.shape != y2.shape
        or a2.shape != s2.shape
        or a2.shape != vm2.shape
        or a2.shape[0] != t_len
    ):
        raise ValueError("2D panel shape mismatch in compare_amplitude_baselines_fp64")
    n_a = int(a2.shape[1])
    core = (
        _as_strict_np_bool_1d(is_core_mask, n_a, "is_core_mask")
        if is_core_mask is not None
        else np.ones((n_a,), dtype=np.bool_)
    )
    pids = (
        _as_strict_np_int64_1d(fm8_ids, n_a, "fm8_ids")
        if fm8_ids is not None
        else np.full((n_a,), FM8_LEGAL_CODES[0], dtype=np.int64)
    )
    eval_d = assert_discovery_day_sealed(
        eval_start_day, label="eval_start_day", max_allowed_day=max_allowed_day
    )

    # Build 4 strictly causal calibrators + Zero + Identity
    cal_ols = CausalPrecisionEBAmplitudeCalibrator3F(
        CausalPrecisionEBConfig3F(
            family=family,
            mode="global_eb",
            beta_prior=1.0,
            prior_n_sessions=0.0,
            beta_min=1e-6,
            beta_max=20.0,
            max_allowed_day=max_allowed_day,
        )
    )
    cal_gls = CausalPrecisionEBAmplitudeCalibrator3F(
        CausalPrecisionEBConfig3F(
            family=family,
            mode="global_eb",
            beta_prior=1.0,
            prior_n_sessions=0.0,
            beta_min=1e-6,
            beta_max=20.0,
            max_allowed_day=max_allowed_day,
        )
    )
    cal_geb = CausalPrecisionEBAmplitudeCalibrator3F(
        CausalPrecisionEBConfig3F(
            family=family,
            mode="global_eb",
            beta_prior=1.0,
            prior_n_sessions=252.0,
            beta_min=0.05,
            beta_max=5.0,
            max_allowed_day=max_allowed_day,
        )
    )
    cal_ceb = CausalPrecisionEBAmplitudeCalibrator3F(
        CausalPrecisionEBConfig3F(
            family=family,
            mode="conditional_eb",
            beta_prior=1.0,
            prior_n_sessions=63.0,
            prior_tau=1.0,
            half_life_sessions=63.0,
            beta_min=0.05,
            beta_max=5.0,
            max_allowed_day=max_allowed_day,
        )
    )

    preds: dict[str, np.ndarray] = {
        "zero": np.zeros_like(a2),
        "identity": a2.copy(),
        "causal_ols": np.zeros_like(a2),
        "causal_gls": np.zeros_like(a2),
        "global_eb": np.zeros_like(a2),
        "conditional_eb": np.zeros_like(a2),
    }
    ones_s = np.ones((n_a,), dtype=np.float64)
    for t in range(t_len):
        cd = int(d_arr[t])
        md = int(m_arr[t])
        # Emit strictly BEFORE enqueueing today's outcome (zero lookahead!)
        preds["causal_ols"][t], _ = cal_ols.predict(
            a2[t], ones_s, cur_day=cd, valid_mask=vm2[t], is_core_mask=core, fm8_ids=pids
        )
        preds["causal_gls"][t], _ = cal_gls.predict(
            a2[t], s2[t], cur_day=cd, valid_mask=vm2[t], is_core_mask=core, fm8_ids=pids
        )
        preds["global_eb"][t], _ = cal_geb.predict(
            a2[t], s2[t], cur_day=cd, valid_mask=vm2[t], is_core_mask=core, fm8_ids=pids
        )
        preds["conditional_eb"][t], _ = cal_ceb.predict(
            a2[t], s2[t], cur_day=cd, valid_mask=vm2[t], is_core_mask=core, fm8_ids=pids
        )
        if md >= cd + 1:
            cal_ols.enqueue_matured(
                origin_day=cd,
                mat_day=md,
                alpha=a2[t],
                y_true=y2[t],
                sigma=ones_s,
                valid_mask=vm2[t],
                is_core_mask=core,
                fm8_ids=pids,
            )
            for cal in (cal_gls, cal_geb, cal_ceb):
                cal.enqueue_matured(
                    origin_day=cd,
                    mat_day=md,
                    alpha=a2[t],
                    y_true=y2[t],
                    sigma=s2[t],
                    valid_mask=vm2[t],
                    is_core_mask=core,
                    fm8_ids=pids,
                )

    ev_t = d_arr >= eval_d
    ev_m = vm2 & ev_t[:, None]
    y_ev = y2[ev_m]
    s_ev = np.maximum(s2[ev_m], 1e-4)
    e_y2 = float(np.mean(y_ev**2))
    e_y2_v = float(np.mean((y_ev / s_ev) ** 2))

    def _midrank_np_fp64(v: np.ndarray) -> np.ndarray:
        n_v = int(v.size)
        ord_f = np.argsort(v, kind="mergesort")
        ord_r = np.argsort(v[::-1], kind="mergesort")
        orig_r = (n_v - 1) - ord_r
        r_f = np.empty((n_v,), dtype=np.float64)
        r_b = np.empty((n_v,), dtype=np.float64)
        arange_f = np.arange(n_v, dtype=np.float64)
        r_f[ord_f] = arange_f
        r_b[orig_r] = arange_f
        return 0.5 * (r_f + r_b)

    def _fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
        if x.size < 3:
            return 0.0
        rx = _midrank_np_fp64(x)
        ry = _midrank_np_fp64(y)
        rx -= rx.mean()
        ry -= ry.mean()
        den = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        return float(np.dot(rx, ry) / den) if den > 1e-18 else 0.0

    summary: dict[str, dict[str, float]] = {}
    for name, p_arr in preds.items():
        pe = p_arr[ev_m]
        mse = float(np.mean((pe - y_ev) ** 2))
        mse_v = float(np.mean(((pe - y_ev) / s_ev) ** 2))
        ics = []
        for t in np.flatnonzero(ev_t):
            mt = vm2[t]
            if int(np.sum(mt)) >= 5 and float(np.std(p_arr[t, mt])) > 1e-15:
                ics.append(_fast_spearman(p_arr[t, mt], y2[t, mt]))
        summary[name] = {
            "mse_raw": mse,
            "oos_r2_raw": float(1.0 - mse / max(e_y2, 1e-18)),
            "oos_r2_volnorm": float(1.0 - mse_v / max(e_y2_v, 1e-18)),
            "rank_ic": float(np.mean(ics)) if ics else 0.0,
        }
    return summary


# =============================================================================
# 4. Multi-Horizon (`1/5/10/21d`), Stationary `dlog_rv5` + `O(N log N)` Rank Aux
# =============================================================================


def compute_unbiased_2microbatch_grad_snr_fp64(g1: Any, g2: Any, *, eps: float = 1e-18) -> float:
    """Astra §2.4 exact unbiased 2-microbatch gradient SNR: `<g1, g2> / (0.5 * ||g1 - g2||^2)`."""
    a1 = _as_strict_np_fp(g1, "g1").astype(np.float64, copy=False).reshape(-1)
    a2 = _as_strict_np_fp(g2, "g2").astype(np.float64, copy=False).reshape(-1)
    if a1.size != a2.size or a1.size == 0:
        raise ValueError(f"g1 and g2 must be non-empty matching sizes, got {a1.size} vs {a2.size}")
    if not (bool(np.all(np.isfinite(a1))) and bool(np.all(np.isfinite(a2)))):
        raise ValueError("g1 and g2 must be strictly finite")
    dot_12 = float(np.dot(a1, a2))
    diff = a1 - a2
    var_est = 0.5 * float(np.dot(diff, diff))
    return float(dot_12 / max(var_est, float(eps)))


@dataclass(frozen=True)
class Wave3FMultiHorizonAuxConfig:
    """Config for `Wave3FMultiHorizonRVAndRankAux` (`enabled=False` -> `0-ULP` OFF)."""

    family: str = "F1"
    hidden_dim: int = 64
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    horizon_weights: tuple[float, ...] = HORIZON_WEIGHTS_DEFAULT_4
    loss_mode: Literal["raw_risk_horizon_norm", "standardized"] = "raw_risk_horizon_norm"
    target_z_clip: float = 8.0
    rv_loss_weight: float = 0.25
    rv_target_clip: float = 4.0
    detach_rv_trunk: bool = True  # Astra §2.2 default; False enables #1370 shared-trunk RV boost
    rank_aux_weight: float = 0.10
    rank_grad_cap_frac: float = 0.05  # Strict <= 5% of primary Channel-A trunk grad norm!
    sigma_floor: float = 1e-4
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        object.__setattr__(self, "active_fm8_codes", validate_fm8_codes(self.active_fm8_codes))
        _require_strict_bool_flag(self.detach_rv_trunk, "detach_rv_trunk")
        _require_strict_bool_flag(self.enabled, "enabled")
        dh = _require_nonbool_int(self.hidden_dim, "hidden_dim")
        if dh < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {dh}")
        if self.loss_mode not in ("raw_risk_horizon_norm", "standardized"):
            raise ValueError(f"Unsupported loss_mode={self.loss_mode!r}")
        if not self.horizon_weights or any(
            _require_finite_float(w, "horizon_weights") < 0.0 for w in self.horizon_weights
        ):
            raise ValueError("Invalid horizon_weights")
        if _require_finite_float(self.target_z_clip, "target_z_clip") <= 0.0:
            raise ValueError("target_z_clip must be > 0")
        if _require_finite_float(self.rv_loss_weight, "rv_loss_weight") < 0.0:
            raise ValueError("rv_loss_weight must be >= 0")
        if _require_finite_float(self.rv_target_clip, "rv_target_clip") <= 0.0:
            raise ValueError("rv_target_clip must be > 0")
        if _require_finite_float(self.rank_aux_weight, "rank_aux_weight") < 0.0:
            raise ValueError("rank_aux_weight must be >= 0")
        cap_f = _require_finite_float(self.rank_grad_cap_frac, "rank_grad_cap_frac")
        if not (0.0 <= cap_f <= 1.0):
            raise ValueError(f"rank_grad_cap_frac must be in [0, 1], got {cap_f}")
        if _require_finite_float(self.sigma_floor, "sigma_floor") <= 0.0:
            raise ValueError("sigma_floor must be > 0")


if _HAS_TORCH:

    def compute_exact_midrank_unit_target_fp64(
        y_vals: Tensor,
        valid_mask: Tensor,
        *,
        fm8_ids: Tensor | None = None,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
    ) -> tuple[Tensor, Tensor]:
        """Exact `O(N log N)` midrank unit-L2 target `Z_i` per FM-8 partition (`Astra §2.2`).

        Computes exact average tie-ranks without any `N x N` pairwise matrix:
          `Z_i = (midrank(Y_i) - R_bar) / sqrt(sum_j (R_j - R_bar)^2)`.
        """
        y64 = _require_torch_ieee_tensor(y_vals, "y_vals").to(dtype=torch.float64)
        if y64.ndim != 1:
            raise ValueError(f"y_vals must be 1D, got shape={tuple(y64.shape)}")
        n = int(y64.shape[0])
        dev = y64.device
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask: STRICT_BOOL_MASK_VIOLATION expected torch.bool")
        vm = valid_mask.to(device=dev)
        if vm.ndim != 1 or int(vm.shape[0]) != n:
            raise ValueError(f"valid_mask shape {tuple(vm.shape)} != ({n},)")
        ok = vm & torch.isfinite(y64)
        if fm8_ids is None:
            pids = torch.full((n,), int(active_fm8_codes[0]), device=dev, dtype=torch.int64)
            codes = (int(active_fm8_codes[0]),)
        else:
            if not isinstance(fm8_ids, torch.Tensor) or fm8_ids.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise TypeError("fm8_ids must be int32/int64 tensor")
            pids = fm8_ids.to(device=dev, dtype=torch.int64)
            if pids.ndim != 1 or int(pids.shape[0]) != n:
                raise ValueError(f"fm8_ids shape {tuple(pids.shape)} != ({n},)")
            codes = active_fm8_codes

        z_out = torch.zeros((n,), device=dev, dtype=torch.float64)
        active_out = torch.zeros((n,), device=dev, dtype=torch.bool)
        idx_arange = torch.arange(n, device=dev, dtype=torch.float64)
        hi_sent = torch.full_like(y64, float("inf"))
        rev_perm = torch.arange(n - 1, -1, -1, device=dev, dtype=torch.int64)

        for code in codes:
            in_p = ok & (pids == int(code))
            cnt_p = in_p.to(dtype=torch.float64).sum()
            y_asc_in = torch.where(in_p, y64, hi_sent)
            _, ord_asc = torch.sort(y_asc_in, descending=False, stable=True)
            y_rev_in = y_asc_in.index_select(0, rev_perm)
            _, ord_rev = torch.sort(y_rev_in, descending=False, stable=True)
            orig_from_rev = rev_perm.index_select(0, ord_rev)
            rank_a = torch.zeros((n,), device=dev, dtype=torch.float64)
            rank_b = torch.zeros((n,), device=dev, dtype=torch.float64)
            rank_a.scatter_(0, ord_asc, idx_arange)
            rank_b.scatter_(0, orig_from_rev, idx_arange)
            mid_r = 0.5 * (rank_a + rank_b)
            r_mean = torch.where(in_p, mid_r, torch.zeros_like(mid_r)).sum() / cnt_p.clamp_min(1.0)
            r_cent = torch.where(in_p, mid_r - r_mean, torch.zeros_like(mid_r))
            r_norm = torch.sqrt((r_cent * r_cent).sum().clamp_min(1e-30))
            has_spread = (cnt_p >= 2.0) & ((r_cent * r_cent).sum() > 1e-24)
            z_p = torch.where(in_p & has_spread, r_cent / r_norm, torch.zeros_like(r_cent))
            z_out = torch.where(in_p, z_p, z_out)
            active_out = active_out | (in_p & has_spread)

        return z_out, active_out

    class Wave3FMultiHorizonRVAndRankAux(nn.Module):
        """Multi-horizon (`1/5/10/21d`) + stationary `dlog_rv5` + `<=5%`-capped Rank aux.

        - Fixes `3F-K06` (`Astra §4.1 R4219 vs R4505`): centers predictions STRICTLY using
          `eligible_at_origin`, NEVER future target validity `valid_h4`!
        - `enabled=False`: `0` children, `0` params, `0` buffers, `0` RNG, `0-ULP` OFF (`3F-K12`).
        """

        def __init__(self, config: Wave3FMultiHorizonAuxConfig | None = None) -> None:
            super().__init__()
            self.config = config if config is not None else Wave3FMultiHorizonAuxConfig()
            self.family = self.config.family
            self.enabled = self.config.enabled
            if not self.enabled:
                return
            self.rv_head = nn.Linear(self.config.hidden_dim, 1, bias=True)
            self.rank_head = nn.Linear(self.config.hidden_dim, 1, bias=True)
            nn.init.zeros_(self.rv_head.weight)
            nn.init.zeros_(self.rv_head.bias)
            nn.init.zeros_(self.rank_head.weight)
            nn.init.zeros_(self.rank_head.bias)
            self.register_buffer(
                "_default_hw_f64",
                torch.tensor(self.config.horizon_weights, dtype=torch.float64),
                persistent=False,
            )

        def forward(
            self,
            h_a: Tensor,
            mu_h4: Tensor,
            y_h4: Tensor,
            valid_h4: Tensor,
            eligible_at_origin: Tensor,
            sigma_h4: Tensor,
            *,
            rv5_sq: Tensor | None = None,
            valid_rv5: Tensor | None = None,
            fm8_ids: Tensor | None = None,
            s_ref_h: Sequence[float] | Tensor | None = None,
            sample_weights: Tensor | None = None,
            apply_rank_grad_cap: bool = True,
        ) -> dict[str, Tensor]:
            """Compute multi-horizon Channel-A loss, `dlog_rv5` + `QLIKE`, and capped Rank aux."""
            _ = _require_strict_bool_flag(apply_rank_grad_cap, "apply_rank_grad_cap")
            h_t = _require_torch_ieee_tensor(h_a, "h_a")
            mu_t = _require_torch_ieee_tensor(mu_h4, "mu_h4")
            y_t = _require_torch_ieee_tensor(y_h4, "y_h4")
            sig_t = _require_torch_ieee_tensor(sigma_h4, "sigma_h4")
            if h_t.ndim != 2 or int(h_t.shape[1]) != self.config.hidden_dim:
                raise ValueError(
                    f"h_a must be (N, {self.config.hidden_dim}), got {tuple(h_t.shape)}"
                )
            n_rows = int(h_t.shape[0])
            if mu_t.ndim != 2 or int(mu_t.shape[0]) != n_rows:
                raise ValueError(f"mu_h4 must be ({n_rows}, H), got {tuple(mu_t.shape)}")
            n_h = int(mu_t.shape[1])
            if tuple(y_t.shape) != (n_rows, n_h) or tuple(sig_t.shape) != (n_rows, n_h):
                raise ValueError(
                    f"MH shape mismatch mu={tuple(mu_t.shape)}, y={tuple(y_t.shape)}, "
                    f"sigma={tuple(sig_t.shape)}"
                )
            if not isinstance(valid_h4, torch.Tensor) or valid_h4.dtype != torch.bool:
                raise TypeError("valid_h4: STRICT_BOOL_MASK_VIOLATION expected torch.bool")
            if tuple(valid_h4.shape) != (n_rows, n_h):
                raise ValueError(f"valid_h4 shape {tuple(valid_h4.shape)} != ({n_rows}, {n_h})")
            if (
                not isinstance(eligible_at_origin, torch.Tensor)
                or eligible_at_origin.dtype != torch.bool
            ):
                raise TypeError(
                    "eligible_at_origin: STRICT_BOOL_MASK_VIOLATION expected torch.bool"
                )
            if eligible_at_origin.ndim != 1 or int(eligible_at_origin.shape[0]) != n_rows:
                raise ValueError(
                    f"eligible_at_origin shape {tuple(eligible_at_origin.shape)} != ({n_rows},)"
                )
            dev = h_t.device
            out_dtype = mu_t.dtype
            if rv5_sq is not None:
                rv_t = _require_torch_ieee_tensor(rv5_sq, "rv5_sq")
                if rv_t.ndim != 1 or int(rv_t.shape[0]) != n_rows:
                    raise ValueError(f"rv5_sq shape {tuple(rv_t.shape)} != ({n_rows},)")
            if valid_rv5 is not None:
                if not isinstance(valid_rv5, torch.Tensor) or valid_rv5.dtype != torch.bool:
                    raise TypeError("valid_rv5: STRICT_BOOL_MASK_VIOLATION expected torch.bool")
                if valid_rv5.ndim != 1 or int(valid_rv5.shape[0]) != n_rows:
                    raise ValueError(f"valid_rv5 shape {tuple(valid_rv5.shape)} != ({n_rows},)")
            if fm8_ids is not None:
                if not isinstance(fm8_ids, torch.Tensor) or fm8_ids.dtype not in (
                    torch.int32,
                    torch.int64,
                ):
                    raise TypeError("fm8_ids must be int32/int64 tensor")
                if fm8_ids.ndim != 1 or int(fm8_ids.shape[0]) != n_rows:
                    raise ValueError(f"fm8_ids shape {tuple(fm8_ids.shape)} != ({n_rows},)")

            if not self.enabled:
                z0 = torch.zeros((), device=dev, dtype=out_dtype)
                return {
                    "loss_total": z0,
                    "loss_mh_mse": z0,
                    "loss_rv": z0,
                    "loss_rank": z0,
                    "qlike_rv": z0.to(dtype=torch.float64),
                    "mu_centered": mu_h4,
                    "v_hat_rv5": torch.zeros((n_rows,), device=dev, dtype=out_dtype),
                    "z_hat_rank": torch.zeros((n_rows,), device=dev, dtype=out_dtype),
                    "rank_grad_scale": torch.ones((), device=dev, dtype=torch.float64),
                }

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                elig = eligible_at_origin.to(device=dev)
                vh = valid_h4.to(device=dev)
                mu64 = mu_t.to(device=dev, dtype=torch.float64)
                y64 = y_t.to(device=dev, dtype=torch.float64)
                s64_raw = sig_t.detach().to(device=dev, dtype=torch.float64)
                s_ok = torch.isfinite(s64_raw) & (s64_raw > 0.0)
                s_det = torch.where(
                    s_ok,
                    s64_raw.clamp_min(self.config.sigma_floor),
                    torch.full_like(s64_raw, max(0.02, self.config.sigma_floor)),
                )
                if fm8_ids is None:
                    pids = torch.full(
                        (n_rows,),
                        int(self.config.active_fm8_codes[0]),
                        device=dev,
                        dtype=torch.int64,
                    )
                    codes = (int(self.config.active_fm8_codes[0]),)
                else:
                    pids = fm8_ids.to(device=dev, dtype=torch.int64)
                    codes = self.config.active_fm8_codes

                # 1) STRICT `3F-K06` FIX: Center preds using ONLY `eligible_at_origin` per FM-8!
                mu_cent = mu64.clone()
                mu_fin = torch.isfinite(mu64)
                for code in codes:
                    in_p = (elig & (pids == int(code))).unsqueeze(-1) & mu_fin
                    cnt_p = in_p.to(dtype=torch.float64).sum(dim=0, keepdim=True).clamp_min(1.0)
                    mean_p = (
                        torch.where(in_p, mu64, torch.zeros_like(mu64)).sum(dim=0, keepdim=True)
                        / cnt_p
                    )
                    mu_cent = torch.where(in_p, mu64 - mean_p, mu_cent)
                # Preserve exact original mu_h4 (incl. -0.0) on non-eligible & unknown/pad rows!
                elig_nh = elig.unsqueeze(-1).expand(n_rows, n_h)
                mu_cent_out = torch.where(elig_nh & mu_fin, mu_cent, mu64)

                # 2) Multi-horizon Channel-A proper MSE (masks future target validity ONLY on loss!)
                ok_h = elig_nh & vh & s_ok & torch.isfinite(y64) & mu_fin
                z_y = torch.where(
                    ok_h,
                    (y64 / s_det).clamp(-self.config.target_z_clip, self.config.target_z_clip),
                    torch.zeros_like(y64),
                )
                m_hat = torch.where(ok_h, mu64 / s_det, torch.zeros_like(mu64))
                sq_err_z = (m_hat - z_y) ** 2

                hw_buf_mh: Tensor = self._default_hw_f64.to(device=dev)
                if int(hw_buf_mh.shape[0]) >= n_h:
                    hw_t = hw_buf_mh[:n_h]
                else:
                    hw_t = torch.cat(
                        [hw_buf_mh, hw_buf_mh[-1:].expand(n_h - int(hw_buf_mh.shape[0]))], dim=0
                    )
                if s_ref_h is None:
                    s_ref_t = torch.ones((n_h,), device=dev, dtype=torch.float64)
                elif isinstance(s_ref_h, torch.Tensor):
                    s_ref_t = (
                        _require_torch_ieee_tensor(s_ref_h, "s_ref_h")
                        .to(device=dev, dtype=torch.float64)
                        .clamp_min(self.config.sigma_floor)
                    )
                else:
                    sr_np = _as_strict_np_fp(s_ref_h, "s_ref_h", expected_ndim=1).astype(
                        np.float64, copy=False
                    )
                    if int(sr_np.shape[0]) != n_h:
                        raise ValueError(f"s_ref_h len {sr_np.shape[0]} != {n_h}")
                    s_ref_t = torch.tensor(
                        np.maximum(sr_np, self.config.sigma_floor), device=dev, dtype=torch.float64
                    )

                if self.config.loss_mode == "raw_risk_horizon_norm":
                    term_h = ((s_det / s_ref_t.view(1, n_h)) ** 2) * sq_err_z
                else:
                    term_h = sq_err_z

                if sample_weights is not None:
                    sw64 = (
                        _require_torch_ieee_tensor(sample_weights, "sample_weights")
                        .detach()
                        .to(device=dev, dtype=torch.float64)
                    )
                    if sw64.ndim == 1:
                        sw64 = sw64.unsqueeze(1).expand(n_rows, n_h)
                    w_nh = torch.where(
                        ok_h & torch.isfinite(sw64) & (sw64 >= 0.0), sw64, torch.zeros_like(sw64)
                    )
                else:
                    w_nh = ok_h.to(dtype=torch.float64)

                w_sum_h = w_nh.sum(dim=0)
                has_h = (w_sum_h > 0.0) & (hw_t > 0.0)
                loss_h = torch.where(
                    has_h,
                    (w_nh * term_h).sum(dim=0) / w_sum_h.clamp_min(1e-18),
                    torch.zeros_like(w_sum_h),
                )
                hw_eff = torch.where(has_h, hw_t, torch.zeros_like(hw_t))
                loss_mh = (hw_eff * loss_h).sum() / hw_eff.sum().clamp_min(1e-18)

                # 3) Stationary Forward 5-day Realized-Vol Innovation Aux (`dlog_rv5` + QLIKE)
                h_rv_in = h_t.detach() if self.config.detach_rv_trunk else h_t
                h_rv_safe = torch.where(
                    (elig & torch.isfinite(h_rv_in).all(dim=-1)).unsqueeze(-1),
                    h_rv_in,
                    torch.zeros_like(h_rv_in),
                )
                v_hat = (
                    self.rv_head(h_rv_safe.to(dtype=self.rv_head.weight.dtype))
                    .squeeze(-1)
                    .to(dtype=torch.float64)
                )
                loss_rv = torch.zeros((), device=dev, dtype=torch.float64)
                qlike_rv = torch.zeros((), device=dev, dtype=torch.float64)
                if rv5_sq is not None and self.config.rv_loss_weight > 0.0:
                    rv_sq64 = rv5_sq.to(device=dev, dtype=torch.float64)
                    vr_m = (
                        valid_rv5.to(device=dev)
                        if valid_rv5 is not None
                        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
                    )
                    s0_det = s_det[:, 0]
                    ok_rv = elig & vr_m & s_ok[:, 0] & torch.isfinite(rv_sq64) & (rv_sq64 >= 0.0)
                    smin2 = float(self.config.sigma_floor**2)
                    rv_safe = torch.where(
                        ok_rv, rv_sq64.clamp_min(smin2), torch.full_like(rv_sq64, smin2)
                    )
                    v_tgt = (0.5 * torch.log(rv_safe / (s0_det * s0_det))).clamp(
                        -self.config.rv_target_clip, self.config.rv_target_clip
                    )
                    rv_cnt = ok_rv.to(dtype=torch.float64).sum()
                    loss_rv = torch.where(
                        rv_cnt > 0.0,
                        torch.where(ok_rv, (v_hat - v_tgt) ** 2, torch.zeros_like(v_hat)).sum()
                        / rv_cnt.clamp_min(1.0),
                        torch.zeros((), device=dev, dtype=torch.float64),
                    )
                    # Patton (2011) QLIKE on implied variance `var_hat = s^2 * exp(2*v_hat)`
                    var_hat = (s0_det * s0_det) * torch.exp((2.0 * v_hat.detach()).clamp(-8.0, 8.0))
                    ratio_ql = (rv_safe / var_hat.clamp_min(1e-12)).clamp_min(1e-12)
                    ql_row = ratio_ql - torch.log(ratio_ql) - 1.0
                    qlike_rv = torch.where(
                        rv_cnt > 0.0,
                        torch.where(ok_rv, ql_row, torch.zeros_like(ql_row)).sum()
                        / rv_cnt.clamp_min(1.0),
                        torch.zeros((), device=dev, dtype=torch.float64),
                    )

                # 4) `O(N log N)` Expected-Conditional-Rank Aux (`Astra §2.2`, <= 5% grad norm!)
                h_rk_safe = torch.where(
                    (elig & torch.isfinite(h_t).all(dim=-1)).unsqueeze(-1),
                    h_t,
                    torch.zeros_like(h_t),
                )
                z_hat_rank = (
                    self.rank_head(h_rk_safe.to(dtype=self.rank_head.weight.dtype))
                    .squeeze(-1)
                    .to(dtype=torch.float64)
                )
                loss_rank_raw = torch.zeros((), device=dev, dtype=torch.float64)
                rank_grad_scale = torch.ones((), device=dev, dtype=torch.float64)
                if self.config.rank_aux_weight > 0.0:
                    ok_h0 = ok_h[:, 0]
                    z_tgt_rank, rk_active = compute_exact_midrank_unit_target_fp64(
                        y64[:, 0], ok_h0, fm8_ids=pids, active_fm8_codes=codes
                    )
                    rk_cnt = rk_active.to(dtype=torch.float64).sum()
                    loss_rank_raw = torch.where(
                        rk_cnt > 0.0,
                        torch.where(
                            rk_active, (z_hat_rank - z_tgt_rank) ** 2, torch.zeros_like(z_hat_rank)
                        ).sum(),
                        torch.zeros((), device=dev, dtype=torch.float64),
                    )
                    # Exact zero-sync <= 5% trunk gradient norm cap when gradients are enabled!
                    if (
                        apply_rank_grad_cap
                        and torch.is_grad_enabled()
                        and h_t.requires_grad
                        and mu_t.requires_grad
                    ):
                        g_prim = torch.autograd.grad(
                            loss_mh, h_t, retain_graph=True, allow_unused=True
                        )[0]
                        g_aux = torch.autograd.grad(
                            self.config.rank_aux_weight * loss_rank_raw,
                            h_t,
                            retain_graph=True,
                            allow_unused=True,
                        )[0]
                        if g_prim is not None and g_aux is not None:
                            n_prim = torch.linalg.vector_norm(g_prim.detach().to(torch.float64))
                            n_aux = torch.linalg.vector_norm(g_aux.detach().to(torch.float64))
                            max_aux = float(self.config.rank_grad_cap_frac) * n_prim
                            rank_grad_scale = torch.where(
                                n_aux > max_aux,
                                (max_aux / n_aux.clamp_min(1e-30)).clamp(min=0.0, max=1.0),
                                torch.ones((), device=dev, dtype=torch.float64),
                            ).detach()

                loss_rank_eff = self.config.rank_aux_weight * rank_grad_scale * loss_rank_raw
                loss_total = loss_mh + self.config.rv_loss_weight * loss_rv + loss_rank_eff

                def _cast(t_v: Tensor) -> Tensor:
                    return t_v if out_dtype == torch.float64 else t_v.to(dtype=out_dtype)

            return {
                "loss_total": _cast(loss_total),
                "loss_mh_mse": _cast(loss_mh),
                "loss_rv": _cast(loss_rv),
                "loss_rank": _cast(loss_rank_eff),
                "qlike_rv": qlike_rv,
                "mu_centered": _cast(mu_cent_out),
                "v_hat_rv5": _cast(v_hat),
                "z_hat_rank": _cast(z_hat_rank),
                "rank_grad_scale": rank_grad_scale,
            }


# =============================================================================
# 5. First-Passage 3-Param Directional Calibrator + Triple Gate (NLL+Brier3+ECE)
# =============================================================================


@dataclass(frozen=True)
class CausalFP3ParamConfig3F:
    """Config for `CausalFP3ParamDirectionalCalibrator3F` (`Astra §3.5` + `#1370` §1.4)."""

    family: str = "F1"
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    t_min: float = 0.25
    t_max: float = 4.0
    b_clip: float = 1.0
    delta_clip: float = 1.5
    ridge_delta: float = 1e-2
    accept_tol: float = 1e-6
    ece_non_deterioration_tol: float = 5e-4
    n_ece_bins: int = 10
    max_newton_iters: int = 20
    fit_2param_base: bool = True
    max_allowed_day: int = DEV_END_EPOCH_DAY
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        object.__setattr__(self, "active_fm8_codes", validate_fm8_codes(self.active_fm8_codes))
        _require_strict_bool_flag(self.fit_2param_base, "fit_2param_base")
        _require_strict_bool_flag(self.enabled, "enabled")
        t_lo = _require_finite_float(self.t_min, "t_min")
        t_hi = _require_finite_float(self.t_max, "t_max")
        bc = _require_finite_float(self.b_clip, "b_clip")
        dc = _require_finite_float(self.delta_clip, "delta_clip")
        rd = _require_finite_float(self.ridge_delta, "ridge_delta")
        atol = _require_finite_float(self.accept_tol, "accept_tol")
        etol = _require_finite_float(self.ece_non_deterioration_tol, "ece_non_deterioration_tol")
        nb = _require_nonbool_int(self.n_ece_bins, "n_ece_bins")
        nit = _require_nonbool_int(self.max_newton_iters, "max_newton_iters")
        cap = _require_nonbool_int(self.max_allowed_day, "max_allowed_day")
        if not (0.05 <= t_lo < 1.0 < t_hi <= 20.0) or bc <= 0.0 or dc <= 0.0 or rd < 0.0:
            raise ValueError("Invalid FP 3-param bounds or ridge_delta")
        if atol < 0.0 or etol < 0.0 or nb < 2 or nit < 1:
            raise ValueError("Invalid FP acceptance tolerances, bins, or iterations")
        assert_discovery_day_sealed(
            cap, label="fp3_cal.max_allowed_day", max_allowed_day=DEV_END_EPOCH_DAY
        )


def _fp_logits_to_stage_probs_fp64(logits: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `[N, J, 3]` hazard logits `[up, down, surv]` to `(u_stage, d_stage, s_stage)`."""
    x = _as_strict_np_fp(logits, "logits", expected_ndim=3).astype(np.float64, copy=False)
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    pr = ex / np.sum(ex, axis=-1, keepdims=True)
    return pr[..., 0], pr[..., 1], pr[..., 2]


def _stage_to_cumulative_probs_fp64(
    u_st: Any, d_st: Any, s_st: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert stage `(u_j, d_j, s_j)` to cumulative path probs `(p_u_steps, p_d_steps, p_surv)`."""
    u_arr = _as_strict_np_fp(u_st, "u_st", expected_ndim=2).astype(np.float64, copy=False)
    d_arr = _as_strict_np_fp(d_st, "d_st", expected_ndim=2).astype(np.float64, copy=False)
    s_arr = _as_strict_np_fp(s_st, "s_st", expected_ndim=2).astype(np.float64, copy=False)
    if d_arr.shape != u_arr.shape or s_arr.shape != u_arr.shape:
        raise ValueError(
            f"Stage prob shape mismatch u={u_arr.shape}, d={d_arr.shape}, s={s_arr.shape}"
        )
    n, j_steps = u_arr.shape
    pu = np.zeros((n, j_steps), dtype=np.float64)
    pd = np.zeros((n, j_steps), dtype=np.float64)
    surv_prev = np.ones((n,), dtype=np.float64)
    for j in range(j_steps):
        pu[:, j] = surv_prev * u_arr[:, j]
        pd[:, j] = surv_prev * d_arr[:, j]
        surv_prev = surv_prev * s_arr[:, j]
    return pu, pd, surv_prev


def evaluate_fp_nll_brier_ece_bounds_fp64(
    p_u_steps: Any,
    p_d_steps: Any,
    p_surv: Any,
    fp_outcome: Any,
    fp_hit_step: Any,
    *,
    valid_mask: Any | None = None,
    n_ece_bins: int = 10,
) -> dict[str, float]:
    """Exact 5-outcome censored NLL, definitive/Manski Brier3_hi, and sharp `[ECE_lo, ECE_hi]`."""
    pu = _as_strict_np_fp(p_u_steps, "p_u_steps", expected_ndim=2).astype(np.float64, copy=False)
    pd = _as_strict_np_fp(p_d_steps, "p_d_steps", expected_ndim=2).astype(np.float64, copy=False)
    n, j_steps = pu.shape
    if pd.shape != (n, j_steps):
        raise ValueError(f"p_d_steps shape {pd.shape} != p_u_steps shape {pu.shape}")
    ps = _as_strict_np_fp(p_surv, "p_surv", expected_ndim=1).astype(np.float64, copy=False)
    if int(ps.shape[0]) != n:
        raise ValueError(f"p_surv len {ps.shape[0]} != {n}")
    oc = _as_strict_np_int64_1d(fp_outcome, n, "fp_outcome")
    hs = _as_strict_np_int64_1d(fp_hit_step, n, "fp_hit_step")
    vm = (
        np.ones((n,), dtype=np.bool_)
        if valid_mask is None
        else _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
    )
    nb_i = _require_nonbool_int(n_ece_bins, "n_ece_bins")
    if nb_i < 2:
        raise ValueError(f"n_ece_bins must be >= 2, got {nb_i}")
    n_ece_bins = nb_i
    eps = 1e-15

    is_cens = vm & (oc == FP_OUTCOME_RIGHT_CENSORED)
    is_unc = vm & (
        (oc == FP_OUTCOME_SURVIVE)
        | (oc == FP_OUTCOME_UP_HIT)
        | (oc == FP_OUTCOME_DOWN_HIT)
        | (oc == FP_OUTCOME_AMBIGUOUS)
    )
    valid_nll = is_unc | is_cens
    if not bool(np.any(valid_nll)):
        return {
            "censored_nll": float("nan"),
            "brier3_hi": float("nan"),
            "ece_down_lo": float("nan"),
            "ece_down_hi": float("nan"),
            "ece_down_floor": float("nan"),
        }

    hs_c = np.clip(hs, 0, j_steps - 1)
    ri = np.arange(n)
    cum_hit = np.cumsum(pu + pd, axis=1)
    p_s_k = np.clip(1.0 - cum_hit[ri, hs_c], eps, 1.0)
    lik = np.ones((n,), dtype=np.float64)
    lik = np.where(oc == FP_OUTCOME_SURVIVE, np.clip(ps, eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_UP_HIT, np.clip(pu[ri, hs_c], eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_DOWN_HIT, np.clip(pd[ri, hs_c], eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_AMBIGUOUS, np.clip(pu[ri, hs_c] + pd[ri, hs_c], eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_RIGHT_CENSORED, p_s_k, lik)
    nll = float(np.mean(-np.log(lik[valid_nll])))

    if not bool(np.any(is_unc)):
        return {
            "censored_nll": nll,
            "brier3_hi": float("nan"),
            "ece_down_lo": float("nan"),
            "ece_down_hi": float("nan"),
            "ece_down_floor": float("nan"),
        }

    p_u_tot = np.sum(pu[is_unc], axis=1)
    p_d_tot = np.sum(pd[is_unc], axis=1)
    p_s_tot = ps[is_unc]
    oc_u = oc[is_unc]
    b_s = (p_s_tot - 1.0) ** 2 + p_u_tot**2 + p_d_tot**2
    b_u = p_s_tot**2 + (p_u_tot - 1.0) ** 2 + p_d_tot**2
    b_d = p_s_tot**2 + p_u_tot**2 + (p_d_tot - 1.0) ** 2
    b_hi = np.where(
        oc_u == FP_OUTCOME_SURVIVE,
        b_s,
        np.where(
            oc_u == FP_OUTCOME_UP_HIT,
            b_u,
            np.where(oc_u == FP_OUTCOME_DOWN_HIT, b_d, np.maximum(b_u, b_d)),
        ),
    )
    brier3_hi = float(np.mean(b_hi))

    # Sharp partial-identification ECE-DOWN bounds (`Astra §3.5`):
    # ECE^+ = (1/n) sum_b max(|P_b - D_b|, |P_b - D_b - A_b|)
    # ECE^- = (1/n) sum_b max(0, D_b - P_b, P_b - D_b - A_b)
    n_u = float(oc_u.size)
    is_d = (oc_u == FP_OUTCOME_DOWN_HIT).astype(np.float64)
    is_a = (oc_u == FP_OUTCOME_AMBIGUOUS).astype(np.float64)
    bins = np.clip((p_d_tot * float(n_ece_bins)).astype(np.int64), 0, n_ece_bins - 1)
    ece_hi_sum = 0.0
    ece_lo_sum = 0.0
    for b in range(n_ece_bins):
        bm = bins == b
        if not bool(np.any(bm)):
            continue
        p_b = float(np.sum(p_d_tot[bm]))
        d_b = float(np.sum(is_d[bm]))
        a_b = float(np.sum(is_a[bm]))
        ece_hi_sum += max(abs(p_b - d_b), abs(p_b - d_b - a_b))
        ece_lo_sum += max(0.0, d_b - p_b, p_b - d_b - a_b)
    ece_floor = float(np.sum(is_a)) / (2.0 * n_u)
    return {
        "censored_nll": nll,
        "brier3_hi": brier3_hi,
        "ece_down_lo": float(ece_lo_sum / n_u),
        "ece_down_hi": float(ece_hi_sum / n_u),
        "ece_down_floor": ece_floor,
    }


def apply_directional_delta_to_stage_probs_fp64(
    u_st: Any, d_st: Any, s_st: Any, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Astra §3.5 exact 1-param directional bias preserving `u'_j + d'_j + s_j == 1` & `h_j`."""
    u_arr = _as_strict_np_fp(u_st, "u_st").astype(np.float64, copy=False)
    d_arr = _as_strict_np_fp(d_st, "d_st").astype(np.float64, copy=False)
    s_arr = _as_strict_np_fp(s_st, "s_st").astype(np.float64, copy=False)
    if d_arr.shape != u_arr.shape or s_arr.shape != u_arr.shape:
        raise ValueError(
            f"Stage prob shape mismatch u={u_arr.shape}, d={d_arr.shape}, s={s_arr.shape}"
        )
    d_val = _require_finite_float(delta, "delta")
    if d_val == 0.0:
        return u_arr.copy(), d_arr.copy(), s_arr.copy()
    eps = 1e-15
    h_st = np.clip(1.0 - s_arr, 0.0, 1.0)
    log_odds = np.log(np.clip(d_arr, eps, 1.0)) - np.log(np.clip(u_arr, eps, 1.0)) + d_val
    # Numerically stable sigmoid
    sig_d = np.where(
        log_odds >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(log_odds, -60.0, 60.0))),
        np.exp(np.clip(log_odds, -60.0, 60.0)) / (1.0 + np.exp(np.clip(log_odds, -60.0, 60.0))),
    )
    d_new = h_st * sig_d
    u_new = h_st - d_new
    return u_new, d_new, s_arr.copy()


class CausalFP3ParamDirectionalCalibrator3F:
    """Wave 3F First-Passage `(T_fp, b_surv, delta)` Calibrator with Triple Gate (`NLL+Brier3+ECE`).

    Wraps certified `E.CausalFP2ParamCalibrator3E` (when PyTorch/3E is available &
    `fit_2param_base`), then fits Astra §3.5's convex 1-param directional bias `delta` on hits
    preserving `u'_j + d'_j + s_j == 1` and total touch probability `h_j = 1 - s_j`. Accepts
    calibration per FM-8 partition IFF **all three** gates pass:
      (1) `censored_nll` strictly improves (`< before - accept_tol`),
      (2) `brier3_hi` strictly improves (`< before - accept_tol`), AND
      (3) `ece_down_hi <= ece_down_hi_before + ece_non_deterioration_tol`!
    """

    def __init__(self, config: CausalFP3ParamConfig3F | None = None) -> None:
        self.config = config if config is not None else CausalFP3ParamConfig3F()
        self.family = self.config.family
        self.enabled = self.config.enabled
        self._base_2p: Any | None = None
        if self.enabled and self.config.fit_2param_base and _HAS_TORCH:
            w3e = _load_wave3e_module()
            self._base_2p = w3e.CausalFP2ParamCalibrator3E(
                family=self.family,
                active_fm8_codes=self.config.active_fm8_codes,
                t_min=self.config.t_min,
                t_max=self.config.t_max,
                b_clip=self.config.b_clip,
                accept_tol=self.config.accept_tol,
                max_newton_iters=self.config.max_newton_iters,
                enabled=True,
            )
        self.params_by_partition: dict[int, tuple[float, float, float]] = {}
        self.fit_diagnostics: dict[int, dict[str, Any]] = {}

    def _fit_delta_newton(
        self, log_odds_hits: np.ndarray, y_down: np.ndarray, weights: np.ndarray
    ) -> float:
        """Exact convex 1D damped Newton on definitive UP/DOWN hits (`Astra §3.5`)."""
        if log_odds_hits.size < 5:
            return 0.0
        lam = float(self.config.ridge_delta)
        d_clip = float(self.config.delta_clip)
        delta = 0.0
        for _ in range(self.config.max_newton_iters):
            z = np.clip(log_odds_hits + delta, -50.0, 50.0)
            p = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
            grad = float(np.sum(weights * (p - y_down))) + lam * delta
            hess = float(np.sum(weights * p * (1.0 - p))) + lam
            if hess <= 1e-18:
                break
            step = grad / hess
            delta_new = min(max(delta - step, -d_clip), d_clip)
            if abs(delta_new - delta) < 1e-10:
                delta = delta_new
                break
            delta = delta_new
        return float(delta)

    def fit_cal_stage2(
        self,
        *,
        hazard_logits: Any,
        fp_outcome: Any,
        fp_hit_step: Any,
        fit_end_day: int,
        days: Any | None = None,
        mat_days: Any | None = None,
        weights: Any | None = None,
        valid_mask: Any | None = None,
        fm8_partition_ids: Any | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Fit per-FM-8 `(T_fp, b_surv, delta)` strictly on Mode-A matured `cal_stage2`."""
        fit_cap = assert_discovery_day_sealed(
            fit_end_day,
            label="fp3_cal.fit_end_day",
            max_allowed_day=self.config.max_allowed_day,
        )
        raw_lg = _as_strict_np_fp(hazard_logits, "hazard_logits", expected_ndim=3)
        lg64 = raw_lg.astype(np.float64, copy=False)
        n, j_steps, n_cls = lg64.shape
        if j_steps < 1 or n_cls != 3:
            raise ValueError(f"hazard_logits must be (N, J>=1, 3), got {lg64.shape}")
        oc = _as_strict_np_int64_1d(fp_outcome, n, "fp_outcome")
        hs = _as_strict_np_int64_1d(fp_hit_step, n, "fp_hit_step")
        d_arr = _as_strict_np_int64_1d(days, n, "days") if days is not None else None
        m_arr = _as_strict_np_int64_1d(mat_days, n, "mat_days") if mat_days is not None else None
        if d_arr is not None:
            for d_v in np.unique(d_arr).tolist():
                assert_discovery_day_sealed(
                    int(d_v), label="fp3_cal.days", max_allowed_day=self.config.max_allowed_day
                )
        if m_arr is not None:
            for m_v in np.unique(m_arr).tolist():
                assert_discovery_day_sealed(
                    int(m_v), label="fp3_cal.mat_days", max_allowed_day=self.config.max_allowed_day
                )
        if d_arr is not None and m_arr is not None:
            bad_ord = np.flatnonzero(m_arr < d_arr)
            if int(bad_ord.size) > 0:
                b0 = int(bad_ord[0])
                raise Wave3FCausalityError(
                    f"fp3_cal: MATURITY_VIOLATION mat_day={int(m_arr[b0])} < "
                    f"origin_day={int(d_arr[b0])}"
                )
            bad_span = np.flatnonzero((d_arr < RESERVE_START_DAY) & (m_arr > RESERVE_END_DAY))
            if int(bad_span.size) > 0:
                b0 = int(bad_span[0])
                raise Wave3FSealError(
                    f"fp3_cal: RESERVE_SPANNING_VIOLATION origin_day={int(d_arr[b0])} -> "
                    f"mat_day={int(m_arr[b0])} crosses 2006-2009 "
                    f"[{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
                )
        w_arr = (
            _as_strict_np_fp(weights, "weights", expected_ndim=1).astype(np.float64, copy=False)
            if weights is not None
            else np.ones((n,), dtype=np.float64)
        )
        if int(w_arr.shape[0]) != n:
            raise ValueError(f"weights len {w_arr.shape[0]} != {n}")
        vm = (
            _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        pids = (
            _as_strict_np_int64_1d(fm8_partition_ids, n, "fm8_partition_ids")
            if fm8_partition_ids is not None
            else np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        )

        if not self.enabled:
            return {}

        # Optional 2-param `(T_fp, b_surv)` fit first (uses certified Wave 3E when torch available,
        # or pure-NumPy FP64 coordinate Newton fallback in pure-NumPy audit environments!)
        t_by_p: dict[int, float] = {p: 1.0 for p in self.config.active_fm8_codes}
        b_by_p: dict[int, float] = {p: 0.0 for p in self.config.active_fm8_codes}
        if self._base_2p is not None:
            self._base_2p.fit_cal_stage2(
                hazard_logits=lg64,
                fp_outcome=oc,
                fp_hit_step=hs,
                fit_end_day=fit_cap,
                days=d_arr,
                mat_days=m_arr,
                weights_kish=w_arr,
                valid_mask=vm,
                fm8_partition_ids=pids,
                max_allowed_day=self.config.max_allowed_day,
            )
            for p, (t_v, b_v) in self._base_2p.params_by_partition.items():
                t_by_p[p] = float(t_v)
                b_by_p[p] = float(b_v)
        elif self.config.fit_2param_base:
            cal_m_fb = (
                vm & np.all(np.isfinite(lg64), axis=(1, 2)) & np.isfinite(w_arr) & (w_arr > 0.0)
            )
            if d_arr is not None:
                cal_m_fb = cal_m_fb & (d_arr <= fit_cap)
            if m_arr is not None:
                cal_m_fb = cal_m_fb & (m_arr <= fit_cap)
            for p in self.config.active_fm8_codes:
                in_p = cal_m_fb & (pids == p)
                if int(np.sum(in_p)) < 10:
                    continue
                lg_p = lg64[in_p]
                oc_p = oc[in_p]
                hs_p = np.clip(hs[in_p], 0, j_steps - 1)
                t_cur, b_cur = 1.0, 0.0
                # Deterministic grid + refinement over (T_fp, b_surv)
                best_l = float("inf")
                for t_g in (0.5, 0.75, 1.0, 1.35, 1.8, 2.5):
                    for b_g in (-0.6, -0.3, 0.0, 0.3, 0.6):
                        lc = (lg_p - np.max(lg_p, axis=-1, keepdims=True)) / t_g
                        lc[..., 2] += b_g
                        uc, dc, sc = _fp_logits_to_stage_probs_fp64(lc)
                        puc, pdc, psc = _stage_to_cumulative_probs_fp64(uc, dc, sc)
                        nl = evaluate_fp_nll_brier_ece_bounds_fp64(puc, pdc, psc, oc_p, hs_p)[
                            "censored_nll"
                        ]
                        if math.isfinite(nl) and nl < best_l:
                            best_l, t_cur, b_cur = nl, t_g, b_g
                t_by_p[p], b_by_p[p] = float(t_cur), float(b_cur)

        cal_m = vm & np.all(np.isfinite(lg64), axis=(1, 2)) & np.isfinite(w_arr) & (w_arr > 0.0)
        if d_arr is not None:
            cal_m = cal_m & (d_arr <= fit_cap)
        if m_arr is not None:
            cal_m = cal_m & (m_arr <= fit_cap)

        self.params_by_partition.clear()
        self.fit_diagnostics.clear()
        eps = 1e-15

        for p in self.config.active_fm8_codes:
            in_p = cal_m & (pids == p)
            if int(np.sum(in_p)) < 10:
                self.params_by_partition[p] = (1.0, 0.0, 0.0)
                self.fit_diagnostics[p] = {"accepted": False, "reason": "insufficient_samples"}
                continue
            lg_p = lg64[in_p]
            oc_p = oc[in_p]
            hs_p = np.clip(hs[in_p], 0, j_steps - 1)
            w_p = w_arr[in_p]

            # Raw uncalibrated baseline metrics
            u0, d0, s0 = _fp_logits_to_stage_probs_fp64(lg_p)
            pu0, pd0, ps0 = _stage_to_cumulative_probs_fp64(u0, d0, s0)
            m_raw = evaluate_fp_nll_brier_ece_bounds_fp64(
                pu0, pd0, ps0, oc_p, hs_p, n_ece_bins=self.config.n_ece_bins
            )

            # Evaluate Candidate A `(T_fp, b_surv, delta_2p)` AND Candidate B `(1.0, 0.0, delta)`
            best_cand: tuple[float, float, float] = (1.0, 0.0, 0.0)
            best_metrics = m_raw
            accepted = False

            t_2p, b_2p = t_by_p[p], b_by_p[p]
            cand_bases: list[tuple[float, float]] = [(1.0, 0.0)]
            if (t_2p != 1.0) or (b_2p != 0.0):
                cand_bases.insert(0, (t_2p, b_2p))

            for t_c, b_c in cand_bases:
                lg_c = (lg_p - np.max(lg_p, axis=-1, keepdims=True)) / t_c
                lg_c[..., 2] += b_c
                u_c, d_c, s_c = _fp_logits_to_stage_probs_fp64(lg_c)
                # Fit directional `delta` strictly on definitive UP (1) / DOWN (2) hits
                def_hit = (oc_p == FP_OUTCOME_UP_HIT) | (oc_p == FP_OUTCOME_DOWN_HIT)
                if int(np.sum(def_hit)) >= 5:
                    hi_idx = np.flatnonzero(def_hit)
                    hs_h = hs_p[hi_idx]
                    u_h = u_c[hi_idx, hs_h]
                    d_h = d_c[hi_idx, hs_h]
                    lo_h = np.log(np.clip(d_h, eps, 1.0)) - np.log(np.clip(u_h, eps, 1.0))
                    yd_h = (oc_p[hi_idx] == FP_OUTCOME_DOWN_HIT).astype(np.float64)
                    delta_c = self._fit_delta_newton(lo_h, yd_h, w_p[hi_idx])
                else:
                    delta_c = 0.0

                for d_try in (delta_c, 0.0):
                    u_f, d_f, s_f = apply_directional_delta_to_stage_probs_fp64(
                        u_c, d_c, s_c, d_try
                    )
                    pu_f, pd_f, ps_f = _stage_to_cumulative_probs_fp64(u_f, d_f, s_f)
                    m_f = evaluate_fp_nll_brier_ece_bounds_fp64(
                        pu_f, pd_f, ps_f, oc_p, hs_p, n_ece_bins=self.config.n_ece_bins
                    )
                    nll_ok = m_f["censored_nll"] < m_raw["censored_nll"] - self.config.accept_tol
                    brier_ok = m_f["brier3_hi"] < m_raw["brier3_hi"] - self.config.accept_tol
                    ece_ok = (
                        m_f["ece_down_hi"]
                        <= m_raw["ece_down_hi"] + self.config.ece_non_deterioration_tol
                    )
                    if (
                        nll_ok
                        and brier_ok
                        and ece_ok
                        and m_f["censored_nll"] < best_metrics["censored_nll"]
                    ):
                        best_cand = (float(t_c), float(b_c), float(d_try))
                        best_metrics = m_f
                        accepted = True

            self.params_by_partition[p] = best_cand
            self.fit_diagnostics[p] = {
                "accepted": accepted,
                "T_fp": best_cand[0],
                "b_surv": best_cand[1],
                "delta": best_cand[2],
                "nll_before": m_raw["censored_nll"],
                "nll_after": best_metrics["censored_nll"],
                "brier3_hi_before": m_raw["brier3_hi"],
                "brier3_hi_after": best_metrics["brier3_hi"],
                "ece_down_hi_before": m_raw["ece_down_hi"],
                "ece_down_hi_after": best_metrics["ece_down_hi"],
            }
        return dict(self.fit_diagnostics)

    def transform_probs(
        self,
        hazard_logits: Any,
        *,
        fm8_partition_ids: Any | None = None,
        valid_mask: Any | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply fitted `(T_fp, b_surv, delta)` per FM-8 partition (`0-ULP` identity when OFF)."""
        raw_lg = _as_strict_np_fp(hazard_logits, "hazard_logits", expected_ndim=3)
        lg64 = raw_lg.astype(np.float64, copy=False)
        n, j_steps, n_cls = lg64.shape
        if j_steps < 1 or n_cls != 3:
            raise ValueError(f"hazard_logits must be (N, J>=1, 3), got {lg64.shape}")
        vm = (
            _as_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        pids = (
            _as_strict_np_int64_1d(fm8_partition_ids, n, "fm8_partition_ids")
            if fm8_partition_ids is not None
            else np.full((n,), int(self.config.active_fm8_codes[0]), dtype=np.int64)
        )
        u_out, d_out, s_out = _fp_logits_to_stage_probs_fp64(lg64)
        if self.enabled and self.params_by_partition:
            for p, (t_v, b_v, d_v) in self.params_by_partition.items():
                if (t_v == 1.0) and (b_v == 0.0) and (d_v == 0.0):
                    continue
                in_p = vm & (pids == p) & np.all(np.isfinite(lg64), axis=(1, 2))
                if not bool(np.any(in_p)):
                    continue
                lg_p = (lg64[in_p] - np.max(lg64[in_p], axis=-1, keepdims=True)) / t_v
                lg_p[..., 2] += b_v
                u_c, d_c, s_c = _fp_logits_to_stage_probs_fp64(lg_p)
                u_f, d_f, s_f = apply_directional_delta_to_stage_probs_fp64(u_c, d_c, s_c, d_v)
                u_out[in_p], d_out[in_p], s_out[in_p] = u_f, d_f, s_f

        pu, pd, ps = _stage_to_cumulative_probs_fp64(u_out, d_out, s_out)
        return {
            "u_stage": u_out,
            "d_stage": d_out,
            "s_stage": s_out,
            "p_up_steps": pu,
            "p_down_steps": pd,
            "p_surv_terminal": ps,
        }


# =============================================================================
# 6. Runtime Hostile Refutation Guards (`3F-K08`, `3F-K09`, `3F-K10`)
# =============================================================================


def audit_eligible_support_nan_drop_3f_k09(
    y_true: Any,
    pred: Any,
    eligible_at_origin: Any,
    *,
    max_missing_frac: float = 0.0,
) -> dict[str, Any]:
    """`3F-K09`: Detect any NaN/Inf drop of eligible adverse episodes (`0` silent support loss!)."""
    yv = _as_strict_np_fp(y_true, "y_true", expected_ndim=1).astype(np.float64, copy=False)
    pv = _as_strict_np_fp(pred, "pred", expected_ndim=1).astype(np.float64, copy=False)
    n = int(yv.size)
    if int(pv.size) != n:
        raise ValueError(f"pred len {pv.size} != y_true len {n}")
    elig = _as_strict_np_bool_1d(eligible_at_origin, n, "eligible_at_origin")
    mf = _require_finite_float(max_missing_frac, "max_missing_frac")
    if not (0.0 <= mf <= 1.0):
        raise ValueError(f"max_missing_frac must be in [0, 1], got {mf}")
    n_elig = int(np.sum(elig))
    if n_elig == 0:
        return {"n_eligible": 0, "n_pred_nonfinite": 0, "n_y_nonfinite": 0, "k09_pass": True}
    bad_p = elig & (~np.isfinite(pv))
    bad_y = elig & (~np.isfinite(yv))
    n_bp = int(np.sum(bad_p))
    n_by = int(np.sum(bad_y))
    drop_frac = float(n_bp) / float(n_elig)
    return {
        "n_eligible": n_elig,
        "n_pred_nonfinite": n_bp,
        "n_y_nonfinite": n_by,
        "pred_drop_frac": drop_frac,
        "k09_pass": bool(drop_frac <= mf),
    }


def verify_horizon_o2o_identity_3f_k10(
    open_px: Any,
    y_h4: Any,
    valid_h4: Any,
    *,
    horizons: Sequence[int] = HORIZON_DAYS_4,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """`3F-K10`: Verify physical `y_h[t, i] == open[t+h+1, i]/open[t+1, i] - 1` across horizons."""
    op = _as_strict_np_fp(open_px, "open_px", expected_ndim=2).astype(np.float64, copy=False)
    yh = _as_strict_np_fp(y_h4, "y_h4", expected_ndim=3).astype(np.float64, copy=False)
    vh = _as_strict_np_bool(valid_h4, "valid_h4", expected_ndim=3)
    t_len, n_a = op.shape
    h_tuple = tuple(_require_nonbool_int(h, "horizons item") for h in horizons)
    if yh.shape != (t_len, n_a, len(h_tuple)) or vh.shape != yh.shape:
        raise ValueError(f"Shape mismatch open={op.shape}, y_h4={yh.shape}, valid_h4={vh.shape}")
    tol_f = _require_finite_float(tol, "tol")
    max_err_by_h: dict[int, float] = {}
    all_ok = True
    for col_i, h in enumerate(h_tuple):
        if h < 1 or t_len <= h + 1:
            max_err_by_h[h] = 0.0
            continue
        # Any valid label beyond t_len - h - 2 has no exit price -> automatic K10 breach!
        if bool(np.any(vh[t_len - h - 1 :, :, col_i])):
            max_err_by_h[h] = float("inf")
            all_ok = False
            continue
        sl_v = vh[: t_len - h - 1, :, col_i]
        if not bool(np.any(sl_v)):
            max_err_by_h[h] = 0.0
            continue
        o_in = op[1 : t_len - h, :]
        o_ex = op[1 + h : t_len, :]
        ok_px = sl_v & np.isfinite(o_in) & np.isfinite(o_ex) & (o_in > 0.0) & (o_ex > 0.0)
        if int(np.sum(ok_px)) != int(np.sum(sl_v)):
            max_err_by_h[h] = float("inf")
            all_ok = False
            continue
        exp_r = o_ex[ok_px] / o_in[ok_px] - 1.0
        obs_r = yh[: t_len - h - 1, :, col_i][ok_px]
        err = float(np.max(np.abs(obs_r - exp_r)))
        max_err_by_h[h] = err
        if not math.isfinite(err) or err > tol_f:
            all_ok = False
    return {"max_err_by_horizon": max_err_by_h, "k10_pass": all_ok}


def audit_candidate_dedup_and_cash_3f_k08(
    candidate_returns: Any,
    *,
    dup_corr_tol: float = 0.9999,
    min_std: float = 1e-12,
) -> dict[str, Any]:
    """`3F-K08`: Reject duplicate candidates (`corr > 0.9999`) or cash padding in PBO/DSR."""
    mat = _as_strict_np_fp(candidate_returns, "candidate_returns", expected_ndim=2).astype(
        np.float64, copy=False
    )
    t_len, m_cand = mat.shape
    if t_len < 5 or m_cand < 1:
        raise ValueError(f"candidate_returns must be (T>=5, M>=1), got {mat.shape}")
    stds = np.std(mat, axis=0)
    cash_cols = [int(j) for j in range(m_cand) if float(stds[j]) <= min_std]
    dup_pairs: list[tuple[int, int]] = []
    if m_cand >= 2:
        valid_j = [j for j in range(m_cand) if float(stds[j]) > min_std]
        for a_idx in range(len(valid_j)):
            ja = valid_j[a_idx]
            xa = mat[:, ja] - float(np.mean(mat[:, ja]))
            na = math.sqrt(float(np.dot(xa, xa)))
            for b_idx in range(a_idx + 1, len(valid_j)):
                jb = valid_j[b_idx]
                xb = mat[:, jb] - float(np.mean(mat[:, jb]))
                nb = math.sqrt(float(np.dot(xb, xb)))
                corr = float(np.dot(xa, xb) / max(na * nb, 1e-30))
                if corr >= dup_corr_tol:
                    dup_pairs.append((ja, jb))
    return {
        "n_candidates": m_cand,
        "cash_columns": cash_cols,
        "duplicate_pairs": dup_pairs,
        "k08_pass": bool(not cash_cols and not dup_pairs),
    }

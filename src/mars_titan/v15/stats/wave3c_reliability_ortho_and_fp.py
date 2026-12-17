#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3C Reliability, 3-Level Orthogonal Readout & First-Passage Engine.

Brand-new standalone Wave 3C module (`scratch/` ONLY — ZERO edits to `src/`, `tests/`, `native/`,
or live Wave 3B files!). Synthesizes `#680/#683/#690/#691/#694/#696/#698/#700/#701`:

  1. `MaturedOriginQueue` (`INV-123` / `INV-159`):
     - Strictly causal `lag >= 2` (`mat_day <= cur_day`) FIFO binding exact
       `(origin_day, mat_day, origin_x0, origin_reg, matured_y, matured_preds, asset_ids)`,
       flushing completely on `is_segment_start` / `raw_gap > 30`, plus smooth
       `3.0 * tanh((z - z_bar) / 3.0)` curing `61%` rail-clipping.
  2. `ORTHO-3L-V1` 3-Level Weighted Gram-Orthogonal Readout (`T2-AUD-03/04`, `T3-AUD-06`):
     - Exact `O(N * K^2)` FP64 weighted Gram orthogonalization (`< 1e-15`, works for BOTH hard
       and soft cluster memberships `P_{t-1}`) projecting `V_mkt _|_w V_sec _|_w V_idio` AFTER
       return reconstruction; allowlisted zero-asymmetry `MarketModeRidgeSubHead`; closed-form
       `cal_stage2` Ridge-shrunk Campbell–Thompson scalars (`b_mkt in [0,1]` prior `0.0`,
       `b_sec in [0,1]` prior `0.5`, `a_idio in [0.5, 1.5]` prior `1.0`); FP64 2nd-moment
       logger; and 2 `stop_gradient(H)` linear heads (`rank_head`, `sigmoid(direction_head)`).
  3. `FP-CAL-V2` (`FirstPassageHazardHead` Cure + 6-Outcome Sharp Manski + `Thm 9` Coherence):
     - Mature-train Jeffreys step biases `b_j = [ln(u_j/s_j), ln(d_j/s_j), 0]`, zero-init final
       residual, 2 vol-clock features, `RIGHT_CENSORED (4)` label & NLL, decoupled `opt_fp`
       (`AdamW lr=1e-3`, NO shared grad clip), `0-XOR` detached `mu_a` SNR (`uint8` wordwise
       `assert_bitwise_equal`), unified-denominator `[0,2]/[0,1]/[0,2/3]` Brier3 & empirical-prior
       BSS, exact 6-outcome sharp Manski `[p_adv_lo, p_adv_hi]` & `[B^-, B^+]` via Tier-0
       empirical vol-stratum `eta(X)` lookup (`T3-AUD-02`), and `Thm 9` `L1`-minimal (`2*delta`)
       `P(surv) <= P(|Y| < b)` cross-head coherence projection.
  4. `CHB-CAL-V2` (Unified `crps_issued` + Lag-2 Asymmetric 9-Quantile Conformal + PAVA +
     `SEAL-04` Core Isolation + `FZ0` + Proper-Loss `AURC/AUGRC`):
     - Emits `crps_issued` (9-quantile primary) + `crps_gaussian_exact` (legacy bridge,
       `T3-AUD-03`); guards optional Two-Slope `Q'(u)` strictly on joint `CRPS + Q50 MAE +
       Q50 cov` (`T58-NEON-01`); implements Team #3 `§5.12` lag-2 online `B_t` + PAVA with
       `SEAL-04` Core-isolated `B_t^{core}` (`T3-AUD-05`), `mean_shift_cal`, Fissler–Ziegel `FZ0`,
       and volatility-conditioned anti-cheating `AURC/E-AURC/AUGRC` (`T3-AUD-04`).
  5. Decoupled 3-Clock Paired-DM HAC + 6-Block IM Causal Selector + Dual Honest `DSR` Ledger
     (`T3-AUD-01`) + `GP-01`-Filtered Embargoed CSCV (`horizon>=2, embargo>=2`) + Executable
     `H_O2O` `cal_rl` Return Extraction (`T58-NEON-02`).

Invariants: ZERO top-level `torch`, strict IEEE-754 FP32/FP64, `0` bare `assert`s, `0` host syncs
in hot forward/loss paths, double-`where` `0*NaN` safe, exact `0-ULP` OFF pass-through, standalone
`F1..F5` (`#419`), `O(N)` / `O(NK^2)` to `N = 15,000`, `0` Mode B (`>= 19723`) / `EVAL` (`> 18627`).
"""

from __future__ import annotations

import copy
import itertools
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Constants & Strict Discovery Seals
# ---------------------------------------------------------------------------

MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01T00:00:00Z strictly sealed
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (strictly pre-EVAL 2021-2023)
RESERVE_START_DAY: int = 13149  # 2006-01-01 confirmation reserve start
RESERVE_END_DAY: int = 14609  # 2009-12-31 confirmation reserve end

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")

QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
GAUSSIAN_Z_9: tuple[float, ...] = (
    -2.3263478740408408,
    -1.6448536269514722,
    -1.2815515655446004,
    -0.6744897501960817,
    0.0,
    0.6744897501960817,
    1.2815515655446004,
    1.6448536269514722,
    2.3263478740408408,
)
EULER_MASCHERONI: float = 0.5772156649015329
SQRT_2: float = math.sqrt(2.0)
INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_PI: float = 1.0 / math.sqrt(math.pi)

# Extended First-Passage Outcome Codes (`T58-NEON-03` adds RIGHT_CENSORED = 4)
FP_OUTCOME_SURVIVE: int = 0
FP_OUTCOME_UP_HIT: int = 1
FP_OUTCOME_DOWN_HIT: int = 2
FP_OUTCOME_AMBIGUOUS: int = 3
FP_OUTCOME_RIGHT_CENSORED: int = 4

# Strict zero-asymmetry market-mode feature allowlist (0% stock-level survivorship!)
ALLOWED_MARKET_MODE_PREFIXES: tuple[str, ...] = (
    "cboe_",
    "macro_",
    "kf_",
    "mkt_1m_",
    "breadth_",
    "d2_regime_",
    "vol_channel_",
)
FORBIDDEN_MARKET_MODE_SUBSTRINGS: tuple[str, ...] = (
    "intraday_10tf",
    "price_raw",
    "vol_raw",
    "quantmind",
    "csr_",
    "scaler_train",
    "static_gics",
    "static_sic",
    "asset_id",
)

# `GP-01` canonical fractional participation bars (verified live in `exact_gp_gatheral_planner.py`)
GP01_MIN_MEAN_GROSS: float = 0.50
GP01_MIN_ACTIVE_FILL_FRAC: float = 76.0 / 756.0
GP01_MIN_EXPOSED_FRAC: float = 152.0 / 756.0


class SealViolationError(RuntimeError):
    """Raised fail-closed on Mode B (`>= 19723`), EVAL (`> 18627`), or Reserve (`2006-2009`)."""


class CausalityViolationError(RuntimeError):
    """Raised fail-closed on lookahead, unmatured `mat_day > cur_day`, or missing purge/embargo."""


class BitwiseParityError(AssertionError):
    """Raised fail-closed when wordwise `uint8` `assert_bitwise_equal` detects >=1 differing bit."""


# ---------------------------------------------------------------------------
# 0. Strict Precision, Seals, Wordwise `uint8` Parity & Normal CDF/PPF Utils
# ---------------------------------------------------------------------------


def validate_standalone_family(family: str) -> FamilyCode:
    if not isinstance(family, str):
        raise TypeError(f"family must be str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r}"
        )
    return fam  # type: ignore[return-value]


def assert_strict_fp32_or_fp64(x: Any, *, name: str = "array") -> None:
    """Reject sub-FP32 dtypes (`float16`, `bfloat16`, `float8`) fail-closed."""
    dt = getattr(x, "dtype", None)
    if dt is None:
        return
    dt_s = str(dt).lower()
    if "float16" in dt_s or "bfloat16" in dt_s or "float8" in dt_s:
        raise TypeError(f"STRICT_FP32_FP64_VIOLATION: {name} has forbidden dtype {dt!r}")


def assert_discovery_day_sealed(
    day_int: int,
    *,
    label: str = "session",
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
) -> int:
    """Fail-closed seal against Mode B (`>= 19723`), EVAL (`> 18627`), & 2006-2009 Reserve."""
    if not bool(forbid_reserve):
        raise SealViolationError(
            f"RESERVE_SEAL_CANNOT_BE_DISABLED ({label}): forbid_reserve must be True"
        )
    d = int(day_int)
    cap = int(max_allowed_day)
    if d >= MODE_B_EPOCH_DAY:
        raise SealViolationError(f"MODE_B_SEAL_VIOLATION ({label}): day={d} >= {MODE_B_EPOCH_DAY}")
    if cap >= MODE_B_EPOCH_DAY or cap > DEV_END_EPOCH_DAY:
        raise SealViolationError(
            f"INVALID_DISCOVERY_CAP ({label}): max_allowed_day={cap} > DEV_END={DEV_END_EPOCH_DAY}"
        )
    if d > cap:
        raise SealViolationError(
            f"DISCOVERY_SEAL_VIOLATION ({label}): day={d} > max_allowed_day={cap}"
        )
    if RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise SealViolationError(
            f"RESERVE_2006_2009_VIOLATION ({label}): day={d} in "
            f"[{RESERVE_START_DAY}, {RESERVE_END_DAY}]"
        )
    return d


def assert_bitwise_equal(a: Any, b: Any, *, label: str = "tensor") -> None:
    """Wordwise `uint8` exact bitwise equality (`#696 §6.3`, immune to aggregate XOR cancellation).

    Accepts `np.ndarray`, NumPy scalars, or `torch.Tensor` (including 0-D scalars: checks exact
    original shape, exact dtype, AND every single raw byte via flat `uint8` view!).
    """
    a_is_t = hasattr(a, "detach") and callable(a.detach)
    b_is_t = hasattr(b, "detach") and callable(b.detach)
    if a_is_t or b_is_t:
        import torch  # noqa: PLC0415

        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            raise BitwiseParityError(
                f"BITWISE_TYPE_MISMATCH ({label}): {type(a).__name__} vs {type(b).__name__}"
            )
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            raise BitwiseParityError(
                f"BITWISE_META_MISMATCH ({label}): ({tuple(a.shape)}, {a.dtype}) != "
                f"({tuple(b.shape)}, {b.dtype})"
            )
        if a.numel() == 0:
            return
        ba = a.detach().contiguous().reshape(-1).view(torch.uint8)
        bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
        if not bool(torch.equal(ba, bb)):
            n_diff = int((ba != bb).sum().item())
            raise BitwiseParityError(
                f"BITWISE_MISMATCH ({label}): {n_diff} differing bytes in shape={tuple(a.shape)}"
            )
        return

    a_raw = np.asarray(a)
    b_raw = np.asarray(b)
    if a_raw.shape != b_raw.shape or a_raw.dtype != b_raw.dtype:
        raise BitwiseParityError(
            f"BITWISE_META_MISMATCH ({label}): ({a_raw.shape}, {a_raw.dtype}) != "
            f"({b_raw.shape}, {b_raw.dtype})"
        )
    if a_raw.size == 0:
        return
    ba = np.ascontiguousarray(a_raw).reshape(-1).view(np.uint8)
    bb_u8 = np.ascontiguousarray(b_raw).reshape(-1).view(np.uint8)
    if not bool(np.array_equal(ba, bb_u8)):
        n_diff = int(np.sum(ba != bb_u8))
        raise BitwiseParityError(
            f"BITWISE_MISMATCH ({label}): {n_diff} differing bytes in shape={a_raw.shape}"
        )


def _norm_cdf_scalar(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / SQRT_2)


def _norm_ppf_scalar(p: float) -> float:
    """Acklam rational approximation to standard normal quantile (`< 1.15e-9`, pure stdlib)."""
    pf = float(p)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_lo = 0.02425
    p_hi = 1.0 - p_lo
    if pf < p_lo:
        q = math.sqrt(-2.0 * math.log(pf))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if pf <= p_hi:
        q = pf - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - pf))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _newey_west_bartlett_lrv_fp64(
    x: np.ndarray, *, max_lag: int | None = None
) -> tuple[float, int]:
    """Newey–West Bartlett long-run variance estimator in strict FP64 (non-negative clamped)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    t = int(arr.size)
    if t < 2:
        return 0.0, 0
    xc = arr - float(np.mean(arr))
    g0 = float(np.dot(xc, xc)) / float(t)
    lag = (
        int(max_lag)
        if max_lag is not None
        else max(0, min(t - 1, int(math.floor(4.0 * ((float(t) / 100.0) ** (2.0 / 9.0))))))
    )
    lrv = g0
    for k in range(1, lag + 1):
        w_k = 1.0 - float(k) / float(lag + 1)
        g_k = float(np.dot(xc[k:], xc[:-k])) / float(t)
        lrv += 2.0 * w_k * g_k
    return max(lrv, 0.0), lag


# ---------------------------------------------------------------------------
# 1. `MaturedOriginQueue` (`lag >= 2`, `mat_day <= cur_day`, `INV-123/159`)
# ---------------------------------------------------------------------------


def smooth_matured_target_tanh(
    z: Any,
    *,
    valid_mask: Any | None = None,
    scale: float = 3.0,
    enabled: bool = True,
) -> Any:
    """Smooth `3.0 * tanh((z - z_bar) / 3.0)` replacing `F1`'s `61%` rail-clipping (`0*NaN` safe).

    - `enabled=False` returns `z` unchanged (`0-ULP` OFF pass-through!).
    - Zero host syncs on PyTorch tensors (`CUDAGraph`-safe) and exact double-`where` sanitization.
    """
    if not enabled:
        return z
    assert_strict_fp32_or_fp64(z, name="z")
    sc = float(scale)
    if not (math.isfinite(sc) and sc > 0.0):
        raise ValueError(f"scale must be finite > 0, got {scale}")

    if hasattr(z, "detach") and callable(z.detach):
        import torch  # noqa: PLC0415

        ok = torch.isfinite(z)
        if valid_mask is not None:
            vm = valid_mask.to(device=z.device, dtype=torch.bool)
            if tuple(vm.shape) == tuple(z.shape):
                pass
            elif vm.ndim == 1 and int(vm.shape[0]) == int(z.shape[0]):
                vm = vm.reshape(int(z.shape[0]), *([1] * (z.ndim - 1)))
            else:
                raise ValueError(
                    f"MATURED_MASK_SHAPE_MISMATCH: valid_mask.shape={tuple(vm.shape)} "
                    f"incompatible with z.shape={tuple(z.shape)}"
                )
            ok = ok & vm
        z_safe = torch.where(ok, z, torch.zeros_like(z))
        cnt = ok.to(dtype=z.dtype).sum(dim=0, keepdim=True).clamp_min(1.0)
        z_bar = z_safe.sum(dim=0, keepdim=True) / cnt
        out = sc * torch.tanh((z_safe - z_bar) / sc)
        return torch.where(ok, out, torch.zeros_like(out))

    arr = np.asarray(z, dtype=np.float64)
    ok_np = np.isfinite(arr)
    if valid_mask is not None:
        vm_np = np.asarray(valid_mask, dtype=bool)
        if vm_np.shape == arr.shape:
            pass
        elif vm_np.ndim == 1 and int(vm_np.shape[0]) == int(arr.shape[0]):
            vm_np = vm_np.reshape(int(arr.shape[0]), *([1] * (arr.ndim - 1)))
        else:
            raise ValueError(
                f"MATURED_MASK_SHAPE_MISMATCH: valid_mask.shape={vm_np.shape} "
                f"incompatible with z.shape={arr.shape}"
            )
        ok_np = ok_np & vm_np
    z_s = np.where(ok_np, arr, 0.0)
    cnt_np = np.maximum(np.sum(ok_np, axis=0, keepdims=True).astype(np.float64), 1.0)
    z_bar_np = np.sum(z_s, axis=0, keepdims=True) / cnt_np
    out_np = sc * np.tanh((z_s - z_bar_np) / sc)
    return np.where(ok_np, out_np, 0.0)


def _count_weekdays_between(day_start: int, day_end: int) -> int:
    """Count Mon–Fri trading weekdays strictly in `(day_start, day_end]` (epoch 0 = Thu)."""
    s = int(day_start)
    e = int(day_end)
    if e <= s:
        return 0
    span = e - s
    full_weeks, rem = divmod(span, 7)
    cnt = full_weeks * 5
    for step in range(1, rem + 1):
        if ((s + step + 3) % 7) < 5:
            cnt += 1
    return cnt


def _is_weekday_epoch(day: int) -> bool:
    """True iff UTC epoch day falls on Mon–Fri (epoch 0 = 1970-01-01 = Thursday)."""
    return ((int(day) + 3) % 7) < 5


def _snapshot_mutable(val: Any) -> Any:
    """Deep-clone mutable arrays/tensors/containers so in-place mutations cannot alias queues."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return val.copy()
    if hasattr(val, "detach") and callable(val.detach):
        return val.detach().clone()
    return copy.deepcopy(val)


@dataclass(frozen=True)
class MaturedOriginRecord:
    """Immutable FIFO record binding exact origin inputs/regime to its matured target."""

    origin_day: int
    mat_day: int
    origin_x0: Any
    origin_reg: Any
    matured_y: Any
    matured_preds: Any = None
    asset_ids: Any = None
    valid_mask: Any = None
    segment_id: int = 0
    origin_session_idx: int = 0
    mat_session_idx: int = 2


class MaturedOriginQueue:
    """Strictly causal `lag >= 2` FIFO queue (`mat_day <= cur_day`, `INV-123`, `INV-159`).

    - Guarantees NO unmatured target (`mat_day > cur_day` OR trading-session lag `< 2`) can EVER
      be enqueued or popped (kills Friday->Monday `3 cal days = 1 trading session` bypass!).
    - Deep-clones all mutable fields (`AUD3-P0-02`), forbids duplicate `(segment_id, origin_day)`
      and decreasing `mat_day`, and skips split-tail registration (`cur_day <= cap < mat_day`).
    - Flushes COMPLETELY on `is_segment_start=True` or `cur_day - prev_day > gap_reset_days`
      (`2005 -> 2010` reserve gap, zero cross-era memory contamination!).
    """

    def __init__(
        self,
        *,
        min_maturity_lag_days: int = 2,
        min_maturity_lag_sessions: int = 2,
        gap_reset_days: int = 30,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
        forbid_reserve: bool = True,
        enabled: bool = True,
    ) -> None:
        if int(min_maturity_lag_days) < 2:
            raise ValueError(
                f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_days={min_maturity_lag_days} < 2"
            )
        if int(min_maturity_lag_sessions) < 2:
            raise ValueError(
                f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_sessions={min_maturity_lag_sessions} < 2"
            )
        if not bool(forbid_reserve):
            raise SealViolationError("RESERVE_SEAL_CANNOT_BE_DISABLED: forbid_reserve must be True")
        cap = int(max_allowed_day)
        if cap >= MODE_B_EPOCH_DAY or cap > DEV_END_EPOCH_DAY:
            raise SealViolationError(
                f"INVALID_DISCOVERY_CAP: max_allowed_day={cap} > DEV_END={DEV_END_EPOCH_DAY}"
            )
        self.min_maturity_lag_days = int(min_maturity_lag_days)
        self.min_maturity_lag_sessions = int(min_maturity_lag_sessions)
        self.gap_reset_days = max(1, int(gap_reset_days))
        self.max_allowed_day = cap
        self.forbid_reserve = True
        self.enabled = bool(enabled)
        self._buf: deque[MaturedOriginRecord] = deque()
        self._seen_origins: set[tuple[int, int]] = set()
        self._last_day: int | None = None
        self._session_idx: int = -1
        self._segment_id: int = 0
        self.total_enqueued: int = 0
        self.total_popped: int = 0
        self.total_flushed_on_gap: int = 0
        self.max_queue_len: int = 0

    def __len__(self) -> int:
        return len(self._buf)

    def reset(self, *, count_as_gap_flush: bool = False) -> int:
        n = len(self._buf)
        self._buf.clear()
        if count_as_gap_flush:
            self.total_flushed_on_gap += n
            self._segment_id += 1
        else:
            self._seen_origins.clear()
            self._last_day = None
            self._session_idx = -1
        return n

    def _check_and_flush_gap(
        self,
        cur_day: int,
        *,
        is_segment_start: bool,
        explicit_session_idx: int | None = None,
    ) -> bool:
        d = assert_discovery_day_sealed(
            cur_day,
            label="MaturedOriginQueue",
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=True,
        )
        if self._last_day is not None and d < self._last_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_QUEUE_DAY: cur_day={d} < last_day={self._last_day}"
            )
        gap_triggered = bool(
            is_segment_start
            or (self._last_day is not None and (d - self._last_day) > self.gap_reset_days)
        )
        if gap_triggered:
            self.reset(count_as_gap_flush=True)
        if explicit_session_idx is not None:
            s_i = int(explicit_session_idx)
            if not gap_triggered and self._session_idx >= 0 and s_i < self._session_idx:
                raise CausalityViolationError(
                    f"NON_MONOTONIC_SESSION_IDX: {s_i} < {self._session_idx}"
                )
            self._session_idx = s_i
        elif self._last_day is None or d > self._last_day:
            self._session_idx += 1
        self._last_day = d
        return gap_triggered

    def enqueue(
        self,
        *,
        origin_day: int,
        mat_day: int,
        origin_x0: Any,
        origin_reg: Any,
        matured_y: Any,
        matured_preds: Any = None,
        asset_ids: Any = None,
        valid_mask: Any = None,
        origin_session_idx: int | None = None,
        mat_session_idx: int | None = None,
        is_segment_start: bool = False,
        apply_smooth_tanh: bool = False,
        tanh_scale: float = 3.0,
    ) -> dict[str, Any]:
        """Enqueue one origin state + its future maturity timestamp (immutable snapshot!)."""
        o_d = assert_discovery_day_sealed(
            origin_day,
            label="MaturedOriginQueue.origin",
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=True,
        )
        m_d = int(mat_day)
        if m_d >= MODE_B_EPOCH_DAY:
            raise SealViolationError(f"MODE_B_MAT_DAY_VIOLATION: mat_day={m_d}")
        if RESERVE_START_DAY <= m_d <= RESERVE_END_DAY:
            raise SealViolationError(f"RESERVE_MAT_DAY_VIOLATION: mat_day={m_d}")
        if (m_d - o_d) < self.min_maturity_lag_days:
            raise CausalityViolationError(
                f"INV159_UNMATURED_LAG_VIOLATION: mat_day={m_d} - origin_day={o_d} "
                f"< min_maturity_lag_days={self.min_maturity_lag_days}"
            )
        if mat_session_idx is not None:
            o_s_chk = (
                int(origin_session_idx)
                if origin_session_idx is not None
                else (
                    self._session_idx
                    if (self._last_day == o_d and self._session_idx >= 0)
                    else self._session_idx + 1
                )
            )
            if (int(mat_session_idx) - o_s_chk) < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"INV159_UNMATURED_SESSION_LAG_VIOLATION: mat_session_idx={mat_session_idx} - "
                    f"origin_session_idx={o_s_chk} < {self.min_maturity_lag_sessions}"
                )
        elif _is_weekday_epoch(o_d) and _is_weekday_epoch(m_d):
            wd_lag = _count_weekdays_between(o_d, m_d)
            if wd_lag < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"INV159_WEEKEND_LAG_VIOLATION: origin_day={o_d} -> mat_day={m_d} has only "
                    f"{wd_lag} trading weekday(s) < {self.min_maturity_lag_sessions}"
                )
        if not self.enabled:
            return {
                "enqueued": False,
                "registered": False,
                "tail_unmatured_skipped": False,
                "gap_flushed": False,
                "queue_len": len(self._buf),
            }

        gap_flushed = self._check_and_flush_gap(
            o_d,
            is_segment_start=is_segment_start,
            explicit_session_idx=origin_session_idx,
        )
        # Split-tail guard (`AUD3-P0-01` + `#753`): never store post-split maturing labels!
        if m_d > self.max_allowed_day:
            return {
                "enqueued": False,
                "registered": False,
                "tail_unmatured_skipped": True,
                "gap_flushed": gap_flushed,
                "queue_len": len(self._buf),
                "segment_id": self._segment_id,
            }
        origin_key = (self._segment_id, o_d)
        if origin_key in self._seen_origins:
            raise CausalityViolationError(
                f"DUPLICATE_QUEUE_ORIGIN_DAY: segment={self._segment_id}, origin_day={o_d}"
            )
        if self._buf and m_d < self._buf[-1].mat_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_MAT_DAY: mat_day={m_d} < tail={self._buf[-1].mat_day}"
            )

        o_s_eff = self._session_idx
        m_s_eff = (
            int(mat_session_idx)
            if mat_session_idx is not None
            else (o_s_eff + self.min_maturity_lag_sessions)
        )
        y_stored = (
            smooth_matured_target_tanh(matured_y, valid_mask=valid_mask, scale=tanh_scale)
            if apply_smooth_tanh
            else _snapshot_mutable(matured_y)
        )
        rec = MaturedOriginRecord(
            origin_day=o_d,
            mat_day=m_d,
            origin_x0=_snapshot_mutable(origin_x0),
            origin_reg=_snapshot_mutable(origin_reg),
            matured_y=y_stored,
            matured_preds=_snapshot_mutable(matured_preds),
            asset_ids=_snapshot_mutable(asset_ids),
            valid_mask=_snapshot_mutable(valid_mask),
            segment_id=self._segment_id,
            origin_session_idx=o_s_eff,
            mat_session_idx=m_s_eff,
        )
        self._buf.append(rec)
        self._seen_origins.add(origin_key)
        self.total_enqueued += 1
        self.max_queue_len = max(self.max_queue_len, len(self._buf))
        return {
            "enqueued": True,
            "registered": True,
            "tail_unmatured_skipped": False,
            "gap_flushed": gap_flushed,
            "queue_len": len(self._buf),
            "segment_id": self._segment_id,
        }

    def pop_matured(
        self,
        cur_day: int,
        *,
        cur_session_idx: int | None = None,
        is_segment_start: bool = False,
    ) -> list[MaturedOriginRecord]:
        """Pop strictly matured records (`mat_day <= cur_day` AND session lag `>= 2`)."""
        d = assert_discovery_day_sealed(
            cur_day,
            label="MaturedOriginQueue.pop",
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=self.forbid_reserve,
        )
        if not self.enabled:
            return []
        if self._check_and_flush_gap(
            d, is_segment_start=is_segment_start, explicit_session_idx=cur_session_idx
        ):
            return []
        ready: list[MaturedOriginRecord] = []
        while self._buf and self._buf[0].mat_day <= d:
            head = self._buf[0]
            if self._session_idx < head.mat_session_idx:
                break
            rec = self._buf.popleft()
            if rec.mat_day > d or (self._session_idx - rec.origin_session_idx) < (
                self.min_maturity_lag_sessions
            ):
                raise CausalityViolationError(
                    f"Unmatured pop: mat_day={rec.mat_day} vs d={d}, "
                    f"session_delta={self._session_idx - rec.origin_session_idx}"
                )
            ready.append(rec)
            self.total_popped += 1
        return ready


# ---------------------------------------------------------------------------
# 2. `ORTHO-3L-V1` 3-Level Weighted Gram-Orthogonal Readout & Detached Heads
# ---------------------------------------------------------------------------


def decompose_3level_weighted_gram_fp64(
    y: np.ndarray,
    cluster_P: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Exact `O(N * K^2)` FP64 weighted Gram orthogonalization (`T2-AUD-03`, hard OR soft `P`).

    Decomposes `y = v_mkt + v_sec + v_idio` strictly AFTER return reconstruction so:
        `<v_mkt, v_sec>_w == 0`, `<v_mkt, v_idio>_w == 0`, `<v_sec, v_idio>_w == 0`
    to `< 1e-14` for BOTH hard one-hot AND arbitrary overlapping soft cluster memberships `P`!
    `enabled=False` returns `v_idio = y` (exact `0-ULP` OFF pass-through).
    """
    assert_strict_fp32_or_fp64(y, name="y")
    assert_strict_fp32_or_fp64(cluster_P, name="cluster_P")
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(y_arr.shape[0])
    if not enabled or n == 0:
        zeros = np.zeros_like(y_arr)
        return {
            "v_mkt": zeros,
            "v_sec": zeros.copy(),
            "v_idio": y_arr.copy(),
            "m_scalar": 0.0,
            "beta_sec": np.zeros((0,), dtype=np.float64),
            "orthogonality_max_abs": 0.0,
            "parseval_residual_abs": 0.0,
            "enabled": False,
        }

    p_mat = np.asarray(cluster_P, dtype=np.float64)
    if p_mat.ndim == 1:
        p_mat = p_mat.reshape(n, 1)
    if p_mat.ndim != 2 or int(p_mat.shape[0]) != n:
        raise ValueError(f"cluster_P must have shape ({n}, K), got {p_mat.shape}")
    k_dim = int(p_mat.shape[1])

    valid = np.isfinite(y_arr) & np.all(np.isfinite(p_mat), axis=1)
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool).reshape(n)
    if weights is not None:
        assert_strict_fp32_or_fp64(weights, name="weights")
        w_raw = np.asarray(weights, dtype=np.float64).reshape(n)
        anchor = valid & np.isfinite(w_raw) & (w_raw > 0.0)
        w = np.where(anchor, w_raw, 0.0)
    else:
        anchor = valid
        w = anchor.astype(np.float64)

    y_s = np.where(valid, y_arr, 0.0)
    p_s = np.where(valid[:, None], p_mat, 0.0)

    # `T03-R01`: fixed leverage threshold `4.0` (zero self-referential `max_anc_lev`!) +
    # bounded re-anchoring (`<= 3` passes) so tiny-weight outliers (`w = 2^-20 / 2^-12`) cannot
    # hijack Core `v_sec` OR break `<1e-15` weighted orthogonality & Parseval identity!
    cur_anchor = anchor.copy()
    oos_accum = np.zeros((n,), dtype=bool)
    lev_threshold = 4.0
    max_reanchor_passes = 3

    wn = np.zeros((n,), dtype=np.float64)
    m_scalar = 0.0
    v_mkt = np.zeros_like(y_s)
    r_1 = np.zeros_like(y_s)
    beta_sec = np.zeros((k_dim,), dtype=np.float64)
    v_sec = np.zeros_like(y_s)
    n_anchors = int(np.sum(cur_anchor))
    converged = False

    for _ in range(max_reanchor_passes + 1):
        w_cur = np.where(cur_anchor, w, 0.0)
        w_sum = float(np.sum(w_cur))
        n_anchors = int(np.sum(cur_anchor))
        if w_sum <= 1e-18 or n_anchors < 2:
            zeros = np.zeros_like(y_arr)
            return {
                "v_mkt": zeros,
                "v_sec": zeros.copy(),
                "v_idio": np.where(valid, y_arr, 0.0),
                "m_scalar": 0.0,
                "beta_sec": np.zeros((k_dim,), dtype=np.float64),
                "orthogonality_max_abs": 0.0,
                "parseval_residual_abs": 0.0,
                "n_anchors": n_anchors,
                "out_of_support_mask": valid & (~cur_anchor),
                "enabled": True,
            }

        wn = w_cur / w_sum  # sum(wn) == 1.0 strictly on in-support positive-weight anchors
        # 1) Level-1 Market mode `V_mkt = span{1}` anchored on `wn`, applied to ALL `valid` assets!
        m_scalar = float(np.dot(wn, y_s))
        v_mkt = np.where(valid, m_scalar, 0.0)
        r_1 = np.where(valid, y_s - m_scalar, 0.0)

        # 2) Level-2 Sector/Cluster subspace `P_perp _|_w 1` via exact `O(N * K^2)` thin SVD
        if k_dim > 0:
            p_mean = wn @ p_s  # [K]
            p_perp = np.where(valid[:, None], p_s - p_mean[None, :], 0.0)
            sqrt_w = np.sqrt(wn)
            a_w = p_perp * sqrt_w[:, None]  # [N, K]
            b_w = r_1 * sqrt_w  # [N]
            u_a, s_a, vt_a = np.linalg.svd(a_w, full_matrices=False)
            if s_a.size > 0 and float(s_a[0]) > 1e-15:
                keep = s_a > (float(s_a[0]) * 1e-12)
                r_eff = int(np.sum(keep))
                u_k = u_a[:, keep]
                s_k = s_a[keep]
                vt_k = vt_a[keep, :]
                beta_sec = vt_k.T @ ((u_k.T @ b_w) / s_k)
                v_sec = np.where(valid, p_perp @ beta_sec, 0.0)
                if r_eff > 0:
                    z_lev = (p_perp @ vt_k.T) / s_k[None, :]
                    lev = np.linalg.norm(z_lev, axis=1) / math.sqrt(float(r_eff))
                    # `CARBON-M1-N15K-01`: exact noise-amplification norm `amp = ||g_i||_2` on
                    # positive-weight anchors (`O(N * r_eff^2)`) kills `T03-R01` tiny-weight
                    # outliers while keeping `0` false ejections on `N=15,000` small-cap sectors;
                    # retain `lev > 4.0` strictly on zero-weight `is_zw` rows!
                    mw = (u_k * wn[:, None]).T @ u_k
                    amp = np.sqrt(np.maximum(np.sum((z_lev @ mw) * z_lev, axis=1), 0.0))
                    is_zw_cur = valid & (~cur_anchor)
                    new_oos = valid & (
                        (~np.isfinite(amp))
                        | (amp > 1.5)
                        | (is_zw_cur & ((~np.isfinite(lev)) | (lev > lev_threshold)))
                    )
                    oos_accum = oos_accum | new_oos
                    if np.any(cur_anchor & oos_accum):
                        cur_anchor = cur_anchor & (~oos_accum)
                        continue
            else:
                beta_sec = np.zeros((k_dim,), dtype=np.float64)
                v_sec = np.zeros_like(y_s)
        else:
            beta_sec = np.zeros((0,), dtype=np.float64)
            v_sec = np.zeros_like(y_s)
        converged = True
        break

    if not converged:
        zeros = np.zeros_like(y_arr)
        return {
            "v_mkt": zeros,
            "v_sec": zeros.copy(),
            "v_idio": np.where(valid, y_arr, 0.0),
            "m_scalar": 0.0,
            "beta_sec": np.zeros((k_dim,), dtype=np.float64),
            "orthogonality_max_abs": 0.0,
            "parseval_residual_abs": 0.0,
            "n_anchors": int(np.sum(cur_anchor)),
            "out_of_support_mask": valid,
            "enabled": True,
        }

    out_of_support = oos_accum
    if np.any(out_of_support):
        v_mkt = np.where(out_of_support, 0.0, v_mkt)
        v_sec = np.where(out_of_support, 0.0, v_sec)

    # 3) Level-3 Idiosyncratic residual `V_idio _|_w (V_mkt + V_sec)` for ALL `valid` assets!
    v_idio = np.where(out_of_support, y_s, np.where(valid, r_1 - v_sec, 0.0))

    # Exact orthogonality & Pythagorean Parseval diagnostics
    ip_ms = abs(float(np.dot(wn * v_mkt, v_sec)))
    ip_mi = abs(float(np.dot(wn * v_mkt, v_idio)))
    ip_si = abs(float(np.dot(wn * v_sec, v_idio)))
    lhs_e = float(np.dot(wn, y_s * y_s))
    rhs_e = (
        float(np.dot(wn, v_mkt * v_mkt))
        + float(np.dot(wn, v_sec * v_sec))
        + float(np.dot(wn, v_idio * v_idio))
    )
    return {
        "v_mkt": v_mkt,
        "v_sec": v_sec,
        "v_idio": v_idio,
        "m_scalar": m_scalar,
        "beta_sec": beta_sec,
        "orthogonality_max_abs": max(ip_ms, ip_mi, ip_si),
        "parseval_residual_abs": abs(lhs_e - rhs_e),
        "n_anchors": n_anchors,
        "out_of_support_mask": out_of_support,
        "enabled": True,
    }


def validate_allowlisted_market_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Fail-closed allowlist ensuring Market-Mode sub-head reads `0.00%` stock-asymmetric cols."""
    out: list[str] = []
    for raw in feature_names:
        name = str(raw).strip()
        low = name.lower()
        for bad in FORBIDDEN_MARKET_MODE_SUBSTRINGS:
            if bad in low:
                raise ValueError(
                    f"FORBIDDEN_MARKET_MODE_FEATURE: {name!r} matches banned pattern {bad!r}"
                )
        if not any(low.startswith(pref) for pref in ALLOWED_MARKET_MODE_PREFIXES):
            raise ValueError(
                f"UNALLOWLISTED_MARKET_MODE_FEATURE: {name!r} must start with one of "
                f"{ALLOWED_MARKET_MODE_PREFIXES}"
            )
        out.append(name)
    return tuple(out)


class MarketModeRidgeSubHead:
    """Allowlisted `0.00%`-asymmetry linear Ridge predictor for market mode `m_hat_t`."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        ridge_alpha: float = 100.0,
        clip_pred_abs: float = 0.03,
        enabled: bool = True,
    ) -> None:
        self.feature_names = validate_allowlisted_market_feature_names(feature_names)
        self.ridge_alpha = max(float(ridge_alpha), 1e-6)
        self.clip_pred_abs = max(float(clip_pred_abs), 1e-4)
        self.enabled = bool(enabled)
        self.mu_x: np.ndarray | None = None
        self.sd_x: np.ndarray | None = None
        self.w_ridge: np.ndarray | None = None  # [D + 1] (intercept + D standardized features)
        self.fitted: bool = False

    def fit(
        self,
        x_mkt: np.ndarray,
        y_mkt: np.ndarray,
        *,
        session_days: Sequence[int] | None = None,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        assert_strict_fp32_or_fp64(x_mkt, name="x_mkt")
        assert_strict_fp32_or_fp64(y_mkt, name="y_mkt")
        x = np.asarray(x_mkt, dtype=np.float64)
        y = np.asarray(y_mkt, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or int(x.shape[1]) != len(self.feature_names) or int(x.shape[0]) != y.size:
            raise ValueError(
                f"Shape mismatch: x={x.shape}, y={y.shape}, n_feats={len(self.feature_names)}"
            )
        if session_days is not None:
            if len(session_days) != int(x.shape[0]):
                raise ValueError(
                    f"SESSION_DAYS_LENGTH_MISMATCH: len(session_days)={len(session_days)} "
                    f"!= x.shape[0]={x.shape[0]}"
                )
            for d in session_days:
                assert_discovery_day_sealed(
                    int(d), label="MarketModeRidgeSubHead.fit", max_allowed_day=max_allowed_day
                )
        ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        if int(np.sum(ok)) < 4:
            raise ValueError("Need >= 4 valid sessions to fit MarketModeRidgeSubHead")
        xv = x[ok]
        yv = y[ok]
        self.mu_x = np.mean(xv, axis=0)
        self.sd_x = np.maximum(np.std(xv, axis=0), 1e-6)
        xz = (xv - self.mu_x) / self.sd_x
        x_aug = np.concatenate([np.ones((xv.shape[0], 1), dtype=np.float64), xz], axis=1)
        reg = np.eye(x_aug.shape[1], dtype=np.float64) * self.ridge_alpha
        reg[0, 0] = max(
            self.ridge_alpha * 0.1, 1.0
        )  # Campbell-Thompson shrinkage on intercept too!
        self.w_ridge = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ yv)
        self.fitted = True
        preds = np.clip(x_aug @ self.w_ridge, -self.clip_pred_abs, self.clip_pred_abs)
        mse_fit = float(np.mean((preds - yv) ** 2))
        mse_zero = float(np.mean(yv * yv))
        return {
            "n_sessions": int(xv.shape[0]),
            "n_features": len(self.feature_names),
            "ridge_alpha": self.ridge_alpha,
            "train_r2_vs_zero": (1.0 - mse_fit / mse_zero) if mse_zero > 1e-18 else 0.0,
        }

    def predict(self, x_mkt: np.ndarray) -> np.ndarray:
        assert_strict_fp32_or_fp64(x_mkt, name="x_mkt")
        x = np.asarray(x_mkt, dtype=np.float64)
        single = x.ndim == 1
        x2 = x.reshape(1, -1) if single else x
        if not self.enabled:
            out = np.zeros((x2.shape[0],), dtype=np.float64)
            return out[0:1] if single else out
        if not self.fitted or self.w_ridge is None or self.mu_x is None or self.sd_x is None:
            raise RuntimeError("MarketModeRidgeSubHead is not fitted")
        ok = np.all(np.isfinite(x2), axis=1)
        xs = np.where(ok[:, None], x2, self.mu_x[None, :])
        xz = (xs - self.mu_x[None, :]) / self.sd_x[None, :]
        x_aug = np.concatenate([np.ones((x2.shape[0], 1), dtype=np.float64), xz], axis=1)
        raw = np.clip(x_aug @ self.w_ridge, -self.clip_pred_abs, self.clip_pred_abs)
        out = np.where(ok, raw, 0.0)
        return out[0:1] if single else out


@dataclass
class Ortho3LevelCalibrator:
    """Closed-form `cal_stage2` 3-Level Ridge-shrunk Campbell–Thompson calibrator (`ORTHO-3L-V1`).

    Priors (`T2-AUD-03` & `T3-AUD-06`):
      - `b_mkt in [0.0, 1.0]` shrinking toward `0.0` (cures `3B-1`'s `b = 1.52..2.02` R² collapse!)
      - `b_sec in [0.0, 1.0]` shrinking toward `0.5`
      - `a_idio in [0.5, 1.5]` shrinking toward `1.0` (`a_idio > 0` preserves within-sector ranks!)
    """

    prior_sessions_mkt: float = 1008.0
    prior_sessions_sec: float = 252.0
    prior_sessions_idio: float = 252.0
    lam_mkt: float | None = None
    lam_sec: float | None = None
    lam_idio: float | None = None
    prior_mkt: float = 0.0
    prior_sec: float = 0.5
    prior_idio: float = 1.0
    enabled: bool = True
    b_mkt: float = 0.0
    b_sec: float = 0.5
    a_idio: float = 1.0
    fitted: bool = False
    fit_moments: dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        pred_seq: Sequence[np.ndarray],
        y_seq: Sequence[np.ndarray],
        cluster_P_seq: Sequence[np.ndarray],
        *,
        valid_mask_seq: Sequence[np.ndarray] | None = None,
        weights_seq: Sequence[np.ndarray] | None = None,
        mkt_override_seq: Sequence[float] | None = None,
        session_days: Sequence[int] | None = None,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        """Fit closed-form FP64 3-level scalars strictly on `cal_stage2` (`<= DEV_END`)."""
        t_len = len(pred_seq)
        if len(y_seq) != t_len or len(cluster_P_seq) != t_len:
            raise ValueError("Sequence lengths must match in Ortho3LevelCalibrator.fit")
        if session_days is not None:
            if len(session_days) != t_len:
                raise ValueError("session_days length mismatch")
            for d in session_days:
                assert_discovery_day_sealed(
                    int(d), label="Ortho3LevelCalibrator.fit", max_allowed_day=max_allowed_day
                )

        s_mm = s_ss = s_ee = 0.0
        s_ms = s_me = s_se = 0.0
        s_my = s_sy = s_ey = 0.0
        s_yy = s_err_raw = s_err_prior = 0.0
        max_ortho = 0.0
        n_sess_used = 0
        n_obs_used = 0
        n_oos_excluded = 0

        for t in range(t_len):
            p_t = np.asarray(pred_seq[t], dtype=np.float64).reshape(-1)
            y_t = np.asarray(y_seq[t], dtype=np.float64).reshape(-1)
            cl_t = np.asarray(cluster_P_seq[t], dtype=np.float64)
            if p_t.shape != y_t.shape or int(cl_t.shape[0]) != p_t.size:
                raise ValueError(
                    f"ASSET_ALIGNMENT_MISMATCH at t={t}: "
                    f"p={p_t.shape}, y={y_t.shape}, P={cl_t.shape}"
                )
            n_t = p_t.size
            vm_t = (
                np.asarray(valid_mask_seq[t], dtype=bool).reshape(-1)
                if valid_mask_seq is not None
                else np.ones((n_t,), dtype=bool)
            )
            if vm_t.size != n_t:
                raise ValueError(f"valid_mask_seq[{t}] size {vm_t.size} != {n_t}")
            # `AUD3-P0-04`: decompose on origin-available `origin_ok` (identical to inference!)
            origin_ok = vm_t & np.isfinite(p_t)
            if int(np.sum(origin_ok)) < 2:
                continue
            w_t = (
                np.asarray(weights_seq[t], dtype=np.float64).reshape(-1)
                if weights_seq is not None
                else np.ones((n_t,), dtype=np.float64)
            )
            if w_t.size != n_t:
                raise ValueError(f"weights_seq[{t}] size {w_t.size} != {n_t}")
            dec = decompose_3level_weighted_gram_fp64(
                p_t,
                cl_t,
                weights=w_t,
                valid_mask=origin_ok,
                enabled=True,
            )
            if int(dec.get("n_anchors", 0)) < 2:
                continue
            oos_t = np.asarray(
                dec.get("out_of_support_mask", np.zeros((n_t,), dtype=bool)), dtype=bool
            ).reshape(-1)
            score_ok = origin_ok & np.isfinite(y_t)
            in_sup_score = score_ok & (~oos_t)
            if int(np.sum(in_sup_score)) < 2:
                continue
            vm = dec["v_mkt"]
            if mkt_override_seq is not None and math.isfinite(float(mkt_override_seq[t])):
                vm = np.where(origin_ok & (~oos_t), float(mkt_override_seq[t]), 0.0)
            vs = dec["v_sec"]
            ve = dec["v_idio"]
            ys = np.where(in_sup_score, y_t, 0.0)
            wn = np.where(in_sup_score & np.isfinite(w_t) & (w_t > 0.0), w_t, 0.0)
            w_sum = float(np.sum(wn))
            if w_sum <= 1e-18 or int(np.sum(wn > 0.0)) < 2:
                continue
            wn = wn / w_sum

            # Exact FP64 3x3 2nd-moment accumulation (strictly on in-support anchors -> exact
            # parity with `transform_session` raw passthrough on `out_of_support` rows!)
            s_mm += float(np.dot(wn, vm * vm))
            s_ss += float(np.dot(wn, vs * vs))
            s_ee += float(np.dot(wn, ve * ve))
            s_ms += float(np.dot(wn, vm * vs))
            s_me += float(np.dot(wn, vm * ve))
            s_se += float(np.dot(wn, vs * ve))
            s_my += float(np.dot(wn, vm * ys))
            s_sy += float(np.dot(wn, vs * ys))
            s_ey += float(np.dot(wn, ve * ys))
            s_yy += float(np.dot(wn, ys * ys))
            raw_hat = vm + vs + ve
            prior_hat = self.prior_mkt * vm + self.prior_sec * vs + self.prior_idio * ve
            s_err_raw += float(np.dot(wn, (raw_hat - ys) ** 2))
            s_err_prior += float(np.dot(wn, (prior_hat - ys) ** 2))
            max_ortho = max(max_ortho, float(dec["orthogonality_max_abs"]))
            n_sess_used += 1
            n_obs_used += int(np.sum(in_sup_score))
            n_oos_excluded += int(np.sum(score_ok & oos_t))

        if n_sess_used == 0:
            self.fitted = False
            raise ValueError("NO_VALID_CALIBRATION_SESSIONS: 0 sessions with >= 2 valid anchors")

        # Scale-invariant dimensionless prior-session Ridge (`W3C-REL-05`, Astra §12.3):
        # `lam_k = prior_sessions_k * (S_kk / n_sess_used)` cancels return scale identically!
        n_denom = float(n_sess_used)
        lm = (
            max(float(self.lam_mkt), 1e-18)
            if self.lam_mkt is not None
            else max(float(self.prior_sessions_mkt) * (s_mm / n_denom), 1e-18)
        )
        ls = (
            max(float(self.lam_sec), 1e-18)
            if self.lam_sec is not None
            else max(float(self.prior_sessions_sec) * (s_ss / n_denom), 1e-18)
        )
        le = (
            max(float(self.lam_idio), 1e-18)
            if self.lam_idio is not None
            else max(float(self.prior_sessions_idio) * (s_ee / n_denom), 1e-18)
        )
        b_mkt_raw = (
            (s_my + lm * self.prior_mkt) / (s_mm + lm) if s_mm > 1e-18 else float(self.prior_mkt)
        )
        b_sec_raw = (
            (s_sy + ls * self.prior_sec) / (s_ss + ls) if s_ss > 1e-18 else float(self.prior_sec)
        )
        a_idio_raw = (
            (s_ey + le * self.prior_idio) / (s_ee + le) if s_ee > 1e-18 else float(self.prior_idio)
        )

        self.b_mkt = float(np.clip(b_mkt_raw, 0.0, 1.0))
        self.b_sec = float(np.clip(b_sec_raw, 0.0, 1.0))
        self.a_idio = float(np.clip(a_idio_raw, 0.5, 1.5))

        # Exact 3x3 quadratic MSE incl. cross-terms (`AUD3-P0-04`: guarantees R^2 <= 1.0 always!)
        s_err_cal = max(
            0.0,
            s_yy
            + (self.b_mkt**2) * s_mm
            + (self.b_sec**2) * s_ss
            + (self.a_idio**2) * s_ee
            + 2.0 * self.b_mkt * self.b_sec * s_ms
            + 2.0 * self.b_mkt * self.a_idio * s_me
            + 2.0 * self.b_sec * self.a_idio * s_se
            - 2.0 * (self.b_mkt * s_my + self.b_sec * s_sy + self.a_idio * s_ey),
        )
        # Identity-beating safety check (also compare vs `(0.0, 1.0, 1.0)` clean-neutral baseline)
        s_err_id011 = max(0.0, s_yy + s_ss + s_ee + 2.0 * s_se - 2.0 * (s_sy + s_ey))
        self.fitted = True
        self.fit_moments = {
            "n_sessions_used": n_sess_used,
            "n_obs_used": n_obs_used,
            "n_out_of_support_fit_excluded": n_oos_excluded,
            "fit_population": "in_support_anchors_only",
            "b_mkt": self.b_mkt,
            "b_sec": self.b_sec,
            "a_idio": self.a_idio,
            "b_mkt_unclipped": float(b_mkt_raw),
            "b_sec_unclipped": float(b_sec_raw),
            "a_idio_unclipped": float(a_idio_raw),
            "lam_mkt_eff": float(lm),
            "lam_sec_eff": float(ls),
            "lam_idio_eff": float(le),
            "fp64_moments": {
                "S_mm": s_mm,
                "S_ss": s_ss,
                "S_ee": s_ee,
                "S_ms": s_ms,
                "S_me": s_me,
                "S_se": s_se,
                "S_my": s_my,
                "S_sy": s_sy,
                "S_ey": s_ey,
                "S_yy": s_yy,
            },
            "orthogonality_max_abs": max_ortho,
            "cal_r2_zero_raw": (1.0 - s_err_raw / s_yy) if s_yy > 1e-18 else None,
            "cal_r2_zero_id011": (1.0 - s_err_id011 / s_yy) if s_yy > 1e-18 else None,
            "cal_r2_zero_prior": (1.0 - s_err_prior / s_yy) if s_yy > 1e-18 else None,
            "cal_r2_zero_ortho_3l": (1.0 - s_err_cal / s_yy) if s_yy > 1e-18 else None,
            "beats_raw_identity": bool(s_err_cal <= s_err_raw + 1e-15),
            "beats_id011_prior": bool(s_err_cal <= s_err_id011 + 1e-15),
        }
        return dict(self.fit_moments)

    def transform_session(
        self,
        pred_t: np.ndarray,
        cluster_P_t: np.ndarray,
        *,
        valid_mask_t: np.ndarray | None = None,
        weights_t: np.ndarray | None = None,
        mkt_override_t: float | None = None,
    ) -> dict[str, Any]:
        """Apply fitted 3-level orthogonal calibration causally (`enabled=False` -> `0-ULP`!)."""
        assert_strict_fp32_or_fp64(pred_t, name="pred_t")
        if not self.enabled:
            return {
                "y_hat": pred_t,
                "v_mkt": None,
                "v_sec": None,
                "v_idio": None,
                "enabled": False,
            }
        if not self.fitted:
            raise RuntimeError("Ortho3LevelCalibrator must be fitted before transform_session")
        dec = decompose_3level_weighted_gram_fp64(
            pred_t, cluster_P_t, weights=weights_t, valid_mask=valid_mask_t, enabled=True
        )
        p_arr = np.asarray(pred_t, dtype=np.float64).reshape(-1)
        ok = np.isfinite(p_arr)
        if valid_mask_t is not None:
            ok = ok & np.asarray(valid_mask_t, dtype=bool).reshape(-1)
        oos = np.asarray(
            dec.get("out_of_support_mask", np.zeros_like(ok, dtype=bool)), dtype=bool
        ).reshape(-1)
        vm = dec["v_mkt"]
        if mkt_override_t is not None and math.isfinite(float(mkt_override_t)):
            vm = np.where(ok & (~oos), float(mkt_override_t), 0.0)
        y_hat = np.where(
            ok & (~oos),
            self.b_mkt * vm + self.b_sec * dec["v_sec"] + self.a_idio * dec["v_idio"],
            p_arr,
        )
        return {
            "y_hat": y_hat,
            "v_mkt": self.b_mkt * vm,
            "v_sec": self.b_sec * dec["v_sec"],
            "v_idio": self.a_idio * dec["v_idio"],
            "orthogonality_max_abs": float(dec["orthogonality_max_abs"]),
            "out_of_support_mask": oos,
            "n_out_of_support": int(np.sum(oos)),
            "enabled": True,
        }


def build_detached_rank_direction_heads(hidden_dim: int, *, enabled: bool = True) -> Any:
    """Factory for `2` `stop_gradient(H)` auxiliary linear heads (`T2-AUD-04`, `0-XOR` trunk!).

    - `rank_head(H.detach())`: linear cross-sectional ranking score (`[N]`)
    - `direction_head(H.detach())`: logit + **`torch.sigmoid`** calibrated direction prob in `(0,1)`
    - Explicitly omits redundant `median_head` (Channel B owns canonical `Q_B(0.50)`).
    """
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class DetachedRankDirectionHeads(nn.Module):
        def __init__(self, d_in: int, is_enabled: bool) -> None:
            super().__init__()
            if int(d_in) < 1:
                raise ValueError(f"hidden_dim must be >= 1, got {d_in}")
            self.hidden_dim = int(d_in)
            self.enabled = bool(is_enabled)
            # `AUD3-P0-05`: allocate 0 nn.Linear layers when OFF (0 global PyTorch RNG draws!)
            if self.enabled:
                self.rank_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1)
                self.direction_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1)
            else:
                self.rank_head = None
                self.direction_head = None

        def forward(
            self, h: torch.Tensor, *, valid_mask: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            assert_strict_fp32_or_fp64(h, name="h")
            n_a = int(h.shape[0])
            if (
                not self.enabled
                or n_a == 0
                or self.rank_head is None
                or self.direction_head is None
            ):
                z = torch.zeros((n_a,), device=h.device, dtype=h.dtype)
                return {
                    "rank_score": z,
                    "direction_logit": z,
                    "direction_prob": torch.full((n_a,), 0.5, device=h.device, dtype=h.dtype),
                }
            # MANDATORY `stop_gradient(H)` -> ZERO gradient interference into backbone trunk!
            h_det = h.detach()
            ok = torch.isfinite(h_det).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=h.device, dtype=torch.bool).reshape(-1)
            h_safe = torch.where(ok.unsqueeze(-1), h_det, torch.zeros_like(h_det))
            h_in = h_safe.to(dtype=self.rank_head.weight.dtype)
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                r_sc = self.rank_head(h_in).squeeze(-1)
                d_lg = self.direction_head(h_in).squeeze(-1)
                d_pr = torch.sigmoid(d_lg)
            r_sc = torch.where(ok, r_sc, torch.zeros_like(r_sc))
            d_lg = torch.where(ok, d_lg, torch.zeros_like(d_lg))
            d_pr = torch.where(ok, d_pr, torch.full_like(d_pr, 0.5))
            return {"rank_score": r_sc, "direction_logit": d_lg, "direction_prob": d_pr}

        def compute_loss(
            self,
            h: torch.Tensor,
            y_target: torch.Tensor,
            *,
            valid_mask: torch.Tensor | None = None,
            w_rank: float = 0.5,
            w_dir: float = 0.5,
        ) -> torch.Tensor:
            if not self.enabled or int(h.shape[0]) == 0 or self.rank_head is None:
                return torch.zeros((), device=h.device, dtype=torch.float32)
            assert_strict_fp32_or_fp64(y_target, name="y_target")
            out_dtype = self.rank_head.weight.dtype
            # `AUD3-P0-05`: explicitly detach `y_target` for literal 0-XOR isolation!
            y = y_target.detach().reshape(-1).to(device=h.device, dtype=out_dtype)
            ok = torch.isfinite(y) & torch.isfinite(h.detach()).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=h.device, dtype=torch.bool).reshape(-1)
            out = self.forward(h, valid_mask=ok)
            y_s = torch.where(ok, y, torch.zeros_like(y))
            denom = ok.to(dtype=out_dtype).sum().clamp_min(1.0)
            # 1) Direction BCEWithLogitsLoss (strictly bounded sigmoid prob, 0*NaN safe)
            y_bin = (y_s > 0.0).to(dtype=out_dtype)
            bce = F.binary_cross_entropy_with_logits(
                out["direction_logit"], y_bin, reduction="none"
            )
            loss_dir = torch.where(ok, bce, torch.zeros_like(bce)).sum() / denom
            # 2) Scale-free cross-sectional Cosine-IC rank loss (`O(N)`, 0 host syncs)
            r_s = torch.where(ok, out["rank_score"], torch.zeros_like(y_s))
            r_mu = r_s.sum() / denom
            y_mu = y_s.sum() / denom
            rc = torch.where(ok, r_s - r_mu, torch.zeros_like(r_s))
            yc = torch.where(ok, y_s - y_mu, torch.zeros_like(y_s))
            cos_ic = (rc * yc).sum() / (
                torch.sqrt((rc * rc).sum().clamp_min(1e-12))
                * torch.sqrt((yc * yc).sum().clamp_min(1e-12))
            )
            loss_rank = 1.0 - cos_ic
            return float(w_rank) * loss_rank + float(w_dir) * loss_dir

    return DetachedRankDirectionHeads(hidden_dim, enabled)


# ---------------------------------------------------------------------------
# 3. `FP-CAL-V2`: `FirstPassageHazardHead` Cure + Sharp Manski + `Thm 9`
# ---------------------------------------------------------------------------


def build_h_o2o_2step_fp_labels_v2(
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    active_mask: np.ndarray,
    dds_sigma: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    *,
    traded_mask: np.ndarray | None = None,
    barrier_sigma_mult: float = 1.5,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
) -> dict[str, np.ndarray]:
    """Build lawful 2-step `H_O2O` daily OHLC labels WITH `RIGHT_CENSORED (4)` (`T58-NEON-03`).

    - Step 0 (`daytime t+1`): `UP_HIT (1)`, `DOWN_HIT (2)`, or `AMBIGUOUS (3)` (no order guess).
    - Step 1 (`overnight O_{t+2}`): if Step 0 survived and `O_{t+2}` is valid/traded -> `UP (1)`,
      `DOWN (2)`, or `SURVIVE (0)` at `hit_step = 1`.
    - **`RIGHT_CENSORED (4)` at `hit_step = 0`:** if Step 0 (`O/H/L_{t+1}`) was valid and survived
      Step 0, BUT `O_{t+2}` is missing/untraded/halted (e.g. delisting/corp action/halt), record
      `outcome = 4, hit_step = 0, valid = True` so censored NLL scores `-log s_0` cleanly!
    """
    days = np.asarray(session_days, dtype=np.int64).reshape(-1)
    op = np.asarray(open_adj, dtype=np.float64)
    hi = np.asarray(high_adj, dtype=np.float64)
    lo = np.asarray(low_adj, dtype=np.float64)
    act = np.asarray(active_mask, dtype=bool)
    sig = np.asarray(dds_sigma, dtype=np.float64)
    t_len, n_a = int(op.shape[0]), int(op.shape[1])
    if days.size != t_len or hi.shape != op.shape or lo.shape != op.shape or sig.shape != op.shape:
        raise ValueError("Shape mismatch in build_h_o2o_2step_fp_labels_v2")
    mult = float(barrier_sigma_mult)
    if not (math.isfinite(mult) and mult > 0.0):
        raise ValueError(f"barrier_sigma_mult must be finite > 0, got {barrier_sigma_mult}")
    if t_len > 1 and np.any(days[1:] <= days[:-1]):
        raise CausalityViolationError("NON_MONOTONIC_SESSIONS in build_h_o2o_2step_fp_labels_v2")
    for idx_d, d_val in enumerate(days.tolist()):
        assert_discovery_day_sealed(
            int(d_val),
            label=f"fp_v2_labeler[{idx_d}]",
            max_allowed_day=max_allowed_epoch_day,
        )
    trd = np.asarray(traded_mask, dtype=bool) if traded_mask is not None else act

    eps = 1e-8
    outcome = np.zeros((t_len, n_a), dtype=np.int8)
    hit_step = np.ones((t_len, n_a), dtype=np.int8)
    valid = np.zeros((t_len, n_a), dtype=bool)
    mat_day = np.full((t_len,), MODE_B_EPOCH_DAY, dtype=np.int64)

    for t in range(t_len - 2):
        if int(days[t + 2]) - int(days[t]) > 30:
            continue
        o1 = op[t + 1]
        h1 = hi[t + 1]
        l1 = lo[t + 1]
        o2 = op[t + 2]
        st = sig[t]
        ok_step0 = (
            act[t]
            & act[t + 1]
            & trd[t + 1]
            & np.isfinite(o1)
            & np.isfinite(h1)
            & np.isfinite(l1)
            & np.isfinite(st)
            & (o1 > eps)
            & (h1 > eps)
            & (l1 > eps)
            & (h1 >= l1)
            & (h1 >= o1)
            & (l1 <= o1)
            & (st > 1e-5)
        )
        ok_step1 = ok_step0 & act[t + 2] & trd[t + 2] & np.isfinite(o2) & (o2 > eps)
        o1_s = np.where(ok_step0, o1, 1.0)
        b_log = np.clip(mult * np.where(ok_step0, st, 0.02), 1e-4, 0.45)
        u_bar = o1_s * np.exp(b_log)
        d_bar = o1_s * np.exp(-b_log)

        up0 = ok_step0 & (h1 >= u_bar)
        dn0 = ok_step0 & (l1 <= d_bar)
        amb0 = up0 & dn0
        up0_only = up0 & (~dn0)
        dn0_only = dn0 & (~up0)
        hit0 = up0 | dn0

        surv0_full = ok_step1 & (~hit0)
        surv0_cens = ok_step0 & (~ok_step1) & (~hit0)
        up1 = surv0_full & (o2 >= u_bar)
        dn1 = surv0_full & (o2 <= d_bar)

        out_t = np.zeros((n_a,), dtype=np.int8)
        hs_t = np.ones((n_a,), dtype=np.int8)
        out_t[up0_only] = FP_OUTCOME_UP_HIT
        out_t[dn0_only] = FP_OUTCOME_DOWN_HIT
        out_t[amb0] = FP_OUTCOME_AMBIGUOUS
        hs_t[hit0] = 0
        out_t[surv0_cens] = FP_OUTCOME_RIGHT_CENSORED
        hs_t[surv0_cens] = 0
        out_t[up1] = FP_OUTCOME_UP_HIT
        out_t[dn1] = FP_OUTCOME_DOWN_HIT

        outcome[t] = out_t
        hit_step[t] = hs_t
        valid[t] = ok_step0
        mat_day[t] = int(days[t + 2])

    return {
        "fp_outcome": outcome,
        "fp_hit_step": hit_step,
        "fp_valid": valid,
        "fp_mat_day": mat_day,
    }


def compute_fp_vol_clock_features(
    sigma_range: np.ndarray,
    sigma_gap: np.ndarray,
    sigma_dds: np.ndarray,
    *,
    barrier_sigma_mult: float = 1.5,
    clip_abs: float = 4.0,
) -> np.ndarray:
    """Compute exact 2 causal vol-clock features aligned with clipped `b_log` (`P1-12`)."""
    mult = float(barrier_sigma_mult)
    if not (math.isfinite(mult) and mult > 0.0):
        raise ValueError(f"barrier_sigma_mult must be finite > 0, got {barrier_sigma_mult}")
    sr = np.asarray(sigma_range, dtype=np.float64)
    sg = np.asarray(sigma_gap, dtype=np.float64)
    sd = np.asarray(sigma_dds, dtype=np.float64)
    denom = np.clip(mult * np.where(np.isfinite(sd) & (sd > 0.0), sd, 0.02), 1e-4, 0.45)
    sr_s = np.maximum(np.where(np.isfinite(sr) & (sr > 0.0), sr, denom), 1e-6)
    sg_s = np.maximum(np.where(np.isfinite(sg) & (sg > 0.0), sg, denom), 1e-6)
    c_r = np.clip(np.log(sr_s / denom), -float(clip_abs), float(clip_abs))
    c_g = np.clip(np.log(sg_s / denom), -float(clip_abs), float(clip_abs))
    return np.stack([c_r, c_g], axis=-1).astype(np.float64)


def _apply_fp_maturity_mask_fail_closed(
    out: np.ndarray,
    vm: np.ndarray,
    fp_mat_day: np.ndarray | None,
    actual_train_end_day: int | None,
    *,
    label: str,
) -> np.ndarray:
    """Fail-closed maturity filter shared by Jeffreys priors & `EmpiricalVolStratumEtaTable`."""
    if fp_mat_day is None or actual_train_end_day is None:
        raise CausalityViolationError(
            f"MISSING_MATURITY_METADATA ({label}): both fp_mat_day and actual_train_end_day "
            "are required fail-closed"
        )
    end_d = assert_discovery_day_sealed(
        int(actual_train_end_day),
        label=f"{label}.train_end_day",
        max_allowed_day=DEV_END_EPOCH_DAY,
    )
    md = np.asarray(fp_mat_day, dtype=np.int64)
    if md.shape == out.shape:
        md_bc = md
    elif out.ndim == 2 and md.shape == (int(out.shape[0]),):
        md_bc = np.broadcast_to(md[:, None], out.shape)
    else:
        raise ValueError(
            f"MATURITY_SHAPE_MISMATCH ({label}): fp_mat_day.shape={md.shape} vs "
            f"fp_outcome.shape={out.shape}"
        )
    mature = md_bc <= end_d
    vm_out = vm & mature
    if np.any(vm_out):
        used_days = md_bc[vm_out]
        if np.any((used_days >= RESERVE_START_DAY) & (used_days <= RESERVE_END_DAY)):
            raise SealViolationError(f"RESERVE_MAT_DAY_IN_PRIOR ({label})")
        if np.any(used_days >= MODE_B_EPOCH_DAY):
            raise SealViolationError(f"MODE_B_MAT_DAY_IN_PRIOR ({label})")
    else:
        raise ValueError(f"NO_MATURE_TRAIN_OBSERVATIONS ({label}): 0 mature valid observations")
    return vm_out


def compute_jeffreys_step_prior_biases_fp64(
    fp_outcome: np.ndarray,
    fp_hit_step: np.ndarray,
    fp_valid: np.ndarray,
    *,
    fp_mat_day: np.ndarray | None = None,
    actual_train_end_day: int | None = None,
    num_steps: int = 2,
    pseudocount: float = 0.5,
) -> dict[str, Any]:
    """Compute mature-train Jeffreys step log-odds biases `b_j = [ln(u_j/s_j), ln(d_j/s_j), 0]`."""
    out = np.asarray(fp_outcome, dtype=np.int64)
    hs = np.asarray(fp_hit_step, dtype=np.int64)
    vm = np.asarray(fp_valid, dtype=bool)
    vm = _apply_fp_maturity_mask_fail_closed(
        out, vm, fp_mat_day, actual_train_end_day, label="compute_jeffreys_step_prior_biases_fp64"
    )

    out_f = out[vm]
    hs_f = hs[vm]
    pc = max(float(pseudocount), 1e-6)
    biases = np.zeros((int(num_steps), 3), dtype=np.float64)
    step_probs = np.zeros((int(num_steps), 3), dtype=np.float64)
    step_counts: list[dict[str, float]] = []

    for j in range(int(num_steps)):
        # Observations still alive entering step j:
        # hit at step >= j, OR survived all steps, OR right-censored at step >= j
        alive_j = (
            (out_f == FP_OUTCOME_SURVIVE)
            | ((out_f == FP_OUTCOME_RIGHT_CENSORED) & (hs_f >= j))
            | (
                (
                    (out_f == FP_OUTCOME_UP_HIT)
                    | (out_f == FP_OUTCOME_DOWN_HIT)
                    | (out_f == FP_OUTCOME_AMBIGUOUS)
                )
                & (hs_f >= j)
            )
        )
        up_j = float(np.sum(alive_j & (out_f == FP_OUTCOME_UP_HIT) & (hs_f == j)))
        dn_j = float(np.sum(alive_j & (out_f == FP_OUTCOME_DOWN_HIT) & (hs_f == j)))
        amb_j = float(np.sum(alive_j & (out_f == FP_OUTCOME_AMBIGUOUS) & (hs_f == j)))
        tot_j = float(np.sum(alive_j))
        surv_j = max(0.0, tot_j - up_j - dn_j - amb_j)
        # Split ambiguous mass symmetrically 0.5/0.5 purely for neutral initial bias prior
        u_p = (up_j + 0.5 * amb_j + pc) / (tot_j + 3.0 * pc)
        d_p = (dn_j + 0.5 * amb_j + pc) / (tot_j + 3.0 * pc)
        s_p = (surv_j + pc) / (tot_j + 3.0 * pc)
        biases[j, 0] = math.log(u_p / s_p)
        biases[j, 1] = math.log(d_p / s_p)
        biases[j, 2] = 0.0
        step_probs[j] = [u_p, d_p, s_p]
        step_counts.append(
            {
                "step": j,
                "n_alive": tot_j,
                "n_up": up_j,
                "n_dn": dn_j,
                "n_amb": amb_j,
                "n_surv": surv_j,
            }
        )

    return {
        "biases_fp64": biases,
        "step_probs_fp64": step_probs,
        "step_counts": step_counts,
        "n_mature_obs": int(out_f.size),
    }


@dataclass
class EmpiricalVolStratumEtaTable:
    """Tier-0 empirical vol-stratum `eta(X) = P(AMBIG | daytime hit, vol_stratum)` (`T3-AUD-02`).

    Zero extra neural head: fits causal bin edges & Jeffreys-smoothed `eta` strictly on mature
    training observations (`mat_day <= actual_train_end_day`), yielding sharp 6-outcome Manski
    adverse intervals `[p_adv_lo, p_adv_hi]` of exact width `eta(X) * h_0(X)`!
    """

    n_bins: int = 6
    pseudocount: float = 0.5
    bin_edges: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    bin_eta: np.ndarray = field(default_factory=lambda: np.array([0.01], dtype=np.float64))
    global_eta: float = 0.01
    fitted: bool = False

    def fit(
        self,
        clock_range_feat: np.ndarray,
        fp_outcome: np.ndarray,
        fp_hit_step: np.ndarray,
        fp_valid: np.ndarray,
        *,
        fp_mat_day: np.ndarray | None = None,
        actual_train_end_day: int | None = None,
    ) -> dict[str, Any]:
        cr = np.asarray(clock_range_feat, dtype=np.float64)
        out = np.asarray(fp_outcome, dtype=np.int64)
        hs = np.asarray(fp_hit_step, dtype=np.int64)
        vm = np.asarray(fp_valid, dtype=bool) & np.isfinite(cr)
        vm = _apply_fp_maturity_mask_fail_closed(
            out, vm, fp_mat_day, actual_train_end_day, label="EmpiricalVolStratumEtaTable.fit"
        )

        hit0 = (
            vm
            & (hs == 0)
            & (
                (out == FP_OUTCOME_UP_HIT)
                | (out == FP_OUTCOME_DOWN_HIT)
                | (out == FP_OUTCOME_AMBIGUOUS)
            )
        )
        amb0 = hit0 & (out == FP_OUTCOME_AMBIGUOUS)
        n_hit0 = int(np.sum(hit0))
        n_amb0 = int(np.sum(amb0))
        pc = max(float(self.pseudocount), 1e-6)
        if n_hit0 == 0:
            self.global_eta = 0.0
            self.bin_edges = np.array([], dtype=np.float64)
            self.bin_eta = np.array([0.0], dtype=np.float64)
            self.fitted = True
            return {
                "n_hit0": 0,
                "n_amb0": 0,
                "global_eta": 0.0,
                "n_bins": 1,
                "insufficient_support": True,
            }
        self.global_eta = float((n_amb0 + pc) / (n_hit0 + 2.0 * pc))

        if n_hit0 < self.n_bins * 4:
            self.bin_edges = np.array([], dtype=np.float64)
            self.bin_eta = np.array([self.global_eta], dtype=np.float64)
            self.fitted = True
            return {"n_hit0": n_hit0, "n_amb0": n_amb0, "global_eta": self.global_eta, "n_bins": 1}

        cr_h = cr[hit0]
        is_a = (out[hit0] == FP_OUTCOME_AMBIGUOUS).astype(np.float64)
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        edges = np.unique(np.quantile(cr_h, qs))
        b_idx = np.searchsorted(edges, cr_h, side="right")
        k_bins = int(edges.size) + 1
        etas = np.zeros((k_bins,), dtype=np.float64)
        for b in range(k_bins):
            mb = b_idx == b
            cnt = int(np.sum(mb))
            # `P1-04`: empty vol stratum falls back to `self.global_eta`, NEVER `0.5`!
            etas[b] = (
                float((float(np.sum(is_a[mb])) + pc) / (float(cnt) + 2.0 * pc))
                if cnt > 0
                else self.global_eta
            )
        self.bin_edges = edges
        self.bin_eta = etas
        self.fitted = True
        return {
            "n_hit0": n_hit0,
            "n_amb0": n_amb0,
            "global_eta": self.global_eta,
            "n_bins": k_bins,
            "bin_eta": etas.tolist(),
        }

    def lookup(self, clock_range_feat: np.ndarray) -> np.ndarray:
        cr = np.asarray(clock_range_feat, dtype=np.float64)
        if not self.fitted or self.bin_edges.size == 0:
            return np.full(cr.shape, float(self.global_eta), dtype=np.float64)
        cr_s = np.where(np.isfinite(cr), cr, 0.0)
        idx = np.searchsorted(self.bin_edges, cr_s, side="right")
        idx = np.clip(idx, 0, self.bin_eta.size - 1)
        return self.bin_eta[idx]


def compute_sharp_6outcome_manski_adverse_bounds(
    p_up_steps: np.ndarray,
    p_down_steps: np.ndarray,
    p_surv_terminal: np.ndarray,
    eta: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """Exact 6-outcome `{U_only, D_only, A, U_1, D_1, S}` sharp Manski adverse bounds (`T3-AUD-02`).

    Exact width `p_adv_hi - p_adv_lo == P(A|X) == eta(X) * (p_up_0 + p_down_0)`!
    Fixes `wave3b_clean_validated_upgrades.py:1615`'s over-wide `+ P(up_0)`.
    """
    pu = np.asarray(p_up_steps, dtype=np.float64)
    pd = np.asarray(p_down_steps, dtype=np.float64)
    ps = np.asarray(p_surv_terminal, dtype=np.float64).reshape(-1)
    if pu.ndim != 2 or pd.shape != pu.shape or int(pu.shape[0]) != ps.size:
        raise ValueError(f"Shape mismatch: pu={pu.shape}, pd={pd.shape}, ps={ps.shape}")
    et = np.clip(np.broadcast_to(np.asarray(eta, dtype=np.float64), (ps.size,)), 0.0, 1.0)
    h_0 = np.clip(pu[:, 0] + pd[:, 0], 0.0, 1.0)
    p_amb = np.clip(et * h_0, 0.0, h_0)
    p_u0_only = np.clip((1.0 - et) * pu[:, 0], 0.0, 1.0)
    p_d0_only = np.clip((1.0 - et) * pd[:, 0], 0.0, 1.0)
    p_u_rest = np.sum(pu[:, 1:], axis=1) if pu.shape[1] > 1 else np.zeros_like(ps)
    p_d_rest = np.sum(pd[:, 1:], axis=1) if pd.shape[1] > 1 else np.zeros_like(ps)

    p_adv_lo = np.clip(p_d0_only + p_d_rest, 0.0, 1.0)
    p_adv_hi = np.clip(p_adv_lo + p_amb, 0.0, 1.0)
    return {
        "p_u0_only": p_u0_only,
        "p_d0_only": p_d0_only,
        "p_amb": p_amb,
        "p_u_rest": p_u_rest,
        "p_d_rest": p_d_rest,
        "p_surv": ps,
        "p_adv_lo": p_adv_lo,
        "p_adv_hi": p_adv_hi,
        "interval_width": p_adv_hi - p_adv_lo,
    }


def build_channel_b_first_passage_v2(
    *,
    dim_b: int,
    prior_biases_fp64: np.ndarray | None = None,
    hidden_dim: int = 32,
    num_steps: int = 2,
    include_mu_a_snr: bool = True,
    include_vol_clock_2: bool = True,
    rl_hazard_authority: bool = False,
    enabled: bool = True,
) -> Any:
    """Factory for `FP-CAL-V2` `ChannelBFirstPassageHazardV2` (`0-XOR` Channel A, `RIGHT_CENSORED`).

    - Exact Jeffreys step bias init + zero-init final residual -> exact climatology at step 0!
    - Reads ONLY `x_b`, 2 vol-clock features, and `mu_a.detach() / sigma_dds.detach()` (`0-XOR` A!).
    - Dedicated `build_decoupled_optimizer(lr=1e-3)` (NO shared grad clip with `opt_a`/`opt_b`!).
    """
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class ChannelBFirstPassageHazardV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dim_b = int(dim_b)
            self.num_steps = int(num_steps)
            self.include_mu_a_snr = bool(include_mu_a_snr)
            self.include_vol_clock_2 = bool(include_vol_clock_2)
            self.rl_hazard_authority = bool(rl_hazard_authority)
            self.enabled = bool(enabled)
            extra = (2 if self.include_vol_clock_2 else 0) + (1 if self.include_mu_a_snr else 0)
            self.in_dim = self.dim_b + extra
            # `AUD3-P0-05`: skip parameter allocation when OFF (`0` PyTorch RNG consumption!)
            if self.enabled:
                self.norm: nn.LayerNorm | None = nn.LayerNorm(self.in_dim)
                self.fc1: nn.Linear | None = nn.Linear(self.in_dim, int(hidden_dim))
                self.proj: nn.Linear | None = nn.Linear(int(hidden_dim), self.num_steps * 3)
                with torch.no_grad():
                    # Zero-init final residual so Step-0 matches exact Jeffreys step prior!
                    self.proj.weight.zero_()
                    self.proj.bias.zero_()
                    if prior_biases_fp64 is not None:
                        pb = np.asarray(prior_biases_fp64, dtype=np.float64)
                        if pb.shape != (self.num_steps, 3):
                            raise ValueError(
                                f"prior_biases must be ({self.num_steps}, 3), got {pb.shape}"
                            )
                        self.proj.bias.copy_(
                            torch.tensor(pb.reshape(-1), dtype=self.proj.bias.dtype)
                        )
            else:
                self.norm = None
                self.fc1 = None
                self.proj = None

        def build_decoupled_optimizer(
            self, *, lr: float = 1e-3, weight_decay: float = 0.0
        ) -> torch.optim.Optimizer | None:
            """Dedicated `opt_fp` strictly isolated from `opt_a`/`opt_b` (`0` shared grad clip!)."""
            if not self.enabled or self.proj is None:
                return None
            return torch.optim.AdamW(
                self.parameters(), lr=float(lr), weight_decay=float(weight_decay)
            )

        def _assemble_features(
            self,
            x_b: torch.Tensor,
            vol_clock_2: torch.Tensor | None,
            mu_a: torch.Tensor | None,
            sigma_dds: torch.Tensor | None,
        ) -> torch.Tensor:
            assert_strict_fp32_or_fp64(x_b, name="x_b")
            # `AUD3-P0-05`: detach `x_b` & `vol_clock_2` alongside `mu_a`/`sigma_dds` (0-XOR!)
            parts: list[torch.Tensor] = [x_b.detach().to(dtype=torch.float32)]
            n_a = int(x_b.shape[0])
            dev = x_b.device
            if self.include_vol_clock_2:
                if vol_clock_2 is not None:
                    assert_strict_fp32_or_fp64(vol_clock_2, name="vol_clock_2")
                    parts.append(
                        vol_clock_2.detach().to(device=dev, dtype=torch.float32).reshape(n_a, 2)
                    )
                else:
                    parts.append(torch.zeros((n_a, 2), device=dev, dtype=torch.float32))
            if self.include_mu_a_snr:
                if mu_a is not None and sigma_dds is not None:
                    assert_strict_fp32_or_fp64(mu_a, name="mu_a")
                    assert_strict_fp32_or_fp64(sigma_dds, name="sigma_dds")
                    # STRICT `stop_gradient` (`detach()`) -> literal `0-XOR` Channel A isolation!
                    m_d = mu_a.detach().to(device=dev, dtype=torch.float32).reshape(n_a, 1)
                    s_d = sigma_dds.detach().to(device=dev, dtype=torch.float32).reshape(n_a, 1)
                    s_safe = torch.where(
                        torch.isfinite(s_d) & (s_d > 1e-4), s_d, torch.full_like(s_d, 0.02)
                    )
                    m_safe = torch.where(torch.isfinite(m_d), m_d, torch.zeros_like(m_d))
                    snr = (m_safe / s_safe).clamp(-4.0, 4.0)
                    parts.append(snr)
                else:
                    parts.append(torch.zeros((n_a, 1), device=dev, dtype=torch.float32))
            return torch.cat(parts, dim=-1)

        def forward(
            self,
            x_b: torch.Tensor,
            *,
            vol_clock_2: torch.Tensor | None = None,
            mu_a: torch.Tensor | None = None,
            sigma_dds: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            dev = x_b.device
            n_a = int(x_b.shape[0])
            if (
                not self.enabled
                or n_a == 0
                or self.norm is None
                or self.fc1 is None
                or self.proj is None
            ):
                z = torch.zeros((n_a,), device=dev, dtype=torch.float64)
                # Finite log(0)-equivalent (-1e9 -> exp(-1e9) == 0.0 exact in FP64!)
                neg_inf_fin = torch.full(
                    (n_a, self.num_steps), -1.0e9, device=dev, dtype=torch.float64
                )
                return {
                    "log_p_up": neg_inf_fin,
                    "log_p_down": neg_inf_fin.clone(),
                    "log_p_hit": neg_inf_fin.clone(),
                    "log_surv_step": torch.zeros(
                        (n_a, self.num_steps), device=dev, dtype=torch.float64
                    ),
                    "log_survive_terminal": z,
                    "p_up_steps": torch.zeros(
                        (n_a, self.num_steps), device=dev, dtype=torch.float64
                    ),
                    "p_down_steps": torch.zeros(
                        (n_a, self.num_steps), device=dev, dtype=torch.float64
                    ),
                    "p_up_total": z,
                    "p_down_total": z,
                    "p_surv_terminal": torch.ones((n_a,), device=dev, dtype=torch.float64),
                    "feature_valid": torch.zeros((n_a,), device=dev, dtype=torch.bool),
                }
            feat = self._assemble_features(x_b, vol_clock_2, mu_a, sigma_dds)
            ok = torch.isfinite(feat).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            feat_s = torch.where(ok.unsqueeze(-1), feat, torch.zeros_like(feat))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                h = F.silu(self.fc1(self.norm(feat_s)))
                logits = self.proj(h).view(n_a, self.num_steps, 3).to(dtype=torch.float64)
                log_q = F.log_softmax(logits, dim=-1)  # [N, J, 3]: (up, down, survive_step)
                log_u_s = log_q[..., 0]
                log_d_s = log_q[..., 1]
                log_s_s = log_q[..., 2]
                # Cumulative log survival before step j: sum_{m < j} log_s_m (exact FP64!)
                zero_col = torch.zeros((n_a, 1), device=dev, dtype=torch.float64)
                cum_log_s = torch.cumsum(log_s_s, dim=-1)  # [N, J] = log S_{j+1}
                prev_log_s = torch.cat([zero_col, cum_log_s[:, :-1]], dim=-1)
                log_p_up = prev_log_s + log_u_s
                log_p_down = prev_log_s + log_d_s
                log_p_hit = torch.logaddexp(log_p_up, log_p_down)
                log_surv_term = cum_log_s[:, -1]
                p_up_steps = torch.exp(log_p_up)
                p_down_steps = torch.exp(log_p_down)
                p_up_tot = p_up_steps.sum(dim=-1)
                p_down_tot = p_down_steps.sum(dim=-1)
                p_surv_term = torch.exp(log_surv_term)
            return {
                "log_p_up": log_p_up,
                "log_p_down": log_p_down,
                "log_p_hit": log_p_hit,
                "log_surv_step": cum_log_s,
                "log_survive_terminal": log_surv_term,
                "p_up_steps": p_up_steps,
                "p_down_steps": p_down_steps,
                "p_up_total": p_up_tot,
                "p_down_total": p_down_tot,
                "p_surv_terminal": p_surv_term,
                "feature_valid": ok,
            }

        def compute_censored_nll_v2(
            self,
            x_b: torch.Tensor,
            fp_outcome: torch.Tensor,
            fp_hit_step: torch.Tensor,
            *,
            vol_clock_2: torch.Tensor | None = None,
            mu_a: torch.Tensor | None = None,
            sigma_dds: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
            mat_day: int | None = None,
            actual_train_end_day: int | None = None,
        ) -> torch.Tensor:
            """Exact FP64 5-outcome censored NLL (`RIGHT_CENSORED (4) -> -log S_k`, 0 syncs!)."""
            dev = x_b.device
            n_a = int(x_b.shape[0])
            if not self.enabled or n_a == 0:
                return torch.zeros((), device=dev, dtype=torch.float64)
            # `AUD3-P0-05`: enforce strict 1-D `(N,)` label shapes (kills `[N,N]` broadcast OOM!)
            if (
                fp_outcome.ndim != 1
                or fp_hit_step.ndim != 1
                or int(fp_outcome.shape[0]) != n_a
                or int(fp_hit_step.shape[0]) != n_a
            ):
                raise ValueError(
                    f"FP_LABEL_SHAPE_MISMATCH: expected 1-D ({n_a},), got "
                    f"fp_outcome={tuple(fp_outcome.shape)}, fp_hit_step={tuple(fp_hit_step.shape)}"
                )
            if (
                mat_day is not None
                and actual_train_end_day is not None
                and int(mat_day) > int(actual_train_end_day)
            ):
                return torch.zeros((), device=dev, dtype=torch.float64)
            out_d = self.forward(
                x_b,
                vol_clock_2=vol_clock_2,
                mu_a=mu_a,
                sigma_dds=sigma_dds,
                valid_mask=valid_mask,
            )
            hs_raw = fp_hit_step.to(device=dev, dtype=torch.int64)
            hs_in_range = (hs_raw >= 0) & (hs_raw < self.num_steps)
            hs_safe = hs_raw.clamp(0, self.num_steps - 1)
            idx = hs_safe.unsqueeze(-1)
            lp_u = torch.gather(out_d["log_p_up"], dim=-1, index=idx).squeeze(-1)
            lp_d = torch.gather(out_d["log_p_down"], dim=-1, index=idx).squeeze(-1)
            lp_h = torch.gather(out_d["log_p_hit"], dim=-1, index=idx).squeeze(-1)
            ls_k = torch.gather(out_d["log_surv_step"], dim=-1, index=idx).squeeze(-1)

            oc = fp_outcome.to(device=dev, dtype=torch.int64)
            is_s = oc == FP_OUTCOME_SURVIVE
            is_u = oc == FP_OUTCOME_UP_HIT
            is_d = oc == FP_OUTCOME_DOWN_HIT
            is_a = oc == FP_OUTCOME_AMBIGUOUS
            is_c = oc == FP_OUTCOME_RIGHT_CENSORED

            ll = torch.zeros_like(out_d["log_survive_terminal"])
            ll = torch.where(is_s, out_d["log_survive_terminal"], ll)
            ll = torch.where(is_u, lp_u, ll)
            ll = torch.where(is_d, lp_d, ll)
            ll = torch.where(is_a, lp_h, ll)
            ll = torch.where(is_c, ls_k, ll)  # RIGHT_CENSORED -> log S_k (`-log s_0` for k=0!)

            # `AUD3-P0-05`: intersect `feature_valid` & valid `hs_in_range` so NaN/OOB rows -> 0!
            ok = (is_s | ((is_u | is_d | is_a | is_c) & hs_in_range)) & out_d["feature_valid"]
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            nll = torch.where(ok, -ll, torch.zeros_like(ll))
            denom = ok.to(dtype=torch.float64).sum().clamp_min(1.0)
            return nll.sum() / denom

    return ChannelBFirstPassageHazardV2()


def evaluate_first_passage_metrics_v2(
    p_up_steps: np.ndarray,
    p_down_steps: np.ndarray,
    p_surv_terminal: np.ndarray,
    fp_outcome: np.ndarray,
    fp_hit_step: np.ndarray,
    fp_valid: np.ndarray,
    *,
    eta: np.ndarray | float = 0.0,
    n_ece_bins: int = 10,
    emp_prior_brier3_sum: float | None = None,
) -> dict[str, Any]:
    """Unified-denominator First-Passage audit with exact Manski `[B^-, B^+]` & `[ECE^-, ECE^+]`.

    Closes `T58-NEON-03` & `T3-AUD-02`:
      - Separates `n_valid_uncensored`, `n_definitive`, `n_ambiguous`, `n_right_censored`.
      - Reports sum `[0, 2]`, half `[0, 1]`, and mean `[0, 2/3]` Brier3 scales explicitly.
      - On `n_definitive`, `brier_surv + brier_up + brier_down == brier3_definitive_sum` to `1e-15`.
      - On `n_valid_uncensored`, emits exact sharp Manski bounds `[brier3_sum_lo, brier3_sum_hi]`
        and sharp `[ece_down_lo, ece_down_hi]` (`>= a/2` floor respected!).
    """
    pu = np.asarray(p_up_steps, dtype=np.float64)
    pd = np.asarray(p_down_steps, dtype=np.float64)
    ps = np.asarray(p_surv_terminal, dtype=np.float64).reshape(-1)
    oc = np.asarray(fp_outcome, dtype=np.int64).reshape(-1)
    hs = np.asarray(fp_hit_step, dtype=np.int64).reshape(-1)
    vm = np.asarray(fp_valid, dtype=bool).reshape(-1)
    n = ps.size
    if pu.shape[0] != n or pd.shape != pu.shape:
        raise ValueError("Shape mismatch in evaluate_first_passage_metrics_v2")

    p_u_tot = np.sum(pu, axis=1)
    p_d_tot = np.sum(pd, axis=1)
    # 3-class probs [surv, up, down]
    q3 = np.stack([ps, p_u_tot, p_d_tot], axis=-1)

    is_cens = vm & (oc == FP_OUTCOME_RIGHT_CENSORED)
    is_unc = vm & (
        (oc == FP_OUTCOME_SURVIVE)
        | (oc == FP_OUTCOME_UP_HIT)
        | (oc == FP_OUTCOME_DOWN_HIT)
        | (oc == FP_OUTCOME_AMBIGUOUS)
    )
    is_amb = is_unc & (oc == FP_OUTCOME_AMBIGUOUS)
    is_def = is_unc & (~is_amb)

    n_unc = int(np.sum(is_unc))
    n_def = int(np.sum(is_def))
    n_amb = int(np.sum(is_amb))
    n_cens = int(np.sum(is_cens))

    # Censored 5-outcome NLL across all valid (uncensored + right-censored)
    eps = 1e-15
    j_steps = int(pu.shape[1])
    hs_c = np.clip(hs, 0, j_steps - 1)
    row_i = np.arange(n)
    p_u_k = pu[row_i, hs_c]
    p_d_k = pd[row_i, hs_c]
    # Survival after step k: 1 - sum_{m <= k} (u_m + d_m)
    cum_hit = np.cumsum(pu + pd, axis=1)
    p_s_k = np.clip(1.0 - cum_hit[row_i, hs_c], eps, 1.0)
    lik = np.ones((n,), dtype=np.float64)
    lik = np.where(oc == FP_OUTCOME_SURVIVE, np.clip(ps, eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_UP_HIT, np.clip(p_u_k, eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_DOWN_HIT, np.clip(p_d_k, eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_AMBIGUOUS, np.clip(p_u_k + p_d_k, eps, 1.0), lik)
    lik = np.where(oc == FP_OUTCOME_RIGHT_CENSORED, p_s_k, lik)
    valid_nll = is_unc | is_cens
    censored_nll = float(np.mean(-np.log(lik[valid_nll]))) if int(np.sum(valid_nll)) > 0 else None

    if n_unc == 0:
        return {
            "n_valid_uncensored": 0,
            "n_definitive": 0,
            "n_ambiguous": 0,
            "n_right_censored": n_cens,
            "censored_nll": censored_nll,
        }

    # Exact per-row Brier3 under y = SURV (0), UP (1), DOWN (2)
    b_if_s = (q3[:, 0] - 1.0) ** 2 + q3[:, 1] ** 2 + q3[:, 2] ** 2
    b_if_u = q3[:, 0] ** 2 + (q3[:, 1] - 1.0) ** 2 + q3[:, 2] ** 2
    b_if_d = q3[:, 0] ** 2 + q3[:, 1] ** 2 + (q3[:, 2] - 1.0) ** 2

    # Sharp Manski `[B^-, B^+]` over unified `n_valid_uncensored` denominator
    b_lo_row = np.where(
        oc == FP_OUTCOME_SURVIVE,
        b_if_s,
        np.where(
            oc == FP_OUTCOME_UP_HIT,
            b_if_u,
            np.where(oc == FP_OUTCOME_DOWN_HIT, b_if_d, np.minimum(b_if_u, b_if_d)),
        ),
    )
    b_hi_row = np.where(
        oc == FP_OUTCOME_SURVIVE,
        b_if_s,
        np.where(
            oc == FP_OUTCOME_UP_HIT,
            b_if_u,
            np.where(oc == FP_OUTCOME_DOWN_HIT, b_if_d, np.maximum(b_if_u, b_if_d)),
        ),
    )
    b3_sum_lo = float(np.mean(b_lo_row[is_unc]))
    b3_sum_hi = float(np.mean(b_hi_row[is_unc]))

    # Unified-denominator definitive breakdown (`b_surv + b_up + b_down == b3_def_sum` exact!)
    if n_def > 0:
        qd = q3[is_def]
        od = oc[is_def]
        bs_def = float(np.mean((qd[:, 0] - (od == FP_OUTCOME_SURVIVE).astype(np.float64)) ** 2))
        bu_def = float(np.mean((qd[:, 1] - (od == FP_OUTCOME_UP_HIT).astype(np.float64)) ** 2))
        bd_def = float(np.mean((qd[:, 2] - (od == FP_OUTCOME_DOWN_HIT).astype(np.float64)) ** 2))
        b3_def_sum = bs_def + bu_def + bd_def
        p_emp_s = float(np.mean(od == FP_OUTCOME_SURVIVE))
        p_emp_u = float(np.mean(od == FP_OUTCOME_UP_HIT))
        p_emp_d = float(np.mean(od == FP_OUTCOME_DOWN_HIT))
        null_b3 = (
            float(emp_prior_brier3_sum)
            if emp_prior_brier3_sum is not None
            else (1.0 - (p_emp_s**2 + p_emp_u**2 + p_emp_d**2))
        )
    else:
        bs_def = bu_def = bd_def = b3_def_sum = None
        # `P1-02`: never invent hardcoded `0.4864` empirical climatology!
        null_b3 = float(emp_prior_brier3_sum) if emp_prior_brier3_sum is not None else None

    # Exact sharp integer Manski partial-ID `[ece_down_lo, ece_down_hi]` (`P1-01`!)
    p_d_u = p_d_tot[is_unc]
    is_dn_u = (oc[is_unc] == FP_OUTCOME_DOWN_HIT).astype(np.int64)
    is_am_u = (oc[is_unc] == FP_OUTCOME_AMBIGUOUS).astype(np.int64)
    edges = np.linspace(0.0, 1.0, int(n_ece_bins) + 1)
    ece_lo = 0.0
    ece_hi = 0.0
    for b in range(int(n_ece_bins)):
        lo_e, hi_e = float(edges[b]), float(edges[b + 1])
        mb = (p_d_u >= lo_e) & (p_d_u <= hi_e if b == int(n_ece_bins) - 1 else p_d_u < hi_e)
        cnt = int(np.sum(mb))
        if cnt == 0:
            continue
        p_sum = float(np.sum(p_d_u[mb]))
        d_cnt = int(np.sum(is_dn_u[mb]))
        a_cnt = int(np.sum(is_am_u[mb]))
        # Exact integer minimizer k in {0, ..., A} of |P - (D + k)|!
        k_opt = min(a_cnt, max(0, int(round(p_sum - float(d_cnt)))))
        ece_lo += abs(p_sum - float(d_cnt + k_opt)) / float(n_unc)
        ece_hi += max(abs(p_sum - float(d_cnt)), abs(p_sum - float(d_cnt + a_cnt))) / float(n_unc)

    eta_arr = np.asarray(eta, dtype=np.float64)
    if eta_arr.ndim == 0:
        eta_unc: np.ndarray | float = float(eta_arr)
    elif eta_arr.size == n:
        eta_unc = eta_arr.reshape(-1)[is_unc]
    elif eta_arr.size == n_unc:
        eta_unc = eta_arr.reshape(-1)
    else:
        raise ValueError(
            f"eta size {eta_arr.size} must be scalar, n={n}, or n_valid_uncensored={n_unc}"
        )
    manski_adv = compute_sharp_6outcome_manski_adverse_bounds(
        pu[is_unc], pd[is_unc], ps[is_unc], eta=eta_unc
    )

    return {
        "n_valid_uncensored": n_unc,
        "n_definitive": n_def,
        "n_ambiguous": n_amb,
        "n_right_censored": n_cens,
        "ambiguous_rate": float(n_amb) / float(n_unc),
        "censored_nll": censored_nll,
        "brier3_sum_lo": b3_sum_lo,
        "brier3_sum_hi": b3_sum_hi,
        "brier3_half_lo": 0.5 * b3_sum_lo,
        "brier3_half_hi": 0.5 * b3_sum_hi,
        "brier3_mean_lo": b3_sum_lo / 3.0,
        "brier3_mean_hi": b3_sum_hi / 3.0,
        "brier3_definitive_sum": b3_def_sum,
        "brier_surv_definitive": bs_def,
        "brier_up_definitive": bu_def,
        "brier_down_definitive": bd_def,
        "emp_prior_brier3_sum": null_b3,
        "bss_3way_lo": (
            (1.0 - b3_sum_hi / null_b3) if (null_b3 is not None and null_b3 > 1e-12) else None
        ),
        "bss_3way_hi": (
            (1.0 - b3_sum_lo / null_b3) if (null_b3 is not None and null_b3 > 1e-12) else None
        ),
        "ece_down_lo": ece_lo,
        "ece_down_hi": ece_hi,
        "mean_p_adv_lo": float(np.mean(manski_adv["p_adv_lo"])),
        "mean_p_adv_hi": float(np.mean(manski_adv["p_adv_hi"])),
        "mean_manski_width": float(np.mean(manski_adv["interval_width"])),
    }


def compute_piecewise_linear_mean_weights_fp64(
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
) -> np.ndarray:
    """Exact FP64 linear weights `w [K]` with `sum_k w_k * Q_k == int_0^1 Q(u) du`.

    Matches `v15_decoupled_3channel_intraday10tf_adapter.py:306-349` bit-for-bit: piecewise-linear
    interpolation on `[tau_0, ..., tau_{K-1}]` with linear slope continuation on `[0, tau_0]` and
    `[tau_{K-1}, 1]`, yielding `sum(w) == 1.0` exact and zero quadrature error on any affine `Q(u)`.
    """
    taus = [float(u) for u in quantile_levels]
    k = len(taus)
    if k < 2:
        raise ValueError(f"Need at least 2 quantile levels; got {k}")
    if not (0.0 < taus[0] and taus[-1] < 1.0):
        raise ValueError(f"Quantile levels must lie strictly in (0, 1); got {taus}")
    for i in range(k - 1):
        if not (taus[i] < taus[i + 1]):
            raise ValueError(f"Quantile levels must be strictly increasing; got {taus}")

    w = [0.0] * k
    for i in range(k - 1):
        half_dt = 0.5 * (taus[i + 1] - taus[i])
        w[i] += half_dt
        w[i + 1] += half_dt
    t0 = taus[0]
    c_l = 0.5 * (t0 * t0) / (taus[1] - t0)
    w[0] += t0 + c_l
    w[1] -= c_l
    t_hi = taus[-1]
    rem = 1.0 - t_hi
    c_r = 0.5 * (rem * rem) / (t_hi - taus[-2])
    w[-1] += rem + c_r
    w[-2] -= c_r
    return np.asarray(w, dtype=np.float64)


def _build_piecewise_linear_ext_knots_fp64(
    quantiles: np.ndarray,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build extended `[0, tau_0, ..., tau_{K-1}, 1]` knots with continuous linear tail slopes."""
    q = np.asarray(quantiles, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64)
    dt_l = float(taus[1] - taus[0])
    dt_r = float(taus[-1] - taus[-2])
    m_l = np.maximum((q[..., 1] - q[..., 0]) / dt_l, 0.0)
    m_r = np.maximum((q[..., -1] - q[..., -2]) / dt_r, 0.0)
    q_at_0 = q[..., 0] - m_l * float(taus[0])
    q_at_1 = q[..., -1] + m_r * (1.0 - float(taus[-1]))
    q_ext = np.concatenate([q_at_0[..., None], q, q_at_1[..., None]], axis=-1)
    u_ext = np.concatenate([np.array([0.0]), taus, np.array([1.0])], axis=0)
    return u_ext, q_ext


def _interp_terminal_cdf_3regions(
    quantiles_9: np.ndarray,
    barrier_abs: np.ndarray,
    *,
    barrier_convention: str = "log",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous piecewise-linear 3-region CDF `(pi_upper, pi_down, pi_inside)` from 9-quantiles.

    Uses linear tail extrapolation on `[0, tau_0]` and `[tau_8, 1]` (zero `0.01` jump at ends!)
    and aligns barrier thresholds with `build_h_o2o_2step_fp_labels_v2` (`log` -> `expm1(±b)`).
    """
    q9 = np.asarray(quantiles_9, dtype=np.float64)
    b = np.maximum(np.asarray(barrier_abs, dtype=np.float64).reshape(-1), 0.0)
    conv = str(barrier_convention).strip().lower()
    if conv == "log":
        b_hi = np.expm1(b)
        b_lo = np.expm1(-b)
    elif conv == "simple":
        b_hi = b
        b_lo = -b
    else:
        raise ValueError(
            f"barrier_convention must be 'log' or 'simple', got {barrier_convention!r}"
        )
    u_ext, q_ext = _build_piecewise_linear_ext_knots_fp64(q9, QUANTILE_LEVELS_9)
    # `P1-07`: atom-safe segment-by-segment CDF integration over the 10 segments `[u_k, u_{k+1}]`!
    du = np.diff(u_ext)[None, :]  # [1, 10]
    q_l = q_ext[:, :-1]  # [N, 10]
    q_r = q_ext[:, 1:]  # [N, 10]
    dq = q_r - q_l
    is_atom = dq <= 1e-15
    q_mid = 0.5 * (q_l + q_r)
    b_lo_c = b_lo[:, None]
    b_hi_c = b_hi[:, None]
    dq_safe = np.where(is_atom, 1.0, dq)

    # Atom segments: exact inclusive barrier indicators (`Y <= b_lo`, `Y >= b_hi`, else inside)
    atom_d = (q_mid <= b_lo_c).astype(np.float64)
    atom_u = ((q_mid >= b_hi_c) & (q_mid > b_lo_c)).astype(np.float64)
    atom_i = np.maximum(0.0, 1.0 - atom_d - atom_u)

    # Continuous strictly increasing segments: exact linear fraction in each region
    cont_d = np.clip((b_lo_c - q_l) / dq_safe, 0.0, 1.0)
    cont_u = np.clip((q_r - b_hi_c) / dq_safe, 0.0, 1.0)
    cont_i = np.maximum(0.0, 1.0 - cont_d - cont_u)

    frac_d = np.where(is_atom, atom_d, cont_d)
    frac_u = np.where(is_atom, atom_u, cont_u)
    frac_i = np.where(is_atom, atom_i, cont_i)

    pi_d = np.clip(np.sum(du * frac_d, axis=1), 0.0, 1.0)
    pi_u = np.clip(np.sum(du * frac_u, axis=1), 0.0, 1.0)
    pi_i = np.clip(np.sum(du * frac_i, axis=1), 0.0, 1.0)
    return pi_u, pi_d, pi_i


def _interp_terminal_cdf_inside_barrier(
    quantiles_9: np.ndarray,
    barrier_abs: np.ndarray,
    *,
    barrier_convention: str = "log",
) -> np.ndarray:
    """Continuous piecewise-linear CDF mass `P(b_lo < Y < b_hi)` from 9-quantiles."""
    _, _, pi_in = _interp_terminal_cdf_3regions(
        quantiles_9, barrier_abs, barrier_convention=barrier_convention
    )
    return pi_in


def project_fp_quantile_coherence_thm9(
    p_up: np.ndarray,
    p_down: np.ndarray,
    p_surv: np.ndarray,
    *,
    pi_upper: np.ndarray | None = None,
    pi_down: np.ndarray | None = None,
    pi_inside_barrier: np.ndarray | None = None,
    quantiles_9: np.ndarray | None = None,
    barrier_abs: np.ndarray | None = None,
    barrier_convention: str = "log",
    apply_projection: bool = False,
) -> dict[str, Any]:
    """Astra Turn 05.8 `Thm 9` full 3-component `L1`-minimal (`2*Delta`) coherence projection.

    Enforces ALL THREE terminal coherence bounds simultaneously on the surviving-step vector
    `v = (v_U, v_D, v_I)` with `v_U + v_D + v_I = s_0 <= 1`:
        `v_U <= pi_U`, `v_D <= pi_D`, `v_I <= pi_I` (with `pi_U + pi_D + pi_I == 1`).
    - Supports both 2-D multi-step `(p_up_steps [N,J], p_down_steps [N,J], p_surv [N])` (acting on
      terminal step `v = (p_up[:, -1], p_down[:, -1], p_surv)` while preserving earlier steps!)
      and 1-D `(p_up [N], p_down [N], p_surv [N])` inputs (`v = (p_up, p_down, p_surv)`).
    - Closed-form global `L1`-minimal projection (`||v' - v||_1 == 2 * Delta`, `sum(v') == s_0`,
      zero secondary violations, exact idempotence):
        `z_j = min(v_j, pi_j)`, `Delta = s_0 - sum(z_j)`, `r_j = pi_j - z_j`,
        `v'_j = z_j + Delta * r_j / sum(r)`.
    - Diagnostic mode (`apply_projection=False`, default per `#700`) returns inputs `0-ULP`!
    """
    pu_in = np.asarray(p_up, dtype=np.float64)
    pd_in = np.asarray(p_down, dtype=np.float64)
    ps = np.asarray(p_surv, dtype=np.float64).reshape(-1)
    n = int(ps.size)
    is_2d = pu_in.ndim == 2
    if is_2d:
        if pd_in.shape != pu_in.shape or int(pu_in.shape[0]) != n or int(pu_in.shape[1]) < 1:
            raise ValueError("2-D p_up/p_down shape mismatch in project_fp_quantile_coherence_thm9")
        v_u = pu_in[:, -1].reshape(n)
        v_d = pd_in[:, -1].reshape(n)
    else:
        v_u = pu_in.reshape(n)
        v_d = pd_in.reshape(n)
    v_i = ps

    if quantiles_9 is not None and barrier_abs is not None:
        pi_u, pi_d, pi_in = _interp_terminal_cdf_3regions(
            quantiles_9, barrier_abs, barrier_convention=barrier_convention
        )
        full_3comp = True
    elif pi_inside_barrier is not None:
        pi_in = np.clip(np.asarray(pi_inside_barrier, dtype=np.float64).reshape(n), 0.0, 1.0)
        if pi_upper is not None and pi_down is not None:
            pi_u = np.clip(np.asarray(pi_upper, dtype=np.float64).reshape(n), 0.0, 1.0)
            pi_d = np.clip(np.asarray(pi_down, dtype=np.float64).reshape(n), 0.0, 1.0)
            full_3comp = True
        else:
            # 1-sided aggregated-total call (`p_up_tot` mixes Step-0 & Step-1 hits):
            # only `p_surv <= pi_in` is identifiable; set `pi_u, pi_d` non-binding at `1.0`!
            pi_u = np.ones((n,), dtype=np.float64)
            pi_d = np.ones((n,), dtype=np.float64)
            full_3comp = False
    else:
        raise ValueError(
            "Provide either (quantiles_9, barrier_abs) or pi_inside_barrier (+ pi_upper, pi_down)"
        )

    v_mat = np.stack([v_u, v_d, v_i], axis=1)  # [N, 3]
    pi_mat = np.stack([pi_u, pi_d, pi_in], axis=1)  # [N, 3]
    s0 = np.sum(v_mat, axis=1)
    if full_3comp and np.any(np.sum(pi_mat, axis=1) + 1e-9 < s0):
        raise ValueError("Infeasible Thm 9 bounds: sum(pi_U, pi_D, pi_I) < s_0")

    z_mat = np.minimum(v_mat, pi_mat)
    comp_excess = np.maximum(v_mat - pi_mat, 0.0)
    delta = np.maximum(s0 - np.sum(z_mat, axis=1), 0.0)
    viol_mask = delta > 1e-15

    if not apply_projection:
        return {
            "p_up": pu_in,
            "p_down": pd_in,
            "p_surv": ps,
            "pi_upper": pi_u if full_3comp else None,
            "pi_down": pi_d if full_3comp else None,
            "pi_inside_barrier": pi_in,
            "component_excess": comp_excess,
            "delta": delta,
            "n_violations": int(np.sum(viol_mask)),
            "max_violation": float(np.max(delta)) if delta.size else 0.0,
            "l1_shift": np.zeros_like(delta),
            "applied": False,
        }

    if full_3comp:
        slack = np.maximum(pi_mat - z_mat, 0.0)
        slack_sum = np.sum(slack, axis=1, keepdims=True)
        redist = np.where(
            (delta[:, None] > 1e-15) & (slack_sum > 1e-15),
            delta[:, None] * (slack / np.maximum(slack_sum, 1e-15)),
            0.0,
        )
        v_new = np.where(viol_mask[:, None], z_mat + redist, v_mat)
    else:
        hit_sum = v_u + v_d
        r_u = np.where(hit_sum > 1e-15, v_u / np.maximum(hit_sum, 1e-15), 0.5)
        v_new = np.stack([v_u + delta * r_u, v_d + delta * (1.0 - r_u), v_i - delta], axis=1)
    l1 = np.sum(np.abs(v_new - v_mat), axis=1)
    if is_2d:
        pu_out = pu_in.copy()
        pd_out = pd_in.copy()
        pu_out[:, -1] = v_new[:, 0]
        pd_out[:, -1] = v_new[:, 1]
    else:
        pu_out = v_new[:, 0]
        pd_out = v_new[:, 1]
    ps_out = v_new[:, 2]
    return {
        "p_up": pu_out,
        "p_down": pd_out,
        "p_surv": ps_out,
        "pi_upper": pi_u if full_3comp else None,
        "pi_down": pi_d if full_3comp else None,
        "pi_inside_barrier": pi_in,
        "component_excess": comp_excess,
        "delta": delta,
        "n_violations": int(np.sum(viol_mask)),
        "max_violation": float(np.max(delta)) if delta.size else 0.0,
        "l1_shift": l1,
        "max_l1_minus_2delta": float(np.max(np.abs(l1 - 2.0 * delta))) if delta.size else 0.0,
        "applied": True,
    }


# ---------------------------------------------------------------------------
# 4. `CHB-CAL-V2`: Unified CRPS, PAVA, Lag-2 `SEAL-04` Conformal, `FZ0`, `AURC`
# ---------------------------------------------------------------------------


def compute_crps_issued_9q_fp64(
    y: np.ndarray,
    quantiles_9: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact analytical continuous CRPS `2 * int_0^1 rho_u(y - Q(u)) du` for piecewise-linear 9q.

    Matches `v15_decoupled_3channel_intraday10tf_adapter.py:370-478` in pure NumPy FP64 (Simpson
    quadrature on `[u0, u*]` and `[u*, u1]` is exact for quadratic integrands -> machine epsilon,
    curing `W3C-REL-01`'s `-35.3%` unweighted-average understatement!).
    """
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    q9 = np.asarray(quantiles_9, dtype=np.float64)
    if q9.ndim != 2 or int(q9.shape[0]) != yv.size or int(q9.shape[1]) != 9:
        raise ValueError(f"Expected quantiles_9 shape ({yv.size}, 9), got {q9.shape}")
    ok = np.isfinite(yv) & np.all(np.isfinite(q9), axis=1)
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool).reshape(-1)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {
            "crps_issued": None,
            "crps_per_obs": np.full_like(yv, np.nan),
            "n_obs": 0,
            "crps_mode": "quantiles_9_issued",
            "crps_integration": "piecewise_linear_exact",
        }

    q_ok = q9[ok]
    y_ok = yv[ok]
    u_ext, q_ext = _build_piecewise_linear_ext_knots_fp64(q_ok, QUANTILE_LEVELS_9)
    u0 = u_ext[:-1][None, :]  # [1, 10]
    u1 = u_ext[1:][None, :]  # [1, 10]
    du = u1 - u0
    q0 = q_ext[:, :-1]  # [M, 10]
    q1 = q_ext[:, 1:]  # [M, 10]
    dq = np.maximum(q1 - q0, 1e-15)
    slope = dq / du
    y_col = y_ok[:, None]

    # Exact crossing point u* in [u0, u1] where Q(u*) == y
    u_star = np.clip(u0 + (y_col - q0) / slope, u0, u1)

    # Left sub-interval [u0, u*]: Q(u) <= y -> integrand f_+(u) = 2 * u * (y - Q(u))
    len_pos = u_star - u0
    u_mid_pos = 0.5 * (u0 + u_star)
    q_u0 = q0
    q_us = q0 + slope * (u_star - u0)
    q_mp = q0 + slope * (u_mid_pos - u0)
    fp_a = 2.0 * u0 * (y_col - q_u0)
    fp_m = 2.0 * u_mid_pos * (y_col - q_mp)
    fp_b = 2.0 * u_star * (y_col - q_us)
    int_pos = (len_pos / 6.0) * (fp_a + 4.0 * fp_m + fp_b)

    # Right sub-interval [u*, u1]: Q(u) >= y -> integrand f_-(u) = 2 * (1 - u) * (Q(u) - y)
    len_neg = u1 - u_star
    u_mid_neg = 0.5 * (u_star + u1)
    q_mn = q0 + slope * (u_mid_neg - u0)
    q_u1 = q0 + slope * (u1 - u0)
    fn_a = 2.0 * (1.0 - u_star) * (q_us - y_col)
    fn_m = 2.0 * (1.0 - u_mid_neg) * (q_mn - y_col)
    fn_b = 2.0 * (1.0 - u1) * (q_u1 - y_col)
    int_neg = (len_neg / 6.0) * (fn_a + 4.0 * fn_m + fn_b)

    crps_ok = np.maximum(np.sum(int_pos + int_neg, axis=1), 0.0)
    full = np.full_like(yv, np.nan)
    full[ok] = crps_ok
    return {
        "crps_issued": float(np.mean(crps_ok)),
        "crps_per_obs": full,
        "n_obs": n_ok,
        "crps_mode": "quantiles_9_issued",
        "crps_integration": "piecewise_linear_exact",
    }


def compute_crps_gaussian_exact_fp64(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Closed-form Gaussian CRPS (emitted strictly as legacy bridge alongside `crps_issued`)."""
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    mv = np.asarray(mu, dtype=np.float64).reshape(-1)
    sv = np.asarray(sigma, dtype=np.float64).reshape(-1)
    ok = np.isfinite(yv) & np.isfinite(mv) & np.isfinite(sv) & (sv > 1e-12)
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool).reshape(-1)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {"crps_gaussian_exact": None, "n_obs": 0}
    z = (yv[ok] - mv[ok]) / sv[ok]
    phi = INV_SQRT_2PI * np.exp(-0.5 * z * z)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / SQRT_2))
    crps = sv[ok] * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)
    return {
        "crps_gaussian_exact": float(np.mean(crps)),
        "n_obs": n_ok,
        "crps_mode": "gaussian_exact_legacy_bridge",
    }


def pava_isotonic_nondecreasing_1d(vals: np.ndarray) -> np.ndarray:
    """Exact `O(K)` Pool-Adjacent-Violators non-decreasing projection in FP64 (`K = 9`)."""
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    k = int(arr.size)
    if k <= 1:
        return arr.copy()
    # Stack of [block_sum, block_count, start_idx, end_idx]
    sums: list[float] = []
    cnts: list[int] = []
    for x in arr.tolist():
        sums.append(float(x))
        cnts.append(1)
        while len(sums) >= 2 and (sums[-2] / cnts[-2]) > (sums[-1] / cnts[-1]):
            s_last = sums.pop()
            c_last = cnts.pop()
            sums[-1] += s_last
            cnts[-1] += c_last
    out = np.empty((k,), dtype=np.float64)
    pos = 0
    for s_b, c_b in zip(sums, cnts, strict=True):
        mean_b = s_b / float(c_b)
        out[pos : pos + c_b] = mean_b
        pos += c_b
    return out


def pava_project_quantiles_2d(q_mat: np.ndarray) -> np.ndarray:
    """Row-wise monotone `O(N * K)` PAVA projection (`P1-08`: skips already-monotone rows!)."""
    q = np.asarray(q_mat, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"Expected 2D quantile matrix, got {q.shape}")
    out = q.copy()
    if int(q.shape[1]) > 1 and int(q.shape[0]) > 0:
        crossed = np.any(q[:, 1:] < q[:, :-1], axis=1)
        for i in np.flatnonzero(crossed).tolist():
            out[i] = pava_isotonic_nondecreasing_1d(q[i])
    return out


def _eval_warp_statistical_gate_fp64(
    yv: np.ndarray,
    q_before: np.ndarray,
    q_after: np.ndarray,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate strict CRPS / Q50-MAE / Q50-coverage admission gate on one cohort slice."""
    ok = (
        np.isfinite(yv)
        & np.all(np.isfinite(q_before), axis=1)
        & np.all(np.isfinite(q_after), axis=1)
    )
    n_ok = int(np.sum(ok))
    if n_ok < 5:
        return False, {"reason": "T58_NEON_01_INSUFFICIENT_CAL_OBS", "n_valid_cal": n_ok}
    c0 = compute_crps_issued_9q_fp64(yv[ok], q_before[ok])["crps_issued"]
    c1 = compute_crps_issued_9q_fp64(yv[ok], q_after[ok])["crps_issued"]
    mae0 = float(np.mean(np.abs(yv[ok] - q_before[ok, 4])))
    mae1 = float(np.mean(np.abs(yv[ok] - q_after[ok, 4])))
    cov0 = abs(float(np.mean(yv[ok] < q_before[ok, 4])) - 0.50)
    cov1 = abs(float(np.mean(yv[ok] < q_after[ok, 4])) - 0.50)
    diag = {
        "n_valid_cal": n_ok,
        "crps_before": c0,
        "crps_after": c1,
        "q50_mae_before": mae0,
        "q50_mae_after": mae1,
        "q50_cov_err_before": cov0,
        "q50_cov_err_after": cov1,
    }
    if c0 is None or c1 is None or c1 > c0 + 1e-12 or mae1 > mae0 + 1e-12 or cov1 > cov0 + 1e-12:
        diag["reason"] = "T58_NEON_01_MEDIAN_INVERSION_OR_CRPS_REGRESSION"
        return False, diag
    diag["reason"] = "ADMITTED"
    return True, diag


def apply_guarded_two_slope_warp_fp64(
    q_base_9: np.ndarray,
    mu_a: np.ndarray,
    *,
    a_slope: float,
    b_slope: float,
    cal_y: np.ndarray | None = None,
    is_core: np.ndarray | None = None,
    admitted_core: bool | None = None,
    admitted_tail: bool | None = None,
    support_floor: float = -1.0,
    enabled: bool = True,
) -> dict[str, Any]:
    """Mean-preserving Two-Slope `Q'(u)` strictly gated against `T58-NEON-01` & `SEAL-04`!

    - Per-row `SEAL-04` support guard (`AUD3-P0-06`): checks BOTH `Q'(0.01)` AND continuous
      extrapolated `Q'(0)` >= `support_floor` AND finiteness per row, falling back ONLY breaching
      rows individually (`0`-byte Tail->Core contamination!). Returns `admitted=False` if ALL
      rows breach support floor or fail finiteness.
    - Cohort-isolated statistical gate (`T03-R02` `SEAL-04`): when `is_core` is provided, Core
      and Tail admission decisions (`cal_y` or frozen `admitted_core`/`admitted_tail`) are
      evaluated and applied strictly independently (`0-byte` Tail->Core isolation!).
    - When `cal_y` is given, requires `>= 5` valid obs and strict non-regression on `crps_issued`,
      `Q50 MAE`, and `|Q50 cov - 0.50|` (`1e-12` tol, zero `+0.02` slack!).
    """
    q0 = np.asarray(q_base_9, dtype=np.float64)
    mu = np.asarray(mu_a, dtype=np.float64).reshape(-1, 1)
    if not enabled:
        return {"quantiles_9": q0, "admitted": False, "reason": "disabled_0ulp"}
    a_s = float(a_slope)
    b_s = float(b_slope)
    if not (math.isfinite(a_s) and math.isfinite(b_s) and a_s > 0.0 and b_s > 0.0):
        raise ValueError(f"Slopes must be finite > 0: a={a_s}, b={b_s}")

    n_rows = int(q0.shape[0])
    if n_rows == 0:
        return {"quantiles_9": q0, "admitted": False, "reason": "empty_input"}

    core_m: np.ndarray | None = None
    if is_core is not None:
        raw_ic = np.asarray(is_core)
        if raw_ic.dtype != np.bool_:
            raise TypeError(f"WARP_IS_CORE_DTYPE_ERROR: expected bool, got {raw_ic.dtype}")
        core_m = raw_ic.reshape(-1)
        if core_m.size != n_rows:
            raise ValueError(f"WARP_IS_CORE_SHAPE_MISMATCH: {core_m.size} != {n_rows}")

    row_fin = np.all(np.isfinite(q0), axis=1) & np.isfinite(mu[:, 0])
    q0_safe = np.where(row_fin[:, None], q0, 0.0)
    mu_safe = np.where(row_fin[:, None], mu, 0.0)
    z = q0_safe - mu_safe
    z_neg = np.minimum(z, 0.0)
    z_pos = np.maximum(z, 0.0)
    # Exact piecewise-linear continuous mean preservation: int_0^1 Q'(u) du == int_0^1 Q_0(u) du!
    w_pl = compute_piecewise_linear_mean_weights_fp64(QUANTILE_LEVELS_9)[None, :]
    mean_z_neg = np.sum(w_pl * z_neg, axis=1, keepdims=True)
    mean_z_pos = np.sum(w_pl * z_pos, axis=1, keepdims=True)
    shift = (a_s - 1.0) * mean_z_neg + (b_s - 1.0) * mean_z_pos
    q_warp = pava_project_quantiles_2d(mu_safe + a_s * z_neg + b_s * z_pos - shift)
    # Restore exact continuous mean if PAVA moved any crossing knot (constant shift preserves mono!)
    q0_mean = np.sum(w_pl * q0_safe, axis=1, keepdims=True)
    qw_mean = np.sum(w_pl * q_warp, axis=1, keepdims=True)
    q_warp = q_warp + (q0_mean - qw_mean)

    # Check BOTH `Q'(0.01)` AND continuous extrapolated `Q'(0)` per row (`AUD3-P0-06`)!
    _, q_ext = _build_piecewise_linear_ext_knots_fp64(q_warp, QUANTILE_LEVELS_9)
    q_at_0 = q_ext[:, 0]
    floor_v = float(support_floor)
    row_ok = (
        row_fin
        & np.all(np.isfinite(q_warp), axis=1)
        & (q_warp[:, 0] >= floor_v)
        & (q_at_0 >= floor_v)
    )
    if not np.any(row_ok):
        return {
            "quantiles_9": q0,
            "admitted": False,
            "admitted_core": False if core_m is not None else None,
            "admitted_tail": False if core_m is not None else None,
            "reason": "T58_NEON_01_SUPPORT_FLOOR_BREACH",
            "n_rows_fallback": n_rows,
        }
    q_row = np.where(row_ok[:, None], q_warp, q0)

    # `T03-R02` (`SEAL-04`): strictly cohort-isolated admission when `is_core` is supplied!
    if core_m is not None:
        tail_m = ~core_m
        if cal_y is not None:
            yv = np.asarray(cal_y, dtype=np.float64).reshape(-1)
            if yv.size != n_rows:
                raise ValueError(f"WARP_CAL_Y_SHAPE_MISMATCH: {yv.size} != {n_rows}")
            if np.any(core_m & row_ok):
                admit_c, diag_c = _eval_warp_statistical_gate_fp64(
                    yv[core_m], q0[core_m], q_row[core_m]
                )
            else:
                admit_c, diag_c = False, {"reason": "NO_CORE_SUPPORT_ROWS"}
            if np.any(tail_m & row_ok):
                admit_t, diag_t = _eval_warp_statistical_gate_fp64(
                    yv[tail_m], q0[tail_m], q_row[tail_m]
                )
            else:
                admit_t, diag_t = False, {"reason": "NO_TAIL_SUPPORT_ROWS"}
        else:
            admit_c = bool(True if admitted_core is None else admitted_core) and bool(
                np.any(core_m & row_ok)
            )
            admit_t = bool(True if admitted_tail is None else admitted_tail) and bool(
                np.any(tail_m & row_ok)
            )
            diag_c = {"reason": "FROZEN_CORE_ADMITTED" if admit_c else "FROZEN_CORE_REJECTED"}
            diag_t = {"reason": "FROZEN_TAIL_ADMITTED" if admit_t else "FROZEN_TAIL_REJECTED"}
        row_admit = row_ok & np.where(core_m, admit_c, admit_t)
        q_out = np.where(row_admit[:, None], q_warp, q0)
        any_admit = bool(admit_c or admit_t)
        return {
            "quantiles_9": q_out,
            "admitted": any_admit,
            "admitted_core": bool(admit_c),
            "admitted_tail": bool(admit_t),
            "core_guard": diag_c,
            "tail_guard": diag_t,
            "reason": "ADMITTED" if any_admit else "T58_NEON_01_COHORT_GUARD_REJECTED",
            "n_rows_fallback": int(np.sum(~row_admit)),
        }

    q_out = q_row
    n_fb = int(np.sum(~row_ok))
    if cal_y is not None:
        yv = np.asarray(cal_y, dtype=np.float64).reshape(-1)
        if yv.size != n_rows:
            raise ValueError(f"WARP_CAL_Y_SHAPE_MISMATCH: {yv.size} != {n_rows}")
        admit_g, diag_g = _eval_warp_statistical_gate_fp64(yv, q0, q_out)
        if not admit_g:
            return {"quantiles_9": q0, "admitted": False, **diag_g}
    elif admitted_core is not None and not bool(admitted_core):
        return {
            "quantiles_9": q0,
            "admitted": False,
            "reason": "FROZEN_GUARD_REJECTED",
            "n_rows_fallback": n_rows,
        }

    return {
        "quantiles_9": q_out,
        "admitted": True,
        "reason": "ADMITTED",
        "n_rows_fallback": n_fb,
    }


def fit_cohort_two_slope_warp_guards_fp64(
    q_cal_9: np.ndarray,
    mu_cal: np.ndarray,
    cal_y: np.ndarray,
    *,
    is_core: np.ndarray,
    a_slope: float,
    b_slope: float,
    support_floor: float = -1.0,
    enabled: bool = True,
) -> dict[str, Any]:
    """Fit frozen Core & Tail two-slope warp guards independently on `cal_stage2` (`T03-R02`)."""
    res = apply_guarded_two_slope_warp_fp64(
        q_cal_9,
        mu_cal,
        a_slope=a_slope,
        b_slope=b_slope,
        cal_y=cal_y,
        is_core=is_core,
        support_floor=support_floor,
        enabled=enabled,
    )
    return {
        "admitted_core": bool(res.get("admitted_core", False)),
        "admitted_tail": bool(res.get("admitted_tail", False)),
        "core_guard": res.get("core_guard", {}),
        "tail_guard": res.get("tail_guard", {}),
        "enabled": bool(enabled),
    }


@dataclass
class _PendingConformalRecord:
    origin_day: int
    mat_day: int
    origin_session_idx: int
    mat_session_idx: int
    asset_ids: np.ndarray
    is_core: np.ndarray
    group_ids: np.ndarray  # [N] int64 in [0, n_groups)
    q_issued: np.ndarray  # [N, 9] FP64
    scale_eff: np.ndarray  # [N] FP64
    weights: np.ndarray  # [N] FP64


class OnlineLag2QuantileConformalV2:
    """Asymmetric lag-2 online 9-quantile conformal + PAVA with `SEAL-04` isolation (`T3-AUD-05`).

    Implements Team #3 `§5.12`'s exact delayed-feedback `O(T^{-1/2})` PAVA tracker while resolving
    `T3-AUD-05`'s `SEAL-04` conflict:
      - `B_core` (`[G, 9]`) is updated STRICTLY by `is_core == True` stocks (`sum_{Core} w = 1`).
      - `Delta_B_tail` (`[G, 9]`) is updated STRICTLY by `is_core == False` (`sum_{Tail} w = 1`)
        and reads `B_core` ONLY as a read-only prior -> expanding `Core` to `Top-256`/`15,000`
        changes `Core`'s issued quantiles by **literal `0` bytes (`SEAL-04` bit-exact!)**!
      - Enforces strict `mat_day <= cur_day` AND trading-session lag `>= 2` (`W3C-REL-04`),
        non-monotonic day rejection, causal `s_floor`, `raw_gap > 30` flush, and exact
        piecewise-linear `mean_shift_cal = int_0^1 Q_issued(u) du - mu_A`!
    """

    def __init__(
        self,
        *,
        n_groups: int = 32,
        eta: float = 0.05,
        b_clip: float = 4.0,
        s_floor: float = 1e-4,
        min_maturity_lag_days: int = 2,
        min_maturity_lag_sessions: int = 2,
        gap_reset_days: int = 30,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
        enabled: bool = True,
    ) -> None:
        if int(min_maturity_lag_days) < 2:
            raise ValueError(
                f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_days={min_maturity_lag_days} < 2"
            )
        if int(min_maturity_lag_sessions) < 2:
            raise ValueError(
                f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_sessions={min_maturity_lag_sessions} < 2"
            )
        cap = int(max_allowed_day)
        if cap >= MODE_B_EPOCH_DAY or cap > DEV_END_EPOCH_DAY:
            raise SealViolationError(
                f"INVALID_DISCOVERY_CAP: max_allowed_day={cap} > DEV_END={DEV_END_EPOCH_DAY}"
            )
        self.n_groups = max(1, int(n_groups))
        self.eta = float(eta)
        self.b_clip = max(float(b_clip), 0.1)
        self.s_floor = max(float(s_floor), 1e-6)
        self.min_maturity_lag_days = int(min_maturity_lag_days)
        self.min_maturity_lag_sessions = int(min_maturity_lag_sessions)
        self.gap_reset_days = max(1, int(gap_reset_days))
        self.max_allowed_day = cap
        self.enabled = bool(enabled)

        self.b_core = np.zeros((self.n_groups, 9), dtype=np.float64)
        self.delta_b_tail = np.zeros((self.n_groups, 9), dtype=np.float64)
        self._ring: deque[_PendingConformalRecord] = deque()
        self._seen_origin_days: set[int] = set()
        self._last_day: int | None = None
        self._session_idx: int = -1
        self._w_pl = compute_piecewise_linear_mean_weights_fp64(QUANTILE_LEVELS_9)
        self.cum_clip_residual_frob: float = 0.0
        self.n_updates_core: int = 0
        self.n_updates_tail: int = 0
        self.n_registered: int = 0
        self.n_updated: int = 0
        self.n_final_missing: int = 0
        self.n_flushed: int = 0

    def reset_ring_on_gap(self) -> int:
        """Flush pending ring AND zero calibration offsets for strict cross-era isolation."""
        n = len(self._ring)
        self._ring.clear()
        self._seen_origin_days.clear()
        self.b_core.fill(0.0)
        self.delta_b_tail.fill(0.0)
        self.n_flushed += n
        return n

    def _advance_day(
        self,
        d: int,
        *,
        is_segment_start: bool,
        explicit_session_idx: int | None = None,
    ) -> bool:
        if self._last_day is not None and d < self._last_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_CONFORMAL_DAY: cur_day={d} < last_day={self._last_day}"
            )
        gap = bool(
            is_segment_start
            or (self._last_day is not None and (d - self._last_day) > self.gap_reset_days)
        )
        if gap:
            self.reset_ring_on_gap()
        if explicit_session_idx is not None:
            s_i = int(explicit_session_idx)
            if not gap and self._session_idx >= 0 and s_i < self._session_idx:
                raise CausalityViolationError(
                    f"NON_MONOTONIC_CONFORMAL_SESSION_IDX: {s_i} < {self._session_idx}"
                )
            self._session_idx = s_i
        elif self._last_day is None or d > self._last_day:
            self._session_idx += 1
        self._last_day = d
        return gap

    def _effective_offsets(self, group_ids: np.ndarray, is_core: np.ndarray) -> np.ndarray:
        g = np.asarray(group_ids, dtype=np.int64).reshape(-1)
        if g.size > 0 and (int(np.min(g)) < 0 or int(np.max(g)) >= self.n_groups):
            raise ValueError(
                f"GROUP_ID_OUT_OF_RANGE: expected [0, {self.n_groups - 1}], "
                f"got [{int(np.min(g))}, {int(np.max(g))}]"
            )
        c = np.asarray(is_core, dtype=bool).reshape(-1)
        b_c = self.b_core[g]  # [N, 9]
        b_t = b_c + self.delta_b_tail[g]  # read-only prior from Core + Tail residual!
        return np.where(c[:, None], b_c, b_t)

    def issue_and_register(
        self,
        *,
        cur_day: int,
        mat_day: int,
        q_base_9: np.ndarray,
        mu_a: np.ndarray,
        scale_s: np.ndarray,
        asset_ids: np.ndarray,
        is_core: np.ndarray,
        group_ids: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        origin_session_idx: int | None = None,
        mat_session_idx: int | None = None,
        is_segment_start: bool = False,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        """Issue causal calibrated 9-quantiles (PAVA-monotone) and enqueue for matured feedback."""
        req_cap = int(max_allowed_day)
        if req_cap >= MODE_B_EPOCH_DAY or req_cap > DEV_END_EPOCH_DAY:
            raise SealViolationError(
                f"INVALID_DISCOVERY_CAP: max_allowed_day={req_cap} > DEV_END={DEV_END_EPOCH_DAY}"
            )
        eff_cap = min(req_cap, self.max_allowed_day)
        d = assert_discovery_day_sealed(
            cur_day, label="OnlineLag2QuantileConformalV2.issue", max_allowed_day=eff_cap
        )
        m_d = int(mat_day)
        if m_d >= MODE_B_EPOCH_DAY:
            raise SealViolationError(f"MODE_B_MAT_DAY_VIOLATION: mat_day={m_d}")
        if RESERVE_START_DAY <= m_d <= RESERVE_END_DAY:
            raise SealViolationError(f"RESERVE_MAT_DAY_VIOLATION: mat_day={m_d}")
        if (m_d - d) < self.min_maturity_lag_days:
            raise CausalityViolationError(
                f"CONFORMAL_LAG_VIOLATION: mat_day={m_d} - cur_day={d} < "
                f"{self.min_maturity_lag_days}"
            )
        if mat_session_idx is not None:
            o_s_chk = (
                int(origin_session_idx)
                if origin_session_idx is not None
                else (
                    self._session_idx
                    if (self._last_day == d and self._session_idx >= 0)
                    else self._session_idx + 1
                )
            )
            if (int(mat_session_idx) - o_s_chk) < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"CONFORMAL_SESSION_LAG_VIOLATION: mat_session_idx={mat_session_idx} - "
                    f"origin_session_idx={o_s_chk} < {self.min_maturity_lag_sessions}"
                )
        elif _is_weekday_epoch(d) and _is_weekday_epoch(m_d):
            wd_lag = _count_weekdays_between(d, m_d)
            if wd_lag < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"CONFORMAL_WEEKEND_LAG_VIOLATION: cur_day={d} -> mat_day={m_d} has only "
                    f"{wd_lag} trading weekday(s) < {self.min_maturity_lag_sessions}"
                )
        q0 = np.asarray(q_base_9, dtype=np.float64)
        mu = np.asarray(mu_a, dtype=np.float64).reshape(-1)
        n = int(q0.shape[0])
        if not self.enabled or n == 0:
            return {
                "quantiles_9": q0,
                "mean_shift_cal": 0.0,
                "enabled": False,
                "registered": False,
                "tail_unmatured_skipped": False,
            }

        raw_core = np.asarray(
            is_core.detach().cpu().numpy()
            if (hasattr(is_core, "detach") and callable(is_core.detach))
            else is_core
        )
        if raw_core.dtype != np.bool_:
            raise TypeError(
                f"CONFORMAL_IS_CORE_DTYPE_ERROR: expected bool array, got {raw_core.dtype}"
            )
        if raw_core.shape != (n,):
            raise ValueError(
                f"CONFORMAL_IS_CORE_SHAPE_MISMATCH: expected ({n},), got {raw_core.shape}"
            )
        core_m = raw_core

        aids = np.asarray(asset_ids, dtype=np.int64).reshape(n)
        if np.unique(aids).size != aids.size:
            raise ValueError(f"DUPLICATE_ASSET_IDS in OnlineLag2QuantileConformalV2 at day={d}")
        if group_ids is not None:
            g_ids = np.asarray(group_ids, dtype=np.int64).reshape(n)
            if int(np.min(g_ids)) < 0 or int(np.max(g_ids)) >= self.n_groups:
                raise ValueError(
                    f"GROUP_ID_OUT_OF_RANGE: expected [0, {self.n_groups - 1}], "
                    f"got [{int(np.min(g_ids))}, {int(np.max(g_ids))}]"
                )
        else:
            g_ids = np.zeros((n,), dtype=np.int64)
        s_arr = np.asarray(scale_s, dtype=np.float64).reshape(n)
        s_eff = np.maximum(
            np.where(np.isfinite(s_arr) & (s_arr > 0.0), s_arr, self.s_floor), self.s_floor
        )
        w_arr = (
            np.asarray(weights, dtype=np.float64).reshape(n)
            if weights is not None
            else np.ones((n,), dtype=np.float64)
        )
        if m_d <= eff_cap:
            if d in self._seen_origin_days:
                raise CausalityViolationError(f"DUPLICATE_CONFORMAL_ORIGIN_DAY: origin_day={d}")
            if self._ring and m_d < self._ring[-1].mat_day:
                tail_mat = self._ring[-1].mat_day
                raise CausalityViolationError(
                    f"NON_MONOTONIC_CONFORMAL_MAT_DAY: mat_day={m_d} < tail={tail_mat}"
                )

        self._advance_day(
            d, is_segment_start=is_segment_start, explicit_session_idx=origin_session_idx
        )
        o_s_eff = self._session_idx
        m_s_eff = (
            int(mat_session_idx)
            if mat_session_idx is not None
            else (o_s_eff + self.min_maturity_lag_sessions)
        )

        # Cohort-isolated offsets: `Core` uses `B_core`; `Tail` uses `B_core + Delta_B_tail`.
        b_eff = self._effective_offsets(g_ids, core_m)
        q_tilde = q0 + s_eff[:, None] * b_eff
        q_issued = pava_project_quantiles_2d(q_tilde)

        q_fin = np.all(np.isfinite(q_issued), axis=1) & np.isfinite(mu)
        mean_shift = (
            float(np.mean((q_issued[q_fin] @ self._w_pl) - mu[q_fin])) if np.any(q_fin) else 0.0
        )

        # Split-tail guard (`#753` `AUD3-P0-01`): issue causal `q_issued`, skip ring registration!
        if m_d > eff_cap:
            return {
                "quantiles_9": q_issued,
                "mean_shift_cal": mean_shift,
                "cum_clip_residual_frob": self.cum_clip_residual_frob,
                "enabled": True,
                "registered": False,
                "tail_unmatured_skipped": True,
            }

        self._ring.append(
            _PendingConformalRecord(
                origin_day=d,
                mat_day=m_d,
                origin_session_idx=o_s_eff,
                mat_session_idx=m_s_eff,
                asset_ids=aids.copy(),
                is_core=core_m.copy(),
                group_ids=g_ids.copy(),
                q_issued=q_issued.copy(),
                scale_eff=s_eff.copy(),
                weights=w_arr.copy(),
            )
        )
        self._seen_origin_days.add(d)
        self.n_registered += 1
        return {
            "quantiles_9": q_issued,
            "mean_shift_cal": mean_shift,
            "cum_clip_residual_frob": self.cum_clip_residual_frob,
            "enabled": True,
            "registered": True,
            "tail_unmatured_skipped": False,
        }

    def update_matured(
        self,
        *,
        cur_day: int,
        realized_by_origin_day: Mapping[int, tuple[np.ndarray, np.ndarray]],
        cur_session_idx: int | None = None,
        feedback_finalized_through: int | None = None,
        is_segment_start: bool = False,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        """Pop matured records (`mat_day <= cur_day` & session lag `>= 2`) safely!"""
        req_cap = int(max_allowed_day)
        if req_cap >= MODE_B_EPOCH_DAY or req_cap > DEV_END_EPOCH_DAY:
            raise SealViolationError(
                f"INVALID_DISCOVERY_CAP: max_allowed_day={req_cap} > DEV_END={DEV_END_EPOCH_DAY}"
            )
        eff_cap = min(req_cap, self.max_allowed_day)
        d = assert_discovery_day_sealed(
            cur_day, label="OnlineLag2QuantileConformalV2.update", max_allowed_day=eff_cap
        )
        if not self.enabled:
            return {
                "n_matured_popped": 0,
                "n_registered": self.n_registered,
                "n_updated": self.n_updated,
                "n_final_missing": self.n_final_missing,
                "n_flushed": self.n_flushed,
                "n_pending": len(self._ring),
                "cum_clip_residual_frob": 0.0,
            }
        if self._advance_day(
            d, is_segment_start=is_segment_start, explicit_session_idx=cur_session_idx
        ):
            return {
                "n_matured_popped": 0,
                "n_registered": self.n_registered,
                "n_updated": self.n_updated,
                "n_final_missing": self.n_final_missing,
                "n_flushed": self.n_flushed,
                "n_pending": len(self._ring),
                "cum_clip_residual_frob": self.cum_clip_residual_frob,
            }

        taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)[None, :]
        n_popped = 0
        fin_through = (
            int(feedback_finalized_through) if feedback_finalized_through is not None else None
        )
        while self._ring and self._ring[0].mat_day <= d:
            if self._session_idx < self._ring[0].mat_session_idx:
                break
            # `AUD3-P0-06` + `T03-R03`: peek BEFORE popping; retire only on explicit final-missing
            # (`feedback_finalized_through >= rec.mat_day`) or AFTER full payload validation!
            rec = self._ring[0]
            hit = realized_by_origin_day.get(rec.origin_day)
            if hit is None:
                if fin_through is not None and fin_through >= rec.mat_day:
                    self._ring.popleft()
                    self.n_final_missing += 1
                    n_popped += 1
                    continue
                break
            y_aids_raw, y_vals_raw = hit
            ya = np.asarray(y_aids_raw, dtype=np.int64).reshape(-1)
            yv = np.asarray(y_vals_raw, dtype=np.float64).reshape(-1)
            if ya.size != yv.size:
                raise ValueError(f"REALIZED_ALIGNMENT_MISMATCH: {ya.size} != {yv.size}")
            if np.unique(ya).size != ya.size:
                raise ValueError(f"DUPLICATE_REALIZED_ASSET_IDS at origin_day={rec.origin_day}")
            self._ring.popleft()
            n_popped += 1
            n = rec.asset_ids.size
            y_aligned = np.full((n,), np.nan, dtype=np.float64)
            if ya.size > 0 and n > 0:
                ord_y = np.argsort(ya, kind="mergesort")
                ya_s = ya[ord_y]
                yv_s = yv[ord_y]
                pos = np.searchsorted(ya_s, rec.asset_ids)
                in_b = pos < ya_s.size
                matched = np.zeros((n,), dtype=bool)
                matched[in_b] = ya_s[pos[in_b]] == rec.asset_ids[in_b]
                y_aligned[matched] = yv_s[pos[matched]]
            ok = (
                np.isfinite(y_aligned)
                & np.isfinite(rec.weights)
                & (rec.weights > 0.0)
                & np.all(np.isfinite(rec.q_issued), axis=1)
            )
            if not np.any(ok):
                self.n_final_missing += 1
                continue
            self.n_updated += 1

            # Pinball subgradient `u_{i,k} = 1{Y < Q_k} - tau_k` -> `B <- B - eta * u`
            # (when empirical breach `1{Y < Q_k} > tau_k`, `u > 0`, so `B` decreases -> lowers Q!)
            u_grad = (y_aligned[:, None] < rec.q_issued).astype(np.float64) - taus

            # 1) STRICTLY ISOLATED `Core` update (`SEAL-04`: `Mid/Tail` NEVER touches `B_core`!)
            m_core = ok & rec.is_core
            if np.any(m_core):
                wc = rec.weights[m_core]
                wc = wc / float(np.sum(wc))
                g_c = rec.group_ids[m_core]
                u_c = u_grad[m_core]
                grad_c = np.zeros_like(self.b_core)
                np.add.at(grad_c, g_c, wc[:, None] * u_c)
                b_raw = self.b_core - self.eta * grad_c
                b_clipped = np.clip(b_raw, -self.b_clip, self.b_clip)
                self.cum_clip_residual_frob += float(np.linalg.norm(b_clipped - b_raw))
                self.b_core = b_clipped
                self.n_updates_core += 1

            # 2) STRICTLY ISOLATED `Tail` residual update (never writes to `B_core`!)
            m_tail = ok & (~rec.is_core)
            if np.any(m_tail):
                wt = rec.weights[m_tail]
                wt = wt / float(np.sum(wt))
                g_t = rec.group_ids[m_tail]
                u_t = u_grad[m_tail]
                grad_t = np.zeros_like(self.delta_b_tail)
                np.add.at(grad_t, g_t, wt[:, None] * u_t)
                bt_raw = self.delta_b_tail - self.eta * grad_t
                bt_clipped = np.clip(bt_raw, -self.b_clip, self.b_clip)
                self.cum_clip_residual_frob += float(np.linalg.norm(bt_clipped - bt_raw))
                self.delta_b_tail = bt_clipped
                self.n_updates_tail += 1

        return {
            "n_matured_popped": n_popped,
            "n_registered": self.n_registered,
            "n_updated": self.n_updated,
            "n_final_missing": self.n_final_missing,
            "n_flushed": self.n_flushed,
            "n_pending": len(self._ring),
            "n_updates_core": self.n_updates_core,
            "n_updates_tail": self.n_updates_tail,
            "cum_clip_residual_frob": self.cum_clip_residual_frob,
        }


def compute_fissler_ziegel_fz0_fp64(
    y: np.ndarray,
    var_alpha: np.ndarray,
    es_alpha: np.ndarray,
    *,
    alpha: float = 0.05,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Patton–Ziegel–Chen (2019) strictly consistent joint `(VaR_alpha, ES_alpha)` `FZ0` score.

    Uses standard return sign convention (`es_alpha < 0`, breach = `y <= var_alpha`), plus
    Acerbi–Székely (2014) `Z_2` expected-shortfall backtest statistic (`E[Z_2] = 0` under truth!).
    """
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    vv = np.asarray(var_alpha, dtype=np.float64).reshape(-1)
    ev = np.asarray(es_alpha, dtype=np.float64).reshape(-1)
    al = float(alpha)
    if not (0.0 < al < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    fin_mask = np.isfinite(yv) & np.isfinite(vv) & np.isfinite(ev)
    if valid_mask is not None:
        fin_mask = fin_mask & np.asarray(valid_mask, dtype=bool).reshape(-1)
    n_non_neg_es = int(np.sum(fin_mask & (ev >= -1e-6)))
    neg_es_mask = fin_mask & (ev < -1e-6)
    es_gt_var_mask = neg_es_mask & (ev > vv + 1e-12)
    n_es_gt_var = int(np.sum(es_gt_var_mask))
    # `P1-10`: exclude incoherent `ES > VaR` pairs from certified FZ0/Z2 scoring!
    ok = neg_es_mask & (~es_gt_var_mask)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {
            "fz0_mean": None,
            "acerbi_szekely_z2": None,
            "var_breach_rate": None,
            "n_obs": 0,
            "n_non_negative_es_dropped": n_non_neg_es,
            "n_es_gt_var": n_es_gt_var,
        }
    yo, vo, eo = yv[ok], vv[ok], ev[ok]
    hit = (yo <= vo).astype(np.float64)
    # Exact FZ0 loss (lower is better; strictly minimized at true `(VaR_alpha, ES_alpha)`)
    fz0 = -(1.0 / (al * eo)) * hit * (vo - yo) + (vo / eo) + np.log(-eo) - 1.0
    # Acerbi–Székely (2014) Eq. (7) Z_2: E[Z_2] = 0 under truth; Z_2 < 0 when ES is underestimated!
    z2 = float(1.0 - np.mean((yo * hit) / (al * eo)))
    return {
        "fz0_mean": float(np.mean(fz0)),
        "acerbi_szekely_z2": z2,
        "var_breach_rate": float(np.mean(hit)),
        "target_alpha": al,
        "n_obs": n_ok,
        "n_non_negative_es_dropped": n_non_neg_es,
        "n_es_gt_var": n_es_gt_var,
    }


def _sort_and_tie_average_losses_fp64(scores: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Sort losses by ascending score and average within exact score ties (`W3C-REL-08`)."""
    order = np.argsort(scores, kind="mergesort")
    u_s = scores[order]
    l_s = losses[order]
    _, idx_start, counts = np.unique(u_s, return_index=True, return_counts=True)
    if int(idx_start.size) == int(u_s.size):
        return l_s
    group_means = np.add.reduceat(l_s, idx_start) / counts.astype(np.float64)
    return np.repeat(group_means, counts)


def evaluate_selective_prediction_aurc_v2(
    proper_losses: np.ndarray,
    epistemic_uncertainty: np.ndarray,
    *,
    aleatoric_vol: np.ndarray | None = None,
    coverage_grid: Sequence[float] = (0.10, 0.20, 0.30, 0.50, 0.75, 0.80, 1.00),
    monotonicity_checkpoints: tuple[float, ...] = (0.30, 0.50, 0.80, 1.00),
    min_coverage_floor: float = 0.10,
    n_vol_strata: int = 5,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Proper-loss-scoped `AURC / E-AURC / AUGRC` with anti-cheating & vol-conditioned control.

    Enforces `T3-AUD-04`, `#683`, and `#691 §27.3`:
      - Strictly scoped to proper losses (`MSE_std`, `CRPS_std`, `Brier_FP`, NOT `RankIC`!).
      - Anti-cheating locks: forbids empty/sub-floor coverage, requires full-coverage (`c=1.0`)
        headline risk, and benchmarks against a **volatility-conditioned negative control**
        (ranking within volatility quintiles to prove epistemic skill isn't mere aleatoric vol!).
    """
    loss = np.asarray(proper_losses, dtype=np.float64).reshape(-1)
    unc = np.asarray(epistemic_uncertainty, dtype=np.float64).reshape(-1)
    if loss.size != unc.size:
        raise ValueError(f"AURC length mismatch: loss={loss.size} != unc={unc.size}")
    if aleatoric_vol is not None:
        vol_all = np.asarray(aleatoric_vol, dtype=np.float64).reshape(-1)
        if vol_all.size != loss.size:
            raise ValueError(f"AURC vol length mismatch: {vol_all.size} != {loss.size}")
    else:
        vol_all = None
    if valid_mask is not None:
        eligible = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if eligible.size != loss.size:
            raise ValueError(f"AURC valid_mask length mismatch: {eligible.size} != {loss.size}")
    else:
        eligible = np.ones(loss.shape, dtype=bool)

    # `AUD3-P0-11`: fail closed on ANY non-finite loss/uncertainty/vol on eligible observations!
    if np.any(eligible & (~np.isfinite(unc))):
        raise ValueError("MISSING_UNCERTAINTY_ON_ELIGIBLE_ASSET: NaN/Inf uncertainty forbidden")
    if np.any(eligible & (~np.isfinite(loss))):
        raise ValueError("MISSING_LOSS_ON_ELIGIBLE_ASSET: NaN/Inf proper loss forbidden")
    if vol_all is not None and np.any(eligible & (~np.isfinite(vol_all))):
        raise ValueError("MISSING_VOL_ON_ELIGIBLE_ASSET: NaN/Inf aleatoric_vol forbidden")
    ok = eligible

    n = int(np.sum(ok))
    if n < 10:
        raise ValueError(f"ANTI_CHEAT_INSUFFICIENT_OBS: need >= 10 valid obs, got {n}")
    l_ok = loss[ok]
    u_ok = unc[ok]
    grid = tuple(sorted(float(c) for c in coverage_grid))
    if grid[0] < float(min_coverage_floor) - 1e-12 or abs(grid[-1] - 1.0) > 1e-12:
        raise ValueError(
            f"ANTI_CHEAT_COVERAGE_GRID_VIOLATION: must span [{min_coverage_floor}, 1.0], got {grid}"
        )

    # Sort ascending by epistemic uncertainty with exact tie-group averaging (`W3C-REL-08`!)
    l_epi = _sort_and_tie_average_losses_fp64(u_ok, l_ok)
    order_orc = np.argsort(l_ok, kind="mergesort")
    l_orc = l_ok[order_orc]

    cum_epi = np.cumsum(l_epi)
    cum_orc = np.cumsum(l_orc)
    ks = np.arange(1, n + 1, dtype=np.float64)
    sel_risk_all = cum_epi / ks
    orc_risk_all = cum_orc / ks
    gen_risk_all = cum_epi / float(n)  # generalized risk `c * r(c)` for AUGRC

    aurc = float(np.mean(sel_risk_all))
    aurc_oracle = float(np.mean(orc_risk_all))
    e_aurc = aurc - aurc_oracle
    augrc = float(np.mean(gen_risk_all))
    full_cov_risk = float(np.mean(l_ok))

    curve: dict[str, float] = {}
    for c in grid:
        k_c = max(1, min(n, int(math.ceil(c * n))))
        # `T03-G03`: direct prefix slice mean avoids sequential `cumsum` FP64 drift at `N=15k+`!
        curve[f"{c:.2f}"] = float(np.mean(l_epi[:k_c]))

    # Proper-loss monotonicity deltas `Δ_m = R(c_{m+1}) - R(c_m) > tol` (`AUD3-P0-11` + `T03-G03`!)
    chk_risks = [
        float(np.mean(l_epi[: max(1, min(n, int(math.ceil(c * n))))]))
        for c in monotonicity_checkpoints
    ]
    mono_deltas = [chk_risks[i + 1] - chk_risks[i] for i in range(len(chk_risks) - 1)]
    mono_tol = (
        max(64.0, 4.0 * math.sqrt(float(n)))
        * float(np.finfo(np.float64).eps)
        * max(1.0, abs(full_cov_risk))
    )
    if bool(np.all(u_ok == u_ok[0])):
        strict_monotone = False
    else:
        strict_monotone = bool(len(mono_deltas) > 0 and all(d > mono_tol for d in mono_deltas))

    # Volatility-conditioned negative control (`#696 §4.3`: does epistemic beat pure vol sorting
    # AND improve risk *within* volatility quintiles?)
    vol_ctrl: dict[str, Any] | None = None
    if vol_all is not None:
        v_ok = vol_all[ok]
        l_vol = _sort_and_tie_average_losses_fp64(v_ok, l_ok)
        aurc_vol_only = float(np.mean(np.cumsum(l_vol) / ks))
        # Within-stratum average E-AURC gain over uniform random (full risk in stratum)
        edges = np.quantile(v_ok, np.linspace(0.0, 1.0, int(n_vol_strata) + 1))
        within_gains: list[float] = []
        for s_i in range(int(n_vol_strata)):
            ms = (v_ok >= edges[s_i]) & (
                v_ok <= edges[s_i + 1] if s_i == int(n_vol_strata) - 1 else v_ok < edges[s_i + 1]
            )
            ns = int(np.sum(ms))
            if ns < 5:
                continue
            ls = l_ok[ms]
            us = u_ok[ms]
            if bool(np.all(us == us[0])):
                within_gains.append(0.0)
                continue
            ls_sorted = _sort_and_tie_average_losses_fp64(us, ls)
            aurc_s = float(np.mean(np.cumsum(ls_sorted) / np.arange(1, ns + 1, dtype=np.float64)))
            within_gains.append(float(np.mean(ls)) - aurc_s)
        within_mean = float(np.mean(within_gains)) if within_gains else 0.0
        vol_ctrl = {
            "aurc_vol_only": aurc_vol_only,
            "epistemic_beats_vol_only_aurc": bool(aurc + mono_tol < aurc_vol_only),
            "within_vol_strata_mean_aurc_gain": within_mean,
            "within_vol_strata_positive": bool(within_gains and within_mean > mono_tol),
        }

    return {
        "n_obs": n,
        "full_coverage_risk": full_cov_risk,
        "aurc": aurc,
        "aurc_oracle": aurc_oracle,
        "e_aurc": e_aurc,
        "augrc": augrc,
        "risk_coverage_curve": curve,
        "monotonicity_checkpoints": list(monotonicity_checkpoints),
        "monotonicity_deltas": mono_deltas,
        "strict_proper_loss_monotone": strict_monotone,
        "vol_conditioned_control": vol_ctrl,
    }


# ---------------------------------------------------------------------------
# 5. Decoupled 3-Clock DM-HAC/IM Selector, Dual `DSR`, Embargoed CSCV & `H_O2O`
# ---------------------------------------------------------------------------


def _paired_dm_hac_and_6block_im(
    loss_cand: np.ndarray,
    loss_ref: np.ndarray,
    *,
    n_blocks: int = 6,
) -> dict[str, Any]:
    """Paired Newey–West DM (`max(SE_{L=5}, SE_{L=10})`) + 6-block IM (`t_5`) test."""
    lc = np.asarray(loss_cand, dtype=np.float64).reshape(-1)
    lr = np.asarray(loss_ref, dtype=np.float64).reshape(-1)
    if lc.size != lr.size:
        raise ValueError(f"Paired DM length mismatch: {lc.size} != {lr.size}")
    ok = np.isfinite(lc) & np.isfinite(lr)
    d = lc[ok] - lr[ok]
    t = int(d.size)
    if t < 6:
        raise ValueError(f"Need >= 6 finite paired loss observations for DM/IM test, got {t}")
    mean_d = float(np.mean(d))
    lag5 = min(5, t - 1)
    lag10 = min(10, t - 1)
    lrv_5, _ = _newey_west_bartlett_lrv_fp64(d, max_lag=lag5)
    lrv_10, _ = _newey_west_bartlett_lrv_fp64(d, max_lag=lag10)
    se_hac_l5 = math.sqrt(max(lrv_5, 0.0) / float(t))
    se_hac_l10 = math.sqrt(max(lrv_10, 0.0) / float(t))
    # Astra §3.2 conservative HAC bandwidth: `max(SE_{L=5}, SE_{L=10})`
    se_hac = max(se_hac_l5, se_hac_l10)
    dm_t = (
        mean_d / se_hac
        if se_hac > 1e-18
        else (0.0 if abs(mean_d) < 1e-18 else math.copysign(1e6, mean_d))
    )

    # 6-block Ibragimov–Müller (2010) group-level t-statistic (`df = n_blocks - 1 = 5`)
    nb = min(int(n_blocks), max(2, t // 3))
    blocks = np.array_split(d, nb)
    b_means = np.array([float(np.mean(b)) for b in blocks], dtype=np.float64)
    im_mu = float(np.mean(b_means))
    im_sd = float(np.std(b_means, ddof=1)) if nb > 1 else 0.0
    im_se = im_sd / math.sqrt(float(nb)) if nb > 1 else float("inf")
    im_t = (
        im_mu / im_se
        if im_se > 1e-18
        else (0.0 if abs(im_mu) < 1e-18 else math.copysign(1e6, im_mu))
    )
    return {
        "mean_diff": mean_d,
        "se_hac": se_hac,
        "se_hac_l5": se_hac_l5,
        "se_hac_l10": se_hac_l10,
        "hac_lags_checked": [int(lag5), int(lag10)],
        "dm_t_stat": dm_t,
        "im_t_stat": im_t,
        "im_blocks_improved": int(np.sum(b_means < 0.0)),
        "n_blocks": nb,
        "n_obs": t,
    }


def _select_single_clock_epoch(
    losses_by_epoch: Mapping[int, np.ndarray],
    *,
    expected_len: int | None = None,
    eligible_mask: np.ndarray | None = None,
    z_thresh_dm: float = 1.0,
    im_t_thresh: float = 1.0,
    min_im_blocks: int = 4,
) -> dict[str, Any]:
    """Select earliest epoch NOT significantly beaten on paired DM-HAC + 6-block IM (`#691/#698`).

    Starts from the lowest-mean-loss epoch `e_best`, then scans earlier epochs `e < e_best`:
    an earlier epoch `e` is preferred ONLY if `e_best` fails to beat `e` significantly
    (curing `causal_1se`'s `170.31x` unpaired variance blindness AND `12%` HAC-only FP!).
    `T03-R04`: fails closed on ANY non-finite loss on eligible sessions AND enforces `>= 18`
    common observations so the 6-block IM test NEVER collapses to `< 6` blocks!
    """
    if not losses_by_epoch:
        raise ValueError("losses_by_epoch cannot be empty")
    ordered = sorted(int(e) for e in losses_by_epoch)
    arrays: dict[int, np.ndarray] = {}
    base_len: int | None = expected_len
    for e in ordered:
        arr = np.asarray(losses_by_epoch[e], dtype=np.float64).reshape(-1)
        if base_len is None:
            base_len = int(arr.size)
        elif int(arr.size) != int(base_len):
            raise ValueError(
                f"CAL_DAYS_LENGTH_MISMATCH: epoch {e} loss len={arr.size} != expected={base_len}"
            )
        arrays[e] = arr

    assert_len = int(base_len) if base_len is not None else 0
    if eligible_mask is not None:
        raw_el = np.asarray(eligible_mask)
        if raw_el.dtype != np.bool_:
            raise TypeError(f"ELIGIBLE_MASK_DTYPE_ERROR: expected bool, got {raw_el.dtype}")
        if raw_el.ndim != 1 or int(raw_el.size) != assert_len:
            raise ValueError(
                f"ELIGIBLE_MASK_LENGTH_MISMATCH: shape={raw_el.shape} != ({assert_len},)"
            )
        common_ok = raw_el.copy()
        for e in ordered:
            if np.any(common_ok & (~np.isfinite(arrays[e]))):
                raise ValueError(
                    f"MISSING_ELIGIBLE_CAL_LOSS: epoch={e} has non-finite loss on eligible day(s)"
                )
    else:
        # `T03-R04`: if ANY epoch is finite on day `t`, day `t` is evaluable -> EVERY epoch MUST
        # be finite on day `t` (kills `95%`-NaN epoch admission while allowing common target-empty
        # tape days that are NaN across ALL epochs identically!).
        any_finite = np.logical_or.reduce([np.isfinite(arrays[e]) for e in ordered])
        for e in ordered:
            if np.any(any_finite & (~np.isfinite(arrays[e]))):
                raise ValueError(
                    f"MISSING_ELIGIBLE_CAL_LOSS: epoch={e} missing loss on day(s) where peer "
                    "epoch is finite"
                )
        common_ok = any_finite

    n_common = int(np.sum(common_ok))
    if n_common < 18:
        raise ValueError(
            f"INSUFFICIENT_6BLOCK_SUPPORT: only {n_common} common finite calibration obs (< 18)"
        )
    means = {e: float(np.mean(arrays[e][common_ok])) for e in ordered}
    missing_rates = {str(e): float(1.0 - np.mean(np.isfinite(arrays[e]))) for e in ordered}

    e_best = min(ordered, key=lambda e: (means[e], e))
    l_best = arrays[e_best][common_ok]

    selected = e_best
    comparisons: dict[str, Any] = {}
    for e_cand in ordered:
        if e_cand == e_best:
            continue
        l_cand = arrays[e_cand][common_ok]
        # Test whether `e_best` is significantly lower loss than `e_cand` (`mean_diff < 0`)
        cmp_d = _paired_dm_hac_and_6block_im(l_best, l_cand)
        comparisons[f"best_{e_best}_vs_{e_cand}"] = cmp_d
        best_sig_better = bool(
            cmp_d["dm_t_stat"] <= -float(z_thresh_dm)
            and cmp_d["im_t_stat"] <= -float(im_t_thresh)
            and cmp_d["im_blocks_improved"] >= min(int(min_im_blocks), cmp_d["n_blocks"])
        )
        if e_cand < e_best and not best_sig_better and selected == e_best:
            selected = e_cand

    return {
        "selected_epoch": int(selected),
        "argmin_epoch": int(e_best),
        "n_common_obs": n_common,
        "missing_rate_by_epoch": missing_rates,
        "epoch_means": {str(e): means[e] for e in ordered},
        "paired_comparisons": comparisons,
    }


def select_decoupled_3clock_epochs_causal(
    *,
    cal_days: Sequence[int],
    loss_a_by_epoch: Mapping[int, np.ndarray],
    loss_b_dist_by_epoch: Mapping[int, np.ndarray],
    loss_b_fp_by_epoch: Mapping[int, np.ndarray],
    cal_max_allowed_day: int = 17335,
    eligible_mask: np.ndarray | None = None,
    z_thresh_dm: float = 1.0,
    im_t_thresh: float = 1.0,
    min_im_blocks: int = 4,
) -> dict[str, Any]:
    """Decoupled 3-clock (`epoch_A`, `epoch_B_dist`, `epoch_B_fp`) causal selector (`T2-AUD-06`)."""
    prev_d: int | None = None
    for d in cal_days:
        d_i = assert_discovery_day_sealed(
            int(d),
            label="select_decoupled_3clock_epochs_causal",
            max_allowed_day=cal_max_allowed_day,
        )
        if prev_d is not None and d_i <= prev_d:
            raise CausalityViolationError(f"NON_MONOTONIC_CAL_DAYS: {d_i} <= {prev_d}")
        prev_d = d_i
    n_days = len(cal_days)
    if n_days < 18:
        raise ValueError(
            f"INSUFFICIENT_6BLOCK_SUPPORT: need >= 18 calibration days for 6-block 3-clock "
            f"selector, got {n_days}"
        )
    sel_a = _select_single_clock_epoch(
        loss_a_by_epoch,
        expected_len=n_days,
        eligible_mask=eligible_mask,
        z_thresh_dm=z_thresh_dm,
        im_t_thresh=im_t_thresh,
        min_im_blocks=min_im_blocks,
    )
    sel_bd = _select_single_clock_epoch(
        loss_b_dist_by_epoch,
        expected_len=n_days,
        eligible_mask=eligible_mask,
        z_thresh_dm=z_thresh_dm,
        im_t_thresh=im_t_thresh,
        min_im_blocks=min_im_blocks,
    )
    sel_fp = _select_single_clock_epoch(
        loss_b_fp_by_epoch,
        expected_len=n_days,
        eligible_mask=eligible_mask,
        z_thresh_dm=z_thresh_dm,
        im_t_thresh=im_t_thresh,
        min_im_blocks=min_im_blocks,
    )
    return {
        "epoch_A": sel_a["selected_epoch"],
        "epoch_B_dist": sel_bd["selected_epoch"],
        "epoch_B_fp": sel_fp["selected_epoch"],
        "clock_A": sel_a,
        "clock_B_dist": sel_bd,
        "clock_B_fp": sel_fp,
        "cal_max_day_verified": max(int(d) for d in cal_days),
    }


def _expected_max_sr_bailey(n_trials: float, sr_std: float) -> float:
    """Conservative Bailey–López de Prado `E[max SR]` (`AUD3-P0-09`: `ceil(N)` for `N > 1`)."""
    n_f = float(n_trials)
    if not math.isfinite(n_f) or n_f < 1.0:
        raise ValueError(f"INVALID_EFFECTIVE_TRIAL_COUNT: n_trials={n_trials} must be finite >= 1")
    if n_f == 1.0:
        return 0.0
    # Conservative integer ceiling (`>= 2`): prevents negative `g(N)` on fractional `N in (1, 1.3)`!
    n_used = float(math.ceil(n_f))
    p1 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / n_used))
    p2 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / (n_used * math.e)))
    return float(sr_std) * (
        (1.0 - EULER_MASCHERONI) * _norm_ppf_scalar(p1) + EULER_MASCHERONI * _norm_ppf_scalar(p2)
    )


def _psr_and_mintrl_eff(
    sr_hat: float,
    sr_0: float,
    t_eff: float,
    skew: float,
    kurt_ne: float,
    *,
    confidence: float = 0.95,
) -> tuple[float, float, float | None]:
    """Exact Bailey–López de Prado PSR/DSR (`per-period SR`) + effective-period `MinTRL`."""
    var_factor = max(1e-12, 1.0 - skew * sr_hat + 0.25 * (kurt_ne - 1.0) * (sr_hat**2))
    sr_se = math.sqrt(var_factor / max(t_eff - 1.0, 1.0))
    z = (sr_hat - sr_0) / sr_se if sr_se > 1e-18 else 0.0
    psr = _norm_cdf_scalar(z)
    z_alpha = _norm_ppf_scalar(confidence)
    if sr_hat <= sr_0 + 1e-15:
        min_trl_eff: float | None = None
    else:
        min_trl_eff = 1.0 + var_factor * ((z_alpha / (sr_hat - sr_0)) ** 2)
    return psr, z, min_trl_eff


def evaluate_dual_honest_dsr_ledger(
    returns: np.ndarray,
    *,
    family: FamilyCode,
    n_trials_family_register: int,
    n_eff_corr_within_run: float,
    n_trials_global_register: int | None = None,
    trial_sharpes_per_period: np.ndarray | None = None,
    eligible_mask: np.ndarray | None = None,
    periods_per_year: float = 252.0,
    confidence: float = 0.95,
    max_autocorr_lag: int = 10,
) -> dict[str, Any]:
    """Dual honest `DSR` + dual-clock `MinTRL` ledger closing `T3-AUD-01` & `T03-G02` P0 bugs!

    - NEVER lets `DSR_f` silently collapse to undeflated `PSR_vs_zero` when `n_eff_corr > 1`!
    - Fail-closed on ANY non-finite eligible return (`MISSING_ELIGIBLE_DSR_RETURN`) so missing
      crash sessions can NEVER silently inflate DSR!
    - Reports BOTH `dsr_family_register` and `dsr_family_within_run_neff` (`max(N_reg, n_eff)`).
    - Separates `min_trl_*_eff_periods` vs `min_trl_*_raw_calendar_periods` (`* lrv_ratio`) so
      `T_eff` and raw calendar clocks are never conflated!
    """
    fam = validate_standalone_family(family)
    r_all = np.asarray(returns, dtype=np.float64).reshape(-1)
    n_calendar = int(r_all.size)
    if eligible_mask is not None:
        raw_el = np.asarray(eligible_mask)
        if raw_el.dtype != np.bool_:
            raise TypeError(f"DSR_ELIGIBLE_MASK_DTYPE: expected bool, got {raw_el.dtype}")
        if raw_el.ndim != 1 or int(raw_el.size) != n_calendar:
            raise ValueError(
                f"DSR_ELIGIBLE_MASK_SHAPE: expected ({n_calendar},), got {raw_el.shape}"
            )
        elig = raw_el
    else:
        elig = np.ones((n_calendar,), dtype=bool)
    n_missing = int(np.sum(elig & (~np.isfinite(r_all))))
    if n_missing > 0:
        raise ValueError(
            f"MISSING_ELIGIBLE_DSR_RETURN: {n_missing} non-finite return(s) on eligible sessions"
        )
    r = r_all[elig]
    n_eligible = int(r.size)
    n_cash = int(np.sum(r == 0.0))
    t_raw = n_eligible
    if t_raw < 4:
        raise ValueError(f"Need >= 4 finite eligible returns for DSR ledger, got {t_raw}")

    mu = float(np.mean(r))
    rc = r - mu
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        raise ValueError(
            "Degenerate zero-variance return series in evaluate_dual_honest_dsr_ledger"
        )
    sr_hat = mu / sd
    sr_ann = sr_hat * math.sqrt(float(periods_per_year))
    m2 = float(np.mean(rc * rc))
    skew = float(np.mean(rc**3) / (m2**1.5)) if m2 > 1e-24 else 0.0
    kurt_ne = float(np.mean(rc**4) / (m2**2)) if m2 > 1e-24 else 3.0

    # Lo (2002) Bartlett effective sample size (conservatively clamped `lrv_ratio >= 1.0`)
    g0 = m2
    lag_u = min(int(max_autocorr_lag), t_raw - 1)
    w_sum = 0.0
    for k in range(1, lag_u + 1):
        rho_k = (float(np.dot(rc[k:], rc[:-k])) / float(t_raw)) / max(g0, 1e-24)
        w_sum += (1.0 - float(k) / float(lag_u + 1)) * rho_k
    lrv_ratio = max(1.0, 1.0 + 2.0 * w_sum)
    t_eff = float(t_raw) / lrv_ratio

    null_sr_std = 1.0 / math.sqrt(max(1.0, t_eff - 1.0))
    if trial_sharpes_per_period is not None and np.asarray(trial_sharpes_per_period).size > 1:
        ts_a = np.asarray(trial_sharpes_per_period, dtype=np.float64).reshape(-1)
        ts_a = ts_a[np.isfinite(ts_a)]
        sr_std_used = (
            max(float(np.std(ts_a, ddof=1)), null_sr_std) if ts_a.size > 1 else null_sr_std
        )
    else:
        sr_std_used = null_sr_std

    if int(n_trials_family_register) < 1:
        raise ValueError(
            f"INVALID_EFFECTIVE_TRIAL_COUNT: n_trials_family_register={n_trials_family_register}"
        )
    neff_in = float(n_eff_corr_within_run)
    if not math.isfinite(neff_in) or neff_in < 1.0:
        raise ValueError(
            f"INVALID_EFFECTIVE_TRIAL_COUNT: n_eff_corr_within_run={n_eff_corr_within_run}"
        )
    if n_trials_global_register is not None and int(n_trials_global_register) < 1:
        raise ValueError(
            f"INVALID_EFFECTIVE_TRIAL_COUNT: n_trials_global_register={n_trials_global_register}"
        )
    n_reg = int(n_trials_family_register)
    n_neff = max(float(n_reg), neff_in)
    n_neff_ceil = 1 if n_neff == 1.0 else int(math.ceil(n_neff))
    n_glob = max(
        float(n_neff),
        float(n_trials_global_register) if n_trials_global_register is not None else float(n_reg),
    )

    psr0, z0, mtrl0_eff = _psr_and_mintrl_eff(
        sr_hat, 0.0, t_eff, skew, kurt_ne, confidence=confidence
    )
    sr0_reg = _expected_max_sr_bailey(float(n_reg), sr_std_used)
    sr0_neff = _expected_max_sr_bailey(n_neff, sr_std_used)
    sr0_glob = _expected_max_sr_bailey(float(n_glob), sr_std_used)

    dsr_reg, z_reg, mtrl_reg_eff = _psr_and_mintrl_eff(
        sr_hat, sr0_reg, t_eff, skew, kurt_ne, confidence=confidence
    )
    dsr_neff, z_neff, mtrl_neff_eff = _psr_and_mintrl_eff(
        sr_hat, sr0_neff, t_eff, skew, kurt_ne, confidence=confidence
    )
    dsr_glob, z_glob, mtrl_glob_eff = _psr_and_mintrl_eff(
        sr_hat, sr0_glob, t_eff, skew, kurt_ne, confidence=confidence
    )

    def _to_cal(v: float | None) -> float | None:
        return None if v is None else float(v * lrv_ratio)

    return {
        "family": fam,
        "n_calendar": n_calendar,
        "n_eligible": n_eligible,
        "n_cash": n_cash,
        "n_missing": n_missing,
        "n_scored": t_raw,
        "t_raw": t_raw,
        "t_eff_lo2002": t_eff,
        "lo2002_lrv_ratio": lrv_ratio,
        "sr_hat_per_period": sr_hat,
        "sr_hat_annualized": sr_ann,
        "skewness": skew,
        "non_excess_kurtosis": kurt_ne,
        "sr_std_across_trials_used": sr_std_used,
        "psr_vs_zero": psr0,
        "psr_vs_zero_z": z0,
        "n_trials_family_register": n_reg,
        "n_eff_trials_family_within_run": n_neff,
        "n_eff_trials_bailey_ceil": n_neff_ceil,
        "n_trials_global_register": n_glob,
        "sr_benchmark_family_register": sr0_reg,
        "sr_benchmark_family_within_run_neff": sr0_neff,
        "sr_benchmark_global": sr0_glob,
        "dsr_family_register": dsr_reg,
        "dsr_family_register_z": z_reg,
        "dsr_family_within_run_neff": dsr_neff,
        "dsr_family_within_run_neff_z": z_neff,
        "dsr_global": dsr_glob,
        "dsr_global_z": z_glob,
        "min_trl_vs_zero_eff_periods": mtrl0_eff,
        "min_trl_vs_zero_raw_calendar_periods": _to_cal(mtrl0_eff),
        "min_trl_vs_family_reg_eff_periods": mtrl_reg_eff,
        "min_trl_vs_family_reg_raw_calendar_periods": _to_cal(mtrl_reg_eff),
        "min_trl_vs_family_neff_eff_periods": mtrl_neff_eff,
        "min_trl_vs_family_neff_raw_calendar_periods": _to_cal(mtrl_neff_eff),
        "min_trl_vs_global_eff_periods": mtrl_glob_eff,
        "min_trl_vs_global_raw_calendar_periods": _to_cal(mtrl_glob_eff),
    }


def evaluate_gp01_filtered_embargoed_cscv(
    candidate_returns: np.ndarray,
    *,
    candidate_names: Sequence[str],
    gp01_eligible_mask: Sequence[bool] | np.ndarray,
    n_splits_s: int = 8,
    horizon_bars: int = 2,
    embargo_bars: int = 2,
) -> dict[str, Any]:
    """`GP-01`-filtered purged & embargoed CSCV (`T3-AUD-07b` + `T58-NEON-02`, `ml4t-cpcv`).

    - Enforces `horizon_bars >= 2` and `embargo_bars >= 2` fail-closed for `H_O2O`!
    - Filters candidates strictly to `gp01_eligible_mask` FIRST (returning `NO_ELIGIBLE_GP` cleanly
      if zero candidates pass `GP-01`, plus full rejection ledger!).
    - Computes exact `C(S, S/2)` PBO + `n_eff_corr` (participation ratio) + `n_eff_entropy`!
    """
    if int(horizon_bars) < 2 or int(embargo_bars) < 2:
        raise CausalityViolationError(
            f"CSCV_PURGE_EMBARGO_VIOLATION: H_O2O requires horizon_bars>=2 and embargo_bars>=2, "
            f"got horizon_bars={horizon_bars}, embargo_bars={embargo_bars}"
        )
    if int(n_splits_s) < 4 or int(n_splits_s) % 2 != 0:
        raise ValueError(f"n_splits_s must be even >= 4, got {n_splits_s}")

    mat = np.asarray(candidate_returns, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D [T, M] candidate_returns, got {mat.shape}")
    t_len, m_tot = int(mat.shape[0]), int(mat.shape[1])
    # `AUD3-P0-10`: fail-closed on non-bool `gp01_eligible_mask` (`NaN` must NEVER cast to True!)
    if isinstance(gp01_eligible_mask, np.ndarray):
        if gp01_eligible_mask.dtype != np.bool_:
            raise TypeError(
                f"INVALID_GP01_MASK_DTYPE: expected bool array, got {gp01_eligible_mask.dtype}"
            )
        elig = gp01_eligible_mask.reshape(-1)
    else:
        raw_mask = list(gp01_eligible_mask)
        if not all(isinstance(v, (bool, np.bool_)) for v in raw_mask):
            raise TypeError("INVALID_GP01_MASK_ELEMENTS: every entry must be bool (no NaN/int)")
        elig = np.asarray(raw_mask, dtype=bool).reshape(-1)
    if elig.size != m_tot or len(candidate_names) != m_tot:
        raise ValueError(
            "Mismatch between candidate_returns columns, names, and gp01_eligible_mask"
        )

    rejected = [str(candidate_names[i]) for i in range(m_tot) if not bool(elig[i])]
    kept_idx = [i for i in range(m_tot) if bool(elig[i])]
    if not kept_idx:
        return {
            "status": "NO_ELIGIBLE_GP",
            "pbo": None,
            "n_eligible": 0,
            "n_total": m_tot,
            "rejected_candidates": rejected,
            "horizon_bars": int(horizon_bars),
            "embargo_bars": int(embargo_bars),
        }

    sub = mat[:, kept_idx]
    if not np.all(np.isfinite(sub)):
        raise ValueError("NON_FINITE_CANDIDATE_RETURNS: eligible candidate returns contain NaN/Inf")
    m_k = int(sub.shape[1])
    sd_all = np.std(sub, axis=0, ddof=1) if t_len > 1 else np.zeros((m_k,), dtype=np.float64)
    degen_cols = [str(candidate_names[kept_idx[j]]) for j in range(m_k) if not (sd_all[j] > 1e-12)]

    # Effective independent candidates (`n_eff_corr` + `n_eff_entropy`) from correlation spectrum
    if m_k == 1:
        n_eff_corr = 1.0
        n_eff_ent = 1.0
    else:
        valid_c = sd_all > 1e-12
        if int(np.sum(valid_c)) <= 1:
            n_eff_corr = 1.0
            n_eff_ent = 1.0
        else:
            corr = np.corrcoef(sub[:, valid_c], rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            evals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
            s1 = float(np.sum(evals))
            s2 = float(np.sum(evals * evals))
            n_eff_corr = (s1 * s1 / s2) if s2 > 1e-18 else 1.0
            p_ev = evals / max(s1, 1e-18)
            p_pos = p_ev[p_ev > 1e-15]
            n_eff_ent = math.exp(-float(np.sum(p_pos * np.log(p_pos))))

    s_half = int(n_splits_s) // 2
    expected_comb = math.comb(int(n_splits_s), s_half)
    # `T03-G01`: fail closed if ANY eligible candidate is degenerate (zero-variance/cash),
    # preserving its identity in the ledger instead of falsely certifying `PBO = 0.0`!
    if degen_cols:
        return {
            "status": "DEGENERATE_ELIGIBLE_CANDIDATE",
            "pbo": None,
            "logit_lambda_median": None,
            "n_combinations": 0,
            "expected_combinations": expected_comb if m_k >= 2 else 0,
            "n_degenerate_splits": 0,
            "n_eligible": m_k,
            "n_total": m_tot,
            "n_eff_corr": n_eff_corr,
            "n_eff_entropy": n_eff_ent,
            "degenerate_eligible_candidates": degen_cols,
            "rejected_candidates": rejected,
            "horizon_bars": int(horizon_bars),
            "embargo_bars": int(embargo_bars),
        }

    if m_k < 2:
        # `AUD3-P0-10`: single candidate has unidentifiable PBO -> `None` (NEVER `0.0`!)
        return {
            "status": "SINGLE_ELIGIBLE_CANDIDATE",
            "pbo": None,
            "n_eligible": 1,
            "n_total": m_tot,
            "n_eff_corr": n_eff_corr,
            "n_eff_entropy": n_eff_ent,
            "degenerate_eligible_candidates": [],
            "rejected_candidates": rejected,
            "horizon_bars": int(horizon_bars),
            "embargo_bars": int(embargo_bars),
        }

    groups = np.array_split(np.arange(t_len, dtype=np.int64), int(n_splits_s))

    logits: list[float] = []
    overfit_sum = 0.0
    n_degen_splits = 0
    for is_groups in itertools.combinations(range(int(n_splits_s)), s_half):
        is_mask = np.zeros((t_len,), dtype=bool)
        for g in is_groups:
            is_mask[groups[g]] = True
        oos_mask = ~is_mask

        # Purge `horizon_bars` before any OOS boundary & embargo `embargo_bars` after OOS boundary
        transitions = np.where(np.diff(oos_mask.astype(np.int8)) != 0)[0]
        is_clean = is_mask.copy()
        for idx_tr in transitions.tolist():
            if oos_mask[idx_tr + 1]:
                # IS -> OOS transition at idx_tr + 1: purge `horizon_bars` ending at idx_tr
                p_start = max(0, idx_tr + 1 - int(horizon_bars))
                is_clean[p_start : idx_tr + 1] = False
            else:
                # OOS -> IS transition at idx_tr + 1: embargo `embargo_bars` starting at idx_tr + 1
                e_end = min(t_len, idx_tr + 1 + int(embargo_bars))
                is_clean[idx_tr + 1 : e_end] = False

        if int(np.sum(is_clean)) < 4 or int(np.sum(oos_mask)) < 4:
            continue
        sub_is = sub[is_clean]
        sub_oos = sub[oos_mask]
        sd_is = np.std(sub_is, axis=0, ddof=1)
        sd_oos = np.std(sub_oos, axis=0, ddof=1)
        if np.any(sd_is <= 1e-12) or np.any(sd_oos <= 1e-12):
            n_degen_splits += 1
            continue
        sr_is = np.mean(sub_is, axis=0) / sd_is
        sr_oos = np.mean(sub_oos, axis=0) / sd_oos
        # `AUD3-P0-10`: tie-average uniformly over ALL tied IS winners (column-perm invariant!)
        sr_max = float(np.max(sr_is))
        winners = np.flatnonzero(sr_is >= sr_max - 1e-14)
        n_win = float(winners.size)
        fold_overfit = 0.0
        fold_logit = 0.0
        for j in winners.tolist():
            less = int(np.sum(sr_oos < sr_oos[j]))
            eq = int(np.sum(sr_oos == sr_oos[j]))
            rank_1based = float(less) + 0.5 * float(eq + 1)
            omega = min(max(rank_1based / float(m_k + 1), 1e-6), 1.0 - 1e-6)
            fold_logit += math.log(omega / (1.0 - omega)) / n_win
            if omega <= 0.5:
                fold_overfit += 1.0 / n_win
        logits.append(fold_logit)
        overfit_sum += fold_overfit

    n_comb = len(logits)
    pbo = float(overfit_sum) / float(n_comb) if n_comb > 0 else None
    if n_comb == expected_comb:
        status = "OK"
    elif n_comb > 0:
        status = "PARTIAL_COMBINATION_COVERAGE"
    elif n_degen_splits > 0:
        status = "DEGENERATE_SPLIT_VARIANCE"
    else:
        status = "INSUFFICIENT_POST_PURGE_OBSERVATIONS"
    return {
        "status": status,
        "pbo": pbo,
        "logit_lambda_median": float(np.median(logits)) if logits else None,
        "n_combinations": n_comb,
        "expected_combinations": expected_comb,
        "n_degenerate_splits": n_degen_splits,
        "n_eligible": m_k,
        "n_total": m_tot,
        "n_eff_corr": n_eff_corr,
        "n_eff_entropy": n_eff_ent,
        "degenerate_eligible_candidates": [],
        "rejected_candidates": rejected,
        "horizon_bars": int(horizon_bars),
        "embargo_bars": int(embargo_bars),
    }


def extract_executable_h_o2o_cal_rl_returns(
    sessions: Sequence[Mapping[str, Any]],
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> list[np.ndarray]:
    """Extract executable `H_O2O` (`O_{t+1} -> O_{t+2}`) returns for `cal_rl` grid (`T58-NEON-02`).

    Aligned strictly with live loaders (`run_phase2_5family_campaign.py:1211-1295`), where session
    `s[t]` (decision after `C_t`) stores `sim_real_gap_ret = (O_{t+1}-C_t)/C_t` and
    `sim_real_o2c_ret = (C_{t+1}-O_{t+1})/O_{t+1}`:
      1. Explicit `sim_real_o2o_ret` if present (strictly `NaN` on unmatured tail or `>30d` gap);
      2. Exact live-OHLC composition `(1 + s[t]["sim_real_o2c_ret"]) * (1 + gap_next) - 1` where
         `gap_next` comes from `s[t+1]["sim_real_gap_ret"]` (with `sim_real_exit_gap_by_uid`
         fallback for dropped Top-N holdings!), strictly requiring `t + 2 < T` and
         `days[t+2] - days[t] <= 30`, emitting `np.nan` on unmatured tail / `>30d` gap sessions
         (NEVER falling back to `target_returns` or `sim_real_c2c_ret` when OHLC tape keys exist!);
      3. `target_returns[:, 0]` ONLY if NO OHLC tape keys exist on the tape (still `NaN` on tail!).
    """
    t_len = len(sessions)
    prev_day: int | None = None
    for idx_s, s in enumerate(sessions):
        d_cur = assert_discovery_day_sealed(
            int(s["day_int"]),
            label=f"cal_rl_h_o2o[{idx_s}]",
            max_allowed_day=max_allowed_day,
        )
        if prev_day is not None and d_cur <= prev_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_CAL_RL_DAYS: sessions[{idx_s}]={d_cur} <= {prev_day}"
            )
        prev_day = d_cur

    def _np_f64_1d(val: Any, expected_len: int, name: str) -> np.ndarray:
        if hasattr(val, "detach") and callable(val.detach):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim != 1 or int(arr.size) != int(expected_len):
            raise ValueError(
                f"{name}_SHAPE_MISMATCH: expected 1D ({expected_len},), got {arr.shape}"
            )
        return arr

    def _np_f64_target(val: Any, expected_len: int, name: str) -> np.ndarray:
        if hasattr(val, "detach") and callable(val.detach):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, 0]
        if arr.ndim != 1 or int(arr.size) != int(expected_len):
            raise ValueError(f"{name}_SHAPE_MISMATCH: expected ({expected_len},), got {arr.shape}")
        return arr

    def _np_i64_1d(val: Any, name: str) -> np.ndarray:
        if hasattr(val, "detach") and callable(val.detach):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"{name}_SHAPE_MISMATCH: expected 1D asset_ids, got {arr.shape}")
        return arr

    def _np_bool_1d(val: Any, expected_len: int, name: str) -> np.ndarray:
        if hasattr(val, "detach") and callable(val.detach):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val)
        if arr.dtype != np.bool_:
            raise TypeError(f"{name}_DTYPE_ERROR: expected bool array, got {arr.dtype}")
        if arr.ndim != 1 or int(arr.size) != int(expected_len):
            raise ValueError(
                f"{name}_SHAPE_MISMATCH: expected 1D ({expected_len},), got {arr.shape}"
            )
        return arr

    def _parse_canonical_uid(key: Any, map_name: str) -> int:
        if isinstance(key, (bool, np.bool_)):
            raise TypeError(f"{map_name}_KEY_DTYPE_ERROR: bool key {key!r} is not a valid UID")
        if isinstance(key, (int, np.integer)):
            return int(key)
        if isinstance(key, str):
            body = key[1:] if key.startswith("-") else key
            if body and body.isascii() and body.isdigit() and (key == "0" or body[0] != "0"):
                return int(key)
            raise ValueError(f"{map_name}_KEY_FORMAT_ERROR: non-canonical UID key {key!r}")
        raise TypeError(
            f"{map_name}_KEY_DTYPE_ERROR: unsupported UID key type {type(key).__name__}"
        )

    def _normalize_exit_map(
        raw: Any,
        *,
        map_name: str,
        terminal: bool = False,
    ) -> dict[int, Any]:
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"INVALID_EXIT_MAP ({map_name}): expected Mapping or None, got {type(raw).__name__}"
            )
        result: dict[int, Any] = {}
        for key, value in raw.items():
            uid = _parse_canonical_uid(key, map_name)
            if uid in result:
                raise ValueError(f"DUPLICATE_NORMALIZED_UID in {map_name}: uid={uid}")
            if terminal:
                if not isinstance(value, (bool, np.bool_)):
                    raise TypeError(
                        f"EXIT_TERMINAL_DTYPE_ERROR in {map_name}: uid={uid} requires bool, "
                        f"got {type(value).__name__} ({value!r})"
                    )
                result[uid] = bool(value)
            else:
                if isinstance(value, (bool, np.bool_)):
                    raise TypeError(
                        f"EXIT_GAP_DTYPE_ERROR in {map_name}: uid={uid} cannot be bool ({value!r})"
                    )
                result[uid] = float(value)
        return result

    has_ohlc_tape = any(
        (
            ("sim_real_o2c_ret" in s and s["sim_real_o2c_ret"] is not None)
            or ("sim_real_gap_ret" in s and s["sim_real_gap_ret"] is not None)
            or ("sim_real_exit_gap_by_uid" in s and s["sim_real_exit_gap_by_uid"] is not None)
            or ("sim_real_o2o_ret" in s and s["sim_real_o2o_ret"] is not None)
        )
        for s in sessions
    )

    out: list[np.ndarray] = []
    for t in range(t_len):
        s_t = sessions[t]
        aids_t = _np_i64_1d(s_t["asset_ids"], f"ASSET_IDS_t{t}")
        n_a = int(aids_t.size)
        if np.unique(aids_t).size != n_a:
            raise ValueError(f"DUPLICATE_ASSET_IDS in cal_rl session t={t}")
        vm_t = (
            _np_bool_1d(s_t["sim_real_valid_mask"], n_a, f"VALID_MASK_t{t}")
            if ("sim_real_valid_mask" in s_t and s_t["sim_real_valid_mask"] is not None)
            else np.ones((n_a,), dtype=bool)
        )
        term_delist_t = (
            _np_bool_1d(s_t["sim_real_terminal_delist_mask"], n_a, f"TERMINAL_DELIST_t{t}")
            if (
                "sim_real_terminal_delist_mask" in s_t
                and s_t["sim_real_terminal_delist_mask"] is not None
            )
            else np.zeros((n_a,), dtype=bool)
        )
        matured_in_window = (t + 2 < t_len) and (
            (int(sessions[t + 2]["day_int"]) - int(s_t["day_int"])) <= 30
        )

        if "sim_real_o2o_ret" in s_t and s_t["sim_real_o2o_ret"] is not None:
            r_exp = _np_f64_1d(s_t["sim_real_o2o_ret"], n_a, f"O2O_ASSET_t{t}")
            if not matured_in_window:
                out.append(np.full((n_a,), np.nan, dtype=np.float64))
                continue
            ok_exp = (
                vm_t & np.isfinite(r_exp) & ((r_exp > -1.0) | (term_delist_t & (r_exp >= -1.0)))
            )
            out.append(np.where(ok_exp, r_exp, np.nan))
            continue

        if has_ohlc_tape:
            if (
                not matured_in_window
                or "sim_real_o2c_ret" not in s_t
                or s_t["sim_real_o2c_ret"] is None
            ):
                out.append(np.full((n_a,), np.nan, dtype=np.float64))
                continue

            o2c_t = _np_f64_1d(s_t["sim_real_o2c_ret"], n_a, f"O2C_ASSET_t{t}")
            s_nx = sessions[t + 1]
            # `T03-R05`: store `(gap_val, is_terminal_gap)` per UID so 2nd-leg certified
            # delistings (`o2c=+0.01, td_t=False` + `gap=-1.0, td_nx=True`) yield exact `-1.0`!
            gap_map: dict[int, tuple[float, bool]] = {}
            if "sim_real_gap_ret" in s_nx and s_nx["sim_real_gap_ret"] is not None:
                aids_nx = _np_i64_1d(s_nx["asset_ids"], f"ASSET_IDS_t{t + 1}")
                n_nx = int(aids_nx.size)
                gaps_nx = _np_f64_1d(s_nx["sim_real_gap_ret"], n_nx, f"GAP_ASSET_t{t + 1}")
                if np.unique(aids_nx).size != n_nx:
                    raise ValueError(f"DUPLICATE_ASSET_IDS in cal_rl session t={t + 1}")
                vm_nx = (
                    _np_bool_1d(s_nx["sim_real_valid_mask"], n_nx, f"VALID_MASK_t{t + 1}")
                    if ("sim_real_valid_mask" in s_nx and s_nx["sim_real_valid_mask"] is not None)
                    else np.ones((n_nx,), dtype=bool)
                )
                td_nx = (
                    _np_bool_1d(
                        s_nx["sim_real_terminal_delist_mask"], n_nx, f"TERMINAL_DELIST_t{t + 1}"
                    )
                    if (
                        "sim_real_terminal_delist_mask" in s_nx
                        and s_nx["sim_real_terminal_delist_mask"] is not None
                    )
                    else np.zeros((n_nx,), dtype=bool)
                )
                for idx_g, (a, v) in enumerate(
                    zip(aids_nx.tolist(), gaps_nx.tolist(), strict=True)
                ):
                    vf = float(v)
                    is_td_nx = bool(td_nx[idx_g])
                    if not (bool(vm_nx[idx_g]) or is_td_nx):
                        continue
                    if math.isfinite(vf) and (vf > -1.0 or (is_td_nx and vf >= -1.0)):
                        gap_map[int(a)] = (vf, is_td_nx)
            exit_gaps = _normalize_exit_map(
                s_nx.get("sim_real_exit_gap_by_uid"),
                map_name=f"EXIT_GAP_t{t + 1}",
            )
            exit_terminal = _normalize_exit_map(
                s_nx.get("sim_real_exit_terminal_delist_by_uid"),
                map_name=f"EXIT_TERMINAL_t{t + 1}",
                terminal=True,
            )
            for uid_i, g_f in exit_gaps.items():
                is_td_ex = exit_terminal.get(uid_i, False)
                if (
                    uid_i not in gap_map
                    and math.isfinite(g_f)
                    and (g_f > -1.0 or (is_td_ex and g_f == -1.0))
                ):
                    gap_map[uid_i] = (g_f, is_td_ex)

            r_o2o = np.full((n_a,), np.nan, dtype=np.float64)
            for i, a_id in enumerate(aids_t.tolist()):
                if not bool(vm_t[i]):
                    continue
                o2c_v = float(o2c_t[i])
                is_td_t = bool(term_delist_t[i])
                if is_td_t and math.isfinite(o2c_v) and o2c_v == -1.0:
                    r_o2o[i] = -1.0
                    continue
                o2c_ok = math.isfinite(o2c_v) and (o2c_v > -1.0 or (is_td_t and o2c_v >= -1.0))
                if o2c_ok and a_id in gap_map:
                    gap_v, is_td_gap = gap_map[a_id]
                    if is_td_gap and gap_v == -1.0:
                        r_o2o[i] = -1.0
                        continue
                    comp = (1.0 + o2c_v) * (1.0 + gap_v) - 1.0
                    if math.isfinite(comp) and (
                        comp > -1.0 or ((is_td_t or is_td_gap) and comp >= -1.0)
                    ):
                        r_o2o[i] = comp
            out.append(r_o2o)
            continue

        if "target_returns" in s_t and s_t["target_returns"] is not None:
            if matured_in_window:
                r_tr = _np_f64_target(s_t["target_returns"], n_a, f"TARGET_t{t}")
                ok_tr = vm_t & np.isfinite(r_tr) & (r_tr > -1.0)
                out.append(np.where(ok_tr, r_tr, np.nan))
            else:
                out.append(np.full((n_a,), np.nan, dtype=np.float64))
            continue

        raise KeyError(
            f"Session t={t} lacks sim_real_o2o_ret, composable (o2c[t], gap[t+1]), and "
            "target_returns (refusing fallback to mismatched sim_real_c2c_ret!)"
        )
    return out

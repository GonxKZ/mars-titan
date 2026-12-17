"""V15 Tier B Mejora C (Muro 2): Unified RegimeShiftKillSwitch + TTT Brake + Orthogonal Regime-MoE.

Implements live-adaptation safety and multi-era specialization for MARS-TITAN V15 (`F1`–`F5`,
`3MEM_M8`, and `OMNI`):

1. **``RegimeShiftKillSwitch`` (Mathematical "I Don't Know" Governor):**
   - Strictly causal streaming controller (literal ``0.000e+00`` future-mutation drift) fusing 4
     orthogonal online regime-shift detectors:
       1. ``WWZ26`` anytime-valid joint ``(VaR, ES)`` e-value + multi-detector log-space
          Shiryaev–Roberts ``E-Detector`` (reusing locked Tier A ``stats.certification_v15``).
       2. Strictly lagged ``[t - W, t - 1]`` Mahalanobis Turbulence z-score (shrunk SPD
          covariance + Cholesky solve + robust outlier-winsorized baseline update so a single
          bad-tick flash crash can never poison covariance estimation!).
       3. MoE expert-routing normalized Shannon entropy ``H_norm in [0, 1]`` in FP64.
       4. Conformal selective risk UCB (``LTT`` / ``RCPS`` / delayed-maturity embargoed-block
          Maurer–Pontil Empirical-Bernstein & ``CA-OCRC`` reusing locked Tier A
          ``stats.selective_conformal``).
   - Emits 3 deterministic, strictly causal control signals with auditable breakdown:
       - ``ttt_lr_scale in [0.0, 1.0]``: smoothly throttles/freezes live Test-Time Training memory
         updates (``F1 TitansMAC``, ``3MEM_M8``, ``F5``) during structural breaks or flash crashes.
       - ``gross_exposure_cap in [0.0, 1.0]``: smoothly scales risk down to literal ``0.0``
         (``hard_gross_floor_min = 0.0`` full abstention!) on structural break / conformal breach.
       - ``regime_alert_level`` (``NORMAL``, ``ELEVATED_UNCERTAINTY``,
         ``STRUCTURAL_BREAK_ABSTAIN``).
   - Fail-closed handling of non-finite inputs (``nonfinite_policy="raise"`` default raises
     ``ValueError`` atomically without mutating state; ``"abstain"`` returns immediate safe full
     abstention ``(0.0, 0.0, STRUCTURAL_BREAK_ABSTAIN)`` without corrupting state).

2. **``OrthogonalRegimeMoERouter`` (Pure PyTorch, ``F3`` / ``F1``–``F5`` / ``OMNI``):**
   - Regime-conditioned sparse/soft MoE routing across 4 canonical macro-vol specialists:
     ``CALM_CONTANGO``, ``STRESS_BACKWARDATION``, ``INFLATION_RATE_SHOCK``, ``LIQUIDITY_PANIC``.
   - FP64-stable load-balancing loss + expert-weight orthogonality regularization
     (``||E^T E - I||_F^2``) preventing catastrophic forgetting across historical eras
     (``1929``, ``1973``, ``2000``, ``2008``, ``2020``, ``2022``).
   - Single-Zero ``W_out = 0`` additive bridge + ``enabled=False => 0.000e+00`` + isolated init RNG.
"""

from __future__ import annotations

import bisect
import copy
import datetime as dt
import heapq
import inspect
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import Enum, IntEnum, StrEnum
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import (
    WelfordOnlineStats,
    neumaier_sum_fp64,
    softcap_fp64_torch,
    stable_softmax_fp64_torch,
)
from mars_titan.v15.stats.selective_conformal import (
    CAOCRCController,
    embargoed_session_block_indices,
    empirical_bernstein_ucb,
)
from mars_titan.v15.tier_b.market_physics_jepa import _load_exchange_session_schedule_ns

__all__ = [
    "CANONICAL_MACRO_VOL_REGIMES",
    "INACTIVE_FM8_PARTITION_ID",
    "LEGAL_FM8_PARTITION_IDS",
    "NUM_MACRO_VOL_REGIMES",
    "KillSwitchConfig",
    "KillSwitchDecision",
    "MacroVolRegime",
    "OrthogonalRegimeMoEConfig",
    "OrthogonalRegimeMoEOutput",
    "OrthogonalRegimeMoERouter",
    "RegimeAlertLevel",
    "RegimeShiftKillSwitch",
    "apply_exposure_cap",
    "apply_ttt_brake",
    "encode_fm8_partition_id",
    "load_state_dict_atomic",
    "min_zero_loss_certifiable_blocks",
    "miras_yaad_pseudo_huber_scale",
    "normalized_shannon_entropy_fp64",
]

_TZ_NY = ZoneInfo("America/New_York")
_TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")
_MIN_IPW_PROPENSITY: float = 1e-12
INACTIVE_FM8_PARTITION_ID: int = -1

_MIN_ROUTER_TEMPERATURE: float = 1e-6
_MAX_ROUTER_SOFTCAP: float = 1e6
_MAX_ROUTER_SCALED_SOFTCAP: float = 1e8
_MIN_ORTHO_EPS: float = 1e-12
_MIN_SIMBAL_EPS: float = 1e-12
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

LEGAL_FM8_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[MarketId, InstrumentType]] = frozenset(
    {
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926),
        (MarketId.US_EQ, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.US_EQ, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CN_A, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.CN_A, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP),
    }
)
LEGAL_FM8_PARTITION_IDS: frozenset[int] = frozenset(
    int(m) * 16 + int(i) for m, i in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS
)


def encode_fm8_partition_id(market_id: MarketId, instrument_type: InstrumentType) -> int:
    """Encode and validate a canonical legal FM-8 partition code ``market_id * 16 + inst``."""
    if type(market_id) is not MarketId or type(instrument_type) is not InstrumentType:
        raise TypeError("market_id must be MarketId and instrument_type must be InstrumentType")
    pair = (market_id, instrument_type)
    if pair not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
        raise ValueError(f"ILLEGAL_FM8_PAIR: {pair} is not a legal MARS-TITAN V15 FM-8 pair")
    return int(market_id) * 16 + int(instrument_type)


def _validate_legal_fm8_partition_id(value: Any, name: str = "fm8_partition_id") -> int:
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an exact non-boolean integer, got {type(value).__name__}")
    iv = int(value)
    if iv not in LEGAL_FM8_PARTITION_IDS:
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_ID: {name}={iv} not in canonical legal FM-8 partition codes "
            f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    return iv


def _validate_strict_id(raw_id: Any, name: str) -> int:
    """Require an exact non-boolean positive integer ID (rejects float 1.9, bool True, etc.)."""
    if isinstance(raw_id, (bool, Enum)) or not isinstance(raw_id, (int, np.integer)):
        raise TypeError(
            f"{name} must be an exact non-boolean integer ID, got {type(raw_id).__name__}"
        )
    iv = int(raw_id)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


# ---------------------------------------------------------------------------
# Closed Enums & Shared FP64 Helpers
# ---------------------------------------------------------------------------


class RegimeAlertLevel(StrEnum):
    """Auditable 3-level regime shift alert state emitted by ``RegimeShiftKillSwitch``."""

    NORMAL = "NORMAL"
    ELEVATED_UNCERTAINTY = "ELEVATED_UNCERTAINTY"
    STRUCTURAL_BREAK_ABSTAIN = "STRUCTURAL_BREAK_ABSTAIN"


class MacroVolRegime(IntEnum):
    """Canonical 4 macro-volatility specialist regimes preventing cross-era forgetting."""

    CALM_CONTANGO = 0
    STRESS_BACKWARDATION = 1
    INFLATION_RATE_SHOCK = 2
    LIQUIDITY_PANIC = 3


CANONICAL_MACRO_VOL_REGIMES: tuple[MacroVolRegime, ...] = (
    MacroVolRegime.CALM_CONTANGO,
    MacroVolRegime.STRESS_BACKWARDATION,
    MacroVolRegime.INFLATION_RATE_SHOCK,
    MacroVolRegime.LIQUIDITY_PANIC,
)
NUM_MACRO_VOL_REGIMES: int = len(CANONICAL_MACRO_VOL_REGIMES)  # 4


def _smooth_ramp(value: float, lo: float, hi: float) -> float:
    """Monotone ``C^1`` cubic Hermite ramp mapping ``<= lo -> 0.0`` and ``>= hi -> 1.0``."""
    if not math.isfinite(value):
        return 1.0
    if hi <= lo:
        return 1.0 if value >= hi else 0.0
    if value <= lo:
        return 0.0
    if value >= hi:
        return 1.0
    u = (value - lo) / (hi - lo)
    return float(u * u * (3.0 - 2.0 * u))


def _assert_ieee_float_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy: got dtype={tensor.dtype}")
    return tensor


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow-safe per-token FP64 RMSNorm immune to extreme 1929/2008/2020 hidden norms."""
    x64 = x.to(dtype=torch.float64)
    scale = x64.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    x_scaled = x64 / scale
    rms_scaled = torch.sqrt(x_scaled.pow(2).mean(dim=-1, keepdim=True) + (eps / (scale * scale)))
    normed = x_scaled / rms_scaled
    return normed * weight.to(device=x.device, dtype=torch.float64)


def normalized_shannon_entropy_fp64(probs: np.ndarray | Sequence[float]) -> float:
    """Compute exact FP64 normalized Shannon entropy ``H(p) / log(K) in [0, 1]``.

    Fail-closed on non-finite values, negative probabilities, fewer than 2 experts, or mass
    deviating materially from ``1.0``.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"probs must be 1-D with length >= 2, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("NON_FINITE_ROUTER_PROBS: probs contains NaN or Inf")
    if bool(np.any(arr < -1e-12)):
        raise ValueError(f"router probabilities must be non-negative, got min={float(np.min(arr))}")
    p = np.maximum(arr, 0.0)
    total = float(neumaier_sum_fp64(p))
    if not math.isfinite(total) or abs(total - 1.0) > 1e-3:
        raise ValueError(f"router probabilities must sum to 1.0 (±1e-3), got sum={total}")
    p = p / total
    pos = p[p > 0.0]
    if pos.size <= 1:
        return 0.0
    terms = -pos * np.log(pos)
    ent = float(neumaier_sum_fp64(terms))
    h_norm = ent / math.log(float(arr.size))
    return float(min(max(h_norm, 0.0), 1.0))


def _normalize_data_mode(mode: DataMode | str) -> DataMode:
    """Strictly validate canonical ``DataMode`` or plain ``str`` (rejects foreign StrEnums!)."""
    if type(mode) is DataMode:
        return mode
    if type(mode) is str:
        norm = mode.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(
            f"Unsupported data_mode={mode!r}; expected MODE_A_PRE2024 or MODE_B_LIVE_T0"
        )
    raise TypeError(
        f"FOREIGN_DATA_MODE_REJECTED: expected canonical DataMode or str, got {type(mode).__name__}"
    )


def _safe_exp_fp64(log_val: float) -> float:
    """Convert log value to exact binary64 float preserving representable normals & subnormals."""
    if math.isnan(log_val):
        return math.nan
    if log_val == -math.inf:
        return 0.0
    if log_val == math.inf:
        return math.inf
    try:
        return math.exp(log_val)
    except OverflowError:
        return math.inf


def min_zero_loss_certifiable_blocks(alpha: float, delta: float) -> int:
    """Minimum number of embargoed blocks ``B`` required for zero-loss Empirical-Bernstein <= alpha.

    For ``B`` blocks with zero empirical loss and zero variance, Maurer-Pontil Empirical-Bernstein
    yields ``UCB = 7 * ln(2 / delta) / (3 * (B - 1))``. Returns the smallest integer ``B >= 2``
    satisfying ``UCB <= alpha`` (e.g. ``174`` blocks at ``alpha=0.05, delta=0.05``).
    """
    a = float(alpha)
    d = float(delta)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha}")
    if not math.isfinite(d) or not (0.0 < d < 1.0):
        raise ValueError(f"delta must be finite in (0, 1), got {delta}")
    log_term = math.log(2.0 / d)
    b_req = max(2, math.ceil(1.0 + (7.0 * log_term) / (3.0 * a)))
    while (7.0 * log_term) / (3.0 * float(b_req - 1)) > a:
        b_req += 1
    return int(b_req)


def _wwz26_log_e_and_display(
    loss: float,
    var_loss: float,
    es_loss: float,
    *,
    p_tail: float,
    gamma: float,
) -> tuple[float, float]:
    """Compute exact log-space WWZ26 e-value ``(log_e, display_e)`` across ALL finite FP64 scales.

    Computes the interior ``log(gamma * (L - VaR)_+ / (p_tail * (ES - VaR)))`` directly via
    ``math.frexp`` mantissa/exponent arithmetic so extreme finite ratios (e.g. ``ES = 2**1000``,
    ``loss = 2**-30`` -> ``e = 1.7383e-309``) NEVER flush to ``0.0`` or overflow to ``inf``,
    reserving ``-inf`` strictly for mathematical ``e == 0`` (``gamma == 1, loss <= VaR``) and
    ``+inf`` strictly for mathematical boundary breach (``ES == VaR < loss``).
    """
    l_f = float(loss)
    v_f = float(var_loss)
    e_f = float(es_loss)
    p_f = float(p_tail)
    g_f = float(gamma)
    if not (math.isfinite(l_f) and math.isfinite(v_f) and math.isfinite(e_f)):
        raise ValueError("NON_FINITE_WWZ26_INPUT")
    if e_f < v_f:
        raise ValueError(f"INVALID_ES_BELOW_VAR_REJECTED: es_loss={e_f} < var_loss={v_f}")
    if e_f == v_f:
        if l_f > v_f:
            return math.inf, math.inf
        base = 1.0 - g_f
        return (math.log(base) if base > 0.0 else -math.inf), base

    # Compute (L - VaR)_+ and (ES - VaR) cleanly even when e_f - v_f exceeds float64.max
    diff_e = e_f - v_f
    if math.isinf(diff_e):
        l_s = math.ldexp(l_f, -2)
        v_s = math.ldexp(v_f, -2)
        e_s = math.ldexp(e_f, -2)
        diff_e = e_s - v_s
        diff_l = max(l_s - v_s, 0.0)
    else:
        diff_l = l_f - v_f
        if math.isinf(diff_l):
            l_s = math.ldexp(l_f, -2)
            v_s = math.ldexp(v_f, -2)
            e_s = math.ldexp(e_f, -2)
            diff_e = e_s - v_s
            diff_l = max(l_s - v_s, 0.0)
        elif diff_l < 0.0:
            diff_l = 0.0

    if diff_l == 0.0:
        base = 1.0 - g_f
        return (math.log(base) if base > 0.0 else -math.inf), base

    m_l, exp_l = math.frexp(diff_l)
    m_e, exp_e = math.frexp(diff_e)
    log_excess = (
        math.log(g_f)
        - math.log(p_f)
        + (math.log(m_l) - math.log(m_e))
        + float(exp_l - exp_e) * math.log(2.0)
    )
    if g_f == 1.0:
        log_e = log_excess
    else:
        log_e = float(np.logaddexp(math.log(1.0 - g_f), log_excess))

    disp_e = _safe_exp_fp64(log_e)
    return log_e, disp_e


def _selective_risk_eb_ucb_fp64(
    b_err_mass: np.ndarray,
    b_sel_mass: np.ndarray,
    b_underpop: np.ndarray,
    *,
    delta: float,
    check_alpha: float,
) -> float:
    """Invert Tier A trade-weighted selective-risk Empirical-Bernstein test over embargoed blocks.

    Matches locked Tier A ``LTTCalibrator`` (``selective_conformal.py``): for each candidate risk
    level ``a in [0, 1]``, forms bounded block excess statistic
    ``Y_b(a) = clip(b_err_mass - a * b_sel_mass + a, 0, 1)`` (with fail-closed ``Y_b = 1.0`` on
    underpopulated blocks) and returns the smallest ``a* in [0, 1]`` such that
    ``empirical_bernstein_ucb(Y_b(a), delta=delta, upper_bound=1.0) <= a`` for all ``a >= a*``.
    """
    n_b = int(b_err_mass.size)
    if n_b < 2 or bool(np.all(b_underpop)) or float(np.sum(b_sel_mass)) <= 0.0:
        return 1.0

    any_underpop = bool(b_underpop.any())
    log_term = math.log(2.0 / float(delta))
    c_var = (2.0 * log_term) / float(n_b)
    c_lin = (7.0 * log_term) / (3.0 * float(n_b - 1))
    inv_n_m1 = 1.0 / float(n_b - 1)

    def _y_vec(a: float) -> np.ndarray:
        y_b = np.clip(b_err_mass - a * b_sel_mass + a, 0.0, 1.0)
        if any_underpop:
            y_b = np.where(b_underpop, 1.0, y_b)
        return y_b

    def _fast_gap(a: float) -> float:
        y_b = _y_vec(a)
        mu = float(np.mean(y_b))
        yc = y_b - mu
        var_hat = float(np.dot(yc, yc)) * inv_n_m1
        ucb = min(1.0, mu + math.sqrt(max(0.0, var_hat * c_var)) + c_lin)
        return ucb - a

    # Fast exact O(B) check for uncertifiable 100%-loss regime (e.g. b_err_mass == b_sel_mass)
    a_top = 1.0 - 1e-14
    if _fast_gap(a_top) > 0.0:
        if float(empirical_bernstein_ucb(_y_vec(a_top), delta=delta, upper_bound=1.0)) > a_top:
            return 1.0

    # Vectorized 65-point coarse grid across [0, 1] U {check_alpha}
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 1.0, 65, dtype=np.float64),
                np.array([float(check_alpha)], dtype=np.float64),
            ]
        )
    )
    y_mat = np.clip(
        b_err_mass[None, :] - grid[:, None] * b_sel_mass[None, :] + grid[:, None],
        0.0,
        1.0,
    )
    if any_underpop:
        y_mat[:, b_underpop] = 1.0
    mu_g = np.mean(y_mat, axis=1)
    yc_g = y_mat - mu_g[:, None]
    var_g = np.sum(yc_g * yc_g, axis=1) * inv_n_m1
    ucb_g = np.minimum(1.0, mu_g + np.sqrt(np.maximum(0.0, var_g * c_var)) + c_lin)
    fail_idx = np.flatnonzero((ucb_g - grid) > 0.0)
    last_fail_idx = int(fail_idx[-1]) if fail_idx.size > 0 else -1

    if last_fail_idx == len(grid) - 1:
        return 1.0
    if last_fail_idx >= 0:
        lo = float(grid[last_fail_idx])
        hi = float(grid[last_fail_idx + 1])
    else:
        lo = 0.0
        hi = float(grid[0])

    for _ in range(54):
        mid = 0.5 * (lo + hi)
        if _fast_gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid

    # Final exact Tier A empirical_bernstein_ucb verification (eliminates any 1-ULP discrepancy)
    res = float(min(max(hi, 0.0), 1.0))
    if res < 1.0:
        tier_a_ucb = float(empirical_bernstein_ucb(_y_vec(res), delta=delta, upper_bound=1.0))
        if tier_a_ucb > res:
            res = float(min(1.0, max(res, tier_a_ucb)))
    return res


class _InvalidMaturedItemError(Exception):
    """Internal rollback-then-evict signal for an invalid matured item under ``'raise'``."""

    def __init__(
        self,
        *,
        kind: Literal["edet", "conformal"],
        bad_seq: int,
        decision_id: int | None,
        msg: str,
    ) -> None:
        super().__init__(msg)
        self.kind = kind
        self.bad_seq = bad_seq
        self.decision_id = decision_id
        self.msg = msg


# ---------------------------------------------------------------------------
# Part 1: RegimeShiftKillSwitch (Strictly Causal Online Governor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KillSwitchConfig:
    """Immutable configuration for ``RegimeShiftKillSwitch``."""

    # Detector 1: WWZ26 E-Value + uncapped log-space Shiryaev-Roberts E-Detector
    wwz26_p_tail: float = 0.05
    sr_a_min: float = 200.0
    sr_gammas: tuple[float, ...] = (0.10, 0.25, 0.50)
    edet_warn_ratio: float = 0.25

    # Detector 2: Strictly lagged Mahalanobis Turbulence z-score
    turb_window: int = 252
    turb_min_obs: int = 30
    turb_z_min_obs: int = 15
    turb_shrinkage: float = 0.15
    turb_eig_floor: float = 1e-6
    turb_z_eps: float = 1e-6
    turb_z_warn: float = 2.5
    turb_z_break: float = 5.0
    flash_crash_z: float = 6.0
    flash_crash_d: float = 25.0
    turb_baseline_clip_d: float = 16.0

    # Detector 3: MoE routing normalized Shannon entropy + SAR/DeYO low-entropy collapse guard
    entropy_warn: float = 0.80
    entropy_break: float = 0.97
    entropy_ema_alpha: float = 0.25
    entropy_collapse_low: float = 0.05

    # Detector 4: Session-embargoed trade-weighted selective conformal risk UCB + CA-OCRC
    conformal_alpha: float = 0.05
    conformal_delta: float = 0.05
    conformal_break_margin: float = 0.05
    conformal_block_size: int = 1
    conformal_embargo_gap: int = 1
    conformal_effective_horizon_sessions: int = 1
    conformal_min_horizon_ns: int | None = None
    conformal_session_market_id: MarketId | None = None
    conformal_max_blocks: int = 240
    conformal_min_ready_blocks: int | None = None
    conformal_min_block_selections: int = 1
    conformal_max_block_rows: int | None = None
    conformal_threshold_history_maxlen: int = 256
    conformal_step_size: float = 0.05
    conformal_exploration_prob: float = 0.05
    conformal_seed: int = 150202

    # Fusion & Control Law
    w_edet: float = 0.35
    w_turb: float = 0.30
    w_entropy: float = 0.15
    w_conf: float = 0.20
    corroboration_gain: float = 1.25
    elevated_threshold: float = 0.20
    break_threshold: float = 0.85
    ttt_brake_power: float = 2.0
    exposure_brake_power: float = 1.5
    hard_gross_floor_min: float = 0.0

    # Fail-closed policies
    nonfinite_policy: Literal["raise", "abstain"] = "raise"
    data_mode: DataMode = DataMode.MODE_B_LIVE_T0

    def __post_init__(self) -> None:
        mode = _normalize_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        for fname in (
            "wwz26_p_tail",
            "sr_a_min",
            "edet_warn_ratio",
            "turb_shrinkage",
            "turb_eig_floor",
            "turb_z_eps",
            "turb_z_warn",
            "turb_z_break",
            "flash_crash_z",
            "flash_crash_d",
            "turb_baseline_clip_d",
            "entropy_warn",
            "entropy_break",
            "entropy_ema_alpha",
            "entropy_collapse_low",
            "conformal_alpha",
            "conformal_delta",
            "conformal_break_margin",
            "conformal_step_size",
            "conformal_exploration_prob",
            "corroboration_gain",
            "elevated_threshold",
            "break_threshold",
            "ttt_brake_power",
            "exposure_brake_power",
            "hard_gross_floor_min",
        ):
            fval = float(getattr(self, fname))
            if not math.isfinite(fval):
                raise ValueError(f"{fname} must be finite, got {getattr(self, fname)!r}")

        if not (0.0 < self.wwz26_p_tail < 1.0):
            raise ValueError(f"wwz26_p_tail must lie in (0, 1), got {self.wwz26_p_tail}")
        if self.sr_a_min <= 1.0:
            raise ValueError(f"sr_a_min must be finite > 1.0, got {self.sr_a_min}")
        if len(self.sr_gammas) < 1:
            raise ValueError("sr_gammas must be non-empty")
        for g in self.sr_gammas:
            if not math.isfinite(g) or not (0.0 < g <= 1.0):
                raise ValueError(f"Each gamma in sr_gammas must lie in (0, 1], got {g}")
        if not (0.0 < self.edet_warn_ratio < 1.0):
            raise ValueError(f"edet_warn_ratio must lie in (0, 1), got {self.edet_warn_ratio}")
        if self.turb_window < 4 or self.turb_min_obs < 4 or self.turb_z_min_obs < 2:
            raise ValueError("turb_window >= 4, turb_min_obs >= 4, turb_z_min_obs >= 2 required")
        if self.turb_min_obs > self.turb_window:
            raise ValueError(
                f"turb_min_obs ({self.turb_min_obs}) cannot exceed turb_window ({self.turb_window})"
            )
        if not (0.0 < self.turb_shrinkage < 1.0):
            raise ValueError(f"turb_shrinkage must lie in (0, 1), got {self.turb_shrinkage}")
        if self.turb_eig_floor <= 0.0:
            raise ValueError(f"turb_eig_floor must be finite > 0, got {self.turb_eig_floor}")
        if self.turb_z_eps <= 0.0:
            raise ValueError(f"turb_z_eps must be finite > 0, got {self.turb_z_eps}")
        if self.flash_crash_d <= 0.0 or self.turb_baseline_clip_d <= 0.0:
            raise ValueError("flash_crash_d and turb_baseline_clip_d must be > 0")
        if not (0.0 < self.turb_z_warn < self.turb_z_break <= self.flash_crash_z):
            raise ValueError("Require 0 < turb_z_warn < turb_z_break <= flash_crash_z")
        if not (0.0 < self.entropy_warn < self.entropy_break <= 1.0):
            raise ValueError("Require 0 < entropy_warn < entropy_break <= 1.0")
        if not (0.0 < self.entropy_ema_alpha <= 1.0):
            raise ValueError("entropy_ema_alpha must lie in (0, 1]")
        if not (0.0 <= self.entropy_collapse_low < self.entropy_warn):
            raise ValueError("Require 0 <= entropy_collapse_low < entropy_warn")
        if not (0.0 < self.conformal_alpha < 1.0) or not (0.0 < self.conformal_delta < 1.0):
            raise ValueError("conformal_alpha and conformal_delta must lie in (0, 1)")
        if self.conformal_break_margin <= 0.0:
            raise ValueError("conformal_break_margin must be finite > 0")
        if self.conformal_step_size <= 0.0:
            raise ValueError("conformal_step_size must be finite > 0")
        if not (_MIN_IPW_PROPENSITY <= self.conformal_exploration_prob <= 1.0):
            raise ValueError(
                f"conformal_exploration_prob must be finite in [{_MIN_IPW_PROPENSITY}, 1], "
                f"got {self.conformal_exploration_prob}"
            )
        if not math.isfinite(self.conformal_step_size / self.conformal_exploration_prob):
            raise ValueError(
                "conformal_step_size / conformal_exploration_prob overflows FP64 IPW arithmetic"
            )
        if self.conformal_block_size < 1 or self.conformal_embargo_gap < 1:
            raise ValueError("conformal_block_size and conformal_embargo_gap must be >= 1")
        if self.conformal_effective_horizon_sessions < 1:
            raise ValueError("conformal_effective_horizon_sessions must be >= 1")
        if self.conformal_min_horizon_ns is not None:
            if (
                isinstance(self.conformal_min_horizon_ns, bool)
                or not isinstance(self.conformal_min_horizon_ns, int)
                or self.conformal_min_horizon_ns < 1
            ):
                raise ValueError(
                    "conformal_min_horizon_ns must be int >= 1 or None, got "
                    f"{self.conformal_min_horizon_ns!r}"
                )
        if (
            self.conformal_session_market_id is not None
            and type(self.conformal_session_market_id) is not MarketId
        ):
            raise TypeError(
                "conformal_session_market_id must be canonical MarketId or None, got "
                f"{type(self.conformal_session_market_id).__name__}"
            )
        if (
            isinstance(self.conformal_threshold_history_maxlen, bool)
            or not isinstance(self.conformal_threshold_history_maxlen, int)
            or self.conformal_threshold_history_maxlen < 1
        ):
            raise ValueError(
                "conformal_threshold_history_maxlen must be int >= 1, got "
                f"{self.conformal_threshold_history_maxlen!r}"
            )
        if self.conformal_embargo_gap < self.conformal_effective_horizon_sessions:
            raise ValueError(
                f"conformal_embargo_gap ({self.conformal_embargo_gap}) must be >= "
                "conformal_effective_horizon_sessions "
                f"({self.conformal_effective_horizon_sessions})"
            )
        if self.conformal_min_block_selections < 1:
            raise ValueError("conformal_min_block_selections must be >= 1")
        if self.conformal_max_block_rows is not None:
            if (
                isinstance(self.conformal_max_block_rows, bool)
                or not isinstance(self.conformal_max_block_rows, int)
                or self.conformal_max_block_rows < 1
                or self.conformal_max_block_rows > INT64_MAX
            ):
                raise ValueError(
                    f"conformal_max_block_rows must be int in [1, {INT64_MAX}] or None, got "
                    f"{self.conformal_max_block_rows!r}"
                )
            if self.conformal_max_block_rows < self.conformal_min_block_selections:
                raise ValueError(
                    f"conformal_max_block_rows ({self.conformal_max_block_rows}) < "
                    f"conformal_min_block_selections ({self.conformal_min_block_selections})"
                )
        min_cert = min_zero_loss_certifiable_blocks(self.conformal_alpha, self.conformal_delta)
        eff_min_ready = (
            min_cert
            if self.conformal_min_ready_blocks is None
            else int(self.conformal_min_ready_blocks)
        )
        if eff_min_ready < min_cert:
            raise ValueError(
                f"conformal_min_ready_blocks ({eff_min_ready}) < minimum {min_cert} blocks "
                f"required to certify zero loss at alpha={self.conformal_alpha}, "
                f"delta={self.conformal_delta}"
            )
        if self.conformal_max_blocks < eff_min_ready:
            raise ValueError(
                f"conformal_max_blocks ({self.conformal_max_blocks}) < "
                f"conformal_min_ready_blocks ({eff_min_ready}); window cannot certify zero loss "
                f"at alpha={self.conformal_alpha}, delta={self.conformal_delta} "
                f"(need >= {min_cert} blocks)"
            )
        object.__setattr__(self, "conformal_min_ready_blocks", eff_min_ready)
        if self.corroboration_gain < 0.0:
            raise ValueError("corroboration_gain must be finite >= 0")
        if not (0.0 <= self.hard_gross_floor_min < 1.0):
            raise ValueError(
                f"hard_gross_floor_min must lie in [0.0, 1.0), got {self.hard_gross_floor_min}"
            )
        if not (0.0 < self.elevated_threshold < self.break_threshold <= 1.0):
            raise ValueError("Require 0 < elevated_threshold < break_threshold <= 1.0")
        if self.ttt_brake_power <= 0.0 or self.exposure_brake_power <= 0.0:
            raise ValueError("ttt_brake_power and exposure_brake_power must be finite > 0")
        if self.nonfinite_policy not in ("raise", "abstain"):
            raise ValueError(
                f"nonfinite_policy must be 'raise' or 'abstain', got {self.nonfinite_policy!r}"
            )
        w_tuple = (self.w_edet, self.w_turb, self.w_entropy, self.w_conf)
        if any(w < 0.0 or not math.isfinite(w) for w in w_tuple) or max(w_tuple) <= 0.0:
            raise ValueError("Channel weights must be finite >= 0 with positive max")


@dataclass(frozen=True)
class KillSwitchDecision:
    """Deterministic, auditable causal control decision from ``RegimeShiftKillSwitch``."""

    decision_ts_ns: int
    step_index: int
    ttt_lr_scale: float
    gross_exposure_cap: float
    regime_alert_level: RegimeAlertLevel
    combined_stress: float
    s_edet: float
    s_turb: float
    s_entropy: float
    s_conf: float
    edet_sr_max_ratio: float
    edet_last_e_value: float
    edet_alarm_active: bool
    turbulence_d: float | None
    turbulence_zscore: float
    router_entropy_norm: float
    conformal_risk_ucb: float | None
    conformal_violation: bool
    flash_crash_triggered: bool
    dominant_channel: str
    n_pending_immature: int
    conformal_online_threshold: float
    ttt_momentum_scale: float = 1.0
    router_entropy_ema: float = 0.0
    spurious_collapse_detected: bool = False
    request_fast_weight_reset: bool = False
    nonfinite_failsafe_triggered: bool = False
    turbulence_ready: bool = False
    conformal_ready: bool = False
    conformal_n_blocks: int = 0
    conformal_decision_id: int | None = None
    conformal_decision_selected: bool | None = None
    conformal_decision_propensity: float | None = None
    conformal_decision_threshold: float | None = None


@dataclass(frozen=True)
class _PendingEBet:
    start_ts_ns: int
    matured_ts_ns: int
    delivered_avail_ts_ns: int
    loss_payload: Any  # Deliberately uninspected until max(matured, delivered) <= decision_ts!
    var_loss: float
    es_loss: float
    arrival_seq: int = 0

    @property
    def observable_ts_ns(self) -> int:
        return max(self.matured_ts_ns, self.delivered_avail_ts_ns)


@dataclass(frozen=True)
class _PendingConformalObs:
    emit_ts_ns: int
    matured_ts_ns: int
    delivered_avail_ts_ns: int
    session_id: int
    selected: bool
    loss_payload: Any  # Deliberately uninspected until max(matured, delivered) <= decision_ts!
    include_prob: float
    decision_id: int | None
    session_bucket: int = 0
    expected_selected: int | None = None
    expected_rows: int | None = None
    external_decision_id: tuple[str, int | str] | None = None
    arrival_seq: int = 0

    @property
    def observable_ts_ns(self) -> int:
        return max(self.matured_ts_ns, self.delivered_avail_ts_ns)


@dataclass(frozen=True)
class _SessionConformalAgg:
    """Immutable per-session-bucket Neumaier-compensated selective risk accumulator."""

    n_rows: int = 0
    n_selected: int = 0
    err_sum: float = 0.0
    err_comp: float = 0.0
    n_ext_rows: int = 0
    n_ext_selected: int = 0
    ext_expected_selected: int | None = None
    ext_expected_rows: int | None = None
    has_unverified_external: bool = False
    ext_completeness_conflict: bool = False

    def add(
        self,
        selected: bool,
        loss: float,
        *,
        is_external: bool = False,
        expected_selected: int | None = None,
        expected_rows: int | None = None,
        has_external_id: bool = False,
    ) -> _SessionConformalAgg:
        n_ext_r = self.n_ext_rows + (1 if is_external else 0)
        n_ext_s = self.n_ext_selected + (1 if (is_external and selected) else 0)
        exp_sel = self.ext_expected_selected
        exp_rows = self.ext_expected_rows
        unverified = self.has_unverified_external
        conflict = self.ext_completeness_conflict

        if is_external:
            # Pass 6A P0.1: Certified external feeds require BOTH expected_selected AND a stable
            # external_decision_id so replaying winning rows can never forge completeness!
            if expected_selected is None or not has_external_id:
                unverified = True
            if expected_selected is not None:
                if exp_sel is not None and exp_sel != expected_selected:
                    conflict = True
                else:
                    exp_sel = expected_selected
            if expected_rows is not None:
                if exp_rows is not None and exp_rows != expected_rows:
                    conflict = True
                else:
                    exp_rows = expected_rows
            if exp_sel is not None and n_ext_s > exp_sel:
                conflict = True
            if exp_rows is not None and n_ext_r > exp_rows:
                conflict = True
            if exp_sel is not None and exp_rows is not None and exp_rows < exp_sel:
                conflict = True

        if not selected:
            return _SessionConformalAgg(
                n_rows=self.n_rows + 1,
                n_selected=self.n_selected,
                err_sum=self.err_sum,
                err_comp=self.err_comp,
                n_ext_rows=n_ext_r,
                n_ext_selected=n_ext_s,
                ext_expected_selected=exp_sel,
                ext_expected_rows=exp_rows,
                has_unverified_external=unverified,
                ext_completeness_conflict=conflict,
            )
        t = self.err_sum + loss
        if abs(self.err_sum) >= abs(loss):
            c = self.err_comp + ((self.err_sum - t) + loss)
        else:
            c = self.err_comp + ((loss - t) + self.err_sum)
        return _SessionConformalAgg(
            n_rows=self.n_rows + 1,
            n_selected=self.n_selected + 1,
            err_sum=t,
            err_comp=c,
            n_ext_rows=n_ext_r,
            n_ext_selected=n_ext_s,
            ext_expected_selected=exp_sel,
            ext_expected_rows=exp_rows,
            has_unverified_external=unverified,
            ext_completeness_conflict=conflict,
        )

    def with_conflict(self) -> _SessionConformalAgg:
        return _SessionConformalAgg(
            n_rows=self.n_rows,
            n_selected=self.n_selected,
            err_sum=self.err_sum,
            err_comp=self.err_comp,
            n_ext_rows=self.n_ext_rows,
            n_ext_selected=self.n_ext_selected,
            ext_expected_selected=self.ext_expected_selected,
            ext_expected_rows=self.ext_expected_rows,
            has_unverified_external=self.has_unverified_external,
            ext_completeness_conflict=True,
        )

    @property
    def total_err(self) -> float:
        return float(self.err_sum + self.err_comp)


def _validate_external_decision_id(
    value: Any, name: str = "conformal_external_decision_id"
) -> tuple[str, int | str]:
    """Validate stable external trade identity (non-empty ``str`` or exact signed int64)."""
    if type(value) is str:
        if not value.strip():
            raise ValueError(f"{name} string must be non-empty")
        return ("s", value)
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a non-empty str or exact signed int64, got {type(value).__name__}"
        )
    return ("i", _validate_strict_int64_scalar(value, name))


_MISSING = object()


def _safe_to_float(val: Any) -> float:
    """Convert numeric payload to FP64 float without leaking ``OverflowError``."""
    try:
        return float(val)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _safe_payload_desc(val: Any) -> str:
    """Bounded diagnostic formatter immune to Python 4,300-digit int-to-str limits (P0.4)."""
    if isinstance(val, int) and not isinstance(val, bool):
        if val.bit_length() > 256:
            return f"<int bit_length={val.bit_length()}>"
        return str(val)
    try:
        rep = repr(val)
    except Exception:
        return f"<{type(val).__name__}>"
    if len(rep) > 128:
        return f"{rep[:125]}..."
    return rep


def _validate_strict_nonneg_int64(value: Any, name: str) -> int:
    """Validate non-negative signed int64 scalar strictly excluding bool and Enum."""
    iv = _validate_strict_int64_scalar(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _safe_int_repr_rkt(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _validate_strict_int64_scalar(value: Any, name: str) -> int:
    """Validate signed int64 scalar (excludes bool, Enum, timedelta64, uint64, out-of-range)."""
    if type(value) is int:
        iv = value
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
        iv = int(value)
    else:
        raise TypeError(f"{name} must be signed int64, got {type(value).__name__}")
    if iv == INT64_MIN or iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(
            f"{name}={_safe_int_repr_rkt(iv)} out of valid signed int64 range "
            f"({INT64_MIN}, {INT64_MAX}]"
        )
    return iv


class _IntervalAVLNode:
    """Balanced AVL node for O(log N) disjoint half-open interval ``[start, end)`` tracking."""

    __slots__ = ("end", "height", "left", "right", "start")

    def __init__(self, start: int, end: int) -> None:
        self.start: int = start
        self.end: int = end
        self.height: int = 1
        self.left: _IntervalAVLNode | None = None
        self.right: _IntervalAVLNode | None = None


class _DisjointIntervalTree:
    """O(log N) ordered AVL set of disjoint intervals ``[start, end)`` (Pass 5A P1.3)."""

    __slots__ = ("_root", "_size")

    def __init__(self) -> None:
        self._root: _IntervalAVLNode | None = None
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @staticmethod
    def _h(node: _IntervalAVLNode | None) -> int:
        return 0 if node is None else node.height

    @classmethod
    def _update_h(cls, node: _IntervalAVLNode) -> None:
        hl = cls._h(node.left)
        hr = cls._h(node.right)
        node.height = (hl if hl >= hr else hr) + 1

    @classmethod
    def _rot_left(cls, z: _IntervalAVLNode) -> _IntervalAVLNode:
        y = z.right
        if y is None:
            raise RuntimeError("AVL left-rotate invariant violated: z.right is None")
        z.right = y.left
        y.left = z
        cls._update_h(z)
        cls._update_h(y)
        return y

    @classmethod
    def _rot_right(cls, z: _IntervalAVLNode) -> _IntervalAVLNode:
        y = z.left
        if y is None:
            raise RuntimeError("AVL right-rotate invariant violated: z.left is None")
        z.left = y.right
        y.right = z
        cls._update_h(z)
        cls._update_h(y)
        return y

    @classmethod
    def _rebalance(cls, node: _IntervalAVLNode) -> _IntervalAVLNode:
        cls._update_h(node)
        bal = cls._h(node.left) - cls._h(node.right)
        if bal > 1:
            if node.left is None:
                raise RuntimeError("AVL rebalance invariant violated: node.left is None")
            if cls._h(node.left.left) < cls._h(node.left.right):
                node.left = cls._rot_left(node.left)
            return cls._rot_right(node)
        if bal < -1:
            if node.right is None:
                raise RuntimeError("AVL rebalance invariant violated: node.right is None")
            if cls._h(node.right.right) < cls._h(node.right.left):
                node.right = cls._rot_right(node.right)
            return cls._rot_left(node)
        return node

    def find_overlap(self, start: int, end: int) -> tuple[int, int] | None:
        """Return an overlapping interval ``(s, e)`` in O(log N) if any exists, else ``None``."""
        pred: _IntervalAVLNode | None = None
        succ: _IntervalAVLNode | None = None
        cur = self._root
        while cur is not None:
            if cur.start == start:
                return (cur.start, cur.end)
            if cur.start < start:
                pred = cur
                cur = cur.right
            else:
                succ = cur
                cur = cur.left
        if pred is not None and pred.end > start:
            return (pred.start, pred.end)
        if succ is not None and succ.start < end:
            return (succ.start, succ.end)
        return None

    def insert(self, start: int, end: int) -> None:
        """Insert a disjoint interval ``[start, end)`` in O(log N)."""
        inserted = False

        def _ins(node: _IntervalAVLNode | None) -> _IntervalAVLNode:
            nonlocal inserted
            if node is None:
                inserted = True
                return _IntervalAVLNode(start, end)
            if start < node.start:
                node.left = _ins(node.left)
            elif start > node.start:
                node.right = _ins(node.right)
            else:
                node.end = end
                return node
            return self._rebalance(node)

        self._root = _ins(self._root)
        if inserted:
            self._size += 1

    def remove(self, start: int) -> bool:
        """Remove interval keyed by ``start`` in O(log N)."""
        removed = False

        def _pop_min(node: _IntervalAVLNode) -> tuple[_IntervalAVLNode | None, _IntervalAVLNode]:
            if node.left is None:
                return node.right, node
            node.left, min_n = _pop_min(node.left)
            return self._rebalance(node), min_n

        def _del(node: _IntervalAVLNode | None) -> _IntervalAVLNode | None:
            nonlocal removed
            if node is None:
                return None
            if start < node.start:
                node.left = _del(node.left)
            elif start > node.start:
                node.right = _del(node.right)
            else:
                removed = True
                if node.left is None:
                    return node.right
                if node.right is None:
                    return node.left
                new_right, succ = _pop_min(node.right)
                succ.left = node.left
                succ.right = new_right
                return self._rebalance(succ)
            return self._rebalance(node)

        self._root = _del(self._root)
        if removed:
            self._size -= 1
        return removed

    def pop_prefix_le_end(self, cutoff: int) -> list[tuple[int, int]]:
        """Pop all disjoint intervals with ``end <= cutoff`` in O(k log N) ascending order."""
        popped: list[tuple[int, int]] = []
        while self._root is not None:
            cur = self._root
            while cur.left is not None:
                cur = cur.left
            if cur.end > cutoff:
                break
            popped.append((cur.start, cur.end))
            self.remove(cur.start)
        return popped


class RegimeShiftKillSwitch:
    """Strictly causal streaming governor protecting live TTT memory & portfolio gross exposure."""

    def __init__(self, config: KillSwitchConfig | None = None) -> None:
        self.config = KillSwitchConfig() if config is None else config
        self.reset()

    def reset(self) -> None:
        """Reset all streaming causal state cleanly."""
        cfg = self.config
        self._step_index: int = 0
        self._last_emitted_ts_ns: int | None = None
        self._last_updated_ts_ns: int | None = None
        self._last_event_ts_ns: int | None = None
        self._pending_split_quarantine: bool = False

        # Detector 1: Multi-detector uncapped log-space Shiryaev-Roberts E-Detector
        # Chronological disjoint interval state (P0-B2-Add1) + O(log N) min-heap queue (New P1-B2-5)
        n_det = len(cfg.sr_gammas)
        self._sr_weights = np.full(n_det, 1.0 / float(n_det), dtype=np.float64)
        log_thresh_val = math.log(float(cfg.sr_a_min)) - math.log(1.0 / float(n_det))
        self._sr_log_thresholds = np.full(n_det, log_thresh_val, dtype=np.float64)
        self._sr_base_log_r = np.full(n_det, -math.inf, dtype=np.float64)
        self._sr_base_boundary_breach: bool = False
        self._sr_base_max_matured_ts_ns: int | None = None
        # Sorted disjoint applied intervals: (start_ts, matured_ts, log_e_vec, max_disp_e, breach)
        # Parallel _edet_applied_starts enables O(log N) bisect checks & O(1) delta journaling!
        self._edet_applied_intervals: list[tuple[int, int, np.ndarray, float, bool]] = []
        self._edet_applied_starts: list[int] = []
        # Prospectively committed disjoint WWZ26 intervals (open + pending + applied) in O(log N)
        # AVL tree for logarithmic predecessor lookup, insertion & compaction (Pass 5A P1.3)!
        self._edet_committed_tree = _DisjointIntervalTree()
        self._edet_committed_prefix_end: int | None = None
        self._sr_log_r = np.full(n_det, -math.inf, dtype=np.float64)
        self._edet_last_e_value: float = 1.0
        self._edet_boundary_breach: bool = False
        self._edet_last_matured_ts_ns: int | None = None
        # Min-heap of (observable_ts_ns, seq, _PendingEBet)
        self._edet_pending: list[tuple[int, int, _PendingEBet]] = []
        self._edet_pending_seqs: set[int] = set()
        self._edet_pending_starts_heap: list[tuple[int, int]] = []
        self._edet_forecasts: dict[int, tuple[int, int, float, float]] = {}
        self._edet_forecasts_starts_heap: list[tuple[int, int]] = []
        self._next_forecast_id: int = 1
        self._next_pending_seq: int = 1

        # Detector 2: Strictly lagged Mahalanobis Turbulence with coordinate-safe equilibration
        self._obs_dim: int | None = None
        self._obs_history: deque[np.ndarray] = deque(maxlen=cfg.turb_window)
        self._turb_log_stats = WelfordOnlineStats()
        self._last_turb_d: float | None = None
        self._last_turb_z: float = 0.0
        self._last_turb_ready: bool = False

        # Detector 3: Router entropy + SAR/DeYO EMA tracker
        self._last_router_entropy: float = 0.0
        self._router_entropy_ema: float | None = None
        self._router_obs_count: int = 0

        # Detector 4: Phase-invariant session-embargoed selective conformal risk UCB + CA-OCRC
        # Keyed strictly by authoritative session_bucket ordinal (P0.6), with conservative
        # survival-bias accounting for unsettled/overdue decisions (P0.7)!
        self._conf_pending: list[tuple[int, int, _PendingConformalObs]] = []
        self._conf_session_aggs: dict[int, _SessionConformalAgg] = {}
        self._conf_cached_sess_ids: np.ndarray | None = None
        self._conf_cached_phase_blocks: list[list[np.ndarray]] = []
        # dec_id -> (emit_ts, sel, pi, lam, emit_sess, earliest_mat, bucket)
        self._conf_open_decisions: dict[int, tuple[int, bool, float, float, int, int, int]] = {}
        self._conf_bucket_open_ids: dict[int, set[int]] = {}
        self._conf_open_mat_heap: list[tuple[int, int, int]] = []
        self._conf_overdue_buckets: set[int] = set()
        self._conf_inflight_ids: set[int] = set()
        # Pass 6A P0.1: Per-bucket settled external trade identities for idempotent replay!
        # bucket -> {ext_id_key: (selected, loss, emit_ts, matured_ts, quarantined)}
        self._conf_ext_settled_ids: dict[
            int, dict[tuple[str, int | str], tuple[bool, float, int, int, bool]]
        ] = {}
        # Trusted calendar day_bucket -> session_id metadata binding (P1-B2-6 / P0.6)
        self._day_bucket_to_session: dict[int, int] = {}
        self._day_bucket_order: deque[int] = deque()
        self._last_conf_emit_day_bucket: int | None = None
        self._last_conf_emit_session_id: int | None = None
        # Latched direct conformal UCB (New P0-B2-2 / P0.5): persists until scored-block update!
        self._latched_direct_ucb: float | None = None
        self._last_conf_ucb: float | None = None
        self._last_conf_stream_ucb: float | None = None
        self._last_conf_ready: bool = False
        self._last_conf_n_blocks: int = 0
        self._conf_cert_dirty: bool = False
        self._last_conf_invalidated: bool = False
        self._ca_ocrc = CAOCRCController(
            alpha=cfg.conformal_alpha,
            init_threshold=0.5,
            step_size=cfg.conformal_step_size,
            exploration_prob=cfg.conformal_exploration_prob,
            seed=cfg.conformal_seed,
        )

    def _begin_step_journal(self, *, save_rng: bool) -> dict[str, Any]:
        """O(1) delta rollback journal (New P0-B2-1 / New P1-B2-5 / Pass 6A P1.2)."""
        ca = self._ca_ocrc
        return {
            "scalars": (
                self._step_index,
                self._last_emitted_ts_ns,
                self._last_updated_ts_ns,
                self._last_event_ts_ns,
                self._pending_split_quarantine,
                self._sr_base_log_r.copy(),
                self._sr_base_boundary_breach,
                self._sr_base_max_matured_ts_ns,
                self._edet_committed_prefix_end,
                self._sr_log_r.copy(),
                self._edet_last_e_value,
                self._edet_boundary_breach,
                self._edet_last_matured_ts_ns,
                self._next_forecast_id,
                self._next_pending_seq,
                self._obs_dim,
                copy.copy(self._turb_log_stats),
                self._last_turb_d,
                self._last_turb_z,
                self._last_turb_ready,
                self._last_router_entropy,
                self._router_entropy_ema,
                self._router_obs_count,
                self._conf_cached_sess_ids,
                self._conf_cached_phase_blocks,
                self._last_conf_emit_day_bucket,
                self._last_conf_emit_session_id,
                self._latched_direct_ucb,
                self._last_conf_ucb,
                self._last_conf_stream_ucb,
                self._last_conf_ready,
                self._last_conf_n_blocks,
                self._conf_cert_dirty,
                self._last_conf_invalidated,
            ),
            "ca_scalars": (
                ca.threshold,
                list(ca._pending),
                ca._next_decision_id,
                ca._last_clock_ts_ns,
                ca.n_matured_updates,
                ca.n_decisions,
                ca.n_selected,
                ca.n_explored,
                ca.last_ipw_weight,
                ca.ipw_weight_sum,
                len(ca.threshold_history),
                copy.deepcopy(ca._rng.bit_generator.state) if save_rng else None,
            ),
            # O(mutations_this_step) delta logs for applied/committed intervals (ZERO O(N) copy!)
            "edet_applied_inserted": [],
            "edet_applied_compacted": [],
            "edet_committed_inserted": [],
            "edet_committed_compacted": [],
            "edet_pushed_seqs": [],
            "edet_popped": [],
            "edet_starts_popped": [],
            "conf_pushed_seqs": [],
            "conf_popped": [],
            "obs_appended": False,
            "obs_evicted": None,
            "sess_deltas": {},
            "ext_settled_deltas": {},
            "open_dec_deltas": {},
            "bucket_open_deltas": {},
            "open_mat_pushed": [],
            "open_mat_popped": [],
            "overdue_deltas": {},
            "ca_rec_deltas": {},
            "inflight_deltas": {},
            "day_map_deltas": {},
            "day_order_added": 0,
            "day_order_evicted": [],
        }

    def _rollback_step_journal(self, journal: dict[str, Any]) -> None:
        """Restore exact pre-step state in O(mutations_this_step) time."""
        (
            self._step_index,
            self._last_emitted_ts_ns,
            self._last_updated_ts_ns,
            self._last_event_ts_ns,
            self._pending_split_quarantine,
            self._sr_base_log_r,
            self._sr_base_boundary_breach,
            self._sr_base_max_matured_ts_ns,
            self._edet_committed_prefix_end,
            self._sr_log_r,
            self._edet_last_e_value,
            self._edet_boundary_breach,
            self._edet_last_matured_ts_ns,
            self._next_forecast_id,
            self._next_pending_seq,
            self._obs_dim,
            self._turb_log_stats,
            self._last_turb_d,
            self._last_turb_z,
            self._last_turb_ready,
            self._last_router_entropy,
            self._router_entropy_ema,
            self._router_obs_count,
            self._conf_cached_sess_ids,
            self._conf_cached_phase_blocks,
            self._last_conf_emit_day_bucket,
            self._last_conf_emit_session_id,
            self._latched_direct_ucb,
            self._last_conf_ucb,
            self._last_conf_stream_ucb,
            self._last_conf_ready,
            self._last_conf_n_blocks,
            self._conf_cert_dirty,
            self._last_conf_invalidated,
        ) = journal["scalars"]

        # Undo applied-interval delta mutations in strict reverse order:
        # restore compacted prefix FIRST, THEN remove items inserted during this step!
        if journal["edet_applied_compacted"]:
            comp = journal["edet_applied_compacted"]
            self._edet_applied_intervals[:0] = comp
            self._edet_applied_starts[:0] = [rec[0] for rec in comp]
        for ins_start in reversed(journal["edet_applied_inserted"]):
            pos = bisect.bisect_left(self._edet_applied_starts, ins_start)
            if pos < len(self._edet_applied_starts) and self._edet_applied_starts[pos] == ins_start:
                self._edet_applied_starts.pop(pos)
                self._edet_applied_intervals.pop(pos)

        # Undo committed-interval AVL tree delta mutations in strict reverse order (P1.3)
        for comp_s, comp_e in journal["edet_committed_compacted"]:
            self._edet_committed_tree.insert(comp_s, comp_e)
        for ins_start, _ins_end in reversed(journal["edet_committed_inserted"]):
            self._edet_committed_tree.remove(ins_start)

        edet_pushed = set(journal["edet_pushed_seqs"])
        edet_popped = journal["edet_popped"]
        edet_starts_popped = journal["edet_starts_popped"]
        if edet_pushed or edet_popped or edet_starts_popped:
            if edet_pushed:
                self._edet_pending = [
                    entry for entry in self._edet_pending if entry[1] not in edet_pushed
                ]
                self._edet_pending_seqs.difference_update(edet_pushed)
                heapq.heapify(self._edet_pending)
                # P1.2: Remove rolled-back seqs from starts heap too (ZERO leak on repeated fails!)
                self._edet_pending_starts_heap = [
                    entry for entry in self._edet_pending_starts_heap if entry[1] not in edet_pushed
                ]
                heapq.heapify(self._edet_pending_starts_heap)
            for entry in edet_popped:
                if entry[1] not in edet_pushed:
                    heapq.heappush(self._edet_pending, entry)
                    self._edet_pending_seqs.add(entry[1])
            # Pass 6A P1.2: Restore ONLY actually-popped start-heap entries (NEVER duplicate!)
            for s_entry in edet_starts_popped:
                if s_entry[1] not in edet_pushed:
                    heapq.heappush(self._edet_pending_starts_heap, s_entry)

        conf_pushed = set(journal["conf_pushed_seqs"])
        conf_popped = journal["conf_popped"]
        if conf_pushed or conf_popped:
            if conf_pushed:
                self._conf_pending = [
                    entry for entry in self._conf_pending if entry[1] not in conf_pushed
                ]
                heapq.heapify(self._conf_pending)
            for entry in conf_popped:
                if entry[1] not in conf_pushed:
                    heapq.heappush(self._conf_pending, entry)

        if journal["obs_appended"]:
            self._obs_history.pop()
            if journal["obs_evicted"] is not None:
                self._obs_history.appendleft(journal["obs_evicted"])

        for k, prev in journal["sess_deltas"].items():
            if prev is _MISSING:
                self._conf_session_aggs.pop(k, None)
            else:
                self._conf_session_aggs[k] = prev

        for (b_key, ext_id_k), prev_ext in journal["ext_settled_deltas"].items():
            if prev_ext is _MISSING:
                emap = self._conf_ext_settled_ids.get(b_key)
                if emap is not None:
                    emap.pop(ext_id_k, None)
                    if not emap:
                        del self._conf_ext_settled_ids[b_key]
            else:
                self._conf_ext_settled_ids.setdefault(b_key, {})[ext_id_k] = prev_ext

        for k, prev in journal["open_dec_deltas"].items():
            if prev is _MISSING:
                self._conf_open_decisions.pop(k, None)
            else:
                self._conf_open_decisions[k] = prev

        for (b_key, dec_id), was_present in journal["bucket_open_deltas"].items():
            if was_present:
                self._conf_bucket_open_ids.setdefault(b_key, set()).add(dec_id)
            else:
                bset = self._conf_bucket_open_ids.get(b_key)
                if bset is not None:
                    bset.discard(dec_id)
                    if not bset:
                        del self._conf_bucket_open_ids[b_key]

        mat_pushed = set(journal["open_mat_pushed"])
        mat_popped = journal["open_mat_popped"]
        if mat_pushed or mat_popped:
            if mat_pushed:
                self._conf_open_mat_heap = [
                    entry for entry in self._conf_open_mat_heap if entry not in mat_pushed
                ]
                heapq.heapify(self._conf_open_mat_heap)
            for entry in mat_popped:
                if entry not in mat_pushed:
                    heapq.heappush(self._conf_open_mat_heap, entry)

        for b_key, was_overdue in journal["overdue_deltas"].items():
            if was_overdue:
                self._conf_overdue_buckets.add(b_key)
            else:
                self._conf_overdue_buckets.discard(b_key)

        # New P0-B2-1: Restore exact pre-step membership for every touched inflight ID!
        for k, was_present in journal["inflight_deltas"].items():
            if was_present:
                self._conf_inflight_ids.add(k)
            else:
                self._conf_inflight_ids.discard(k)

        for _ in range(journal["day_order_added"]):
            self._day_bucket_order.pop()
        for day_ev in reversed(journal["day_order_evicted"]):
            self._day_bucket_order.appendleft(day_ev)
        for k, prev in journal["day_map_deltas"].items():
            if prev is _MISSING:
                self._day_bucket_to_session.pop(k, None)
            else:
                self._day_bucket_to_session[k] = prev

        (
            ca_th,
            ca_pend,
            ca_nid,
            ca_last_clk,
            ca_nm,
            ca_nd,
            ca_ns,
            ca_ne,
            ca_lipw,
            ca_sipw,
            ca_hlen,
            ca_rng_state,
        ) = journal["ca_scalars"]
        ca = self._ca_ocrc
        ca.threshold = ca_th
        ca._pending = ca_pend
        ca._next_decision_id = ca_nid
        ca._last_clock_ts_ns = ca_last_clk
        ca.n_matured_updates = ca_nm
        ca.n_decisions = ca_nd
        ca.n_selected = ca_ns
        ca.n_explored = ca_ne
        ca.last_ipw_weight = ca_lipw
        ca.ipw_weight_sum = ca_sipw
        del ca.threshold_history[ca_hlen:]
        for k, prev in journal["ca_rec_deltas"].items():
            if prev is _MISSING:
                ca._recorded_decisions.pop(k, None)
            else:
                ca._recorded_decisions[k] = prev
        if ca_rng_state is not None:
            ca._rng.bit_generator.state = ca_rng_state

    def _evict_invalid_matured_item(self, exc: _InvalidMaturedItemError) -> None:
        """Retire ONLY the single corrupted matured item after rollback (P1-B2-9 [P0]).

        Leaves all valid siblings queued for exact single commit on retry AND releases any
        identified ``decision_id`` from ``_conf_inflight_ids`` so the caller can correct & retry!
        """
        if exc.kind == "conformal":
            before = len(self._conf_pending)
            self._conf_pending = [entry for entry in self._conf_pending if entry[1] != exc.bad_seq]
            if len(self._conf_pending) != before:
                heapq.heapify(self._conf_pending)
            if exc.decision_id is not None:
                self._conf_inflight_ids.discard(exc.decision_id)
        else:
            before = len(self._edet_pending)
            self._edet_pending = [entry for entry in self._edet_pending if entry[1] != exc.bad_seq]
            self._edet_pending_seqs.discard(exc.bad_seq)
            if len(self._edet_pending) != before:
                heapq.heapify(self._edet_pending)
            before_s = len(self._edet_pending_starts_heap)
            self._edet_pending_starts_heap = [
                entry for entry in self._edet_pending_starts_heap if entry[1] != exc.bad_seq
            ]
            if len(self._edet_pending_starts_heap) != before_s:
                heapq.heapify(self._edet_pending_starts_heap)

    def _trim_threshold_history(self) -> None:
        """Bound ``CAOCRCController.threshold_history`` retention on commit (New P1-B2-5)."""
        maxlen = int(self.config.conformal_threshold_history_maxlen)
        hist = self._ca_ocrc.threshold_history
        if len(hist) > maxlen:
            del hist[:-maxlen]

    def _push_edet_pending(
        self, bet: _PendingEBet, *, journal: dict[str, Any] | None = None
    ) -> int:
        seq = self._next_pending_seq
        self._next_pending_seq += 1
        entry_bet = _PendingEBet(
            start_ts_ns=bet.start_ts_ns,
            matured_ts_ns=bet.matured_ts_ns,
            delivered_avail_ts_ns=bet.delivered_avail_ts_ns,
            loss_payload=bet.loss_payload,
            var_loss=bet.var_loss,
            es_loss=bet.es_loss,
            arrival_seq=seq,
        )
        heapq.heappush(self._edet_pending, (entry_bet.observable_ts_ns, seq, entry_bet))
        self._edet_pending_seqs.add(seq)
        heapq.heappush(self._edet_pending_starts_heap, (entry_bet.start_ts_ns, seq))
        if journal is not None:
            journal["edet_pushed_seqs"].append(seq)
        return seq

    def _push_conf_pending(
        self, obs: _PendingConformalObs, *, journal: dict[str, Any] | None = None
    ) -> int:
        seq = self._next_pending_seq
        self._next_pending_seq += 1
        entry_obs = _PendingConformalObs(
            emit_ts_ns=obs.emit_ts_ns,
            matured_ts_ns=obs.matured_ts_ns,
            delivered_avail_ts_ns=obs.delivered_avail_ts_ns,
            session_id=obs.session_id,
            selected=obs.selected,
            loss_payload=obs.loss_payload,
            include_prob=obs.include_prob,
            decision_id=obs.decision_id,
            session_bucket=obs.session_bucket,
            expected_selected=obs.expected_selected,
            expected_rows=obs.expected_rows,
            external_decision_id=obs.external_decision_id,
            arrival_seq=seq,
        )
        heapq.heappush(self._conf_pending, (entry_obs.observable_ts_ns, seq, entry_obs))
        if journal is not None:
            journal["conf_pushed_seqs"].append(seq)
        return seq

    def _journal_inflight_touch(self, journal: dict[str, Any] | None, dec_id: int) -> None:
        if journal is not None and dec_id not in journal["inflight_deltas"]:
            journal["inflight_deltas"][dec_id] = dec_id in self._conf_inflight_ids

    def _register_open_conformal_decision(
        self,
        *,
        dec_id: int,
        emit_ts: int,
        sel: bool,
        pi: float,
        lam: float,
        emit_sess: int,
        earliest_mat: int,
        session_bucket: int,
        journal: dict[str, Any] | None = None,
    ) -> None:
        if journal is not None:
            if dec_id not in journal["open_dec_deltas"]:
                journal["open_dec_deltas"][dec_id] = self._conf_open_decisions.get(dec_id, _MISSING)
            bk_key = (session_bucket, dec_id)
            if bk_key not in journal["bucket_open_deltas"]:
                bset_prev = self._conf_bucket_open_ids.get(session_bucket)
                journal["bucket_open_deltas"][bk_key] = bool(bset_prev and dec_id in bset_prev)
        self._conf_open_decisions[dec_id] = (
            emit_ts,
            sel,
            pi,
            lam,
            emit_sess,
            earliest_mat,
            session_bucket,
        )
        self._conf_bucket_open_ids.setdefault(session_bucket, set()).add(dec_id)
        mat_entry = (earliest_mat, dec_id, session_bucket)
        heapq.heappush(self._conf_open_mat_heap, mat_entry)
        if journal is not None:
            journal["open_mat_pushed"].append(mat_entry)
        # Pass 6A P0.2: Adding an open decision to an already-settled or overdue bucket MUST
        # invalidate the cached certificate immediately!
        if (
            session_bucket in self._conf_session_aggs
            or session_bucket in self._conf_overdue_buckets
        ):
            self._conf_cert_dirty = True

    def _retire_open_conformal_decision(
        self,
        dec_id: int,
        *,
        journal: dict[str, Any] | None = None,
    ) -> tuple[int, bool, float, float, int, int, int] | None:
        rec = self._conf_open_decisions.get(dec_id)
        if rec is None:
            return None
        b_key = rec[6]
        if journal is not None:
            if dec_id not in journal["open_dec_deltas"]:
                journal["open_dec_deltas"][dec_id] = rec
            bk_key = (b_key, dec_id)
            if bk_key not in journal["bucket_open_deltas"]:
                bset_prev = self._conf_bucket_open_ids.get(b_key)
                journal["bucket_open_deltas"][bk_key] = bool(bset_prev and dec_id in bset_prev)
        self._conf_open_decisions.pop(dec_id, None)
        bset = self._conf_bucket_open_ids.get(b_key)
        if bset is not None:
            bset.discard(dec_id)
            if not bset:
                del self._conf_bucket_open_ids[b_key]
                if b_key in self._conf_overdue_buckets:
                    if journal is not None and b_key not in journal["overdue_deltas"]:
                        journal["overdue_deltas"][b_key] = True
                    self._conf_overdue_buckets.discard(b_key)
        self._conf_cert_dirty = True
        return rec

    def _default_conformal_horizon_ns(self) -> int:
        cfg = self.config
        if cfg.conformal_min_horizon_ns is not None:
            return int(cfg.conformal_min_horizon_ns)
        return int(cfg.conformal_effective_horizon_sessions) * NS_PER_DAY

    def _canonical_session_bucket(self, emit_ts_ns: int) -> int:
        """Map UTC ns emission clock to its authoritative calendar session bucket (P1-B2-6).

        For exchange markets (``US_EQ`` / ``CN_A``), verifies the local date against the real
        exchange calendar (``XNYS`` 1926–2026 minus pre-1970 regular holidays; ``XSHG``
        1990-12-19–2026) and rejects weekends, holidays, and unverified dates fail-closed!
        """
        mkt = self.config.conformal_session_market_id
        if mkt is None or mkt == MarketId.CRYPTO_24X7:
            return int(emit_ts_ns // NS_PER_DAY)
        sec, rem = divmod(int(emit_ts_ns), 1_000_000_000)
        utc_dt = dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
            seconds=sec, microseconds=rem // 1_000
        )
        local_date = (
            utc_dt.astimezone(_TZ_NY).date()
            if mkt == MarketId.US_EQ
            else utc_dt.astimezone(_TZ_SHANGHAI).date()
        )
        cal_code = "XNYS" if mkt == MarketId.US_EQ else "XSHG"
        _, _, _, _, _, date_to_idx, _ = _load_exchange_session_schedule_ns(cal_code)
        s_idx = date_to_idx.get(local_date)
        if s_idx is None:
            raise ValueError(
                f"NON_SESSION_CONFORMAL_EMISSION: emit_ts_ns={emit_ts_ns} "
                f"({local_date.isoformat()}) is NOT an open {mkt.name} trading session"
            )
        return int(s_idx)

    def _compute_earliest_conformal_maturity(self, emit_ts_ns: int) -> int:
        """Compute & validate exact earliest conformal maturity BEFORE allocating ID (P1-B2-6)."""
        cfg = self.config
        mkt = cfg.conformal_session_market_id
        if cfg.conformal_min_horizon_ns is not None:
            h_ns = int(cfg.conformal_min_horizon_ns)
            if emit_ts_ns > INT64_MAX - h_ns:
                raise ValueError(
                    f"TEMPORAL_OVERFLOW: emit_ts_ns ({emit_ts_ns}) + conformal_min_horizon_ns "
                    f"({h_ns}) exceeds INT64_MAX"
                )
            floor_ts = emit_ts_ns + h_ns
            if mkt in (MarketId.US_EQ, MarketId.CN_A):
                # Still enforce that emission itself falls on an open exchange trading session!
                _ = self._canonical_session_bucket(emit_ts_ns)
        elif mkt in (MarketId.US_EQ, MarketId.CN_A):
            s_idx = self._canonical_session_bucket(emit_ts_ns)
            cal_code = "XNYS" if mkt == MarketId.US_EQ else "XSHG"
            _, closes_ns, _, _, _, _, _ = _load_exchange_session_schedule_ns(cal_code)
            target_idx = s_idx + int(cfg.conformal_effective_horizon_sessions)
            if target_idx >= closes_ns.size:
                raise ValueError(
                    f"TARGET_END_EXCEEDS_CALENDAR_HORIZON: {mkt.name} conformal maturity "
                    f"session {target_idx} exceeds verified calendar"
                )
            floor_ts = int(closes_ns[target_idx])
        else:
            h_ns = int(cfg.conformal_effective_horizon_sessions) * NS_PER_DAY
            if emit_ts_ns > INT64_MAX - h_ns:
                raise ValueError(
                    f"TEMPORAL_OVERFLOW: emit_ts_ns ({emit_ts_ns}) + horizon ({h_ns}) "
                    "exceeds INT64_MAX"
                )
            floor_ts = emit_ts_ns + h_ns
        return self._validate_ts(floor_ts, "earliest_conformal_matured_ts_ns")

    def _derive_external_conformal_emit_ts(self, matured_ts_ns: int) -> int:
        """Derive trusted emission timestamp from maturity when external caller omits emit clock."""
        cfg = self.config
        mkt = cfg.conformal_session_market_id
        if cfg.conformal_min_horizon_ns is None and mkt in (MarketId.US_EQ, MarketId.CN_A):
            cal_code = "XNYS" if mkt == MarketId.US_EQ else "XSHG"
            _, closes_ns, _, _, _, _, _ = _load_exchange_session_schedule_ns(cal_code)
            h_sess = int(cfg.conformal_effective_horizon_sessions)
            m_pos = int(np.searchsorted(closes_ns, matured_ts_ns, side="right")) - 1
            s_emit = m_pos - h_sess
            if s_emit < 0:
                raise ValueError(
                    f"UNVERIFIED_CALENDAR_DATE: cannot derive {mkt.name} emission session "
                    f"for matured_ts_ns={matured_ts_ns}"
                )
            return self._validate_ts(int(closes_ns[s_emit]), "derived_conformal_emit_ts_ns")
        h_ns = self._default_conformal_horizon_ns()
        if matured_ts_ns < INT64_MIN + 1 + h_ns:
            raise ValueError(
                f"TEMPORAL_UNDERFLOW: matured_ts_ns ({matured_ts_ns}) - horizon ({h_ns}) "
                "below valid int64 range"
            )
        return self._validate_ts(matured_ts_ns - h_ns, "derived_conformal_emit_ts_ns")

    def _validate_ts(self, ts_ns: int, name: str) -> int:
        if isinstance(ts_ns, (bool, Enum)) or not isinstance(ts_ns, (int, np.integer)):
            raise TypeError(f"{name} must be signed int64 UTC ns, got {type(ts_ns).__name__}")
        val = int(ts_ns)
        if val == INT64_MIN:
            raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
        if val < INT64_MIN or val > INT64_MAX:
            raise ValueError(f"{name}={val} out of signed int64 range ({INT64_MIN}, {INT64_MAX}]")
        if self.config.data_mode == DataMode.MODE_A_PRE2024 and val >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: {name}={val} >= SEAL_CUTOFF_TS_NS"
            )
        return val

    def _check_event_clock(self, ts_ns: int, name: str) -> None:
        """Enforce unified monotonic event clock across ALL public methods (New P0-B2-1)."""
        if self._last_event_ts_ns is not None and ts_ns < self._last_event_ts_ns:
            raise ValueError(
                f"NON_MONOTONIC_EVENT_CLOCK: {name}={ts_ns} < "
                f"last_event_ts_ns={self._last_event_ts_ns}"
            )

    def _validate_session_id(self, session_id: int, name: str = "conformal_session_id") -> int:
        if isinstance(session_id, (bool, Enum)) or not isinstance(session_id, (int, np.integer)):
            raise TypeError(f"{name} must be signed int64, got {type(session_id).__name__}")
        val = int(session_id)
        if val == INT64_MIN or val < INT64_MIN or val > INT64_MAX:
            raise ValueError(
                f"{name}={val} out of valid signed int64 range ({INT64_MIN}, {INT64_MAX}]"
            )
        return val

    def _bind_emit_session_id(
        self,
        emit_ts_ns: int,
        raw_session_id: int | None,
        *,
        journal: dict[str, Any] | None = None,
        is_live_emission: bool = True,
    ) -> tuple[int, int]:
        """Bind caller ``session_id`` metadata & return ``(session_id, authoritative_bucket)``.

        Authoritative aggregation, ordering, and pruning ALWAYS key on ``day_bucket`` (Pass 5A
        P0.6), while caller ``session_id`` metadata preserves exact bindings for live days and
        all outstanding decisions!
        """
        day_bucket = self._canonical_session_bucket(emit_ts_ns)
        sess_val = (
            self._validate_session_id(raw_session_id) if raw_session_id is not None else day_bucket
        )
        existing = self._day_bucket_to_session.get(day_bucket)
        # Preserve exact session_id metadata binding for ALL outstanding decisions on this day!
        if existing is None:
            open_ids = self._conf_bucket_open_ids.get(day_bucket)
            if open_ids:
                first_id = next(iter(open_ids))
                rec_open = self._conf_open_decisions.get(first_id)
                if rec_open is not None:
                    existing = rec_open[4]
        if existing is not None:
            if existing != sess_val:
                raise ValueError(
                    f"CONFLICTING_SESSION_ID_FOR_SESSION_DAY: session day {day_bucket} "
                    f"(emit_ts_ns={emit_ts_ns}) is already bound to session_id={existing}, "
                    f"got {sess_val}"
                )
        else:
            if is_live_emission and self._last_conf_emit_day_bucket is not None:
                if self._last_conf_emit_session_id is None:
                    raise RuntimeError("_last_conf_emit_session_id unexpectedly None")
                if (
                    day_bucket == self._last_conf_emit_day_bucket
                    and sess_val != self._last_conf_emit_session_id
                ):
                    raise ValueError(
                        f"CONFLICTING_SESSION_ID_FOR_SESSION_DAY: session day {day_bucket} "
                        f"is already bound to session_id={self._last_conf_emit_session_id}, "
                        f"got {sess_val}"
                    )
                if (
                    day_bucket > self._last_conf_emit_day_bucket
                    and sess_val < self._last_conf_emit_session_id
                ):
                    raise ValueError(
                        f"NON_MONOTONIC_SESSION_ID_FOR_SESSION_DAY: session_id={sess_val} < "
                        f"previous emission session_id={self._last_conf_emit_session_id}"
                    )
            if journal is not None and day_bucket not in journal["day_map_deltas"]:
                journal["day_map_deltas"][day_bucket] = _MISSING
            self._day_bucket_to_session[day_bucket] = sess_val
            self._day_bucket_order.append(day_bucket)
            if journal is not None:
                journal["day_order_added"] += 1
            # Keep bounded O(1) day-bucket metadata cache (512 most recent session days)
            while len(self._day_bucket_order) > 512:
                ev_day = self._day_bucket_order.popleft()
                ev_val = self._day_bucket_to_session.pop(ev_day, _MISSING)
                if journal is not None:
                    journal["day_order_evicted"].append(ev_day)
                    if ev_day not in journal["day_map_deltas"]:
                        journal["day_map_deltas"][ev_day] = ev_val

        if is_live_emission and (
            self._last_conf_emit_day_bucket is None or day_bucket >= self._last_conf_emit_day_bucket
        ):
            self._last_conf_emit_day_bucket = day_bucket
            self._last_conf_emit_session_id = sess_val
        return sess_val, day_bucket

    def _current_edet_ratio_and_alarm(self) -> tuple[float, bool]:
        max_log_ratio = float(np.max(self._sr_log_r - self._sr_log_thresholds))
        has_posinf = bool(np.any(np.isposinf(self._sr_log_r)))
        alarm = (max_log_ratio >= 0.0) or self._edet_boundary_breach or has_posinf
        if has_posinf or (math.isinf(max_log_ratio) and max_log_ratio > 0.0):
            disp_ratio = float("inf")
        elif max_log_ratio == -math.inf:
            disp_ratio = 0.0
        else:
            disp_ratio = _safe_exp_fp64(max_log_ratio)
        return disp_ratio, alarm

    def _make_nonfinite_abstain_decision(
        self,
        now_ts: int,
        *,
        step_idx: int,
        s_edet: float,
        s_turb: float,
        s_entropy: float,
        s_conf: float,
        conformal_violation: bool,
        flash_crash_triggered: bool,
        spurious_collapse_detected: bool = False,
        request_fast_weight_reset: bool = False,
        dec_id_out: int | None = None,
        dec_sel_out: bool | None = None,
        dec_pi_out: float | None = None,
        dec_thresh_out: float | None = None,
    ) -> KillSwitchDecision:
        """Emit safe full-abstention failsafe with HONEST detector telemetry (P2-B2-New3/P1.8)."""
        cfg = self.config
        disp_ratio, edet_alarm = self._current_edet_ratio_and_alarm()
        return KillSwitchDecision(
            decision_ts_ns=now_ts,
            step_index=step_idx,
            ttt_lr_scale=0.0,
            gross_exposure_cap=float(cfg.hard_gross_floor_min),
            regime_alert_level=RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN,
            combined_stress=1.0,
            s_edet=float(s_edet),
            s_turb=float(s_turb),
            s_entropy=float(s_entropy),
            s_conf=float(s_conf),
            edet_sr_max_ratio=disp_ratio,
            edet_last_e_value=self._edet_last_e_value,
            edet_alarm_active=bool(edet_alarm),
            turbulence_d=self._last_turb_d,
            turbulence_zscore=self._last_turb_z,
            router_entropy_norm=self._last_router_entropy,
            conformal_risk_ucb=self._last_conf_ucb,
            conformal_violation=bool(conformal_violation),
            flash_crash_triggered=bool(flash_crash_triggered),
            dominant_channel="nonfinite_failsafe",
            n_pending_immature=len(self._edet_pending) + len(self._conf_pending),
            conformal_online_threshold=float(self._ca_ocrc.threshold),
            ttt_momentum_scale=0.0,
            router_entropy_ema=(
                0.0 if self._router_entropy_ema is None else self._router_entropy_ema
            ),
            spurious_collapse_detected=bool(spurious_collapse_detected),
            request_fast_weight_reset=bool(request_fast_weight_reset),
            nonfinite_failsafe_triggered=True,
            turbulence_ready=self._last_turb_ready,
            conformal_ready=self._last_conf_ready,
            conformal_n_blocks=self._last_conf_n_blocks,
            conformal_decision_id=dec_id_out,
            conformal_decision_selected=dec_sel_out,
            conformal_decision_propensity=dec_pi_out,
            conformal_decision_threshold=dec_thresh_out,
        )

    def _check_and_reserve_wwz_interval(
        self,
        b_start: int,
        b_mat: int,
        *,
        journal: dict[str, Any] | None = None,
    ) -> None:
        """Reject overlapping WWZ26 intervals prospectively in O(log M) via AVL tree (P1.3)."""
        if (
            self._edet_committed_prefix_end is not None
            and b_start < self._edet_committed_prefix_end
        ):
            raise ValueError(
                f"OVERLAPPING_WWZ26_FORECAST_REJECTED: [{b_start}, {b_mat}] overlaps "
                f"finalized interval ending at {self._edet_committed_prefix_end}"
            )
        overlap = self._edet_committed_tree.find_overlap(b_start, b_mat)
        if overlap is not None:
            raise ValueError(
                f"OVERLAPPING_WWZ26_FORECAST_REJECTED: [{b_start}, {b_mat}] overlaps "
                f"committed interval [{overlap[0]}, {overlap[1]}]"
            )
        self._edet_committed_tree.insert(b_start, b_mat)
        if journal is not None:
            journal["edet_committed_inserted"].append((b_start, b_mat))

    def register_wwz26_forecast(
        self,
        *,
        bet_start_ts_ns: int,
        bet_matured_ts_ns: int,
        var_loss: float,
        es_loss: float,
        register_ts_ns: int | None = None,
    ) -> int:
        """Register a prospective disjoint ``(VaR, ES)`` forecast bound to the event clock.

        Enforces ``register_ts_ns <= bet_start_ts_ns``, ``register_ts_ns >= last_event_ts_ns``
        (``P0-B2-Add2``), AND prospective disjointness in O(log N) (``P0-B2-New3`` / ``P1.3``) so
        overlapping intervals are rejected at registration rather than decided by delivery order!
        """
        b_start = self._validate_ts(bet_start_ts_ns, "bet_start_ts_ns")
        b_mat = self._validate_ts(bet_matured_ts_ns, "bet_matured_ts_ns")
        if b_mat <= b_start:
            raise ValueError(f"bet_matured_ts_ns ({b_mat}) must be > bet_start_ts_ns ({b_start})")
        reg_ts = (
            self._validate_ts(register_ts_ns, "register_ts_ns")
            if register_ts_ns is not None
            else b_start
        )
        if reg_ts > b_start:
            raise ValueError(
                f"BACKDATED_WWZ26_FORECAST: register_ts_ns ({reg_ts}) > bet_start_ts_ns ({b_start})"
            )
        if self._last_event_ts_ns is not None and reg_ts < self._last_event_ts_ns:
            raise ValueError(
                f"BACKDATED_WWZ26_FORECAST: register_ts_ns ({reg_ts}) < "
                f"last_event_ts_ns ({self._last_event_ts_ns})"
            )
        v_f = _safe_to_float(var_loss)
        e_f = _safe_to_float(es_loss)
        if not math.isfinite(v_f) or not math.isfinite(e_f):
            raise ValueError(
                f"NON_FINITE_WWZ26_FORECAST: var={_safe_payload_desc(var_loss)}, "
                f"es={_safe_payload_desc(es_loss)}"
            )
        if e_f < v_f:
            raise ValueError(f"INVALID_ES_BELOW_VAR_REJECTED: es_loss={e_f} < var_loss={v_f}")
        self._check_and_reserve_wwz_interval(b_start, b_mat)
        fid = self._next_forecast_id
        self._next_forecast_id += 1
        self._edet_forecasts[fid] = (b_start, b_mat, v_f, e_f)
        heapq.heappush(self._edet_forecasts_starts_heap, (b_start, fid))
        self._last_event_ts_ns = reg_ts
        return fid

    def deliver_wwz26_outcome(
        self,
        *,
        forecast_id: int,
        realized_loss: float,
        current_ts_ns: int,
    ) -> None:
        """Deliver realized loss for a registered forecast (strict ID, clock & retry safety)."""
        now_ts = self._validate_ts(current_ts_ns, "current_ts_ns")
        self._check_event_clock(now_ts, "current_ts_ns")
        fid = _validate_strict_id(forecast_id, "forecast_id")
        rec = self._edet_forecasts.get(fid)
        if rec is None:
            raise ValueError(f"Unknown or already-delivered forecast_id={forecast_id}")
        b_start, b_mat, v_f, e_f = rec
        if now_ts < b_mat:
            raise ValueError(
                f"PREMATURE_OUTCOME_DELIVERY: current_ts_ns ({now_ts}) < "
                f"bet_matured_ts_ns ({b_mat})"
            )
        # Validate payload BEFORE consuming forecast_id so failed delivery stays retryable!
        l_f = _safe_to_float(realized_loss)
        if not math.isfinite(l_f):
            if self.config.nonfinite_policy == "raise":
                raise ValueError(
                    f"NON_FINITE_KILLSWITCH_INPUT: "
                    f"realized_loss={_safe_payload_desc(realized_loss)}"
                )
            # Under "abstain", quarantine ONLY this invalid forecast cleanly without poisoning queue
            del self._edet_forecasts[fid]
            self._pending_split_quarantine = True
            self._last_event_ts_ns = now_ts
            return

        del self._edet_forecasts[fid]
        self._push_edet_pending(
            _PendingEBet(
                start_ts_ns=b_start,
                matured_ts_ns=b_mat,
                delivered_avail_ts_ns=now_ts,
                loss_payload=l_f,
                var_loss=v_f,
                es_loss=e_f,
            )
        )
        self._last_event_ts_ns = now_ts

    def decide_conformal(
        self,
        score: float,
        *,
        decision_ts_ns: int,
        session_id: int | None = None,
        min_matured_ts_ns: int | None = None,
    ) -> tuple[int, bool, float, float]:
        """Drain observable feedback, emit IPW-tracked ``CA-OCRC`` decision, and bind session."""
        now_ts = self._validate_ts(decision_ts_ns, "decision_ts_ns")
        self._check_event_clock(now_ts, "decision_ts_ns")
        sc = _safe_to_float(score)
        if not math.isfinite(sc):
            raise ValueError(f"NON_FINITE_CONFORMAL_SCORE: score={_safe_payload_desc(score)}")

        # P1-B2-6: Validate exchange session & earliest maturity (incl. INT64_MAX overflow)
        # BEFORE allocating any decision_id!
        default_min_mat = self._compute_earliest_conformal_maturity(now_ts)
        if min_matured_ts_ns is not None:
            earliest_mat = self._validate_ts(min_matured_ts_ns, "min_matured_ts_ns")
            if earliest_mat < default_min_mat:
                raise ValueError(
                    f"PREMATURE_HORIZON_MATURITY: min_matured_ts_ns ({earliest_mat}) < "
                    f"required horizon floor ({default_min_mat})"
                )
        else:
            earliest_mat = default_min_mat

        journal = self._begin_step_journal(save_rng=True)
        try:
            # New P1-B2-3: drain already-delivered observable feedback BEFORE issuing selection!
            _, conf_ready, _, _, conf_q, contributed_scored = self._drain_conformal(
                now_ts, journal=journal
            )
            if conf_q:
                self._pending_split_quarantine = True
            # New P0-B2-2 / Pass 5A P0.5: Clear direct-UCB latch ONLY when feedback landed inside
            # the final trimmed scored blocks AND the certificate is valid/ready!
            if contributed_scored and conf_ready:
                self._latched_direct_ucb = None
                self._last_conf_ucb = self._last_conf_stream_ucb
            emit_sess, session_bucket = self._bind_emit_session_id(
                now_ts, session_id, journal=journal, is_live_emission=True
            )
            dec_id, sel, pi, lam = self._ca_ocrc.decide_with_id(sc, current_ts_ns=now_ts)
            if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
                raise ValueError(f"INVALID_CONFORMAL_THRESHOLD: threshold={lam!r}")
            if dec_id not in journal["ca_rec_deltas"]:
                journal["ca_rec_deltas"][dec_id] = _MISSING
            self._register_open_conformal_decision(
                dec_id=dec_id,
                emit_ts=now_ts,
                sel=sel,
                pi=pi,
                lam=lam,
                emit_sess=emit_sess,
                earliest_mat=earliest_mat,
                session_bucket=session_bucket,
                journal=journal,
            )
            if self._conf_cert_dirty:
                self._drain_conformal(now_ts, journal=journal)
            self._trim_threshold_history()
            self._last_event_ts_ns = now_ts
            return dec_id, sel, pi, lam
        except _InvalidMaturedItemError as exc:
            self._rollback_step_journal(journal)
            self._evict_invalid_matured_item(exc)
            raise ValueError(exc.msg) from None
        except Exception:
            self._rollback_step_journal(journal)
            raise

    def deliver_conformal_outcome(
        self,
        *,
        decision_id: int,
        matured_ts_ns: int,
        loss: float,
        current_ts_ns: int,
        session_id: int | None = None,
    ) -> None:
        """Deliver realized loss bound to an emission-recorded ``decision_id`` at maturity."""
        now_ts = self._validate_ts(current_ts_ns, "current_ts_ns")
        self._check_event_clock(now_ts, "current_ts_ns")
        c_mat = self._validate_ts(matured_ts_ns, "matured_ts_ns")
        dec_key = _validate_strict_id(decision_id, "decision_id")
        rec = self._conf_open_decisions.get(dec_key)
        if rec is None or dec_key in self._conf_inflight_ids:
            raise ValueError(f"Unknown or already-recorded decision_id={decision_id}")
        c_emit, rec_sel, rec_pi, _rec_thresh, rec_sess, rec_min_mat, rec_bucket = rec
        if c_mat < c_emit:
            raise ValueError(f"matured_ts_ns ({c_mat}) must be >= emit_ts_ns ({c_emit})")
        if c_mat < rec_min_mat:
            raise ValueError(
                f"PREMATURE_HORIZON_MATURITY: matured_ts_ns ({c_mat}) < "
                f"emission-bound earliest_matured_ts_ns ({rec_min_mat})"
            )
        if now_ts < c_mat:
            raise ValueError(
                f"PREMATURE_OUTCOME_DELIVERY: current_ts_ns ({now_ts}) < matured_ts_ns ({c_mat})"
            )
        if session_id is not None:
            sess_arg = self._validate_session_id(session_id)
            if sess_arg != rec_sess:
                raise ValueError(
                    f"CONFORMAL_SESSION_ID_MISMATCH: delivered session_id={sess_arg} != "
                    f"emission-bound session_id={rec_sess}"
                )
        # Validate loss BEFORE claiming decision_id so failed delivery stays retryable under raise!
        cl_f = _safe_to_float(loss)
        bad_loss = (not math.isfinite(cl_f)) or (cl_f < 0.0) or (cl_f > 1.0)
        if bad_loss:
            if self.config.nonfinite_policy == "raise":
                if not math.isfinite(cl_f):
                    raise ValueError(
                        f"NON_FINITE_KILLSWITCH_INPUT: conformal_loss={_safe_payload_desc(loss)}"
                    )
                raise ValueError(f"conformal_loss must lie in [0, 1], got {cl_f}")
            # Under "abstain", quarantine ONLY this invalid decision cleanly AND conservatively
            # charge worst-case loss 1.0 if selected so NaN cannot hide losing trades (P0.7)!
            self._retire_open_conformal_decision(dec_key)
            self._ca_ocrc._recorded_decisions.pop(dec_key, None)
            prev_agg = self._conf_session_aggs.get(rec_bucket)
            if prev_agg is None:
                prev_agg = _SessionConformalAgg()
                self._conf_cached_sess_ids = None
            self._conf_session_aggs[rec_bucket] = prev_agg.add(
                rec_sel, 1.0 if rec_sel else 0.0, is_external=False
            )
            self._conf_cert_dirty = True
            self._pending_split_quarantine = True
            self._last_event_ts_ns = now_ts
            return

        self._conf_inflight_ids.add(dec_key)
        self._push_conf_pending(
            _PendingConformalObs(
                emit_ts_ns=c_emit,
                matured_ts_ns=c_mat,
                delivered_avail_ts_ns=now_ts,
                session_id=rec_sess,
                selected=rec_sel,
                loss_payload=cl_f,
                include_prob=rec_pi,
                decision_id=dec_key,
                session_bucket=rec_bucket,
            )
        )
        self._last_event_ts_ns = now_ts

    @staticmethod
    def _step_sr_log_r(
        cur_log_r: np.ndarray,
        cur_breach: bool,
        log_e_vec: np.ndarray,
        is_breach: bool,
    ) -> tuple[np.ndarray, bool]:
        """Advance multi-detector log-space Shiryaev-Roberts statistic by one disjoint bet."""
        next_log_r = cur_log_r.copy()
        next_breach = cur_breach or is_breach
        for d_idx in range(next_log_r.shape[0]):
            log_e = float(log_e_vec[d_idx])
            if log_e == -math.inf:
                next_log_r[d_idx] = -math.inf
            elif math.isinf(log_e) and log_e > 0.0:
                next_log_r[d_idx] = math.inf
                next_breach = True
            elif math.isinf(next_log_r[d_idx]) and next_log_r[d_idx] > 0.0:
                next_log_r[d_idx] = math.inf
            else:
                log_1p_r = float(np.logaddexp(0.0, next_log_r[d_idx]))
                next_log_r[d_idx] = log_1p_r + log_e
        next_breach = next_breach or bool(np.any(np.isposinf(next_log_r)))
        return next_log_r, next_breach

    def _compact_edet_applied_intervals(
        self,
        now_ts_ns: int,
        *,
        journal: dict[str, Any] | None = None,
    ) -> None:
        """Clean retired heap entries unconditionally & fold finalized prefix in O(compacted)."""
        # New P1-B2-5 / Pass 6A P1.2: Clean retired starts-heap entries & journal actual pops!
        while self._edet_pending_starts_heap and (
            self._edet_pending_starts_heap[0][1] not in self._edet_pending_seqs
        ):
            popped_s = heapq.heappop(self._edet_pending_starts_heap)
            if journal is not None:
                journal["edet_starts_popped"].append(popped_s)
        while self._edet_forecasts_starts_heap and (
            self._edet_forecasts_starts_heap[0][1] not in self._edet_forecasts
        ):
            heapq.heappop(self._edet_forecasts_starts_heap)

        if not self._edet_applied_intervals and not self._edet_committed_tree:
            return

        cutoff = int(now_ts_ns)
        if self._edet_pending_starts_heap:
            cutoff = min(cutoff, int(self._edet_pending_starts_heap[0][0]))
        if self._edet_forecasts_starts_heap:
            cutoff = min(cutoff, int(self._edet_forecasts_starts_heap[0][0]))

        # Fold finalized applied intervals <= cutoff using O(compacted) delta journaling
        n_fold = 0
        while (
            n_fold < len(self._edet_applied_intervals)
            and self._edet_applied_intervals[n_fold][1] <= cutoff
        ):
            n_fold += 1
        if n_fold > 0:
            if journal is not None:
                journal["edet_applied_compacted"].extend(self._edet_applied_intervals[:n_fold])
            base_log_r = self._sr_base_log_r.copy()
            base_breach = self._sr_base_boundary_breach
            base_max_mat = self._sr_base_max_matured_ts_ns
            for idx in range(n_fold):
                _s_i, m_i, log_e_vec, _max_e, is_b = self._edet_applied_intervals[idx]
                base_log_r, base_breach = self._step_sr_log_r(
                    base_log_r, base_breach, log_e_vec, is_b
                )
                base_max_mat = m_i
            self._sr_base_log_r = base_log_r
            self._sr_base_boundary_breach = base_breach
            self._sr_base_max_matured_ts_ns = base_max_mat
            del self._edet_applied_intervals[:n_fold]
            del self._edet_applied_starts[:n_fold]

        # Fold finalized committed intervals <= cutoff in O(k log M) via AVL tree (P1.3)
        if self._edet_committed_tree:
            compacted = self._edet_committed_tree.pop_prefix_le_end(cutoff)
            if compacted:
                if journal is not None:
                    journal["edet_committed_compacted"].extend(compacted)
                last_end = compacted[-1][1]
                self._edet_committed_prefix_end = (
                    last_end
                    if self._edet_committed_prefix_end is None
                    else max(self._edet_committed_prefix_end, last_end)
                )

    def _apply_matured_edet_bet(
        self,
        bet: _PendingEBet,
        *,
        seq: int,
        journal: dict[str, Any] | None = None,
    ) -> bool:
        """Apply one observable matured WWZ26 bet in O(log N) with O(1) delta journaling."""
        cfg = self.config
        l_f = _safe_to_float(bet.loss_payload)
        if not math.isfinite(l_f):
            if cfg.nonfinite_policy == "raise":
                raise _InvalidMaturedItemError(
                    kind="edet",
                    bad_seq=seq,
                    decision_id=None,
                    msg=(
                        "NON_FINITE_KILLSWITCH_INPUT: "
                        f"realized_loss={_safe_payload_desc(bet.loss_payload)}"
                    ),
                )
            return False

        # New P1-B2-5: O(log N) bisect neighbor check on sorted disjoint intervals (ZERO O(N) scan!)
        if (
            self._sr_base_max_matured_ts_ns is not None
            and bet.start_ts_ns < self._sr_base_max_matured_ts_ns
        ):
            return True
        pos = bisect.bisect_left(self._edet_applied_starts, bet.start_ts_ns)
        if pos > 0 and self._edet_applied_intervals[pos - 1][1] > bet.start_ts_ns:
            return True
        if (
            pos < len(self._edet_applied_starts)
            and self._edet_applied_starts[pos] < bet.matured_ts_ns
        ):
            return True

        n_det = len(cfg.sr_gammas)
        log_e_vec = np.empty(n_det, dtype=np.float64)
        max_e = -math.inf
        is_breach = False
        for d_idx, g_val in enumerate(cfg.sr_gammas):
            log_e, disp_e = _wwz26_log_e_and_display(
                l_f,
                bet.var_loss,
                bet.es_loss,
                p_tail=cfg.wwz26_p_tail,
                gamma=float(g_val),
            )
            log_e_vec[d_idx] = log_e
            if math.isinf(log_e) and log_e > 0.0:
                is_breach = True
            max_e = max(max_e, disp_e) if math.isfinite(disp_e) else float("inf")

        new_rec = (bet.start_ts_ns, bet.matured_ts_ns, log_e_vec, max_e, is_breach)
        if journal is not None:
            journal["edet_applied_inserted"].append(bet.start_ts_ns)

        if pos == len(self._edet_applied_intervals):
            # Fast O(1) chronological append (even if an earlier forecast is still unresolved!)
            self._edet_applied_intervals.append(new_rec)
            self._edet_applied_starts.append(bet.start_ts_ns)
            self._sr_log_r, self._edet_boundary_breach = self._step_sr_log_r(
                self._sr_log_r, self._edet_boundary_breach, log_e_vec, is_breach
            )
            self._edet_last_matured_ts_ns = bet.matured_ts_ns
        else:
            # P0-B2-Add1: Disjoint reverse/out-of-order delivery -> insert chronologically and
            # recompute current SR from base checkpoint across the sorted disjoint sequence!
            self._edet_applied_intervals.insert(pos, new_rec)
            self._edet_applied_starts.insert(pos, bet.start_ts_ns)
            cur_log_r = self._sr_base_log_r.copy()
            cur_breach = self._sr_base_boundary_breach
            for _s_i, _m_i, le_vec, _me, br in self._edet_applied_intervals:
                cur_log_r, cur_breach = self._step_sr_log_r(cur_log_r, cur_breach, le_vec, br)
            self._sr_log_r = cur_log_r
            self._edet_boundary_breach = cur_breach
            self._edet_last_matured_ts_ns = self._edet_applied_intervals[-1][1]

        self._edet_last_e_value = max_e
        return True

    def _drain_edet(
        self,
        now_ts_ns: int,
        *,
        journal: dict[str, Any] | None = None,
    ) -> bool:
        """Drain observable matured WWZ26 bets from O(log N) heap with per-item quarantine."""
        matured_entries: list[tuple[int, int, _PendingEBet]] = []
        while self._edet_pending and self._edet_pending[0][0] <= now_ts_ns:
            entry = heapq.heappop(self._edet_pending)
            self._edet_pending_seqs.discard(entry[1])
            matured_entries.append(entry)
            if journal is not None:
                journal["edet_popped"].append(entry)
        if not matured_entries:
            self._compact_edet_applied_intervals(now_ts_ns, journal=journal)
            return False
        matured_entries.sort(
            key=lambda e: (e[2].observable_ts_ns, e[2].matured_ts_ns, e[2].start_ts_ns, e[1])
        )
        quarantined_any = False
        for _ots, seq, bet in matured_entries:
            ok = self._apply_matured_edet_bet(bet, seq=seq, journal=journal)
            if not ok:
                quarantined_any = True
        self._compact_edet_applied_intervals(now_ts_ns, journal=journal)
        return quarantined_any

    def _compute_streaming_turbulence(
        self,
        obs_vec: np.ndarray,
        *,
        journal: dict[str, Any] | None = None,
    ) -> tuple[float | None, float, bool, bool]:
        """Coordinate-safe diagonally-equilibrated lagged Mahalanobis Turbulence (New P1-B2-6).

        Preserves exact per-coordinate scaling across 600+ orders of magnitude (e.g. warmup
        ``[1e308, 0]`` with ``turb_eig_floor=1e-40`` and query ``[1e308, 1e-18]`` -> exact
        ``D = 4347.82608696``!) without cross-axis underflow or covariance overflow.
        Returns ``(d_t, z_t, ready, nonfinite_intermediate)``.
        """
        cfg = self.config
        k_dim = int(obs_vec.shape[0])
        if self._obs_dim is None:
            if k_dim + 2 > cfg.turb_window:
                raise ValueError(
                    f"obs_vector dimension k_dim={k_dim} requires turb_window >= k_dim + 2 "
                    f"({k_dim + 2}), got turb_window={cfg.turb_window}"
                )
            self._obs_dim = k_dim
        elif k_dim != self._obs_dim:
            raise ValueError(f"obs_vector dimension changed from {self._obs_dim} to {k_dim}")

        def _append_obs(vec: np.ndarray) -> None:
            if journal is not None:
                if len(self._obs_history) == self._obs_history.maxlen:
                    journal["obs_evicted"] = self._obs_history[0]
                journal["obs_appended"] = True
            self._obs_history.append(vec)

        d_t: float | None = None
        z_t = 0.0
        n_hist = len(self._obs_history)
        req_obs = max(cfg.turb_min_obs, k_dim + 2)
        ready = n_hist >= req_obs

        if ready:
            hist_mat = np.asarray(self._obs_history, dtype=np.float64)  # strictly [t-W, t-1]
            # New P1-B2-6: Compute robust median & MAD in original half-shifted coordinates BEFORE
            # any outlier normalization, and preserve full IEEE-754 exponents via frexp/ldexp so:
            # - 15x -1e-18, 14x +1e-18, 1x 1e308 + query 1e-16 -> exact D ~ 2720.00937 (flash!)
            # - 30x +-1.7e308 -> finite D ~ 1.0 (zero covariance or equilibration overflow!)
            # - 30x [1e308, 0] + [1e308, 1e-18] (eig_floor=1e-40) -> exact D = 4347.82608696!
            med = np.empty(k_dim, dtype=np.float64)
            mu_dev_half = np.empty(k_dim, dtype=np.float64)
            dev_rob_h_mat = np.zeros((n_hist, k_dim), dtype=np.float64)
            c_unit = np.zeros((n_hist, k_dim), dtype=np.float64)
            c_m = np.zeros(k_dim, dtype=np.float64)
            c_e = np.full(k_dim, -(10**9), dtype=np.int64)
            cap_limit = 1.79e308 / (6.0 * 1.482602218505602)

            for j in range(k_dim):
                s_col = np.sort(hist_mat[:, j])
                if (n_hist & 1) == 1:
                    med_j = float(s_col[n_hist // 2])
                else:
                    med_j = 0.5 * float(s_col[n_hist // 2 - 1]) + 0.5 * float(s_col[n_hist // 2])
                med[j] = med_j
                # Exact half-deviation 0.5 * (col - med_j): NEVER overflows even at +-1.79e308,
                # NEVER underflows 1e-18 when an outlier 1e308 is present on the same axis!
                dev_half = (0.5 * hist_mat[:, j]) - (0.5 * med_j)
                abs_dh = np.sort(np.abs(dev_half))
                if (n_hist & 1) == 1:
                    mad_h = float(abs_dh[n_hist // 2])
                else:
                    mad_h = 0.5 * float(abs_dh[n_hist // 2 - 1]) + 0.5 * float(abs_dh[n_hist // 2])
                if mad_h > 0.0:
                    cap_h = math.inf if mad_h > cap_limit else (6.0 * 1.482602218505602 * mad_h)
                else:
                    cap_h = 0.5e-5
                dev_rob_h = np.clip(dev_half, -cap_h, cap_h)
                dev_rob_h_mat[:, j] = dev_rob_h
                drh_max = float(np.max(np.abs(dev_rob_h)))
                if not math.isfinite(drh_max):
                    if cfg.nonfinite_policy == "raise":
                        raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: drh_max")
                    return None, 0.0, ready, True
                if drh_max == 0.0:
                    mu_dev_half[j] = 0.0
                else:
                    # Pass 5A P1.4: Exact power-of-two prescaling BEFORE Neumaier summation so
                    # grouped ±1.7e308 permutations NEVER overflow intermediate partial sums!
                    _m_dr, e_dr = math.frexp(drh_max)
                    dev_rob_s = np.ldexp(dev_rob_h, -e_dr)
                    mu_ds = float(neumaier_sum_fp64(dev_rob_s)) / float(n_hist)
                    mu_dh_j = math.ldexp(mu_ds, e_dr)
                    mu_dev_half[j] = mu_dh_j
                    centered_s = dev_rob_s - mu_ds
                    cs_max = float(np.max(np.abs(centered_s)))
                    if not math.isfinite(cs_max):
                        if cfg.nonfinite_policy == "raise":
                            raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: cs_max")
                        return None, 0.0, ready, True
                    if cs_max > 0.0:
                        c_unit[:, j] = centered_s / cs_max
                        # True centered value == 2 * ldexp(centered_s, e_dr) -> exponent + e_dr + 1
                        m_cs, e_cs = math.frexp(cs_max)
                        c_m[j] = m_cs
                        c_e[j] = e_cs + e_dr + 1

            sqrt_ef = math.sqrt(float(cfg.turb_eig_floor))
            shrink = float(cfg.turb_shrinkage)
            ef_m, ef_e = math.frexp(sqrt_ef)
            base_e = ef_e
            for j in range(k_dim):
                if c_m[j] > 0.0 and int(c_e[j]) > base_e:
                    base_e = int(c_e[j])

            var_tr_terms: list[float] = []
            for j in range(k_dim):
                if c_m[j] > 0.0:
                    sh = int(c_e[j]) - base_e
                    r_j = math.ldexp(float(c_m[j]), sh) if sh >= -1074 else 0.0
                    var_tr_terms.append(
                        (r_j * r_j) * float(np.dot(c_unit[:, j], c_unit[:, j])) / float(n_hist - 1)
                    )
                else:
                    var_tr_terms.append(0.0)
            # Pass 6A P1.3: Preserve sqrt(shrink) * sqrt(max(tr_mean, eig_floor)) and
            # sqrt(eig_floor) in separate (mantissa, exponent) space so:
            # - shrink=2**-1074 with [±1.7e308, 0] NEVER underflows iso_rel to 0, AND
            # - zero-variance constant history [1e308, 0] retains exact (1 + shrink) * eig_floor!
            tr_mean_unit = float(neumaier_sum_fp64(var_tr_terms)) / float(k_dim)
            sqrt_shrink = math.sqrt(shrink)
            if tr_mean_unit > 0.0:
                st_m, st_e = math.frexp(math.sqrt(tr_mean_unit))
                tr_m, tr_e = st_m, st_e + base_e
                if (tr_e < ef_e) or (tr_e == ef_e and tr_m < ef_m):
                    tr_m, tr_e = ef_m, ef_e
            else:
                tr_m, tr_e = ef_m, ef_e
            if sqrt_shrink > 0.0:
                ss_m, ss_e = math.frexp(sqrt_shrink)
                t1_m, t1_he = math.frexp(ss_m * tr_m)
                t1_e = ss_e + tr_e + t1_he
                has_t1 = True
            else:
                t1_m, t1_e = 0.0, ef_e
                has_t1 = False
            iso_top = max(t1_e, ef_e) if has_t1 else ef_e
            a1 = math.ldexp(t1_m, t1_e - iso_top) if (has_t1 and t1_e - iso_top >= -1074) else 0.0
            a2 = math.ldexp(ef_m, ef_e - iso_top) if (ef_e - iso_top >= -1074) else 0.0
            iso_h = math.hypot(a1, a2)
            if not math.isfinite(iso_h) or iso_h <= 0.0:
                if cfg.nonfinite_policy == "raise":
                    raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: iso_rel")
                return None, 0.0, ready, True
            iso_m, iso_he = math.frexp(iso_h)
            iso_e = iso_he + iso_top

            # Exact exponent-separated diagonal equilibration D = diag(s_axis)
            sa_m = np.empty(k_dim, dtype=np.float64)
            sa_e = np.empty(k_dim, dtype=np.int64)
            c_over_s = np.zeros(k_dim, dtype=np.float64)
            iso_over_s = np.empty(k_dim, dtype=np.float64)
            for j in range(k_dim):
                top_e = max(int(c_e[j]), iso_e) if c_m[j] > 0.0 else iso_e
                a_rel = (
                    math.ldexp(float(c_m[j]), int(c_e[j]) - top_e)
                    if (c_m[j] > 0.0 and int(c_e[j]) - top_e >= -1074)
                    else 0.0
                )
                b_rel = math.ldexp(iso_m, iso_e - top_e) if (iso_e - top_e >= -1074) else 0.0
                h_rel = math.hypot(a_rel, b_rel)
                if not math.isfinite(h_rel) or h_rel <= 0.0:
                    if cfg.nonfinite_policy == "raise":
                        raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: s_axis")
                    return None, 0.0, ready, True
                hm, he = math.frexp(h_rel)
                sa_m[j] = hm
                sa_e[j] = he + top_e
                c_over_s[j] = a_rel / h_rel
                iso_over_s[j] = b_rel / h_rel

            # Pass 7A P1.1: Build equilibrated sample covariance S = (1-shrink)/(n-1) * C^T C
            # and full regularized cov_eq = S + diag(iso_over_s^2). Use exact Cholesky when SPD;
            # on collinear/rank-deficient observations where tiny ridge iso_over_s^2 (e.g.
            # shrink=2**-1074, eig_floor=1e-40) is absorbed in FP64 addition, solve via exact
            # symmetric eigendecomposition eigh(S) + exponent-separated ridge ||D_iso q_i||_2!
            centered_eq = c_unit * c_over_s[None, :]
            cov_sample_eq = (1.0 - shrink) * (centered_eq.T @ centered_eq) / float(n_hist - 1)
            cov_sample_eq = 0.5 * (cov_sample_eq + cov_sample_eq.T)
            cov_eq = cov_sample_eq.copy()
            for j in range(k_dim):
                cov_eq[j, j] += float(iso_over_s[j]) * float(iso_over_s[j])

            if not np.isfinite(cov_eq).all():
                if cfg.nonfinite_policy == "raise":
                    raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: covariance")
                return None, 0.0, ready, True

            # Exact exponent-separated query centering (half-units w/ quarter-unit overflow guard!)
            q_diff_scaled = np.empty(k_dim, dtype=np.float64)
            q_diff_pow2 = np.ones(k_dim, dtype=np.int64)
            mants = np.zeros(k_dim, dtype=np.float64)
            exps = np.zeros(k_dim, dtype=np.int64)
            has_nonzero = False
            max_exp = -(10**9)
            for j in range(k_dim):
                qdh_j = ((0.5 * float(obs_vec[j])) - (0.5 * float(med[j]))) - float(mu_dev_half[j])
                q_shift = 1
                if not math.isfinite(qdh_j):
                    qdh_j = (
                        (0.25 * float(obs_vec[j]))
                        - (0.25 * float(med[j]))
                        - (0.5 * float(mu_dev_half[j]))
                    )
                    q_shift = 2
                q_diff_scaled[j] = qdh_j
                q_diff_pow2[j] = q_shift
                if qdh_j != 0.0:
                    if not math.isfinite(qdh_j):
                        if cfg.nonfinite_policy == "raise":
                            raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: q_diff_half")
                        return None, 0.0, ready, True
                    m_qh, e_qh = math.frexp(qdh_j)
                    # True q - mu_rob == 2**q_shift * qdh_j -> exponent e_qh + q_shift
                    m_j = m_qh / float(sa_m[j])
                    e_j = (e_qh + q_shift) - int(sa_e[j])
                    mants[j] = m_j
                    exps[j] = e_j
                    if not has_nonzero or e_j > max_exp:
                        max_exp = e_j
                    has_nonzero = True

            if not has_nonzero:
                d_t = 0.0
                y_t = 0.0
                log_d = -math.inf
            else:
                diff_eq_scaled = np.zeros(k_dim, dtype=np.float64)
                for j in range(k_dim):
                    if mants[j] != 0.0:
                        shift = int(exps[j]) - int(max_exp)
                        diff_eq_scaled[j] = (
                            math.ldexp(float(mants[j]), shift) if shift >= -1074 else 0.0
                        )
                # Pass 8A P1.1: Certify FP64 condition number (cond < 1e6 -> >=10 digits exact!)
                # before accepting fast FP64 Cholesky. On ANY collinear, near-collinear, or
                # multi-scale absorbed-ridge covariance (cond >= 1e6 or Cholesky fail), solve the
                # exact un-equilibrated Tikhonov system Delta^T ((1-shrink) S + iso^2 I)^{-1} Delta
                # via adaptive-precision Decimal Cholesky (zero C^T C squaring loss, zero diagonal
                # q_i^T D_iso^2 q_i proxy!).
                chol_eq: np.ndarray | None = None
                try:
                    evals_chk = np.linalg.eigvalsh(cov_eq)
                    if (
                        np.isfinite(evals_chk).all()
                        and float(evals_chk[-1]) > 0.0
                        and float(evals_chk[0]) > 1e-6 * float(evals_chk[-1])
                    ):
                        chol_eq = np.linalg.cholesky(cov_eq)
                except np.linalg.LinAlgError:
                    chol_eq = None

                if chol_eq is not None:
                    whitened_scaled = np.linalg.solve(chol_eq, diff_eq_scaled)
                    if not np.isfinite(whitened_scaled).all():
                        if cfg.nonfinite_policy == "raise":
                            raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: whitened")
                        return None, 0.0, ready, True
                    ws_max = float(np.max(np.abs(whitened_scaled)))
                    if ws_max == 0.0:
                        d_t = 0.0
                        y_t = 0.0
                        log_d = -math.inf
                    else:
                        w_unit = whitened_scaled / ws_max
                        sum_sq_unit = float(np.dot(w_unit, w_unit)) / float(k_dim)
                        log_w_scale = math.log(ws_max) + float(max_exp) * math.log(2.0)
                        log_d = 2.0 * log_w_scale + math.log(max(sum_sq_unit, 1e-300))
                        d_t = _safe_exp_fp64(log_d)
                        y_t = math.log1p(max(0.0, d_t)) if math.isfinite(d_t) else log_d
                else:
                    max_gap_bits = max(
                        0,
                        max(int(sa_e[j]) - int(iso_e) for j in range(k_dim)),
                    )
                    base_prec = max(
                        100,
                        int(math.ceil(2.0 * float(max_gap_bits) * math.log10(2.0))) + 80,
                    )
                    d_dec_res: Decimal | None = None
                    for prec_try in (base_prec, min(base_prec * 2, 4096)):
                        with localcontext() as dctx:
                            dctx.prec = prec_try
                            dctx.Emax = 10_000_000
                            dctx.Emin = -10_000_000
                            d_two = Decimal(2)
                            d_n = Decimal(n_hist)
                            d_nm1 = Decimal(n_hist - 1)
                            d_k = Decimal(k_dim)
                            sh_d = Decimal.from_float(shrink)
                            ef_d = Decimal.from_float(float(cfg.turb_eig_floor))
                            one_m_sh = Decimal(1) - sh_d
                            dh_d = [
                                [
                                    Decimal.from_float(float(dev_rob_h_mat[row_i, col_j]))
                                    for col_j in range(k_dim)
                                ]
                                for row_i in range(n_hist)
                            ]
                            mu_h_d = [
                                sum(dh_d[row_i][col_j] for row_i in range(n_hist)) / d_n
                                for col_j in range(k_dim)
                            ]
                            c_d = [
                                [
                                    d_two * (dh_d[row_i][col_j] - mu_h_d[col_j])
                                    for col_j in range(k_dim)
                                ]
                                for row_i in range(n_hist)
                            ]
                            s_d = [[Decimal(0)] * k_dim for _ in range(k_dim)]
                            for a_i in range(k_dim):
                                for b_j in range(a_i, k_dim):
                                    acc_d = (
                                        sum(c_d[r_i][a_i] * c_d[r_i][b_j] for r_i in range(n_hist))
                                        / d_nm1
                                    )
                                    s_d[a_i][b_j] = acc_d
                                    s_d[b_j][a_i] = acc_d
                            tr_mean_d = sum(s_d[j][j] for j in range(k_dim)) / d_k
                            tr_eff_d = tr_mean_d if tr_mean_d > ef_d else ef_d
                            iso2_d = sh_d * tr_eff_d + ef_d
                            sig_d = [
                                [
                                    one_m_sh * s_d[a_i][b_j]
                                    + (iso2_d if a_i == b_j else Decimal(0))
                                    for b_j in range(k_dim)
                                ]
                                for a_i in range(k_dim)
                            ]
                            delta_d = [
                                Decimal.from_float(float(obs_vec[j]))
                                - Decimal.from_float(float(med[j]))
                                - d_two * mu_h_d[j]
                                for j in range(k_dim)
                            ]
                            chol_d = [[Decimal(0)] * k_dim for _ in range(k_dim)]
                            spd_ok = True
                            for i in range(k_dim):
                                for j in range(i):
                                    s_ij = sum(chol_d[i][p] * chol_d[j][p] for p in range(j))
                                    chol_d[i][j] = (sig_d[i][j] - s_ij) / chol_d[j][j]
                                diag_i = sig_d[i][i] - sum(
                                    chol_d[i][p] * chol_d[i][p] for p in range(i)
                                )
                                if diag_i <= 0:
                                    spd_ok = False
                                    break
                                chol_d[i][i] = diag_i.sqrt()
                            if not spd_ok:
                                continue
                            w_d = [Decimal(0)] * k_dim
                            for i in range(k_dim):
                                w_d[i] = (
                                    delta_d[i] - sum(chol_d[i][p] * w_d[p] for p in range(i))
                                ) / chol_d[i][i]
                            d_dec_res = sum(wi * wi for wi in w_d) / d_k
                            break
                    if d_dec_res is None:
                        if cfg.nonfinite_policy == "raise":
                            raise ValueError("NON_SPD_TURBULENCE_COVARIANCE: exact solver failed")
                        return None, 0.0, ready, True
                    if d_dec_res <= 0:
                        d_t = 0.0
                        y_t = 0.0
                        log_d = -math.inf
                    else:
                        with localcontext() as dctx:
                            dctx.prec = 80
                            dctx.Emax = 10_000_000
                            dctx.Emin = -10_000_000
                            log_d = float(d_dec_res.ln())
                        if -700.0 < log_d < 709.0:
                            d_t = float(d_dec_res)
                        else:
                            d_t = _safe_exp_fp64(log_d)
                        y_t = math.log1p(max(0.0, d_t)) if math.isfinite(d_t) else log_d

            if not math.isfinite(y_t):
                if cfg.nonfinite_policy == "raise":
                    raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: log1p(d_t)")
                return None, 0.0, ready, True

            if self._turb_log_stats.count >= cfg.turb_z_min_obs:
                if self._turb_log_stats.mean is None:
                    raise RuntimeError("_turb_log_stats.mean unexpectedly None")
                mu_log = float(self._turb_log_stats.mean)
                sd_log = max(float(self._turb_log_stats.std(ddof=1)), float(cfg.turb_z_eps))
                z_t = (y_t - mu_log) / sd_log
            else:
                sd_chi = math.sqrt(2.0 / float(k_dim))
                if math.isinf(d_t):
                    z_t = float(cfg.flash_crash_z) + y_t
                elif d_t > 4.0:
                    z_t = max(0.0, (d_t - 1.0) / sd_chi - 2.0)
                else:
                    z_t = 0.0

            if not math.isfinite(z_t):
                if cfg.nonfinite_policy == "raise":
                    raise ValueError("NON_FINITE_TURBULENCE_INTERMEDIATE: z_t")
                return None, 0.0, ready, True

            # Strictly AFTER evaluating step t: update lagged history robustly without overflow
            if d_t <= float(cfg.turb_baseline_clip_d):
                _append_obs(obs_vec.copy())
                self._turb_log_stats.update(y_t)
            else:
                mu_prev = np.empty(k_dim, dtype=np.float64)
                for j in range(k_dim):
                    cand_mu = float(med[j]) + (
                        2.0 * float(mu_dev_half[j]) if abs(float(mu_dev_half[j])) < 8e307 else 0.0
                    )
                    mu_prev[j] = cand_mu if math.isfinite(cand_mu) else float(med[j])
                log_rad = 0.5 * (math.log(float(cfg.turb_baseline_clip_d)) - log_d)
                clipped_vec = mu_prev.copy()
                for j in range(k_dim):
                    qdh_j = float(q_diff_scaled[j])
                    if qdh_j != 0.0:
                        log_delta = (
                            log_rad + math.log(abs(qdh_j)) + float(q_diff_pow2[j]) * math.log(2.0)
                        )
                        delta_j = math.copysign(_safe_exp_fp64(log_delta), qdh_j)
                        cand_j = float(mu_prev[j]) + delta_j
                        if math.isfinite(cand_j):
                            clipped_vec[j] = cand_j
                if np.isfinite(clipped_vec).all():
                    _append_obs(clipped_vec)
                else:
                    _append_obs(mu_prev.copy())
        else:
            _append_obs(obs_vec.copy())

        return d_t, z_t, ready, False

    def _drain_conformal(
        self,
        now_ts_ns: int,
        *,
        journal: dict[str, Any] | None = None,
    ) -> tuple[float | None, bool, int, bool, bool, bool]:
        """Drain observable matured conformal obs from O(log N) heap in deterministic arrival order.

        Implements Pass 5A P0.1 (all-phase bound validation without wedging), P0.4 (bounded error
        diagnostics), P0.5 (final scored-block latch contribution), P0.6 (authoritative
        session-bucket keying), and P0.7 (survival-bias accounting for unsettled/external rows).

        Returns ``(ucb_stream, conf_ready, conf_n_blocks, matured_valid_any, quarantined_any,
        contributed_to_scored)``.
        """
        cfg = self.config
        matured_entries: list[tuple[int, int, _PendingConformalObs]] = []
        while self._conf_pending and self._conf_pending[0][0] <= now_ts_ns:
            entry = heapq.heappop(self._conf_pending)
            matured_entries.append(entry)
            if journal is not None:
                journal["conf_popped"].append(entry)

        matured_valid_any = False
        quarantined_any = False
        sessions_changed = False
        touched_buckets: set[int] = set()

        if matured_entries:
            # New P1-B2-3: Strict availability / arrival ordering preserved through inner update!
            matured_entries.sort(
                key=lambda e: (
                    e[2].observable_ts_ns,
                    e[2].delivered_avail_ts_ns,
                    e[2].arrival_seq,
                    e[2].matured_ts_ns,
                    e[2].emit_ts_ns,
                )
            )
            for _ots, seq, obs in matured_entries:
                cl_f = _safe_to_float(obs.loss_payload)
                invalid_nonfinite = not math.isfinite(cl_f)
                invalid_range = (not invalid_nonfinite) and (cl_f < 0.0 or cl_f > 1.0)
                b_key = obs.session_bucket
                if invalid_nonfinite or invalid_range:
                    if cfg.nonfinite_policy == "raise":
                        msg = (
                            "NON_FINITE_KILLSWITCH_INPUT: "
                            f"conformal_loss={_safe_payload_desc(obs.loss_payload)}"
                            if invalid_nonfinite
                            else f"conformal_loss must lie in [0, 1], got {cl_f}"
                        )
                        raise _InvalidMaturedItemError(
                            kind="conformal",
                            bad_seq=seq,
                            decision_id=obs.decision_id,
                            msg=msg,
                        )
                    # P1-B2-9 [P0] / Pass 6A P0.3: Quarantine invalid obs & conservatively charge
                    # worst-case loss 1.0 for BOTH internal AND external declared populations!
                    quarantined_any = True
                    if obs.decision_id is not None:
                        dec_id = obs.decision_id
                        if journal is not None and dec_id not in journal["ca_rec_deltas"]:
                            journal["ca_rec_deltas"][dec_id] = (
                                self._ca_ocrc._recorded_decisions.get(dec_id, _MISSING)
                            )
                        self._journal_inflight_touch(journal, dec_id)
                        self._retire_open_conformal_decision(dec_id, journal=journal)
                        self._conf_inflight_ids.discard(dec_id)
                        self._ca_ocrc._recorded_decisions.pop(dec_id, None)
                        prev_q = self._conf_session_aggs.get(b_key)
                        if journal is not None and b_key not in journal["sess_deltas"]:
                            journal["sess_deltas"][b_key] = _MISSING if prev_q is None else prev_q
                        if prev_q is None:
                            sessions_changed = True
                            prev_q = _SessionConformalAgg()
                        self._conf_session_aggs[b_key] = prev_q.add(
                            obs.selected,
                            1.0 if obs.selected else 0.0,
                            is_external=False,
                        )
                    else:
                        # Pass 6A P0.3: Retain external session & declaration on quarantine so
                        # NaN deliveries can NEVER erase a failing session and restore old cap 1.0!
                        prev_q = self._conf_session_aggs.get(b_key)
                        if journal is not None and b_key not in journal["sess_deltas"]:
                            journal["sess_deltas"][b_key] = _MISSING if prev_q is None else prev_q
                        if prev_q is None:
                            sessions_changed = True
                            prev_q = _SessionConformalAgg()
                        ext_id = obs.external_decision_id
                        if ext_id is not None:
                            emap = self._conf_ext_settled_ids.get(b_key)
                            if emap is not None and ext_id in emap:
                                self._conf_session_aggs[b_key] = prev_q.with_conflict()
                            else:
                                if (
                                    journal is not None
                                    and (b_key, ext_id) not in journal["ext_settled_deltas"]
                                ):
                                    journal["ext_settled_deltas"][(b_key, ext_id)] = _MISSING
                                self._conf_ext_settled_ids.setdefault(b_key, {})[ext_id] = (
                                    obs.selected,
                                    1.0 if obs.selected else 0.0,
                                    obs.emit_ts_ns,
                                    obs.matured_ts_ns,
                                    True,
                                )
                                self._conf_session_aggs[b_key] = prev_q.add(
                                    obs.selected,
                                    1.0 if obs.selected else 0.0,
                                    is_external=True,
                                    expected_selected=obs.expected_selected,
                                    expected_rows=obs.expected_rows,
                                    has_external_id=True,
                                )
                        else:
                            self._conf_session_aggs[b_key] = prev_q.add(
                                obs.selected,
                                1.0 if obs.selected else 0.0,
                                is_external=True,
                                expected_selected=obs.expected_selected,
                                expected_rows=obs.expected_rows,
                                has_external_id=False,
                            )
                    self._conf_cert_dirty = True
                    continue

                # Pass 6A P0.1: Check stable external_decision_id for idempotent replay BEFORE
                # updating CA-OCRC or session counts (blocks winning-trade replay forgery!).
                if obs.decision_id is None and obs.external_decision_id is not None:
                    ext_id = obs.external_decision_id
                    emap = self._conf_ext_settled_ids.get(b_key)
                    prev_ext = emap.get(ext_id) if emap is not None else None
                    if prev_ext is not None:
                        p_sel, p_loss, p_emit, p_mat, p_quar = prev_ext
                        prev_agg_chk = self._conf_session_aggs.get(b_key)
                        decl_conflict = False
                        if prev_agg_chk is not None:
                            if (
                                obs.expected_selected is not None
                                and prev_agg_chk.ext_expected_selected is not None
                                and prev_agg_chk.ext_expected_selected != obs.expected_selected
                            ):
                                decl_conflict = True
                            if (
                                obs.expected_rows is not None
                                and prev_agg_chk.ext_expected_rows is not None
                                and prev_agg_chk.ext_expected_rows != obs.expected_rows
                            ):
                                decl_conflict = True
                        exact_match = (
                            (not p_quar)
                            and (not decl_conflict)
                            and (p_sel == obs.selected)
                            and (p_emit == obs.emit_ts_ns)
                            and (p_mat == obs.matured_ts_ns)
                            and math.isclose(p_loss, cl_f, rel_tol=0.0, abs_tol=1e-12)
                        )
                        if exact_match:
                            # Exact idempotent replay: DO NOT double-count trade or CA-OCRC!
                            continue
                        if cfg.nonfinite_policy == "raise":
                            raise _InvalidMaturedItemError(
                                kind="conformal",
                                bad_seq=seq,
                                decision_id=None,
                                msg=(
                                    "CONFLICTING_EXTERNAL_DECISION_REPLAY: "
                                    f"external_decision_id={ext_id[1]!r} in bucket={b_key} "
                                    "contradicts previously settled outcome"
                                ),
                            )
                        quarantined_any = True
                        if prev_agg_chk is not None:
                            if journal is not None and b_key not in journal["sess_deltas"]:
                                journal["sess_deltas"][b_key] = prev_agg_chk
                            self._conf_session_aggs[b_key] = prev_agg_chk.with_conflict()
                        self._conf_cert_dirty = True
                        continue

                if obs.decision_id is not None:
                    dec_id = obs.decision_id
                    if journal is not None and dec_id not in journal["ca_rec_deltas"]:
                        journal["ca_rec_deltas"][dec_id] = self._ca_ocrc._recorded_decisions.get(
                            dec_id, _MISSING
                        )
                    self._journal_inflight_touch(journal, dec_id)

                try:
                    self._ca_ocrc.record_outcome(
                        emit_ts_ns=obs.emit_ts_ns,
                        matured_ts_ns=obs.matured_ts_ns,
                        selected=obs.selected,
                        loss=cl_f,
                        include_prob=obs.include_prob,
                        decision_id=obs.decision_id,
                    )
                except (ValueError, TypeError, OverflowError) as exc:
                    # P1-B2-9 [P0]: Any item-specific inner CA-OCRC validation failure routes
                    # through per-item quarantine / rollback-and-eviction (NEVER wedges queue!)
                    if cfg.nonfinite_policy == "raise":
                        raise _InvalidMaturedItemError(
                            kind="conformal",
                            bad_seq=seq,
                            decision_id=obs.decision_id,
                            msg=str(exc),
                        ) from None
                    quarantined_any = True
                    if obs.decision_id is not None:
                        self._retire_open_conformal_decision(obs.decision_id, journal=journal)
                        self._conf_inflight_ids.discard(obs.decision_id)
                        self._ca_ocrc._recorded_decisions.pop(obs.decision_id, None)
                    continue

                # New P1-B2-3: Apply inner CA-OCRC update ONE item at a time in deterministic
                # availability/arrival order (prevents inner contractual-maturity re-sorting!).
                self._ca_ocrc.drain_matured(now_ts_ns)
                if not math.isfinite(float(self._ca_ocrc.threshold)):
                    raise ValueError(
                        "NON_FINITE_CONFORMAL_THRESHOLD: CA-OCRC online threshold became non-finite"
                    )

                # New P1-B2-5: Retire resolved identified decision immediately (O(in-flight) RAM!)
                if obs.decision_id is not None:
                    self._retire_open_conformal_decision(obs.decision_id, journal=journal)
                    self._conf_inflight_ids.discard(obs.decision_id)
                elif obs.external_decision_id is not None:
                    ext_id = obs.external_decision_id
                    if journal is not None and (b_key, ext_id) not in journal["ext_settled_deltas"]:
                        emap_prev = self._conf_ext_settled_ids.get(b_key)
                        journal["ext_settled_deltas"][(b_key, ext_id)] = (
                            emap_prev[ext_id]
                            if (emap_prev is not None and ext_id in emap_prev)
                            else _MISSING
                        )
                    self._conf_ext_settled_ids.setdefault(b_key, {})[ext_id] = (
                        obs.selected,
                        cl_f,
                        obs.emit_ts_ns,
                        obs.matured_ts_ns,
                        False,
                    )

                # P0.6: Key aggregation strictly by authoritative session_bucket ordinal!
                prev_agg = self._conf_session_aggs.get(b_key)
                if journal is not None and b_key not in journal["sess_deltas"]:
                    journal["sess_deltas"][b_key] = _MISSING if prev_agg is None else prev_agg
                if prev_agg is None:
                    sessions_changed = True
                    prev_agg = _SessionConformalAgg()
                self._conf_session_aggs[b_key] = prev_agg.add(
                    obs.selected,
                    cl_f,
                    is_external=(obs.decision_id is None),
                    expected_selected=obs.expected_selected,
                    expected_rows=obs.expected_rows,
                    has_external_id=(obs.external_decision_id is not None),
                )
                touched_buckets.add(b_key)
                matured_valid_any = True

        # P0.7: Promote any newly-matured unresolved internal decisions into overdue buckets!
        overdue_changed = False
        while self._conf_open_mat_heap and self._conf_open_mat_heap[0][0] <= now_ts_ns:
            mat_entry = heapq.heappop(self._conf_open_mat_heap)
            if journal is not None:
                journal["open_mat_popped"].append(mat_entry)
            _m_ts, did_o, b_key_o = mat_entry
            rec_o = self._conf_open_decisions.get(did_o)
            if rec_o is None or rec_o[5] > now_ts_ns:
                continue
            if b_key_o not in self._conf_overdue_buckets:
                if journal is not None and b_key_o not in journal["overdue_deltas"]:
                    journal["overdue_deltas"][b_key_o] = False
                self._conf_overdue_buckets.add(b_key_o)
                overdue_changed = True
                sessions_changed = True

        # Prune old settled session buckets strictly beyond trailing max_blocks * stride + stride
        stride = cfg.conformal_block_size + cfg.conformal_embargo_gap
        max_keep_sessions = cfg.conformal_max_blocks * stride + stride
        if len(self._conf_session_aggs) > max_keep_sessions:
            sorted_keys = sorted(self._conf_session_aggs.keys())
            for old_k in sorted_keys[: len(sorted_keys) - max_keep_sessions]:
                if journal is not None and old_k not in journal["sess_deltas"]:
                    journal["sess_deltas"][old_k] = self._conf_session_aggs[old_k]
                del self._conf_session_aggs[old_k]
                old_emap = self._conf_ext_settled_ids.pop(old_k, None)
                if old_emap is not None and journal is not None:
                    for eid_k, eid_v in old_emap.items():
                        if (old_k, eid_k) not in journal["ext_settled_deltas"]:
                            journal["ext_settled_deltas"][(old_k, eid_k)] = eid_v
            sessions_changed = True
        if sessions_changed:
            self._conf_cached_sess_ids = None

        self._ca_ocrc.drain_matured(now_ts_ns)

        # Pass 6A P0.2: ALWAYS recompute whenever _conf_cert_dirty is set (e.g. new internal
        # emission in an already-settled session or split quarantine write)!
        if not (matured_valid_any or overdue_changed or quarantined_any or self._conf_cert_dirty):
            return (
                self._last_conf_stream_ucb,
                self._last_conf_ready,
                self._last_conf_n_blocks,
                False,
                False,
                False,
            )
        self._conf_cert_dirty = False

        active_buckets_set = set(self._conf_session_aggs.keys()) | self._conf_overdue_buckets
        if not active_buckets_set:
            self._last_conf_stream_ucb = None
            self._last_conf_ready = False
            self._last_conf_invalidated = False
            self._last_conf_n_blocks = 0
            return None, False, 0, matured_valid_any, quarantined_any, False

        if self._conf_cached_sess_ids is None:
            active_sorted = sorted(active_buckets_set)
            if len(active_sorted) > max_keep_sessions:
                active_sorted = active_sorted[-max_keep_sessions:]
            sess_ids = np.array(active_sorted, dtype=np.int64)
            phase_blocks: list[list[np.ndarray]] = []
            for offset in range(stride):
                sub_sess = sess_ids[offset:]
                if sub_sess.size < cfg.conformal_block_size:
                    phase_blocks.append([])
                    continue
                b_list = embargoed_session_block_indices(
                    sub_sess,
                    block_size=cfg.conformal_block_size,
                    embargo_gap=cfg.conformal_embargo_gap,
                )
                if len(b_list) > cfg.conformal_max_blocks:
                    b_list = b_list[-cfg.conformal_max_blocks :]
                # Shift positions back to full sess_ids coordinates
                phase_blocks.append([b + offset for b in b_list])
            self._conf_cached_sess_ids = sess_ids
            self._conf_cached_phase_blocks = phase_blocks
        else:
            sess_ids = self._conf_cached_sess_ids
            phase_blocks = self._conf_cached_phase_blocks

        # P0.5: Contribution is determined STRICTLY by the final trimmed scored blocks!
        scored_buckets: set[int] = set()
        for blocks in phase_blocks:
            for b_idx in blocks:
                for pos in b_idx:
                    scored_buckets.add(int(sess_ids[int(pos)]))
        contributed_to_scored = bool(touched_buckets & scored_buckets)
        min_phase_blocks = min((len(b) for b in phase_blocks), default=0)
        self._last_conf_n_blocks = min_phase_blocks

        # Pass 6A P0.4: Compute conservative per-bucket totals in arbitrary-precision Python ints
        # across ALL retained active buckets & formed blocks BEFORE warm-up early return or any
        # fixed-width int64 narrowing!
        retained_buckets = [int(x) for x in sess_ids.tolist()]
        bucket_stats: dict[int, tuple[int, int, float, bool, bool]] = {}
        any_row_excess = False
        any_ext_conflict = False
        max_rows_bound: int | None = (
            int(cfg.conformal_max_block_rows) if cfg.conformal_max_block_rows is not None else None
        )
        for b_key in retained_buckets:
            agg = self._conf_session_aggs.get(b_key)
            r_s = agg.n_rows if agg is not None else 0
            s_s = agg.n_selected if agg is not None else 0
            err_s = agg.total_err if agg is not None else 0.0
            unver_ext = bool(agg.has_unverified_external) if agg is not None else False
            ext_conflict = bool(agg.ext_completeness_conflict) if agg is not None else False

            r_ext_miss = 0
            s_ext_miss = 0
            # Pass 7A P0.6: Evaluate ext_expected_rows independently of ext_expected_selected!
            if agg is not None and not ext_conflict:
                if agg.ext_expected_selected is not None:
                    s_ext_miss = max(0, agg.ext_expected_selected - agg.n_ext_selected)
                r_ext_miss = s_ext_miss
                if agg.ext_expected_rows is not None:
                    r_ext_miss = max(r_ext_miss, agg.ext_expected_rows - agg.n_ext_rows)

            r_o = 0
            s_o = 0
            open_ids = self._conf_bucket_open_ids.get(b_key)
            if open_ids and (r_s > 0 or b_key in self._conf_overdue_buckets):
                for did_o in open_ids:
                    rec_o = self._conf_open_decisions.get(did_o)
                    if rec_o is not None:
                        r_o += 1
                        if rec_o[1]:
                            s_o += 1

            r_eff = r_s + r_o + r_ext_miss
            s_eff = s_s + s_o + s_ext_miss
            err_eff = err_s + float(s_o + s_ext_miss)
            bucket_stats[b_key] = (r_eff, s_eff, err_eff, unver_ext, ext_conflict)
            if ext_conflict:
                any_ext_conflict = True
            if max_rows_bound is not None and r_eff > max_rows_bound:
                any_row_excess = True

        # Check ALL already-formed phase blocks in pure Python int (zero int64 overflow!)
        if max_rows_bound is not None and not any_row_excess:
            for blocks in phase_blocks:
                for b_idx in blocks:
                    r_tot_py = 0
                    for pos in b_idx:
                        r_tot_py += bucket_stats[int(sess_ids[int(pos)])][0]
                    if r_tot_py > max_rows_bound:
                        any_row_excess = True
                        break
                if any_row_excess:
                    break

        # Pass 6A P0.4 & P0.5: Bound violation or completeness conflict invalidates certification
        # IMMEDIATELY (even during warm-up!) and sets _last_conf_invalidated=True hard-stop!
        if any_row_excess or any_ext_conflict:
            self._last_conf_stream_ucb = 1.0
            self._last_conf_ready = False
            self._last_conf_invalidated = True
            return 1.0, False, min_phase_blocks, matured_valid_any, quarantined_any, False

        self._last_conf_invalidated = False

        if cfg.conformal_min_ready_blocks is None:
            raise RuntimeError("conformal_min_ready_blocks unexpectedly None")
        if min_phase_blocks < cfg.conformal_min_ready_blocks:
            self._last_conf_stream_ucb = None
            self._last_conf_ready = False
            return None, False, min_phase_blocks, matured_valid_any, quarantined_any, False

        # P0-B2-New1: Require deterministic a-priori conformal_max_block_rows (matching Tier A
        # LTTCalibrator) — NEVER normalize trade-weighted risk by data-dependent max(block_rows)!
        if max_rows_bound is None:
            self._last_conf_stream_ucb = None
            self._last_conf_ready = False
            return None, False, min_phase_blocks, matured_valid_any, quarantined_any, False

        phase_arrays: list[tuple[np.ndarray, np.ndarray]] = []
        any_unverified_ext = False
        for blocks in phase_blocks:
            n_b = len(blocks)
            block_sel = np.empty(n_b, dtype=np.float64)
            block_err = np.empty(n_b, dtype=np.float64)
            for b_i, b_idx in enumerate(blocks):
                s_tot = 0
                e_vals: list[float] = []
                for pos in b_idx:
                    _r_eff, s_eff, err_eff, unver_ext, _ext_conflict = bucket_stats[
                        int(sess_ids[int(pos)])
                    ]
                    s_tot += s_eff
                    e_vals.append(err_eff)
                    if unver_ext:
                        any_unverified_ext = True
                block_sel[b_i] = float(s_tot)
                block_err[b_i] = float(neumaier_sum_fp64(e_vals))
            phase_arrays.append((block_sel, block_err))

        inv_max_rows = 1.0 / float(max_rows_bound)
        worst_ucb = 0.0
        for block_sel, block_err in phase_arrays:
            b_err_mass = block_err * inv_max_rows
            b_sel_mass = block_sel * inv_max_rows
            b_underpop = block_sel < float(cfg.conformal_min_block_selections)

            ucb_phase = _selective_risk_eb_ucb_fp64(
                b_err_mass,
                b_sel_mass,
                b_underpop,
                delta=cfg.conformal_delta,
                check_alpha=cfg.conformal_alpha,
            )
            if ucb_phase > worst_ucb:
                worst_ucb = ucb_phase
                if worst_ucb >= 1.0:
                    break

        # P0.7 / Pass 6A P0.1 / Pass 7A P0.5: External feeds without completeness + trade ID NEVER
        # certify safety; 100% selective risk UCB (>= 1.0) on unverified populations MUST hard-stop!
        if any_unverified_ext:
            self._last_conf_ready = False
            if worst_ucb >= 1.0 - 1e-15:
                self._last_conf_stream_ucb = 1.0
                self._last_conf_invalidated = True
            else:
                self._last_conf_stream_ucb = (
                    worst_ucb if worst_ucb > float(cfg.conformal_alpha) else None
                )
            return (
                self._last_conf_stream_ucb,
                False,
                min_phase_blocks,
                matured_valid_any,
                quarantined_any,
                False,
            )

        self._last_conf_stream_ucb = worst_ucb
        self._last_conf_ready = True
        return (
            worst_ucb,
            True,
            min_phase_blocks,
            matured_valid_any,
            quarantined_any,
            contributed_to_scored,
        )

    def step(
        self,
        *,
        decision_ts_ns: int,
        realized_loss: float | None = None,
        var_loss: float | None = None,
        es_loss: float | None = None,
        bet_start_ts_ns: int | None = None,
        bet_matured_ts_ns: int | None = None,
        obs_vector: np.ndarray | Sequence[float] | None = None,
        turbulence_zscore: float | None = None,
        router_probs: np.ndarray | Sequence[float] | None = None,
        router_entropy_norm: float | None = None,
        conformal_risk_ucb: float | None = None,
        conformal_score: float | None = None,
        conformal_loss: float | None = None,
        conformal_selected: bool | None = None,
        conformal_emit_ts_ns: int | None = None,
        conformal_matured_ts_ns: int | None = None,
        conformal_min_matured_ts_ns: int | None = None,
        conformal_include_prob: float | None = None,
        conformal_decision_id: int | None = None,
        conformal_session_id: int | None = None,
        conformal_emit_session_id: int | None = None,
        conformal_is_external: bool = False,
        conformal_session_expected_selected: int | None = None,
        conformal_session_expected_rows: int | None = None,
        conformal_external_decision_id: int | str | None = None,
    ) -> KillSwitchDecision:
        """Advance the strictly causal streaming kill-switch by one observation tick.

        Executes ALL state drains, admissible channel ingestions, and clock updates inside ONE
        O(1)-delta transaction (``New P0-B2-1`` & ``New P0-B2-2``):
        - Inline WWZ26 bets MUST be committed prospectively (``bet_start_ts_ns >= decision_ts_ns``)
          and disjoint from all previously committed intervals (``P0-B2-Add2`` / ``P1.3``).
        - Combined same-emission conformal calls (``conformal_score`` + ``conformal_loss`` with
          ``conformal_decision_id=None`` and ``conformal_is_external=False``) bind strictly to the
          newly minted ``decision_id`` and its earliest maturity (``P1-B2-New`` / ``P1.7``).
        - External conformal outcomes require explicit ``conformal_session_expected_selected``
          completeness evidence to participate in certification (``P0.7``).
        - Under ``"raise"``, any invalid observable or matured item rolls back 100% of detector
          state, inner CA-OCRC clock, and clocks atomically (evicting ONLY a corrupted delayed
          matured item with bounded diagnostics so retries succeed cleanly!).
        - Under ``"abstain"``, independently admissible channels and valid matured siblings are
          ALWAYS committed before emitting safe abstention with honest per-channel telemetry,
          including genuine routing-collapse and fast-weight reset flags (``P1.8``).
        """
        cfg = self.config
        now_ts = self._validate_ts(decision_ts_ns, "decision_ts_ns")
        if self._last_emitted_ts_ns is not None and now_ts < self._last_emitted_ts_ns:
            raise ValueError(
                f"NON_MONOTONIC_STREAM_TIMESTAMP: decision_ts_ns={now_ts} < "
                f"last_emitted_ts_ns={self._last_emitted_ts_ns}"
            )
        self._check_event_clock(now_ts, "decision_ts_ns")

        exp_sel_val: int | None = None
        if conformal_session_expected_selected is not None:
            exp_sel_val = _validate_strict_nonneg_int64(
                conformal_session_expected_selected, "conformal_session_expected_selected"
            )
        exp_rows_val: int | None = None
        if conformal_session_expected_rows is not None:
            exp_rows_val = _validate_strict_nonneg_int64(
                conformal_session_expected_rows, "conformal_session_expected_rows"
            )
            if exp_sel_val is not None and exp_rows_val < exp_sel_val:
                raise ValueError(
                    f"conformal_session_expected_rows ({exp_rows_val}) must be >= "
                    f"conformal_session_expected_selected ({exp_sel_val})"
                )
        ext_dec_id_val: tuple[str, int | str] | None = None
        if conformal_external_decision_id is not None:
            ext_dec_id_val = _validate_external_decision_id(
                conformal_external_decision_id, "conformal_external_decision_id"
            )

        # ONE unified atomic transaction across EVERY exit path (New P0-B2-1 / New P0-B2-2)!
        journal = self._begin_step_journal(save_rng=(conformal_score is not None))
        try:
            obs_channel_bad = False

            def _record_nonfinite(detail: str) -> None:
                nonlocal obs_channel_bad
                if cfg.nonfinite_policy == "raise":
                    raise ValueError(f"NON_FINITE_KILLSWITCH_INPUT: {detail}")
                obs_channel_bad = True

            # 1. Detector 1: WWZ26 + chronological uncapped log-space Shiryaev-Roberts E-Detector
            has_wwz_any = (
                (realized_loss is not None) or (var_loss is not None) or (es_loss is not None)
            )
            if has_wwz_any:
                if realized_loss is None or var_loss is None or es_loss is None:
                    raise ValueError(
                        "realized_loss, var_loss, and es_loss must be provided together"
                    )
                v_f = _safe_to_float(var_loss)
                e_f = _safe_to_float(es_loss)
                if not math.isfinite(v_f):
                    _record_nonfinite(f"var_loss={_safe_payload_desc(var_loss)}")
                elif not math.isfinite(e_f):
                    _record_nonfinite(f"es_loss={_safe_payload_desc(es_loss)}")
                else:
                    if e_f < v_f:
                        raise ValueError(
                            f"INVALID_ES_BELOW_VAR_REJECTED: es_loss={e_f} < var_loss={v_f}"
                        )
                    # P0-B2-Add2: Inline WWZ26 bets MUST commit prospectively (b_start >= now_ts)!
                    # Already-started intervals MUST be committed via register_wwz26_forecast().
                    raw_b_start = bet_start_ts_ns if bet_start_ts_ns is not None else now_ts
                    b_start = self._validate_ts(raw_b_start, "bet_start_ts_ns")
                    b_mat = (
                        self._validate_ts(bet_matured_ts_ns, "bet_matured_ts_ns")
                        if bet_matured_ts_ns is not None
                        else now_ts
                    )
                    if b_start < now_ts:
                        raise ValueError(
                            f"UNCOMMITTED_WWZ26_FORECAST: inline WWZ26 bet has "
                            f"bet_start_ts_ns ({b_start}) < decision_ts_ns ({now_ts}); "
                            "register prospective forecasts via register_wwz26_forecast() "
                            "prior to bet_start_ts_ns"
                        )
                    if b_mat <= b_start:
                        raise ValueError(
                            f"bet_matured_ts_ns ({b_mat}) must be > bet_start_ts_ns ({b_start})"
                        )
                    # P0-B2-New3 / P1.3: Reject overlapping WWZ intervals prospectively in O(log N)!
                    self._check_and_reserve_wwz_interval(b_start, b_mat, journal=journal)
                    self._push_edet_pending(
                        _PendingEBet(
                            start_ts_ns=b_start,
                            matured_ts_ns=b_mat,
                            delivered_avail_ts_ns=now_ts,
                            loss_payload=realized_loss,
                            var_loss=v_f,
                            es_loss=e_f,
                        ),
                        journal=journal,
                    )
            edet_quarantined = self._drain_edet(now_ts, journal=journal)

            edet_sr_max_ratio, edet_alarm_active = self._current_edet_ratio_and_alarm()
            s_edet = (
                1.0
                if edet_alarm_active
                else _smooth_ramp(edet_sr_max_ratio, cfg.edet_warn_ratio, 1.0)
            )

            # 2. Detector 2: Strictly lagged coordinate-safe Mahalanobis Turbulence (New P1-B2-6)
            obs_arr: np.ndarray | None = None
            if obs_vector is not None:
                cand_arr = np.asarray(obs_vector, dtype=np.float64)
                if cand_arr.ndim != 1 or cand_arr.size < 1:
                    raise ValueError(
                        f"obs_vector must be non-empty 1-D, got shape {cand_arr.shape}"
                    )
                if not np.isfinite(cand_arr).all():
                    _record_nonfinite("obs_vector contains non-finite values")
                else:
                    k_dim = int(cand_arr.shape[0])
                    if self._obs_dim is None and (k_dim + 2 > cfg.turb_window):
                        raise ValueError(
                            f"obs_vector dimension k_dim={k_dim} requires turb_window >= "
                            f"k_dim + 2 ({k_dim + 2}), got turb_window={cfg.turb_window}"
                        )
                    if self._obs_dim is not None and k_dim != self._obs_dim:
                        raise ValueError(
                            f"obs_vector dimension changed from {self._obs_dim} to {k_dim}"
                        )
                    obs_arr = cand_arr

            z_ext_valid: float | None = None
            if turbulence_zscore is not None:
                z_cand = _safe_to_float(turbulence_zscore)
                if not math.isfinite(z_cand):
                    _record_nonfinite(f"turbulence_zscore={_safe_payload_desc(turbulence_zscore)}")
                else:
                    z_ext_valid = z_cand

            # New P0-B2-2: Preserve last valid turbulence evidence whenever a calculation faults!
            d_t: float | None = self._last_turb_d
            z_turb = self._last_turb_z
            turb_ready = self._last_turb_ready
            turb_nonfinite = False
            if obs_arr is not None:
                cand_d, cand_z, cand_ready, turb_nonfinite = self._compute_streaming_turbulence(
                    obs_arr, journal=journal
                )
                if not turb_nonfinite:
                    d_t, z_turb, turb_ready = cand_d, cand_z, cand_ready
            if z_ext_valid is not None:
                z_turb = (
                    max(z_turb, z_ext_valid)
                    if (obs_arr is not None and not turb_nonfinite)
                    else z_ext_valid
                )
            if (obs_arr is not None and not turb_nonfinite) or z_ext_valid is not None:
                self._last_turb_d = d_t
                self._last_turb_z = z_turb
                self._last_turb_ready = turb_ready
            flash_crash_triggered = (z_turb >= float(cfg.flash_crash_z)) or (
                d_t is not None and d_t >= float(cfg.flash_crash_d)
            )
            s_turb = (
                1.0
                if flash_crash_triggered
                else _smooth_ramp(z_turb, cfg.turb_z_warn, cfg.turb_z_break)
            )

            # 3. Detector 3: MoE Expert-Routing Entropy + SAR/DeYO collapse check
            has_valid_router = False
            eff_entropy = self._last_router_entropy
            if router_probs is not None:
                arr_p = np.asarray(router_probs, dtype=np.float64)
                if arr_p.ndim != 1 or arr_p.size < 2:
                    raise ValueError(
                        f"router_probs must be 1-D with len >= 2, got shape {arr_p.shape}"
                    )
                if not np.isfinite(arr_p).all():
                    _record_nonfinite("router_probs contains non-finite values")
                else:
                    eff_entropy = normalized_shannon_entropy_fp64(arr_p)
                    has_valid_router = True
            if router_entropy_norm is not None:
                ent_f = _safe_to_float(router_entropy_norm)
                if not math.isfinite(ent_f):
                    _record_nonfinite(
                        f"router_entropy_norm={_safe_payload_desc(router_entropy_norm)}"
                    )
                else:
                    if ent_f < -1e-9 or ent_f > 1.0 + 1e-9:
                        raise ValueError(f"router_entropy_norm must lie in [0, 1], got {ent_f}")
                    ent_clamped = min(max(ent_f, 0.0), 1.0)
                    eff_entropy = max(eff_entropy, ent_clamped) if has_valid_router else ent_clamped
                    has_valid_router = True

            if has_valid_router:
                self._last_router_entropy = eff_entropy
                self._router_obs_count += 1
                if self._router_entropy_ema is None:
                    self._router_entropy_ema = eff_entropy
                else:
                    a_ema = float(cfg.entropy_ema_alpha)
                    self._router_entropy_ema = (1.0 - a_ema) * self._router_entropy_ema + (
                        a_ema * eff_entropy
                    )
            router_entropy_ema = (
                eff_entropy if self._router_entropy_ema is None else float(self._router_entropy_ema)
            )
            s_entropy = _smooth_ramp(eff_entropy, cfg.entropy_warn, cfg.entropy_break)

            # 4a. Direct conformal risk UCB (admissible independently of companion NaNs!)
            ucb_direct: float | None = None
            if conformal_risk_ucb is not None:
                ucb_cand = _safe_to_float(conformal_risk_ucb)
                if not math.isfinite(ucb_cand):
                    _record_nonfinite(
                        f"conformal_risk_ucb={_safe_payload_desc(conformal_risk_ucb)}"
                    )
                else:
                    if ucb_cand < -1e-12 or ucb_cand > 1.0 + 1e-12:
                        raise ValueError(f"conformal_risk_ucb must lie in [0, 1], got {ucb_cand}")
                    ucb_direct = min(max(ucb_cand, 0.0), 1.0)

            # 4b. Detector 4: Phase-invariant Selective Conformal Risk UCB + CA-OCRC
            # Drain already-queued observable feedback FIRST!
            pre_ucb, pre_ready, pre_n_blocks, _pre_matured, conf_q_pre, pre_scored = (
                self._drain_conformal(now_ts, journal=journal)
            )

            # Check conformal_include_prob finiteness unconditionally even if loss is None!
            pi_obs_ok = True
            if conformal_include_prob is not None:
                pi_cand = _safe_to_float(conformal_include_prob)
                if not math.isfinite(pi_cand):
                    _record_nonfinite(
                        f"conformal_include_prob={_safe_payload_desc(conformal_include_prob)}"
                    )
                    pi_obs_ok = False

            # P1-B2-New / Pass 5A P1.7: Detect same-emission combined call (conformal_score +
            # conformal_loss without conformal_decision_id and conformal_is_external=False)!
            # Omitting BOTH optional clocks defaults to binding the newly minted ID & its
            # earliest maturity (rejecting ambiguous backdated timing without explicit provenance).
            is_same_emission_conf = False
            if (
                conformal_loss is not None
                and conformal_score is not None
                and conformal_decision_id is None
                and not conformal_is_external
            ):
                if conformal_emit_ts_ns is not None:
                    c_emit_peek = self._validate_ts(conformal_emit_ts_ns, "conformal_emit_ts_ns")
                    if c_emit_peek != now_ts:
                        raise ValueError(
                            "AMBIGUOUS_COMBINED_CONFORMAL_FEEDBACK: combined conformal_score "
                            f"and conformal_loss with conformal_emit_ts_ns={c_emit_peek} != "
                            f"decision_ts_ns={now_ts} requires explicit conformal_decision_id "
                            "or conformal_is_external=True"
                        )
                    is_same_emission_conf = True
                elif conformal_matured_ts_ns is not None:
                    c_mat_peek = self._validate_ts(
                        conformal_matured_ts_ns, "conformal_matured_ts_ns"
                    )
                    if c_mat_peek <= now_ts:
                        raise ValueError(
                            "AMBIGUOUS_COMBINED_CONFORMAL_FEEDBACK: combined conformal_score "
                            f"and conformal_loss with conformal_matured_ts_ns={c_mat_peek} <= "
                            f"decision_ts_ns={now_ts} requires explicit conformal_decision_id "
                            "or conformal_is_external=True"
                        )
                    is_same_emission_conf = True
                else:
                    is_same_emission_conf = True

            # New P1-B2-3: Ingest inline conformal feedback for older/external IDs BEFORE scoring
            # conformal_score so inline and split APIs produce identical thresholds & selections!
            post_ucb, post_ready, post_n_blocks, conf_q_post, post_scored = (
                pre_ucb,
                pre_ready,
                pre_n_blocks,
                False,
                False,
            )
            if conformal_loss is not None and not is_same_emission_conf:
                if pi_obs_ok:
                    c_mat = (
                        self._validate_ts(conformal_matured_ts_ns, "conformal_matured_ts_ns")
                        if conformal_matured_ts_ns is not None
                        else now_ts
                    )
                    if conformal_decision_id is not None:
                        dec_key = _validate_strict_id(
                            conformal_decision_id, "conformal_decision_id"
                        )
                        rec = self._conf_open_decisions.get(dec_key)
                        if rec is None or dec_key in self._conf_inflight_ids:
                            raise ValueError(
                                f"Unknown or already-recorded conformal_decision_id="
                                f"{conformal_decision_id}"
                            )
                        (
                            rec_emit,
                            rec_sel,
                            rec_pi,
                            _rec_thresh,
                            rec_sess,
                            rec_min_mat,
                            rec_bucket,
                        ) = rec
                        if conformal_emit_ts_ns is not None:
                            c_emit = self._validate_ts(conformal_emit_ts_ns, "conformal_emit_ts_ns")
                            if c_emit != rec_emit:
                                raise ValueError(
                                    f"conformal_emit_ts_ns ({c_emit}) != recorded ({rec_emit})"
                                )
                        else:
                            c_emit = rec_emit
                        if c_mat < c_emit:
                            raise ValueError(
                                f"conformal_matured_ts_ns ({c_mat}) must be >= "
                                f"conformal_emit_ts_ns ({c_emit})"
                            )
                        if c_mat < rec_min_mat:
                            raise ValueError(
                                f"PREMATURE_HORIZON_MATURITY: conformal_matured_ts_ns ({c_mat}) < "
                                f"emission-bound earliest_matured_ts_ns ({rec_min_mat})"
                            )
                        if conformal_selected is not None and bool(conformal_selected) != rec_sel:
                            raise ValueError(
                                f"conformal_selected ({conformal_selected}) contradicts recorded "
                                f"decision ({rec_sel})"
                            )
                        sel_flag = rec_sel
                        if conformal_include_prob is not None:
                            pi_arg = _safe_to_float(conformal_include_prob)
                            if not math.isclose(pi_arg, rec_pi, rel_tol=0.0, abs_tol=1e-12):
                                raise ValueError(
                                    f"conformal_include_prob ({pi_arg}) contradicts recorded "
                                    f"propensity ({rec_pi})"
                                )
                        pi_f = rec_pi
                        if conformal_session_id is not None:
                            sess_arg = self._validate_session_id(conformal_session_id)
                            if sess_arg != rec_sess:
                                raise ValueError(
                                    f"CONFORMAL_SESSION_ID_MISMATCH: delivered "
                                    f"session_id={sess_arg} != emission-bound "
                                    f"session_id={rec_sess}"
                                )
                        sess_val = rec_sess
                        bucket_val = rec_bucket
                        bound_dec_id: int | None = dec_key
                        self._journal_inflight_touch(journal, dec_key)
                        self._conf_inflight_ids.add(dec_key)
                    else:
                        if conformal_selected is None or conformal_include_prob is None:
                            raise ValueError(
                                "External conformal outcome without conformal_decision_id requires "
                                "explicit conformal_selected and conformal_include_prob "
                                "(silent default selected=True, include_prob=1.0 is forbidden!)"
                            )
                        if conformal_emit_ts_ns is not None:
                            c_emit = self._validate_ts(conformal_emit_ts_ns, "conformal_emit_ts_ns")
                            min_mat_ext = self._compute_earliest_conformal_maturity(c_emit)
                            if c_mat < c_emit:
                                raise ValueError(
                                    f"conformal_matured_ts_ns ({c_mat}) must be >= "
                                    f"conformal_emit_ts_ns ({c_emit})"
                                )
                            if c_mat < min_mat_ext:
                                raise ValueError(
                                    f"PREMATURE_HORIZON_MATURITY: conformal_matured_ts_ns "
                                    f"({c_mat}) < required earliest maturity ({min_mat_ext})"
                                )
                        else:
                            c_emit = self._derive_external_conformal_emit_ts(c_mat)
                        sel_flag = bool(conformal_selected)
                        pi_f = _safe_to_float(conformal_include_prob)
                        if not (0.0 <= pi_f <= 1.0):
                            raise ValueError(
                                f"conformal_include_prob must lie in [0, 1], got {pi_f}"
                            )
                        # Pass 5A P0.4: Apply exact Tier A certified propensity predicate to BOTH
                        # selected AND unselected observations at admission!
                        if sel_flag or self._ca_ocrc.certification_valid:
                            if pi_f <= 0.0:
                                raise ValueError(
                                    f"Conformal outcome requires include_prob > 0 "
                                    f"(selected={sel_flag}, certification_valid="
                                    f"{self._ca_ocrc.certification_valid}), got {pi_f}"
                                )
                            if (
                                pi_f < _MIN_IPW_PROPENSITY
                                or not math.isfinite(1.0 / pi_f)
                                or not math.isfinite(float(cfg.conformal_step_size) / pi_f)
                            ):
                                raise ValueError(
                                    f"UNREPRESENTABLE_IPW_PROPENSITY: include_prob={pi_f} "
                                    f"below representable floor {_MIN_IPW_PROPENSITY}"
                                )
                            if (
                                self._ca_ocrc.certification_valid
                                and pi_f < self._ca_ocrc.min_propensity
                            ):
                                raise ValueError(
                                    f"Conformal include_prob ({pi_f}) below certified "
                                    f"min_propensity ({self._ca_ocrc.min_propensity})"
                                )
                        sess_val, bucket_val = self._bind_emit_session_id(
                            c_emit,
                            conformal_session_id,
                            journal=journal,
                            is_live_emission=(conformal_emit_ts_ns is None or c_emit == now_ts),
                        )
                        bound_dec_id = None

                    self._push_conf_pending(
                        _PendingConformalObs(
                            emit_ts_ns=c_emit,
                            matured_ts_ns=c_mat,
                            delivered_avail_ts_ns=now_ts,
                            session_id=sess_val,
                            selected=sel_flag,
                            loss_payload=conformal_loss,
                            include_prob=pi_f,
                            decision_id=bound_dec_id,
                            session_bucket=bucket_val,
                            expected_selected=(exp_sel_val if bound_dec_id is None else None),
                            expected_rows=(exp_rows_val if bound_dec_id is None else None),
                            external_decision_id=(ext_dec_id_val if bound_dec_id is None else None),
                        ),
                        journal=journal,
                    )
                    (
                        post_ucb,
                        post_ready,
                        post_n_blocks,
                        _post_matured,
                        conf_q_post,
                        post_scored,
                    ) = self._drain_conformal(now_ts, journal=journal)
                else:
                    # Pass 7A P0.1: Under "abstain", non-finite conformal_include_prob MUST NOT
                    # drop failing external or internal sessions (which would restore an older
                    # clean certificate!). Queue as quarantined NaN payload to bind maturity,
                    # preserve declared populations, and charge conservative unit loss 1.0!
                    c_mat = (
                        self._validate_ts(conformal_matured_ts_ns, "conformal_matured_ts_ns")
                        if conformal_matured_ts_ns is not None
                        else now_ts
                    )
                    if conformal_decision_id is not None:
                        dec_key = _validate_strict_id(
                            conformal_decision_id, "conformal_decision_id"
                        )
                        rec = self._conf_open_decisions.get(dec_key)
                        if rec is None or dec_key in self._conf_inflight_ids:
                            raise ValueError(
                                f"Unknown or already-recorded conformal_decision_id="
                                f"{conformal_decision_id}"
                            )
                        (
                            rec_emit,
                            rec_sel,
                            rec_pi,
                            _rec_thresh,
                            rec_sess,
                            rec_min_mat,
                            rec_bucket,
                        ) = rec
                        if conformal_emit_ts_ns is not None:
                            c_emit = self._validate_ts(conformal_emit_ts_ns, "conformal_emit_ts_ns")
                            if c_emit != rec_emit:
                                raise ValueError(
                                    f"conformal_emit_ts_ns ({c_emit}) != recorded ({rec_emit})"
                                )
                        else:
                            c_emit = rec_emit
                        if c_mat < c_emit:
                            raise ValueError(
                                f"conformal_matured_ts_ns ({c_mat}) must be >= "
                                f"conformal_emit_ts_ns ({c_emit})"
                            )
                        if c_mat < rec_min_mat:
                            raise ValueError(
                                f"PREMATURE_HORIZON_MATURITY: conformal_matured_ts_ns ({c_mat}) < "
                                f"emission-bound earliest_matured_ts_ns ({rec_min_mat})"
                            )
                        if conformal_selected is not None and bool(conformal_selected) != rec_sel:
                            raise ValueError(
                                f"conformal_selected ({conformal_selected}) contradicts recorded "
                                f"decision ({rec_sel})"
                            )
                        if conformal_session_id is not None:
                            sess_arg = self._validate_session_id(conformal_session_id)
                            if sess_arg != rec_sess:
                                raise ValueError(
                                    f"CONFORMAL_SESSION_ID_MISMATCH: delivered "
                                    f"session_id={sess_arg} != emission-bound "
                                    f"session_id={rec_sess}"
                                )
                        self._journal_inflight_touch(journal, dec_key)
                        self._conf_inflight_ids.add(dec_key)
                        self._push_conf_pending(
                            _PendingConformalObs(
                                emit_ts_ns=c_emit,
                                matured_ts_ns=c_mat,
                                delivered_avail_ts_ns=now_ts,
                                session_id=rec_sess,
                                selected=rec_sel,
                                loss_payload=float("nan"),
                                include_prob=rec_pi,
                                decision_id=dec_key,
                                session_bucket=rec_bucket,
                            ),
                            journal=journal,
                        )
                    else:
                        if conformal_selected is None:
                            raise ValueError(
                                "External conformal outcome without conformal_decision_id requires "
                                "explicit conformal_selected"
                            )
                        if conformal_emit_ts_ns is not None:
                            c_emit = self._validate_ts(conformal_emit_ts_ns, "conformal_emit_ts_ns")
                            min_mat_ext = self._compute_earliest_conformal_maturity(c_emit)
                            if c_mat < c_emit:
                                raise ValueError(
                                    f"conformal_matured_ts_ns ({c_mat}) must be >= "
                                    f"conformal_emit_ts_ns ({c_emit})"
                                )
                            if c_mat < min_mat_ext:
                                raise ValueError(
                                    f"PREMATURE_HORIZON_MATURITY: conformal_matured_ts_ns "
                                    f"({c_mat}) < required earliest maturity ({min_mat_ext})"
                                )
                        else:
                            c_emit = self._derive_external_conformal_emit_ts(c_mat)
                        sel_flag = bool(conformal_selected)
                        sess_val, bucket_val = self._bind_emit_session_id(
                            c_emit,
                            conformal_session_id,
                            journal=journal,
                            is_live_emission=(conformal_emit_ts_ns is None or c_emit == now_ts),
                        )
                        self._push_conf_pending(
                            _PendingConformalObs(
                                emit_ts_ns=c_emit,
                                matured_ts_ns=c_mat,
                                delivered_avail_ts_ns=now_ts,
                                session_id=sess_val,
                                selected=sel_flag,
                                loss_payload=float("nan"),
                                include_prob=1.0,
                                decision_id=None,
                                session_bucket=bucket_val,
                                expected_selected=exp_sel_val,
                                expected_rows=exp_rows_val,
                                external_decision_id=ext_dec_id_val,
                            ),
                            journal=journal,
                        )
                    (
                        post_ucb,
                        post_ready,
                        post_n_blocks,
                        _post_matured,
                        conf_q_post,
                        post_scored,
                    ) = self._drain_conformal(now_ts, journal=journal)

            ucb_stream, conf_ready, conf_n_blocks = post_ucb, post_ready, post_n_blocks
            contributed_scored = pre_scored or post_scored
            conf_quarantined = conf_q_pre or conf_q_post
            split_quarantined = self._pending_split_quarantine
            self._pending_split_quarantine = False

            # Score new conformal decision AFTER draining all observable feedback (New P1-B2-3)!
            dec_id_out: int | None = None
            dec_sel_out: bool | None = None
            dec_pi_out: float | None = None
            dec_thresh_out: float | None = None
            emit_sess_out: int | None = None
            emit_bucket_out: int | None = None
            earliest_mat_out: int | None = None
            if conformal_score is not None:
                sc_cand = _safe_to_float(conformal_score)
                if not math.isfinite(sc_cand):
                    _record_nonfinite(f"conformal_score={_safe_payload_desc(conformal_score)}")
                else:
                    default_min_mat = self._compute_earliest_conformal_maturity(now_ts)
                    if conformal_min_matured_ts_ns is not None:
                        earliest_mat = self._validate_ts(
                            conformal_min_matured_ts_ns, "conformal_min_matured_ts_ns"
                        )
                        if earliest_mat < default_min_mat:
                            raise ValueError(
                                f"PREMATURE_HORIZON_MATURITY: conformal_min_matured_ts_ns "
                                f"({earliest_mat}) < required horizon floor ({default_min_mat})"
                            )
                    else:
                        earliest_mat = default_min_mat
                    raw_emit_sess = (
                        conformal_emit_session_id
                        if conformal_emit_session_id is not None
                        else (conformal_session_id if conformal_decision_id is None else None)
                    )
                    emit_sess, emit_bucket = self._bind_emit_session_id(
                        now_ts, raw_emit_sess, journal=journal, is_live_emission=True
                    )
                    dec_id_out, dec_sel_out, dec_pi_out, dec_thresh_out = (
                        self._ca_ocrc.decide_with_id(sc_cand, current_ts_ns=now_ts)
                    )
                    if dec_id_out not in journal["ca_rec_deltas"]:
                        journal["ca_rec_deltas"][dec_id_out] = _MISSING
                    self._register_open_conformal_decision(
                        dec_id=dec_id_out,
                        emit_ts=now_ts,
                        sel=dec_sel_out,
                        pi=dec_pi_out,
                        lam=dec_thresh_out,
                        emit_sess=emit_sess,
                        earliest_mat=earliest_mat,
                        session_bucket=emit_bucket,
                        journal=journal,
                    )
                    emit_sess_out = emit_sess
                    emit_bucket_out = emit_bucket
                    earliest_mat_out = earliest_mat

            # P1-B2-New / Pass 5A P1.7: Bind same-emission feedback strictly to newly minted ID
            # AFTER selection (defaulting omitted maturity to earliest_mat_out)!
            if is_same_emission_conf and dec_id_out is not None and pi_obs_ok:
                if (
                    dec_sel_out is None
                    or dec_pi_out is None
                    or emit_sess_out is None
                    or emit_bucket_out is None
                    or earliest_mat_out is None
                ):
                    raise RuntimeError("Same-emission conformal state fields unexpectedly None")
                c_mat_same = (
                    self._validate_ts(conformal_matured_ts_ns, "conformal_matured_ts_ns")
                    if conformal_matured_ts_ns is not None
                    else earliest_mat_out
                )
                if c_mat_same < now_ts:
                    raise ValueError(
                        f"conformal_matured_ts_ns ({c_mat_same}) must be >= emit_ts_ns ({now_ts})"
                    )
                if c_mat_same < earliest_mat_out:
                    raise ValueError(
                        f"PREMATURE_HORIZON_MATURITY: conformal_matured_ts_ns ({c_mat_same}) < "
                        f"emission-bound earliest_matured_ts_ns ({earliest_mat_out})"
                    )
                if conformal_selected is not None and bool(conformal_selected) != dec_sel_out:
                    raise ValueError(
                        f"conformal_selected ({conformal_selected}) contradicts generated "
                        f"decision ({dec_sel_out}); pass conformal_is_external=True for "
                        "independent external system outcomes"
                    )
                if conformal_include_prob is not None:
                    pi_arg = _safe_to_float(conformal_include_prob)
                    if not math.isclose(pi_arg, dec_pi_out, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(
                            f"conformal_include_prob ({pi_arg}) contradicts generated "
                            f"propensity ({dec_pi_out}); pass conformal_is_external=True for "
                            "independent external system outcomes"
                        )
                # Update tracked decision's contractual maturity if c_mat_same > earliest_mat_out
                if c_mat_same > earliest_mat_out:
                    self._conf_open_decisions[dec_id_out] = (
                        now_ts,
                        dec_sel_out,
                        dec_pi_out,
                        float(dec_thresh_out) if dec_thresh_out is not None else 0.5,
                        emit_sess_out,
                        c_mat_same,
                        emit_bucket_out,
                    )
                    mat_upd = (c_mat_same, dec_id_out, emit_bucket_out)
                    heapq.heappush(self._conf_open_mat_heap, mat_upd)
                    journal["open_mat_pushed"].append(mat_upd)
                self._journal_inflight_touch(journal, dec_id_out)
                self._conf_inflight_ids.add(dec_id_out)
                self._push_conf_pending(
                    _PendingConformalObs(
                        emit_ts_ns=now_ts,
                        matured_ts_ns=c_mat_same,
                        delivered_avail_ts_ns=now_ts,
                        session_id=emit_sess_out,
                        selected=dec_sel_out,
                        loss_payload=conformal_loss,
                        include_prob=dec_pi_out,
                        decision_id=dec_id_out,
                        session_bucket=emit_bucket_out,
                    ),
                    journal=journal,
                )

            # Pass 6A P0.2: If emitting a new internal decision dirtied a settled/scored bucket,
            # refresh the certificate immediately on this tick before computing risk controls!
            if self._conf_cert_dirty:
                (
                    ucb_stream,
                    conf_ready,
                    conf_n_blocks,
                    _emit_matured,
                    conf_q_emit,
                    _emit_scored,
                ) = self._drain_conformal(now_ts, journal=journal)
                conf_quarantined = conf_quarantined or conf_q_emit

            # New P0-B2-2 / Pass 5A P0.5: Clear direct-UCB latch ONLY when fresh feedback landed
            # inside the final trimmed scored blocks AND the certificate is valid/ready!
            if ucb_direct is not None:
                self._latched_direct_ucb = ucb_direct
            elif contributed_scored and conf_ready:
                self._latched_direct_ucb = None

            if self._latched_direct_ucb is not None and ucb_stream is not None:
                eff_ucb: float | None = max(self._latched_direct_ucb, ucb_stream)
            elif self._latched_direct_ucb is not None:
                eff_ucb = self._latched_direct_ucb
            else:
                eff_ucb = ucb_stream
            self._last_conf_ucb = eff_ucb

            # Verify online conformal threshold finiteness before ANY commit (New P1-B2-7)!
            cur_conf_thresh = float(self._ca_ocrc.threshold)
            if not math.isfinite(cur_conf_thresh) or not (0.0 <= cur_conf_thresh <= 1.0):
                raise ValueError(f"INVALID_CONFORMAL_THRESHOLD: threshold={cur_conf_thresh!r}")

            # Pass 6A P0.5 / Pass 7A P0.5: Explicit certificate invalidation OR 100% selective
            # risk UCB (eff_ucb >= 1.0) is ALWAYS a hard-stop regardless of conformal_break_margin!
            conf_invalidated = bool(self._last_conf_invalidated) or (
                eff_ucb is not None and eff_ucb >= 1.0 - 1e-15
            )
            conformal_violation = conf_invalidated or (
                (eff_ucb is not None) and (eff_ucb > float(cfg.conformal_alpha))
            )
            s_conf = (
                1.0
                if conf_invalidated
                else (
                    _smooth_ramp(
                        eff_ucb - float(cfg.conformal_alpha),
                        0.0,
                        float(cfg.conformal_break_margin),
                    )
                    if eff_ucb is not None
                    else 0.0
                )
            )

            # Pass 5A P1.8: Evaluate SAR/DeYO routing collapse & fast-weight reset from valid
            # channels BEFORE the failsafe branch so companion NaNs never suppress a genuine reset!
            orthogonal_risk_elevated = (
                (s_turb > 0.0) or (s_edet > 0.0) or conformal_violation or flash_crash_triggered
            )
            spurious_collapse_detected = (
                has_valid_router
                and (router_entropy_ema < float(cfg.entropy_collapse_low))
                and orthogonal_risk_elevated
            )
            request_fast_weight_reset = bool(spurious_collapse_detected)

            # P1-B2-9 / New P0-B2-1 / New P0-B2-2 / P2-B2-New3 / P1.8: Under "abstain", commit
            # valid state & matured siblings, advance clocks atomically, and emit honest failsafe!
            if (
                obs_channel_bad
                or edet_quarantined
                or conf_quarantined
                or split_quarantined
                or turb_nonfinite
            ):
                self._trim_threshold_history()
                step_idx = self._step_index
                self._step_index += 1
                self._last_emitted_ts_ns = now_ts
                self._last_updated_ts_ns = now_ts
                self._last_event_ts_ns = now_ts
                return self._make_nonfinite_abstain_decision(
                    now_ts,
                    step_idx=step_idx,
                    s_edet=s_edet,
                    s_turb=s_turb,
                    s_entropy=s_entropy,
                    s_conf=s_conf,
                    conformal_violation=conformal_violation,
                    flash_crash_triggered=flash_crash_triggered,
                    spurious_collapse_detected=spurious_collapse_detected,
                    request_fast_weight_reset=request_fast_weight_reset,
                    dec_id_out=dec_id_out,
                    dec_sel_out=dec_sel_out,
                    dec_pi_out=dec_pi_out,
                    dec_thresh_out=dec_thresh_out,
                )

            # 5. Deterministic Causal Fusion with overflow-safe prescaled channel weights
            # (New P1-B2-7: e.g. w=(0, 1e308, 0, 1e308) normalizes cleanly without overflow!)
            w_tuple = (cfg.w_edet, cfg.w_turb, cfg.w_entropy, cfg.w_conf)
            w_max = max(w_tuple)
            w_norm = [w / w_max for w in w_tuple]
            w_sum = float(neumaier_sum_fp64(w_norm))
            weighted_stress = (
                float(
                    neumaier_sum_fp64(
                        [
                            w_norm[0] * s_edet,
                            w_norm[1] * s_turb,
                            w_norm[2] * s_entropy,
                            w_norm[3] * s_conf,
                        ]
                    )
                )
                / w_sum
            )

            channel_scores = {
                "edet": s_edet,
                "turbulence": s_turb,
                "router_entropy": s_entropy,
                "conformal": s_conf,
            }
            dom_name, max_stress = max(channel_scores.items(), key=lambda kv: kv[1])
            dominant_channel = (
                "spurious_collapse"
                if spurious_collapse_detected and max_stress <= 0.5
                else ("none" if max_stress <= 0.0 else dom_name)
            )

            combined_stress = min(
                1.0, max(max_stress, float(cfg.corroboration_gain) * weighted_stress)
            )
            if spurious_collapse_detected:
                combined_stress = max(combined_stress, float(cfg.break_threshold))
            is_break = (
                (combined_stress >= float(cfg.break_threshold))
                or edet_alarm_active
                or flash_crash_triggered
                or spurious_collapse_detected
                or conf_invalidated
                or (s_conf >= 1.0)
            )

            if is_break:
                alert = RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN
                ttt_lr_scale = 0.0
                ttt_momentum_scale = 0.0
                gross_exposure_cap = float(cfg.hard_gross_floor_min)
            else:
                u = min(max(combined_stress / float(cfg.break_threshold), 0.0), 1.0)
                ttt_lr_scale = float(max(0.0, (1.0 - u) ** float(cfg.ttt_brake_power)))
                ttt_momentum_scale = ttt_lr_scale
                floor_min = float(cfg.hard_gross_floor_min)
                gross_exposure_cap = float(
                    floor_min + (1.0 - floor_min) * ((1.0 - u) ** float(cfg.exposure_brake_power))
                )
                alert = (
                    RegimeAlertLevel.ELEVATED_UNCERTAINTY
                    if combined_stress >= float(cfg.elevated_threshold)
                    else RegimeAlertLevel.NORMAL
                )

            # New P1-B2-7: Verify EVERY control output & online threshold BEFORE committing state!
            control_vals = (
                ttt_lr_scale,
                ttt_momentum_scale,
                gross_exposure_cap,
                combined_stress,
                s_edet,
                s_turb,
                s_entropy,
                s_conf,
                eff_entropy,
                router_entropy_ema,
                cur_conf_thresh,
            )
            if (
                not all(math.isfinite(v) for v in control_vals)
                or not (0.0 <= ttt_lr_scale <= 1.0)
                or not (0.0 <= gross_exposure_cap <= 1.0)
                or not (0.0 <= combined_stress <= 1.0)
                or not (0.0 <= cur_conf_thresh <= 1.0)
            ):
                raise ValueError(
                    "INVALID_KILLSWITCH_DECISION_OUTPUT: non-finite or out-of-range control signal"
                )

            self._trim_threshold_history()
            step_idx = self._step_index
            self._step_index += 1
            self._last_emitted_ts_ns = now_ts
            self._last_updated_ts_ns = now_ts
            self._last_event_ts_ns = now_ts

            return KillSwitchDecision(
                decision_ts_ns=now_ts,
                step_index=step_idx,
                ttt_lr_scale=ttt_lr_scale,
                gross_exposure_cap=gross_exposure_cap,
                regime_alert_level=alert,
                combined_stress=combined_stress,
                s_edet=s_edet,
                s_turb=s_turb,
                s_entropy=s_entropy,
                s_conf=s_conf,
                edet_sr_max_ratio=edet_sr_max_ratio,
                edet_last_e_value=self._edet_last_e_value,
                edet_alarm_active=edet_alarm_active,
                turbulence_d=d_t,
                turbulence_zscore=z_turb,
                router_entropy_norm=eff_entropy,
                conformal_risk_ucb=eff_ucb,
                conformal_violation=conformal_violation,
                flash_crash_triggered=flash_crash_triggered,
                dominant_channel=dominant_channel,
                n_pending_immature=len(self._edet_pending) + len(self._conf_pending),
                conformal_online_threshold=cur_conf_thresh,
                ttt_momentum_scale=ttt_momentum_scale,
                router_entropy_ema=router_entropy_ema,
                spurious_collapse_detected=spurious_collapse_detected,
                request_fast_weight_reset=request_fast_weight_reset,
                nonfinite_failsafe_triggered=False,
                turbulence_ready=turb_ready,
                conformal_ready=conf_ready,
                conformal_n_blocks=conf_n_blocks,
                conformal_decision_id=dec_id_out,
                conformal_decision_selected=dec_sel_out,
                conformal_decision_propensity=dec_pi_out,
                conformal_decision_threshold=dec_thresh_out,
            )
        except _InvalidMaturedItemError as exc:
            self._rollback_step_journal(journal)
            self._evict_invalid_matured_item(exc)
            raise ValueError(exc.msg) from None
        except Exception:
            self._rollback_step_journal(journal)
            raise

    def evaluate_stream(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        reset_before: bool = True,
    ) -> list[KillSwitchDecision]:
        """Run ``step(**event)`` sequentially across a chronological stream of events."""
        if reset_before:
            self.reset()
        return [self.step(**dict(ev)) for ev in events]


def apply_ttt_brake(base_lr: float, decision: KillSwitchDecision) -> float:
    """Scale live Test-Time Training fast-weight learning rate by ``decision.ttt_lr_scale``."""
    lr = float(base_lr)
    if not math.isfinite(lr) or lr < 0.0:
        raise ValueError(f"base_lr must be finite >= 0, got {base_lr}")
    return float(lr * decision.ttt_lr_scale)


def miras_yaad_pseudo_huber_scale(residual_norm: float, delta: float = 1.0) -> float:
    """Smooth ``C^inf`` MIRAS-Yaad Pseudo-Huber gradient damping ``(1 + (r/delta)^2)^(-1/2)``.

    Uses scale-safe ``max(r, delta)`` normalization before ``math.hypot`` (``P2-B2-Add4``) so
    extreme shocks (e.g. ``r=1e308, delta=0.5 -> 5e-309``) NEVER overflow ``r / delta`` to ``0.0``.
    """
    r = float(residual_norm)
    d = float(delta)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"residual_norm must be finite >= 0, got {residual_norm}")
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError(f"delta must be finite > 0, got {delta}")
    scale = max(r, d)
    return float((d / scale) / math.hypot(d / scale, r / scale))


def _exact_row_gross_fsum(row_f64: np.ndarray) -> float:
    """Order-independent conservative binary64 gross bound ``max(fsum, sum)`` (New P1-B2-8)."""
    exact_g = float(math.fsum(abs(float(x)) for x in row_f64.tolist()))
    direct_g = float(np.sum(np.abs(row_f64)))
    return max(exact_g, direct_g)


def _exact_torch_row_gross(row: Tensor) -> float:
    """Conservative binary64 gross bound ``max(fsum, np.sum, torch.sum)`` for a Torch row."""
    r64 = row.detach().to(dtype=torch.float64)
    torch_g = float(r64.abs().sum().item())
    return max(torch_g, _exact_row_gross_fsum(r64.to(device="cpu").numpy()))


def apply_exposure_cap(
    weights: np.ndarray | Tensor,
    decision: KillSwitchDecision,
    *,
    nonfinite_policy: Literal["raise", "abstain"] = "raise",
) -> np.ndarray | Tensor:
    """Enforce ``math.fsum(|w_out|) <= decision.gross_exposure_cap`` in the RETURNED dtype.

    - Rejects non-floating-point dtypes (``bool``, integers, complex) fail-closed with
      ``TypeError`` (New P1-B2-8).
    - Uses overflow-safe max-scaled normalization (so ``[1e308, 1e308]`` scales proportionally to
      ``[0.5, 0.5]`` at ``cap=1.0`` instead of overflowing and liquidating to ``[0, 0]``!).
    - Validates finiteness of ``weights`` BEFORE scaling.
    - Enforces exact order-independent ``math.fsum(|w_out|) <= cap`` AFTER casting back to the
      returned floating dtype (catching e.g. ``[1.0, 2**-53, 2**-53]`` at ``cap=1.0``!).
    """
    if nonfinite_policy not in ("raise", "abstain"):
        raise ValueError(f"nonfinite_policy must be 'raise' or 'abstain', got {nonfinite_policy!r}")
    cap = float(decision.gross_exposure_cap)
    if not math.isfinite(cap) or not (0.0 <= cap <= 1.0):
        raise ValueError(f"gross_exposure_cap must lie in [0, 1], got {cap}")

    if isinstance(weights, Tensor):
        _assert_ieee_float_tensor(weights, "weights")
        if not bool(torch.isfinite(weights).all().item()):
            if nonfinite_policy == "raise":
                raise ValueError("NON_FINITE_PORTFOLIO_WEIGHTS passed to apply_exposure_cap")
            return torch.zeros_like(weights)
        if cap == 0.0:
            return torch.zeros_like(weights)
        if weights.numel() == 0:
            return weights.clone()
        w64 = weights.to(dtype=torch.float64)
        w_max = w64.abs().amax(dim=-1, keepdim=True)
        safe_max = torch.where(w_max > 0.0, w_max, torch.ones_like(w_max))
        unit = torch.where(w_max > 0.0, w64 / safe_max, torch.zeros_like(w64))
        gross_unit = unit.abs().sum(dim=-1, keepdim=True)
        safe_gu = gross_unit.clamp(min=1.0)
        exceeds = (w_max > 0.0) & (w_max > (cap / safe_gu))
        scaled = unit * (cap / safe_gu)
        out = torch.where(exceeds, scaled, w64).to(dtype=weights.dtype)

        # Conservative fast-path + exact math.fsum check on any row near/above cap!
        last_dim = int(out.shape[-1]) if out.ndim > 0 else 1
        out_2d = out.reshape(-1, last_dim)
        gross_approx = out_2d.to(dtype=torch.float64).abs().sum(dim=-1)
        margin_factor = 1.0 + 2.0 * float(last_dim) * math.ldexp(1.0, -52)
        suspect_mask = (~torch.isfinite(gross_approx)) | (gross_approx * margin_factor > cap)
        if bool(suspect_mask.any().item()):
            out_work = out_2d.clone()
            suspect_indices = torch.nonzero(suspect_mask, as_tuple=False).reshape(-1).tolist()
            zero_row = torch.zeros(last_dim, dtype=weights.dtype, device=weights.device)
            for r_idx in suspect_indices:
                row = out_work[r_idx]
                g_exact = _exact_torch_row_gross(row)
                if g_exact <= cap:
                    continue
                for _ in range(16):
                    row = torch.nextafter(row, zero_row)
                    g_exact = _exact_torch_row_gross(row)
                    if g_exact <= cap:
                        break
                else:
                    if g_exact > cap:
                        shrink = (cap / max(g_exact, 1e-300)) * (1.0 - 1e-6)
                        row = (row.to(dtype=torch.float64) * shrink).to(dtype=weights.dtype)
                        while _exact_torch_row_gross(row) > cap:
                            row = torch.nextafter(row, zero_row)
                out_work[r_idx] = row
            out = out_work.reshape(weights.shape)
        return out

    raw_arr = np.asarray(weights)
    if raw_arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(
            f"apply_exposure_cap requires IEEE float32/float64 weights, got dtype={raw_arr.dtype}"
        )
    orig_np_dtype = raw_arr.dtype
    arr = raw_arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        if nonfinite_policy == "raise":
            raise ValueError("NON_FINITE_PORTFOLIO_WEIGHTS passed to apply_exposure_cap")
        return np.zeros(raw_arr.shape, dtype=orig_np_dtype)
    if cap == 0.0:
        return np.zeros(raw_arr.shape, dtype=orig_np_dtype)
    if arr.size == 0:
        return np.array(raw_arr, dtype=orig_np_dtype, copy=True)

    w_max_np = np.max(np.abs(arr), axis=-1, keepdims=True)
    safe_max_np = np.where(w_max_np > 0.0, w_max_np, 1.0)
    unit_np = np.where(w_max_np > 0.0, arr / safe_max_np, 0.0)
    gross_unit_np = np.sum(np.abs(unit_np), axis=-1, keepdims=True)
    safe_gu_np = np.maximum(gross_unit_np, 1.0)
    exceeds_np = (w_max_np > 0.0) & (w_max_np > (cap / safe_gu_np))
    out_np = np.where(exceeds_np, unit_np * (cap / safe_gu_np), arr).astype(
        orig_np_dtype, copy=True
    )

    out_np = np.ascontiguousarray(out_np, dtype=orig_np_dtype)
    last_dim_np = int(out_np.shape[-1]) if out_np.ndim > 0 else 1
    out_2d_np = out_np.reshape(-1, last_dim_np)
    gross_approx_np = np.sum(np.abs(out_2d_np.astype(np.float64, copy=False)), axis=-1)
    margin_factor_np = 1.0 + 2.0 * float(last_dim_np) * math.ldexp(1.0, -52)
    suspect_np = (~np.isfinite(gross_approx_np)) | (gross_approx_np * margin_factor_np > cap)
    if bool(np.any(suspect_np)):
        zero_row_np = np.zeros(last_dim_np, dtype=orig_np_dtype)
        for r_idx in np.flatnonzero(suspect_np).tolist():
            row_np = out_2d_np[r_idx]
            g_exact = _exact_row_gross_fsum(row_np.astype(np.float64, copy=False))
            if g_exact <= cap:
                continue
            for _ in range(16):
                row_np = np.nextafter(row_np, zero_row_np)
                g_exact = _exact_row_gross_fsum(row_np.astype(np.float64, copy=False))
                if g_exact <= cap:
                    break
            else:
                if g_exact > cap:
                    shrink_np = (cap / max(g_exact, 1e-300)) * (1.0 - 1e-6)
                    row_np = (row_np.astype(np.float64, copy=False) * shrink_np).astype(
                        orig_np_dtype
                    )
                    while _exact_row_gross_fsum(row_np.astype(np.float64, copy=False)) > cap:
                        row_np = np.nextafter(row_np, zero_row_np)
            out_2d_np[r_idx] = row_np
    return out_2d_np.reshape(raw_arr.shape)


# ---------------------------------------------------------------------------
# Part 2: OrthogonalRegimeMoERouter (Pure PyTorch, F3 / F1-F5 / OMNI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BiasSnapshot:
    """Immutable causal Loss-Free load-bias snapshot bound to ``(partition, session, as_of_ts)``."""

    as_of_ts_ns: int
    completed_session_id: int
    bias: np.ndarray  # (K,) FP64
    past_loads: np.ndarray  # (K,) FP64 normalized probability vector summing to 1.0


@dataclass(frozen=True)
class OrthogonalRegimeMoEConfig:
    """Immutable configuration for ``OrthogonalRegimeMoERouter``."""

    hidden_dim: int = 128
    regime_context_dim: int = 0
    expert_ffn_dim: int = 128
    n_experts: int = NUM_MACRO_VOL_REGIMES
    top_k: int | None = 2
    router_temperature: float = 1.0
    router_softcap: float = 30.0
    lambda_load_balance: float = 0.01
    lambda_orthogonality: float = 0.10
    lambda_simbal_router: float = 0.05
    ortho_eps: float = 1e-8
    simbal_eps: float = 1e-8
    bias_clip: float = 2.0
    load_balance_mode: Literal["isolated_prior", "partition_pooled", "batch_pooled"] = (
        "isolated_prior"
    )
    enabled: bool = True
    init_seed: int = 150203
    isolate_init_rng: bool = True

    def __post_init__(self) -> None:
        for _bname in ("enabled", "isolate_init_rng"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"OrthogonalRegimeMoEConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 4
        ):
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if (
            isinstance(self.regime_context_dim, bool)
            or not isinstance(self.regime_context_dim, int)
            or self.regime_context_dim < 0
        ):
            raise ValueError(
                f"regime_context_dim must be int >= 0, got {self.regime_context_dim!r}"
            )
        if (
            isinstance(self.expert_ffn_dim, bool)
            or not isinstance(self.expert_ffn_dim, int)
            or self.expert_ffn_dim < 4
        ):
            raise ValueError(f"expert_ffn_dim must be int >= 4, got {self.expert_ffn_dim!r}")
        if self.n_experts != NUM_MACRO_VOL_REGIMES:
            raise ValueError(
                f"OrthogonalRegimeMoERouter requires exactly {NUM_MACRO_VOL_REGIMES} canonical "
                f"macro-vol regime experts ({[r.name for r in CANONICAL_MACRO_VOL_REGIMES]}), "
                f"got n_experts={self.n_experts}"
            )
        if self.top_k is not None:
            if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
                raise TypeError("top_k must be int or None")
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(f"top_k must lie in [1, {self.n_experts}], got {self.top_k}")
        if (
            not math.isfinite(self.router_temperature)
            or self.router_temperature < _MIN_ROUTER_TEMPERATURE
        ):
            raise ValueError(
                f"router_temperature must be finite >= {_MIN_ROUTER_TEMPERATURE}, "
                f"got {self.router_temperature}"
            )
        if (
            not math.isfinite(self.router_softcap)
            or self.router_softcap <= 0.0
            or self.router_softcap > _MAX_ROUTER_SOFTCAP
        ):
            raise ValueError(
                f"router_softcap must be finite in (0, {_MAX_ROUTER_SOFTCAP}], "
                f"got {self.router_softcap}"
            )
        scaled_cap = self.router_softcap / self.router_temperature
        if not math.isfinite(scaled_cap) or scaled_cap > _MAX_ROUTER_SCALED_SOFTCAP:
            raise ValueError(
                f"router_softcap / router_temperature ({scaled_cap}) must be finite <= "
                f"{_MAX_ROUTER_SCALED_SOFTCAP}"
            )
        if not math.isfinite(self.lambda_load_balance) or self.lambda_load_balance < 0.0:
            raise ValueError("lambda_load_balance must be finite >= 0")
        if not math.isfinite(self.lambda_orthogonality) or self.lambda_orthogonality < 0.0:
            raise ValueError("lambda_orthogonality must be finite >= 0")
        if not math.isfinite(self.lambda_simbal_router) or self.lambda_simbal_router < 0.0:
            raise ValueError("lambda_simbal_router must be finite >= 0")
        if not math.isfinite(self.ortho_eps) or self.ortho_eps < _MIN_ORTHO_EPS:
            raise ValueError(f"ortho_eps must be finite >= {_MIN_ORTHO_EPS}, got {self.ortho_eps}")
        if not math.isfinite(self.simbal_eps) or self.simbal_eps < _MIN_SIMBAL_EPS:
            raise ValueError(
                f"simbal_eps must be finite >= {_MIN_SIMBAL_EPS}, got {self.simbal_eps}"
            )
        if not math.isfinite(self.bias_clip) or self.bias_clip <= 0.0:
            raise ValueError("bias_clip must be finite > 0")
        if self.load_balance_mode not in ("isolated_prior", "partition_pooled", "batch_pooled"):
            raise ValueError(
                f"load_balance_mode must be 'isolated_prior', 'partition_pooled', or "
                f"'batch_pooled', got {self.load_balance_mode!r}"
            )


@dataclass(frozen=True)
class OrthogonalRegimeMoEOutput:
    """Structured output & auxiliary regularization losses from ``OrthogonalRegimeMoERouter``."""

    output: Tensor  # (..., D), same shape & dtype as hidden
    router_probs: Tensor  # (..., 4), actual sparse/soft dispatch weights summing to 1.0
    router_full_probs: Tensor  # (..., 4), pre-top-k full softmax regime probabilities
    router_entropy_norm: Tensor  # (...,), FP64 normalized Shannon entropy of full regime probs
    load_balance_loss: Tensor  # scalar FP64 (additive across FM-8 partitions: 0 cross-market bleed)
    orthogonality_loss: Tensor  # scalar FP64 ||E^T E - I||_F^2 / K
    simbal_router_ortho_loss: Tensor  # scalar FP64 Charbonnier-smoothed SIMBAL ||R^T R - I||_1 / K
    total_aux_loss: Tensor  # scalar FP64
    expert_gram_matrix: Tensor  # (4, 4) FP64 cosine Gram matrix E^T E
    max_offdiag_abs_cos: Tensor  # scalar FP64 diagnostic
    regime_names: tuple[str, ...]
    enabled: bool
    router_diagnostics_available: bool = True
    per_partition_load_balance_loss: Mapping[int, Tensor] = ()  # type: ignore[assignment]


def _cpu_tail_free_unary(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Apply elementwise `fn` with 0-ULP CPU AVX-512 tail invariance (0 CUDA cost)."""
    if x.device.type != "cpu":
        return fn(x)
    n = int(x.numel())
    if n == 0:
        return fn(x)
    flat = x.reshape(-1)
    rem = n & 31
    if rem != 0:
        flat = nn.functional.pad(flat, (0, 32 - rem))
    return fn(flat)[:n].reshape_as(x)


def _cpu_tail_free_linear(layer: nn.Linear, x: Tensor) -> Tensor:
    """Apply `nn.Linear` with 0-ULP CPU BLAS M-tail invariance (0 CUDA cost)."""
    if x.device.type != "cpu" or x.ndim < 2:
        return layer(x)
    in_dim = int(x.shape[-1])
    if in_dim <= 0 or x.numel() == 0:
        return layer(x)
    lead = int(x.numel()) // in_dim
    rem = lead & 15
    if rem == 0:
        return layer(x)
    x_2d = x.reshape(lead, in_dim)
    y_pad = layer(nn.functional.pad(x_2d, (0, 0, 0, 16 - rem)))
    return y_pad[:lead].reshape(*x.shape[:-1], int(y_pad.shape[-1]))


class _RegimeSpecialistExpert(nn.Module):
    """Dedicated macro-vol regime specialist FFN (``D -> D_ff -> D``)."""

    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_up = nn.Linear(hidden_dim, ffn_dim, bias=False, dtype=torch.float32)
        self.w_down = nn.Linear(ffn_dim, hidden_dim, bias=False, dtype=torch.float32)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.w_up.weight, a=math.sqrt(5.0))
            nn.init.xavier_uniform_(self.w_down.weight)

    def flat_signature_fp64(self) -> Tensor:
        """Flattened FP64 weight vector ``v_k in R^{2*D*D_ff}`` for orthogonality Gram matrix."""
        _assert_ieee_float_tensor(self.w_up.weight, "expert.w_up.weight")
        _assert_ieee_float_tensor(self.w_down.weight, "expert.w_down.weight")
        return torch.cat(
            [
                self.w_up.weight.reshape(-1).to(dtype=torch.float64),
                self.w_down.weight.reshape(-1).to(dtype=torch.float64),
            ],
            dim=0,
        )

    def forward(self, x_norm_32: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime_policy(device=x_norm_32.device)
        _assert_ieee_float_tensor(self.w_up.weight, "expert.w_up.weight")
        _assert_ieee_float_tensor(self.w_down.weight, "expert.w_down.weight")
        return attach_strict_ieee_fp32_backward_guard(
            _cpu_tail_free_linear(
                self.w_down,
                _cpu_tail_free_unary(
                    nn.functional.silu, _cpu_tail_free_linear(self.w_up, x_norm_32)
                ),
            )
        )


def _coerce_moe_int64_tensor(
    value: Tensor | int | np.integer,
    *,
    name: str,
    prefix: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Validate signed int64 scalar or tensor broadcastable to ``prefix``."""
    if isinstance(value, (bool, np.bool_, Enum, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be signed int64, got {type(value).__name__}")
    if isinstance(value, np.unsignedinteger):
        raise TypeError(f"{name} must be signed int64, got unsigned {type(value).__name__}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv == INT64_MIN or iv < INT64_MIN or iv > INT64_MAX:
            val_repr = f"<int bit_length={iv.bit_length()}>" if iv.bit_length() > 128 else str(iv)
            raise ValueError(f"{name}={val_repr} out of valid signed int64 range")
        return torch.full(prefix, iv, dtype=torch.int64, device=device)
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be signed int64 Tensor or int, got {type(value).__name__}")
    if value.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(f"{name} must have signed integer dtype, got {value.dtype}")
    t = value.to(device=device, dtype=torch.int64)
    if t.numel() > 0 and bool((t == INT64_MIN).any().item()):
        raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
    if t.ndim == 0:
        return t.expand(prefix)
    try:
        bcast = torch.broadcast_to(t, prefix)
    except RuntimeError as exc:
        raise ValueError(
            f"{name} shape {tuple(t.shape)} incompatible with prefix {prefix}"
        ) from exc
    return bcast


def _validate_moe_partition_tensor(
    part_t: Tensor,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Validate FM-8 partition codes: legal on active tokens; ``-1`` ONLY on masked tokens.

    Permits B1's canonical inactive sentinel ``INACTIVE_FM8_PARTITION_ID == -1`` strictly on
    ``valid_mask == False`` rows while enforcing canonical ``LEGAL_FM8_PARTITION_IDS`` on EVERY
    active token (``P1-B2-Add2``).
    """
    if part_t.numel() == 0:
        return part_t
    if valid_mask is None:
        uniq_vals = torch.unique(part_t).detach().cpu().tolist()
        illegal = [int(v) for v in uniq_vals if int(v) not in LEGAL_FM8_PARTITION_IDS]
        if illegal:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: got illegal partition code(s) {illegal}; "
                f"allowed canonical FM-8 codes are {sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
        return part_t

    active_parts = part_t[valid_mask]
    if active_parts.numel() > 0:
        uniq_act = torch.unique(active_parts).detach().cpu().tolist()
        illegal_act = [int(v) for v in uniq_act if int(v) not in LEGAL_FM8_PARTITION_IDS]
        if illegal_act:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: active token(s) carry illegal code(s) {illegal_act}; "
                f"allowed canonical FM-8 codes are {sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    masked_parts = part_t[~valid_mask]
    if masked_parts.numel() > 0:
        allowed_masked = LEGAL_FM8_PARTITION_IDS | {INACTIVE_FM8_PARTITION_ID}
        uniq_msk = torch.unique(masked_parts).detach().cpu().tolist()
        illegal_msk = [int(v) for v in uniq_msk if int(v) not in allowed_masked]
        if illegal_msk:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: masked token(s) carry illegal code(s) {illegal_msk}; "
                f"allowed codes on masked rows are legal FM-8 codes or {INACTIVE_FM8_PARTITION_ID}"
            )
    return part_t


class OrthogonalRegimeMoERouter(nn.Module):
    """Regime-conditioned sparse/soft MoE router with ``||E^T E - I||_F^2`` expert orthogonality.

    Routes point-wise per token/asset across the 4 canonical macro-vol regime specialists
    (``CALM_CONTANGO``, ``STRESS_BACKWARDATION``, ``INFLATION_RATE_SHOCK``, ``LIQUIDITY_PANIC``),
    preventing catastrophic forgetting across eras while enforcing:
    - Strict canonical FM-8 partition keying on all stateful updates, lookups, and clocked forwards
      (rejecting omitted or illegal partition IDs such as ``0``, ``P1-B2-7``).
    - Additive partition-local load-balancing reduction (``sum_p L_p``, ``P1-B2-8``) so inserting,
      removing, or masking foreign-market tokens causes literal ``0.000e+00`` drift on local
      partition gradients.
    - Full checkpoint persistence of per-partition causal histories and idempotence records via
      ``get_extra_state()`` / ``set_extra_state()`` (``New P1-B2-4``).
    - FP64-stable load-balancing + ``||E^T E - I||_F^2`` + Charbonnier SIMBAL orthogonality.
    - Single-Zero ``W_out = 0`` additive residual bridge + ``enabled=False => 0.000e+00`` +
      isolated init RNG.
    """

    def __init__(self, config: OrthogonalRegimeMoEConfig | None = None) -> None:
        super().__init__()
        self.config = OrthogonalRegimeMoEConfig() if config is None else config
        self.hidden_dim = int(self.config.hidden_dim)
        self.regime_context_dim = int(self.config.regime_context_dim)
        self.n_experts = int(self.config.n_experts)
        self.regime_names: tuple[str, ...] = tuple(r.name for r in CANONICAL_MACRO_VOL_REGIMES)
        self.enabled = bool(self.config.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if self.config.isolate_init_rng:
            with torch.random.fork_rng(devices=fork_devices):
                torch.default_generator.manual_seed(int(self.config.init_seed))
                self._build_submodules()
        else:
            self._build_submodules()

        # Diagnostic mirror buffer + authoritative per-partition causal snapshot history
        self.register_buffer("expert_load_bias", torch.zeros(self.n_experts, dtype=torch.float64))
        self._partition_bias_history: dict[int, list[_BiasSnapshot]] = {}
        self._partition_bias_ts: dict[int, list[int]] = {}
        self._partition_session_records: dict[
            tuple[int, int], tuple[int, tuple[float, ...], float]
        ] = {}

    def _build_submodules(self) -> None:
        cfg = self.config
        self.in_norm_w = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.router_hidden_proj = nn.Linear(self.hidden_dim, self.n_experts, dtype=torch.float32)

        if self.regime_context_dim > 0:
            self.regime_norm_w: nn.Parameter | None = nn.Parameter(
                torch.ones(self.regime_context_dim, dtype=torch.float32)
            )
            self.router_regime_proj: nn.Linear | None = nn.Linear(
                self.regime_context_dim, self.n_experts, dtype=torch.float32
            )
        else:
            self.regime_norm_w = None
            self.router_regime_proj = None

        self.experts = nn.ModuleList(
            [
                _RegimeSpecialistExpert(self.hidden_dim, cfg.expert_ffn_dim)
                for _ in range(self.n_experts)
            ]
        )

        # Single-Zero W_out = 0 residual projection (NO double-zero deadlock!)
        self.out_norm_w = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.w_out = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, dtype=torch.float32)

        with torch.no_grad():
            nn.init.xavier_uniform_(self.router_hidden_proj.weight, gain=0.5)
            nn.init.zeros_(self.router_hidden_proj.bias)
            if self.router_regime_proj is not None:
                nn.init.xavier_uniform_(self.router_regime_proj.weight, gain=0.5)
                nn.init.zeros_(self.router_regime_proj.bias)
            nn.init.zeros_(self.w_out.weight)

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize per-partition causal histories & idempotence records for ``state_dict()``."""
        return {
            "format_version": 1,
            "partition_bias_history": {
                int(pid): [
                    {
                        "as_of_ts_ns": int(s.as_of_ts_ns),
                        "completed_session_id": int(s.completed_session_id),
                        "bias": [float(x) for x in s.bias.tolist()],
                        "past_loads": [float(x) for x in s.past_loads.tolist()],
                    }
                    for s in snaps
                ]
                for pid, snaps in sorted(self._partition_bias_history.items())
            },
            "partition_session_records": [
                (
                    int(pid),
                    int(sid),
                    int(ts_v),
                    [float(x) for x in loads_k],
                    float(u_v),
                )
                for (pid, sid), (ts_v, loads_k, u_v) in sorted(
                    self._partition_session_records.items()
                )
            ],
        }

    def _parse_extra_state(
        self, state: Any
    ) -> tuple[
        dict[int, list[_BiasSnapshot]],
        dict[int, list[int]],
        dict[tuple[int, int], tuple[int, tuple[float, ...], float]],
    ]:
        """Pure validation/deserialization of ``_extra_state`` without mutating live state."""
        if not isinstance(state, Mapping) or state.get("format_version") != 1:
            raise ValueError(
                f"Unsupported OrthogonalRegimeMoERouter extra_state format: {type(state).__name__}"
            )
        raw_hist = state.get("partition_bias_history")
        raw_recs = state.get("partition_session_records")
        if not isinstance(raw_hist, Mapping) or not isinstance(raw_recs, Sequence):
            raise ValueError("Corrupted OrthogonalRegimeMoERouter extra_state payload")

        new_hist: dict[int, list[_BiasSnapshot]] = {}
        new_ts: dict[int, list[int]] = {}
        snap_map: dict[tuple[int, int], _BiasSnapshot] = {}
        clip_b = float(self.config.bias_clip)
        for raw_pid, raw_snaps in raw_hist.items():
            pid = _validate_legal_fm8_partition_id(raw_pid, "fm8_partition_id")
            if not isinstance(raw_snaps, Sequence):
                raise ValueError(f"Invalid snapshot sequence for partition {pid}")
            snaps_list: list[_BiasSnapshot] = []
            ts_list: list[int] = []
            for item in raw_snaps:
                ts_v = _validate_strict_int64_scalar(item["as_of_ts_ns"], "as_of_ts_ns")
                if ts_list and ts_v <= ts_list[-1]:
                    raise ValueError(
                        f"NON_MONOTONIC_BIAS_SNAPSHOT_TIMESTAMP in extra_state for partition={pid}"
                    )
                sess_v = _validate_strict_int64_scalar(
                    item["completed_session_id"], "completed_session_id"
                )
                if (pid, sess_v) in snap_map:
                    raise ValueError(
                        f"DUPLICATE_SNAPSHOT_SESSION in extra_state for ({pid}, {sess_v})"
                    )
                bias_arr = np.asarray(item["bias"], dtype=np.float64)
                loads_arr = np.asarray(item["past_loads"], dtype=np.float64)
                if bias_arr.shape != (self.n_experts,) or loads_arr.shape != (self.n_experts,):
                    raise ValueError(f"Invalid expert snapshot shape in extra_state for pid={pid}")
                if not (np.isfinite(bias_arr).all() and np.isfinite(loads_arr).all()):
                    raise ValueError(f"Non-finite snapshot values in extra_state for pid={pid}")
                if bool(np.any(np.abs(bias_arr) > clip_b + 1e-9)):
                    raise ValueError(f"Bias exceeds bias_clip in extra_state for pid={pid}")
                if bool(np.any(loads_arr < -1e-12)) or not math.isclose(
                    float(neumaier_sum_fp64(loads_arr)), 1.0, rel_tol=0.0, abs_tol=1e-6
                ):
                    raise ValueError(f"Invalid past_loads simplex in extra_state for pid={pid}")
                snap = _BiasSnapshot(
                    as_of_ts_ns=ts_v,
                    completed_session_id=sess_v,
                    bias=bias_arr,
                    past_loads=loads_arr,
                )
                snaps_list.append(snap)
                ts_list.append(ts_v)
                snap_map[(pid, sess_v)] = snap
            if snaps_list:
                new_hist[pid] = snaps_list
                new_ts[pid] = ts_list

        new_recs: dict[tuple[int, int], tuple[int, tuple[float, ...], float]] = {}
        for entry in raw_recs:
            pid_raw, sid_raw, ts_raw, loads_raw, u_raw = entry
            pid = _validate_legal_fm8_partition_id(pid_raw, "fm8_partition_id")
            sid = _validate_strict_int64_scalar(sid_raw, "completed_session_id")
            if (pid, sid) in new_recs:
                raise ValueError(f"DUPLICATE_SESSION_RECORD in extra_state for ({pid}, {sid})")
            ts_v = _validate_strict_int64_scalar(ts_raw, "as_of_ts_ns")
            loads_t = tuple(float(x) for x in loads_raw)
            u_v = float(u_raw)
            if len(loads_t) != self.n_experts or not all(math.isfinite(x) for x in loads_t):
                raise ValueError(f"Invalid session record loads in extra_state for pid={pid}")
            if not math.isfinite(u_v) or u_v <= 0.0:
                raise ValueError(f"Invalid session record update_rate in extra_state for pid={pid}")
            new_recs[(pid, sid)] = (ts_v, loads_t, u_v)

        # P1-B2-Add3: Enforce exact 1-to-1 bijection between snapshots and replay records BEFORE
        # committing state (rejects empty history + non-empty session records fail-closed!).
        if set(snap_map.keys()) != set(new_recs.keys()):
            raise ValueError(
                "INCONSISTENT_MOE_EXTRA_STATE: partition_bias_history and "
                "partition_session_records must be in exact 1-to-1 correspondence"
            )
        for key, snap in snap_map.items():
            rec_ts, rec_loads, _rec_u = new_recs[key]
            if snap.as_of_ts_ns != rec_ts:
                raise ValueError(
                    f"INCONSISTENT_MOE_EXTRA_STATE: timestamp mismatch for {key}: "
                    f"snapshot={snap.as_of_ts_ns} != record={rec_ts}"
                )
            if not all(
                math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
                for a, b in zip(snap.past_loads.tolist(), rec_loads, strict=True)
            ):
                raise ValueError(f"INCONSISTENT_MOE_EXTRA_STATE: past_loads mismatch for {key}")
        return new_hist, new_ts, new_recs

    def set_extra_state(self, state: Any) -> None:
        """Restore per-partition histories & idempotence records with 1-to-1 bijection check."""
        new_hist, new_ts, new_recs = self._parse_extra_state(state)
        self._partition_bias_history = new_hist
        self._partition_bias_ts = new_ts
        self._partition_session_records = new_recs

    @staticmethod
    def empty_extra_state() -> dict[str, Any]:
        """Return canonical empty serialized routing-history extra_state payload."""
        return {
            "format_version": 1,
            "partition_bias_history": {},
            "partition_session_records": [],
        }

    @classmethod
    def prepare_stateless_legacy_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        *,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Explicitly preflight a legacy stateless checkpoint by installing empty ``_extra_state``.

        Use at the owning loader (e.g. ``prefix='moe.'`` for nested wrappers) before calling
        ``load_state_dict`` so intentional stateless resets are explicit and rejected nested
        ``strict=True`` restores NEVER destroy live causal routing history (``P1-B2-Add3``).
        """
        extra_key = f"{prefix}_extra_state"
        if extra_key in state_dict:
            return dict(state_dict)
        out = dict(state_dict)
        out[extra_key] = cls.empty_extra_state()
        return out

    def reset_causal_history(self) -> None:
        """Explicitly clear live per-partition causal routing histories."""
        self._partition_bias_history.clear()
        self._partition_bias_ts.clear()
        self._partition_session_records.clear()

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Fail closed pre-mutation on ``strict=True``; explicit stateless reset on ``False``."""
        if "_extra_state" not in state_dict:
            if strict:
                raise RuntimeError(
                    "Error(s) in loading state_dict for OrthogonalRegimeMoERouter:\n"
                    '\tMissing key(s) in state_dict: "_extra_state".'
                )
            # Intentional top-level strict=False stateless restore: install empty extra_state
            # cleanly while still reporting "_extra_state" in missing_keys!
            sd_migrated = self.prepare_stateless_legacy_state_dict(state_dict)
            res = super().load_state_dict(sd_migrated, strict=False, assign=assign)
            if "_extra_state" not in res.missing_keys:
                res.missing_keys.append("_extra_state")
            return res
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _preflight_subtree_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        *,
        outer_strict: bool,
        outer_assign: bool = False,
    ) -> None:
        """Validate ALL subtree tensor keys, shapes & meta compatibility BEFORE any mutation."""
        valid_extra_keys: set[str] = set()
        root_pfx = prefix.rstrip(".")
        for mod_name, mod in self.named_modules(prefix=root_pfx):
            if type(mod).get_extra_state is not nn.Module.get_extra_state:
                valid_extra_keys.add(f"{mod_name}._extra_state" if mod_name else "_extra_state")

        expected_tensors: dict[str, Tensor] = {}
        for k, v in self.state_dict(prefix=prefix).items():
            if k in valid_extra_keys:
                continue
            if isinstance(v, Tensor):
                expected_tensors[k] = v

        missing_t: list[str] = []
        size_errs: list[str] = []
        for k, exp_tensor in expected_tensors.items():
            if k not in state_dict:
                missing_t.append(k)
            else:
                val = state_dict[k]
                if not isinstance(val, Tensor):
                    size_errs.append(f'Expected Tensor for "{k}", got {type(val).__name__}.')
                elif val.shape != exp_tensor.shape:
                    size_errs.append(
                        f"size mismatch for {k}: copying a param with shape {val.shape} "
                        f"from checkpoint, the shape in current model is {exp_tensor.shape}."
                    )
                elif val.layout != exp_tensor.layout:
                    size_errs.append(
                        f'layout mismatch for "{k}": expected {exp_tensor.layout}, '
                        f"got {val.layout}."
                    )
                elif not outer_assign and (val.is_meta or exp_tensor.is_meta):
                    size_errs.append(
                        f'Cannot copy out of/into meta tensor for "{k}" when assign=False.'
                    )
                elif exp_tensor.is_floating_point() and val.dtype not in (
                    torch.float32,
                    torch.float64,
                ):
                    size_errs.append(
                        f'Non-IEEE dtype for floating param "{k}": expected float32/float64, '
                        f"got {val.dtype}."
                    )
                elif outer_assign and val.dtype != exp_tensor.dtype:
                    size_errs.append(
                        f'dtype mismatch for "{k}" under assign=True: expected '
                        f"{exp_tensor.dtype}, got {val.dtype}."
                    )
                elif val.is_complex() and not exp_tensor.is_complex():
                    size_errs.append(
                        f'Cannot copy complex tensor of dtype {val.dtype} into real param "{k}".'
                    )

        unexpected_t = [
            k
            for k in state_dict
            if k.startswith(prefix) and k not in valid_extra_keys and k not in expected_tensors
        ]

        if size_errs:
            raise RuntimeError(
                "Error(s) in loading state_dict for OrthogonalRegimeMoERouter:\n\t"
                + "\n\t".join(size_errs)
            )
        if outer_strict and (missing_t or unexpected_t):
            parts: list[str] = []
            if missing_t:
                parts.append(
                    "Missing key(s) in state_dict: " + ", ".join(f'"{k}"' for k in missing_t) + "."
                )
            if unexpected_t:
                parts.append(
                    "Unexpected key(s) in state_dict: "
                    + ", ".join(f'"{k}"' for k in unexpected_t)
                    + "."
                )
            raise RuntimeError(
                "Error(s) in loading state_dict for OrthogonalRegimeMoERouter:\n\t"
                + "\n\t".join(parts)
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Atomic preflight before mutating routing history OR descendant weights (Pass 5A P1.5).

        PyTorch invokes ``_load_from_state_dict`` on this router BEFORE recursing into descendants
        (``w_out``, ``experts``, ...). Raising ``RuntimeError`` during preflight aborts PyTorch's
        recursion immediately so failed nested strict restores NEVER mutate live histories OR
        descendant weights!
        """
        extra_key = prefix + "_extra_state"
        missing_extra = extra_key not in state_dict
        has_live_history = bool(
            self._partition_bias_history
            or self._partition_bias_ts
            or self._partition_session_records
        )
        # Determine the outer nn.Module.load_state_dict(..., strict=..., assign=...) flags because
        # PyTorch always passes literal strict=True into _load_from_state_dict.
        outer_strict = bool(strict)
        outer_assign = bool(local_metadata.get("assign_to_params_buffers", False))
        frame = inspect.currentframe()
        try:
            cur = frame.f_back if frame is not None else None
            while cur is not None:
                if cur.f_code.co_name == "load_state_dict" and "strict" in cur.f_locals:
                    outer_strict = bool(cur.f_locals["strict"])
                    if "assign" in cur.f_locals:
                        outer_assign = bool(cur.f_locals["assign"])
                    break
                cur = cur.f_back
        finally:
            del frame

        # Pass 6A P1.4: Fail closed BEFORE recursing into descendants when _extra_state is missing
        # on EITHER a populated router OR ANY strict=True nested restore (incl. fresh routers)!
        if missing_extra and (has_live_history or outer_strict):
            raise RuntimeError(
                f"MISSING_MOE_EXTRA_STATE: refusing to overwrite weights or clear routing "
                f'state when "{extra_key}" is absent; preflight with '
                "OrthogonalRegimeMoERouter.prepare_stateless_legacy_state_dict(state_dict, "
                f'prefix="{prefix}") or call reset_causal_history() explicitly.'
            )

        # Validate _extra_state purely (zero mutation!) before checking subtree tensors
        if not missing_extra:
            self._parse_extra_state(state_dict[extra_key])
        self._preflight_subtree_state_dict(
            state_dict,
            prefix,
            outer_strict=outer_strict,
            outer_assign=outer_assign,
        )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset_single_zero(self) -> None:
        """Reset residual output projection ``w_out`` to exact ``0.0``."""
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)

    def lookup_causal_load_snapshot(
        self,
        *,
        decision_ts_ns: int,
        fm8_partition_id: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(bias, past_loads)`` from latest snapshot strictly prior to ``decision_ts``."""
        if isinstance(decision_ts_ns, (bool, Enum)) or not isinstance(
            decision_ts_ns, (int, np.integer)
        ):
            raise TypeError("decision_ts_ns must be signed int64")
        ts_val = int(decision_ts_ns)
        if ts_val == INT64_MIN or ts_val < INT64_MIN or ts_val > INT64_MAX:
            raise ValueError(f"decision_ts_ns={ts_val} out of signed int64 range")
        part_id = _validate_legal_fm8_partition_id(fm8_partition_id, "fm8_partition_id")

        ts_list = self._partition_bias_ts.get(part_id)
        if not ts_list:
            return (
                np.zeros(self.n_experts, dtype=np.float64),
                np.full(self.n_experts, 1.0 / float(self.n_experts), dtype=np.float64),
            )
        # Strict inequality: ONLY snapshots with as_of_ts_ns < decision_ts_ns are visible!
        idx = bisect.bisect_left(ts_list, ts_val) - 1
        if idx < 0:
            return (
                np.zeros(self.n_experts, dtype=np.float64),
                np.full(self.n_experts, 1.0 / float(self.n_experts), dtype=np.float64),
            )
        snap = self._partition_bias_history[part_id][idx]
        return snap.bias.copy(), snap.past_loads.copy()

    @torch.no_grad()
    def update_historical_load_bias(
        self,
        past_expert_loads: Tensor | np.ndarray | Sequence[float],
        *,
        completed_session_id: int,
        as_of_ts_ns: int,
        fm8_partition_id: int,
        update_rate: float = 0.01,
    ) -> Tensor:
        """Idempotently record completed-session expert loads bound to ``(partition, session, ts)``.

        Follows DeepSeek-AI (arXiv:2408.15664 Eq. 3 & Sec. 5.2) with strict FM-8 and temporal
        causality:
        - Requires an explicit canonical legal ``fm8_partition_id`` (rejects omitted or ``0``).
        - Validates both ``completed_session_id`` and ``as_of_ts_ns`` via strict signed int64
          bounds excluding ``INT64_MIN`` (Pass 5A P1.6).
        - Normalizes finite non-negative ``past_expert_loads`` onto the probability simplex.
        - Idempotent on ``(fm8_partition_id, completed_session_id)``: identical replay is a no-op;
          conflicting replay raises ``ValueError``.
        - Enforces strictly increasing ``as_of_ts_ns`` for new sessions within each partition.
        - ``forward()`` reads ONLY snapshots with ``snapshot.as_of_ts_ns < token_decision_ts_ns``!
        """
        sess_id = _validate_strict_int64_scalar(completed_session_id, "completed_session_id")
        part_id = _validate_legal_fm8_partition_id(fm8_partition_id, "fm8_partition_id")
        ts_val = _validate_strict_int64_scalar(as_of_ts_ns, "as_of_ts_ns")

        u = float(update_rate)
        if not math.isfinite(u) or u <= 0.0:
            raise ValueError(f"update_rate must be finite > 0, got {update_rate}")
        if isinstance(past_expert_loads, Tensor):
            loads_np = past_expert_loads.detach().cpu().numpy().astype(np.float64, copy=True)
        else:
            loads_np = np.asarray(past_expert_loads, dtype=np.float64)
        if loads_np.shape != (self.n_experts,):
            raise ValueError(
                f"past_expert_loads must have shape ({self.n_experts},), got {loads_np.shape}"
            )
        if not np.isfinite(loads_np).all():
            raise ValueError("NON-FINITE past_expert_loads passed to update_historical_load_bias")
        if bool(np.any(loads_np < -1e-12)):
            raise ValueError("past_expert_loads must be non-negative")
        loads_pos = np.maximum(loads_np, 0.0)
        load_sum = float(neumaier_sum_fp64(loads_pos))
        if not math.isfinite(load_sum) or load_sum <= 0.0:
            raise ValueError("past_expert_loads must have strictly positive total mass")
        loads_norm = loads_pos / load_sum
        loads_key = tuple(float(v) for v in loads_norm.tolist())

        # Exact idempotency per (fm8_partition_id, completed_session_id)
        rec_key = (part_id, sess_id)
        existing = self._partition_session_records.get(rec_key)
        if existing is not None:
            ex_ts, ex_loads, ex_u = existing
            if (
                ex_ts == ts_val
                and math.isclose(ex_u, u, rel_tol=0.0, abs_tol=1e-12)
                and all(
                    math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
                    for a, b in zip(ex_loads, loads_key, strict=True)
                )
            ):
                # Identical replay: idempotent no-op returning the recorded snapshot bias!
                ts_list = self._partition_bias_ts[part_id]
                snap_idx = bisect.bisect_left(ts_list, ts_val)
                return torch.tensor(
                    self._partition_bias_history[part_id][snap_idx].bias,
                    dtype=torch.float64,
                    device=self.expert_load_bias.device,
                )
            raise ValueError(
                f"CONFLICTING_SESSION_LOAD_BIAS_UPDATE: partition={part_id}, session={sess_id} "
                "was already recorded with different timestamp, loads, or update_rate"
            )

        hist = self._partition_bias_history.setdefault(part_id, [])
        ts_list = self._partition_bias_ts.setdefault(part_id, [])
        if ts_list and ts_val <= ts_list[-1]:
            raise ValueError(
                f"NON_MONOTONIC_BIAS_SNAPSHOT_TIMESTAMP: as_of_ts_ns={ts_val} <= "
                f"last snapshot {ts_list[-1]} for partition={part_id}"
            )

        prev_bias = hist[-1].bias if hist else np.zeros(self.n_experts, dtype=np.float64)
        target = 1.0 / float(self.n_experts)
        deficit = target - loads_norm
        step = np.where(np.abs(deficit) > 1e-12, np.sign(deficit) * u, 0.0)
        clip_b = float(self.config.bias_clip)
        new_bias = np.clip(prev_bias + step, -clip_b, clip_b)

        hist.append(
            _BiasSnapshot(
                as_of_ts_ns=ts_val,
                completed_session_id=sess_id,
                bias=new_bias,
                past_loads=loads_norm,
            )
        )
        ts_list.append(ts_val)
        self._partition_session_records[rec_key] = (ts_val, loads_key, u)

        return torch.tensor(new_bias, dtype=torch.float64, device=self.expert_load_bias.device)

    def compute_simbal_router_orthogonality_fp64(self) -> Tensor:
        """Compute ``C^inf`` Charbonnier-smoothed SIMBAL router orthogonality (arXiv:2506.14038).

        Evaluates ``sum_{i,j} (hypot((R^T R - I_E)_{ij}, eps) - eps) / E`` in FP64 using
        ``torch.hypot`` so ``eps`` never underflows via squaring and remains ``C^inf`` smooth
        right at exact orthonormal initialization ``R^T R = I_E`` for clean FP64 ``gradcheck``.
        """
        r_mat = self.router_hidden_proj.weight.T.to(dtype=torch.float64)  # (D, E)
        gram_r = r_mat.T @ r_mat  # (E, E)
        eye = torch.eye(self.n_experts, dtype=torch.float64, device=gram_r.device)
        diff = gram_r - eye
        eps = float(self.config.simbal_eps)
        smooth_l1 = torch.hypot(diff, torch.full_like(diff, eps)) - eps
        return smooth_l1.sum() / float(self.n_experts)

    def compute_orthogonality_loss_fp64(self) -> tuple[Tensor, Tensor, Tensor]:
        """Compute exact FP64 ``||E^T E - I_K||_F^2 / K`` across the 4 regime specialists.

        Each column ``e_k`` of ``E`` is the L2-normalized flattened parameter vector of specialist
        ``k`` (``e_k = v_k / sqrt(||v_k||_2^2 + eps)``), preventing trivial zero-weight collapse
        while driving mutually orthogonal parameter subspaces across the 4 macro-vol regimes.
        """
        eps = float(self.config.ortho_eps)
        cols: list[Tensor] = []
        for expert in self.experts:
            if not isinstance(expert, _RegimeSpecialistExpert):
                raise TypeError(
                    f"expert must be _RegimeSpecialistExpert, got {type(expert).__name__}"
                )
            v = expert.flat_signature_fp64()
            norm = torch.sqrt((v * v).sum() + eps)
            cols.append(v / norm)
        e_mat = torch.stack(cols, dim=1)  # (P, K)
        gram = e_mat.T @ e_mat  # (K, K)
        eye = torch.eye(self.n_experts, dtype=torch.float64, device=gram.device)
        diff = gram - eye
        ortho_loss = (diff * diff).sum() / float(self.n_experts)

        off_mask = ~torch.eye(self.n_experts, dtype=torch.bool, device=gram.device)
        max_off = gram[off_mask].abs().amax().detach()
        return ortho_loss, gram, max_off

    def _resolve_causal_bias_and_prior_loads(
        self,
        *,
        prefix: tuple[int, ...],
        device: torch.device,
        decision_ts_ns: Tensor | int | None,
        fm8_partition_id: Tensor | int | None,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Resolve per-token ``(bias_sel, prior_loads, part_ids)`` strictly prior to decision ts.

        Permits B1's canonical inactive sentinel ``-1`` strictly on masked (``valid_mask=False``)
        rows and skips causal snapshot lookup on masked tokens (``P1-B2-Add2``).
        """
        needs_partition = (
            bool(self._partition_bias_history)
            or (decision_ts_ns is not None)
            or (self.config.load_balance_mode == "partition_pooled")
        )
        if fm8_partition_id is None and needs_partition:
            raise ValueError(
                "FM8_PARTITION_ID_REQUIRED: explicit canonical legal fm8_partition_id is required "
                "when historical load-bias snapshots exist, decision_ts_ns is supplied, or "
                "load_balance_mode=='partition_pooled' (silent shared partition 0 is forbidden!)"
            )

        part_t: Tensor | None = None
        if fm8_partition_id is not None:
            part_t = _validate_moe_partition_tensor(
                _coerce_moe_int64_tensor(
                    fm8_partition_id, name="fm8_partition_id", prefix=prefix, device=device
                ),
                valid_mask=valid_mask,
            )

        if decision_ts_ns is None:
            if self._partition_bias_history:
                raise ValueError(
                    "decision_ts_ns is required when historical load-bias snapshots exist so "
                    "routing strictly enforces snapshot.as_of_ts_ns < decision_ts_ns"
                )
            zero_bias = torch.zeros((*prefix, self.n_experts), dtype=torch.float64, device=device)
            unif_loads = torch.full(
                (*prefix, self.n_experts),
                1.0 / float(self.n_experts),
                dtype=torch.float64,
                device=device,
            )
            return zero_bias, unif_loads, part_t

        if part_t is None:
            raise RuntimeError("part_t unexpectedly None")
        ts_t = _coerce_moe_int64_tensor(
            decision_ts_ns, name="decision_ts_ns", prefix=prefix, device=device
        )
        ts_flat = ts_t.reshape(-1).detach().cpu().tolist()
        part_flat = part_t.reshape(-1).detach().cpu().tolist()
        vm_flat = valid_mask.reshape(-1).detach().cpu().tolist()
        n_tok = len(ts_flat)
        bias_np = np.zeros((n_tok, self.n_experts), dtype=np.float64)
        loads_np = np.full((n_tok, self.n_experts), 1.0 / float(self.n_experts), dtype=np.float64)
        cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for i in range(n_tok):
            if not bool(vm_flat[i]) or int(part_flat[i]) == INACTIVE_FM8_PARTITION_ID:
                continue
            key = (int(part_flat[i]), int(ts_flat[i]))
            val = cache.get(key)
            if val is None:
                val = self.lookup_causal_load_snapshot(
                    decision_ts_ns=key[1], fm8_partition_id=key[0]
                )
                cache[key] = val
            bias_np[i] = val[0]
            loads_np[i] = val[1]
        return (
            torch.from_numpy(bias_np).to(device=device).view(*prefix, self.n_experts),
            torch.from_numpy(loads_np).to(device=device).view(*prefix, self.n_experts),
            part_t,
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        regime_context: Tensor | None = None,
        regime_prior_logits: Tensor | None = None,
        valid_mask: Tensor | None = None,
        decision_ts_ns: Tensor | int | None = None,
        fm8_partition_id: Tensor | int | None = None,
        enabled: bool | None = None,
        return_details: bool = False,
    ) -> Tensor | OrthogonalRegimeMoEOutput:
        """Route ``hidden (..., D)`` through the 4 orthogonal macro-vol regime specialists.

        Load-balance aggregation contract (``P1-B2-8``):
        - In ``isolated_prior`` and ``partition_pooled`` modes, each active FM-8 partition computes
          its own partition-local mean loss ``L_p``, exposed individually in
          ``per_partition_load_balance_loss[p]``, and ``load_balance_loss = sum_p L_p``. Because
          the total loss is additive across partitions, inserting, removing, perturbing, or masking
          foreign-market tokens induces literal ``0.000e+00`` drift on local-partition gradients.
        """
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        if type(return_details) is not bool:
            raise TypeError(
                f"return_details must be strict bool, got {type(return_details).__name__}"
            )
        assert_strict_ieee_fp32_runtime_policy(device=hidden.device)
        is_enabled = self.enabled if enabled is None else enabled
        if not is_enabled:
            if not return_details:
                return hidden
            dev = hidden.device
            prefix = hidden.shape[:-1]
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            uniform_probs = torch.full(
                (*prefix, self.n_experts),
                1.0 / float(self.n_experts),
                dtype=hidden.dtype,
                device=dev,
            )
            return OrthogonalRegimeMoEOutput(
                output=hidden,
                router_probs=uniform_probs,
                router_full_probs=uniform_probs,
                router_entropy_norm=torch.ones(prefix, dtype=torch.float64, device=dev),
                load_balance_loss=zero,
                orthogonality_loss=zero,
                simbal_router_ortho_loss=zero,
                total_aux_loss=zero,
                expert_gram_matrix=torch.eye(self.n_experts, dtype=torch.float64, device=dev),
                max_offdiag_abs_cos=zero,
                regime_names=self.regime_names,
                enabled=False,
                router_diagnostics_available=False,
                per_partition_load_balance_loss={},
            )

        _assert_ieee_float_tensor(hidden, "hidden")
        if hidden.ndim < 2 or int(hidden.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden must have shape (..., {self.hidden_dim}), got {tuple(hidden.shape)}"
            )
        if not bool(torch.isfinite(hidden).all().item()):
            raise ValueError("NON-FINITE hidden passed to OrthogonalRegimeMoERouter")

        orig_dtype = hidden.dtype
        _assert_ieee_float_tensor(self.w_out.weight, "w_out.weight")
        _assert_ieee_float_tensor(self.router_hidden_proj.weight, "router_hidden_proj.weight")
        _assert_ieee_float_tensor(self.in_norm_w, "in_norm_w")
        _assert_ieee_float_tensor(self.out_norm_w, "out_norm_w")
        if self.router_regime_proj is not None:
            _assert_ieee_float_tensor(self.router_regime_proj.weight, "router_regime_proj.weight")
        param_dtype = self.w_out.weight.dtype
        prefix = tuple(hidden.shape[:-1])
        dev = hidden.device

        if valid_mask is not None:
            vm = valid_mask.to(device=dev, dtype=torch.bool)
            if tuple(vm.shape) != prefix:
                raise ValueError(f"valid_mask shape {tuple(vm.shape)} != hidden prefix {prefix}")
        else:
            vm = torch.ones(prefix, dtype=torch.bool, device=dev)

        # Resolve per-token strictly-prior causal bias & prior-session loads before routing!
        bias_sel_64, prior_loads_64, part_t = self._resolve_causal_bias_and_prior_loads(
            prefix=prefix,
            device=dev,
            decision_ts_ns=decision_ts_ns,
            fm8_partition_id=fm8_partition_id,
            valid_mask=vm,
        )

        # Overflow-safe FP64 RMSNorm along D (point-wise: 0 FM-8 / temporal leakage!)
        h_norm = _fp64_safe_rmsnorm(hidden, self.in_norm_w).to(dtype=param_dtype)
        raw_logits_64 = _cpu_tail_free_linear(self.router_hidden_proj, h_norm).to(
            dtype=torch.float64
        )

        if regime_context is not None:
            if self.router_regime_proj is None or self.regime_norm_w is None:
                raise ValueError(
                    "regime_context provided but OrthogonalRegimeMoEConfig.regime_context_dim == 0"
                )
            _assert_ieee_float_tensor(regime_context, "regime_context")
            if tuple(regime_context.shape) != (*prefix, self.regime_context_dim):
                raise ValueError(
                    f"regime_context shape {tuple(regime_context.shape)} != expected "
                    f"{(*prefix, self.regime_context_dim)}"
                )
            if not bool(torch.isfinite(regime_context).all().item()):
                raise ValueError("NON-FINITE regime_context passed to OrthogonalRegimeMoERouter")
            r_norm = _fp64_safe_rmsnorm(regime_context, self.regime_norm_w).to(dtype=param_dtype)
            raw_logits_64 = raw_logits_64 + self.router_regime_proj(r_norm).to(dtype=torch.float64)

        if regime_prior_logits is not None:
            _assert_ieee_float_tensor(regime_prior_logits, "regime_prior_logits")
            if tuple(regime_prior_logits.shape) != (*prefix, self.n_experts):
                raise ValueError(
                    f"regime_prior_logits shape {tuple(regime_prior_logits.shape)} != expected "
                    f"{(*prefix, self.n_experts)}"
                )
            if not bool(torch.isfinite(regime_prior_logits).all().item()):
                raise ValueError(
                    "NON-FINITE regime_prior_logits passed to OrthogonalRegimeMoERouter"
                )
            raw_logits_64 = raw_logits_64 + regime_prior_logits.to(device=dev, dtype=torch.float64)

        # FP64 softcap + temperature-scaled sparse/soft routing (jointly bounded by P2-B2-3!)
        logits_64 = softcap_fp64_torch(raw_logits_64, cap=float(self.config.router_softcap))
        scaled_64 = logits_64 / float(self.config.router_temperature)

        # Full regime softmax probabilities (used for epistemic entropy & load-balance P_k)
        soft_probs_64 = stable_softmax_fp64_torch(scaled_64, dim=-1)

        if self.config.top_k is not None and self.config.top_k < self.n_experts:
            k_sel = int(self.config.top_k)
            # Strictly prior per-partition Loss-Free bias applied ONLY to Top-K selection!
            sel_scores_64 = scaled_64 + bias_sel_64
            order_idx = torch.argsort(-sel_scores_64, dim=-1, stable=True)
            topk_idx = order_idx[..., :k_sel]
            sel_mask = torch.zeros_like(scaled_64, dtype=torch.bool)
            sel_mask.scatter_(-1, topk_idx, True)
            # Output weights strictly from unbiased scaled_64!
            sparse_logits_64 = torch.where(
                sel_mask, scaled_64, torch.full_like(scaled_64, -math.inf)
            )
            router_probs_64 = stable_softmax_fp64_torch(sparse_logits_64, dim=-1)
            dispatch_frac_per_tok = sel_mask.to(dtype=torch.float64) / float(k_sel)
        else:
            router_probs_64 = soft_probs_64
            top1_idx = torch.argsort(-scaled_64, dim=-1, stable=True)[..., :1]
            sel_mask = torch.zeros_like(scaled_64, dtype=torch.bool)
            sel_mask.scatter_(-1, top1_idx, True)
            dispatch_frac_per_tok = sel_mask.to(dtype=torch.float64)

        # Exact FP64 normalized Shannon epistemic entropy over ALL 4 macro-vol regimes in [0, 1]
        safe_p = torch.where(soft_probs_64 > 0.0, soft_probs_64, torch.ones_like(soft_probs_64))
        ent_terms = torch.where(
            soft_probs_64 > 0.0,
            -soft_probs_64 * torch.log(safe_p),
            torch.zeros_like(soft_probs_64),
        )
        router_entropy_norm = (ent_terms.sum(dim=-1) / math.log(float(self.n_experts))).clamp(
            0.0, 1.0
        )

        # Evaluate all 4 specialist experts & combine in FP64 -> Single-Zero W_out=0 residual
        expert_outs_64 = torch.stack(
            [ex(h_norm).to(dtype=torch.float64) for ex in self.experts],
            dim=-2,
        )  # (..., K, D)
        moe_mix_64 = (router_probs_64.unsqueeze(-1) * expert_outs_64).sum(dim=-2)  # (..., D)
        moe_norm = _fp64_safe_rmsnorm(moe_mix_64, self.out_norm_w).to(dtype=param_dtype)
        delta = _cpu_tail_free_linear(self.w_out, moe_norm).to(dtype=orig_dtype)

        if valid_mask is not None:
            delta = torch.where(vm.unsqueeze(-1), delta, torch.zeros_like(delta))

        out = hidden + delta

        # FP64 load-balancing loss with strict partition-local reduction (P1-B2-8)!
        vm_flat = vm.reshape(-1)
        n_active = int(vm_flat.sum().item())
        per_part_lb: dict[int, Tensor] = {}
        if n_active > 0:
            p_active = soft_probs_64.reshape(-1, self.n_experts)[vm_flat]
            lb_mode = self.config.load_balance_mode
            if lb_mode == "isolated_prior":
                f_prior_active = prior_loads_64.reshape(-1, self.n_experts)[vm_flat].detach()
                tok_lb = float(self.n_experts) * (f_prior_active * p_active).sum(dim=-1)
                if part_t is not None:
                    parts_active = part_t.reshape(-1)[vm_flat]
                    uniq_parts = sorted(int(v) for v in torch.unique(parts_active).tolist())
                    for p_id in uniq_parts:
                        pm = parts_active == p_id
                        per_part_lb[p_id] = tok_lb[pm].mean()
                    load_balance_loss = torch.stack(list(per_part_lb.values())).sum()
                else:
                    load_balance_loss = tok_lb.mean()
            elif lb_mode == "partition_pooled":
                if part_t is None:
                    raise RuntimeError("part_t unexpectedly None for partition_pooled mode")
                f_active = dispatch_frac_per_tok.reshape(-1, self.n_experts)[vm_flat]
                parts_active = part_t.reshape(-1)[vm_flat]
                uniq_parts = sorted(int(v) for v in torch.unique(parts_active).tolist())
                for p_id in uniq_parts:
                    pm = parts_active == p_id
                    mean_p = p_active[pm].mean(dim=0)
                    mean_f = f_active[pm].mean(dim=0).detach()
                    per_part_lb[p_id] = float(self.n_experts) * (mean_f * mean_p).sum()
                load_balance_loss = torch.stack(list(per_part_lb.values())).sum()
            else:
                f_active = dispatch_frac_per_tok.reshape(-1, self.n_experts)[vm_flat]
                mean_p = p_active.mean(dim=0)
                mean_f = f_active.mean(dim=0).detach()
                load_balance_loss = float(self.n_experts) * (mean_f * mean_p).sum()
        else:
            load_balance_loss = (soft_probs_64 * 0.0).sum()

        ortho_loss, gram_mat, max_off = self.compute_orthogonality_loss_fp64()
        simbal_loss = self.compute_simbal_router_orthogonality_fp64()
        total_aux = (
            float(self.config.lambda_load_balance) * load_balance_loss
            + float(self.config.lambda_orthogonality) * ortho_loss
            + float(self.config.lambda_simbal_router) * simbal_loss
        )

        out = attach_strict_ieee_fp32_backward_guard(out)
        if not return_details:
            return out

        return OrthogonalRegimeMoEOutput(
            output=out,
            router_probs=attach_strict_ieee_fp32_backward_guard(
                router_probs_64.to(dtype=orig_dtype)
            ),
            router_full_probs=attach_strict_ieee_fp32_backward_guard(
                soft_probs_64.to(dtype=orig_dtype)
            ),
            router_entropy_norm=router_entropy_norm,
            load_balance_loss=attach_strict_ieee_fp32_backward_guard(load_balance_loss),
            orthogonality_loss=attach_strict_ieee_fp32_backward_guard(ortho_loss),
            simbal_router_ortho_loss=attach_strict_ieee_fp32_backward_guard(simbal_loss),
            total_aux_loss=attach_strict_ieee_fp32_backward_guard(total_aux),
            expert_gram_matrix=gram_mat,
            max_offdiag_abs_cos=max_off,
            regime_names=self.regime_names,
            enabled=True,
            router_diagnostics_available=True,
            per_partition_load_balance_loss=per_part_lb,
        )


def load_state_dict_atomic(
    module: nn.Module,
    state_dict: Mapping[str, Any],
    *,
    strict: bool = True,
    assign: bool = False,
) -> Any:
    """Atomically load a checkpoint into any wrapper/module containing MoE routers (P1.4/P1.5).

    Snapshots exact original ``nn.Parameter`` and buffer bindings (preserving original object
    identity, ``dtype``, ``device``, and ``requires_grad`` even under ``assign=True``!), tensor
    values, and every module's ``extra_state`` BEFORE invoking ``module.load_state_dict(...)``.
    If ANY key, shape, or extra-state validation fails anywhere in the wrapper, restores 100% of
    original bindings, weights, buffers, and histories before re-raising!
    """
    saved_params: list[tuple[nn.Module, str, nn.Parameter | None, Tensor | None]] = []
    saved_buffers: list[tuple[nn.Module, str, Tensor | None, Tensor | None]] = []
    saved_extras: list[tuple[nn.Module, Any]] = []
    for sub in module.modules():
        for pname, pval in list(sub._parameters.items()):
            saved_params.append(
                (sub, pname, pval, pval.detach().clone() if pval is not None else None)
            )
        for bname, bval in list(sub._buffers.items()):
            saved_buffers.append(
                (sub, bname, bval, bval.detach().clone() if bval is not None else None)
            )
        if type(sub).get_extra_state is not nn.Module.get_extra_state:
            saved_extras.append((sub, copy.deepcopy(sub.get_extra_state())))
    try:
        return module.load_state_dict(state_dict, strict=strict, assign=assign)
    except Exception:
        with torch.no_grad():
            for sub, pname, orig_p, orig_data in saved_params:
                sub._parameters[pname] = orig_p
                if orig_p is not None and orig_data is not None:
                    orig_p.data.copy_(orig_data)
            for sub, bname, orig_b, orig_data in saved_buffers:
                sub._buffers[bname] = orig_b
                if orig_b is not None and orig_data is not None:
                    orig_b.copy_(orig_data)
            for sub, extra_val in saved_extras:
                sub.set_extra_state(extra_val)
        raise
